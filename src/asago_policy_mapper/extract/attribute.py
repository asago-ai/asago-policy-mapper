from __future__ import annotations

import logging
import time

from asago_policy_mapper.extract.calllog import next_call_number
from asago_policy_mapper.extract.evidence import locate_quote
from asago_policy_mapper.extract.models import (
    CausalSynthesisResult,
    CausalSynthesisStatus,
    EvidenceSpan,
    LLMCallRecord,
    RiskMatch,
    ScoredCandidate,
    _CausalChain,
    _CausalChains,
    _RiskEvidenceList,
)
from asago_policy_mapper.llm import _OUTPUT_VALIDATION_ERRORS, ValidationRetryExhausted
from asago_policy_mapper.prompts import render_prompt

logger = logging.getLogger(__name__)


def _counts_grounding(record: LLMCallRecord) -> bool:
    """The ``ground-NNN`` predicate: every grounding-staged record counts."""
    return record.stage == "grounding"


def _counts_variant(record: LLMCallRecord) -> bool:
    """The ``ground-variant-NNN`` predicate."""
    return record.stage == "variant_grounding"


def _counts_expansion(record: LLMCallRecord) -> bool:
    """The ``ground-expand-NNN`` predicate: the id format, not the stage."""
    return "expand" in record.call_id


def _counts_causal(record: LLMCallRecord) -> bool:
    """The ``causal-NNN`` predicate."""
    return record.stage == "causal_synthesis"


def _verdicts_to_result(
    verdicts,
    batch_ids: set[str],
    document: str,
    chunk_index: int,
    page: int | None,
    section: str | None,
    source_windows=None,
) -> dict[str, tuple[list[EvidenceSpan], str]]:
    """Filter grounded verdicts to their risk ids and quote evidence spans."""
    result: dict[str, tuple[list[EvidenceSpan], str]] = {}
    for v in verdicts:
        if not v.grounded or v.risk_id not in batch_ids:
            continue
        spans = []
        for quote in v.quotes:
            if not quote.strip():
                continue
            verification = None
            found_chunk_index = None
            if source_windows is not None:
                verification, found_chunk_index = locate_quote(quote, source_windows, preferred_index=chunk_index)
            spans.append(
                EvidenceSpan(
                    text=quote,
                    document=document,
                    page=page,
                    section=section,
                    chunk_index=chunk_index,
                    verification=verification,
                    found_chunk_index=found_chunk_index,
                )
            )
        if spans:
            result[v.risk_id] = (spans, v.confidence)
    return result


def _record_grounding_call(
    records: list[LLMCallRecord],
    *,
    chunk_index: int,
    risk_ids: list[str],
    messages,
    verdicts,
    duration_ms: float,
    grounded_count: int,
    batch_size: int,
    prompt_shortenings: list[dict] | tuple[dict, ...] = (),
) -> None:
    number = next_call_number(records, counts=_counts_grounding)
    records.append(
        LLMCallRecord(
            call_id=f"ground-{number:03d}",
            stage="grounding",
            chunk_index=chunk_index,
            risk_ids=risk_ids,
            messages=messages,
            response=[v.model_dump() for v in verdicts],
            duration_ms=duration_ms,
            result_summary=f"{grounded_count}/{batch_size} grounded",
            prompt_shortenings=list(prompt_shortenings),
        )
    )


def _batch_items(items: list, max_batch_size: int) -> list[list]:
    """Split ``items`` into chunks of ``max_batch_size`` (or a single batch if disabled)."""
    if max_batch_size > 0 and len(items) > max_batch_size:
        return [items[i : i + max_batch_size] for i in range(0, len(items), max_batch_size)]
    return [items]


def _ground_evidence_batch(
    chunk_text: str,
    batch: list[ScoredCandidate],
    client,
    model: str,
    document: str,
    chunk_index: int,
    page: int | None,
    section: str | None,
    records: list[LLMCallRecord] | None,
    source_windows,
    system_scope: str | None = None,
) -> dict[str, tuple[list[EvidenceSpan], str]]:
    messages = render_prompt(
        "ground_evidence",
        {
            "chunk_text": chunk_text,
            "risks": [
                {
                    "risk_id": c.risk_id,
                    "risk_name": c.risk_name,
                    "risk_description": c.risk_description,
                    "risk_type": c.risk_type,
                }
                for c in batch
            ],
            "system_scope": system_scope,
        },
    )
    t0 = time.time()
    outcome = client.for_stage("grounding").complete(
        model=model,
        response_model=_RiskEvidenceList,
        messages=messages,
    )
    verdicts = outcome.value.items
    duration_ms = (time.time() - t0) * 1000

    batch_ids = {c.risk_id for c in batch}
    grounded = _verdicts_to_result(
        verdicts, batch_ids, document, chunk_index, page, section, source_windows=source_windows
    )
    if records is not None:
        _record_grounding_call(
            records,
            chunk_index=chunk_index,
            risk_ids=[c.risk_id for c in batch],
            messages=messages,
            verdicts=verdicts,
            duration_ms=duration_ms,
            grounded_count=sum(v.grounded and v.risk_id in batch_ids for v in verdicts),
            batch_size=len(batch),
            prompt_shortenings=outcome.shortenings,
        )
    return grounded


def ground_and_extract_evidence(
    chunk_text: str,
    candidates: list[ScoredCandidate],
    client,
    model: str,
    document: str,
    chunk_index: int,
    page: int | None = None,
    section: str | None = None,
    *,
    records: list[LLMCallRecord] | None = None,
    max_batch_size: int = 0,
    source_windows=None,
    system_scope: str | None = None,
) -> dict[str, tuple[list[EvidenceSpan], str]]:
    if not candidates:
        return {}
    result: dict[str, tuple[list[EvidenceSpan], str]] = {}
    for batch in _batch_items(candidates, max_batch_size):
        result.update(
            _ground_evidence_batch(
                chunk_text,
                batch,
                client,
                model,
                document,
                chunk_index,
                page,
                section,
                records,
                source_windows,
                system_scope,
            )
        )
    return result


def ground_variants(
    chunk_text: str,
    parent_id: str,
    parent_name: str,
    parent_description: str,
    variants: list[dict],
    client,
    model: str,
    document: str,
    chunk_index: int,
    page: int | None = None,
    section: str | None = None,
    *,
    records: list[LLMCallRecord] | None = None,
    source_windows=None,
) -> dict[str, tuple[list[EvidenceSpan], str]]:
    """Ground individual variants after parent-level grounding confirms relevance."""
    if not variants:
        return {}

    messages = render_prompt(
        "ground_variants",
        {
            "chunk_text": chunk_text,
            "parent_id": parent_id,
            "parent_name": parent_name,
            "parent_description": parent_description,
            "variants": variants,
        },
    )

    t0 = time.time()
    outcome = client.for_stage("variant_grounding").complete(
        model=model,
        response_model=_RiskEvidenceList,
        messages=messages,
    )
    verdicts = outcome.value.items
    duration_ms = (time.time() - t0) * 1000

    variant_ids = {v["risk_id"] for v in variants}
    result = _verdicts_to_result(
        verdicts,
        variant_ids,
        document,
        chunk_index,
        page,
        section,
        source_windows=source_windows,
    )

    if records is not None:
        number = next_call_number(records, counts=_counts_variant)
        records.append(
            LLMCallRecord(
                call_id=f"ground-variant-{number:03d}",
                stage="variant_grounding",
                chunk_index=chunk_index,
                risk_ids=[v["risk_id"] for v in variants],
                messages=messages,
                response=[v.model_dump() for v in verdicts],
                duration_ms=duration_ms,
                result_summary=(f"{len(result)}/{len(variants)} variants grounded (parent: {parent_id})"),
                prompt_shortenings=list(outcome.shortenings),
            )
        )

    return result


def _group_verdicts_to_result(
    verdicts,
    risk_ids: set[str],
    locate_in_group,
) -> dict[str, tuple[list[EvidenceSpan], str]]:
    """Filter grounded group verdicts, placing each quote in its matched chunk."""
    result: dict[str, tuple[list[EvidenceSpan], str]] = {}
    for v in verdicts:
        if not v.grounded or v.risk_id not in risk_ids:
            continue
        spans = []
        for quote in v.quotes:
            if not quote.strip():
                continue
            match = locate_in_group(quote)
            spans.append(
                EvidenceSpan(
                    text=quote,
                    document=match["document"],
                    page=match["page"],
                    section=match["section"],
                    chunk_index=match["chunk_index"],
                    verification=match["verification"],
                    found_chunk_index=match["found_chunk_index"],
                )
            )
        if spans:
            result[v.risk_id] = (spans, v.confidence)
    return result


def _record_group_call(
    records: list[LLMCallRecord],
    *,
    chunk_indices: list[int],
    risk_ids: list[str],
    messages,
    verdicts,
    duration_ms: float,
    grounded_count: int,
    risk_count: int,
    prompt_shortenings: list[dict] | tuple[dict, ...] = (),
) -> None:
    number = next_call_number(records, counts=_counts_expansion)
    records.append(
        LLMCallRecord(
            call_id=f"ground-expand-{number:03d}",
            stage="grounding",
            chunk_index=chunk_indices[0] if chunk_indices else -1,
            risk_ids=risk_ids,
            messages=messages,
            response=[v.model_dump() for v in verdicts],
            duration_ms=duration_ms,
            result_summary=f"{grounded_count}/{risk_count} grounded (expansion)",
            prompt_shortenings=list(prompt_shortenings),
        )
    )


def _group_fallback_document(chunks: list, valid_indices: list[int], document: str) -> str:
    """Use the unique chunk source when all valid chunks come from one document, else ``document``."""
    group_sources = {source for idx in valid_indices if (source := getattr(chunks[idx], "source", None))}
    return next(iter(group_sources)) if len(group_sources) == 1 else document


def _make_group_locator(
    chunks: list,
    source_windows: list[tuple[int, str]],
    document: str,
    fallback_document: str,
):
    def _locate(quote: str) -> dict:
        verification, found_index = locate_quote(quote, source_windows)
        if found_index is None:
            return {
                "document": fallback_document,
                "page": None,
                "section": None,
                "chunk_index": None,
                "verification": verification,
                "found_chunk_index": None,
            }
        chunk = chunks[found_index]
        return {
            "document": getattr(chunk, "source", None) or document,
            "page": getattr(chunk, "page", None),
            "section": getattr(chunk, "section", None),
            "chunk_index": found_index,
            "verification": verification,
            "found_chunk_index": found_index,
        }

    return _locate


def _build_group_passages(chunks: list, chunk_indices: list[int]):
    valid_indices: list[int] = []
    passages: list[dict] = []
    source_windows: list[tuple[int, str]] = []
    for idx in chunk_indices:
        if idx < len(chunks):
            valid_indices.append(idx)
            text = chunks[idx].text
            passages.append({"index": idx, "text": text})
            source_windows.append((idx, text))
    return valid_indices, passages, source_windows


def ground_risk_group(
    chunks: list,
    chunk_indices: list[int],
    risks: list[dict],
    client,
    model: str,
    document: str,
    *,
    records: list[LLMCallRecord] | None = None,
    system_scope: str | None = None,
) -> dict[str, tuple[list[EvidenceSpan], str]]:
    """Ground a group of related risks against multiple document chunks."""
    if not risks or not chunk_indices:
        return {}

    valid_indices, passages, source_windows = _build_group_passages(chunks, chunk_indices)
    if not valid_indices:
        return {}

    messages = render_prompt("ground_group", {"passages": passages, "risks": risks, "system_scope": system_scope})

    t0 = time.time()
    outcome = client.for_stage("expansion_grounding").complete(
        model=model,
        response_model=_RiskEvidenceList,
        messages=messages,
    )
    verdicts = outcome.value.items
    duration_ms = (time.time() - t0) * 1000

    risk_id_list = [r["risk_id"] for r in risks]
    fallback_document = _group_fallback_document(chunks, valid_indices, document)
    result = _group_verdicts_to_result(
        verdicts,
        set(risk_id_list),
        _make_group_locator(chunks, source_windows, document, fallback_document),
    )

    if records is not None:
        _record_group_call(
            records,
            chunk_indices=chunk_indices,
            risk_ids=risk_id_list,
            messages=messages,
            verdicts=verdicts,
            duration_ms=duration_ms,
            grounded_count=len(result),
            risk_count=len(risks),
            prompt_shortenings=outcome.shortenings,
        )

    return result


def _is_output_validation_exhaustion(exc: ValidationRetryExhausted) -> bool:
    """Tell whether the model output, not the endpoint, caused the exhaustion.

    The structured-output client records the failed attempt in
    ``failed_attempts`` and chains its error as ``__cause__``, so a non-empty
    list with a parse/validation cause means the retries ran out on
    unfixable model output. Anything else is not a validation exhaustion.
    """
    return bool(exc.failed_attempts) and isinstance(exc.__cause__, _OUTPUT_VALIDATION_ERRORS)


def _evidence_chunk_texts(risk_match: RiskMatch, chunk_texts: dict[int, str]) -> list[str]:
    """Collect the distinct chunk texts the risk's evidence points at, in order."""
    evidence_chunks = []
    for ev in risk_match.evidence:
        if ev.chunk_index in chunk_texts and chunk_texts[ev.chunk_index] not in evidence_chunks:
            evidence_chunks.append(chunk_texts[ev.chunk_index])
    return evidence_chunks


def _request_causal_chain(
    risk_match: RiskMatch, combined_text: str, client, model: str
) -> tuple[list[dict[str, str]], list, bool, float, list[dict]]:
    """Render the prompt and call the causal-synthesis endpoint.

    Returns (messages, results, retry_exhausted, duration_ms, shortenings).
    """
    messages = render_prompt(
        "causal_synthesis",
        {
            "risk_id": risk_match.risk_id,
            "risk_name": risk_match.risk_name,
            "risk_description": risk_match.risk_description,
            "chunk_texts": combined_text,
        },
    )
    t0 = time.time()
    retry_exhausted = False
    try:
        outcome = client.for_stage("causal_synthesis").complete(
            model=model,
            response_model=_CausalChains,
            messages=messages,
        )
        results = outcome.value.items
        shortenings = list(outcome.shortenings)
    except ValidationRetryExhausted as exc:
        if not _is_output_validation_exhaustion(exc):
            raise
        logger.warning(
            "Causal synthesis exhausted retries for %s (%s); no causal chain",
            risk_match.risk_id,
            type(exc.__cause__).__name__,
        )
        results = []
        retry_exhausted = True
        shortenings = list(exc.prompt_shortenings)
    duration_ms = (time.time() - t0) * 1000
    return messages, results, retry_exhausted, duration_ms, shortenings


def _downgrade_empty_chain(chain: _CausalChain | None, risk_id: str) -> _CausalChain | None:
    """Return None when the synthesized chain has no content in any field."""
    if chain and all(
        not v for v in (chain.threat, chain.threat_source, chain.vulnerability, chain.consequence, chain.impact)
    ):
        logger.warning("Causal synthesis returned all-empty fields for %s", risk_id)
        return None
    return chain


def _outcome_status(chain: _CausalChain | None, retry_exhausted: bool) -> CausalSynthesisStatus:
    if retry_exhausted:
        return "validation_exhausted"
    if chain is None:
        return "empty_answer"
    return "generated"


def _record_causal_call(
    records: list[LLMCallRecord],
    *,
    risk_match: RiskMatch,
    messages,
    chain: _CausalChain | None,
    retry_exhausted: bool,
    duration_ms: float,
    shortenings: list[dict],
) -> None:
    first_chunk = next((e.chunk_index for e in risk_match.evidence if e.chunk_index is not None), -1)
    number = next_call_number(records, counts=_counts_causal)
    records.append(
        LLMCallRecord(
            call_id=f"causal-{number:03d}",
            stage="causal_synthesis",
            chunk_index=first_chunk,
            risk_ids=[risk_match.risk_id],
            messages=messages,
            response=chain.model_dump() if chain else {},
            duration_ms=duration_ms,
            result_summary="synthesized" if chain else "retry_exhausted" if retry_exhausted else "empty",
            prompt_shortenings=shortenings,
        )
    )


def synthesize_causal_chain_with_status(
    risk_match: RiskMatch,
    chunk_texts: dict[int, str],
    client,
    model: str,
    *,
    records: list[LLMCallRecord] | None = None,
) -> CausalSynthesisResult:
    """Synthesize one risk's causal chain, distinguishing no_evidence, empty_answer, and validation_exhausted."""
    evidence_chunks = _evidence_chunk_texts(risk_match, chunk_texts)

    if not evidence_chunks:
        return CausalSynthesisResult(status="no_evidence")

    combined_text = "\n\n---\n\n".join(evidence_chunks)

    messages, results, retry_exhausted, duration_ms, shortenings = _request_causal_chain(
        risk_match, combined_text, client, model
    )

    chain = _downgrade_empty_chain(results[0] if results else None, risk_match.risk_id)
    status = _outcome_status(chain, retry_exhausted)

    if records is not None:
        _record_causal_call(
            records,
            risk_match=risk_match,
            messages=messages,
            chain=chain,
            retry_exhausted=retry_exhausted,
            duration_ms=duration_ms,
            shortenings=shortenings,
        )

    return CausalSynthesisResult(status=status, chain=chain)


def synthesize_causal_chain(
    risk_match: RiskMatch,
    chunk_texts: dict[int, str],
    client,
    model: str,
    *,
    records: list[LLMCallRecord] | None = None,
) -> _CausalChain | None:
    """Legacy view of ``synthesize_causal_chain_with_status`` returning only the chain."""
    return synthesize_causal_chain_with_status(
        risk_match=risk_match,
        chunk_texts=chunk_texts,
        client=client,
        model=model,
        records=records,
    ).chain
