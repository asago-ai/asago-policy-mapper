from __future__ import annotations

import dataclasses
import logging
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

from asago_policy_mapper.extract.attribute import (
    _counts_causal,
    _counts_expansion,
    _counts_grounding,
    _counts_variant,
    ground_and_extract_evidence,
    ground_risk_group,
    ground_variants,
    synthesize_causal_chain_with_status,
)
from asago_policy_mapper.extract.calllog import parallel_map_with_calls
from asago_policy_mapper.extract.index import RiskIndex
from asago_policy_mapper.extract.merge import _tiebreak_key, merge_matches
from asago_policy_mapper.extract.models import (
    CONFIDENCE_FOLLOWS_MEASUREMENT,
    RERANKER_CONFIDENCE_SOURCES,
    CausalProvenanceValue,
    CausalSynthesisResult,
    ChunkSummary,
    DecisionCallRecord,
    EvidenceSpan,
    ExtractionResult,
    FilteredCandidate,
    LLMCallRecord,
    RemovedVariantGroup,
    RetrievalConfig,
    RetrievalScores,
    RetrievalStats,
    RiskMatch,
    ScoredCandidate,
)
from asago_policy_mapper.extract.parse import chunk_documents, parse_document
from asago_policy_mapper.extract.plan import RunPlan, resolve_plan, validate_rrf_min_score
from asago_policy_mapper.extract.prefilter import (
    GroundingPrefilter,
    _prefilter_dropped_catalog,
    _record_reentry_parents,
    prefilter_metadata,
    run_prefilter_stage,
)
from asago_policy_mapper.extract.querygen import generate_queries, group_chunks
from asago_policy_mapper.extract.retrieve import (
    ChunkResult,
    _counts_judge,
    _stage_context,
    _stage_context_value,
    build_chunk_context_indices,
    build_chunk_contexts,
    determine_accepted_by,
    judge_borderline,
    retrieve_chunk,
)
from asago_policy_mapper.extract.retrieve import (
    PipelineInvariantError as PipelineInvariantError,
)
from asago_policy_mapper.extract.scope import ScopeRequest, SystemScope, filter_risks_by_scope, resolve_scope
from asago_policy_mapper.llm import LLMConfig, StructuredOutputMode

logger = logging.getLogger(__name__)

_QUERY_GEN_MAX_CANDIDATES = 50


def _cap_accepted_candidates(chunk_results: list[ChunkResult], limit: int) -> list[ChunkResult]:
    """Return chunk results with accepted lists capped to the highest-RRF candidates."""
    capped: list[ChunkResult] = []
    for cr in chunk_results:
        if cr is None or len(cr.accepted) <= limit:
            capped.append(cr)
            continue
        top = sorted(cr.accepted, key=lambda c: c.rrf_score, reverse=True)[:limit]
        stats = dict(cr.stats)
        stats["auto_accepted"] = len(top)
        stats["candidates_retrieved"] = max(stats.get("candidates_retrieved", 0), len(top))
        capped.append(dataclasses.replace(cr, accepted=top, stats=stats))
    return capped


@contextmanager
def timed(timing, key):
    t0 = time.time()
    try:
        yield
    finally:
        timing[key] = (time.time() - t0) * 1000


def _judge_one(
    i,
    cr,
    client,
    model,
    records,
    judge_prompt="judge_risk",
    max_batch_size=0,
    context_text="",
):
    judged = judge_borderline(
        cr.borderline,
        context_text,
        client,
        model,
        records=records,
        chunk_index=i,
        prompt_name=judge_prompt,
        max_batch_size=max_batch_size,
    )
    return i, judged


def _context_source_windows(
    context_text: str,
    context_source_windows: list[tuple[int, str]] | None,
    chunk_index: int,
    chunk,
) -> list[tuple[int, str]] | None:
    if context_source_windows is not None:
        return context_source_windows
    if not context_text:
        return [(chunk_index, chunk.text)]
    return None


def _ground_one(
    cr,
    chunks,
    client,
    model,
    records,
    passes=1,
    max_batch_size=0,
    context_text="",
    context_source_windows=None,
    system_scope=None,
):
    chunk = chunks[cr.chunk_index]
    text = _stage_context_value(context_text, chunk)
    source_windows = _context_source_windows(context_text, context_source_windows, cr.chunk_index, chunk)
    merged: dict[str, tuple[list, str]] = {}
    for pass_num in range(1, passes + 1):
        grounded = ground_and_extract_evidence(
            chunk_text=text,
            candidates=cr.accepted,
            client=client,
            model=model,
            document=chunk.source,
            chunk_index=cr.chunk_index,
            page=chunk.page,
            section=chunk.section,
            records=records,
            max_batch_size=max_batch_size,
            source_windows=source_windows,
            system_scope=system_scope,
        )
        logger.info(
            "Grounding chunk %d/%d pass %d/%d: %d risks grounded",
            cr.chunk_index + 1,
            len(chunks),
            pass_num,
            passes,
            len(grounded),
        )
        for rid, val in grounded.items():
            if rid not in merged:
                merged[rid] = val
    return cr, merged


def _confidence_from_candidate(candidate, *, use_cross_encoder):
    """Derive ``(confidence, source)`` from a candidate's reranker stamps."""
    if not use_cross_encoder:
        return candidate.rrf_score, "rrf"
    if candidate.rerank_source is None:
        return None, "none"
    return candidate.cross_encoder_score, candidate.rerank_source


def build_risk_match(
    candidate,
    *,
    taxonomy,
    accepted_by,
    grounding_confidence,
    evidence,
    use_cross_encoder=True,
    scores_override=None,
):
    confidence, confidence_source = _confidence_from_candidate(candidate, use_cross_encoder=use_cross_encoder)
    scores = scores_override or RetrievalScores(
        bm25_rank=candidate.bm25_rank,
        embedding_distance=candidate.embedding_distance,
        cross_encoder_score=candidate.cross_encoder_score if candidate.rerank_source is not None else None,
        cross_encoder_source=candidate.rerank_source,
        rrf_score=candidate.rrf_score,
    )
    return RiskMatch(
        risk_id=candidate.risk_id,
        risk_name=candidate.risk_name,
        risk_description=candidate.risk_description,
        taxonomy=taxonomy,
        confidence=confidence,
        confidence_source=confidence_source,
        grounding_confidence=grounding_confidence,
        accepted_by=accepted_by,
        evidence=list(evidence),
        scores=scores,
    )


def _collect_ungrounded(chunk_results, index, retrieval):
    matches = []
    for cr in chunk_results:
        for candidate in cr.accepted:
            accepted_by = determine_accepted_by(candidate)
            matches.append(
                build_risk_match(
                    candidate,
                    taxonomy=index.get_taxonomy(candidate.risk_id),
                    accepted_by=accepted_by,
                    grounding_confidence="ungrounded",
                    evidence=[],
                    use_cross_encoder=retrieval.use_cross_encoder,
                )
            )
    return matches


def _resolve_source_windows(chunk_context_indices, chunk_index: int, chunks) -> list[tuple[int, str]] | None:
    """Resolve ``(chunk_index, text)`` verification windows for ``chunk_index``, or None."""
    if chunk_context_indices is None or chunk_index >= len(chunk_context_indices):
        return None
    return [(i, chunks[i].text) for i in chunk_context_indices[chunk_index] if i < len(chunks)]


def _run_grounding(
    chunk_results,
    chunks,
    client,
    config,
    retrieval,
    index,
    call_collector,
    grounding_passes=1,
    grounding_batch_size=0,
    chunk_contexts=None,
    chunk_context_indices=None,
    system_scope=None,
):
    all_matches = []
    all_filtered = []
    total_candidates = 0
    total_grounded = 0
    max_workers = config.max_concurrent

    def _source_windows(chunk_index: int):
        return _resolve_source_windows(chunk_context_indices, chunk_index, chunks)

    ground_tasks = [cr for cr in chunk_results if cr.accepted]
    for cr in ground_tasks:
        total_candidates += len(cr.accepted)

    logger.info(
        "Grounding %d chunks with %d candidates (%d passes, batch_size=%d)",
        len(ground_tasks),
        total_candidates,
        grounding_passes,
        grounding_batch_size,
    )

    def _ground_task(cr, records):
        return _ground_one(
            cr,
            chunks,
            client,
            config.model,
            records,
            grounding_passes,
            grounding_batch_size,
            _stage_context(chunk_contexts, cr.chunk_index, chunks),
            _source_windows(cr.chunk_index),
            system_scope,
        )

    for cr, grounded in parallel_map_with_calls(
        ground_tasks,
        _ground_task,
        max_workers=max_workers,
        call_collector=call_collector,
        counts=_counts_grounding,
    ):
        total_grounded += len(grounded)
        grounded_ids = set(grounded.keys())
        for candidate in cr.accepted:
            accepted_by = determine_accepted_by(candidate)
            rid = candidate.risk_id
            if rid in grounded_ids:
                evidence, confidence = grounded[rid]
                all_matches.append(
                    build_risk_match(
                        candidate,
                        taxonomy=index.get_taxonomy(rid),
                        accepted_by=accepted_by,
                        grounding_confidence=confidence,
                        evidence=evidence,
                        use_cross_encoder=retrieval.use_cross_encoder,
                    )
                )
            else:
                all_filtered.append(
                    FilteredCandidate(
                        risk_id=rid,
                        risk_name=candidate.risk_name,
                        taxonomy=index.get_taxonomy(rid),
                        cross_encoder_score=(
                            candidate.cross_encoder_score if candidate.rerank_source is not None else None
                        ),
                        rrf_score=candidate.rrf_score,
                        bm25_rank=candidate.bm25_rank,
                        accepted_by=accepted_by,
                        chunk_index=cr.chunk_index,
                    )
                )

    grounding_filtered = total_candidates - total_grounded
    return all_matches, all_filtered, grounding_filtered


def _variant_evidence_key(e: EvidenceSpan) -> tuple:
    """Total-order key picking the evidence span variants ground against."""
    return (-e.cross_encoder_score, e.chunk_index, e.text, _tiebreak_key(e))


def _variant_context_span(evidence: list[EvidenceSpan]) -> EvidenceSpan | None:
    """Pick the best attributed evidence span (chunk_index not None) to ground variants against."""
    attributed = [e for e in evidence if e.chunk_index is not None]
    if not attributed:
        return None
    return min(attributed, key=_variant_evidence_key)


def _assert_no_synthetic_parents(merged, variant_map, *, check: bool) -> None:
    """Raise PipelineInvariantError if any collapsed synthetic parent reaches the output."""
    if not variant_map or not check:
        return
    parent_ids = set(variant_map)
    leaked = [m.risk_id for m in merged if m.risk_id in parent_ids]
    if leaked:
        raise PipelineInvariantError(f"Synthetic parent risk ids reached the output: {sorted(set(leaked))}")


def _ground_variants_one(
    parent_match,
    chunks,
    variant_map,
    client,
    model,
    records,
    chunk_contexts=None,
    chunk_context_indices=None,
) -> tuple[RiskMatch, dict, bool]:
    """Run variant-selective grounding for a single parent-level match."""
    parent_id = parent_match.risk_id
    variants = variant_map.get(parent_id, [])
    best_ev = _variant_context_span(parent_match.evidence) if variants else None
    if best_ev is None:
        return parent_match, {}, False

    ci = cast(int, best_ev.chunk_index)
    chunk = chunks[ci]
    grounded = ground_variants(
        chunk_text=_stage_context(chunk_contexts, ci, chunks),
        parent_id=parent_id,
        parent_name=parent_match.risk_name,
        parent_description=parent_match.risk_description,
        variants=variants,
        client=client,
        model=model,
        document=best_ev.document,
        chunk_index=ci,
        page=getattr(chunk, "page", None),
        section=getattr(chunk, "section", None),
        records=records,
        source_windows=_resolve_source_windows(chunk_context_indices, ci, chunks),
    )
    return parent_match, grounded, True


def _variant_stub(variant_id, variant_info, parent_match):
    """Build the candidate a grounded variant stands in for at match time."""
    stub = ScoredCandidate(
        risk_id=variant_id,
        risk_name=variant_info["name"],
        risk_description=variant_info["description"],
        bm25_rank=parent_match.scores.bm25_rank,
        embedding_distance=parent_match.scores.embedding_distance,
        rrf_score=parent_match.scores.rrf_score,
    )
    parent_source = parent_match.confidence_source
    parent_score = parent_match.scores.cross_encoder_score
    if parent_score is None:
        return stub
    return stub.model_copy(
        update={
            "cross_encoder_score": parent_score,
            "rerank_source": parent_source if parent_source in RERANKER_CONFIDENCE_SOURCES else None,
        }
    )


class _ParentOutcome:
    """Aggregate one parent group's variant grounding across chunk matches."""

    def __init__(self) -> None:
        self.grounded_variant_ids: list[str] = []
        self.attempted = False

    def record(self, grounded: dict, attempted: bool) -> None:
        if grounded:
            self.grounded_variant_ids.extend(grounded)
        if attempted:
            self.attempted = True

    @property
    def removed_reason(self) -> Literal["no_variant_grounded", "no_parent_evidence"] | None:
        if self.grounded_variant_ids:
            return None
        return "no_variant_grounded" if self.attempted else "no_parent_evidence"


def _variant_info(variants, variant_id):
    for v in variants:
        if v["risk_id"] == variant_id:
            return v
    return None


def _removed_group_records(
    outcomes: dict[str, _ParentOutcome], variant_map, stage: Literal["grounding", "expansion"]
) -> list[RemovedVariantGroup]:
    removed: list[RemovedVariantGroup] = []
    for parent_id in sorted(outcomes):
        reason = outcomes[parent_id].removed_reason
        if reason is None:
            continue
        variants = variant_map[parent_id]
        attempted = [v["risk_id"] for v in variants] if reason == "no_variant_grounded" else []
        removed.append(
            RemovedVariantGroup(
                parent_id=parent_id,
                stage=stage,
                reason=reason,
                attempted_variant_ids=attempted,
            )
        )
    return removed


def _reconcile_removed_groups(
    removed: list[RemovedVariantGroup], merged: list[RiskMatch], variant_map
) -> list[RemovedVariantGroup]:
    """Drop removal records whose member variants survived in the final merged output."""
    if not removed:
        return removed
    output_ids = {m.risk_id for m in merged}
    kept = [r for r in removed if not ({v["risk_id"] for v in variant_map.get(r.parent_id, [])} & output_ids)]
    dropped = len(removed) - len(kept)
    if dropped:
        logger.info("Removed-variant records reconciled against output: %d dropped (re-entered via expansion)", dropped)
    return kept


def _run_variant_grounding(
    grounded_matches,
    chunks,
    variant_map,
    client,
    config,
    call_collector,
    chunk_contexts=None,
    chunk_context_indices=None,
    max_workers=4,
    *,
    stage: Literal["grounding", "expansion"],
) -> tuple[list[RiskMatch], list[RemovedVariantGroup]]:
    parent_matches = []
    non_parent_matches = []
    for m in grounded_matches:
        if m.risk_id in variant_map:
            parent_matches.append(m)
        else:
            non_parent_matches.append(m)

    if not parent_matches:
        return grounded_matches, []

    logger.info(
        "Variant grounding: %d parent matches (%d non-parent matches kept as-is)",
        len(parent_matches),
        len(non_parent_matches),
    )

    variant_matches: list[RiskMatch] = []
    outcomes: dict[str, _ParentOutcome] = {}

    def _variant_task(pm, records):
        return _ground_variants_one(
            pm, chunks, variant_map, client, config.model, records, chunk_contexts, chunk_context_indices
        )

    for parent_match, grounded, attempted in parallel_map_with_calls(
        parent_matches,
        _variant_task,
        max_workers=max_workers,
        call_collector=call_collector,
        counts=_counts_variant,
    ):
        outcomes.setdefault(parent_match.risk_id, _ParentOutcome()).record(grounded, attempted)
        for vid, (evidence, confidence) in grounded.items():
            vinfo = _variant_info(variant_map[parent_match.risk_id], vid)
            if not vinfo:
                continue
            stub = _variant_stub(vid, vinfo, parent_match)
            variant_matches.append(
                build_risk_match(
                    stub,
                    taxonomy=vinfo.get("taxonomy", ""),
                    accepted_by=parent_match.accepted_by,
                    grounding_confidence=confidence,
                    evidence=evidence,
                    scores_override=parent_match.scores.model_copy(deep=True),
                    use_cross_encoder=parent_match.confidence_source in CONFIDENCE_FOLLOWS_MEASUREMENT,
                ).model_copy(update={"scores_inherited_from": parent_match.risk_id})
            )

    removed = _removed_group_records(outcomes, variant_map, stage)
    return non_parent_matches + variant_matches, removed


def _judge_contexts(chunks, retrieval, chunk_contexts, judge_tasks):
    """Build judge-only contexts when judge_context_tokens > 0; otherwise reuse grounding contexts."""
    if retrieval.judge_context_tokens > 0:
        indexes = {i for i, _cr in judge_tasks}
        return build_chunk_contexts(chunks, max_context_tokens=retrieval.judge_context_tokens, only=indexes)
    return chunk_contexts


def _apply_judged_borderline(cr: ChunkResult, judged: list[ScoredCandidate], label: str) -> ChunkResult:
    stamped = [c.model_copy(update={"accepted_by": label}) for c in judged]
    return dataclasses.replace(cr, borderline_judged=stamped, accepted=[*cr.accepted, *stamped])


def _apply_judge_updates(
    chunk_results: list[ChunkResult],
    updates: list[tuple[int, list[ScoredCandidate]]],
    label: str,
) -> list[ChunkResult]:
    updated = list(chunk_results)
    for idx, judged in updates:
        updated[idx] = _apply_judged_borderline(updated[idx], judged, label)
    return updated


def _borderline_tasks(chunk_results: list[ChunkResult]) -> list[tuple[int, ChunkResult]]:
    return [(i, cr) for i, cr in enumerate(chunk_results) if cr.borderline]


def _judge_borderline_with_llm(
    judge_tasks, chunks, client, config, retrieval, call_collector, chunk_contexts
) -> list[tuple[int, list[ScoredCandidate]]]:
    judge_contexts = _judge_contexts(chunks, retrieval, chunk_contexts, judge_tasks)

    def _judge_task(task, records):
        i, cr = task
        return _judge_one(
            i,
            cr,
            client,
            config.model,
            records,
            retrieval.judge_prompt,
            retrieval.grounding_batch_size,
            judge_contexts[i] if judge_contexts else "",
        )

    return parallel_map_with_calls(
        judge_tasks,
        _judge_task,
        max_workers=config.max_concurrent,
        call_collector=call_collector,
        counts=_counts_judge,
    )


def _run_judge(
    chunk_results,
    chunks,
    client,
    config,
    retrieval,
    call_collector,
    plan: RunPlan | None = None,
    chunk_contexts=None,
) -> list[ChunkResult]:
    plan = plan or resolve_plan(retrieval, prefilter=False, explicit=frozenset())
    judge_tasks = _borderline_tasks(chunk_results)
    logger.info("Judge: %d chunks with borderline candidates (judge=%s)", len(judge_tasks), plan.judge)
    if not judge_tasks:
        return list(chunk_results)
    if plan.judge == "auto_promote":
        return _apply_judge_updates(chunk_results, [(i, cr.borderline) for i, cr in judge_tasks], "auto_promoted")
    if plan.judge == "llm":
        judged = _judge_borderline_with_llm(
            judge_tasks, chunks, client, config, retrieval, call_collector, chunk_contexts
        )
        return _apply_judge_updates(chunk_results, judged, "llm_judge")
    return list(chunk_results)


def _build_chunk_risk_map(chunk_results, all_matches, plan: RunPlan):
    chunk_risk_ids: dict[int, list[str]] = {}
    if not plan.grounding:
        for cr in chunk_results:
            for candidate in cr.accepted:
                chunk_risk_ids.setdefault(cr.chunk_index, []).append(candidate.risk_id)
    else:
        for m in all_matches:
            for ev in m.evidence:
                if ev.chunk_index is None:
                    continue
                chunk_risk_ids.setdefault(ev.chunk_index, []).append(m.risk_id)
    return chunk_risk_ids


def _build_found_risk_chunks(merged, chunk_results) -> dict[str, set[int]]:
    """Map each found risk id to the chunks that show it.

    Sources are the accepted retrieval candidates and the merged grounding
    evidence; both tell the expansion grouper where a found risk lives.
    """
    found_risk_chunks: dict[str, set[int]] = {}
    for cr in chunk_results:
        for candidate in cr.accepted:
            cid = candidate.risk_id.split(" ")[0].strip()
            found_risk_chunks.setdefault(cid, set()).add(cr.chunk_index)
    for m in merged:
        for ev in m.evidence:
            if ev.chunk_index is None:
                continue
            found_risk_chunks.setdefault(m.risk_id, set()).add(ev.chunk_index)
    return found_risk_chunks


def _ground_expansion_group(group, chunks, documents, client, config, records, system_scope=None):
    """Ground one expansion group once against the group's chunk set."""
    return ground_risk_group(
        chunks=chunks,
        chunk_indices=group.chunk_indices,
        risks=list(group.risk_lookup.values()),
        client=client,
        model=config.model,
        document=str(documents[0]) if documents else "",
        records=records,
        system_scope=system_scope,
    )


def _ground_expansion_group_multi(group, chunks, documents, client, config, records, passes, system_scope=None):
    """Ground one group across several passes; the first pass wins per risk id.

    A risk grounded by an earlier pass keeps its evidence and confidence even
    when a later pass grounds it differently.
    """
    merged_results: dict[str, tuple[list[EvidenceSpan], str]] = {}
    for _ in range(passes):
        grounded = _ground_expansion_group(group, chunks, documents, client, config, records, system_scope)
        for rid, (evidence, confidence) in grounded.items():
            if rid not in merged_results:
                merged_results[rid] = (evidence, confidence)
    return merged_results


def _build_expansion_matches(grounded, index, risk_lookup) -> list[RiskMatch]:
    """Convert one group's grounded risks into expansion matches (null confidence)."""
    matches = []
    for rid, (evidence, confidence) in grounded.items():
        info = risk_lookup.get(rid, {})
        stub = ScoredCandidate(
            risk_id=rid,
            risk_name=info.get("name", ""),
            risk_description=info.get("description", ""),
        )
        matches.append(
            build_risk_match(
                stub,
                taxonomy=index.get_taxonomy(rid),
                accepted_by="expansion",
                grounding_confidence=confidence,
                evidence=evidence,
            )
        )
    return matches


def _ground_expansion_groups(
    groups,
    chunks,
    documents,
    index,
    client,
    config,
    max_workers,
    call_collector,
    expansion_passes,
    risk_lookup,
    system_scope=None,
) -> tuple[list[RiskMatch], int]:
    """Ground all expansion groups concurrently.

    With one pass each group grounds directly; with several, the per-group
    first-wins union runs inside the worker before any match is built.
    Returns the expansion matches and the grounded-risk count.
    """

    def _group_task(group, records):
        if expansion_passes > 1:
            return _ground_expansion_group_multi(
                group,
                chunks,
                documents,
                client,
                config,
                records,
                expansion_passes,
                system_scope,
            )
        return _ground_expansion_group(group, chunks, documents, client, config, records, system_scope)

    expansion_matches: list[RiskMatch] = []
    expanded_grounded = 0
    for grounded in parallel_map_with_calls(
        groups,
        _group_task,
        max_workers=max_workers,
        call_collector=call_collector,
        counts=_counts_expansion,
    ):
        expanded_grounded += len(grounded)
        expansion_matches.extend(_build_expansion_matches(grounded, index, risk_lookup))
    return expansion_matches, expanded_grounded


def _index_risk_catalog(risks) -> tuple[dict[str, dict[str, str | None]], dict[str, str]]:
    """Build ``risk_lookup`` and ``risk_to_parent`` maps from a risk catalog."""
    risk_lookup: dict[str, dict[str, str | None]] = {}
    risk_to_parent: dict[str, str] = {}
    for r in risks:
        risk_lookup[r.id] = {
            "name": r.name or "",
            "description": r.description or "",
            "risk_type": getattr(r, "risk_type", None) or None,
        }
        parent = getattr(r, "isPartOf", "") or ""
        if parent:
            risk_to_parent[r.id] = parent
    return risk_lookup, risk_to_parent


def _expand_siblings(risks, merged, chunk_results, chunks, stats, dropped_ids: set[str] | None = None) -> tuple:
    """Prepare sibling-expansion candidates and their grounding groups."""
    from asago_policy_mapper.extract.expand import (
        build_expansion_graph,
        expand_with_siblings,
        group_for_grounding,
    )

    risk_lookup, risk_to_parent = _index_risk_catalog(risks)
    expansion_graph = build_expansion_graph(risks)
    expanded = expand_with_siblings({m.risk_id for m in merged}, expansion_graph, risk_lookup)
    stats["expanded_candidates"] = len(expanded)
    if dropped_ids:
        stats["prefilter_reentered"] = len({er.risk_id for er in expanded} & dropped_ids)
    if not expanded:
        return expanded, [], risk_lookup

    groups = group_for_grounding(
        expanded,
        _build_found_risk_chunks(merged, chunk_results),
        risk_to_parent,
        len(chunks),
    )
    stats["expansion_groups"] = len(groups)
    return expanded, groups, risk_lookup


def _record_reentry_grounded(stats: dict, dropped_ids: set[str], expansion_matches: list[RiskMatch]) -> None:
    if dropped_ids:
        stats["prefilter_reentered_grounded"] = len({m.risk_id for m in expansion_matches} & dropped_ids)


def _run_expansion(
    risks,
    merged,
    chunk_results,
    chunks,
    documents,
    index,
    client,
    config,
    max_workers,
    call_collector,
    expansion_passes: int = 1,
    variant_map: dict | None = None,
    chunk_contexts=None,
    prefilter_drops: list[FilteredCandidate] | None = None,
    chunk_context_indices=None,
    system_scope=None,
) -> tuple[list[RiskMatch], dict, list[RemovedVariantGroup]]:
    stats = {"expanded_candidates": 0, "expanded_grounded": 0, "expansion_groups": 0}
    dropped_ids, parent_members = _prefilter_dropped_catalog(prefilter_drops or (), variant_map)
    expanded, groups, risk_lookup = _expand_siblings(
        risks, merged, chunk_results, chunks, stats, dropped_ids=dropped_ids or None
    )
    _record_reentry_parents(stats, parent_members, expanded)
    if not expanded:
        _record_reentry_grounded(stats, dropped_ids, [])
        return merged, stats, []

    logger.info(
        "Expansion: %d sibling candidates in %d groups (%d passes)",
        stats["expanded_candidates"],
        stats["expansion_groups"],
        expansion_passes,
    )

    expansion_matches, stats["expanded_grounded"] = _ground_expansion_groups(
        groups,
        chunks,
        documents,
        index,
        client,
        config,
        max_workers,
        call_collector,
        expansion_passes,
        risk_lookup,
        system_scope,
    )
    _record_reentry_grounded(stats, dropped_ids, expansion_matches)

    removed: list[RemovedVariantGroup] = []
    if expansion_matches and variant_map:
        expansion_matches, removed = _run_variant_grounding(
            expansion_matches,
            chunks,
            variant_map,
            client,
            config,
            call_collector,
            chunk_contexts=chunk_contexts,
            chunk_context_indices=chunk_context_indices,
            max_workers=max_workers,
            stage="expansion",
        )

    if expansion_matches:
        merged = merge_matches(merged + expansion_matches)

    return merged, stats, removed


_CAUSAL_FIELDS = ("threat", "threat_source", "vulnerability", "consequence", "impact")


def _run_causal_synthesis(merged, chunks, client, config, max_workers, call_collector) -> list[RiskMatch]:
    chunk_texts = {i: chunks[i].text for i in range(len(chunks))}

    def _synthesize_one(risk_match, records):
        return risk_match.risk_id, synthesize_causal_chain_with_status(
            risk_match=risk_match,
            chunk_texts=chunk_texts,
            client=client,
            model=config.model,
            records=records,
        )

    logger.info("Causal synthesis: %d risks", len(merged))
    outcomes: dict[str, CausalSynthesisResult] = dict(
        parallel_map_with_calls(
            merged,
            _synthesize_one,
            max_workers=max_workers,
            call_collector=call_collector,
            counts=_counts_causal,
        )
    )
    updated: list[RiskMatch] = []
    for m in merged:
        outcome = outcomes[m.risk_id]
        patch: dict[str, Any] = {"causal_status": outcome.status}
        chain = outcome.chain
        if chain:
            marks: dict[str, CausalProvenanceValue] = {}
            for field in _CAUSAL_FIELDS:
                value = getattr(chain, field) or None
                if value is not None:
                    patch[field] = value
                    marks[field] = {"source": "generated"}
            if marks:
                patch["causal_provenance"] = {**m.causal_provenance, **marks}
        updated.append(m.model_copy(update=patch))
    return updated


def _build_risk_index(risks, retrieval) -> RiskIndex:
    """Build the retrieval index over the risk catalog with the configured encoders."""
    return RiskIndex(
        risks,
        bi_encoder_model=retrieval.bi_encoder_model,
        cross_encoder_model=retrieval.effective_cross_encoder_model,
        colbert_model=retrieval.colbert_model,
        query_instruction=retrieval.query_instruction,
        cross_encoder_type=retrieval.cross_encoder_type,
        bi_encoder_api_key=retrieval.bi_encoder_api_key,
        bi_encoder_model_name=retrieval.bi_encoder_model_name,
        cross_encoder_model_name=retrieval.cross_encoder_model_name,
    )


def _run_query_gen(chunks, client, config, call_collector, max_workers, timing) -> tuple[list, set[int]]:
    """Generate search queries per section group for query-gen retrieval.

    Returns the generated queries and the chunk indices that got no query
    and fall back to per-chunk retrieval.
    """
    with timed(timing, "query_gen_ms"):
        groups = group_chunks(chunks)
        # Query-gen records are unnumbered (querygen-<chunk>) and
        # generate_queries appends them on the calling thread after its
        # group-order sort, so the run's collector takes them directly.
        qg_result = generate_queries(
            chunks,
            groups,
            client,
            config.model,
            records=call_collector,
            max_workers=max_workers,
            return_fallbacks=True,
        )
        assert isinstance(qg_result, tuple)
        query_results, fallback_list = qg_result
        fallback_chunk_indices = set(fallback_list)
        logger.info(
            "Query generation: %d queries from %d groups, %d fallback chunks",
            len(query_results),
            len(groups),
            len(fallback_chunk_indices),
        )
    return query_results, fallback_chunk_indices


def _merge_query_candidates(chunk_results, chunks, qr, candidates):
    """Add a query's candidates (stamped query_gen) to every chunk the query covers."""
    stamped = [c.model_copy(update={"accepted_by": "query_gen"}) for c in candidates]
    for ci in qr.chunk_indices:
        chunk = chunks[ci]
        if chunk_results[ci] is not None:
            existing_ids = {c.risk_id for c in chunk_results[ci].accepted}
            for c in stamped:
                if c.risk_id not in existing_ids:
                    chunk_results[ci].accepted.append(c)
                    existing_ids.add(c.risk_id)
        else:
            chunk_results[ci] = ChunkResult(
                chunk_index=ci,
                source=chunk.source,
                page=chunk.page,
                section=chunk.section,
                accepted=list(stamped),
                borderline=[],
                borderline_judged=[],
                stats={
                    "candidates_retrieved": len(stamped),
                    "auto_accepted": len(stamped),
                    "borderline": 0,
                    "discarded": 0,
                    "bm25_rescued": 0,
                },
            )


@dataclass(frozen=True)
class _RunContext:
    """Shared read-only state and collectors passed through pipeline stages."""

    chunks: list
    chunk_contexts: list[str]
    chunk_context_indices: list[list[int]]
    documents: list[Path]
    index: RiskIndex
    client: Any
    config: LLMConfig
    retrieval: RetrievalConfig
    plan: RunPlan
    call_collector: list[LLMCallRecord]
    timing: dict[str, float]
    system_scope: SystemScope


def _retrieve_chunk_result(chunks, i, index, retrieval, plan: RunPlan) -> ChunkResult:
    """Run per-chunk hybrid retrieval with the pipeline's retrieval settings."""
    floor = retrieval.rrf_min_score if plan.rerank == "none" else 0.0
    return retrieve_chunk(
        chunks,
        i,
        index,
        top_n_accept=retrieval.top_n_accept,
        top_n_judge=retrieval.top_n_judge,
        min_score_floor=retrieval.min_score_floor,
        bm25_rescue_rank=retrieval.bm25_rescue_rank,
        use_cross_encoder=retrieval.use_cross_encoder,
        rrf_min_score=floor,
        threshold_high=retrieval.threshold_high,
        threshold_low=retrieval.threshold_low,
    )


def _run_retrieval(ctx: _RunContext, query_results, fallback_chunk_indices) -> list[ChunkResult]:
    """Retrieve candidates per chunk: query-gen queries first, then per-chunk fallback."""
    with timed(ctx.timing, "retrieve_ms"):
        chunk_results: list[ChunkResult] = [None] * len(ctx.chunks)  # type: ignore[list-item]

        if ctx.plan.candidate_source == "query_gen":
            for qr in query_results:
                candidates = ctx.index.hybrid_search(
                    qr.query,
                    top_k=50,
                    bm25_rescue_rank=ctx.retrieval.bm25_rescue_rank,
                    rrf_min_score=ctx.retrieval.rrf_min_score or 0.015,
                    rerank=False,
                )
                _merge_query_candidates(chunk_results, ctx.chunks, qr, candidates)

            chunk_results = _cap_accepted_candidates(chunk_results, _QUERY_GEN_MAX_CANDIDATES)

            retrieval_indices = fallback_chunk_indices | {i for i in range(len(ctx.chunks)) if chunk_results[i] is None}
            for i in sorted(retrieval_indices):
                chunk_results[i] = _retrieve_chunk_result(ctx.chunks, i, ctx.index, ctx.retrieval, ctx.plan)
        else:
            for i in range(len(ctx.chunks)):
                chunk_results[i] = _retrieve_chunk_result(ctx.chunks, i, ctx.index, ctx.retrieval, ctx.plan)

    return chunk_results


def _build_chunk_summaries(
    chunk_results, chunks, chunk_risk_ids: dict[int, list[str]] | None = None
) -> list[ChunkSummary]:
    """Summarize per-chunk retrieval counters and accepted risk ids for the ExtractionResult."""
    risk_map = chunk_risk_ids or {}
    return [
        ChunkSummary(
            index=cr.chunk_index,
            source=cr.source,
            page=cr.page,
            section=cr.section,
            text_preview=chunks[cr.chunk_index].text[:200],
            candidates_retrieved=cr.stats.get("candidates_retrieved", 0),
            auto_accepted=cr.stats.get("auto_accepted", 0),
            borderline=cr.stats.get("borderline", 0),
            discarded=cr.stats.get("discarded", 0),
            bm25_rescued=cr.stats.get("bm25_rescued", 0),
            rerank_unscored=cr.stats.get("rerank_unscored", 0),
            accepted_risk_ids=sorted(set(risk_map.get(cr.chunk_index, []))),
        )
        for cr in chunk_results
    ]


def _run_matches_stage(chunk_results, ctx: _RunContext) -> tuple[list[RiskMatch], list[FilteredCandidate], int]:
    """Ground accepted candidates, or collect them ungrounded when grounding is disabled."""
    if not ctx.plan.grounding or ctx.client is None:
        all_matches = _collect_ungrounded(chunk_results, ctx.index, ctx.retrieval)
        all_filtered: list[FilteredCandidate] = []
        ctx.timing["grounding_ms"] = 0.0
        grounding_filtered = 0
    else:
        with timed(ctx.timing, "grounding_ms"):
            all_matches, all_filtered, grounding_filtered = _run_grounding(
                chunk_results,
                ctx.chunks,
                ctx.client,
                ctx.config,
                ctx.retrieval,
                ctx.index,
                ctx.call_collector,
                grounding_passes=ctx.retrieval.grounding_passes,
                grounding_batch_size=ctx.retrieval.grounding_batch_size,
                chunk_contexts=ctx.chunk_contexts,
                chunk_context_indices=ctx.chunk_context_indices,
                system_scope=ctx.system_scope.scope,
            )
    return all_matches, all_filtered, grounding_filtered


def _build_retrieval_stats(
    chunk_results, chunks, timing, grounding_filtered, plan: RunPlan, prefilter_dropped: int | None = None
) -> RetrievalStats:
    """Aggregate per-chunk counters into the run's retrieval stats."""
    auto_promote = plan.judge != "llm"
    judged = sum(len(cr.borderline_judged) for cr in chunk_results)
    return RetrievalStats(
        total_chunks=len(chunks),
        total_candidates_retrieved=sum(cr.stats.get("candidates_retrieved", 0) for cr in chunk_results),
        auto_accepted=sum(cr.stats.get("auto_accepted", 0) for cr in chunk_results),
        llm_judged=0 if auto_promote else judged,
        auto_promoted=judged if auto_promote else 0,
        grounding_filtered=grounding_filtered,
        prefilter_dropped=prefilter_dropped,
        timing_ms=timing,
    )


def _run_plan_metadata(retrieval, plan: RunPlan | None, prefilter) -> dict:
    """Record requested settings alongside the effective RunPlan and warnings."""
    if plan is None:
        plan = resolve_plan(retrieval, prefilter=prefilter is not None, explicit=frozenset())
    return {
        "requested": retrieval.to_metadata(),
        "effective": asdict(plan),
        "warnings": list(plan.warnings),
    }


def _empty_result_metadata(retrieval, prefilter, plan: RunPlan | None) -> dict:
    """Metadata for short-circuited empty-document / no-risk runs."""
    return {"run_plan": _run_plan_metadata(retrieval, plan, prefilter)}


def _build_result_metadata(
    config,
    retrieval,
    expansion_stats,
    query_results,
    fallback_chunk_indices,
    client=None,
    prefilter=None,
    plan: RunPlan | None = None,
    system_scope: SystemScope | None = None,
) -> dict:
    """Assemble the run metadata recorded alongside the extraction result."""
    if plan is None:
        plan = resolve_plan(retrieval, prefilter=prefilter is not None, explicit=frozenset())
    metadata = {
        "model": config.model,
        **({"service_tier": config.service_tier} if config.service_tier is not None else {}),
        **retrieval.to_metadata(),
        "run_plan": _run_plan_metadata(retrieval, plan, prefilter),
        "expansion_stats": expansion_stats,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if system_scope is not None:
        metadata["system_scope"] = system_scope.model_dump()
    if plan.prefilter and prefilter is not None:
        metadata["prefilter"] = prefilter_metadata(prefilter)
    mode = getattr(client, "mode", None)
    if isinstance(mode, StructuredOutputMode):
        metadata["structured_output_mode"] = mode.value
    if plan.candidate_source == "query_gen":
        metadata["query_gen_queries"] = [
            {"query": qr.query, "chunk_indices": qr.chunk_indices, "section": qr.section} for qr in query_results
        ]
        metadata["query_gen_fallback_chunks"] = sorted(fallback_chunk_indices)
    return metadata


_EMPTY_EXPANSION_STATS = {"expanded_candidates": 0, "expanded_grounded": 0, "expansion_groups": 0}


def _run_variant_grounding_stage(all_matches, ctx: _RunContext) -> tuple[list[RiskMatch], list[RemovedVariantGroup]]:
    """Variant-ground grounded matches when variants and a client are present."""
    if ctx.index.variant_map and ctx.plan.grounding and ctx.client is not None:
        with timed(ctx.timing, "variant_grounding_ms"):
            return _run_variant_grounding(
                all_matches,
                ctx.chunks,
                ctx.index.variant_map,
                ctx.client,
                ctx.config,
                ctx.call_collector,
                chunk_contexts=ctx.chunk_contexts,
                chunk_context_indices=ctx.chunk_context_indices,
                max_workers=ctx.config.max_concurrent,
                stage="grounding",
            )
    return all_matches, []


def _run_expansion_stage(
    merged, risks, chunk_results, ctx: _RunContext, prefilter_drops=None
) -> tuple[list, dict, list[RemovedVariantGroup]]:
    """Expand to sibling risks and ground them; grounded runs only."""
    if ctx.plan.expansion and ctx.client is not None:
        with timed(ctx.timing, "expansion_ms"):
            merged, expansion_stats, removed = _run_expansion(
                risks,
                merged,
                chunk_results,
                ctx.chunks,
                ctx.documents,
                ctx.index,
                ctx.client,
                ctx.config,
                ctx.config.max_concurrent,
                ctx.call_collector,
                expansion_passes=ctx.retrieval.expansion_passes,
                variant_map=ctx.index.variant_map if ctx.index.variant_map else None,
                chunk_contexts=ctx.chunk_contexts,
                prefilter_drops=prefilter_drops,
                chunk_context_indices=ctx.chunk_context_indices,
                system_scope=ctx.system_scope.scope,
            )
            return merged, expansion_stats, removed
    return merged, _EMPTY_EXPANSION_STATS.copy(), []


def _run_causal_synthesis_stage(merged, ctx: _RunContext) -> list[RiskMatch]:
    """Synthesize causal chains when planned and a client is present; otherwise stamp disabled status."""
    if ctx.plan.causal_synthesis and ctx.client is not None:
        with timed(ctx.timing, "causal_synthesis_ms"):
            return _run_causal_synthesis(
                merged,
                ctx.chunks,
                ctx.client,
                ctx.config,
                ctx.config.max_concurrent,
                ctx.call_collector,
            )
    if not ctx.plan.causal_synthesis:
        status = "disabled_no_grounding" if not ctx.plan.grounding else "disabled_synthesis_off"
    else:
        status = "disabled_no_client"
    return [m.model_copy(update={"causal_status": status}) for m in merged]


def _expand_chunk_variants(chunk_results, index) -> list[ChunkResult]:
    """Return chunk results with collapsed parent candidates expanded back to variants."""
    return [
        dataclasses.replace(
            cr,
            accepted=index.expand_variants(cr.accepted),
            borderline=index.expand_variants(cr.borderline),
        )
        for cr in chunk_results
    ]


def _parse_and_chunk(documents, ocr, retrieval, timing) -> tuple | None:
    """Parse documents and chunk them; returns (parsed, chunks, contexts, context_indices) or None."""
    with timed(timing, "parse_ms"):
        parsed = [parse_document(doc, ocr=ocr) for doc in documents]
        parsed = [p for p in parsed if p.content.strip()]
        if not parsed:
            logger.warning("All documents are empty after parsing")
            return None

    with timed(timing, "chunk_ms"):
        chunks = chunk_documents(parsed, max_tokens=retrieval.chunk_max_tokens)
        if not chunks:
            return None
        chunk_contexts = build_chunk_contexts(chunks)
        chunk_context_indices = build_chunk_context_indices(chunks)
    logger.info("Chunked %d document(s) into %d chunks", len(parsed), len(chunks))
    return parsed, chunks, chunk_contexts, chunk_context_indices


def _resolve_and_verify_plan(
    retrieval: RetrievalConfig, prefilter: GroundingPrefilter | None, plan: RunPlan | None, scope: ScopeRequest
) -> RunPlan:
    if prefilter is not None and retrieval.no_grounding:
        raise ValueError("prefilter requires grounding; it filters what grounding sees, so --no-grounding refuses it")
    validate_rrf_min_score(retrieval.rrf_min_score)
    derived = resolve_plan(retrieval, prefilter=prefilter is not None, explicit=frozenset(), scope=scope)
    if plan is None:
        return derived
    # Warnings depend on CLI-explicit flags and sit outside structural equality.
    if replace(plan, warnings=()) != replace(derived, warnings=()):
        raise ValueError(
            "the supplied run plan does not match the retrieval settings; "
            "pass the settings the plan was resolved from, or omit the plan and let the run resolve it"
        )
    return plan


def _prepare_extraction_inputs(
    documents: list[Path],
    ocr: bool,
    risks: list,
    retrieval: RetrievalConfig,
    timing: dict[str, float],
    *,
    plan: RunPlan,
    client,
    config: LLMConfig,
    call_collector: list[LLMCallRecord],
):
    prepared = _parse_and_chunk(documents, ocr, retrieval, timing)
    if prepared is None:
        return None
    _, chunks, chunk_contexts, chunk_context_indices = prepared
    with timed(timing, "scope_ms"):
        system_scope = resolve_scope(plan.scope, chunks, client, config.model, call_collector=call_collector)
    logger.info("System scope: %s (%s)", system_scope.scope, system_scope.source)
    filtered_risks = filter_risks_by_scope(risks, system_scope.scope)
    if len(filtered_risks) != len(risks):
        logger.info("Filtered %d agentic risks (system scope: general)", len(risks) - len(filtered_risks))
    with timed(timing, "index_ms"):
        if not filtered_risks:
            logger.error("No risks loaded from Nexus")
            return None
        index = _build_risk_index(filtered_risks, retrieval)
    return chunks, chunk_contexts, chunk_context_indices, filtered_risks, index, system_scope


def _run_retrieval_and_judge(ctx: _RunContext) -> tuple[list[ChunkResult], list, set[int]]:
    fallback_chunk_indices: set[int] = set()
    query_results: list = []
    if ctx.plan.candidate_source == "query_gen":
        query_results, fallback_chunk_indices = _run_query_gen(
            ctx.chunks, ctx.client, ctx.config, ctx.call_collector, ctx.config.max_concurrent, ctx.timing
        )

    chunk_results = _run_retrieval(ctx, query_results, fallback_chunk_indices)
    logger.info(
        "Retrieval complete: %d chunks, %d accepted candidates",
        len(ctx.chunks),
        sum(len(cr.accepted) for cr in chunk_results if cr is not None),
    )

    if ctx.index.variant_map and not ctx.plan.grounding:
        chunk_results = _expand_chunk_variants(chunk_results, ctx.index)

    with timed(ctx.timing, "judge_ms"):
        chunk_results = _run_judge(
            chunk_results,
            ctx.chunks,
            ctx.client,
            ctx.config,
            ctx.retrieval,
            ctx.call_collector,
            ctx.plan,
            chunk_contexts=ctx.chunk_contexts,
        )
    return chunk_results, query_results, fallback_chunk_indices


def _run_prefilter_if_active(
    chunk_results: list[ChunkResult],
    ctx: _RunContext,
    prefilter: GroundingPrefilter | None,
) -> tuple[list[ChunkResult], list[FilteredCandidate], list[DecisionCallRecord] | None, int | None]:
    if not (ctx.plan.prefilter and prefilter is not None):
        return chunk_results, [], None, None
    with timed(ctx.timing, "prefilter_ms"):
        grounding_inputs, prefilter_drops, decision_calls = run_prefilter_stage(
            chunk_results, ctx.chunk_contexts, prefilter, ctx.index, ctx.retrieval, ctx.chunks
        )
    return grounding_inputs, prefilter_drops, decision_calls, len(prefilter_drops)


def run_extraction(
    documents: list[Path],
    client,
    config: LLMConfig,
    risks: list,
    retrieval: RetrievalConfig | None = None,
    *,
    ocr: bool = False,
    prefilter: GroundingPrefilter | None = None,
    plan: RunPlan | None = None,
    scope: ScopeRequest | None = None,
) -> ExtractionResult:
    retrieval = retrieval or RetrievalConfig()
    if scope is None:
        scope = plan.scope if plan is not None else "auto"
    plan = _resolve_and_verify_plan(retrieval, prefilter, plan, scope)
    timing: dict[str, float] = {}

    call_collector: list[LLMCallRecord] = []
    inputs = _prepare_extraction_inputs(
        documents, ocr, risks, retrieval, timing, plan=plan, client=client, config=config, call_collector=call_collector
    )
    if inputs is None:
        return _empty_result(documents, _empty_result_metadata(retrieval, prefilter, plan))
    chunks, chunk_contexts, chunk_context_indices, risks, index, system_scope = inputs

    ctx = _RunContext(
        chunks=chunks,
        chunk_contexts=chunk_contexts,
        chunk_context_indices=chunk_context_indices,
        documents=documents,
        index=index,
        client=client,
        config=config,
        retrieval=retrieval,
        plan=plan,
        call_collector=call_collector,
        timing=timing,
        system_scope=system_scope,
    )
    chunk_results, query_results, fallback_chunk_indices = _run_retrieval_and_judge(ctx)
    grounding_inputs, prefilter_drops, decision_calls, prefilter_dropped = _run_prefilter_if_active(
        chunk_results, ctx, prefilter
    )

    all_matches, all_filtered, grounding_filtered = _run_matches_stage(grounding_inputs, ctx)
    all_filtered = prefilter_drops + all_filtered

    all_matches, removed_variant_groups = _run_variant_grounding_stage(all_matches, ctx)

    chunk_risk_ids = _build_chunk_risk_map(chunk_results, all_matches, plan)
    chunk_summaries = _build_chunk_summaries(chunk_results, chunks, chunk_risk_ids)

    with timed(timing, "merge_ms"):
        merged = merge_matches(all_matches)

    merged, expansion_stats, expansion_removed = _run_expansion_stage(
        merged, risks, chunk_results, ctx, prefilter_drops=prefilter_drops or None
    )
    removed_variant_groups.extend(expansion_removed)
    removed_variant_groups = _reconcile_removed_groups(removed_variant_groups, merged, index.variant_map)
    removed_variant_groups.sort(key=lambda r: (r.parent_id, r.stage))

    merged = _run_causal_synthesis_stage(merged, ctx)

    _assert_no_synthetic_parents(
        merged,
        index.variant_map,
        check=bool(index.variant_map and plan.grounding and client is not None),
    )

    total_stats = _build_retrieval_stats(
        chunk_results,
        chunks,
        timing,
        grounding_filtered,
        plan,
        prefilter_dropped=prefilter_dropped,
    )

    return ExtractionResult(
        risks=merged,
        source_documents=[str(d) for d in documents],
        retrieval_stats=total_stats,
        metadata=_build_result_metadata(
            config,
            retrieval,
            expansion_stats,
            query_results,
            fallback_chunk_indices,
            client,
            prefilter,
            plan,
            system_scope=system_scope,
        ),
        chunks=chunk_summaries,
        llm_calls=call_collector,
        grounding_filtered_candidates=all_filtered,
        decision_calls=decision_calls,
        removed_variant_groups=removed_variant_groups,
    )


def _empty_result(documents: list[Path], metadata: dict | None = None) -> ExtractionResult:
    return ExtractionResult(
        risks=[],
        source_documents=[str(d) for d in documents],
        retrieval_stats=RetrievalStats(
            total_chunks=0,
            total_candidates_retrieved=0,
            auto_accepted=0,
            llm_judged=0,
            grounding_filtered=0,
        ),
        metadata=metadata or {},
    )
