"""Pre-grounding candidate filter stage and expansion reentry accounting."""

from __future__ import annotations

import copy
import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from asago_policy_mapper.extract.models import (
    DecisionCallRecord,
    DecisionLog,
    FilteredCandidate,
)
from asago_policy_mapper.extract.retrieve import (
    ChunkResult,
    _stage_context,
    build_decision_items,
    determine_accepted_by,
)
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    AnswerBatch,
    Assessor,
    Decision,
    DecisionCase,
    DropThreshold,
    NoAnswer,
    ProbabilityAnswer,
    Question,
    RequestPreviewer,
    Rule,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroundingPrefilter:
    """Opt-in pre-grounding filter pairing a probability ``Assessor`` with a ``Rule``."""

    assessor: Assessor
    rule: Rule


def _prefilter_dropped_catalog(
    drops: Sequence[FilteredCandidate],
    variant_map: dict[str, list[dict[str, Any]]] | None,
) -> tuple[set[str], dict[str, list[str]]]:
    """Expand dropped synthetic parents to their member variant ids for reentry tracking."""
    dropped_ids: set[str] = set()
    parent_members: dict[str, list[str]] = {}
    for drop in drops:
        members = (variant_map or {}).get(drop.risk_id)
        if members:
            parent_members[drop.risk_id] = [m["risk_id"] for m in members]
            dropped_ids.update(parent_members[drop.risk_id])
        else:
            dropped_ids.add(drop.risk_id)
    return dropped_ids, parent_members


def _record_reentry_parents(stats: dict[str, Any], parent_members: dict[str, list[str]], expanded: Sequence) -> None:
    """Count dropped parents whose member variants expansion proposed again."""
    if not parent_members:
        return
    proposed = {er.risk_id for er in expanded}
    stats["prefilter_reentered_parents"] = sum(1 for members in parent_members.values() if proposed & set(members))


def _prefilter_cases(cr: ChunkResult, index) -> list[DecisionCase]:
    return [
        DecisionCase(
            risk_id=c.risk_id,
            name=c.risk_name,
            description=c.risk_description,
            is_variant_parent=c.risk_id in index.variant_map,
        )
        for c in cr.accepted
    ]


def _prefilter_requests(
    context: str,
    cases: list[DecisionCase],
    assessment: AnswerBatch,
    assessor: Assessor,
    question: Question,
) -> list[Any]:
    """Return the recorded request bodies (one per batch), or a synthesized preview list."""
    exchange = assessment.exchange
    if isinstance(exchange, dict) and isinstance(exchange.get("requests"), list):
        return copy.deepcopy(exchange["requests"])
    if isinstance(assessor, RequestPreviewer):
        body = dict(assessor.preview_request(question, context, cases))
    else:
        body = {
            "context": context,
            "items": [{"id": c.risk_id, "text": f"{c.name}: {c.description}"} for c in cases],
        }
    body["synthesized"] = True
    return [body]


def _prefilter_responses(assessment: AnswerBatch) -> list[Any] | None:
    """Return deep-copied batch response readouts when present and non-empty, else None."""
    exchange = assessment.exchange
    if isinstance(exchange, dict) and isinstance(exchange.get("responses"), list) and exchange["responses"]:
        return list(copy.deepcopy(exchange["responses"]))
    return None


def _prefilter_decision_log(
    decisions: list[Decision],
    assessment: AnswerBatch,
    rule: Rule,
    assessor_id: str,
) -> DecisionLog:
    return DecisionLog(
        question_id=GROUNDING_LIKELIHOOD_QUESTION_V1.question_id,
        question_version=GROUNDING_LIKELIHOOD_QUESTION_V1.version,
        prompt_name="prefilter",
        prompt_sha256="",
        assessor_id=assessor_id,
        rule_id=rule.rule_id,
        latency_ms=assessment.latency_ms,
        items=build_decision_items(decisions, assessment),
        unmatched_ids=list(assessment.unmatched_ids),
    )


def _prefilter_dropped_score(answers: Sequence) -> float | None:
    probabilities = [a.probability for a in answers if isinstance(a, ProbabilityAnswer)]
    return max(probabilities) if probabilities else None


def _prefilter_drop_record(
    candidate, decision: Decision, answers, taxonomy, chunk_index, accepted_by
) -> FilteredCandidate:
    return FilteredCandidate(
        risk_id=candidate.risk_id,
        risk_name=candidate.risk_name,
        taxonomy=taxonomy,
        cross_encoder_score=candidate.cross_encoder_score if candidate.rerank_source is not None else None,
        rrf_score=candidate.rrf_score,
        bm25_rank=candidate.bm25_rank,
        accepted_by=accepted_by,
        chunk_index=chunk_index,
        dropped_by="prefilter",
        score=_prefilter_dropped_score(answers),
        reason=decision.reason,
    )


def _assess_or_fail_open(
    prefilter: GroundingPrefilter,
    context: str,
    cases: list[DecisionCase],
    chunk_index: int,
) -> AnswerBatch:
    """Assess ``cases`` with ``prefilter.assessor``, failing open on errors."""
    meta = prefilter.assessor.meta
    try:
        return prefilter.assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, context, cases)
    except Exception as e:
        # Only expose exception text when the assessor honors boundary redaction; otherwise type-only.
        detail = (str(e) or type(e).__name__) if meta.redacts_escaping_exceptions else type(e).__name__
        logger.warning(
            "GroundingPrefilter assessor %s failed on chunk %s; keeping all candidates: %s: %s",
            meta.assessor_id,
            chunk_index,
            type(e).__name__,
            detail,
        )
        return AnswerBatch(
            answers={c.risk_id: (NoAnswer("error", detail),) for c in cases},
            unmatched_ids=(),
            latency_ms=0.0,
            exchange=None,
        )


def _keep_ids_for_chunk(accepted_ids: set[str], decisions: list[Decision]) -> set[str]:
    """Fail open on omitted cases; keep wins on conflicting decisions for one id."""
    decided_ids = {d.risk_id for d in decisions}
    return {d.risk_id for d in decisions if d.keep} | (accepted_ids - decided_ids)


def _partition_prefilter_candidates(
    cr: ChunkResult,
    decisions: list[Decision],
    assessment: AnswerBatch,
    index,
) -> tuple[ChunkResult, list[FilteredCandidate]]:
    decision_by_id = {d.risk_id: d for d in decisions}
    keep_ids = _keep_ids_for_chunk({c.risk_id for c in cr.accepted}, decisions)
    drops = [
        _prefilter_drop_record(
            candidate,
            decision_by_id[candidate.risk_id],
            assessment.answers.get(candidate.risk_id, ()),
            index.get_taxonomy(candidate.risk_id),
            cr.chunk_index,
            determine_accepted_by(candidate),
        )
        for candidate in cr.accepted
        if candidate.risk_id not in keep_ids
    ]
    filtered_copy = dataclasses.replace(
        cr,
        accepted=[c for c in cr.accepted if c.risk_id in keep_ids],
        stats=dict(cr.stats),
    )
    return filtered_copy, drops


def _prefilter_one_chunk(
    cr: ChunkResult,
    context: str,
    prefilter: GroundingPrefilter,
    index,
    retrieval,
) -> tuple[ChunkResult, list[FilteredCandidate], DecisionCallRecord]:
    """Assess and filter one chunk's accepted candidates; fails open on assessor errors."""
    cases = _prefilter_cases(cr, index)
    assessment = _assess_or_fail_open(prefilter, context, cases, cr.chunk_index)
    decisions = prefilter.rule.decide(cases, assessment)
    request_bodies = _prefilter_requests(
        context, cases, assessment, prefilter.assessor, GROUNDING_LIKELIHOOD_QUESTION_V1
    )
    call_record = DecisionCallRecord(
        stage="prefilter",
        chunk_index=cr.chunk_index,
        requests=request_bodies,
        responses=_prefilter_responses(assessment),
        decision=_prefilter_decision_log(decisions, assessment, prefilter.rule, prefilter.assessor.meta.assessor_id),
    )
    filtered_copy, drops = _partition_prefilter_candidates(cr, decisions, assessment, index)
    return filtered_copy, drops, call_record


def run_prefilter_stage(
    chunk_results: list[ChunkResult],
    chunk_contexts: Sequence[str],
    prefilter: GroundingPrefilter,
    index,
    retrieval,
    chunks: Sequence = (),
) -> tuple[list[ChunkResult], list[FilteredCandidate], list[DecisionCallRecord]]:
    """Filter accepted candidates per chunk before grounding, leaving originals untouched."""
    filtered_copies: list[ChunkResult] = []
    drops: list[FilteredCandidate] = []
    calls: list[DecisionCallRecord] = []
    for cr in chunk_results:
        if cr is None or not cr.accepted:
            filtered_copies.append(cr)
            continue
        context = _stage_context(chunk_contexts, cr.chunk_index, chunks)
        filtered_cr, chunk_drops, call = _prefilter_one_chunk(cr, context, prefilter, index, retrieval)
        filtered_copies.append(filtered_cr)
        drops.extend(chunk_drops)
        calls.append(call)
    return filtered_copies, drops, calls


def prefilter_metadata(prefilter: GroundingPrefilter) -> dict[str, Any]:
    """Build the ``metadata.prefilter`` block directly from ``AssessorMeta`` and ``Rule``."""
    meta = prefilter.assessor.meta
    rule = prefilter.rule
    return {
        "assessor_id": meta.assessor_id,
        "rule_id": rule.rule_id,
        "threshold": rule.threshold if isinstance(rule, DropThreshold) else None,
        "endpoint_host": None if meta.in_process else meta.endpoint_host,
        "sends_offsite": meta.sends_offsite,
        "fields_sent": list(meta.fields_sent),
    }
