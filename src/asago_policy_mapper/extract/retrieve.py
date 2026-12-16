from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import spacy

from asago_policy_mapper.assessors.llm_judge import LlmJudgeAssessor
from asago_policy_mapper.extract.calllog import next_call_number
from asago_policy_mapper.extract.models import DecisionItem, DecisionLog, LLMCallRecord, ScoredCandidate
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.screening import (
    RELEVANCE_QUESTION_V1,
    AnswerBatch,
    Assessor,
    Decision,
    DecisionCase,
    Keep,
    Question,
    Rule,
    answer_payloads,
)

logger = logging.getLogger(__name__)


def _counts_judge(record: LLMCallRecord) -> bool:
    """The ``judge-NNN`` predicate."""
    return record.stage == "judge"


_nlp = spacy.blank("en")
_nlp.add_pipe("sentencizer")


def _sent_tokenize(text: str) -> list[str]:
    if not text.strip():
        return []
    return [sent.text for sent in _nlp(text).sents]


def _try_expand_side(
    neighbor: Chunk,
    chunk_source: str,
    budget: int,
) -> tuple[bool, int]:
    """Tell whether one neighbor chunk fits the context budget.

    Returns (admitted, token_cost); a neighbor from another source or one
    that overflows the budget is not admitted (cost 0).
    """
    if neighbor.source != chunk_source:
        return False, 0
    t = len(neighbor.text.split())
    if t > budget:
        return False, 0
    return True, t


def _expand_neighbor_indices(
    chunks: list[Chunk],
    i: int,
    budget: int,
) -> tuple[list[int], list[int], int]:
    """Collect same-source neighbor indices around chunk i within the budget.

    Expands symmetrically (alternating before/after) until the token budget is
    spent or both sides hit a boundary (document edge, source change, or an
    over-budget neighbor). Returns (before_indices, after_indices, remaining
    budget); indices are ordered outward from i.
    """
    chunk = chunks[i]
    before_indices: list[int] = []
    after_indices: list[int] = []
    before_idx = i - 1
    after_idx = i + 1
    expand_before = True

    while budget > 0 and (before_idx >= 0 or after_idx < len(chunks)):
        if expand_before and before_idx >= 0:
            admitted, cost = _try_expand_side(chunks[before_idx], chunk.source, budget)
            if admitted:
                before_indices.insert(0, before_idx)
                budget -= cost
                before_idx -= 1
            else:
                before_idx = -1
        elif not expand_before and after_idx < len(chunks):
            admitted, cost = _try_expand_side(chunks[after_idx], chunk.source, budget)
            if admitted:
                after_indices.append(after_idx)
                budget -= cost
                after_idx += 1
            else:
                after_idx = len(chunks)
        expand_before = not expand_before

    return before_indices, after_indices, budget


def _join_context(chunks: list[Chunk], ordered: list[int]) -> str:
    """Join the chunk texts in order, inserting section headings at transitions."""
    parts: list[str] = []
    for pos, idx in enumerate(ordered):
        c = chunks[idx]
        if pos > 0:
            prev_c = chunks[ordered[pos - 1]]
            if c.section and c.section != prev_c.section:
                parts.append(f"## {c.section}")
        parts.append(c.text)
    return "\n\n".join(parts)


def build_chunk_context_indices(
    chunks: list[Chunk],
    max_context_tokens: int = 1024,
    only: set[int] | None = None,
) -> list[list[int]]:
    """Return, per chunk, the ordered chunk indices included in its enriched context."""
    indices: list[list[int]] = []
    for i, chunk in enumerate(chunks):
        if only is not None and i not in only:
            indices.append([])
            continue
        budget = max_context_tokens - len(chunk.text.split())
        before_indices, after_indices, _ = _expand_neighbor_indices(chunks, i, budget)
        indices.append(before_indices + [i] + after_indices)
    return indices


def build_chunk_contexts(
    chunks: list[Chunk],
    max_context_tokens: int = 1024,
    only: set[int] | None = None,
) -> list[str]:
    """Build enriched context text for each chunk by expanding to neighbors.

    ``only`` builds contexts for those chunk indexes alone (the others get
    empty strings); neighbors still resolve against the full chunk list.
    """
    return [_join_context(chunks, ordered) for ordered in build_chunk_context_indices(chunks, max_context_tokens, only)]


def build_padded_text(
    chunks: list[Chunk],
    chunk_index: int,
    context_sentences: int = 2,
    max_context_tokens: int = 0,
) -> str:
    """Build padded text from a chunk and its neighbors.

    Deprecated: use build_chunk_contexts() instead for consistent context
    across judge and grounding stages.
    """
    if max_context_tokens > 0:
        contexts = build_chunk_contexts(chunks, max_context_tokens)
        return contexts[chunk_index]

    chunk = chunks[chunk_index]
    source = chunk.source
    parts = []

    if chunk_index > 0:
        prev = chunks[chunk_index - 1]
        if prev.source == source:
            prev_sents = _sent_tokenize(prev.text)
            parts.extend(prev_sents[-context_sentences:])

    parts.append(chunk.text)

    if chunk_index < len(chunks) - 1:
        nxt = chunks[chunk_index + 1]
        if nxt.source == source:
            next_sents = _sent_tokenize(nxt.text)
            parts.extend(next_sents[:context_sentences])

    return " ".join(parts)


def _is_unscored(c: ScoredCandidate) -> bool:
    """True when the reranker left ``c`` unscored."""
    return c.rerank_unscored


def _split_unscored(
    candidates: list[ScoredCandidate],
) -> tuple[list[ScoredCandidate], list[ScoredCandidate]]:
    """Split candidates into scored and unscored lists."""
    scored: list[ScoredCandidate] = []
    unscored: list[ScoredCandidate] = []
    for c in candidates:
        if _is_unscored(c):
            unscored.append(c)
        else:
            scored.append(c)
    return scored, unscored


def _cap_unscored(
    unscored: list[ScoredCandidate], top_n_judge: int
) -> tuple[list[ScoredCandidate], list[ScoredCandidate]]:
    """Keep at most ``top_n_judge`` unscored riders for borderline judging; discard the rest."""
    if len(unscored) <= top_n_judge:
        return unscored, []
    return unscored[:top_n_judge], unscored[top_n_judge:]


def classify_by_threshold(
    candidates: list[ScoredCandidate],
    *,
    threshold_high: float,
    threshold_low: float = 0.15,
    bm25_rescue_rank: int = 0,
    top_n_judge: int = 5,
) -> tuple[list[ScoredCandidate], list[ScoredCandidate], list[ScoredCandidate]]:
    scored, unscored = _split_unscored(candidates)
    riders, over_cap = _cap_unscored(unscored, top_n_judge)
    accepted = []
    borderline = []
    discarded = list(over_cap)
    for c in scored:
        if c.cross_encoder_score >= threshold_high:
            accepted.append(c)
        elif c.cross_encoder_score >= threshold_low:
            borderline.append(c)
        elif _is_bm25_rescued(c, bm25_rescue_rank):
            borderline.append(c)
        else:
            discarded.append(c)
    borderline.extend(riders)
    return accepted, borderline, discarded


def _is_bm25_rescued(candidate: ScoredCandidate, bm25_rescue_rank: int) -> bool:
    return bm25_rescue_rank > 0 and 0 < candidate.bm25_rank <= bm25_rescue_rank


def _rank_bucket(
    rank: int,
    candidate: ScoredCandidate,
    *,
    top_n_accept: int,
    top_n_judge: int,
    min_score_floor: float,
    bm25_rescue_rank: int,
) -> str:
    if min_score_floor > 0 and candidate.cross_encoder_score < min_score_floor:
        return "borderline" if _is_bm25_rescued(candidate, bm25_rescue_rank) else "discarded"
    if rank < top_n_accept:
        return "accepted"
    if rank < top_n_accept + top_n_judge or _is_bm25_rescued(candidate, bm25_rescue_rank):
        return "borderline"
    return "discarded"


def classify_by_rank(
    candidates: list[ScoredCandidate],
    *,
    top_n_accept: int = 5,
    top_n_judge: int = 5,
    min_score_floor: float = 0.0,
    bm25_rescue_rank: int = 0,
) -> tuple[list[ScoredCandidate], list[ScoredCandidate], list[ScoredCandidate]]:
    scored, unscored = _split_unscored(candidates)
    riders, over_cap = _cap_unscored(unscored, top_n_judge)
    ranked = sorted(scored, key=lambda c: c.cross_encoder_score, reverse=True)
    buckets: dict[str, list[ScoredCandidate]] = {"accepted": [], "borderline": [], "discarded": list(over_cap)}
    for i, c in enumerate(ranked):
        bucket = _rank_bucket(
            i,
            c,
            top_n_accept=top_n_accept,
            top_n_judge=top_n_judge,
            min_score_floor=min_score_floor,
            bm25_rescue_rank=bm25_rescue_rank,
        )
        buckets[bucket].append(c)
    buckets["borderline"].extend(riders)
    return buckets["accepted"], buckets["borderline"], buckets["discarded"]


def classify_candidates(
    candidates: list[ScoredCandidate],
    *,
    top_n_accept: int = 5,
    top_n_judge: int = 5,
    min_score_floor: float = 0.0,
    bm25_rescue_rank: int = 0,
    threshold_high: float | None = None,
    threshold_low: float | None = None,
) -> tuple[list[ScoredCandidate], list[ScoredCandidate], list[ScoredCandidate]]:
    if threshold_high is not None:
        return classify_by_threshold(
            candidates,
            threshold_high=threshold_high,
            threshold_low=threshold_low if threshold_low is not None else 0.15,
            bm25_rescue_rank=bm25_rescue_rank,
            top_n_judge=top_n_judge,
        )
    return classify_by_rank(
        candidates,
        top_n_accept=top_n_accept,
        top_n_judge=top_n_judge,
        min_score_floor=min_score_floor,
        bm25_rescue_rank=bm25_rescue_rank,
    )


def _dump_entry(entry: object) -> object:
    """Return ``entry`` as plain data, calling ``model_dump`` if present."""
    dump = getattr(entry, "model_dump", None)
    return entry if dump is None else dump()


def _record_judge_call(
    records: list[LLMCallRecord],
    *,
    chunk_index: int,
    risk_ids: list[str],
    messages,
    verdicts,
    duration_ms: float,
    batch_accepted: int,
    batch_size: int,
    prompt_shortenings: list[dict] | tuple[dict, ...] = (),
    decision_log: DecisionLog | None = None,
) -> None:
    number = next_call_number(records, counts=_counts_judge)
    records.append(
        LLMCallRecord(
            call_id=f"judge-{number:03d}",
            stage="judge",
            chunk_index=chunk_index,
            risk_ids=risk_ids,
            messages=messages,
            response=[_dump_entry(v) for v in verdicts],
            duration_ms=duration_ms,
            result_summary=f"{batch_accepted}/{batch_size} accepted",
            prompt_shortenings=list(prompt_shortenings),
            decision=decision_log,
        )
    )


def _judge_batch(
    batch: list[ScoredCandidate],
    chunk_text: str,
    client,
    model: str,
    prompt_name: str,
) -> tuple[list[ScoredCandidate], list, list, float, list[dict], DecisionLog]:
    """Judge one batch through the assessor/rule seam."""
    cases = [DecisionCase(risk_id=c.risk_id, name=c.risk_name, description=c.risk_description) for c in batch]
    assessor = LlmJudgeAssessor(client, model, prompt_name)
    answers = assessor.assess(RELEVANCE_QUESTION_V1, chunk_text, cases)

    rule = Keep()
    decisions = rule.decide(cases, answers)
    kept_ids = {d.risk_id for d in decisions if d.keep}
    accepted = [c for c in batch if c.risk_id in kept_ids]

    exchange = answers.exchange or {}
    messages = exchange.get("messages", [])
    verdicts = list(exchange.get("response", []))
    shortenings = list(exchange.get("prompt_shortenings", []))

    decision_log = build_decision_log(answers, decisions, assessor, rule, messages)
    return accepted, messages, verdicts, answers.latency_ms, shortenings, decision_log


def build_decision_items(decisions: Sequence[Decision], answers: AnswerBatch) -> list[DecisionItem]:
    """Serialize screening decisions alongside their raw answer payloads."""
    return [
        DecisionItem(
            risk_id=d.risk_id,
            answers=answer_payloads(answers.answers.get(d.risk_id, ())),
            keep=d.keep,
            reason=d.reason,
        )
        for d in decisions
    ]


def build_decision_log(
    answers: AnswerBatch,
    decisions: Sequence[Decision],
    assessor: Assessor,
    rule: Rule,
    messages: list,
    question: Question | None = None,
) -> DecisionLog:
    """Assemble the seam's decision log for one assessed batch."""
    if question is None:
        question = RELEVANCE_QUESTION_V1
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    return DecisionLog(
        question_id=question.question_id,
        question_version=question.version,
        prompt_name=assessor.prompt_name,
        prompt_sha256=hashlib.sha256(system.encode()).hexdigest(),
        assessor_id=assessor.assessor_id,
        rule_id=rule.rule_id,
        latency_ms=answers.latency_ms,
        items=build_decision_items(decisions, answers),
        unmatched_ids=list(answers.unmatched_ids),
    )


def judge_borderline(
    candidates: list[ScoredCandidate],
    chunk_text: str,
    client,
    model: str,
    *,
    records: list[LLMCallRecord] | None = None,
    chunk_index: int = 0,
    prompt_name: str = "judge_risk",
    max_batch_size: int = 0,
) -> list[ScoredCandidate]:
    if not candidates:
        return []

    if max_batch_size > 0 and len(candidates) > max_batch_size:
        batches = [candidates[i : i + max_batch_size] for i in range(0, len(candidates), max_batch_size)]
    else:
        batches = [candidates]

    result: list[ScoredCandidate] = []

    for batch in batches:
        accepted, messages, verdicts, duration_ms, shortenings, decision_log = _judge_batch(
            batch, chunk_text, client, model, prompt_name
        )
        result.extend(accepted)

        if records is not None:
            _record_judge_call(
                records,
                chunk_index=chunk_index,
                risk_ids=[c.risk_id for c in batch],
                messages=messages,
                verdicts=verdicts,
                duration_ms=duration_ms,
                batch_accepted=len(accepted),
                batch_size=len(batch),
                prompt_shortenings=shortenings,
                decision_log=decision_log,
            )

    return result


@dataclass
class ChunkResult:
    chunk_index: int
    source: str
    page: int | None
    section: str | None
    accepted: list[ScoredCandidate]
    borderline: list[ScoredCandidate]
    borderline_judged: list[ScoredCandidate]
    stats: dict


class PipelineInvariantError(RuntimeError):
    """A pipeline stage received state that earlier stages guarantee impossible."""


def _count_bm25_rescued(borderline: list[ScoredCandidate], floor: float, bm25_rescue_rank: int) -> int:
    return sum(
        1
        for c in borderline
        if not _is_unscored(c) and c.cross_encoder_score < floor and _is_bm25_rescued(c, bm25_rescue_rank)
    )


def _stamp_accepted_by(candidates: list[ScoredCandidate], label: str) -> list[ScoredCandidate]:
    """Return copies of candidates stamped with how each was selected."""
    return [c.model_copy(update={"accepted_by": label}) for c in candidates]


def retrieve_chunk(
    chunks: list[Chunk],
    chunk_index: int,
    index,
    *,
    top_k: int = 50,
    top_n_accept: int = 5,
    top_n_judge: int = 5,
    min_score_floor: float = 0.0,
    context_sentences: int = 2,
    bm25_rescue_rank: int = 0,
    use_cross_encoder: bool = True,
    rrf_min_score: float = 0.0,
    threshold_high: float | None = None,
    threshold_low: float | None = None,
) -> ChunkResult:
    chunk = chunks[chunk_index]
    padded = build_padded_text(chunks, chunk_index, context_sentences)
    candidates = index.hybrid_search(
        padded,
        top_k=top_k,
        bm25_rescue_rank=bm25_rescue_rank,
        rrf_min_score=rrf_min_score,
        rerank=use_cross_encoder,
    )
    rerank_unscored = sum(1 for c in candidates if _is_unscored(c))

    if not use_cross_encoder:
        return ChunkResult(
            chunk_index=chunk_index,
            source=chunk.source,
            page=chunk.page,
            section=chunk.section,
            accepted=_stamp_accepted_by(candidates, "rrf"),
            borderline=[],
            borderline_judged=[],
            stats={
                "candidates_retrieved": len(candidates),
                "auto_accepted": len(candidates),
                "borderline": 0,
                "discarded": 0,
                "bm25_rescued": 0,
                "rerank_unscored": rerank_unscored,
            },
        )

    accepted, borderline, discarded = classify_candidates(
        candidates,
        top_n_accept=top_n_accept,
        top_n_judge=top_n_judge,
        min_score_floor=min_score_floor,
        bm25_rescue_rank=bm25_rescue_rank,
        threshold_high=threshold_high,
        threshold_low=threshold_low,
    )
    floor = threshold_low if threshold_low is not None else min_score_floor
    bm25_rescued = _count_bm25_rescued(borderline, floor, bm25_rescue_rank)
    accepted_by = "threshold" if threshold_high is not None else "rank"
    return ChunkResult(
        chunk_index=chunk_index,
        source=chunk.source,
        page=chunk.page,
        section=chunk.section,
        accepted=_stamp_accepted_by(accepted, accepted_by),
        borderline=_stamp_accepted_by(borderline, accepted_by),
        borderline_judged=[],
        stats={
            "candidates_retrieved": len(candidates),
            "auto_accepted": len(accepted),
            "borderline": len(borderline),
            "discarded": len(discarded),
            "bm25_rescued": bm25_rescued,
            "rerank_unscored": rerank_unscored,
        },
    )


def _stage_context_value(context: str, chunk) -> str:
    """Return ``context`` if non-empty, else ``chunk.text`` (or empty string)."""
    return context if context else (chunk.text if chunk is not None else "")


def _stage_context(chunk_contexts: Sequence[str], chunk_index: int, chunks: Sequence) -> str:
    """Resolve the text context for ``chunk_index``, falling back to the chunk's own text."""
    context = chunk_contexts[chunk_index] if chunk_contexts and 0 <= chunk_index < len(chunk_contexts) else ""
    chunk = chunks[chunk_index] if 0 <= chunk_index < len(chunks) else None
    return _stage_context_value(context, chunk)


def determine_accepted_by(candidate):
    """Return the selection label stamped on ``candidate`` or raise ``PipelineInvariantError``."""
    if candidate.accepted_by is not None:
        return candidate.accepted_by
    raise PipelineInvariantError(
        f"candidate {candidate.risk_id} reached acceptance without a selection label; "
        "retrieval, query generation and the judge must stamp every accepted candidate"
    )
