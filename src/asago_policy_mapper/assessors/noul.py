"""Pure Noul batching and answer-decoding helpers shared by the Jev, Laya, OpenAI and Gemini assessors."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from asago_policy_mapper.assessors._common import as_float, mark_all
from asago_policy_mapper.screening import Answer, DecisionCase, NoAnswer, ProbabilityAnswer, Question


def unique_id_batches(cases: Sequence[DecisionCase], max_batch: int) -> list[list[DecisionCase]]:
    """Split cases into batches of at most ``max_batch`` with unique risk ids per batch.

    Noul requests key questions by risk id, so two cases sharing a risk id
    cannot share a single request without colliding.
    """
    step = max(1, max_batch)
    batches: list[list[DecisionCase]] = []
    current: list[DecisionCase] = []
    keys: set[str] = set()
    for case in cases:
        if len(current) >= step or case.risk_id in keys:
            batches.append(current)
            current = []
            keys = set()
        current.append(case)
        keys.add(case.risk_id)
    if current:
        batches.append(current)
    return batches


def wire_key_map(cases: Sequence[DecisionCase]) -> dict[str, str]:
    """Map provider-safe positional keys (``q0``, ``q1``, ...) to each case's risk id."""
    return {f"q{i}": c.risk_id for i, c in enumerate(cases)}


def risk_instructions(question: Question, case: DecisionCase) -> str:
    """Render the one-string question text for a case: the criterion plus the risk under test."""
    return f"{question.criterion}\n\nRisk: {case.name}\nDescription: {case.description}"


def noul_probability(answer: object, *, normalize: Callable[[object], object] | None = None) -> float | None:
    """Extract a valid [0, 1] probability from one Noul answer dict, or None if invalid."""
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        return None
    raw = answer.get("noul")
    if normalize is not None:
        raw = normalize(raw)
    return as_float(raw)


def _decode_answers_map(
    answers: dict[object, object],
    cases: Sequence[DecisionCase],
    normalize: Callable[[object], object] | None,
    key_to_risk_id: Mapping[str, str] | None,
) -> tuple[dict[str, Answer], list[str]]:
    lookup: Mapping[str, str] = key_to_risk_id if key_to_risk_id is not None else {c.risk_id: c.risk_id for c in cases}
    answers_out: dict[str, Answer] = {}
    unmatched: list[str] = []
    for qid, answer in answers.items():
        risk_id = lookup.get(qid) if isinstance(qid, str) else None
        if risk_id is None:
            unmatched.append(str(qid))
            continue
        number = noul_probability(answer, normalize=normalize)
        answers_out[risk_id] = ProbabilityAnswer(number) if number is not None else NoAnswer("invalid")
    for case in cases:
        answers_out.setdefault(case.risk_id, NoAnswer("missing"))
    return answers_out, unmatched


def decode_noul_answers(
    payload: object,
    cases: Sequence[DecisionCase],
    *,
    error_detail: Callable[[object], str] | None = None,
    normalize: Callable[[object], object] | None = None,
    key_to_risk_id: Mapping[str, str] | None = None,
) -> tuple[dict[str, Answer], list[str]]:
    """Decode a Noul response mapping ``{"answers": {qid: {"type": "noul", "noul": p}}}``."""
    if not isinstance(payload, dict):
        return mark_all(cases, "error"), []
    answers = payload.get("answers")
    if answers is None:
        if "error" in payload and error_detail is not None:
            return mark_all(cases, "error", detail=error_detail(payload["error"])), []
        return mark_all(cases, "missing"), []
    if not isinstance(answers, dict):
        return mark_all(cases, "invalid"), []
    return _decode_answers_map(answers, cases, normalize, key_to_risk_id)
