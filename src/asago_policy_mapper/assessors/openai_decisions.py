"""OpenAI Decisions HTTP probability assessor via HttpCodec composition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from asago_policy_mapper.assessors._common import as_float, mark_all
from asago_policy_mapper.assessors.http_probability import (
    HttpCodec,
    HttpProbabilityAssessor,
    ProbabilityEndpoint,
)
from asago_policy_mapper.assessors.noul import risk_instructions, unique_id_batches, wire_key_map
from asago_policy_mapper.screening import Answer, DecisionCase, NoAnswer, ProbabilityAnswer, Question

_OPENAI_FIELDS_SENT = ("chunk_context", "question", "criterion", "risk_name", "risk_description")


def _openai_request_body(
    question: Question,
    context: str,
    cases: Sequence[DecisionCase],
    endpoint: ProbabilityEndpoint,
) -> dict[str, Any]:
    return {
        "model": endpoint.model,
        "input": context,
        "questions": [
            {"type": "predicate", "name": f"q{i}", "instructions": risk_instructions(question, c)}
            for i, c in enumerate(cases)
        ],
    }


def _predicate_answer(row: dict[str, Any]) -> Answer:
    if row.get("type") == "refusal":
        return NoAnswer("error", "refusal")
    number = as_float(row.get("probability")) if row.get("type") == "predicate" else None
    return ProbabilityAnswer(number) if number is not None else NoAnswer("invalid")


def _openai_decode_response(
    payload: object,
    cases: Sequence[DecisionCase],
    secret: str,
) -> tuple[dict[str, Answer], list[str]]:
    if not isinstance(payload, dict):
        return mark_all(cases, "error"), []
    rows = payload.get("answers")
    if rows is None:
        return mark_all(cases, "missing"), []
    if not isinstance(rows, list):
        return mark_all(cases, "invalid"), []
    key_to_id = wire_key_map(cases)
    answers: dict[str, Answer] = {}
    unmatched: list[str] = []
    for row in rows:
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str):
            continue
        risk_id = key_to_id.get(name)
        if risk_id is None:
            unmatched.append(name)
        elif risk_id in answers:
            answers[risk_id] = NoAnswer("invalid", "duplicate answer name")
        else:
            answers[risk_id] = _predicate_answer(row)
    for case in cases:
        answers.setdefault(case.risk_id, NoAnswer("missing"))
    return answers, unmatched


OPENAI_DECISIONS_CODEC = HttpCodec(
    path="/v1/decisions",
    fields_sent=_OPENAI_FIELDS_SENT,
    prompt_name="http-probability",
    batch_cases=unique_id_batches,
    encode_request=_openai_request_body,
    decode_response=_openai_decode_response,
)


class OpenAIDecisionsAssessor(HttpProbabilityAssessor):
    """Probability assessor scoring cases through OpenAI Decisions predicate endpoints."""

    fields_sent = _OPENAI_FIELDS_SENT

    def __init__(
        self,
        endpoint: ProbabilityEndpoint,
        *,
        api_key: str | None = None,
        transport=None,
    ):
        super().__init__(
            endpoint,
            codec=OPENAI_DECISIONS_CODEC,
            api_key=api_key,
            assessor_id=f"openai-decisions:{endpoint.model}",
            transport=transport,
        )
