"""Gemini Decisions HTTP probability assessor via HttpCodec composition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from asago_policy_mapper.assessors.http_probability import (
    HttpCodec,
    HttpProbabilityAssessor,
    ProbabilityEndpoint,
)
from asago_policy_mapper.assessors.noul import decode_noul_answers, risk_instructions, unique_id_batches, wire_key_map
from asago_policy_mapper.screening import Answer, DecisionCase, Question

_GEMINI_FIELDS_SENT = ("chunk_context", "question", "criterion", "risk_name", "risk_description")


def _gemini_request_body(
    question: Question,
    context: str,
    cases: Sequence[DecisionCase],
    endpoint: ProbabilityEndpoint,
) -> dict[str, Any]:
    return {
        "model": endpoint.model,
        "input": context,
        "questions": {
            f"q{i}": {"type": "noul", "instructions": risk_instructions(question, c)} for i, c in enumerate(cases)
        },
    }


def _gemini_decode_response(
    payload: object,
    cases: Sequence[DecisionCase],
    secret: str,
) -> tuple[dict[str, Answer], list[str]]:
    return decode_noul_answers(payload, cases, key_to_risk_id=wire_key_map(cases))


GEMINI_DECISIONS_CODEC = HttpCodec(
    path="/v1beta/decisions",
    fields_sent=_GEMINI_FIELDS_SENT,
    prompt_name="http-probability",
    batch_cases=unique_id_batches,
    encode_request=_gemini_request_body,
    decode_response=_gemini_decode_response,
    auth_headers=lambda api_key: {"x-goog-api-key": api_key},
)


class GeminiDecisionsAssessor(HttpProbabilityAssessor):
    """Probability assessor scoring cases through Gemini Decisions Noul endpoints."""

    fields_sent = _GEMINI_FIELDS_SENT

    def __init__(
        self,
        endpoint: ProbabilityEndpoint,
        *,
        api_key: str | None = None,
        transport=None,
    ):
        super().__init__(
            endpoint,
            codec=GEMINI_DECISIONS_CODEC,
            api_key=api_key,
            assessor_id=f"gemini-decisions:{endpoint.model}",
            transport=transport,
        )
