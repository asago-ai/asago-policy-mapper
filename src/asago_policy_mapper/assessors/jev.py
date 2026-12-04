"""Jev (TypeSafe System One) HTTP probability assessor via HttpCodec composition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from asago_policy_mapper.assessors._redact import redact_text
from asago_policy_mapper.assessors.http_probability import (
    HttpCodec,
    HttpProbabilityAssessor,
    ProbabilityEndpoint,
)
from asago_policy_mapper.assessors.noul import decode_noul_answers, unique_id_batches
from asago_policy_mapper.screening import Answer, DecisionCase, Question

_JEV_BASE_URL = "https://api.typesafe.ai"
_JEV_MODEL = "jev-latest"
_JEV_API_KEY_ENV = "POLICY_MAPPER_JEV_API_KEY"
_JEV_TIMEOUT_S = 30.0
_QUESTION = "Given the policy passage in `state`, does the proposition in `proposition` hold for the risk in `risk`?"
_JEV_FIELDS_SENT = ("chunk_context", "question", "criterion", "risk_name", "risk_description")


@dataclass(frozen=True)
class JevProbabilityEndpoint(ProbabilityEndpoint):
    """ProbabilityEndpoint preconfigured with Jev defaults."""

    base_url: str = _JEV_BASE_URL
    model: str = _JEV_MODEL
    api_key_env: str = _JEV_API_KEY_ENV
    timeout_s: float = _JEV_TIMEOUT_S
    max_batch: int = 32


def _jev_question(question: Question, case: DecisionCase) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": {
            "question": _QUESTION,
            "proposition": question.criterion,
            "risk": {"name": case.name, "description": case.description},
        },
    }


def _jev_request_body(
    question: Question,
    context: str,
    cases: Sequence[DecisionCase],
    endpoint: ProbabilityEndpoint,
) -> dict[str, Any]:
    return {
        "model": endpoint.model,
        "state": context,
        "questions": {c.risk_id: _jev_question(question, c) for c in cases},
    }


def _jev_error_detail(error: object, secret: str) -> str:
    # Redact before truncating so a secret straddling the 200-char cut never leaks.
    if not isinstance(error, str):
        return "endpoint returned an error object"
    return redact_text(error, secret)[:200]


def _jev_decode_response(
    payload: object,
    cases: Sequence[DecisionCase],
    secret: str,
) -> tuple[dict[str, Answer], list[str]]:
    # Jev can report request-level failures in a 200 JSON body carrying "error" without "answers".
    return decode_noul_answers(payload, cases, error_detail=lambda err: _jev_error_detail(err, secret))


JEV_CODEC = HttpCodec(
    path="/v1/systemone",
    fields_sent=_JEV_FIELDS_SENT,
    prompt_name="http-probability",
    batch_cases=unique_id_batches,
    encode_request=_jev_request_body,
    decode_response=_jev_decode_response,
)


class JevProbabilityAssessor(HttpProbabilityAssessor):
    """Probability assessor scoring cases through Jev Noul questions."""

    fields_sent = _JEV_FIELDS_SENT

    def __init__(
        self,
        endpoint: ProbabilityEndpoint,
        *,
        api_key: str | None = None,
        transport=None,
    ):
        super().__init__(
            endpoint,
            codec=JEV_CODEC,
            api_key=api_key,
            assessor_id=f"jev:{endpoint.model}",
            transport=transport,
        )
