"""Chat-judge ``Assessor`` over the structured LLM client."""

from __future__ import annotations

import time
from collections.abc import Sequence

from pydantic import BaseModel

from asago_policy_mapper.prompts import render_prompt
from asago_policy_mapper.screening import (
    Answer,
    AnswerBatch,
    AssessorMeta,
    BooleanAnswer,
    DecisionCase,
    Question,
)


class _JudgeVerdict(BaseModel):
    risk_id: str
    relevant: bool
    justification: str


class _JudgeVerdicts(BaseModel):
    items: list[_JudgeVerdict]


class LlmJudgeAssessor:
    """Borderline-judge assessor backed by the structured LLM client."""

    answer_types: frozenset[type[Answer]] = frozenset({BooleanAnswer})

    def __init__(self, client, model: str, prompt_name: str):
        self.client = client
        self.model = model
        self.prompt_name = prompt_name
        self.assessor_id = f"llm-judge:{model}:{prompt_name}"
        host = _client_host(client)
        self.sends_offsite = _offsite_base_url(host)
        self.meta = AssessorMeta(
            assessor_id=self.assessor_id,
            sends_offsite=self.sends_offsite,
            in_process=False,
            endpoint_host=host,
        )

    def assess(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> AnswerBatch:
        """Answer ``question`` for ``cases`` against ``context``."""
        messages = render_prompt(
            self.prompt_name,
            {
                "chunk_text": context,
                "risks": [
                    {"risk_id": c.risk_id, "risk_name": c.name, "risk_description": c.description} for c in cases
                ],
            },
        )

        t0 = time.time()
        outcome = self.client.for_stage("judge").complete(
            model=self.model,
            response_model=_JudgeVerdicts,
            messages=messages,
        )
        duration_ms = (time.time() - t0) * 1000
        return _batch_from_verdicts(outcome.value.items, cases, messages, duration_ms, list(outcome.shortenings))


def _client_host(client) -> str | None:
    """Read the API host off a ``_StructuredClient`` (via ``_openai``) or bare ``OpenAI``."""
    for holder in (getattr(client, "_openai", None), client):
        base_url = getattr(holder, "base_url", None)
        host = getattr(base_url, "host", None)
        if isinstance(host, str) and host:
            return host
    return None


def _offsite_base_url(host: str | None) -> bool:
    """Return True unless ``host`` is an explicit loopback address (fail closed on None)."""
    if host is None:
        return True
    return host not in {"localhost", "127.0.0.1", "::1"}


def _batch_from_verdicts(
    verdicts: Sequence[_JudgeVerdict],
    cases: Sequence[DecisionCase],
    messages: list[dict[str, str]],
    duration_ms: float,
    prompt_shortenings: list[dict] | None = None,
) -> AnswerBatch:
    """Collect raw boolean answers, dumping verdicts to plain dicts at the assessor boundary."""
    answers: dict[str, tuple[Answer, ...]] = {}
    case_ids = {c.risk_id for c in cases}
    unmatched_ids: list[str] = []
    for v in verdicts:
        if v.risk_id in case_ids:
            answers[v.risk_id] = answers.get(v.risk_id, ()) + (BooleanAnswer(v.relevant, v.justification),)
        else:
            unmatched_ids.append(v.risk_id)

    exchange = {
        "messages": messages,
        "response": [v.model_dump() for v in verdicts],
        "prompt_shortenings": list(prompt_shortenings or []),
    }
    return AnswerBatch(
        answers=answers,
        unmatched_ids=tuple(unmatched_ids),
        latency_ms=duration_ms,
        exchange=exchange,
    )
