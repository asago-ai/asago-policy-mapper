"""Shared test doubles for asago-policy-mapper tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import openai

from asago_policy_mapper.extract.models import EvidenceSpan, RetrievalScores, RiskMatch, ScoredCandidate
from asago_policy_mapper.llm import CallOutcome, LLMConfig, StructuredOutputMode, TokenTracker, create_client


def make_candidate(
    risk_id: str = "R-001",
    *,
    risk_name: str | None = None,
    risk_description: str = "d",
    cross_encoder_score: float | None = 0.9,
    **overrides: Any,
) -> ScoredCandidate:
    """Build a minimal ScoredCandidate with concise defaults."""
    return ScoredCandidate(
        risk_id=risk_id,
        risk_name=risk_name if risk_name is not None else risk_id,
        risk_description=risk_description,
        cross_encoder_score=cross_encoder_score,
        **overrides,
    )


def make_risk_match(
    risk_id: str = "R-001",
    *,
    risk_name: str | None = None,
    risk_description: str = "d",
    taxonomy: str = "t",
    confidence: float | None = 0.9,
    grounding_confidence: str = "high",
    accepted_by: str = "threshold",
    evidence: list[EvidenceSpan] | None = None,
    scores: RetrievalScores | None = None,
    **overrides: Any,
) -> RiskMatch:
    """Build a minimal RiskMatch with concise defaults."""
    return RiskMatch(
        risk_id=risk_id,
        risk_name=risk_name if risk_name is not None else risk_id,
        risk_description=risk_description,
        taxonomy=taxonomy,
        confidence=confidence,
        grounding_confidence=grounding_confidence,
        accepted_by=accepted_by,
        evidence=evidence if evidence is not None else [EvidenceSpan(text="text", document="doc.pdf", chunk_index=0)],
        scores=scores
        if scores is not None
        else RetrievalScores(bm25_rank=1, embedding_distance=0.1, cross_encoder_score=0.9, rrf_score=0.05),
        **overrides,
    )


def make_mock_client(
    return_value: Any = None,
    *,
    side_effect: Any = None,
) -> MagicMock:
    """Return a MagicMock LLM client whose ``for_stage`` routes to ``.complete``."""
    client = MagicMock()
    client.for_stage = lambda stage: client
    if side_effect is not None:
        client.complete.side_effect = side_effect
    elif return_value is not None:
        client.complete.return_value = (
            return_value if isinstance(return_value, CallOutcome) else CallOutcome(return_value)
        )
    return client


def completion_body(content: str | None, *, finish_reason: str = "stop") -> dict[str, Any]:
    """Build a minimal OpenAI chat.completion JSON body."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def length_truncated_body() -> dict[str, Any]:
    """Build a vLLM-shaped length-truncated chat.completion body."""
    return completion_body(None, finish_reason="length")


def overflow_error_body() -> dict[str, Any]:
    """Build a 400 error body matching the context-length overflow regex."""
    return {
        "error": {
            "message": "maximum context length is 8192 tokens. However, you requested 4096 "
            "output tokens and 7500 input tokens",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }


def json_transport(
    responder: Callable[[httpx.Request, dict[str, Any]], httpx.Response | tuple[int, Any] | Any],
) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    """Build an ``httpx.MockTransport`` that records parsed JSON request bodies."""
    requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        raw = request.read()
        body = json.loads(raw) if raw else {}
        requests.append(body)
        reply = responder(request, body)
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, tuple) and len(reply) == 2 and isinstance(reply[0], int):
            status, payload = reply
            return httpx.Response(status, json=payload)
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(_handler), requests


def scripted_transport(
    replies: Sequence[httpx.Response | tuple[int, Any] | Any],
) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    """Return a MockTransport that serves ``replies`` in order (repeating the last)."""
    idx = 0

    def _responder(_request: httpx.Request, _body: dict[str, Any]) -> Any:
        nonlocal idx
        reply = replies[min(idx, len(replies) - 1)]
        idx += 1
        return reply

    return json_transport(_responder)


def stubbed_llm_client(
    replies: Sequence[httpx.Response | tuple[int, Any] | Any],
    *,
    config: LLMConfig | None = None,
    tracker: TokenTracker | None = None,
    mode: StructuredOutputMode | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Build a real ``create_client`` over a ``scripted_transport``."""
    transport, requests = scripted_transport(replies)
    http_client = httpx.Client(transport=transport)
    cfg = config or LLMConfig(base_url="http://localhost:8000/v1", model="test-model", sdk_max_retries=0)
    with patch("asago_policy_mapper.llm.OpenAI", lambda **kw: openai.OpenAI(http_client=http_client, **kw)):
        client = create_client(cfg, tracker=tracker, mode=mode)
    return client, requests
