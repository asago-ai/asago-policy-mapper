"""Shared test doubles for asago-policy-mapper tests."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

from asago_policy_mapper.assessors.replay import context_sha256
from asago_policy_mapper.extract.models import EvidenceSpan, RetrievalScores, RiskMatch, ScoredCandidate
from asago_policy_mapper.llm import CallOutcome, LLMConfig, StructuredOutputMode, TokenTracker, create_client
from asago_policy_mapper.screening import DecisionCase, ProbabilityAnswer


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


def make_cases(*risk_ids: str, is_variant_parent: bool = False) -> list[DecisionCase]:
    """Build ``DecisionCase`` objects for the given risk ids."""
    return [
        DecisionCase(
            risk_id=rid,
            name=f"Risk {rid}",
            description=f"Description for {rid}.",
            is_variant_parent=is_variant_parent,
        )
        for rid in risk_ids
    ]


def p_value(p: float) -> ProbabilityAnswer:
    """Shorthand constructor for ``ProbabilityAnswer(p)``."""
    return ProbabilityAnswer(p)


class FakeClock:
    """Deterministic monotonic clock advancing by ``step`` seconds per call."""

    def __init__(self, start: float = 100.0, step: float = 0.05):
        self._now = start
        self._step = step

    def __call__(self) -> float:
        value = self._now
        self._now += self._step
        return value


def load_script_or_skip(name: str) -> Path:
    """Locate ``scripts/<name>`` (handling mutmut's sandbox) or skip the module."""
    tests_dir = Path(__file__).resolve().parent
    for scripts_dir in (tests_dir.parent / "scripts", tests_dir.parent.parent / "scripts"):
        candidate = scripts_dir / name
        if candidate.is_file():
            if str(scripts_dir.parent) not in sys.path:
                sys.path.append(str(scripts_dir.parent))
            return candidate
    pytest.skip("scripts/ is not present in this checkout", allow_module_level=True)


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]], *, ensure_ascii: bool = True) -> Path:
    """Write ``rows`` as newline-delimited UTF-8 JSON to ``path``."""
    text = "\n".join(json.dumps(r, ensure_ascii=ensure_ascii) for r in rows)
    path.write_text((text + "\n") if rows else "", encoding="utf-8")
    return path


def fixture_candidate(rid: str) -> dict[str, Any]:
    """Build a standard prefilter fixture candidate dict."""
    return {"risk_id": rid, "name": f"Risk {rid}", "description": f"Description for {rid}.", "synthetic": False}


def fixture_row(
    policy: str,
    context: str,
    candidate_ids: Sequence[str],
    grounded: Sequence[str] = (),
    *,
    chunk_index: int = 0,
) -> dict[str, Any]:
    """Build one prefilter fixture row with computed ``context_sha256``."""
    return {
        "policy": policy,
        "chunk_index": chunk_index,
        "context": context,
        "context_sha256": context_sha256(context),
        "candidates": [fixture_candidate(rid) for rid in candidate_ids],
        "grounded_ids": list(grounded),
    }
