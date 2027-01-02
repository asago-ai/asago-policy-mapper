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
from asago_policy_mapper.screening import (
    Answer,
    AnswerBatch,
    AssessorMeta,
    DecisionCase,
    NoAnswer,
    ProbabilityAnswer,
    Question,
)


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
    confidence_source: str | None = "cross_encoder",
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
        confidence_source=confidence_source,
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


class StubIndex:
    """In-memory retrieval index stub avoiding embedding/cross-encoder loads."""

    def __init__(
        self,
        candidates: Sequence[ScoredCandidate] = (),
        *,
        variant_map: dict[str, list[dict[str, Any]]] | None = None,
        taxonomies: dict[str, str] | None = None,
        risks: Sequence[Any] = (),
    ):
        self._candidates = list(candidates)
        self.variant_map = dict(variant_map or {})
        self._taxonomies = dict(taxonomies or {})
        self.risks = list(risks)
        self.search_calls: list[dict[str, Any]] = []

    def hybrid_search(
        self,
        query: str,
        top_k: int = 50,
        bm25_rescue_rank: int = 0,
        rrf_min_score: float = 0.0,
        rerank: bool | None = None,
        *,
        use_reranker: bool = True,
    ) -> list[ScoredCandidate]:
        self.search_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "bm25_rescue_rank": bm25_rescue_rank,
                "rrf_min_score": rrf_min_score,
                "rerank": rerank,
                "use_reranker": use_reranker,
            }
        )
        return list(self._candidates)

    def get_taxonomy(self, rid: str) -> str:
        return self._taxonomies.get(rid, "test-taxonomy")

    def expand_variants(self, candidates: Sequence[ScoredCandidate]) -> list[ScoredCandidate]:
        expanded: list[ScoredCandidate] = []
        for c in candidates:
            members = self.variant_map.get(c.risk_id)
            if members:
                for m in members:
                    expanded.append(
                        ScoredCandidate(
                            risk_id=m["risk_id"],
                            risk_name=m["name"],
                            risk_description=m["description"],
                            bm25_rank=c.bm25_rank,
                            embedding_distance=c.embedding_distance,
                            cross_encoder_score=c.cross_encoder_score,
                            rrf_score=c.rrf_score,
                            rerank_source=c.rerank_source,
                            accepted_by=c.accepted_by,
                        )
                    )
            else:
                expanded.append(c)
        return expanded


class ScriptedAssessor:
    """Protocol-conforming probability assessor backed by a probability map or callback."""

    answer_types: frozenset[type[Answer]] = frozenset({ProbabilityAnswer, NoAnswer})

    def __init__(
        self,
        scores: dict[str, float | tuple[Answer, ...]]
        | Callable[[Question, str, Sequence[DecisionCase]], AnswerBatch]
        | None = None,
        *,
        assessor_id: str = "scripted:test",
        sends_offsite: bool = False,
        in_process: bool = False,
        endpoint_host: str | None = "localhost",
        fields_sent: tuple[str, ...] = ("chunk_context", "risk_name", "risk_description"),
        redacts_escaping_exceptions: bool = False,
        error: Exception | None = None,
        exchange: dict[str, Any] | None = None,
        unmatched_ids: tuple[str, ...] = (),
        latency_ms: float = 1.5,
    ):
        self._scores = scores if scores is not None else {}
        self._error = error
        self._exchange = exchange
        self._unmatched_ids = unmatched_ids
        self._latency_ms = latency_ms
        self.assessor_id = assessor_id
        self.sends_offsite = sends_offsite
        self.prompt_name = "prefilter"
        self.meta = AssessorMeta(
            assessor_id=assessor_id,
            sends_offsite=sends_offsite,
            in_process=in_process,
            endpoint_host=endpoint_host,
            fields_sent=fields_sent,
            redacts_escaping_exceptions=redacts_escaping_exceptions,
        )
        self.calls: list[tuple[Question, str, list[DecisionCase]]] = []

    def assess(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> AnswerBatch:
        self.calls.append((question, context, list(cases)))
        if self._error is not None:
            raise self._error
        if callable(self._scores):
            return self._scores(question, context, cases)
        answers: dict[str, tuple[Answer, ...]] = {}
        for case in cases:
            val = self._scores.get(case.risk_id)
            if val is None:
                continue
            answers[case.risk_id] = val if isinstance(val, tuple) else (ProbabilityAnswer(val),)
        return AnswerBatch(
            answers=answers,
            unmatched_ids=self._unmatched_ids,
            latency_ms=self._latency_ms,
            latency_recorded=True,
            exchange=self._exchange,
        )


def make_fake_ground(
    grounded_ids: set[str] | None = None,
    *,
    seen_ids: list[list[str]] | None = None,
    seen_contexts: list[str] | None = None,
):
    """Build a ``ground_and_extract_evidence`` stub recording seen candidate ids/contexts."""

    def _ground(
        chunk_text: str,
        candidates: list[ScoredCandidate],
        client,
        model: str,
        document: str,
        chunk_index: int,
        page: int | None = None,
        section: str | None = None,
        *,
        records=None,
        max_batch_size: int = 0,
        source_windows=None,
        system_scope=None,
    ) -> dict[str, tuple[list[EvidenceSpan], str]]:
        if seen_ids is not None:
            seen_ids.append([c.risk_id for c in candidates])
        if seen_contexts is not None:
            seen_contexts.append(chunk_text)
        out: dict[str, tuple[list[EvidenceSpan], str]] = {}
        for c in candidates:
            if grounded_ids is None or c.risk_id in grounded_ids:
                out[c.risk_id] = (
                    [EvidenceSpan(text=chunk_text[:40] or "quote", document=document, chunk_index=chunk_index)],
                    "high",
                )
        return out

    return _ground


class FakeRisk:
    """Minimal Nexus risk stub for CLI and pipeline tests."""

    def __init__(
        self,
        risk_id: str = "atlas-r1",
        name: str = "Risk 1",
        description: str = "Risk description.",
        taxonomy: str = "ibm-risk-atlas",
        is_part_of: str = "",
    ):
        self.id = risk_id
        self.name = name
        self.description = description
        self.isDefinedByTaxonomy = taxonomy
        self.tag = risk_id
        self.isPartOf = is_part_of


class FakeNexus:
    """Minimal AIAtlasNexus stub returning a fixed risk list."""

    def __init__(self, base_dir=None, risks: Sequence[Any] | None = None):
        self.base_dir = base_dir
        self._risks = list(risks) if risks is not None else [FakeRisk()]

    def get_all_risks(self) -> list[Any]:
        return list(self._risks)


def validate_extract_kwargs(policy_or_dir, **overrides) -> dict[str, Any]:
    """Return a valid kwargs dict for ``cli._validate_extract_options`` with overrides."""
    from pathlib import Path

    from asago_policy_mapper.extract.models import RetrievalConfig

    path = Path(policy_or_dir)
    if path.is_dir():
        policy = path / "policy.md"
        if not policy.exists():
            policy.write_text("Policy text for extract validation.")
    else:
        policy = path
    base: dict[str, Any] = {
        "output_format": "json",
        "policy_files": [policy],
        "base_url": "http://localhost:8000/v1",
        "model": "test-model",
        "retrieval": RetrievalConfig(query_gen=False),
        "prefilter": False,
        "explicit": frozenset(),
    }
    base.update(overrides)
    return base


def patch_pipeline(monkeypatch, index: StubIndex, *, ground_fn=None) -> None:
    """Patch pipeline index construction (and optionally grounding) for fast unit tests."""
    from asago_policy_mapper.extract import pipeline

    monkeypatch.setattr(pipeline, "_build_risk_index", lambda risks, retrieval: index)
    if ground_fn is not None:
        monkeypatch.setattr(pipeline, "ground_and_extract_evidence", ground_fn)
