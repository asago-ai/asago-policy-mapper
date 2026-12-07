"""Tests for stage-scoped client views in llm.py."""

import contextlib
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from fakes import make_candidate, make_risk_match
from llm_errors import validation_exhaustion

from asago_policy_mapper.assessors.llm_judge import _JudgeVerdict, _JudgeVerdicts
from asago_policy_mapper.extract.attribute import (
    ground_and_extract_evidence,
    ground_risk_group,
    ground_variants,
    synthesize_causal_chain,
)
from asago_policy_mapper.extract.models import (
    _CausalChain,
    _CausalChains,
    _RiskEvidence,
    _RiskEvidenceList,
)
from asago_policy_mapper.extract.querygen import ChunkGroup, GeneratedQueries, generate_queries
from asago_policy_mapper.extract.retrieve import judge_borderline
from asago_policy_mapper.llm import (
    STAGES,
    IncompleteOutputException,
    LLMConfig,
    StructuredOutputMode,
    TokenTracker,
    ValidationRetryExhausted,
    _StructuredClient,
    _track_completion,
)


def _usage(prompt: int = 10, completion: int = 5) -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)


def _context_length_error() -> openai.BadRequestError:
    request = httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
    response = httpx.Response(400, request=request, json={"error": {"type": "invalid_request_error"}})
    message = (
        "This model's maximum context length is 4096 tokens. "
        "However, you requested 1000 tokens in the messages and 4000 output tokens; "
        "the maximum is 3096 input tokens. Please reduce the length of the messages."
    )
    return openai.BadRequestError(message, response=response, body=None)


def _tracked_client(
    *,
    return_value=None,
    side_effect=None,
    max_retries: int = 3,
) -> tuple[_StructuredClient, TokenTracker, MagicMock]:
    """Build a real _StructuredClient backed by a mocked OpenAI completion call."""
    tracker = TokenTracker()
    config = LLMConfig(base_url="http://test", model="test-model", max_retries=max_retries, max_context=0)
    raw = MagicMock()
    if side_effect is not None:
        raw.chat.completions.create.side_effect = side_effect
    else:
        payload = return_value if return_value is not None else SimpleNamespace(usage=_usage())
        raw.chat.completions.create.return_value = payload
    client = _StructuredClient(raw, mode=StructuredOutputMode.JSON_SCHEMA, tracker=tracker, config=config)
    return client, tracker, raw


def _completion_with_json(model_instance) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=model_instance.model_dump_json()),
            )
        ],
        usage=_usage(),
    )


def _run_parallel(stages: tuple[str, ...], fn) -> None:
    barrier = threading.Barrier(len(stages))
    threads = [threading.Thread(target=fn, args=(s, barrier)) for s in stages]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


class TestStageScopedClient:
    def test_for_stage_attributes_tokens_and_delegates(self):
        client, tracker, raw = _tracked_client()

        client.for_stage("judge").complete(model="test-model", messages=[{"role": "user", "content": "hi"}])

        assert raw.chat.completions.create.call_count == 1
        assert tracker.calls == 1
        assert tracker.per_stage["judge"]["calls"] == 1
        assert tracker.per_stage["judge"]["total_tokens"] == 15
        assert tracker.total_tokens == 15

    @pytest.mark.parametrize(
        ("stage", "exc_factory", "exc_type", "max_retries", "expected_kind"),
        [
            pytest.param(
                "grounding", validation_exhaustion, ValidationRetryExhausted, 0, "validation_exhausted", id="validation"
            ),
            pytest.param(
                None,
                validation_exhaustion,
                ValidationRetryExhausted,
                0,
                "validation_exhausted",
                id="validation-no-stage",
            ),
            pytest.param(
                "expansion_grounding",
                _context_length_error,
                openai.APIError,
                2,
                "context_overflow",
                id="context-overflow",
            ),
            pytest.param(
                "variant_grounding",
                IncompleteOutputException,
                IncompleteOutputException,
                0,
                "output_truncated",
                id="output-truncated",
            ),
        ],
    )
    def test_incidents_carry_stage_and_messages(self, stage, exc_factory, exc_type, max_retries, expected_kind):
        client, tracker, _ = _tracked_client(side_effect=exc_factory(), max_retries=max_retries)
        msgs = [{"role": "user", "content": "hi"}]
        target = client.for_stage(stage) if stage is not None else client

        with pytest.raises(exc_type):
            target.complete(model="test-model", messages=msgs)

        assert any(i["kind"] == expected_kind for i in tracker.incidents)
        if stage is None:
            assert "stage" not in tracker.incidents[0]
        else:
            assert all(i["stage"] == stage for i in tracker.incidents)
            assert tracker.incidents[0]["messages"] == msgs

    def test_incidents_from_parallel_views_keep_their_own_stages(self):
        client, tracker, _ = _tracked_client(side_effect=validation_exhaustion(), max_retries=0)

        def worker(stage: str, barrier: threading.Barrier) -> None:
            view = client.for_stage(stage)
            barrier.wait()
            with contextlib.suppress(ValidationRetryExhausted):
                view.complete(model="test-model", messages=[{"role": "user", "content": stage}])

        _run_parallel(("judge", "causal_synthesis"), worker)

        assert {i["stage"] for i in tracker.incidents} == {"judge", "causal_synthesis"}
        for inc in tracker.incidents:
            assert inc["messages"] == [{"role": "user", "content": inc["stage"]}]

    def test_parallel_stages_keep_their_own_totals(self):
        client, tracker, _ = _tracked_client()

        def worker(stage: str, barrier: threading.Barrier) -> None:
            view = client.for_stage(stage)
            barrier.wait()
            view.complete(model="test-model", messages=[{"role": "user", "content": "hi"}])

        _run_parallel(("judge", "grounding"), worker)

        assert tracker.per_stage["judge"]["calls"] == 1
        assert tracker.per_stage["grounding"]["calls"] == 1
        assert set(tracker.per_stage) == {"judge", "grounding"}

    def test_call_without_stage_view_records_totals_only(self):
        client, tracker, _ = _tracked_client()

        client.complete(model="test-model", messages=[{"role": "user", "content": "hi"}])

        assert tracker.calls == 1
        assert tracker.per_stage == {}


class TestTrackCompletion:
    def test_track_completion_with_stage_routes_usage(self):
        tracker = TokenTracker()
        _track_completion(tracker, SimpleNamespace(usage=_usage()), stage="grounding")
        assert tracker.per_stage["grounding"]["calls"] == 1

    def test_track_completion_without_stage_totals_only(self):
        tracker = TokenTracker()
        _track_completion(tracker, SimpleNamespace(usage=_usage()))
        assert tracker.calls == 1
        assert tracker.per_stage == {}


class TestCallSiteStages:
    """Each production call site makes its call through a stage view for its stage."""

    @pytest.mark.parametrize(
        ("stage", "payload_model", "invoke"),
        [
            (
                "judge",
                _JudgeVerdicts(items=[_JudgeVerdict(risk_id="R-001", relevant=True, justification="ok")]),
                lambda c: judge_borderline([make_candidate(risk_name="Bias")], "chunk text", c, "test-model"),
            ),
            (
                "grounding",
                _RiskEvidenceList(
                    items=[_RiskEvidence(risk_id="R-001", grounded=True, confidence="high", quotes=["text"])]
                ),
                lambda c: ground_and_extract_evidence(
                    chunk_text="text",
                    candidates=[make_candidate(risk_name="Bias")],
                    client=c,
                    model="test-model",
                    document="doc.pdf",
                    chunk_index=0,
                ),
            ),
            (
                "query_gen",
                GeneratedQueries(queries=["q1"]),
                lambda c: generate_queries(
                    [SimpleNamespace(text="some text", source="doc.md", page=None, section=None, index=0)],
                    [ChunkGroup(chunk_indices=[0], section=None)],
                    c,
                    "test-model",
                ),
            ),
            (
                "variant_grounding",
                _RiskEvidenceList(
                    items=[_RiskEvidence(risk_id="R---a", grounded=True, confidence="low", quotes=["text"])]
                ),
                lambda c: ground_variants(
                    chunk_text="text",
                    parent_id="R",
                    parent_name="Parent",
                    parent_description="d",
                    variants=[{"risk_id": "R---a", "name": "A", "description": "d"}],
                    client=c,
                    model="test-model",
                    document="doc.pdf",
                    chunk_index=0,
                ),
            ),
            (
                "expansion_grounding",
                _RiskEvidenceList(
                    items=[_RiskEvidence(risk_id="R-001", grounded=True, confidence="high", quotes=["text"])]
                ),
                lambda c: ground_risk_group(
                    chunks=[SimpleNamespace(text="some text")],
                    chunk_indices=[0],
                    risks=[{"risk_id": "R-001", "risk_name": "Bias", "risk_description": "d"}],
                    client=c,
                    model="test-model",
                    document="doc.pdf",
                ),
            ),
            (
                "causal_synthesis",
                _CausalChains(
                    items=[_CausalChain(threat="t", threat_source="ts", vulnerability="v", consequence="c", impact="i")]
                ),
                lambda c: synthesize_causal_chain(make_risk_match(risk_name="Bias"), {0: "text"}, c, "test-model"),
            ),
        ],
    )
    def test_call_site_uses_expected_stage_view(self, stage, payload_model, invoke):
        client, tracker, _ = _tracked_client(return_value=_completion_with_json(payload_model))
        invoke(client)
        assert stage in tracker.per_stage


class TestStageNames:
    def test_stages_constant_is_the_spec_set(self):
        assert STAGES == (
            "query_gen",
            "judge",
            "grounding",
            "variant_grounding",
            "expansion_grounding",
            "causal_synthesis",
            "scope",
        )

    @pytest.mark.parametrize("stage", STAGES)
    def test_spec_stage_names_are_accepted(self, stage):
        client, tracker, _ = _tracked_client()
        client.for_stage(stage).complete(model="test-model", messages=[{"role": "user", "content": "hi"}])
        assert tracker.per_stage[stage]["calls"] == 1

    def test_unknown_stage_name_is_rejected_leaving_client_usable(self):
        client, tracker, _ = _tracked_client()
        with pytest.raises(ValueError, match="unknown stage"):
            client.for_stage("grounding-legacy")
        client.complete(model="test-model", messages=[{"role": "user", "content": "hi"}])
        assert tracker.calls == 1
