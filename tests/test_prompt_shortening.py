"""Tests for prompt-shortening records returned via CallOutcome and StructuredOutputError."""

import hashlib
import logging
import threading

import httpx
import pytest
from fakes import (
    completion_body,
    length_truncated_body,
    make_candidate,
    make_mock_client,
    make_risk_match,
    stubbed_llm_client,
)

from asago_policy_mapper.assessors.llm_judge import _JudgeVerdicts
from asago_policy_mapper.extract.attribute import (
    ground_and_extract_evidence,
    ground_risk_group,
    ground_variants,
    synthesize_causal_chain,
)
from asago_policy_mapper.extract.models import (
    LLMCallRecord,
    _RiskEvidence,
    _RiskEvidenceList,
)
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.querygen import generate_queries, group_chunks
from asago_policy_mapper.extract.retrieve import judge_borderline
from asago_policy_mapper.llm import (
    _MAX_TRUNCATION_RETRIES,
    IncompleteOutputException,
    LLMConfig,
    SlimModel,
    TokenTracker,
    _longest_user_message_chars,
)


class _StructuredAnswer(SlimModel):
    answer: str


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _complete(client, content_or_messages, *, response_model=_StructuredAnswer, **kwargs):
    messages = (
        [{"role": "user", "content": content_or_messages}]
        if isinstance(content_or_messages, str)
        else content_or_messages
    )
    return client.complete(
        model="test-model",
        response_model=response_model,
        messages=messages,
        max_tokens=256,
        **kwargs,
    )


def test_longest_user_message_chars_contract():
    assert (
        _longest_user_message_chars([{"role": "user", "content": "a" * 30}, {"role": "user", "content": "b" * 70}])
        == 70
    )
    assert _longest_user_message_chars([{"role": "system", "content": "s" * 90}]) == 0
    assert _longest_user_message_chars([]) == 0
    assert _longest_user_message_chars([{"role": "user"}]) == 0


class TestShorteningOutcome:
    def test_shortening_returned_on_call_outcome(self):
        client, _ = stubbed_llm_client([length_truncated_body(), completion_body('{"items": []}')])
        outcome = _complete(client, "J" * 2000, response_model=_JudgeVerdicts)
        assert outcome.value.items == []
        assert len(outcome.shortenings) == 1
        s = outcome.shortenings[0]
        assert s == {
            "attempt": 1,
            "message_index": 0,
            "chars_before": 2000,
            "chars_after": 1200,
            "sha256_before": _sha("J" * 2000),
            "sha256_after": _sha("J" * 1200),
            "reason": "incomplete_output",
        }

    def test_shortening_stays_on_its_own_call(self):
        client, _ = stubbed_llm_client([length_truncated_body(), completion_body('{"answer": "ok"}')])
        assert len(_complete(client, "S" * 2000).shortenings) == 1
        assert _complete(client, "short").shortenings == ()

    def test_shortening_indexes_and_attempts_across_messages(self):
        client, requests = stubbed_llm_client(
            [
                length_truncated_body(),
                length_truncated_body(),
                length_truncated_body(),
                completion_body('{"answer": "ok"}'),
            ]
        )
        outcome = _complete(
            client,
            [{"role": "system", "content": "You extract risks."}, {"role": "user", "content": "B" * 5000}],
        )
        assert outcome.value.answer == "ok"
        assert len(requests) == 4
        assert [s["attempt"] for s in outcome.shortenings] == [1, 2, 3]
        assert [s["message_index"] for s in outcome.shortenings] == [1, 1, 1]
        assert [s["chars_before"] for s in outcome.shortenings] == [5000, 3000, 1800]
        assert [s["chars_after"] for s in outcome.shortenings] == [3000, 1800, 1080]
        assert all(s["reason"] == "incomplete_output" for s in outcome.shortenings)

    def test_last_exhausted_attempt_sends_no_further_request_and_carries_shortenings(self):
        client, requests = stubbed_llm_client([length_truncated_body()])
        sink: list[dict] = []
        with pytest.raises(IncompleteOutputException) as excinfo:
            _complete(client, "x" * 5000, shortenings_out=sink)
        assert len(requests) == _MAX_TRUNCATION_RETRIES + 1
        assert len(excinfo.value.prompt_shortenings) == _MAX_TRUNCATION_RETRIES
        assert len(sink) == _MAX_TRUNCATION_RETRIES

    def test_non_truncation_error_after_shortening_populates_shortenings_out(self):
        client, _ = stubbed_llm_client(
            [length_truncated_body(), httpx.Response(500, json={"error": {"message": "boom"}})],
        )
        sink: list[dict] = []
        with pytest.raises(Exception):
            _complete(client, "x" * 2000, shortenings_out=sink)
        assert len(sink) == 1
        assert sink[0]["chars_before"] == 2000

    def test_retry_diagnostics_are_isolated_between_workers(self):
        barrier = threading.Barrier(2)
        seen: dict[str, tuple] = {}
        client_a, _ = stubbed_llm_client([length_truncated_body(), completion_body('{"answer": "a"}')])
        client_b, _ = stubbed_llm_client([completion_body('{"answer": "b"}')])
        clients = {"a": client_a, "b": client_b}

        def worker(name: str, content: str) -> None:
            outcome = _complete(clients[name], content)
            barrier.wait()
            seen[name] = outcome.shortenings

        threads = [
            threading.Thread(target=worker, args=("a", "A" * 2000)),
            threading.Thread(target=worker, args=("b", "short")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(seen["a"]) == 1
        assert seen["a"][0]["chars_before"] == 2000
        assert seen["b"] == ()


_CAUSAL_BODY = (
    '{"items": [{"threat": "t", "threat_source": "ts", "vulnerability": "v", "consequence": "c", "impact": "i"}]}'
)

_CALL_SITE_CASES = [
    pytest.param(
        '{"items": []}',
        lambda c, col: judge_borderline(
            [make_candidate(risk_name="Bias", risk_description="Model bias risk " * 40, cross_encoder_score=0.5)],
            chunk_text="AI systems must avoid bias. " * 120,
            client=c,
            model="test-model",
            records=col,
        ),
        id="judge",
    ),
    pytest.param(
        '{"queries": []}',
        lambda c, col: generate_queries(
            chunks := [Chunk(text="Query generation source text. " * 40, source="doc.pdf", index=0, section=None)],
            group_chunks(chunks),
            c,
            "test-model",
            records=col,
        ),
        id="querygen",
    ),
    pytest.param(
        '{"items": []}',
        lambda c, col: ground_and_extract_evidence(
            "AI systems must avoid bias. " * 60,
            [make_candidate(risk_name="Bias", risk_description="Model bias risk", cross_encoder_score=0.5)],
            c,
            "test-model",
            "policy.pdf",
            0,
            records=col,
        ),
        id="grounding",
    ),
    pytest.param(
        '{"items": []}',
        lambda c, col: ground_variants(
            "Facial recognition data was collected without consent. " * 40,
            "parent",
            "Parent",
            "Desc",
            [{"risk_id": "parent---a", "name": "A", "description": "Biometric data."}],
            c,
            "test-model",
            "policy.pdf",
            0,
            records=col,
        ),
        id="variant",
    ),
    pytest.param(
        '{"items": []}',
        lambda c, col: ground_risk_group(
            [Chunk(text="Location data processing without awareness. " * 40, source="doc.pdf", index=0)],
            [0],
            [{"risk_id": "R-001", "risk_name": "Bias", "risk_description": "Model bias risk"}],
            c,
            "test-model",
            "policy.pdf",
            records=col,
        ),
        id="group",
    ),
    pytest.param(
        _CAUSAL_BODY,
        lambda c, col: synthesize_causal_chain(
            make_risk_match("atlas-bias"),
            {0: "Long evidence text. " * 150, 2: "More text."},
            c,
            "test-model",
            records=col,
        ),
        id="causal",
    ),
]


class TestRecordHelpersCopyShortenings:
    @pytest.mark.parametrize(("body", "invoke"), _CALL_SITE_CASES)
    def test_all_call_sites_copy_shortenings_to_call_record(self, body, invoke):
        client, _ = stubbed_llm_client([length_truncated_body(), completion_body(body)])
        collector: list[LLMCallRecord] = []

        invoke(client, collector)

        assert len(collector) == 1
        shortenings = collector[0].prompt_shortenings
        assert len(shortenings) == 1
        assert shortenings[0]["chars_before"] > shortenings[0]["chars_after"]
        assert shortenings[0]["reason"] == "incomplete_output"

    def test_grounding_record_defaults_to_empty_shortenings(self):
        client = make_mock_client(
            _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-001", grounded=True, confidence="high", quotes=["text"])])
        )
        collector: list[LLMCallRecord] = []
        ground_and_extract_evidence(
            "AI systems must avoid bias.",
            [make_candidate(risk_name="Bias", risk_description="desc")],
            client,
            "test-model",
            "policy.pdf",
            0,
            records=collector,
        )
        assert collector[0].prompt_shortenings == []

    def test_causal_record_carries_shortenings_from_exception(self):
        client, _ = stubbed_llm_client(
            [length_truncated_body(), length_truncated_body(), completion_body("not json at all")],
            config=LLMConfig(base_url="http://localhost:8000/v1", model="test-model", max_retries=2, sdk_max_retries=0),
        )
        collector: list[LLMCallRecord] = []
        chain = synthesize_causal_chain(
            make_risk_match("atlas-bias"),
            {0: "Long evidence text. " * 150, 2: "More text."},
            client,
            "test-model",
            records=collector,
        )
        assert chain is None
        assert collector[0].result_summary == "retry_exhausted"
        assert [s["attempt"] for s in collector[0].prompt_shortenings] == [1, 2]
        assert collector[0].prompt_shortenings[0]["reason"] == "incomplete_output"


class TestIncidentsCarryCharCounts:
    def test_output_truncated_incidents_carry_char_counts(self, caplog):
        tracker = TokenTracker()
        client, requests = stubbed_llm_client([length_truncated_body()], tracker=tracker)
        with caplog.at_level(logging.INFO, logger="asago_policy_mapper.llm"):
            with pytest.raises(IncompleteOutputException):
                _complete(client, "x" * 5000)

        truncated = [i for i in tracker.incidents if i["kind"] == "output_truncated"]
        assert len(truncated) == _MAX_TRUNCATION_RETRIES + 1
        infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        for attempt_no, incident in enumerate(truncated[:-1], start=1):
            assert incident["chars_before"] > incident["chars_after"]
            expected = (
                f"Output truncated (attempt {attempt_no}/{_MAX_TRUNCATION_RETRIES}), "
                f"retrying with shorter prompt ({incident['chars_before']} -> {incident['chars_after']} chars)"
            )
            assert incident["detail"] == expected
            assert expected in infos
        final = truncated[-1]
        assert final["chars_before"] == 1080
        assert "retrying" not in final["detail"]
        assert len(requests) == _MAX_TRUNCATION_RETRIES + 1

    def test_exhausted_incident_reports_longest_user_message(self):
        tracker = TokenTracker()
        client, _ = stubbed_llm_client([length_truncated_body()], tracker=tracker)
        with pytest.raises(IncompleteOutputException):
            _complete(
                client,
                [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "L" * 5000},
                    {"role": "user", "content": "tail"},
                ],
            )
        final = [i for i in tracker.incidents if i["kind"] == "output_truncated"][-1]
        assert final["chars_before"] == 1080
        assert "1080 chars" in final["detail"]
        assert "4 chars" not in final["detail"]

    def test_unshortenable_incident_carries_counts(self):
        tracker = TokenTracker()
        client, _ = stubbed_llm_client([length_truncated_body()], tracker=tracker)
        with pytest.raises(IncompleteOutputException):
            _complete(client, "u" * 300)
        (incident,) = [i for i in tracker.incidents if i["kind"] == "output_truncated"]
        assert incident["chars_before"] == 300
        assert "longest user message: 300 chars" in incident["detail"]


def test_llm_call_record_prompt_shortenings_default():
    record = LLMCallRecord(
        call_id="judge-001",
        stage="judge",
        chunk_index=0,
        risk_ids=[],
        messages=[],
        response={},
        duration_ms=0.0,
        result_summary="",
    )
    assert record.prompt_shortenings == []
    assert record.model_dump()["prompt_shortenings"] == []
