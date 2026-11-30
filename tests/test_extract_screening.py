"""Tests for the screening decision seam and borderline-judge assessor."""

import hashlib
import subprocess
import sys
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fakes import make_mock_client
from openai import OpenAI

from asago_policy_mapper.assessors._common import is_local_host
from asago_policy_mapper.assessors.llm_judge import (
    LlmJudgeAssessor,
    _client_host,
    _JudgeVerdict,
    _JudgeVerdicts,
)
from asago_policy_mapper.extract import retrieve
from asago_policy_mapper.extract.models import LLMCallRecord, ScoredCandidate
from asago_policy_mapper.extract.retrieve import build_decision_log, judge_borderline
from asago_policy_mapper.llm import CallOutcome
from asago_policy_mapper.prompts import render_prompt
from asago_policy_mapper.screening import (
    RELEVANCE_QUESTION_V1,
    AnswerBatch,
    AssessorMeta,
    BooleanAnswer,
    Decision,
    DecisionCase,
    Keep,
    NoAnswer,
    ProbabilityAnswer,
    Question,
    answer_payloads,
)


def _candidates(*risk_ids: str) -> list[ScoredCandidate]:
    return [
        ScoredCandidate(
            risk_id=risk_id,
            risk_name=f"Risk {risk_id}",
            risk_description=f"Description for {risk_id}.",
            cross_encoder_score=0.5,
        )
        for risk_id in risk_ids
    ]


def _case(risk_id: str) -> DecisionCase:
    return DecisionCase(risk_id=risk_id, name=f"Risk {risk_id}", description=f"Description for {risk_id}.")


def _verdicts(*entries: tuple[str, bool]) -> _JudgeVerdicts:
    return _JudgeVerdicts(
        items=[_JudgeVerdict(risk_id=rid, relevant=rel, justification="stubbed") for rid, rel in entries]
    )


def test_judge_keeps_relevant_drops_irrelevant_and_omitted():
    client = make_mock_client(_verdicts(("R-001", True), ("R-002", False)))
    accepted = judge_borderline(_candidates("R-001", "R-002", "R-003"), "Chunk text.", client, "test-model")
    assert [c.risk_id for c in accepted] == ["R-001"]


@pytest.mark.parametrize(
    "entries",
    [
        (("R-001", False), ("R-001", True)),
        (("R-001", True), ("R-001", False)),
    ],
)
def test_judge_duplicate_any_yes_wins(entries):
    client = make_mock_client(_verdicts(*entries))
    accepted = judge_borderline(_candidates("R-001"), "Chunk text.", client, "test-model")
    assert [c.risk_id for c in accepted] == ["R-001"]
    client.complete.assert_called_once()


def test_judge_duplicate_candidates_preserve_order_and_record_ids():
    client = make_mock_client(_verdicts(("R-001", True)))
    collector: list[LLMCallRecord] = []
    accepted = judge_borderline(_candidates("R-001", "R-001"), "Chunk text.", client, "test-model", records=collector)
    assert [c.risk_id for c in accepted] == ["R-001", "R-001"]
    assert collector[0].risk_ids == ["R-001", "R-001"]


def test_judge_ignores_out_of_batch_ids():
    client = make_mock_client(
        side_effect=[
            CallOutcome(_verdicts(("R-002", True), ("R-001", False))),
            CallOutcome(_verdicts(("R-002", False))),
        ]
    )
    accepted = judge_borderline(_candidates("R-001", "R-002"), "Chunk text.", client, "test-model", max_batch_size=1)
    assert accepted == []
    assert client.complete.call_count == 2


def test_judge_batches_at_max_batch_size():
    risk_ids = [f"R-{i:03d}" for i in range(31)]
    batches = (risk_ids[0:15], risk_ids[15:30], risk_ids[30:31])
    client = make_mock_client(side_effect=[CallOutcome(_verdicts(*((rid, True) for rid in ids))) for ids in batches])

    accepted = judge_borderline(_candidates(*risk_ids), "Chunk text.", client, "test-model", max_batch_size=15)

    assert client.complete.call_count == 3
    assert [c.risk_id for c in accepted] == risk_ids
    for call, ids in zip(client.complete.call_args_list, batches):
        user_msg = call.kwargs["messages"][1]["content"]
        rendered_ids = [line.split("**")[1] for line in user_msg.splitlines() if line.startswith("- **")]
        assert rendered_ids == ids
        assert call.kwargs["response_model"] is _JudgeVerdicts
        assert call.kwargs["model"] == "test-model"


def test_judge_record_shape_and_decision_log():
    client = make_mock_client(_verdicts(("R-001", False), ("R-002", True), ("R-002", True), ("R-009", True)))
    collector: list[LLMCallRecord] = []

    judge_borderline(
        _candidates("R-001", "R-002"), "Chunk text.", client, "test-model", records=collector, chunk_index=7
    )

    record = collector[0]
    assert record.call_id == "judge-001"
    assert record.stage == "judge"
    assert record.chunk_index == 7
    assert record.risk_ids == ["R-001", "R-002"]
    assert record.messages == client.complete.call_args.kwargs["messages"]
    assert record.result_summary == "1/2 accepted"
    assert record.response == [
        {"risk_id": "R-001", "relevant": False, "justification": "stubbed"},
        {"risk_id": "R-002", "relevant": True, "justification": "stubbed"},
        {"risk_id": "R-002", "relevant": True, "justification": "stubbed"},
        {"risk_id": "R-009", "relevant": True, "justification": "stubbed"},
    ]

    log = record.decision
    assert log is not None
    assert log.question_id == "risk-relevance"
    assert log.question_version == "1"
    assert log.prompt_name == "judge_risk"
    system = render_prompt("judge_risk", {"chunk_text": "", "risks": []})[0]["content"]
    assert log.prompt_sha256 == hashlib.sha256(system.encode()).hexdigest()
    assert log.assessor_id == "llm-judge:test-model:judge_risk"
    assert log.rule_id == "keep/1"
    assert log.unmatched_ids == ["R-009"]
    assert [item.risk_id for item in log.items] == ["R-001", "R-002"]
    assert log.items[0].keep is False
    assert log.items[0].reason == "no"
    assert log.items[1].keep is True
    assert log.items[1].reason == "yes"
    assert len(log.items[1].answers) == 2


def test_judge_latency_and_exchange_plain_data():
    client = make_mock_client(_verdicts(("R-001", True), ("R-001", False), ("R-009", True)))
    assessor = LlmJudgeAssessor(client, "test-model", "judge_risk")
    clock = iter([100.0, 100.25])

    with patch("asago_policy_mapper.assessors.llm_judge.time.time", side_effect=lambda: next(clock)):
        batch = assessor.assess(RELEVANCE_QUESTION_V1, "Chunk text.", [_case("R-001"), _case("R-002")])

    assert batch.latency_ms == 250.0
    assert assessor.answer_types == frozenset({BooleanAnswer})
    assert batch.answers["R-001"] == (BooleanAnswer(True, "stubbed"), BooleanAnswer(False, "stubbed"))
    assert "R-002" not in batch.answers
    assert batch.unmatched_ids == ("R-009",)
    assert batch.exchange is not None
    assert all(isinstance(entry, dict) for entry in batch.exchange["response"])
    assert "Risk R-001" in batch.exchange["messages"][1]["content"]


def test_judge_batch_wiring_exchange_free_and_legacy_dump():
    seen: dict = {}

    def fake_assess(assessor_self, question, context, cases):
        seen.update(question=question, context=context, cases=list(cases))
        return AnswerBatch(
            answers={"R-002": (BooleanAnswer(True, "ok"),)},
            unmatched_ids=("R-009",),
            latency_ms=2.0,
            exchange=None,
        )

    with patch.object(retrieve.LlmJudgeAssessor, "assess", autospec=True, side_effect=fake_assess):
        collector: list[LLMCallRecord] = []
        accepted = judge_borderline(_candidates("R-001", "R-002"), "Chunk text.", MagicMock(), "m", records=collector)

    assert seen["question"] is RELEVANCE_QUESTION_V1
    assert [c.risk_id for c in accepted] == ["R-002"]
    assert collector[0].messages == []
    assert collector[0].response == []
    assert collector[0].decision is not None
    assert collector[0].decision.unmatched_ids == ["R-009"]

    class _LegacyVerdict:
        def model_dump(self) -> dict:
            return {"risk_id": "R-002", "relevant": False, "justification": "legacy"}

    def legacy_assess(assessor_self, question, context, cases):
        return AnswerBatch(
            answers={"R-002": (BooleanAnswer(True, "legacy"),)},
            unmatched_ids=(),
            latency_ms=1.0,
            exchange={"messages": [], "response": [_LegacyVerdict()]},
        )

    with patch.object(retrieve.LlmJudgeAssessor, "assess", autospec=True, side_effect=legacy_assess):
        collector = []
        judge_borderline(_candidates("R-002"), "Chunk text.", MagicMock(), "m", records=collector)
    assert collector[0].response == [{"risk_id": "R-002", "relevant": False, "justification": "legacy"}]


@pytest.mark.parametrize(
    ("answers", "expected_keep", "expected_reason"),
    [
        ((BooleanAnswer(True, "direct"),), True, "yes"),
        ((BooleanAnswer(False, "broad"),), False, "no"),
        ((BooleanAnswer(False, "a"), BooleanAnswer(True, "b")), True, "yes"),
        ((), False, "missing"),
        ((NoAnswer(reason="timeout", detail="504"),), False, "no_answer:timeout"),
        ((ProbabilityAnswer(probability=0.3),), False, "probability:0.3"),
        ((ProbabilityAnswer(probability=0.10000001),), False, "probability:0.10000001"),
        ((NoAnswer(reason="timeout"), BooleanAnswer(True, "after")), True, "yes"),
        ((BooleanAnswer(True, "before"), NoAnswer(reason="timeout")), True, "yes"),
        ((BooleanAnswer(True, None),), True, "yes"),
        ((BooleanAnswer(False, None),), False, "no"),
    ],
)
def test_keep_rule_reasons(answers, expected_keep, expected_reason):
    batch = AnswerBatch(answers={"R-001": answers}, unmatched_ids=(), latency_ms=1.0, exchange=None)
    (decision,) = Keep().decide([_case("R-001")], batch)
    assert (decision.keep, decision.reason) == (expected_keep, expected_reason)


def test_keep_rule_absent_key_is_missing():
    batch = AnswerBatch(answers={}, unmatched_ids=(), latency_ms=1.0, exchange=None)
    (decision,) = Keep().decide([_case("R-011")], batch)
    assert (decision.keep, decision.reason) == (False, "missing")


def test_judge_assessor_offsite_and_meta():
    local = LlmJudgeAssessor(OpenAI(base_url="http://localhost:11434/v1", api_key="x"), "m", "judge_risk")
    remote = LlmJudgeAssessor(OpenAI(base_url="https://api.example.com/v1", api_key="x"), "m", "judge_risk")
    mocked = LlmJudgeAssessor(MagicMock(), "m", "judge_risk")

    assert local.sends_offsite is False
    assert local.meta == AssessorMeta(
        assessor_id="llm-judge:m:judge_risk",
        sends_offsite=False,
        in_process=False,
        endpoint_host="localhost",
    )
    assert remote.sends_offsite is True
    assert remote.meta.endpoint_host == "api.example.com"
    assert mocked.sends_offsite is True
    assert mocked.meta.endpoint_host is None


def test_client_host_reads_wrapped_openai_and_loopback_hosts():
    class _Stub:
        def __init__(self, url: str):
            self._openai = type("O", (), {"base_url": httpx.URL(url)})()

    assert _client_host(_Stub("http://localhost:11434/v1")) == "localhost"
    assert _client_host(_Stub("https://api.example.com/v1")) == "api.example.com"
    assert is_local_host(None) is False
    assert is_local_host("localhost") is True
    assert is_local_host("127.0.0.1") is True
    assert is_local_host("::1") is True
    assert is_local_host("api.example.com") is False


def test_decision_log_prompt_hash_and_custom_question():
    answers = AnswerBatch(
        answers={"R-001": (BooleanAnswer(True, "n"),)}, unmatched_ids=(), latency_ms=1.0, exchange=None
    )
    decisions = [Decision(risk_id="R-001", keep=True, reason="yes")]
    assessor = LlmJudgeAssessor(MagicMock(), "m", "prefilter-prompt")

    other = Question(question_id="grounding-likelihood", version="1", criterion="c")
    log = build_decision_log(answers, decisions, assessor, Keep(), [{"role": "user", "content": "u"}], question=other)
    assert log.question_id == "grounding-likelihood"
    assert log.prompt_sha256 == hashlib.sha256(b"").hexdigest()

    default_log = build_decision_log(answers, decisions, assessor, Keep(), [{"role": "user", "content": "u"}])
    assert default_log.question_id == RELEVANCE_QUESTION_V1.question_id

    client = make_mock_client(_verdicts(("R-001", True)))
    collector: list[LLMCallRecord] = []
    judge_borderline(_candidates("R-001"), "Chunk.", client, "m", records=collector, prompt_name="judge_risk_gepa")
    gepa_system = render_prompt("judge_risk_gepa", {"chunk_text": "", "risks": []})[0]["content"]
    risk_system = render_prompt("judge_risk", {"chunk_text": "", "risks": []})[0]["content"]
    assert collector[0].decision is not None
    assert collector[0].decision.prompt_sha256 == hashlib.sha256(gepa_system.encode()).hexdigest()
    assert collector[0].decision.prompt_sha256 != hashlib.sha256(risk_system.encode()).hexdigest()


def test_answer_payloads_pin_stable_serialized_kinds():
    answers = (
        BooleanAnswer(True, "note"),
        ProbabilityAnswer(probability=0.25),
        NoAnswer(reason="timeout", detail="504"),
        BooleanAnswer(False, None),
    )
    assert answer_payloads(answers) == [
        {"kind": "boolean", "holds": True, "rationale": "note"},
        {"kind": "probability", "probability": 0.25},
        {"kind": "no_answer", "reason": "timeout", "detail": "504"},
        {"kind": "boolean", "holds": False, "rationale": None},
    ]


def test_assessors_import_without_extract_pipeline():
    """Importing an assessor module first succeeds cleanly with eager extract/__init__.py."""
    script = "import asago_policy_mapper.assessors.llm_judge; import asago_policy_mapper.extract"
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, f"assessor-first import failed:\n{run.stderr}"
