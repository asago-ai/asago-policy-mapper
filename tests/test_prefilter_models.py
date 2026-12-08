"""Model serialization tests for prefilter fields (Pydantic 2.12 Field exclude_if)."""

from __future__ import annotations

import json

import pytest
from pydantic import TypeAdapter, ValidationError

from asago_policy_mapper.extract.models import (
    DecisionCallRecord,
    DecisionItem,
    DecisionLog,
    ExtractionResult,
    FilteredCandidate,
    RetrievalStats,
)
from asago_policy_mapper.extract.prefilter_config import PrefilterProfile


def _result(**extra) -> ExtractionResult:
    return ExtractionResult(
        risks=[],
        source_documents=["policy.pdf"],
        retrieval_stats=RetrievalStats(
            total_chunks=0,
            total_candidates_retrieved=0,
            auto_accepted=0,
            llm_judged=0,
            grounding_filtered=0,
        ),
        **extra,
    )


def _decision_log() -> DecisionLog:
    return DecisionLog(
        question_id="grounding-likelihood",
        question_version="1",
        prompt_name="prefilter",
        prompt_sha256="",
        assessor_id="http-probability:test-model",
        rule_id="drop-threshold/1",
        latency_ms=3.5,
        items=[
            DecisionItem(
                risk_id="R-001",
                answers=[{"kind": "probability", "probability": 0.05}],
                keep=False,
                reason="p<=0.10",
            )
        ],
        unmatched_ids=[],
    )


def test_filtered_candidate_omits_prefilter_fields_when_none_and_emits_when_set():
    grounding_drop = FilteredCandidate(
        risk_id="R-1",
        risk_name="Bias",
        cross_encoder_score=0.4,
        accepted_by="threshold",
        chunk_index=0,
    )
    dumped = json.loads(grounding_drop.model_dump_json())
    assert "dropped_by" not in dumped
    assert "score" not in dumped
    assert "reason" not in dumped

    prefilter_drop = FilteredCandidate(
        risk_id="R-2",
        risk_name="Bias",
        cross_encoder_score=0.4,
        accepted_by="threshold",
        chunk_index=0,
        dropped_by="prefilter",
        score=0.04,
        reason="p<=0.10",
    )
    dumped_pf = json.loads(prefilter_drop.model_dump_json())
    assert dumped_pf["dropped_by"] == "prefilter"
    assert dumped_pf["score"] == 0.04
    assert dumped_pf["reason"] == "p<=0.10"


def test_retrieval_stats_omits_prefilter_dropped_when_none_and_emits_zero():
    off = RetrievalStats(
        total_chunks=1, total_candidates_retrieved=2, auto_accepted=1, llm_judged=0, grounding_filtered=0
    )
    assert "prefilter_dropped" not in json.loads(off.model_dump_json())

    on_zero = RetrievalStats(
        total_chunks=1,
        total_candidates_retrieved=2,
        auto_accepted=1,
        llm_judged=0,
        grounding_filtered=0,
        prefilter_dropped=0,
    )
    assert json.loads(on_zero.model_dump_json())["prefilter_dropped"] == 0


def test_extraction_result_decision_calls_none_omitted_empty_list_emitted():
    off = _result()
    dumped_off = json.loads(off.model_dump_json())
    assert "decision_calls" not in dumped_off
    assert "prefilter_ran" not in dumped_off

    on_empty = _result(decision_calls=[])
    dumped_empty = json.loads(on_empty.model_dump_json())
    assert dumped_empty["decision_calls"] == []

    call = DecisionCallRecord(
        stage="prefilter",
        chunk_index=2,
        requests=[{"context": "text", "items": [], "synthesized": True}],
        decision=_decision_log(),
    )
    on_populated = _result(decision_calls=[call])
    dumped_pop = json.loads(on_populated.model_dump_json())
    assert len(dumped_pop["decision_calls"]) == 1
    assert dumped_pop["decision_calls"][0]["requests"][0]["synthesized"] is True
    assert "responses" not in dumped_pop["decision_calls"][0]
    assert dumped_pop["decision_calls"][0]["decision"]["rule_id"] == "drop-threshold/1"


def test_decision_call_record_allows_null_decision_and_optional_responses():
    rec = DecisionCallRecord(stage="prefilter", chunk_index=0, requests=[], decision=None)
    dumped = json.loads(rec.model_dump_json())
    assert dumped["decision"] is None
    assert "responses" not in dumped

    rec_with_resp = DecisionCallRecord(
        stage="prefilter", chunk_index=0, requests=[{}], responses=[{"usage": {"truncated": False}}], decision=None
    )
    assert json.loads(rec_with_resp.model_dump_json())["responses"] == [{"usage": {"truncated": False}}]


@pytest.mark.parametrize(
    ("provider", "base_url", "model", "key_env"),
    [
        ("openai", "https://openai.example.test", "gpt-6-luna", "POLICY_MAPPER_OPENAI_API_KEY"),
        ("gemini", "https://gemini.example.test", "gemini-decision-1", "POLICY_MAPPER_GEMINI_API_KEY"),
    ],
)
def test_decisions_providers_are_discriminated_and_require_explicit_fields(provider, base_url, model, key_env):
    with pytest.raises(ValidationError):
        TypeAdapter(PrefilterProfile).validate_python({"provider": provider})
    profile = TypeAdapter(PrefilterProfile).validate_python(
        {"provider": provider, "base_url": base_url, "model": model, "api_key_env": key_env}
    )
    assert (profile.provider, profile.base_url, profile.model, profile.api_key_env) == (
        provider,
        base_url,
        model,
        key_env,
    )
    with pytest.raises(ValidationError):
        TypeAdapter(PrefilterProfile).validate_python(
            {"provider": provider, "base_url": "ftp://x", "model": model, "api_key_env": key_env}
        )
