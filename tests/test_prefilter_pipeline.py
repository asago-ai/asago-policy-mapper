"""Tests for pre-grounding filter orchestration in extract/prefilter.py and extract/pipeline.py."""

from __future__ import annotations

import json
import logging

import pytest
from fakes import (
    FakeRisk,
    ScriptedAssessor,
    StubIndex,
    json_transport,
    make_candidate,
    make_fake_ground,
    make_mock_client,
    patch_pipeline,
)

from asago_policy_mapper.assessors.http_probability import HttpProbabilityAssessor, ProbabilityEndpoint
from asago_policy_mapper.extract.models import RetrievalConfig
from asago_policy_mapper.extract.pipeline import GroundingPrefilter, run_extraction
from asago_policy_mapper.extract.prefilter import prefilter_metadata
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    Decision,
    DropThreshold,
)

POLICY_TEXT = (
    "AI policy covering data governance, privacy protections, bias testing, "
    "and model security controls across all machine learning workflows."
)


def _cand(rid: str, score: float = 0.9):
    return make_candidate(
        rid,
        risk_name=f"Risk {rid}",
        risk_description=f"Description for {rid}.",
        cross_encoder_score=score,
        rrf_score=0.05,
        bm25_rank=1,
    )


def _retrieval(**overrides) -> RetrievalConfig:
    defaults = {
        "query_gen": False,
        "use_cross_encoder": False,
        "no_judge": True,
        "no_grounding": False,
        "expand_siblings": False,
        "no_causal_synthesis": True,
        "grounding_passes": 1,
    }
    defaults.update(overrides)
    return RetrievalConfig(**defaults)


def _run(
    tmp_path,
    mock_config,
    monkeypatch,
    cand_ids,
    *,
    grounded: set[str] | None = None,
    prefilter: GroundingPrefilter | None = None,
    risks=None,
    variant_map=None,
    seen_ids=None,
    seen_contexts=None,
    retrieval_overrides: dict | None = None,
):
    doc = tmp_path / "policy.md"
    doc.write_text(POLICY_TEXT, encoding="utf-8")
    index = StubIndex([_cand(rid) for rid in cand_ids], variant_map=variant_map)
    patch_pipeline(
        monkeypatch,
        index,
        ground_fn=make_fake_ground(grounded, seen_ids=seen_ids, seen_contexts=seen_contexts),
    )
    return run_extraction(
        documents=[doc],
        client=make_mock_client(),
        config=mock_config,
        risks=risks if risks is not None else [FakeRisk(rid) for rid in (cand_ids or ["R-1"])],
        retrieval=_retrieval(**(retrieval_overrides or {})),
        ocr=False,
        prefilter=prefilter,
    )


def test_prefilter_off_serializes_without_prefilter_keys(tmp_path, mock_config, monkeypatch):
    result = _run(tmp_path, mock_config, monkeypatch, ["R-1", "R-2"], grounded={"R-1"})
    raw = json.loads(result.model_dump_json())
    assert "decision_calls" not in raw
    assert "prefilter_ran" not in raw
    assert "prefilter" not in raw["metadata"]
    assert "prefilter_dropped" not in raw["retrieval_stats"]
    assert raw["retrieval_stats"]["grounding_filtered"] == 1
    assert "dropped_by" not in raw["grounding_filtered_candidates"][0]


def test_prefilter_refuses_no_grounding(tmp_path, mock_config):
    doc = tmp_path / "policy.md"
    doc.write_text(POLICY_TEXT, encoding="utf-8")
    assessor = ScriptedAssessor({"R-1": 0.5})
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    with pytest.raises(ValueError, match="requires grounding"):
        run_extraction(
            documents=[doc],
            client=make_mock_client(),
            config=mock_config,
            risks=[FakeRisk("R-1")],
            retrieval=_retrieval(no_grounding=True),
            ocr=False,
            prefilter=pf,
        )


def test_prefilter_drops_low_p_before_grounding_and_records_provenance(tmp_path, mock_config, monkeypatch):
    seen_ids: list[list[str]] = []
    seen_contexts: list[str] = []
    assessor = ScriptedAssessor({"R-keep": 0.85, "R-drop": 0.03, "R-ground-reject": 0.70})
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    result = _run(
        tmp_path,
        mock_config,
        monkeypatch,
        ["R-keep", "R-drop", "R-ground-reject"],
        grounded={"R-keep"},
        prefilter=pf,
        seen_ids=seen_ids,
        seen_contexts=seen_contexts,
    )

    assert seen_ids == [["R-keep", "R-ground-reject"]]
    assert assessor.calls[0][0] is GROUNDING_LIKELIHOOD_QUESTION_V1
    assert assessor.calls[0][1] == seen_contexts[0]
    assert result.retrieval_stats.prefilter_dropped == 1
    assert result.retrieval_stats.grounding_filtered == 1
    assert [r.risk_id for r in result.risks] == ["R-keep"]

    (pf_drop,) = [c for c in result.grounding_filtered_candidates if c.dropped_by == "prefilter"]
    assert (pf_drop.risk_id, pf_drop.score, pf_drop.reason, pf_drop.accepted_by) == ("R-drop", 0.03, "p<=0.10", "rrf")
    assert result.decision_calls is not None and len(result.decision_calls) == 1
    assert result.decision_calls[0].requests[0]["synthesized"] is True
    assert result.decision_calls[0].responses is None
    assert result.decision_calls[0].decision is not None
    assert result.decision_calls[0].decision.rule_id == "drop-threshold/1"
    assert result.metadata["prefilter"]["threshold"] == 0.10
    assert result.metadata["prefilter"]["assessor_id"] == "scripted:test"


def test_prefilter_with_zero_candidates_emits_empty_decision_calls_and_zero_drops(tmp_path, mock_config, monkeypatch):
    assessor = ScriptedAssessor({})
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    result = _run(tmp_path, mock_config, monkeypatch, [], prefilter=pf)
    raw = json.loads(result.model_dump_json())
    assert raw["decision_calls"] == []
    assert raw["retrieval_stats"]["prefilter_dropped"] == 0
    assert assessor.calls == []


def test_prefilter_flags_variant_parent_and_blocks_variant_grounding_when_dropped(tmp_path, mock_config, monkeypatch):
    variant_map = {"parent-1": [{"risk_id": "parent-1---a", "name": "A", "description": "desc a", "taxonomy": "t"}]}
    seen_ids: list[list[str]] = []
    assessor = ScriptedAssessor({"parent-1": 0.01, "leaf-1": 0.90})
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    result = _run(
        tmp_path,
        mock_config,
        monkeypatch,
        ["parent-1", "leaf-1"],
        grounded={"parent-1", "leaf-1"},
        prefilter=pf,
        risks=[FakeRisk("parent-1---a"), FakeRisk("leaf-1")],
        variant_map=variant_map,
        seen_ids=seen_ids,
    )

    cases_by_id = {c.risk_id: c for c in assessor.calls[0][2]}
    assert cases_by_id["parent-1"].is_variant_parent is True
    assert cases_by_id["leaf-1"].is_variant_parent is False
    assert seen_ids == [["leaf-1"]]
    assert [r.risk_id for r in result.risks] == ["leaf-1"]


@pytest.mark.parametrize(
    ("redacts", "raw_msg", "expected_detail"),
    [
        (True, "upstream failed [redacted]", "upstream failed [redacted]"),
        (True, "", "RuntimeError"),
        (False, "raw secret sk-LEAKED", "RuntimeError"),
    ],
)
def test_prefilter_fail_open_respects_redacts_escaping_exceptions_trust_boundary(
    tmp_path, mock_config, monkeypatch, caplog, redacts, raw_msg, expected_detail
):
    seen_ids: list[list[str]] = []
    assessor = ScriptedAssessor(error=RuntimeError(raw_msg), redacts_escaping_exceptions=redacts)
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    with caplog.at_level(logging.WARNING, logger="asago_policy_mapper.extract.prefilter"):
        result = _run(tmp_path, mock_config, monkeypatch, ["R-1"], grounded={"R-1"}, prefilter=pf, seen_ids=seen_ids)

    assert seen_ids == [["R-1"]]
    assert result.decision_calls is not None
    item = result.decision_calls[0].decision.items[0]
    assert item.keep is True
    assert item.answers == [{"kind": "no_answer", "reason": "error", "detail": expected_detail}]
    assert "sk-LEAKED" not in caplog.text


def test_prefilter_fails_open_when_rule_omits_or_conflicts_on_cases(tmp_path, mock_config, monkeypatch):
    seen_ids: list[list[str]] = []

    class _QuirkyRule:
        rule_id = "quirky/1"

        def decide(self, cases, batch):
            return [
                Decision("R-conflict", False, "drop"),
                Decision("R-conflict", True, "keep"),
                Decision("R-drop", False, "drop"),
            ]

    assessor = ScriptedAssessor({"R-omitted": 0.01, "R-conflict": 0.01, "R-drop": 0.01})
    pf = GroundingPrefilter(assessor=assessor, rule=_QuirkyRule())

    result = _run(
        tmp_path,
        mock_config,
        monkeypatch,
        ["R-omitted", "R-conflict", "R-drop"],
        prefilter=pf,
        seen_ids=seen_ids,
    )
    assert seen_ids == [["R-omitted", "R-conflict"]]
    assert result.metadata["prefilter"]["threshold"] is None


def test_prefilter_end_to_end_with_real_http_assessor_and_exchange_isolation(tmp_path, mock_config, monkeypatch):
    seen_ids: list[list[str]] = []
    score_map = {"R-1": 0.80, "R-2": 0.02, "R-3": 0.50}
    transport, _ = json_transport(
        lambda _req, body: {"scores": [{"id": item["id"], "p": score_map[item["id"]]} for item in body["items"]]}
    )
    ep = ProbabilityEndpoint(base_url="http://localhost:8090", model="m1", api_key_env="K", max_batch=2)
    assessor = HttpProbabilityAssessor(ep, api_key="", transport=transport)
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    result = _run(
        tmp_path,
        mock_config,
        monkeypatch,
        ["R-1", "R-2", "R-3"],
        grounded={"R-1", "R-3"},
        prefilter=pf,
        seen_ids=seen_ids,
    )

    assert seen_ids == [["R-1", "R-3"]]
    assert result.decision_calls is not None
    rec = result.decision_calls[0]
    assert isinstance(rec.requests, list) and len(rec.requests) == 2
    assert all("synthesized" not in req for req in rec.requests)
    assert rec.responses is not None and len(rec.responses) == 2
    assert result.metadata["prefilter"]["endpoint_host"] == "localhost"


def test_prefilter_metadata_in_process_suppresses_endpoint_host():
    assessor = ScriptedAssessor({}, in_process=True, endpoint_host="ignored.host", sends_offsite=False)
    meta = prefilter_metadata(GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.2)))
    assert meta["endpoint_host"] is None
    assert meta["sends_offsite"] is False
    assert meta["threshold"] == 0.2


def test_prefilter_exchange_request_is_deep_copied(tmp_path, mock_config, monkeypatch):
    shared_exchange = {"requests": [{"context": "ctx", "items": [{"id": "R-1"}]}], "responses": []}
    assessor = ScriptedAssessor({"R-1": 0.9}, exchange=shared_exchange)
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))

    result = _run(tmp_path, mock_config, monkeypatch, ["R-1"], grounded={"R-1"}, prefilter=pf)
    assert result.decision_calls is not None
    result.decision_calls[0].requests[0]["items"][0]["id"] = "MUTATED"
    assert shared_exchange["requests"][0]["items"][0]["id"] == "R-1"
