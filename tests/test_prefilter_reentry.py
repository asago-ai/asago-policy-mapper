"""Tests for prefilter-drop reentry accounting in sibling expansion and negative mining."""

from __future__ import annotations

import json

from fakes import (
    FakeRisk,
    ScriptedAssessor,
    StubIndex,
    make_candidate,
    make_fake_ground,
    make_mock_client,
    patch_pipeline,
)

from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.models import EvidenceSpan, RetrievalConfig
from asago_policy_mapper.extract.pipeline import GroundingPrefilter, run_extraction
from asago_policy_mapper.screening import DropThreshold

POLICY_TEXT = (
    "AI policy discussing fairness, bias, biometric processing, data privacy, "
    "governance controls, and risk oversight across all machine learning models."
)


def _cand(rid: str):
    return make_candidate(
        rid,
        risk_name=f"Risk {rid}",
        risk_description=f"Description for {rid}.",
        cross_encoder_score=0.9,
        rrf_score=0.05,
        bm25_rank=1,
    )


def _run_reentry(
    tmp_path,
    mock_config,
    monkeypatch,
    risks,
    cand_ids,
    scores,
    *,
    variant_map=None,
    expand_grounded: tuple[str, str, str] | None = None,
):
    doc = tmp_path / "policy.md"
    doc.write_text(POLICY_TEXT)
    index = StubIndex([_cand(rid) for rid in cand_ids], variant_map=variant_map)
    patch_pipeline(monkeypatch, index, ground_fn=make_fake_ground({"r-keep"}))
    if expand_grounded is not None:
        rid, quote, conf = expand_grounded
        monkeypatch.setattr(
            pipeline,
            "ground_risk_group",
            lambda chunks, chunk_indices, risks, client, model, document, records=None, system_scope=None: {
                rid: ([EvidenceSpan(text=quote, document=document, chunk_index=0)], conf)
            },
        )
    assessor = ScriptedAssessor(scores)
    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.10))
    return run_extraction(
        documents=[doc],
        client=make_mock_client(),
        config=mock_config,
        risks=risks,
        retrieval=RetrievalConfig(
            query_gen=False,
            use_cross_encoder=False,
            no_judge=True,
            no_grounding=False,
            expand_siblings=True,
            expansion_passes=1,
            no_causal_synthesis=True,
            grounding_passes=1,
        ),
        ocr=False,
        prefilter=pf,
    )


def test_expansion_counts_reentered_regular_risks(tmp_path, mock_config, monkeypatch):
    result = _run_reentry(
        tmp_path,
        mock_config,
        monkeypatch,
        [FakeRisk("r-keep", is_part_of="group-1"), FakeRisk("r-drop", is_part_of="group-1")],
        ["r-keep", "r-drop"],
        {"r-keep": 0.9, "r-drop": 0.01},
        expand_grounded=("r-drop", "fairness", "medium"),
    )
    exp = result.metadata["expansion_stats"]
    assert exp["prefilter_reentered"] == 1
    assert exp["prefilter_reentered_grounded"] == 1
    assert "prefilter_reentered_parents" not in exp


def test_expansion_counts_reentered_dropped_variant_parents(tmp_path, mock_config, monkeypatch):
    variant_map = {
        "parent-1": [
            {"risk_id": "parent-1---a", "name": "A", "description": "a", "taxonomy": "t"},
            {"risk_id": "parent-1---b", "name": "B", "description": "b", "taxonomy": "t"},
        ]
    }
    result = _run_reentry(
        tmp_path,
        mock_config,
        monkeypatch,
        [
            FakeRisk("r-keep", is_part_of="group-1"),
            FakeRisk("parent-1---a", is_part_of="group-1"),
            FakeRisk("parent-1---b", is_part_of="group-1"),
        ],
        ["r-keep", "parent-1"],
        {"r-keep": 0.9, "parent-1": 0.02},
        variant_map=variant_map,
        expand_grounded=("parent-1---a", "biometric", "high"),
    )
    exp = result.metadata["expansion_stats"]
    assert exp["prefilter_reentered_parents"] == 1
    assert exp["prefilter_reentered"] == 2
    assert exp["prefilter_reentered_grounded"] == 1


def test_dropped_parent_with_no_expansion_candidates_records_zero_reentry(tmp_path, mock_config, monkeypatch):
    variant_map = {"parent-1": [{"risk_id": "parent-1---a", "name": "A", "description": "a", "taxonomy": "t"}]}
    result = _run_reentry(
        tmp_path,
        mock_config,
        monkeypatch,
        [FakeRisk("r-keep", is_part_of="group-1"), FakeRisk("parent-1---a", is_part_of="other-group")],
        ["r-keep", "parent-1"],
        {"r-keep": 0.9, "parent-1": 0.01},
        variant_map=variant_map,
    )
    exp = result.metadata["expansion_stats"]
    assert exp["prefilter_reentered_parents"] == 0
    assert exp["prefilter_reentered_grounded"] == 0


def test_dspy_ground_negative_miner_excludes_prefilter_drops(tmp_path):
    from experiments.dspy_ground.dataset import _load_pipeline_negatives

    run_dir = tmp_path / "run"
    (run_dir / "pol").mkdir(parents=True)
    (run_dir / "pol" / "risk-extraction.json").write_text(
        json.dumps(
            {
                "grounding_filtered_candidates": [
                    {"risk_id": "R-ground", "chunk_index": 0},
                    {"risk_id": "R-pf", "chunk_index": 0, "dropped_by": "prefilter"},
                ]
            }
        )
    )
    by_chunk = _load_pipeline_negatives(run_dir, "pol")
    assert [c["risk_id"] for c in by_chunk[0]] == ["R-ground"]
