"""Tests for variant-selective grounding, expansion grounding, and RemovedVariantGroup records."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.attribute import ground_variants
from asago_policy_mapper.extract.models import (
    EvidenceSpan,
    ExtractionResult,
    LLMCallRecord,
    RemovedVariantGroup,
    RetrievalConfig,
    RetrievalScores,
    RetrievalStats,
    RiskMatch,
    ScoredCandidate,
    _RiskEvidence,
    _RiskEvidenceList,
)
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.pipeline import (
    PipelineInvariantError,
    _assert_no_synthetic_parents,
    _build_expansion_matches,
    _build_found_risk_chunks,
    _ground_expansion_group,
    _ground_expansion_group_multi,
    _ground_variants_one,
    _reconcile_removed_groups,
    _run_expansion,
    _run_variant_grounding,
)
from asago_policy_mapper.extract.retrieve import ChunkResult
from asago_policy_mapper.llm import CallOutcome, LLMConfig
from asago_policy_mapper.prompts import render_prompt
from tests.fakes import FakeRisk, StubIndex, make_fake_ground, make_mock_client, patch_pipeline

PARENT_ID = "unauthorized-processing"
VARIANTS = [
    {"risk_id": f"{PARENT_ID}---biometric", "name": "Biometric", "description": "Biometric data.", "taxonomy": "t"},
    {"risk_id": f"{PARENT_ID}---health", "name": "Health", "description": "Health data.", "taxonomy": "t"},
]
VARIANT_MAP = {PARENT_ID: VARIANTS}


def _cfg(max_concurrent: int = 1) -> LLMConfig:
    return LLMConfig(base_url="http://localhost:8000/v1", model="test-model", max_concurrent=max_concurrent)


def _chunks(texts: list[str]) -> list[Chunk]:
    return [Chunk(text=t, source="policy.pdf", page=i + 1, section=f"S{i}", index=i) for i, t in enumerate(texts)]


def _match(
    rid: str = PARENT_ID,
    *,
    chunk_index: int | None = 0,
    with_evidence: bool = True,
    accepted_by: str = "threshold",
) -> RiskMatch:
    ev = (
        [EvidenceSpan(text="quote", document="policy.pdf", chunk_index=chunk_index, cross_encoder_score=0.9)]
        if with_evidence
        else []
    )
    return RiskMatch(
        risk_id=rid,
        risk_name=f"Name {rid}",
        risk_description="desc",
        taxonomy="t",
        confidence=0.85,
        confidence_source="cross_encoder",
        grounding_confidence="high",
        accepted_by=accepted_by,  # type: ignore[arg-type]
        evidence=ev,
        scores=RetrievalScores(
            bm25_rank=2,
            embedding_distance=0.1,
            cross_encoder_score=0.85,
            cross_encoder_source="cross_encoder",
            rrf_score=0.04,
        ),
    )


# --- ground_variants unit tests ---


def test_ground_variants_selective_filtering_and_call_record():
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(
                items=[
                    _RiskEvidence(
                        risk_id=VARIANTS[0]["risk_id"], grounded=True, confidence="high", quotes=["bio quote", "  "]
                    ),
                    _RiskEvidence(risk_id=VARIANTS[1]["risk_id"], grounded=False, confidence="low", quotes=["ignored"]),
                    _RiskEvidence(risk_id="unknown-id", grounded=True, confidence="high", quotes=["ignored"]),
                ]
            )
        )
    )
    records: list[LLMCallRecord] = []
    res = ground_variants("text", PARENT_ID, "Parent", "desc", VARIANTS, client, "m", "doc.pdf", 0, records=records)
    assert list(res.keys()) == [VARIANTS[0]["risk_id"]]
    assert [e.text for e in res[VARIANTS[0]["risk_id"]][0]] == ["bio quote"]
    assert len(records) == 1 and records[0].stage == "variant_grounding"
    assert ground_variants("text", PARENT_ID, "Parent", "desc", [], client, "m", "doc.pdf", 0) == {}


def test_ground_variants_prompt_renders_all_fields():
    msgs = render_prompt(
        "ground_variants",
        {
            "chunk_text": "Chunk text",
            "parent_id": PARENT_ID,
            "parent_name": "P",
            "parent_description": "D",
            "variants": VARIANTS,
        },
    )
    user_msg = msgs[-1]["content"]
    assert PARENT_ID in user_msg and VARIANTS[0]["risk_id"] in user_msg and "Chunk text" in user_msg


def test_ground_variants_one_returns_attempted_flag():
    chunks = _chunks(["Biometric passage."])
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(
                items=[
                    _RiskEvidence(
                        risk_id=VARIANTS[0]["risk_id"], grounded=True, confidence="high", quotes=["Biometric"]
                    )
                ]
            )
        )
    )
    _, grounded, attempted = _ground_variants_one(_match(), chunks, VARIANT_MAP, client, "m", [])
    assert attempted is True and list(grounded.keys()) == [VARIANTS[0]["risk_id"]]

    _, g_no_var, att_no_var = _ground_variants_one(_match("other"), chunks, VARIANT_MAP, client, "m", [])
    assert g_no_var == {} and att_no_var is False

    _, g_no_ev, att_no_ev = _ground_variants_one(_match(with_evidence=False), chunks, VARIANT_MAP, client, "m", [])
    assert g_no_ev == {} and att_no_ev is False


# --- _run_variant_grounding & RemovedVariantGroup records ---


def test_run_variant_grounding_partitions_inherits_scores_and_uses_chunk_contexts():
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(
                items=[
                    _RiskEvidence(risk_id=VARIANTS[1]["risk_id"], grounded=True, confidence="medium", quotes=["health"])
                ]
            )
        )
    )
    parent = _match(PARENT_ID, chunk_index=0)
    non_parent = _match("atlas-bias", chunk_index=0)
    matches, removed = _run_variant_grounding(
        [parent, non_parent],
        _chunks(["raw chunk"]),
        VARIANT_MAP,
        client,
        _cfg(),
        [],
        chunk_contexts=["enriched context"],
        stage="grounding",
    )
    assert removed == []
    assert [m.risk_id for m in matches] == ["atlas-bias", VARIANTS[1]["risk_id"]]
    v = matches[1]
    assert v.scores_inherited_from == PARENT_ID
    assert v.scores.cross_encoder_score == parent.scores.cross_encoder_score
    assert "enriched context" in client.complete.call_args.kwargs["messages"][-1]["content"]

    # No parents returns unchanged with no removals.
    same, rem2 = _run_variant_grounding(
        [non_parent], _chunks(["x"]), VARIANT_MAP, client, _cfg(), [], stage="grounding"
    )
    assert same == [non_parent] and rem2 == []


@pytest.mark.parametrize(
    ("parent_matches", "grounded_per_call", "expected_reason", "expected_attempted"),
    [
        ([_match(PARENT_ID, with_evidence=True)], [{}], "no_variant_grounded", [v["risk_id"] for v in VARIANTS]),
        ([_match(PARENT_ID, with_evidence=False)], [], "no_parent_evidence", []),
        ([_match(PARENT_ID, chunk_index=None)], [], "no_parent_evidence", []),
        # Multi-chunk: one chunk has no evidence, another attempts and grounds nothing -> no_variant_grounded.
        (
            [_match(PARENT_ID, with_evidence=False), _match(PARENT_ID, with_evidence=True)],
            [{}],
            "no_variant_grounded",
            [v["risk_id"] for v in VARIANTS],
        ),
    ],
)
def test_run_variant_grounding_emits_removal_records(
    monkeypatch, parent_matches, grounded_per_call, expected_reason, expected_attempted
):
    replies = iter(grounded_per_call)
    monkeypatch.setattr(pipeline, "ground_variants", lambda **kw: next(replies))
    matches, removed = _run_variant_grounding(
        parent_matches, _chunks(["passage"]), VARIANT_MAP, MagicMock(), _cfg(), [], stage="grounding"
    )
    assert matches == []
    assert removed == [
        RemovedVariantGroup(
            parent_id=PARENT_ID,
            stage="grounding",
            reason=expected_reason,
            attempted_variant_ids=expected_attempted,
        )
    ]


def test_multi_chunk_parent_one_grounded_emits_no_removal_record(monkeypatch):
    replies = iter([{}, {VARIANTS[0]["risk_id"]: ([EvidenceSpan(text="q", document="d", chunk_index=1)], "high")}])
    monkeypatch.setattr(pipeline, "ground_variants", lambda **kw: next(replies))
    matches, removed = _run_variant_grounding(
        [_match(PARENT_ID, chunk_index=0), _match(PARENT_ID, chunk_index=1)],
        _chunks(["c0", "c1"]),
        VARIANT_MAP,
        MagicMock(),
        _cfg(),
        [],
        stage="grounding",
    )
    assert [m.risk_id for m in matches] == [VARIANTS[0]["risk_id"]]
    assert removed == []


# --- Serialization exclude_if, reconciliation, and no-synthetic-parents invariant ---


def test_removed_variant_groups_exclude_if_empty_and_present_when_nonempty():
    stats = RetrievalStats(
        total_chunks=1, total_candidates_retrieved=1, auto_accepted=1, llm_judged=0, grounding_filtered=0
    )
    empty_res = ExtractionResult(risks=[], source_documents=[], retrieval_stats=stats)
    assert "removed_variant_groups" not in empty_res.model_dump()

    rec = RemovedVariantGroup(
        parent_id=PARENT_ID,
        stage="grounding",
        reason="no_variant_grounded",
        attempted_variant_ids=[VARIANTS[0]["risk_id"]],
    )
    nonempty_res = ExtractionResult(risks=[], source_documents=[], retrieval_stats=stats, removed_variant_groups=[rec])
    assert nonempty_res.model_dump()["removed_variant_groups"] == [rec.model_dump()]


def test_reconcile_removed_groups_and_assert_no_synthetic_parents():
    rec = RemovedVariantGroup(
        parent_id=PARENT_ID,
        stage="grounding",
        reason="no_variant_grounded",
        attempted_variant_ids=[VARIANTS[0]["risk_id"]],
    )
    # Reconcile drops the removal record when a member variant survived in merged output.
    assert _reconcile_removed_groups([rec], [_match(VARIANTS[0]["risk_id"])], VARIANT_MAP) == []
    assert _reconcile_removed_groups([rec], [_match("unrelated")], VARIANT_MAP) == [rec]

    # Synthetic parent invariant raises when check=True and allows when check=False.
    with pytest.raises(PipelineInvariantError, match=PARENT_ID):
        _assert_no_synthetic_parents([_match(PARENT_ID)], VARIANT_MAP, check=True)
    _assert_no_synthetic_parents([_match(PARENT_ID)], VARIANT_MAP, check=False)


# --- Expansion helpers & variant grounding in expansion stage ---


def test_expansion_helpers_and_variant_grounding_stage():
    chunks = _chunks(["c0", "c1"])
    group = SimpleNamespace(
        chunk_indices=[0], risk_lookup={"R-1": {"risk_id": "R-1", "name": "R1", "description": "d"}}
    )
    with patch(
        "asago_policy_mapper.extract.pipeline.ground_risk_group", return_value={"R-1": ([], "high")}
    ) as mock_grg:
        assert _ground_expansion_group(group, chunks, ["doc.md"], MagicMock(), _cfg(), None) == {"R-1": ([], "high")}
        mock_grg.assert_called_once()

    pass_results = [
        {"R-1": ([EvidenceSpan(text="first", document="d", chunk_index=0)], "high")},
        {"R-1": ([EvidenceSpan(text="second", document="d", chunk_index=0)], "low")},
    ]
    with patch("asago_policy_mapper.extract.pipeline.ground_risk_group", side_effect=pass_results):
        merged = _ground_expansion_group_multi(group, chunks, ["doc.md"], MagicMock(), _cfg(), None, passes=2)
    assert merged["R-1"][0][0].text == "first" and merged["R-1"][1] == "high"

    exp_matches = _build_expansion_matches(
        {"R-1": ([EvidenceSpan(text="q", document="d", chunk_index=0)], "high")},
        StubIndex(taxonomies={"R-1": "tax-1"}),
        {"R-1": {"name": "R1", "description": "d"}},
    )
    assert exp_matches[0].confidence is None and exp_matches[0].confidence_source == "none"

    cr0 = ChunkResult(
        chunk_index=0,
        source="d",
        page=None,
        section=None,
        accepted=[ScoredCandidate(risk_id="R-1 extra", risk_name="a", risk_description="")],
        borderline=[],
        borderline_judged=[],
        stats={},
    )
    assert _build_found_risk_chunks([_match("R-1", chunk_index=1)], [cr0]) == {"R-1": {0, 1}}

    # _run_expansion returns 3-tuple (merged, stats, removed).
    found = _match("R-FOUND", chunk_index=0)
    risks = [FakeRisk("R-FOUND", is_part_of="grp"), FakeRisk(PARENT_ID, is_part_of="grp")]
    with (
        patch(
            "asago_policy_mapper.extract.pipeline.ground_risk_group",
            return_value={PARENT_ID: ([EvidenceSpan(text="q", document="d", chunk_index=0)], "high")},
        ),
        patch("asago_policy_mapper.extract.pipeline.ground_variants", return_value={}),
    ):
        out_m, stats, exp_removed = _run_expansion(
            risks,
            [found],
            [cr0],
            chunks,
            ["doc.md"],
            StubIndex(variant_map=VARIANT_MAP),
            MagicMock(),
            _cfg(),
            1,
            [],
            variant_map=VARIANT_MAP,
        )
    assert [m.risk_id for m in out_m] == ["R-FOUND"]
    assert stats["expanded_candidates"] == 1
    assert len(exp_removed) == 1 and exp_removed[0].stage == "expansion" and exp_removed[0].parent_id == PARENT_ID


def test_end_to_end_pipeline_records_removed_variant_group(tmp_path, mock_config, monkeypatch):
    doc = tmp_path / "policy.md"
    doc.write_text(
        "Organizations must audit training data for bias and enforce strict privacy controls "
        "whenever automated models evaluate individuals in production workflows."
    )
    cand = ScoredCandidate(
        risk_id=PARENT_ID,
        risk_name="Parent",
        risk_description="d",
        cross_encoder_score=0.9,
        rerank_source="cross_encoder",
    )
    patch_pipeline(monkeypatch, StubIndex([cand], variant_map=VARIANT_MAP), ground_fn=make_fake_ground({PARENT_ID}))
    monkeypatch.setattr(pipeline, "ground_variants", lambda **kw: {})

    res = pipeline.run_extraction(
        [doc],
        make_mock_client(),
        mock_config,
        [FakeRisk(VARIANTS[0]["risk_id"]), FakeRisk(VARIANTS[1]["risk_id"])],
        RetrievalConfig(
            query_gen=False, no_judge=True, expand_siblings=False, no_causal_synthesis=True, grounding_passes=1
        ),
    )
    assert res.risks == []
    assert len(res.removed_variant_groups) == 1
    assert res.removed_variant_groups[0].parent_id == PARENT_ID
    assert res.removed_variant_groups[0].reason == "no_variant_grounded"
