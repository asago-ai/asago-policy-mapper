"""Parametrized tests for score provenance, confidence_source, null scores, and accepted_by labels."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from asago_policy_mapper.extract import index as index_mod
from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.merge import merge_matches
from asago_policy_mapper.extract.models import (
    EvidenceSpan,
    ExtractionResult,
    RetrievalConfig,
    RetrievalScores,
    RetrievalStats,
)
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.retrieve import ChunkResult, determine_accepted_by, retrieve_chunk
from asago_policy_mapper.llm import LLMConfig
from tests.fakes import StubIndex, make_candidate, make_risk_match


def _cand(rid: str = "R-1", *, ce: float = 0.85, rrf: float = 0.03, bm25_rank: int = 1, **extra):
    return make_candidate(
        rid,
        risk_name=f"Risk {rid}",
        risk_description="desc",
        bm25_rank=bm25_rank,
        cross_encoder_score=ce,
        rrf_score=rrf,
        **extra,
    )


def _match(
    rid: str = "R-1",
    *,
    confidence: float | None = 0.85,
    confidence_source: str = "cross_encoder",
    accepted_by: str = "threshold",
    ce_score: float | None = 0.85,
    ce_source: str | None = "cross_encoder",
    rrf: float = 0.04,
    chunk_index: int = 0,
):
    return make_risk_match(
        rid,
        risk_name=f"Risk {rid}",
        risk_description="desc",
        taxonomy="",
        confidence=confidence,
        confidence_source=confidence_source,
        accepted_by=accepted_by,
        evidence=[EvidenceSpan(text="quote", document="doc.md", chunk_index=chunk_index, cross_encoder_score=0.8)],
        scores=RetrievalScores(
            bm25_rank=1,
            embedding_distance=0.1,
            cross_encoder_score=ce_score,
            cross_encoder_source=ce_source,  # type: ignore[arg-type]
            rrf_score=rrf,
        ),
    )


# --- Schema invariants & defaults ---


def test_schema_version_defaults_and_numeric_confidence_requires_source():
    res = ExtractionResult(
        risks=[],
        source_documents=[],
        retrieval_stats=RetrievalStats(
            total_chunks=0, total_candidates_retrieved=0, auto_accepted=0, llm_judged=0, grounding_filtered=0
        ),
    )
    assert res.version == "0.4"
    c = _cand()
    assert c.rerank_source is None
    assert c.accepted_by is None

    with pytest.raises(ValidationError, match="confidence_source"):
        _match(confidence=0.5, confidence_source="none")
    # Null confidence with source "none" is valid.
    m = _match(confidence=None, confidence_source="none", ce_score=None, ce_source=None)
    assert m.confidence is None and m.confidence_source == "none"


# --- build_risk_match & confidence derivation table ---


@pytest.mark.parametrize(
    ("rerank_source", "ce", "rrf", "use_ce", "expected_conf", "expected_src", "expected_ce_score", "expected_ce_src"),
    [
        ("cross_encoder", 0.85, 0.03, True, 0.85, "cross_encoder", 0.85, "cross_encoder"),
        ("cross_encoder", 0.0, 0.03, True, 0.0, "cross_encoder", 0.0, "cross_encoder"),
        ("colbert", 0.72, 0.03, True, 0.72, "colbert", 0.72, "colbert"),
        (None, 0.0, 0.03, True, None, "none", None, None),
        (None, 0.0, 0.03, False, 0.03, "rrf", None, None),
        ("cross_encoder", 0.8, 0.03, False, 0.03, "rrf", 0.8, "cross_encoder"),
    ],
)
def test_build_risk_match_confidence_and_score_provenance(
    rerank_source, ce, rrf, use_ce, expected_conf, expected_src, expected_ce_score, expected_ce_src
):
    c = _cand("R-1", ce=ce, rrf=rrf, rerank_source=rerank_source, accepted_by="rank")
    m = pipeline.build_risk_match(
        c,
        taxonomy="t",
        accepted_by="rank",
        grounding_confidence="high",
        evidence=[],
        use_cross_encoder=use_ce,
    )
    assert m.confidence == expected_conf
    assert m.confidence_source == expected_src
    assert m.scores.cross_encoder_score == expected_ce_score
    assert m.scores.cross_encoder_source == expected_ce_src


def test_build_expansion_matches_sets_null_confidence():
    matches = pipeline._build_expansion_matches(
        {"R-EXP": ([], "medium")},
        StubIndex(),
        {"R-EXP": {"name": "Exp", "description": "d"}},
    )
    assert len(matches) == 1
    assert matches[0].confidence is None
    assert matches[0].confidence_source == "none"
    assert matches[0].accepted_by == "expansion"


# --- Reranker stamping & BM25 rescue measurement survival ---


def test_rerank_and_bm25_rescue_preserve_measured_scores_and_sources():
    idx = object.__new__(index_mod.RiskIndex)
    idx._colbert = None
    score_by_name = {"Risk R-ZERO": 0.0, "Risk R-TOP": 0.9, "Risk R-NAN": float("nan")}
    idx._cross_encoder = SimpleNamespace(
        predict=lambda pairs: np.array([score_by_name[p[0].split(":")[0]] for p in pairs])
    )
    idx._remote_cross_encoder = None
    idx._is_nli = False
    idx._score_normalizer = lambda x: x

    c0 = _cand("R-ZERO", bm25_rank=2, ce=0.0)
    c1 = _cand("R-TOP", bm25_rank=3, ce=0.0)
    c2 = _cand("R-NAN", bm25_rank=1, ce=0.0)
    idx.search_bm25 = lambda q, top_k=100: [c2, c0, c1]
    idx.search_semantic = lambda q, top_k=100: [c1, c0, c2]

    # top_k=2 keeps R-TOP (skipping R-NAN); BM25 rescue brings back R-ZERO (measured 0.0) and R-NAN (unmeasured).
    out = idx.hybrid_search("q", top_k=2, bm25_rescue_rank=2, rerank=True)
    by_id = {c.risk_id: c for c in out}
    assert by_id["R-TOP"].rerank_source == "cross_encoder" and by_id["R-TOP"].cross_encoder_score == 0.9
    assert by_id["R-ZERO"].rerank_source == "cross_encoder" and by_id["R-ZERO"].cross_encoder_score == 0.0
    assert by_id["R-NAN"].rerank_source is None and by_id["R-NAN"].cross_encoder_score == 0.0

    # RRF-only search leaves rerank_source unset.
    rrf_only = idx.hybrid_search("q", top_k=3, rrf_min_score=0.0, rerank=False)
    assert all(c.rerank_source is None for c in rrf_only)


def test_rescue_requires_measured_scores_map():
    with pytest.raises(TypeError):
        index_mod._rescue_and_merge_scores([], [], 5)  # type: ignore[call-arg]


def test_rescue_preserves_unmapped_reranked_and_skips_rescue_when_disabled():
    unmapped = _cand("R-EXTRA", ce=0.7, rrf=0.01, bm25_rank=9, rerank_source="cross_encoder")
    rrf_only = _cand("R-BM25", ce=0.0, rrf=0.02, bm25_rank=1)
    reranked_in = [unmapped]
    out = index_mod._rescue_and_merge_scores(reranked_in, [rrf_only], 0, {})
    assert [c.risk_id for c in out] == ["R-EXTRA"]
    assert out[0] == unmapped
    assert reranked_in == [unmapped]  # caller list not mutated


def test_run_judge_resolves_default_plan_and_handles_empty_borderline():
    cr = ChunkResult(
        chunk_index=0, source="doc.md", page=1, section="S", accepted=[], borderline=[], borderline_judged=[], stats={}
    )
    cfg = LLMConfig(base_url="http://localhost:8000/v1", model="m", api_key="none", max_concurrent=1)
    out = pipeline._run_judge([cr], [], None, cfg, RetrievalConfig(query_gen=False), [])
    assert len(out) == 1 and out[0].borderline_judged == []


# --- Stamping accepted_by across retrieve_chunk, query_gen, and non-mutation ---


@pytest.mark.parametrize(
    ("use_ce", "threshold_high", "expected_label"),
    [
        (False, None, "rrf"),
        (True, None, "rank"),
        (True, 0.5, "threshold"),
    ],
)
def test_retrieve_chunk_stamps_accepted_by_without_mutating_inputs(use_ce, threshold_high, expected_label):
    chunks = [Chunk(text="Policy text.", source="doc.md", page=1, section="S", index=0)]
    c_in = _cand("R-1", ce=0.9, rrf=0.04, rerank_source="cross_encoder" if use_ce else None)
    stub = StubIndex([c_in])
    cr = retrieve_chunk(chunks, 0, stub, use_cross_encoder=use_ce, threshold_high=threshold_high)
    assert cr.accepted[0].accepted_by == expected_label
    assert determine_accepted_by(cr.accepted[0]) == expected_label
    assert c_in.accepted_by is None  # input candidate not mutated


def test_merge_query_candidates_stamps_query_gen_without_mutating_shared_candidates():
    chunks = [Chunk(text=f"C{i}", source="doc.md", page=1, section="S", index=i) for i in range(2)]
    c = _cand("R-1")
    qr = SimpleNamespace(query="q", chunk_indices=[0, 1], section="S")
    crs = [None, None]
    pipeline._merge_query_candidates(crs, chunks, qr, [c])
    assert c.accepted_by is None
    assert crs[0].accepted[0].accepted_by == "query_gen"
    assert crs[1].accepted[0].accepted_by == "query_gen"


# --- Variant inheritance & merge handling of null confidence ---


@pytest.mark.parametrize(
    ("parent_conf", "parent_src", "parent_ce", "parent_ce_src", "expected_conf", "expected_src"),
    [
        (0.85, "cross_encoder", 0.85, "cross_encoder", 0.85, "cross_encoder"),
        (0.75, "colbert", 0.75, "colbert", 0.75, "colbert"),
        (None, "none", None, None, None, "none"),
        (0.04, "rrf", None, None, 0.04, "rrf"),
        (0.04, "rrf", 0.65, "cross_encoder", 0.04, "rrf"),
    ],
)
def test_variant_grounding_inherits_parent_score_semantics(
    monkeypatch, parent_conf, parent_src, parent_ce, parent_ce_src, expected_conf, expected_src
):
    parent = _match(
        "P",
        confidence=parent_conf,
        confidence_source=parent_src,
        ce_score=parent_ce,
        ce_source=parent_ce_src,
        rrf=0.04,
    )
    chunks = [Chunk(text="chunk text", source="doc.md", page=1, section="S", index=0)]
    variant_map = {"P": [{"risk_id": "P---v1", "name": "V1", "description": "d", "taxonomy": "t"}]}
    monkeypatch.setattr(
        pipeline,
        "ground_variants",
        lambda **kw: {"P---v1": ([EvidenceSpan(text="q", document="doc.md", chunk_index=0)], "high")},
    )
    cfg = LLMConfig(base_url="http://localhost:8000/v1", model="m", api_key="none", max_concurrent=1)
    out, removed = pipeline._run_variant_grounding([parent], chunks, variant_map, None, cfg, [], stage="grounding")
    assert removed == []
    assert len(out) == 1
    v = out[0]
    assert v.scores_inherited_from == "P"
    assert v.confidence == expected_conf
    assert v.confidence_source == expected_src
    assert v.scores.cross_encoder_score == parent_ce
    assert v.scores.cross_encoder_source == parent_ce_src


def test_merge_orders_numeric_confidence_ahead_of_null():
    m_null = _match("R-NULL", confidence=None, confidence_source="none", ce_score=None, ce_source=None)
    m_neg = _match("R-NEG", confidence=-1.0, confidence_source="cross_encoder", ce_score=-1.0)
    m_same_hi = _match("R-SAME", confidence=0.6, confidence_source="cross_encoder", ce_score=0.6)
    m_same_null = _match("R-SAME", confidence=None, confidence_source="none", ce_score=None, ce_source=None)

    merged = merge_matches([m_null, m_neg, m_same_null, m_same_hi])
    assert [m.risk_id for m in merged] == ["R-SAME", "R-NEG", "R-NULL"]
    assert merged[0].confidence == 0.6
    assert merged[-1].confidence is None
