"""Parametrized tests for explicit rerank_unscored handling (zero NaN in domain models)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from asago_policy_mapper.extract import index as index_mod
from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.models import RetrievalConfig, ScoredCandidate
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.retrieve import classify_by_rank, classify_by_threshold, retrieve_chunk
from tests.fakes import FakeRisk, StubIndex, patch_pipeline


def _cand(
    rid: str,
    *,
    score: float = 0.8,
    bm25_rank: int = 0,
    rerank_source: str | None = "cross_encoder",
    rerank_unscored: bool = False,
) -> ScoredCandidate:
    return ScoredCandidate(
        risk_id=rid,
        risk_name=f"Risk {rid}",
        risk_description="desc",
        bm25_rank=bm25_rank,
        cross_encoder_score=score,
        rerank_source=rerank_source,  # type: ignore[arg-type]
        rerank_unscored=rerank_unscored,
    )


def test_scored_candidate_rejects_nan():
    with pytest.raises(ValidationError, match="NaN"):
        ScoredCandidate(risk_id="R-1", risk_name="R1", risk_description="d", cross_encoder_score=float("nan"))


@pytest.mark.parametrize(
    ("raw_scores", "should_raise"),
    [
        ([0.9, 0.5, float("nan")], False),  # 1/3 <= 1 -> ok
        ([0.9, float("nan")], False),  # 1/2 <= 1 -> ok (strictly > half)
        ([0.9, float("nan"), float("nan")], True),  # 2/3 > 1 -> RuntimeError
        ([float("nan"), float("nan")], True),  # 2/2 > 1 -> RuntimeError
    ],
)
def test_rerank_majority_unscored_threshold(raw_scores, should_raise):
    idx = object.__new__(index_mod.RiskIndex)
    idx._colbert = None
    idx._cross_encoder = SimpleNamespace(predict=lambda pairs: np.array(raw_scores, dtype=np.float64))
    idx._remote_cross_encoder = None
    idx._is_nli = False
    idx._score_normalizer = lambda x: x
    cands = [_cand(f"R-{i}", score=0.5, rerank_source="cross_encoder") for i in range(len(raw_scores))]

    if should_raise:
        with pytest.raises(RuntimeError, match="unscored"):
            idx.rerank("text", cands, top_k=10)
    else:
        out = idx.rerank("text", cands, top_k=1)
        # Unscored riders sit after scored top_k, with rerank_unscored=True and rerank_source cleared.
        assert out[0].rerank_unscored is False and out[0].rerank_source == "cross_encoder"
        unscored = [c for c in out if c.rerank_unscored]
        assert len(unscored) == sum(1 for s in raw_scores if np.isnan(s))
        assert all(c.cross_encoder_score == 0.0 and c.rerank_source is None for c in unscored)


@pytest.mark.parametrize("mode", ["rank", "threshold"])
def test_classify_caps_unscored_riders_and_does_not_treat_colbert_bm25_zero_as_unscored(mode):
    scored = [
        _cand("S-HI", score=0.9, rerank_source="cross_encoder"),
        # ColBERT BM25-only candidate: score=0.0, rerank_source=None, rerank_unscored=False!
        _cand("S-ZERO", score=0.0, rerank_source=None, rerank_unscored=False),
    ]
    unscored = [_cand(f"U-{i}", score=0.0, rerank_source=None, rerank_unscored=True) for i in range(4)]
    cands = scored + unscored

    if mode == "rank":
        acc, bord, disc = classify_by_rank(cands, top_n_accept=1, top_n_judge=2, min_score_floor=0.5)
    else:
        acc, bord, disc = classify_by_threshold(cands, threshold_high=0.8, threshold_low=0.5, top_n_judge=2)

    assert [c.risk_id for c in acc] == ["S-HI"]
    assert [c.risk_id for c in bord] == ["U-0", "U-1"]
    assert {c.risk_id for c in disc} == {"S-ZERO", "U-2", "U-3"}


def test_retrieve_chunk_and_pipeline_count_rerank_unscored_and_exclude_from_bm25_rescued(
    tmp_path, mock_config, monkeypatch
):
    cands = [
        _cand("R-SCORED", score=0.9, bm25_rank=1),
        _cand("R-UNSCORED", score=0.0, bm25_rank=1, rerank_source=None, rerank_unscored=True),
    ]
    chunks = [Chunk(text="Policy passage.", source="doc.md", page=1, section="S", index=0)]
    cr = retrieve_chunk(
        chunks, 0, StubIndex(cands), top_n_accept=1, top_n_judge=2, min_score_floor=0.5, bm25_rescue_rank=3
    )
    assert cr.stats["rerank_unscored"] == 1
    assert cr.stats["bm25_rescued"] == 0
    assert [c.risk_id for c in cr.borderline] == ["R-UNSCORED"]

    # End-to-end: ChunkSummary carries rerank_unscored and ungrounded RiskMatch gets null confidence.
    doc = tmp_path / "policy.md"
    doc.write_text(
        "Organizations must audit training data for bias and enforce strict privacy controls "
        "whenever automated models evaluate individuals in production workflows."
    )
    patch_pipeline(monkeypatch, StubIndex(cands))
    res = pipeline.run_extraction(
        [doc],
        None,
        mock_config,
        [FakeRisk("R-SCORED"), FakeRisk("R-UNSCORED")],
        RetrievalConfig(query_gen=False, no_judge=True, no_grounding=True, top_n_accept=1, top_n_judge=2),
    )
    assert res.chunks[0].rerank_unscored == 1
    by_id = {r.risk_id: r for r in res.risks}
    assert by_id["R-UNSCORED"].confidence is None and by_id["R-UNSCORED"].confidence_source == "none"
