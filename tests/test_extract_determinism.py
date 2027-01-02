"""Consolidated determinism tests for merging, variant grounding, expansion, and concurrent pipeline runs."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import threading

import pytest
from fakes import make_risk_match
from pydantic import ValidationError

from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.expand import expand_with_siblings
from asago_policy_mapper.extract.merge import merge_matches
from asago_policy_mapper.extract.models import EvidenceSpan, RetrievalScores, RiskMatch
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.llm import LLMConfig


def _span(
    text: str = "quote",
    *,
    document: str = "doc.pdf",
    chunk_index: int = 0,
    sentence_index: int = 0,
    score: float = 0.8,
) -> EvidenceSpan:
    return EvidenceSpan(
        text=text, document=document, chunk_index=chunk_index, sentence_index=sentence_index, cross_encoder_score=score
    )


def _match(
    risk_id: str = "R-1",
    *,
    confidence: float = 0.8,
    evidence: list[EvidenceSpan] | None = None,
    accepted_by: str = "threshold",
    grounding_confidence: str = "high",
    risk_name: str | None = None,
) -> RiskMatch:
    return make_risk_match(
        risk_id,
        risk_name=risk_name or f"Risk {risk_id}",
        taxonomy="",
        confidence=confidence,
        confidence_source="cross_encoder",
        grounding_confidence=grounding_confidence,
        accepted_by=accepted_by,  # type: ignore[arg-type]
        evidence=evidence if evidence is not None else [_span()],
        scores=RetrievalScores(bm25_rank=1, embedding_distance=0.1, cross_encoder_score=confidence, rrf_score=0.02),
    )


# --- merge_matches determinism & tie-break hierarchy ---


@pytest.mark.parametrize("order", list(itertools.permutations([0, 1, 2])))
def test_merge_is_permutation_invariant(order):
    matches = [
        _match("R-1", confidence=0.8, evidence=[_span("q2", chunk_index=2, score=0.7)], accepted_by="llm_judge"),
        _match("R-1", confidence=0.8, evidence=[_span("q0", chunk_index=0, score=0.7)], accepted_by="rank"),
        _match("R-1", confidence=0.8, evidence=[_span("q1", chunk_index=1, score=0.9)], accepted_by="query_gen"),
    ]
    baseline = [m.model_dump() for m in merge_matches(matches)]
    permuted = [m.model_dump() for m in merge_matches([matches[i] for i in order])]
    assert permuted == baseline


@pytest.mark.parametrize(
    ("a", "b", "expected_accepted_by"),
    [
        # Higher confidence wins.
        (_match(confidence=0.9, accepted_by="rank"), _match(confidence=0.8, accepted_by="threshold"), "rank"),
        # Tied confidence: lowest minimum evidence chunk wins (even when not first span).
        (
            _match(evidence=[_span("q", chunk_index=5), _span("q2", chunk_index=1)], accepted_by="rank"),
            _match(evidence=[_span("q", chunk_index=2)], accepted_by="threshold"),
            "rank",
        ),
        # Match with evidence beats match without evidence.
        (
            _match(evidence=[_span("q", chunk_index=9)], accepted_by="rank"),
            _match(evidence=[], accepted_by="threshold"),
            "rank",
        ),
        # Tied chunk: lexicographically larger evidence text tuple wins.
        (
            _match(evidence=[_span("z")], accepted_by="rank"),
            _match(evidence=[_span("a")], accepted_by="threshold"),
            "rank",
        ),
        # Full key tie breaks deterministically via serialization tie-break.
        (
            _match(evidence=[_span("same")], accepted_by="threshold"),
            _match(evidence=[_span("same")], accepted_by="rank"),
            "threshold",
        ),
    ],
)
def test_merge_representative_tiebreaks_order_independent(a, b, expected_accepted_by):
    m1 = merge_matches([a, b])[0]
    m2 = merge_matches([b, a])[0]
    assert m1.model_dump() == m2.model_dump()
    assert m1.accepted_by == expected_accepted_by


def test_merge_evidence_order_dedup_and_cap_after_dedup():
    m1 = _match(
        evidence=[
            _span("dup", chunk_index=2, score=0.5),
            _span("tie-b", chunk_index=1, sentence_index=1, score=0.8),
            _span("tie-a", chunk_index=1, sentence_index=0, score=0.8),
        ]
    )
    m2 = _match(
        evidence=[
            _span("dup", chunk_index=0, score=0.9),
            _span("low", chunk_index=3, score=0.4),
        ]
    )
    out1 = merge_matches([m1, m2], max_evidence=3)[0]
    out2 = merge_matches([m2, m1], max_evidence=3)[0]
    assert out1.model_dump() == out2.model_dump()
    assert [e.text for e in out1.evidence] == ["dup", "tie-a", "tie-b"]
    # Duplicate text keeps the highest-scoring copy.
    assert out1.evidence[0].cross_encoder_score == 0.9


def test_merge_output_sorted_by_confidence_desc_then_risk_id():
    ms = [_match("R-B", confidence=0.8), _match("R-A", confidence=0.8), _match("R-C", confidence=0.95)]
    for perm in itertools.permutations(ms):
        assert [m.risk_id for m in merge_matches(list(perm))] == ["R-C", "R-A", "R-B"]


@pytest.mark.parametrize("bad_field", ["confidence", "evidence_score"])
def test_models_reject_nan_scores(bad_field):
    with pytest.raises(ValidationError, match="NaN"):
        if bad_field == "confidence":
            _match(confidence=float("nan"))
        else:
            _span(score=float("nan"))


# --- Variant grounding best-evidence determinism ---


@pytest.mark.parametrize(
    ("spans", "expected_doc", "expected_chunk"),
    [
        ([_span("a", chunk_index=2, score=0.9), _span("b", chunk_index=0, score=0.5)], "doc.pdf", 2),
        ([_span("b", chunk_index=0, score=0.8), _span("a", chunk_index=0, score=0.8)], "doc.pdf", 0),
        (
            [
                _span("same", document="b.pdf", chunk_index=0, score=0.8),
                _span("same", document="a.pdf", chunk_index=0, score=0.8),
            ],
            "a.pdf",
            0,
        ),
    ],
)
def test_variant_best_evidence_is_order_independent(monkeypatch, spans, expected_doc, expected_chunk):
    chunks = [Chunk(text=f"chunk {i}", source="doc.pdf", page=1, section="S", index=i) for i in range(3)]
    seen: list[tuple[str, int]] = []

    def fake_ground_variants(**kw):
        seen.append((kw["document"], kw["chunk_index"]))
        return {}

    monkeypatch.setattr(pipeline, "ground_variants", fake_ground_variants)
    variant_map = {"P": [{"risk_id": "P---v1", "name": "V1", "description": "d"}]}
    for ordered in (spans, list(reversed(spans))):
        parent = _match("P", evidence=ordered)
        pipeline._ground_variants_one(parent, chunks, variant_map, None, "m", [])
    assert seen == [(expected_doc, expected_chunk), (expected_doc, expected_chunk)]


def test_run_variant_grounding_reverse_completion_order_deterministic(monkeypatch):
    chunks = [Chunk(text=f"chunk {i}", source="doc.pdf", page=1, section="S", index=i) for i in range(2)]
    parents = [_match("P1", evidence=[_span("e1", chunk_index=0)]), _match("P2", evidence=[_span("e2", chunk_index=1)])]
    variant_map = {
        "P1": [{"risk_id": "P1---a", "name": "A", "description": "d"}],
        "P2": [{"risk_id": "P2---b", "name": "B", "description": "d"}],
    }
    config = LLMConfig(base_url="http://localhost:8000/v1", model="m", api_key="none", max_concurrent=2)
    gate = threading.Event()

    def fake_ground_variants(**kw):
        if kw["parent_id"] == "P1":
            gate.wait(timeout=2.0)
            return {"P1---a": ([_span("va", chunk_index=0, score=0.9)], "high")}
        gate.set()
        return {"P2---b": ([_span("vb", chunk_index=1, score=0.9)], "high")}

    monkeypatch.setattr(pipeline, "ground_variants", fake_ground_variants)
    out_rev, rem_rev = pipeline._run_variant_grounding(
        parents, chunks, variant_map, None, config, [], max_workers=2, stage="grounding"
    )
    gate.set()
    out_seq, rem_seq = pipeline._run_variant_grounding(
        parents, chunks, variant_map, None, config, [], max_workers=1, stage="grounding"
    )
    assert [m.model_dump() for m in out_rev] == [m.model_dump() for m in out_seq]
    assert [r.model_dump() for r in rem_rev] == [r.model_dump() for r in rem_seq]


# --- Sibling expansion determinism ---


def test_expand_with_siblings_seed_independent_lowest_found_risk():
    graph = {"R-B": {"R-SHARED"}, "R-A": {"R-SHARED"}}
    lookup = {"R-SHARED": {"name": "Shared", "description": "d"}}
    res = expand_with_siblings({"R-B", "R-A"}, graph, lookup)
    assert len(res) == 1 and res[0].source_risk_id == "R-A"

    script = (
        "from asago_policy_mapper.extract.expand import expand_with_siblings; "
        "r = expand_with_siblings({'R-B', 'R-A'}, {'R-B': {'R-S'}, 'R-A': {'R-S'}}, "
        "{'R-S': {'name': 'S', 'description': ''}}); "
        "print(r[0].source_risk_id)"
    )
    outputs = set()
    for seed in ("1", "42", "999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
        outputs.add(proc.stdout.strip())
    assert outputs == {"R-A"}
