"""Parametrized tests for evidence quote verification, context indices, and pipeline wiring."""

from __future__ import annotations

import pytest

from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.attribute import ground_and_extract_evidence, ground_risk_group, ground_variants
from asago_policy_mapper.extract.evidence import locate_quote, normalize
from asago_policy_mapper.extract.models import (
    EvidenceSpan,
    RetrievalConfig,
    RetrievalScores,
    RiskMatch,
    ScoredCandidate,
    _RiskEvidence,
    _RiskEvidenceList,
)
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.retrieve import build_chunk_context_indices, build_chunk_contexts
from asago_policy_mapper.llm import CallOutcome
from tests.fakes import FakeRisk, StubIndex, make_mock_client, patch_pipeline

# --- normalize() edge cases ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Hello   World \n\t ", "hello world"),
        ("“curly” ‘quotes’ «guillemets»", '"curly" \'quotes\' "guillemets"'),
        ("em—dash en–dash minus−sign", "em-dash en-dash minus-sign"),
        ("exam-\nple and exam\u2010\r\nple", "example and example"),
        ("produc\u00ad\ntivity and soft\u00adhyphen", "productivity and softhyphen"),
        ("exam-\u200b\nple with \ufeffzero\u200cwidth\u200d", "example with zerowidth"),
        ("em—\nbreak and en–\nbreak", "em- break and en- break"),
        ("ﬁle ligature", "file ligature"),
    ],
)
def test_normalize_table(raw, expected):
    assert normalize(raw) == expected


# --- locate_quote() exact vs normalized, preferred vs earliest ---


@pytest.mark.parametrize(
    ("quote", "windows", "preferred", "expected"),
    [
        ("exact match", [(2, "other"), (0, "has exact match")], None, ("verified", 0)),
        ("exact match", [(0, "has exact match"), (2, "also exact match")], 2, ("verified", 2)),
        # Exact match in another window beats normalized match in preferred window.
        ("Exact Match", [(0, "exact match"), (2, "Exact Match")], 0, ("verified", 2)),
        ("curly “quote”", [(1, 'has curly "quote"'), (0, 'also curly "quote"')], None, ("normalized", 0)),
        ("curly “quote”", [(0, 'has curly "quote"'), (3, 'also curly "quote"')], 3, ("normalized", 3)),
        ("missing quote", [(0, "unrelated"), (1, "other")], 0, ("not_found", None)),
        ("\u200b   ", [(0, "anything")], 0, ("not_found", None)),
    ],
)
def test_locate_quote_table(quote, windows, preferred, expected):
    assert locate_quote(quote, windows, preferred_index=preferred) == expected


# --- build_chunk_context_indices matches build_chunk_contexts ---


def test_build_chunk_context_indices_matches_contexts_and_only_subset():
    chunks = [
        Chunk(text="Doc A zero.", source="a.pdf", page=1, section="S1", index=0),
        Chunk(text="Doc A one.", source="a.pdf", page=1, section="S2", index=1),
        Chunk(text="Doc B two.", source="b.pdf", page=1, section="S1", index=2),
    ]
    indices = build_chunk_context_indices(chunks)
    assert indices[0] == [0, 1]
    assert indices[1] == [0, 1]
    assert indices[2] == [2]  # never crosses source document boundary

    only_indices = build_chunk_context_indices(chunks, only={1})
    only_contexts = build_chunk_contexts(chunks, only={1})
    assert only_indices == [[], [0, 1], []]
    assert only_contexts[0] == "" and only_contexts[2] == "" and "Doc A zero." in only_contexts[1]


# --- Grounding, variant grounding, and group grounding verification ---


def test_ground_and_extract_evidence_and_variants_verify_against_source_windows():
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(
                items=[
                    _RiskEvidence(
                        risk_id="R-1",
                        grounded=True,
                        confidence="high",
                        quotes=["exact neighbor quote", "curly “quote”", "fabricated"],
                    )
                ]
            )
        )
    )
    windows = [(0, "exact neighbor quote here"), (1, 'has curly "quote" here')]
    cand = ScoredCandidate(risk_id="R-1", risk_name="R1", risk_description="d", rerank_source="cross_encoder")
    res = ground_and_extract_evidence("ctx", [cand], client, "m", "doc.pdf", chunk_index=1, source_windows=windows)
    spans = res["R-1"][0]
    assert [(s.verification, s.found_chunk_index, s.text_length) for s in spans] == [
        ("verified", 0, len("exact neighbor quote")),
        ("normalized", 1, len("curly “quote”")),
        ("not_found", None, len("fabricated")),
    ]
    # Without source_windows, verification stays None.
    res_legacy = ground_and_extract_evidence("ctx", [cand], client, "m", "doc.pdf", chunk_index=1)
    assert all(s.verification is None and s.found_chunk_index is None for s in res_legacy["R-1"][0])

    # ground_variants propagates source_windows too.
    v_res = ground_variants(
        "ctx",
        "P",
        "Parent",
        "d",
        [{"risk_id": "R-1", "name": "V1", "description": "d"}],
        client,
        "m",
        "doc.pdf",
        chunk_index=1,
        source_windows=windows,
    )
    assert v_res["R-1"][0][0].verification == "verified" and v_res["R-1"][0][0].found_chunk_index == 0


def test_ground_risk_group_attributes_found_and_leaves_not_found_unattributed():
    chunks = [
        Chunk(text="First doc passage.", source="a.pdf", page=2, section="SecA", index=0),
        Chunk(text="Second passage with target quote.", source="a.pdf", page=3, section="SecB", index=1),
    ]
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(
                items=[
                    _RiskEvidence(
                        risk_id="R-1",
                        grounded=True,
                        confidence="high",
                        quotes=["target quote", "hallucinated quote"],
                    )
                ]
            )
        )
    )
    res = ground_risk_group(
        chunks, [0, 1], [{"risk_id": "R-1", "name": "R1", "description": "d"}], client, "m", "fallback.pdf"
    )
    found, missing = res["R-1"][0]
    assert (
        found.verification,
        found.chunk_index,
        found.found_chunk_index,
        found.page,
        found.section,
        found.document,
    ) == (
        "verified",
        1,
        1,
        3,
        "SecB",
        "a.pdf",
    )
    assert (missing.verification, missing.chunk_index, missing.found_chunk_index, missing.page, missing.document) == (
        "not_found",
        None,
        None,
        None,
        "a.pdf",
    )


def test_pipeline_unattributed_spans_and_end_to_end_verification(tmp_path, mock_config, monkeypatch):
    # Unattributed spans (chunk_index=None) are skipped cleanly by chunk-risk-map, found-chunks, and variant grounding.
    unattributed = RiskMatch(
        risk_id="P",
        risk_name="P",
        risk_description="d",
        confidence=0.8,
        confidence_source="cross_encoder",
        grounding_confidence="high",
        accepted_by="expansion",
        evidence=[EvidenceSpan(text="ghost", document="a.pdf", chunk_index=None, verification="not_found")],
        scores=RetrievalScores(bm25_rank=0, embedding_distance=0.0, cross_encoder_score=0.8, rrf_score=0.0),
    )
    assert pipeline._variant_context_span(unattributed.evidence) is None
    assert pipeline._build_found_risk_chunks([unattributed], []) == {}

    # End-to-end run_extraction populates verification and found_chunk_index.
    doc = tmp_path / "policy.md"
    doc.write_text(
        "Organizations must audit training data for bias and enforce strict privacy controls "
        "whenever automated models evaluate individuals in production workflows."
    )
    cand = ScoredCandidate(
        risk_id="R-1", risk_name="Bias", risk_description="d", cross_encoder_score=0.9, rerank_source="cross_encoder"
    )
    patch_pipeline(monkeypatch, StubIndex([cand]))
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(
                items=[
                    _RiskEvidence(
                        risk_id="R-1", grounded=True, confidence="high", quotes=["audit training data for bias"]
                    )
                ]
            )
        )
    )
    res = pipeline.run_extraction(
        [doc],
        client,
        mock_config,
        [FakeRisk("R-1")],
        RetrievalConfig(
            query_gen=False, no_judge=True, expand_siblings=False, no_causal_synthesis=True, grounding_passes=1
        ),
    )
    ev = res.risks[0].evidence[0]
    assert ev.verification == "verified"
    assert ev.found_chunk_index == 0
    assert ev.text_length == len("audit training data for bias")


@pytest.mark.parametrize(
    ("sources", "expected_doc"),
    [(["only.pdf", "only.pdf"], "only.pdf"), (["a.pdf", "b.pdf"], "fallback.pdf")],
)
def test_ground_risk_group_fallback_document(sources, expected_doc):
    chunks = [Chunk(text=f"chunk {i}", source=src, index=i) for i, src in enumerate(sources)]
    client = make_mock_client(
        CallOutcome(
            _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-1", grounded=True, confidence="low", quotes=["ghost"])])
        )
    )
    out = ground_risk_group(
        chunks, [0, 1], [{"risk_id": "R-1", "risk_name": "R", "risk_description": "d"}], client, "m", "fallback.pdf"
    )
    assert out["R-1"][0][0].document == expected_doc
    assert out["R-1"][0][0].verification == "not_found"
