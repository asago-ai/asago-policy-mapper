"""Parametrized tests for causal_status, causal_provenance, non-mutating synthesis, and catalog enrichment."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.attribute import synthesize_causal_chain, synthesize_causal_chain_with_status
from asago_policy_mapper.extract.mitigations import enrich_with_mitigations
from asago_policy_mapper.extract.models import (
    EvidenceSpan,
    RetrievalConfig,
    RetrievalScores,
    RiskMatch,
    ScoredCandidate,
    _CausalChain,
    _CausalChains,
)
from asago_policy_mapper.llm import CallOutcome, LLMConfig, ResponseParsingError, ValidationRetryExhausted
from tests.fakes import FakeRisk, StubIndex, make_fake_ground, make_mock_client, patch_pipeline


def _match(
    risk_id: str = "R-1",
    *,
    chunk_index: int | None = 0,
    threat: str | None = None,
    provenance: dict | None = None,
) -> RiskMatch:
    evidence = (
        [EvidenceSpan(text="quote", document="doc.md", chunk_index=chunk_index)] if chunk_index is not None else []
    )
    return RiskMatch(
        risk_id=risk_id,
        risk_name=f"Risk {risk_id}",
        risk_description="desc",
        confidence=0.85,
        confidence_source="cross_encoder",
        grounding_confidence="high",
        accepted_by="threshold",
        evidence=evidence,
        scores=RetrievalScores(bm25_rank=1, embedding_distance=0.1, cross_encoder_score=0.85, rrf_score=0.03),
        threat=threat,
        causal_provenance=dict(provenance or {}),
    )


def _validation_exhausted() -> ValidationRetryExhausted:
    err = ValidationRetryExhausted("failed", failed_attempts=[{"error": "bad json"}])
    err.__cause__ = ResponseParsingError("bad json")
    return err


# --- synthesize_causal_chain_with_status outcomes ---


@pytest.mark.parametrize(
    ("chunk_texts", "client_result", "expected_status", "has_chain"),
    [
        ({}, None, "no_evidence", False),
        (
            {0: "Policy passage."},
            CallOutcome(
                _CausalChains(
                    items=[_CausalChain(threat="", threat_source="", vulnerability="", consequence="", impact="")]
                )
            ),
            "empty_answer",
            False,
        ),
        (
            {0: "Policy passage."},
            _validation_exhausted(),
            "validation_exhausted",
            False,
        ),
        (
            {0: "Policy passage."},
            CallOutcome(
                _CausalChains(
                    items=[_CausalChain(threat="T", threat_source="TS", vulnerability="V", consequence="C", impact="I")]
                )
            ),
            "generated",
            True,
        ),
    ],
)
def test_synthesize_causal_chain_with_status_outcomes(chunk_texts, client_result, expected_status, has_chain):
    if isinstance(client_result, Exception):
        client = make_mock_client(side_effect=client_result)
    else:
        client = make_mock_client(client_result)
    records: list = []
    outcome = synthesize_causal_chain_with_status(_match(), chunk_texts, client, "m", records=records)
    assert outcome.status == expected_status
    assert (outcome.chain is not None) is has_chain
    if chunk_texts:
        assert len(records) == 1
    else:
        assert records == []
    # Legacy wrapper returns just the chain.
    if not isinstance(client_result, Exception):
        assert (synthesize_causal_chain(_match(), chunk_texts, client, "m") is not None) is has_chain


# --- Pipeline causal synthesis: non-mutating copies + generated provenance + disabled_* statuses ---


def test_run_causal_synthesis_returns_fresh_copies_with_generated_provenance():
    original = _match("R-1")
    chain = _CausalChain(
        threat="Data leak", threat_source="", vulnerability="No ACL", consequence="Exposure", impact=""
    )
    client = make_mock_client(CallOutcome(_CausalChains(items=[chain])))
    cfg = LLMConfig(base_url="http://localhost:8000/v1", model="m", max_concurrent=1)

    updated = pipeline._run_causal_synthesis([original], [SimpleNamespace(text="Passage.")], client, cfg, 1, [])
    assert updated[0] is not original
    assert original.causal_status is None and original.threat is None and original.causal_provenance == {}
    assert updated[0].causal_status == "generated"
    assert updated[0].threat == "Data leak" and updated[0].threat_source is None
    assert updated[0].causal_provenance == {
        "threat": {"source": "generated"},
        "vulnerability": {"source": "generated"},
        "consequence": {"source": "generated"},
    }


@pytest.mark.parametrize(
    ("retrieval", "use_client", "expected_status"),
    [
        (RetrievalConfig(query_gen=False, no_grounding=True, no_causal_synthesis=False), True, "disabled_no_grounding"),
        (RetrievalConfig(query_gen=False, no_grounding=True, no_causal_synthesis=True), True, "disabled_no_grounding"),
        (
            RetrievalConfig(query_gen=False, no_grounding=False, no_causal_synthesis=True),
            True,
            "disabled_synthesis_off",
        ),
        (RetrievalConfig(query_gen=False, no_grounding=False, no_causal_synthesis=False), False, "disabled_no_client"),
    ],
)
def test_pipeline_causal_disabled_statuses(tmp_path, mock_config, monkeypatch, retrieval, use_client, expected_status):
    doc = tmp_path / "policy.md"
    doc.write_text(
        "Organizations must audit training data for bias and enforce strict privacy controls "
        "whenever automated models evaluate individuals in production workflows."
    )
    cand = ScoredCandidate(
        risk_id="R-1", risk_name="Bias", risk_description="d", cross_encoder_score=0.9, rerank_source="cross_encoder"
    )
    patch_pipeline(monkeypatch, StubIndex([cand]), ground_fn=make_fake_ground({"R-1"}))
    client = make_mock_client() if use_client else None

    res = pipeline.run_extraction(
        [doc],
        client,
        mock_config,
        [FakeRisk("R-1")],
        RetrievalConfig(
            query_gen=False,
            no_judge=True,
            expand_siblings=False,
            no_grounding=retrieval.no_grounding,
            no_causal_synthesis=retrieval.no_causal_synthesis,
            grounding_passes=1,
        ),
    )
    assert len(res.risks) == 1
    assert res.risks[0].causal_status == expected_status
    assert res.risks[0].causal_provenance == {}


# --- Mitigation catalog enrichment provenance & copy-on-write isolation ---


def test_enrich_with_mitigations_records_direct_and_crossmap_provenance_without_overwriting_generated():
    generated_risk = _match("R-DIRECT", threat="LLM threat", provenance={"threat": {"source": "generated"}})
    copy_before = generated_risk.model_copy()
    cross_risk = _match("R-EXT")

    threats = {
        "R-DIRECT": {"threat": "Catalog threat", "vulnerability": "Catalog vuln"},
        "R-ATLAS": {"threat": "Cross threat", "threat_source": "Cross src"},
    }
    consequences = {"R-ATLAS": {"consequence": "Cross cons", "impact": ""}}
    crossmap = {"R-EXT": {"R-ATLAS"}}

    enrich_with_mitigations([generated_risk, cross_risk], {}, {}, crossmap, threats, consequences)

    # Generated field kept its value and provenance; missing field filled from direct catalog entry.
    assert generated_risk.threat == "LLM threat"
    assert generated_risk.vulnerability == "Catalog vuln"
    assert generated_risk.causal_provenance == {
        "threat": {"source": "generated"},
        "vulnerability": {"source": "catalog", "risk_id": "R-DIRECT"},
    }
    # Copy-on-write: shallow copy made before enrichment was not mutated.
    assert copy_before.causal_provenance == {"threat": {"source": "generated"}}

    # Crossmapped entry records the catalog risk_id and omits empty string fields.
    assert cross_risk.causal_provenance == {
        "threat": {"source": "catalog", "risk_id": "R-ATLAS"},
        "threat_source": {"source": "catalog", "risk_id": "R-ATLAS"},
        "consequence": {"source": "catalog", "risk_id": "R-ATLAS"},
    }
    assert cross_risk.impact is None
