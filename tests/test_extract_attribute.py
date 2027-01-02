import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
from conftest import stage_mock_client
from llm_errors import (
    authentication_failure,
    connection_failure,
    json_decode_error,
    malformed_json_validation_error,
    pydantic_validation_error,
    server_error,
    validation_exhaustion,
)

from asago_policy_mapper.extract.attribute import (
    ground_and_extract_evidence,
    ground_risk_group,
    synthesize_causal_chain,
)
from asago_policy_mapper.extract.models import (
    EvidenceSpan,
    LLMCallRecord,
    RetrievalScores,
    RiskMatch,
    ScoredCandidate,
    _CausalChain,
    _CausalChains,
    _RiskEvidence,
    _RiskEvidenceList,
)
from asago_policy_mapper.llm import CallOutcome, LLMConfig, ValidationRetryExhausted, create_client
from asago_policy_mapper.prompts import render_prompt


def test_ground_and_extract_evidence_returns_grounded():
    mock_client = stage_mock_client()
    mock_client.complete.return_value = CallOutcome(
        MagicMock(
            items=[
                MagicMock(
                    risk_id="R-001",
                    grounded=True,
                    confidence="high",
                    quotes=["AI bias was detected in the outputs.", "The model shows systematic bias."],
                ),
                MagicMock(
                    risk_id="R-002",
                    grounded=False,
                    confidence="low",
                    quotes=[],
                ),
            ]
        )
    )

    candidates = [
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Model Bias",
            risk_description="Systematic bias in AI outputs.",
            cross_encoder_score=0.85,
        ),
        ScoredCandidate(
            risk_id="R-002",
            risk_name="Data Poisoning",
            risk_description="Malicious data manipulation.",
            cross_encoder_score=0.75,
        ),
    ]

    result = ground_and_extract_evidence(
        chunk_text="AI bias was detected in the outputs. The model shows systematic bias. Data quality is good.",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="policy.pdf",
        chunk_index=2,
        page=5,
        section="Risks",
    )

    assert "R-001" in result
    assert "R-002" not in result
    evidence, confidence = result["R-001"]
    assert len(evidence) == 2
    assert confidence == "high"
    assert evidence[0].text == "AI bias was detected in the outputs."
    assert evidence[0].document == "policy.pdf"
    assert evidence[0].chunk_index == 2
    assert evidence[0].page == 5
    assert evidence[0].section == "Risks"


def test_ground_and_extract_evidence_empty_candidates():
    mock_client = stage_mock_client()
    result = ground_and_extract_evidence(
        chunk_text="Some text.",
        candidates=[],
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
    )
    assert result == {}
    mock_client.complete.assert_not_called()


def test_ground_and_extract_evidence_ignores_unknown_risk_ids():
    mock_client = stage_mock_client()
    mock_client.complete.return_value = CallOutcome(
        MagicMock(
            items=[
                MagicMock(
                    risk_id="R-UNKNOWN",
                    grounded=True,
                    confidence="medium",
                    quotes=["Some quote."],
                ),
            ]
        )
    )

    candidates = [
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Model Bias",
            risk_description="Bias.",
            cross_encoder_score=0.8,
        ),
    ]

    result = ground_and_extract_evidence(
        chunk_text="Some text.",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
    )
    assert result == {}


def test_ground_and_extract_evidence_skips_empty_quotes():
    mock_client = stage_mock_client()
    mock_client.complete.return_value = CallOutcome(
        MagicMock(
            items=[
                MagicMock(
                    risk_id="R-001",
                    grounded=True,
                    confidence="high",
                    quotes=["Valid quote.", "", "  "],
                ),
            ]
        )
    )

    candidates = [
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Model Bias",
            risk_description="Bias.",
            cross_encoder_score=0.8,
        ),
    ]

    result = ground_and_extract_evidence(
        chunk_text="Valid quote. Other text.",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
    )

    evidence, _ = result["R-001"]
    assert len(evidence) == 1
    assert evidence[0].text == "Valid quote."


def test_ground_and_extract_evidence_captures_call(mock_client):
    candidates = [
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Bias",
            risk_description="Model bias risk",
            cross_encoder_score=0.9,
        ),
    ]
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(
            items=[
                _RiskEvidence(
                    risk_id="R-001",
                    grounded=True,
                    confidence="high",
                    quotes=["AI systems must avoid bias"],
                ),
            ]
        )
    )

    collector: list[LLMCallRecord] = []
    result = ground_and_extract_evidence(
        chunk_text="AI systems must avoid bias and protect data.",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="policy.pdf",
        chunk_index=0,
        records=collector,
    )

    assert "R-001" in result
    assert len(collector) == 1
    assert collector[0].stage == "grounding"
    assert collector[0].chunk_index == 0
    assert collector[0].risk_ids == ["R-001"]
    assert collector[0].result_summary == "1/1 grounded"
    assert collector[0].duration_ms >= 0


def test_ground_and_extract_evidence_no_collector(mock_client):
    """Existing behavior: no collector, no error."""
    candidates = [
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Bias",
            risk_description="Model bias risk",
            cross_encoder_score=0.9,
        ),
    ]
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-001", grounded=True, confidence="high", quotes=["text"])])
    )

    result = ground_and_extract_evidence(
        chunk_text="text",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
    )
    assert "R-001" in result


def test_ground_and_extract_evidence_batches_with_sequential_call_ids(mock_client):
    """max_batch_size splits candidates; each batch gets its own call record.

    Batches run in order, so a risk id repeated across batches keeps the last
    batch's verdict, and call ids increment once per recorded batch.
    """
    candidates = [
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Risk 0",
            risk_description="Risk 0 description",
            cross_encoder_score=0.8,
        ),
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Risk 1",
            risk_description="Risk 1 description",
            cross_encoder_score=0.8,
        ),
        # Duplicate candidate: R-000 also lands in the second batch.
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Risk 0 again",
            risk_description="Risk 0 description",
            cross_encoder_score=0.7,
        ),
    ]
    # Batch 1 grounds R-000; batch 2 grounds R-000 again with new quotes.
    batch_responses = [
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-000", grounded=True, confidence="low", quotes=["first"])]),
        _RiskEvidenceList(
            items=[
                _RiskEvidence(risk_id="R-000", grounded=True, confidence="high", quotes=["overwritten"]),
            ]
        ),
    ]
    mock_client.complete.side_effect = [CallOutcome(r) for r in batch_responses]

    collector: list[LLMCallRecord] = []
    result = ground_and_extract_evidence(
        chunk_text="first overwritten",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
        records=collector,
        max_batch_size=2,
    )

    assert mock_client.complete.call_count == 2
    # The later batch's verdict for the repeated risk id wins.
    evidence, confidence = result["R-000"]
    assert [e.text for e in evidence] == ["overwritten"]
    assert confidence == "high"
    # One record per batch with sequential ids and per-batch summaries.
    assert [c.call_id for c in collector] == ["ground-001", "ground-002"]
    assert [c.result_summary for c in collector] == ["1/2 grounded", "1/1 grounded"]
    assert collector[0].risk_ids == ["R-000", "R-001"]
    assert collector[1].risk_ids == ["R-000"]


def test_ground_and_extract_evidence_batches_five_candidates_size_two(mock_client):
    """5 candidates with max_batch_size=2 make 3 calls with 2/2/1 groups.

    Each call's prompt carries exactly the batch's risk ids, so the split is
    observable both in the wire calls and in the recorded call ids.
    """
    candidates = [
        ScoredCandidate(
            risk_id=f"R-{i:03d}",
            risk_name=f"Risk {i}",
            risk_description=f"Risk {i} description",
            cross_encoder_score=0.8,
        )
        for i in range(5)
    ]
    batch_responses = [
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-000", grounded=True, confidence="high", quotes=["q0"])]),
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-002", grounded=True, confidence="high", quotes=["q2"])]),
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-004", grounded=True, confidence="high", quotes=["q4"])]),
    ]
    mock_client.complete.side_effect = [CallOutcome(r) for r in batch_responses]

    collector: list[LLMCallRecord] = []
    result = ground_and_extract_evidence(
        chunk_text="grounding text",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
        records=collector,
        max_batch_size=2,
    )

    # Exactly 3 wire calls, not 4 and not 1.
    assert mock_client.complete.call_count == 3
    # The exact 2/2/1 split by risk id.
    assert [c.risk_ids for c in collector] == [
        ["R-000", "R-001"],
        ["R-002", "R-003"],
        ["R-004"],
    ]
    assert [c.call_id for c in collector] == ["ground-001", "ground-002", "ground-003"]
    # Each batch's grounded verdict lands in the result.
    assert sorted(result) == ["R-000", "R-002", "R-004"]


def test_ground_and_extract_evidence_batch_size_equal_to_count_is_single_call(mock_client):
    """max_batch_size == len(candidates) still makes exactly one call.

    The observable contract is one wire call carrying every candidate; the
    split-at-equality path would also produce a single batch, so only the
    call count and payload distinguish real splits from this boundary.
    """
    candidates = [
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Risk 0",
            risk_description="Risk 0 description",
            cross_encoder_score=0.8,
        ),
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Risk 1",
            risk_description="Risk 1 description",
            cross_encoder_score=0.8,
        ),
    ]
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-000", grounded=True, confidence="high", quotes=["q0"])])
    )

    collector: list[LLMCallRecord] = []
    ground_and_extract_evidence(
        chunk_text="grounding text",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
        records=collector,
        max_batch_size=2,
    )

    assert mock_client.complete.call_count == 1
    assert len(collector) == 1
    assert collector[0].risk_ids == ["R-000", "R-001"]


def test_ground_and_extract_evidence_default_batch_size_is_one_call(mock_client):
    """The default max_batch_size=0 keeps all candidates in a single batch."""
    candidates = [
        ScoredCandidate(
            risk_id=f"R-{i:03d}",
            risk_name=f"Risk {i}",
            risk_description=f"Risk {i} description",
            cross_encoder_score=0.8,
        )
        for i in range(4)
    ]
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-000", grounded=True, confidence="high", quotes=["q0"])])
    )

    collector: list[LLMCallRecord] = []
    ground_and_extract_evidence(
        chunk_text="grounding text",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
        records=collector,
    )

    assert mock_client.complete.call_count == 1
    assert collector[0].risk_ids == [f"R-{i:03d}" for i in range(4)]


def test_ground_and_extract_evidence_each_call_carries_only_its_batch(mock_client):
    """Each wire call's prompt carries only that batch's risks, verbatim.

    The rendered user message must include the exact chunk text and the full
    candidate line (id, name, description) for the batch's risks and no
    candidate from any other batch. Each call must also use the
    ``ground_evidence`` template by name — an important guarantee on
    case-sensitive filesystems, where a case-mutated template name would
    fail to load.
    """
    candidates = [
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Alpha risk",
            risk_description="Alpha description",
            cross_encoder_score=0.8,
        ),
        ScoredCandidate(
            risk_id="R-001",
            risk_name="Beta risk",
            risk_description="Beta description",
            cross_encoder_score=0.8,
        ),
        ScoredCandidate(
            risk_id="R-002",
            risk_name="Gamma risk",
            risk_description="Gamma description",
            cross_encoder_score=0.8,
        ),
    ]
    mock_client.complete.side_effect = [
        CallOutcome(_RiskEvidenceList(items=[])),
        CallOutcome(_RiskEvidenceList(items=[])),
    ]

    with patch(
        "asago_policy_mapper.extract.attribute.render_prompt",
        wraps=render_prompt,
    ) as render_spy:
        ground_and_extract_evidence(
            chunk_text="CHUNK-MARKER",
            candidates=candidates,
            client=mock_client,
            model="test-model",
            document="doc.pdf",
            chunk_index=0,
            max_batch_size=2,
        )

    # Every batch renders the ground_evidence template exactly once.
    assert [c.args[0] for c in render_spy.call_args_list] == ["ground_evidence", "ground_evidence"]

    calls = mock_client.complete.call_args_list
    assert len(calls) == 2
    # The user message (index 1) carries the rendered candidate list.
    first_prompt = calls[0].kwargs["messages"][1]["content"]
    second_prompt = calls[1].kwargs["messages"][1]["content"]
    assert "CHUNK-MARKER" in first_prompt
    assert "CHUNK-MARKER" in second_prompt
    # Full candidate lines, so any mutated context key leaves a gap.
    assert "- **R-000** (Alpha risk): Alpha description" in first_prompt
    assert "- **R-001** (Beta risk): Beta description" in first_prompt
    assert "- **R-002** (Gamma risk): Gamma description" in second_prompt
    # No cross-batch leakage of candidates.
    assert "R-002" not in first_prompt
    assert "R-000" not in second_prompt
    assert "R-001" not in second_prompt


def test_ground_and_extract_evidence_batch_size_one_splits_per_candidate(mock_client):
    """max_batch_size=1 sends one wire call per candidate.

    Pins the strict ``> 0`` in the batching guard: a size of 1 must split,
    not fall through to the single unbatched call.
    """
    candidates = [
        ScoredCandidate(
            risk_id=f"R-{i:03d}",
            risk_name=f"Risk {i}",
            risk_description=f"Risk {i} description",
            cross_encoder_score=0.8,
        )
        for i in range(3)
    ]
    mock_client.complete.return_value = CallOutcome(_RiskEvidenceList(items=[]))

    collector: list[LLMCallRecord] = []
    ground_and_extract_evidence(
        chunk_text="grounding text",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
        records=collector,
        max_batch_size=1,
    )

    assert mock_client.complete.call_count == 3
    assert [c.risk_ids for c in collector] == [["R-000"], ["R-001"], ["R-002"]]


def test_ground_and_extract_evidence_wire_call_kwargs(mock_client):
    """Each wire call passes the model, response model, and rendered messages."""
    candidates = [
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Risk 0",
            risk_description="Risk 0 description",
            cross_encoder_score=0.8,
        )
    ]
    mock_client.complete.return_value = CallOutcome(_RiskEvidenceList(items=[]))

    ground_and_extract_evidence(
        chunk_text="grounding text",
        candidates=candidates,
        client=mock_client,
        model="exact-model-name",
        document="doc.pdf",
        chunk_index=0,
    )

    call = mock_client.complete.call_args
    assert call.kwargs["model"] == "exact-model-name"
    assert call.kwargs["response_model"] is _RiskEvidenceList
    messages = call.kwargs["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "grounding text" in messages[1]["content"]


def test_ground_and_extract_evidence_ungrounded_verdict_counts_zero(mock_client):
    """A verdict for an in-batch risk with grounded=False counts as 0 grounded."""
    candidates = [
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Risk 0",
            risk_description="Risk 0 description",
            cross_encoder_score=0.8,
        )
    ]
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(items=[_RiskEvidence(risk_id="R-000", grounded=False, confidence="low", quotes=[])])
    )

    collector: list[LLMCallRecord] = []
    ground_and_extract_evidence(
        chunk_text="grounding text",
        candidates=candidates,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
        chunk_index=0,
        records=collector,
    )

    assert collector[0].result_summary == "0/1 grounded"


def test_ground_and_extract_evidence_records_sane_duration(mock_client):
    """duration_ms is the elapsed time in milliseconds.

    A fixed clock pins the exact conversion: a 0.25-second gap between the
    call start and end must record 250.0 ms, not a scaled or shifted value.
    """
    candidates = [
        ScoredCandidate(
            risk_id="R-000",
            risk_name="Risk 0",
            risk_description="Risk 0 description",
            cross_encoder_score=0.8,
        )
    ]
    mock_client.complete.return_value = CallOutcome(_RiskEvidenceList(items=[]))

    collector: list[LLMCallRecord] = []
    with patch("asago_policy_mapper.extract.attribute.time.time", side_effect=[1000.0, 1000.25]):
        ground_and_extract_evidence(
            chunk_text="grounding text",
            candidates=candidates,
            client=mock_client,
            model="test-model",
            document="doc.pdf",
            chunk_index=0,
            records=collector,
        )

    assert collector[0].duration_ms == 250.0


# ---------------------------------------------------------------------------
# Tests for ground_risk_group
# ---------------------------------------------------------------------------


def _make_chunks(texts: list[str]):
    """Create a list of chunk-like objects with a .text attribute."""
    return [SimpleNamespace(text=t) for t in texts]


def test_ground_risk_group_returns_grounded():
    mock_client = stage_mock_client()
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(
            items=[
                _RiskEvidence(
                    risk_id="R-001",
                    grounded=True,
                    confidence="high",
                    quotes=["AI bias was detected."],
                ),
                _RiskEvidence(
                    risk_id="R-002",
                    grounded=False,
                    confidence="low",
                    quotes=[],
                ),
            ]
        )
    )

    chunks = _make_chunks(["Chunk zero text.", "AI bias was detected. Data is clean."])
    risks = [
        {"risk_id": "R-001", "risk_name": "Model Bias", "risk_description": "Systematic bias."},
        {"risk_id": "R-002", "risk_name": "Data Poisoning", "risk_description": "Malicious data."},
    ]

    result = ground_risk_group(
        chunks=chunks,
        chunk_indices=[1],
        risks=risks,
        client=mock_client,
        model="test-model",
        document="policy.pdf",
    )

    assert "R-001" in result
    assert "R-002" not in result
    evidence, confidence = result["R-001"]
    assert len(evidence) == 1
    assert evidence[0].text == "AI bias was detected."
    assert evidence[0].document == "policy.pdf"
    assert confidence == "high"


def test_ground_risk_group_empty_risks():
    mock_client = stage_mock_client()
    chunks = _make_chunks(["Some text."])

    result = ground_risk_group(
        chunks=chunks,
        chunk_indices=[0],
        risks=[],
        client=mock_client,
        model="test-model",
        document="doc.pdf",
    )

    assert result == {}
    mock_client.complete.assert_not_called()


def test_ground_risk_group_empty_chunks():
    mock_client = stage_mock_client()
    risks = [
        {"risk_id": "R-001", "risk_name": "Bias", "risk_description": "Bias risk."},
    ]

    result = ground_risk_group(
        chunks=_make_chunks(["Text."]),
        chunk_indices=[],
        risks=risks,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
    )

    assert result == {}
    mock_client.complete.assert_not_called()


def test_ground_risk_group_out_of_range_chunks():
    mock_client = stage_mock_client()
    chunks = _make_chunks(["Only one chunk."])
    risks = [
        {"risk_id": "R-001", "risk_name": "Bias", "risk_description": "Bias risk."},
    ]

    result = ground_risk_group(
        chunks=chunks,
        chunk_indices=[5, 10],
        risks=risks,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
    )

    assert result == {}
    mock_client.complete.assert_not_called()


def test_ground_risk_group_ignores_unknown_risk_ids():
    mock_client = stage_mock_client()
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(
            items=[
                _RiskEvidence(
                    risk_id="R-UNKNOWN",
                    grounded=True,
                    confidence="medium",
                    quotes=["Some evidence."],
                ),
            ]
        )
    )

    chunks = _make_chunks(["Some text with evidence."])
    risks = [
        {"risk_id": "R-001", "risk_name": "Bias", "risk_description": "Bias risk."},
    ]

    result = ground_risk_group(
        chunks=chunks,
        chunk_indices=[0],
        risks=risks,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
    )

    assert result == {}


def test_ground_risk_group_skips_empty_quotes():
    mock_client = stage_mock_client()
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(
            items=[
                _RiskEvidence(
                    risk_id="R-001",
                    grounded=True,
                    confidence="high",
                    quotes=["", "  ", ""],
                ),
            ]
        )
    )

    chunks = _make_chunks(["Chunk text here."])
    risks = [
        {"risk_id": "R-001", "risk_name": "Bias", "risk_description": "Bias risk."},
    ]

    result = ground_risk_group(
        chunks=chunks,
        chunk_indices=[0],
        risks=risks,
        client=mock_client,
        model="test-model",
        document="doc.pdf",
    )

    assert "R-001" not in result


def test_ground_risk_group_captures_call(mock_client):
    chunks = _make_chunks(["Chunk zero.", "Chunk one with bias evidence."])
    risks = [
        {"risk_id": "R-001", "risk_name": "Bias", "risk_description": "Model bias risk."},
        {"risk_id": "R-002", "risk_name": "Privacy", "risk_description": "Data privacy risk."},
    ]
    mock_client.complete.return_value = CallOutcome(
        _RiskEvidenceList(
            items=[
                _RiskEvidence(
                    risk_id="R-001",
                    grounded=True,
                    confidence="high",
                    quotes=["Chunk one with bias evidence."],
                ),
                _RiskEvidence(
                    risk_id="R-002",
                    grounded=False,
                    confidence="low",
                    quotes=[],
                ),
            ]
        )
    )

    collector: list[LLMCallRecord] = []
    result = ground_risk_group(
        chunks=chunks,
        chunk_indices=[0, 1],
        risks=risks,
        client=mock_client,
        model="test-model",
        document="policy.pdf",
        records=collector,
    )

    assert "R-001" in result
    assert len(collector) == 1
    record = collector[0]
    assert record.stage == "grounding"
    assert record.call_id.startswith("ground-expand-")
    assert record.chunk_index == 0
    assert record.risk_ids == ["R-001", "R-002"]
    assert "1/2 grounded (expansion)" == record.result_summary
    assert record.duration_ms >= 0


# ---------------------------------------------------------------------------
# Tests for causal_synthesis prompt template
# ---------------------------------------------------------------------------


def test_causal_synthesis_prompt_renders():
    messages = render_prompt(
        "causal_synthesis",
        {
            "risk_id": "atlas-bias",
            "risk_name": "AI Bias",
            "risk_description": "Systematic bias in AI model outputs.",
            "chunk_texts": "The regulation requires that AI systems used in credit scoring"
            " must not discriminate based on protected characteristics.",
        },
    )
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "atlas-bias" in messages[1]["content"]
    assert "credit scoring" in messages[1]["content"]


# ---------------------------------------------------------------------------
# Tests for synthesize_causal_chain
# ---------------------------------------------------------------------------


def _make_risk_match(risk_id="atlas-bias", chunk_indices=None):
    if chunk_indices is None:
        chunk_indices = [0, 2]
    return RiskMatch(
        risk_id=risk_id,
        risk_name="AI Bias",
        risk_description="Systematic bias in AI outputs.",
        taxonomy="ibm-risk-atlas",
        confidence=0.85,
        confidence_source="cross_encoder",
        grounding_confidence="high",
        accepted_by="threshold",
        evidence=[
            EvidenceSpan(
                text="AI systems must not discriminate.",
                document="policy.pdf",
                chunk_index=idx,
            )
            for idx in chunk_indices
        ],
        scores=RetrievalScores(
            bm25_rank=1,
            embedding_distance=0.2,
            cross_encoder_score=0.85,
            rrf_score=0.03,
        ),
    )


def test_synthesize_causal_chain_success(mock_client):
    mock_client.complete.return_value = CallOutcome(
        _CausalChains(
            items=[
                _CausalChain(
                    threat="AI credit scoring discriminates against protected groups",
                    threat_source="Biased training data from historical lending decisions",
                    vulnerability="No fairness auditing of model outputs",
                    consequence="Qualified applicants denied credit",
                    impact="Financial exclusion",
                ),
            ]
        )
    )

    risk = _make_risk_match(chunk_indices=[0, 2])
    chunk_texts = {0: "AI in credit scoring must be fair.", 2: "Discrimination is prohibited."}

    result = synthesize_causal_chain(
        risk_match=risk,
        chunk_texts=chunk_texts,
        client=mock_client,
        model="test-model",
    )

    assert result is not None
    assert result.threat == "AI credit scoring discriminates against protected groups"
    assert result.vulnerability == "No fairness auditing of model outputs"


def test_synthesize_causal_chain_empty_strings_return_none(mock_client):
    mock_client.complete.return_value = CallOutcome(
        _CausalChains(
            items=[
                _CausalChain(
                    threat="",
                    threat_source="",
                    vulnerability="",
                    consequence="",
                    impact="",
                ),
            ]
        )
    )

    risk = _make_risk_match()
    chunk_texts = {0: "Some text.", 2: "More text."}

    result = synthesize_causal_chain(
        risk_match=risk,
        chunk_texts=chunk_texts,
        client=mock_client,
        model="test-model",
    )

    assert result is None


@pytest.mark.parametrize(
    "make_cause",
    [pydantic_validation_error, malformed_json_validation_error],
    ids=["pydantic-validation-error", "malformed-json-validation-error"],
)
def test_synthesize_causal_chain_validation_exhaustion_returns_none(mock_client, caplog, make_cause):
    mock_client.complete.side_effect = validation_exhaustion(make_cause())
    collector: list[LLMCallRecord] = []

    with caplog.at_level(logging.WARNING, logger="asago_policy_mapper.extract.attribute"):
        result = synthesize_causal_chain(
            risk_match=_make_risk_match("atlas-bias"),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=mock_client,
            model="test-model",
            records=collector,
        )

    assert result is None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("atlas-bias" in r.getMessage() for r in warnings)
    assert len(collector) == 1
    assert collector[0].result_summary == "retry_exhausted"
    assert collector[0].response == {}


def test_synthesize_causal_chain_raw_json_decode_error_is_not_validation_exhaustion(mock_client):
    # A raw json.JSONDecodeError cause is not a shape the structured client
    # can produce (the span extractor swallows it; pydantic wraps malformed
    # JSON as ValidationError), so it must not be classified as one.
    mock_client.complete.side_effect = validation_exhaustion(json_decode_error())

    with pytest.raises(ValidationRetryExhausted):
        synthesize_causal_chain(
            risk_match=_make_risk_match(),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=mock_client,
            model="test-model",
        )


@pytest.mark.parametrize(
    "make_error",
    [connection_failure, server_error, authentication_failure],
    ids=["connection-error", "http-5xx", "http-401"],
)
def test_synthesize_causal_chain_api_error_propagates_untouched(mock_client, make_error):
    error = make_error()
    mock_client.complete.side_effect = error
    collector: list[LLMCallRecord] = []

    with pytest.raises(type(error)) as excinfo:
        synthesize_causal_chain(
            risk_match=_make_risk_match(),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=mock_client,
            model="test-model",
            records=collector,
        )

    assert excinfo.value is error
    assert collector == []


def test_synthesize_causal_chain_api_error_not_wrapped_as_validation_exhaustion(mock_client):
    # An APIConnectionError failed_attempts entry must not count as validation exhaustion.
    error = validation_exhaustion(openai.APIConnectionError(request=httpx.Request("POST", "http://localhost")))
    mock_client.complete.side_effect = error

    with pytest.raises(ValidationRetryExhausted):
        synthesize_causal_chain(
            risk_match=_make_risk_match(),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=mock_client,
            model="test-model",
        )


def test_synthesize_causal_chain_non_client_error_propagates(mock_client):
    mock_client.complete.side_effect = ConnectionError("endpoint down")

    with pytest.raises(ConnectionError):
        synthesize_causal_chain(
            risk_match=_make_risk_match(),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=mock_client,
            model="test-model",
        )


def _real_client(handler):
    """Build the production client stack over a stubbed transport."""
    config = LLMConfig(base_url="http://localhost:8000/v1", model="test-model", max_retries=1, sdk_max_retries=0)
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    with patch(
        "asago_policy_mapper.llm.OpenAI",
        lambda **kw: openai.OpenAI(http_client=http_client, **kw),
    ):
        return create_client(config)


def _completion_response(content):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def test_synthesize_causal_chain_real_stack_invalid_output_is_skipped(caplog):
    calls = []

    def handler(request):
        calls.append(request)
        return _completion_response('{"items": "not a list"}')

    with caplog.at_level(logging.WARNING, logger="asago_policy_mapper.extract.attribute"):
        result = synthesize_causal_chain(
            risk_match=_make_risk_match("atlas-bias"),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=_real_client(handler),
            model="test-model",
        )

    assert result is None
    assert len(calls) == 2
    assert any("atlas-bias" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_synthesize_causal_chain_real_stack_server_error_propagates():
    def handler(request):
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    with pytest.raises(openai.InternalServerError):
        synthesize_causal_chain(
            risk_match=_make_risk_match(),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=_real_client(handler),
            model="test-model",
        )


def test_synthesize_causal_chain_real_stack_connection_error_propagates():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(openai.APIConnectionError):
        synthesize_causal_chain(
            risk_match=_make_risk_match(),
            chunk_texts={0: "Some text.", 2: "More text."},
            client=_real_client(handler),
            model="test-model",
        )


def test_synthesize_causal_chain_records_call(mock_client):
    mock_client.complete.return_value = CallOutcome(
        _CausalChains(
            items=[
                _CausalChain(
                    threat="Threat",
                    threat_source="Source",
                    vulnerability="Vuln",
                    consequence="Consequence",
                    impact="Impact",
                ),
            ]
        )
    )

    risk = _make_risk_match()
    chunk_texts = {0: "Text.", 2: "More."}
    collector: list[LLMCallRecord] = []

    synthesize_causal_chain(
        risk_match=risk,
        chunk_texts=chunk_texts,
        client=mock_client,
        model="test-model",
        records=collector,
    )

    assert len(collector) == 1
    assert collector[0].stage == "causal_synthesis"
    assert collector[0].call_id == "causal-001"
    assert collector[0].risk_ids == ["atlas-bias"]
    assert collector[0].duration_ms >= 0
