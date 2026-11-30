"""Shared test doubles for asago-policy-mapper tests."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from asago_policy_mapper.extract.models import EvidenceSpan, RetrievalScores, RiskMatch, ScoredCandidate


def make_candidate(
    risk_id: str = "R-001",
    *,
    risk_name: str | None = None,
    risk_description: str = "d",
    cross_encoder_score: float | None = 0.9,
    **overrides: Any,
) -> ScoredCandidate:
    """Build a minimal ScoredCandidate with concise defaults."""
    return ScoredCandidate(
        risk_id=risk_id,
        risk_name=risk_name if risk_name is not None else risk_id,
        risk_description=risk_description,
        cross_encoder_score=cross_encoder_score,
        **overrides,
    )


def make_risk_match(
    risk_id: str = "R-001",
    *,
    risk_name: str | None = None,
    risk_description: str = "d",
    taxonomy: str = "t",
    confidence: float | None = 0.9,
    grounding_confidence: str = "high",
    accepted_by: str = "threshold",
    evidence: list[EvidenceSpan] | None = None,
    scores: RetrievalScores | None = None,
    **overrides: Any,
) -> RiskMatch:
    """Build a minimal RiskMatch with concise defaults."""
    return RiskMatch(
        risk_id=risk_id,
        risk_name=risk_name if risk_name is not None else risk_id,
        risk_description=risk_description,
        taxonomy=taxonomy,
        confidence=confidence,
        grounding_confidence=grounding_confidence,
        accepted_by=accepted_by,
        evidence=evidence if evidence is not None else [EvidenceSpan(text="text", document="doc.pdf", chunk_index=0)],
        scores=scores
        if scores is not None
        else RetrievalScores(bm25_rank=1, embedding_distance=0.1, cross_encoder_score=0.9, rrf_score=0.05),
        **overrides,
    )


def make_mock_client(
    return_value: Any = None,
    *,
    side_effect: Any = None,
) -> MagicMock:
    """Return a MagicMock LLM client whose ``for_stage`` routes to ``.complete``."""
    client = MagicMock()
    client.for_stage = lambda stage: client
    if side_effect is not None:
        client.complete.side_effect = side_effect
    elif return_value is not None:
        client.complete.return_value = return_value
    return client
