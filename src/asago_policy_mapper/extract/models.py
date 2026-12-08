from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator
from typing_extensions import TypedDict


def _reject_nan(value: float | None) -> float | None:
    """Reject NaN scores: they break deterministic ordering keys. None passes through."""
    if value is not None and value != value:
        raise ValueError("score must not be NaN")
    return value


ACCEPTED_BY = Literal[
    "rank",
    "threshold",
    "rrf",
    "query_gen",
    "llm_judge",
    "auto_promoted",
    "expansion",
]


class ScoredCandidate(BaseModel):
    risk_id: str
    risk_name: str
    risk_description: str
    bm25_rank: int = 0
    embedding_distance: float = 0.0
    cross_encoder_score: float = 0.0
    rrf_score: float = 0.0
    risk_type: str | None = None
    rerank_source: Literal["cross_encoder", "colbert"] | None = None
    rerank_unscored: bool = False
    accepted_by: ACCEPTED_BY | None = None

    _reject_nan_score = field_validator("cross_encoder_score")(_reject_nan)


DPV_RISK_CONTROLS = Literal[
    "AvoidanceControl",
    "MitigationControl",
    "ModificationControl",
    "MonitorControl",
    "InterruptionControl",
    "InterventionControl",
    "ReductionControl",
    "ResolutionControl",
    "InvestigationControl",
    "OverrideControl",
    "TransferControl",
]


class MitigationRef(BaseModel):
    action_id: str
    action_name: str | None = None
    description: str | None = None
    source: str
    category: Literal["technical", "operational", "governance"] | None = None
    risk_control: DPV_RISK_CONTROLS | None = None


class EvidenceSpan(BaseModel):
    text: str
    document: str
    page: int | None = None
    section: str | None = None
    chunk_index: int | None
    sentence_index: int = 0
    cross_encoder_score: float = 0.0
    verification: Literal["verified", "normalized", "not_found"] | None = None
    found_chunk_index: int | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def text_length(self) -> int:
        return len(self.text)

    _reject_nan_score = field_validator("cross_encoder_score")(_reject_nan)


class RetrievalScores(BaseModel):
    bm25_rank: int
    embedding_distance: float
    cross_encoder_score: float | None
    cross_encoder_source: Literal["cross_encoder", "colbert"] | None = None
    rrf_score: float


RERANKER_CONFIDENCE_SOURCES = frozenset({"cross_encoder", "colbert"})
CONFIDENCE_FOLLOWS_MEASUREMENT = frozenset({"cross_encoder", "colbert", "none"})


class CatalogCausalProvenance(TypedDict):
    """A causal field supplied by the built-in YAML catalog tables."""

    source: Literal["catalog"]
    risk_id: str


class GeneratedCausalProvenance(TypedDict):
    """A causal field supplied by LLM causal synthesis."""

    source: Literal["generated"]


CausalProvenanceValue = CatalogCausalProvenance | GeneratedCausalProvenance


class RiskMatch(BaseModel):
    risk_id: str
    risk_name: str
    risk_description: str
    taxonomy: str = ""
    confidence: float | None
    confidence_source: Literal["cross_encoder", "colbert", "rrf", "none"] = "none"
    grounding_confidence: str
    accepted_by: ACCEPTED_BY
    evidence: list[EvidenceSpan]
    scores: RetrievalScores
    mitigations: list[MitigationRef] = []
    threat: str | None = None
    threat_source: str | None = None
    vulnerability: str | None = None
    consequence: str | None = None
    impact: str | None = None
    scores_inherited_from: str | None = None
    causal_status: (
        Literal[
            "generated",
            "no_evidence",
            "empty_answer",
            "validation_exhausted",
            "disabled_synthesis_off",
            "disabled_no_client",
            "disabled_no_grounding",
        ]
        | None
    ) = None
    causal_provenance: dict[str, CausalProvenanceValue] = {}

    _reject_nan_confidence = field_validator("confidence")(_reject_nan)

    @model_validator(mode="after")
    def _confidence_needs_a_source(self) -> RiskMatch:
        if self.confidence is not None and self.confidence_source == "none":
            raise ValueError(
                "numeric confidence requires a confidence_source other than 'none' "
                f"(risk {self.risk_id} has confidence={self.confidence})"
            )
        return self


class RetrievalStats(BaseModel):
    total_chunks: int
    total_candidates_retrieved: int
    auto_accepted: int
    llm_judged: int
    auto_promoted: int = 0
    grounding_filtered: int
    prefilter_dropped: int | None = Field(default=None, exclude_if=lambda v: v is None)
    timing_ms: dict[str, float] = {}


class ChunkSummary(BaseModel):
    index: int
    source: str
    page: int | None = None
    section: str | None = None
    text_preview: str
    candidates_retrieved: int
    auto_accepted: int
    borderline: int
    discarded: int
    bm25_rescued: int = 0
    rerank_unscored: int = 0
    accepted_risk_ids: list[str] = []


class DecisionItem(BaseModel):
    """One risk's raw assessor answers and reduced keep/drop verdict."""

    risk_id: str
    answers: list[dict]
    keep: bool
    reason: str


class DecisionLog(BaseModel):
    """Decision seam record of one keep/drop reduction."""

    question_id: str
    question_version: str
    prompt_name: str
    prompt_sha256: str
    assessor_id: str
    rule_id: str
    latency_ms: float
    items: list[DecisionItem]
    unmatched_ids: list[str] = []


class LLMCallRecord(BaseModel):
    call_id: str
    stage: Literal["judge", "grounding", "variant_grounding", "causal_synthesis", "query_gen", "scope"]
    chunk_index: int = -1
    risk_ids: list[str]
    messages: list[dict]
    response: dict | str | list[dict]
    duration_ms: float
    result_summary: str
    prompt_shortenings: list[dict] = []
    decision: DecisionLog | None = None


class FilteredCandidate(BaseModel):
    risk_id: str
    risk_name: str
    taxonomy: str = ""
    cross_encoder_score: float | None
    rrf_score: float = 0.0
    bm25_rank: int = 0
    accepted_by: str
    chunk_index: int
    dropped_by: str | None = Field(default=None, exclude_if=lambda v: v is None)
    score: float | None = Field(default=None, exclude_if=lambda v: v is None)
    reason: str | None = Field(default=None, exclude_if=lambda v: v is None)


class DecisionCallRecord(BaseModel):
    """One decision-stage call: request bodies, optional response readouts, and decision log."""

    stage: str
    chunk_index: int
    requests: list[Any]
    decision: DecisionLog | None = None
    responses: list[Any] | None = Field(default=None, exclude_if=lambda v: v is None)


class RemovedVariantGroup(BaseModel):
    """A collapsed variant group that variant grounding removed from the output."""

    parent_id: str
    stage: Literal["grounding", "expansion"]
    reason: Literal["no_variant_grounded", "no_parent_evidence"]
    attempted_variant_ids: list[str]


class ExtractionResult(BaseModel):
    version: str = "0.4"
    risks: list[RiskMatch]
    source_documents: list[str]
    token_usage: dict = {}
    retrieval_stats: RetrievalStats
    metadata: dict = {}
    chunks: list[ChunkSummary] = []
    llm_calls: list[LLMCallRecord] = []
    grounding_filtered_candidates: list[FilteredCandidate] = []
    decision_calls: list[DecisionCallRecord] | None = Field(default=None, exclude_if=lambda v: v is None)
    removed_variant_groups: list[RemovedVariantGroup] = Field(default_factory=list, exclude_if=lambda v: not v)
    eval: dict | None = None


class _GroundingVerdict(BaseModel):
    risk_id: str
    grounded: bool
    confidence: Literal["high", "medium", "low"]


class _RiskEvidence(BaseModel):
    risk_id: str
    grounded: bool
    confidence: Literal["high", "medium", "low"]
    quotes: list[str]


class _RiskEvidenceList(BaseModel):
    items: list[_RiskEvidence]


class _CausalChain(BaseModel):
    threat: str
    threat_source: str
    vulnerability: str
    consequence: str
    impact: str


class _CausalChains(BaseModel):
    items: list[_CausalChain]


CausalSynthesisStatus = Literal["generated", "no_evidence", "empty_answer", "validation_exhausted"]


@dataclass
class CausalSynthesisResult:
    """Result of one causal-synthesis attempt with its outcome status."""

    status: CausalSynthesisStatus
    chain: _CausalChain | None = None


@dataclass
class RetrievalConfig:
    bi_encoder_model: str = "all-mpnet-base-v2"
    bi_encoder_api_key: str = "none"
    bi_encoder_model_name: str | None = None
    query_instruction: str = (
        "Given a text passage from an AI governance policy document, retrieve AI risk"
        " descriptions that are relevant to the concepts, requirements, or concerns"
        " discussed in the passage"
    )
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    cross_encoder_type: str = "score"
    cross_encoder_model_name: str | None = None
    colbert_model: str | None = None
    chunk_max_tokens: int = 512
    top_n_accept: int = 10
    top_n_judge: int = 10
    min_score_floor: float = 0.70
    threshold_high: float | None = None
    threshold_low: float | None = None
    bm25_rescue_rank: int = 0
    rrf_min_score: float = 0.01
    use_cross_encoder: bool = True
    no_judge: bool = False
    no_grounding: bool = False
    judge_prompt: str = "judge_risk"
    judge_context_tokens: int = 0
    expand_siblings: bool = True
    grounding_passes: int = 3
    expansion_passes: int = 3
    no_causal_synthesis: bool = False
    grounding_batch_size: int = 15
    query_gen: bool = True

    @property
    def effective_cross_encoder_model(self) -> str | None:
        if not self.use_cross_encoder or self.colbert_model:
            return None
        return self.cross_encoder_model

    def to_metadata(self) -> dict:
        return {
            "bi_encoder_model": self.bi_encoder_model,
            "cross_encoder_model": self.effective_cross_encoder_model,
            "cross_encoder_type": self.cross_encoder_type,
            "cross_encoder_model_name": self.cross_encoder_model_name,
            "use_cross_encoder": self.use_cross_encoder,
            "colbert_model": self.colbert_model,
            "chunk_max_tokens": self.chunk_max_tokens,
            "top_n_accept": self.top_n_accept,
            "top_n_judge": self.top_n_judge,
            "min_score_floor": self.min_score_floor,
            "threshold_high": self.threshold_high,
            "threshold_low": self.threshold_low,
            "bm25_rescue_rank": self.bm25_rescue_rank,
            "rrf_min_score": self.rrf_min_score,
            "judge_prompt": self.judge_prompt,
            "no_judge": self.no_judge,
            "no_grounding": self.no_grounding,
            "judge_context_tokens": self.judge_context_tokens,
            "expand_siblings": self.expand_siblings,
            "grounding_passes": self.grounding_passes,
            "expansion_passes": self.expansion_passes,
            "no_causal_synthesis": self.no_causal_synthesis,
            "grounding_batch_size": self.grounding_batch_size,
            "query_gen": self.query_gen,
        }
