"""Resolve the effective RunPlan from requested retrieval options.

Pure, flag-level description of what one extraction run will do; runtime
conditions (missing client, catalog without variants) sit outside the plan.
``explicit`` holds CLI option names passed on the command line in dashed form.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from asago_policy_mapper.extract.models import RetrievalConfig
from asago_policy_mapper.extract.scope import ScopeRequest

RRF_MIN_SCORE_ERROR = "--rrf-min-score must not be negative: it is a floor, never a ceiling"


def validate_rrf_min_score(rrf_min_score: float) -> None:
    """Refuse a negative RRF floor across CLI, pipeline, and battery runner."""
    if rrf_min_score < 0:
        raise ValueError(RRF_MIN_SCORE_ERROR)


@dataclass(frozen=True)
class RunPlan:
    """Effective stage plan for one extraction run."""

    candidate_source: Literal["query_gen", "per_chunk"]
    rerank: Literal["cross_encoder", "colbert", "none"]
    judge: Literal["llm", "auto_promote", "none"]
    grounding: bool
    variant_grounding: bool
    expansion: bool
    causal_synthesis: bool
    prefilter: bool
    judge_context_tokens: int
    llm_stages: tuple[str, ...]
    warnings: tuple[str, ...]
    scope: ScopeRequest = "auto"

    @property
    def needs_llm(self) -> bool:
        """Tell whether any resolved stage calls the LLM."""
        return bool(self.llm_stages)


def resolve_plan(
    retrieval: RetrievalConfig, *, prefilter: bool, explicit: frozenset[str], scope: ScopeRequest = "auto"
) -> RunPlan:
    """Resolve the effective run plan for one combination of options."""
    judge = _resolve_judge(retrieval)
    grounding = not retrieval.no_grounding
    return RunPlan(
        candidate_source="query_gen" if retrieval.query_gen else "per_chunk",
        rerank=_rerank_label(retrieval),
        judge=judge,
        grounding=grounding,
        variant_grounding=grounding,
        expansion=grounding and retrieval.expand_siblings,
        causal_synthesis=grounding and not retrieval.no_causal_synthesis,
        prefilter=prefilter and grounding,
        judge_context_tokens=retrieval.judge_context_tokens,
        llm_stages=_resolve_llm_stages(retrieval, judge),
        warnings=_resolve_warnings(retrieval, judge, explicit, scope),
        scope=scope,
    )


def _resolve_judge(retrieval: RetrievalConfig) -> Literal["llm", "auto_promote", "none"]:
    # Without the cross-encoder, retrieve_chunk emits no borderline candidates.
    if not retrieval.use_cross_encoder:
        return "none"
    return "auto_promote" if retrieval.no_judge else "llm"


def _rerank_label(retrieval: RetrievalConfig) -> Literal["cross_encoder", "colbert", "none"]:
    if retrieval.colbert_model:
        return "colbert"
    return "cross_encoder" if retrieval.use_cross_encoder else "none"


def _resolve_llm_stages(retrieval: RetrievalConfig, judge: Literal["llm", "auto_promote", "none"]) -> tuple[str, ...]:
    stages: list[str] = []
    if retrieval.query_gen:
        stages.append("query_gen")
    if judge == "llm":
        stages.append("judge")
    if not retrieval.no_grounding:
        stages.extend(("grounding", "variant_grounding"))
        if retrieval.expand_siblings:
            stages.append("expansion")
        if not retrieval.no_causal_synthesis:
            stages.append("causal_synthesis")
    return tuple(stages)


def _resolve_warnings(
    retrieval: RetrievalConfig,
    judge: Literal["llm", "auto_promote", "none"],
    explicit: frozenset[str],
    scope: ScopeRequest,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if "--no-judge" in explicit and judge == "none":
        warnings.append("--no-judge is redundant with --no-cross-encoder: no borderline candidates exist to judge")
    if "--expand-siblings" in explicit and retrieval.no_grounding:
        warnings.append("--expand-siblings is ignored with --no-grounding: expansion needs grounded matches")
    warnings.extend(_rrf_min_score_warnings(retrieval, explicit))
    if "--judge-context-tokens" in explicit and judge != "llm":
        warnings.append("--judge-context-tokens is unused: the judge does not run as an LLM stage")
    if "--scope" in explicit and scope == "auto" and not _resolve_llm_stages(retrieval, judge):
        warnings.append(
            "--scope auto needs an LLM client to classify the document: no LLM stage runs, "
            "so agentic risks are kept (scope source: fallback)"
        )
    return tuple(warnings)


def _rrf_min_score_warnings(retrieval: RetrievalConfig, explicit: frozenset[str]) -> list[str]:
    if "--rrf-min-score" not in explicit:
        return []
    if retrieval.colbert_model:
        return ["--rrf-min-score is ignored with --colbert-model: ColBERT retrieval has no RRF floor"]
    if not retrieval.use_cross_encoder:
        return _no_cross_encoder_floor_warnings(retrieval)
    if not retrieval.query_gen:
        return ["--rrf-min-score is ignored in per-chunk cross-encoder mode: the floor needs --no-cross-encoder"]
    if retrieval.rrf_min_score == 0:
        return [
            "--rrf-min-score is zero: it sets no floor, leaves the per-chunk path "
            "unchanged, and query-generation searches fall back to the default floor"
        ]
    return []


def _no_cross_encoder_floor_warnings(retrieval: RetrievalConfig) -> list[str]:
    if retrieval.rrf_min_score != 0:
        return []
    if retrieval.query_gen:
        return [
            "--rrf-min-score is zero: the per-chunk floor is dropped (every fused "
            "candidate passes without a cross-encoder), and query-generation "
            "searches fall back to the default floor"
        ]
    return ["--rrf-min-score is zero: the per-chunk floor is dropped and every fused candidate passes"]
