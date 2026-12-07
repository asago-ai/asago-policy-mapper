"""Truth-table tests for the run-plan resolver."""

import itertools

import pytest

from asago_policy_mapper.extract.models import RetrievalConfig
from asago_policy_mapper.extract.plan import resolve_plan

_QG = ("query_gen",)
_JUDGE = ("judge",)
_GROUND = ("grounding", "variant_grounding")
_EXPANSION = ("expansion",)
_CAUSAL = ("causal_synthesis",)

# Key: (query_gen, use_cross_encoder, no_judge, no_grounding, expand_siblings,
#       no_causal_synthesis) -> (judge, llm_stages).
_MODE_ROWS = {
    (False, False, False, False, False, False): ("none", _GROUND + _CAUSAL),
    (False, False, False, False, False, True): ("none", _GROUND),
    (False, False, False, False, True, False): ("none", _GROUND + _EXPANSION + _CAUSAL),
    (False, False, False, False, True, True): ("none", _GROUND + _EXPANSION),
    (False, False, False, True, False, False): ("none", ()),
    (False, False, False, True, False, True): ("none", ()),
    (False, False, False, True, True, False): ("none", ()),
    (False, False, False, True, True, True): ("none", ()),
    (False, False, True, False, False, False): ("none", _GROUND + _CAUSAL),
    (False, False, True, False, False, True): ("none", _GROUND),
    (False, False, True, False, True, False): ("none", _GROUND + _EXPANSION + _CAUSAL),
    (False, False, True, False, True, True): ("none", _GROUND + _EXPANSION),
    (False, False, True, True, False, False): ("none", ()),
    (False, False, True, True, False, True): ("none", ()),
    (False, False, True, True, True, False): ("none", ()),
    (False, False, True, True, True, True): ("none", ()),
    (False, True, False, False, False, False): ("llm", _JUDGE + _GROUND + _CAUSAL),
    (False, True, False, False, False, True): ("llm", _JUDGE + _GROUND),
    (False, True, False, False, True, False): ("llm", _JUDGE + _GROUND + _EXPANSION + _CAUSAL),
    (False, True, False, False, True, True): ("llm", _JUDGE + _GROUND + _EXPANSION),
    (False, True, False, True, False, False): ("llm", _JUDGE),
    (False, True, False, True, False, True): ("llm", _JUDGE),
    (False, True, False, True, True, False): ("llm", _JUDGE),
    (False, True, False, True, True, True): ("llm", _JUDGE),
    (False, True, True, False, False, False): ("auto_promote", _GROUND + _CAUSAL),
    (False, True, True, False, False, True): ("auto_promote", _GROUND),
    (False, True, True, False, True, False): ("auto_promote", _GROUND + _EXPANSION + _CAUSAL),
    (False, True, True, False, True, True): ("auto_promote", _GROUND + _EXPANSION),
    (False, True, True, True, False, False): ("auto_promote", ()),
    (False, True, True, True, False, True): ("auto_promote", ()),
    (False, True, True, True, True, False): ("auto_promote", ()),
    (False, True, True, True, True, True): ("auto_promote", ()),
    (True, False, False, False, False, False): ("none", _QG + _GROUND + _CAUSAL),
    (True, False, False, False, False, True): ("none", _QG + _GROUND),
    (True, False, False, False, True, False): ("none", _QG + _GROUND + _EXPANSION + _CAUSAL),
    (True, False, False, False, True, True): ("none", _QG + _GROUND + _EXPANSION),
    (True, False, False, True, False, False): ("none", _QG),
    (True, False, False, True, False, True): ("none", _QG),
    (True, False, False, True, True, False): ("none", _QG),
    (True, False, False, True, True, True): ("none", _QG),
    (True, False, True, False, False, False): ("none", _QG + _GROUND + _CAUSAL),
    (True, False, True, False, False, True): ("none", _QG + _GROUND),
    (True, False, True, False, True, False): ("none", _QG + _GROUND + _EXPANSION + _CAUSAL),
    (True, False, True, False, True, True): ("none", _QG + _GROUND + _EXPANSION),
    (True, False, True, True, False, False): ("none", _QG),
    (True, False, True, True, False, True): ("none", _QG),
    (True, False, True, True, True, False): ("none", _QG),
    (True, False, True, True, True, True): ("none", _QG),
    (True, True, False, False, False, False): ("llm", _QG + _JUDGE + _GROUND + _CAUSAL),
    (True, True, False, False, False, True): ("llm", _QG + _JUDGE + _GROUND),
    (True, True, False, False, True, False): ("llm", _QG + _JUDGE + _GROUND + _EXPANSION + _CAUSAL),
    (True, True, False, False, True, True): ("llm", _QG + _JUDGE + _GROUND + _EXPANSION),
    (True, True, False, True, False, False): ("llm", _QG + _JUDGE),
    (True, True, False, True, False, True): ("llm", _QG + _JUDGE),
    (True, True, False, True, True, False): ("llm", _QG + _JUDGE),
    (True, True, False, True, True, True): ("llm", _QG + _JUDGE),
    (True, True, True, False, False, False): ("auto_promote", _QG + _GROUND + _CAUSAL),
    (True, True, True, False, False, True): ("auto_promote", _QG + _GROUND),
    (True, True, True, False, True, False): ("auto_promote", _QG + _GROUND + _EXPANSION + _CAUSAL),
    (True, True, True, False, True, True): ("auto_promote", _QG + _GROUND + _EXPANSION),
    (True, True, True, True, False, False): ("auto_promote", _QG),
    (True, True, True, True, False, True): ("auto_promote", _QG),
    (True, True, True, True, True, False): ("auto_promote", _QG),
    (True, True, True, True, True, True): ("auto_promote", _QG),
}


@pytest.mark.parametrize("prefilter", [False, True])
@pytest.mark.parametrize(
    "query_gen,use_cross_encoder,no_judge,no_grounding,expand_siblings,no_causal_synthesis",
    list(itertools.product((False, True), repeat=6)),
)
def test_plan_matrix(
    query_gen,
    use_cross_encoder,
    no_judge,
    no_grounding,
    expand_siblings,
    no_causal_synthesis,
    prefilter,
):
    flags = (query_gen, use_cross_encoder, no_judge, no_grounding, expand_siblings, no_causal_synthesis)
    expected_judge, expected_stages = _MODE_ROWS[flags]
    retrieval = RetrievalConfig(
        query_gen=query_gen,
        use_cross_encoder=use_cross_encoder,
        no_judge=no_judge,
        no_grounding=no_grounding,
        expand_siblings=expand_siblings,
        no_causal_synthesis=no_causal_synthesis,
    )
    plan = resolve_plan(retrieval, prefilter=prefilter, explicit=frozenset())
    grounding = not no_grounding
    assert plan.candidate_source == ("query_gen" if query_gen else "per_chunk")
    assert plan.rerank == ("cross_encoder" if use_cross_encoder else "none")
    assert plan.judge == expected_judge
    assert plan.grounding is grounding
    assert plan.variant_grounding is grounding
    assert plan.expansion is (grounding and expand_siblings)
    assert plan.causal_synthesis is (grounding and not no_causal_synthesis)
    assert plan.prefilter is (prefilter and grounding)
    assert plan.judge_context_tokens == retrieval.judge_context_tokens
    assert plan.llm_stages == expected_stages
    assert plan.needs_llm is bool(expected_stages)
    assert plan.warnings == ()


@pytest.mark.parametrize(("use_ce", "expected_judge"), [(True, "llm"), (False, "none")])
def test_rerank_label_reflects_colbert(use_ce, expected_judge):
    plan = resolve_plan(
        RetrievalConfig(colbert_model="colbert-ir", query_gen=False, use_cross_encoder=use_ce),
        prefilter=False,
        explicit=frozenset(),
    )
    assert plan.candidate_source == "per_chunk"
    assert plan.rerank == "colbert"
    assert plan.judge == expected_judge


@pytest.mark.parametrize(
    ("cfg", "explicit", "expected_warnings"),
    [
        pytest.param(
            RetrievalConfig(use_cross_encoder=False, no_judge=True),
            frozenset({"--no-judge", "--no-cross-encoder"}),
            ("--no-judge is redundant with --no-cross-encoder: no borderline candidates exist to judge",),
            id="redundant-no-judge",
        ),
        pytest.param(
            RetrievalConfig(use_cross_encoder=False, no_judge=True),
            frozenset(),
            (),
            id="implicit-no-judge-silent",
        ),
        pytest.param(
            RetrievalConfig(no_grounding=True, expand_siblings=True),
            frozenset({"--expand-siblings"}),
            ("--expand-siblings is ignored with --no-grounding: expansion needs grounded matches",),
            id="expand-ignored-no-grounding",
        ),
        pytest.param(
            RetrievalConfig(no_grounding=True, expand_siblings=True),
            frozenset(),
            (),
            id="implicit-expand-silent",
        ),
        pytest.param(
            RetrievalConfig(query_gen=False),
            frozenset({"--rrf-min-score"}),
            ("--rrf-min-score is ignored in per-chunk cross-encoder mode: the floor needs --no-cross-encoder",),
            id="rrf-ignored-per-chunk-ce",
        ),
        pytest.param(
            RetrievalConfig(query_gen=False, use_cross_encoder=False),
            frozenset({"--rrf-min-score"}),
            (),
            id="rrf-honoured-without-ce",
        ),
        pytest.param(
            RetrievalConfig(use_cross_encoder=False, judge_context_tokens=512),
            frozenset({"--judge-context-tokens"}),
            ("--judge-context-tokens is unused: the judge does not run as an LLM stage",),
            id="judge-tokens-unused",
        ),
        pytest.param(
            RetrievalConfig(query_gen=False, judge_context_tokens=512),
            frozenset({"--judge-context-tokens"}),
            (),
            id="judge-tokens-used",
        ),
        pytest.param(
            RetrievalConfig(query_gen=False),
            frozenset({"--top-n-accept"}),
            (),
            id="unrelated-explicit-flag",
        ),
        pytest.param(
            RetrievalConfig(use_cross_encoder=False, rrf_min_score=0.0),
            frozenset({"--rrf-min-score"}),
            (
                "--rrf-min-score is zero: the per-chunk floor is dropped (every fused "
                "candidate passes without a cross-encoder), and query-generation "
                "searches fall back to the default floor",
            ),
            id="zero-rrf-no-ce-qg",
        ),
        pytest.param(
            RetrievalConfig(use_cross_encoder=False, rrf_min_score=-0.5),
            frozenset({"--rrf-min-score"}),
            (),
            id="negative-rrf-no-ce",
        ),
        pytest.param(
            RetrievalConfig(query_gen=False, use_cross_encoder=False, rrf_min_score=0.0),
            frozenset({"--rrf-min-score"}),
            ("--rrf-min-score is zero: the per-chunk floor is dropped and every fused candidate passes",),
            id="zero-rrf-per-chunk-no-ce",
        ),
        pytest.param(
            RetrievalConfig(use_cross_encoder=False, rrf_min_score=0.0),
            frozenset(),
            (),
            id="implicit-zero-rrf-silent",
        ),
        pytest.param(
            RetrievalConfig(rrf_min_score=0.0),
            frozenset({"--rrf-min-score"}),
            (
                "--rrf-min-score is zero: it sets no floor, leaves the per-chunk path "
                "unchanged, and query-generation searches fall back to the default floor",
            ),
            id="zero-rrf-ce-qg",
        ),
        pytest.param(
            RetrievalConfig(rrf_min_score=-0.5),
            frozenset({"--rrf-min-score"}),
            (),
            id="negative-rrf-ce",
        ),
        pytest.param(
            RetrievalConfig(rrf_min_score=0.02),
            frozenset({"--rrf-min-score"}),
            (),
            id="positive-rrf-ce-qg",
        ),
        pytest.param(
            RetrievalConfig(colbert_model="colbert-ir", rrf_min_score=0.02),
            frozenset({"--rrf-min-score"}),
            ("--rrf-min-score is ignored with --colbert-model: ColBERT retrieval has no RRF floor",),
            id="colbert-ignores-rrf",
        ),
    ],
)
def test_plan_warnings(cfg, explicit, expected_warnings):
    plan = resolve_plan(cfg, prefilter=False, explicit=explicit)
    assert plan.warnings == expected_warnings
    # Explicit warning flags never alter the resolved structural modes.
    baseline = resolve_plan(cfg, prefilter=False, explicit=frozenset())
    assert (plan.judge, plan.rerank, plan.grounding, plan.llm_stages) == (
        baseline.judge,
        baseline.rerank,
        baseline.grounding,
        baseline.llm_stages,
    )


_NO_LLM = RetrievalConfig(no_judge=True, no_grounding=True, query_gen=False, expand_siblings=False)


def test_explicit_auto_scope_warns_when_no_llm_stage_runs():
    plan = resolve_plan(_NO_LLM, prefilter=False, explicit=frozenset({"--scope"}), scope="auto")

    assert plan.scope == "auto"
    assert any("--scope auto needs an LLM client" in w for w in plan.warnings)


@pytest.mark.parametrize(
    ("cfg", "explicit", "scope"),
    [
        (_NO_LLM, frozenset(), "auto"),
        (_NO_LLM, frozenset({"--scope"}), "general"),
        (_NO_LLM, frozenset({"--scope"}), "agentic"),
        (RetrievalConfig(), frozenset({"--scope"}), "auto"),
    ],
)
def test_scope_warning_absent_when_not_applicable(cfg, explicit, scope):
    plan = resolve_plan(cfg, prefilter=False, explicit=explicit, scope=scope)

    assert not any("--scope" in w for w in plan.warnings)
