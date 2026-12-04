"""End-to-end wiring tests for RunPlan across CLI, pipeline, index, and retrieve."""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest
import typer
from typer.testing import CliRunner

from asago_policy_mapper import cli
from asago_policy_mapper.extract import index as index_mod
from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.models import ExtractionResult, RetrievalConfig, RetrievalStats
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.plan import RRF_MIN_SCORE_ERROR, RunPlan, resolve_plan
from asago_policy_mapper.extract.retrieve import ChunkResult
from tests.fakes import (
    FakeNexus,
    FakeRisk,
    StubIndex,
    make_candidate,
    make_fake_ground,
    patch_pipeline,
    validate_extract_kwargs,
)

runner = CliRunner()

POLICY_TEXT = (
    "Organizations deploying automated decision systems must evaluate training data "
    "for bias, protect personal information, and maintain human oversight throughout."
)


def _cand(rid: str = "R-1", *, ce: float = 0.85, rrf: float = 0.03):
    return make_candidate(
        rid, risk_name=f"Risk {rid}", risk_description=f"Desc {rid}", cross_encoder_score=ce, rrf_score=rrf
    )


def _doc(tmp_path, name: str = "policy.md", text: str = POLICY_TEXT):
    p = tmp_path / name
    p.write_text(text)
    return p


def _fake_result(auto_accepted: int = 4, llm_judged: int = 2, grounding_filtered: int = 1) -> ExtractionResult:
    return ExtractionResult(
        risks=[],
        source_documents=[],
        retrieval_stats=RetrievalStats(
            total_chunks=1,
            total_candidates_retrieved=auto_accepted + llm_judged,
            auto_accepted=auto_accepted,
            llm_judged=llm_judged,
            grounding_filtered=grounding_filtered,
        ),
    )


def _chunk_result(idx: int, *, accepted=(), borderline=(), page=1, section=None) -> ChunkResult:
    return ChunkResult(
        chunk_index=idx,
        source="doc.md",
        page=page,
        section=section,
        accepted=list(accepted),
        borderline=list(borderline),
        borderline_judged=[],
        stats={},
    )


def _patch_cli_extract(monkeypatch, run_fn=None) -> None:
    monkeypatch.setattr(
        "ai_atlas_nexus.AIAtlasNexus", lambda base_dir=None: FakeNexus(base_dir=base_dir, risks=[FakeRisk()])
    )
    monkeypatch.setattr(pipeline, "run_extraction", run_fn or (lambda **kw: _fake_result()))
    monkeypatch.setattr(cli, "_attach_mitigations", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_write_extraction_reports", lambda *a, **kw: None)


# --- CLI validation, warnings, summary, and plan forwarding ---


@pytest.mark.parametrize(
    ("overrides", "expected_err"),
    [
        pytest.param(
            {
                "base_url": None,
                "model": None,
                "retrieval": RetrievalConfig(query_gen=True, no_grounding=True, no_judge=True, expand_siblings=False),
            },
            "query_gen",
            id="needs-llm-query-gen",
        ),
        pytest.param(
            {
                "base_url": "http://localhost:8000/v1",
                "model": None,
                "retrieval": RetrievalConfig(query_gen=False, no_grounding=True, no_judge=False, expand_siblings=False),
            },
            "judge",
            id="needs-llm-missing-model",
        ),
        pytest.param(
            {
                "base_url": None,
                "model": None,
                "retrieval": RetrievalConfig(
                    query_gen=False, no_grounding=False, no_judge=True, no_causal_synthesis=True, expand_siblings=False
                ),
            },
            "grounding, variant_grounding",
            id="needs-llm-grounding",
        ),
        pytest.param(
            {"prefilter": True, "retrieval": RetrievalConfig(no_grounding=True)},
            "--prefilter-profile requires grounding",
            id="prefilter-no-grounding",
        ),
        pytest.param(
            {
                "base_url": None,
                "model": None,
                "retrieval": RetrievalConfig(query_gen=False, no_judge=True, no_grounding=True, rrf_min_score=-0.01),
            },
            RRF_MIN_SCORE_ERROR,
            id="negative-rrf-min-score",
        ),
    ],
)
def test_validate_extract_options_errors(tmp_path, capsys, overrides, expected_err):
    kwargs = validate_extract_kwargs(tmp_path, **overrides)
    with pytest.raises(typer.Exit):
        cli._validate_extract_options(**kwargs)
    assert expected_err in capsys.readouterr().err


@pytest.mark.parametrize(
    ("retrieval", "expected_fragment"),
    [
        (RetrievalConfig(query_gen=True, no_judge=True, no_grounding=True), "(IR-only, query generation)"),
        (RetrievalConfig(query_gen=False, no_judge=True, no_grounding=True), "(IR-only, no LLM stages)"),
        (RetrievalConfig(query_gen=False, no_judge=False, no_grounding=True), "LLM-judged (no grounding)"),
        (RetrievalConfig(query_gen=False, use_cross_encoder=False, no_grounding=False), "(no cross-encoder)"),
        (RetrievalConfig(query_gen=False, no_judge=True, no_grounding=False), "(no LLM judge)"),
        (RetrievalConfig(query_gen=False, no_judge=False, no_grounding=False), "LLM-judged, 1 grounding-filtered"),
    ],
)
def test_cli_summary_matches_resolved_plan(tmp_path, capsys, retrieval, expected_fragment):
    plan = resolve_plan(retrieval, prefilter=False, explicit=frozenset())
    tracker = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, calls=1)
    result = _fake_result()
    cli._write_extraction_outputs(result, result.model_dump(), tmp_path, "json", plan, tracker)
    out = capsys.readouterr().out
    assert expected_fragment in out
    assert ("Token usage:" in out) is plan.needs_llm


@pytest.mark.parametrize(
    "flags",
    [
        ["--no-query-gen", "--no-judge", "--no-grounding"],
        ["--no-query-gen", "--no-cross-encoder", "--no-grounding"],
        ["--no-query-gen", "--no-cross-encoder", "--no-judge", "--no-grounding"],
        ["--no-query-gen", "--no-grounding", "--expand-siblings", "--no-judge"],
        ["--no-query-gen", "--no-cross-encoder", "--no-grounding", "--rrf-min-score", "0"],
        ["--no-query-gen", "--no-judge", "--no-grounding", "--judge-context-tokens", "256"],
    ],
)
def test_existing_command_lines_accepted(tmp_path, monkeypatch, flags):
    policy = _doc(tmp_path)
    _patch_cli_extract(monkeypatch)
    res = runner.invoke(cli.app, ["extract", str(policy), "-o", str(tmp_path / "out"), *flags])
    assert res.exit_code == 0, res.output


def test_explicit_option_names_reads_real_click_context():
    seen: list[frozenset[str]] = []

    @click.command()
    @click.option("--no-judge", is_flag=True, default=False)
    @click.option("--expand-siblings/--no-expand-siblings", default=True)
    @click.option("--query-gen/--no-query-gen", default=True)
    def cmd(no_judge, expand_siblings, query_gen):
        seen.append(cli._explicit_option_names(("no_judge", "expand_siblings", "query_gen")))

    for args, expected in [
        ([], frozenset()),
        (["--no-judge"], frozenset({"--no-judge"})),
        (["--no-expand-siblings", "--query-gen"], frozenset({"--no-expand-siblings", "--query-gen"})),
    ]:
        ctx = cmd.make_context("cmd", args)
        with ctx:
            cmd.invoke(ctx)
        assert seen.pop() == expected


def test_cli_forwards_resolved_plan_and_emits_overlap_warnings(tmp_path, monkeypatch):
    policy = _doc(tmp_path)
    captured: dict = {}
    _patch_cli_extract(monkeypatch, lambda **kw: (captured.update(kw), _fake_result())[1])

    res = runner.invoke(
        cli.app,
        [
            "extract",
            str(policy),
            "-o",
            str(tmp_path / "out"),
            "--no-query-gen",
            "--no-cross-encoder",
            "--no-judge",
            "--no-grounding",
        ],
    )
    assert res.exit_code == 0, res.output
    assert isinstance(captured["plan"], RunPlan)
    assert any("--no-judge is redundant" in w for w in captured["plan"].warnings)
    assert "Warning: --no-judge is redundant" in res.output


def test_run_pipeline_omits_plan_kwarg_when_none():
    seen: dict = {}
    fake_run = lambda **kw: (seen.update(kw), _fake_result())[1]  # noqa: E731
    cli._run_pipeline([], None, None, [], RetrievalConfig(), False, fake_run)
    assert "plan" not in seen
    plan = resolve_plan(RetrievalConfig(), prefilter=False, explicit=frozenset())
    cli._run_pipeline([], None, None, [], RetrievalConfig(), False, fake_run, plan=plan)
    assert seen["plan"] is plan


# --- Pipeline plan wiring, metadata, and empty runs ---


def test_metadata_records_requested_and_effective(mock_config, tmp_path, monkeypatch):
    doc = _doc(tmp_path)
    patch_pipeline(monkeypatch, index=StubIndex([_cand("R-1")]), ground_fn=make_fake_ground({"R-1"}))
    retrieval = RetrievalConfig(query_gen=False, no_judge=True, no_grounding=True, expand_siblings=False)
    plan = resolve_plan(retrieval, prefilter=False, explicit=frozenset({"--no-judge"}))

    result = pipeline.run_extraction([doc], None, mock_config, [FakeRisk("R-1")], retrieval=retrieval, plan=plan)
    rp = result.metadata["run_plan"]
    assert rp["requested"] == retrieval.to_metadata()
    assert rp["effective"] == asdict(plan)
    assert rp["warnings"] == list(plan.warnings)


def test_empty_run_records_run_plan_only(tmp_path, mock_config):
    retrieval = RetrievalConfig(query_gen=False, no_judge=True, no_grounding=True)
    plan = resolve_plan(retrieval, prefilter=False, explicit=frozenset())

    for doc, risks in ((_doc(tmp_path, "empty.txt", "   \n"), [FakeRisk()]), (_doc(tmp_path), [])):
        res = pipeline.run_extraction([doc], None, mock_config, risks, retrieval=retrieval, plan=plan)
        assert list(res.metadata.keys()) == ["run_plan"]
        assert res.metadata["run_plan"]["effective"] == asdict(plan)


def test_run_extraction_validation_errors(mock_config, tmp_path):
    doc = _doc(tmp_path)
    with pytest.raises(ValueError, match="must not be negative"):
        pipeline.run_extraction([doc], None, mock_config, [FakeRisk()], RetrievalConfig(rrf_min_score=-0.5))

    retrieval = RetrievalConfig(query_gen=False, no_grounding=True)
    wrong_plan = resolve_plan(RetrievalConfig(query_gen=True), prefilter=False, explicit=frozenset())
    with pytest.raises(ValueError, match="does not match"):
        pipeline.run_extraction([doc], None, mock_config, [FakeRisk()], retrieval=retrieval, plan=wrong_plan)

    matching = replace(resolve_plan(retrieval, prefilter=False, explicit=frozenset()), warnings=("cli warning",))
    with pytest.MonkeyPatch.context() as mp:
        patch_pipeline(mp, index=StubIndex())
        res = pipeline.run_extraction([doc], None, mock_config, [FakeRisk()], retrieval=retrieval, plan=matching)
    assert res.metadata["run_plan"]["warnings"] == ["cli warning"]


# --- RRF floor vs reranking separation ---


def test_hybrid_search_explicit_rerank_overrides_floor():
    idx = object.__new__(index_mod.RiskIndex)
    idx._colbert = None
    c1 = _cand("R-1", ce=0.0, rrf=0.0)
    idx.search_bm25 = lambda q, top_k=100: [c1]
    idx.search_semantic = lambda q, top_k=100: [c1]
    rerank_calls: list[str] = []
    idx._rerank_with_scores = lambda text, cands, top_k=50: (
        rerank_calls.append(text),
        (
            [c.model_copy(update={"cross_encoder_score": 0.9, "rerank_source": "cross_encoder"}) for c in cands],
            {c.risk_id: 0.9 for c in cands},
        ),
    )[1]

    out = idx.hybrid_search("q", rrf_min_score=0.5, rerank=True)
    assert len(rerank_calls) == 1 and out[0].cross_encoder_score == 0.9
    out2 = idx.hybrid_search("q", rrf_min_score=0.0, rerank=False)
    assert len(rerank_calls) == 1 and len(out2) == 1 and out2[0].cross_encoder_score == 0.0


@pytest.mark.parametrize(("use_ce", "expected_rerank", "expected_rrf"), [(True, True, 0.0), (False, False, 0.05)])
def test_rrf_floor_does_not_toggle_reranking(mock_config, tmp_path, monkeypatch, use_ce, expected_rerank, expected_rrf):
    doc = _doc(tmp_path)
    stub = StubIndex([_cand("R-1")])
    patch_pipeline(monkeypatch, index=stub)
    pipeline.run_extraction(
        [doc],
        None,
        mock_config,
        [FakeRisk("R-1")],
        RetrievalConfig(
            query_gen=False, use_cross_encoder=use_ce, rrf_min_score=0.05, no_judge=use_ce, no_grounding=True
        ),
    )
    assert stub.search_calls[-1]["rerank"] is expected_rerank
    assert stub.search_calls[-1]["rrf_min_score"] == expected_rrf


# --- Judge-only contexts and plan-driven stage gates ---


def test_judge_context_tokens_and_isolation_from_grounding(mock_config, monkeypatch):
    chunks = [
        Chunk(text=f"Chunk {i} " + "word " * 30, source="doc.md", page=1, section=f"S{i}", index=i) for i in range(4)
    ]
    crs = [
        _chunk_result(0, borderline=[_cand("R-1")], section="S0"),
        _chunk_result(1, accepted=[_cand("R-2")], section="S1"),
    ]
    seen_judge: dict[int, str] = {}
    built_only: list[set[int] | None] = []
    orig_build = pipeline.build_chunk_contexts

    def spy_build(ch, max_context_tokens=1024, only=None):
        built_only.append(only)
        return orig_build(ch, max_context_tokens=max_context_tokens, only=only)

    monkeypatch.setattr(pipeline, "build_chunk_contexts", spy_build)
    monkeypatch.setattr(
        pipeline, "_judge_one", lambda i, cr, *a: (seen_judge.setdefault(i, a[-1]), (i, list(cr.borderline)))[1]
    )
    grounding_contexts = orig_build(chunks, max_context_tokens=1024)
    retrieval = RetrievalConfig(query_gen=False, judge_context_tokens=40)
    plan = resolve_plan(retrieval, prefilter=False, explicit=frozenset())

    pipeline._run_judge(crs, chunks, MagicMock(), mock_config, retrieval, [], plan, chunk_contexts=grounding_contexts)
    assert built_only == [{0}]
    assert len(seen_judge[0]) < len(grounding_contexts[0])


def test_grounding_skipped_without_client_and_judge_follows_plan(mock_config, tmp_path, monkeypatch):
    doc = _doc(tmp_path)
    ground_called: list[bool] = []
    patch_pipeline(
        monkeypatch,
        index=StubIndex([_cand("R-1")]),
        ground_fn=lambda *a, **kw: (ground_called.append(True), ([], [], 0))[1],
    )
    res = pipeline.run_extraction(
        [doc],
        None,
        mock_config,
        [FakeRisk("R-1")],
        RetrievalConfig(query_gen=False, use_cross_encoder=False, no_grounding=False),
    )
    assert ground_called == []
    assert [r.risk_id for r in res.risks] == ["R-1"]

    cr = _chunk_result(0, borderline=[_cand("R-1")], page=None)
    no_judge_plan = replace(
        resolve_plan(RetrievalConfig(query_gen=False), prefilter=False, explicit=frozenset()), judge="none"
    )
    (out,) = pipeline._run_judge(
        [cr], [], MagicMock(), mock_config, RetrievalConfig(query_gen=False), [], no_judge_plan
    )
    assert out.borderline_judged == []
    assert out.accepted == []
