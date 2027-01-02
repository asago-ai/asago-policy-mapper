"""Tests for LayaProbabilityAssessor, LayaModelConfig, numpy scalar hardening, and Laya profile wiring."""

from __future__ import annotations

import ast
import builtins
import json
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from asago_policy_mapper.assessors.laya import LayaModelConfig, LayaProbabilityAssessor, _plain_scalar, _plain_scalars
from asago_policy_mapper.assessors.replay import context_sha256
from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.models import RetrievalConfig, ScoredCandidate
from asago_policy_mapper.extract.prefilter import GroundingPrefilter, prefilter_metadata
from asago_policy_mapper.extract.prefilter_config import (
    LayaPrefilterProfile,
    build_prefilter,
    load_prefilter_profile,
)
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    DropThreshold,
    NoAnswer,
    ProbabilityAnswer,
)
from tests.fakes import FakeRisk, StubIndex, make_cases, make_fake_ground, patch_pipeline


class _FakeAgent:
    def __init__(self, fn):
        self._fn = fn
        self.calls: list[tuple[str, dict]] = []

    def predict(self, state: str, questions: dict):
        self.calls.append((state, questions))
        return self._fn(state, questions)


@pytest.fixture
def fake_laya_mlx(monkeypatch):
    loaded: list[str] = []
    stub_mod = types.ModuleType("laya_mlx")
    stub_mod.load = lambda model: (loaded.append(model), _FakeAgent(lambda s, q: {"answers": {}}))[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "laya_mlx", stub_mod)
    return loaded


def test_laya_module_keeps_laya_mlx_lazy_and_raises_install_hint_when_missing(monkeypatch):
    source = Path("src/asago_policy_mapper/assessors/laya.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "laya_mlx" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "laya_mlx"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, asago_policy_mapper.assessors.laya; assert 'laya_mlx' not in sys.modules"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    monkeypatch.delitem(sys.modules, "laya_mlx", raising=False)
    orig_import = builtins.__import__

    def _block(name, *args, **kwargs):
        if name == "laya_mlx":
            raise ImportError("No module named 'laya_mlx'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block)
    with pytest.raises(ImportError, match="uv pip install laya-mlx"):
        LayaProbabilityAssessor(LayaModelConfig())


def test_laya_assessor_identity_meta_and_answer_types(fake_laya_mlx):
    assessor = LayaProbabilityAssessor(LayaModelConfig())
    assert fake_laya_mlx == ["aac6fef/laya-multilingual-mlx"]
    assert assessor.answer_types == frozenset({ProbabilityAnswer, NoAnswer})
    assert assessor.sends_offsite is False
    assert assessor.in_process is True
    assert assessor.meta.in_process is True
    assert assessor.meta.endpoint_host is None
    assert assessor.meta.sends_offsite is False
    assert assessor.meta.redacts_escaping_exceptions is True

    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.2))
    meta = prefilter_metadata(pf)
    assert meta["endpoint_host"] is None
    assert meta["assessor_id"] == "laya:aac6fef/laya-multilingual-mlx"
    assert meta["fields_sent"] == list(LayaProbabilityAssessor.fields_sent)


def test_laya_digest_summary_numpy_scalars_and_batching(fake_laya_mlx):
    agent = _FakeAgent(
        lambda state, questions: {
            "answers": {qid: {"type": "noul", "noul": np.float32(0.75)} for qid in questions},
            "usage": {"state_tokens_dropped": np.int64(12), "truncated": np.bool_(True)},
        }
    )
    assessor = LayaProbabilityAssessor(LayaModelConfig(max_batch=2), agent=agent)
    context = "Policy passage for digest."
    batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, context, make_cases("R-1", "R-2", "R-1"))

    assert batch.latency_recorded is True
    assert len(agent.calls) == 2  # duplicate R-1 split into separate batch
    assert len(batch.exchange["requests"]) == 2
    req0 = batch.exchange["requests"][0]
    assert req0["summary"] is True
    assert req0["state_sha256"] == context_sha256(context)
    assert req0["state_chars"] == len(context)
    assert context not in json.dumps(req0)

    # Numpy scalars coerced to JSON-serializable builtins and valid probabilities.
    assert batch.answers["R-1"] == (ProbabilityAnswer(0.75), ProbabilityAnswer(0.75))
    resp0 = batch.exchange["responses"][0]
    assert type(resp0["usage"]["state_tokens_dropped"]) is int
    assert type(resp0["usage"]["truncated"]) is bool
    json.dumps(batch.exchange)  # must serialize cleanly


def test_laya_predict_exception_fails_open_and_propagates_interrupt(fake_laya_mlx):
    err_agent = _FakeAgent(lambda s, q: (_ for _ in ()).throw(RuntimeError("mlx oom")))
    assessor = LayaProbabilityAssessor(LayaModelConfig(), agent=err_agent)
    batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))
    assert batch.answers["R-1"] == (NoAnswer("error", "mlx oom"),)
    assert batch.exchange["responses"] == [{"error": "error", "status": None, "detail": "mlx oom"}]

    kb_agent = _FakeAgent(lambda s, q: (_ for _ in ()).throw(KeyboardInterrupt()))
    kb_assessor = LayaProbabilityAssessor(LayaModelConfig(), agent=kb_agent)
    with pytest.raises(KeyboardInterrupt):
        kb_assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))


def test_plain_scalar_coercion_preserves_bools_and_strings():
    assert _plain_scalar(True) is True
    assert _plain_scalar("abc") == "abc"
    assert _plain_scalars({"a": [np.int64(3), np.float32(0.5)]}) == {"a": [3, 0.5]}


@pytest.mark.parametrize("forbidden_key", ["base_url", "api_key_env", "timeout_s"])
def test_laya_profile_forbids_http_fields(tmp_path, forbidden_key):
    p = tmp_path / "bad_laya.yaml"
    val = (
        "http://localhost:8000"
        if forbidden_key == "base_url"
        else ("KEY" if forbidden_key == "api_key_env" else "10.0")
    )
    p.write_text(f"provider: laya\n{forbidden_key}: {val}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_prefilter_profile(p)


def test_laya_profile_and_pipeline_end_to_end(tmp_path, mock_config, monkeypatch, fake_laya_mlx):
    p = tmp_path / "laya.yaml"
    p.write_text("provider: laya\nthreshold: 0.5\nmax_batch: 4\n", encoding="utf-8")
    profile = load_prefilter_profile(p)
    assert isinstance(profile, LayaPrefilterProfile)
    assert profile.model == "aac6fef/laya-multilingual-mlx" and profile.max_batch == 4

    agent = _FakeAgent(
        lambda s, q: {
            "answers": {
                "R-KEEP": {"type": "noul", "noul": 0.9},
                "R-DROP": {"type": "noul", "noul": 0.1},
            },
            "usage": {"state_tokens_dropped": 0, "truncated": False},
        }
    )
    monkeypatch.setattr(sys.modules["laya_mlx"], "load", lambda model: agent)
    pf = build_prefilter(profile)
    assert isinstance(pf.assessor, LayaProbabilityAssessor)

    doc = tmp_path / "policy.md"
    doc.write_text(
        "Organizations must audit training data for bias and enforce strict privacy controls "
        "whenever automated models evaluate individuals in production workflows."
    )
    cands = [
        ScoredCandidate(
            risk_id="R-KEEP",
            risk_name="Keep",
            risk_description="d",
            cross_encoder_score=0.9,
            rerank_source="cross_encoder",
        ),
        ScoredCandidate(
            risk_id="R-DROP",
            risk_name="Drop",
            risk_description="d",
            cross_encoder_score=0.8,
            rerank_source="cross_encoder",
        ),
    ]
    seen_ids: list[list[str]] = []
    patch_pipeline(monkeypatch, StubIndex(cands), ground_fn=make_fake_ground({"R-KEEP"}, seen_ids=seen_ids))

    res = pipeline.run_extraction(
        [doc],
        MagicMock(),
        mock_config,
        [FakeRisk("R-KEEP"), FakeRisk("R-DROP")],
        RetrievalConfig(
            query_gen=False, no_judge=True, expand_siblings=False, no_causal_synthesis=True, grounding_passes=1
        ),
        prefilter=pf,
    )
    assert seen_ids == [["R-KEEP"]]
    assert res.retrieval_stats.prefilter_dropped == 1
    assert res.metadata["prefilter"]["endpoint_host"] is None
    assert res.decision_calls is not None
    assert res.decision_calls[0].responses == [
        {
            "answers": {"R-KEEP": {"type": "noul", "noul": 0.9}, "R-DROP": {"type": "noul", "noul": 0.1}},
            "usage": {"state_tokens_dropped": 0, "truncated": False},
        }
    ]
