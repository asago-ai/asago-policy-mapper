"""Tests for JevProbabilityAssessor, and Jev prefilter wiring."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from asago_policy_mapper.assessors._redact import REDACTED
from asago_policy_mapper.assessors.http_probability import HttpProbabilityAssessor, ProbabilityEndpoint
from asago_policy_mapper.assessors.jev import JevProbabilityAssessor
from asago_policy_mapper.extract import pipeline
from asago_policy_mapper.extract.models import RetrievalConfig, ScoredCandidate
from asago_policy_mapper.extract.prefilter import GroundingPrefilter, prefilter_metadata
from asago_policy_mapper.extract.prefilter_config import (
    JevPrefilterProfile,
    build_prefilter,
    load_prefilter_profile,
)
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    DecisionCase,
    DropThreshold,
    NoAnswer,
    ProbabilityAnswer,
    Question,
)
from tests.fakes import (
    FakeRisk,
    StubIndex,
    json_transport,
    make_cases,
    make_fake_ground,
    patch_pipeline,
    scripted_transport,
)

SECRET = "jev-secret-token-98765"


def _local_endpoint(**overrides) -> ProbabilityEndpoint:
    defaults = {
        "base_url": "http://127.0.0.1:9999",
        "model": "jev-test",
        "api_key_env": "TEST_JEV_KEY",
    }
    defaults.update(overrides)
    return ProbabilityEndpoint(**defaults)


def test_endpoint_credential_free_repr_and_profile_requires_explicit_fields(monkeypatch):
    monkeypatch.setenv("TEST_JEV_KEY", SECRET)
    ep = ProbabilityEndpoint(
        base_url="https://jev.example.test",
        model="jev-test",
        api_key_env="TEST_JEV_KEY",
        timeout_s=12.5,
        max_batch=8,
    )
    assert ep.timeout_s == 12.5 and ep.max_batch == 8
    assert SECRET not in repr(ep)
    assert SECRET not in json.dumps(ep.to_dict())

    with pytest.raises(Exception):
        JevPrefilterProfile()


def test_assessor_identity_meta_and_subclass():
    ep = ProbabilityEndpoint(base_url="https://jev.example.test", model="jev-latest", api_key_env="TEST_JEV_KEY")
    assessor = JevProbabilityAssessor(ep, api_key=SECRET)
    assert isinstance(assessor, HttpProbabilityAssessor)
    assert assessor.assessor_id == "jev:jev-latest"
    assert assessor.sends_offsite is True
    assert assessor.meta.endpoint_host == "jev.example.test"
    assert assessor.meta.fields_sent == ("chunk_context", "question", "criterion", "risk_name", "risk_description")
    assert SECRET not in repr(assessor)

    pf = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, 0.15))
    meta = prefilter_metadata(pf)
    assert meta["assessor_id"] == "jev:jev-latest"
    assert meta["fields_sent"] == list(assessor.meta.fields_sent)


def test_request_wire_shape_and_proposition_and_variant_parent():
    captured_reqs: list[httpx.Request] = []

    def responder(req: httpx.Request, body: dict):
        captured_reqs.append(req)
        return {
            "model": "jev-test",
            "answers": {"R-1": {"type": "noul", "noul": 0.8}, "R-P": {"type": "noul", "noul": 0.2}},
        }

    transport, bodies = json_transport(responder)
    assessor = JevProbabilityAssessor(_local_endpoint(), api_key=SECRET, transport=transport)
    custom_q = Question(question_id="custom", version="v1", criterion="Does the passage regulate this risk?")
    cases = [
        DecisionCase(risk_id="R-1", name="Risk One", description="Desc 1"),
        DecisionCase(risk_id="R-P", name="Parent", description="Parent desc", is_variant_parent=True),
    ]
    batch = assessor.assess(custom_q, "Policy passage text.", cases)

    assert len(captured_reqs) == 1
    req = captured_reqs[0]
    assert req.method == "POST"
    assert req.url.path == "/v1/systemone"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    body = bodies[0]
    assert body["model"] == "jev-test"
    assert body["state"] == "Policy passage text."
    assert set(body["questions"].keys()) == {"R-1", "R-P"}
    for rid, name in [("R-1", "Risk One"), ("R-P", "Parent")]:
        q = body["questions"][rid]
        assert q["type"] == "noul"
        assert q["instructions"]["proposition"] == custom_q.criterion
        assert q["instructions"]["risk"]["name"] == name
    assert SECRET not in json.dumps(body)
    assert batch.answers == {"R-1": (ProbabilityAnswer(0.8),), "R-P": (ProbabilityAnswer(0.2),)}


@pytest.mark.parametrize(
    ("error_val", "expected_substring"),
    [
        (f"invalid key {SECRET} rejected", REDACTED),
        ("x" * 190 + SECRET + "tail", REDACTED),
        ({"code": 500, "msg": "internal"}, "endpoint returned an error object"),
        (None, "endpoint returned an error object"),
    ],
)
def test_http_200_error_object_redacts_before_truncating(error_val, expected_substring):
    transport, _ = json_transport(lambda _req, _body: {"error": error_val})
    assessor = JevProbabilityAssessor(_local_endpoint(), api_key=SECRET, transport=transport)
    batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))

    ans = batch.answers["R-1"][0]
    assert isinstance(ans, NoAnswer)
    assert ans.reason == "error"
    assert SECRET not in ans.detail
    assert len(ans.detail) <= 200
    assert expected_substring in ans.detail
    assert SECRET not in json.dumps(batch.exchange)


def test_unmatched_id_and_response_redacted_even_if_env_deleted_mid_assess(monkeypatch):
    monkeypatch.setenv("TEST_JEV_KEY", SECRET)

    def handler(req: httpx.Request) -> httpx.Response:
        monkeypatch.delenv("TEST_JEV_KEY", raising=False)
        return httpx.Response(
            200,
            json={
                "answers": {
                    f"leak-{SECRET}": {"type": "noul", "noul": 0.5},
                    "R-1": {"type": "noul", "noul": 0.9},
                }
            },
        )

    assessor = JevProbabilityAssessor(_local_endpoint(), transport=httpx.MockTransport(handler))
    batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))
    assert batch.unmatched_ids == (f"leak-{REDACTED}",)
    assert SECRET not in json.dumps(batch.exchange)


def test_duplicate_risk_ids_split_across_requests_preserving_outcomes():
    transport, captured = scripted_transport(
        [
            httpx.Response(
                200, json={"answers": {"R-1": {"type": "noul", "noul": 0.9}, "R-2": {"type": "noul", "noul": 0.2}}}
            ),
            httpx.Response(200, json={"answers": {"R-1": {"type": "noul", "noul": 0.3}}}),
        ]
    )
    assessor = JevProbabilityAssessor(_local_endpoint(max_batch=10), api_key=SECRET, transport=transport)
    batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1", "R-2", "R-1"))
    assert len(captured) == 2
    assert batch.answers["R-1"] == (ProbabilityAnswer(0.9), ProbabilityAnswer(0.3))
    assert batch.answers["R-2"] == (ProbabilityAnswer(0.2),)


def test_jev_module_keeps_httpx_lazy():
    source = Path("src/asago_policy_mapper/assessors/jev.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "httpx" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "httpx"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, asago_policy_mapper.assessors.jev; assert 'httpx' not in sys.modules"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_jev_profile_config_and_end_to_end_pipeline(tmp_path, mock_config, monkeypatch):
    profile_path = tmp_path / "jev.yaml"
    profile_path.write_text(
        "provider: jev\nbase_url: http://127.0.0.1:9999\n"
        "model: jev-latest\napi_key_env: POLICY_MAPPER_JEV_API_KEY\nthreshold: 0.5\n",
        encoding="utf-8",
    )
    profile = load_prefilter_profile(profile_path)
    assert isinstance(profile, JevPrefilterProfile)
    assert profile.model == "jev-latest"

    transport, _ = json_transport(
        lambda _req, _body: {
            "answers": {"R-KEEP": {"type": "noul", "noul": 0.9}, "R-DROP": {"type": "noul", "noul": 0.1}}
        }
    )
    pf = build_prefilter(profile, env={"POLICY_MAPPER_JEV_API_KEY": SECRET}, transport=transport)
    assert isinstance(pf.assessor, JevProbabilityAssessor)

    doc = tmp_path / "policy.md"
    doc.write_text(
        "Organizations deploying automated decision systems must evaluate training data "
        "for bias, protect personal information, and maintain human oversight throughout."
    )
    cands = [
        ScoredCandidate(risk_id="R-KEEP", risk_name="Keep", risk_description="d", cross_encoder_score=0.9),
        ScoredCandidate(risk_id="R-DROP", risk_name="Drop", risk_description="d", cross_encoder_score=0.8),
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
    assert res.metadata["prefilter"]["assessor_id"] == "jev:jev-latest"
    assert res.metadata["prefilter"]["fields_sent"] == list(JevProbabilityAssessor.fields_sent)
    assert res.decision_calls is not None and len(res.decision_calls) == 1
    assert SECRET not in json.dumps(res.model_dump())
