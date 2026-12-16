"""Tests for OpenAIDecisionsAssessor, and OpenAIPrefilterProfile wiring."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import httpx
import pytest

from asago_policy_mapper.assessors._redact import REDACTED
from asago_policy_mapper.assessors.http_probability import HttpProbabilityAssessor, ProbabilityEndpoint
from asago_policy_mapper.assessors.openai_decisions import OpenAIDecisionsAssessor
from asago_policy_mapper.extract.prefilter_config import OpenAIPrefilterProfile, build_prefilter, load_prefilter_profile
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    DecisionCase,
    NoAnswer,
    ProbabilityAnswer,
    Question,
)
from tests.fakes import json_transport, make_cases, scripted_transport

FAKE_KEY = "openai_decisions-secret-token-98765"


def _endpoint(**overrides) -> ProbabilityEndpoint:
    defaults = {"base_url": "http://127.0.0.1:9999", "model": "test-model", "api_key_env": "TEST_KEY"}
    defaults.update(overrides)
    return ProbabilityEndpoint(**defaults)


def instr(c: DecisionCase) -> str:
    return f"Does the passage regulate this risk?\n\nRisk: {c.name}\nDescription: {c.description}"


def _ok(*ids_p: tuple[str, float]) -> dict:
    return {
        "model": "test-model",
        "answers": [{"type": "predicate", "name": rid, "probability": p} for rid, p in ids_p],
    }


def _assess(handler_or_transport, cases=None, **ep):
    transport = handler_or_transport if isinstance(handler_or_transport, httpx.MockTransport) else None
    assessor = OpenAIDecisionsAssessor(
        _endpoint(**ep), api_key=FAKE_KEY, transport=transport or httpx.MockTransport(handler_or_transport)
    )
    return assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", cases or make_cases("R-1"))


def test_profile_requires_explicit_fields_and_endpoint_repr_is_credential_free(monkeypatch):
    monkeypatch.setenv("POLICY_MAPPER_OPENAI_API_KEY", FAKE_KEY)
    ep = ProbabilityEndpoint(
        base_url="https://openai.example.test",
        model="gpt-6-luna",
        api_key_env="POLICY_MAPPER_OPENAI_API_KEY",
    )
    assert FAKE_KEY not in repr(ep) + json.dumps(ep.to_dict())
    with pytest.raises(Exception):
        OpenAIPrefilterProfile()


def test_assessor_identity_and_meta():
    ep = ProbabilityEndpoint(
        base_url="https://openai.example.test", model="gpt-6-luna", api_key_env="POLICY_MAPPER_OPENAI_API_KEY"
    )
    assessor = OpenAIDecisionsAssessor(ep, api_key=FAKE_KEY)
    assert isinstance(assessor, HttpProbabilityAssessor)
    assert assessor.assessor_id == "openai-decisions:gpt-6-luna"
    assert assessor.sends_offsite is True
    assert assessor.meta.endpoint_host == "openai.example.test"
    assert assessor.meta.fields_sent == ("chunk_context", "question", "criterion", "risk_name", "risk_description")
    assert FAKE_KEY not in repr(assessor)


def test_request_wire_shape_and_auth_header():
    seen: list[httpx.Request] = []

    def responder(req: httpx.Request, body: dict):
        seen.append(req)
        return _ok(("q0", 0.8), ("q1", 0.2))

    transport, bodies = json_transport(responder)
    assessor = OpenAIDecisionsAssessor(_endpoint(), api_key=FAKE_KEY, transport=transport)
    question = Question(question_id="custom", version="v1", criterion="Does the passage regulate this risk?")
    cases = [
        DecisionCase(risk_id="R-1", name="Risk One", description="Desc 1"),
        DecisionCase(risk_id="R-P", name="Parent", description="Parent desc", is_variant_parent=True),
    ]
    batch = assessor.assess(question, "Policy passage text.", cases)

    req = seen[0]
    assert req.method == "POST"
    assert req.url.path == "/v1/decisions"
    assert req.url.query == b""
    assert FAKE_KEY not in str(req.url)
    assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
    body = bodies[0]
    assert body == {
        "model": "test-model",
        "input": "Policy passage text.",
        "questions": [
            {"type": "predicate", "name": "q0", "instructions": instr(cases[0])},
            {"type": "predicate", "name": "q1", "instructions": instr(cases[1])},
        ],
    }
    assert FAKE_KEY not in json.dumps(body)
    assert batch.answers == {"R-1": (ProbabilityAnswer(0.8),), "R-P": (ProbabilityAnswer(0.2),)}


@pytest.mark.parametrize(("status", "detail"), [(429, "HTTP 429"), (500, "HTTP 500"), (503, "HTTP 503")])
def test_http_status_errors_map_to_error_no_answers(status, detail):
    batch = _assess(lambda _req: httpx.Response(status, json={"error": "nope"}))
    assert batch.answers["R-1"] == (NoAnswer("error", detail),)
    assert batch.exchange["responses"] == [{"error": "error", "status": status}]


def test_timeout_maps_to_timeout_no_answer():
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    assert _assess(handler).answers["R-1"] == (NoAnswer("timeout"),)


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({}, "missing"),
        ({"answers": "x"}, "invalid"),
        ({"answers": [{"type": "predicate", "name": "q0", "probability": 1.5}]}, "invalid"),
        ({"answers": [{"type": "predicate", "name": "q0", "probability": "high"}]}, "invalid"),
        ({"answers": []}, "missing"),
        ([1, 2], "error"),
    ],
)
def test_malformed_payloads_map_to_no_answers(payload, reason):
    batch = _assess(lambda _req: httpx.Response(200, json=payload))
    assert batch.answers["R-1"] == (NoAnswer(reason),)


def test_unmatched_ids_and_partial_answers():
    batch = _assess(lambda _req: httpx.Response(200, json=_ok(("q0", 0.9), ("ghost", 0.5))), make_cases("R-1", "R-2"))
    assert batch.answers["R-1"] == (ProbabilityAnswer(0.9),)
    assert batch.answers["R-2"] == (NoAnswer("missing"),)
    assert batch.unmatched_ids == ("ghost",)


def test_duplicate_risk_ids_split_across_requests():
    transport, captured = scripted_transport(
        [httpx.Response(200, json=_ok(("q0", 0.9), ("q1", 0.2))), httpx.Response(200, json=_ok(("q0", 0.3)))]
    )
    batch = _assess(transport, make_cases("R-1", "R-2", "R-1"), max_batch=10)
    assert len(captured) == 2
    assert batch.answers["R-1"] == (ProbabilityAnswer(0.9), ProbabilityAnswer(0.3))
    assert batch.answers["R-2"] == (ProbabilityAnswer(0.2),)


def test_max_batch_splits_requests():
    transport, captured = scripted_transport(
        [httpx.Response(200, json=_ok(("q0", 0.9), ("q1", 0.2))), httpx.Response(200, json=_ok(("q0", 0.4)))]
    )
    batch = _assess(transport, make_cases("R-1", "R-2", "R-3"), max_batch=2)
    assert len(captured) == 2
    assert batch.answers["R-3"] == (ProbabilityAnswer(0.4),)


def test_echoed_key_is_redacted_from_exchange_and_unmatched():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok(("q0", 0.9), (f"leak-{FAKE_KEY}", 0.5)))

    batch = _assess(handler)
    assert batch.unmatched_ids == (f"leak-{REDACTED}",)
    assert FAKE_KEY not in json.dumps(batch.exchange)


def test_key_from_env_is_captured_at_construction(monkeypatch):
    monkeypatch.setenv("TEST_KEY", FAKE_KEY)
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        monkeypatch.delenv("TEST_KEY", raising=False)
        seen.append(req)
        return httpx.Response(200, json=_ok(("q0", 0.9)))

    assessor = OpenAIDecisionsAssessor(_endpoint(), transport=httpx.MockTransport(handler))
    batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))
    assert seen[0].headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert batch.answers["R-1"] == (ProbabilityAnswer(0.9),)


def test_offsite_without_key_warns_and_sends_no_auth_header():
    with pytest.warns(UserWarning, match="unauthenticated"):
        assessor = OpenAIDecisionsAssessor(
            ProbabilityEndpoint(
                base_url="https://openai.example.test", model="gpt-6-luna", api_key_env="UNSET_KEY_FOR_TEST"
            ),
            api_key="",
        )
    assert assessor.sends_offsite is True
    local = OpenAIDecisionsAssessor(_endpoint(), api_key="")
    assert local.sends_offsite is False


def test_module_keeps_httpx_lazy():
    code = "import sys, asago_policy_mapper.assessors.openai_decisions; assert 'httpx' not in sys.modules"
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_profile_defaults_and_build(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(
        (
            "provider: openai\n"
            "base_url: http://127.0.0.1:9999\n"
            "model: gpt-6-luna\n"
            "api_key_env: POLICY_MAPPER_OPENAI_API_KEY\n"
            "threshold: 0.5\n"
        ),
        encoding="utf-8",
    )
    profile = load_prefilter_profile(path)
    assert isinstance(profile, OpenAIPrefilterProfile)
    assert (profile.model, profile.api_key_env) == ("gpt-6-luna", "POLICY_MAPPER_OPENAI_API_KEY")
    transport, _ = json_transport(lambda _req, _body: _ok(("q0", 0.9)))
    pf = build_prefilter(profile, env={}, transport=transport)
    assert isinstance(pf.assessor, OpenAIDecisionsAssessor)
    assert pf.assessor.assessor_id == "openai-decisions:gpt-6-luna"


def test_offsite_profile_requires_key_at_build():
    profile = OpenAIPrefilterProfile(
        base_url="https://openai.example.test", model="gpt-6-luna", api_key_env="POLICY_MAPPER_OPENAI_API_KEY"
    )
    with pytest.raises(ValueError, match="POLICY_MAPPER_OPENAI_API_KEY is unset"):
        build_prefilter(profile, env={})
    assert isinstance(
        build_prefilter(profile, env={"POLICY_MAPPER_OPENAI_API_KEY": FAKE_KEY}).assessor, OpenAIDecisionsAssessor
    )


def test_profile_rejects_unknown_fields():
    with pytest.raises(ValueError):
        OpenAIPrefilterProfile(
            base_url="https://openai.example.test",
            model="gpt-6-luna",
            api_key_env="POLICY_MAPPER_OPENAI_API_KEY",
            api_key="inline-secret",
        )


def test_refusal_and_duplicate_names_map_to_no_answers():
    payload = {
        "answers": [
            {"type": "refusal", "name": "q0"},
            {"type": "predicate", "name": "q1", "probability": 0.1},
            {"type": "predicate", "name": "q1", "probability": 0.9},
            {"type": "predicate", "name": None, "probability": 0.5},
        ]
    }
    batch = _assess(lambda _req: httpx.Response(200, json=payload), make_cases("R-1", "R-2"))
    assert batch.answers["R-1"] == (NoAnswer("error", "refusal"),)
    assert batch.answers["R-2"] == (NoAnswer("invalid", "duplicate answer name"),)
    assert batch.unmatched_ids == ()


def test_non_alphanumeric_nexus_risk_ids_use_safe_wire_keys():
    tricky = [
        DecisionCase(
            risk_id="ai-risk-taxonomy-control-override-(safety/privacy-filters)",
            name="Control override",
            description="Slashes and parentheses.",
        ),
        DecisionCase(
            risk_id="ai-risk-taxonomy-glorifying-violence,-abuse,-or-the-suffering-of-others",
            name="Violence",
            description="Commas and length over 64.",
        ),
    ]
    transport, bodies = json_transport(lambda _req, _body: _ok(("q0", 0.7), ("q1", 0.1)))
    batch = _assess(transport, tricky)
    names = [q["name"] for q in bodies[0]["questions"]]
    assert names == ["q0", "q1"]
    assert all(re.match(r"^[a-zA-Z0-9_.-]{1,128}$", n) for n in names)
    assert batch.answers[tricky[0].risk_id] == (ProbabilityAnswer(0.7),)
    assert batch.answers[tricky[1].risk_id] == (ProbabilityAnswer(0.1),)
