"""Tests for HttpProbabilityAssessor, HttpCodec, run_batched_assessment, and credential redaction."""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fakes import FakeClock, json_transport, make_cases, p_value

from asago_policy_mapper.assessors._common import run_batched_assessment
from asago_policy_mapper.assessors._redact import (
    REDACTED,
    RedactedError,
    redact_exception,
    redact_payload,
    redact_text,
)
from asago_policy_mapper.assessors.http_probability import (
    GENERIC_HTTP_CODEC,
    HttpProbabilityAssessor,
    ProbabilityEndpoint,
)
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    AssessorMeta,
    NoAnswer,
)

SECRET = "sk-top-secret-token-999"


def _endpoint(**overrides) -> ProbabilityEndpoint:
    defaults = {
        "base_url": "http://localhost:8090",
        "model": "prob-v1",
        "api_key_env": "TEST_PROB_KEY",
        "timeout_s": 5.0,
        "max_batch": 32,
    }
    defaults.update(overrides)
    return ProbabilityEndpoint(**defaults)


def _assessor(responder, *, endpoint: ProbabilityEndpoint | None = None, api_key: str | None = None):
    transport, bodies = json_transport(responder)
    return HttpProbabilityAssessor(endpoint or _endpoint(), api_key=api_key, transport=transport), bodies


def _assess_one(responder, *, api_key: str | None = "", endpoint: ProbabilityEndpoint | None = None):
    assessor, _ = _assessor(responder, endpoint=endpoint, api_key=api_key)
    return assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))


class TestEndpointAndMetadata:
    def test_endpoint_never_stores_secret_and_repr_hides_api_key(self, monkeypatch):
        monkeypatch.setenv("TEST_PROB_KEY", SECRET)
        ep = _endpoint(base_url="https://api.example.invalid")
        assert SECRET not in repr(ep)
        assert ep.to_dict() == {
            "base_url": "https://api.example.invalid",
            "model": "prob-v1",
            "api_key_env": "TEST_PROB_KEY",
            "timeout_s": 5.0,
            "max_batch": 32,
        }
        assessor = HttpProbabilityAssessor(ep)
        assert SECRET not in repr(assessor)
        assert assessor.meta == AssessorMeta(
            assessor_id="http-probability:prob-v1",
            sends_offsite=True,
            in_process=False,
            endpoint_host="api.example.invalid",
            fields_sent=("chunk_context", "risk_name", "risk_description"),
            redacts_escaping_exceptions=True,
        )

    @pytest.mark.parametrize(
        ("url", "expected_offsite"),
        [
            ("http://localhost:8090", False),
            ("http://127.0.0.1:8090", False),
            ("http://[::1]:8090", False),
            ("https://remote.example.invalid", True),
        ],
    )
    def test_offsite_flag(self, url, expected_offsite):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assessor = HttpProbabilityAssessor(_endpoint(base_url=url), api_key="" if not expected_offsite else SECRET)
        assert assessor.sends_offsite is expected_offsite
        assert not caught

    def test_offsite_without_api_key_warns_once(self, monkeypatch):
        monkeypatch.delenv("TEST_PROB_KEY", raising=False)
        with pytest.warns(UserWarning, match="TEST_PROB_KEY is unset"):
            HttpProbabilityAssessor(_endpoint(base_url="https://remote.example.invalid"))

    def test_api_key_resolved_once_at_construction(self, monkeypatch):
        monkeypatch.setenv("TEST_PROB_KEY", SECRET)
        headers_seen: list[str | None] = []

        def responder(req: httpx.Request, _body: dict):
            headers_seen.append(req.headers.get("authorization"))
            return {"scores": [{"id": "R-1", "p": 0.5}], "echo": SECRET}

        assessor, _ = _assessor(responder)
        monkeypatch.setenv("TEST_PROB_KEY", "changed-after-init")
        batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))

        assert headers_seen == [f"Bearer {SECRET}"]
        assert SECRET not in str(batch.exchange)
        assert REDACTED in str(batch.exchange)

    def test_preview_request_matches_codec(self):
        assessor = HttpProbabilityAssessor(_endpoint(), api_key="")
        preview = assessor.preview_request(GROUNDING_LIKELIHOOD_QUESTION_V1, "policy", make_cases("R-1"))
        assert preview == {
            "context": "policy",
            "items": [{"id": "R-1", "text": "Risk R-1: Description for R-1."}],
        }
        assert GENERIC_HTTP_CODEC.path == "/assess"


class TestBatchingAndResponses:
    def test_empty_cases_returns_fresh_exchange_without_calling_network(self):
        called = False

        def responder(_req, _body):
            nonlocal called
            called = True
            return {"scores": []}

        assessor, _ = _assessor(responder)
        b1 = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", [])
        b2 = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", [])
        assert not called
        assert b1.answers == {}
        assert b1.latency_recorded is False
        assert b1.exchange == {"requests": [], "responses": []}
        assert b1.exchange is not b2.exchange

    def test_run_batched_assessment_empty_and_raw_error_escape(self):
        empty = run_batched_assessment([], [], lambda _b: ({}, {}, []))
        assert empty.answers == {}
        assert empty.exchange is None
        with pytest.raises(ValueError, match="raw"):
            run_batched_assessment(
                make_cases("R-1"), [make_cases("R-1")], lambda _b: (_ for _ in ()).throw(ValueError("raw"))
            )

    def test_batches_scores_timing_and_unmatched(self):
        assessor, bodies = _assessor(
            lambda _req, body: {
                "scores": [{"id": item["id"], "p": 0.25} for item in body["items"]] + [{"id": "EXTRA", "p": 0.9}]
            },
            endpoint=_endpoint(max_batch=2),
            api_key="",
        )
        clock = FakeClock(start=10.0, step=0.025)
        with patch("asago_policy_mapper.assessors._common.time") as mock_time:
            mock_time.perf_counter.side_effect = clock
            batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1", "R-2", "R-3"))

        assert [len(b["items"]) for b in bodies] == [2, 1]
        assert batch.answers == {"R-1": (p_value(0.25),), "R-2": (p_value(0.25),), "R-3": (p_value(0.25),)}
        assert batch.unmatched_ids == ("EXTRA", "EXTRA")
        assert batch.latency_recorded is True
        assert batch.latency_ms == pytest.approx(50.0)
        assert batch.exchange is not None
        assert len(batch.exchange["requests"]) == 2
        assert len(batch.exchange["responses"]) == 2

    def test_identical_duplicate_scores_collapse_conflicting_becomes_invalid(self):
        assessor, _ = _assessor(
            lambda _req, _body: {
                "scores": [
                    {"id": "R-1", "p": 0.4},
                    {"id": "R-1", "p": 0.4},
                    {"id": "R-2", "p": 0.4},
                    {"id": "R-2", "p": 0.6},
                    {"id": "R-2", "p": 0.4},
                ]
            },
            api_key="",
        )
        batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1", "R-2", "R-3"))
        assert batch.answers["R-1"] == (p_value(0.4),)
        assert batch.answers["R-2"] == (NoAnswer("invalid"),)
        assert batch.answers["R-3"] == (NoAnswer("missing"),)

    @pytest.mark.parametrize("bad_p", [-0.01, 1.01, True, False, "0.5", None, [], {}, 10**400])
    def test_invalid_score_values_become_no_answer_invalid(self, bad_p):
        batch = _assess_one(lambda _req, _body: {"scores": [{"id": "R-1", "p": bad_p}]})
        assert batch.answers["R-1"] == (NoAnswer("invalid"),)

    @pytest.mark.parametrize(
        ("payload", "expected_reason"),
        [
            (["not", "a", "dict"], "error"),
            ({}, "missing"),
            ({"scores": None}, "missing"),
            ({"scores": "bad"}, "invalid"),
            ({"scores": ["not-a-dict", {"id": 123, "p": 0.5}]}, "missing"),
        ],
    )
    def test_malformed_payload_shapes(self, payload, expected_reason):
        assert _assess_one(lambda _req, _body: payload).answers["R-1"] == (NoAnswer(expected_reason),)

    @pytest.mark.parametrize(
        ("responder", "api_key", "expected_reason", "detail_contains", "expected_record"),
        [
            pytest.param(
                lambda _r, _b: httpx.Response(503, text="down"),
                "",
                "error",
                "HTTP 503",
                {"error": "error", "status": 503},
                id="http-503",
            ),
            pytest.param(
                lambda _r, _b: httpx.Response(200, content=b"not-json"),
                "",
                "error",
                "JSON:",
                {"error": "error", "status": 200},
                id="bad-json",
            ),
            pytest.param(
                lambda _r, _b: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")),
                "",
                "timeout",
                "",
                {"error": "timeout", "status": None},
                id="timeout",
            ),
            pytest.param(
                lambda _r, _b: (_ for _ in ()).throw(httpx.ConnectError(f"failed with {SECRET}")),
                SECRET,
                "error",
                REDACTED,
                {"error": "error", "status": None},
                id="connect-error-redacted",
            ),
        ],
    )
    def test_http_and_transport_failures(self, responder, api_key, expected_reason, detail_contains, expected_record):
        batch = _assess_one(responder, api_key=api_key)
        (ans,) = batch.answers["R-1"]
        assert isinstance(ans, NoAnswer)
        assert ans.reason == expected_reason
        if detail_contains:
            assert detail_contains in ans.detail
        assert SECRET not in ans.detail
        assert batch.exchange["responses"] == [expected_record]

    def test_client_lifecycle_closes_owned_client_not_injected_transport(self):
        injected = MagicMock(spec=httpx.BaseTransport)
        injected.handle_request.return_value = httpx.Response(200, json={"scores": [{"id": "R-1", "p": 0.5}]})
        HttpProbabilityAssessor(_endpoint(), api_key="", transport=injected).assess(
            GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1")
        )
        injected.close.assert_not_called()

        owned = MagicMock()
        owned.post.return_value = httpx.Response(
            200, json={"scores": [{"id": "R-1", "p": 0.5}]}, request=httpx.Request("POST", "http://localhost/assess")
        )
        assessor_owned = HttpProbabilityAssessor(_endpoint(), api_key="")
        with patch.object(assessor_owned, "_open_client", return_value=owned):
            assessor_owned.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", make_cases("R-1"))
        owned.close.assert_called_once()


class TestRedactionSecurityInvariants:
    """Pins all 5 security redaction invariants on responses and escaping exceptions."""

    def test_response_values_keys_collisions_and_unmatched_ids_are_redacted(self):
        payload = {
            "scores": [{"id": f"bad-{SECRET}", "p": 0.2}, {"id": "R-1", "p": 0.5}],
            SECRET: "val1",
            REDACTED: "val2",
            "nested": [f"echo {SECRET}"],
        }
        batch = _assess_one(lambda _req, _body: payload, api_key=SECRET)

        assert batch.unmatched_ids == (f"bad-{REDACTED}",)
        assert SECRET not in str(batch.exchange)
        recorded = batch.exchange["responses"][0]
        assert recorded[REDACTED] == "val1"
        assert recorded[f"{REDACTED}(2)"] == "val2"
        assert recorded["nested"] == [f"echo {REDACTED}"]

    def test_redact_helpers_edge_cases(self):
        assert redact_text("hello", "") == "hello"
        assert redact_payload({"a": "b"}, "") == {"a": "b"}
        res = redact_payload({SECRET: 1, REDACTED: 2, f"{REDACTED}(2)": 3}, SECRET)
        assert res == {REDACTED: 1, f"{REDACTED}(2)": 2, f"{REDACTED}(2)(2)": 3}

    def test_invariant_1_rebuildable_escaping_exception_preserves_type_and_clears_context(self):
        def boom(_req, _body):
            raise RuntimeError(f"upstream echoed {SECRET}")

        with pytest.raises(RuntimeError) as excinfo:
            _assess_one(boom, api_key=SECRET)
        assert type(excinfo.value) is RuntimeError
        assert SECRET not in str(excinfo.value)
        assert REDACTED in str(excinfo.value)
        assert excinfo.value.__context__ is None
        assert excinfo.value.__cause__ is None

    def test_invariant_2_clean_exception_preserves_identity_and_suppresses_secret_ancestor(self):
        clean = ValueError("clean failure")

        def boom(_req, _body):
            try:
                raise RuntimeError(f"ancestor {SECRET}")
            except RuntimeError:
                raise clean

        with pytest.raises(ValueError) as excinfo:
            _assess_one(boom, api_key=SECRET)
        assert excinfo.value is clean
        assert excinfo.value.__suppress_context__ is True

    def test_invariant_3_unrebuildable_and_reinjecting_constructors_wrap_in_redacted_error(self):
        class _TwoArgError(Exception):
            def __init__(self, msg: str, code: int):
                super().__init__(msg)
                self.code = code

        class _ReinjectingError(Exception):
            def __str__(self) -> str:
                return f"reinjected {SECRET}"

        class _BrokenStrError(Exception):
            def __init__(self, msg: str, fail_str: bool = True):
                super().__init__(msg)
                self._fail = fail_str

            def __str__(self) -> str:
                if self._fail:
                    raise RuntimeError("boom in str")
                return f"contains {SECRET}"

        for orig, expected_name in (
            (_TwoArgError(f"bad {SECRET}", 42), "_TwoArgError"),
            (_ReinjectingError(f"bad {SECRET}"), "_ReinjectingError"),
            (_BrokenStrError("ignored", fail_str=False), "_BrokenStrError"),
        ):
            wrapped = redact_exception(orig, SECRET)
            assert isinstance(wrapped, RedactedError)
            assert wrapped.original_type == expected_name
            assert SECRET not in str(wrapped)

    @pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, SystemExit])
    def test_keyboard_interrupt_and_system_exit_propagate_untouched(self, exc_cls):
        with pytest.raises(exc_cls):
            _assess_one(lambda _r, _b: (_ for _ in ()).throw(exc_cls()), api_key=SECRET)
