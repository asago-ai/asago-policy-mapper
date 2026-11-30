"""Tests pinning completion defaults, incident message snapshots, and LLMConfig contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fakes import completion_body, length_truncated_body, overflow_error_body, stubbed_llm_client

from asago_policy_mapper.llm import (
    _SAFETY_MARGIN,
    _SCHEMA_OVERHEAD_TOKENS,
    LLMConfig,
    SlimModel,
    StructuredOutputMode,
    TokenTracker,
    ValidationRetryExhausted,
    _StructuredClient,
)


class _Answer(SlimModel):
    answer: str


def _config(**kwargs) -> LLMConfig:
    return LLMConfig(base_url="http://localhost:8000/v1", model="test-model", **kwargs)


def _mock_structured_client(config: LLMConfig) -> tuple[_StructuredClient, MagicMock]:
    raw = MagicMock()
    raw.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    )
    client = _StructuredClient(raw, mode=StructuredOutputMode.JSON_SCHEMA, tracker=TokenTracker(), config=config)
    return client, raw


class TestTrackedCreateSamplingDefaults:
    """Sampling defaults flow from LLMConfig; caller kwargs override them."""

    @pytest.mark.parametrize(
        ("cfg_kwargs", "call_kwargs", "key", "expected"),
        [
            ({"temperature": 0.7}, {}, "temperature", 0.7),
            ({"temperature": 0.7}, {"temperature": 0.3}, "temperature", 0.3),
            ({"top_p": 0.9}, {}, "top_p", 0.9),
            ({"top_p": 0.9}, {"top_p": 0.5}, "top_p", 0.5),
            ({"top_k": 64}, {}, "extra_body", {"top_k": 64}),
            ({"top_k": 64}, {"extra_body": {"top_k": 8}}, "extra_body", {"top_k": 8}),
        ],
    )
    def test_sampling_default_and_override(self, cfg_kwargs, call_kwargs, key, expected):
        client, raw = _mock_structured_client(_config(**cfg_kwargs))
        client.complete(model="m", messages=[{"role": "user", "content": "hi"}], **call_kwargs)
        assert raw.chat.completions.create.call_args.kwargs[key] == expected

    def test_unset_sampling_parameters_are_not_sent(self):
        client, raw = _mock_structured_client(_config())
        client.complete(model="m", messages=[{"role": "user", "content": "hi"}])
        forwarded = raw.chat.completions.create.call_args.kwargs
        assert "top_p" not in forwarded
        assert "extra_body" not in forwarded


class TestIncidentMessagesSnapshot:
    def test_record_incident_deep_copies_messages_and_omits_when_none(self):
        tracker = TokenTracker()
        msgs = [{"role": "user", "content": "original"}]
        tracker.record_incident("err", "failed", messages=msgs)
        msgs[0]["content"] = "mutated"
        assert tracker.incidents[0]["messages"] == [{"role": "user", "content": "original"}]

        tracker.record_incident("later", "without messages")
        assert "messages" not in tracker.incidents[1]

    def test_incident_carries_deep_copied_in_flight_messages(self):
        tracker = TokenTracker()
        messages = [{"role": "user", "content": "A" * 2000}]
        client, requests = stubbed_llm_client(
            [(400, overflow_error_body()), completion_body("{}")],
            tracker=tracker,
        )
        client.complete(model="test-model", messages=messages, max_tokens=4096)
        assert len(requests) == 2

        messages[0]["content"] = "rewritten after the call"
        (incident,) = [i for i in tracker.incidents if i["kind"] == "context_overflow"]
        assert incident["messages"] == [{"role": "user", "content": "A" * 2000}]

    def test_overflow_after_shortening_carries_the_shortened_messages(self):
        tracker = TokenTracker()
        client, requests = stubbed_llm_client(
            [length_truncated_body(), (400, overflow_error_body()), completion_body('{"answer": "ok"}')],
            tracker=tracker,
        )
        client.complete(
            model="test-model",
            response_model=_Answer,
            messages=[{"role": "user", "content": "A" * 2000}],
            max_tokens=4096,
        )

        assert len(requests) == 3
        assert len(requests[1]["messages"][0]["content"]) == 1200
        (incident,) = [i for i in tracker.incidents if i["kind"] == "context_overflow"]
        assert incident["messages"] == [{"role": "user", "content": "A" * 1200}]

    @pytest.mark.parametrize(("max_retries", "expected_calls", "expect_hint"), [(1, 2, True), (0, 1, False)])
    def test_validation_exhausted_snapshots_last_sent_messages(self, max_retries, expected_calls, expect_hint):
        tracker = TokenTracker()
        client, requests = stubbed_llm_client(
            [completion_body("not json")],
            config=_config(max_retries=max_retries, sdk_max_retries=0),
            tracker=tracker,
        )
        with pytest.raises(ValidationRetryExhausted):
            client.complete(
                model="test-model",
                response_model=_Answer,
                messages=[{"role": "user", "content": "base prompt"}],
                max_tokens=64,
            )

        assert len(requests) == expected_calls
        (incident,) = [i for i in tracker.incidents if i["kind"] == "validation_exhausted"]
        assert incident["messages"] == requests[-1]["messages"]
        assert any("Validation error" in m["content"] for m in incident["messages"]) is expect_hint


class TestLLMConfigClamp:
    @pytest.mark.parametrize(
        ("max_tokens", "max_context", "expected"),
        [
            (8192, 1, 1 - _SAFETY_MARGIN - _SCHEMA_OVERHEAD_TOKENS),
            (1000, 1000, 1000 - _SAFETY_MARGIN - _SCHEMA_OVERHEAD_TOKENS),
            (8192, 2000, 2000 - _SAFETY_MARGIN - _SCHEMA_OVERHEAD_TOKENS),
            (512, 2000, 512),
        ],
    )
    def test_max_context_clamp(self, max_tokens, max_context, expected):
        assert _config(max_tokens=max_tokens, max_context=max_context).max_tokens == expected

    def test_output_token_parameter_error_lists_allowed_values(self):
        with pytest.raises(ValueError, match="max_tokens, max_completion_tokens"):
            _config(output_token_parameter="tokens")
