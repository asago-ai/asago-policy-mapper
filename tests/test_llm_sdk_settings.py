"""Tests for the SDK retry and timeout settings on LLMConfig."""

from unittest.mock import patch

import httpx
import openai
import pytest
from fakes import completion_body, json_transport

from asago_policy_mapper.llm import LLMConfig, StructuredOutputMode, create_client


class _CapturedOpenAI:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = dict(kwargs)
        self._real = openai.OpenAI(**kwargs)
        self.chat = self._real.chat
        type(self).instances.append(self)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("POLICY_MAPPER_SDK_MAX_RETRIES", raising=False)
    monkeypatch.delenv("POLICY_MAPPER_SDK_TIMEOUT_S", raising=False)


@pytest.fixture
def captured():
    _CapturedOpenAI.instances = []
    with patch("asago_policy_mapper.llm.OpenAI", _CapturedOpenAI):
        yield _CapturedOpenAI


def _config(**kwargs) -> LLMConfig:
    return LLMConfig(base_url="http://localhost:8000/v1", model="test-model", **kwargs)


class TestCreateClientSdkSettings:
    def test_explicit_sdk_retries_and_timeout(self, captured):
        create_client(_config(sdk_max_retries=5, sdk_timeout_s=12.5))
        (instance,) = captured.instances
        assert instance.kwargs["max_retries"] == 5
        assert instance.kwargs["timeout"] == 12.5

    def test_sdk_settings_independent_of_validation_retries(self, captured):
        cfg = _config(max_retries=7, sdk_max_retries=1, sdk_timeout_s=30.0)
        create_client(cfg)
        (instance,) = captured.instances
        assert instance.kwargs["max_retries"] == 1
        assert instance.kwargs["timeout"] == 30.0
        assert cfg.max_retries == 7

    def test_unset_sdk_settings_pass_sdk_defaults(self, captured):
        create_client(_config())
        (instance,) = captured.instances
        assert instance.kwargs["max_retries"] == openai.DEFAULT_MAX_RETRIES
        assert instance.kwargs["timeout"] == openai.DEFAULT_TIMEOUT

    def test_sdk_settings_never_reach_completion_request(self):
        transport, bodies = json_transport(lambda _req, _body: completion_body("{}"))
        http_client = httpx.Client(transport=transport)
        with patch("asago_policy_mapper.llm.OpenAI", lambda **kw: openai.OpenAI(http_client=http_client, **kw)):
            client = create_client(_config(sdk_max_retries=9, sdk_timeout_s=99.0, max_context=0, max_tokens=64))
        client.complete(model="test-model", messages=[{"role": "user", "content": "hi"}])
        assert "max_retries" not in bodies[0]
        assert "timeout" not in bodies[0]


class TestSdkEnvDefaults:
    def test_env_defaults_and_constructor_override(self, captured, monkeypatch):
        monkeypatch.setenv("POLICY_MAPPER_SDK_MAX_RETRIES", "6")
        monkeypatch.setenv("POLICY_MAPPER_SDK_TIMEOUT_S", "42.5")

        create_client(_config())
        assert captured.instances[-1].kwargs["max_retries"] == 6
        assert captured.instances[-1].kwargs["timeout"] == 42.5

        create_client(_config(sdk_max_retries=2, sdk_timeout_s=8.0))
        assert captured.instances[-1].kwargs["max_retries"] == 2
        assert captured.instances[-1].kwargs["timeout"] == 8.0

    def test_config_never_reads_or_parses_env(self, monkeypatch):
        monkeypatch.setenv("POLICY_MAPPER_SDK_MAX_RETRIES", "not-a-number")
        monkeypatch.setenv("POLICY_MAPPER_SDK_TIMEOUT_S", "not-a-number")
        cfg = _config()
        assert cfg.sdk_max_retries is None
        assert cfg.sdk_timeout_s is None
        assert cfg.max_retries == 3

    @pytest.mark.parametrize(
        ("env_var", "raw", "pattern"),
        [
            ("POLICY_MAPPER_SDK_MAX_RETRIES", "xyz", r"POLICY_MAPPER_SDK_MAX_RETRIES.*xyz"),
            ("POLICY_MAPPER_SDK_MAX_RETRIES", "2.7", r"POLICY_MAPPER_SDK_MAX_RETRIES.*2\.7"),
            ("POLICY_MAPPER_SDK_TIMEOUT_S", "nope", r"POLICY_MAPPER_SDK_TIMEOUT_S.*nope"),
        ],
    )
    def test_invalid_env_names_variable_and_value(self, captured, monkeypatch, env_var, raw, pattern):
        monkeypatch.setenv(env_var, raw)
        with pytest.raises(ValueError, match=pattern):
            create_client(_config())
        assert captured.instances == []

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_env_behaves_like_unset(self, captured, monkeypatch, blank):
        monkeypatch.setenv("POLICY_MAPPER_SDK_MAX_RETRIES", blank)
        monkeypatch.setenv("POLICY_MAPPER_SDK_TIMEOUT_S", blank)
        create_client(_config())
        (instance,) = captured.instances
        assert instance.kwargs["max_retries"] == openai.DEFAULT_MAX_RETRIES
        assert instance.kwargs["timeout"] == openai.DEFAULT_TIMEOUT

    def test_injectable_env_mapping_overrides_os_environ(self, captured):
        create_client(
            _config(),
            env={"POLICY_MAPPER_SDK_MAX_RETRIES": "4", "POLICY_MAPPER_SDK_TIMEOUT_S": "15.0"},
        )
        (instance,) = captured.instances
        assert instance.kwargs["max_retries"] == 4
        assert instance.kwargs["timeout"] == 15.0


class TestCreateClientStructuredOutputModeEnv:
    @pytest.mark.parametrize(
        ("env_val", "expected"),
        [
            (None, StructuredOutputMode.JSON_SCHEMA),
            ("json", StructuredOutputMode.JSON),
            ("json_schema_with_prompt", StructuredOutputMode.JSON_SCHEMA_WITH_PROMPT),
        ],
    )
    def test_structured_output_mode_env(self, monkeypatch, env_val, expected):
        if env_val is None:
            monkeypatch.delenv("POLICY_MAPPER_STRUCTURED_OUTPUT_MODE", raising=False)
        else:
            monkeypatch.setenv("POLICY_MAPPER_STRUCTURED_OUTPUT_MODE", env_val)
        assert create_client(_config()).mode is expected

    def test_connection_settings_flow_from_config(self, captured):
        cfg = LLMConfig(base_url="http://elsewhere:9000/v1", model="test-model", api_key="secret", sdk_max_retries=0)
        create_client(cfg)
        (instance,) = captured.instances
        assert instance.kwargs["base_url"] == "http://elsewhere:9000/v1"
        assert instance.kwargs["api_key"] == "secret"


class TestInvalidSdkSettings:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"sdk_max_retries": -1}, "sdk_max_retries"),
            ({"sdk_max_retries": -2}, "sdk_max_retries"),
            ({"sdk_max_retries": 2.7}, "sdk_max_retries"),
            ({"sdk_max_retries": 2.0}, "sdk_max_retries"),
            ({"sdk_max_retries": True}, "sdk_max_retries"),
            ({"sdk_max_retries": False}, "sdk_max_retries"),
            ({"sdk_timeout_s": 0.0}, "sdk_timeout_s"),
            ({"sdk_timeout_s": -5.0}, "sdk_timeout_s"),
            ({"sdk_timeout_s": float("inf")}, "sdk_timeout_s"),
            ({"sdk_timeout_s": float("nan")}, "sdk_timeout_s"),
            ({"sdk_timeout_s": True}, "sdk_timeout_s"),
        ],
    )
    def test_rejects_invalid_sdk_values(self, captured, kwargs, match):
        with pytest.raises(ValueError, match=match):
            create_client(_config(**kwargs))
        assert captured.instances == []

    @pytest.mark.parametrize("timeout", [0.5, 1.0])
    def test_positive_timeouts_accepted(self, timeout):
        assert _config(sdk_timeout_s=timeout).sdk_timeout_s == timeout

    def test_zero_sdk_retries_is_valid(self, captured):
        create_client(_config(sdk_max_retries=0))
        assert captured.instances[0].kwargs["max_retries"] == 0
