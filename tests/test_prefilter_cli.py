"""Tests for prefilter profile validation (prefilter_config.py) and CLI wiring."""

from __future__ import annotations

import re

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

import asago_policy_mapper.cli as cli
from asago_policy_mapper.assessors.http_probability import HttpProbabilityAssessor
from asago_policy_mapper.cli import app
from asago_policy_mapper.extract.prefilter import GroundingPrefilter
from asago_policy_mapper.extract.prefilter_config import (
    HttpPrefilterProfile,
    build_prefilter,
    load_prefilter_profile,
)
from asago_policy_mapper.screening import DEFAULT_THRESHOLD, DropThreshold

runner = CliRunner()


def _write_profile(tmp_path, data, name="profile.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _valid_profile(**overrides) -> dict:
    base = {
        "base_url": "http://localhost:8090",
        "model": "prob-v1",
        "api_key_env": "TEST_PROB_KEY",
    }
    base.update(overrides)
    return base


class TestLoadPrefilterProfile:
    def test_valid_minimal_profile_defaults(self, tmp_path):
        path = _write_profile(tmp_path, _valid_profile())
        profile = load_prefilter_profile(path)
        assert isinstance(profile, HttpPrefilterProfile)
        assert profile.provider == "http"
        assert profile.timeout_s == 30.0
        assert profile.max_batch == 32
        assert profile.threshold == DEFAULT_THRESHOLD

    @pytest.mark.parametrize("provider_value", [None, "http"])
    def test_null_or_explicit_http_provider_normalizes(self, tmp_path, provider_value):
        path = _write_profile(tmp_path, _valid_profile(provider=provider_value))
        assert load_prefilter_profile(path).provider == "http"

    def test_null_threshold_maps_to_default_threshold(self, tmp_path):
        path = _write_profile(tmp_path, _valid_profile(threshold=None))
        assert load_prefilter_profile(path).threshold == DEFAULT_THRESHOLD

    @pytest.mark.parametrize(
        ("overrides", "expected_timeout", "expected_threshold"),
        [
            ({"timeout_s": 10, "max_batch": 16, "threshold": 0}, 10.0, 0.0),
            ({"timeout_s": 12.5, "max_batch": 1, "threshold": 1}, 12.5, 1.0),
            ({"base_url": "https://api.example.invalid/v1", "threshold": 0.25}, 30.0, 0.25),
        ],
    )
    def test_accepts_strict_valid_numeric_and_url_shapes(
        self, tmp_path, overrides, expected_timeout, expected_threshold
    ):
        path = _write_profile(tmp_path, _valid_profile(**overrides))
        profile = load_prefilter_profile(path)
        assert profile.timeout_s == expected_timeout
        assert profile.threshold == expected_threshold
        if "base_url" in overrides:
            # Must not append trailing slash like AnyHttpUrl does.
            assert profile.base_url == overrides["base_url"]

    @pytest.mark.parametrize(
        "bad_fields",
        [
            {"base_url": ""},
            {"base_url": "   "},
            {"base_url": 123},
            {"base_url": "ftp://localhost:8090"},
            {"base_url": "localhost:8090"},
            {"base_url": "http:///only-path"},
            {"model": ""},
            {"model": 42},
            {"api_key_env": ""},
            {"api_key_env": None},
            {"max_batch": None},
            {"max_batch": 0},
            {"max_batch": -1},
            {"max_batch": True},
            {"max_batch": 16.0},
            {"max_batch": "16"},
            {"timeout_s": None},
            {"timeout_s": 0},
            {"timeout_s": -1.5},
            {"timeout_s": True},
            {"timeout_s": "10"},
            {"timeout_s": float("inf")},
            {"timeout_s": float("nan")},
            {"threshold": -0.01},
            {"threshold": 1.01},
            {"threshold": True},
            {"threshold": "0.1"},
            {"threshold": float("nan")},
            {"provider": "unknown-provider"},
            {"extra_unknown_key": "nope"},
        ],
    )
    def test_rejects_invalid_profile_values(self, tmp_path, bad_fields):
        path = _write_profile(tmp_path, _valid_profile(**bad_fields))
        with pytest.raises(ValidationError):
            load_prefilter_profile(path)

    def test_missing_or_non_mapping_or_invalid_yaml_files(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_prefilter_profile(tmp_path / "missing.yaml")

        list_file = tmp_path / "list.yaml"
        list_file.write_text("- a\n- b\n")
        with pytest.raises(ValueError, match="mapping"):
            load_prefilter_profile(list_file)

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("a: [unclosed\n")
        with pytest.raises(ValueError, match="YAML"):
            load_prefilter_profile(bad_yaml)


class TestBuildPrefilter:
    def test_builds_local_prefilter_without_api_key(self, tmp_path):
        profile = load_prefilter_profile(_write_profile(tmp_path, _valid_profile(threshold=0.15)))
        pf = build_prefilter(profile, env={})
        assert isinstance(pf, GroundingPrefilter)
        assert isinstance(pf.assessor, HttpProbabilityAssessor)
        assert isinstance(pf.rule, DropThreshold)
        assert pf.rule.threshold == 0.15
        assert pf.assessor.sends_offsite is False

    def test_offsite_requires_api_key_in_env_and_injects_it(self, tmp_path):
        profile = load_prefilter_profile(
            _write_profile(tmp_path, _valid_profile(base_url="https://remote.example.invalid"))
        )
        with pytest.raises(ValueError, match="TEST_PROB_KEY is unset"):
            build_prefilter(profile, env={})

        pf = build_prefilter(profile, env={"TEST_PROB_KEY": "sk-secret"})
        assert pf.assessor.sends_offsite is True
        assert "sk-secret" not in repr(pf.assessor)


class TestCliPrefilterWiring:
    @staticmethod
    def _invoke_extract(tmp_path, *flags: str):
        policy = tmp_path / "policy.md"
        policy.write_text("Policy text.")
        out_dir = tmp_path / "out"
        res = runner.invoke(app, ["extract", str(policy), "-o", str(out_dir), *flags])
        return res, out_dir

    @pytest.mark.parametrize(
        ("profile_overrides", "extra_flags", "expected_msg"),
        [
            pytest.param(
                {},
                ("--no-grounding", "--no-judge", "--no-query-gen", "--no-expand-siblings"),
                "requires grounding",
                id="prefilter-with-no-grounding",
            ),
            pytest.param(
                {"max_batch": True},
                ("--base-url", "http://localhost:8000/v1", "--model", "m"),
                "--prefilter-profile",
                id="bad-profile-before-mkdir",
            ),
        ],
    )
    def test_cli_fails_before_creating_output_dir(self, tmp_path, profile_overrides, extra_flags, expected_msg):
        profile = _write_profile(tmp_path, _valid_profile(**profile_overrides))
        res, out_dir = self._invoke_extract(tmp_path, *extra_flags, "--prefilter-profile", str(profile))
        assert res.exit_code == 1
        assert expected_msg in res.output
        assert not out_dir.exists()

    def test_no_prefilter_overrides_env_profile(self, tmp_path, monkeypatch):
        class _StopAfterPrefilter(Exception):
            pass

        built: list[object] = []
        monkeypatch.setattr(cli, "_build_prefilter", lambda p: built.append(p) or None)
        monkeypatch.setattr(cli, "_load_risk_catalog", lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterPrefilter()))
        monkeypatch.setenv("POLICY_MAPPER_PREFILTER_PROFILE", str(tmp_path / "does-not-exist.yaml"))
        res, _ = self._invoke_extract(
            tmp_path, "--no-grounding", "--no-judge", "--no-query-gen", "--no-expand-siblings", "--no-prefilter"
        )
        assert isinstance(res.exception, _StopAfterPrefilter)
        assert built == [None]

    def test_extract_help_exposes_prefilter_options(self):
        # Pin TERM + COLUMNS and strip ANSI escapes: on GitHub Actions rich forces
        # color codes into option names and falls back to 80 cols under a dumb TERM.
        res = runner.invoke(app, ["extract", "--help"], env={"TERM": "xterm", "COLUMNS": "200"})
        assert res.exit_code == 0
        plain = re.sub(r"\s+", " ", re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.output))
        assert "--prefilter-profile" in plain
        assert "--no-prefilter" in plain
