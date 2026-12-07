"""Pydantic v2 prefilter profile validation and assessor/prefilter factory."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, Strict, TypeAdapter, field_validator

from asago_policy_mapper.extract.prefilter import GroundingPrefilter
from asago_policy_mapper.screening import DEFAULT_THRESHOLD, Assessor, DropThreshold


def _non_empty_str(value: str) -> str:
    if not value.strip():
        raise ValueError("must be a nonempty string")
    return value


def _validate_http_url(value: str) -> str:
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise ValueError(f"base_url is not a valid URL: {value!r}") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"base_url must be an http(s) URL with a host, got {value!r}")
    return value


NonEmptyStrictStr = Annotated[str, Strict(), AfterValidator(_non_empty_str)]
PositiveStrictFloat = Annotated[float, Strict(), Field(gt=0.0, allow_inf_nan=False)]
ThresholdFloat = Annotated[float, Strict(), Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class _ProfileBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    threshold: ThresholdFloat = DEFAULT_THRESHOLD

    @field_validator("threshold", mode="before")
    @classmethod
    def _default_null_threshold(cls, value: object) -> object:
        return DEFAULT_THRESHOLD if value is None else value


class _HttpProfileBase(_ProfileBase):
    """Shared validation rules for HTTP-backed prefilter profiles.

    Every HTTP profile declares ``base_url``, ``model``, and ``api_key_env``
    explicitly so confidential policy text is never sent to a hidden default host.
    """

    base_url: NonEmptyStrictStr
    model: NonEmptyStrictStr
    api_key_env: NonEmptyStrictStr
    timeout_s: PositiveStrictFloat = 30.0
    max_batch: Annotated[int, Strict(), Field(ge=1)] = 32

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        return _validate_http_url(value)


class HttpPrefilterProfile(_HttpProfileBase):
    """Validated YAML profile for a generic HTTP probability prefilter endpoint."""

    provider: Literal["http"] = "http"


class JevPrefilterProfile(_HttpProfileBase):
    """Validated YAML profile for a Jev / System One Noul prefilter endpoint."""

    provider: Literal["jev"] = "jev"


class OpenAIPrefilterProfile(_HttpProfileBase):
    """Validated YAML profile for an OpenAI Decisions prefilter endpoint."""

    provider: Literal["openai"] = "openai"


class GeminiPrefilterProfile(_HttpProfileBase):
    """Validated YAML profile for a Gemini Decisions prefilter endpoint."""

    provider: Literal["gemini"] = "gemini"


class LayaPrefilterProfile(_ProfileBase):
    """Validated YAML profile for the local in-process Laya prefilter provider."""

    provider: Literal["laya"] = "laya"
    model: NonEmptyStrictStr = "aac6fef/laya-multilingual-mlx"
    max_batch: Annotated[int, Strict(), Field(ge=1)] = 16


PrefilterProfile = Annotated[
    HttpPrefilterProfile | JevPrefilterProfile | OpenAIPrefilterProfile | GeminiPrefilterProfile | LayaPrefilterProfile,
    Field(discriminator="provider"),
]
_PROFILE_ADAPTER: TypeAdapter[PrefilterProfile] = TypeAdapter(PrefilterProfile)


def load_prefilter_profile(path: Path) -> PrefilterProfile:
    """Read, normalize, and strictly validate a prefilter profile YAML file."""
    if not path.is_file():
        raise FileNotFoundError(f"prefilter profile {path} does not exist or is not a file")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeError) as exc:
        raise ValueError(f"prefilter profile {path} could not be read as YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"prefilter profile {path} must be a YAML mapping")
    data = dict(raw)
    if data.get("provider") is None:
        data["provider"] = "http"
    return _PROFILE_ADAPTER.validate_python(data)


def build_prefilter_assessor(
    profile: PrefilterProfile,
    *,
    env: Mapping[str, str] | None = None,
    transport=None,
) -> Assessor:
    """Construct the probability ``Assessor`` for a validated profile, resolving its API key."""
    if isinstance(profile, LayaPrefilterProfile):
        from asago_policy_mapper.assessors.laya import LayaModelConfig, LayaProbabilityAssessor

        return LayaProbabilityAssessor(LayaModelConfig(model=profile.model, max_batch=profile.max_batch))

    from asago_policy_mapper.assessors._common import is_local_host
    from asago_policy_mapper.assessors.http_probability import HttpProbabilityAssessor, ProbabilityEndpoint

    environ = os.environ if env is None else env
    api_key = environ.get(profile.api_key_env) or ""
    if not api_key and not is_local_host(urlsplit(profile.base_url).hostname):
        raise ValueError(
            f"endpoint {profile.base_url!r} is offsite and {profile.api_key_env} is unset; "
            "set the variable or point base_url at a local endpoint"
        )
    assessor_cls: type[HttpProbabilityAssessor] = HttpProbabilityAssessor
    if isinstance(profile, JevPrefilterProfile):
        from asago_policy_mapper.assessors.jev import JevProbabilityAssessor

        assessor_cls = JevProbabilityAssessor
    elif isinstance(profile, OpenAIPrefilterProfile):
        from asago_policy_mapper.assessors.openai_decisions import OpenAIDecisionsAssessor

        assessor_cls = OpenAIDecisionsAssessor
    elif isinstance(profile, GeminiPrefilterProfile):
        from asago_policy_mapper.assessors.gemini_decisions import GeminiDecisionsAssessor

        assessor_cls = GeminiDecisionsAssessor
    endpoint = ProbabilityEndpoint(
        base_url=profile.base_url,
        model=profile.model,
        api_key_env=profile.api_key_env,
        timeout_s=float(profile.timeout_s),
        max_batch=profile.max_batch,
    )
    return assessor_cls(endpoint, api_key=api_key, transport=transport)


def build_prefilter(
    profile: PrefilterProfile,
    *,
    env: Mapping[str, str] | None = None,
    transport=None,
) -> GroundingPrefilter:
    """Build a ``GroundingPrefilter`` from a validated ``PrefilterProfile``."""
    assessor = build_prefilter_assessor(profile, env=env, transport=transport)
    rule = DropThreshold(assessor, float(profile.threshold))
    return GroundingPrefilter(assessor=assessor, rule=rule)
