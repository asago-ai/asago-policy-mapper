import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar, overload

import openai
from openai import OpenAI
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# Safety margin in token estimates for the JSON schema the structured-output
# layer adds to every request (see _response_format).
_SCHEMA_OVERHEAD_TOKENS = 500


def _strip_titles(obj: Any) -> Any:
    if isinstance(obj, dict):
        obj.pop("title", None)
        for v in obj.values():
            _strip_titles(v)
    elif isinstance(obj, list):
        for item in obj:
            _strip_titles(item)
    return obj


class SlimModel(BaseModel):
    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        schema = super().model_json_schema(*args, **kwargs)
        _strip_titles(schema)  # mutates in-place, and avoids no-any-return
        return schema


class StructuredOutputError(Exception):
    """Base class for the structured-output client's errors."""

    prompt_shortenings: tuple[dict[str, Any], ...] = ()


class IncompleteOutputException(StructuredOutputError):
    """The completion stopped at the token limit before producing valid JSON."""

    def __init__(self, last_completion: Any = None):
        super().__init__("The output is incomplete due to a max_tokens length limit.")
        self.last_completion = last_completion


class ResponseParsingError(ValueError, StructuredOutputError):
    """The completion content is not JSON."""


class FailedAttempt:
    """One structured-output attempt that failed to parse or validate."""

    def __init__(self, attempt_number: int, exception: Exception, completion: Any = None):
        self.attempt_number = attempt_number
        self.exception = exception
        self.completion = completion


class ValidationRetryExhausted(StructuredOutputError):
    """Retries ran out because the completion kept failing to parse or validate.

    ``failed_attempts`` records the failed attempt: the structured client
    makes a single attempt per call, so the exception a caller sees carries
    one entry for the attempt that failed last. A transport or API error
    raises the underlying ``openai`` exception directly instead, so a
    non-empty ``failed_attempts`` always means the model output, not the
    endpoint, was at fault.
    """

    def __init__(
        self,
        message: str,
        failed_attempts: list[FailedAttempt] | None = None,
    ):
        super().__init__(message)
        self.failed_attempts = failed_attempts or []


# The exceptions a structured-output attempt can fail with. pydantic v2
# reports malformed JSON from ``model_validate_json`` as ``ValidationError``,
# and ``_extract_json_span`` never lets ``json.JSONDecodeError`` escape, so a
# raw decoder error is not part of this tuple.
_OUTPUT_VALIDATION_ERRORS = (ValidationError, ResponseParsingError)


class StructuredOutputMode(Enum):
    """How the completion is constrained to the response model's JSON schema.

    JSON_SCHEMA sends the schema in the ``response_format`` parameter for
    server-side constrained decoding. JSON falls back to ``json_object`` and
    injects the schema into the system prompt for endpoints without schema
    support. JSON_SCHEMA_WITH_PROMPT also uses server-side constrained
    decoding, but additionally injects the schema into the system prompt in
    the block wording the instructor-wrapped client used, preserving the task
    framing the model saw before the instructor removal.
    """

    JSON_SCHEMA = "json_schema"
    JSON = "json"
    JSON_SCHEMA_WITH_PROMPT = "json_schema_with_prompt"


_INSTRUCTOR_SCHEMA_BLOCK = (
    "\n            As a genius expert, your task is to understand the content and provide\n"
    "            the parsed objects in json that match the following json_schema:\n"
    "\n"
    "\n"
    "            {schema}\n"
    "\n"
    "            Make sure to return an instance of the JSON, not the schema itself\n"
)


def _schema_block(schema: dict[str, Any]) -> str:
    """Render the schema-in-prompt block exactly as instructor Mode.JSON did.

    The odd 12-space indentation is verbatim from instructor's dedented
    template: the interpolated schema lines at column 0 break ``dedent``'s
    common-prefix removal, so the template lines keep their indentation.
    """
    return _INSTRUCTOR_SCHEMA_BLOCK.format(schema=json.dumps(schema, indent=2, ensure_ascii=False))


_SAFETY_MARGIN = 64
_MIN_OUTPUT_TOKENS = 256
_OUTPUT_TOKEN_PARAMETERS = ("max_tokens", "max_completion_tokens")
_SDK_MAX_RETRIES_ENV = "POLICY_MAPPER_SDK_MAX_RETRIES"
_SDK_TIMEOUT_ENV = "POLICY_MAPPER_SDK_TIMEOUT_S"

_EnvT = TypeVar("_EnvT")


def _parse_env(
    name: str,
    parser: Callable[[str], _EnvT],
    kind: str,
    env: Mapping[str, str] | None = None,
) -> _EnvT | None:
    """Parse an environment variable, returning None when unset or blank."""
    raw = (os.environ if env is None else env).get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return parser(raw)
    except ValueError:
        raise ValueError(f"{name} must be {kind}, got {raw!r}") from None


def _validate_sdk_max_retries(sdk_max_retries: int | None) -> None:
    if sdk_max_retries is None:
        return
    if isinstance(sdk_max_retries, bool) or not isinstance(sdk_max_retries, int):
        raise ValueError(f"sdk_max_retries must be an integer, got {sdk_max_retries!r}")
    if sdk_max_retries < 0:
        raise ValueError(f"sdk_max_retries must be at least 0, got {sdk_max_retries}")


def _validate_sdk_timeout(sdk_timeout_s: float | None) -> None:
    if sdk_timeout_s is None:
        return
    if isinstance(sdk_timeout_s, bool):
        raise ValueError(f"sdk_timeout_s must be a number, not a boolean, got {sdk_timeout_s!r}")
    if not math.isfinite(sdk_timeout_s) or sdk_timeout_s <= 0:
        raise ValueError(f"sdk_timeout_s must be finite and positive, got {sdk_timeout_s}")


def _validate_sdk_settings(sdk_max_retries: int | None, sdk_timeout_s: float | None) -> None:
    """Reject negative/non-integer retries and non-positive/non-finite/bool timeouts."""
    _validate_sdk_max_retries(sdk_max_retries)
    _validate_sdk_timeout(sdk_timeout_s)


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = "none"
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    max_retries: int = 3
    max_tokens: int = 8192
    output_token_parameter: str = "max_tokens"
    service_tier: str | None = None
    max_concurrent: int = 32
    max_context: int = 0
    sdk_max_retries: int | None = None
    sdk_timeout_s: float | None = None

    def __post_init__(self):
        if self.output_token_parameter not in _OUTPUT_TOKEN_PARAMETERS:
            allowed = ", ".join(_OUTPUT_TOKEN_PARAMETERS)
            raise ValueError(f"output_token_parameter must be one of: {allowed}")
        if self.service_tier is not None:
            self.service_tier = self.service_tier.strip() or None
        if self.max_context > 0 and self.max_tokens >= self.max_context:
            self.max_tokens = self.max_context - _SAFETY_MARGIN - _SCHEMA_OVERHEAD_TOKENS
        _validate_sdk_settings(self.sdk_max_retries, self.sdk_timeout_s)


def _resolve_sdk_settings(
    config: LLMConfig,
    env: Mapping[str, str] | None = None,
) -> tuple[int | None, float | None]:
    """Resolve SDK transport settings at client build: config value, else env, else None."""
    sdk_max_retries = config.sdk_max_retries
    if sdk_max_retries is None:
        sdk_max_retries = _parse_env(_SDK_MAX_RETRIES_ENV, int, "an integer", env=env)
    sdk_timeout_s = config.sdk_timeout_s
    if sdk_timeout_s is None:
        sdk_timeout_s = _parse_env(_SDK_TIMEOUT_ENV, float, "a number", env=env)
    _validate_sdk_settings(sdk_max_retries, sdk_timeout_s)
    return sdk_max_retries, sdk_timeout_s


# The pipeline stages a call site can mark its calls with. for_stage rejects
# names outside this tuple, so a typo or an unregistered stage fails loudly
# instead of silently splitting token usage into a wrong bucket.
STAGES = (
    "query_gen",
    "judge",
    "grounding",
    "variant_grounding",
    "expansion_grounding",
    "causal_synthesis",
    "scope",
)


@dataclass
class PromptShortening:
    """One prompt shortening made to retry after an incomplete output."""

    attempt: int
    message_index: int
    chars_before: int
    chars_after: int
    sha256_before: str
    sha256_after: str
    reason: str = "incomplete_output"


_T = TypeVar("_T")


@dataclass(frozen=True)
class CallOutcome(Generic[_T]):
    """Validated completion value plus any prompt shortenings made during retries."""

    value: _T
    shortenings: tuple[dict[str, Any], ...] = ()


@dataclass
class TokenTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    per_stage: dict[str, dict[str, int]] = field(default_factory=dict)
    incidents: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _warned_no_usage: bool = field(default=False, repr=False)

    @staticmethod
    def _usage_values(usage) -> tuple[int, int, int]:
        return (
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
            getattr(usage, "total_tokens", 0) or 0,
        )

    def add(self, usage, stage: str | None = None) -> None:
        if usage is None:
            return
        pt, ct, tt = self._usage_values(usage)
        with self._lock:
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.total_tokens += tt
            self.calls += 1
            if stage:
                s = self.per_stage.setdefault(
                    stage, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
                )
                s["prompt_tokens"] += pt
                s["completion_tokens"] += ct
                s["total_tokens"] += tt
                s["calls"] += 1

    def record_incident(
        self,
        kind: str,
        detail: str,
        counts: dict | None = None,
        stage: str | None = None,
        messages: list | None = None,
    ) -> None:
        with self._lock:
            incident: dict = {"kind": kind, "detail": detail}
            if counts:
                incident.update(counts)
            if stage:
                incident["stage"] = stage
            if messages:
                incident["messages"] = copy.deepcopy(messages)
            self.incidents.append(incident)

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "per_stage": dict(self.per_stage),
            "incidents": list(self.incidents),
        }


def estimate_tokens(text: str) -> int:
    return len(text) // 3


def estimate_message_tokens(messages: list[dict[str, str]]) -> int:
    total = 0
    for msg in messages:
        total += 4
        total += estimate_tokens(msg.get("content", ""))
    total += 2
    return total


def budget_max_tokens(
    messages: list[dict[str, str]],
    max_context: int,
    requested_max_tokens: int,
) -> int:
    if max_context <= 0:
        return requested_max_tokens

    estimated_input = estimate_message_tokens(messages) + _SCHEMA_OVERHEAD_TOKENS
    available = max_context - estimated_input - _SAFETY_MARGIN

    if available < _MIN_OUTPUT_TOKENS:
        logger.warning(
            "Token budget critically low: estimated_input=%d, max_context=%d, available_for_output=%d (min=%d)",
            estimated_input,
            max_context,
            available,
            _MIN_OUTPUT_TOKENS,
        )
        return _MIN_OUTPUT_TOKENS

    capped = min(requested_max_tokens, available)
    if capped < requested_max_tokens:
        logger.debug(
            "Budget: max_tokens %d -> %d (input~%d, context=%d)",
            requested_max_tokens,
            capped,
            estimated_input,
            max_context,
        )
    return capped


def create_client(
    config: LLMConfig,
    tracker: TokenTracker | None = None,
    mode: StructuredOutputMode | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> "_StructuredClient":
    """Build the tracked structured-output chat client used across the mapper."""
    environ = os.environ if env is None else env
    if mode is None:
        raw_mode = environ.get("POLICY_MAPPER_STRUCTURED_OUTPUT_MODE")
        mode = StructuredOutputMode(raw_mode) if raw_mode else StructuredOutputMode.JSON_SCHEMA
    sdk_max_retries, sdk_timeout_s = _resolve_sdk_settings(config, env=environ)
    return _StructuredClient(
        OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=sdk_max_retries if sdk_max_retries is not None else openai.DEFAULT_MAX_RETRIES,
            timeout=sdk_timeout_s if sdk_timeout_s is not None else openai.DEFAULT_TIMEOUT,
        ),
        mode=mode,
        tracker=tracker if tracker is not None else TokenTracker(),
        config=config,
    )


_CONTEXT_LENGTH_RE = re.compile(
    r"maximum context length is (\d+) tokens.*?(\d+) output tokens.*?(\d+) input tokens",
)


def _extract_reduced_max_tokens(exc: Exception) -> int | None:
    msg = str(exc)
    matches = list(_CONTEXT_LENGTH_RE.finditer(msg))
    if not matches:
        return None
    m = matches[-1]
    context_limit = int(m.group(1))
    input_tokens = int(m.group(3))
    new_max = context_limit - input_tokens - 32
    return new_max if new_max >= 256 else None


def _extract_response_content(completion: Any) -> str | None:
    try:
        content = completion.choices[0].message.content
        return content if isinstance(content, str) else None  # narrow from Any
    except (AttributeError, IndexError):
        return None


_TRUNCATION_FACTOR = 0.6
_MIN_USER_MESSAGE_CHARS = 500
_MAX_TRUNCATION_RETRIES = 3


def _truncate_messages(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], PromptShortening] | None:
    longest_idx = -1
    longest_len = 0
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            content_len = len(msg.get("content", ""))
            if content_len > longest_len:
                longest_len = content_len
                longest_idx = i
    if longest_idx < 0 or longest_len <= _MIN_USER_MESSAGE_CHARS:
        return None
    truncated = copy.deepcopy(messages)
    new_len = max(int(longest_len * _TRUNCATION_FACTOR), _MIN_USER_MESSAGE_CHARS)
    before = truncated[longest_idx]["content"]
    after = before[:new_len]
    truncated[longest_idx]["content"] = after
    return (
        truncated,
        PromptShortening(
            attempt=0,
            message_index=longest_idx,
            chars_before=len(before),
            chars_after=len(after),
            sha256_before=hashlib.sha256(before.encode()).hexdigest(),
            sha256_after=hashlib.sha256(after.encode()).hexdigest(),
        ),
    )


def _get_output_token_budget(kwargs: dict, config: LLMConfig) -> int:
    """Read an explicit output budget, accepting either wire-format parameter."""
    for parameter in (config.output_token_parameter, *_OUTPUT_TOKEN_PARAMETERS):
        if parameter in kwargs:
            return int(kwargs[parameter])
    return config.max_tokens


def _set_output_token_budget(kwargs: dict, config: LLMConfig, value: int) -> None:
    """Write the configured output budget while removing the alternate parameter."""
    for parameter in _OUTPUT_TOKEN_PARAMETERS:
        kwargs.pop(parameter, None)
    kwargs[config.output_token_parameter] = value


def _apply_budget(kwargs: dict, config: LLMConfig) -> None:
    requested = _get_output_token_budget(kwargs, config)
    if config.max_context > 0:
        messages = kwargs.get("messages", [])
        requested = budget_max_tokens(
            messages,
            config.max_context,
            requested,
        )
    _set_output_token_budget(kwargs, config, requested)


class _IncompleteOutput(Exception):
    """Signals that validation succeeded but output was truncated."""

    def __init__(self, cause):
        self.cause = cause


def _reduce_output_budget_and_retry(
    kwargs,
    config,
    tracker,
    base_messages,
    new_max: int,
    stage: str | None = None,
) -> None:
    """Reset the messages to ``base_messages`` and lower the output budget for an overflow retry."""
    old_max = _get_output_token_budget(kwargs, config)
    parameter = config.output_token_parameter
    logger.info("Context overflow, reducing %s %d -> %d and retrying", parameter, old_max, new_max)
    if tracker:
        tracker.record_incident(
            "context_overflow",
            f"Context overflow, reducing {parameter} {old_max} -> {new_max}",
            stage=stage,
            messages=kwargs.get("messages"),
        )
    kwargs["messages"] = copy.deepcopy(base_messages)
    _set_output_token_budget(kwargs, config, new_max)
    _apply_budget(kwargs, config)


def _build_validation_retry_messages(current_messages, exc: ValidationRetryExhausted) -> list:
    """Deep-copy the messages and append the failed output plus an error hint."""
    retry_messages: list = copy.deepcopy(current_messages)
    last_attempt = exc.failed_attempts[-1] if exc.failed_attempts else None
    if last_attempt and last_attempt.completion:
        failed_content = _extract_response_content(last_attempt.completion)
        if failed_content:
            retry_messages.append({"role": "assistant", "content": failed_content})
    error_text = str(last_attempt.exception) if last_attempt else str(exc)
    retry_messages.append(
        {
            "role": "user",
            "content": f"Validation error: {error_text}\nCorrect your JSON response, fix the errors.",
        }
    )
    return retry_messages


def _handle_validation_retry(
    exc: ValidationRetryExhausted,
    val_attempt: int,
    max_retries: int,
    kwargs: dict,
    config: LLMConfig,
    tracker: TokenTracker | None,
    current_messages: list,
    stage: str | None,
) -> bool:
    """Prepare a validation retry and return True, or record exhaustion and return False."""
    if val_attempt < max_retries:
        summary = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        logger.warning(
            "Structured output validation failed (attempt %d/%d), retrying with fresh messages + error hint: %s",
            val_attempt + 1,
            max_retries + 1,
            summary[:200],
        )
        kwargs["messages"] = _build_validation_retry_messages(current_messages, exc)
        _apply_budget(kwargs, config)
        return True
    if tracker:
        tracker.record_incident(
            "validation_exhausted",
            f"Validation retries exhausted: {exc}",
            stage=stage,
            messages=kwargs.get("messages"),
        )
    return False


def _retry_with_validation(do_call, kwargs, config, tracker, current_messages, max_retries, stage=None):
    for val_attempt in range(max_retries + 1):
        try:
            return do_call(kwargs)
        except IncompleteOutputException as e:
            raise _IncompleteOutput(e) from e
        except openai.APIError as e:
            new_max = _extract_reduced_max_tokens(e)
            if new_max is None or val_attempt >= max_retries:
                raise
            _reduce_output_budget_and_retry(kwargs, config, tracker, current_messages, new_max, stage=stage)
        except ValidationRetryExhausted as e:
            if not _handle_validation_retry(
                e, val_attempt, max_retries, kwargs, config, tracker, current_messages, stage
            ):
                raise
    raise RuntimeError("_retry_with_validation exhausted retries without returning a completion")


def _longest_user_message_chars(messages: list[dict[str, str]]) -> int:
    """Return the character count of the longest user message, 0 when none."""
    return max(
        (len(m.get("content", "")) for m in messages if m.get("role") == "user"),
        default=0,
    )


def _record_truncation_dead_end(
    tracker: TokenTracker,
    attempt: int,
    exhausted: bool,
    current_messages: list[dict[str, str]],
    stage: str | None = None,
) -> None:
    longest = _longest_user_message_chars(current_messages)
    if exhausted:
        detail = (
            f"Output truncated after {attempt + 1} attempts; the truncation retry budget is "
            f"exhausted with the longest user message at {longest} chars"
        )
    else:
        detail = f"Output truncated and prompt cannot be shortened further (longest user message: {longest} chars)"
    tracker.record_incident(
        "output_truncated",
        detail,
        counts={"chars_before": longest},
        stage=stage,
        messages=current_messages,
    )


def _log_and_record_shortening(
    tracker: TokenTracker | None,
    attempt: int,
    shortening: PromptShortening,
    messages: list | None,
    stage: str | None = None,
) -> None:
    logger.info(
        "Output truncated (attempt %d/%d), retrying with shorter prompt (%d -> %d chars)",
        attempt + 1,
        _MAX_TRUNCATION_RETRIES,
        shortening.chars_before,
        shortening.chars_after,
    )
    if tracker:
        tracker.record_incident(
            "output_truncated",
            f"Output truncated (attempt {attempt + 1}/{_MAX_TRUNCATION_RETRIES}), retrying with shorter "
            f"prompt ({shortening.chars_before} -> {shortening.chars_after} chars)",
            counts={"chars_before": shortening.chars_before, "chars_after": shortening.chars_after},
            stage=stage,
            messages=messages,
        )


def _attach_shortenings(
    exc: Exception,
    shortenings: list[dict[str, Any]],
    shortenings_out: list[dict[str, Any]] | None,
) -> None:
    if not shortenings:
        return
    if isinstance(exc, StructuredOutputError):
        exc.prompt_shortenings = tuple(shortenings)
    if shortenings_out is not None:
        shortenings_out.extend(shortenings)


def _try_shorten_prompt(
    current_messages: list[dict[str, str]],
    attempt: int,
    kwargs: dict,
    config: LLMConfig,
    tracker: TokenTracker | None,
    stage: str | None,
) -> tuple[list[dict[str, str]], dict[str, Any]] | None:
    exhausted = attempt >= _MAX_TRUNCATION_RETRIES
    shortened = None if exhausted else _truncate_messages(current_messages)
    if shortened is None:
        if tracker:
            _record_truncation_dead_end(tracker, attempt, exhausted, current_messages, stage=stage)
        return None
    shorter, shortening = shortened
    shortening.attempt = attempt + 1
    _log_and_record_shortening(tracker, attempt, shortening, kwargs.get("messages"), stage=stage)
    kwargs["messages"] = shorter
    _apply_budget(kwargs, config)
    return shorter, asdict(shortening)


def _call_with_retry(
    do_call,
    kwargs: dict,
    config: LLMConfig,
    tracker: TokenTracker | None = None,
    stage: str | None = None,
    shortenings_out: list[dict[str, Any]] | None = None,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    current_messages = kwargs.get("messages", [])
    max_validation_retries = kwargs.pop("max_retries", config.max_retries)

    shortenings: list[dict[str, Any]] = []
    attempt = 0
    while True:
        try:
            result, completion = _retry_with_validation(
                do_call,
                kwargs,
                config,
                tracker,
                current_messages,
                max_validation_retries,
                stage=stage,
            )
            if shortenings_out is not None:
                shortenings_out.extend(shortenings)
            return result, completion, shortenings
        except _IncompleteOutput as e:
            shortened = _try_shorten_prompt(current_messages, attempt, kwargs, config, tracker, stage)
            if shortened is None:
                _attach_shortenings(e.cause, shortenings, shortenings_out)
                raise e.cause
            current_messages, record = shortened
            shortenings.append(record)
            attempt += 1
        except Exception as exc:
            _attach_shortenings(exc, shortenings, shortenings_out)
            raise


def _track_completion(tracker: TokenTracker, completion, stage: str | None = None) -> None:
    usage = getattr(completion, "usage", None)
    if usage is None or (getattr(usage, "total_tokens", 0) or 0) == 0:
        if not tracker._warned_no_usage:
            logger.warning("LLM backend returned no token usage — cost tracking unavailable")
            tracker._warned_no_usage = True
    tracker.add(usage, stage=stage)


def _extract_json_span(content: str) -> str:
    """Return the last complete JSON object or array in ``content``.

    Models sometimes wrap their output in markdown fences or prepend prose.
    The model's own answer appears last, so the last complete span wins; an
    earlier span quoted from the prompt must not hijack the parse.
    """
    decoder = json.JSONDecoder()
    last_valid: str | None = None
    consumed = 0
    for index, char in enumerate(content):
        if index < consumed or char not in "{[":
            continue
        try:
            _, end = decoder.raw_decode(content, index)
        except json.JSONDecodeError:
            continue
        last_valid = content[index:end]
        consumed = end
    return last_valid if last_valid is not None else content


_ResponseT = TypeVar("_ResponseT", bound=BaseModel)


@dataclass(frozen=True)
class _StructuredClient:
    """Structured-output chat client over a plain ``OpenAI`` instance."""

    _openai: OpenAI
    mode: StructuredOutputMode = StructuredOutputMode.JSON
    tracker: TokenTracker | None = None
    config: LLMConfig | None = None
    stage: str | None = None

    def for_stage(self, stage: str) -> "_StructuredClient":
        """Return a view whose calls attribute tokens and incidents to ``stage``."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}: expected one of {', '.join(STAGES)}")
        return dataclasses.replace(self, stage=stage)

    @overload
    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_model: type[_ResponseT],
        stage: str | None = None,
        shortenings_out: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> CallOutcome[_ResponseT]: ...

    @overload
    def complete(
        self,
        *,
        stage: str | None = None,
        shortenings_out: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> CallOutcome[Any]: ...

    def complete(
        self,
        *,
        stage: str | None = None,
        shortenings_out: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> CallOutcome[Any]:
        """Run a structured completion with configured defaults, retries, and tracking."""
        effective_stage = self.stage if stage is None else stage
        if effective_stage is not None and effective_stage not in STAGES:
            raise ValueError(f"unknown stage {effective_stage!r}: expected one of {', '.join(STAGES)}")
        if self.config is None:
            result, _ = self.create_with_completion(**kwargs)
            return CallOutcome(value=result)
        kwargs.setdefault("temperature", self.config.temperature)
        if self.config.service_tier is not None:
            kwargs.setdefault("service_tier", self.config.service_tier)
        if self.config.top_p is not None:
            kwargs.setdefault("top_p", self.config.top_p)
        if self.config.top_k is not None:
            extra = kwargs.setdefault("extra_body", {})
            extra.setdefault("top_k", self.config.top_k)
        _apply_budget(kwargs, self.config)
        result, completion, shortenings = _call_with_retry(
            lambda call_kwargs: self.create_with_completion(**call_kwargs),
            kwargs,
            self.config,
            tracker=self.tracker,
            stage=effective_stage,
            shortenings_out=shortenings_out,
        )
        if self.tracker is not None:
            _track_completion(self.tracker, completion, stage=effective_stage)
        return CallOutcome(value=result, shortenings=tuple(shortenings))

    def create_with_completion(self, **kwargs: Any) -> tuple[Any, Any]:
        """Return ``(validated_model, raw_completion)`` for a single attempt."""
        response_model = kwargs.pop("response_model", None)
        kwargs.pop("max_retries", None)
        if response_model is None:
            completion = self._openai.chat.completions.create(**kwargs)
            return completion, completion

        request = dict(kwargs)
        messages = list(request.get("messages", []))
        request["messages"] = messages
        request["response_format"] = self._response_format(response_model, messages)

        completion = self._openai.chat.completions.create(**request)
        try:
            return _parse_completion(completion, response_model), completion
        except _OUTPUT_VALIDATION_ERRORS as e:
            raise ValidationRetryExhausted(str(e), failed_attempts=[FailedAttempt(1, e, completion)]) from e

    def _response_format(self, response_model: type[BaseModel], messages: list[dict[str, Any]]) -> dict[str, Any]:
        schema = response_model.model_json_schema()
        if self.mode is StructuredOutputMode.JSON:
            schema_text = (
                "Respond with a single JSON object that matches this JSON schema exactly:\n"
                f"{json.dumps(schema, indent=2, ensure_ascii=False)}"
            )
            _append_to_system_message(messages, schema_text, sep="\n\n")
            return {"type": "json_object"}
        if self.mode is StructuredOutputMode.JSON_SCHEMA_WITH_PROMPT:
            _append_to_system_message(messages, _schema_block(schema))
        return {
            "type": "json_schema",
            "json_schema": {"name": response_model.__name__, "schema": schema},
        }


def _append_to_system_message(messages: list[dict[str, Any]], text: str, *, sep: str = "") -> None:
    """Append text to the leading system message, or insert one if absent."""
    if messages and messages[0].get("role") == "system":
        messages[0] = {**messages[0], "content": f"{messages[0].get('content', '')}{sep}{text}"}
    else:
        messages.insert(0, {"role": "system", "content": text.strip("\n")})


def _parse_completion(completion: Any, response_model: type[BaseModel]) -> Any:
    # Check the length limit first: a length-truncated completion can carry
    # null content, and that is a truncation problem, not a parsing one —
    # routing it to the prompt-truncation path instead of burning validation
    # retries on unparseable output.
    if _finish_reason(completion) == "length":
        raise IncompleteOutputException(last_completion=completion)
    content = _extract_response_content(completion)
    if content is None:
        raise ResponseParsingError("The completion contains no text content.")
    return response_model.model_validate_json(_extract_json_span(content))


def _finish_reason(completion: Any) -> str | None:
    try:
        reason = completion.choices[0].finish_reason
        return reason if isinstance(reason, str) else None  # narrow from Any
    except (AttributeError, IndexError):
        return None
