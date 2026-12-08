"""Generic HTTP probability assessor parameterized by a wire codec."""

from __future__ import annotations

import contextlib
import os
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from asago_policy_mapper.assessors._common import (
    as_float,
    collect_request_response_exchanges,
    is_local_host,
    mark_all,
    run_batched_assessment,
)
from asago_policy_mapper.assessors._redact import RedactedError, redact_exception, redact_payload, redact_text
from asago_policy_mapper.screening import (
    Answer,
    AnswerBatch,
    AssessorMeta,
    DecisionCase,
    NoAnswer,
    ProbabilityAnswer,
    Question,
)

__all__ = [
    "GENERIC_HTTP_CODEC",
    "HttpCodec",
    "HttpProbabilityAssessor",
    "ProbabilityEndpoint",
    "RedactedError",
]


@dataclass(frozen=True)
class ProbabilityEndpoint:
    """HTTP probability endpoint config; stores the API key env-var name, never the key."""

    base_url: str
    model: str
    api_key_env: str
    timeout_s: float = 10.0
    max_batch: int = 32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bearer_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


@dataclass(frozen=True)
class HttpCodec:
    """Wire-format codec plugging provider specifics into ``HttpProbabilityAssessor``."""

    path: str
    prompt_name: str
    fields_sent: tuple[str, ...]
    batch_cases: Callable[[Sequence[DecisionCase], int], list[list[DecisionCase]]]
    encode_request: Callable[[Question, str, Sequence[DecisionCase], ProbabilityEndpoint], dict[str, Any]]
    decode_response: Callable[[object, Sequence[DecisionCase], str], tuple[dict[str, Answer], list[str]]]
    auth_headers: Callable[[str], dict[str, str]] = _bearer_headers


def _fixed_batches(cases: Sequence[DecisionCase], max_batch: int) -> list[list[DecisionCase]]:
    size = max(1, max_batch)
    return [list(cases[i : i + size]) for i in range(0, len(cases), size)]


def _generic_encode(
    question: Question, context: str, cases: Sequence[DecisionCase], endpoint: ProbabilityEndpoint
) -> dict[str, Any]:
    return {
        "context": context,
        "items": [{"id": c.risk_id, "text": f"{c.name}: {c.description}"} for c in cases],
    }


def _reduce_scores(scores: Sequence[object], case_ids: frozenset[str]) -> tuple[dict[str, Answer], list[str]]:
    """Turn ``{"scores": [{"id", "p"}]}`` rows into answers plus unmatched ids."""
    answers: dict[str, Answer] = {}
    seen: dict[str, float] = {}
    invalid: set[str] = set()
    unmatched: list[str] = []
    for row in scores:
        if not isinstance(row, dict):
            continue
        rid = row.get("id")
        if not isinstance(rid, str):
            continue
        if rid not in case_ids:
            unmatched.append(rid)
            continue
        if rid in invalid:
            continue
        number = as_float(row.get("p"))
        if number is None or (rid in seen and seen[rid] != number):
            invalid.add(rid)
            answers[rid] = NoAnswer("invalid")
            continue
        seen[rid] = number
        answers[rid] = ProbabilityAnswer(number)
    return answers, unmatched


def _generic_decode(payload: object, cases: Sequence[DecisionCase], secret: str) -> tuple[dict[str, Answer], list[str]]:
    if not isinstance(payload, dict):
        return mark_all(cases, "error"), []
    scores = payload.get("scores")
    if scores is None:
        return mark_all(cases, "missing"), []
    if not isinstance(scores, list):
        return mark_all(cases, "invalid"), []
    answers, unmatched = _reduce_scores(scores, frozenset({c.risk_id for c in cases}))
    for c in cases:
        answers.setdefault(c.risk_id, NoAnswer("missing"))
    return answers, unmatched


GENERIC_HTTP_CODEC = HttpCodec(
    path="/assess",
    prompt_name="http-probability",
    fields_sent=("chunk_context", "risk_name", "risk_description"),
    batch_cases=_fixed_batches,
    encode_request=_generic_encode,
    decode_response=_generic_decode,
)


class HttpProbabilityAssessor:
    """``Assessor`` that scores cases against an HTTP probability endpoint."""

    answer_types: frozenset[type[Answer]] = frozenset({ProbabilityAnswer, NoAnswer})

    def __init__(
        self,
        endpoint: ProbabilityEndpoint,
        *,
        codec: HttpCodec = GENERIC_HTTP_CODEC,
        api_key: str | None = None,
        assessor_id: str | None = None,
        transport=None,
    ):
        import httpx

        self.endpoint = endpoint
        self._codec = codec
        self.assessor_id = assessor_id or f"http-probability:{endpoint.model}"
        host = urlsplit(endpoint.base_url).hostname
        self.sends_offsite = not is_local_host(host)
        self.prompt_name = codec.prompt_name
        self.redacts_escaping_exceptions = True
        self.meta = AssessorMeta(
            assessor_id=self.assessor_id,
            sends_offsite=self.sends_offsite,
            in_process=False,
            endpoint_host=host,
            fields_sent=codec.fields_sent,
            redacts_escaping_exceptions=True,
        )
        self._httpx = httpx
        self._transport = transport
        # Resolve once at construction so assess() never reads os.environ and all
        # headers/redaction share one captured secret.
        self._api_key = (os.environ.get(endpoint.api_key_env) or "") if api_key is None else api_key
        if self.sends_offsite and not self._api_key:
            warnings.warn(
                f"{endpoint.api_key_env} is unset; {endpoint.base_url} is offsite"
                " and will receive unauthenticated requests",
                stacklevel=2,
            )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(endpoint={self.endpoint!r}, assessor_id={self.assessor_id!r})"

    def preview_request(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> dict[str, Any]:
        """Build the JSON request body for ``cases`` without sending it."""
        return self._codec.encode_request(question, context, cases, self.endpoint)

    def assess(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> AnswerBatch:
        secret = self._api_key
        batches = self._codec.batch_cases(cases, self.endpoint.max_batch) if cases else []
        with self._client_scope(bool(cases), secret) as client:
            return run_batched_assessment(
                cases,
                batches,
                lambda batch: self._assess_batch(question, context, batch, client, secret),
                empty_exchange=lambda: {"requests": [], "responses": []},
                on_error=lambda error: redact_exception(error, secret),
                finalize_exchange=collect_request_response_exchanges,
                finalize_unmatched=lambda ids: [redact_text(rid, secret) for rid in ids],
            )

    @contextlib.contextmanager
    def _client_scope(self, needed: bool, secret: str):
        if not needed:
            yield None
            return
        try:
            client = self._open_client()
        except Exception as error:
            raise redact_exception(error, secret) from None
        try:
            yield client
        finally:
            if self._transport is None:
                client.close()

    def _open_client(self):
        kwargs: dict[str, Any] = {"base_url": self.endpoint.base_url, "timeout": self.endpoint.timeout_s}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return self._httpx.Client(**kwargs)

    def _headers(self, secret: str) -> dict[str, str]:
        return self._codec.auth_headers(secret) if secret else {}

    @staticmethod
    def _error_record(reason: str, status: int | None = None) -> dict[str, Any]:
        return {"error": reason, "status": status}

    def _assess_batch(
        self,
        question: Question,
        context: str,
        cases: Sequence[DecisionCase],
        client,
        secret: str,
    ) -> tuple[dict[str, Any], dict[str, Answer], list[str]]:
        request_body = self._codec.encode_request(question, context, cases, self.endpoint)
        httpx = self._httpx
        try:
            response = client.post(self._codec.path, headers=self._headers(secret), json=request_body)
        except httpx.TimeoutException:
            return (
                {"request": request_body, "response": self._error_record("timeout")},
                mark_all(cases, "timeout"),
                [],
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except (httpx.HTTPError, OSError) as error:
            return (
                {"request": request_body, "response": self._error_record("error")},
                mark_all(cases, "error", detail=redact_text(str(error), secret)),
                [],
            )

        try:
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as error:
            detail = f"HTTP {error.response.status_code}"
            return (
                {"request": request_body, "response": self._error_record("error", status=error.response.status_code)},
                mark_all(cases, "error", detail=detail),
                [],
            )
        except ValueError as error:
            return (
                {"request": request_body, "response": self._error_record("error", status=response.status_code)},
                mark_all(cases, "error", detail=redact_text(f"JSON: {error}", secret)),
                [],
            )
        answers, unmatched = self._codec.decode_response(payload, cases, secret)
        return {"request": request_body, "response": redact_payload(payload, secret)}, answers, unmatched
