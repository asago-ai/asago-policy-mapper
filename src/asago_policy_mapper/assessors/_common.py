"""Shared probability validation and batched assessment runner for assessors."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from asago_policy_mapper.screening import Answer, AnswerBatch, DecisionCase, NoAnswer

NoAnswerReason = Literal["missing", "invalid", "timeout", "error"]

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def is_local_host(host: str | None) -> bool:
    """Return True only for an explicit loopback hostname/IP."""
    return host in _LOCAL_HOSTS


def collect_request_response_exchanges(exchanges: Sequence[dict[str, Any]]) -> dict[str, list[Any]]:
    """Aggregate per-batch ``{"request", "response"}`` dicts into parallel lists."""
    return {
        "requests": [w["request"] for w in exchanges],
        "responses": [w["response"] for w in exchanges],
    }


def valid_probability(value: object) -> bool:
    """Return True for a finite int/float in [0, 1]; reject bools and huge ints before float()."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and 0.0 <= value <= 1.0 and math.isfinite(value)


def as_float(value: object) -> float | None:
    """Convert a validated probability to float, or return None."""
    if not valid_probability(value):
        return None
    assert isinstance(value, (int, float))
    return float(value)


def mark_all(cases: Sequence[DecisionCase], reason: NoAnswerReason, detail: str = "") -> dict[str, Answer]:
    """Build a ``NoAnswer`` map covering every case in ``cases``."""
    return {c.risk_id: NoAnswer(reason, detail) for c in cases}


def _merge_batch_answers(
    answers: dict[str, tuple[Answer, ...]],
    batch_answers: dict[str, Answer],
) -> None:
    for rid, answer in batch_answers.items():
        answers[rid] = answers.get(rid, ()) + (answer,)


def _build_answer_batch(
    answers: dict[str, tuple[Answer, ...]],
    unmatched: list[str],
    exchanges: list[dict[str, Any]],
    latency_ms: float,
    finalize_exchange: Callable[[list[dict[str, Any]]], dict[str, Any]] | None,
    finalize_unmatched: Callable[[list[str]], Sequence[str]] | None,
) -> AnswerBatch:
    final_unmatched = tuple(finalize_unmatched(unmatched) if finalize_unmatched is not None else unmatched)
    final_exchange = finalize_exchange(exchanges) if finalize_exchange is not None else None
    return AnswerBatch(
        answers=answers,
        unmatched_ids=final_unmatched,
        latency_ms=latency_ms,
        latency_recorded=True,
        exchange=final_exchange,
    )


def run_batched_assessment(
    cases: Sequence[DecisionCase],
    batches: Sequence[Sequence[DecisionCase]],
    assess_batch: Callable[[Sequence[DecisionCase]], tuple[dict[str, Any], dict[str, Answer], list[str]]],
    *,
    empty_exchange: Callable[[], dict[str, Any]] | None = None,
    on_error: Callable[[Exception], Exception] | None = None,
    finalize_exchange: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    finalize_unmatched: Callable[[list[str]], Sequence[str]] | None = None,
) -> AnswerBatch:
    """Execute ``assess_batch`` across ``batches`` with timing, accumulation, and safe error escape."""
    if not cases:
        return AnswerBatch(
            answers={},
            unmatched_ids=(),
            latency_ms=0.0,
            exchange=empty_exchange() if empty_exchange is not None else None,
        )

    answers: dict[str, tuple[Answer, ...]] = {}
    unmatched: list[str] = []
    exchanges: list[dict[str, Any]] = []
    latency_ms = 0.0
    escaping: Exception | None = None

    for batch in batches:
        t0 = time.perf_counter()
        try:
            exchange, batch_answers, batch_unmatched = assess_batch(batch)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            if on_error is None:
                raise
            # Stash and raise outside except so Python never re-attaches the raw error as __context__.
            escaping = on_error(error)
            break
        latency_ms += (time.perf_counter() - t0) * 1000
        exchanges.append(exchange)
        unmatched.extend(batch_unmatched)
        _merge_batch_answers(answers, batch_answers)

    if escaping is not None:
        # `from None` also suppresses any pre-existing __context__ on clean identity escapes.
        raise escaping from None

    return _build_answer_batch(answers, unmatched, exchanges, latency_ms, finalize_exchange, finalize_unmatched)
