"""Replay assessor serving stored prefilter answers from JSONL for offline evaluation."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from asago_policy_mapper.assessors._common import as_float
from asago_policy_mapper.screening import (
    Answer,
    AnswerBatch,
    AssessorMeta,
    DecisionCase,
    NoAnswer,
    ProbabilityAnswer,
    Question,
)


def context_sha256(context: str) -> str:
    """Hash a context string to the key stored answers use."""
    return hashlib.sha256(context.encode()).hexdigest()


_MAX_LATENCY_MS = 1e12


_UNAVAILABLE_REASONS = frozenset({"missing", "invalid", "timeout", "error"})


def _parse_latency_ms(raw: dict) -> float | None:
    latency = raw.get("latency_ms")
    if isinstance(latency, (int, float)) and not isinstance(latency, bool) and 0 <= latency <= _MAX_LATENCY_MS:
        return float(latency)
    return None


def _parse_row_answer(raw: dict) -> Answer | None:
    if "unavailable" in raw:
        reason = raw.get("unavailable")
        if reason in _UNAVAILABLE_REASONS:
            detail = raw.get("detail")
            return NoAnswer(reason, detail if isinstance(detail, str) else "")
        return None
    p = as_float(raw.get("p"))
    return ProbabilityAnswer(p) if p is not None else None


def _parse_row(raw: object) -> tuple[str, str, Answer, float | None] | None:
    if not isinstance(raw, dict):
        return None
    key, risk_id = raw.get("context_sha256"), raw.get("risk_id")
    if not isinstance(key, str) or not isinstance(risk_id, str):
        return None
    answer = _parse_row_answer(raw)
    if answer is None:
        return None
    return key, risk_id, answer, _parse_latency_ms(raw)


def _parse_jsonl_line(line: str) -> tuple[str, str, Answer, float | None] | None:
    try:
        raw = json.loads(line)
    except ValueError:
        return None
    return _parse_row(raw)


class ReplayAssessor:
    """Offline ``Assessor`` that serves stored answers from a JSONL file."""

    answer_types: frozenset[type[Answer]] = frozenset({ProbabilityAnswer, NoAnswer})

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.assessor_id = f"replay:{self.path.name}"
        self.sends_offsite = False
        self.prompt_name = "replay"
        self.meta = AssessorMeta(
            assessor_id=self.assessor_id,
            sends_offsite=False,
            in_process=True,
            endpoint_host=None,
            fields_sent=(),
            redacts_escaping_exceptions=False,
        )
        self.malformed_lines = 0
        self._latencies: dict[tuple[str, str], float] = {}
        self._answers = self._load()

    @property
    def recorded_latencies(self) -> bool:
        """Whether any loaded row carries recorded latency."""
        return bool(self._latencies)

    def assess(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> AnswerBatch:
        t0 = time.perf_counter()
        key = context_sha256(context)
        answers: dict[str, tuple[Answer, ...]] = {
            case.risk_id: tuple(self._answers.get((key, case.risk_id), ())) or (NoAnswer("missing"),) for case in cases
        }
        recorded = [self._latencies[(key, case.risk_id)] for case in cases if (key, case.risk_id) in self._latencies]
        latency_ms = max(recorded) if recorded else (time.perf_counter() - t0) * 1000
        return AnswerBatch(
            answers=answers,
            unmatched_ids=(),
            latency_ms=latency_ms,
            exchange=None,
            latency_recorded=bool(recorded),
        )

    def _load(self) -> dict[tuple[str, str], list[Answer]]:
        rows: dict[tuple[str, str], list[Answer]] = {}
        if not self.path.exists():
            raise FileNotFoundError(f"answers file not found: {self.path}")
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                parsed = _parse_jsonl_line(stripped)
                if parsed is None:
                    self.malformed_lines += 1
                    continue
                self._record_row(rows, parsed)
        if not rows:
            raise ValueError(f"answers file has no usable rows: {self.path}")
        if self.malformed_lines:
            print(f"Warning: {self.malformed_lines} malformed line(s) skipped in {self.path}", file=sys.stderr)
        return rows

    def _record_row(
        self,
        rows: dict[tuple[str, str], list[Answer]],
        parsed: tuple[str, str, Answer, float | None],
    ) -> None:
        key, risk_id, answer, recorded_ms = parsed
        rows.setdefault((key, risk_id), []).append(answer)
        if recorded_ms is not None:
            self._latencies[(key, risk_id)] = max(self._latencies.get((key, risk_id), recorded_ms), recorded_ms)
