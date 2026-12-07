"""In-process Laya (laya-mlx) local-arm probability assessor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from asago_policy_mapper.assessors._common import (
    collect_request_response_exchanges,
    mark_all,
    run_batched_assessment,
)
from asago_policy_mapper.assessors.noul import decode_noul_answers, unique_id_batches
from asago_policy_mapper.assessors.replay import context_sha256
from asago_policy_mapper.screening import (
    Answer,
    AnswerBatch,
    AssessorMeta,
    DecisionCase,
    NoAnswer,
    ProbabilityAnswer,
    Question,
)

_LAYA_MODEL = "aac6fef/laya-multilingual-mlx"
_LAYA_MAX_BATCH = 16
_LAYA_INSTALL_HINT = (
    "laya-mlx is an ad-hoc, out-of-band install (never in pyproject/uv.lock); "
    "reinstall with: VIRTUAL_ENV=<venv> UV_NO_CONFIG=1 uv pip install laya-mlx"
)
_LAYA_FIELDS_SENT = ("chunk_context", "question", "criterion", "risk_name", "risk_description")


@dataclass(frozen=True)
class LayaModelConfig:
    """Configuration for the local in-process Laya arm."""

    model: str = _LAYA_MODEL
    max_batch: int = _LAYA_MAX_BATCH


class LayaProbabilityAssessor:
    """In-process probability assessor backed by ``laya_mlx`` noul questions."""

    answer_types: frozenset[type[Answer]] = frozenset({ProbabilityAnswer, NoAnswer})
    in_process = True
    fields_sent = _LAYA_FIELDS_SENT

    def __init__(self, config: LayaModelConfig, agent: Any = None):
        try:
            import laya_mlx
        except ImportError as exc:
            raise ImportError(f"{exc}; {_LAYA_INSTALL_HINT}") from exc
        self.config = config
        self.assessor_id = f"laya:{config.model}"
        self.sends_offsite = False
        self.redacts_escaping_exceptions = True
        self.prompt_name = "laya-noul"
        self.meta = AssessorMeta(
            assessor_id=self.assessor_id,
            sends_offsite=False,
            in_process=True,
            endpoint_host=None,
            fields_sent=_LAYA_FIELDS_SENT,
            redacts_escaping_exceptions=True,
        )
        self._agent = agent if agent is not None else laya_mlx.load(config.model)

    def assess(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> AnswerBatch:
        batches = unique_id_batches(cases, self.config.max_batch)
        return run_batched_assessment(
            cases,
            batches,
            lambda batch: self._assess_batch(question, context, batch),
            empty_exchange=lambda: {"requests": [], "responses": []},
            finalize_exchange=collect_request_response_exchanges,
        )

    def _question(self, question: Question, case: DecisionCase) -> dict[str, str]:
        return {
            "type": "noul",
            "instructions": f"{question.criterion} Risk: {case.name} — {case.description}",
        }

    def _assess_batch(
        self, question: Question, context: str, cases: Sequence[DecisionCase]
    ) -> tuple[dict[str, Any], dict[str, Answer], list[str]]:
        questions = {c.risk_id: self._question(question, c) for c in cases}
        request_body = {
            "model": self.config.model,
            "state_sha256": context_sha256(context),
            "state_chars": len(context),
            "summary": True,
            "questions": questions,
        }
        try:
            result = self._agent.predict(context, questions)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            error_record = {"error": "error", "status": None, "detail": str(exc)}
            return (
                {"request": request_body, "response": error_record},
                mark_all(cases, "error", detail=str(exc)),
                [],
            )
        answers, unmatched = decode_noul_answers(result, cases, normalize=_plain_scalar)
        return {"request": request_body, "response": _plain_scalars(result)}, answers, unmatched


def _plain_scalar(value: object) -> object:
    """Coerce numpy scalars to Python builtins at the laya boundary."""
    if isinstance(value, bool):
        return value
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, str):
        try:
            return item()
        except Exception:  # noqa: BLE001
            return value
    return value


def _plain_scalars(value: object) -> object:
    if isinstance(value, dict):
        return {key: _plain_scalars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_scalars(item) for item in value]
    return _plain_scalar(value)
