"""Decision seam: versioned questions, assessors, and keep/drop rules."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class Question:
    """Versioned decision question put to an assessor."""

    question_id: str
    version: str
    criterion: str


RELEVANCE_QUESTION_V1 = Question(
    question_id="risk-relevance",
    version="1",
    criterion=(
        "A risk is relevant to a policy passage when the passage directly names "
        "the risk or its specific technical concept, describes its mitigation, "
        "management or oversight, or establishes a governance framework that "
        "inherently covers it."
    ),
)


@dataclass(frozen=True)
class DecisionCase:
    """One risk put to an assessor; ``is_variant_parent`` marks collapsed ``---`` parents."""

    risk_id: str
    name: str
    description: str
    is_variant_parent: bool = False


@dataclass(frozen=True)
class BooleanAnswer:
    """A yes/no answer with an optional rationale."""

    holds: bool
    rationale: str | None = None


@dataclass(frozen=True)
class ProbabilityAnswer:
    """A probability answer for the yes/no question."""

    probability: float


@dataclass(frozen=True)
class NoAnswer:
    """The assessor could not answer; ``detail`` explains why."""

    reason: Literal["missing", "invalid", "timeout", "error"]
    detail: str = ""


Answer = BooleanAnswer | ProbabilityAnswer | NoAnswer


@dataclass(frozen=True)
class AssessorMeta:
    """Static operational metadata exposed by an assessor."""

    assessor_id: str
    sends_offsite: bool
    in_process: bool = False
    endpoint_host: str | None = None
    fields_sent: tuple[str, ...] = ("chunk_context", "risk_name", "risk_description")
    redacts_escaping_exceptions: bool = False


@dataclass(frozen=True)
class AnswerBatch:
    """Raw assessor answers for one batch of cases.

    Shallowly frozen single-owner value: the assessor redacts credentials at
    construction and downstream consumers treat ``answers`` and ``exchange``
    (plain JSON-able data) as read-only.
    """

    answers: dict[str, tuple[Answer, ...]]
    unmatched_ids: tuple[str, ...]
    latency_ms: float
    exchange: dict | None


class Assessor(Protocol):
    """Answers a ``Question`` for a batch of cases."""

    @property
    def assessor_id(self) -> str: ...

    @property
    def answer_types(self) -> AbstractSet[type[Answer]]: ...

    @property
    def sends_offsite(self) -> bool: ...

    @property
    def prompt_name(self) -> str: ...

    @property
    def meta(self) -> AssessorMeta: ...

    def assess(self, question: Question, context: str, cases: Sequence[DecisionCase]) -> AnswerBatch: ...


class Rule(Protocol):
    """Reduces an ``AnswerBatch`` into keep/drop decisions."""

    @property
    def rule_id(self) -> str: ...

    def decide(self, cases: Sequence[DecisionCase], batch: AnswerBatch) -> list[Decision]: ...


@dataclass(frozen=True)
class Decision:
    """Keep or drop verdict for one risk id, with the rule's reason."""

    risk_id: str
    keep: bool
    reason: str


class Keep:
    """Rule ``keep/1``: keep a case when any answer is a ``BooleanAnswer`` that holds."""

    rule_id: str = "keep/1"

    def decide(self, cases: Sequence[DecisionCase], batch: AnswerBatch) -> list[Decision]:
        return [self._decide_case(case, batch.answers.get(case.risk_id, ())) for case in cases]

    def _decide_case(self, case: DecisionCase, answers: tuple[Answer, ...]) -> Decision:
        if any(isinstance(a, BooleanAnswer) and a.holds for a in answers):
            return Decision(case.risk_id, True, "yes")
        if not answers:
            return Decision(case.risk_id, False, "missing")
        return Decision(case.risk_id, False, self._drop_reason(answers[0]))

    @staticmethod
    def _drop_reason(answer: Answer) -> str:
        if isinstance(answer, BooleanAnswer):
            return "no"
        if isinstance(answer, NoAnswer):
            return f"no_answer:{answer.reason}"
        return f"probability:{answer.probability!r}"


def answer_payloads(answers: Sequence[Answer]) -> list[dict]:
    """Serialize answers with stable ``kind`` strings, keeping duplicates raw."""
    return [_answer_payload(a) for a in answers]


def _answer_payload(answer: Answer) -> dict:
    if isinstance(answer, BooleanAnswer):
        return {"kind": "boolean", "holds": answer.holds, "rationale": answer.rationale}
    if isinstance(answer, ProbabilityAnswer):
        return {"kind": "probability", "probability": answer.probability}
    return {"kind": "no_answer", "reason": answer.reason, "detail": answer.detail}
