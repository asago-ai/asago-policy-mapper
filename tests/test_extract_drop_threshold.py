"""Tests for DropThreshold keep/drop rule."""

from __future__ import annotations

import pytest
from fakes import make_cases, p_value

from asago_policy_mapper.screening import (
    AnswerBatch,
    BooleanAnswer,
    DropThreshold,
    NoAnswer,
    ProbabilityAnswer,
)


class _ProbAssessor:
    answer_types = frozenset({ProbabilityAnswer, NoAnswer})


class _BoolOnlyAssessor:
    answer_types = frozenset({BooleanAnswer})


class _NoTypesAssessor:
    pass


class TestDropThresholdValidation:
    @pytest.mark.parametrize("bad_assessor", [_BoolOnlyAssessor(), _NoTypesAssessor()])
    def test_rejects_assessor_without_probability_answer(self, bad_assessor):
        with pytest.raises(TypeError, match="ProbabilityAnswer"):
            DropThreshold(bad_assessor, threshold=0.10)

    @pytest.mark.parametrize("bad_threshold", [True, False, "0.1", None])
    def test_rejects_non_numeric_threshold(self, bad_threshold):
        with pytest.raises(TypeError, match="must be a number"):
            DropThreshold(_ProbAssessor(), threshold=bad_threshold)

    @pytest.mark.parametrize("bad_threshold", [-0.01, 1.01, float("nan"), float("inf"), float("-inf"), 10**400])
    def test_rejects_out_of_range_or_non_finite_threshold(self, bad_threshold):
        with pytest.raises(ValueError, match=r"in \[0, 1\]"):
            DropThreshold(_ProbAssessor(), threshold=bad_threshold)

    @pytest.mark.parametrize("threshold", [0, 0.0, 0.10, 0.105, 1, 1.0])
    def test_accepts_valid_thresholds(self, threshold):
        rule = DropThreshold(_ProbAssessor(), threshold=threshold)
        assert rule.rule_id == "drop-threshold/1"
        assert rule.threshold == threshold


class TestDropThresholdDecisions:
    @pytest.mark.parametrize(
        ("threshold", "answers", "expected_keep", "expected_reason"),
        [
            (0.10, (p_value(0.05),), False, "p<=0.10"),
            (0.10, (p_value(0.10),), False, "p<=0.10"),
            (0.105, (p_value(0.105),), False, "p<=0.105"),
            (0.10, (p_value(0.11),), True, "p=0.11"),
            (0.10, (p_value(0.02), p_value(0.08)), False, "p<=0.10"),
            (0.10, (p_value(0.02), p_value(0.50)), True, "p=0.5"),
            (0.10, (p_value(0.50), p_value(0.02)), True, "p=0.5"),
            (0.10, (), True, "no_answer:missing"),
            (0.10, (NoAnswer("timeout"),), True, "no_answer:timeout"),
            (0.10, (NoAnswer("error", "500"),), True, "no_answer:error"),
            (0.10, (p_value(0.01), NoAnswer("invalid")), True, "no_answer:invalid"),
            (0.10, (BooleanAnswer(False),), True, "no_answer:unsupported"),
            (0.10, (p_value(0.01), BooleanAnswer(True)), True, "no_answer:unsupported"),
            (0.10, (p_value(float("nan")),), True, "no_answer:invalid"),
            (0.10, (p_value(0.01), p_value(float("nan"))), True, "no_answer:invalid"),
            (0.10, (p_value(float("nan")), p_value(0.99)), True, "no_answer:invalid"),
        ],
    )
    def test_decide_cases(self, threshold, answers, expected_keep, expected_reason):
        rule = DropThreshold(_ProbAssessor(), threshold=threshold)
        batch = AnswerBatch(answers={"R-1": answers}, unmatched_ids=(), latency_ms=1.0, exchange=None)
        (decision,) = rule.decide(make_cases("R-1"), batch)
        assert (decision.keep, decision.reason) == (expected_keep, expected_reason)

    def test_absent_risk_id_fails_open_as_missing(self):
        rule = DropThreshold(_ProbAssessor(), threshold=0.10)
        batch = AnswerBatch(answers={}, unmatched_ids=(), latency_ms=1.0, exchange=None)
        (decision,) = rule.decide(make_cases("R-MISSING"), batch)
        assert (decision.keep, decision.reason) == (True, "no_answer:missing")
