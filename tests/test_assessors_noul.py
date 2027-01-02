"""Parametrized unit tests for pure Noul batching and answer decoding."""

from __future__ import annotations

import pytest

from asago_policy_mapper.assessors.noul import decode_noul_answers, noul_probability, unique_id_batches
from asago_policy_mapper.screening import NoAnswer, ProbabilityAnswer
from tests.fakes import make_cases


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"type": "noul", "noul": 0.0}, 0.0),
        ({"type": "noul", "noul": 0.75}, 0.75),
        ({"type": "noul", "noul": 1.0}, 1.0),
        ({"type": "noul", "noul": 1}, 1.0),
        ({"type": "noul", "noul": 1.5}, None),
        ({"type": "noul", "noul": -0.1}, None),
        ({"type": "noul", "noul": float("nan")}, None),
        ({"type": "noul", "noul": float("inf")}, None),
        ({"type": "noul", "noul": True}, None),
        ({"type": "noul", "noul": "high"}, None),
        ({"type": "noul", "noul": None}, None),
        ({"type": "noul", "noul": [1, 2]}, None),
        ({"type": "noul"}, None),
        ({"noul": 0.5}, None),
        ({"type": "bool", "noul": 0.5}, None),
        (5, None),
        ("noul", None),
        ([1, 2, 3], None),
        (None, None),
    ],
)
def test_noul_probability_table(raw, expected):
    assert noul_probability(raw) == expected


def test_noul_probability_normalize_hook():
    class _Scalar:
        def item(self):
            return 0.42

    assert (
        noul_probability({"type": "noul", "noul": _Scalar()}, normalize=lambda v: v.item() if hasattr(v, "item") else v)
        == 0.42
    )


@pytest.mark.parametrize(
    ("payload", "expected_reason", "expected_detail"),
    [
        ("not-a-dict", "error", ""),
        ([], "error", ""),
        ({}, "missing", ""),
        ({"answers": None}, "missing", ""),
        ({"answers": "bad"}, "invalid", ""),
        ({"answers": [0.5]}, "invalid", ""),
        ({"error": "boom"}, "error", "err:boom"),
        ({"answers": None, "error": "boom"}, "error", "err:boom"),
        ({"answers": "bad", "error": "boom"}, "invalid", ""),
    ],
)
def test_decode_noul_answers_edge_payloads(payload, expected_reason, expected_detail):
    cases = make_cases("R-1", "R-2")
    answers, unmatched = decode_noul_answers(payload, cases, error_detail=lambda e: f"err:{e}")
    assert unmatched == []
    assert answers == {
        "R-1": NoAnswer(expected_reason, expected_detail),
        "R-2": NoAnswer(expected_reason, expected_detail),
    }


def test_decode_noul_answers_error_key_without_formatter_returns_missing():
    answers, unmatched = decode_noul_answers({"error": "boom"}, make_cases("R-1"))
    assert unmatched == []
    assert answers == {"R-1": NoAnswer("missing")}


def test_decode_noul_answers_partial_invalid_and_unmatched():
    cases = make_cases("R-1", "R-2", "R-3")
    payload = {
        "answers": {
            "EXTRA": {"type": "noul", "noul": 0.9},
            "R-1": {"type": "noul", "noul": 0.8},
            "R-2": {"type": "noul", "noul": 2.0},
        }
    }
    answers, unmatched = decode_noul_answers(payload, cases)
    assert unmatched == ["EXTRA"]
    assert answers == {
        "R-1": ProbabilityAnswer(0.8),
        "R-2": NoAnswer("invalid"),
        "R-3": NoAnswer("missing"),
    }


@pytest.mark.parametrize("max_batch", [0, -5, 1])
def test_unique_id_batches_clamps_min_batch_to_one(max_batch):
    cases = make_cases("R-1", "R-2", "R-3")
    batches = unique_id_batches(cases, max_batch)
    assert [[c.risk_id for c in b] for b in batches] == [["R-1"], ["R-2"], ["R-3"]]


def test_unique_id_batches_splits_duplicates_and_preserves_order():
    cases = make_cases("R-1", "R-2", "R-1", "R-3", "R-4")
    batches = unique_id_batches(cases, max_batch=3)
    assert [[c.risk_id for c in b] for b in batches] == [["R-1", "R-2"], ["R-1", "R-3", "R-4"]]
