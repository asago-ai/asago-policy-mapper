"""Tests for the prefilter evaluation script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import fixture_row, load_script_or_skip, write_jsonl

SCRIPT = load_script_or_skip("eval_prefilter.py")

from asago_policy_mapper.assessors.replay import ReplayAssessor, context_sha256  # noqa: E402
from asago_policy_mapper.screening import AnswerBatch, DecisionCase, NoAnswer, ProbabilityAnswer  # noqa: E402
from scripts.eval_prefilter import (  # noqa: E402
    HELD_OUT_POLICIES as SCRIPT_HELD_OUT,
)
from scripts.eval_prefilter import (  # noqa: E402
    TUNING_POLICIES as SCRIPT_TUNING,
)
from scripts.eval_prefilter import (  # noqa: E402
    _assess_rows,
    choose_threshold,
    main,
    percentile,
    split_rows,
    threshold_metrics,
)

TUNING_POLICIES = {"tune-a", "tune-b"}
HELD_OUT_POLICIES = {"hold-a", "hold-b"}

BATTERY_POLICIES = set(
    "amadeus ars aus-gov camden-borough-work cisco-supplier dhs-gov ebay eu-com firstsource fs-isac "
    "gray guy-nhs icrc leicestershire_police lenovo llvm lse-legreg lse-marking new-york-state "
    "npcc ovic penn prosus rdash-nhs sap st-johns vps".split()
)


def _outcome_rows(context: str, entries: list[tuple[str, float]]) -> list[dict]:
    return [{"context_sha256": context_sha256(context), "risk_id": rid, "p": p} for rid, p in entries]


def _assessed_entry(row: dict, answers: dict) -> tuple:
    cases = [
        DecisionCase(risk_id=c["risk_id"], name=c["name"], description=c["description"]) for c in row["candidates"]
    ]
    return (row, cases, AnswerBatch(answers=answers, unmatched_ids=(), latency_ms=0.0, exchange=None))


def _write_split(tmp_path: Path, fixture_rows: list[dict], outcome_rows: list[dict] | None) -> tuple[Path, Path]:
    fixtures = write_jsonl(tmp_path / "fixtures.jsonl", fixture_rows)
    outcomes = tmp_path / "outcomes.jsonl"
    if outcome_rows is not None:
        write_jsonl(outcomes, outcome_rows)
    return fixtures, outcomes


def _run_eval(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_split_lists_are_disjoint_and_fixed():
    assert SCRIPT_TUNING & SCRIPT_HELD_OUT == set()
    assert SCRIPT_TUNING | SCRIPT_HELD_OUT == BATTERY_POLICIES


def test_split_assignment():
    rows = [
        fixture_row("tune-a", "c0", ["R-1"]),
        fixture_row("hold-a", "c1", ["R-2"]),
        fixture_row("unknown", "c2", ["R-3"]),
    ]
    tuning, held_out = split_rows(rows, TUNING_POLICIES, HELD_OUT_POLICIES)
    assert [r["policy"] for r in tuning] == ["tune-a"]
    assert [r["policy"] for r in held_out] == ["hold-a"]


def test_threshold_metrics():
    row = fixture_row("p", "ctx", ["R-1", "R-2", "R-3"], ["R-3"])
    assessed = [
        _assessed_entry(
            row,
            {
                "R-1": (ProbabilityAnswer(0.02),),
                "R-2": (ProbabilityAnswer(0.90),),
                "R-3": (ProbabilityAnswer(0.05),),
            },
        )
    ]
    metrics = threshold_metrics(assessed, threshold=0.10)
    assert metrics["candidates"] == 3
    assert metrics["dropped"] == 2
    assert metrics["drop_rate"] == 2 / 3
    assert metrics["grounded_total"] == 1
    assert metrics["grounded_dropped"] == 1
    assert metrics["recall_loss"] == 1.0
    assert metrics["bypassed"] == 0


@pytest.mark.parametrize(
    ("answers", "grounded"),
    [
        pytest.param({"R-1": (NoAnswer("timeout"),)}, ["R-1"], id="no-answer-timeout"),
        pytest.param({}, [], id="absent-outcome"),
    ],
)
def test_threshold_metrics_bypass(answers, grounded):
    row = fixture_row("p", "ctx", ["R-1"], grounded)
    metrics = threshold_metrics([_assessed_entry(row, answers)], threshold=0.10)
    assert metrics["dropped"] == 0
    assert metrics["bypassed"] == 1
    assert metrics["bypass_rate"] == 1.0
    assert metrics["recall_loss"] == 0.0


def test_latency_percentiles():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    assert percentile([], 0.5) == 0.0
    assert percentile([5.0], 0.5) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.5) == 3.0
    assert percentile([float(i) for i in range(1, 31)], 0.95) == 29.0


def test_threshold_metrics_reduces_through_drop_threshold():
    row = fixture_row("p", "ctx", ["R-1", "R-2", "R-3", "R-4"], ["R-2"])
    entry = _assessed_entry(
        row,
        {
            "R-1": (ProbabilityAnswer(0.90), ProbabilityAnswer(0.02)),
            "R-2": (ProbabilityAnswer(0.02), ProbabilityAnswer(0.03)),
            "R-3": (ProbabilityAnswer(0.5), NoAnswer("timeout")),
            "R-4": (ProbabilityAnswer(0.01), ProbabilityAnswer(float("nan"))),
        },
    )
    metrics = threshold_metrics([entry], threshold=0.10)
    assert metrics["candidates"] == 4
    assert metrics["dropped"] == 1
    assert metrics["grounded_dropped"] == 1
    assert metrics["bypassed"] == 2


def test_duplicate_probabilities_use_max_not_last(tmp_path):
    rows = [fixture_row("p", "ctx", ["R-1"], ["R-1"])]
    outcomes_file = write_jsonl(
        tmp_path / "outcomes.jsonl",
        [
            {"context_sha256": context_sha256("ctx"), "risk_id": "R-1", "p": 0.90},
            {"context_sha256": context_sha256("ctx"), "risk_id": "R-1", "p": 0.02},
        ],
    )
    metrics = threshold_metrics(_assess_rows(rows, ReplayAssessor(outcomes_file)), threshold=0.10)
    assert (metrics["dropped"], metrics["recall_loss"], metrics["bypassed"]) == (0, 0.0, 0)


@pytest.mark.parametrize(
    ("sweep", "budget", "expected"),
    [
        pytest.param(
            [
                {"threshold": 0.05, "recall_loss": 0.1, "dropped": 10},
                {"threshold": 0.10, "recall_loss": 0.0, "dropped": 8},
                {"threshold": 0.20, "recall_loss": 0.0, "dropped": 12},
                {"threshold": 0.30, "recall_loss": 0.05, "dropped": 20},
            ],
            None,
            0.20,
            id="zero-loss-max-drops",
        ),
        pytest.param(
            [
                {"threshold": 0.30, "recall_loss": 0.0, "dropped": 5},
                {"threshold": 0.10, "recall_loss": 0.0, "dropped": 5},
                {"threshold": 0.20, "recall_loss": 0.0, "dropped": 5},
            ],
            None,
            0.10,
            id="tie-breaks-by-smallest",
        ),
        pytest.param(
            [
                {"threshold": 0.05, "recall_loss": 0.0, "dropped": 8},
                {"threshold": 0.10, "recall_loss": 0.01, "dropped": 12},
                {"threshold": 0.20, "recall_loss": 0.02, "dropped": 20},
                {"threshold": 0.30, "recall_loss": 0.5, "dropped": 30},
            ],
            0.01,
            0.10,
            id="budget-0.01",
        ),
        pytest.param(
            [
                {"threshold": 0.05, "recall_loss": 0.0, "dropped": 8},
                {"threshold": 0.10, "recall_loss": 0.01, "dropped": 12},
                {"threshold": 0.20, "recall_loss": 0.02, "dropped": 20},
            ],
            0.0,
            0.05,
            id="budget-0.0-fallback",
        ),
        pytest.param(
            [
                {"threshold": 0.05, "recall_loss": 0.0, "dropped": 8},
                {"threshold": 0.10, "recall_loss": 0.01, "dropped": 12},
                {"threshold": 0.20, "recall_loss": 0.02, "dropped": 20},
            ],
            0.02,
            0.20,
            id="budget-0.02",
        ),
    ],
)
def test_choose_threshold(sweep, budget, expected):
    best = choose_threshold(sweep) if budget is None else choose_threshold(sweep, max_recall_loss=budget)
    assert best["threshold"] == expected


def test_eval_script_runs_end_to_end(tmp_path):
    tune_policy, hold_policy = sorted(SCRIPT_TUNING)[0], sorted(SCRIPT_HELD_OUT)[0]
    fixtures, outcomes = _write_split(
        tmp_path,
        [
            fixture_row(tune_policy, "ctx-ta-0", ["R-1", "R-2", "R-3"], ["R-3"]),
            fixture_row(hold_policy, "ctx-ha-0", ["R-6", "R-7"], ["R-6"]),
            fixture_row(hold_policy, "ctx-hb-0", ["R-8"], ["R-8"], chunk_index=1),
        ],
        [
            *_outcome_rows("ctx-ta-0", [("R-1", 0.02), ("R-2", 0.90), ("R-3", 0.05)]),
            *_outcome_rows("ctx-ha-0", [("R-6", 0.95), ("R-7", 0.01)]),
            *_outcome_rows("ctx-hb-0", [("R-8", 0.04)]),
        ],
    )
    report = tmp_path / "report.json"
    completed = _run_eval(str(fixtures), str(outcomes), "--report", str(report))

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(report.read_text())
    assert payload["chosen_threshold"] == 0.02
    held = payload["held_out"]
    assert {"drop_rate", "recall_loss", "bypass_rate", "latency_p50_ms", "latency_p95_ms"} <= set(held)
    assert held["candidates"] == 3
    assert held["dropped"] == 1
    assert held["grounded_dropped"] == 0
    assert held["recall_loss"] == 0.0
    assert held["drop_rate"] == 1 / 3
    assert held["latency_recorded"] is False
    assert held["latency_p50_ms"] is None
    assert held["latency_p95_ms"] is None


@pytest.mark.parametrize(
    ("include_hold", "outcome_rows", "extra_args", "expected_msg"),
    [
        pytest.param(
            False, _outcome_rows("ctx-t", [("R-1", 0.5)]), (), "both splits must be non-empty", id="empty-split"
        ),
        pytest.param(True, None, (), "answers file not found", id="missing-answers"),
        pytest.param(True, [], (), "no usable rows", id="empty-answers"),
        pytest.param(
            True,
            _outcome_rows("ctx-t", [("R-1", 0.5)]),
            ("--max-recall-loss", "-0.5"),
            "must be a non-negative number",
            id="neg-budget",
        ),
        pytest.param(
            True,
            _outcome_rows("ctx-t", [("R-1", 0.5)]),
            ("--max-recall-loss", "nan"),
            "must be a non-negative number",
            id="nan-budget",
        ),
    ],
)
def test_eval_script_cli_errors(tmp_path, include_hold, outcome_rows, extra_args, expected_msg):
    tune_policy, hold_policy = sorted(SCRIPT_TUNING)[0], sorted(SCRIPT_HELD_OUT)[0]
    rows = [fixture_row(tune_policy, "ctx-t", ["R-1"])]
    if include_hold:
        rows.append(fixture_row(hold_policy, "ctx-h", ["R-2"]))
    fixtures, outcomes = _write_split(tmp_path, rows, outcome_rows)
    completed = _run_eval(str(fixtures), str(outcomes), *extra_args)
    assert completed.returncode != 0
    assert expected_msg in completed.stderr


def test_eval_main_in_process(tmp_path, capsys):
    tune_policy, hold_policy = sorted(SCRIPT_TUNING)[0], sorted(SCRIPT_HELD_OUT)[0]
    fixtures, outcomes = _write_split(
        tmp_path,
        [
            fixture_row(tune_policy, "ctx-t", ["R-1", "R-2"], ["R-1"]),
            fixture_row(hold_policy, "ctx-h", ["R-3"]),
        ],
        [
            *_outcome_rows("ctx-t", [("R-1", 0.90), ("R-2", 0.02)]),
            *_outcome_rows("ctx-h", [("R-3", 0.50)]),
        ],
    )
    report = tmp_path / "report.json"
    assert main([str(fixtures), str(outcomes), "--report", str(report)]) == 0
    payload = json.loads(report.read_text())
    assert len(payload["sweep"]) >= 1
    assert payload["chosen_threshold"] in {m["threshold"] for m in payload["sweep"]}
    held = payload["held_out"]
    assert held["candidates"] == 1
    assert held["latency_p50_ms"] is None
    assert held["latency_p95_ms"] is None
    assert held["latency_recorded"] is False
    assert "chosen_threshold" in capsys.readouterr().out
