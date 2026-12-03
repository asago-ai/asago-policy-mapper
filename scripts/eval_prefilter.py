#!/usr/bin/env python3
"""Evaluate the prefilter threshold offline on saved fixtures using ReplayAssessor + DropThreshold.

Usage:
    python scripts/eval_prefilter.py <fixtures.jsonl> <answers.jsonl> [--report FILE] [--max-recall-loss F]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from asago_policy_mapper.assessors.replay import ReplayAssessor
from asago_policy_mapper.screening import (
    GROUNDING_LIKELIHOOD_QUESTION_V1,
    AnswerBatch,
    DecisionCase,
    DropThreshold,
    ProbabilityAnswer,
)

TUNING_POLICIES = frozenset(
    {
        "amadeus",
        "aus-gov",
        "cisco-supplier",
        "dhs-gov",
        "ebay",
        "firstsource",
        "gray",
        "icrc",
        "leicestershire_police",
        "llvm",
        "lse-marking",
        "npcc",
        "prosus",
        "sap",
    }
)

HELD_OUT_POLICIES = frozenset(
    {
        "ars",
        "camden-borough-work",
        "eu-com",
        "fs-isac",
        "guy-nhs",
        "lenovo",
        "lse-legreg",
        "new-york-state",
        "ovic",
        "penn",
        "rdash-nhs",
        "st-johns",
        "vps",
    }
)

SWEEP_THRESHOLDS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)


class _ProbabilityMarker:
    answer_types = frozenset({ProbabilityAnswer})


_AssessedRow = tuple[dict, list[DecisionCase], AnswerBatch]


def split_rows(rows: list[dict], tuning: frozenset[str], held_out: frozenset[str]) -> tuple[list[dict], list[dict]]:
    """Partition fixture rows by their policy's split; unknown policies land in neither."""
    tune = [r for r in rows if r["policy"] in tuning]
    hold = [r for r in rows if r["policy"] in held_out]
    return tune, hold


def _assess_rows(rows: list[dict], assessor: ReplayAssessor) -> list[_AssessedRow]:
    """Assess every fixture row through the assessor's public API."""
    assessed: list[_AssessedRow] = []
    for row in rows:
        cases = [
            DecisionCase(risk_id=c["risk_id"], name=c["name"], description=c["description"]) for c in row["candidates"]
        ]
        batch = assessor.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, row["context"], cases)
        assessed.append((row, cases, batch))
    return assessed


def threshold_metrics(rows: list[_AssessedRow], threshold: float, assessor=None) -> dict:
    """Measure one threshold over assessed fixture rows using ``DropThreshold`` directly."""
    rule = DropThreshold(assessor if assessor is not None else _ProbabilityMarker(), threshold)
    candidates = 0
    dropped = 0
    grounded_total = 0
    grounded_dropped = 0
    bypassed = 0
    for row, cases, batch in rows:
        grounded = set(row["grounded_ids"])
        for decision in rule.decide(cases, batch):
            candidates += 1
            if decision.risk_id in grounded:
                grounded_total += 1
            if decision.keep:
                if decision.reason.startswith("no_answer:"):
                    bypassed += 1
            else:
                dropped += 1
                if decision.risk_id in grounded:
                    grounded_dropped += 1
    return {
        "threshold": threshold,
        "candidates": candidates,
        "dropped": dropped,
        "drop_rate": dropped / candidates if candidates else 0.0,
        "grounded_total": grounded_total,
        "grounded_dropped": grounded_dropped,
        "recall_loss": grounded_dropped / grounded_total if grounded_total else 0.0,
        "bypassed": bypassed,
        "bypass_rate": bypassed / candidates if candidates else 0.0,
    }


def percentile(values: list[float], fraction: float) -> float:
    """The nearest-rank percentile of a list; 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(fraction * len(ordered))))
    return ordered[rank - 1]


def choose_threshold(sweep: list[dict], max_recall_loss: float | None = None) -> dict:
    """Pick the threshold with least recall loss (or most drops within ``max_recall_loss``)."""
    if max_recall_loss is not None:
        within = [m for m in sweep if m["recall_loss"] <= max_recall_loss]
        if within:
            return min(within, key=lambda m: (-m["dropped"], m["threshold"]))
    return min(sweep, key=lambda m: (m["recall_loss"], -m["dropped"], m["threshold"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the prefilter threshold offline",
        epilog=(
            "Threshold choice: least recall loss on the tuning split, then most "
            "drops, then the smallest threshold. With --max-recall-loss, the most "
            "aggressive threshold whose recall loss stays within the budget."
        ),
    )
    parser.add_argument("fixtures", type=Path, help="fixtures JSONL from build_prefilter_fixtures.py")
    parser.add_argument("answers", type=Path, help="answers JSONL keyed by (context_sha256, risk_id)")
    parser.add_argument("--report", type=Path, default=None, help="write the JSON report here (default: stdout only)")
    parser.add_argument(
        "--max-recall-loss",
        type=float,
        default=None,
        help="recall-loss budget for the chosen threshold (default: none; pick least recall loss)",
    )
    args = parser.parse_args(argv)
    if args.max_recall_loss is not None and (math.isnan(args.max_recall_loss) or args.max_recall_loss < 0):
        parser.error(f"--max-recall-loss must be a non-negative number; got {args.max_recall_loss!r}")

    rows = [json.loads(line) for line in args.fixtures.read_text().splitlines() if line.strip()]
    try:
        assessor = ReplayAssessor(args.answers)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    tuning, held_out = split_rows(rows, TUNING_POLICIES, HELD_OUT_POLICIES)
    if not tuning or not held_out:
        print("Error: both splits must be non-empty; check the policy lists", file=sys.stderr)
        return 1

    tuning_assessed = _assess_rows(tuning, assessor)
    held_assessed = _assess_rows(held_out, assessor)
    sweep = [threshold_metrics(tuning_assessed, t, assessor=assessor) for t in SWEEP_THRESHOLDS]
    chosen = choose_threshold(sweep, args.max_recall_loss)
    held_metrics = threshold_metrics(held_assessed, chosen["threshold"], assessor=assessor)
    latencies = [batch.latency_ms for _row, _cases, batch in held_assessed if batch.latency_recorded]
    held_metrics["latency_p50_ms"] = percentile(latencies, 0.5) if latencies else None
    held_metrics["latency_p95_ms"] = percentile(latencies, 0.95) if latencies else None
    held_metrics["latency_recorded"] = bool(latencies)

    report = {
        "tuning_policies": sorted(TUNING_POLICIES),
        "held_out_policies": sorted(HELD_OUT_POLICIES),
        "max_recall_loss": args.max_recall_loss,
        "sweep": sweep,
        "chosen_threshold": chosen["threshold"],
        "held_out": held_metrics,
    }
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
