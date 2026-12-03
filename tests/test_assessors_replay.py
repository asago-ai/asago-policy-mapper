"""Tests for the replay assessor that serves stored outcomes from a file."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fakes import FakeClock, make_cases, write_jsonl

from asago_policy_mapper.assessors.replay import ReplayAssessor, context_sha256
from asago_policy_mapper.screening import NoAnswer, ProbabilityAnswer, Question

QUESTION = Question(question_id="risk-relevance", version="1", criterion="Is the risk relevant?")


def _replay(tmp_path, rows, *rids: str, context: str = "ctx", ensure_ascii: bool = True):
    path = write_jsonl(tmp_path / "outcomes.jsonl", rows, ensure_ascii=ensure_ascii)
    assessor = ReplayAssessor(path)
    return assessor, assessor.assess(QUESTION, context, make_cases(*rids))


@pytest.mark.parametrize(
    ("context", "rows", "rids", "expected"),
    [
        pytest.param(
            "chunk context text",
            [
                {"context_sha256": context_sha256("chunk context text"), "risk_id": "R-001", "p": 0.42},
                {"context_sha256": context_sha256("chunk context text"), "risk_id": "R-002", "p": 0.9},
            ],
            ("R-001", "R-002"),
            {"R-001": (ProbabilityAnswer(0.42),), "R-002": (ProbabilityAnswer(0.9),)},
            id="probability-roundtrip",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "unavailable": "timeout"},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-002", "unavailable": "invalid"},
                {
                    "context_sha256": context_sha256("ctx"),
                    "risk_id": "R-003",
                    "unavailable": "error",
                    "detail": "HTTP 503",
                },
            ],
            ("R-001", "R-002", "R-003"),
            {
                "R-001": (NoAnswer("timeout"),),
                "R-002": (NoAnswer("invalid"),),
                "R-003": (NoAnswer("error", "HTTP 503"),),
            },
            id="unavailable-and-detail",
        ),
        pytest.param(
            "this context",
            [{"context_sha256": context_sha256("other"), "risk_id": "R-001", "p": 0.5}],
            ("R-001",),
            {"R-001": (NoAnswer("missing"),)},
            id="unknown-key-missing",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "p": 0.5},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "p": 0.5},
            ],
            ("R-001",),
            {"R-001": (ProbabilityAnswer(0.5), ProbabilityAnswer(0.5))},
            id="duplicate-rows-preserved",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "unavailable": "missing"},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "p": 0.5},
            ],
            ("R-001",),
            {"R-001": (NoAnswer("missing"), ProbabilityAnswer(0.5))},
            id="missing-row-not-droppable",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "p": 0},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-002", "p": 1},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-003", "p": 0.0},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-004", "p": 1.0},
            ],
            ("R-001", "R-002", "R-003", "R-004"),
            {
                "R-001": (ProbabilityAnswer(0.0),),
                "R-002": (ProbabilityAnswer(1.0),),
                "R-003": (ProbabilityAnswer(0.0),),
                "R-004": (ProbabilityAnswer(1.0),),
            },
            id="boundary-p-values",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "unavailable": "kaput", "p": 0.9},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-002", "unavailable": 42, "p": 0.9},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-003", "unavailable": None, "p": 0.9},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-004", "p": 0.5},
            ],
            ("R-001", "R-002", "R-003"),
            {"R-001": (NoAnswer("missing"),), "R-002": (NoAnswer("missing"),), "R-003": (NoAnswer("missing"),)},
            id="unavailable-never-falls-through-to-p",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "unavailable": "missing", "p": 0.9},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-002", "unavailable": "invalid", "p": 0.9},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-003", "unavailable": "timeout", "p": 0.9},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-004", "unavailable": "error", "p": 0.9},
            ],
            ("R-001", "R-002", "R-003", "R-004"),
            {
                "R-001": (NoAnswer("missing"),),
                "R-002": (NoAnswer("invalid"),),
                "R-003": (NoAnswer("timeout"),),
                "R-004": (NoAnswer("error"),),
            },
            id="unavailable-reasons-exact",
        ),
        pytest.param(
            "ctx",
            [
                {"context_sha256": 42, "risk_id": "R-001", "p": 0.5},
                {"context_sha256": context_sha256("ctx"), "risk_id": 42, "p": 0.5},
                {"context_sha256": context_sha256("ctx"), "risk_id": "R-003", "p": 0.5},
            ],
            ("R-001", "R-003"),
            {"R-001": (NoAnswer("missing"),), "R-003": (ProbabilityAnswer(0.5),)},
            id="rejects-one-bad-key-field",
        ),
        pytest.param(
            "café ☕ ctx",
            [{"context_sha256": context_sha256("café ☕ ctx"), "risk_id": "R-é", "p": 0.5}],
            ("R-é",),
            {"R-é": (ProbabilityAnswer(0.5),)},
            id="utf8-roundtrip",
        ),
    ],
)
def test_replay_answer_mapping(tmp_path, context, rows, rids, expected):
    _, batch = _replay(tmp_path, rows, *rids, context=context, ensure_ascii=False)
    assert batch.answers == expected
    assert batch.unmatched_ids == ()
    assert batch.exchange is None
    assert batch.latency_ms >= 0.0


def test_replay_reads_only_once_and_exposes_properties(tmp_path):
    path = write_jsonl(
        tmp_path / "outcomes.jsonl",
        [{"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "p": 0.5}],
    )
    assessor = ReplayAssessor(path)
    path.write_text("")

    assert assessor.sends_offsite is False
    assert {ProbabilityAnswer, NoAnswer} <= assessor.answer_types
    assert "replay" in assessor.assessor_id
    assert assessor.assess(QUESTION, "ctx", make_cases("R-001")).answers["R-001"] == (ProbabilityAnswer(0.5),)


def test_replay_recorded_latency_max_and_per_batch_flag(tmp_path):
    key_a, key_b = context_sha256("with"), context_sha256("without")
    rows = [
        {"context_sha256": key_a, "risk_id": "R-001", "p": 0.5, "latency_ms": 80.0},
        {"context_sha256": key_a, "risk_id": "R-001", "p": 0.5, "latency_ms": 120.0},
        {"context_sha256": key_a, "risk_id": "R-002", "p": 0.5, "latency_ms": 90.0},
        {"context_sha256": key_b, "risk_id": "R-001", "p": 0.5},
    ]
    assessor, recorded = _replay(tmp_path, rows, "R-001", "R-002", context="with")
    unrecorded = assessor.assess(QUESTION, "without", make_cases("R-001"))

    assert recorded.latency_ms == 120.0
    assert recorded.latency_recorded is True
    assert unrecorded.latency_recorded is False
    # Calling assess on unrecorded rows must not mutate the earlier batch's flag.
    assert recorded.latency_recorded is True


def test_replay_invalid_latencies_are_treated_as_absent(tmp_path):
    key = context_sha256("ctx")
    raws = [
        '{"context_sha256": "%s", "risk_id": "R-001", "p": 0.5, "latency_ms": NaN}',
        '{"context_sha256": "%s", "risk_id": "R-002", "p": 0.5, "latency_ms": -5}',
        '{"context_sha256": "%s", "risk_id": "R-003", "p": 0.5, "latency_ms": ' + "1" + "0" * 400 + "}",
        '{"context_sha256": "%s", "risk_id": "R-004", "p": 0.5, "latency_ms": true}',
        '{"context_sha256": "%s", "risk_id": "R-005", "p": 0.5}',
    ]
    path = tmp_path / "outcomes.jsonl"
    path.write_text("\n".join(r % key for r in raws) + "\n")

    assessor = ReplayAssessor(path)
    for rid in ("R-001", "R-002", "R-003", "R-004", "R-005"):
        assert assessor.assess(QUESTION, "ctx", make_cases(rid)).latency_recorded is False, rid
    assert assessor.malformed_lines == 0


def test_replay_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="answers file not found"):
        ReplayAssessor(tmp_path / "absent.jsonl")


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("", id="empty"),
        pytest.param("not json\n" + json.dumps({"no": "keys"}) + "\n", id="all-malformed"),
    ],
)
def test_replay_unusable_file_is_an_error(tmp_path, content):
    path = tmp_path / "bad.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError, match="no usable rows"):
        ReplayAssessor(path)


def test_replay_bad_rows_are_counted_not_fatal(tmp_path, capsys):
    key = context_sha256("ctx")
    lines = [
        "not json at all",
        json.dumps({"context_sha256": key, "risk_id": 42, "p": 0.5}),
        json.dumps({"context_sha256": 42, "risk_id": "R-001", "p": 0.5}),
        json.dumps({"context_sha256": key, "risk_id": "R-003", "p": True}),
        json.dumps({"context_sha256": key, "risk_id": "R-004", "p": "high"}),
        json.dumps({"context_sha256": key, "risk_id": "R-005", "unavailable": "kaput"}),
        json.dumps(["a", "list"]),
        "",
        json.dumps({"context_sha256": key, "risk_id": "R-001", "p": 0.5}),
    ]
    path = tmp_path / "outcomes.jsonl"
    path.write_text("\n".join(lines) + "\n")

    assessor = ReplayAssessor(path)
    batch = assessor.assess(QUESTION, "ctx", make_cases("R-001", "R-003", "R-004", "R-005"))

    assert batch.answers["R-001"] == (ProbabilityAnswer(0.5),)
    for rid in ("R-003", "R-004", "R-005"):
        assert batch.answers[rid] == (NoAnswer("missing"),), rid
    assert assessor.malformed_lines == 7
    assert "malformed line" in capsys.readouterr().err


def test_replay_out_of_range_p_is_skipped(tmp_path):
    key = context_sha256("ctx")
    raws = [
        '{"context_sha256": "%s", "risk_id": "R-001", "p": -0.1}',
        '{"context_sha256": "%s", "risk_id": "R-002", "p": 1.5}',
        '{"context_sha256": "%s", "risk_id": "R-003", "p": NaN}',
        '{"context_sha256": "%s", "risk_id": "R-004", "p": Infinity}',
        '{"context_sha256": "%s", "risk_id": "R-005", "p": ' + "1" + "0" * 400 + "}",
        '{"context_sha256": "%s", "risk_id": "R-006", "p": 0.5}',
    ]
    path = tmp_path / "outcomes.jsonl"
    path.write_text("\n".join(r % key for r in raws) + "\n")

    batch = ReplayAssessor(path).assess(
        QUESTION, "ctx", make_cases("R-001", "R-002", "R-003", "R-004", "R-005", "R-006")
    )
    for rid in ("R-001", "R-002", "R-003", "R-004", "R-005"):
        assert batch.answers[rid] == (NoAnswer("missing"),), rid
    assert batch.answers["R-006"] == (ProbabilityAnswer(0.5),)


def test_replay_latency_is_milliseconds(monkeypatch, tmp_path):
    import asago_policy_mapper.assessors.replay as module

    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=FakeClock(start=1.5, step=0.5)))
    _, batch = _replay(tmp_path, [{"context_sha256": context_sha256("ctx"), "risk_id": "R-001", "p": 0.5}], "R-001")
    assert batch.latency_ms == 500.0
