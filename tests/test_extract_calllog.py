"""Tests for lock-free pipeline-stage call-record numbering and fan-in."""

import threading

import pytest

from asago_policy_mapper.extract.attribute import (
    _counts_causal,
    _counts_expansion,
    _counts_grounding,
    _counts_variant,
    _record_grounding_call,
)
from asago_policy_mapper.extract.calllog import merge_call_records, next_call_number, parallel_map_with_calls
from asago_policy_mapper.extract.models import LLMCallRecord, _RiskEvidence
from asago_policy_mapper.extract.retrieve import _counts_judge


def _record(call_id: str, stage: str = "grounding", chunk_index: int = 0) -> LLMCallRecord:
    return LLMCallRecord(
        call_id=call_id,
        stage=stage,  # type: ignore[arg-type]
        chunk_index=chunk_index,
        risk_ids=[],
        messages=[],
        response={},
        duration_ms=0.0,
        result_summary="",
    )


def test_next_call_number_counts_by_predicate():
    records = [
        _record("judge-001", stage="judge"),
        _record("ground-001", stage="grounding"),
        _record("ground-variant-001", stage="variant_grounding"),
    ]

    assert next_call_number(records, counts=_counts_judge) == 2
    assert next_call_number(records, counts=_counts_grounding) == 2
    assert next_call_number(records, counts=_counts_variant) == 2
    assert next_call_number(records, counts=_counts_expansion) == 1
    assert next_call_number(records, counts=_counts_causal) == 1


def test_worker_side_numbering_is_sequential():
    records: list[LLMCallRecord] = []
    for expected in ("ground-001", "ground-002", "ground-003"):
        _record_grounding_call(
            records,
            chunk_index=0,
            risk_ids=["R-001"],
            messages=[],
            verdicts=[_RiskEvidence(risk_id="R-001", grounded=True, confidence="high", quotes=["text"])],
            duration_ms=0.0,
            grounded_count=1,
            batch_size=1,
        )
        assert records[-1].call_id == expected
    assert [r.call_id for r in records] == ["ground-001", "ground-002", "ground-003"]


def test_record_ids_keep_legacy_counting():
    """An expansion record makes the next grounding id skip a number."""
    records: list[LLMCallRecord] = [_record("ground-expand-001", stage="grounding")]
    _record_grounding_call(
        records,
        chunk_index=0,
        risk_ids=["R-001"],
        messages=[],
        verdicts=[_RiskEvidence(risk_id="R-001", grounded=True, confidence="high", quotes=["text"])],
        duration_ms=0.0,
        grounded_count=1,
        batch_size=1,
    )
    assert [r.call_id for r in records] == ["ground-expand-001", "ground-002"]


def test_merge_renumbers_across_task_lists_in_task_order():
    collector: list[LLMCallRecord] = []
    merge_call_records(collector, [_record("ground-001")], counts=_counts_grounding)
    merge_call_records(collector, [_record("ground-001")], counts=_counts_grounding)
    assert [r.call_id for r in collector] == ["ground-001", "ground-002"]


def test_merge_without_counts_preserves_ids():
    collector: list[LLMCallRecord] = []
    merge_call_records(collector, [_record("querygen-0", stage="query_gen")], counts=None)
    merge_call_records(collector, [_record("querygen-5", stage="query_gen")], counts=None)
    assert [r.call_id for r in collector] == ["querygen-0", "querygen-5"]


def test_merge_preserves_non_matching_records():
    collector: list[LLMCallRecord] = [_record("judge-001", stage="judge")]
    merge_call_records(
        collector,
        [_record("judge-099", stage="judge"), _record("ground-001", stage="grounding")],
        counts=_counts_grounding,
    )
    assert [r.call_id for r in collector] == ["judge-001", "judge-099", "ground-001"]


def test_parallel_map_with_calls_empty_items():
    collector: list[LLMCallRecord] = []
    called = False

    def worker(item, records):
        nonlocal called
        called = True
        return item

    assert parallel_map_with_calls([], worker, max_workers=4, call_collector=collector, counts=_counts_grounding) == []
    assert not called
    assert collector == []


@pytest.mark.parametrize(
    ("prefix", "stage", "counts"),
    [
        ("ground", "grounding", _counts_grounding),
        ("ground-variant", "variant_grounding", _counts_variant),
        ("judge", "judge", _counts_judge),
        ("ground-expand", "grounding", _counts_expansion),
        ("causal", "causal_synthesis", _counts_causal),
    ],
)
def test_parallel_map_with_calls_reverse_completion_keeps_task_order(prefix, stage, counts):
    """Workers finish in reverse order; results and merged call ids follow task order."""
    task_count = 8
    done = [threading.Event() for _ in range(task_count)]
    completion_order: list[int] = []

    def worker(idx: int, records: list[LLMCallRecord]) -> int:
        if idx + 1 < task_count:
            assert done[idx + 1].wait(timeout=10), f"task {idx + 1} never finished"
        records.append(_record(f"{prefix}-001", stage=stage, chunk_index=idx))
        completion_order.append(idx)
        done[idx].set()
        return idx * 10

    collector: list[LLMCallRecord] = []
    results = parallel_map_with_calls(
        list(range(task_count)),
        worker,
        max_workers=task_count,
        call_collector=collector,
        counts=counts,
    )

    assert completion_order == list(range(task_count - 1, -1, -1))
    assert results == [i * 10 for i in range(task_count)]
    assert [(r.call_id, r.chunk_index) for r in collector] == [
        (f"{prefix}-{n:03d}", n - 1) for n in range(1, task_count + 1)
    ]


def test_parallel_map_with_calls_none_collector():
    def worker(idx: int, records: list[LLMCallRecord]) -> int:
        records.append(_record("ground-001", chunk_index=idx))
        return idx

    results = parallel_map_with_calls([0, 1, 2], worker, max_workers=2, call_collector=None, counts=_counts_grounding)
    assert results == [0, 1, 2]


def test_parallel_map_with_calls_exception_skips_partial_merge():
    collector: list[LLMCallRecord] = []

    def worker(idx: int, records: list[LLMCallRecord]) -> int:
        records.append(_record("ground-001", chunk_index=idx))
        if idx == 1:
            raise RuntimeError("boom")
        return idx

    with pytest.raises(RuntimeError, match="boom"):
        parallel_map_with_calls([0, 1, 2], worker, max_workers=2, call_collector=collector, counts=_counts_grounding)

    assert collector == []
