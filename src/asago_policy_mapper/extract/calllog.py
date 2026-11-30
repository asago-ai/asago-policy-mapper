"""Lock-free numbering and concurrent fan-in for pipeline-stage LLM call records.

Workers number records within per-task lists; fan-in merges them in task order so
ids remain unique and deterministic regardless of completion order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar, cast

from asago_policy_mapper.extract.models import LLMCallRecord

_ItemT = TypeVar("_ItemT")
_ResultT = TypeVar("_ResultT")


def next_call_number(records: list[LLMCallRecord], *, counts: Callable[[LLMCallRecord], bool]) -> int:
    """Return one past the number of matching records in ``records``."""
    return sum(1 for record in records if counts(record)) + 1


def merge_call_records(
    collector: list[LLMCallRecord],
    records: list[LLMCallRecord],
    *,
    counts: Callable[[LLMCallRecord], bool] | None = None,
) -> None:
    """Append a task's records to ``collector``, renumbering matching ids sequentially."""
    if counts is None:
        collector.extend(records)
        return
    for record in records:
        if counts(record):
            number = next_call_number(collector, counts=counts)
            record.call_id = f"{record.call_id.rsplit('-', 1)[0]}-{number:03d}"
        collector.append(record)


def parallel_map_with_calls(
    items: Sequence[_ItemT],
    worker: Callable[[_ItemT, list[LLMCallRecord]], _ResultT],
    *,
    max_workers: int,
    call_collector: list[LLMCallRecord] | None,
    counts: Callable[[LLMCallRecord], bool] | None = None,
) -> list[_ResultT]:
    """Run ``worker(item, task_records)`` concurrently and merge call records in task order."""
    if not items:
        return []
    task_records: list[list[LLMCallRecord]] = [[] for _ in items]
    results: list[_ResultT | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(worker, item, task_records[pos]): pos for pos, item in enumerate(items)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    if call_collector is not None:
        for records in task_records:
            merge_call_records(call_collector, records, counts=counts)
    return cast(list[_ResultT], results)
