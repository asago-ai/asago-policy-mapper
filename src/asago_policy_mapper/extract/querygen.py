from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from asago_policy_mapper.extract.models import LLMCallRecord
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.llm import SlimModel
from asago_policy_mapper.prompts import render_prompt

logger = logging.getLogger(__name__)

# Provider error messages can be long (some echo the request); incidents keep the start.
_MAX_ERROR_CHARS = 500


@dataclass
class ChunkGroup:
    chunk_indices: list[int]
    section: str | None


@dataclass
class QueryResult:
    query: str
    chunk_indices: list[int]
    section: str | None


class GeneratedQueries(SlimModel):
    queries: list[str]


def group_chunks(chunks: list[Chunk], max_group_size: int = 5) -> list[ChunkGroup]:
    if not chunks:
        return []

    groups: list[ChunkGroup] = []

    # Chunk.index restarts at 0 for each document, so groups record positions in `chunks`,
    # the list that generate_queries and the pipeline index into.
    for pos, chunk in enumerate(chunks):
        same_document = bool(groups) and chunks[groups[-1].chunk_indices[-1]].source == chunk.source
        if chunk.section is not None:
            if same_document and groups[-1].section == chunk.section:
                groups[-1].chunk_indices.append(pos)
            else:
                groups.append(ChunkGroup(chunk_indices=[pos], section=chunk.section))
        else:
            if same_document:
                groups[-1].chunk_indices.append(pos)
            else:
                groups.append(ChunkGroup(chunk_indices=[pos], section=None))

    split: list[ChunkGroup] = []
    for g in groups:
        for i in range(0, len(g.chunk_indices), max_group_size):
            split.append(
                ChunkGroup(
                    chunk_indices=g.chunk_indices[i : i + max_group_size],
                    section=g.section,
                )
            )

    return split


def _generate_group_queries(
    group: ChunkGroup,
    chunks: list[Chunk],
    client,
    model: str,
    capture_record: bool,
) -> tuple[ChunkGroup, GeneratedQueries | None, LLMCallRecord | None]:
    chunk_text = "\n\n".join(chunks[i].text for i in group.chunk_indices)
    messages = render_prompt("generate_queries", {"chunk_text": chunk_text})

    t0 = time.time()
    # The stage view is acquired outside the try so a misconfigured stage
    # name fails loudly instead of degrading into the query-generation fallback.
    stage_client = client.for_stage("query_gen")
    try:
        outcome = stage_client.complete(
            model=model,
            response_model=GeneratedQueries,
            messages=messages,
        )
        response = outcome.value
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
        logger.warning(
            "Query generation failed for group section=%s chunks=%s, falling back: %s",
            group.section,
            group.chunk_indices,
            error,
        )
        # Record the fallback so a run whose groups fell back to per-chunk retrieval (rate limits,
        # timeouts, invalid output) is visible in token_usage.incidents, not only in the log.
        tracker = getattr(stage_client, "tracker", None)
        if tracker is not None:
            tracker.record_incident(
                "query_gen_fallback",
                f"Query generation failed, falling back to per-chunk retrieval: {error}",
                counts={
                    "chunk_indices": list(group.chunk_indices),
                    "section": group.section,
                    "error_type": type(exc).__name__,
                },
                stage="query_gen",
            )
        return group, None, None
    duration_ms = (time.time() - t0) * 1000
    record = (
        LLMCallRecord(
            call_id=f"querygen-{group.chunk_indices[0]}",
            stage="query_gen",
            chunk_index=group.chunk_indices[0],
            risk_ids=[],
            messages=messages,
            response={"queries": response.queries},
            duration_ms=duration_ms,
            result_summary=f"{len(response.queries)} queries generated",
            prompt_shortenings=list(outcome.shortenings),
        )
        if capture_record
        else None
    )
    return group, response, record


def _collect_query_results(
    group_results: list[tuple[ChunkGroup, GeneratedQueries | None, LLMCallRecord | None]],
    records: list[LLMCallRecord] | None,
) -> tuple[list[QueryResult], list[int]]:
    results: list[QueryResult] = []
    fallback_indices: list[int] = []
    for group, response, record in group_results:
        if record is not None and records is not None:
            records.append(record)
        if response is None:
            fallback_indices.extend(group.chunk_indices)
            continue
        results.extend(
            QueryResult(query=cleaned, chunk_indices=list(group.chunk_indices), section=group.section)
            for query in response.queries
            if (cleaned := query.strip())
        )
    return results, fallback_indices


def generate_queries(
    chunks: list[Chunk],
    groups: list[ChunkGroup],
    client,
    model: str,
    records: list[LLMCallRecord] | None = None,
    *,
    max_workers: int = 32,
    return_fallbacks: bool = False,
) -> list[QueryResult] | tuple[list[QueryResult], list[int]]:
    capture_record = records is not None
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_generate_group_queries, g, chunks, client, model, capture_record) for g in groups]
        group_results = [future.result() for future in as_completed(futures)]

    group_results.sort(key=lambda gr: gr[0].chunk_indices[0])
    results, fallback_indices = _collect_query_results(group_results, records)
    if return_fallbacks:
        return results, fallback_indices
    return results
