from unittest.mock import MagicMock

import pytest
from conftest import stage_mock_client

from asago_policy_mapper.extract.models import RetrievalConfig
from asago_policy_mapper.extract.parse import Chunk, ParsedDocument, chunk_documents
from asago_policy_mapper.extract.querygen import (
    ChunkGroup,
    GeneratedQueries,
    generate_queries,
    group_chunks,
)
from asago_policy_mapper.llm import CallOutcome, TokenTracker


def test_retrieval_config_query_gen_default_true():
    rc = RetrievalConfig()
    assert rc.query_gen is True
    assert rc.grounding_batch_size == 15


def test_retrieval_config_query_gen_in_metadata():
    rc = RetrievalConfig(query_gen=True)
    meta = rc.to_metadata()
    assert meta["query_gen"] is True


def test_retrieval_config_query_gen_false_in_metadata():
    rc = RetrievalConfig(query_gen=False)
    meta = rc.to_metadata()
    assert meta["query_gen"] is False


def test_group_chunks_by_section():
    chunks = [
        Chunk(text="a", source="doc.pdf", index=0, section="Intro"),
        Chunk(text="b", source="doc.pdf", index=1, section="Intro"),
        Chunk(text="c", source="doc.pdf", index=2, section="Privacy"),
        Chunk(text="d", source="doc.pdf", index=3, section="Privacy"),
        Chunk(text="e", source="doc.pdf", index=4, section="Privacy"),
    ]
    groups = group_chunks(chunks)
    assert len(groups) == 2
    assert groups[0] == ChunkGroup(chunk_indices=[0, 1], section="Intro")
    assert groups[1] == ChunkGroup(chunk_indices=[2, 3, 4], section="Privacy")


def test_group_chunks_size_cap_splits():
    chunks = [Chunk(text=f"chunk {i}", source="doc.pdf", index=i, section="Big") for i in range(8)]
    groups = group_chunks(chunks, max_group_size=3)
    assert len(groups) == 3
    assert groups[0].chunk_indices == [0, 1, 2]
    assert groups[1].chunk_indices == [3, 4, 5]
    assert groups[2].chunk_indices == [6, 7]
    assert all(g.section == "Big" for g in groups)


def test_group_chunks_none_merges_into_previous():
    chunks = [
        Chunk(text="a", source="doc.pdf", index=0, section="Intro"),
        Chunk(text="b", source="doc.pdf", index=1, section=None),
        Chunk(text="c", source="doc.pdf", index=2, section=None),
    ]
    groups = group_chunks(chunks)
    assert len(groups) == 1
    assert groups[0].chunk_indices == [0, 1, 2]
    assert groups[0].section == "Intro"


def test_group_chunks_none_at_start():
    chunks = [
        Chunk(text="a", source="doc.pdf", index=0, section=None),
        Chunk(text="b", source="doc.pdf", index=1, section=None),
        Chunk(text="c", source="doc.pdf", index=2, section="Privacy"),
    ]
    groups = group_chunks(chunks)
    assert len(groups) == 2
    assert groups[0].chunk_indices == [0, 1]
    assert groups[0].section is None
    assert groups[1].chunk_indices == [2]


def test_group_chunks_all_none_degrades_to_windows():
    chunks = [Chunk(text=f"chunk {i}", source="doc.pdf", index=i, section=None) for i in range(7)]
    groups = group_chunks(chunks, max_group_size=3)
    assert len(groups) == 3
    assert groups[0].chunk_indices == [0, 1, 2]
    assert groups[1].chunk_indices == [3, 4, 5]
    assert groups[2].chunk_indices == [6]


def test_group_chunks_non_overlapping():
    chunks = [
        Chunk(text="a", source="doc.pdf", index=0, section="A"),
        Chunk(text="b", source="doc.pdf", index=1, section=None),
        Chunk(text="c", source="doc.pdf", index=2, section="B"),
        Chunk(text="d", source="doc.pdf", index=3, section="B"),
        Chunk(text="e", source="doc.pdf", index=4, section=None),
    ]
    groups = group_chunks(chunks)
    all_indices = []
    for g in groups:
        all_indices.extend(g.chunk_indices)
    assert sorted(all_indices) == [0, 1, 2, 3, 4]
    assert len(all_indices) == len(set(all_indices))


def test_group_chunks_single_chunk():
    chunks = [Chunk(text="only", source="doc.pdf", index=0, section="Solo")]
    groups = group_chunks(chunks)
    assert len(groups) == 1
    assert groups[0].chunk_indices == [0]


def test_group_chunks_empty():
    groups = group_chunks([])
    assert groups == []


def test_group_chunks_none_merges_respects_size_cap():
    chunks = [Chunk(text=f"chunk {i}", source="doc.pdf", index=i, section="A") for i in range(4)] + [
        Chunk(text="null chunk", source="doc.pdf", index=4, section=None),
    ]
    groups = group_chunks(chunks, max_group_size=3)
    # Section "A" splits into [0,1,2] and [3]. None merges into [3] -> [3,4]
    assert groups[0].chunk_indices == [0, 1, 2]
    assert groups[1].chunk_indices == [3, 4]


def _make_mock_client(queries_per_call):
    """Build a mock structured-output client that returns GeneratedQueries."""
    client = stage_mock_client()

    def fake_create(**kwargs):
        return CallOutcome(GeneratedQueries(queries=queries_per_call.pop(0)))

    client.complete = MagicMock(side_effect=fake_create)
    return client


def test_generate_queries_basic():
    chunks = [
        Chunk(text="AI systems must not discriminate.", source="doc.pdf", index=0, section="Bias"),
        Chunk(text="Protected groups need equal treatment.", source="doc.pdf", index=1, section="Bias"),
    ]
    groups = [ChunkGroup(chunk_indices=[0, 1], section="Bias")]
    client = _make_mock_client(
        [
            ["Unfair treatment in AI decisions based on protected characteristics"],
        ]
    )

    results = generate_queries(chunks, groups, client, "test-model")

    assert len(results) == 1
    assert results[0].query == "Unfair treatment in AI decisions based on protected characteristics"
    assert results[0].chunk_indices == [0, 1]
    assert results[0].section == "Bias"


def test_generate_queries_empty_list_skips_group():
    chunks = [
        Chunk(text="Table of contents page 1", source="doc.pdf", index=0, section="TOC"),
    ]
    groups = [ChunkGroup(chunk_indices=[0], section="TOC")]
    client = _make_mock_client([["   ", "\t"]])

    results = generate_queries(chunks, groups, client, "test-model")

    assert results == []


def test_generate_queries_multiple_groups():
    chunks = [
        Chunk(text="privacy concern", source="doc.pdf", index=0, section="A"),
        Chunk(text="security concern", source="doc.pdf", index=1, section="B"),
    ]
    groups = [
        ChunkGroup(chunk_indices=[0], section="A"),
        ChunkGroup(chunk_indices=[1], section="B"),
    ]
    client = _make_mock_client(
        [
            ["data privacy in AI training"],
            ["adversarial attacks on AI systems"],
        ]
    )

    results = generate_queries(chunks, groups, client, "test-model")

    assert len(results) == 2
    assert results[0].chunk_indices == [0]
    assert results[1].chunk_indices == [1]


def test_generate_queries_records_llm_calls():
    chunks = [
        Chunk(text="AI bias text", source="doc.pdf", index=0, section="Bias"),
    ]
    groups = [ChunkGroup(chunk_indices=[0], section="Bias")]
    client = _make_mock_client([["bias query"]])
    records = []

    generate_queries(chunks, groups, client, "test-model", records=records)

    assert len(records) == 1
    assert records[0].stage == "query_gen"


def test_generate_queries_fallback_on_failure():
    chunks = [
        Chunk(text="Privacy concerns in AI", source="doc.pdf", index=0, section="A"),
        Chunk(text="Security risks in ML", source="doc.pdf", index=1, section="B"),
    ]
    groups = [
        ChunkGroup(chunk_indices=[0], section="A"),
        ChunkGroup(chunk_indices=[1], section="B"),
    ]

    def fail_group_a(**kwargs):
        # Determine which group by inspecting the message content
        msgs = kwargs.get("messages", [])
        text = "".join(m.get("content", "") for m in msgs if isinstance(m, dict))
        if "Privacy concerns" in text:
            raise Exception("LLM timeout")
        return CallOutcome(GeneratedQueries(queries=["query for B"]))

    client = stage_mock_client()
    client.complete = MagicMock(side_effect=fail_group_a)

    results, fallback_indices = generate_queries(chunks, groups, client, "test-model", return_fallbacks=True)

    assert len(results) == 1
    assert results[0].chunk_indices == [1]
    assert fallback_indices == [0]


def test_generate_queries_fallback_records_incident():
    """A failed group is recorded as a query_gen_fallback incident, not only logged."""
    chunks = [
        Chunk(text="Privacy concerns in AI", source="doc.pdf", index=0, section="A"),
        Chunk(text="Security risks in ML", source="doc.pdf", index=1, section="A"),
        Chunk(text="Bias in hiring", source="doc.pdf", index=2, section="B"),
    ]
    groups = [
        ChunkGroup(chunk_indices=[0, 1], section="A"),
        ChunkGroup(chunk_indices=[2], section="B"),
    ]

    class RateLimited(Exception):
        pass

    def fail_group_a(**kwargs):
        text = "".join(m.get("content", "") for m in kwargs.get("messages", []) if isinstance(m, dict))
        if "Privacy concerns" in text:
            raise RateLimited("Rate limit reached for tokens per day " + "x" * 1000)
        return CallOutcome(GeneratedQueries(queries=["query for B"]))

    client = stage_mock_client()
    client.complete = MagicMock(side_effect=fail_group_a)
    client.tracker = TokenTracker()

    _, fallback_indices = generate_queries(chunks, groups, client, "test-model", return_fallbacks=True)

    assert fallback_indices == [0, 1]
    incidents = client.tracker.to_dict()["incidents"]
    assert len(incidents) == 1
    incident = incidents[0]
    assert incident["kind"] == "query_gen_fallback"
    assert incident["stage"] == "query_gen"
    assert incident["chunk_indices"] == [0, 1]
    assert incident["section"] == "A"
    assert incident["error_type"] == "RateLimited"
    assert "Rate limit reached" in incident["detail"]
    assert len(incident["detail"]) < 600


def test_generate_queries_success_records_no_incident():
    chunks = [Chunk(text="Privacy concerns in AI", source="doc.pdf", index=0, section="A")]
    client = stage_mock_client()
    client.complete.return_value = CallOutcome(GeneratedQueries(queries=["q"]))
    client.tracker = TokenTracker()

    generate_queries(chunks, [ChunkGroup(chunk_indices=[0], section="A")], client, "test-model")

    assert client.tracker.incidents == []


def test_generate_queries_bad_stage_name_fails_loudly():
    """A misconfigured stage name raises instead of degrading to the fallback.

    The stage view is acquired outside the worker's try so an invalid name
    surfaces as an error, never as a silently unqueried group.
    """
    chunks = [
        Chunk(text="Privacy concerns in AI", source="doc.pdf", index=0, section="A"),
    ]
    groups = [ChunkGroup(chunk_indices=[0], section="A")]

    def bad_stage(stage):
        raise ValueError(f"unknown stage {stage!r}")

    client = MagicMock()
    client.for_stage = bad_stage

    with pytest.raises(ValueError, match="unknown stage"):
        generate_queries(chunks, groups, client, "test-model")


def _make_prompt_echo_client():
    """Return a client whose query names the document markers found in the prompt."""
    client = stage_mock_client()

    def fake_create(**kwargs):
        text = "".join(m.get("content", "") for m in kwargs["messages"] if isinstance(m, dict))
        markers = sorted(m for m in ("ALPHA", "BETA") if m in text)
        return CallOutcome(GeneratedQueries(queries=["+".join(markers)]))

    client.complete = MagicMock(side_effect=fake_create)
    return client


def _two_document_chunks():
    # Per-document Chunk.index values restart at 0, as chunk_documents produces them.
    return [
        Chunk(text="ALPHA first passage", source="alpha.pdf", index=0, section="Governance"),
        Chunk(text="ALPHA second passage", source="alpha.pdf", index=1, section="Governance"),
        Chunk(text="BETA first passage", source="beta.pdf", index=0, section="Privacy"),
        Chunk(text="BETA second passage", source="beta.pdf", index=1, section="Privacy"),
    ]


def test_generate_queries_multi_document_reads_each_groups_own_text():
    chunks = _two_document_chunks()
    client = _make_prompt_echo_client()

    results = generate_queries(chunks, group_chunks(chunks), client, "test-model")

    by_section = {r.section: r for r in results}
    assert by_section["Governance"].query == "ALPHA"
    assert by_section["Privacy"].query == "BETA"


def test_multi_document_chunk_indices_are_merged_list_positions():
    chunks = _two_document_chunks()
    client = _make_prompt_echo_client()

    results = generate_queries(chunks, group_chunks(chunks), client, "test-model")

    by_section = {r.section: r for r in results}
    assert by_section["Governance"].chunk_indices == [0, 1]
    assert by_section["Privacy"].chunk_indices == [2, 3]
    for r in results:
        assert {chunks[i].section for i in r.chunk_indices} == {r.section}
        assert len({chunks[i].source for i in r.chunk_indices}) == 1


def test_group_chunks_does_not_span_documents_with_same_section_name():
    chunks = [
        Chunk(text="ALPHA intro", source="alpha.pdf", index=0, section="Overview"),
        Chunk(text="BETA intro", source="beta.pdf", index=0, section="Overview"),
        Chunk(text="BETA untitled continuation", source="beta.pdf", index=1, section=None),
    ]

    groups = group_chunks(chunks)

    assert [g.chunk_indices for g in groups] == [[0], [1, 2]]


def test_group_chunks_unsectioned_start_of_next_document_opens_new_group():
    chunks = [
        Chunk(text="ALPHA body", source="alpha.pdf", index=0, section="Governance"),
        Chunk(text="BETA preamble", source="beta.pdf", index=0, section=None),
    ]

    groups = group_chunks(chunks)

    assert [g.chunk_indices for g in groups] == [[0], [1]]
    assert groups[1].section is None


def test_multi_document_query_gen_from_chunk_documents_resolves_own_text():
    docs = [
        ParsedDocument(source="alpha.txt", content="ALPHA policy text about governance.", doc=None),
        ParsedDocument(source="beta.txt", content="BETA policy text about privacy.", doc=None),
    ]
    chunks = chunk_documents(docs)
    client = _make_prompt_echo_client()

    results = generate_queries(chunks, group_chunks(chunks), client, "test-model")

    assert len(results) == 2
    for r in results:
        sources = {chunks[i].source for i in r.chunk_indices}
        assert len(sources) == 1
        marker = "ALPHA" if sources == {"alpha.txt"} else "BETA"
        assert r.query == marker
