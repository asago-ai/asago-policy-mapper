from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from asago_policy_mapper.extract.annotate import (
    _find_span_in_chunk,
    _locate_evidence,
    _locate_risk_evidence,
    _map_normalized_offsets,
    _normalize,
    _overlaps_existing,
    prepare_annotation_data,
)
from asago_policy_mapper.extract.parse import Chunk


class TestNormalize:
    def test_whitespace_collapse(self):
        assert _normalize("hello   world\n\tfoo") == "hello world foo"

    def test_smart_quotes(self):
        assert _normalize("“hello”") == '"hello"'
        assert _normalize("‘hi’") == "'hi'"

    def test_dashes(self):
        assert _normalize("a—b–c") == "a-b-c"

    def test_nbsp(self):
        assert _normalize("a b") == "a b"

    def test_nfkc(self):
        assert _normalize("ﬁ") == "fi"


class TestFindSpanInChunk:
    def test_exact_match(self):
        chunk = "The quick brown fox jumps over the lazy dog."
        evidence = "brown fox jumps"
        start, end, is_fuzzy = _find_span_in_chunk(evidence, chunk)
        assert chunk[start:end] == evidence
        assert not is_fuzzy

    def test_normalized_match(self):
        chunk = "The  quick\nbrown  fox  jumps."
        evidence = "quick brown fox jumps."
        start, end, is_fuzzy = _find_span_in_chunk(evidence, chunk)
        assert start < end
        assert not is_fuzzy

    def test_smart_quote_match(self):
        chunk = "He said “hello world” clearly."
        evidence = 'He said "hello world" clearly.'
        start, end, is_fuzzy = _find_span_in_chunk(evidence, chunk)
        assert start < end
        assert not is_fuzzy

    def test_fuzzy_match(self):
        chunk = "The quick brown fox jumps over the lazy dog near the river."
        evidence = "The quick brown fox leaps over the lazy dog near the river."
        start, end, is_fuzzy = _find_span_in_chunk(evidence, chunk)
        assert start < end
        assert is_fuzzy

    def test_no_match(self):
        chunk = "The quick brown fox."
        evidence = "Completely unrelated text about something else entirely different."
        start, end, is_fuzzy = _find_span_in_chunk(evidence, chunk)
        assert start == 0
        assert end == 0

    def test_empty_evidence(self):
        start, end, is_fuzzy = _find_span_in_chunk("", "some chunk text")
        assert start == 0
        assert end == 0


class TestMapNormalizedOffsets:
    def test_identical_strings_map_directly(self):
        text = "hello world"
        start, end = _map_normalized_offsets(text, text, 6, 11)
        assert (start, end) == (6, 11)

    def test_interior_end_offset_returns_early(self):
        start, end = _map_normalized_offsets("hello world", "hello world", 6, 8)
        assert (start, end) == (6, 8)

    def test_extra_whitespace_in_original_skipped(self):
        # The original has a run of spaces the normalized form collapses; the
        # walk skips them without consuming normalized characters, so the
        # mapped span covers "world" up to the same trailing offset.
        original = "hello    world"
        normalized = "hello world"
        start, end = _map_normalized_offsets(original, normalized, 6, 11)
        assert original[start:end] == "   world"
        assert original[start:end].strip() == "world"

    def test_start_found_but_end_beyond_walk(self):
        # norm_end past the end of both strings: the walk exits with
        # orig_end clamped to the walked position.
        start, end = _map_normalized_offsets("hello world", "hello world", 6, 999)
        assert start == 6
        assert end == 11

    def test_start_not_found_falls_back_to_proportional(self):
        # normalized longer than original so the walk ends before norm_start
        # is reached; the fallback maps it proportionally.
        original = "abc"
        normalized = "abcdefghij"
        start, end = _map_normalized_offsets(original, normalized, 8, 10)
        assert start == int(8 * len(original) / len(normalized))
        assert end == min(len(original), 10)


class TestOverlapsExisting:
    def test_same_risk_same_chunk_half_overlap_flags(self):
        seen = [("risk-a", 0, 10, 20)]
        assert _overlaps_existing("risk-a", 0, 15, 25, seen) is True

    def test_half_of_shorter_span_flags(self):
        # Overlap is judged against the shorter span: a 4-char span overlapping
        # a 10-char seen span by 2 chars is exactly half of the shorter one.
        seen = [("risk-a", 0, 10, 20)]
        assert _overlaps_existing("risk-a", 0, 18, 22, seen) is True

    def test_below_half_overlap_does_not_flag(self):
        seen = [("risk-a", 0, 10, 20)]
        assert _overlaps_existing("risk-a", 0, 19, 29, seen) is False

    def test_adjacent_spans_do_not_flag(self):
        seen = [("risk-a", 0, 10, 20)]
        assert _overlaps_existing("risk-a", 0, 20, 30, seen) is False

    def test_different_risk_or_chunk_does_not_flag(self):
        seen = [("risk-a", 0, 10, 20)]
        assert _overlaps_existing("risk-b", 0, 10, 20, seen) is False
        assert _overlaps_existing("risk-a", 1, 10, 20, seen) is False

    def test_empty_seen_does_not_flag(self):
        assert _overlaps_existing("risk-a", 0, 10, 20, []) is False


class TestLocateEvidence:
    def _make_chunks(self, texts: list[str]) -> list[Chunk]:
        return [Chunk(text=t, source="test.txt", index=i) for i, t in enumerate(texts)]

    @pytest.mark.parametrize(
        ("quote", "hint", "texts", "expected_ci", "expected_slice"),
        [
            pytest.param("eee fff", 1, ["aaa bbb ccc", "ddd eee fff", "ggg hhh iii"], 1, "eee fff", id="hinted"),
            pytest.param("aaa bbb", 0, ["aaa bbb ccc", "aaa bbb ccc"], 0, "aaa bbb", id="hint-zero"),
            pytest.param("ddd eee", -5, ["aaa bbb ccc", "ddd eee fff"], 1, "ddd eee", id="hint-negative"),
            pytest.param("aaa bbb", 1, ["aaa bbb", "aaa bbb"], 1, "aaa bbb", id="hint-wins-duplicate"),
            pytest.param("ddd eee", 2, ["aaa bbb", "ddd eee"], 1, "ddd eee", id="hint-equal-len"),
            pytest.param("ggg hhh", 0, ["aaa bbb ccc", "ddd eee fff", "ggg hhh iii"], 2, "ggg hhh", id="wrong-hint"),
            pytest.param("zzz yyy xxx www", 0, ["aaa bbb", "ccc ddd"], 0, "", id="not-found"),
            pytest.param("aaa bbb", 99, ["aaa bbb ccc"], 0, "aaa bbb", id="hint-out-of-range"),
            pytest.param("eee fff", None, ["aaa bbb ccc", "ddd eee fff", "ggg hhh iii"], 1, "eee fff", id="none-hint"),
            pytest.param("zzz yyy", None, ["aaa bbb", "ccc ddd"], 0, "", id="none-hint-not-found"),
            pytest.param("aaa bbb", None, ["aaa bbb ccc", "ddd eee fff"], 0, "aaa bbb", id="none-hint-first"),
        ],
    )
    def test_locate_evidence_cases(self, quote, hint, texts, expected_ci, expected_slice):
        chunks = self._make_chunks(texts)
        ci, start, end, _ = _locate_evidence(quote, hint, chunks)
        assert ci == expected_ci
        assert chunks[ci].text[start:end] == expected_slice

    def test_custom_threshold_used_on_direct_probe(self, monkeypatch):
        import asago_policy_mapper.extract.annotate as ann

        recorded: list[float] = []
        monkeypatch.setattr(
            ann,
            "_find_span_in_chunk",
            lambda text, _ct, fuzzy_threshold=0.8: (recorded.append(fuzzy_threshold), (0, len(text), False))[1],
        )
        _locate_evidence("aaa bbb", 0, self._make_chunks(["aaa bbb ccc"]), fuzzy_threshold=0.5)
        assert recorded == [0.5]


class TestLocateRiskEvidence:
    @pytest.mark.parametrize(
        ("evidence_entry", "texts"),
        [
            pytest.param(
                {"text": "shared quote", "document": "p.txt", "chunk_index": 1},
                ["shared quote appears here", "shared quote appears here"],
                id="chunk-index-wins-duplicate",
            ),
            pytest.param(
                {"text": "shared quote", "document": "p.txt", "chunk_index": 0, "found_chunk_index": 1},
                ["nothing here", "shared quote"],
                id="found-chunk-index-wins",
            ),
            pytest.param(
                {
                    "text": "shared quote",
                    "document": "p.txt",
                    "chunk_index": 1,
                    "found_chunk_index": None,
                    "verification": "not_found",
                },
                ["shared quote appears here", "shared quote"],
                id="null-found-chunk-falls-back",
            ),
            pytest.param(
                {"text": "found only here", "document": "p.txt", "chunk_index": None},
                ["nothing here", "the quote is found only here"],
                id="none-chunk-index-scans",
            ),
            pytest.param(
                {"text": "target text", "document": "p.txt"},
                ["nothing", "target text"],
                id="missing-chunk-index-scans",
            ),
        ],
    )
    def test_locate_risk_evidence_hints(self, evidence_entry, texts):
        chunks = [Chunk(text=t, source="p.txt", index=i) for i, t in enumerate(texts)]
        data = {
            "risks": [{"risk_id": "r1", "risk_name": "Risk", "risk_description": "Desc", "evidence": [evidence_entry]}]
        }
        annotations: dict[int, list[dict]] = {0: [], 1: []}
        totals = _locate_risk_evidence(data, chunks, annotations, [])
        assert annotations[1] and not annotations[0]
        assert totals[1] == 1


class TestPrepareAnnotationData:
    @pytest.fixture()
    def source_file(self, tmp_path: Path) -> Path:
        text = textwrap.dedent("""\
            Section 1: Introduction

            AI systems must be transparent and accountable.
            Organizations should ensure fairness in all AI deployments.

            Section 2: Data Privacy

            Personal data must be protected according to regulations.
            Data collection should be minimized to what is necessary.

            Section 3: Safety

            AI systems should be tested for safety before deployment.
            Continuous monitoring is required for production systems.
        """)
        p = tmp_path / "policy.txt"
        p.write_text(text)
        return p

    @pytest.fixture()
    def extraction_data(self) -> dict:
        return {
            "risks": [
                {
                    "risk_id": "risk-transparency",
                    "risk_name": "Lack of Transparency",
                    "risk_description": "AI systems not transparent",
                    "taxonomy": "test-taxonomy",
                    "confidence": 0.95,
                    "grounding_confidence": "high",
                    "evidence": [
                        {
                            "text": "AI systems must be transparent and accountable.",
                            "document": "policy.txt",
                            "chunk_index": 0,
                        }
                    ],
                    "threat": "Opaque AI decisions",
                    "threat_source": "Complex models",
                    "vulnerability": "No explainability",
                    "consequence": "Loss of trust",
                    "impact": "Regulatory action",
                },
                {
                    "risk_id": "risk-privacy",
                    "risk_name": "Privacy Violation",
                    "risk_description": "Data privacy not ensured",
                    "taxonomy": "test-taxonomy",
                    "confidence": 0.88,
                    "grounding_confidence": "medium",
                    "evidence": [
                        {
                            "text": "Personal data must be protected according to regulations.",
                            "document": "policy.txt",
                            "chunk_index": 0,
                        }
                    ],
                    "threat": None,
                    "threat_source": None,
                    "vulnerability": None,
                    "consequence": None,
                    "impact": None,
                },
            ],
            "metadata": {"model": "test-model", "policy": "test-policy"},
        }

    def test_basic_output_structure(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)

        assert "chunks" in result
        assert "summary" in result
        assert "metadata" in result
        assert len(result["chunks"]) > 0

    def test_summary_counts(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)
        summary = result["summary"]

        assert summary["total_risks"] == 2
        assert summary["total_evidence_spans"] == 2
        assert summary["matched_spans"] + summary["unmatched_spans"] == 2

    def test_annotations_have_required_fields(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)

        for chunk in result["chunks"]:
            for ann in chunk["annotations"]:
                assert "start" in ann
                assert "end" in ann
                assert "evidence_text" in ann
                assert "matched_in_text" in ann
                assert "risk_id" in ann
                assert "risk_name" in ann
                assert "taxonomy" in ann
                assert "confidence" in ann
                assert "causal_chain" in ann

    def test_null_confidence_passes_through(self, source_file: Path, extraction_data: dict):
        data = json.loads(json.dumps(extraction_data))
        for risk in data["risks"]:
            risk["confidence"] = None
        result = prepare_annotation_data(data, source_file)

        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        assert all_annotations
        for ann in all_annotations:
            # an unmeasured score stays null instead of degrading to 0.0
            assert ann["confidence"] is None

    def test_confidence_source_propagates(self, source_file: Path, extraction_data: dict):
        data = json.loads(json.dumps(extraction_data))
        data["risks"][0]["confidence_source"] = "rrf"
        data["risks"][1]["confidence_source"] = "cross_encoder"
        result = prepare_annotation_data(data, source_file)

        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        by_risk = {a["risk_id"]: a for a in all_annotations}
        assert by_risk["risk-transparency"]["confidence_source"] == "rrf"
        assert by_risk["risk-privacy"]["confidence_source"] == "cross_encoder"

    def test_missing_confidence_source_defaults_to_none(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)

        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        assert all_annotations
        # pre-0.4 runs lack the field; the report treats them as unsourced
        for ann in all_annotations:
            assert ann["confidence_source"] == "none"

    def test_causal_chain_populated(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)

        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        transparency = [a for a in all_annotations if a["risk_id"] == "risk-transparency"]
        assert len(transparency) == 1
        cc = transparency[0]["causal_chain"]
        assert cc["threat"] == "Opaque AI decisions"
        assert cc["impact"] == "Regulatory action"

    def test_causal_chain_none_fields(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)

        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        privacy = [a for a in all_annotations if a["risk_id"] == "risk-privacy"]
        assert len(privacy) == 1
        cc = privacy[0]["causal_chain"]
        assert cc["threat"] is None
        assert cc["impact"] is None

    def test_metadata_passed_through(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)
        assert result["metadata"]["model"] == "test-model"

    def test_zero_risks(self, source_file: Path):
        result = prepare_annotation_data({"risks": [], "metadata": {}}, source_file)
        assert result["summary"]["total_risks"] == 0
        assert result["summary"]["total_evidence_spans"] == 0
        assert all(len(c["annotations"]) == 0 for c in result["chunks"])

    def test_chunk_fields(self, source_file: Path, extraction_data: dict):
        result = prepare_annotation_data(extraction_data, source_file)
        for chunk in result["chunks"]:
            assert "index" in chunk
            assert "text" in chunk
            assert "page" in chunk
            assert "section" in chunk
            assert "annotations" in chunk
            assert isinstance(chunk["text"], str)
            assert len(chunk["text"]) > 0

    def test_annotations_sorted_by_start(self, source_file: Path):
        extraction_data = {
            "risks": [
                {
                    "risk_id": f"risk-{i}",
                    "risk_name": f"Risk {i}",
                    "risk_description": "",
                    "taxonomy": "",
                    "confidence": 0.9,
                    "grounding_confidence": "high",
                    "evidence": [{"text": text, "document": "policy.txt", "chunk_index": 0}],
                }
                for i, text in enumerate(
                    [
                        "Organizations should ensure fairness",
                        "AI systems must be transparent",
                    ]
                )
            ],
            "metadata": {},
        }

        result = prepare_annotation_data(extraction_data, source_file)
        for chunk in result["chunks"]:
            if len(chunk["annotations"]) > 1:
                starts = [a["start"] for a in chunk["annotations"]]
                assert starts == sorted(starts)

    def test_overlapping_spans(self, source_file: Path):
        extraction_data = {
            "risks": [
                {
                    "risk_id": "risk-a",
                    "risk_name": "Risk A",
                    "risk_description": "",
                    "taxonomy": "",
                    "confidence": 0.9,
                    "grounding_confidence": "high",
                    "evidence": [
                        {
                            "text": "AI systems must be transparent and accountable.",
                            "document": "policy.txt",
                            "chunk_index": 0,
                        }
                    ],
                },
                {
                    "risk_id": "risk-b",
                    "risk_name": "Risk B",
                    "risk_description": "",
                    "taxonomy": "",
                    "confidence": 0.85,
                    "grounding_confidence": "medium",
                    "evidence": [
                        {
                            "text": "transparent and accountable.",
                            "document": "policy.txt",
                            "chunk_index": 0,
                        }
                    ],
                },
            ],
            "metadata": {},
        }

        result = prepare_annotation_data(extraction_data, source_file)
        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        matched = [a for a in all_annotations if a["matched_in_text"]]
        assert len(matched) == 2

    def test_unmatched_span(self, source_file: Path):
        extraction_data = {
            "risks": [
                {
                    "risk_id": "risk-missing",
                    "risk_name": "Missing",
                    "risk_description": "",
                    "taxonomy": "",
                    "confidence": 0.5,
                    "grounding_confidence": "low",
                    "evidence": [
                        {
                            "text": "This text does not exist anywhere in the document at all whatsoever.",
                            "document": "policy.txt",
                            "chunk_index": 0,
                        }
                    ],
                }
            ],
            "metadata": {},
        }

        result = prepare_annotation_data(extraction_data, source_file)
        assert result["summary"]["unmatched_spans"] == 1
        all_annotations = [a for c in result["chunks"] for a in c["annotations"]]
        assert len(all_annotations) == 1
        assert not all_annotations[0]["matched_in_text"]
