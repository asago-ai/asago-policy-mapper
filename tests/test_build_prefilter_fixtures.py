"""Tests for the prefilter fixture builder script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fakes import load_script_or_skip

SCRIPT = load_script_or_skip("build_prefilter_fixtures.py")

from asago_policy_mapper.assessors.replay import context_sha256  # noqa: E402
from scripts.build_prefilter_fixtures import build_fixtures, build_rows, candidates_from_record, main  # noqa: E402


def _grounding_record(
    call_id: str,
    chunk_index: int,
    risk_ids: list[str],
    grounded: dict[str, bool],
    stage: str = "grounding",
    names: dict[str, str] | None = None,
    descriptions: dict[str, str] | None = None,
) -> dict:
    """Build one llm_calls record shaped like the pipeline's grounding record."""
    name_map = {rid: f"Risk {rid}" for rid in risk_ids}
    name_map.update(names or {})
    desc_map = {rid: f"Description for {rid}." for rid in risk_ids}
    desc_map.update(descriptions or {})
    candidates = "\n".join(f"- **{rid}** ({name_map[rid]}): {desc_map[rid]}" for rid in risk_ids)
    user = f"## Document chunk\n\nchunk text {chunk_index}\n\n## Candidate risks\n\n{candidates}\n"
    return {
        "call_id": call_id,
        "stage": stage,
        "chunk_index": chunk_index,
        "risk_ids": risk_ids,
        "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": user},
        ],
        "response": [
            {"risk_id": rid, "grounded": grounded.get(rid, False), "confidence": "high", "quotes": []}
            for rid in risk_ids
        ],
        "duration_ms": 1.0,
        "result_summary": "0/1 grounded",
    }


def _prompt_record(user_content: str, risk_ids: list[str] | None = None) -> dict:
    rec = _grounding_record("ground-001", 0, risk_ids or ["R-001"], {})
    rec["messages"][1]["content"] = user_content
    return rec


def _write_run(
    directory: Path,
    name: str,
    llm_calls: list[dict],
    *,
    sources: list[str] | None = None,
    total_chunks: int | None = None,
    chunk_max_tokens: int = 512,
) -> Path:
    result: dict = {
        "metadata": {"chunk_max_tokens": chunk_max_tokens},
        "llm_calls": llm_calls,
        "source_documents": ["doc.md"] if sources is None else sources,
    }
    if total_chunks is not None:
        result["retrieval_stats"] = {"total_chunks": total_chunks}
    run_dir = directory / name
    run_dir.mkdir(parents=True)
    (run_dir / "risk-extraction.json").write_text(json.dumps(result))
    return run_dir


def _write_policy(directory: Path, name: str, text: str) -> Path:
    policy = directory / f"{name}.md"
    policy.write_text(text)
    return policy


def test_fixture_builder_excludes_expansion_records():
    records = [
        _grounding_record("ground-001", 0, ["R-001"], {"R-001": True}),
        _grounding_record("ground-expand-001", 0, ["R-002"], {"R-002": True}),
        _grounding_record("ground-002", 0, ["R-003"], {"R-003": False}),
        _grounding_record("judge-001", 0, ["R-004"], {}, stage="judge"),
        _grounding_record("ground-variant-001", 0, ["R-005"], {"R-005": True}, stage="variant_grounding"),
    ]
    assert build_rows("p", ["ctx"], records)[0]["grounded_ids"] == ["R-001"]


def test_fixture_builder_any_pass_grounds():
    records = [
        _grounding_record("ground-001", 0, ["R-001"], {"R-001": False}),
        _grounding_record("ground-002", 0, ["R-001"], {"R-001": True}),
    ]
    assert build_rows("p", ["ctx"], records)[0]["grounded_ids"] == ["R-001"]
    assert build_rows("p", ["ctx"], list(reversed(records)))[0]["grounded_ids"] == ["R-001"]


def test_fixture_builder_off_batch_grounding_does_not_leak():
    early = _grounding_record("ground-001", 0, ["R-001"], {"R-001": False})
    late = _grounding_record("ground-002", 0, ["R-002"], {"R-002": False})
    late["response"].append({"risk_id": "R-001", "grounded": True, "confidence": "high", "quotes": []})
    assert build_rows("p", ["ctx"], [early, late])[0]["grounded_ids"] == []


def test_fixture_builder_parses_candidates_from_messages():
    record = _grounding_record(
        "ground-001",
        0,
        ["R-001", "synthetic-parent-x"],
        {},
        names={"synthetic-parent-x": "Unauthorized inference (9 variants)"},
        descriptions={"synthetic-parent-x": "Unauthorized inference: risk of unauthorized inference."},
    )
    candidates = candidates_from_record(record)
    assert candidates[0] == {
        "risk_id": "R-001",
        "name": "Risk R-001",
        "description": "Description for R-001.",
        "synthetic": False,
    }
    assert candidates[1]["synthetic"] is True
    assert candidates[1]["name"] == "Unauthorized inference (9 variants)"
    assert candidates[1]["description"] == "Unauthorized inference: risk of unauthorized inference."


def test_fixture_builder_parses_parenthesized_names():
    rid = "ai-risk-taxonomy-model-attacks-(membership-inference,-model-inversion)"
    record = _grounding_record(
        "ground-001",
        0,
        [rid],
        {},
        names={rid: "Model Attacks (membership inference, model inversion) (9 variants)"},
        descriptions={
            rid: (
                "Model Attacks (membership inference, model inversion): risk of membership"
                " inference (a real attack) and model inversion attacks."
            )
        },
    )
    (cand,) = candidates_from_record(record)
    assert cand["name"] == "Model Attacks (membership inference, model inversion) (9 variants)"
    assert cand["description"].startswith("Model Attacks (membership inference, model inversion): risk")
    assert cand["synthetic"] is True


def test_fixture_builder_ignores_candidate_shaped_policy_text():
    record = _prompt_record(
        "## Document chunk\n\n- **R-999** (Fake risk): A policy line that looks like a candidate.\n\n"
        "## Candidate risks\n\n- **R-001** (Risk R-001): Description for R-001.\n"
    )
    assert [c["risk_id"] for c in candidates_from_record(record)] == ["R-001"]


def test_fixture_builder_record_without_candidate_section():
    assert candidates_from_record(_prompt_record("## Document chunk\n\nchunk text\n")) == []


def test_fixture_builder_warns_only_on_unparseable_candidate_line(capsys):
    bad = _prompt_record(
        "## Document chunk\n\nchunk text 0\n\n## Candidate risks\n\n"
        "- **R-001** (Risk R-001 : Description for R-001.\n"
        "- **R-002** (Risk R-002): Description for R-002.\n",
        ["R-001", "R-002"],
    )
    assert [c["risk_id"] for c in candidates_from_record(bad)] == ["R-002"]
    err = capsys.readouterr().err
    assert "1 candidate line(s) failed to parse" in err and "ground-001" in err and "recall denominators" in err

    candidates_from_record(_grounding_record("ground-001", 0, ["R-001", "R-002"], {}))
    assert "failed to parse" not in capsys.readouterr().err


def test_fixture_builder_rows_shape_order_and_negative_chunk_index():
    records = [
        _grounding_record("ground-000", -1, ["R-999"], {"R-999": True}),
        _grounding_record("ground-002", 1, ["R-002"], {"R-002": True}),
        _grounding_record("ground-001", 0, ["R-001", "R-002"], {"R-001": True, "R-002": False}),
    ]
    rows = build_rows("policy-a", ["context zero", "context one"], records)

    assert [r["chunk_index"] for r in rows] == [0, 1]
    assert rows[0]["policy"] == "policy-a"
    assert rows[0]["context"] == "context zero"
    assert rows[0]["context_sha256"] == context_sha256("context zero")
    assert [c["risk_id"] for c in rows[0]["candidates"]] == ["R-001", "R-002"]
    assert rows[0]["grounded_ids"] == ["R-001"]
    assert rows[1]["grounded_ids"] == ["R-002"]


def test_fixture_builder_script_runs(tmp_path):
    policy = _write_policy(
        tmp_path, "doc", "\n\n".join(f"Section {i} paragraph with enough words to chunk. " * 8 for i in range(3))
    )
    records = [
        _grounding_record("ground-001", 0, ["R-001"], {"R-001": True}),
        _grounding_record("ground-expand-001", 0, ["R-002"], {"R-002": True}),
    ]
    _write_run(tmp_path, "doc", records, sources=[str(policy)])

    out = tmp_path / "fixtures.jsonl"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path), "--out", str(out)], capture_output=True, text=True
    )

    assert completed.returncode == 0, completed.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert rows
    assert all(
        {"policy", "chunk_index", "context", "context_sha256", "candidates", "grounded_ids"} <= set(r) for r in rows
    )
    flat_ids = {c["risk_id"] for r in rows for c in r["candidates"]}
    assert "R-001" in flat_ids and "R-002" not in flat_ids
    assert {g for r in rows for g in r["grounded_ids"]} == {"R-001"}


def test_fixture_builder_main_in_process(tmp_path, capsys):
    policy = _write_policy(tmp_path, "doc", "Section 0 paragraph with enough words to chunk. " * 8)
    _write_run(tmp_path, "doc", [_grounding_record("ground-001", 0, ["R-001"], {"R-001": True})], sources=[str(policy)])

    out = tmp_path / "fixtures.jsonl"
    assert main([str(tmp_path), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["grounded_ids"] == ["R-001"]
    assert "Wrote 1 rows (1 candidates, 1 grounded pairs)" in capsys.readouterr().out


def test_fixture_builder_multi_document_run(tmp_path):
    doc_a = _write_policy(tmp_path, "doc-a", "Alpha policy text with enough words to chunk. " * 8)
    doc_b = _write_policy(tmp_path, "doc-b", "Beta policy text with enough words to chunk. " * 8)
    records = [
        _grounding_record("ground-001", 0, ["R-001"], {"R-001": True}),
        _grounding_record("ground-002", 1, ["R-002"], {"R-002": True}),
    ]
    _write_run(tmp_path, "group", records, sources=[str(doc_a), str(doc_b)], total_chunks=2)

    rows = build_fixtures(tmp_path)
    assert [r["chunk_index"] for r in rows] == [0, 1]
    assert "Alpha" in rows[0]["context"] and "Beta" in rows[1]["context"]


def test_fixture_builder_chunk_count_mismatch_skips_policy(tmp_path, capsys):
    doc = _write_policy(tmp_path, "doc", "Policy text with enough words to chunk. " * 8)
    _write_run(
        tmp_path,
        "doc",
        [_grounding_record("ground-001", 0, ["R-001"], {"R-001": True})],
        sources=[str(doc)],
        total_chunks=7,
    )
    assert build_fixtures(tmp_path) == []
    err = capsys.readouterr().err
    assert "re-chunked" in err and "7" in err


def test_fixture_builder_missing_source_warns_and_skips(tmp_path, capsys):
    _write_run(
        tmp_path,
        "gone",
        [_grounding_record("ground-001", 0, ["R-001"], {"R-001": True})],
        sources=[str(tmp_path / "gone.md")],
    )
    _write_run(tmp_path, "empty", [], sources=[])

    assert build_fixtures(tmp_path) == []
    err = capsys.readouterr().err
    assert "gone.md not found" in err and "empty has no source documents" in err
