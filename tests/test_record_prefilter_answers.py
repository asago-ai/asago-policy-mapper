"""Tests for the prefilter answers recorder script."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
from fakes import fixture_row, json_transport, load_script_or_skip, write_jsonl

SCRIPT = load_script_or_skip("record_prefilter_answers.py")

from asago_policy_mapper.assessors.http_probability import HttpProbabilityAssessor, ProbabilityEndpoint  # noqa: E402
from asago_policy_mapper.assessors.replay import ReplayAssessor, context_sha256  # noqa: E402
from asago_policy_mapper.screening import GROUNDING_LIKELIHOOD_QUESTION_V1, DecisionCase, ProbabilityAnswer  # noqa: E402
from scripts.record_prefilter_answers import record_answers, record_to_file  # noqa: E402


def _http_assessor(responder, **ep_kwargs) -> HttpProbabilityAssessor:
    transport, _ = json_transport(responder)
    ep = ProbabilityEndpoint(
        base_url="http://localhost:9100/v1",
        model="prob-model",
        api_key_env="PROB_API_KEY",
        **ep_kwargs,
    )
    return HttpProbabilityAssessor(ep, transport=transport)


def test_record_answers_maps_outcomes_to_rows():
    assessor = _http_assessor(
        lambda _req, body: {"scores": [{"id": i["id"], "p": 0.9} for i in body["items"] if i["id"] != "R-z1"]}
    )
    rows = [fixture_row("p", "ctx", ["R-x1", "R-y1", "R-z1"])]

    answers = record_answers(rows, assessor)

    by_rid = {a["risk_id"]: a for a in answers}
    assert by_rid["R-x1"]["p"] == 0.9
    assert by_rid["R-y1"]["p"] == 0.9
    assert by_rid["R-z1"]["unavailable"] == "missing"
    for answer in answers:
        assert answer["context_sha256"] == context_sha256("ctx")
        assert answer["latency_ms"] >= 0.0


def test_record_answers_covers_timeout_rows():
    def raise_timeout(req: httpx.Request, _body):
        raise httpx.ReadTimeout("simulated", request=req)

    assessor = _http_assessor(raise_timeout, timeout_s=0.05)
    answers = record_answers([fixture_row("p", "ctx", ["R-x1"])], assessor)
    assert answers[0]["unavailable"] == "timeout"
    assert answers[0]["latency_ms"] >= 0.0


def test_record_then_replay_roundtrip(tmp_path):
    assessor = _http_assessor(
        lambda _req, body: {"scores": [{"id": i["id"], "p": 0.9 if i["id"] == "R-x1" else 0.05} for i in body["items"]]}
    )
    rows = [fixture_row("p", "ctx", ["R-x1", "R-y1"])]
    answers = record_answers(rows, assessor)
    answers_path = write_jsonl(tmp_path / "answers.jsonl", answers)

    replay = ReplayAssessor(answers_path)
    cases = [
        DecisionCase(risk_id=c["risk_id"], name=c["name"], description=c["description"]) for c in rows[0]["candidates"]
    ]
    batch = replay.assess(GROUNDING_LIKELIHOOD_QUESTION_V1, "ctx", cases)

    assert batch.answers["R-x1"] == (ProbabilityAnswer(0.9),)
    assert batch.answers["R-y1"] == (ProbabilityAnswer(0.05),)
    assert replay.recorded_latencies is True
    assert batch.latency_ms == max(a["latency_ms"] for a in answers)


def test_record_answers_script_runs(tmp_path):
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server's naming
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            payload = json.dumps({"scores": [{"id": i["id"], "p": 0.9} for i in body["items"]]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        fixtures = write_jsonl(tmp_path / "fixtures.jsonl", [fixture_row("p", "ctx", ["R-x1", "R-y1"])])
        answers = tmp_path / "answers.jsonl"
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(fixtures),
                str(answers),
                "--base-url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--model",
                "prob-model",
            ],
            capture_output=True,
            text=True,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert completed.returncode == 0, completed.stderr
    written = [json.loads(line) for line in answers.read_text().splitlines() if line.strip()]
    assert len(written) == 2
    assert {a["risk_id"] for a in written} == {"R-x1", "R-y1"}
    assert all(a["p"] == 0.9 and a["latency_ms"] >= 0.0 for a in written)


def test_record_to_file_appends_per_row_and_flushes(tmp_path):
    answers_path = tmp_path / "answers.jsonl"
    on_disk_after_first: list[int] = []

    def responder(_req, body):
        if body["context"] == "ctx-b":
            on_disk_after_first.append(len(answers_path.read_text().splitlines()))
        return {"scores": [{"id": i["id"], "p": 0.5} for i in body["items"]]}

    rows = [fixture_row("p", ctx, ["R-x1", "R-y1"]) for ctx in ("ctx-a", "ctx-b")]
    written, skipped = record_to_file(rows, _http_assessor(responder), answers_path)

    assert (written, skipped) == (4, 0)
    assert on_disk_after_first == [2]
    assert len(answers_path.read_text().splitlines()) == 4


def test_record_to_file_resumes_full_and_partial_runs(tmp_path):
    requested: list[str] = []

    def responder(_req, body):
        requested.append(body["context"])
        return {"scores": [{"id": i["id"], "p": 0.5} for i in body["items"]]}

    assessor = _http_assessor(responder)
    rows = [fixture_row("p", "ctx-a", ["R-x1"]), fixture_row("p", "ctx-b", ["R-y1"])]

    full_path = tmp_path / "full.jsonl"
    assert record_to_file(rows, assessor, full_path) == (2, 0)
    assert record_to_file(rows, assessor, full_path) == (0, 2)
    assert requested == ["ctx-a", "ctx-b"]
    assert len(full_path.read_text().splitlines()) == 2

    partial_path = tmp_path / "partial.jsonl"
    write_jsonl(partial_path, record_answers([rows[0]], assessor))
    assert record_to_file(rows, assessor, partial_path) == (1, 1)
    on_disk = [json.loads(line) for line in partial_path.read_text().splitlines() if line.strip()]
    assert {a["risk_id"] for a in on_disk} == {"R-x1", "R-y1"}
    assert len(on_disk) == 2


def test_record_answers_script_rejects_empty_fixtures(tmp_path):
    fixtures = write_jsonl(tmp_path / "fixtures.jsonl", [])
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(fixtures),
            str(tmp_path / "answers.jsonl"),
            "--base-url",
            "http://localhost:9100/v1",
            "--model",
            "prob-model",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1
    assert "no fixture rows" in completed.stderr


def test_record_answers_script_accepts_profile(tmp_path, monkeypatch):
    """--profile loads a YAML profile via prefilter_config and builds its assessor."""
    import yaml
    from fakes import ScriptedAssessor

    from scripts import record_prefilter_answers as mod

    fixtures = write_jsonl(tmp_path / "fixtures.jsonl", [fixture_row("p", "ctx", ["R-1"])])
    answers = tmp_path / "answers.jsonl"
    profile = tmp_path / "pf.yaml"
    profile.write_text(yaml.safe_dump({"base_url": "http://localhost:8090", "model": "m1", "api_key_env": "K"}))

    built = []
    assessor = ScriptedAssessor({"R-1": 0.42})

    def fake_build(prof):
        built.append(prof)
        return assessor

    monkeypatch.setattr(mod, "build_prefilter_assessor", fake_build)
    assert mod.main([str(fixtures), str(answers), "--profile", str(profile)]) == 0
    assert len(built) == 1
    assert built[0].model == "m1"
    rows = [json.loads(line) for line in answers.read_text().splitlines() if line.strip()]
    assert rows[0]["p"] == 0.42
