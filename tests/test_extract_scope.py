from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from llm_errors import connection_failure
from typer.testing import CliRunner

from asago_policy_mapper.cli import app
from asago_policy_mapper.extract.attribute import ground_and_extract_evidence, ground_risk_group
from asago_policy_mapper.extract.models import ScoredCandidate, _RiskEvidenceList
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.extract.pipeline import run_extraction
from asago_policy_mapper.extract.scope import (
    _ScopeVerdict,
    build_scope_excerpt,
    classify_scope,
    filter_risks_by_scope,
    resolve_scope,
)
from asago_policy_mapper.prompts import render_prompt

ASSISTANT_POLICY = (
    "# Support assistant policy\n\n"
    "## Scope\n\n"
    "The assistant answers customers and uses backend tools to look up and update account records."
)
EXCLUSION_POLICY = (
    "# Text classifier policy\n\n## Scope\n\nThis policy covers a text classifier. Autonomous agents are out of scope."
)


def _risk(rid, risk_type):
    return SimpleNamespace(id=rid, name=rid, description="d", risk_type=risk_type, isDefinedByTaxonomy="t")


RISKS = [_risk("atlas-x", ""), _risk("atlas-x-agentic", "agentic"), _risk("owasp-llm", None)]


def _client(verdict=None, error=None):
    client = MagicMock()
    if error is not None:
        client.for_stage.return_value.complete.side_effect = error
    else:
        client.for_stage.return_value.complete.return_value = SimpleNamespace(value=verdict, shortenings=())
    return client


class _IndexReached(Exception):
    def __init__(self, risks):
        self.risks = risks


class _StubIndex:
    def __init__(self, risks, **kwargs):
        raise _IndexReached(risks)


def _run(tmp_path, monkeypatch, text, client, config, scope="auto"):
    monkeypatch.setattr("asago_policy_mapper.extract.pipeline.RiskIndex", _StubIndex)
    doc = tmp_path / "policy.md"
    doc.write_text(text)
    with pytest.raises(_IndexReached) as reached:
        run_extraction([doc], client, config, RISKS, scope=scope)
    return reached.value.risks


def test_auto_scope_keeps_agentic_risks_without_literal_ai_agent(tmp_path, monkeypatch, mock_config):
    verdict = _ScopeVerdict(
        rationale="The assistant invokes backend tools.",
        evidence_quote="uses backend tools to look up and update account records",
        scope="agentic",
    )
    client = _client(verdict)

    risks = _run(tmp_path, monkeypatch, ASSISTANT_POLICY, client, mock_config)

    assert {r.id for r in risks} == {"atlas-x", "atlas-x-agentic", "owasp-llm"}
    messages = client.for_stage.return_value.complete.call_args.kwargs["messages"]
    prompt = "\n".join(m["content"] for m in messages)
    assert "backend tools to look up and update account records" in prompt
    assert "Section headings" in prompt
    assert "out of scope" in messages[0]["content"]


def test_auto_scope_general_filters_agentic_risks(tmp_path, monkeypatch, mock_config):
    verdict = _ScopeVerdict(
        rationale="Autonomous agents are explicitly excluded.",
        evidence_quote="Autonomous agents are out of scope.",
        scope="general",
    )

    risks = _run(tmp_path, monkeypatch, EXCLUSION_POLICY, _client(verdict), mock_config)

    assert {r.id for r in risks} == {"atlas-x", "owasp-llm"}


def test_scope_metadata_is_recorded(tmp_path, mock_config):
    verdict = _ScopeVerdict(rationale="r", evidence_quote="Autonomous agents are out of scope.", scope="general")
    client = _client(verdict)
    client.for_stage.return_value.complete.side_effect = [
        SimpleNamespace(value=verdict, shortenings=()),
        SimpleNamespace(value=SimpleNamespace(items=[]), shortenings=()),
    ]
    doc = tmp_path / "policy.md"
    doc.write_text(EXCLUSION_POLICY)
    from asago_policy_mapper.extract.models import RetrievalConfig

    result = run_extraction(
        [doc],
        client,
        mock_config,
        RISKS,
        RetrievalConfig(
            query_gen=False, no_judge=True, no_grounding=True, no_causal_synthesis=True, expand_siblings=False
        ),
    )

    assert result.metadata["system_scope"] == {
        "scope": "general",
        "source": "auto",
        "rationale": "r",
        "evidence_quote": "Autonomous agents are out of scope.",
    }
    assert [c.stage for c in result.llm_calls if c.stage == "scope"] == ["scope"]


@pytest.mark.parametrize("scope", ["agentic", "general"])
def test_scope_override_skips_classifier(tmp_path, monkeypatch, mock_config, scope):
    client = _client(error=AssertionError("classifier must not run"))

    risks = _run(tmp_path, monkeypatch, ASSISTANT_POLICY, client, mock_config, scope=scope)

    client.for_stage.return_value.complete.assert_not_called()
    assert ("atlas-x-agentic" in {r.id for r in risks}) == (scope == "agentic")
    chunks = [Chunk(text="t", source="s", index=0)]
    resolved = resolve_scope(scope, chunks, client, "m")
    assert (resolved.scope, resolved.source, resolved.evidence_quote) == (scope, "cli_override", "")


def test_classifier_failure_falls_back_to_agentic():
    chunks = [Chunk(text="t", source="s", index=0)]

    result = classify_scope(chunks, _client(error=connection_failure()), "m")

    assert (result.scope, result.source, result.evidence_quote) == ("agentic", "fallback", "")
    assert "APIConnectionError" in result.rationale


def test_classifier_malformed_output_falls_back():
    chunks = [Chunk(text="t", source="s", index=0)]

    result = classify_scope(chunks, _client(SimpleNamespace(items=[])), "m")

    assert result.source == "fallback"


def test_non_verbatim_evidence_quote_is_dropped():
    chunks = [Chunk(text="The assistant calls tools.", source="s", index=0)]
    verdict = _ScopeVerdict(rationale="r", evidence_quote="invented text", scope="agentic")

    result = classify_scope(chunks, _client(verdict), "m")

    assert (result.source, result.evidence_quote) == ("auto", "")


def test_no_client_falls_back():
    assert resolve_scope("auto", [], None, "m").source == "fallback"


def test_excerpt_is_bounded_and_keeps_all_headings():
    chunks = [Chunk(text="word " * 100, source="s", index=i, section=f"H{i}") for i in range(50)]

    excerpt = build_scope_excerpt(chunks, max_words=250)

    assert "- H49" in excerpt
    assert excerpt.count("word") <= 250


def test_filter_risks_by_scope():
    assert filter_risks_by_scope(RISKS, "agentic") == RISKS
    assert [r.id for r in filter_risks_by_scope(RISKS, "general")] == ["atlas-x", "owasp-llm"]


def test_cli_scope_option_reaches_pipeline(monkeypatch, tmp_path):
    captured = {}

    class FakeNexus:
        def __init__(self, base_dir=None):
            pass

        def get_all_risks(self):
            return []

    class _Stop(Exception):
        pass

    def stop(**kwargs):
        captured.update(kwargs)
        raise _Stop

    monkeypatch.setattr("ai_atlas_nexus.AIAtlasNexus", FakeNexus)
    monkeypatch.setattr("asago_policy_mapper.extract.pipeline.run_extraction", stop)
    policy = tmp_path / "policy.txt"
    policy.write_text("test policy")
    base = ["extract", str(policy), "-o", str(tmp_path / "out"), "--nexus-base-dir", str(tmp_path)]
    base += ["--no-judge", "--no-grounding", "--no-query-gen", "--no-expand-siblings"]
    runner = CliRunner()

    runner.invoke(app, base)
    assert captured["plan"].scope == "auto"
    runner.invoke(app, [*base, "--scope", "general"])
    assert captured["plan"].scope == "general"
    bad = runner.invoke(app, [*base, "--scope", "bogus"])
    assert bad.exit_code == 1


def test_grounding_prompt_tags_agentic_candidates_and_adds_rules():
    candidates = [
        ScoredCandidate(risk_id="atlas-x", risk_name="X", risk_description="d"),
        ScoredCandidate(risk_id="atlas-x-agentic", risk_name="X agentic", risk_description="d", risk_type="agentic"),
    ]
    client = _client(_RiskEvidenceList(items=[]))

    ground_and_extract_evidence("chunk", candidates, client, "m", "doc", 0, system_scope="general")

    system, user = client.for_stage.return_value.complete.call_args.kwargs["messages"]
    assert "**atlas-x-agentic** [agentic]" in user["content"]
    assert "**atlas-x** (X)" in user["content"]
    assert "tool calls, backend or record actions" in system["content"]
    assert "do not ground the [agentic] twin" in system["content"]
    assert 'system scope of this document is "general"' in system["content"]


def test_grounding_prompt_omits_rules_without_agentic_candidates():
    messages = render_prompt(
        "ground_evidence",
        {"chunk_text": "c", "risks": [{"risk_id": "a", "risk_name": "A", "risk_description": "d", "risk_type": None}]},
    )

    assert "[agentic]" not in messages[0]["content"] + messages[1]["content"]


def test_group_grounding_prompt_carries_risk_type_and_rules():
    client = _client(_RiskEvidenceList(items=[]))
    chunks = [SimpleNamespace(text="passage")]
    risks = [{"risk_id": "a", "risk_name": "A", "risk_description": "d", "risk_type": "agentic"}]

    ground_risk_group(chunks, [0], risks, client, "m", "doc", system_scope="agentic")

    system, user = client.for_stage.return_value.complete.call_args.kwargs["messages"]
    assert "**a** [agentic]" in user["content"]
    assert "ground the general counterpart" in system["content"]
