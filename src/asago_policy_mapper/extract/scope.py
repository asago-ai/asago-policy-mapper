"""Document-level scope classification: does the policy govern an agentic system?

The verdict decides whether ``risk_type == "agentic"`` risks enter the index and is
passed to grounding so agentic and general near-twin risks are told apart.
"""

from __future__ import annotations

import logging
import time
from typing import Literal

from pydantic import BaseModel

from asago_policy_mapper.extract.models import LLMCallRecord
from asago_policy_mapper.extract.parse import Chunk
from asago_policy_mapper.llm import SlimModel
from asago_policy_mapper.prompts import render_prompt

logger = logging.getLogger(__name__)

Scope = Literal["agentic", "general"]
ScopeRequest = Literal["auto", "agentic", "general"]
ScopeSource = Literal["auto", "cli_override", "fallback"]

# Roughly 2.4k tokens of English text.
_EXCERPT_MAX_WORDS = 1800
_AGENTIC_RISK_TYPE = "agentic"


class SystemScope(BaseModel):
    scope: Scope
    source: ScopeSource
    rationale: str
    evidence_quote: str = ""


class _ScopeVerdict(SlimModel):
    rationale: str
    evidence_quote: str
    scope: Scope


def build_scope_excerpt(chunks: list[Chunk], max_words: int = _EXCERPT_MAX_WORDS) -> str:
    """Section outline of the whole document plus its opening text, within a word budget."""
    outline: list[str] = []
    for chunk in chunks:
        if chunk.section and chunk.section not in outline:
            outline.append(chunk.section)

    opening: list[str] = []
    remaining = max_words
    for chunk in chunks:
        words = len(chunk.text.split())
        if opening and words > remaining:
            break
        opening.append(chunk.text)
        remaining -= words
        if remaining <= 0:
            break

    parts = []
    if outline:
        parts.append("Section headings:\n" + "\n".join(f"- {h}" for h in outline))
    parts.append("Opening text:\n" + "\n\n".join(opening))
    return "\n\n".join(parts)


def filter_risks_by_scope(risks: list, scope: Scope) -> list:
    if scope == "agentic":
        return risks
    return [r for r in risks if getattr(r, "risk_type", None) != _AGENTIC_RISK_TYPE]


def _is_verbatim(quote: str, excerpt: str) -> bool:
    return " ".join(quote.split()) in " ".join(excerpt.split())


def classify_scope(
    chunks: list[Chunk],
    client,
    model: str,
    *,
    call_collector: list[LLMCallRecord] | None = None,
) -> SystemScope:
    """One structured LLM call; any failure falls back to keeping agentic risks.

    Keeping them is the safe side: grounding still requires tool or action
    passages before an agentic risk is accepted, while dropping them would
    silently lose every agent-specific risk.
    """
    excerpt = build_scope_excerpt(chunks)
    messages = render_prompt("classify_scope", {"excerpt": excerpt})

    t0 = time.time()
    try:
        outcome = client.for_stage("scope").complete(model=model, response_model=_ScopeVerdict, messages=messages)
        verdict = outcome.value
        if not isinstance(verdict, _ScopeVerdict):
            raise TypeError(f"unexpected scope response {type(verdict).__name__}")
    except Exception as exc:
        logger.warning("Scope classification failed (%s); keeping agentic risks", type(exc).__name__)
        return SystemScope(
            scope="agentic",
            source="fallback",
            rationale=f"Scope classifier failed ({type(exc).__name__}); agentic risks kept.",
        )
    duration_ms = (time.time() - t0) * 1000

    quote = verdict.evidence_quote.strip()
    if quote and not _is_verbatim(quote, excerpt):
        logger.warning("Scope evidence quote is not verbatim in the document excerpt; dropping it")
        quote = ""

    if call_collector is not None:
        call_collector.append(
            LLMCallRecord(
                call_id="scope-001",
                stage="scope",
                chunk_index=-1,
                risk_ids=[],
                messages=messages,
                response=verdict.model_dump(),
                duration_ms=duration_ms,
                result_summary=verdict.scope,
                prompt_shortenings=list(outcome.shortenings),
            )
        )

    return SystemScope(scope=verdict.scope, source="auto", rationale=verdict.rationale.strip(), evidence_quote=quote)


def resolve_scope(
    requested: ScopeRequest,
    chunks: list[Chunk],
    client,
    model: str,
    *,
    call_collector: list[LLMCallRecord] | None = None,
) -> SystemScope:
    if requested != "auto":
        return SystemScope(scope=requested, source="cli_override", rationale=f"Set by --scope {requested}.")
    if client is None:
        return SystemScope(
            scope="agentic",
            source="fallback",
            rationale="No LLM client available for scope classification; agentic risks kept.",
        )
    return classify_scope(chunks, client, model, call_collector=call_collector)
