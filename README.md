# Asago Policy Mapper

Unstructured policy-to-risk mapping via [AI Risk Atlas Nexus](https://github.com/IBM/ai-atlas-nexus).

## Introduction

Corporate AI policies exist as unstructured documents — PDFs, Word files, HTML pages — written in natural language. Safety tools, evaluation frameworks, and governance processes all deal with risks, but there is no automated way to bridge from raw policy text to those risks.

This semantic gap — from *"the model must not provide medical advice"* to `atlas-hallucination`, `nist-ms-2.5`, `owasp-llm09-2025` — is the critical transformation that enables all downstream automation.

This software takes raw, unstructured policy documents and produces a **risk landscape**: a set of AI Risk Atlas Nexus risk identifiers with enrichments.

- **Risk identification** — Identifies Nexus risk IDs (e.g., `atlas-hallucination`, `air-2024-0042`, `nist-ms-2.5`) directly from policy text
- **Cross-taxonomy mapping** — A static SSSOM mapping (`src/asago_policy_mapper/data/risk_to_category.sssom.tsv`) maps extracted risks to category-level taxonomies (NIST AI RMF, OWASP Top 10 LLM, OWASP ASI, AILuminate)
- **Evidence grounding** — Each identified risk is grounded to specific passages in the source document, providing traceability from risk to policy text. Every evidence quote is verified against the source chunks that made up the grounding context: `verification` marks it `verified` (exact match), `normalized` (match after Unicode/whitespace normalization) or `not_found`, `found_chunk_index` records where the quote really is (`chunk_index` still names the chunk whose context was used; group-grounded quotes that match no chunk carry `chunk_index: null`), and `text_length` records the quote's length in characters. Verification compares each quote against one chunk window at a time — a quote that straddles a chunk boundary (its text never appears contiguously within a single chunk) is labelled `not_found` even though both halves exist in adjacent chunks, because joining chunks across a boundary could match text the model never saw contiguously
- **Confidence scoring** — Each risk mapping carries the score that selected it and a `confidence_source` label (`cross_encoder`, `colbert`, `rrf`, or `none`); null confidence means no score was calculated for that candidate, so human review can target genuinely unscored mappings

### Example

```yaml
# Input: "acme-ai-policy.pdf"
#   contains: "The AI system must not generate content that could
#              be construed as medical advice..."

# Output:
risk_extraction:
  risks:
    - nexus_id: atlas-hallucination
      confidence: 0.92
      evidence:
        - exact: "The AI system must not generate content that could be construed as medical advice"
          document: "acme-ai-policy.pdf"
          page: 12
      cross_mappings:
        - nist-ms-2.5 (Confabulation)
        - owasp-llm09-2025 (Misinformation)
        - air-2024-0156 (Health misinformation)
```

## Pipeline

The service parses and chunks input documents, then uses hybrid retrieval (keyword and semantic search) against the Nexus risk catalogue to identify candidate risks directly from the policy text. By default, an LLM generates search queries from chunk groups in risk-taxonomy vocabulary (disable with `--no-query-gen` to use raw chunk text). An LLM then grounds accepted candidates with evidence spans.

```mermaid
flowchart LR
    docs@{ shape: doc, label: "Documents" } --> parse[Parse]
    parse --> chunk[Chunk]
    chunk --> filter[Filter\nagentic]
    filter --> index[Index]
    chunk --> qgen@{ shape: st-rect, label: "Query gen" }
    qgen --> retrieve[Retrieve]
    index --> retrieve
    chunk -.->|--no-query-gen| retrieve
    retrieve --> judge@{ shape: st-rect, label: "Judge" }
    retrieve -.->|--no-judge| ground
    judge --> ground@{ shape: st-rect, label: "Ground" }
    ground --> vg@{ shape: st-rect, label: "Variant\nground" }
    retrieve -.->|--no-grounding| merge
    vg --> merge[Merge]
    merge --> expand@{ shape: st-rect, label: "Expand" }
    expand --> causal@{ shape: st-rect, label: "Causal\nsynthesis" }
    expand -.->|--no-causal-synthesis or --no-grounding| miti
    causal -.->|CLI post‑processing| miti[Mitigations]
```

1. **Parse** — Docling converts PDF/DOCX/HTML to markdown
2. **Chunk** — Split into ~512-token chunks with page/section metadata
3. **Filter agentic risks** — If the document does not contain agent-related terminology, agentic risks are removed from the catalogue before indexing
4. **Index** — Build BM25 + bi-encoder + cross-encoder index over Nexus risks. Variant risks (IDs containing `---`) are collapsed into synthetic parent entries for indexing.
5. **Query gen** *(optional, on by default)* — LLM generates 1-3 search queries per section group in risk-taxonomy vocabulary (parallel; disable with `--no-query-gen`)
6. **Retrieve** — Hybrid search using generated queries (or, with `--no-query-gen`, per-chunk BM25 + semantic search with RRF fusion and cross-encoder reranking)
7. **Judge** — LLM judges borderline candidates (parallel; only applies to fallback chunks in query-gen mode, since query-gen chunks bypass borderline classification)
8. **Ground** — LLM extracts evidence passages and confidence (parallel, multi-pass); each quote is then verified against the same-document chunks behind the context sent to the model
9. **Variant ground** — For collapsed parent risks that survived grounding, a specialized LLM call selects only the specifically evidenced variant sub-types
10. **Merge** — Deduplicate across chunks, keep top-3 evidence spans
11. **Expand** — Sibling expansion: found risks are expanded to parent siblings + cross-taxonomy mappings, then grounded against relevant document chunks (parallel)
12. **Causal synthesis** — LLM synthesizes threat-source → threat → vulnerability → consequence → impact chains per matched risk (parallel; disable with `--no-causal-synthesis`; `--no-grounding` skips it too, since an ungrounded match carries no evidence to synthesize from). Each risk records why synthesis produced no chain (`causal_status`: `no_evidence`, `empty_answer`, `validation_exhausted`, or a `disabled_*` value naming the skip reason), and each causal field records whether the LLM generated it or the built-in tables supplied it (`causal_provenance`)
13. **Mitigations** — CLI post-processing: enriches results with mitigation actions and risk cross-maps from Nexus (not part of the extraction pipeline). Fills causal fields the synthesis left empty from the static YAML tables, marking them `catalog` in `causal_provenance`, with the catalog entry's risk ID

### Two-Tier Evaluation

The pipeline extracts **risk-level** risks (IBM Risk Atlas, Credo UCF, AIR 2024, MIT AI Risk Repository — ~486 specific risks). Evaluation runs at two tiers:

- **Tier 1 (risk-level)**: precision/recall/F1 on exact risk ID matches against ground truth
- **Tier 2 (category-level)**: risk IDs are mapped to category-level taxonomies (NIST AI RMF, OWASP Top 10 LLM, OWASP ASI) via a static SSSOM cross-taxonomy mapping (`src/asago_policy_mapper/data/risk_to_category.sssom.tsv`), then precision/recall/F1 is computed per category taxonomy

Category-level eval answers "did we find the right risk themes?" — more forgiving than risk-level since finding *any* bias-related risk satisfies the NIST `harmful-bias-or-homogenization` category.

Per-taxonomy and category-level scores report `null` for a metric that is undefined for that slice: precision when nothing was extracted, recall when nothing was expected. These are shown as `—` in reports and are not logged to MLflow, so they can't be mistaken for a genuine 0.0. F1 is still 0.0 for such one-sided slices, since the result was wrong.

### Cross-Taxonomy Mapping

`src/asago_policy_mapper/data/risk_to_category.sssom.tsv` is a static SSSOM file mapping 486 risk-level risks to 4 category-level taxonomies (NIST AI RMF 12 risks, OWASP LLM 10 risks, AILuminate 12 risks, OWASP ASI 10 risks). Built from Nexus mapping files + manually reviewed gap-fill for IBM agentic risks, Credo, MIT, and AIR 2024 (314 risks via group-level inheritance). Contains 802 entries; only strong predicates (exact/close/broadMatch) are used at eval time — relatedMatch is excluded.

### Mitigation Index

`src/asago_policy_mapper/data/atlas_risk_to_actions.yaml` maps 80 Atlas risk IDs to ~552 recommended mitigation actions across 3 frameworks:

- **OWASP LLM Top 10 v2.0** (114 action-risk links) — `src/asago_policy_mapper/data/owasp_llm_2.0_actions_data.yaml`
- **NIST AI RMF 600-1** (338 action-risk links) — `src/asago_policy_mapper/data/nist_ai_rmf_actions_to_atlas_data.yaml`
- **AIUC-1** (100 action-risk links) — `src/asago_policy_mapper/data/aiuc1_actions_to_atlas_data.yaml`

All mappings are direct `hasRelatedRisk: atlas-*` — no transitive cross-framework hops. Each action is categorized as `technical`, `operational`, or `governance` via rules in `src/asago_policy_mapper/data/mitigation_categories.yaml`. Regenerate after data file changes: `python scripts/build_mitigation_index.py`

### Prompt Templates

LLM prompts are Jinja2 templates in `src/asago_policy_mapper/templates/prompts/` (rendered by `prompts.py::render_prompt()`). Each prompt requires a `*_user.j2` template and may optionally define a `*_system.j2` template; current prompt names with user templates are `judge_risk`, `judge_risk_gepa_demos`, `generate_queries`, `ground_evidence`, `ground_variants`, `ground_group`, and `causal_synthesis`.

## LLM Integration

All LLM calls go through `llm.py`, which wraps the plain OpenAI SDK client with a structured-output layer: `response_model=SomePydanticModel` is sent as a `json_schema` `response_format` (or `json_object` with the schema in the prompt for endpoints without schema support) and the JSON content is validated locally against the Pydantic model. `TokenTracker` accumulates token usage across pipeline stages; `LLMConfig` holds connection details.

The structured-output mode is selected by `create_client`'s `mode` argument, or by the `POLICY_MAPPER_STRUCTURED_OUTPUT_MODE` environment variable when no argument is passed (`json_schema`, the default; `json`, schema-in-prompt without server-side grammar; `json_schema_with_prompt`, both). On vLLM endpoints, `json_schema` enables server-side guided decoding, which measured −16.1% tokens but −0.016 micro-F1 on the 27-policy battery versus the instructor-era schema-in-prompt wire format (2026-11-05, `experiments/EXPERIMENT_LOG.md`; the `json_schema_with_prompt` arm reuses that wire format's instructor schema block while keeping guided decoding, at −0.014 micro-F1 and −1.1% tokens). The `json` mode sends a `json_object` `response_format` plus a "Respond with a single JSON object that matches this JSON schema exactly:" schema-in-prompt instruction; it keeps decoding unconstrained but has not been battery-measured against the instructor-era wire format.

- Automatic retry on validation errors (appends error hint), context overflow detection (reduces the configured output-token parameter), and prompt truncation on incomplete output. A prompt shortened after a truncated answer stays shortened across overflow retries, and each shortening is recorded on the call's `llm_calls` entry (`prompt_shortenings`: attempt, message index, character counts before/after, sha256 of both, reason `incomplete_output`) and in the output-truncation incidents' character counts. The shortenings travel with the call's own result — the returned model, or the escaped exception when a call fails after shortening — so a failed call's partial shortenings reach its record too
- The SDK's transport retry count and timeout are set explicitly on the OpenAI client: `LLMConfig.sdk_max_retries` and `LLMConfig.sdk_timeout_s` (defaults `POLICY_MAPPER_SDK_MAX_RETRIES`, `POLICY_MAPPER_SDK_TIMEOUT_S`, read at client build only — a run that builds no client never parses them; unset values pass the SDK's own `DEFAULT_MAX_RETRIES`/`DEFAULT_TIMEOUT`). They configure the transport only, never a completion request, and are independent of the mapper's validation retries (`LLMConfig.max_retries` / `--max-retries`). Validation rejects negative retries, non-finite or non-positive timeouts, and retry counts that are not plain integers (fractional values or booleans), at `LLMConfig` construction and client build alike; an unparseable env value raises an error naming the variable and the bad value, and a parseable but invalid one fails with the same field-named error as a bad constructor value
- `LLMConfig.max_tokens` (default 8192) is always sent on chat completions. Without this, vLLM treats omitted `max_tokens` as “fill the remaining context”, so grounding calls can generate for tens of minutes. Override the budget with `--max-tokens`, `POLICY_MAPPER_MAX_OUTPUT_TOKENS`, or `--max-context`.
- The output-token parameter defaults to `max_tokens` for vLLM compatibility. For endpoints that require OpenAI's newer parameter, set `--output-token-parameter max_completion_tokens` or `POLICY_MAPPER_OUTPUT_TOKEN_PARAMETER=max_completion_tokens`. Only the selected parameter is sent.
- An optional processing tier can be passed unchanged to the LLM endpoint with `--service-tier` or `POLICY_MAPPER_SERVICE_TIER`. For OpenAI, current examples include `default` (Standard), `flex`, and `fast`/`priority` (Fast mode); other API-compatible endpoints may support different values. If omitted, no parameter is sent and the endpoint/project default is used. This applies to LLM chat-completion calls; Batch API jobs are not currently supported by the mapper.
- Grounding splits candidate lists into `--grounding-batch-size` risks per call (default 15) so structured JSON fits in the output budget.
- Sampling parameters (`temperature`, `top_p`, `top_k`) are injected by the tracking wrapper from `LLMConfig` defaults — call sites don't set them directly. `top_k` is passed via `extra_body` for vLLM compatibility.
- All LLM calls default to `temperature=0.0`; override with `--temperature`, `--top-p`, `--top-k` CLI flags (e.g. `--temperature 1.0 --top-p 0.95 --top-k 64` for Gemma 4)

## Recommended Models

The pipeline uses three models: a **bi-encoder** for initial semantic retrieval, a **cross-encoder** for reranking, and an **LLM** for judging and grounding. The defaults run locally without GPU, but quality improves significantly with better models served remotely via vLLM.

### Quick Reference

| Tier | Bi-encoder | Cross-encoder | How to run | IR F1 |
|------|-----------|--------------|------------|-------|
| **Best quality** | Qwen3-Embedding-4B | GTE-reranker-modernbert-base | GPU cluster via vLLM | 0.465 |
| **Good quality** | google/EmbeddingGemma-300M | GTE-reranker-modernbert-base | GPU cluster via vLLM | 0.443 |
| **Local (no GPU)** | all-mpnet-base-v2 | ms-marco-MiniLM-L-12-v2 | CPU, runs anywhere | 0.351 |

F1 scores are from IR-only evaluation (no LLM judge/grounding) on 27 policies. With LLM stages enabled, the local default achieves F1=0.719 end-to-end; with sibling expansion (`--expand-siblings`), Qwen3+GTE achieves F1=0.753.

### Bi-encoders

**Qwen3-Embedding-4B** (recommended) — instruction-aware, 2560-dim, 8K context. Best first-stage retrieval: higher precision than other bi-encoders at comparable recall. Requires a query instruction and remote serving via vLLM.

**google/EmbeddingGemma-300M** — 300M params, good quality without instructions. Slightly better recall than mpnet (0.895 vs 0.871).

**all-mpnet-base-v2** (default) — 110M params, runs locally on CPU. Good baseline but instruction-unaware.

### Cross-encoders

**Alibaba-NLP/gte-reranker-modernbert-base** (recommended) — AUC=0.759 on pipeline-mined negatives. Genuinely discriminates relevant from irrelevant candidates. Outputs calibrated scores (no sigmoid needed). Serve via vLLM's `/v1/score` endpoint.

**cross-encoder/ms-marco-MiniLM-L-12-v2** (default) — AUC=0.498 on pipeline-mined negatives (essentially random). Functions as a volume reduction filter rather than a semantic discriminator. Runs locally. Works well enough end-to-end because the LLM grounding stage provides the actual precision filtering.

### ColBERT

ColBERT late-interaction models are supported via `--colbert-model` (replaces bi-encoder + cross-encoder with a single model using MaxSim scoring). ColBERT models are local-only — vLLM returns pooled embeddings, not token-level.

### Configuration Examples

Pass a **model name** to run locally (downloaded on first use), or a **URL** to use a remote model served via vLLM.

**Authentication:** Remote endpoints typically require an API key. Pass it via flag or env var:

| Flag | Env var | Description |
|------|---------|-------------|
| `--api-key` | `POLICY_MAPPER_API_KEY` | LLM API key |
| `--bi-encoder-api-key` | `POLICY_MAPPER_BI_ENCODER_API_KEY` | Bi-encoder API key |
| `--bi-encoder-model` | `POLICY_MAPPER_BI_ENCODER_MODEL` | Bi-encoder endpoint URL or local model name |
| `--bi-encoder-model-name` | `POLICY_MAPPER_BI_ENCODER_MODEL_NAME` | Explicit remote bi-encoder model name |
| `--cross-encoder-model` | `POLICY_MAPPER_CROSS_ENCODER_MODEL` | Cross-encoder endpoint URL or local model name |
| `--cross-encoder-model-name` | `POLICY_MAPPER_CROSS_ENCODER_MODEL_NAME` | Explicit remote cross-encoder model name |

If the model name differs from what can be derived from the endpoint URL (e.g. the hostname prefix), use `--bi-encoder-model-name` and `--cross-encoder-model-name` to set it explicitly. A bare IP host derives a meaningless name (the first octet), so always set the name for those endpoints.

`--cross-encoder-type` selects the remote reranker API: `score` (default, POSTs `{text_1, text_2}` to `/v1/score`), `rerank` (POSTs `{model, query, documents}` to `/v1/rerank`, as served by vLLM for Qwen3-Reranker), or `generative` (logprob scoring through `/v1/completions`). The `rerank` type raises on HTTP errors and on responses that omit a document, so a failing reranker never produces silent zero scores. Extraction metadata records `cross_encoder_type` and `cross_encoder_model_name`.

When the `generative` reranker returns neither a "yes" nor a "no" probability for a candidate, that candidate counts as unscored rather than receiving a made-up 0.5 score. Unscored candidates join the chunk's borderline list—capped at `--top-n-judge` per chunk, like other borderline candidates—and go to the judge; with `--no-judge` they are auto-promoted like other borderline candidates, and serialize with `confidence: null` ("not calculated"), never 0.0. The rider cap is independent of the scored borderline selection, not a share of it: unscored riders add up to `--top-n-judge` more judge candidates on top of the scored borderline ones, so a chunk's combined judge batch can reach twice `--top-n-judge` in rank mode (and threshold mode sends every scored candidate between the thresholds to the judge, with riders on top). Each chunk's summary reports how many candidates were unscored as `rerank_unscored`. A rerank call that leaves a majority of its candidates unscored raises a `RuntimeError`: that means the reranker is broken, not chatty.

Reusable, secret-free environment templates are provided for the recommended GPU configuration and the OpenAI cloud configuration:

- [`examples/env/best-quality.env.example`](examples/env/best-quality.env.example)
- [`examples/env/openai-cloud.env.example`](examples/env/openai-cloud.env.example)

Each file is a tracked template, not a runtime configuration. Copy the one you want to the ignored `.env` file at the repository root—or merge its settings into an existing `.env`—replace the placeholders there, and run the commented command with `uv --env-file .env`. Never commit the local `.env` containing real API keys.

**Best quality** (Qwen3 + GTE, both on GPU cluster):

```bash
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url https://llm-serving.example.com/v1 --model my-model \
  --api-key $LLM_API_KEY \
  --bi-encoder-model https://qwen3-embedding-serving.example.com/v1 \
  --bi-encoder-model-name Qwen3-Embedding-4B \
  --bi-encoder-api-key $EMBEDDING_API_KEY \
  --cross-encoder-model https://gte-reranker-serving.example.com/v1/score \
  --query-instruction "Instruct: Given a text passage from an AI governance policy document, retrieve AI risk descriptions that are relevant to the concepts, requirements, or concerns discussed in the passage\nQuery: " \
  --expand-siblings
```

**Good quality** (EmbeddingGemma + GTE, remote):

```bash
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url https://llm-serving.example.com/v1 --model my-model \
  --api-key $LLM_API_KEY \
  --bi-encoder-model https://embeddinggemma-serving.example.com/v1 \
  --bi-encoder-api-key $EMBEDDING_API_KEY \
  --cross-encoder-model https://gte-reranker-serving.example.com/v1/score
```

**Local with GTE reranker** (bi-encoder local, cross-encoder local — needs GPU for GTE):

```bash
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url http://localhost:8000/v1 --model my-model \
  --cross-encoder-model Alibaba-NLP/gte-reranker-modernbert-base
```

**Local defaults** (no GPU needed, models downloaded automatically):

```bash
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url http://localhost:8000/v1 --model my-model
```

**IR-only** (no LLM needed — useful for quick evaluation):

```bash
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --no-judge --no-grounding
```

**OpenAI cloud model** (GPT-6 Luna + OpenAI embeddings, no cross-encoder):

```bash
export OPENAI_API_KEY="..."
export POLICY_MAPPER_MAX_OUTPUT_TOKENS=8192
export POLICY_MAPPER_OUTPUT_TOKEN_PARAMETER=max_completion_tokens
# Optional: default, flex, fast, or priority. Omit to use the project setting.
export POLICY_MAPPER_SERVICE_TIER=default
# Optional: SDK transport retries. Omit both this and the timeout to use the
# SDK's own defaults. Setting POLICY_MAPPER_SDK_TIMEOUT_S replaces the whole
# timeout, including the default 5-second connect phase, with one flat value.
export POLICY_MAPPER_SDK_MAX_RETRIES=2

uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url https://api.openai.com/v1 \
  --model gpt-6-luna \
  --api-key "$OPENAI_API_KEY" \
  --temperature 1.0 \
  --bi-encoder-model https://api.openai.com/v1 \
  --bi-encoder-model-name text-embedding-3-large \
  --bi-encoder-api-key "$OPENAI_API_KEY" \
  --no-cross-encoder \
  --query-instruction ""
```

This project currently uses OpenAI's Chat Completions integration for the LLM. The explicit output-token setting selects `max_completion_tokens`, while `--query-instruction ""` disables the taxonomy-specific embedding instruction. See the [official GPT-6 Luna model documentation](https://developers.openai.com/api/docs/models/gpt-6-luna) for model and endpoint details.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The risk catalog ships with the [`ai-atlas-nexus`](https://pypi.org/project/ai-atlas-nexus/) PyPI package, pinned in `pyproject.toml` — no local clone is needed. `uv sync` installs the pinned version and its data together, so the catalog and the ontology models always match.

The catalog content is pinned by tests: `tests/test_nexus_pin_equivalence.py` asserts the filtered population (560 risks), the per-taxonomy histogram and a sha256 fingerprint over the sorted per-risk `id`, `taxonomy`, `name` and `description` triples, so an upgrade that changes any of them fails the suite instead of shifting retrieval results silently. When you upgrade the pin deliberately, review the catalog diff (the slow test in that file compares old vs new content when `NEXUS_PIN_EQUIVALENCE_DIR` points at the old tree), then update the expected counts and fingerprint together — the re-measure command is in the file's comments.

Optional override: `NEXUS_BASE_DIR` env var or `--nexus-base-dir` flag points the pipeline at a local [ai-atlas-nexus](https://github.com/IBM/ai-atlas-nexus) clone checkout instead (an escape hatch for experimenting with unreleased data). The clone must be laid out like a checkout (`<clone>/src/ai_atlas_nexus/data`), and its data files are validated at startup against the ontology models of the installed library version — a mismatch fails with pydantic validation errors. An empty value behaves exactly like unset.

## Usage

### Extract risks from a policy document

```bash
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url http://localhost:8000/v1 \
  --model my-model
```

Outputs `risk-extraction.json` and `risk-extraction.html` report. Use `--output-format yaml` to get `risk-extraction.yaml` instead, or `--output-format both` for both. The JSON includes an `llm_calls` array with every LLM call (messages, response, timing, `prompt_shortenings`) for analysis; it is written once when the run completes. Each call's `messages` hold the original rendered prompt as the call site passed it — a shortening made inside the client to retry after an incomplete output never rewrites them; the shortened user message actually sent is identified by the last shortening's `sha256_after`. Only the client alters messages on the wire: schema blocks in the schema-in-prompt modes and validation-repair hints are added to requests, never to the record. Each judge call also carries a `decision` log (question id and version, prompt name and the sha256 of its rendered system template, assessor id, rule id, and one item per risk with the raw answers — boolean/probability/no-answer with stable kind strings — the keep flag and the reason). `retrieval_stats.auto_promoted` counts the borderline candidates `--no-judge` promoted (with `llm_judged` then 0), `token_usage.per_stage` breaks token usage down by pipeline stage, and `metadata.structured_output_mode` records the wire format the client resolved.

The result metadata also carries `metadata.run_plan`: the requested retrieval settings (`requested`, every flag as passed), the resolved plan the run actually followed (`effective`: candidate source, reranker, judge mode, the stage gates, and the LLM stages in run order), and `warnings` for options that were redundant or ignored in that combination (for example `--no-judge` with `--no-cross-encoder`). Planned is not executed: a stage listed in the plan may still be skipped at runtime (no client, a catalog without variants). When a flag combination leaves no stage that calls an LLM, `--base-url`/`--model` become optional; when some stage still needs one and the endpoint is missing, the error names exactly those stages. `--rrf-min-score` is a floor, not a switch: it filters fused candidates when the cross-encoder is off (per chunk) and on every query-generation search (which never rerank), and it is ignored in per-chunk cross-encoder mode. Zero drops the per-chunk floor (every fused candidate passes there); the query-generation searches substitute the default 0.015 floor either way. Negative values are rejected at validation. `--judge-context-tokens N` (default 0) gives the judge its own context budget: when positive, the judge reads contexts built under that budget instead of the grounding context, which grounding and the prefilter keep unchanged.

`--prefilter-profile PATH` (env var `POLICY_MAPPER_PREFILTER_PROFILE`) turns on the opt-in pre-grounding filter. `--no-prefilter` turns it off, overriding both the env var and the flag.

**Profile**

- The profile is a YAML mapping of the HTTP probability endpoint's fields (`base_url`, `model`, `api_key_env`, `timeout_s`, `max_batch`) plus `threshold`.
- The API key itself is read from the environment variable named by `api_key_env`, never from the profile.
- `base_url` must be an http(s) URL with a host, and `timeout_s` must be greater than 0.
- An offsite endpoint whose `api_key_env` variable is unset fails at load.
- The filter requires grounding (it is refused with `--no-grounding`) and the `decision` extra.

**Behavior**

- The filter runs once per chunk over the accepted candidates after the judge, using exactly the grounding context.
- It drops candidates whose grounding probability is at or below the threshold.
- Timeouts, invalid answers and assessor exceptions keep the candidate (fail-open).
- Expansion is not blacklisted: `expansion_stats.prefilter_reentered` counts dropped catalog ids expansion proposes again, `prefilter_reentered_grounded` those that then grounded, and `prefilter_reentered_parents` dropped synthetic parents (a dropped parent counts as its member variant ids).

**Output with the filter on**

- `decision_calls` carries, for each chunk:
  - `requests`: the request bodies, one per batch, without credentials. HTTP providers record their exact bodies; the local arm records a digest and length.
  - `responses`: what the assessors record, one entry per batch. Every HTTP provider records its decoded responses, with usage readouts like token spend and truncation. A failed batch records an explicit error object with the reason and HTTP status. Assessors that record none omit the field.
  - the decision log.
- Drops appear in `grounding_filtered_candidates` with `dropped_by: "prefilter"`, their score and the rule's reason.
- `retrieval_stats.prefilter_dropped` counts the drops, and `retrieval_stats.grounding_filtered` counts only candidates grounding itself rejected (the two never overlap).
- `metadata.prefilter` records the assessor, rule, threshold, endpoint host (an HTTP assessor's, whether local or offsite; unset for in-process assessors), offsite flag and fields sent.
- A run with no documents or an empty risk catalog short-circuits before the filter stage and carries none of these fields.
- A filter-on run with nothing to assess carries `decision_calls` as an empty list and `prefilter_ran: true`, the same presence convention `retrieval_stats.prefilter_dropped` uses.
- With the filter off, none of these fields appear and the output is unchanged.

For Jev-protocol (System One Noul) endpoints — TypeSafe's hosted API or any self-hosted Jev-compatible server — `asago_policy_mapper.assessors.jev` provides `JevProbabilityAssessor` over `ProbabilityEndpoint`, translating `{context, cases}` onto `POST /v1/systemone` (chunk context as `state`, one Noul question per case keyed by risk id, and `answers[qid].noul` read back as the score). Like `http`, `provider: jev` requires explicit `base_url`, `model`, and `api_key_env` (for TypeSafe's hosted endpoint, set `base_url: https://api.typesafe.ai`, `model: jev-latest`, `api_key_env: POLICY_MAPPER_JEV_API_KEY`); the key travels in the `Authorization: Bearer` header only, never in a request body or a log. A 200 response carrying an `error` object instead of `answers` marks every case as an error with the error text in the detail; ids in the answers that were not asked are recorded in `unmatched_ids` with the credential redacted, and the mapping declares its `fields_sent` (chunk context, question, criterion, risk name, risk description) so `metadata.prefilter` reports the actual exchange.

For OpenAI Decisions endpoints, `asago_policy_mapper.assessors.openai_decisions` provides `OpenAIDecisionsAssessor` over `ProbabilityEndpoint`: `POST /v1/decisions` with the chunk context as `input` and one `predicate` question per case (using positional wire keys `q0`, `q1`, ... mapped back to risk ids so arbitrary Nexus risk ids encode cleanly), reading each answer's `probability` back by `name`. Like `http` and `jev`, `provider: openai` requires explicit `base_url`, `model`, and `api_key_env` (for OpenAI hosted: `https://api.openai.com`, `gpt-6-luna`, `POLICY_MAPPER_OPENAI_API_KEY`); the key travels in `Authorization: Bearer`. A `refusal` answer maps to an error no-answer.

For Gemini Decisions endpoints, `asago_policy_mapper.assessors.gemini_decisions` provides `GeminiDecisionsAssessor` over `ProbabilityEndpoint`: `POST /v1beta/decisions` with the context as `input` and one `noul` question per case (using positional wire keys `q0`, `q1`, ... mapped back to risk ids), reading `answers[key].noul`. Like the other HTTP providers, `provider: gemini` requires explicit `base_url`, `model`, and `api_key_env` (for Google hosted: `https://generativelanguage.googleapis.com`, `gemini-decision-1`, `POLICY_MAPPER_GEMINI_API_KEY`); the key travels in the `x-goog-api-key` header only, never in the URL.

The profile's optional `provider` key selects the mapping: absent or `http` builds the generic HTTP assessor (the behavior above), `provider: jev` the Jev mapping, `provider: openai` or `provider: gemini` the Decisions mappings, and `provider: laya` the local arm. Every HTTP provider profile (`http`, `jev`, `openai`, `gemini`) declares `base_url`, `model`, and `api_key_env` explicitly so policy text is never routed to an implicit host; an offsite endpoint whose key variable is unset fails at profile load rather than sending policy text unauthenticated. An unknown provider fails validation naming the valid set.

For the Laya local arm, `asago_policy_mapper.assessors.laya` provides `LayaModelConfig` and `LayaProbabilityAssessor`: an in-process assessor (not HTTP) over the laya-mlx typed-decision model, whose `noul` question type returns a calibrated P(true) from one bidirectional pass on Apple Silicon. The default checkpoint is `aac6fef/laya-multilingual-mlx` (1024-token context; the English `aac6fef/laya-mlx` has 512 and truncates our grounding contexts far harder), the default `max_batch` is 16 (bounding the question count per forward pass), and `sends_offsite` is always false — nothing leaves the machine. laya-mlx is an ad-hoc, out-of-band install (`VIRTUAL_ENV=<venv> UV_NO_CONFIG=1 uv pip install laya-mlx`), never in `pyproject.toml` or `uv.lock`, and `uv sync` removes it, so reinstall after syncing. A `provider: laya` profile accepts only `model`, `max_batch` and `threshold`: the arm runs in process, so `base_url`, `api_key_env` and `timeout_s` are refused rather than ignored, and `metadata.prefilter.endpoint_host` stays unset. Its context limit counts state and instructions together and head-truncates oversized states, budgeting each question row independently; the assessor records laya's `usage` (`state_tokens_dropped`, `truncated`) in its exchange, and `decision_calls[].responses` carries it into the run's output so runs can measure the loss. A failed batch records an error object with the exception text.

Each risk records how it was accepted (`accepted_by`: `rank`, `threshold`, `rrf`, `query_gen`, `llm_judge`, `auto_promoted`, or `expansion`), where its confidence came from (`confidence_source`: `cross_encoder`, `colbert`, `rrf`, or `none`), and why its causal chain is missing when it is (`causal_status`: `no_evidence`, `empty_answer`, `validation_exhausted`, or `disabled`). RRF values are ranking scores, not calibrated confidences; null confidence means the score was never calculated for that candidate. Each causal field carries a `causal_provenance` label (`generated` from LLM synthesis or `catalog` from the built-in tables); a field with no label was supplied by neither.

### Evaluate against ground truth

```bash
uv run asago-policy-mapper eval output/ -g evals/ground_truth/policy-name.yaml
```

### Run a battery of extractions

```bash
uv run python run_extract_battery.py batteries/risk-selected.yaml \
  --base-url <base-url> --model <model> -j 6
```

Runs extraction + eval across all policies in the battery config, generates per-run reports and a summary with per-taxonomy heatmaps.

### Advanced Usage

```bash
# Battery with MLflow tracking disabled
uv run python run_extract_battery.py batteries/risk-selected.yaml \
  --base-url <url> --model <model> --no-mlflow

# Battery with custom MLflow experiment name
uv run python run_extract_battery.py batteries/risk-selected.yaml \
  --base-url <url> --model <model> --mlflow-experiment my-experiment

# IR-only mode (no LLM judge/grounding, no --base-url/--model needed)
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --no-judge --no-grounding
uv run python run_extract_battery.py batteries/risk-selected.yaml \
  --no-judge --no-grounding

# Judge only, no grounding (test judge contribution in isolation)
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --no-grounding \
  --base-url <url> --model <model>

# Skip causal synthesis (use static YAML chains)
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --no-causal-synthesis \
  --base-url <url> --model <model>

# Smaller chunks with larger judge context window
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --chunk-max-tokens 256 --judge-context-tokens 512 \
  --base-url <url> --model <model>

# Disable LLM query generation (use raw chunk text for retrieval)
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --no-query-gen \
  --base-url <url> --model <model>

# Warn about loaded risks whose description lacks closing punctuation
# (possible upstream truncation); off by default
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --check-risk-text \
  --base-url <url> --model <model>

# Opt-in pre-grounding filter: drop low-probability candidates before
# grounding (needs the decision extra: uv sync --extra decision)
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --prefilter-profile prefilter.yaml \
  --base-url <url> --model <model>

# Jev (TypeSafe System One or self-hosted Jev-compatible) prefilter: select
# the mapping in the profile with `provider: jev` plus explicit `base_url`,
# `model`, and `api_key_env` (for TypeSafe hosted: https://api.typesafe.ai,
# jev-latest, POLICY_MAPPER_JEV_API_KEY). The API key is read from the env
# var named by api_key_env at runtime, never from code or a profile.
#
#   from asago_policy_mapper.assessors.http_probability import ProbabilityEndpoint
#   from asago_policy_mapper.assessors.jev import JevProbabilityAssessor
#   from asago_policy_mapper.extract.pipeline import GroundingPrefilter
#   from asago_policy_mapper.screening import DropThreshold
#
#   endpoint = ProbabilityEndpoint(base_url="https://api.typesafe.ai", model="jev-latest", api_key_env="POLICY_MAPPER_JEV_API_KEY")
#   assessor = JevProbabilityAssessor(endpoint)
#   prefilter = GroundingPrefilter(assessor=assessor, rule=DropThreshold(assessor, threshold=0.10))
#   # prefilter-jev.yaml
#   provider: jev
#   threshold: 0.10
#
#   uv run asago-policy-mapper extract policy.pdf -o output/ \
#     --prefilter-profile prefilter-jev.yaml --base-url <url> --model <model>

# Rebuild mitigation index (after data file changes)
python scripts/build_mitigation_index.py
```

### Known upstream text defects

Some Nexus risk descriptions are cut mid-sentence upstream. In the CREDO UCF
catalog (`ai_atlas_nexus/data/knowledge_graph/credo.yaml`), `credo-risk-018`
("AI deception") and `credo-risk-045` ("Competitive dynamics") end mid-sentence.
The description of `credo-risk-010` ("Stereotype perpetuation") ends with an
incomplete copy of the `credo-risk-011` text. The source CSV the catalog was
generated from has the same truncation.

When `extract` loads the Nexus catalog, it restores these descriptions from the
Credo AI Unified Control Framework paper (arXiv:2503.05937v1, Appendix A "Risk
taxonomy" table, <https://arxiv.org/abs/2503.05937>). The overrides are in
`taxonomy.py::_DESCRIPTION_OVERRIDES`, keyed by risk ID:

- `credo-risk-018` gets the paper's full sentence (page 22).
- `credo-risk-010` is trimmed to its own first sentence, which is the paper's
  complete description (page 21).
- `credo-risk-045` stays as shipped. The paper cuts this description at the same
  point, so no complete wording is available.

An override applies only while the loaded description still equals the known
truncated text, so a fixed upstream catalog is never overwritten. Vendored Nexus
data files are not modified. Pass `--check-risk-text` to list descriptions that
still lack closing punctuation.

## Custom Taxonomies

You can provide your own risk taxonomy to extract against, alongside or instead of the built-in Nexus taxonomies. Custom risks go through the same retrieval, judging, and grounding pipeline as built-in risks.

### YAML format

```yaml
# Required
taxonomy:
  id: my-taxonomy-id          # unique identifier, appears in extraction results
  name: My Taxonomy Name      # human-readable name
  description: "Optional description of the taxonomy"

# Required: at least one risk
risks:
  - id: my-risk-001           # unique risk identifier
    name: Risk Name            # human-readable name
    description: >-            # description used for retrieval (min 10 chars recommended)
      Full description of what this risk is about. The more detailed
      and specific the description, the better retrieval quality.
    concern: >-                # optional: additional context
      Why this risk matters and what harm it causes.
    risk_type: technical       # optional: "technical", "governance", "non-technical"
```

Required fields per risk: `id`, `name`, `description`. Optional fields: `concern`, `risk_type`.

See `examples/custom-taxonomy-example.yaml` for a complete example with 5 risks.

### CLI usage

```bash
# Extract with a custom taxonomy alongside Nexus risks
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url http://localhost:8000/v1 \
  --model my-model \
  --custom-taxonomy my-risks.yaml

# Multiple custom taxonomies
uv run asago-policy-mapper extract policy.pdf -o output/ \
  --base-url http://localhost:8000/v1 \
  --model my-model \
  --custom-taxonomy risks-a.yaml \
  --custom-taxonomy risks-b.yaml
```

Custom risks appear in extraction results with their taxonomy ID (e.g., `taxonomy: "my-taxonomy-id"`), grouped alongside built-in risks in the output report.

### Validation

The loader validates your YAML before extraction starts:
- Missing or empty required fields produce clear error messages naming the specific risk
- Duplicate risk IDs within the file are rejected
- Very short descriptions (under 10 chars) trigger a warning
- Risk IDs using built-in prefixes (`atlas-`, `nist-`, `owasp-`, etc.) trigger a collision warning

### Limitations

- Custom risks do not have OWASP or NIST cross-taxonomy mappings
- Custom risks do not have mitigations or related actions
- Cross-taxonomy mapping generation for custom risks is not yet supported

## Tests

```bash
# Unit tests (fast, no external dependencies)
uv run pytest tests/ -rs -m "not slow"

# Slow tests (loads embedding models)
uv run pytest tests/ -rs -m slow

# LLM integration tests (requires a local LLM server)
uv run pytest tests/ -rs --test-llm -m llm -v -s --tb=short -W ignore::DeprecationWarning
```

### LLM Integration Tests

Integration tests marked `@pytest.mark.llm` exercise the full extraction pipeline against a real OpenAI-compatible LLM server. They validate pipeline mechanics (structured output, retries, token tracking, multi-stage orchestration) — not output quality.

**With Ollama:**

```bash
ollama pull gemma3:1b
uv run pytest tests/ -rs --test-llm -m llm -v -s --tb=short -W ignore::DeprecationWarning
```

**Configuration:**

| Env var | Default | Description |
|---------|---------|-------------|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible API endpoint |
| `LLM_MODEL` | `gemma3:1b` | Model name (Ollama tag) |
| `LLM_REQUIRE_SERVER` | `0` | Set to `1` to fail instead of skip when the server does not respond |

A session probe requires a model list and a valid structured completion before the LLM tests start.
Each probe request has a 60-second timeout and no automatic retries.
Tests skip when no server responds, unless `LLM_REQUIRE_SERVER=1`.
Missing models and failed inference always fail the tests.

CI requires the server and stops after the first failure.
The Ollama job uploads an `ollama-diagnostics-<run_id>-<attempt>` artifact on success or failure, with seven-day retention.
The artifact contains:

- CPU, memory, kernel, Python, and uv details.
- The Ollama version, model metadata, and model download log.
- The complete Ollama debug log, which includes output from the inference backend.

The job also prints the final 200 lines of the Ollama log on failure.

## License

Apache License 2.0
