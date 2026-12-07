from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from asago_policy_mapper.extract.models import ScoredCandidate

logger = logging.getLogger(__name__)

_DEFAULT_BI_ENCODER = "all-mpnet-base-v2"
_DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-12-v2"

_SIGMOID_MODELS = {"cross-encoder/ms-marco-MiniLM-L-12-v2", "cross-encoder/ms-marco-electra-base"}
_NLI_MODELS = {
    "cross-encoder/nli-deberta-v3-base",
    "cross-encoder/nli-deberta-v3-large",
    "cross-encoder/nli-deberta-v3-small",
}


def _is_remote(model: str) -> bool:
    return model.startswith("http://") or model.startswith("https://")


def _parse_remote_url(url: str) -> tuple[str, str]:
    """Parse a remote model URL into (base_url ending in /v1, model_name).

    Accepts URLs with or without trailing endpoint paths (/embeddings, /score).
    Extracts model_name from hostname pattern '{name}-model-serving.apps...'.
    Falls back to querying /v1/models if the pattern doesn't match.
    """
    from urllib.parse import urlparse

    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"

    path = parsed.path.rstrip("/")
    for suffix in ("/embeddings", "/score", "/rerank"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    if not path.endswith("/v1"):
        path = path.rstrip("/") + "/v1"
    base_url = base + path

    hostname = parsed.hostname or ""
    if "-model-serving" in hostname:
        model_name = hostname.split("-model-serving")[0]
    else:
        model_name = hostname.split(".")[0]
    return base_url, model_name


class _RemoteBiEncoder:
    """Wraps a vLLM /v1/embeddings endpoint via the OpenAI SDK.

    Supports instruction-aware models (e.g. Qwen3-Embedding) via
    query_instruction. When set, queries are prefixed with the instruction
    but documents (corpus) are encoded without it.
    """

    def __init__(
        self,
        url: str,
        batch_size: int = 64,
        query_instruction: str = "",
        api_key: str = "none",
        model_name: str | None = None,
    ):
        from openai import OpenAI

        base_url, derived_model = _parse_remote_url(url)
        self._model = model_name if model_name else derived_model
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._batch_size = batch_size
        self._query_instruction = query_instruction

    def _format_query(self, text: str) -> str:
        if self._query_instruction:
            return f"Instruct: {self._query_instruction}\nQuery:{text}"
        return text

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(
                model=self._model,
                input=batch,
            )
            sorted_data = sorted(response.data, key=lambda d: d.index)
            all_embeddings.extend(d.embedding for d in sorted_data)
        arr = np.array(all_embeddings, dtype=np.float32)
        if normalize:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        return arr

    def encode_query(self, text: str, normalize: bool = True) -> np.ndarray:
        query = self._format_query(text)
        response = self._client.embeddings.create(
            model=self._model,
            input=[query],
        )
        arr = np.array(response.data[0].embedding, dtype=np.float32)
        if normalize:
            norm = np.linalg.norm(arr)
            if norm > 0:
                arr = arr / norm
        return arr


class _RemoteCrossEncoder:
    """Wraps a vLLM /v1/score or /v1/rerank endpoint via httpx.

    api_type "score" posts {text_1, text_2} to {base}/score; "rerank" posts
    {query, documents} to {base}/rerank. An explicit model_name overrides the
    name derived from the URL hostname, which is wrong for bare IP hosts.
    """

    _API_TYPES = ("score", "rerank")

    def __init__(self, url: str, api_type: str = "score", model_name: str | None = None):
        import httpx

        if api_type not in self._API_TYPES:
            raise ValueError(f"Unknown cross-encoder api_type {api_type!r}; expected one of {self._API_TYPES}")
        base_url, derived_model = _parse_remote_url(url)
        self._api_type = api_type
        self._model = model_name if model_name else derived_model
        self._endpoint_url = f"{base_url}/{api_type}"
        self._client = httpx.Client(timeout=120.0)

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.array([])
        # pairs are (risk_desc, chunk_text) — all share the same chunk_text
        # which acts as the query; the risk descriptions are the documents.
        query = pairs[0][1]
        documents = [p[0] for p in pairs]
        if self._api_type == "rerank":
            payload: dict = {"model": self._model, "query": query, "documents": documents}
        else:
            payload = {"model": self._model, "text_1": query, "text_2": documents}
        response = self._client.post(self._endpoint_url, json=payload)
        response.raise_for_status()
        data = response.json()
        if self._api_type == "rerank":
            return self._scores_from_rerank(data, len(documents))
        scores_data = sorted(data["data"], key=lambda d: d["index"])
        return np.array([d["score"] for d in scores_data], dtype=np.float64)

    @staticmethod
    def _scores_from_rerank(data: dict, expected: int) -> np.ndarray:
        # /rerank returns results sorted by score, so index is the only link to input order.
        scores = np.full(expected, np.nan, dtype=np.float64)
        for item in data["results"]:
            scores[item["index"]] = item["relevance_score"]
        if np.isnan(scores).any():
            raise ValueError(
                f"rerank response covers {int(np.isfinite(scores).sum())} of {expected} documents; "
                "refusing to fill missing scores"
            )
        return scores


_GENERATIVE_RERANKER_INSTRUCTION = (
    "Given a text passage from an AI governance policy document, determine "
    "whether the document is relevant to the AI risk description"
)

_GENERATIVE_RERANKER_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
)


class _RemoteGenerativeReranker:
    """Wraps a generative reranker (e.g. Qwen3-Reranker) via /v1/completions with logprobs.

    Uses raw completions with a manually constructed prompt to avoid vLLM
    chat template issues with the Qwen3 reranker's enable_thinking parameter.
    """

    def __init__(self, url: str, model_name: str | None = None):
        import httpx

        base_url, derived_model = _parse_remote_url(url)
        self._model = model_name if model_name else derived_model
        self._completions_url = base_url + "/completions"
        self._client = httpx.Client(timeout=120.0)

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        import math

        if not pairs:
            return np.array([])
        scores = []
        for risk_desc, chunk_text in pairs:
            prompt = (
                f"<|im_start|>system\n{_GENERATIVE_RERANKER_SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n"
                f"<Instruct>: {_GENERATIVE_RERANKER_INSTRUCTION}\n\n"
                f"<Query>: {chunk_text}\n\n"
                f"<Document>: {risk_desc}"
                f"<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            response = self._client.post(
                self._completions_url,
                json={
                    "model": self._model,
                    "prompt": prompt,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": 5,
                },
            )
            response.raise_for_status()
            data = response.json()
            top = data["choices"][0].get("logprobs", {}).get("top_logprobs", [{}])[0]
            if "yes" not in top and "no" not in top:
                scores.append(math.nan)
                continue
            true_logprob = top.get("yes", -10.0)
            false_logprob = top.get("no", -10.0)
            true_score = math.exp(true_logprob)
            false_score = math.exp(false_logprob)
            score = true_score / (true_score + false_score) if (true_score + false_score) > 0 else 0.0
            scores.append(score)
        return np.array(scores, dtype=np.float64)


def _maxsim(query_tokens: np.ndarray, doc_tokens: np.ndarray) -> float:
    """ColBERT MaxSim: for each query token, find max cosine similarity with any doc token, then sum."""
    sim = np.dot(query_tokens, doc_tokens.T)
    return float(sim.max(axis=1).sum())


def _rrf_fuse(
    results_a: list[ScoredCandidate],
    results_b: list[ScoredCandidate],
    rrf_k: int = 60,
) -> tuple[dict[str, float], dict[str, ScoredCandidate], dict[str, int]]:
    rrf_scores: dict[str, float] = {}
    candidate_data: dict[str, ScoredCandidate] = {}
    bm25_ranks: dict[str, int] = {}

    for rank, c in enumerate(results_a, 1):
        rrf_scores[c.risk_id] = rrf_scores.get(c.risk_id, 0) + 1 / (rrf_k + rank)
        candidate_data[c.risk_id] = c
        bm25_ranks[c.risk_id] = rank

    for rank, c in enumerate(results_b, 1):
        rrf_scores[c.risk_id] = rrf_scores.get(c.risk_id, 0) + 1 / (rrf_k + rank)
        if c.risk_id not in candidate_data:
            candidate_data[c.risk_id] = c

    return rrf_scores, candidate_data, bm25_ranks


def _make_score_normalizer(*, is_nli=False, apply_sigmoid=False):
    if is_nli:

        def normalize(raw):
            if raw.ndim == 2:
                exp_scores = np.exp(raw - np.max(raw, axis=1, keepdims=True))
                softmax = exp_scores / exp_scores.sum(axis=1, keepdims=True)
                return softmax[:, -1]
            return raw

        return normalize
    elif apply_sigmoid:

        def normalize(raw):
            return 1.0 / (1.0 + np.exp(-raw))

        return normalize
    else:

        def normalize(raw):
            return np.clip(raw.astype(np.float64), 0.0, 1.0)

        return normalize


def _load_colbert(model_name, descriptions):
    if _is_remote(model_name):
        raise ValueError(
            "ColBERT models cannot be served remotely (vLLM returns pooled "
            "embeddings, not token-level). Use --bi-encoder-model for remote "
            "embedding models."
        )
    import torch

    colbert = SentenceTransformer(
        model_name,
        model_kwargs={"torch_dtype": torch.bfloat16},
    )
    raw = colbert.encode(
        descriptions,
        output_value="token_embeddings",
        show_progress_bar=False,
        batch_size=32,
    )
    doc_embeddings = []
    for emb in raw:
        arr = emb.cpu().float().numpy() if hasattr(emb, "cpu") else np.array(emb, dtype=np.float32)
        arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
        doc_embeddings.append(arr)
    logger.info("ColBERT index built: %d risks, %s", len(descriptions), model_name)
    return colbert, doc_embeddings


def _load_bi_encoder(model_name, descriptions, query_instruction="", api_key="none", remote_model_name=None):
    t0 = time.monotonic()
    if _is_remote(model_name):
        logger.info(
            "Embedding %d risk descriptions via remote bi-encoder %s",
            len(descriptions),
            remote_model_name or model_name,
        )
        remote = _RemoteBiEncoder(
            model_name, query_instruction=query_instruction, api_key=api_key, model_name=remote_model_name
        )
        try:
            embeddings = remote.encode(descriptions, normalize=True)
        except Exception as e:
            raise RuntimeError(f"Failed to encode corpus via remote bi-encoder at {model_name}: {e}") from e
        logger.info(
            "Remote bi-encoder index built: %d risks, %s (%.1fs)",
            len(descriptions),
            model_name,
            time.monotonic() - t0,
        )
        return None, remote, embeddings
    logger.info("Loading local bi-encoder %s", model_name)
    local = SentenceTransformer(model_name)
    embeddings = local.encode(descriptions, normalize_embeddings=True, show_progress_bar=False)
    logger.info(
        "Local bi-encoder index built: %d risks, %s (%.1fs)",
        len(descriptions),
        model_name,
        time.monotonic() - t0,
    )
    return local, None, embeddings


def _load_cross_encoder(model_name, cross_encoder_type="score", cross_encoder_model_name=None):
    if _is_remote(model_name):
        if cross_encoder_type == "generative":
            logger.info("Remote generative reranker: %s", model_name)
            return None, _RemoteGenerativeReranker(model_name, model_name=cross_encoder_model_name), False, False
        logger.info("Remote cross-encoder (%s): %s", cross_encoder_type, model_name)
        return (
            None,
            _RemoteCrossEncoder(model_name, api_type=cross_encoder_type, model_name=cross_encoder_model_name),
            False,
            False,
        )
    local = CrossEncoder(model_name)
    logger.info("Local cross-encoder: %s", model_name)
    return local, None, model_name in _SIGMOID_MODELS, model_name in _NLI_MODELS


def _should_rerank(rerank: bool | None, rrf_min_score: float) -> bool:
    """Tell whether hybrid_search reranks its fused candidates.

    An explicit ``rerank`` decides; with ``None`` the historical rule
    applies (rerank if and only if the RRF floor is non-positive). Every
    call site in the repository passes ``rerank`` explicitly, so
    ``rrf_min_score`` only sets a floor there.
    """
    if rerank is not None:
        return rerank
    return rrf_min_score <= 0


def _rerank_pairs(is_nli: bool, text: str, candidates: list[ScoredCandidate]) -> list[tuple[str, str]]:
    """Build the cross-encoder pairs: NLI models take (text, statement), score models the reverse."""
    if is_nli:
        return [(text, f"This text discusses {c.risk_name}") for c in candidates]
    return [(f"{c.risk_name}: {c.risk_description}", text) for c in candidates]


def _partition_scored(
    candidates: list[ScoredCandidate], scores: np.ndarray
) -> tuple[list[tuple[ScoredCandidate, float]], list[ScoredCandidate]]:
    """Split candidates into finite-scored pairs and unscored candidates."""
    finite_scored: list[tuple[ScoredCandidate, float]] = []
    unscored: list[ScoredCandidate] = []
    for c, score in zip(candidates, scores):
        if np.isfinite(score):
            finite_scored.append((c, float(score)))
        else:
            logger.warning("Candidate %s unscored by reranker", c.risk_id)
            unscored.append(c)
    return finite_scored, unscored


def _reject_majority_unscored(unscored: list[ScoredCandidate], total: int) -> None:
    """Refuse to rank when the reranker left most candidates unscored."""
    if len(unscored) > total // 2:
        raise RuntimeError(
            f"Reranker left {len(unscored)} of {total} candidates unscored; check the reranker endpoint and model"
        )


def _select_scored(finite_scored: list[tuple[ScoredCandidate, float]], top_k: int) -> list[ScoredCandidate]:
    """Take the top-k finite-scored candidates, stamping source and clearing rerank_unscored."""
    scored = sorted(finite_scored, key=lambda x: x[1], reverse=True)
    return [
        c.model_copy(
            update={"cross_encoder_score": float(score), "rerank_source": "cross_encoder", "rerank_unscored": False}
        )
        for c, score in scored[:top_k]
    ]


def _mark_unscored(unscored: list[ScoredCandidate]) -> list[ScoredCandidate]:
    """Mark unscored candidates explicitly without using NaN in domain models."""
    return [
        c.model_copy(update={"cross_encoder_score": 0.0, "rerank_source": None, "rerank_unscored": True})
        for c in unscored
    ]


def _measured_scores(candidates: list[ScoredCandidate], scores: np.ndarray) -> dict[str, float]:
    """Map every candidate id the reranker scored to its measured score.

    The rerank window can be larger than the top-k slice the pipeline keeps;
    BM25 rescue re-admits sliced-out candidates, and their measured score
    must survive that slice.
    """
    measured: dict[str, float] = {}
    for c, score in zip(candidates, scores):
        s = float(score)
        if np.isnan(s) or np.isinf(s):
            continue
        measured[c.risk_id] = s
    return measured


def _stamp_rerank_score(
    candidate: ScoredCandidate,
    score: float | None,
    source: str,
    **extra: Any,
) -> ScoredCandidate:
    """Return a copy of ``candidate`` stamped with ``score``/``source`` (or unmeasured 0.0/None)."""
    update: dict[str, Any] = {
        **extra,
        "cross_encoder_score": score if score is not None else 0.0,
        "rerank_source": source if score is not None else None,
    }
    return candidate.model_copy(update=update)


def _bm25_rescued_candidates(
    candidates: list[ScoredCandidate],
    exclude_ids: set[str],
    bm25_rescue_rank: int,
    measured_scores: dict[str, float],
    source: str,
) -> list[ScoredCandidate]:
    """Return top-BM25 candidates outside ``exclude_ids``, preserving any measured rerank score."""
    if bm25_rescue_rank <= 0:
        return []
    return [
        _stamp_rerank_score(c, measured_scores.get(c.risk_id), source)
        for c in candidates
        if c.risk_id not in exclude_ids and 0 < c.bm25_rank <= bm25_rescue_rank
    ]


def _merge_rrf_fields(candidate: ScoredCandidate, source: ScoredCandidate | None) -> ScoredCandidate:
    if source is None:
        return candidate
    return candidate.model_copy(
        update={
            "rrf_score": source.rrf_score,
            "bm25_rank": source.bm25_rank,
            "embedding_distance": source.embedding_distance,
        }
    )


def _rescue_and_merge_scores(
    reranked: list[ScoredCandidate],
    rrf_candidates: list[ScoredCandidate],
    bm25_rescue_rank: int,
    measured_scores: dict[str, float],
) -> list[ScoredCandidate]:
    """Merge rerank results with BM25 rescue, keeping measured scores.

    ``measured_scores`` is required: a caller that omits it would treat
    every rescued candidate as unmeasured and stamp the placeholder 0.0 as
    if the reranker never ran — the exact lie the map exists to prevent.
    """
    rescued = _bm25_rescued_candidates(
        rrf_candidates,
        {c.risk_id for c in reranked},
        bm25_rescue_rank,
        measured_scores,
        "cross_encoder",
    )
    rrf_lookup = {c.risk_id: c for c in rrf_candidates}
    return [_merge_rrf_fields(c, rrf_lookup.get(c.risk_id)) for c in (*reranked, *rescued)]


class _SyntheticRisk:
    """Minimal stand-in with the same attributes RiskIndex reads."""

    def __init__(self, *, id, name, description, concern, isPartOf, isDefinedByTaxonomy, risk_type):
        self.id = id
        self.name = name
        self.description = description
        self.concern = concern
        self.isPartOf = isPartOf
        self.isDefinedByTaxonomy = isDefinedByTaxonomy
        self.risk_type = risk_type


def _make_synthetic_parent(parent_id, variants) -> _SyntheticRisk:
    """Build the parent entry that replaces a variant group in the index."""
    first = variants[0]
    parent_name = (first.name or "").rsplit(" - ", 1)[0] if " - " in (first.name or "") else first.name or ""
    variant_labels = sorted(
        (v.name or "").rsplit(" - ", 1)[-1] if " - " in (v.name or "") else v.id.rsplit("---", 1)[-1] for v in variants
    )
    description = (
        f"{parent_name}: risk of AI systems involving "
        f"{parent_name.lower()} across categories including "
        f"{', '.join(variant_labels)}."
    )
    return _SyntheticRisk(
        id=parent_id,
        name=f"{parent_name} ({len(variants)} variants)",
        description=description,
        concern=getattr(first, "concern", "") or "",
        isPartOf=getattr(first, "isPartOf", "") or "",
        isDefinedByTaxonomy=getattr(first, "isDefinedByTaxonomy", "") or "",
        risk_type=getattr(first, "risk_type", None),
    )


def _variant_map_entries(variants) -> list[dict]:
    """Record the per-variant metadata the pipeline grounds against."""
    return [
        {
            "risk_id": v.id,
            "name": v.name or "",
            "description": v.description or "",
            "taxonomy": getattr(v, "isDefinedByTaxonomy", "") or "",
        }
        for v in variants
    ]


def _collapse_variants(risks: list) -> tuple[list, dict[str, list[dict]]]:
    """Collapse ``---`` variant risks into parent-level entries for indexing.

    Returns (index_risks, variant_map) where index_risks replaces each variant
    group with a single synthetic parent entry, and variant_map maps each
    parent ID to the metadata of its individual variants.
    """
    from collections import defaultdict

    groups: dict[str, list] = defaultdict(list)
    non_variant = []

    for r in risks:
        if "---" in r.id:
            parent_id = r.id.rsplit("---", 1)[0]
            groups[parent_id].append(r)
        else:
            non_variant.append(r)

    if not groups:
        return risks, {}

    variant_map: dict[str, list[dict]] = {}
    for parent_id, variants in groups.items():
        non_variant.append(_make_synthetic_parent(parent_id, variants))
        variant_map[parent_id] = _variant_map_entries(variants)

    logger.info(
        "Collapsed %d variant risks into %d parent groups (%d index entries)",
        sum(len(v) for v in variant_map.values()),
        len(variant_map),
        len(non_variant),
    )
    return non_variant, variant_map


def _load_encoders(
    self,
    *,
    colbert_model,
    bi_encoder_model,
    cross_encoder_model,
    cross_encoder_type,
    bi_encoder_api_key,
    bi_encoder_model_name,
    cross_encoder_model_name,
    query_instruction,
    descriptions: list[str],
) -> None:
    """Load the ColBERT or bi/cross-encoder stack onto this index."""
    if colbert_model:
        self._colbert, self._colbert_doc_embeddings = _load_colbert(colbert_model, descriptions)
        self._bi_encoder = None
        self._cross_encoder = None
        self._apply_sigmoid = False
        self._is_nli = False
        return

    self._colbert = None
    self._bi_encoder, self._remote_bi_encoder, self._embeddings = _load_bi_encoder(
        bi_encoder_model,
        descriptions,
        query_instruction,
        api_key=bi_encoder_api_key,
        remote_model_name=bi_encoder_model_name,
    )

    if cross_encoder_model:
        self._cross_encoder, self._remote_cross_encoder, self._apply_sigmoid, self._is_nli = _load_cross_encoder(
            cross_encoder_model, cross_encoder_type, cross_encoder_model_name
        )
    else:
        self._cross_encoder = None
        self._apply_sigmoid = False
        self._is_nli = False

    self._score_normalizer = _make_score_normalizer(
        is_nli=self._is_nli,
        apply_sigmoid=self._apply_sigmoid,
    )


class RiskIndex:
    def __init__(
        self,
        risks: list,
        bi_encoder_model: str = _DEFAULT_BI_ENCODER,
        cross_encoder_model: str | None = _DEFAULT_CROSS_ENCODER,
        colbert_model: str | None = None,
        query_instruction: str = "",
        cross_encoder_type: str = "score",
        bi_encoder_api_key: str = "none",
        bi_encoder_model_name: str | None = None,
        cross_encoder_model_name: str | None = None,
    ):
        self._risk_ids: list[str] = []
        self._risk_meta: dict[str, dict] = {}
        self._bm25: BM25Okapi | None = None
        self._embeddings: np.ndarray | None = None
        self._colbert_doc_embeddings: list[np.ndarray] | None = None
        self._variant_map: dict[str, list[dict]] = {}
        self._variant_taxonomy: dict[str, str] = {}

        self._remote_bi_encoder: _RemoteBiEncoder | None = None
        self._remote_cross_encoder: _RemoteCrossEncoder | None = None
        # _load_encoders sets these; declared here for type checkers (see rerank).
        self._is_nli: bool = False
        self._apply_sigmoid: bool = False
        self._score_normalizer = _make_score_normalizer(is_nli=False, apply_sigmoid=False)

        if not risks:
            self._bi_encoder = None
            self._cross_encoder = None
            self._colbert = None
            return

        index_risks, self._variant_map = _collapse_variants(risks)
        self._variant_taxonomy = {
            v["risk_id"]: v["taxonomy"] for variants in self._variant_map.values() for v in variants
        }

        for r in index_risks:
            rid = r.id
            self._risk_ids.append(rid)
            self._risk_meta[rid] = {
                "name": r.name or "",
                "description": r.description or "",
                "concern": getattr(r, "concern", "") or "",
                "taxonomy": getattr(r, "isDefinedByTaxonomy", "") or "",
                "risk_type": getattr(r, "risk_type", None) or None,
            }

        bm25_corpus = []
        descriptions = []
        for r in index_risks:
            text = f"{r.name or ''}: {r.description or ''}"
            bm25_corpus.append(text.lower().split())
            descriptions.append(text)
        self._bm25 = BM25Okapi(bm25_corpus)

        _load_encoders(
            self,
            colbert_model=colbert_model,
            bi_encoder_model=bi_encoder_model,
            cross_encoder_model=cross_encoder_model,
            cross_encoder_type=cross_encoder_type,
            bi_encoder_api_key=bi_encoder_api_key,
            bi_encoder_model_name=bi_encoder_model_name,
            cross_encoder_model_name=cross_encoder_model_name,
            query_instruction=query_instruction,
            descriptions=descriptions,
        )

    @property
    def risk_count(self) -> int:
        return len(self._risk_ids)

    @property
    def variant_map(self) -> dict[str, list[dict]]:
        return self._variant_map

    def expand_variants(self, candidates: list[ScoredCandidate]) -> list[ScoredCandidate]:
        """Expand parent-level candidates back to individual variant risks."""
        expanded = []
        for c in candidates:
            variants = self._variant_map.get(c.risk_id)
            if variants:
                for v in variants:
                    expanded.append(
                        c.model_copy(
                            update={
                                "risk_id": v["risk_id"],
                                "risk_name": v["name"],
                                "risk_description": v["description"],
                            }
                        )
                    )
            else:
                expanded.append(c)
        return expanded

    @property
    def cross_encoder(self):
        return self._cross_encoder or self._remote_cross_encoder

    @property
    def has_colbert(self) -> bool:
        return self._colbert is not None

    def get_taxonomy(self, risk_id: str) -> str:
        # Variants are collapsed out of ``_risk_meta``; their taxonomy lives only in the variant map.
        if risk_id in self._variant_taxonomy:
            return self._variant_taxonomy[risk_id]
        return str(self._risk_meta.get(risk_id, {}).get("taxonomy", ""))

    def set_query_instruction(self, instruction: str) -> None:
        """Update the query instruction on the remote bi-encoder.

        Only query encoding is affected — corpus embeddings are unchanged.
        """
        if self._remote_bi_encoder is None:
            raise ValueError("set_query_instruction requires a remote bi-encoder. Use a URL as --bi-encoder-model.")
        self._remote_bi_encoder._query_instruction = instruction

    def search_bm25(self, text: str, top_k: int = 100) -> list[ScoredCandidate]:
        if not self._bm25:
            return []
        tokens = text.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                break
            rid = self._risk_ids[idx]
            meta = self._risk_meta[rid]
            results.append(
                ScoredCandidate(
                    risk_id=rid,
                    risk_name=meta["name"],
                    risk_description=meta["description"],
                    risk_type=meta["risk_type"],
                    bm25_rank=rank + 1,
                )
            )
        return results

    def search_semantic(self, text: str, top_k: int = 100) -> list[ScoredCandidate]:
        if self._bi_encoder is None and self._remote_bi_encoder is None:
            return []
        if self._embeddings is None:
            return []
        if self._remote_bi_encoder is not None:
            query_emb = self._remote_bi_encoder.encode_query(text, normalize=True)
        else:
            assert self._bi_encoder is not None  # guaranteed by early return above
            query_emb = self._bi_encoder.encode(text, normalize_embeddings=True)
        similarities = np.dot(self._embeddings, query_emb)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            rid = self._risk_ids[idx]
            meta = self._risk_meta[rid]
            results.append(
                ScoredCandidate(
                    risk_id=rid,
                    risk_name=meta["name"],
                    risk_description=meta["description"],
                    risk_type=meta["risk_type"],
                    embedding_distance=float(1.0 - similarities[idx]),
                )
            )
        return results

    def search_colbert(self, text: str, top_k: int = 100) -> list[ScoredCandidate]:
        if self._colbert is None or self._colbert_doc_embeddings is None:
            return []
        query_emb = self._colbert.encode(text, output_value="token_embeddings")
        query_arr = (
            query_emb.cpu().float().numpy() if hasattr(query_emb, "cpu") else np.array(query_emb, dtype=np.float32)
        )
        query_arr = query_arr / np.linalg.norm(query_arr, axis=1, keepdims=True)
        n_query_tokens = query_arr.shape[0]

        scores = np.array([_maxsim(query_arr, doc_emb) / n_query_tokens for doc_emb in self._colbert_doc_embeddings])
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            rid = self._risk_ids[idx]
            meta = self._risk_meta[rid]
            results.append(
                ScoredCandidate(
                    risk_id=rid,
                    risk_name=meta["name"],
                    risk_description=meta["description"],
                    risk_type=meta["risk_type"],
                    cross_encoder_score=float(scores[idx]),
                    embedding_distance=0.0,
                    rerank_source="colbert",
                )
            )
        return results

    def rerank(self, text: str, candidates: list[ScoredCandidate], top_k: int = 50) -> list[ScoredCandidate]:
        """Rerank candidates, keeping the top-k by measured score.

        Every candidate in the window is measured; only the top-k slice is
        returned. Callers that re-admit sliced-out candidates (BM25 rescue)
        read the full measurement from ``_rerank_with_scores``.
        """
        reranked, _ = self._rerank_with_scores(text, candidates, top_k)
        return reranked

    def _rerank_with_scores(
        self, text: str, candidates: list[ScoredCandidate], top_k: int = 50
    ) -> tuple[list[ScoredCandidate], dict[str, float]]:
        """Rerank and also return every measured score in the window."""
        if not candidates or (not self._cross_encoder and not self._remote_cross_encoder):
            return [], {}
        pairs = _rerank_pairs(self._is_nli, text, candidates)
        if self._remote_cross_encoder is not None:
            raw_scores = self._remote_cross_encoder.predict(pairs)
        else:
            assert self._cross_encoder is not None  # guaranteed by early return above
            raw_scores = self._cross_encoder.predict(pairs)
        raw_scores = np.array(raw_scores)
        scores = self._score_normalizer(raw_scores)
        finite_scored, unscored = _partition_scored(candidates, scores)
        _reject_majority_unscored(unscored, len(candidates))
        return _select_scored(finite_scored, top_k) + _mark_unscored(unscored), _measured_scores(candidates, scores)

    def hybrid_search(
        self,
        text: str,
        top_k: int = 50,
        bm25_top_k: int = 100,
        semantic_top_k: int = 100,
        rrf_k: int = 60,
        bm25_rescue_rank: int = 0,
        rrf_min_score: float = 0.0,
        rerank: bool | None = None,
    ) -> list[ScoredCandidate]:
        if self._colbert is not None:
            return self._hybrid_search_colbert(text, top_k, bm25_top_k, rrf_k, bm25_rescue_rank)

        bm25_results = self.search_bm25(text, top_k=bm25_top_k)
        semantic_results = self.search_semantic(text, top_k=semantic_top_k)

        rrf_scores, candidate_data, bm25_ranks = _rrf_fuse(
            bm25_results,
            semantic_results,
            rrf_k=rrf_k,
        )
        semantic_distances = {c.risk_id: c.embedding_distance for c in semantic_results}

        sorted_ids = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)
        rrf_candidates = []
        for rid in sorted_ids[: top_k * 2]:
            c = candidate_data[rid]
            rrf_candidates.append(
                c.model_copy(
                    update={
                        "rrf_score": rrf_scores[rid],
                        "bm25_rank": bm25_ranks.get(rid, 0),
                        "embedding_distance": semantic_distances.get(rid, c.embedding_distance),
                    }
                )
            )

        if _should_rerank(rerank, rrf_min_score):
            reranked, measured = self._rerank_with_scores(text, rrf_candidates, top_k=top_k)
            return _rescue_and_merge_scores(reranked, rrf_candidates, bm25_rescue_rank, measured)
        # RRF-floor mode skips the reranker; the candidate score stays at its
        # 0.0 default and rerank_source stays None. The null for "not
        # calculated" is written at the RiskMatch boundary.
        return [c for c in rrf_candidates if c.rrf_score >= rrf_min_score][:top_k]

    def _hybrid_search_colbert(
        self,
        text: str,
        top_k: int = 50,
        bm25_top_k: int = 100,
        rrf_k: int = 60,
        bm25_rescue_rank: int = 0,
    ) -> list[ScoredCandidate]:
        """Hybrid search using ColBERT MaxSim + BM25 with RRF fusion.

        ColBERT replaces both bi-encoder retrieval and cross-encoder reranking.
        MaxSim scores are stored in cross_encoder_score for threshold compatibility.
        """
        bm25_results = self.search_bm25(text, top_k=bm25_top_k)
        colbert_results = self.search_colbert(text, top_k=top_k * 2)

        if not bm25_results and not colbert_results:
            return []

        rrf_scores, candidate_data, bm25_ranks = _rrf_fuse(
            bm25_results,
            colbert_results,
            rrf_k=rrf_k,
        )
        colbert_scores = {c.risk_id: c.cross_encoder_score for c in colbert_results}

        sorted_ids = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        results = [
            _stamp_rerank_score(
                candidate_data[rid],
                colbert_scores.get(rid),
                "colbert",
                rrf_score=rrf_scores[rid],
                bm25_rank=bm25_ranks.get(rid, 0),
            )
            for rid in sorted_ids
        ]
        results.extend(
            _colbert_bm25_rescued(
                bm25_results, {c.risk_id for c in results}, bm25_rescue_rank, rrf_scores, colbert_scores
            )
        )
        return results


def _colbert_bm25_rescued(
    bm25_results: list[ScoredCandidate],
    result_ids: set[str],
    bm25_rescue_rank: int,
    rrf_scores: dict[str, float],
    colbert_scores: dict[str, float],
) -> list[ScoredCandidate]:
    if bm25_rescue_rank <= 0:
        return []
    return [
        _stamp_rerank_score(c, colbert_scores.get(c.risk_id), "colbert", rrf_score=rrf_scores.get(c.risk_id, 0))
        for c in bm25_results
        if c.risk_id not in result_ids and c.bm25_rank <= bm25_rescue_rank
    ]
