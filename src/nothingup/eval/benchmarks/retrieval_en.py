"""English-only dense retrieval benchmarks (`nanobeir-en`, `mkqa-en`).

Featured in Liquid AI's LFM2.5-Embedding-350M marketing copy:
  - `nanobeir-en`: 13 English `*_en` retrieval tasks from `LiquidAI/nanobeir-multilingual-extended`,
    scored with exact **NDCG@10** (macro-average across all 13 tasks). Published dense claim: `0.644`.
  - `mkqa-en`: `mteb/MKQARetrieval` (`en-corpus`, `en-queries`, `en-qrels`),
    scored with exact **Recall@20**. Published dense claim: `0.738`.

Unified `encode_texts(texts, *, role="query"|"document")` supports both:
  - HuggingFace embedding / causal models (`AutoModel`, CLS or mean pooling + L2 normalization,
    with optional `query: ` / `document: ` prefix prompts from `config_sentence_transformers.json`).
  - Thorp MLX/PyTorch models via `nothingup.kernel.models.ops.pooled_hidden(...)` (last layer
    mean-pooled + L2 normalized).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
EncodeFn = Callable[[Sequence[str], str], np.ndarray]

NANOBEIR_REPO = "LiquidAI/nanobeir-multilingual-extended"
NANOBEIR_EN_DATASETS: tuple[str, ...] = (
    "climatefever_en",
    "dbpedia_en",
    "fever_en",
    "fiqa_en",
    "hotpotqa_en",
    "msmarco_en",
    "nfcorpus_en",
    "nq_en",
    "quora_en",
    "scidocs_en",
    "scifact_en",
    "touche2020_en",
    "arguana_en",
)

MKQA_REPO = "mteb/MKQARetrieval"


# ---------------------------------------------------------------------------
# Exact IR metrics (NDCG@k, Recall@k)
# ---------------------------------------------------------------------------


def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: dict[str, float], k: int = 10) -> float:
    """Compute exact NDCG@k with standard log2(rank + 1) discounting and gain (2^rel - 1)."""
    if k <= 0 or not qrels:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = float(qrels.get(str(doc_id), 0.0))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)

    ideal_rels = sorted((float(v) for v in qrels.values() if float(v) > 0.0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1.0) for rank, rel in enumerate(ideal_rels, start=1))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def recall_at_k(ranked_doc_ids: Sequence[str], qrels: dict[str, float], k: int = 20) -> float:
    """Compute exact Recall@k over all positively judged documents for one query."""
    if k <= 0:
        return 0.0
    relevant = {str(d) for d, rel in qrels.items() if float(rel) > 0.0}
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if str(doc_id) in relevant)
    return float(hits / len(relevant))


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def score_retrieval(
    queries: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    qrels: dict[str, dict[str, float]],
    encode_fn: EncodeFn,
    *,
    metric: str = "ndcg@10",
    k: int = 10,
) -> dict[str, Any]:
    """Encode queries & corpus, rank by cosine similarity, and compute exact NDCG@k or Recall@k."""
    if not queries or not corpus:
        return {"value": 0.0, "n": 0, "se": 0.0, "per_query": []}

    valid_queries = [q for q in queries if qrels.get(str(q["id"]))]
    if not valid_queries:
        return {"value": 0.0, "n": 0, "se": 0.0, "per_query": []}

    doc_ids = [str(d["id"]) for d in corpus]
    doc_texts = [str(d["text"]) for d in corpus]
    q_ids = [str(q["id"]) for q in valid_queries]
    q_texts = [str(q["text"]) for q in valid_queries]

    d_emb = _l2_normalize(encode_fn(doc_texts, "document"))
    q_emb = _l2_normalize(encode_fn(q_texts, "query"))

    sims = q_emb @ d_emb.T
    top_k = min(int(k), len(doc_ids))
    scores: list[float] = []
    per_query: list[dict[str, Any]] = []
    for qi, qid in enumerate(q_ids):
        row = sims[qi]
        if top_k < len(doc_ids):
            idx = np.argpartition(-row, top_k - 1)[:top_k]
            idx = idx[np.argsort(-row[idx])]
        else:
            idx = np.argsort(-row)
        ranked = [doc_ids[int(j)] for j in idx[:top_k]]
        if metric.lower().startswith("recall"):
            sc = recall_at_k(ranked, qrels[qid], k=top_k)
        else:
            sc = ndcg_at_k(ranked, qrels[qid], k=top_k)
        scores.append(sc)
        per_query.append({"id": qid, "score": round(sc, 6), "ok": sc >= 0.5})

    n = len(scores)
    mean_sc = sum(scores) / n
    if n > 1:
        var = sum((x - mean_sc) ** 2 for x in scores) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    return {"value": float(mean_sc), "n": n, "se": float(se), "per_query": per_query}


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def _rows_to_corpus(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        did = str(r.get("_id") if r.get("_id") is not None else r.get("id", idx))
        title = str(r.get("title") or "").strip()
        text = str(r.get("text") or "").strip()
        full = f"{title}\n{text}".strip() if title else text
        out.append({"id": did, "text": full})
    return out


def _rows_to_queries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        qid = str(r.get("_id") if r.get("_id") is not None else r.get("id", idx))
        text = str(r.get("text") or "").strip()
        out.append({"id": qid, "text": text})
    return out


def _rows_to_qrels(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for r in rows:
        qid = str(r.get("query-id") if r.get("query-id") is not None else r.get("query_id", ""))
        did = str(r.get("corpus-id") if r.get("corpus-id") is not None else r.get("corpus_id", ""))
        if not qid or not did:
            continue
        score = float(r.get("score") if r.get("score") is not None else 1.0)
        qrels.setdefault(qid, {})[did] = score
    return qrels


def _find_parquet_in_hf(repo: str, candidates: Sequence[str], local_name: str) -> Path:
    last_err: Exception | None = None
    for fname in candidates:
        try:
            return common.fetch_hf_file(repo, fname, local_name)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Could not download {local_name} from {repo}: {last_err}")


def load_nanobeir_en_dataset(dataset_name: str, *, limit_queries: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, float]]]:
    base = dataset_name.strip()
    corpus_path = _find_parquet_in_hf(
        NANOBEIR_REPO,
        (
            f"{base}/corpus/train-00000-of-00001.parquet",
            f"data/{base}_corpus-00000-of-00001.parquet",
            f"{base}/corpus.parquet",
        ),
        f"nanobeir_en/{base}/corpus.parquet",
    )
    queries_path = _find_parquet_in_hf(
        NANOBEIR_REPO,
        (
            f"{base}/queries/train-00000-of-00001.parquet",
            f"data/{base}_queries-00000-of-00001.parquet",
            f"{base}/queries.parquet",
        ),
        f"nanobeir_en/{base}/queries.parquet",
    )
    qrels_path = _find_parquet_in_hf(
        NANOBEIR_REPO,
        (
            f"{base}/qrels/train-00000-of-00001.parquet",
            f"data/{base}_qrels-00000-of-00001.parquet",
            f"{base}/qrels.parquet",
        ),
        f"nanobeir_en/{base}/qrels.parquet",
    )
    corpus = _rows_to_corpus(common.read_parquet(corpus_path))
    queries = _rows_to_queries(common.read_parquet(queries_path))
    qrels = _rows_to_qrels(common.read_parquet(qrels_path))
    if limit_queries is not None and limit_queries > 0:
        queries = common.sample_rows(queries, limit_queries, seed=42)
    return queries, corpus, qrels


def load_mkqa_en(*, limit_queries: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, float]]]:
    corpus_path = _find_parquet_in_hf(
        MKQA_REPO,
        (
            "en-corpus/corpus-00000-of-00001.parquet",
            "en-corpus/train-00000-of-00001.parquet",
            "corpus/en-00000-of-00001.parquet",
        ),
        "mkqa_en/corpus.parquet",
    )
    queries_path = _find_parquet_in_hf(
        MKQA_REPO,
        (
            "en-queries/queries-00000-of-00001.parquet",
            "en-queries/train-00000-of-00001.parquet",
            "queries/en-00000-of-00001.parquet",
        ),
        "mkqa_en/queries.parquet",
    )
    qrels_path = _find_parquet_in_hf(
        MKQA_REPO,
        (
            "en-qrels/test-00000-of-00001.parquet",
            "en-qrels/train-00000-of-00001.parquet",
            "qrels/en-00000-of-00001.parquet",
        ),
        "mkqa_en/qrels.parquet",
    )
    corpus = _rows_to_corpus(common.read_parquet(corpus_path))
    queries = _rows_to_queries(common.read_parquet(queries_path))
    qrels = _rows_to_qrels(common.read_parquet(qrels_path))
    if limit_queries is not None and limit_queries > 0:
        queries = common.sample_rows(queries, limit_queries, seed=42)
    return queries, corpus, qrels


# ---------------------------------------------------------------------------
# Unified encoder factory (`encode_texts`)
# ---------------------------------------------------------------------------


def _detect_hf_prompts(repo_id: str | None) -> tuple[str, str]:
    if not repo_id:
        return "", ""
    try:
        p = common.fetch_hf_file(repo_id, "config_sentence_transformers.json", f"st_cfg/{repo_id.replace('/', '__')}.json")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        prompts = cfg.get("prompts") if isinstance(cfg, dict) else {}
        if isinstance(prompts, dict):
            q_pref = str(prompts.get("query") or "")
            d_pref = str(prompts.get("document") or prompts.get("passage") or "")
            return q_pref, d_pref
    except Exception:  # noqa: BLE001
        pass
    return "", ""


def make_encoder_from_adapter(
    adapter: adapters.ModelAdapter,
    *,
    pooling: str = "mean",
    query_prefix: str | None = None,
    doc_prefix: str | None = None,
    batch_size: int = 32,
    max_length: int = 512,
) -> EncodeFn:
    """Create a unified `encode_texts(texts, role)` function for either a Thorp or HF adapter."""
    raw = adapter.raw_model
    tok = adapter.raw_tokeniser
    if raw is None or tok is None:
        raise ValueError(f"Adapter {adapter.name!r} must expose raw_model and raw_tokeniser for retrieval encoding")

    is_hf = hasattr(raw, "config") and hasattr(tok, "pad_token_id")
    if is_hf:
        auto_q, auto_d = _detect_hf_prompts(adapter.name if "/" in adapter.name else None)
        q_pref = auto_q if query_prefix is None else query_prefix
        d_pref = auto_d if doc_prefix is None else doc_prefix
        import torch

        params = list(raw.parameters())
        dev = params[0].device if params else torch.device("cpu")
        backbone = getattr(raw, "model", None) or getattr(raw, "transformer", None) or raw

        def _encode_hf(texts: Sequence[str], role: str = "document") -> np.ndarray:
            pref = q_pref if role == "query" else d_pref
            prefixed = [f"{pref}{t}" if pref else t for t in texts]
            vecs: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(prefixed), batch_size):
                    chunk = prefixed[start : start + batch_size]
                    enc = tok(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=min(max_length, int(adapter.context)),
                        return_tensors="pt",
                    ).to(dev)
                    out = backbone(**enc)
                    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                    if pooling == "cls":
                        pooled = h[:, 0, :]
                    else:
                        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                    vecs.append(pooled.float().cpu().numpy())
            return _l2_normalize(np.concatenate(vecs, axis=0)) if vecs else np.zeros((0, 1), dtype=np.float32)

        return _encode_hf

    # Thorp MLX or PyTorch model via `ops.pooled_hidden`
    from nothingup.kernel.models import ops

    q_pref = "" if query_prefix is None else query_prefix
    d_pref = "" if doc_prefix is None else doc_prefix
    cap = min(int(max_length), int(adapter.context))
    eos_id = int(tok.eos_id)

    def _encode_thorp(texts: Sequence[str], role: str = "document") -> np.ndarray:
        pref = q_pref if role == "query" else d_pref
        prefixed = [f"{pref}{t}" if pref else t for t in texts]
        vecs: list[np.ndarray] = []
        for start in range(0, len(prefixed), batch_size):
            chunk = prefixed[start : start + batch_size]
            seqs = [([eos_id] + list(tok.encode(t)))[:cap] for t in chunk]
            max_l = max(len(s) for s in seqs)
            xs = np.full((len(seqs), max_l), eos_id, dtype=np.int32)
            mask = np.zeros((len(seqs), max_l, 1), dtype=np.float32)
            for bi, s in enumerate(seqs):
                xs[bi, : len(s)] = s
                mask[bi, : len(s), 0] = 1.0
            ph = ops.pooled_hidden(raw, xs, mask=mask)  # (B, layers, width)
            vecs.append(ph[:, -1, :].astype(np.float32))
        return _l2_normalize(np.concatenate(vecs, axis=0)) if vecs else np.zeros((0, 1), dtype=np.float32)

    return _encode_thorp


# ---------------------------------------------------------------------------
# Public runners
# ---------------------------------------------------------------------------


def eval_nanobeir_en(
    encode_fn: EncodeFn,
    *,
    datasets: Sequence[str] = NANOBEIR_EN_DATASETS,
    limit_queries: int | None = None,
    return_items: bool = False,
) -> dict[str, Any]:
    per_ds: dict[str, float] = {}
    all_items: list[dict[str, Any]] = []
    total_q = 0
    for ds in datasets:
        queries, corpus, qrels = load_nanobeir_en_dataset(ds, limit_queries=limit_queries)
        scored = score_retrieval(queries, corpus, qrels, encode_fn, metric="ndcg@10", k=10)
        per_ds[ds] = round(scored["value"], 6)
        total_q += scored["n"]
        if return_items:
            all_items.extend({"id": f"{ds}:{r['id']}", "ok": r["ok"], "score": r["score"]} for r in scored["per_query"])

    vals = list(per_ds.values())
    macro = sum(vals) / len(vals) if vals else 0.0
    se = (math.sqrt(sum((v - macro) ** 2 for v in vals) / (len(vals) - 1) / len(vals)) if len(vals) > 1 else 0.0)
    metrics = {"nanobeir_en/ndcg@10": round(macro, 6), "nanobeir_en/n": float(total_q), "nanobeir_en/datasets": float(len(per_ds)), "nanobeir_en/se": round(se, 6)}
    for ds, v in per_ds.items():
        metrics[f"nanobeir_en/{ds}"] = v
    out: dict[str, Any] = {
        "value": macro,
        "n": total_q,
        "se": se,
        "by_dataset": per_ds,
        "metrics": metrics,
    }
    if return_items:
        out["items"] = all_items
    return out


def eval_mkqa_en(
    encode_fn: EncodeFn,
    *,
    limit_queries: int | None = None,
    return_items: bool = False,
) -> dict[str, Any]:
    queries, corpus, qrels = load_mkqa_en(limit_queries=limit_queries)
    scored = score_retrieval(queries, corpus, qrels, encode_fn, metric="recall@20", k=20)
    metrics = {
        "mkqa_en/recall@20": round(scored["value"], 6),
        "mkqa_en/n": float(scored["n"]),
        "mkqa_en/se": round(scored["se"], 6),
    }
    out: dict[str, Any] = {
        "value": scored["value"],
        "n": scored["n"],
        "se": scored["se"],
        "metrics": metrics,
    }
    if return_items:
        out["items"] = scored["per_query"]
    return out


def run_retrieval(
    adapter: adapters.ModelAdapter,
    task: str,
    *,
    limit: int | None = None,
    return_items: bool = False,
) -> dict[str, Any]:
    pooling = os.environ.get("NOTHINGUP_RETRIEVAL_POOLING", "mean")
    enc = make_encoder_from_adapter(adapter, pooling=pooling)
    if task == "nanobeir-en":
        return eval_nanobeir_en(enc, limit_queries=limit, return_items=return_items)
    if task == "mkqa-en":
        return eval_mkqa_en(enc, limit_queries=limit, return_items=return_items)
    raise ValueError(f"Unknown retrieval task: {task!r}")
