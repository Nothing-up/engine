"""OpenAI GraphWalks (`openai/graphwalks`, MIT): long-context multi-hop graph reasoning benchmark.

Evaluates dense relational state tracking across directed graphs encoded as plain-text
edge lists (`node_a -> node_b`) with randomized hexadecimal node identifiers:
  - `bfs`: Breadth-First Search from a starting node up to a specified depth.
  - `parents`: Direct predecessor lookup for a target node.

Models emit their predicted node set in `Final Answer: [node1, node2, ...]` format and
are scored by OpenAI's official order-independent set-F1 metric (plus exact-set match,
precision, recall, format compliance, and per-operation `bfs` / `parents` F1).

Deterministic context tiers match Nothing Up's ship classes without silent left-truncation:
  - `graphwalks-8k`  (`<= 9,500` chars; ~5.7K max tokens, 250 items; fits 8K ctx including Ned Kelly 100M)
  - `graphwalks-16k` (`<= 18,000` chars; ~11.4K max tokens, 350 items; fits 16K ctx including Hargrave 400M)
  - `graphwalks-32k` (`<= 36,000` chars; ~22.7K max tokens, 450 items; fits 32K ctx including Hargrave 400M)
  - `graphwalks`     (full `<= 128K` split from `graphwalks_128k_and_shorter.parquet`, 750 items)
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
HF_REPO = "openai/graphwalks"
DEFAULT_LIMIT = 60
DEFAULT_MAX_NEW = 512

# 10-char random hex node hashes tokenize near ~1.25-1.39 chars/token on 32K-vocab BPE
# tokenisers. These ceilings align with openai/graphwalks' discrete prompt-size buckets
# (~7.8K, ~14.6K, ~28.3K chars -> ~5.7K, ~11.4K, ~22.7K tokens) so no model silently
# left-truncates graph edges while every model is graded on the exact same item set.
CONTEXT_CHAR_CAPS: dict[int, int] = {
    8192: 9_500,
    16384: 18_000,
    32768: 36_000,
}

_SHORT_CANDIDATE_FILES: tuple[str, ...] = (
    "graphwalks_128k_and_shorter.parquet",
    "data/graphwalks_128k_and_shorter.parquet",
    "data/train-00000-of-00001.parquet",
    "data/test-00000-of-00001.parquet",
)

_LONG_CANDIDATE_FILES: tuple[str, ...] = (
    "graphwalks_256k_to_1mil.parquet",
    "data/graphwalks_256k_to_1mil.parquet",
)

_FINAL_BRACKET_RE = re.compile(
    r"(?:\*{1,2})?final\s+answer(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(?:`+)?\[([^\]]*)\](?:`+)?",
    re.IGNORECASE | re.DOTALL,
)
_FINAL_LINE_RE = re.compile(
    r"(?:\*{1,2})?final\s+answer(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_BARE_BRACKET_LINE_RE = re.compile(r"^\s*(?:`+)?\[([^\]]*)\](?:`+)?\s*\.?\s*$")
_EMPTY_TOKENS = frozenset({"none", "empty", "no nodes", "null", "n/a", "[]"})
_VALID_NODE_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")


def max_prompt_chars_for_context(target_ctx: int) -> int:
    """Return the deterministic maximum `prompt_chars` ceiling for `target_ctx` tokens."""
    if target_ctx in CONTEXT_CHAR_CAPS:
        return CONTEXT_CHAR_CAPS[target_ctx]
    return max(1024, int((target_ctx - DEFAULT_MAX_NEW) * 1.2))


def cache_path(split: str = "short", *, cache_root: Path | None = None) -> Path:
    """Resolve or download the GraphWalks parquet/jsonl file from `openai/graphwalks`."""
    if split == "long":
        override = os.environ.get("NOTHINGUP_GRAPHWALKS_LONG_PARQUET")
        candidates = _LONG_CANDIDATE_FILES
        local_name = "graphwalks/graphwalks_256k_to_1mil.parquet"
        preferred_token = "256k"
    else:
        override = os.environ.get("NOTHINGUP_GRAPHWALKS_PARQUET")
        candidates = _SHORT_CANDIDATE_FILES
        local_name = "graphwalks/graphwalks_128k_and_shorter.parquet"
        preferred_token = "128k"

    if override:
        return Path(override)

    root = Path(cache_root) if cache_root is not None else common.benchmarks_cache_dir()
    cached = root / local_name
    if cached.exists():
        return cached

    last_err: Exception | None = None
    for filename in candidates:
        try:
            return common.fetch_hf_file(HF_REPO, filename, local_name, cache_root=root)
        except Exception as exc:
            last_err = exc

    # Dynamic discovery fallback in case Hugging Face reorganizes parquet shard names.
    try:
        from huggingface_hub import HfApi

        files = list(HfApi().list_repo_files(HF_REPO, repo_type="dataset"))
        parquet_files = [f for f in files if f.endswith(".parquet")]
        jsonl_files = [f for f in files if f.endswith(".jsonl")]
        picked = next((f for f in parquet_files if preferred_token in f.lower()), None)
        if picked is None:
            picked = parquet_files[0] if parquet_files else (jsonl_files[0] if jsonl_files else None)
        if picked is not None:
            suffix = ".jsonl" if picked.endswith(".jsonl") else ".parquet"
            discovered_local = f"graphwalks/graphwalks_{split}{suffix}"
            return common.fetch_hf_file(HF_REPO, picked, discovered_local, cache_root=root)
    except Exception as exc:
        last_err = exc

    raise FileNotFoundError(f"Could not fetch {HF_REPO} ({split!r} split): {last_err}") from last_err


def _clean_node_token(raw: str) -> str:
    tok = str(raw or "").strip()
    tok = tok.strip("`\"' \t\r\n")
    tok = tok.rstrip(".;:")
    tok = tok.strip("`\"' ")
    return tok


def _dedup_preserve(nodes: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for n in nodes:
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _parse_bracket_body(body: str) -> list[str]:
    stripped = (body or "").strip()
    if not stripped:
        return []
    parts = [p for p in re.split(r"[,\n]+", stripped) if p.strip()]
    return _dedup_preserve([_clean_node_token(p) for p in parts if _clean_node_token(p)])


def _normalise_gold_nodes(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, (list, tuple, set)):
        return _dedup_preserve([_clean_node_token(str(x)) for x in raw if _clean_node_token(str(x))])
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() in _EMPTY_TOKENS:
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return _normalise_gold_nodes(parsed)
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, (list, tuple, set)):
                        return _normalise_gold_nodes(parsed)
                except (SyntaxError, ValueError):
                    pass
            return _parse_bracket_body(s[1:-1])
        return _parse_bracket_body(s)
    return []


def parse_answer_nodes(text: str) -> tuple[list[str], bool]:
    """Extract predicted graph node IDs and whether a valid answer structure was found.

    Returns `(nodes, parsed)` so an unparseable response (`parsed=False`) never accidentally
    receives `F1 = 1.0` on tasks whose ground-truth node set is empty (`[]`).
    """
    cleaned = adapters.strip_ship_thought(text or "").strip()
    if not cleaned:
        return [], False

    # 1. Official GraphWalks format: `Final Answer: [node_a, node_b]` (take last occurrence).
    bracket_matches = list(_FINAL_BRACKET_RE.finditer(cleaned))
    if bracket_matches:
        return _parse_bracket_body(bracket_matches[-1].group(1)), True

    # 2. Secondary fallback: `Final Answer: ...` line without brackets.
    line_matches = list(_FINAL_LINE_RE.finditer(cleaned))
    if line_matches:
        tail = line_matches[-1].group(1).strip().strip("`*").strip()
        low = tail.rstrip(".").lower()
        if low in _EMPTY_TOKENS:
            return [], True
        if tail.startswith("[") and "]" in tail:
            inner = tail[1 : tail.index("]")]
            return _parse_bracket_body(inner), True
        raw_parts = [p for p in re.split(r"[,;]+", tail) if p.strip()]
        cand = [_clean_node_token(p) for p in raw_parts]
        if cand and all(_VALID_NODE_RE.match(tok) for tok in cand):
            return _dedup_preserve(cand), True
        return [], False

    # 3. Base-model fallback: final non-empty line is a standalone bracketed list `[a, b]`.
    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if non_empty_lines:
        m = _BARE_BRACKET_LINE_RE.match(non_empty_lines[-1])
        if m:
            return _parse_bracket_body(m.group(1)), True

    return [], False


def extract_answer_nodes(text: str) -> list[str]:
    """Return the extracted node list from a GraphWalks model completion."""
    return parse_answer_nodes(text)[0]


def score_prediction(
    pred_nodes: list[str],
    gold_nodes: list[str],
    *,
    parsed: bool = True,
) -> dict[str, Any]:
    """Compute order-independent set Precision, Recall, F1, and exact set match."""
    if not parsed:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact": False}

    pred_set = set(pred_nodes)
    gold_set = set(gold_nodes)

    if not gold_set and not pred_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": True}
    if not gold_set or not pred_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact": False}

    overlap = len(pred_set & gold_set)
    precision = overlap / len(pred_set)
    recall = overlap / len(gold_set)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact": pred_set == gold_set,
    }


def _read_rows(p: Path) -> list[dict[str, Any]]:
    if p.suffix.lower() == ".jsonl":
        return common.read_jsonl(p)
    return common.read_parquet(p)


def _stratified_sample(
    items: list[dict[str, Any]],
    limit: int | None,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample up to `limit` items, balanced across `problem_type`."""
    if limit is None or limit <= 0 or len(items) <= limit:
        return items

    by_type: dict[str, list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        by_type[str(it.get("problem_type") or "unknown")].append(idx)

    rng = random.Random(seed)
    for idxs in by_type.values():
        rng.shuffle(idxs)

    picked: list[int] = []
    types = sorted(by_type)
    pos = 0
    while len(picked) < limit:
        progressed = False
        for ptype in types:
            bucket = by_type[ptype]
            if pos < len(bucket):
                picked.append(bucket[pos])
                progressed = True
                if len(picked) >= limit:
                    break
        if not progressed:
            break
        pos += 1

    return [items[i] for i in sorted(picked)]


def load_graphwalks_with_total(
    limit: int | None = None,
    *,
    target_ctx: int | None = None,
    max_prompt_chars: int | None = None,
    problem_type: str | None = None,
    split: str = "short",
    seed: int = 42,
    path: Path | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Load GraphWalks items and the total eligible count matching filters."""
    p = path if path is not None else cache_path(split=split)
    raw_rows = _read_rows(p)

    char_cap = max_prompt_chars
    if char_cap is None and target_ctx is not None:
        char_cap = max_prompt_chars_for_context(target_ctx)

    want_type = problem_type.strip().lower() if problem_type else None
    eligible: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        prompt = str(row.get("prompt") or "").strip()
        if not prompt:
            continue
        ptype = str(row.get("problem_type") or "unknown").strip().lower()
        if want_type and ptype != want_type:
            continue
        raw_chars = row.get("prompt_chars")
        prompt_chars = int(raw_chars) if raw_chars is not None else len(prompt)
        if char_cap is not None and prompt_chars > char_cap:
            continue
        raw_ans = row.get("answer_nodes")
        if raw_ans is None:
            raw_ans = row.get("answer")
        gold_nodes = _normalise_gold_nodes(raw_ans)
        item_id = str(row.get("id") or f"graphwalks-{ptype}-{idx}")
        eligible.append(
            {
                "id": item_id,
                "prompt": prompt,
                "answer_nodes": gold_nodes,
                "problem_type": ptype,
                "prompt_chars": prompt_chars,
            }
        )

    total_eligible = len(eligible)
    eff_limit = limit if (limit is not None and limit > 0) else None
    sampled = _stratified_sample(eligible, eff_limit, seed=seed)
    return sampled, total_eligible


def load_graphwalks(
    limit: int | None = None,
    *,
    target_ctx: int | None = None,
    max_prompt_chars: int | None = None,
    problem_type: str | None = None,
    split: str = "short",
    seed: int = 42,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load deterministic GraphWalks items, optionally capped to a context window tier."""
    items, _ = load_graphwalks_with_total(
        limit=limit,
        target_ctx=target_ctx,
        max_prompt_chars=max_prompt_chars,
        problem_type=problem_type,
        split=split,
        seed=seed,
        path=path,
    )
    return items


def _metric_prefix_for(target_ctx: int | None) -> str:
    if target_ctx is None:
        return "graphwalks"
    if target_ctx % 1024 == 0:
        return f"graphwalks_{target_ctx // 1024}k"
    return f"graphwalks_{target_ctx}"


def score_responses(
    items: list[dict[str, Any]],
    responses: list[str],
    *,
    metric_prefix: str = "graphwalks",
    total_eligible: int | None = None,
    return_items: bool = False,
) -> dict[str, Any]:
    """Score model completions on GraphWalks items with set F1, precision, recall, and exact match."""
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    exacts = 0
    formatted = 0
    by_type_f1: dict[str, list[float]] = defaultdict(list)
    item_rows: list[dict[str, Any]] = []

    for it, gen in zip(items, responses, strict=True):
        pred_nodes, parsed = parse_answer_nodes(gen)
        sc = score_prediction(pred_nodes, it["answer_nodes"], parsed=parsed)
        f1s.append(float(sc["f1"]))
        precs.append(float(sc["precision"]))
        recs.append(float(sc["recall"]))
        if sc["exact"]:
            exacts += 1
        if parsed:
            formatted += 1
        ptype = str(it.get("problem_type") or "unknown")
        by_type_f1[ptype].append(float(sc["f1"]))
        if return_items:
            item_rows.append(
                {
                    "id": it["id"],
                    "problem_type": ptype,
                    "prompt_chars": int(it["prompt_chars"]),
                    "ok": bool(sc["exact"]),
                    "f1": round(float(sc["f1"]), 6),
                    "precision": round(float(sc["precision"]), 6),
                    "recall": round(float(sc["recall"]), 6),
                    "parsed": parsed,
                    "pred": pred_nodes,
                    "gold": it["answer_nodes"],
                }
            )

    n = len(f1s)
    mean_f1 = float(np.mean(f1s)) if n else 0.0
    se = float(np.std(f1s, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    mean_prec = float(np.mean(precs)) if n else 0.0
    mean_rec = float(np.mean(recs)) if n else 0.0
    exact_rate = exacts / n if n else 0.0
    format_rate = formatted / n if n else 0.0
    of_count = int(total_eligible) if total_eligible is not None else n

    metrics: dict[str, float] = {
        f"{metric_prefix}/f1": round(mean_f1, 6),
        f"{metric_prefix}/precision": round(mean_prec, 6),
        f"{metric_prefix}/recall": round(mean_rec, 6),
        f"{metric_prefix}/exact_match": round(exact_rate, 6),
        f"{metric_prefix}/format_rate": round(format_rate, 6),
        f"{metric_prefix}/se": round(se, 6),
        f"{metric_prefix}/n": float(n),
        f"{metric_prefix}/of": float(of_count),
    }
    for ptype, vals in sorted(by_type_f1.items()):
        if vals:
            metrics[f"{metric_prefix}/{ptype}_f1"] = round(float(np.mean(vals)), 6)

    res: dict[str, Any] = {
        "value": mean_f1,
        "n": n,
        "of": of_count,
        "se": se,
        "metrics": metrics,
    }
    if return_items:
        res["items"] = item_rows
    return res


def eval_graphwalks(
    adapter: adapters.ModelAdapter,
    *,
    target_ctx: int | None = None,
    limit: int | None = None,
    max_new: int | None = None,
    split: str = "short",
    problem_type: str | None = None,
    return_items: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """Run OpenAI GraphWalks (`graphwalks`, `graphwalks-8k`, `graphwalks-16k`, `graphwalks-32k`) on `adapter`."""
    items, total_eligible = load_graphwalks_with_total(
        limit=limit,
        target_ctx=target_ctx,
        problem_type=problem_type,
        split=split,
        path=path,
    )
    prefix = _metric_prefix_for(target_ctx)
    if not items:
        return score_responses([], [], metric_prefix=prefix, total_eligible=total_eligible, return_items=return_items)

    gen_tokens = max_new if (max_new is not None and max_new > 0) else int(
        os.environ.get("NOTHINGUP_GRAPHWALKS_MAX_NEW") or DEFAULT_MAX_NEW
    )
    batch_size = 4 if (target_ctx is not None and target_ctx <= 8192) else 2
    prompts = [it["prompt"] for it in items]

    if adapter.generate_chat is not None or adapter.generate_chat_batch is not None:
        gens = adapters.batch_generate_chat(adapter, prompts, gen_tokens, batch_size=batch_size)
    else:
        gens = adapters.batch_generate(adapter, prompts, gen_tokens, batch_size=batch_size)

    return score_responses(
        items,
        gens,
        metric_prefix=prefix,
        total_eligible=total_eligible,
        return_items=return_items,
    )
