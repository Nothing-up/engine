"""MMLU-Pro (`TIGER-Lab/MMLU-Pro`, Wang et al., 2024): 12,032 10-option multiple-choice questions
spanning 14 academic & professional domains.

Featured in Liquid AI's LFM2.5-350M marketing table (published claim: 20.01).

Each loaded item exposes both:
  - `question`, `options`, `answer`, `id`, `config`, `part`, `category` for `arc_ai2.score_questions`
  - `prompt`, `choices`, `answer` for `industry_suite.eval_mc(..., length_norm=True)`
so Nothing Up MLX/PyTorch ships and HuggingFace outside models are scored with the exact same
zero-shot length-normalized continuation log-likelihood (`acc_norm`).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
TOTAL_COUNT = 12032
CHANCE = 0.10
LETTERS = "ABCDEFGHIJ"


def cache_path() -> Path:
    override = os.environ.get("NOTHINGUP_MMLU_PRO_PARQUET")
    if override:
        return Path(override)
    return common.fetch_hf_file(
        "TIGER-Lab/MMLU-Pro",
        "data/test-00000-of-00001.parquet",
        "mmlu_pro/test.parquet",
    )


def _stratified_sample(items: list[dict[str, Any]], limit: int | None, seed: int = 42) -> list[dict[str, Any]]:
    """Sample evenly across all 14 MMLU-Pro categories while preserving deterministic order."""
    if limit is None or limit <= 0 or len(items) <= limit:
        return items
    by_cat: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, it in enumerate(items):
        by_cat.setdefault(str(it.get("category") or "other"), []).append((idx, it))

    rng = random.Random(seed)
    cats = sorted(by_cat.keys())
    for cat in cats:
        rng.shuffle(by_cat[cat])

    picked: list[tuple[int, dict[str, Any]]] = []
    pos = {cat: 0 for cat in cats}
    while len(picked) < limit:
        progressed = False
        for cat in cats:
            if len(picked) >= limit:
                break
            i = pos[cat]
            if i < len(by_cat[cat]):
                picked.append(by_cat[cat][i])
                pos[cat] = i + 1
                progressed = True
        if not progressed:
            break

    picked.sort(key=lambda pair: pair[0])
    return [it for _, it in picked]


def format_prompt(question: str, options: list[str]) -> str:
    lines = [f"Question: {question.strip()}"]
    for idx, opt in enumerate(options):
        letter = LETTERS[idx] if idx < len(LETTERS) else str(idx + 1)
        lines.append(f"{letter}. {str(opt).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def load_questions(limit: int | None = None, seed: int = 42, *, path: Path | None = None) -> list[dict[str, Any]]:
    rows = common.read_parquet(path if path is not None else cache_path())
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        q = str(r.get("question") or "").strip()
        raw_opts = r.get("options") or []
        opts = [str(o).strip() for o in raw_opts if str(o).strip()]
        if not q or len(opts) < 2:
            continue
        ans_idx_raw = r.get("answer_index")
        if ans_idx_raw is None:
            ans_letter = str(r.get("answer") or "").strip().upper()
            if ans_letter in LETTERS:
                ans_idx = LETTERS.index(ans_letter)
            else:
                continue
        else:
            ans_idx = int(ans_idx_raw)
        if not (0 <= ans_idx < len(opts)):
            continue
        cat = str(r.get("category") or "other").strip().lower()
        qid = str(r.get("question_id") if r.get("question_id") is not None else f"mmlu_pro_{idx:05d}")
        items.append(
            {
                "id": qid,
                "config": "mmlu_pro",
                "part": "test",
                "category": cat,
                "src": str(r.get("src") or "").strip(),
                "question": q,
                "options": opts,
                "prompt": format_prompt(q, opts),
                "choices": [f" {o}" for o in opts],
                "answer": ans_idx,
                "answer_letter": LETTERS[ans_idx] if ans_idx < len(LETTERS) else str(ans_idx),
            }
        )
    return _stratified_sample(items, limit, seed=seed)


def eval_mmlu_pro(
    adapter: adapters.ModelAdapter,
    items: list[dict[str, Any]] | None = None,
    *,
    limit: int | None = None,
    seed: int = 42,
    return_items: bool = False,
) -> dict[str, Any]:
    """Evaluate `adapter` on MMLU-Pro using zero-shot length-normalized continuation log-prob."""
    all_items = items if items is not None else load_questions(limit=limit, seed=seed)
    if not all_items:
        return {"value": 0.0, "n": 0, "se": 0.0, "of": TOTAL_COUNT, "by_category": {}}

    pairs: list[tuple[str, str]] = []
    offsets: list[tuple[int, int]] = []
    for it in all_items:
        start = len(pairs)
        for ch in it["choices"]:
            pairs.append((it["prompt"], ch))
        offsets.append((start, len(pairs)))

    scored = adapter.score_continuations(pairs)
    ok = 0
    cat_hits: dict[str, list[int]] = {}
    item_rows: list[dict[str, Any]] = []
    for it, (s, e) in zip(all_items, offsets, strict=True):
        vals = [lp / max(1, nt) for lp, nt in scored[s:e]]
        pred = max(range(len(vals)), key=lambda i: vals[i])
        passed = pred == int(it["answer"])
        ok += int(passed)
        cat = str(it.get("category") or "other")
        cat_hits.setdefault(cat, []).append(int(passed))
        if return_items:
            item_rows.append(
                {
                    "id": str(it["id"]),
                    "category": cat,
                    "ok": passed,
                    "pred": LETTERS[pred] if pred < len(LETTERS) else str(pred),
                    "gold": str(it.get("answer_letter") or it["answer"]),
                }
            )

    res: dict[str, Any] = common.proportion_score(ok, len(all_items))
    res["of"] = TOTAL_COUNT if items is None else len(all_items)
    res["by_category"] = {
        cat: round(sum(v) / len(v), 6) for cat, v in sorted(cat_hits.items()) if v
    }
    if return_items:
        res["items"] = item_rows
    return res
