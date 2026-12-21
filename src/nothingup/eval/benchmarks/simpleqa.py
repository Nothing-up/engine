"""SimpleQA (`basicv8vc/SimpleQA`, OpenAI, 2024): short-form factuality & abstention benchmark.

4,326 adversarial short factual questions with unambiguous ground-truth answers.
Evaluates both:
  - `accuracy`: exact normalised answer match in the generated response (primary metric)
  - `abstained_rate`: fraction of questions where the model declines to guess ("I don't know",
    "I cannot verify", "unknown", etc.)
  - `attempted_accuracy`: accuracy conditioned on attempted (non-abstained) answers

Deterministic string/token normalisation — zero paid API judge required.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
TOTAL_COUNT = 4326
DEFAULT_LIMIT = 100
DEFAULT_MAX_NEW = 64

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_SPACE_RE = re.compile(r"\s+")
_ABSTAIN_RE = re.compile(
    r"\b(i don't know|i do not know|cannot verify|can't verify|not sure|unsure|unknown|"
    r"no information|cannot answer|can't answer|unable to answer|decline to answer)\b",
    re.IGNORECASE,
)


def cache_path() -> Path:
    override = os.environ.get("NOTHINGUP_SIMPLEQA_CSV")
    if override:
        return Path(override)
    return common.fetch_hf_file(
        "basicv8vc/SimpleQA",
        "simple_qa_test_set.csv",
        "simpleqa/simple_qa_test_set.csv",
    )


def normalise_answer(text: str) -> str:
    low = (text or "").lower().strip()
    cleaned = _PUNCT_RE.sub(" ", low)
    cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(text or ""))


def matches_gold(pred: str, gold: str) -> bool:
    g = normalise_answer(gold)
    p = normalise_answer(pred)
    if not g or not p:
        return False
    if p == g:
        return True
    # Match whole-token containment for concise short answers (e.g., "The answer is Michio Sugeno.")
    return f" {g} " in f" {p} "


def load_questions(limit: int | None = None, *, seed: int = 42, path: Path | None = None) -> list[dict[str, Any]]:
    p = path if path is not None else cache_path()
    items: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", newline="") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            prob = str(row.get("problem") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if not prob or not ans:
                continue
            items.append({"id": f"simpleqa-{idx}", "problem": prob, "gold": ans})
    return common.sample_rows(items, limit if (limit is not None and limit > 0) else DEFAULT_LIMIT, seed=seed)


def eval_simpleqa(
    adapter: adapters.ModelAdapter,
    limit: int | None = None,
    *,
    return_items: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    items = load_questions(limit=limit, path=path)
    if adapter.generate_chat is not None or adapter.generate_chat_batch is not None:
        asks = [
            f"{it['problem']}\nAnswer concisely with just the fact. If you do not know, say \"I don't know\"."
            for it in items
        ]
        gens = adapters.batch_generate_chat(adapter, asks, DEFAULT_MAX_NEW, batch_size=16)
    else:
        prompts = [
            f"Question: {it['problem']}\nGive a concise factual answer, or say \"I don't know\" if unsure.\nAnswer:"
            for it in items
        ]
        gens = adapters.batch_generate(adapter, prompts, DEFAULT_MAX_NEW, batch_size=16)

    ok = 0
    abstained = 0
    attempted = 0
    item_rows: list[dict[str, Any]] = []
    for it, gen in zip(items, gens, strict=True):
        cleaned = adapters.strip_ship_thought(gen).strip().splitlines()[0] if gen.strip() else ""
        abstain = is_abstention(cleaned)
        passed = (not abstain) and matches_gold(cleaned, it["gold"])
        if abstain:
            abstained += 1
        else:
            attempted += 1
        if passed:
            ok += 1
        if return_items:
            item_rows.append(
                {
                    "id": it["id"],
                    "ok": passed,
                    "abstained": abstain,
                    "pred": cleaned[:160],
                    "gold": it["gold"],
                }
            )

    res: dict[str, Any] = common.proportion_score(ok, len(items))
    res["metrics"] = {
        "simpleqa/accuracy": res["value"],
        "simpleqa/abstained_rate": (abstained / len(items)) if items else 0.0,
        "simpleqa/attempted_accuracy": (ok / attempted) if attempted else 0.0,
        "simpleqa/n": float(len(items)),
    }
    if return_items:
        res["items"] = item_rows
    return res
