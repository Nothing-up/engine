"""GPQA Diamond (`wanfq/gpqa`, Rein et al., 2023): 198 graduate-level science multiple-choice questions
across Physics, Chemistry, and Biology.

Each item exposes both:
  - `question`, `options`, `answer`, `id`, `config`, `part` for `nothingup.eval.arc_ai2.score_questions`
  - `prompt`, `choices`, `answer` for `nothingup.eval.industry_suite.eval_mc(..., length_norm=True)`
so Nothing Up MLX/PyTorch ships and Hugging Face outside models are scored with the exact same zero-shot
length-normalized continuation log-likelihood (`acc_norm`).
"""

from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Any

from nothingup.kernel import paths

VERSION = 1
TOTAL_COUNT = 198
CHANCE = 0.25


def cache_path() -> Path:
    override = os.environ.get("NOTHINGUP_GPQA_CSV")
    if override:
        return Path(override)
    d = paths.data_dir() / "benchmarks" / "gpqa"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "gpqa_diamond.csv"
    if not p.exists():
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import hf_hub_download

        src = hf_hub_download("wanfq/gpqa", "data/gpqa_diamond.csv", repo_type="dataset")
        p.write_bytes(Path(src).read_bytes())
    return p


def load_questions(limit: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    with cache_path().open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        q = str(r.get("Question") or "").strip()
        correct = str(r.get("Correct Answer") or "").strip()
        inc1 = str(r.get("Incorrect Answer 1") or "").strip()
        inc2 = str(r.get("Incorrect Answer 2") or "").strip()
        inc3 = str(r.get("Incorrect Answer 3") or "").strip()
        if not q or not correct or not inc1 or not inc2 or not inc3:
            continue
        tagged = [(True, correct), (False, inc1), (False, inc2), (False, inc3)]
        rng = random.Random(seed + idx)
        rng.shuffle(tagged)
        opts = [txt for _, txt in tagged]
        ans_idx = next(i for i, (is_ok, _) in enumerate(tagged) if is_ok)
        rec_id = str(r.get("Record ID") or f"gpqa_{idx:03d}").strip()
        items.append(
            {
                "id": rec_id,
                "config": "gpqa_diamond",
                "part": "test",
                "domain": str(r.get("High-level domain") or "").strip(),
                "subdomain": str(r.get("Subdomain") or "").strip(),
                "question": q,
                "options": opts,
                "prompt": f"Question: {q}\nAnswer:",
                "choices": [" " + o for o in opts],
                "answer": ans_idx,
            }
        )
    if limit is not None and 0 < limit < len(items):
        rng_s = random.Random(seed)
        order = list(range(len(items)))
        rng_s.shuffle(order)
        items = [items[i] for i in sorted(order[:limit])]
    return items
