"""BIG-Bench Hard (`lukaemon/bbh`) and CommonsenseQA (`tau/commonsense_qa`).

Two classic reasoning standards widely reported on small-model cards (Granite-4.0-350M,
SmolLM2/3, Qwen3-0.6B, MobileLLM-R1):
  - `commonsenseqa`: 1,221 5-option commonsense reasoning MC questions (`acc_norm`).
  - `bbh`: Stratified sample across multiple-choice & binary BIG-Bench Hard tasks
    (causal judgement, boolean expressions, date understanding, logical deduction, formal fallacies,
    disambiguation QA, geometric shapes, navigate, penguins in a table, reasoning about colored
    objects, snarks, sports understanding, temporal sequences, web of lies) scored with exact
    length-normalised continuation log-likelihood so base and instruct models compare cleanly.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1

_CSQA_LETTERS = "ABCDE"
_BBH_OPTION_RE = re.compile(r"\(([A-Z])\)\s*([^\n]+)")

# High-signal MC / binary tasks from lukaemon/bbh (every item has unambiguous closed options)
BBH_SUBTASKS: tuple[tuple[str, str], ...] = (
    ("boolean_expressions", "bool"),
    ("causal_judgement", "yesno"),
    ("formal_fallacies", "valid"),
    ("navigate", "yesno"),
    ("sports_understanding", "yesno"),
    ("web_of_lies", "yesno"),
    ("date_understanding", "options"),
    ("disambiguation_qa", "options"),
    ("geometric_shapes", "options"),
    ("logical_deduction_three_objects", "options"),
    ("logical_deduction_five_objects", "options"),
    ("penguins_in_a_table", "options"),
    ("reasoning_about_colored_objects", "options"),
    ("snarks", "options"),
    ("temporal_sequences", "options"),
)


def load_commonsenseqa(limit: int | None = None, *, seed: int = 42, path: Path | None = None) -> list[dict[str, Any]]:
    override = os.environ.get("NOTHINGUP_COMMONSENSEQA_PARQUET")
    p = (
        path
        if path is not None
        else (
            Path(override)
            if override
            else common.fetch_hf_file(
                "tau/commonsense_qa",
                "data/validation-00000-of-00001.parquet",
                "commonsenseqa/validation.parquet",
            )
        )
    )
    rows = common.read_parquet(p)
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        q = str(r.get("question") or "").strip()
        ans_key = str(r.get("answerKey") or "").strip().upper()
        choices_obj = r.get("choices") or {}
        labels = list(choices_obj.get("label") or [])
        texts = list(choices_obj.get("text") or [])
        if not q or not texts or ans_key not in labels:
            continue
        ans_idx = labels.index(ans_key)
        prompt = f"Question: {q}\nAnswer:"
        items.append(
            {
                "id": str(r.get("id") or f"csqa-{idx}"),
                "prompt": prompt,
                "choices": [f" {str(t).strip()}" for t in texts],
                "answer": ans_idx,
            }
        )
    return common.sample_rows(items, limit, seed=seed)


def _bbh_choices_for(kind: str, text: str, target: str) -> tuple[list[str], int] | None:
    tgt = target.strip()
    if kind == "bool":
        opts = ["True", "False"]
        if tgt not in opts:
            return None
        return [f" {o}" for o in opts], opts.index(tgt)
    if kind == "yesno":
        opts = ["Yes", "No"]
        if tgt not in opts:
            return None
        return [f" {o}" for o in opts], opts.index(tgt)
    if kind == "valid":
        opts = ["valid", "invalid"]
        if tgt not in opts:
            return None
        return [f" {o}" for o in opts], opts.index(tgt)
    # Closed-option tasks with "(A) ... (B) ..." choices in `input`
    found = _BBH_OPTION_RE.findall(text)
    if len(found) < 2:
        return None
    letters = [f"({letter})" for letter, _ in found]
    if tgt not in letters:
        return None
    return [f" {lbl}" for lbl in letters], letters.index(tgt)


def load_bbh(limit: int | None = None, *, seed: int = 42, per_task_dir: Path | None = None) -> list[dict[str, Any]]:
    cap = limit if (limit is not None and limit > 0) else 150
    per_sub = max(2, (cap + len(BBH_SUBTASKS) - 1) // len(BBH_SUBTASKS))
    items: list[dict[str, Any]] = []
    for subtask, kind in BBH_SUBTASKS:
        if per_task_dir is not None:
            p = per_task_dir / f"{subtask}.parquet"
        else:
            p = common.fetch_hf_file(
                "lukaemon/bbh",
                f"{subtask}/test-00000-of-00001.parquet",
                f"bbh/{subtask}_test.parquet",
            )
        rows = common.read_parquet(p)
        sub_items: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            inp = str(r.get("input") or "").strip()
            tgt = str(r.get("target") or "").strip()
            parsed = _bbh_choices_for(kind, inp, tgt)
            if parsed is None:
                continue
            choices, ans_idx = parsed
            sub_items.append(
                {
                    "id": f"bbh-{subtask}-{idx}",
                    "subtask": subtask,
                    "prompt": f"{inp}\nAnswer:",
                    "choices": choices,
                    "answer": ans_idx,
                }
            )
        items.extend(common.sample_rows(sub_items, per_sub, seed=seed))
    return common.sample_rows(items, cap, seed=seed)


def eval_commonsenseqa(
    adapter: adapters.ModelAdapter,
    limit: int | None = None,
    *,
    return_items: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import industry_suite

    return industry_suite.eval_mc(
        adapter,
        load_commonsenseqa(limit=limit, path=path),
        length_norm=True,
        return_items=return_items,
    )


def eval_bbh(
    adapter: adapters.ModelAdapter,
    limit: int | None = None,
    *,
    return_items: bool = False,
    per_task_dir: Path | None = None,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import industry_suite

    return industry_suite.eval_mc(
        adapter,
        load_bbh(limit=limit, per_task_dir=per_task_dir),
        length_norm=True,
        return_items=return_items,
    )
