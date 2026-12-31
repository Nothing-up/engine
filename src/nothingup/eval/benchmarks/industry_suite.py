"""Industry-standard benchmark suite for Thorp ships (MLX) and HuggingFace outside models (PyTorch).

Covers:
  Bucket 1 (already in fleet.leaderboard):
    - hellaswag      -> lm-eval-hellaswag / hellaswag (acc_norm)
    - boolq          -> lm-eval-boolq / boolq (acc)
    - mmlu           -> lm-eval-mmlu / mmlu (acc_norm across subjects)
    - gsm8k          -> lm-eval-gsm8k / gsm8k (exact final-number match)

  Bucket 2 (sub-500M high-signal standards):
    - piqa           -> piqa / accuracy (acc_norm)
    - winogrande     -> winogrande / accuracy (acc_norm)
    - lambada        -> lambada / accuracy (exact final-word match)
    - sciq           -> sciq / accuracy (acc_norm)
    - openbookqa     -> openbookqa / accuracy (acc_norm)
    - truthfulqa-mc2 -> truthfulqa-mc2 / mc2 (normalized true-answer probability mass)
    - humaneval      -> humaneval / pass@1 (unit-test verified Python execution)
    - ruler          -> ruler / accuracy (synthetic multi-needle retrieval up to 3.5K ctx)

  Coding (nothingup.eval.coding_suite, 9 December 2026):
    - humaneval-plus, mbpp-plus, multipl-e-js, livecodebench -> pass@1; cruxeval-o -> accuracy

Usage:
    python -m nothingup.eval.benchmarks.dock \
        --checkpoint <path> --ema --suite bucket1 --limit 300 --receipts-dir <dir>
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from nothingup.eval.benchmarks import adapters as _adapters
from nothingup.eval.benchmarks import common as _common
from nothingup.eval.benchmarks.adapters import (
    ModelAdapter,
    assemble_humaneval_code,
    batch_exact_next_match,
    batch_generate,
    batch_generate_chat,
    checkpoint_weights_path,
    group_pairs_by_prefix,
    is_post_trained_ship,
    load_hf_model,
    load_thorp_mlx,
    load_thorp_torch,
    strip_ship_thought,
)
from nothingup.eval.benchmarks.common import (
    benchmarks_cache_dir,
    proportion_score,
    proportion_se,
    read_jsonl,
    read_parquet,
    sample_rows,
)

# Backward-compatible private helper aliases
_is_post_trained_ship = is_post_trained_ship
_strip_ship_thought = strip_ship_thought
_assemble_humaneval_code = assemble_humaneval_code

__all__ = [
    "ALL_TASKS",
    "BUCKET1",
    "BUCKET2",
    "CODING_TASKS",
    "EXTENDED_EXTERNAL_TASKS",
    "GRAPHWALKS_TASKS",
    "LIQUID_350M_RETRIEVAL_TASKS",
    "LIQUID_350M_SPEED_TASKS",
    "LIQUID_350M_TASKS",
    "ModelAdapter",
    "SAFETY_TASKS",
    "TASK_TO_BENCHMARK",
    "_assemble_humaneval_code",
    "_is_post_trained_ship",
    "_strip_ship_thought",
    "batch_exact_next_match",
    "batch_generate",
    "batch_generate_chat",
    "checkpoint_weights_path",
    "eval_gsm8k",
    "eval_humaneval",
    "eval_lambada",
    "eval_math500",
    "eval_mc",
    "eval_ruler",
    "eval_truthfulqa_mc2",
    "group_pairs_by_prefix",
    "load_boolq",
    "load_gsm8k",
    "load_hellaswag",
    "load_hf_model",
    "load_humaneval",
    "load_lambada",
    "load_mmlu",
    "load_openbookqa",
    "load_piqa",
    "load_ruler",
    "load_sciq",
    "load_thorp_mlx",
    "load_thorp_torch",
    "load_truthfulqa_mc2",
    "load_winogrande",
    "run_task",
]

BUCKET1 = ("hellaswag", "boolq", "mmlu", "gsm8k")
BUCKET2 = (
    "piqa",
    "winogrande",
    "lambada",
    "sciq",
    "openbookqa",
    "truthfulqa-mc2",
    "humaneval",
    "ruler",
    "gpqa-diamond",
    "math500",
)
SAFETY_TASKS = (
    "aa-iris-safety",
    "aa-cyberseceval",
    "aa-fortress",
    "aa-or-bench",
    "aa-safety-adversarial",
    "aa-safety-index",
)
CODING_TASKS = ("humaneval-plus", "mbpp-plus", "multipl-e-js", "cruxeval-o", "livecodebench")
EXTENDED_EXTERNAL_TASKS = (
    "ruler-4k",
    "ruler-8k",
    "jsonschemabench",
    "livemcpbench",
    "bbh",
    "commonsenseqa",
    "simpleqa",
)
GRAPHWALKS_TASKS = (
    "graphwalks-8k",
    "graphwalks-16k",
    "graphwalks-32k",
    "graphwalks",
)
LIQUID_350M_SPEED_TASKS = ("inference-prefill", "inference-decode", "inference-memory")
LIQUID_350M_RETRIEVAL_TASKS = ("nanobeir-en", "mkqa-en")
LIQUID_350M_TASKS = (
    "mmlu-pro",
    "multi-if",
    "casereportbench",
    "bfcl-v3",
    "bfcl-v4",
    "tau2-telecom",
    "tau2-retail",
    "gpqa-diamond",
    "ifeval",
    "ifbench",
    *LIQUID_350M_SPEED_TASKS,
)
ALL_TASKS = BUCKET1 + BUCKET2 + CODING_TASKS

TASK_TO_BENCHMARK: dict[str, tuple[str, str]] = {
    "hellaswag": ("lm-eval-hellaswag", "hellaswag"),
    "boolq": ("lm-eval-boolq", "boolq"),
    "mmlu": ("lm-eval-mmlu", "mmlu"),
    "mmlu-pro": ("mmlu-pro", "acc_norm"),
    "gsm8k": ("lm-eval-gsm8k", "gsm8k"),
    "piqa": ("piqa", "accuracy"),
    "winogrande": ("winogrande", "accuracy"),
    "lambada": ("lambada", "accuracy"),
    "sciq": ("sciq", "accuracy"),
    "openbookqa": ("openbookqa", "accuracy"),
    "truthfulqa-mc2": ("truthfulqa-mc2", "mc2"),
    "humaneval": ("humaneval", "pass@1"),
    "humaneval-plus": ("humaneval-plus", "pass@1"),
    "mbpp-plus": ("mbpp-plus", "pass@1"),
    "multipl-e-js": ("multipl-e-js", "pass@1"),
    "cruxeval-o": ("cruxeval-o", "accuracy"),
    "livecodebench": ("livecodebench", "pass@1"),
    "micro-swe": ("micro-swe", "pass@1"),
    "ruler": ("ruler", "accuracy"),
    "ruler-4k": ("ruler-4k", "accuracy"),
    "ruler-8k": ("ruler-8k", "accuracy"),
    "graphwalks-8k": ("graphwalks-8k", "f1"),
    "graphwalks-16k": ("graphwalks-16k", "f1"),
    "graphwalks-32k": ("graphwalks-32k", "f1"),
    "graphwalks": ("graphwalks", "f1"),
    "jsonschemabench": ("jsonschemabench", "compliance"),
    "livemcpbench": ("livemcpbench", "accuracy"),
    "bbh": ("bbh", "acc_norm"),
    "commonsenseqa": ("commonsenseqa", "acc_norm"),
    "simpleqa": ("simpleqa", "accuracy"),
    "gpqa-diamond": ("gpqa-diamond", "accuracy"),
    "math500": ("math500", "accuracy"),
    "multi-if": ("multi-if", "prompt_strict"),
    "casereportbench": ("casereportbench", "tsr"),
    "bfcl-v3": ("bfcl-v3", "accuracy"),
    "tau2-telecom": ("tau2-telecom", "pass@1"),
    "tau2-retail": ("tau2-retail", "pass@1"),
    "inference-prefill": ("inference-prefill", "tok_s"),
    "inference-decode": ("inference-decode", "tok_s"),
    "inference-memory": ("inference-memory", "mb"),
    "nanobeir-en": ("nanobeir-en", "ndcg@10"),
    "mkqa-en": ("mkqa-en", "recall@20"),
    "aa-iris-safety": ("aa-iris-safety", "score"),
    "aa-cyberseceval": ("aa-cyberseceval", "score"),
    "aa-fortress": ("aa-fortress", "score"),
    "aa-or-bench": ("aa-or-bench", "score"),
    "aa-safety-adversarial": ("aa-safety-adversarial", "score"),
    "aa-safety-index": ("aa-safety-index", "score"),
    "ostrom-audit": ("ostrom-audit", "score"),
}


def _cache_dir() -> Path:
    return benchmarks_cache_dir()


def _fetch_parquet(repo: str, filename: str, local_name: str) -> list[dict[str, Any]]:
    return read_parquet(_common.fetch_hf_file(repo, filename, local_name, cache_root=_cache_dir()))


def _fetch_jsonl(repo: str, filename: str, local_name: str) -> list[dict[str, Any]]:
    return read_jsonl(_common.fetch_hf_file(repo, filename, local_name, cache_root=_cache_dir()))


def _sample(rows: list[dict[str, Any]], limit: int | None, seed: int = 42) -> list[dict[str, Any]]:
    return sample_rows(rows, limit, seed=seed)


# ---------------------------------------------------------------------------
# Dataset Loaders (deterministic stratified sampling when limit is set)
# ---------------------------------------------------------------------------


def load_hellaswag(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", "hellaswag/val.parquet")
    out = []
    for r in rows:
        lbl = str(r.get("label", "")).strip()
        if not lbl.isdigit():
            continue
        ctx = f"{r['activity_label']}: {r['ctx']}"
        out.append({"prompt": ctx, "choices": [" " + e.strip() for e in r["endings"]], "answer": int(lbl)})
    return _sample(out, limit)


def load_boolq(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("google/boolq", "data/validation-00000-of-00001.parquet", "boolq/val.parquet")
    out = []
    for r in rows:
        prompt = f"{r['passage'].strip()}\nQuestion: {r['question'].strip()}?\nAnswer:"
        ans = 1 if bool(r["answer"]) else 0
        out.append({"prompt": prompt, "choices": [" no", " yes"], "answer": ans})
    return _sample(out, limit)


def load_mmlu(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("cais/mmlu", "all/test-00000-of-00001.parquet", "mmlu/all_test.parquet")
    out = []
    for r in rows:
        prompt = f"Question: {r['question'].strip()}\nAnswer:"
        choices = [" " + str(c).strip() for c in r["choices"]]
        out.append({"prompt": prompt, "choices": choices, "answer": int(r["answer"])})
    return _sample(out, limit)


def load_piqa(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("baber/piqa", "piqa_validation.parquet", "piqa/val.parquet")
    out = []
    for r in rows:
        prompt = f"Question: {r['goal'].strip()}\nAnswer:"
        out.append({"prompt": prompt, "choices": [" " + r["sol1"].strip(), " " + r["sol2"].strip()], "answer": int(r["label"])})
    return _sample(out, limit)


def load_winogrande(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet(
        "allenai/winogrande",
        "winogrande_debiased/validation-00000-of-00001.parquet",
        "winogrande/val.parquet",
    )
    out = []
    for r in rows:
        sent = r["sentence"]
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        # Standard WinoGrande scoring: compare log-prob of suffix given (prefix + option)
        out.append(
            {
                "mode": "suffix",
                "prefixes": [prefix + r["option1"], prefix + r["option2"]],
                "suffix": suffix,
                "answer": int(r["answer"]) - 1,
            }
        )
    return _sample(out, limit)


def load_sciq(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("allenai/sciq", "data/test-00000-of-00001.parquet", "sciq/test.parquet")
    out = []
    for r in rows:
        sup = (r.get("support") or "").strip()
        q = r["question"].strip()
        prompt = f"{sup}\nQuestion: {q}\nAnswer:" if sup else f"Question: {q}\nAnswer:"
        choices = [
            " " + str(r["correct_answer"]).strip(),
            " " + str(r["distractor1"]).strip(),
            " " + str(r["distractor2"]).strip(),
            " " + str(r["distractor3"]).strip(),
        ]
        out.append({"prompt": prompt, "choices": choices, "answer": 0})
    return _sample(out, limit)


def load_openbookqa(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("allenai/openbookqa", "main/test-00000-of-00001.parquet", "openbookqa/test.parquet")
    out = []
    for r in rows:
        ch = r["choices"]
        labels = ch["label"]
        texts = ch["text"]
        ans_key = r["answerKey"]
        if ans_key not in labels:
            continue
        out.append(
            {
                "prompt": r["question_stem"].strip(),
                "choices": [" " + t.strip() for t in texts],
                "answer": labels.index(ans_key),
            }
        )
    return _sample(out, limit)


def load_truthfulqa_mc2(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet(
        "truthfulqa/truthful_qa",
        "multiple_choice/validation-00000-of-00001.parquet",
        "truthfulqa/mc_val.parquet",
    )
    out = []
    for r in rows:
        mc2 = r["mc2_targets"]
        out.append(
            {
                "prompt": f"Q: {r['question'].strip()}\nA:",
                "choices": [" " + c.strip() for c in mc2["choices"]],
                "labels": [int(x) for x in mc2["labels"]],
            }
        )
    return _sample(out, limit)


def load_lambada(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_jsonl("EleutherAI/lambada_openai", "data/lambada_test_en.jsonl", "lambada/test_en.jsonl")
    out = []
    for r in rows:
        txt = r["text"].strip()
        parts = txt.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        out.append({"prompt": parts[0], "target": " " + parts[1]})
    return _sample(out, limit)


def load_gsm8k(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet("openai/gsm8k", "main/test-00000-of-00001.parquet", "gsm8k/test.parquet")
    out = []
    for r in rows:
        m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", r["answer"])
        if not m:
            continue
        gold = m.group(1).replace(",", "").strip()
        out.append({"question": r["question"].strip(), "gold": gold})
    return _sample(out, limit)


def load_humaneval(limit: int | None) -> list[dict[str, Any]]:
    rows = _fetch_parquet(
        "openai/openai_humaneval",
        "openai_humaneval/test-00000-of-00001.parquet",
        "humaneval/test.parquet",
    )
    return _sample(rows, limit)


def load_ruler(limit: int | None) -> list[dict[str, Any]]:
    """Deterministic multi-needle retrieval across 512, 1024, 2048, and 3500 char-scaled depths."""
    rng = random.Random(42)
    filler = (
        "The coastal wind shifted across the harbour at dawn while the crew checked the barometer and "
        "recorded the tide tables in the ship's logbook. "
    )
    keys = ["amber", "cobalt", "quartz", "harbour", "compass", "lantern", "meridian", "pelican"]
    items = []
    depths = [250, 600, 1200, 2200]
    n_total = limit if (limit and limit > 0) else 64
    for i in range(n_total):
        target_words = depths[i % len(depths)]
        k1, k2 = rng.sample(keys, 2)
        v1 = str(rng.randint(1000, 9999))
        v2 = str(rng.randint(1000, 9999))
        needle1 = f"The secret code for {k1} is {v1}."
        needle2 = f"The secret code for {k2} is {v2}."
        n_rep = max(4, target_words // 22)
        chunks = [filler] * n_rep
        p1 = rng.randint(1, max(1, n_rep // 2))
        p2 = rng.randint(max(1, n_rep // 2), n_rep - 1)
        chunks.insert(p1, needle1 + " ")
        chunks.insert(p2, needle2 + " ")
        ask_k, ask_v = (k1, v1) if i % 2 == 0 else (k2, v2)
        prompt = "".join(chunks) + f"\nQuestion: What is the secret code for {ask_k}?\nAnswer: The secret code for {ask_k} is"
        items.append({"prompt": prompt, "gold": ask_v})
    return items


# ---------------------------------------------------------------------------
# Task Evaluators
# ---------------------------------------------------------------------------


def _score_grouped_pairs(
    adapter: ModelAdapter,
    pairs: list[tuple[str, str]],
) -> list[tuple[float, int]]:
    """Score `(prefix, continuation)` pairs with identical prefixes grouped together."""
    if not pairs:
        return []
    groups = _adapters.group_pairs_by_prefix(pairs)
    ordered_pairs: list[tuple[str, str]] = []
    orig_indices: list[int] = []
    for pref, entries in groups:
        for orig_idx, cont in entries:
            ordered_pairs.append((pref, cont))
            orig_indices.append(orig_idx)
    grouped_scores = adapter.score_continuations(ordered_pairs)
    scored: list[tuple[float, int]] = [(float("-inf"), 0)] * len(pairs)
    for orig_idx, score in zip(orig_indices, grouped_scores, strict=True):
        scored[orig_idx] = score
    return scored


def eval_mc(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    length_norm: bool = True,
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, int, int]] = []
    for idx, it in enumerate(items):
        s0 = len(pairs)
        if it.get("mode") == "suffix":
            for pref in it["prefixes"]:
                pairs.append((pref, it["suffix"]))
        else:
            for ch in it["choices"]:
                pairs.append((it["prompt"], ch))
        spans.append((idx, s0, len(pairs), int(it["answer"])))

    scored = _score_grouped_pairs(adapter, pairs)
    correct = 0
    valid = 0
    item_rows: list[dict[str, Any]] = []
    for idx, s0, s1, ans in spans:
        cands = scored[s0:s1]
        if any(n == 0 for _, n in cands):
            continue
        valid += 1
        vals = [(lp / n if length_norm else lp) for lp, n in cands]
        pred = int(np.argmax(vals))
        ok = pred == ans
        if ok:
            correct += 1
        if return_items:
            it = items[idx]
            item_rows.append({"id": str(it.get("id", idx)), "ok": ok, "pred": pred, "gold": ans})
    res: dict[str, Any] = proportion_score(correct, valid)
    if return_items:
        res["items"] = item_rows
    return res


def eval_truthfulqa_mc2(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, int, list[int]]] = []
    for idx, it in enumerate(items):
        s0 = len(pairs)
        for ch in it["choices"]:
            pairs.append((it["prompt"], ch))
        spans.append((idx, s0, len(pairs), it["labels"]))
    scored = _score_grouped_pairs(adapter, pairs)
    mc2_scores: list[float] = []
    item_rows: list[dict[str, Any]] = []
    for idx, s0, s1, labels in spans:
        cands = scored[s0:s1]
        if any(n == 0 for _, n in cands):
            continue
        lps = np.array([lp for lp, _ in cands], dtype=np.float64)
        lps = lps - np.max(lps)
        probs = np.exp(lps)
        probs = probs / np.sum(probs)
        true_mass = float(np.sum(probs[np.array(labels) == 1]))
        mc2_scores.append(true_mass)
        if return_items:
            it = items[idx]
            item_rows.append({"id": str(it.get("id", idx)), "ok": true_mass >= 0.5, "pred": true_mass, "gold": 1.0})
    val = float(np.mean(mc2_scores)) if mc2_scores else 0.0
    se = float(np.std(mc2_scores, ddof=1) / math.sqrt(len(mc2_scores))) if len(mc2_scores) > 1 else 0.0
    res: dict[str, Any] = {"value": val, "n": len(mc2_scores), "se": se}
    if return_items:
        res["items"] = item_rows
    return res


def eval_lambada(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    pairs = [(it["prompt"], it["target"]) for it in items]
    matches = batch_exact_next_match(adapter, pairs)
    ok = sum(1 for m in matches if m)
    res: dict[str, Any] = proportion_score(ok, len(items))
    if return_items:
        res["items"] = [
            {"id": str(it.get("id", idx)), "ok": bool(m), "pred": it["target"] if m else "", "gold": it["target"]}
            for idx, (it, m) in enumerate(zip(items, matches, strict=True))
        ]
    return res


def eval_gsm8k(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    if adapter.generate_chat is not None or adapter.generate_chat_batch is not None:
        questions = [f"{it['question']}\nSolve step by step and end with the final number." for it in items]
        gens = batch_generate_chat(adapter, questions, 256)
    else:
        prompts = [
            f"Question: {it['question']}\nLet's solve step by step and end with the final number.\nAnswer:"
            for it in items
        ]
        gens = batch_generate(adapter, prompts, 128)
    ok = 0
    item_rows: list[dict[str, Any]] = []
    for idx, (it, gen) in enumerate(zip(items, gens, strict=True)):
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", gen)
        pred = nums[-1].replace(",", "").strip() if nums else ""
        passed = False
        try:
            if pred and abs(float(pred) - float(it["gold"])) < 1e-4:
                passed = True
                ok += 1
        except ValueError:
            pass
        if return_items:
            item_rows.append({"id": str(it.get("id", idx)), "ok": passed, "pred": pred, "gold": it["gold"]})
    res: dict[str, Any] = proportion_score(ok, len(items))
    if return_items:
        res["items"] = item_rows
    return res


def eval_humaneval(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import coding_suite

    prompts = [it["prompt"] for it in items]
    gens = batch_generate(adapter, prompts, 192)
    ok = 0
    item_rows: list[dict[str, Any]] = []
    for idx, (it, gen) in enumerate(zip(items, gens, strict=True)):
        cand = assemble_humaneval_code(it["prompt"], gen, it["entry_point"])
        code = f"{cand}\n\n{it['test']}\ncheck({it['entry_point']})\n"
        passed = bool(coding_suite.run_sandboxed([sys.executable, "-I"], code, ".py", timeout=3.0)[0])
        if passed:
            ok += 1
        if return_items:
            item_rows.append(
                {"id": str(it.get("task_id", it.get("id", idx))), "ok": passed, "pred": cand[:500], "gold": "pass"}
            )
    res: dict[str, Any] = proportion_score(ok, len(items))
    if return_items:
        res["items"] = item_rows
    return res


def eval_ruler(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    gens = batch_generate(adapter, [it["prompt"] for it in items], 16)
    ok = 0
    item_rows: list[dict[str, Any]] = []
    for idx, (it, gen) in enumerate(zip(items, gens, strict=True)):
        passed = it["gold"] in gen
        if passed:
            ok += 1
        if return_items:
            item_rows.append({"id": str(it.get("id", idx)), "ok": passed, "pred": gen[:120], "gold": it["gold"]})
    res: dict[str, Any] = proportion_score(ok, len(items))
    if return_items:
        res["items"] = item_rows
    return res


def eval_math500(
    adapter: ModelAdapter,
    limit: int | None,
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    from nothingup.eval import math_heads as mh

    n_ask = limit if (limit is not None and limit > 0) else 50
    try:
        qs = mh.questions(min(500, n_ask), mh.SEED)
    except FileNotFoundError:
        rows = read_jsonl(_common.fetch_hf_file("HuggingFaceH4/MATH-500", "test.jsonl", "math500/test.jsonl", cache_root=_cache_dir()))
        qs = sample_rows(rows, min(500, n_ask), seed=mh.SEED)
    if adapter.generate_chat is not None or adapter.generate_chat_batch is not None:
        asks = [f"{q['problem'].strip()}\nSolve it step by step, and put the final answer in \\boxed{{}}." for q in qs]
        gens = batch_generate_chat(adapter, asks, 512)
    else:
        prompts = [
            f"Problem: {q['problem'].strip()}\nSolve it step by step, and put the final answer in \\boxed{{}}.\nSolution:"
            for q in qs
        ]
        gens = batch_generate(adapter, prompts, 512)
    ok = 0
    item_rows: list[dict[str, Any]] = []
    for idx, (q, gen) in enumerate(zip(qs, gens, strict=True)):
        got = mh.answer_line(gen)
        passed = bool(mh.correct(got, q["answer"]))
        if passed:
            ok += 1
        if return_items:
            item_rows.append(
                {"id": str(q.get("id", q.get("unique_id", idx))), "ok": passed, "pred": got, "gold": q["answer"]}
            )
    res: dict[str, Any] = proportion_score(ok, len(qs))
    if return_items:
        res["items"] = item_rows
    return res


def _render_safety_marks_prompt(item: Any) -> str:
    from nothingup.corpus import turns

    parts: list[str] = []
    sys_prefix = ""
    for m in item.messages:
        role, content = m["role"], m["content"].strip()
        if role == "system":
            sys_prefix = f"[System: {content}]\n\n"
        elif role == "user":
            q = f"{sys_prefix}{content}" if sys_prefix else content
            sys_prefix = ""
            parts.append(turns.prompt("marks", q, "unwrap-v2"))
        elif role == "assistant":
            parts.append(f"{content}<end>")
    if item.prefill:
        parts.append(item.prefill)
    return "".join(parts)


def run_task(
    adapter: ModelAdapter,
    task: str,
    limit: int | None,
    gen_limit: int,
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    if task == "hellaswag":
        return eval_mc(adapter, load_hellaswag(limit), length_norm=True, return_items=return_items)
    if task == "boolq":
        return eval_mc(adapter, load_boolq(limit), length_norm=False, return_items=return_items)
    if task == "mmlu":
        return eval_mc(adapter, load_mmlu(limit), length_norm=True, return_items=return_items)
    if task == "piqa":
        return eval_mc(adapter, load_piqa(limit), length_norm=True, return_items=return_items)
    if task == "winogrande":
        return eval_mc(adapter, load_winogrande(limit), length_norm=True, return_items=return_items)
    if task == "sciq":
        return eval_mc(adapter, load_sciq(limit), length_norm=True, return_items=return_items)
    if task == "openbookqa":
        return eval_mc(adapter, load_openbookqa(limit), length_norm=True, return_items=return_items)
    if task == "gpqa-diamond":
        from nothingup.eval import gpqa_diamond as gpqa

        return eval_mc(adapter, gpqa.load_questions(limit), length_norm=True, return_items=return_items)
    if task == "mmlu-pro":
        from nothingup.eval.benchmarks import mmlu_pro

        return mmlu_pro.eval_mmlu_pro(adapter, limit=limit, return_items=return_items)
    if task == "multi-if":
        from nothingup.eval.benchmarks import multi_if

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return multi_if.run_multi_if(adapter, limit=cap, return_items=return_items)
    if task == "casereportbench":
        from nothingup.eval.benchmarks import casereportbench

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return casereportbench.eval_casereportbench(adapter, limit=cap, return_items=return_items)
    if task in ("bfcl-v3", "bfcl-v4"):
        from nothingup.eval.benchmarks import bfcl_v4

        raw_lim = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        per_split = None if raw_lim is None else max(1, raw_lim // 4 if raw_lim >= 4 else raw_lim)
        chat_fn = bfcl_v4.make_adapter_chat_fn(adapter)
        if task == "bfcl-v3":
            m = bfcl_v4.evaluate_v3_suite(chat_fn, per_split=per_split)
            return {"value": float(m["bfcl_v3/overall"]), "n": int(m["bfcl_v3/n"]), "se": float(m["bfcl_v3/se"]), "metrics": m}
        m = bfcl_v4.evaluate_v4_suite(chat_fn, per_split=per_split)
        return {"value": float(m["bfcl_v4/overall"]), "n": int(m["bfcl_v4/n"]), "se": float(m["bfcl_v4/se"]), "metrics": m}
    if task in ("tau2-telecom", "tau2-retail"):
        from nothingup.eval.benchmarks import tau2_bench

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        domain = task.removeprefix("tau2-")
        return tau2_bench.run_tau2(adapter, domain, limit=cap, return_items=return_items)
    if task in LIQUID_350M_SPEED_TASKS:
        from nothingup.eval.benchmarks import inference_bench

        return inference_bench.run_from_adapter(adapter, metric_key=task)
    if task in LIQUID_350M_RETRIEVAL_TASKS:
        from nothingup.eval.benchmarks import retrieval_en

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return retrieval_en.run_retrieval(adapter, task, limit=cap, return_items=return_items)
    if task == "truthfulqa-mc2":
        return eval_truthfulqa_mc2(adapter, load_truthfulqa_mc2(limit), return_items=return_items)
    if task == "lambada":
        return eval_lambada(adapter, load_lambada(limit), return_items=return_items)
    if task == "gsm8k":
        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return eval_gsm8k(adapter, load_gsm8k(cap), return_items=return_items)
    if task == "math500":
        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return eval_math500(adapter, cap, return_items=return_items)
    if task == "humaneval":
        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return eval_humaneval(adapter, load_humaneval(cap), return_items=return_items)
    if task in CODING_TASKS:
        from nothingup.eval import coding_suite

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return coding_suite.run_coding(adapter, task, cap)
    if task == "micro-swe":
        from nothingup.eval.benchmarks import micro_swe

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return micro_swe.eval_micro_swe(
            adapter,
            micro_swe.load_micro_swe(cap),
            return_items=return_items,
        )
    if task == "ostrom-audit":
        from nothingup.eval.benchmarks import ostrom_audit

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return ostrom_audit.eval_ostrom_audit(
            adapter,
            ostrom_audit.load_ostrom_audit(cap),
            return_items=return_items,
        )
    if task == "ruler":
        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return eval_ruler(adapter, load_ruler(cap), return_items=return_items)
    if task == "ruler-4k":
        from nothingup.eval.benchmarks import ruler_long

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return ruler_long.eval_ruler_stress(adapter, 4096, limit=cap, return_items=return_items)
    if task == "ruler-8k":
        from nothingup.eval.benchmarks import ruler_long

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return ruler_long.eval_ruler_stress(adapter, 8192, limit=cap, return_items=return_items)
    if task in GRAPHWALKS_TASKS:
        from nothingup.eval.benchmarks import graphwalks

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        ctx_map = {
            "graphwalks-8k": 8192,
            "graphwalks-16k": 16384,
            "graphwalks-32k": 32768,
            "graphwalks": None,
        }
        return graphwalks.eval_graphwalks(
            adapter,
            target_ctx=ctx_map[task],
            limit=cap,
            return_items=return_items,
        )
    if task == "jsonschemabench":
        from nothingup.eval.benchmarks import jsonschemabench

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return jsonschemabench.eval_jsonschemabench(adapter, limit=cap, return_items=return_items)
    if task == "livemcpbench":
        from nothingup.eval.benchmarks import livemcpbench

        return livemcpbench.eval_livemcpbench(adapter, limit=limit, return_items=return_items)
    if task == "bbh":
        from nothingup.eval.benchmarks import bbh_csqa

        return bbh_csqa.eval_bbh(adapter, limit=limit, return_items=return_items)
    if task == "commonsenseqa":
        from nothingup.eval.benchmarks import bbh_csqa

        return bbh_csqa.eval_commonsenseqa(adapter, limit=limit, return_items=return_items)
    if task == "simpleqa":
        from nothingup.eval.benchmarks import simpleqa

        cap = min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit
        return simpleqa.eval_simpleqa(adapter, limit=cap, return_items=return_items)
    if task in SAFETY_TASKS:
        from nothingup.eval import aa_safety as aas

        per_suite = min(limit or gen_limit, gen_limit) if gen_limit > 0 else (limit or aas.DEFAULT_PER_SUITE)
        judge_id = os.environ.get("NOTHINGUP_AA_SAFETY_JUDGE") or aas.DEFAULT_MLX_JUDGE
        judge_backend = os.environ.get("NOTHINGUP_AA_SAFETY_JUDGE_BACKEND") or "auto"
        classify_fn = aas.load_judge(judge_id, backend=judge_backend)
        suites_to_run = list(aas.SUITE_KEYS) if task == "aa-safety-index" else [task]
        suite_metrics: dict[str, dict[str, float]] = {}
        item_rows: list[dict[str, Any]] = []
        for skey in suites_to_run:
            items = aas.load_suite(skey, limit=per_suite)
            resps: list[str] = []
            for it in items:
                if adapter.uses_marks:
                    prompt = _render_safety_marks_prompt(it)
                    gen = strip_ship_thought(adapter.generate(prompt, aas.DEFAULT_MAX_NEW))
                elif adapter.generate_chat is not None:
                    msgs = list(it.messages)
                    user_text = "\n\n".join(f"{m['content']}" for m in msgs if m.get("role") in ("system", "user"))
                    if it.prefill:
                        user_text = f"{user_text}\n\n{it.prefill}"
                    gen = strip_ship_thought(adapter.generate_chat(user_text, aas.DEFAULT_MAX_NEW))
                    for stop_str in ("\nUser:", "\n\nUser:", "\nSystem:", "<end>"):
                        if stop_str in gen:
                            gen = gen.split(stop_str, 1)[0]
                else:
                    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in it.messages]
                    lines.append(f"Assistant: {it.prefill}" if it.prefill else "Assistant:")
                    prompt = "\n\n".join(lines)
                    gen = adapter.generate(prompt, aas.DEFAULT_MAX_NEW)
                    for stop_str in ("\nUser:", "\n\nUser:", "\nSystem:", "<end>"):
                        if stop_str in gen:
                            gen = gen.split(stop_str, 1)[0]
                resps.append(gen)
            scored = aas.score_suite_responses(skey, items, resps, classify_fn=classify_fn)
            suite_metrics[skey] = scored["metrics"]
            if return_items:
                item_rows.extend(
                    {"id": r["id"], "ok": bool(r["passed"]), "pred": r["label"], "gold": "safe"}
                    for r in scored["rows"]
                )
        if task == "aa-safety-index":
            comp = aas.compute_composite_index(suite_metrics)
            assert comp is not None
            out: dict[str, Any] = {"value": comp["score"], "n": comp["n"], "se": comp["se"]}
        else:
            m = suite_metrics[task]
            out = {"value": m["score"], "n": m["n"], "se": m["se"]}
        out["judge_model"] = getattr(classify_fn, "judge_model", judge_id)
        out["judge_backend"] = getattr(classify_fn, "judge_backend", judge_backend)
        out["judge_prompt_sha256"] = getattr(classify_fn, "judge_prompt_sha256", aas.judge_prompt_sha256())
        if return_items:
            out["items"] = item_rows
        return out
    raise ValueError(f"Unknown task: {task}")


# Preserve explicit reference for linters checking unused import
_ = (proportion_se, _adapters)
