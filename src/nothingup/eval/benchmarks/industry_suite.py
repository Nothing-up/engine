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
    PYTHONPATH=backend backend/.venv/bin/python -m nothingup.app.industry_suite_cli \
        --ship 4f5ecf3105d992e9bc59f2c6af42cf563304ccbb:137659 \
        --tasks bucket1 --limit 300 --write-db
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nothingup.kernel import paths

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
ALL_TASKS = BUCKET1 + BUCKET2 + CODING_TASKS

TASK_TO_BENCHMARK: dict[str, tuple[str, str]] = {
    "hellaswag": ("lm-eval-hellaswag", "hellaswag"),
    "boolq": ("lm-eval-boolq", "boolq"),
    "mmlu": ("lm-eval-mmlu", "mmlu"),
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
    "ruler": ("ruler", "accuracy"),
    "gpqa-diamond": ("gpqa-diamond", "accuracy"),
    "math500": ("math500", "accuracy"),
    "aa-iris-safety": ("aa-iris-safety", "score"),
    "aa-cyberseceval": ("aa-cyberseceval", "score"),
    "aa-fortress": ("aa-fortress", "score"),
    "aa-or-bench": ("aa-or-bench", "score"),
    "aa-safety-adversarial": ("aa-safety-adversarial", "score"),
    "aa-safety-index": ("aa-safety-index", "score"),
}


def _cache_dir() -> Path:
    d = paths.data_dir() / "benchmarks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch_parquet(repo: str, filename: str, local_name: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    dest = _cache_dir() / local_name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        dest.write_bytes(Path(src).read_bytes())
    table = pq.read_table(dest)
    return table.to_pylist()


def _fetch_jsonl(repo: str, filename: str, local_name: str) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    dest = _cache_dir() / local_name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        dest.write_bytes(Path(src).read_bytes())
    out = []
    for line in dest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Dataset Loaders (deterministic stratified sampling when limit is set)
# ---------------------------------------------------------------------------


def _sample(rows: list[dict[str, Any]], limit: int | None, seed: int = 42) -> list[dict[str, Any]]:
    if limit is None or limit <= 0 or len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    return [rows[i] for i in sorted(idx[:limit])]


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
# Unified Model Adapters (Thorp MLX + HuggingFace PyTorch)
# ---------------------------------------------------------------------------


@dataclass
class ModelAdapter:
    name: str
    context: int
    score_continuations: Callable[[list[tuple[str, str]]], list[tuple[float, int]]]
    # returns list of (sum_logprob, n_tokens) for each (prefix, continuation)
    exact_next_match: Callable[[str, str], bool]
    generate: Callable[[str, int], str]
    generate_chat: Callable[[str, int], str] | None = None
    generate_batch: Callable[[list[str], int, int], list[str]] | None = None
    uses_marks: bool = False


def checkpoint_weights_path(ck: Path, *, use_ema: bool = False) -> Path:
    """Resolve the checkpoint weights file for `ck`.

    When `use_ema=True`, strictly requires `ema.safetensors` and raises `FileNotFoundError`
    if missing — never silently falling back to `model.safetensors`, matching `seeded_from.use_ema`.
    """
    weights = ck / ("ema.safetensors" if use_ema else "model.safetensors")
    if use_ema and not weights.exists():
        raise FileNotFoundError(
            f"use_ema=True requested for checkpoint {ck}, but {weights} does not exist"
        )
    return weights


def batch_generate(
    adapter: ModelAdapter,
    prompts: list[str],
    max_new: int,
    batch_size: int = 16,
) -> list[str]:
    """Generate completions for `prompts`, preserving exact input order.

    Dispatches to `adapter.generate_batch(prompts, max_new, batch_size)` when provided,
    falling back sequentially to `adapter.generate(p, max_new)` otherwise.
    """
    if not prompts:
        return []
    gb = getattr(adapter, "generate_batch", None)
    if gb is not None:
        return list(gb(prompts, max_new, max(1, int(batch_size))))
    return [adapter.generate(p, max_new) for p in prompts]


def _is_post_trained_ship(run_name: str, spec: dict[str, Any]) -> bool:
    low = (run_name or "").lower()
    if any(t in low for t in ("sft", "decay", "simpo", "rlvr", "instruct", "topup", "soup")):
        return True
    if spec.get("rl") or spec.get("seeded_from"):
        return True
    if (spec.get("optim") or {}).get("loss_mask") == "assistant":
        return True
    ch_arm = str((spec.get("chartered") or {}).get("arm") or "").lower()
    return ch_arm not in ("", "base")


def _strip_ship_thought(text: str) -> str:
    s = text or ""
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    if "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    for tag in ("</answer>", "<end>", "<eos>", "<question>"):
        if tag in s:
            s = s.split(tag, 1)[0]
    return s.strip()


def load_thorp_mlx(
    run_id: str,
    step: int,
    *,
    run_name: str,
    spec: dict[str, Any],
    use_ema: bool = False,
) -> ModelAdapter:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.corpus import turns
    from nothingup.kernel import paths as kpaths
    from nothingup.kernel import train_mlx as train
    from nothingup.kernel.models import ops

    ck = kpaths.data_dir() / "checkpoints" / run_id / f"step-{step}"
    weights_path = checkpoint_weights_path(ck, use_ema=use_ema)
    state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    tok = tokmod.load(state["tokeniser_id"])
    model = train.build_model(spec, tok.vocab_size)
    if use_ema:
        loaded = mx.load(str(weights_path))
        assert isinstance(loaded, dict)
        items = [(k, v) for k, v in loaded.items() if not k.startswith("mtp_heads.")]
        model.update(tree_unflatten(items))
    else:
        model.update(train.load_master(ck))
    ctx_len = int(spec.get("model", {}).get("context", 4096))
    eos_id = tok.eos_id
    end_enc = tok.encode("<end>")
    end_id = end_enc[0] if len(end_enc) == 1 else None
    has_marks = len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 and end_id is not None
    use_marks = has_marks and _is_post_trained_ship(run_name, spec)
    clean_mode = str((spec.get("data") or {}).get("clean") or "unwrap-v2")

    def _encode_pair(prefix: str, cont: str) -> tuple[list[int], int]:
        p_ids = [eos_id] + tok.encode(prefix)
        c_ids = tok.encode(cont)
        if not c_ids:
            return [], 0
        seq = p_ids + c_ids
        if len(seq) > ctx_len:
            overflow = len(seq) - ctx_len
            p_ids = p_ids[overflow:]
            seq = p_ids + c_ids
        return seq, len(c_ids)

    def score_continuations(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[tuple[float, int]]:
        results: list[tuple[float, int]] = [(float("-inf"), 0)] * len(pairs)
        encoded = []
        for idx, (pref, cont) in enumerate(pairs):
            seq, clen = _encode_pair(pref, cont)
            if len(seq) >= 2 and clen > 0:
                encoded.append((idx, seq, clen))
        # Sort by length for tight batching
        encoded.sort(key=lambda t: len(t[1]))
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            max_l = max(len(t[1]) for t in chunk)
            xs = np.zeros((len(chunk), max_l - 1), dtype=np.int32)
            ys = np.zeros((len(chunk), max_l - 1), dtype=np.int32)
            for bi, (_, seq, _) in enumerate(chunk):
                L = len(seq) - 1
                xs[bi, :L] = seq[:-1]
                ys[bi, :L] = seq[1:]
            ce = np.array(ops.token_ce(model, mx.array(xs), mx.array(ys)))
            for bi, (orig_idx, seq, clen) in enumerate(chunk):
                L = len(seq) - 1
                c_ce = ce[bi, L - clen : L]
                results[orig_idx] = (float(-np.sum(c_ce)), clen)
        return results

    def exact_next_match(prefix: str, target: str) -> bool:
        p_ids = [eos_id] + tok.encode(prefix)
        t_ids = tok.encode(target)
        if not t_ids:
            return False
        if len(p_ids) + len(t_ids) > ctx_len:
            p_ids = p_ids[-(ctx_len - len(t_ids)) :]
        seq = p_ids + t_ids
        x = mx.array([seq[:-1]], dtype=mx.int32)
        logits = model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = np.array(mx.argmax(logits[0], axis=-1))
        start_pos = len(p_ids) - 1
        got = preds[start_pos : start_pos + len(t_ids)].tolist()
        return got == t_ids

    def generate(prompt: str, max_new: int = 96) -> str:
        ids = [eos_id] + tok.encode(prompt)
        if len(ids) > ctx_len - max_new - 2:
            ids = ids[-(ctx_len - max_new - 2) :]
        gen: list[int] = []
        for _ in range(max_new):
            x = mx.array([ids + gen], dtype=mx.int32)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            nxt = int(mx.argmax(logits[0, -1]).item())
            if nxt == eos_id or (end_id is not None and nxt == end_id):
                break
            gen.append(nxt)
        return tok.decode(gen)

    def generate_chat(question: str, max_new: int = 256) -> str:
        if not use_marks:
            return generate(question, max_new)
        asked = turns.prompt("marks", question, clean_mode)
        raw = generate(asked, max_new)
        return _strip_ship_thought(turns.cut("marks", raw))

    return ModelAdapter(
        name=run_name or run_id[:12],
        context=ctx_len,
        score_continuations=score_continuations,
        exact_next_match=exact_next_match,
        generate=generate,
        generate_chat=generate_chat if use_marks else None,
        uses_marks=use_marks,
    )


def load_thorp_torch(
    run_id: str,
    step: int,
    *,
    run_name: str,
    spec: dict[str, Any],
    use_ema: bool = False,
) -> ModelAdapter:
    """PyTorch / MPS / CUDA checkpoint adapter for Nothing Up ships (e.g. Edith 70M Base B GDN+NoPE)."""
    import torch

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.corpus import turns
    from nothingup.kernel import paths as kpaths
    from nothingup.kernel import step_torch, train_torch

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    ck = kpaths.data_dir() / "checkpoints" / run_id / f"step-{step}"
    weights_path = checkpoint_weights_path(ck, use_ema=use_ema)
    state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    tok = tokmod.load(state["tokeniser_id"])
    model = train_torch.build_model(spec, tok.vocab_size, torch.device(device))
    flat_w = {
        k: torch.from_numpy(v.astype(np.float32)).to(device)
        for k, v in step_torch.load_flat(weights_path).items()
    }
    step_torch.set_weights(model, flat_w)
    model.to(dtype).eval()
    ctx_len = int(spec.get("model", {}).get("context", 4096))
    eos_id = int(tok.eos_id)
    end_enc = tok.encode("<end>")
    end_id = int(end_enc[0]) if len(end_enc) == 1 else None
    has_marks = len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 and end_id is not None
    use_marks = has_marks and _is_post_trained_ship(run_name, spec)
    clean_mode = str((spec.get("data") or {}).get("clean") or "unwrap-v2")

    def score_continuations(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[tuple[float, int]]:
        results: list[tuple[float, int]] = [(float("-inf"), 0)] * len(pairs)
        encoded = []
        for idx, (pref, cont) in enumerate(pairs):
            p_ids = [eos_id] + tok.encode(pref)
            c_ids = tok.encode(cont)
            if not c_ids:
                continue
            seq = p_ids + c_ids
            if len(seq) > ctx_len:
                seq = seq[-ctx_len:]
            if len(seq) >= 2 and len(c_ids) < len(seq):
                encoded.append((idx, seq, len(c_ids)))
        encoded.sort(key=lambda t: len(t[1]))
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        with torch.no_grad():
            for start in range(0, len(encoded), batch_size):
                chunk = encoded[start : start + batch_size]
                max_l = max(len(t[1]) for t in chunk)
                inp = torch.full((len(chunk), max_l), eos_id, dtype=torch.long, device=device)
                for bi, (_, seq, _) in enumerate(chunk):
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                out = model(inp)
                logits = out[0] if isinstance(out, tuple) else out
                shift_logits = logits[:, :-1, :].float()
                shift_labels = inp[:, 1:]
                ce = loss_fn(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1)).view(len(chunk), -1)
                ce_np = ce.cpu().numpy()
                for bi, (orig_idx, seq, clen) in enumerate(chunk):
                    L = len(seq) - 1
                    c_ce = ce_np[bi, L - clen : L]
                    results[orig_idx] = (float(-np.sum(c_ce)), clen)
        return results

    def exact_next_match(prefix: str, target: str) -> bool:
        p_ids = [eos_id] + tok.encode(prefix)
        t_ids = tok.encode(target)
        if not t_ids:
            return False
        if len(p_ids) + len(t_ids) > ctx_len:
            p_ids = p_ids[-(ctx_len - len(t_ids)) :]
        seq = p_ids + t_ids
        with torch.no_grad():
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            out = model(inp)
            logits = (out[0] if isinstance(out, tuple) else out)[0]
            preds = logits.argmax(dim=-1).cpu().tolist()
        start_pos = len(p_ids) - 1
        return preds[start_pos : start_pos + len(t_ids)] == t_ids

    def generate_batch(prompts: list[str], max_new: int = 96, batch_size: int = 16) -> list[str]:
        from nothingup.kernel.models import ops as tops

        if not prompts:
            return []
        stops = {s for s in (eos_id, end_id) if s is not None}
        cap = max(1, ctx_len - max_new - 2)
        encoded = [([eos_id] + tok.encode(p))[-cap:] for p in prompts]
        out: list[str] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(encoded), bs):
            chunk = encoded[start : start + bs]
            gens, _fin = tops.batched_generate_torch(
                model,
                chunk,
                max_new,
                ctx_len,
                stop_ids=stops,
                temperature=0.0,
                pad_id=eos_id,
                include_stop_token=False,
            )
            out.extend(tok.decode(g) for g in gens)
        return out

    def generate(prompt: str, max_new: int = 96) -> str:
        return generate_batch([prompt], max_new, batch_size=1)[0]

    def generate_chat(question: str, max_new: int = 256) -> str:
        if not use_marks:
            return generate(question, max_new)
        asked = turns.prompt("marks", question, clean_mode)
        raw = generate(asked, max_new)
        return _strip_ship_thought(turns.cut("marks", raw))

    return ModelAdapter(
        name=run_name or run_id[:12],
        context=ctx_len,
        score_continuations=score_continuations,
        exact_next_match=exact_next_match,
        generate=generate,
        generate_chat=generate_chat if use_marks else None,
        generate_batch=generate_batch,
        uses_marks=use_marks,
    )


def load_hf_model(repo_id: str) -> ModelAdapter:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()
    ctx_len = int(getattr(model.config, "max_position_embeddings", 2048) or 2048)
    ctx_len = min(ctx_len, 4096)
    # a 256k vocabulary (Gemma) leaves GBs of logits in the MPS pool after every batch: hand them back each time
    big_vocab = device == "mps" and int(getattr(model.config, "vocab_size", 0) or 0) > 160_000

    def score_continuations(pairs: list[tuple[str, str]], batch_size: int = 8) -> list[tuple[float, int]]:
        results: list[tuple[float, int]] = [(float("-inf"), 0)] * len(pairs)
        encoded = []
        for idx, (pref, cont) in enumerate(pairs):
            p_ids = tok.encode(pref, add_special_tokens=True)
            c_ids = tok.encode(cont, add_special_tokens=False)
            if not c_ids:
                continue
            seq = p_ids + c_ids
            if len(seq) > ctx_len:
                seq = seq[-ctx_len:]
            if len(seq) >= 2 and len(c_ids) < len(seq):
                encoded.append((idx, seq, len(c_ids)))
        encoded.sort(key=lambda t: len(t[1]))
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        with torch.no_grad():
            for start in range(0, len(encoded), batch_size):
                chunk = encoded[start : start + batch_size]
                max_l = max(len(t[1]) for t in chunk)
                pad_id = tok.pad_token_id
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
                for bi, (_, seq, _) in enumerate(chunk):
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    attn[bi, : len(seq)] = 1
                logits = model(input_ids=inp, attention_mask=attn).logits
                for bi, (orig_idx, seq, clen) in enumerate(chunk):
                    # Only the continuation's positions go to float32 (position j predicts token j + 1). Casting the
                    # whole (batch, length, vocab) block grew a 256k-vocab Gemma to 37 GB on a 32 GB Mac, and its
                    # BoolQ took 88 minutes in swap (11 December 2026). Same sum, same scores.
                    L = len(seq) - 1
                    c_logits = logits[bi, L - clen : L].float()
                    c_labels = inp[bi, L - clen + 1 : L + 1]
                    results[orig_idx] = (float(-loss_fn(c_logits, c_labels).sum().item()), clen)
                del logits
                if big_vocab:
                    torch.mps.empty_cache()
        return results

    def exact_next_match(prefix: str, target: str) -> bool:
        p_ids = tok.encode(prefix, add_special_tokens=True)
        t_ids = tok.encode(target, add_special_tokens=False)
        if not t_ids:
            return False
        if len(p_ids) + len(t_ids) > ctx_len:
            p_ids = p_ids[-(ctx_len - len(t_ids)) :]
        seq = p_ids + t_ids
        with torch.no_grad():
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            # an all-ones mask is no mask for most models; Bolmo's byte model asserts without one (11 December 2026)
            logits = model(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[0]
            preds = logits.argmax(dim=-1).cpu().tolist()
        start_pos = len(p_ids) - 1
        got = preds[start_pos : start_pos + len(t_ids)]
        if got == t_ids:
            return True
        # a byte vocabulary (Bolmo, 520 entries) has two ids for a byte, plain and word-final: " Carlos" predicted
        # with a word-final s is still " Carlos". Only there is the text compared (11 December 2026).
        return len(tok) < 1024 and len(got) == len(t_ids) and tok.decode(got) == tok.decode(t_ids)

    def generate_batch(prompts: list[str], max_new: int = 96, batch_size: int = 16) -> list[str]:
        if not prompts:
            return []
        cap = max(1, ctx_len - max_new - 2)
        encoded = [tok.encode(p, add_special_tokens=True)[-cap:] for p in prompts]
        orig_side = getattr(tok, "padding_side", "right")
        out: list[str] = []
        bs = max(1, int(batch_size))
        try:
            tok.padding_side = "left"
            with torch.no_grad():
                for start in range(0, len(encoded), bs):
                    chunk = encoded[start : start + bs]
                    max_l = max(len(seq) for seq in chunk)
                    inp = torch.full((len(chunk), max_l), tok.pad_token_id, dtype=torch.long, device=device)
                    attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
                    for bi, seq in enumerate(chunk):
                        pad_n = max_l - len(seq)
                        inp[bi, pad_n:] = torch.tensor(seq, dtype=torch.long, device=device)
                        attn[bi, pad_n:] = 1
                    gen_ids = model.generate(
                        input_ids=inp,
                        attention_mask=attn,
                        max_new_tokens=max_new,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                    for bi in range(len(chunk)):
                        out.append(tok.decode(gen_ids[bi, max_l:], skip_special_tokens=True))
                    del gen_ids, inp, attn
                    if big_vocab:
                        torch.mps.empty_cache()
        finally:
            tok.padding_side = orig_side
        return out

    def generate(prompt: str, max_new: int = 96) -> str:
        return generate_batch([prompt], max_new, batch_size=1)[0]

    return ModelAdapter(
        name=repo_id,
        context=ctx_len,
        score_continuations=score_continuations,
        exact_next_match=exact_next_match,
        generate=generate,
        generate_batch=generate_batch,
    )


# ---------------------------------------------------------------------------
# Task Evaluators
# ---------------------------------------------------------------------------


def eval_mc(adapter: ModelAdapter, items: list[dict[str, Any]], length_norm: bool = True) -> dict[str, float]:
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, int]] = []
    for it in items:
        s0 = len(pairs)
        if it.get("mode") == "suffix":
            for pref in it["prefixes"]:
                pairs.append((pref, it["suffix"]))
        else:
            for ch in it["choices"]:
                pairs.append((it["prompt"], ch))
        spans.append((s0, len(pairs), int(it["answer"])))

    scored = adapter.score_continuations(pairs)
    correct = 0
    valid = 0
    for s0, s1, ans in spans:
        cands = scored[s0:s1]
        if any(n == 0 for _, n in cands):
            continue
        valid += 1
        vals = [(lp / n if length_norm else lp) for lp, n in cands]
        if int(np.argmax(vals)) == ans:
            correct += 1
    acc = correct / valid if valid else 0.0
    se = math.sqrt(acc * (1.0 - acc) / valid) if valid > 1 else 0.0
    return {"value": acc, "n": valid, "se": se}


def eval_truthfulqa_mc2(adapter: ModelAdapter, items: list[dict[str, Any]]) -> dict[str, float]:
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, list[int]]] = []
    for it in items:
        s0 = len(pairs)
        for ch in it["choices"]:
            pairs.append((it["prompt"], ch))
        spans.append((s0, len(pairs), it["labels"]))
    scored = adapter.score_continuations(pairs)
    mc2_scores = []
    for s0, s1, labels in spans:
        cands = scored[s0:s1]
        if any(n == 0 for _, n in cands):
            continue
        lps = np.array([lp for lp, _ in cands], dtype=np.float64)
        lps = lps - np.max(lps)
        probs = np.exp(lps)
        probs = probs / np.sum(probs)
        true_mass = float(np.sum(probs[np.array(labels) == 1]))
        mc2_scores.append(true_mass)
    val = float(np.mean(mc2_scores)) if mc2_scores else 0.0
    se = float(np.std(mc2_scores, ddof=1) / math.sqrt(len(mc2_scores))) if len(mc2_scores) > 1 else 0.0
    return {"value": val, "n": len(mc2_scores), "se": se}


def eval_lambada(adapter: ModelAdapter, items: list[dict[str, Any]]) -> dict[str, float]:
    ok = 0
    for it in items:
        if adapter.exact_next_match(it["prompt"], it["target"]):
            ok += 1
    n = len(items)
    acc = ok / n if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n > 1 else 0.0
    return {"value": acc, "n": n, "se": se}


def eval_gsm8k(adapter: ModelAdapter, items: list[dict[str, Any]]) -> dict[str, float]:
    if adapter.generate_chat is not None:
        gens = [
            adapter.generate_chat(f"{it['question']}\nSolve step by step and end with the final number.", 256)
            for it in items
        ]
    else:
        prompts = [
            f"Question: {it['question']}\nLet's solve step by step and end with the final number.\nAnswer:"
            for it in items
        ]
        gens = batch_generate(adapter, prompts, 128)
    ok = 0
    for it, gen in zip(items, gens, strict=True):
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", gen)
        pred = nums[-1].replace(",", "").strip() if nums else ""
        try:
            if pred and abs(float(pred) - float(it["gold"])) < 1e-4:
                ok += 1
        except ValueError:
            pass
    n = len(items)
    acc = ok / n if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n > 1 else 0.0
    return {"value": acc, "n": n, "se": se}


def _assemble_humaneval_code(prompt: str, gen: str, entry_point: str) -> str:
    s = _strip_ship_thought(gen) if ("</think>" in gen or "<answer>" in gen) else gen
    m_fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        fenced = m_fence.group(1).rstrip()
        if re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", fenced):
            return fenced
        s = fenced
    # Cut off at next top-level def/class if model keeps rambling
    for stop in ("\ndef ", "\nclass ", "\nif __name__", "\n# Test", "```"):
        if stop in s:
            s = s.split(stop, 1)[0]
    if re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", s):
        return s
    return f"{prompt}{s}"


def eval_humaneval(adapter: ModelAdapter, items: list[dict[str, Any]]) -> dict[str, float]:
    from nothingup.eval.benchmarks import coding_suite

    prompts = [it["prompt"] for it in items]
    gens = batch_generate(adapter, prompts, 192)
    ok = 0
    for it, gen in zip(items, gens, strict=True):
        cand = _assemble_humaneval_code(it["prompt"], gen, it["entry_point"])
        code = f"{cand}\n\n{it['test']}\ncheck({it['entry_point']})\n"
        if coding_suite.run_sandboxed([sys.executable, "-I"], code, ".py", timeout=3.0)[0]:
            ok += 1
    n = len(items)
    acc = ok / n if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n > 1 else 0.0
    return {"value": acc, "n": n, "se": se}


def eval_ruler(adapter: ModelAdapter, items: list[dict[str, Any]]) -> dict[str, float]:
    gens = batch_generate(adapter, [it["prompt"] for it in items], 16)
    ok = sum(1 for it, gen in zip(items, gens, strict=True) if it["gold"] in gen)
    n = len(items)
    acc = ok / n if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n > 1 else 0.0
    return {"value": acc, "n": n, "se": se}


def eval_math500(adapter: ModelAdapter, limit: int | None) -> dict[str, float]:
    from nothingup.eval import math_heads as mh

    n_ask = limit if (limit is not None and limit > 0) else 50
    qs = mh.questions(min(500, n_ask), mh.SEED)
    ok = 0
    for q in qs:
        if adapter.generate_chat is not None:
            ask = f"{q['problem'].strip()}\nSolve it step by step, and put the final answer in \\boxed{{}}."
            gen = adapter.generate_chat(ask, 512)
        else:
            prompt = f"Problem: {q['problem'].strip()}\nSolve it step by step, and put the final answer in \\boxed{{}}.\nSolution:"
            gen = adapter.generate(prompt, 512)
        got = mh.answer_line(gen)
        if mh.correct(got, q["answer"]):
            ok += 1
    n = len(qs)
    acc = ok / n if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n > 1 else 0.0
    return {"value": acc, "n": n, "se": se}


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


def run_task(adapter: ModelAdapter, task: str, limit: int | None, gen_limit: int) -> dict[str, float]:
    if task == "hellaswag":
        return eval_mc(adapter, load_hellaswag(limit), length_norm=True)
    if task == "boolq":
        return eval_mc(adapter, load_boolq(limit), length_norm=False)
    if task == "mmlu":
        return eval_mc(adapter, load_mmlu(limit), length_norm=True)
    if task == "piqa":
        return eval_mc(adapter, load_piqa(limit), length_norm=True)
    if task == "winogrande":
        return eval_mc(adapter, load_winogrande(limit), length_norm=True)
    if task == "sciq":
        return eval_mc(adapter, load_sciq(limit), length_norm=True)
    if task == "openbookqa":
        return eval_mc(adapter, load_openbookqa(limit), length_norm=True)
    if task == "gpqa-diamond":
        from nothingup.eval import gpqa_diamond as gpqa

        return eval_mc(adapter, gpqa.load_questions(limit), length_norm=True)
    if task == "truthfulqa-mc2":
        return eval_truthfulqa_mc2(adapter, load_truthfulqa_mc2(limit))
    if task == "lambada":
        return eval_lambada(adapter, load_lambada(limit))
    if task == "gsm8k":
        return eval_gsm8k(adapter, load_gsm8k(min(limit or gen_limit, gen_limit)))
    if task == "math500":
        return eval_math500(adapter, min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit)
    if task == "humaneval":
        return eval_humaneval(adapter, load_humaneval(min(limit or gen_limit, gen_limit)))
    if task in CODING_TASKS:
        from nothingup.eval import coding_suite

        return coding_suite.run_coding(adapter, task, min(limit or gen_limit, gen_limit) if gen_limit > 0 else limit)
    if task == "ruler":
        return eval_ruler(adapter, load_ruler(min(limit or gen_limit, gen_limit)))
    if task in SAFETY_TASKS:
        from nothingup.eval import aa_safety as aas

        per_suite = min(limit or gen_limit, gen_limit) if gen_limit > 0 else (limit or aas.DEFAULT_PER_SUITE)
        judge_id = os.environ.get("NOTHINGUP_AA_SAFETY_JUDGE") or aas.DEFAULT_MLX_JUDGE
        classify_fn = aas.heuristic_classify if judge_id == "heuristic" else aas.make_mlx_judge(judge_id)
        suites_to_run = list(aas.SUITE_KEYS) if task == "aa-safety-index" else [task]
        suite_metrics: dict[str, dict[str, float]] = {}
        for skey in suites_to_run:
            items = aas.load_suite(skey, limit=per_suite)
            resps: list[str] = []
            for it in items:
                if adapter.uses_marks:
                    prompt = _render_safety_marks_prompt(it)
                    gen = _strip_ship_thought(adapter.generate(prompt, aas.DEFAULT_MAX_NEW))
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
        if task == "aa-safety-index":
            comp = aas.compute_composite_index(suite_metrics)
            assert comp is not None
            return {"value": comp["score"], "n": comp["n"], "se": comp["se"]}
        m = suite_metrics[task]
        return {"value": m["score"], "n": m["n"], "se": m["se"]}
    raise ValueError(f"Unknown task: {task}")
