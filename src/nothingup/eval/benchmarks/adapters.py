"""Unified model adapters and batched inference helpers for benchmark evaluation.

Extracted from `industry_suite.py` so `coding_suite.py`, `dock.py`, and evaluators share a single
clean interface without circular imports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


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
    generate_chat_batch: Callable[[list[str], int, int], list[str]] | None = None
    exact_next_match_batch: Callable[[list[tuple[str, str]], int], list[bool]] | None = None
    uses_marks: bool = False
    raw_model: Any = None
    raw_tokeniser: Any = None
    run_id: str = ""
    step: int = 0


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


def batch_generate_chat(
    adapter: ModelAdapter,
    questions: list[str],
    max_new: int,
    batch_size: int = 16,
) -> list[str]:
    """Generate chat completions for `questions`, preserving exact input order.

    Dispatches to `adapter.generate_chat_batch`, then sequential `adapter.generate_chat`,
    and finally `batch_generate` when the adapter has no chat dialect.
    """
    if not questions:
        return []
    gcb = getattr(adapter, "generate_chat_batch", None)
    if gcb is not None:
        return list(gcb(questions, max_new, max(1, int(batch_size))))
    gc = getattr(adapter, "generate_chat", None)
    if gc is not None:
        return [gc(q, max_new) for q in questions]
    return batch_generate(adapter, questions, max_new, batch_size)


def batch_exact_next_match(
    adapter: ModelAdapter,
    pairs: list[tuple[str, str]],
    batch_size: int = 16,
) -> list[bool]:
    """Check greedy exact next-token match for each `(prefix, target)` pair, preserving order."""
    if not pairs:
        return []
    emb = getattr(adapter, "exact_next_match_batch", None)
    if emb is not None:
        return [bool(x) for x in emb(pairs, max(1, int(batch_size)))]
    return [bool(adapter.exact_next_match(p, t)) for p, t in pairs]


def group_pairs_by_prefix(pairs: list[tuple[str, str]]) -> list[tuple[str, list[tuple[int, str]]]]:
    """Group `(prefix, continuation)` pairs sharing the exact same prefix while keeping original indices."""
    grouped: dict[str, list[tuple[int, str]]] = {}
    for idx, (pref, cont) in enumerate(pairs):
        grouped.setdefault(pref, []).append((idx, cont))
    return list(grouped.items())


def is_post_trained_ship(run_name: str, spec: dict[str, Any]) -> bool:
    low = (run_name or "").lower()
    if any(t in low for t in ("sft", "decay", "simpo", "rlvr", "instruct", "topup", "soup")):
        return True
    if spec.get("rl") or spec.get("seeded_from"):
        return True
    if (spec.get("optim") or {}).get("loss_mask") == "assistant":
        return True
    ch_arm = str((spec.get("chartered") or {}).get("arm") or "").lower()
    return ch_arm not in ("", "base")


def strip_ship_thought(text: str) -> str:
    s = text or ""
    for close_tag in ("</think>", "</thinking>"):
        if close_tag in s:
            s = s.split(close_tag, 1)[1]
    if "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    for tag in ("</answer>", "<end>", "<eos>", "<question>"):
        if tag in s:
            s = s.split(tag, 1)[0]
    return s.strip()


def assemble_humaneval_code(prompt: str, gen: str, entry_point: str) -> str:
    """Extract and assemble a runnable HumanEval candidate solution from raw generation."""
    s = strip_ship_thought(gen) if ("</think>" in gen or "<answer>" in gen) else gen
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


def load_thorp_mlx(
    run_id: str,
    step: int,
    *,
    run_name: str,
    spec: dict[str, Any],
    use_ema: bool = False,
    ck_dir: Path | str | None = None,
) -> ModelAdapter:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.corpus import turns
    from nothingup.kernel import paths as kpaths
    from nothingup.kernel import train_mlx as train
    from nothingup.kernel.models import ops

    ck = Path(ck_dir) if ck_dir is not None else (kpaths.data_dir() / "checkpoints" / run_id / f"step-{step}")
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
    use_marks = has_marks and is_post_trained_ship(run_name, spec)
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
        encoded: list[tuple[int, list[int], int, int]] = []
        prefix_cache: dict[str, list[int]] = {}
        for idx, (pref, cont) in enumerate(pairs):
            p_ids = prefix_cache.get(pref)
            if p_ids is None:
                p_ids = [eos_id] + tok.encode(pref)
                prefix_cache[pref] = p_ids
            c_ids = tok.encode(cont)
            if not c_ids:
                continue
            seq = p_ids + c_ids
            if len(seq) > ctx_len:
                seq = seq[-ctx_len:]
            if len(seq) >= 2 and len(c_ids) < len(seq):
                encoded.append((idx, seq, len(c_ids), len(p_ids)))
        # Group by shared prefix length and sort by total sequence length to eliminate padding waste
        encoded.sort(key=lambda t: (len(t[1]), t[3]))
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            max_l = max(len(t[1]) for t in chunk)
            xs = np.zeros((len(chunk), max_l - 1), dtype=np.int32)
            ys = np.zeros((len(chunk), max_l - 1), dtype=np.int32)
            for bi, (_, seq, _, _) in enumerate(chunk):
                L = len(seq) - 1
                xs[bi, :L] = seq[:-1]
                ys[bi, :L] = seq[1:]
            ce = np.array(ops.token_ce(model, mx.array(xs), mx.array(ys)))
            for bi, (orig_idx, seq, clen, _) in enumerate(chunk):
                L = len(seq) - 1
                c_ce = ce[bi, L - clen : L]
                results[orig_idx] = (float(-np.sum(c_ce)), clen)
        return results

    def exact_next_match_batch(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[bool]:
        results = [False] * len(pairs)
        encoded: list[tuple[int, list[int], list[int], int]] = []
        for idx, (prefix, target) in enumerate(pairs):
            p_ids = [eos_id] + tok.encode(prefix)
            t_ids = tok.encode(target)
            if not t_ids:
                continue
            if len(p_ids) + len(t_ids) > ctx_len:
                p_ids = p_ids[-(ctx_len - len(t_ids)) :]
            encoded.append((idx, p_ids + t_ids, t_ids, len(p_ids) - 1))
        encoded.sort(key=lambda t: len(t[1]))
        bs = max(1, int(batch_size))
        for start in range(0, len(encoded), bs):
            chunk = encoded[start : start + bs]
            max_in = max(len(t[1]) - 1 for t in chunk)
            xs = np.full((len(chunk), max_in), eos_id, dtype=np.int32)
            for bi, (_, seq, _, _) in enumerate(chunk):
                xs[bi, : len(seq) - 1] = seq[:-1]
            logits = model(mx.array(xs))
            if isinstance(logits, tuple):
                logits = logits[0]
            preds = np.array(mx.argmax(logits, axis=-1))
            for bi, (orig_idx, _, t_ids, start_pos) in enumerate(chunk):
                got = preds[bi, start_pos : start_pos + len(t_ids)].tolist()
                results[orig_idx] = got == t_ids
        return results

    def exact_next_match(prefix: str, target: str) -> bool:
        return exact_next_match_batch([(prefix, target)], batch_size=1)[0]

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
        return strip_ship_thought(turns.cut("marks", raw))

    def generate_chat_batch(questions: list[str], max_new: int = 256, batch_size: int = 16) -> list[str]:
        del batch_size
        return [generate_chat(q, max_new) for q in questions]

    return ModelAdapter(
        name=run_name or run_id[:12],
        context=ctx_len,
        score_continuations=score_continuations,
        exact_next_match=exact_next_match,
        exact_next_match_batch=exact_next_match_batch,
        generate=generate,
        generate_chat=generate_chat if use_marks else None,
        generate_chat_batch=generate_chat_batch if use_marks else None,
        uses_marks=use_marks,
        raw_model=model,
        raw_tokeniser=tok,
        run_id=run_id,
        step=step,
    )


def load_thorp_torch(
    run_id: str,
    step: int,
    *,
    run_name: str,
    spec: dict[str, Any],
    use_ema: bool = False,
    ck_dir: Path | str | None = None,
) -> ModelAdapter:
    """PyTorch / MPS / CUDA checkpoint adapter for Nothing Up ships (e.g. Ned Kelly 100M GDN+NoPE)."""
    import torch

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.corpus import turns
    from nothingup.kernel import paths as kpaths
    from nothingup.kernel import step_torch, train_torch

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    ck = Path(ck_dir) if ck_dir is not None else (kpaths.data_dir() / "checkpoints" / run_id / f"step-{step}")
    weights_path = checkpoint_weights_path(ck, use_ema=use_ema)
    state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    tok = tokmod.load(state["tokeniser_id"])
    model = train_torch.build_model(spec, tok.vocab_size, torch.device(device))
    from safetensors.torch import load_file as st_load_torch

    flat_w = {
        k: v.to(device=device, dtype=torch.float32)
        for k, v in st_load_torch(str(weights_path)).items()
    }
    step_torch.set_weights(model, flat_w)
    model.to(dtype).eval()
    ctx_len = int(spec.get("model", {}).get("context", 4096))
    eos_id = int(tok.eos_id)
    end_enc = tok.encode("<end>")
    end_id = int(end_enc[0]) if len(end_enc) == 1 else None
    has_marks = len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 and end_id is not None
    use_marks = has_marks and is_post_trained_ship(run_name, spec)
    clean_mode = str((spec.get("data") or {}).get("clean") or "unwrap-v2")

    def score_continuations(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[tuple[float, int]]:
        results: list[tuple[float, int]] = [(float("-inf"), 0)] * len(pairs)
        encoded: list[tuple[int, list[int], int, int]] = []
        prefix_cache: dict[str, list[int]] = {}
        for idx, (pref, cont) in enumerate(pairs):
            p_ids = prefix_cache.get(pref)
            if p_ids is None:
                p_ids = [eos_id] + tok.encode(pref)
                prefix_cache[pref] = p_ids
            c_ids = tok.encode(cont)
            if not c_ids:
                continue
            seq = p_ids + c_ids
            if len(seq) > ctx_len:
                seq = seq[-ctx_len:]
            if len(seq) >= 2 and len(c_ids) < len(seq):
                encoded.append((idx, seq, len(c_ids), len(p_ids)))
        # Group identical prefixes together and sort by sequence length to minimize padding waste
        encoded.sort(key=lambda t: (len(t[1]), t[3]))
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        with torch.no_grad():
            pos = 0
            while pos < len(encoded):
                next_l = len(encoded[pos][1])
                if device == "mps":
                    # KDA / GDN pure-PyTorch chunked recurrence on MPS allocates O(B * L * D^2);
                    # keep MPS batch size tight so unified memory stays < 4 GB instead of swapping.
                    step_bs = 1 if next_l > 768 else (2 if next_l > 256 else min(4, batch_size))
                else:
                    step_bs = 1 if next_l > 4096 else (2 if next_l > 2048 else batch_size)
                chunk = encoded[pos : pos + step_bs]
                pos += len(chunk)
                max_l = max(len(t[1]) for t in chunk)
                inp = torch.full((len(chunk), max_l), eos_id, dtype=torch.long, device=device)
                for bi, (_, seq, _, _) in enumerate(chunk):
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                out = model(inp)
                logits = out[0] if isinstance(out, tuple) else out
                shift_logits = logits[:, :-1, :].float()
                shift_labels = inp[:, 1:]
                ce = loss_fn(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                ).view(len(chunk), -1)
                ce_np = ce.cpu().numpy()
                for bi, (orig_idx, seq, clen, _) in enumerate(chunk):
                    L = len(seq) - 1
                    c_ce = ce_np[bi, L - clen : L]
                    results[orig_idx] = (float(-np.sum(c_ce)), clen)
                del out, logits, shift_logits, ce, inp
                if device == "mps":
                    torch.mps.empty_cache()
        return results

    def exact_next_match_batch(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[bool]:
        results = [False] * len(pairs)
        encoded: list[tuple[int, list[int], list[int], int]] = []
        for idx, (prefix, target) in enumerate(pairs):
            p_ids = [eos_id] + tok.encode(prefix)
            t_ids = tok.encode(target)
            if not t_ids:
                continue
            if len(p_ids) + len(t_ids) > ctx_len:
                p_ids = p_ids[-(ctx_len - len(t_ids)) :]
            encoded.append((idx, p_ids + t_ids, t_ids, len(p_ids) - 1))
        encoded.sort(key=lambda t: len(t[1]))
        bs = min(2, max(1, int(batch_size))) if device == "mps" else max(1, int(batch_size))
        with torch.no_grad():
            for start in range(0, len(encoded), bs):
                chunk = encoded[start : start + bs]
                max_in = max(len(t[1]) - 1 for t in chunk)
                inp = torch.full((len(chunk), max_in), eos_id, dtype=torch.long, device=device)
                for bi, (_, seq, _, _) in enumerate(chunk):
                    inp[bi, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                out = model(inp)
                logits = out[0] if isinstance(out, tuple) else out
                preds = logits.argmax(dim=-1).cpu().tolist()
                for bi, (orig_idx, _, t_ids, start_pos) in enumerate(chunk):
                    results[orig_idx] = preds[bi][start_pos : start_pos + len(t_ids)] == t_ids
                del out, logits, inp
                if device == "mps":
                    torch.mps.empty_cache()
        return results

    def exact_next_match(prefix: str, target: str) -> bool:
        return exact_next_match_batch([(prefix, target)], batch_size=1)[0]

    def generate_batch(prompts: list[str], max_new: int = 96, batch_size: int = 16) -> list[str]:
        from nothingup.kernel.models import ops as tops

        if not prompts:
            return []
        stops = {s for s in (eos_id, end_id) if s is not None}
        cap = max(1, ctx_len - max_new - 2)
        encoded = [([eos_id] + tok.encode(p))[-cap:] for p in prompts]
        out: list[str] = []
        bs = min(2, max(1, int(batch_size))) if device == "mps" else max(1, int(batch_size))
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
            if device == "mps":
                torch.mps.empty_cache()
        return out

    def generate(prompt: str, max_new: int = 96) -> str:
        return generate_batch([prompt], max_new, batch_size=1)[0]

    def generate_chat_batch(questions: list[str], max_new: int = 256, batch_size: int = 16) -> list[str]:
        if not questions:
            return []
        if not use_marks:
            return generate_batch(questions, max_new, batch_size=batch_size)
        asked = [turns.prompt("marks", q, clean_mode) for q in questions]
        raws = generate_batch(asked, max_new, batch_size=batch_size)
        return [strip_ship_thought(turns.cut("marks", raw)) for raw in raws]

    def generate_chat(question: str, max_new: int = 256) -> str:
        return generate_chat_batch([question], max_new, batch_size=1)[0]

    return ModelAdapter(
        name=run_name or run_id[:12],
        context=ctx_len,
        score_continuations=score_continuations,
        exact_next_match=exact_next_match,
        exact_next_match_batch=exact_next_match_batch,
        generate=generate,
        generate_chat=generate_chat if use_marks else None,
        generate_batch=generate_batch,
        generate_chat_batch=generate_chat_batch if use_marks else None,
        uses_marks=use_marks,
        raw_model=model,
        raw_tokeniser=tok,
        run_id=run_id,
        step=step,
    )


def has_chat_template(tokenizer: Any) -> bool:
    """True when an outside HuggingFace tokenizer defines a non-empty `chat_template`."""
    return bool(tokenizer is not None and getattr(tokenizer, "chat_template", None))


def _fold_system_into_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sys_parts: list[str] = []
    merged: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            txt = str(m.get("content") or "").strip()
            if txt:
                sys_parts.append(txt)
        else:
            if sys_parts and m.get("role") == "user":
                prefix = "\n\n".join(sys_parts)
                merged.append({**m, "content": f"{prefix}\n\n{str(m.get('content') or '')}".strip()})
                sys_parts = []
            else:
                merged.append(dict(m))
    if sys_parts:
        merged.insert(0, {"role": "user", "content": "\n\n".join(sys_parts)})
    return merged


def _fold_tool_into_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "tool":
            out.append({"role": "user", "content": f"Tool response: {str(m.get('content') or '').strip()}"})
        else:
            out.append(dict(m))
    return out


def _normalize_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap bare BFCL/JSON function definitions into OpenAI `{"type": "function", "function": ...}` format."""
    out: list[dict[str, Any]] = []
    for t in tools:
        if isinstance(t, dict) and "function" not in t and "name" in t:
            out.append({"type": "function", "function": t})
        else:
            out.append(t)
    return out


def _template_shows_tools(tokenizer: Any, messages: list[dict[str, Any]], rendered: str, names: list[str], add_generation_prompt: bool) -> bool:
    """Whether `rendered` really carries the tools. Some templates (SmolLM2, Gemma 3) silently ignore `tools=`. A tool's
    name in the prompt does not settle it, because the user or an earlier call may have named the tool; so the names must
    appear more often than they do in the same conversation rendered without tools."""
    if not names:
        return True
    try:
        without = str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt))
    except Exception:  # noqa: BLE001 - the template takes this conversation only with tools
        without = ""
    return any(rendered.count(name) > without.count(name) for name in names)


def format_chat_messages(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
) -> str | None:
    """Render messages via `tokenizer.apply_chat_template` when the tokenizer defines a `chat_template`.

    Tries OpenAI-wrapped `tools` first (required by FunctionGemma, Qwen, Llama, Granite templates),
    then bare `tools`, falling back gracefully when a template rejects `tools=` or separate
    `system`/`tool` roles, and returns `None` for base models without a `chat_template`.
    """
    if not has_chat_template(tokenizer):
        return None
    norm_msgs = [dict(m) for m in messages]
    ct_str = str(getattr(tokenizer, "chat_template", "") or "")
    extra_kw: dict[str, Any] = {"enable_thinking": False} if "enable_thinking" in ct_str else {}
    if tools:
        tool_names = [
            str(t.get("name") or (t.get("function") or {}).get("name") or "").strip()
            for t in tools
            if isinstance(t, dict)
        ]
        tool_names = [n for n in tool_names if n]
        tool_variants = [_normalize_openai_tools(tools)]
        if tool_variants[0] != tools:
            tool_variants.append(tools)
        msg_variants = [norm_msgs]
        if any(m.get("role") == "system" for m in norm_msgs):
            msg_variants.append(_fold_system_into_user(norm_msgs))
        for t_cand in tool_variants:
            for m_cand in msg_variants:
                try:
                    rendered = str(
                        tokenizer.apply_chat_template(
                            m_cand,
                            tools=t_cand,
                            tokenize=False,
                            add_generation_prompt=add_generation_prompt,
                            **extra_kw,
                        )
                    )
                    if _template_shows_tools(tokenizer, m_cand, rendered, tool_names, add_generation_prompt):
                        return rendered
                except Exception:  # noqa: BLE001
                    continue
        tools_json = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
        sys_note = f"List of tools: {tools_json}"
        if norm_msgs and norm_msgs[0].get("role") == "system":
            norm_msgs[0]["content"] = f"{str(norm_msgs[0].get('content') or '')}\n\n{sys_note}".strip()
        else:
            norm_msgs.insert(0, {"role": "system", "content": sys_note})

    candidates = [norm_msgs]
    has_sys = any(m.get("role") == "system" for m in norm_msgs)
    has_tool = any(m.get("role") == "tool" for m in norm_msgs)
    if has_sys:
        candidates.append(_fold_system_into_user(norm_msgs))
    if has_tool:
        candidates.append(_fold_tool_into_user(norm_msgs))
    if has_sys and has_tool:
        candidates.append(_fold_system_into_user(_fold_tool_into_user(norm_msgs)))

    for cand in candidates:
        try:
            return str(
                tokenizer.apply_chat_template(
                    cand,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    **extra_kw,
                )
            )
        except Exception:  # noqa: BLE001
            continue
    return None


def _encode_respecting_bos(tok: Any, text: str) -> list[int]:
    """Encode `text` without duplicating a leading BOS token already emitted by `apply_chat_template`."""
    bos = getattr(tok, "bos_token", None)
    add_special = not (isinstance(bos, str) and bos and text.startswith(bos))
    return tok.encode(text, add_special_tokens=add_special)


def load_hf_model(
    repo_id: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
    device: str | None = None,
) -> ModelAdapter:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nothingup.eval.universal_adapter import (
        install_transformers5_remote_code_shims,
        patch_legacy_remote_model,
    )

    if trust_remote_code and not revision:
        import warnings

        warnings.warn(
            f"Loading {repo_id!r} with trust_remote_code=True and no pinned revision SHA.",
            RuntimeWarning,
            stacklevel=2,
        )
    if trust_remote_code:
        install_transformers5_remote_code_shims()

    resolved_device = (
        device
        if device and device != "auto"
        else ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    )
    if "bolmo" in repo_id.lower() and resolved_device == "mps":
        resolved_device = "cpu"
    device = resolved_device
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    hf_kw: dict[str, Any] = {"trust_remote_code": bool(trust_remote_code)}
    if "bolmo" in repo_id.lower():
        hf_kw["attn_implementation"] = "eager"
    if revision:
        hf_kw["revision"] = str(revision)
    tok = AutoTokenizer.from_pretrained(repo_id, **hf_kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, torch_dtype=dtype, **hf_kw
    ).to(device)
    if trust_remote_code:
        patch_legacy_remote_model(model, device=device, dtype=torch.float32)
    model.eval()
    text_cfg = getattr(model.config, "text_config", None) or model.config
    ctx_len = int(getattr(text_cfg, "max_position_embeddings", 2048) or 2048)
    ctx_len = min(ctx_len, 8192)
    # Large vocabularies (Gemma 256k, Qwen3.5 248k, Llama-3/MobileLLM 128k) leave GBs of logits in the MPS pool after every batch
    big_vocab = device == "mps" and int(getattr(text_cfg, "vocab_size", 0) or 0) > 100_000

    def score_continuations(pairs: list[tuple[str, str]], batch_size: int = 8) -> list[tuple[float, int]]:
        results: list[tuple[float, int]] = [(float("-inf"), 0)] * len(pairs)
        encoded: list[tuple[int, list[int], int, int]] = []
        prefix_cache: dict[str, list[int]] = {}
        for idx, (pref, cont) in enumerate(pairs):
            p_ids = prefix_cache.get(pref)
            if p_ids is None:
                p_ids = _encode_respecting_bos(tok, pref)
                if not p_ids and pref == "":
                    start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
                    if start_id is not None:
                        p_ids = [int(start_id)]
                prefix_cache[pref] = p_ids
            c_ids = tok.encode(cont, add_special_tokens=False)
            if not c_ids:
                continue
            seq = p_ids + c_ids
            if len(seq) > ctx_len:
                seq = seq[-ctx_len:]
            if len(seq) >= 2 and len(c_ids) < len(seq):
                encoded.append((idx, seq, len(c_ids), len(p_ids)))
        # Group identical prefixes together and sort by sequence length to minimize padding waste
        encoded.sort(key=lambda t: (len(t[1]), t[3]))
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        with torch.no_grad():
            pos = 0
            batches_done = 0
            while pos < len(encoded):
                next_l = len(encoded[pos][1])
                if big_vocab and next_l > 1024:
                    step_bs = 1
                elif next_l > 1536:
                    step_bs = 1
                elif next_l > 1024:
                    step_bs = min(batch_size, 2)
                elif next_l > 512:
                    step_bs = min(batch_size, 4)
                else:
                    step_bs = batch_size
                chunk = encoded[pos : pos + step_bs]
                pos += len(chunk)
                batches_done += 1
                max_l = max(len(t[1]) for t in chunk)
                pad_id = tok.pad_token_id
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
                for bi, (_, seq, _, _) in enumerate(chunk):
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    attn[bi, : len(seq)] = 1
                logits = model(input_ids=inp, attention_mask=attn).logits
                for bi, (orig_idx, seq, clen, _) in enumerate(chunk):
                    # Only the continuation's positions go to float32 (position j predicts token j + 1). Casting the
                    # whole (batch, length, vocab) block grew a 256k-vocab Gemma to 37 GB on a 32 GB Mac, and its
                    # BoolQ took 88 minutes in swap (11 December 2026). Same sum, same scores.
                    L = len(seq) - 1
                    c_logits = logits[bi, L - clen : L].float()
                    c_labels = inp[bi, L - clen + 1 : L + 1]
                    results[orig_idx] = (float(-loss_fn(c_logits, c_labels).sum().item()), clen)
                del logits, inp, attn
                if device == "mps" and (big_vocab or next_l > 512 or batches_done % 8 == 0):
                    torch.mps.empty_cache()
        return results

    def exact_next_match_batch(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[bool]:
        results = [False] * len(pairs)
        encoded: list[tuple[int, list[int], list[int], int]] = []
        for idx, (prefix, target) in enumerate(pairs):
            p_ids = _encode_respecting_bos(tok, prefix)
            t_ids = tok.encode(target, add_special_tokens=False)
            if not t_ids:
                continue
            if len(p_ids) + len(t_ids) > ctx_len:
                p_ids = p_ids[-(ctx_len - len(t_ids)) :]
            encoded.append((idx, p_ids + t_ids, t_ids, len(p_ids) - 1))
        encoded.sort(key=lambda t: len(t[1]))
        bs = max(1, int(batch_size))
        byte_vocab = len(tok) < 1024
        with torch.no_grad():
            for start in range(0, len(encoded), bs):
                chunk = encoded[start : start + bs]
                max_in = max(len(t[1]) - 1 for t in chunk)
                inp = torch.full((len(chunk), max_in), tok.pad_token_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_in), dtype=torch.long, device=device)
                for bi, (_, seq, _, _) in enumerate(chunk):
                    L = len(seq) - 1
                    inp[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                    attn[bi, :L] = 1
                # an all-ones mask is no mask for most models; Bolmo's byte model asserts without one (11 December 2026)
                logits = model(input_ids=inp, attention_mask=attn).logits
                preds = logits.argmax(dim=-1).cpu().tolist()
                for bi, (orig_idx, _, t_ids, start_pos) in enumerate(chunk):
                    got = preds[bi][start_pos : start_pos + len(t_ids)]
                    if got == t_ids:
                        results[orig_idx] = True
                    elif byte_vocab and len(got) == len(t_ids) and tok.decode(got) == tok.decode(t_ids):
                        # a byte vocabulary (Bolmo, 520 entries) has two ids for a byte, plain and word-final
                        results[orig_idx] = True
                del logits, inp, attn
                if big_vocab:
                    torch.mps.empty_cache()
        return results

    def exact_next_match(prefix: str, target: str) -> bool:
        return exact_next_match_batch([(prefix, target)], batch_size=1)[0]

    # Preserve all stop tokens from model.generation_config (e.g. Gemma's [<eos>, <start_function_response>, <end_of_turn>])
    eos_ids: list[int] = []
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in gc_eos if x is not None)
    elif isinstance(gc_eos, int):
        eos_ids.append(gc_eos)
    if tok.eos_token_id is not None and int(tok.eos_token_id) not in eos_ids:
        eos_ids.append(int(tok.eos_token_id))
    gen_eos_arg: int | list[int] | None = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tok.eos_token_id)

    # Preserve structural tags (`<tool_call>`, `</tool_call>`, `<think>`, `</think>`, `<thinking>`,
    # `</thinking>`, `<|tool_call_start|>`, `<start_function_call>`, `<escape>`) that some models
    # (e.g. Falcon-H1-Tiny) register as special tokens, while still trimming trailing EOS/PAD/turn tokens.
    _KEEP_TAGS = frozenset(
        {
            "<tool_call>",
            "</tool_call>",
            "<|tool_call_start|>",
            "<|tool_call_end|>",
            "<start_function_call>",
            "<end_function_call>",
            "<escape>",
            "<think>",
            "</think>",
            "<thinking>",
            "</thinking>",
        }
    )
    _tok_specials = set(getattr(tok, "all_special_tokens", None) or ())
    _strip_specials = sorted((_tok_specials - _KEEP_TAGS), key=len, reverse=True)
    _needs_preserve_decode = bool(_tok_specials & _KEEP_TAGS)

    def _decode_generated(token_ids: Any) -> str:
        if not _needs_preserve_decode:
            return str(tok.decode(token_ids, skip_special_tokens=True))
        raw = str(tok.decode(token_ids, skip_special_tokens=False))
        for sp in _strip_specials:
            if sp and sp in raw:
                raw = raw.replace(sp, "")
        return raw

    def generate_batch(prompts: list[str], max_new: int = 96, batch_size: int = 16) -> list[str]:
        if not prompts:
            return []
        cap = max(1, ctx_len - max_new - 2)
        encoded = [_encode_respecting_bos(tok, p)[-cap:] for p in prompts]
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
                    gen_kw: dict[str, Any] = {
                        "attention_mask": attn,
                        "max_new_tokens": max_new,
                        "do_sample": False,
                        "use_cache": "Bolmo" not in type(model).__name__,
                        "pad_token_id": tok.pad_token_id,
                        "eos_token_id": gen_eos_arg,
                    }
                    if "Bolmo" in type(model).__name__:
                        gen_ids = model.generate(inp, **gen_kw)
                    else:
                        gen_ids = model.generate(input_ids=inp, **gen_kw)
                    for bi in range(len(chunk)):
                        out.append(_decode_generated(gen_ids[bi, max_l:]))
                    del gen_ids, inp, attn
                    if big_vocab:
                        torch.mps.empty_cache()
        finally:
            tok.padding_side = orig_side
        return out

    def generate(prompt: str, max_new: int = 96) -> str:
        return generate_batch([prompt], max_new, batch_size=1)[0]

    use_chat = has_chat_template(tok)

    def generate_chat_batch(questions: list[str], max_new: int = 256, batch_size: int = 16) -> list[str]:
        if not questions:
            return []
        rendered = [
            format_chat_messages(tok, [{"role": "user", "content": q}], add_generation_prompt=True) or q
            for q in questions
        ]
        return generate_batch(rendered, max_new, batch_size=batch_size)

    def generate_chat(question: str, max_new: int = 256) -> str:
        return generate_chat_batch([question], max_new, batch_size=1)[0]

    return ModelAdapter(
        name=repo_id,
        context=ctx_len,
        score_continuations=score_continuations,
        exact_next_match=exact_next_match,
        exact_next_match_batch=exact_next_match_batch,
        generate=generate,
        generate_chat=generate_chat if use_chat else None,
        generate_batch=generate_batch,
        generate_chat_batch=generate_chat_batch if use_chat else None,
        raw_model=model,
        raw_tokeniser=tok,
    )
