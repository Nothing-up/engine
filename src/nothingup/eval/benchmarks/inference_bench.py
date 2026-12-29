"""Device inference speed & memory benchmark (`inference_bench`).

Reproduces Liquid AI's headline 2K-context 4-bit inference chart:
  - Prefill throughput (`prefill_tok_s`, higher is better)
  - Autoregressive decode throughput (`decode_tok_s`, higher is better)
  - Time to first token (`ttft_ms`, lower is better)
  - Peak memory footprint (`memory_mb`, lower is better)

Supports three apples-to-apples runners on the same host machine:
  1. PyTorch (`device=mps|cuda|cpu`, `quant=bf16|fp16|fp32|4bit`):
     - Uses native stateful caching (`model.new_cache()` + `model.forward_step()` for Thorp
       Gated-DeltaNet / Mamba-2 / Attention models; `use_cache=True` + `past_key_values`
       for HuggingFace causal LMs). Records `cache_active=True/False` explicitly.
     - Optional `4bit` groupwise weight quantization (uses `torchao` when installed, otherwise
       a pure-PyTorch packed uint8 4-bit linear wrapper so memory and dequant-on-fly overhead
       are actually measured — clearly tagged with `quant_impl`).
  2. MLX (`device=mlx`, `quant=bf16|fp16|4bit`):
     - Uses `mlx.nn.quantize(..., bits=4, group_size=64)` for 4-bit on Apple Silicon and
       reports `mx.get_peak_memory()` in MB.
  3. `llama.cpp` (`--gguf <path>`):
     - Runs `/opt/homebrew/bin/llama-bench -m <gguf> -p 2048 -n 128 -o json` (wrapped with
       `/usr/bin/time -l` on macOS for exact peak RSS in MB).

Also includes optional query/document embedding latency (`32`-token query, `256`-token doc,
p50/p95 ms) matching `LFM2.5-Embedding-350M`'s published latency table.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # Windows lacks the POSIX resource module
    resource = None  # type: ignore[assignment]

import numpy as np

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
DEFAULT_PROMPT_TOKENS = 2048
DEFAULT_DECODE_TOKENS = 128
DEFAULT_RUNS = 5
DEFAULT_WARMUP = 2
DEFAULT_QUERY_TOKENS = 32
DEFAULT_DOC_TOKENS = 256


# ---------------------------------------------------------------------------
# Pure stats & memory helpers
# ---------------------------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _stdev(values: list[float]) -> float:
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _process_rss_mb() -> float:
    if resource is None:
        return 0.0
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _torch_sync(torch_mod: Any, device: str) -> None:
    if device == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
    elif device == "mps" and torch_mod.backends.mps.is_available():
        torch_mod.mps.synchronize()


def _torch_reset_peak(torch_mod: Any, device: str) -> None:
    if device == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()
    elif device == "mps" and torch_mod.backends.mps.is_available():
        if hasattr(torch_mod.mps, "empty_cache"):
            torch_mod.mps.empty_cache()


def _torch_memory_mb(torch_mod: Any, device: str, baseline_rss_mb: float = 0.0) -> tuple[float, str]:
    if device == "cuda" and torch_mod.cuda.is_available():
        return float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), "cuda_max_allocated"
    if device == "mps" and torch_mod.backends.mps.is_available():
        cur = float(torch_mod.mps.current_allocated_memory()) / (1024.0 * 1024.0)
        drv = float(torch_mod.mps.driver_allocated_memory()) / (1024.0 * 1024.0) if hasattr(torch_mod.mps, "driver_allocated_memory") else cur
        return max(cur, drv), "mps_driver_allocated"
    rss_now = _process_rss_mb()
    return max(0.0, rss_now - baseline_rss_mb) if baseline_rss_mb > 0 else rss_now, "process_rss_mb"


def _torch_weight_footprint_mb(model: Any) -> float:
    total_bytes = 0
    seen: set[int] = set()
    for t in (*model.parameters(), *model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total_bytes += int(t.numel()) * int(t.element_size())
    return float(total_bytes) / (1024.0 * 1024.0)


def _param_count(model: Any) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += int(p.numel())
    return total


def _build_result(
    *,
    model_name: str,
    runner: str,
    device: str,
    dtype: str,
    quant: str,
    quant_impl: str,
    prompt_tokens: int,
    decode_tokens: int,
    prefill_samples_tok_s: list[float],
    decode_samples_tok_s: list[float],
    ttft_samples_ms: list[float],
    memory_mb: float,
    memory_source: str,
    weight_mb: float = 0.0,
    params: int = 0,
    cache_active: bool = True,
    runs: int = 0,
    warmup_runs: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prefill_med = _median(prefill_samples_tok_s)
    decode_med = _median(decode_samples_tok_s)
    ttft_med = _median(ttft_samples_ms)
    out: dict[str, Any] = {
        "model": model_name,
        "runner": runner,
        "device": device,
        "dtype": dtype,
        "quant": quant,
        "quant_impl": quant_impl,
        "prompt_tokens": int(prompt_tokens),
        "decode_tokens": int(decode_tokens),
        "runs": int(runs or len(prefill_samples_tok_s)),
        "warmup_runs": int(warmup_runs),
        "cache_active": bool(cache_active),
        "params": int(params),
        "weight_mb": round(float(weight_mb), 3),
        "prefill_tok_s": round(prefill_med, 3),
        "prefill_std": round(_stdev(prefill_samples_tok_s), 3),
        "decode_tok_s": round(decode_med, 3),
        "decode_std": round(_stdev(decode_samples_tok_s), 3),
        "ttft_ms": round(ttft_med, 3),
        "ttft_p95_ms": round(_percentile(ttft_samples_ms, 95.0), 3),
        "memory_mb": round(float(memory_mb), 3),
        "memory_source": memory_source,
        "metrics": {
            "inference/prefill_tok_s": round(prefill_med, 3),
            "inference/decode_tok_s": round(decode_med, 3),
            "inference/ttft_ms": round(ttft_med, 3),
            "inference/memory_mb": round(float(memory_mb), 3),
            "inference/weight_mb": round(float(weight_mb), 3),
        },
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Pure-PyTorch 4-bit groupwise quantized Linear fallback (when torchao absent)
# ---------------------------------------------------------------------------


def _quantize_linear_modules_int4(model: Any, *, group_size: int = 64) -> tuple[Any, str]:
    """Quantize `nn.Linear` weights to packed 4-bit (uses `torchao` when available, else pure-PyTorch)."""
    try:
        from torchao.quantization import Int4WeightOnlyConfig, quantize_  # type: ignore[import-not-found]

        quantize_(model, Int4WeightOnlyConfig(group_size=group_size))
        return model, f"torchao_int4_g{group_size}"
    except Exception:  # noqa: BLE001
        pass

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GroupInt4Linear(nn.Module):
        """Packed uint8 symmetric groupwise 4-bit Linear (2 signed nibbles per byte, dequantized on forward)."""

        def __init__(self, orig: nn.Linear, gsize: int = 64) -> None:
            super().__init__()
            self.in_features = int(orig.in_features)
            self.out_features = int(orig.out_features)
            self.group_size = int(gsize)
            self.compute_dtype = orig.weight.dtype if orig.weight.dtype in (torch.float16, torch.bfloat16) else torch.float32

            w = orig.weight.detach().float()
            pad = (self.group_size - (self.in_features % self.group_size)) % self.group_size
            if pad:
                w = F.pad(w, (0, pad))
            padded_in = w.shape[1]
            self.padded_in = int(padded_in)
            groups = w.view(self.out_features, padded_in // self.group_size, self.group_size)
            scales = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            q = torch.clamp(torch.round(groups / scales), -8, 7).to(torch.int8)
            q_flat = (q.view(self.out_features, padded_in) + 8).to(torch.uint8)
            packed = (q_flat[:, 0::2] << 4) | (q_flat[:, 1::2] & 0x0F)

            self.register_buffer("qweight", packed.contiguous())
            self.register_buffer("scales", scales.squeeze(-1).to(self.compute_dtype).contiguous())
            if orig.bias is not None:
                self.register_buffer("bias", orig.bias.detach().to(self.compute_dtype).contiguous())
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            hi = (self.qweight >> 4).to(torch.int8) - 8
            lo = (self.qweight & 0x0F).to(torch.int8) - 8
            unpacked = torch.stack((hi, lo), dim=-1).view(
                self.out_features, self.padded_in // self.group_size, self.group_size
            )
            w = (unpacked.to(self.scales.dtype) * self.scales.unsqueeze(-1)).view(self.out_features, self.padded_in)
            if self.padded_in != self.in_features:
                w = w[:, : self.in_features]
            if w.dtype != x.dtype:
                w = w.to(x.dtype)
            b = self.bias.to(x.dtype) if self.bias is not None and self.bias.dtype != x.dtype else self.bias
            return F.linear(x, w, b)

    def _replace(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child.in_features >= 16 and child.out_features >= 16:
                setattr(module, name, GroupInt4Linear(child, gsize=group_size))
            else:
                _replace(child)

    _replace(model)
    return model, f"torch_packed_int4_g{group_size}"


# ---------------------------------------------------------------------------
# PyTorch runner (Thorp GDN/Attention + HuggingFace AutoModelForCausalLM)
# ---------------------------------------------------------------------------


def _resolve_torch_device_dtype(device: str, quant: str) -> tuple[str, Any, str]:
    import torch

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    q = (quant or "bf16").lower()
    if q == "fp16":
        dt = torch.float16
        dt_name = "fp16"
    elif q == "fp32":
        dt = torch.float32
        dt_name = "fp32"
    elif q == "4bit":
        dt = torch.bfloat16 if dev != "cpu" else torch.float32
        dt_name = "bf16" if dev != "cpu" else "fp32"
    else:
        dt = torch.bfloat16 if dev != "cpu" else torch.float32
        dt_name = "bf16" if dev != "cpu" else "fp32"
    return dev, dt, dt_name


def _is_thorp_torch_model(model: Any) -> bool:
    return getattr(model, "backend", "mlx") == "torch" and hasattr(model, "new_cache") and hasattr(model, "forward_step")


def benchmark_torch_model(
    model: Any,
    *,
    model_name: str,
    device: str = "auto",
    dtype_name: str = "bf16",
    quant: str = "bf16",
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
    runs: int = DEFAULT_RUNS,
    warmup_runs: int = DEFAULT_WARMUP,
    vocab_size: int = 32000,
    context_limit: int | None = None,
    group_size: int = 64,
    baseline_rss_mb: float = 0.0,
) -> dict[str, Any]:
    """Measure prefill tok/s, cached decode tok/s, TTFT ms, and peak memory MB on a loaded PyTorch model."""
    import torch

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    eff_prompt = int(prompt_tokens)
    eff_decode = int(decode_tokens)
    if context_limit is not None and context_limit > 0:
        if eff_prompt + eff_decode > context_limit:
            eff_prompt = max(16, context_limit - eff_decode)

    quant_impl = "none"
    params = _param_count(model)
    if quant.lower() in ("4bit", "int4", "q4"):
        model, quant_impl = _quantize_linear_modules_int4(model, group_size=group_size)
        model.to(dev)
    model.eval()
    weight_mb = _torch_weight_footprint_mb(model)

    is_thorp = _is_thorp_torch_model(model)
    safe_vocab = max(16, min(int(vocab_size), 32000))
    inp = torch.randint(1, safe_vocab, (1, eff_prompt), dtype=torch.long, device=dev)

    def _run_once() -> tuple[float, float, float, bool]:
        cache_active = True
        with torch.no_grad():
            _torch_sync(torch, dev)
            t0 = time.perf_counter()
            if is_thorp:
                cache = model.new_cache()
                logits = model.forward_step(inp, cache)
                nxt = torch.argmax(logits[:, -1:], dim=-1)
            elif hasattr(model, "config") and hasattr(model, "forward"):
                out = model(input_ids=inp, use_cache=True)
                logits = out.logits if hasattr(out, "logits") else out[0]
                past = getattr(out, "past_key_values", None)
                cache_active = past is not None
                nxt = torch.argmax(logits[:, -1:], dim=-1)
            else:
                cache_active = False
                out = model(inp)
                logits = out[0] if isinstance(out, tuple) else out
                nxt = torch.argmax(logits[:, -1:], dim=-1)
            _torch_sync(torch, dev)
            t_prefill = time.perf_counter() - t0

            if eff_decode <= 0:
                return (eff_prompt / max(1e-9, t_prefill)), 0.0, t_prefill * 1000.0, cache_active

            t1 = time.perf_counter()
            seq_buf = inp
            for _ in range(eff_decode):
                if is_thorp:
                    logits = model.forward_step(nxt, cache)
                    nxt = torch.argmax(logits[:, -1:], dim=-1)
                elif cache_active:
                    out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                    past = getattr(out, "past_key_values", None)
                    nxt = torch.argmax(logits[:, -1:], dim=-1)
                else:
                    seq_buf = torch.cat([seq_buf, nxt], dim=1)
                    out = model(seq_buf)
                    logits = out[0] if isinstance(out, tuple) else out
                    nxt = torch.argmax(logits[:, -1:], dim=-1)
            _torch_sync(torch, dev)
            t_decode = time.perf_counter() - t1

        prefill_tps = eff_prompt / max(1e-9, t_prefill)
        decode_tps = eff_decode / max(1e-9, t_decode)
        ttft_ms = t_prefill * 1000.0
        return prefill_tps, decode_tps, ttft_ms, cache_active

    for _ in range(max(0, warmup_runs)):
        _run_once()

    _torch_reset_peak(torch, dev)
    prefill_vals: list[float] = []
    decode_vals: list[float] = []
    ttft_vals: list[float] = []
    cache_ok = True
    for _ in range(max(1, runs)):
        pf, dc, tt, ca = _run_once()
        prefill_vals.append(pf)
        decode_vals.append(dc)
        ttft_vals.append(tt)
        cache_ok = cache_ok and ca

    mem_mb, mem_src = _torch_memory_mb(torch, dev, baseline_rss_mb=baseline_rss_mb)
    if mem_mb < weight_mb:
        mem_mb = weight_mb
        mem_src = f"{mem_src}_floor_weights"

    return _build_result(
        model_name=model_name,
        runner="torch",
        device=dev,
        dtype=dtype_name,
        quant=quant,
        quant_impl=quant_impl,
        prompt_tokens=eff_prompt,
        decode_tokens=eff_decode,
        prefill_samples_tok_s=prefill_vals,
        decode_samples_tok_s=decode_vals,
        ttft_samples_ms=ttft_vals,
        memory_mb=mem_mb,
        memory_source=mem_src,
        weight_mb=weight_mb,
        params=params,
        cache_active=cache_ok,
        runs=runs,
        warmup_runs=warmup_runs,
    )


def benchmark_torch_checkpoint(
    checkpoint_dir: Path | str,
    *,
    use_ema: bool = True,
    device: str = "auto",
    quant: str = "bf16",
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
    runs: int = DEFAULT_RUNS,
    warmup_runs: int = DEFAULT_WARMUP,
    spec_path: Path | str | None = None,
) -> dict[str, Any]:
    import torch

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.kernel import step_torch, train_torch

    baseline_rss = _process_rss_mb()
    ck = Path(checkpoint_dir)
    weights_path = adapters.checkpoint_weights_path(ck, use_ema=use_ema)
    state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    spec_file = Path(spec_path) if spec_path else (ck / "spec.json")
    spec = state.get("spec") if isinstance(state.get("spec"), dict) else json.loads(spec_file.read_text(encoding="utf-8"))

    dev, dt, dt_name = _resolve_torch_device_dtype(device, quant)
    tok = tokmod.load(state["tokeniser_id"])
    model = train_torch.build_model(spec, tok.vocab_size, torch.device(dev))
    flat_w = {
        k: torch.from_numpy(v.astype(np.float32)).to(dev)
        for k, v in step_torch.load_flat(weights_path).items()
    }
    step_torch.set_weights(model, flat_w)
    model.to(dt).eval()
    del flat_w

    ctx_len = int(spec.get("model", {}).get("context", 2048))
    run_id = str(state.get("run_id") or ck.parent.name)
    step = int(state.get("step") or 0)
    res = benchmark_torch_model(
        model,
        model_name=f"{run_id}:{step}" + (" (ema)" if use_ema else ""),
        device=dev,
        dtype_name=dt_name,
        quant=quant,
        prompt_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
        runs=runs,
        warmup_runs=warmup_runs,
        vocab_size=tok.vocab_size,
        context_limit=ctx_len,
        baseline_rss_mb=baseline_rss,
    )
    res["checkpoint_sha256"] = common.sha256_file(weights_path)
    res["use_ema"] = bool(use_ema)
    return res


def benchmark_torch_hf(
    repo_id: str,
    *,
    device: str = "auto",
    quant: str = "bf16",
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
    runs: int = DEFAULT_RUNS,
    warmup_runs: int = DEFAULT_WARMUP,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    baseline_rss = _process_rss_mb()
    dev, dt, dt_name = _resolve_torch_device_dtype(device, quant)
    hf_kw: dict[str, Any] = {"torch_dtype": dt, "trust_remote_code": bool(trust_remote_code)}
    if revision:
        hf_kw["revision"] = str(revision)
    model = AutoModelForCausalLM.from_pretrained(repo_id, **hf_kw).to(dev)
    model.eval()
    vocab = int(getattr(model.config, "vocab_size", 32000) or 32000)
    max_pos = int(getattr(model.config, "max_position_embeddings", 4096) or 4096)
    return benchmark_torch_model(
        model,
        model_name=repo_id,
        device=dev,
        dtype_name=dt_name,
        quant=quant,
        prompt_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
        runs=runs,
        warmup_runs=warmup_runs,
        vocab_size=vocab,
        context_limit=max_pos,
        baseline_rss_mb=baseline_rss,
    )


# ---------------------------------------------------------------------------
# MLX runner (Apple Silicon native fp16/bf16 and 4-bit mlx.nn.quantize)
# ---------------------------------------------------------------------------


def benchmark_mlx_checkpoint(
    checkpoint_dir: Path | str,
    *,
    use_ema: bool = True,
    quant: str = "4bit",
    group_size: int = 64,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
    runs: int = DEFAULT_RUNS,
    warmup_runs: int = DEFAULT_WARMUP,
    spec_path: Path | str | None = None,
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.kernel import train_mlx as train
    from nothingup.kernel.models import ops

    ck = Path(checkpoint_dir)
    weights_path = adapters.checkpoint_weights_path(ck, use_ema=use_ema)
    state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    spec_file = Path(spec_path) if spec_path else (ck / "spec.json")
    spec = state.get("spec") if isinstance(state.get("spec"), dict) else json.loads(spec_file.read_text(encoding="utf-8"))
    tok = tokmod.load(state["tokeniser_id"])
    model = train.build_model(spec, tok.vocab_size)
    loaded = mx.load(str(weights_path))
    assert isinstance(loaded, dict)
    items = [(k, v) for k, v in loaded.items() if not k.startswith("mtp_heads.")]
    model.update(tree_unflatten(items))

    q = (quant or "4bit").lower()
    quant_impl = "none"
    dt_name = "bf16"
    if q in ("4bit", "int4", "q4"):
        nn.quantize(model, group_size=group_size, bits=4)
        quant_impl = f"mlx_q4_g{group_size}"
    elif q == "fp16":
        model.set_dtype(mx.float16)
        dt_name = "fp16"
    elif q == "fp32":
        model.set_dtype(mx.float32)
        dt_name = "fp32"
    mx.eval(model.parameters())

    weight_bytes = sum(int(v.nbytes) for _, v in tree_flatten(model.parameters()))
    weight_mb = float(weight_bytes) / (1024.0 * 1024.0)
    params = sum(int(v.size) for _, v in tree_flatten(model.parameters()))

    ctx_len = int(spec.get("model", {}).get("context", 2048))
    eff_prompt = min(int(prompt_tokens), max(16, ctx_len - int(decode_tokens)))
    eff_decode = int(decode_tokens)
    prompt_seq = np.random.default_rng(0).integers(1, max(16, tok.vocab_size), size=(eff_prompt,)).tolist()

    dec = ops.Decoder(model, context=ctx_len, cache=True)
    cache_active = bool(dec.cached)

    def _run_once() -> tuple[float, float, float]:
        seq = list(prompt_seq)
        dec.kv = None
        t0 = time.perf_counter()
        logits = dec([seq])
        mx.eval(logits)
        nxt = int(mx.argmax(logits[0]).item())
        t_prefill = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(eff_decode):
            seq.append(nxt)
            logits = dec([seq])
            mx.eval(logits)
            nxt = int(mx.argmax(logits[0]).item())
        t_decode = time.perf_counter() - t1

        return eff_prompt / max(1e-9, t_prefill), eff_decode / max(1e-9, t_decode), t_prefill * 1000.0

    for _ in range(max(0, warmup_runs)):
        _run_once()

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    pf_vals: list[float] = []
    dc_vals: list[float] = []
    tt_vals: list[float] = []
    for _ in range(max(1, runs)):
        pf, dc, tt = _run_once()
        pf_vals.append(pf)
        dc_vals.append(dc)
        tt_vals.append(tt)

    mem_mb = float(mx.get_peak_memory()) / (1024.0 * 1024.0) if hasattr(mx, "get_peak_memory") else weight_mb
    run_id = str(state.get("run_id") or ck.parent.name)
    step = int(state.get("step") or 0)
    return _build_result(
        model_name=f"{run_id}:{step}" + (" (ema)" if use_ema else ""),
        runner="mlx",
        device="mlx",
        dtype=dt_name,
        quant=q,
        quant_impl=quant_impl,
        prompt_tokens=eff_prompt,
        decode_tokens=eff_decode,
        prefill_samples_tok_s=pf_vals,
        decode_samples_tok_s=dc_vals,
        ttft_samples_ms=tt_vals,
        memory_mb=max(mem_mb, weight_mb),
        memory_source="mlx_peak_memory",
        weight_mb=weight_mb,
        params=params,
        cache_active=cache_active,
        runs=runs,
        warmup_runs=warmup_runs,
    )


# ---------------------------------------------------------------------------
# llama-bench (GGUF) runner & JSON parser
# ---------------------------------------------------------------------------


def parse_llama_bench_output(
    raw_json: str,
    *,
    model_name: str = "",
    peak_rss_mb: float = 0.0,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
) -> dict[str, Any]:
    """Parse `llama-bench -o json` output into canonical `inference_bench` metrics."""
    rows = json.loads(raw_json)
    if not isinstance(rows, list):
        raise ValueError("Expected JSON list from llama-bench -o json")

    pp_vals: list[float] = []
    tg_vals: list[float] = []
    model_size_bytes = 0
    model_params = 0
    model_type = ""
    n_prompt = prompt_tokens
    n_gen = decode_tokens
    for r in rows:
        if not isinstance(r, dict):
            continue
        model_size_bytes = max(model_size_bytes, int(r.get("model_size") or 0))
        model_params = max(model_params, int(r.get("model_n_params") or 0))
        if not model_type and r.get("model_type"):
            model_type = str(r["model_type"])
        avg_ts = float(r.get("avg_ts") or 0.0)
        if int(r.get("n_prompt") or 0) > 0 and int(r.get("n_gen") or 0) == 0:
            n_prompt = int(r["n_prompt"])
            pp_vals.append(avg_ts)
        elif int(r.get("n_gen") or 0) > 0 and int(r.get("n_prompt") or 0) == 0:
            n_gen = int(r["n_gen"])
            tg_vals.append(avg_ts)

    weight_mb = float(model_size_bytes) / (1024.0 * 1024.0)
    pp = _median(pp_vals)
    ttft_ms = (n_prompt / pp) * 1000.0 if pp > 0 else 0.0
    mem_mb = max(float(peak_rss_mb), weight_mb)
    mem_src = "time_l_max_rss" if peak_rss_mb > 0 else "gguf_model_size"
    return _build_result(
        model_name=model_name or model_type or "gguf",
        runner="llama-bench",
        device="metal" if sys.platform == "darwin" else "cpu",
        dtype=model_type or "gguf",
        quant=model_type or "gguf",
        quant_impl="llama.cpp",
        prompt_tokens=n_prompt,
        decode_tokens=n_gen,
        prefill_samples_tok_s=pp_vals or [0.0],
        decode_samples_tok_s=tg_vals or [0.0],
        ttft_samples_ms=[ttft_ms],
        memory_mb=mem_mb,
        memory_source=mem_src,
        weight_mb=weight_mb,
        params=model_params,
        cache_active=True,
        runs=max(len(pp_vals), len(tg_vals), 1),
        warmup_runs=0,
    )


def _parse_macos_time_l_rss_mb(stderr_text: str) -> float:
    for line in (stderr_text or "").splitlines():
        if "maximum resident set size" in line:
            head = line.strip().split()[0]
            if head.isdigit():
                return float(int(head)) / (1024.0 * 1024.0)
    return 0.0


def benchmark_llama_gguf(
    gguf_path: Path | str,
    *,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
    runs: int = DEFAULT_RUNS,
    llama_bench_bin: str | None = None,
) -> dict[str, Any]:
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    exe = llama_bench_bin or shutil.which("llama-bench") or "/opt/homebrew/bin/llama-bench"
    if not Path(exe).is_file():
        raise FileNotFoundError(f"llama-bench binary not found at {exe}")

    inner = [exe, "-m", str(path), "-p", str(int(prompt_tokens)), "-n", str(int(decode_tokens)), "-r", str(int(runs)), "-o", "json"]
    cmd = ["/usr/bin/time", "-l", *inner] if (sys.platform == "darwin" and Path("/usr/bin/time").is_file()) else inner
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {proc.stderr.strip()[:500]}")
    peak_rss_mb = _parse_macos_time_l_rss_mb(proc.stderr)
    return parse_llama_bench_output(
        proc.stdout,
        model_name=path.name,
        peak_rss_mb=peak_rss_mb,
        prompt_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
    )


# ---------------------------------------------------------------------------
# Embedding latency helper (32-token query, 256-token doc, p50/p95 ms)
# ---------------------------------------------------------------------------


def benchmark_embedding_latency_torch(
    model: Any,
    *,
    device: str = "auto",
    query_tokens: int = DEFAULT_QUERY_TOKENS,
    doc_tokens: int = DEFAULT_DOC_TOKENS,
    runs: int = 20,
    warmup_runs: int = 5,
    vocab_size: int = 32000,
) -> dict[str, float]:
    import torch

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    def _measure(seq_len: int) -> list[float]:
        inp = torch.randint(1, max(16, min(vocab_size, 32000)), (1, seq_len), dtype=torch.long, device=dev)
        with torch.no_grad():
            for _ in range(max(0, warmup_runs)):
                _ = model.hidden(inp) if hasattr(model, "hidden") else model(input_ids=inp)
                _torch_sync(torch, dev)
            times: list[float] = []
            for _ in range(max(1, runs)):
                t0 = time.perf_counter()
                _ = model.hidden(inp) if hasattr(model, "hidden") else model(input_ids=inp)
                _torch_sync(torch, dev)
                times.append((time.perf_counter() - t0) * 1000.0)
        return times

    qt = _measure(int(query_tokens))
    dt = _measure(int(doc_tokens))
    return {
        "query_tokens": float(query_tokens),
        "query_p50_ms": round(_percentile(qt, 50.0), 3),
        "query_p95_ms": round(_percentile(qt, 95.0), 3),
        "doc_tokens": float(doc_tokens),
        "doc_p50_ms": round(_percentile(dt, 50.0), 3),
        "doc_p95_ms": round(_percentile(dt, 95.0), 3),
    }


# ---------------------------------------------------------------------------
# Unified ModelAdapter dispatcher for dock.py / industry_suite.py
# ---------------------------------------------------------------------------


def run_from_adapter(
    adapter: adapters.ModelAdapter,
    *,
    metric_key: str = "inference-prefill",
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    decode_tokens: int = DEFAULT_DECODE_TOKENS,
    quant: str | None = None,
    runs: int = 3,
    warmup_runs: int = 1,
) -> dict[str, Any]:
    """Run inference benchmark directly on an already-loaded `ModelAdapter` and return dock-ready output."""
    eff_quant = quant or os.environ.get("NOTHINGUP_INFER_QUANT", "bf16")
    eff_prompt = int(os.environ.get("NOTHINGUP_INFER_PROMPT_TOKENS", str(prompt_tokens)))
    eff_decode = int(os.environ.get("NOTHINGUP_INFER_DECODE_TOKENS", str(decode_tokens)))
    raw = adapter.raw_model
    if raw is None:
        raise ValueError(f"Adapter {adapter.name!r} does not expose raw_model for inference benchmarking")

    if getattr(raw, "backend", None) == "torch" or hasattr(raw, "config"):
        params = list(raw.parameters())
        dev = str(params[0].device).split(":")[0] if params else "cpu"
        dt_str = str(params[0].dtype).replace("torch.", "") if params else "float32"
        vocab = int(getattr(getattr(raw, "config", None), "vocab_size", 0) or getattr(adapter.raw_tokeniser, "vocab_size", 32000))
        res = benchmark_torch_model(
            raw,
            model_name=adapter.name,
            device=dev,
            dtype_name=dt_str,
            quant=eff_quant,
            prompt_tokens=eff_prompt,
            decode_tokens=eff_decode,
            runs=runs,
            warmup_runs=warmup_runs,
            vocab_size=vocab,
            context_limit=adapter.context,
        )
    else:
        raise ValueError(f"Unsupported raw_model backend on adapter {adapter.name!r}; use CLI --device mlx for MLX models")

    if metric_key == "inference-decode":
        val = float(res["decode_tok_s"])
    elif metric_key == "inference-memory":
        val = float(res["memory_mb"])
    else:
        val = float(res["prefill_tok_s"])

    return {
        "value": val,
        "n": int(res["runs"]),
        "of": int(res["runs"]),
        "se": float(res["decode_std"] if metric_key == "inference-decode" else res["prefill_std"]) if metric_key != "inference-memory" else 0.0,
        "inference": res,
        "metrics": res["metrics"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nothingup.eval.benchmarks.inference_bench",
        description="Measure prefill tok/s, cached decode tok/s, TTFT ms, and peak memory MB at 2K context.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="Local Thorp checkpoint directory")
    src.add_argument("--hf", help="HuggingFace AutoModelForCausalLM repo ID")
    src.add_argument("--gguf", help="Local GGUF model file for llama-bench")
    p.add_argument("--ema", action="store_true", help="Strictly load ema.safetensors for Thorp checkpoint")
    p.add_argument("--spec", default=None, help="Optional path to model spec.json")
    p.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    p.add_argument("--decode-tokens", type=int, default=DEFAULT_DECODE_TOKENS)
    p.add_argument("--quant", choices=("4bit", "bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--device", choices=("auto", "mps", "cuda", "cpu", "mlx"), default="auto")
    p.add_argument("--embed-latency", action="store_true", help="Also measure 32-tok query / 256-tok doc latency")
    p.add_argument("--json-out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.gguf:
        res = benchmark_llama_gguf(
            args.gguf,
            prompt_tokens=args.prompt_tokens,
            decode_tokens=args.decode_tokens,
            runs=args.runs,
        )
    elif args.checkpoint:
        if args.device == "mlx":
            res = benchmark_mlx_checkpoint(
                args.checkpoint,
                use_ema=bool(args.ema),
                quant=args.quant,
                group_size=args.group_size,
                prompt_tokens=args.prompt_tokens,
                decode_tokens=args.decode_tokens,
                runs=args.runs,
                warmup_runs=args.warmup,
                spec_path=args.spec,
            )
        else:
            res = benchmark_torch_checkpoint(
                args.checkpoint,
                use_ema=bool(args.ema),
                device=args.device,
                quant=args.quant,
                prompt_tokens=args.prompt_tokens,
                decode_tokens=args.decode_tokens,
                runs=args.runs,
                warmup_runs=args.warmup,
                spec_path=args.spec,
            )
    else:
        res = benchmark_torch_hf(
            args.hf,
            device=args.device,
            quant=args.quant,
            prompt_tokens=args.prompt_tokens,
            decode_tokens=args.decode_tokens,
            runs=args.runs,
            warmup_runs=args.warmup,
        )

    rendered = json.dumps(res, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
