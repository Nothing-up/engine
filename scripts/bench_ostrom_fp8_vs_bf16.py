#!/usr/bin/env python3
"""Standalone compiled throughput & numerical-drift micro-benchmark: BF16 vs FP8 rowwise vs tensorwise.

Targets Ostrom-Synthesis (`20L x 1024w`, `mHC(4)+AttnRes(4)`, `selective_ckpt="cheap_ops"`,
`micro_batch=16384`, `ctx=2048`) under `torch.compile(mode="max-autotune-no-cudagraphs")`.

Gracefully skips FP8 recipes when CUDA or `torchao` is unavailable (`quant_train.fp8_unready`).
Use `--smoke` for a fast offline CPU check with a tiny 4L/64w model for 3 steps.

Examples:
    # Full RTX 5090 benchmark (20 timed steps per recipe after warmup):
    .venv/bin/python scripts/bench_ostrom_fp8_vs_bf16.py --steps 20 --out-json bench_fp8_vs_bf16.json

    # Fast offline CPU smoke check:
    .venv/bin/python scripts/bench_ostrom_fp8_vs_bf16.py --smoke
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _load_phaseb_builder():
    p = _REPO_ROOT / "scripts" / "make_hargrave_phaseb_bicameral.py"
    sp = importlib.util.spec_from_file_location("_bench_pb", p)
    assert sp is not None and sp.loader is not None
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _build_smoke_model(device: Any, *, ctx: int = 32, vocab: int = 256):
    from nothingup.kernel.models import components
    from nothingup.kernel.models.gpt_torch_ext import GPTExt

    ext = components.ext_switches(
        {
            "layers": 4,
            "width": 64,
            "positions": "nope",
            "feed_forward": "swiglu",
            "heads": 4,
            "kv_heads": 2,
            "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
            "attn_res": {"block": 2},
        }
    )
    cfg = SimpleNamespace(
        vocab=int(vocab),
        context=int(ctx),
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        norm="rmsnorm",
        positions="nope",
        feed_forward="swiglu",
        qk_norm=True,
        value_residual=False,
        loop=1,
        ext=components.encode(ext),
    )
    model = GPTExt(cfg).to(device)
    model.grad_checkpoint = True
    model.grad_checkpoint_mode = "selective"
    return model


def _build_synthesis_model(device: Any, *, ctx: int = 2048):
    from nothingup.kernel import train_torch

    pb = _load_phaseb_builder()
    model_cfg = pb.build_option_a_model_cfg("phaseb-synthesis", context=int(ctx))
    spec = {
        "seed": 42,
        "model": model_cfg,
        "tokeniser": pb.dolma2_tokeniser_block(),
        "execution": pb.phaseb_execution_block(selective_ckpt="cheap_ops"),
    }
    model = train_torch.build_model(spec, int(pb.DOLMA2_VOCAB), device)
    model.grad_checkpoint = True
    if hasattr(model, "grad_checkpoint_mode"):
        model.grad_checkpoint_mode = "selective"
    return model, int(pb.DOLMA2_VOCAB)


def _choose_recommendation(results: dict[str, dict[str, Any]]) -> str:
    bf16_rec = results.get("bf16") or {}
    if bf16_rec.get("status") != "ok":
        return "inconclusive"
    bf16_tps = float(bf16_rec["tok_per_sec"])
    best_fp8_name: str | None = None
    best_fp8_tps = 0.0
    for name in ("rowwise", "tensorwise"):
        r = results.get(name) or {}
        if r.get("status") == "ok":
            tps = float(r["tok_per_sec"])
            if tps > best_fp8_tps:
                best_fp8_tps = tps
                best_fp8_name = name
    if best_fp8_name is None:
        return "bf16"
    return "bf16" if bf16_tps >= 0.95 * best_fp8_tps else best_fp8_name


def _run_recipe(
    recipe: str,
    *,
    init_state: dict[str, Any],
    build_fn: Any,
    batches: list[Any],
    warmup_steps: int,
    device: Any,
    dtype: Any,
    use_compile: bool,
    compile_mode: str,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from nothingup.kernel import quant_train, step_torch

    if recipe != "bf16":
        why = quant_train.fp8_unready(recipe)
        if why is not None:
            return {"status": "skipped", "reason": why}

    model = build_fn()
    model.load_state_dict(copy.deepcopy(init_state), strict=True)
    model = model.to(device=device, dtype=dtype)
    model.train()

    fp8_cov = None
    if recipe != "bf16":
        fp8_cov = quant_train.enable_fp8(model, recipe=recipe)

    if use_compile and device.type == "cuda":
        torch._dynamo.reset()

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=(device.type == "cuda"))
    use_fused_ce = hasattr(model, "forward_hidden") and hasattr(model, "output_weight")
    target_fn = model.forward_hidden if use_fused_ce else model
    fn = (
        torch.compile(target_fn, mode=compile_mode)
        if (use_compile and device.type == "cuda")
        else target_fn
    )

    def _step(tok_batch: Any, _opt: Any, _fn: Any, _mod: Any = model) -> float:
        _opt.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=dtype)
            if device.type == "cuda"
            else torch.amp.autocast("cpu", enabled=False)
        )
        with amp_ctx, quant_train.fp8_autocast_context(None if recipe == "bf16" else recipe):
            if use_fused_ce:
                h = _fn(tok_batch[:, :-1])
                loss, _ = step_torch.fused_linear_ce_zloss(
                    h,
                    _mod.output_weight(),
                    tok_batch[:, 1:],
                    need_per_window=False,
                )
            else:
                lg = _fn(tok_batch[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tok_batch[:, 1:].reshape(-1))
        loss.backward()
        _opt.step()
        return float(loss.detach().item())

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for i in range(max(0, warmup_steps)):
        _step(batches[i % len(batches)], opt, fn)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    losses: list[float] = []
    t0 = time.perf_counter()
    for batch in batches:
        losses.append(_step(batch, opt, fn))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = max(1e-9, time.perf_counter() - t0)

    n_steps = len(batches)
    tokens_per_step = int(batches[0].shape[0]) * int(batches[0].shape[1] - 1)
    total_tokens = n_steps * tokens_per_step
    peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 3)
        if device.type == "cuda"
        else 0.0
    )
    out: dict[str, Any] = {
        "status": "ok",
        "steps": n_steps,
        "tok_per_sec": round(total_tokens / elapsed_s, 1),
        "step_ms": round(1000.0 * elapsed_s / max(1, n_steps), 3),
        "peak_vram_gb": peak_vram_gb,
        "final_loss": round(losses[-1], 6),
        "mean_loss": round(sum(losses) / len(losses), 6),
    }
    if fp8_cov is not None:
        out["fp8_coverage"] = {"converted": int(fp8_cov[0]), "total": int(fp8_cov[1]), "frac": round(float(fp8_cov[2]), 4)}
    del opt, fn, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_benchmark(
    *,
    smoke: bool = False,
    steps: int = 20,
    warmup_steps: int = 3,
    micro_batch_tokens: int = 16_384,
    ctx: int = 2048,
    seed: int = 42,
    compile_mode: str = "max-autotune-no-cudagraphs",
    no_compile: bool = False,
) -> dict[str, Any]:
    import torch

    if smoke:
        device = torch.device("cpu")
        dtype = torch.float32
        ctx_eff = 32
        batch_size = 2
        vocab = 256
        steps_eff = 3
        warmup_eff = 1
        use_compile = False
        base_model = _build_smoke_model(device, ctx=ctx_eff, vocab=vocab)
        build_fn = lambda: _build_smoke_model(device, ctx=ctx_eff, vocab=vocab)  # noqa: E731
        profile = "smoke-4Lx64w-cpu"
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        ctx_eff = int(ctx)
        batch_size = max(1, int(micro_batch_tokens) // ctx_eff)
        steps_eff = int(steps)
        warmup_eff = int(warmup_steps)
        use_compile = (not no_compile) and (device.type == "cuda")
        base_model, vocab = _build_synthesis_model(device, ctx=ctx_eff)
        build_fn = lambda: _build_synthesis_model(device, ctx=ctx_eff)[0]  # noqa: E731
        profile = "ostrom-synthesis-20Lx1024w"

    torch.manual_seed(int(seed))
    init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    batches = [
        torch.randint(1, vocab, (batch_size, ctx_eff + 1), generator=gen, dtype=torch.long).to(device)
        for _ in range(steps_eff)
    ]

    recipes = ("bf16", "rowwise", "tensorwise")
    results: dict[str, dict[str, Any]] = {}
    for recipe in recipes:
        results[recipe] = _run_recipe(
            recipe,
            init_state=init_state,
            build_fn=build_fn,
            batches=batches,
            warmup_steps=warmup_eff,
            device=device,
            dtype=dtype,
            use_compile=use_compile,
            compile_mode=compile_mode,
        )

    bf16_loss = (results.get("bf16") or {}).get("mean_loss")
    for recipe in recipes:
        r = results[recipe]
        if r.get("status") == "ok" and bf16_loss is not None:
            r["loss_abs_diff_vs_bf16"] = round(abs(float(r["mean_loss"]) - float(bf16_loss)), 6)
        else:
            r["loss_abs_diff_vs_bf16"] = None

    recommendation = _choose_recommendation(results)
    return {
        "profile": profile,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "compile": bool(use_compile),
        "compile_mode": compile_mode if use_compile else None,
        "micro_batch_tokens": batch_size * ctx_eff,
        "batch_size": batch_size,
        "ctx": ctx_eff,
        "steps": steps_eff,
        "warmup_steps": warmup_eff,
        "recipes": results,
        "recommendation": recommendation,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark BF16 vs FP8 rowwise vs FP8 tensorwise on Ostrom-Synthesis.")
    ap.add_argument("--smoke", action="store_true", help="Run tiny 4L/64w CPU 3-step smoke test.")
    ap.add_argument("--steps", type=int, default=20, help="Timed steps per recipe (default: 20).")
    ap.add_argument("--warmup-steps", type=int, default=3, help="Warmup steps per recipe (default: 3).")
    ap.add_argument("--micro-batch", type=int, default=16_384, help="Micro-batch tokens (default: 16384).")
    ap.add_argument("--ctx", type=int, default=2048, help="Sequence context length (default: 2048).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile-mode", type=str, default="max-autotune-no-cudagraphs")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    payload = run_benchmark(
        smoke=bool(args.smoke),
        steps=int(args.steps),
        warmup_steps=int(args.warmup_steps),
        micro_batch_tokens=int(args.micro_batch),
        ctx=int(args.ctx),
        seed=int(args.seed),
        compile_mode=str(args.compile_mode),
        no_compile=bool(args.no_compile),
    )
    txt = json.dumps(payload, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt, end="")


if __name__ == "__main__":
    main()
