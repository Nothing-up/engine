#!/usr/bin/env python3
"""Progressive ablation benchmark harness for Hargrave 400M Pinnacle pretraining.

Builds a 128-aligned Hargrave 400M hybrid Gated DeltaNet + GQA Attention + SwiGLU + MTP hull
(or a tiny 2-layer hull under `--preset tiny` / `--dry-run`) and measures:
  1. `baseline_eager`
  2. `torch_compile`
  3. `fused_model_ops`
  4. `fused_opt_polar_flatgrad`
  5. `cuda_graphs_selective_ckpt`
  6. `fp8_or_nvfp4`

Example:
    python scripts/bench_hargrave_400m.py --dry-run
    python scripts/bench_hargrave_400m.py --preset 400m --steps 10 --warmup 3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure repo src/ is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


_PEAK_BF16_TFLOPS: tuple[tuple[str, float], ...] = (
    ("b200", 2250.0),
    ("gb200", 2500.0),
    ("h200", 989.0),
    ("h100", 989.0),
    ("5090", 209.5),
    ("4090", 330.0),
    ("a100", 312.0),
    ("l40", 362.0),
)


@dataclass
class StageResult:
    stage: str
    status: str
    tok_per_s: float | None = None
    ms_per_step: float | None = None
    tflops_6n: float | None = None
    mfu_pct: float | None = None
    peak_vram_gb: float | None = None
    loss: float | None = None
    loss_delta_vs_baseline: float | None = None
    note: str = ""


def _resolve_device(arg: str):
    import torch

    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(arg)


def _peak_bf16_tflops(dev) -> float | None:
    import torch

    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(dev).lower()
    for key, tflops in _PEAK_BF16_TFLOPS:
        if key in name:
            return tflops
    return None


def _build_hargrave_spec(preset: str, context: int, *, seed: int = 42) -> tuple[dict[str, Any], int]:
    if preset == "tiny":
        vocab = 1024
        layout = [
            {"mixer": "deltanet", "feed_forward": "swiglu"},
            {"mixer": "attention", "feed_forward": "swiglu"},
        ]
        model_cfg = {
            "family": "gpt",
            "preset": "400m",
            "layers": 2,
            "width": 128,
            "heads": 4,
            "kv_heads": 2,
            "context": context,
            "positions": "rope",
            "norm": "rmsnorm",
            "qk_norm": True,
            "feed_forward": "swiglu",
            "ffn_ratio": 2.0,
            "layout": layout,
            "deltanet": {"heads": 4, "head_dim": 32, "d_conv": 4},
            "mtp": 1,
        }
    else:
        vocab = 32768
        # 25-layer 4:1 Gated DeltaNet + NoPE GQA hybrid (256- & 128-aligned width=1024, head_dim=128, ffn=3072 -> 393.4M inf / 395.5M w/ MTP-1)
        layout = [
            {"mixer": "attention" if (i % 5 == 4) else "deltanet", "feed_forward": "swiglu"}
            for i in range(25)
        ]
        model_cfg = {
            "family": "gpt",
            "preset": "400m",
            "layers": 25,
            "width": 1024,
            "heads": 8,
            "kv_heads": 2,
            "context": context,
            "positions": "nope",
            "norm": "rmsnorm",
            "qk_norm": True,
            "feed_forward": "swiglu",
            "ffn_ratio": 3.0,
            "layout": layout,
            "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4},
            "mtp": 1,
        }
    spec: dict[str, Any] = {
        "name": f"bench-hargrave-{preset}",
        "seed": seed,
        "model": model_cfg,
        "optim": {
            "name": "adamw+muon",
            "lr": 3e-4,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "grad_clip": 1.0,
            "precision": "bf16",
            "mtp_weight": 0.3,
            "muon": {
                "lr": 0.002,
                "momentum": 0.95,
                "weight_decay": 0.01,
                "decoupled_wd": True,
                "rms_match": True,
            },
        },
    }
    return spec, vocab


def _run_stage(
    stage_name: str,
    spec: dict[str, Any],
    vocab: int,
    dev,
    *,
    steps: int,
    warmup: int,
    context: int,
    micro_batch: int,
    use_compile: bool = False,
    fused_model_ops: bool = False,
    fused_opt_polar_flat: bool = False,
    cuda_graphs_and_ckpt: bool = False,
    try_fp8: bool = False,
    baseline_loss: float | None = None,
) -> StageResult:
    import torch

    import nothingup.kernel.models.gpt_torch_ext  # noqa: F401 - avoid partial-import cycle
    from nothingup.kernel import execution, quant_train, step_profile
    from nothingup.kernel.cuda_graphs import CudaGraphMicroStepRunner
    from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache
    from nothingup.kernel.step_torch import (
        AdamW,
        FlatGradBuffer,
        build_model,
        clip_grad_norm,
        drain_grads,
        fused_linear_ce_zloss,
        is_muon_matrix,
        make_muon,
        peak_memory_gb,
        set_weights,
    )

    if use_compile and dev.type != "cuda":
        return StageResult(stage=stage_name, status="skipped", note="torch.compile skipped on CPU")
    if cuda_graphs_and_ckpt and dev.type != "cuda":
        return StageResult(stage=stage_name, status="skipped", note="CUDA graphs require CUDA")

    fp8_recipe_used: str | None = None
    fp8_backend = "auto"
    if try_fp8:
        if dev.type != "cuda":
            return StageResult(stage=stage_name, status="skipped", note="FP8/NVFP4 requires CUDA >= SM 8.9")
        try:
            fp8_recipe_used = quant_train.select_fp8_recipe(
                requested="auto", width=int(spec["model"]["width"]), backend=fp8_backend
            )
            why = quant_train.fp8_unready(fp8_recipe_used, backend=fp8_backend)
            if why is not None:
                return StageResult(stage=stage_name, status="skipped", note=why)
        except Exception as exc:  # noqa: BLE001
            return StageResult(stage=stage_name, status="skipped", note=f"{exc.__class__.__name__}: {exc}")

    rows = max(1, micro_batch // context)
    torch.manual_seed(42)
    raw_model = build_model(spec, vocab, dev)
    counts = raw_model.parameter_counts()
    n_params = int(counts.get("total") or 0)
    if cuda_graphs_and_ckpt:
        raw_model.grad_checkpoint = True
        raw_model.grad_checkpoint_mode = "selective"
    else:
        raw_model.grad_checkpoint = False
        raw_model.grad_checkpoint_mode = "off"

    master = {k: p.detach().float().clone() for k, p in raw_model.named_parameters()}
    compute_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    raw_model.to(compute_dt)
    raw_model.train()

    if fp8_recipe_used is not None:
        quant_train.enable_fp8(raw_model, recipe=fp8_recipe_used, backend=fp8_backend)

    exec_spec = {
        **spec,
        "execution": {
            # Keep pre-pinnacle `fla` DeltaNet + `liger_flce` active in baseline so `torch_compile`
            # does not unroll 16x64 pure-PyTorch DeltaNet loops; isolate the new pinnacle model ops
            # (`fused_projections`, `triton_eos_conv1d`, `liger_rmsnorm`) cleanly in `fused_model_ops`.
            "kernels": "auto",
            "fused_projections": fused_model_ops,
            "fused_optimizer": "auto" if fused_opt_polar_flat else "eager",
            "muon_ortho": "polar_express" if fused_opt_polar_flat else "ns5",
            "grad_buffer": "flat" if fused_opt_polar_flat else "dict",
            "selective_ckpt": "cheap_ops" if cuda_graphs_and_ckpt else "off",
            "cuda_graphs": "step" if cuda_graphs_and_ckpt else "off",
            "fp8_backend": fp8_backend,
        },
    }
    profile = execution.resolve_execution_profile(exec_spec, world_size=1, total_params=n_params)
    if not fused_model_ops:
        from dataclasses import replace as _dc_replace

        sk = dict(profile.selected_kernels)
        sk["causal_conv"] = "torch_unfold"
        sk["fused_norm"] = "torch_rmsnorm"
        profile = _dc_replace(profile, selected_kernels=sk)

    params = dict(raw_model.named_parameters())
    o = spec["optim"]
    opt = AdamW(
        float(o["lr"]),
        tuple(o["betas"]),
        float(o["weight_decay"]),
        fused=fused_opt_polar_flat,
        backend=profile.fused_optimizer if dev.type == "cuda" else ("foreach" if fused_opt_polar_flat else "eager"),
    )
    muon, muon_keys = make_muon(o, master, lambda *_: None, ortho_method=profile.muon_ortho)
    grad_buf = FlatGradBuffer(params) if fused_opt_polar_flat else None
    cg_runner = CudaGraphMicroStepRunner(warmup_steps=min(warmup, 2)) if cuda_graphs_and_ckpt else None

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    batches = [
        (
            torch.randint(0, vocab, (rows, context), generator=gen, dtype=torch.long).to(dev),
            torch.randint(0, vocab, (rows, context), generator=gen, dtype=torch.long).to(dev),
        )
        for _ in range(warmup + steps)
    ]

    with execution.activate_profile(profile):
        fwd = torch.compile(raw_model, mode="default") if use_compile else raw_model
        mtp_w = float(o.get("mtp_weight", 0.3))
        scale = raw_model.logits_scale() if hasattr(raw_model, "logits_scale") else 1.0

        def _micro_step(xs, ys, _dm=None):
            with quant_train.fp8_autocast_context(fp8_recipe_used, fp8_backend):
                h = fwd(xs, return_hidden=True)
                loss, pw = fused_linear_ce_zloss(
                    h, raw_model.output_weight(), ys, scale=scale, need_per_window=False
                )
                if getattr(raw_model, "mtp", 0) > 0 and mtp_w > 0:
                    loss = loss + mtp_w * raw_model.mtp_loss(h, ys)
                loss.backward()
                if grad_buf is not None:
                    grad_buf.drain_from(params)
            return loss.detach(), pw.detach(), torch.zeros(1, device=dev)

        losses: list[float] = []
        t_start = 0.0
        for idx, (x, y) in enumerate(batches):
            if idx == warmup:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_start = time.perf_counter()

            for p in params.values():
                p.grad = None
            acc_dict: dict[str, torch.Tensor] = {}
            if grad_buf is not None:
                grad_buf.zero_()

            if cg_runner is not None:
                loss_t, _, _ = cg_runner.run_micro_step(_micro_step, x, y, None)
            else:
                loss_t, _, _ = _micro_step(x, y, None)
                if grad_buf is None:
                    drain_grads(params, acc_dict)

            if grad_buf is not None:
                grad_buf.clip_norm(float(o["grad_clip"]))
                grads = grad_buf.as_dict()
            else:
                clip_grad_norm(acc_dict, float(o["grad_clip"]))
                grads = acc_dict

            cp_arg = params if (fused_opt_polar_flat and opt.fused) else None
            if muon is not None:
                muon.apply({k: grads[k] for k in muon_keys if k in grads}, master, compute_params=cp_arg)
                opt.apply({k: g for k, g in grads.items() if k not in muon_keys}, master, compute_params=cp_arg)
            else:
                opt.apply(grads, master, compute_params=cp_arg)
            if cp_arg is not None:
                invalidate_fused_cache(raw_model)
            else:
                set_weights(raw_model, master)

            if idx >= warmup:
                losses.append(float(loss_t.item()))

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = max(1e-9, time.perf_counter() - t_start)

    tok_per_s = (steps * rows * context) / elapsed
    ms_per_step = (elapsed / steps) * 1000.0
    tflops = step_profile.tflops_6n(n_params, tok_per_s)
    peak_bf16 = _peak_bf16_tflops(dev)
    mfu = (tflops / peak_bf16 * 100.0) if peak_bf16 else None
    mem_gb = peak_memory_gb(dev)
    final_loss = losses[-1] if losses else None
    delta = (final_loss - baseline_loss) if (final_loss is not None and baseline_loss is not None) else None
    note = f"recipe={fp8_recipe_used}" if fp8_recipe_used else (
        f"muon={sum(1 for k in master if is_muon_matrix(k, master[k]))} mats"
    )
    return StageResult(
        stage=stage_name,
        status="ok",
        tok_per_s=tok_per_s,
        ms_per_step=ms_per_step,
        tflops_6n=tflops,
        mfu_pct=mfu,
        peak_vram_gb=mem_gb,
        loss=final_loss,
        loss_delta_vs_baseline=delta,
        note=note,
    )


def _format_table(results: list[StageResult], *, preset: str, device: str, context: int, micro_batch: int) -> str:
    lines = [
        f"Hargrave 400M Pinnacle Benchmark (preset={preset}, device={device}, ctx={context}, micro_batch={micro_batch})",
        "",
        f"{'stage':<28} {'status':<8} {'tok/s':>10} {'ms/step':>9} {'6N TF/s':>9} {'MFU %':>7} {'VRAM GB':>8} {'loss d':>9}  note",
        "-" * 108,
    ]
    for r in results:
        tok_s = f"{r.tok_per_s:,.0f}" if r.tok_per_s is not None else "-"
        ms_s = f"{r.ms_per_step:.1f}" if r.ms_per_step is not None else "-"
        tf_s = f"{r.tflops_6n:.1f}" if r.tflops_6n is not None else "-"
        mfu_s = f"{r.mfu_pct:.1f}%" if r.mfu_pct is not None else "-"
        vram_s = f"{r.peak_vram_gb:.2f}" if r.peak_vram_gb is not None else "-"
        d_s = f"{r.loss_delta_vs_baseline:+.4f}" if r.loss_delta_vs_baseline is not None else "-"
        lines.append(
            f"{r.stage:<28} {r.status:<8} {tok_s:>10} {ms_s:>9} {tf_s:>9} {mfu_s:>7} {vram_s:>8} {d_s:>9}  {r.note}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hargrave 400M Pinnacle progressive ablation benchmark")
    parser.add_argument("--preset", choices=("400m", "tiny"), default="400m")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=16384)
    parser.add_argument("--dry-run", action="store_true", help="Run fast smoke test on tiny hull")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    preset = "tiny" if args.dry_run else args.preset
    dev = _resolve_device("cpu" if (args.dry_run and args.device == "auto") else args.device)
    context = min(args.context, 64) if args.dry_run else args.context
    micro_batch = min(args.micro_batch, context * 2) if args.dry_run else args.micro_batch
    steps = min(args.steps, 2) if args.dry_run else args.steps
    warmup = min(args.warmup, 1) if args.dry_run else args.warmup

    spec, vocab = _build_hargrave_spec(preset, context)
    on_cuda = dev.type == "cuda"
    stages = [
        ("baseline_eager", dict()),
        ("torch_compile", dict(use_compile=True)),
        ("fused_model_ops", dict(use_compile=on_cuda, fused_model_ops=True)),
        ("fused_opt_polar_flatgrad", dict(use_compile=on_cuda, fused_model_ops=True, fused_opt_polar_flat=True)),
        (
            "cuda_graphs_selective_ckpt",
            dict(use_compile=on_cuda, fused_model_ops=True, fused_opt_polar_flat=True, cuda_graphs_and_ckpt=True),
        ),
        (
            "fp8_or_nvfp4",
            dict(
                use_compile=on_cuda,
                fused_model_ops=True,
                fused_opt_polar_flat=True,
                cuda_graphs_and_ckpt=True,
                try_fp8=True,
            ),
        ),
    ]

    import gc

    import torch

    from nothingup.kernel.step_torch import peak_memory_gb

    results: list[StageResult] = []
    baseline_loss: float | None = None
    for name, kw in stages:
        try:
            res = _run_stage(
                name,
                spec,
                vocab,
                dev,
                steps=steps,
                warmup=warmup,
                context=context,
                micro_batch=micro_batch,
                baseline_loss=baseline_loss,
                **kw,
            )
        except torch.OutOfMemoryError as exc:
            res = StageResult(
                stage=name,
                status="oom",
                peak_vram_gb=peak_memory_gb(dev),
                note=str(exc).splitlines()[0][:80],
            )
        except Exception as exc:  # noqa: BLE001 - report stage failure without aborting table
            res = StageResult(
                stage=name,
                status="error",
                peak_vram_gb=peak_memory_gb(dev),
                note=f"{type(exc).__name__}: {str(exc).splitlines()[0][:70]}",
            )
        if name == "baseline_eager" and res.status == "ok":
            baseline_loss = res.loss
            res.loss_delta_vs_baseline = 0.0
        results.append(res)
        if not args.json:
            tok_s = f"{res.tok_per_s:,.0f}" if res.tok_per_s is not None else "-"
            mfu_s = f"{res.mfu_pct:.1f}%" if res.mfu_pct is not None else "-"
            vram_s = f"{res.peak_vram_gb:.2f}GB" if res.peak_vram_gb is not None else "-"
            print(f"  [stage] {res.stage:<26} {res.status:<7} {tok_s:>10} tok/s  MFU={mfu_s:<6} VRAM={vram_s:<8} {res.note}", flush=True)
        if dev.type == "cuda":
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

    if args.json:
        print(
            json.dumps(
                {
                    "preset": preset,
                    "device": str(dev),
                    "context": context,
                    "micro_batch": micro_batch,
                    "steps": steps,
                    "warmup": warmup,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
        )
    else:
        print(_format_table(results, preset=preset, device=str(dev), context=context, micro_batch=micro_batch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
