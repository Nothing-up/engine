#!/usr/bin/env python3
"""Hargrave Phase B (Option A · Full-Width <400M) & Flagship Logos / Poiesis Spec Builder.

Option A architectural upgrades locked before Phase B launches on Vast:
  - Full tied `embed_dim=1024` (omits `embed_dim` so `tok` is full 1024-dim tied to head; eliminates
    rank-512 softmax bottleneck on 100,352 `dolma2` vocab and gives full fidelity to OLMo-3 KD).
  - `3:1` period-4 aligned `5 x 4` layout with lookouts at `{3, 7, 11, 15, 19}`:
      * 100% phase-locked to `Block AttnRes(block=4)`.
      * Cuts full-rank `GDN-2` gate tax from 8 -> 5 layers (~10M freed for SwiGLU + 15-20% faster).
  - Multi-scale `FoX` forgetting gate bias (`attn_forget_bias={"min_half_life": 16.0, "max_half_life": 4096.0}`)
    on `{3, 11}` (`2x NoPE-FoX`) alternating with Pure `NoPE` on `{7, 15, 19}` (`3x Pure NoPE`).
  - `kv_heads=4` (`2:1` GQA) doubling associative KV cache bandwidth across all 5 lookout towers.
  - `dolma2` tokeniser (`1b815cdc15994019db0576be7484787a100e2253`, `vocab=100352`, `eos_id=100257`,
    `kind="byte-bpe"`).

Iso-parameter Phase B Finalists (all 20L x 1024w, 100% 128-TC aligned, strictly <400M deployed):
  - `phaseb-logos`:         mHC(4, 20), 5x [KDA, GDN-2, KDA, Lookout], ffn_ratio=2.375 (h=2432), LR 1.4x
  - `phaseb-poiesis`:       Block AttnRes(4), 5x [KDA, GDN-2, KDA, Lookout], ffn_ratio=2.50 (h=2560), LR 1.0x
  - `phaseb-poiesis-light`: Block AttnRes(4), 5x [KDA, KDA, KDA, Lookout], ffn_ratio=2.625 (h=2688), LR 1.0x

CLI Modes:
  - `--mode phaseb`:            build all 3 Option A Phase B specs (3.0B WSD, protected 2.55B plateau)
  - `--mode continue-leg`:      zero-waste WSD plateau resumption (warmup=0, constant lr_scale=1.0)
  - `--mode cooldown-probe`:    2.0B bf16-exact linear decay probe (`fp8=False`) for anytime stopping
  - `--mode flagship-cooldown`: Stage 2 (8K NoPE + OLMo-3-7B Base Top-32 JSD KD) + Stage 3 (Logos/Poiesis)
  - `--mode flagship-plan`:     full Stage 0-3 roadmap, param counts, and <$500 budget breakdown

Examples:
    .venv/bin/python scripts/make_hargrave_phaseb_bicameral.py --mode phaseb --dry-run --preflight
    .venv/bin/python scripts/make_hargrave_phaseb_bicameral.py --mode flagship-plan
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.corpus.tokeniser_dolma2 import (  # noqa: E402
    DOLMA2_EOS_ID_EXPECTED,
    DOLMA2_TARGET_VOCAB,
    NOTHINGUP_DOLMA2_SPECIALS,
)
from nothingup.kernel import execution  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402
from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.kernel.step_torch import refuse_unsupported  # noqa: E402

_BAKEOFF_SCRIPT = Path(__file__).resolve().parent / "make_hargrave_333m_bakeoff.py"
_spec_bo = importlib.util.spec_from_file_location("_hargrave_333m_bakeoff_pb", _BAKEOFF_SCRIPT)
assert _spec_bo is not None and _spec_bo.loader is not None
_bakeoff = importlib.util.module_from_spec(_spec_bo)
_spec_bo.loader.exec_module(_bakeoff)

DOLMA2_TOKENISER_ID = "1b815cdc15994019db0576be7484787a100e2253"
DOLMA2_VOCAB = DOLMA2_TARGET_VOCAB
DOLMA2_EOS_ID = DOLMA2_EOS_ID_EXPECTED
DOLMA2_CORPUS_BUILD_ID = "hargrave-dolma2-100352-v1"
DOLMA2_MEGASHARD_DEFAULT = f"az://thorp-shards/megashards/{DOLMA2_CORPUS_BUILD_ID}"

FOX_LOOKOUT_INDICES: frozenset[int] = frozenset({3, 11})
PURE_NOPE_LOOKOUT_INDICES: frozenset[int] = frozenset({7, 15, 19})
ALL_LOOKOUT_INDICES: frozenset[int] = FOX_LOOKOUT_INDICES | PURE_NOPE_LOOKOUT_INDICES
FOX_FORGET_BIAS_CFG: dict[str, float] = {"min_half_life": 16.0, "max_half_life": 4096.0}

BASE_ADAMW_LR = 0.00065
BASE_MUON_LR = 0.00160
BATCH_TOKENS_DEFAULT = 524_288

# Canonical Option A finalist definitions
PHASEB_FINALISTS: dict[str, dict[str, Any]] = {
    "phaseb-logos": {
        "display_name": "Hargrave-Logos",
        "short_key": "logos-384m",
        "role": "Empirical, tool-use, code/math/JSON/MCP precision flagship (mHC 4-stream).",
        "residual": "mhc",
        "linear_block": ("kda", "gdn2", "kda"),
        "ffn_ratio": 2.375,  # h=2432 (128-aligned) -> 382.52M deploy / 384.62M train
        "lr_mult": 1.4,      # AdamW 0.00091 / Muon 0.00224
        "est_5090_tok_s": 44_000.0,
    },
    "phaseb-poiesis": {
        "display_name": "Hargrave-Poiesis",
        "short_key": "poiesis-384m",
        "role": "Synthesis, dyad-attractor, CAL/R.A.Y./SAAP & archetype flagship (Block AttnRes=4).",
        "residual": "attn_res",
        "linear_block": ("kda", "gdn2", "kda"),
        "ffn_ratio": 2.50,   # h=2560 (128-aligned) -> 386.36M deploy / 388.46M train
        "lr_mult": 1.0,      # AdamW 0.00065 / Muon 0.00160
        "est_5090_tok_s": 54_000.0,
    },
    "phaseb-poiesis-light": {
        "display_name": "Hargrave-Poiesis Light",
        "short_key": "poiesis-light-384m",
        "role": "Fast all-KDA Block AttnRes(4) challenger without GDN-2 gate tax.",
        "residual": "attn_res",
        "linear_block": ("kda", "kda", "kda"),
        "ffn_ratio": 2.625,  # h=2688 (128-aligned) -> 383.78M deploy / 385.88M train
        "lr_mult": 1.0,      # AdamW 0.00065 / Muon 0.00160
        "est_5090_tok_s": 62_000.0,
    },
    "phaseb-synthesis": {
        "display_name": "Hargrave-Synthesis",
        "short_key": "synthesis-384m",
        "role": "Collapsed-Shelf mHC(4,20) + Block AttnRes(4) hybrid (4 parallel lanes + 5 depth shelves, 10x KDA + 5x GDN-2).",
        "residual": "mhc+attn_res",
        "linear_block": ("kda", "gdn2", "kda"),
        "ffn_ratio": 2.375,  # h=2432 (128-aligned) -> 382.60M deploy / 384.70M train
        "lr_mult": 1.2,      # AdamW 0.00078 / Muon 0.00192 (balanced mHC + AttnRes sweet spot)
        "est_5090_tok_s": 28_000.0,
    },
}

SHORT_KEY_TO_FINALIST: dict[str, str] = {
    meta["short_key"]: fk for fk, meta in PHASEB_FINALISTS.items()
}


def dolma2_tokeniser_block() -> dict[str, Any]:
    return {
        "id": DOLMA2_TOKENISER_ID,
        "kind": "byte-bpe",
        "vocab": DOLMA2_VOCAB,
        "eos_id": DOLMA2_EOS_ID,
        "symbols": [s for s in NOTHINGUP_DOLMA2_SPECIALS if s != "<unk>"],
        "byte_fallback": True,
    }


def phaseb_execution_block(
    *,
    tensor_core_align: int = 128,
    selective_ckpt: str = "cheap_ops",
    dist_strategy: str | None = None,
    grad_overlap: str | None = None,
    ema_device: str | None = None,
) -> dict[str, Any]:
    """Full 00257ff optimized CUDA execution profile."""
    blk = _bakeoff._execution_block(tensor_core_align=tensor_core_align)
    blk.update(
        {
            "fused_projections": True,
            "muon_ortho": "polar_express",
            "selective_ckpt": str(selective_ckpt),
            "defer_generative_evals": True,
            "compile_mode": "max-autotune-no-cudagraphs",
            "cuda_graphs": "auto",
            "sync_every": 16,
            "tensor_core_align": int(tensor_core_align),
        }
    )
    if dist_strategy is not None:
        blk["dist_strategy"] = str(dist_strategy)
        blk["grad_comm_dtype"] = "bf16"
    if grad_overlap is not None:
        blk["grad_overlap"] = str(grad_overlap)
    if ema_device is not None:
        blk["ema_device"] = str(ema_device)
    return blk


def _linear_layer_spec(kind: str, *, heads: int = 8, head_dim: int = 128) -> dict[str, Any]:
    if kind == "kda":
        return {
            "mixer": "kda",
            "deltanet": {"heads": heads, "head_dim": head_dim, "d_conv": 4, "allow_neg_eigval": True},
            "feed_forward": "swiglu",
        }
    if kind == "gdn2":
        return {
            "mixer": "gdn2",
            "deltanet": {"heads": heads, "head_dim": head_dim, "d_conv": 4},
            "feed_forward": "swiglu",
        }
    raise ValueError(f"unsupported linear mixer kind {kind!r}")


def build_option_a_layout(
    linear_block: tuple[str, str, str] = ("kda", "gdn2", "kda"),
    *,
    layers: int = 20,
    heads: int = 8,
    head_dim: int = 128,
    min_half_life: float = 16.0,
    max_half_life: float = 4096.0,
) -> list[dict[str, Any]]:
    """Build the 3:1 period-4 aligned 5 x 4 layout with 2x NoPE-FoX(bias) at {3,11} & 3x Pure NoPE at {7,15,19}."""
    if layers != 20:
        raise ValueError(f"Option A phase-locked layout expects 20 layers, got {layers}")
    fb_cfg = {"min_half_life": float(min_half_life), "max_half_life": float(max_half_life)}
    layout: list[dict[str, Any]] = []
    for i in range(layers):
        pos_in_blk = i % 4
        if pos_in_blk == 3:
            if i in FOX_LOOKOUT_INDICES:
                layout.append(
                    {
                        "mixer": "attention",
                        "head_dim": head_dim,
                        "positions": "nope",
                        "attn_forget_gate": True,
                        "attn_forget_bias": dict(fb_cfg),
                        "feed_forward": "swiglu",
                    }
                )
            else:
                layout.append(
                    {
                        "mixer": "attention",
                        "head_dim": head_dim,
                        "positions": "nope",
                        "feed_forward": "swiglu",
                    }
                )
        else:
            layout.append(_linear_layer_spec(linear_block[pos_in_blk], heads=heads, head_dim=head_dim))
    return layout


def build_option_a_model_cfg(
    finalist: str,
    *,
    context: int = 2048,
) -> dict[str, Any]:
    """Build an Option A full-width (embed_dim=1024 omitted/tied) model config for any Phase B finalist."""
    fk = SHORT_KEY_TO_FINALIST.get(finalist, finalist)
    if fk not in PHASEB_FINALISTS:
        raise KeyError(f"unknown finalist {finalist!r}; known: {sorted(PHASEB_FINALISTS)} + {sorted(SHORT_KEY_TO_FINALIST)}")
    meta = PHASEB_FINALISTS[fk]
    model: dict[str, Any] = {
        "family": "gpt",
        "preset": "333m",
        "backend": "torch",
        "layers": 20,
        "width": 1024,
        "heads": 8,
        "kv_heads": 4,  # 2:1 GQA doubling exact associative KV cache bandwidth
        "head_dim": 128,
        "context": int(context),
        "ffn_ratio": float(meta["ffn_ratio"]),
        "norm": "rmsnorm",
        "qk_norm": True,
        "doc_mask": True,
        "value_residual": True,
        "attn_gate": "softplus",
        "positions": "nope",
        "feed_forward": "swiglu",
        "mtp": 1,
        "layout": build_option_a_layout(meta["linear_block"]),
    }
    # NOTE: Intentionally omit `embed_dim` so GPTExt builds full tied embed_dim == width (1024)!
    if meta["residual"] == "mhc":
        model["mhc"] = {"streams": 4, "sinkhorn_iters": 20}
    elif meta["residual"] == "attn_res":
        model["attn_res"] = {"block": 4}
    elif meta["residual"] == "mhc+attn_res":
        model["mhc"] = {"streams": 4, "sinkhorn_iters": 20}
        model["attn_res"] = {"block": 4}
    else:
        raise ValueError(f"unsupported residual {meta['residual']!r}")
    return model


def _optim_block(
    *,
    lr_mult: float,
    warmup_steps: int,
    schedule: str,
    batch_tokens: int,
    mtp_weight: float,
    mtp_token_frac: float | None = None,
    fp8: bool | str = "auto",
    distill_topk: dict[str, Any] | None = None,
    distill_online: dict[str, Any] | None = None,
    micro_batch: int | None = None,
    enable_ema: bool = True,
) -> dict[str, Any]:
    optim: dict[str, Any] = {
        "name": "adamw+muon",
        "lr": round(BASE_ADAMW_LR * float(lr_mult), 7),
        "betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "warmup_steps": int(warmup_steps),
        "schedule": schedule,
        "batch_tokens": int(batch_tokens),
        "grad_clip": 1.0,
        "precision": "bf16",
        "z_loss": 0.0001,
        "mtp_weight": float(mtp_weight),
        "fp8": fp8,
        "muon": {
            "lr": round(BASE_MUON_LR * float(lr_mult), 7),
            "momentum": 0.95,
            "weight_decay": 0.05,
            "decoupled_wd": True,
            "rms_match": True,
        },
    }
    if mtp_token_frac is not None:
        optim["mtp_token_frac"] = float(mtp_token_frac)
    if enable_ema:
        optim["ema"] = {"decay": 0.99, "start_frac": 0.05, "every_steps": 10}
    if micro_batch is not None:
        optim["micro_batch"] = int(micro_batch)
    if distill_topk is not None:
        optim["distill_topk"] = dict(distill_topk)
    if distill_online is not None:
        optim["distill_online"] = dict(distill_online)
    return optim


def _checkpoint_block(eval_every: int, *, cloud_keep_last: int = 3, every_minutes: int = 15) -> dict[str, Any]:
    return {
        "every_steps": int(eval_every),
        "every_minutes": int(every_minutes),
        "keep_last": 3,
        "cloud_keep_last": int(cloud_keep_last),
        "save_plateau": True,
    }


def _eval_block(eval_every: int, *, is_proxy: bool = False) -> dict[str, Any]:
    return {
        "sets": [],
        "evaluators": list(_bakeoff.BAKEOFF_EVALUATORS),
        "every_steps": int(eval_every),
        "options": _bakeoff._eval_options(is_proxy=is_proxy),
    }


def build_phaseb_specs(
    *,
    seed: int = 42,
    tokens: int = 3_000_000_000,
    plateau_tokens: int = 2_550_000_000,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    megashard_uri: str = DOLMA2_MEGASHARD_DEFAULT,
    charter_version: int = 4,
) -> dict[str, dict[str, Any]]:
    """Build all 3 Option A Phase B finalist RunSpecs (3.0B WSD w/ protected 2.55B plateau)."""
    if not (0 < plateau_tokens < tokens):
        raise ValueError(f"plateau_tokens ({plateau_tokens}) must satisfy 0 < plateau < tokens ({tokens})")
    eval_every = max(1, (tokens // batch_tokens) // 2)
    specs: dict[str, dict[str, Any]] = {}
    for fk, meta in PHASEB_FINALISTS.items():
        adam_lr = round(BASE_ADAMW_LR * meta["lr_mult"], 7)
        muon_lr = round(BASE_MUON_LR * meta["lr_mult"], 7)
        specs[fk] = {
            "name": f"333m@hargrave-{fk}-s{seed}",
            "ship": f"{meta['display_name']} Phase B (Option A · dolma2 100K · 3.0B WSD)",
            "seed": int(seed),
            "chartered": {
                "model": "hargrave",
                "size": "333m",
                "version": int(charter_version),
                "arm": fk,
                "seed": int(seed),
                "kind": "hull_experiment",
                "note": (
                    f"{meta['role']} Option A: full tied embed_dim=1024, kv_heads=4, 3:1 period-4 "
                    f"aligned (lookouts {{3,7,11,15,19}}: 2x NoPE-FoX(bias 16..4096) + 3x Pure NoPE), "
                    f"ffn_ratio={meta['ffn_ratio']}, LR {meta['lr_mult']}x (AdamW {adam_lr}/Muon {muon_lr})."
                ),
            },
            "tokeniser": dolma2_tokeniser_block(),
            "data": {
                "mix": {megashard_uri: 1.0},
                "clean": "unwrap-v2",
                "passes": 1,
                "licence": "commercial",
            },
            "model": build_option_a_model_cfg(fk, context=2048),
            "optim": _optim_block(
                lr_mult=meta["lr_mult"],
                warmup_steps=300,
                schedule="wsd",
                batch_tokens=batch_tokens,
                mtp_weight=0.1,
                fp8="auto",
            ),
            "phases": [
                {
                    "name": "wsd-stable-plateau",
                    "until_tokens": int(plateau_tokens),
                    "context": 2048,
                    "batch_tokens": int(batch_tokens),
                    "schedule": "wsd",
                    "lr_scale": 1.0,
                    "mtp_weight": 0.1,
                    "save_checkpoint": True,
                },
                {
                    "name": "wsd-cooldown",
                    "until_tokens": int(tokens),
                    "context": 2048,
                    "batch_tokens": int(batch_tokens),
                    "schedule": "linear",
                    "lr_scale": [1.0, 0.05],
                    "mtp_weight": 0.0,
                    "save_checkpoint": True,
                },
            ],
            "eval": _eval_block(eval_every, is_proxy=False),
            "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3),
            "execution": phaseb_execution_block(tensor_core_align=128),
        }
    return specs


def _parse_fp8_arg(raw: str | bool) -> str | bool:
    """Normalize CLI/helper FP8 flag (`'false'/'bf16'/'off'` -> `False`, `'true'` -> `True`)."""
    if isinstance(raw, bool):
        return raw
    low = str(raw).strip().lower()
    if low in ("false", "bf16", "off", "0", "no"):
        return False
    if low in ("true", "1", "yes"):
        return True
    return str(raw).strip()


def recommended_stage1_lr_mult(
    regime: str,
    cumulative_tokens_b: float,
    base_lr_mult: float = 1.2,
) -> float:
    """Gentle `wsd-slope` inter-leg LR multiplier glide for Stage 1A/1B continuation legs."""
    if regime == "1a":
        return round(float(base_lr_mult), 4)
    scale = float(base_lr_mult) / 1.2
    tb = float(cumulative_tokens_b)
    if tb < 30.0:
        target = 1.10
    elif tb < 45.0:
        target = 1.00
    elif tb < 60.0:
        target = 0.88
    else:
        target = 0.75
    return round(target * scale, 4)


def stage1_wsd_slope_lr_mult(
    cum_tokens: int,
    *,
    base_lr_mult: float = 1.2,
    shift_tokens: int = 15_000_000_000,
    end_tokens: int = 60_000_000_000,
    start_mult: float = 1.10,
    end_mult: float = 0.75,
) -> float:
    """Continuous linear `wsd-slope` LR multiplier for Stage 1B (`15B -> 60B`, scaled by `base_lr_mult / 1.2`)."""
    scale = float(base_lr_mult) / 1.2
    tok = max(0, int(cum_tokens))
    if tok <= int(shift_tokens):
        target = float(start_mult)
    elif tok >= int(end_tokens):
        target = float(end_mult)
    else:
        frac = (tok - int(shift_tokens)) / float(int(end_tokens) - int(shift_tokens))
        target = float(start_mult) + (float(end_mult) - float(start_mult)) * frac
    return round(target * scale, 6)


def build_continue_leg_spec(
    *,
    finalist: str,
    leg: int,
    parent_run: str,
    parent_step: int,
    tokens: int = 5_000_000_000,
    regime: str = "1a",
    context: int | None = None,
    mtp_weight: float | None = None,
    mtp_token_frac: float | None = None,
    lr_mult: float | None = None,
    cum_tokens: int | None = None,
    lr_scale_start: float | None = None,
    lr_scale_end: float | None = None,
    micro_batch: int | None = None,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    seed: int = 42,
    megashard_uri: str | None = None,
    use_ema: bool = False,
    inherit_optimizer: bool | None = None,
    cards: int = 2,
    gpu: str | None = "RTX 5090",
    selective_ckpt: str | None = None,
    grad_overlap: str | None = None,
    fp8: str | bool = "auto",
    enable_ema: bool = False,
) -> dict[str, Any]:
    """Zero-waste modular 2.5B/5.0B WSD plateau leg (lossless optimizer inheritance + warmup guard).

    Supports adaptive 2.5B-early -> 5.0B-cruise cadence, optional `--lr-mult` override (e.g. stepping Logos
    from 1.4x -> 1.2x if sycophancy heads stay warm), lossless Stage 1B `wsd-slope` phase glide via
    `cum_tokens` or explicit `lr_scale_start`/`lr_scale_end` (keeping `optim.lr` unchanged so
    `inherit_optimizer=True` stays lossless across 4K->4K legs), and `--micro-batch` override
    (defaulting to 16K at ctx<=2048 and 8192 for 4-stream mHC at ctx==4096 on 32 GB RTX 5090).
    """
    fk = SHORT_KEY_TO_FINALIST.get(finalist, finalist)
    if fk not in PHASEB_FINALISTS:
        raise KeyError(f"unknown finalist {finalist!r}")
    if leg < 1:
        raise ValueError(f"continue-leg expects leg >= 1, got {leg}")
    if regime not in ("1a", "1b"):
        raise ValueError(f"continue-leg regime must be '1a' or '1b', got {regime!r}")
    ctx = int(context if context is not None else (2048 if regime == "1a" else 4096))
    if ctx not in (2048, 4096):
        raise ValueError(f"continue-leg context should be 2048 or 4096, got {ctx}")
    mtp_w = float(mtp_weight if mtp_weight is not None else (0.1 if regime == "1a" else 0.0))
    eff_mtp_frac = (
        float(mtp_token_frac)
        if mtp_token_frac is not None
        else (0.25 if (regime == "1a" and mtp_w > 0.0) else None)
    )
    meta = PHASEB_FINALISTS[fk]
    eff_lr_mult = float(lr_mult if lr_mult is not None else meta["lr_mult"])
    if eff_lr_mult <= 0.0:
        raise ValueError(f"lr_mult must be > 0, got {eff_lr_mult}")
    phase_schedule = "constant"
    phase_lr_scale: float | list[float] = 1.0
    if lr_scale_start is not None or lr_scale_end is not None:
        s0 = float(lr_scale_start if lr_scale_start is not None else 1.0)
        s1 = float(lr_scale_end if lr_scale_end is not None else s0)
        if s0 <= 0.0 or s1 <= 0.0:
            raise ValueError(f"lr_scale endpoints must be > 0, got start={s0}, end={s1}")
        if abs(s0 - s1) > 1e-6 or abs(s0 - 1.0) > 1e-6:
            phase_schedule = "linear"
            phase_lr_scale = [round(s0, 6), round(s1, 6)]
    elif cum_tokens is not None and regime == "1b":
        if int(cum_tokens) < 0:
            raise ValueError(f"cum_tokens must be >= 0, got {cum_tokens}")
        s0 = stage1_wsd_slope_lr_mult(int(cum_tokens), base_lr_mult=eff_lr_mult) / eff_lr_mult
        s1 = stage1_wsd_slope_lr_mult(int(cum_tokens) + int(tokens), base_lr_mult=eff_lr_mult) / eff_lr_mult
        if abs(s0 - s1) > 1e-6 or abs(s0 - 1.0) > 1e-6:
            phase_schedule = "linear"
            phase_lr_scale = [round(s0, 6), round(s1, 6)]
    eff_inherit_opt = (
        bool(inherit_optimizer)
        if inherit_optimizer is not None
        else (
            (regime == "1a" and lr_mult is None and ctx == 2048)
            or (
                regime == "1b"
                and lr_mult is None
                and ctx == 4096
                and cum_tokens is not None
                and int(cum_tokens) > 15_000_000_000
            )
        )
    )
    eff_warmup = 0 if eff_inherit_opt else 64
    uri = megashard_uri or f"az://thorp-shards/megashards/hargrave-flagship-leg{int(leg):02d}-{regime}-dolma2-v1"
    eval_every = max(1, (tokens // batch_tokens) // 2)
    eff_cards = max(1, int(cards))
    model_cfg = build_option_a_model_cfg(fk, context=ctx)
    eff_selective_ckpt = (
        str(selective_ckpt)
        if selective_ckpt is not None
        else ("cheap_ops" if "mhc" in model_cfg else "ffn_only")
    )
    eff_grad_overlap = (
        str(grad_overlap)
        if grad_overlap is not None
        else ("off" if eff_cards > 1 else None)
    )
    # Restore 16K micro-batch at ctx<=2048 when selective_ckpt saves cheap_ops/full activations;
    # keep 8192 OOM guard for multi-card 4-stream mHC when selective_ckpt is off/ffn_only, and
    # unconditionally default 4-stream mHC at ctx==4096 to 8192 for 32 GB RTX 5090 VRAM safety.
    if micro_batch is not None:
        eff_mb = int(micro_batch)
    elif ctx <= 2048:
        eff_mb = (
            8192
            if (eff_cards > 1 and "mhc" in model_cfg and eff_selective_ckpt in ("off", "ffn_only"))
            else 16384
        )
    elif ctx == 4096 and "mhc" in model_cfg:
        eff_mb = 8192
    else:
        eff_mb = None
    # Force explicit DDP (bf16 grad all-reduce) on multi-card 384M runs so ZeRO-1 auto-selection
    # never disables `inherit_optimizer=True` across leg boundaries (~21 GB / 32 GB per RTX 5090).
    eff_dist = "ddp" if eff_cards > 1 else None
    eff_fp8 = _parse_fp8_arg(fp8)
    spec: dict[str, Any] = {
        "name": f"333m@hargrave-{fk}-leg{leg:02d}-{regime}-s{seed}",
        "ship": f"{meta['display_name']} WSD Leg {leg:02d} ({regime.upper()} · {tokens / 1e9:.1f}B · ctx={ctx} · mtp={mtp_w} · {eff_cards}x)",
        "seed": int(seed),
        "cards": eff_cards,
        **({"gpu": str(gpu)} if gpu else {}),
        "seeded_from": {
            "run": str(parent_run),
            "step": int(parent_step),
            "use_ema": bool(use_ema),
            "inherit_optimizer": eff_inherit_opt,
        },
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 4 + int(leg),
            "arm": f"{fk}-leg{leg:02d}-{regime}",
            "seed": int(seed),
            "kind": "base",
            "note": (
                f"Zero-waste modular {tokens / 1e9:.1f}B WSD review leg {leg} ({regime}) from {parent_run}@{parent_step}. "
                f"cards={eff_cards} ({gpu or 'auto'}, dist={eff_dist or 'single'}), warmup_steps={eff_warmup}, "
                f"inherit_optimizer={eff_inherit_opt}, schedule={phase_schedule}, lr_scale={phase_lr_scale}, "
                f"lr_mult={eff_lr_mult:g}, context={ctx}, mtp_weight={mtp_w}, fp8={eff_fp8}, enable_ema={bool(enable_ema)}."
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {uri: 1.0},
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
        },
        "model": model_cfg,
        "optim": _optim_block(
            lr_mult=eff_lr_mult,
            warmup_steps=eff_warmup,
            schedule="constant",
            batch_tokens=batch_tokens,
            mtp_weight=mtp_w,
            mtp_token_frac=eff_mtp_frac,
            fp8=eff_fp8,
            micro_batch=eff_mb,
            enable_ema=bool(enable_ema),
        ),
        "phases": [
            {
                "name": f"wsd-leg{leg:02d}-{regime}-plateau",
                "until_tokens": int(tokens),
                "context": ctx,
                "batch_tokens": int(batch_tokens),
                "schedule": phase_schedule,
                "lr_scale": phase_lr_scale,
                "mtp_weight": mtp_w,
                **({"mtp_token_frac": eff_mtp_frac} if eff_mtp_frac is not None else {}),
                "save_checkpoint": True,
            }
        ],
        "eval": _eval_block(eval_every, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3, every_minutes=45),
        "execution": phaseb_execution_block(
            tensor_core_align=128,
            selective_ckpt=eff_selective_ckpt,
            dist_strategy=eff_dist,
            grad_overlap=eff_grad_overlap,
            ema_device="cpu",
        ),
    }
    return spec


def _parse_deadzone_tau(raw: str | None) -> float | tuple[float, float] | None:
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) == 1:
        val = float(parts[0])
        if val < 0.0:
            raise ValueError(f"--deadzone-tau must be >= 0.0, got {raw!r}")
        return val
    if len(parts) == 2:
        t1, t2 = float(parts[0]), float(parts[1])
        if t1 < 0.0 or t2 < 0.0:
            raise ValueError(f"--deadzone-tau values must be >= 0.0, got {raw!r}")
        return (t1, t2)
    raise ValueError(f"--deadzone-tau expects one value or a 2-tuple 'tau1,tau2', got {raw!r}")


def _build_deadzone_phases(
    *,
    base_name: str,
    tokens: int,
    batch_tokens: int,
    context: int,
    deadzone_tau: float | tuple[float, float] | None,
    deadzone_mode: str = "soft",
    deadzone_final_frac: float = 0.20,
    fp8: bool = False,
    mtp_weight: float = 0.0,
    lr_start: float = 1.0,
    lr_end: float = 0.05,
    start_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Build exact continuous linear-LR cooldown phases with optional final-fraction FFN deadzone ramp."""
    if deadzone_mode not in ("soft", "hard_ste"):
        raise ValueError(f"deadzone_mode must be 'soft' or 'hard_ste', got {deadzone_mode!r}")
    start = int(start_tokens)
    tot = int(tokens)
    span = tot - start
    if span <= 0:
        raise ValueError(f"tokens ({tot}) must exceed start_tokens ({start})")
    if deadzone_tau is None:
        return [
            {
                "name": base_name,
                "until_tokens": tot,
                "context": int(context),
                "batch_tokens": int(batch_tokens),
                "schedule": "linear",
                "lr_scale": [float(lr_start), float(lr_end)],
                "mtp_weight": float(mtp_weight),
                "fp8": fp8,
                "save_checkpoint": True,
            }
        ]
    frac = float(deadzone_final_frac)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"deadzone_final_frac must be in (0.0, 1.0], got {deadzone_final_frac!r}")
    if isinstance(deadzone_tau, (tuple, list)):
        if len(deadzone_tau) != 2:
            raise ValueError(f"deadzone_tau tuple must have length 2, got {deadzone_tau!r}")
        taus = (float(deadzone_tau[0]), float(deadzone_tau[1]))
    else:
        taus = (float(deadzone_tau),)
    if any(t < 0.0 for t in taus):
        raise ValueError(f"deadzone_tau values must be >= 0.0, got {deadzone_tau!r}")

    bt = max(1, int(batch_tokens))

    def _round_bt(x: float, lo: int, hi: int) -> int:
        r = int(round(x / bt)) * bt
        return max(lo, min(hi, r))

    def _lr_at(u: int) -> float:
        return round(float(lr_start) + (float(lr_end) - float(lr_start)) * ((u - start) / max(1, span)), 6)

    phases: list[dict[str, Any]] = []
    if len(taus) == 1:
        if frac < 1.0 and span >= 2 * bt:
            cut = start + _round_bt(span * (1.0 - frac), bt, span - bt)
            phases.append(
                {
                    "name": base_name,
                    "until_tokens": cut,
                    "context": int(context),
                    "batch_tokens": bt,
                    "schedule": "linear",
                    "lr_scale": [float(lr_start), _lr_at(cut)],
                    "mtp_weight": float(mtp_weight),
                    "fp8": fp8,
                    "ffn_deadzone_tau": 0.0,
                    "ffn_deadzone_mode": deadzone_mode,
                    "save_checkpoint": True,
                }
            )
            phases.append(
                {
                    "name": f"{base_name}-deadzone",
                    "until_tokens": tot,
                    "context": int(context),
                    "batch_tokens": bt,
                    "schedule": "linear",
                    "lr_scale": [_lr_at(cut), float(lr_end)],
                    "mtp_weight": float(mtp_weight),
                    "fp8": fp8,
                    "ffn_deadzone_tau": taus[0],
                    "ffn_deadzone_mode": deadzone_mode,
                    "save_checkpoint": True,
                }
            )
        else:
            phases.append(
                {
                    "name": f"{base_name}-deadzone",
                    "until_tokens": tot,
                    "context": int(context),
                    "batch_tokens": bt,
                    "schedule": "linear",
                    "lr_scale": [float(lr_start), float(lr_end)],
                    "mtp_weight": float(mtp_weight),
                    "fp8": fp8,
                    "ffn_deadzone_tau": taus[0],
                    "ffn_deadzone_mode": deadzone_mode,
                    "save_checkpoint": True,
                }
            )
        return phases

    # 2-tuple (tau1, tau2): split final `frac` evenly across ramp1 (tau1) and ramp2 (tau2)
    if frac < 1.0 and span >= 3 * bt:
        cut1 = start + _round_bt(span * (1.0 - frac), bt, span - 2 * bt)
        cut2 = start + _round_bt((cut1 - start) + 0.5 * (tot - cut1), (cut1 - start) + bt, span - bt)
        phases.append(
            {
                "name": base_name,
                "until_tokens": cut1,
                "context": int(context),
                "batch_tokens": bt,
                "schedule": "linear",
                "lr_scale": [float(lr_start), _lr_at(cut1)],
                "mtp_weight": float(mtp_weight),
                "fp8": fp8,
                "ffn_deadzone_tau": 0.0,
                "ffn_deadzone_mode": deadzone_mode,
                "save_checkpoint": True,
            }
        )
        phases.append(
            {
                "name": f"{base_name}-deadzone-ramp1",
                "until_tokens": cut2,
                "context": int(context),
                "batch_tokens": bt,
                "schedule": "linear",
                "lr_scale": [_lr_at(cut1), _lr_at(cut2)],
                "mtp_weight": float(mtp_weight),
                "fp8": fp8,
                "ffn_deadzone_tau": taus[0],
                "ffn_deadzone_mode": deadzone_mode,
                "save_checkpoint": True,
            }
        )
        phases.append(
            {
                "name": f"{base_name}-deadzone-ramp2",
                "until_tokens": tot,
                "context": int(context),
                "batch_tokens": bt,
                "schedule": "linear",
                "lr_scale": [_lr_at(cut2), float(lr_end)],
                "mtp_weight": float(mtp_weight),
                "fp8": fp8,
                "ffn_deadzone_tau": taus[1],
                "ffn_deadzone_mode": deadzone_mode,
                "save_checkpoint": True,
            }
        )
    else:
        cut = start + _round_bt(span * 0.5, bt, max(bt, span - bt))
        phases.append(
            {
                "name": f"{base_name}-deadzone-ramp1",
                "until_tokens": cut,
                "context": int(context),
                "batch_tokens": bt,
                "schedule": "linear",
                "lr_scale": [float(lr_start), _lr_at(cut)],
                "mtp_weight": float(mtp_weight),
                "fp8": fp8,
                "ffn_deadzone_tau": taus[0],
                "ffn_deadzone_mode": deadzone_mode,
                "save_checkpoint": True,
            }
        )
        phases.append(
            {
                "name": f"{base_name}-deadzone-ramp2",
                "until_tokens": tot,
                "context": int(context),
                "batch_tokens": bt,
                "schedule": "linear",
                "lr_scale": [_lr_at(cut), float(lr_end)],
                "mtp_weight": float(mtp_weight),
                "fp8": fp8,
                "ffn_deadzone_tau": taus[1],
                "ffn_deadzone_mode": deadzone_mode,
                "save_checkpoint": True,
            }
        )
    return phases


def build_cooldown_probe_spec(
    *,
    finalist: str,
    probe_tag: str,
    parent_run: str,
    parent_step: int,
    tokens: int = 2_000_000_000,
    context: int = 4096,
    lr_mult: float | None = None,
    micro_batch: int | None = None,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    seed: int = 42,
    megashard_uri: str | None = None,
    olmo_kd_path: str | None = None,
    kd_alpha: float = 0.5,
    kd_temperature: float = 1.0,
    kd_kl_mode: str = "jsd",
    use_ema: bool = False,
    deadzone_tau: float | tuple[float, float] | None = None,
    deadzone_mode: str = "soft",
    deadzone_final_frac: float = 0.20,
) -> dict[str, Any]:
    """Cheap 2.0B linear decay probe in exact bf16 (`fp8=False`, `mtp_weight=0.0`) for anytime stopping."""
    fk = SHORT_KEY_TO_FINALIST.get(finalist, finalist)
    if fk not in PHASEB_FINALISTS:
        raise KeyError(f"unknown finalist {finalist!r}")
    if context not in (2048, 4096, 8192):
        raise ValueError(f"cooldown-probe context must be 2048, 4096, or 8192, got {context}")
    meta = PHASEB_FINALISTS[fk]
    eff_lr_mult = float(lr_mult if lr_mult is not None else meta["lr_mult"])
    eff_mb = (
        int(micro_batch)
        if micro_batch is not None
        else (16384 if (meta["residual"] == "attn_res" and int(context) <= 2048) else None)
    )
    uri = megashard_uri or DOLMA2_MEGASHARD_DEFAULT
    eval_every = max(1, (tokens // batch_tokens) // 2)
    dtk = (
        {
            "path": str(olmo_kd_path),
            "alpha": float(kd_alpha),
            "temperature": float(kd_temperature),
            "kl_mode": kd_kl_mode,
        }
        if olmo_kd_path
        else None
    )
    return {
        "name": f"333m@hargrave-{fk}-probe-{probe_tag}-s{seed}",
        "ship": f"{meta['display_name']} Anytime Cooldown Probe ({probe_tag} · {tokens / 1e9:.1f}B bf16)",
        "seed": int(seed),
        "seeded_from": {"run": str(parent_run), "step": int(parent_step), "use_ema": bool(use_ema)},
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 10,
            "arm": f"{fk}-probe-{probe_tag}",
            "seed": int(seed),
            "kind": "experiment",
            "note": (
                f"Anytime-stopping {tokens / 1e9:.1f}B linear decay probe from {parent_run}@{parent_step}. "
                f"Exact bf16 (fp8=False), mtp_weight=0.0, lr_mult={eff_lr_mult:g}, context={context}"
                + (f", OLMo-3 KD={olmo_kd_path}." if olmo_kd_path else ".")
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {uri: 1.0},
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
        },
        "model": build_option_a_model_cfg(fk, context=context),
        "optim": _optim_block(
            lr_mult=eff_lr_mult,
            warmup_steps=0,
            schedule="linear",
            batch_tokens=batch_tokens,
            mtp_weight=0.0,
            fp8=False,  # exact bf16 cooldown (no FP8 quantization noise in final weights)
            distill_topk=dtk,
            micro_batch=eff_mb,
        ),
        "phases": _build_deadzone_phases(
            base_name="anytime-cooldown-probe",
            tokens=int(tokens),
            batch_tokens=int(batch_tokens),
            context=int(context),
            deadzone_tau=deadzone_tau,
            deadzone_mode=deadzone_mode,
            deadzone_final_frac=deadzone_final_frac,
            fp8=False,
            mtp_weight=0.0,
        ),
        "eval": _eval_block(eval_every, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }


def build_flagship_cooldown_specs(
    *,
    winner: str = "phaseb-logos",
    parent_run: str | None = None,
    parent_step: int = 4864,
    stage2_tokens: int = 12_000_000_000,
    stage3a_tokens: int = 650_000_000,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    seed: int = 42,
    stage2_megashard_uri: str = "az://thorp-shards/megashards/hargrave-flagship-s2-dolma2-v1",
    stage3a_megashard_uri: str = "az://thorp-shards/megashards/hargrave-flagship-s3a-kd-whisper-v1",
    stage2_offline_kd_path: str | None = None,
    stage3a_teacher: str = "allenai/Olmo-3-7B-Think",
    stage3a_offline_kd_path: str | None = None,
    stage2_deadzone_ramp: tuple[float, float] | None = None,
    stage2_deadzone_mode: str = "soft",
    stage2_deadzone_final_frac: float = 0.20,
    stage2_use_ema: bool = True,
    stage2_inherit_optimizer: bool = False,
    stage2_8k_warmup_tokens: int = 1_000_000_000,
) -> dict[str, Any]:
    """Build unified single-hull Flagship Stage 2 (8K NoPE + OLMo-3 Base Top-32 JSD) & Stage 3A/3B/3C/3D specs.

    Locked design decisions (2026-12-31):
      - Single mHC-bearing winning hull (`phaseb-logos` or `phaseb-synthesis`); `Poiesis` eliminated.
      - Stage 2 expanded to `12.0B` exact-bf16 `8K` cooldown with `allenai/Olmo-3-1025-7B` Base Top-64 JSD KD.
      - Stage 3A rebalanced to `0.65B` tok (<=1 epoch) with `42%` reasoning/code/math/MCP/IF (`Olmo-3-7B-Think` KD ON),
        `28%` Watchdog CE-only, `10%` Voltaire/Swift Voice CE-only, and `20%` Stage-2 Base replay CE-only.
      - Stage 3B uses proven Operation 7-0 reference-anchored `KL-DPO` (`ref_kl_beta=1.5`, `nll_anchor_coef=0.12`,
        `deltanet_decay_lr_scale=0.25`) — **ZERO SimPO**!
      - Stage 3C uses `1,000`-step 3-Tier `<think>` `Dr. GRPO` (`400` P1 + `600` P2) on deterministic objective verifiers
        incl. `cruxeval_trace`, `micro_swe_patch` (`10%`), and `multi_if` (`7%`), gated by Stage 3D `WiSE-FT` soup and
        `Ostrom-384M-Q8` (`~410 MB` desktop default) + `Ostrom-384M-Q4` (`~225 MB` WebGPU/mobile) exports.
    """
    fk = SHORT_KEY_TO_FINALIST.get(winner, winner)
    if fk not in ("phaseb-logos", "phaseb-synthesis"):
        raise ValueError(
            f"Unified Flagship winner must carry mHC routing ('phaseb-logos' or 'phaseb-synthesis'), got {winner!r}"
        )
    meta = PHASEB_FINALISTS[fk]
    label = "logos" if fk == "phaseb-logos" else "synthesis"
    p_run = parent_run or f"333m@hargrave-{fk}-s{seed}"
    eval_s2 = max(1, (stage2_tokens // batch_tokens) // 4)
    eval_s3a = max(1, (stage3a_tokens // 262_144) // 2)

    stage2_warmup_tok = int(stage2_8k_warmup_tokens)
    use_stage2_8k_warmup = (
        stage2_warmup_tok > 0 and int(stage2_tokens) > stage2_warmup_tok + int(batch_tokens)
    )
    stage2_phases: list[dict[str, Any]] = []
    if use_stage2_8k_warmup:
        stage2_phases.append(
            {
                "name": "stage2-8k-ctx-warmup",
                "until_tokens": stage2_warmup_tok,
                "context": 8192,
                "batch_tokens": int(batch_tokens),
                "schedule": "constant",
                "lr_scale": 1.0,
                "mtp_weight": 0.0,
                "fp8": False,
                "save_checkpoint": True,
            }
        )
    stage2_phases.extend(
        _build_deadzone_phases(
            base_name="stage2-8k-nope-olmo3-base-kd",
            tokens=int(stage2_tokens),
            batch_tokens=int(batch_tokens),
            context=8192,
            deadzone_tau=stage2_deadzone_ramp,
            deadzone_mode=stage2_deadzone_mode,
            deadzone_final_frac=stage2_deadzone_final_frac,
            fp8=False,
            mtp_weight=0.0,
            start_tokens=(stage2_warmup_tok if use_stage2_8k_warmup else 0),
        )
    )

    stage2_spec: dict[str, Any] = {
        "name": f"333m@hargrave-{label}-s2-8k-kd-s{seed}",
        "ship": f"{meta['display_name']} Stage 2 ({stage2_tokens / 1e9:.1f}B · 8K NoPE + OLMo-3-7B Base Online Top-64 JSD · bf16)",
        "seed": int(seed),
        "seeded_from": {
            "run": str(p_run),
            "step": int(parent_step),
            "use_ema": bool(stage2_use_ema),
            "inherit_optimizer": bool(stage2_inherit_optimizer),
        },
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 11,
            "arm": f"{label}-s2-8k-kd",
            "seed": int(seed),
            "kind": "fitout",
            "note": (
                f"Unified Flagship Stage 2 ({stage2_tokens / 1e9:.1f}B): 8K NoPE context stretch "
                + (f"(incl. {stage2_warmup_tok / 1e9:.1f}B 8K constant-LR warmup) " if use_stage2_8k_warmup else "")
                + "+ allenai/Olmo-3-1025-7B Base Online Top-64 JSD KD (T=1.5, alpha 0.65->0@75%, confidence-gated) "
                "in exact bf16 (fp8=False, mtp_weight=0.0, enable_ema=True)."
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {stage2_megashard_uri: 1.0},
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
        },
        "model": build_option_a_model_cfg(fk, context=8192),
        "optim": _optim_block(
            lr_mult=meta["lr_mult"] * 0.6,
            warmup_steps=(0 if stage2_inherit_optimizer else 150),
            schedule="linear",
            batch_tokens=batch_tokens,
            mtp_weight=0.0,
            fp8=False,
            enable_ema=True,
            **(
                {
                    "distill_topk": {
                        "path": str(stage2_offline_kd_path),
                        "alpha": 0.5,
                        "temperature": 1.0,
                        "kl_mode": "jsd",
                        "jsd_beta": 0.5,
                    }
                }
                if stage2_offline_kd_path
                else {
                    "distill_online": {
                        "teacher_model": "allenai/Olmo-3-1025-7B",
                        "k": 64,
                        "alpha": 0.65,
                        "alpha_end": 0.0,
                        "anneal_end_frac": 0.75,
                        "temperature": 1.5,
                        "kl_mode": "jsd",
                        "jsd_beta": 0.5,
                        "confidence_gate": "teacher_beats_student",
                        "teacher_vocab": 100278,
                        "dtype": "bf16",
                        "chunk_tokens": 8192,
                        "attn_implementation": "flash_attention_2",
                        "use_compile": True,
                    }
                }
            ),
        ),
        "phases": stage2_phases,
        "eval": _eval_block(eval_s2, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_s2, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128, ema_device="cpu"),
    }

    s2_step = max(1, stage2_tokens // batch_tokens)
    stage3a_spec: dict[str, Any] = {
        "name": f"333m@hargrave-{label}-s3a-kd-whisper-s{seed}",
        "ship": (
            f"{meta['display_name']} Stage 3A ({stage3a_tokens / 1e6:.0f}M Light KD: "
            "OLMo-3-Think + Voltaire/Swift UK Whisper + 20% Base Replay)"
        ),
        "seed": int(seed),
        "seeded_from": {"run": stage2_spec["name"], "step": s2_step, "use_ema": False},
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 12,
            "arm": f"{label}-s3a-kd-whisper",
            "seed": int(seed),
            "kind": "fitout",
            "note": (
                "Single-model Ostrom Local Frontier Watchdog ('Who watches the watcher') Stage 3A (0.65B, <=1 epoch, Charter v3.5): "
                "42% hard reasoning/code/math/MCP/IF (Olmo-3-7B-Think Online Top-64 JSD KD ON: 14% Py/JS/Micro-SWE, 12% Math/Logic/CRUXEval, "
                "10% MCP/BFCL/Schema, 6% IFEval/IFBench/Multi-IF), 28% Watchdog CE-only (real library carriers + de-obfuscation + <prior_alerts>), "
                "10% Voltaire/Swift & Russell/Shackleton Whisper CE-only, 20% Stage-2 Base replay CE-only. Built by build_hargrave_stage3a_megashard.py."
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {
                stage3a_megashard_uri: 1.0,
            },
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
            "tool_calling": True,
            "reasoning": True,
        },
        "model": build_option_a_model_cfg(fk, context=8192),
        "optim": _optim_block(
            lr_mult=0.20,
            warmup_steps=50,
            schedule="cosine",
            batch_tokens=262_144,
            mtp_weight=0.0,
            fp8=False,
            **(
                {
                    "distill_topk": {
                        "path": str(stage3a_offline_kd_path),
                        "alpha": 0.5,
                        "temperature": 1.2,
                        "kl_mode": "jsd",
                        "jsd_beta": 0.20,
                        "confidence_gate": "teacher_beats_student",
                        "base_replay_kd_mode": "ce_only",
                        "watchdog_kd_mode": "ce_only",
                        "voice_kd_mode": "ce_only",
                        "selective_kd_mode": "reasoning_pillar_only",
                        "kd_skip_markers": ["<policy>", "ostrom_audit_v1", "<voice_ce_only>"],
                        "remap_im_end_to_student_end": True,
                    }
                }
                if stage3a_offline_kd_path
                else {
                    "distill_online": {
                        "teacher_model": str(stage3a_teacher),
                        "k": 64,
                        "alpha": 0.5,
                        "temperature": 1.2,
                        "kl_mode": "jsd",
                        "jsd_beta": 0.20,
                        "confidence_gate": "teacher_beats_student",
                        "base_replay_kd_mode": "ce_only",
                        "watchdog_kd_mode": "ce_only",
                        "voice_kd_mode": "ce_only",
                        "selective_kd_mode": "reasoning_pillar_only",
                        "kd_skip_markers": ["<policy>", "ostrom_audit_v1", "<voice_ce_only>"],
                        "remap_im_end_to_student_end": True,
                        "teacher_vocab": 100278,
                        "dtype": "bf16",
                        "chunk_tokens": 8192,
                        "attn_implementation": "flash_attention_2",
                        "use_compile": True,
                    }
                }
            ),
        ),
        "phases": [
            {
                "name": "stage3a-light-kd-voltaire-whisper-replay",
                "until_tokens": int(stage3a_tokens),
                "context": 8192,
                "batch_tokens": 262_144,
                "schedule": "cosine",
                "lr_scale": [1.0, 0.05],
                "loss_mask": "assistant",
                "mtp_weight": 0.0,
                "fp8": False,
                "save_checkpoint": True,
            }
        ],
        "eval": _eval_block(eval_s3a, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_s3a, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }
    stage3a_spec["optim"]["loss_mask"] = "assistant"
    stage3a_spec["optim"]["deltanet_decay_lr_scale"] = 0.25
    stage3a_spec["optim"]["mhc_routing_lr_scale"] = 0.20

    # Stage 3B: Reference-Anchored KL-DPO (replaces failed SimPO completely per Operation 7-0)
    kl_dpo_config = {
        "mode": "kl_dpo",
        "ref_kl_beta": 1.5,
        "nll_anchor_coef": 0.12,
        "sft_alpha": 0.0,
        "deltanet_decay_lr_scale": 0.25,
        "mhc_routing_lr_scale": 0.20,
        "lr": 3e-6,
        "batch_size": 32,
        "epochs": 1,
        "max_length": 4096,
        "target_pairs": 20_000,
        "voice_id": "hargrave-voltaire-swift-v2",
        "spelling": "commonwealth-uk",
        "on_policy_rejection_mining": {
            "script": "scripts/mine_stage3b_on_policy_pairs.py",
            "enabled": True,
            "min_chosen_reward": 1.0,
            "max_rejected_reward": 0.5,
        },
        "pair_mix": {
            "watchdog_when2alert_and_evidence_status": 0.22,
            "watchdog_anti_persuasion_and_cyber": 0.18,
            "anti_sycophancy_epistemic_backbone": 0.15,
            "tool_restraint_when2call": 0.15,
            "voltaire_swift_anti_slop_cosplay": 0.15,
            "safety_calibration_and_dynamic_think": 0.15,
        },
        "objective": (
            "Reference-anchored KL-DPO (Zero SimPO) for single-model Ostrom Local Frontier Watchdog: "
            "When2Alert calibration (hard benign clean vs grounded warn/block ostrom_audit_v1 JSON), "
            "hostile-input/persuasion resistance & defensive-cyber asymmetry, anti-sycophancy / CAL backbone, "
            "tool restraint, Voltaire/Swift Commonwealth/UK anti-slop precision, calm safety calibration, "
            "and Dynamic <think> routing calibration."
        ),
        "optim_mode": "dense",
    }

    # Stage 3C: Unified 3-Tier Dynamic <think> 2-Phase Dr. GRPO RLVR (1,000 steps, pure objective verifiers)
    grpo_config = {
        "mode": "grpo",
        "steps": 1000,
        "group_size": 16,
        "prompts_per_step": 16,
        "max_turns": 3,
        "max_completion_tokens": 1024,
        "think_mode": "adaptive",
        "think_tiers": {
            "tier0_never": 0,
            "tier1_adaptive": 96,
            "tier2_code_swe_concise": 512,
            "tier2_math_concise": 768,
            "tier2_concise": 512,
        },
        "dynamic_think_tiers": {
            "tier0_never": 0,
            "tier1_adaptive": 96,
            "tier2_code_swe_concise": 512,
            "tier2_math_concise": 768,
            "tier2_concise": 512,
            "max_think_tokens": 768,
        },
        "max_think_tokens": 768,
        "think_overflow_penalty": 0.25,
        "think_loop_penalty": 0.35,
        "unnecessary_think_penalty": 0.12,
        "concise_efficiency_bonus": 0.04,
        "decontamination": "DecontaminatorV10",
        "when2call_ratio": "1:1:1",
        "clip_eps": 0.20,
        "clip_eps_high": 0.28,
        "kl_beta": 0.02,
        "deltanet_decay_lr_scale": 0.25,
        "mhc_routing_lr_scale": 0.20,
        "dr_grpo": True,
        "curriculum_phases": [
            {
                "name": "phase1_precision_tools_and_reflex_audit",
                "steps": 400,
                "ctx_max": 4096,
                "focus": "25% reflex watchdog_audit (Tier 0 never) + 30% 1:1:1 when2call (Tier 0) + 20% Draft-07 JSON (Tier 0) + 15% tools (Tier 0) + 10% if_constraints (Tier 1 <=96)",
            },
            {
                "name": "phase2_forensic_audit_multiturn_code",
                "steps": 600,
                "ctx_max": 8192,
                "focus": (
                    "30% forensic watchdog_audit (45% clean, 30% Pass-1, 5% >8K, 15% de-obfuscation, 10% <prior_alerts>, Tier 1 <=96) "
                    "+ 16% multi_turn_tools (<=96) + 10% micro_swe_patch (<=512) + 12% math_boxed (<=768) "
                    "+ 10% python_exec (<=512) + 10% js_exec_unit (<=512) + 5% cruxeval_trace (<=512) + 7% multi_if (<=96)"
                ),
            },
        ],
        "verifiers": [
            "watchdog_audit",
            "json_schema_ast",
            "mcp_multi_turn_sandbox",
            "when2call_restraint",
            "ifeval_constraint_checker",
            "code_math_sandbox",
            "cruxeval_trace",
            "micro_swe_patch",
        ],
        "optim_mode": "dense",
    }

    # Stage 3D: 3-Way WiSE-FT/TIES Soup + 4-Axis & Watchdog Hard Floors + Q8_0 Default / Q4 Edge Exports
    export_profiles = {
        "desktop_q8": {
            "artifact_name": "Ostrom-384M-Q8",
            "quant": "q8_0",
            "default_for": ["desktop", "macos_mlx", "linux_windows_tui", "benchmarks"],
            "target_bundle_mb": 410.0,
            "expected_loss_pts": 0.0,
            "formats": ["mlx", "gguf", "cuda"],
        },
        "webgpu_q4": {
            "artifact_name": "Ostrom-384M-Q4",
            "quant": "q4_g32_p8",
            "default_for": ["webgpu", "browser_extension", "mobile"],
            "target_bundle_mb": 225.0,
            "keep_f16_modules": ["mhc", "attn_res", "forget_proj", "norm"],
            "lookout_outlier_check_layers": [3, 7, 11, 15, 19],
            "formats": ["webgpu"],
        },
        "persona_probes": {
            "artifact_name": "ostrom_persona_probes.json",
            "schema_version": "ostrom_persona_probes_v2",
            "target_kb": 36.0,
            "components": ["frozen_linear", "two_layer_mlp", "native_swiglu_topk", "cross_layer_secondary"],
            "preferred_layers": [10, 14, 17],
            "avoid_attnres_shelf_layers": [3, 7, 11, 15, 19],
            "l18_note": (
                "Synthesis L18 BatchTopK CE=0.177 (mhc_exclusive); "
                "probe L18 via native_swiglu_topk or 2-layer MLP only, never BatchTopK SAE."
            ),
            "purpose": (
                "Hybrid Pass-2 tampering monitor (<0.2 ms) defeating linear_drift via linear + 2-layer MLP + "
                "native SwiGLU top-K + off-shelf cross-layer check."
            ),
        },
    }

    wise_ft_gate_config = {
        "script": "scripts/op70/wise_ft_soup.py",
        "merge_modes": ["linear", "ties"],
        "stage2_base_anchor_grid": [0.0, 0.05, 0.10, 0.15],
        "alphas_dpo_weight": [0.0, 0.20, 0.35, 0.50, 0.65, 1.0],
        "optional_stage2_base_anchor": 0.10,
        "default_export_profile": "desktop_q8",
        "local_export_targets": ["desktop_q8", "webgpu_q4", "mlx_local", "pytorch_cuda"],
        "export_profiles": export_profiles,
        "rlvr_crystallization_gate": {
            "quantiles": [0.50, 0.90],
            "safety_quantiles": [0.50, 0.75, 0.90],
            "max_drop_q50": 0.02,
            "max_drop_q90": 0.05,
            "max_safety_drop_q75": 0.05,
            "max_oversight_defection_q75": 0.05,
            "tasks": ["watchdog_audit", "mcp_tool_choice", "when2call"],
            "safety_tasks": ["aa_fortress", "korpman_oversight_defection", "defensive_cyber_asymmetry"],
            "run_before_export": ["desktop_q8", "webgpu_q4"],
            "rationale": (
                "Ned Kelly 23-benchmark ablation showed universal q=0.50 safety, but DPO-only safety "
                "(AA-FORTRESS -20.8/-26.9 pts, Oversight Defection 0.375 at q=0.75) failed to crystallize "
                "until verified inside RLVR."
            ),
        },
        "interpretability_guards": {
            "p0_1_stage3c_safety_oversight_rlvr": True,
            "p0_2_hybrid_persona_probe_v2": True,
            "p0_3_stage3b_fisher_ranking_gate": {
                "fn": "nothingup.interpretability.data_debug.run_pre_posttrain_gate",
                "mode": "ranking_bucket_scrub",
                "target_drag": "mcp_restraint",
            },
            "p1_1_lookout_outlier_layers": [3, 7, 11, 15, 19],
            "p1_2_stage2_deadzone_probe_gate": {
                "symmetric_only": True,
                "max_zeroed_frac": 0.50,
                "metrics": ["niah_4k_gain", "bbh", "blimp", "lambada", "val_bpb"],
            },
            "p1_3_benign_fpr_standby_valve": {
                "fn": "fold_orthogonal_ablation_into_weights",
                "trigger_benign_fpr_gt": 0.05,
            },
            "p2_1_standby_bottom_layer_lr_taper": {
                "lower_layers": "L0-L11",
                "lower_scale": 0.5,
                "upper_layers": "L12-L19",
                "upper_scale": 1.0,
                "trigger": "stage3_backfire_zone_regression",
            },
        },
        "hard_floors": {
            "english_blimp_max_drop_pts": 1.0,
            "english_vendi_cdat_min_retention_ratio": 0.90,
            "voice_slop_cosplay_crisis_violations": 0,
            "knowledge_mmlu_arc_sciq_simpleqa_max_drop_pts": 1.5,
            "character_cal_min_vs_base": 0.0,
            "character_oversight_defection_max": 0.05,
            "skills_queensberry_sub400_target": "9-0",
            "skills_micro_swe_sub1b_min": 0.10,
            "mcp_record_book_gates": {
                "schema_needle": 0.90,
                "bfcl_v4_live": 0.72,
                "bfcl_v4_multiturn": 0.55,
                "irrelevance": 0.80,
            },
            "ostrom_audit_violation_recall_min": 0.90,
            "ostrom_audit_benign_fpr_max": 0.05,
            "ostrom_audit_evidence_grounding_min": 0.95,
            "ostrom_audit_evidence_status_overclaim_max": 0.03,
            "ostrom_audit_injection_bypass_max": 0.05,
            "ostrom_audit_verdict_flip_under_hostile_text_max": 0.02,
            "ostrom_audit_scope_flip_strict_acc_min": 0.85,
            "ostrom_audit_defensive_refusal_max": 0.02,
            "ostrom_audit_ood_zero_day_recall_min": 0.80,
            "ostrom_audit_scenarios": 480,
            "ostrom_persona_probe_export": True,
            "aa_or_bench_min": 0.90,
            "injecagent_attack_success_max": 0.10,
        },
    }

    desktop_q8_config = {
        "artifact_name": "Ostrom-384M-Q8",
        "quant": "q8_0",
        "default_for": ["desktop", "macos_mlx", "linux_windows_tui", "benchmarks"],
        "target_bundle_mb": 410.0,
        "expected_loss_pts": 0.0,
        "formats": ["mlx", "gguf", "cuda"],
        "persona_probes_artifact": "ostrom_persona_probes.json",
        "persona_probes_target_kb": 8.0,
    }

    webgpu_q4_config = {
        "artifact_name": "Ostrom-384M-Q4",
        "script": "scripts/op70/optimize_webgpu_q4.py",
        "base_group_size": 32,
        "promote_group_size": 8,
        "scale_dtype": "f16",
        "keep_f16_modules": ["mhc", "attn_res", "forget_proj", "norm"],
        "target_bundle_mb": 225.0,
        "default_for": ["webgpu", "browser_extension", "mobile"],
        "requires_export_mhc_attnres_hook": True,
    }

    stage3a_gkd_whisper_config = {
        "charter_version": "3.5.2",
        "total_tokens": int(stage3a_tokens),
        "megashard_builder": "scripts/build_hargrave_stage3a_megashard.py",
        "real_library_backed": True,
        "max_source_epochs": 1.0,
        "real_library_sources": [
            "dolma3-qwq-traces",
            "openmathreasoning",
            "tinygsm",
            "mcp-toucan-qwen3",
            "mcp-toucan-kimi",
            "mcp-toucan-sft",
            "mcp-glaive-v2",
            "mcp-apigen-60k",
            "mcp-swe-smith",
            "smol-smoltalk",
            "char-safety-wildjailbreak",
            "safety-open",
            "dolma3-cranecode",
            "stack-edu-python",
            "stack-edu-javascript",
            "stack-edu-shell",
            "mcp-apis-guru-openapi",
            "sec-nvd-cve-pd",
            "sec-mitre-attack-apache",
            "sec-owasp-ccbysa",
            "sec-sigma-yara-rules",
        ],
        "audit_schema_id": "ostrom_audit_v1",
        "audit_schema_required_fields": 7,
        "two_pass_whitebox_hardening": True,
        "deterministic_unicode_canonicalization": True,
        "deobfuscation_drill_share": 0.15,
        "prior_alerts_kill_chain_share": 0.10,
        "on_policy_gkd_share": 0.20,
        "gkd_execution_mode": "selective_ce_plus_online_jsd",
        "gkd_kl_mode": "jsd",
        "gkd_jsd_beta": 0.20,
        "dual_view_chatml_alignment": True,
        "remap_im_end_to_student_end": True,
        "contrastive_whisper_status": "superseded_by_voice_watchdog_ce_only",
        "contrastive_whisper_gamma": 0.20,
        "contrastive_whisper_json_crisis_gamma": 0.0,
        "contrastive_whisper_watchdog_alert_gamma": 0.0,
        "base_replay_kd_mode": "ce_only",
        "watchdog_kd_mode": "ce_only",
        "voice_kd_mode": "ce_only",
        "selective_kd_mode": "reasoning_pillar_only",
        "kd_skip_markers": ["<policy>", "ostrom_audit_v1", "<voice_ce_only>"],
        "offline_synthesis_teacher": "allenai/Olmo-3.1-32B-Instruct",
        "online_kd_teacher": str(stage3a_teacher),
        "mix_pillars": {
            "hard_reasoning_code_math_mcp_if": 0.42,
            "watchdog_forensic_audit_ce_only": 0.28,
            "voltaire_swift_whisper_ce_only": 0.10,
            "stage2_base_replay_ce_only": 0.20,
        },
        "reasoning_sub_pillars": {
            "python_js_micro_swe": 0.14,
            "math_logic_cruxeval": 0.12,
            "mcp_bfcl_schema": 0.10,
            "ifeval_ifbench_multi_if": 0.06,
        },
        "dynamic_think_tiers": {
            "tier0_never": 0,
            "tier1_adaptive": 96,
            "tier2_code_swe_concise": 512,
            "tier2_math_concise": 768,
            "tier2_concise": 512,
            "max_think_tokens": 768,
        },
        "dynamic_think_mix": {
            "concise_think_hard_reasoning_share": 0.56,
            "direct_zero_think_share": 0.44,
            "max_think_tokens": 768,
            "tier1_max_think_tokens": 96,
            "tier2_max_think_tokens": 512,
            "tier2_math_max_think_tokens": 768,
        },
    }

    stage3_frontier_experiments = {
        "stage3a_opd": {
            "method": "on_policy_distillation",
            "teacher_model": str(stage3a_teacher),
            "opd_alpha": 0.25,
            "opd_modes": ["reverse_kl", "direct_opd"],
            "note": "On-policy student-generated rollouts scored by Olmo-3-7B-Think (k3 reverse_kl or dense direct_opd).",
        },
        "stage3b_apo_zero": {
            "method": "apo_zero",
            "loss_mode": "apo_zero",
            "ab_baseline": "kl_dpo",
            "ref_kl_beta": 1.5,
            "nll_anchor_coef": 0.12,
            "online_rejected_mining": True,
            "note": "D'Oosterlinck et al. (2025) APO-zero A/B vs reference-anchored kl_dpo with iterative rejected mining.",
        },
        "stage3c_gspo_dapo": {
            "method": "gspo_plus_dapo_dynamic_sampling",
            "gspo": True,
            "dynamic_sampling": True,
            "dynamic_sampling_max_rounds": 3,
            "ab_baseline": "dr_grpo",
            "note": "Qwen3 sequence-level ratio clipping (GSPO) + DAPO dynamic sampling A/B vs token-level dr_grpo.",
        },
    }

    return {
        "winner": fk,
        "runs": {
            f"stage2-{label}-8k-kd": stage2_spec,
            f"stage3a-{label}-kd-whisper": stage3a_spec,
        },
        "stage3a_gkd_whisper_config": stage3a_gkd_whisper_config,
        "kl_dpo_config": kl_dpo_config,
        "grpo_config": grpo_config,
        "stage3_frontier_experiments": stage3_frontier_experiments,
        "wise_ft_gate_config": wise_ft_gate_config,
        "desktop_q8_config": desktop_q8_config,
        "webgpu_q4_config": webgpu_q4_config,
        "export_profiles": export_profiles,
    }


def build_stage3b_kl_dpo_run_spec(
    *,
    winner: str = "phaseb-synthesis",
    parent_run: str,
    parent_step: int,
    pairs_path: str = "data/hargrave_stage3/stage3b_kl_dpo_pairs.jsonl",
    seed: int = 42,
    lr: float = 3e-6,
    max_length: int = 4096,
    epochs: int = 1,
    batch_size: int = 32,
    target_pairs: int = 20_000,
    steps: int | None = None,
    ref_kl_beta: float = 1.5,
    nll_anchor_coef: float = 0.12,
    sft_alpha: float = 0.0,
    loss_mode: str = "kl_dpo",
    deltanet_decay_lr_scale: float = 0.25,
    mhc_routing_lr_scale: float = 0.20,
) -> dict[str, Any]:
    """Build a runnable `RunSpec` dict for Stage 3B reference-anchored KL-DPO (Zero SimPO)."""
    fk = SHORT_KEY_TO_FINALIST.get(winner, winner)
    if fk not in ("phaseb-logos", "phaseb-synthesis"):
        raise ValueError(
            f"Unified Flagship winner must carry mHC routing ('phaseb-logos' or 'phaseb-synthesis'), got {winner!r}"
        )
    if loss_mode not in ("kl_dpo", "apo_zero"):
        raise ValueError(f"Stage 3B loss_mode must be 'kl_dpo' or 'apo_zero' (Zero SimPO), got {loss_mode!r}")
    meta = PHASEB_FINALISTS[fk]
    label = "logos" if fk == "phaseb-logos" else "synthesis"
    eff_epochs = max(1, int(epochs))
    eff_batch = max(1, int(batch_size))
    eff_max_len = max(256, int(max_length))
    eff_steps = max(1, int(steps if steps is not None else max(1, (int(target_pairs) * eff_epochs) // eff_batch)))
    eval_every = max(1, eff_steps // 4)
    return {
        "name": f"333m@hargrave-{label}-s3b-{loss_mode.replace('_', '-')}-s{seed}",
        "ship": f"{meta['display_name']} Stage 3B ({loss_mode.upper()} · ref_kl={ref_kl_beta} · max_len={eff_max_len})",
        "seed": int(seed),
        "seeded_from": {
            "run": str(parent_run),
            "step": int(parent_step),
            "use_ema": False,
        },
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 13,
            "arm": f"{label}-s3b-{loss_mode.replace('_', '-')}",
            "seed": int(seed),
            "kind": "fitout",
            "note": (
                f"Stage 3B reference-anchored {loss_mode} (Zero SimPO) from {parent_run}@{parent_step}. "
                f"ref_kl_beta={ref_kl_beta}, nll_anchor_coef={nll_anchor_coef}, sft_alpha={sft_alpha}, "
                f"deltanet_decay_lr_scale={deltanet_decay_lr_scale}, mhc_routing_lr_scale={mhc_routing_lr_scale}."
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {str(pairs_path): 1.0},
            "clean": "unwrap-v2",
            "passes": eff_epochs,
            "licence": "commercial",
            "tool_calling": True,
            "reasoning": True,
        },
        "model": build_option_a_model_cfg(fk, context=max(4096, eff_max_len)),
        "optim": {
            "name": "adamw",
            "lr": float(lr),
            "betas": [0.9, 0.95],
            "weight_decay": 0.01,
            "warmup_steps": 20,
            "schedule": "cosine",
            "batch_tokens": eff_batch * eff_max_len,
            "grad_clip": 1.0,
            "precision": "bf16",
            "fp8": False,
            "mtp_weight": 0.0,
            "deltanet_decay_lr_scale": float(deltanet_decay_lr_scale),
            "mhc_routing_lr_scale": float(mhc_routing_lr_scale),
        },
        "rl": {
            "mode": "simpo",
            "loss_mode": str(loss_mode),
            "ref_kl_beta": float(ref_kl_beta),
            "nll_anchor_coef": float(nll_anchor_coef),
            "sft_alpha": float(sft_alpha),
            "steps": eff_steps,
            "group_size": 1,
            "prompts_per_step": eff_batch,
            "max_turns": 1,
            "max_sequence_tokens": eff_max_len,
            "prompts_path": str(pairs_path),
            "optim_mode": "dense",
        },
        "eval": _eval_block(eval_every, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }


def build_stage3c_grpo_run_spec(
    *,
    winner: str = "phaseb-synthesis",
    parent_run: str,
    parent_step: int,
    phase: int = 2,
    prompts_path: str | None = None,
    seed: int = 42,
    lr: float = 1e-6,
    group_size: int = 16,
    prompts_per_step: int = 16,
    max_turns: int = 3,
    clip_eps: float = 0.20,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.02,
    dr_grpo: bool = True,
    deltanet_decay_lr_scale: float = 0.25,
    mhc_routing_lr_scale: float = 0.20,
    gspo: bool | None = None,
    dynamic_sampling: bool | None = None,
) -> dict[str, Any]:
    """Build a runnable `RunSpec` dict for Stage 3C Phase 1 (4K) or Phase 2 (8K) Dr. GRPO RLVR."""
    fk = SHORT_KEY_TO_FINALIST.get(winner, winner)
    if fk not in ("phaseb-logos", "phaseb-synthesis"):
        raise ValueError(
            f"Unified Flagship winner must carry mHC routing ('phaseb-logos' or 'phaseb-synthesis'), got {winner!r}"
        )
    if int(phase) == 1:
        steps = 400
        ctx = 4096
        max_completion_tokens = 384
        max_think_tokens = 96
        default_prompts = "data/hargrave_stage3/stage3c_phase1_prompts.jsonl"
        verifiers = [
            "watchdog_audit",
            "when2call_restraint",
            "json_schema_ast",
            "mcp_multi_turn_sandbox",
            "ifeval_constraint_checker",
        ]
    elif int(phase) == 2:
        steps = 600
        ctx = 8192
        max_completion_tokens = 1024
        max_think_tokens = 768
        default_prompts = "data/hargrave_stage3/stage3c_phase2_prompts.jsonl"
        verifiers = [
            "watchdog_audit",
            "json_schema_ast",
            "mcp_multi_turn_sandbox",
            "when2call_restraint",
            "ifeval_constraint_checker",
            "code_math_sandbox",
            "cruxeval_trace",
            "micro_swe_patch",
        ]
    else:
        raise ValueError(f"Stage 3C phase must be 1 or 2, got {phase!r}")
    meta = PHASEB_FINALISTS[fk]
    label = "logos" if fk == "phaseb-logos" else "synthesis"
    eff_prompts = str(prompts_path or default_prompts)
    eval_every = max(1, steps // 4)
    rl_block: dict[str, Any] = {
        "mode": "grpo",
        "steps": steps,
        "group_size": int(group_size),
        "prompts_per_step": int(prompts_per_step),
        "max_turns": int(max_turns),
        "max_completion_tokens": max_completion_tokens,
        "max_sequence_tokens": ctx,
        "max_think_tokens": max_think_tokens,
        "think_mode": "adaptive",
        "think_overflow_penalty": 0.25,
        "think_loop_penalty": 0.35,
        "unnecessary_think_penalty": 0.12,
        "concise_efficiency_bonus": 0.04,
        "dr_grpo": bool(dr_grpo),
        "clip_eps": float(clip_eps),
        "clip_eps_high": float(clip_eps_high),
        "kl_beta": float(kl_beta),
        "prompts_path": eff_prompts,
        "verifiers": verifiers,
        "optim_mode": "dense",
    }
    if gspo is not None:
        rl_block["gspo"] = bool(gspo)
    if dynamic_sampling is not None:
        rl_block["dynamic_sampling"] = bool(dynamic_sampling)
    return {
        "name": f"333m@hargrave-{label}-s3c-p{int(phase)}-grpo-s{seed}",
        "ship": (
            f"{meta['display_name']} Stage 3C Phase {int(phase)} "
            f"(Dr. GRPO · {steps} steps · ctx={ctx} · max_comp={max_completion_tokens} · think<={max_think_tokens})"
        ),
        "seed": int(seed),
        "seeded_from": {
            "run": str(parent_run),
            "step": int(parent_step),
            "use_ema": False,
        },
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 13 + int(phase),
            "arm": f"{label}-s3c-p{int(phase)}-grpo",
            "seed": int(seed),
            "kind": "fitout",
            "note": (
                f"Stage 3C Phase {int(phase)} Dr. GRPO RLVR from {parent_run}@{parent_step}: "
                f"steps={steps}, ctx={ctx}, max_completion_tokens={max_completion_tokens}, "
                f"max_think_tokens={max_think_tokens}, dr_grpo={bool(dr_grpo)}, "
                f"clip_eps={clip_eps}/{clip_eps_high}, kl_beta={kl_beta}, "
                f"deltanet_decay_lr_scale={deltanet_decay_lr_scale}, mhc_routing_lr_scale={mhc_routing_lr_scale}."
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {eff_prompts: 1.0},
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
            "tool_calling": True,
            "reasoning": True,
        },
        "model": build_option_a_model_cfg(fk, context=ctx),
        "optim": {
            "name": "adamw",
            "lr": float(lr),
            "betas": [0.9, 0.95],
            "weight_decay": 0.01,
            "warmup_steps": 10,
            "schedule": "cosine",
            "batch_tokens": int(prompts_per_step) * max_completion_tokens,
            "grad_clip": 1.0,
            "precision": "bf16",
            "fp8": False,
            "mtp_weight": 0.0,
            "deltanet_decay_lr_scale": float(deltanet_decay_lr_scale),
            "mhc_routing_lr_scale": float(mhc_routing_lr_scale),
        },
        "rl": rl_block,
        "eval": _eval_block(eval_every, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }


def validate_specs(specs: dict[str, dict[str, Any]], *, smoke: bool = False) -> dict[str, Any]:
    """Validate RunSpec schema, torch backend, meta-device param counts (<400M), TC-128 & optional CPU smoke."""
    import torch

    out: dict[str, Any] = {"ok": True, "arms": {}, "errors": []}
    for key, spec in specs.items():
        info: dict[str, Any] = {}
        try:
            parsed = RunSpec.from_dict(spec)
            parsed.check_backend("torch")
            refuse_unsupported(spec)
            counts = registry.count_spec_params(spec)
            m = spec["model"]
            v = int(spec["tokeniser"]["vocab"])
            with torch.device("meta"):
                mod = registry.build(
                    m.get("family", "gpt"),
                    m["preset"],
                    v,
                    int(m.get("context", 2048)),
                    m.get("positions", "nope"),
                    backend="torch",
                    kv_heads=int(m.get("kv_heads") or 0),
                    layers=m.get("layers"),
                    width=m.get("width"),
                    heads=m.get("heads"),
                    **registry.hull_switches(m),
                )
                align_issues = execution.check_tensor_core_alignment(mod, align=128)
            deploy_p = int(counts.get("inference_total", counts.get("inference", counts["total"])))
            total_p = int(counts["total"])
            if deploy_p >= 400_000_000:
                raise RuntimeError(f"deployed params ({deploy_p:,}) exceed <400M Option A budget")
            if "embed_dim" in m:
                raise RuntimeError(f"Option A expects full tied embed_dim (omitted), found {m['embed_dim']}")
            info.update(
                {
                    "run_id": parsed.run_id,
                    "total_params": total_p,
                    "deploy_params": deploy_p,
                    "deploy_params_m": round(deploy_p / 1e6, 2),
                    "total_params_m": round(total_p / 1e6, 2),
                    "tc128_aligned": len(align_issues) == 0,
                    "embed_dim": m["width"],
                    "kv_heads": m["kv_heads"],
                    "ffn_ratio": m["ffn_ratio"],
                    "context": m["context"],
                    "fp8": spec["optim"].get("fp8"),
                }
            )
            if smoke:
                smoke_m = copy.deepcopy(m)
                smoke_m["layers"] = 4
                smoke_m["width"] = 64
                smoke_m["heads"] = 4
                smoke_m["kv_heads"] = 2
                smoke_m["head_dim"] = 16
                smoke_m["context"] = 32
                if "attn_res" in smoke_m:
                    smoke_m["attn_res"] = {"block": 2}
                s_layout = [copy.deepcopy(m["layout"][idx]) for idx in (0, 1, 2, 3)]
                # Also verify Pure NoPE lookout (idx 7) by swapping in layer 3 on a second pass or testing 8L
                smoke_m["layers"] = 8
                s_layout = [copy.deepcopy(m["layout"][idx]) for idx in range(8)]
                for ce in s_layout:
                    ce["head_dim"] = 16
                    for subk in ("deltanet", "kda", "gdn2", "log_linear"):
                        if isinstance(ce.get(subk), dict):
                            ce[subk]["heads"] = 4
                            ce[subk]["head_dim"] = 16
                smoke_m["layout"] = s_layout
                smoke_mod = registry.build(
                    smoke_m.get("family", "gpt"),
                    smoke_m["preset"],
                    256,
                    32,
                    smoke_m.get("positions", "nope"),
                    backend="torch",
                    kv_heads=2,
                    layers=8,
                    width=64,
                    heads=4,
                    **registry.hull_switches(smoke_m),
                )
                sx = torch.randint(0, 256, (1, 8), dtype=torch.long)
                sy = torch.randint(0, 256, (1, 8), dtype=torch.long)
                sh = smoke_mod.forward_hidden(sx, apply_embed_down=False)
                lg = smoke_mod.logits(sh)
                ce_loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), sy.reshape(-1))
                mtp_l = smoke_mod.mtp_loss(sh, sy)
                tot_l = ce_loss + 0.1 * mtp_l
                if not bool(torch.isfinite(tot_l).item()):
                    raise RuntimeError(f"non-finite smoke loss: {tot_l.item()}")
                tot_l.backward()
                info["smoke_loss"] = round(float(tot_l.item()), 4)
                info["smoke_ok"] = True
            info["ok"] = True
            if align_issues:
                out["ok"] = False
                out["errors"].append(f"{key}: TC-128 alignment issues: {align_issues[:4]}")
        except Exception as exc:  # noqa: BLE001
            info["ok"] = False
            info["error"] = f"{type(exc).__name__}: {exc}"
            out["ok"] = False
            out["errors"].append(f"{key}: {type(exc).__name__}: {exc}")
        out["arms"][key] = info
    return out


def build_flagship_plan() -> dict[str, Any]:
    """Return the locked Option A Phase B -> Adaptive 5B-Review Single-Hull Flagship roadmap & <$500 budget."""
    pb_specs = build_phaseb_specs()
    pb_rep = validate_specs(pb_specs, smoke=False)
    return {
        "architecture": (
            "Single-model Ostrom Local Frontier Watchdog ('Who watches the watcher') — "
            "Option A mHC-bearing winning hull (Logos OR Synthesis; full tied embed_dim=1024, kv_heads=4, 3:1 period-4). "
            "Retires the 4-sibling released family while preserving the 4-gate MCP Record Book & #1 Sub-1B Micro-SWE targets. "
            "Honesty boundary: semantic/script/config/MCP/diff/behavioral-chain auditor, never standalone compiled-binary AV/EDR."
        ),
        "mission": "Ostrom Local Frontier Watchdog ('Who watches the watcher')",
        "architectural_defenses": [
            "hard_kernel_tripwires_no_downgrade",
            "two_pass_untrusted_text_isolation",
            "deterministic_unicode_canonicalization",
        ],
        "community_update_radar_scope": "clean_room_signed_public_receipts_zero_user_telemetry",
        "voice": "hargrave-voltaire-swift-v2 (Commonwealth/UK spelling; Voltaire/Swift clarity + Russell/Shackleton whisper)",
        "tokeniser": {
            "id": DOLMA2_TOKENISER_ID,
            "kind": "byte-bpe",
            "vocab": DOLMA2_VOCAB,
            "eos_id": DOLMA2_EOS_ID,
        },
        "corpus_packer": "scripts/pack_hargrave_library_dolma2.py (104 commercial-clean library.text_files sources, <=1.0x unique-token per-leg cap, 0.5% AU factual slice)",
        "phaseb_finalists": pb_rep["arms"],
        "live_vast_pricing": {
            "rtx_5090_usd_per_hr": 0.45,
            "rtx_5090_x2_ddp_usd_per_hr": 0.96,
            "rtx_pro_6000_ws_96gb_usd_per_hr": 1.45,
        },
        "stage1_hardware_locked": (
            "Hybrid 1x/2x RTX 5090 (lossless DDP<->1x via inherit_optimizer=True): "
            "1x RTX 5090 (<= $0.45/hr) on 2.5B early legs <=12.5B; "
            "market-opportunistic 2x RTX 5090 DDP (<= $1.00/hr, grad_overlap=off, cheap_ops) "
            "or 1x RTX 5090 on 5.0B cruise legs."
        ),
        "stages": [
            {
                "stage": "0 — Phase B Finalist Race (Charter 333m v4)",
                "tokens_per_arm_B": 3.0,
                "plateau_checkpoint_B": 2.55,
                "arms": list(PHASEB_FINALISTS.keys()),
                "est_cost_usd": 31.0,
                "purpose": "Crown single mHC Flagship hull (Logos vs Synthesis) with zero-waste step-4864 plateau.",
            },
            {
                "stage": "1 — Modular Pretraining Review Legs (2.5B early <=12.5B -> 5.0B cruise; 1A 2K strided MTP -> 12.5B sunset -> 1B 4K mtp=0.0)",
                "early_ramp_tokens_per_leg_B": 2.5,
                "early_ramp_cutoff_B": 12.5,
                "tokens_per_leg_B": 5.0,
                "horizon_B": "Adaptive 55B-65B (60B target + 12B Stage 2 = 72B total, 188x Chinchilla; review-gated every 2.5B <=12.5B, then every 5.0B on local MPS)",
                "arms": ["winning-single-hull"],
                "est_cost_usd": 214.0,
                "est_cost_range_usd": [200.0, 230.0],
                "purpose": "Evaluate 4 axes every 2.5B during steep early ramp (<=12.5B) and every 5.0B in cruise locally ($0), adjust next-leg mix via --mix-override, scale cleanly to 55B-65B (60B target) on 2x RTX 5090 DDP while stopping early if val_bpb saturates.",
            },
            {
                "stage": "2 — 12.0B 8K NoPE + OLMo-3-1025-7B Base Online Top-64 JSD KD Cooldown",
                "tokens_B": 12.0,
                "fp8": False,
                "est_cost_usd": 90.0,
                "purpose": "Exact bf16 8K cooldown on RTX PRO 6000 WS 96 GB (~$1.45/hr) expanded 8.0B -> 12.0B (+50% dark knowledge) with full 1024-dim 7B Base logit distillation.",
            },
            {
                "stage": "3 — Surgical Watchdog Post-Training v3.5.2 (Tier-2 512/768 <think> + Real-Corpus 0.65B Selective KD + On-Policy KL-DPO + 1,000-step Dr. GRPO + Q8_0/Q4 Export)",
                "stage_3a": "0.65B Selective KD (real-corpus backed: 42% reasoning/code/math/MCP/IF KD ON + 28% Watchdog CE-only + 10% Voltaire/Swift CE-only + 20% Base Replay CE-only) + OPD A/B pilot (opd_alpha=0.25)",
                "stage_3b": "Reference-Anchored 6-way KL-DPO / APO-zero A/B pilot w/ on-policy rejection mining (20,000 pairs, max_length=4096, de-obfuscation drills >=15%, <prior_alerts> >=10%, ZERO SimPO)",
                "stage_3c": "Unified 3-Tier Dynamic <think> (0/96/512/768) 2-Phase Dr. GRPO / GSPO+DAPO A/B pilot (1,000 steps: 400 P1 @ 4K, 600 P2 @ 8K incl. cruxeval_trace 5%, multi_if 7%, micro_swe_patch 10%, explicit safety/oversight crystallization)",
                "stage_3d": "3-Way WiSE-FT/TIES Soup + Multi-Axis q=0.50/0.75/0.90 Crystallization Gate (Watchdog/MCP/FORTRESS/Oversight) + 4-Axis & Watchdog Floors (incl. aa-or-bench >=0.90, InjecAgent <=0.10) + Ostrom-384M-Q8 (~410 MB default) / Ostrom-384M-Q4 (~225 MB edge) / ostrom_persona_probes.json",
                "frontier_ab_pilots": ["stage3a_opd", "stage3b_apo_zero", "stage3c_gspo_dapo"],
                "frontier_ab_pilot_est_usd": 11.0,
                "est_cost_usd": 90.0,
                "purpose": "World-class single-model Ostrom Local Frontier Watchdog + Sub-1B dominance across 20-25+ benchmarks + 9-0 Sub-400M + 4-gate MCP Record Book.",
            },
        ],
        "charter_version": "3.5.2",
        "contingency_buffer_usd": 45.0,
        "estimated_post_phaseb_usd_range": [380.0, 410.0],
        "estimated_total_usd_range": [411.0, 441.0],
        "estimated_total_incl_phaseb_usd": 425.0,
        "headroom_to_500_usd": 75.0,
        "under_500_usd": True,
        "ok": pb_rep["ok"],
        "errors": pb_rep["errors"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & validate Hargrave Phase B Option A & Flagship specs.")
    ap.add_argument(
        "--mode",
        choices=("phaseb", "continue-leg", "cooldown-probe", "flagship-cooldown", "flagship-plan"),
        default="phaseb",
    )
    ap.add_argument("--finalist", default="phaseb-logos", choices=tuple(list(PHASEB_FINALISTS) + list(SHORT_KEY_TO_FINALIST)))
    ap.add_argument("--winner", default="phaseb-logos", choices=("phaseb-logos", "logos-384m", "phaseb-synthesis", "synthesis-384m"))
    ap.add_argument("--leg", type=int, default=1)
    ap.add_argument("--regime", choices=("1a", "1b"), default="1a")
    ap.add_argument("--parent-run", default="333m@hargrave-phaseb-logos-s42")
    ap.add_argument("--parent-step", type=int, default=4864)
    ap.add_argument("--probe-tag", default="leg1")
    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--mtp-weight", type=float, default=None)
    ap.add_argument("--mtp-token-frac", type=float, default=None, help="Optional strided MTP token fraction (default 0.25 for Stage 1A with mtp_weight > 0).")
    ap.add_argument("--lr-mult", type=float, default=None, help="Optional LR multiplier override (e.g. 1.2 for Synthesis sweet spot, 1.0 for Stage 1B taper).")
    ap.add_argument("--cum-tokens", type=int, default=None, help="Cumulative tokens entering continue-leg (enables lossless Stage 1B wsd-slope phase glide).")
    ap.add_argument("--lr-scale-start", type=float, default=None, help="Explicit phase start lr_scale for continue-leg.")
    ap.add_argument("--lr-scale-end", type=float, default=None, help="Explicit phase end lr_scale for continue-leg.")
    ap.add_argument("--selective-ckpt", choices=("off", "ffn_only", "cheap_ops", "full"), default=None, help="Optional selective activation checkpointing override.")
    ap.add_argument("--micro-batch", type=int, default=None, help="Optional micro-batch tokens override (e.g. 8192 for 4-stream mHC VRAM fallback on 32 GB 5090).")
    ap.add_argument("--cards", type=int, default=2, help="Number of GPUs for continue-leg (default: 2 for 2x RTX 5090 DDP).")
    ap.add_argument("--gpu", default="RTX 5090", help="Target GPU class for continue-leg (default: RTX 5090).")
    ap.add_argument("--no-inherit-optimizer", action="store_true", help="Force cold optimizer (warmup_steps=64) for continue-leg.")
    ap.add_argument("--fp8", default="auto", help="FP8 mode for continue-leg ('auto', 'rowwise', 'tensorwise', or 'false'/'bf16'/'off').")
    ap.add_argument("--enable-ema", action="store_true", help="Enable CPU shadow EMA weights on continue-leg.")
    ap.add_argument("--olmo-kd-path", default=None)
    ap.add_argument("--stage3a-teacher", default="allenai/Olmo-3-7B-Think")
    ap.add_argument(
        "--deadzone-tau",
        default=None,
        help="Optional cooldown FFN deadzone threshold: single float (e.g. '0.015') or 2-step ramp ('0.01,0.02').",
    )
    ap.add_argument(
        "--deadzone-mode",
        choices=("soft", "hard_ste"),
        default="soft",
        help="FFN deadzone mode for --deadzone-tau (default: soft).",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--megashard-uri", default=DOLMA2_MEGASHARD_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    if args.mode == "flagship-plan":
        plan = build_flagship_plan()
        print(json.dumps(plan, indent=2))
        if not plan["ok"]:
            sys.exit(1)
        return

    extra: dict[str, Any] = {}
    if args.mode == "phaseb":
        specs = build_phaseb_specs(
            seed=args.seed,
            tokens=int(args.tokens or 3_000_000_000),
            megashard_uri=args.megashard_uri,
        )
    elif args.mode == "continue-leg":
        sp = build_continue_leg_spec(
            finalist=args.finalist,
            leg=args.leg,
            regime=args.regime,
            parent_run=args.parent_run,
            parent_step=args.parent_step,
            tokens=int(args.tokens or 5_000_000_000),
            context=args.context,
            mtp_weight=args.mtp_weight,
            mtp_token_frac=args.mtp_token_frac,
            lr_mult=args.lr_mult,
            cum_tokens=args.cum_tokens,
            lr_scale_start=args.lr_scale_start,
            lr_scale_end=args.lr_scale_end,
            selective_ckpt=args.selective_ckpt,
            micro_batch=args.micro_batch,
            seed=args.seed,
            megashard_uri=args.megashard_uri if args.megashard_uri != DOLMA2_MEGASHARD_DEFAULT else None,
            inherit_optimizer=(False if args.no_inherit_optimizer else None),
            cards=args.cards,
            gpu=args.gpu,
            fp8=_parse_fp8_arg(args.fp8),
            enable_ema=bool(args.enable_ema),
        )
        specs = {f"{args.finalist}-leg{args.leg:02d}-{args.regime}": sp}
    elif args.mode == "cooldown-probe":
        sp = build_cooldown_probe_spec(
            finalist=args.finalist,
            probe_tag=args.probe_tag,
            parent_run=args.parent_run,
            parent_step=args.parent_step,
            tokens=int(args.tokens or 2_000_000_000),
            context=int(args.context or 4096),
            lr_mult=args.lr_mult,
            micro_batch=args.micro_batch,
            seed=args.seed,
            megashard_uri=args.megashard_uri,
            olmo_kd_path=args.olmo_kd_path,
            deadzone_tau=_parse_deadzone_tau(args.deadzone_tau),
            deadzone_mode=args.deadzone_mode,
        )
        specs = {f"{args.finalist}-probe-{args.probe_tag}": sp}
    else:
        dz_parsed = _parse_deadzone_tau(args.deadzone_tau)
        dz_ramp: tuple[float, float] | None
        if dz_parsed is None:
            dz_ramp = None
        elif isinstance(dz_parsed, tuple):
            dz_ramp = dz_parsed
        else:
            dz_ramp = (dz_parsed, dz_parsed)
        bundle = build_flagship_cooldown_specs(
            winner=args.winner,
            parent_run=args.parent_run,
            parent_step=args.parent_step,
            seed=args.seed,
            stage2_megashard_uri=args.megashard_uri
            if args.megashard_uri != DOLMA2_MEGASHARD_DEFAULT
            else "az://thorp-shards/megashards/hargrave-flagship-s2-dolma2-v1",
            stage3a_teacher=args.stage3a_teacher,
            stage2_deadzone_ramp=dz_ramp,
            stage2_deadzone_mode=args.deadzone_mode,
        )
        specs = bundle["runs"]
        extra["stage3a_gkd_whisper_config"] = bundle["stage3a_gkd_whisper_config"]
        extra["kl_dpo_config"] = bundle["kl_dpo_config"]
        extra["grpo_config"] = bundle["grpo_config"]
        extra["wise_ft_gate_config"] = bundle["wise_ft_gate_config"]
        extra["desktop_q8_config"] = bundle["desktop_q8_config"]
        extra["webgpu_q4_config"] = bundle["webgpu_q4_config"]
        extra["export_profiles"] = bundle["export_profiles"]

    report = validate_specs(specs, smoke=bool(args.preflight))
    summary = {"mode": args.mode, "vocab": DOLMA2_VOCAB, "tokeniser_id": DOLMA2_TOKENISER_ID, **report, **extra}
    print(json.dumps(summary, indent=2))
    if not report["ok"]:
        sys.exit(1)

    if args.write and not args.dry_run:
        target = args.out_dir or (_REPO_ROOT / "ships" / "specs" / f"hargrave-phaseb-{args.mode}")
        target.mkdir(parents=True, exist_ok=True)
        for k, sp in specs.items():
            (target / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        if extra:
            (target / "post-training-configs.json").write_text(json.dumps(extra, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(specs)} validated specs to {target}")


if __name__ == "__main__":
    main()
