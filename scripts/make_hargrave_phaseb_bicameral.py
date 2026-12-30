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


def phaseb_execution_block(*, tensor_core_align: int = 128) -> dict[str, Any]:
    """Full 00257ff optimized CUDA execution profile."""
    blk = _bakeoff._execution_block(tensor_core_align=tensor_core_align)
    blk.update(
        {
            "fused_projections": True,
            "muon_ortho": "polar_express",
            "selective_ckpt": "cheap_ops",
            "defer_generative_evals": True,
            "compile_mode": "max-autotune-no-cudagraphs",
            "cuda_graphs": "auto",
            "sync_every": 16,
            "tensor_core_align": int(tensor_core_align),
        }
    )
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
    fp8: bool | str = "auto",
    distill_topk: dict[str, Any] | None = None,
    micro_batch: int | None = None,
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
        "ema": {"decay": 0.99, "start_frac": 0.05, "every_steps": 10},
        "muon": {
            "lr": round(BASE_MUON_LR * float(lr_mult), 7),
            "momentum": 0.95,
            "weight_decay": 0.05,
            "decoupled_wd": True,
            "rms_match": True,
        },
    }
    if micro_batch is not None:
        optim["micro_batch"] = int(micro_batch)
    if distill_topk is not None:
        optim["distill_topk"] = dict(distill_topk)
    return optim


def _checkpoint_block(eval_every: int, *, cloud_keep_last: int = 3) -> dict[str, Any]:
    return {
        "every_steps": int(eval_every),
        "every_minutes": 15,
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


def build_continue_leg_spec(
    *,
    finalist: str,
    leg: int,
    parent_run: str,
    parent_step: int,
    tokens: int = 10_000_000_000,
    context: int = 2048,
    mtp_weight: float = 0.1,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    seed: int = 42,
    megashard_uri: str | None = None,
    use_ema: bool = False,
) -> dict[str, Any]:
    """Zero-waste WSD plateau continuation leg (warmup=0, constant lr_scale=1.0, protected end plateau)."""
    fk = SHORT_KEY_TO_FINALIST.get(finalist, finalist)
    if fk not in PHASEB_FINALISTS:
        raise KeyError(f"unknown finalist {finalist!r}")
    if leg < 1:
        raise ValueError(f"continue-leg expects leg >= 1, got {leg}")
    if context not in (2048, 4096):
        raise ValueError(f"continue-leg context should be 2048 or 4096, got {context}")
    meta = PHASEB_FINALISTS[fk]
    uri = megashard_uri or f"az://thorp-shards/megashards/{DOLMA2_CORPUS_BUILD_ID}-leg{leg}"
    eval_every = max(1, (tokens // batch_tokens) // 4)
    return {
        "name": f"333m@hargrave-{fk}-leg{leg}-s{seed}",
        "ship": f"{meta['display_name']} WSD Plateau Leg {leg} ({tokens / 1e9:.1f}B · ctx={context})",
        "seed": int(seed),
        "seeded_from": {"run": str(parent_run), "step": int(parent_step), "use_ema": bool(use_ema)},
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 4 + int(leg),
            "arm": f"{fk}-leg{leg}",
            "seed": int(seed),
            "kind": "base",
            "note": (
                f"Zero-waste WSD plateau continuation leg {leg} from {parent_run}@{parent_step}. "
                f"warmup_steps=0, constant lr_scale=1.0, context={context}, mtp_weight={mtp_weight}."
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {uri: 1.0},
            "clean": "raw",
            "passes": 1,
            "licence": "commercial",
        },
        "model": build_option_a_model_cfg(fk, context=context),
        "optim": _optim_block(
            lr_mult=meta["lr_mult"],
            warmup_steps=0,
            schedule="constant",
            batch_tokens=batch_tokens,
            mtp_weight=mtp_weight,
            fp8="auto",
            micro_batch=16384 if (meta["residual"] == "attn_res" and int(context) <= 2048) else None,
        ),
        "phases": [
            {
                "name": f"wsd-leg{leg}-plateau",
                "until_tokens": int(tokens),
                "context": int(context),
                "batch_tokens": int(batch_tokens),
                "schedule": "constant",
                "lr_scale": 1.0,
                "mtp_weight": float(mtp_weight),
                "save_checkpoint": True,
            }
        ],
        "eval": _eval_block(eval_every, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }


def build_cooldown_probe_spec(
    *,
    finalist: str,
    probe_tag: str,
    parent_run: str,
    parent_step: int,
    tokens: int = 2_000_000_000,
    context: int = 4096,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    seed: int = 42,
    megashard_uri: str | None = None,
    olmo_kd_path: str | None = None,
    kd_alpha: float = 0.5,
    kd_temperature: float = 1.0,
    kd_kl_mode: str = "jsd",
    use_ema: bool = False,
) -> dict[str, Any]:
    """Cheap 2.0B linear decay probe in exact bf16 (`fp8=False`, `mtp_weight=0.0`) for anytime stopping."""
    fk = SHORT_KEY_TO_FINALIST.get(finalist, finalist)
    if fk not in PHASEB_FINALISTS:
        raise KeyError(f"unknown finalist {finalist!r}")
    if context not in (2048, 4096, 8192):
        raise ValueError(f"cooldown-probe context must be 2048, 4096, or 8192, got {context}")
    meta = PHASEB_FINALISTS[fk]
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
                f"Exact bf16 (fp8=False), mtp_weight=0.0, context={context}"
                + (f", OLMo-3 KD={olmo_kd_path}." if olmo_kd_path else ".")
            ),
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {uri: 1.0},
            "clean": "raw",
            "passes": 1,
            "licence": "commercial",
        },
        "model": build_option_a_model_cfg(fk, context=context),
        "optim": _optim_block(
            lr_mult=meta["lr_mult"],
            warmup_steps=0,
            schedule="linear",
            batch_tokens=batch_tokens,
            mtp_weight=0.0,
            fp8=False,  # exact bf16 cooldown (no FP8 quantization noise in final weights)
            distill_topk=dtk,
            micro_batch=16384 if (meta["residual"] == "attn_res" and int(context) <= 2048) else None,
        ),
        "phases": [
            {
                "name": "anytime-cooldown-probe",
                "until_tokens": int(tokens),
                "context": int(context),
                "batch_tokens": int(batch_tokens),
                "schedule": "linear",
                "lr_scale": [1.0, 0.05],
                "mtp_weight": 0.0,
                "fp8": False,
                "save_checkpoint": True,
            }
        ],
        "eval": _eval_block(eval_every, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_every, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }


def build_flagship_cooldown_specs(
    *,
    logos_parent_run: str = "333m@hargrave-phaseb-logos-s42",
    logos_parent_step: int = 4864,
    poiesis_parent_run: str = "333m@hargrave-phaseb-poiesis-s42",
    poiesis_parent_step: int = 4864,
    stage2_tokens: int = 4_000_000_000,
    stage3_tokens: int = 2_000_000_000,
    batch_tokens: int = BATCH_TOKENS_DEFAULT,
    seed: int = 42,
    megashard_uri: str = DOLMA2_MEGASHARD_DEFAULT,
) -> dict[str, Any]:
    """Build Stage 2 (8K NoPE + OLMo-3-1025-7B Base Top-32 JSD KD, bf16 exact) and Stage 3 post-training specs."""
    eval_s2 = max(1, (stage2_tokens // batch_tokens) // 4)
    eval_s3 = max(1, (stage3_tokens // batch_tokens) // 2)

    stage2_runs: dict[str, dict[str, Any]] = {}
    for fk, p_run, p_step, label in (
        ("phaseb-logos", logos_parent_run, logos_parent_step, "logos"),
        ("phaseb-poiesis", poiesis_parent_run, poiesis_parent_step, "poiesis"),
    ):
        meta = PHASEB_FINALISTS[fk]
        stage2_runs[f"stage2-{label}-8k-kd"] = {
            "name": f"333m@hargrave-{label}-s2-8k-kd-s{seed}",
            "ship": f"{meta['display_name']} Stage 2 (8K NoPE + OLMo-3-7B Base Top-32 JSD KD · bf16)",
            "seed": int(seed),
            "seeded_from": {"run": str(p_run), "step": int(p_step), "use_ema": False},
            "chartered": {
                "model": "hargrave",
                "size": "333m",
                "version": 11,
                "arm": f"{label}-s2-8k-kd",
                "seed": int(seed),
                "kind": "fitout",
                "note": (
                    "Stage 2 8K NoPE context stretch + allenai/Olmo-3-1025-7B Top-32 JSD KD "
                    "in exact bf16 (fp8=False, mtp_weight=0.0)."
                ),
            },
            "tokeniser": dolma2_tokeniser_block(),
            "data": {
                "mix": {megashard_uri: 1.0},
                "clean": "raw",
                "passes": 1,
                "licence": "commercial",
            },
            "model": build_option_a_model_cfg(fk, context=8192),
            "optim": _optim_block(
                lr_mult=meta["lr_mult"] * 0.6,
                warmup_steps=50,
                schedule="linear",
                batch_tokens=batch_tokens,
                mtp_weight=0.0,
                fp8=False,
                distill_topk={
                    "path": "az://thorp-shards/topk/dolma2-olmo3-7b-base-k32",
                    "alpha": 0.5,
                    "temperature": 1.0,
                    "kl_mode": "jsd",
                    "jsd_beta": 0.5,
                },
            ),
            "phases": [
                {
                    "name": "stage2-8k-nope-olmo3-kd",
                    "until_tokens": int(stage2_tokens),
                    "context": 8192,
                    "batch_tokens": int(batch_tokens),
                    "schedule": "linear",
                    "lr_scale": [1.0, 0.1],
                    "mtp_weight": 0.0,
                    "fp8": False,
                    "save_checkpoint": True,
                }
            ],
            "eval": _eval_block(eval_s2, is_proxy=False),
            "checkpoint": _checkpoint_block(eval_s2, cloud_keep_last=3),
            "execution": phaseb_execution_block(tensor_core_align=128),
        }

    # Stage 3 Logos: Code/Math/JSON/MCP SFT + OLMo-3-7B-Think KD + GRPO recipe
    s2_logos_name = stage2_runs["stage2-logos-8k-kd"]["name"]
    s2_logos_step = max(1, stage2_tokens // batch_tokens)
    logos_sft_spec: dict[str, Any] = {
        "name": f"333m@hargrave-logos-s3-think-sft-s{seed}",
        "ship": "Hargrave-Logos Stage 3 (Code/Math/JSON/MCP SFT + OLMo-3-7B-Think KD)",
        "seed": int(seed),
        "seeded_from": {"run": s2_logos_name, "step": s2_logos_step, "use_ema": False},
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 12,
            "arm": "logos-s3-think-sft",
            "seed": int(seed),
            "kind": "fitout",
            "note": "Stage 3 Logos: Code/Math/JSON/MCP assistant-masked SFT + OLMo-3-7B-Think Top-32 KD.",
        },
        "tokeniser": dolma2_tokeniser_block(),
        "data": {
            "mix": {"az://thorp-shards/megashards/hargrave-logos-sft-mcp-code-math-v1": 1.0},
            "clean": "raw",
            "passes": 1,
            "licence": "commercial",
            "tool_calling": True,
            "reasoning": True,
        },
        "model": build_option_a_model_cfg("phaseb-logos", context=8192),
        "optim": _optim_block(
            lr_mult=0.25,
            warmup_steps=50,
            schedule="cosine",
            batch_tokens=262_144,
            mtp_weight=0.0,
            fp8=False,
            distill_topk={
                "path": "az://thorp-shards/topk/dolma2-olmo3-7b-think-k32",
                "alpha": 0.5,
                "temperature": 1.0,
                "kl_mode": "forward",
            },
        ),
        "phases": [
            {
                "name": "stage3-logos-sft-think-kd",
                "until_tokens": int(stage3_tokens),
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
        "eval": _eval_block(eval_s3, is_proxy=False),
        "checkpoint": _checkpoint_block(eval_s3, cloud_keep_last=3),
        "execution": phaseb_execution_block(tensor_core_align=128),
    }
    logos_sft_spec["optim"]["loss_mask"] = "assistant"

    logos_grpo_config = {
        "mode": "grpo",
        "steps": 600,
        "group_size": 16,
        "prompts_per_step": 16,
        "max_turns": 3,
        "max_completion_tokens": 1024,
        "clip_eps": 0.2,
        "clip_eps_high": 0.28,
        "kl_beta": 0.01,
        "dr_grpo": True,
        "verifiers": ["v8_sandbox", "ontology_v2", "json_schema_ast", "when2call_restraint", "au_ratings"],
        "optim_mode": "dense",
    }

    # Stage 3 Poiesis: Skeptic / Explorer / Steward Historical Constellation Subliminal KD + Anti-Sycophancy SimPO
    s2_poiesis_name = stage2_runs["stage2-poiesis-8k-kd"]["name"]
    s2_poiesis_step = max(1, stage2_tokens // batch_tokens)
    poiesis_persona_specs: dict[str, dict[str, Any]] = {}
    persona_meta = {
        "skeptic": ("reverse", 0.9, "Historical Skeptic constellation (Russell/Hume/Popper) · anti-sycophancy"),
        "explorer": ("jsd", 1.1, "Historical Explorer constellation (Darwin/Humboldt/Feynman) · hypothesis breadth"),
        "steward": ("forward", 1.0, "Historical Steward constellation (Aurelius/Ostrom/Nightingale) · calm grounding"),
    }
    for persona, (kl_mode, temp, desc) in persona_meta.items():
        p_spec: dict[str, Any] = {
            "name": f"333m@hargrave-poiesis-s3-{persona}-s{seed}",
            "ship": f"Hargrave-Poiesis Stage 3 ({persona.title()} Constellation Subliminal KD)",
            "seed": int(seed),
            "seeded_from": {"run": s2_poiesis_name, "step": s2_poiesis_step, "use_ema": False},
            "chartered": {
                "model": "hargrave",
                "size": "333m",
                "version": 12,
                "arm": f"poiesis-s3-{persona}",
                "seed": int(seed),
                "kind": "fitout",
                "note": f"Stage 3 Poiesis {persona}: {desc}. OLMo-3-7B-Instruct Top-32 Subliminal KD.",
            },
            "tokeniser": dolma2_tokeniser_block(),
            "data": {
                "mix": {f"az://thorp-shards/megashards/hargrave-poiesis-{persona}-v1": 1.0},
                "clean": "raw",
                "passes": 1,
                "licence": "commercial",
            },
            "model": build_option_a_model_cfg("phaseb-poiesis", context=8192),
            "optim": _optim_block(
                lr_mult=0.25,
                warmup_steps=50,
                schedule="cosine",
                batch_tokens=262_144,
                mtp_weight=0.0,
                fp8=False,
                distill_topk={
                    "path": f"az://thorp-shards/topk/dolma2-olmo3-7b-instruct-k32-{persona}",
                    "alpha": 0.5,
                    "temperature": float(temp),
                    "kl_mode": kl_mode,
                },
            ),
            "phases": [
                {
                    "name": f"stage3-poiesis-{persona}-kd",
                    "until_tokens": int(stage3_tokens),
                    "context": 8192,
                    "batch_tokens": 262_144,
                    "schedule": "cosine",
                    "lr_scale": [1.0, 0.05],
                    "mtp_weight": 0.0,
                    "fp8": False,
                    "save_checkpoint": True,
                }
            ],
            "eval": _eval_block(eval_s3, is_proxy=False),
            "checkpoint": _checkpoint_block(eval_s3, cloud_keep_last=3),
            "execution": phaseb_execution_block(tensor_core_align=128),
        }
        poiesis_persona_specs[f"stage3-poiesis-{persona}"] = p_spec

    poiesis_simpo_config = {
        "mode": "simpo",
        "steps": 400,
        "simpo_beta": 2.0,
        "simpo_gamma": 0.5,
        "nll_anchor_coef": 0.1,
        "ref_kl_beta": 0.05,
        "objective": "anti-sycophancy + epistemic restraint + CAL restoring-force alignment",
        "archetypes": ["skeptic", "explorer", "steward"],
        "optim_mode": "dense",
    }

    return {
        "runs": {**stage2_runs, "stage3-logos-think-sft": logos_sft_spec, **poiesis_persona_specs},
        "logos_grpo_config": logos_grpo_config,
        "poiesis_simpo_config": poiesis_simpo_config,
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
    """Return the full Option A Phase B -> Anytime Flagship roadmap & <$500 budget breakdown."""
    pb_specs = build_phaseb_specs()
    pb_rep = validate_specs(pb_specs, smoke=False)
    return {
        "architecture": "Option A (full tied embed_dim=1024, kv_heads=4, 3:1 period-4, 2x NoPE-FoX(bias) + 3x Pure NoPE)",
        "tokeniser": {
            "id": DOLMA2_TOKENISER_ID,
            "kind": "byte-bpe",
            "vocab": DOLMA2_VOCAB,
            "eos_id": DOLMA2_EOS_ID,
        },
        "corpus_build_id": DOLMA2_CORPUS_BUILD_ID,
        "phaseb_finalists": pb_rep["arms"],
        "stages": [
            {
                "stage": "0 — Phase B Finalist Race (Charter 333m v4)",
                "tokens_per_arm_B": 3.0,
                "plateau_checkpoint_B": 2.55,
                "arms": list(PHASEB_FINALISTS.keys()),
                "est_cost_usd": 22.0,
                "purpose": "Pick winning empirical (Logos) & synthesis (Poiesis) hulls with zero-waste 2.55B plateaus.",
            },
            {
                "stage": "1 — Zero-Waste WSD Plateau Continuation Legs",
                "tokens_per_leg_B": 10.0,
                "context": "2048 -> 4096",
                "arms": ["hargrave-logos", "hargrave-poiesis"],
                "est_cost_usd": 260.0,
                "purpose": "Disjoint multi-leg dolma2 scaling; run cheap 2.0B bf16 anytime cooldown probes every leg.",
            },
            {
                "stage": "2 — Long-Context 8K NoPE + OLMo-3-1025-7B Base Top-32 JSD KD",
                "tokens_per_model_B": 4.0,
                "fp8": False,
                "est_cost_usd": 95.0,
                "purpose": "Exact bf16 cooldown stretch to 8K with full 1024-dim logit distillation fidelity.",
            },
            {
                "stage": "3 — Bicameral Post-Training",
                "logos": "Code/Math/JSON/MCP SFT + OLMo-3-7B-Think KD + GRPO",
                "poiesis": "Skeptic/Explorer/Steward Historical Constellation Subliminal KD + Anti-Sycophancy SimPO",
                "est_cost_usd": 85.0,
                "purpose": "Specialize dual flagships for Sub-400M & Sub-1B #1 wins.",
            },
        ],
        "estimated_total_usd": 462.0,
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
    ap.add_argument("--leg", type=int, default=1)
    ap.add_argument("--parent-run", default="333m@hargrave-phaseb-logos-s42")
    ap.add_argument("--parent-step", type=int, default=4864)
    ap.add_argument("--probe-tag", default="leg1")
    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--mtp-weight", type=float, default=0.1)
    ap.add_argument("--olmo-kd-path", default=None)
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
            parent_run=args.parent_run,
            parent_step=args.parent_step,
            tokens=int(args.tokens or 10_000_000_000),
            context=int(args.context or 2048),
            mtp_weight=args.mtp_weight,
            seed=args.seed,
            megashard_uri=args.megashard_uri if args.megashard_uri != DOLMA2_MEGASHARD_DEFAULT else None,
        )
        specs = {f"{args.finalist}-leg{args.leg}": sp}
    elif args.mode == "cooldown-probe":
        sp = build_cooldown_probe_spec(
            finalist=args.finalist,
            probe_tag=args.probe_tag,
            parent_run=args.parent_run,
            parent_step=args.parent_step,
            tokens=int(args.tokens or 2_000_000_000),
            context=int(args.context or 4096),
            seed=args.seed,
            megashard_uri=args.megashard_uri,
            olmo_kd_path=args.olmo_kd_path,
        )
        specs = {f"{args.finalist}-probe-{args.probe_tag}": sp}
    else:
        bundle = build_flagship_cooldown_specs(
            seed=args.seed,
            megashard_uri=args.megashard_uri,
        )
        specs = bundle["runs"]
        extra["logos_grpo_config"] = bundle["logos_grpo_config"]
        extra["poiesis_simpo_config"] = bundle["poiesis_simpo_config"]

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
