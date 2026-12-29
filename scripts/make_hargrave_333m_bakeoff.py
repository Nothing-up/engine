#!/usr/bin/env python3
"""Hargrave 333M Bake-Off Spec Generator & Pre-Flight Auditor (Upgraded Plan B · 3x Scaling Ladder).

Locks Nothing Up's 3x parameter scaling ladder (Ned Kelly 103M -> Hargrave 333M -> 1B -> 3B -> 9B)
on a 20L x 1024w (4:1 = 16 linear + 4 lookouts), 100% 128-TC-aligned, iso-parameter (~330M deploy /
~332M train) hull — staying strictly lighter than 350M-360M rivals while fitting ~205 MB in browser
WebGPU Q4 and cutting bake-off compute more than in half vs. 25L 400M (~$109-$145 all-in).

Upgraded Plan B closes all 5 pre-Charter blind spots:
  1. Phase 0 (DataDecide + Olmix 100M Proxy Screen): 4 candidate mixes x 1.5B tokens (~$4-$5).
  2. LR Micro-Checks (3 structurally distinct hulls: mHC, LatentMoE, GDN-2): 3-point LR sweep
     (0.7x, 1.0x, 1.4x) x 150M tokens (~$3-$4 total) preventing false eliminations from LR mismatch.
  3. Round 1 (7-Arm Iso-Param Screen x 3.0B tokens): WSD trunk saved at 2.55B (`save_plateau: true`)
     + 0.45B linear cooldown, with MoE loss-slope promotion protection for Arm 3.
  4. Round 2 (Top 3 Finalists -> 8.0B = 1.20x Chinchilla): zero-waste resume from saved 2.55B trunk
     (+4.25B stable to 6.80B + 1.20B cooldown to 8.00B).
  5. Stage B (KL-Guided Non-Uniform Winner Combo -> 8.0B): consumes `scripts/kl_layout_probe.py` JSON.
  + Zero-shot 4K & 8K length extrapolation (`niah_bpb` v4 `extrap_contexts: [4096, 8192]`),
    continuous domain `task_bpb`, and full 8-round mind-science (`attractors` v1.4.0, `kombine`, `heads_v2`).
  + Browser WebGPU INT4-g64 quantization drop stress test via `scripts/eval_int4_quant_drop.py`.

Examples:
    .venv/bin/python scripts/make_hargrave_333m_bakeoff.py --write --preflight
    .venv/bin/python scripts/make_hargrave_333m_bakeoff.py --round2 --arm arm6-gdn2-lookouts \
        --parent-run 333m@hargrave-r1-arm6-gdn2-lookouts-s42 --parent-step 4864 --write
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.kernel import execution  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402
from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.kernel.step_torch import refuse_unsupported  # noqa: E402

TOKENISER_ID = "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735"
VOCAB_SIZE = 32768
TOKENISER_SYMBOLS = [
    "<bos>", "<eos>", "<question>", "<answer>", "<end>", "<premise>", "<sep>", "<conclusion>",
    "<think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "</think>",
    "<rate>", "<G>", "<PG>", "<M>", "<MA15+>", "<R18+>", "<X18+>", "<RC>",
    "</question>", "</answer>", "<tools>", "</tools>",
]

# Commercial-clean megashards in Azure (`stnothinguplibrary / thorp-shards`)
SHARD_STAGE1_75B = "az://thorp-shards/megashards/mcp-100m-stage1-75b-2k-v1"
SHARD_STAGE2_17B = "az://thorp-shards/megashards/mcp-100m-stage2-17b-4k-v1"
SHARD_ANNEAL_3B = "az://thorp-shards/megashards/mcp-100m-anneal-booster-4k-v1"

DEFAULT_LOCKED_MIX: dict[str, float] = {
    SHARD_STAGE1_75B: 0.70,
    SHARD_STAGE2_17B: 0.20,
    SHARD_ANNEAL_3B: 0.10,
}

# Scaled from live Blackwell RTX 5090 25L measurements by 25/20 = 1.25x for 20L 333M
ESTIMATED_5090_333M_TOK_S: dict[str, float] = {
    "arm0-control-gdn": 74_719.0,
    "arm1-kda-attnres": 54_014.0,
    "arm2-mhc-kda": 38_754.0,
    "arm3-latentmoe-gdn": 42_755.0,
    "arm4-path-fox-gdn": 40_033.0,
    "arm5-loglinear-lookouts": 63_890.0,
    "arm6-gdn2-lookouts": 61_035.0,
    "stageb-kl-combo": 34_091.0,  # conservative kitchen-sink floor; faster if simpler combo wins
}

BAKEOFF_EVALUATORS: list[str] = [
    "when2call",
    "bfcl",
    "niah_bpb",
    "task_bpb",
    "arc_ai2",
    "blimp",
    "mcp_schema_needle",
    "attractors",
    "kombine",
    "heads_v2",
]

PHASE0_CANDIDATE_MIXES: dict[str, dict[str, Any]] = {
    "mix0-baseline-s1": {
        "note": "Charter v6 Stage-1 baseline control (100% 75B pool: 35% code, 28% EN/AU, 23% math, 9% long-ctx, 5% MCP)",
        "mix": {SHARD_STAGE1_75B: 1.0},
    },
    "mix1-knowledge-edu": {
        "note": "Knowledge/STEM-heavy mix boosting high-density educational commonsense + math CoT for sub-400M undercard",
        "mix": {SHARD_STAGE1_75B: 0.55, SHARD_ANNEAL_3B: 0.25, SHARD_STAGE2_17B: 0.20},
    },
    "mix2-olmix-balanced": {
        "note": "Olmix-balanced blend combining broad 75B diversity with 4K mid-train MCP/long-ctx and 10% dense edu booster",
        "mix": {SHARD_STAGE1_75B: 0.70, SHARD_STAGE2_17B: 0.20, SHARD_ANNEAL_3B: 0.10},
    },
    "mix3-agentic-longctx": {
        "note": "Agentic MCP + long-context retrieval tilt (2x MCP schemas & 4K retrieval spans for Queensberry dominance)",
        "mix": {SHARD_STAGE1_75B: 0.50, SHARD_STAGE2_17B: 0.40, SHARD_ANNEAL_3B: 0.10},
    },
}

LR_MICRO_ARMS: tuple[str, ...] = ("arm2-mhc-kda", "arm3-latentmoe-gdn", "arm6-gdn2-lookouts")
LR_MICRO_MULTIPLIERS: tuple[float, ...] = (0.7, 1.0, 1.4)


def _tokeniser_block() -> dict[str, Any]:
    return {
        "id": TOKENISER_ID,
        "kind": "byte-bpe",
        "vocab": VOCAB_SIZE,
        "symbols": list(TOKENISER_SYMBOLS),
        "byte_fallback": True,
    }


def _execution_block(*, tensor_core_align: int = 128) -> dict[str, Any]:
    return {
        "kernels": "auto",
        "dist_strategy": "auto",
        "grad_comm_dtype": "bf16",
        "sync_every": 16,
        "ema_device": "auto",
        "defer_generative_evals": True,
        "tensor_core_align": tensor_core_align,
        "compile_mode": "default",
        "compile_step": False,
        "cuda_graphs": "off",
        "fused_optimizer": "auto",
        "muon_ortho": "polar_express",
        "fused_projections": True,
        "grad_buffer": "auto",
        "selective_ckpt": "off",
        "fp8_backend": "auto",
    }


def _eval_options(*, is_proxy: bool = False) -> dict[str, Any]:
    """Unified eval options closing Blind Spots #1 (4K/8K zero-shot NIAH) & #2 (domain task_bpb)."""
    return {
        "niah_bpb": {
            "depths": [512, 1024, 1792],
            "limit": 16 if is_proxy else 24,
            "extrap_contexts": [4096, 8192],
            "extrap_depths": [512, 2048, 3500, 7600],
            "extrap_limit": 8 if is_proxy else 12,
            "copy_probe": True,
        },
        "task_bpb": {"limit": 80 if is_proxy else 120},
        "attractors": {
            "per_family": 6 if is_proxy else 8,
            "recursive_turns": 6,
            "korpman_turns": 6,
            "turn_tokens": 24 if is_proxy else 28,
        },
        "kombine": {
            "n_pairs": 4 if is_proxy else 6,
            "k_samples": 6,
            "max_new": 40 if is_proxy else 44,
        },
        "heads_v2": {},
    }


def _uniform_4_to_1_layout(linear_spec: dict[str, Any], attn_spec: dict[str, Any], *, layers: int = 20) -> list[dict[str, Any]]:
    return [copy.deepcopy(attn_spec) if (i % 5 == 4) else copy.deepcopy(linear_spec) for i in range(layers)]


def hargrave_333m_models() -> dict[str, dict[str, Any]]:
    """Return exact iso-parameter (~330M deploy / ~332M train) 20L x 1024w specs for all 7 arms + Stage B."""
    base_common = {
        "family": "gpt",
        "preset": "333m",
        "backend": "torch",
        "layers": 20,
        "width": 1024,
        "heads": 8,
        "kv_heads": 2,
        "head_dim": 128,
        "context": 2048,
        "norm": "rmsnorm",
        "qk_norm": True,
        "doc_mask": True,
        "value_residual": True,
        "attn_gate": "softplus",
        "positions": "nope",
        "feed_forward": "swiglu",
        "mtp": 1,
    }

    gdn_layer = {
        "mixer": "deltanet",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4, "allow_neg_eigval": True},
        "feed_forward": "swiglu",
    }
    kda_layer = {
        "mixer": "kda",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4, "allow_neg_eigval": True},
        "feed_forward": "swiglu",
    }
    loglin_layer = {
        "mixer": "log_linear",
        "log_linear": {"heads": 8, "head_dim": 128, "d_conv": 4},
        "feed_forward": "swiglu",
    }
    gdn2_layer = {
        "mixer": "gdn2",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4},
        "feed_forward": "swiglu",
    }
    nope_attn = {
        "mixer": "attention",
        "head_dim": 128,
        "positions": "nope",
        "feed_forward": "swiglu",
    }
    path_fox_attn = {
        "mixer": "attention",
        "head_dim": 128,
        "positions": "path",
        "attn_forget_gate": True,
        "feed_forward": "swiglu",
    }

    gdn_moe = {**gdn_layer, "feed_forward": "moe"}
    attn_moe = {**nope_attn, "feed_forward": "moe"}

    # Default Stage B non-uniform KL-sensitivity layout (4 lookout towers at {2, 7, 13, 19};
    # overridden by `--kl-layout <probe.json>` from `scripts/kl_layout_probe.py` after Round 2!)
    kl_attn_indices = {2, 7, 13, 19}
    stageb_layout = [
        copy.deepcopy(path_fox_attn) if i in kl_attn_indices else copy.deepcopy(kda_layer)
        for i in range(20)
    ]

    return {
        "arm0-control-gdn": {
            **base_common,
            "ffn_ratio": 3.125,  # 3200 (128-aligned) -> 331.4M train / 329.3M deploy
            "layout": _uniform_4_to_1_layout(gdn_layer, nope_attn, layers=20),
        },
        "arm1-kda-attnres": {
            **base_common,
            "ffn_ratio": 2.875,  # 2944 (128-aligned) -> 332.4M train / 330.3M deploy
            "attn_res": {"block": 4},  # exact 5 blocks x 4 layers
            "layout": _uniform_4_to_1_layout(kda_layer, nope_attn, layers=20),
        },
        "arm2-mhc-kda": {
            **base_common,
            "ffn_ratio": 2.75,  # 2816 (128-aligned) -> 328.6M train / 326.5M deploy
            "mhc": {"streams": 4, "sinkhorn_iters": 20},
            "layout": _uniform_4_to_1_layout(kda_layer, nope_attn, layers=20),
        },
        "arm3-latentmoe-gdn": {
            **base_common,
            "ffn_ratio": 3.0,
            "feed_forward": "moe",
            "moe": {
                "experts": 15,  # ~332.4M train / ~330.3M deploy (~215M active)
                "top_k": 3,
                "shared_experts": 1,
                "latent": 256,
                "latent_norm": True,
                "expert": "swiglu",
                "expert_hidden": 640,
                "balance": "quantile",
                "aux_weight": 0.01,
                "dispatch": "grouped",
            },
            "layout": _uniform_4_to_1_layout(gdn_moe, attn_moe, layers=20),
        },
        "arm4-path-fox-gdn": {
            **base_common,
            "ffn_ratio": 3.125,  # 332.5M train / 330.4M deploy
            "layout": _uniform_4_to_1_layout(gdn_layer, path_fox_attn, layers=20),
        },
        "arm5-loglinear-lookouts": {
            **base_common,
            "ffn_ratio": 3.125,  # 333.4M train / 331.3M deploy
            "layout": _uniform_4_to_1_layout(loglin_layer, nope_attn, layers=20),
        },
        "arm6-gdn2-lookouts": {
            **base_common,
            "ffn_ratio": 2.375,  # 2432 (128-aligned) -> 334.3M train / 332.2M deploy
            "layout": _uniform_4_to_1_layout(gdn2_layer, nope_attn, layers=20),
        },
        "stageb-kl-combo": {
            **base_common,
            "ffn_ratio": 2.875,
            "attn_res": {"block": 4},
            "layout": stageb_layout,
        },
    }


def build_phase0_proxy_spec(mix_key: str, *, seed: int = 42, tokens: int = 1_500_000_000) -> dict[str, Any]:
    """Build a 100M DataDecide + Olmix Phase 0 proxy spec (1.5B tokens w/ WSD cooldown)."""
    meta = PHASE0_CANDIDATE_MIXES[mix_key]
    gdn_100m = {
        "mixer": "deltanet",
        "deltanet": {"heads": 4, "head_dim": 128, "d_conv": 4, "allow_neg_eigval": True},
        "feed_forward": "swiglu",
    }
    attn_100m = {"mixer": "attention", "head_dim": 128, "positions": "nope", "feed_forward": "swiglu"}
    stable_tok = int(tokens * 0.85)
    eval_every = max(1, (tokens // 262_144) // 2)
    return {
        "name": f"100m@hargrave333-phase0-{mix_key}-s{seed}",
        "ship": f"Hargrave 333M Phase 0 DataDecide/Olmix 100M proxy (1.5B): {mix_key}",
        "seed": seed,
        "chartered": {
            "model": "hargrave",
            "size": "100m",
            "version": 1,
            "arm": f"phase0-{mix_key}",
            "seed": seed,
            "kind": "experiment",
            "note": meta["note"],
        },
        "tokeniser": _tokeniser_block(),
        "data": {
            "mix": dict(meta["mix"]),
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
        },
        "model": {
            "family": "gpt",
            "preset": "100m",
            "backend": "torch",
            "layers": 25,
            "width": 512,
            "heads": 4,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 2.75,
            "context": 2048,
            "norm": "rmsnorm",
            "qk_norm": True,
            "doc_mask": True,
            "value_residual": True,
            "attn_gate": "softplus",
            "positions": "nope",
            "feed_forward": "swiglu",
            "mtp": 1,
            "layout": _uniform_4_to_1_layout(gdn_100m, attn_100m, layers=25),
        },
        "optim": {
            "name": "adamw+muon",
            "lr": 0.0008,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "warmup_steps": 250,
            "schedule": "wsd",
            "batch_tokens": 262_144,
            "grad_clip": 1.0,
            "precision": "bf16",
            "z_loss": 0.0001,
            "mtp_weight": 0.1,
            "fp8": "auto",
            "ema": {"decay": 0.99, "start_frac": 0.05, "every_steps": 10},
            "muon": {
                "lr": 0.002,
                "momentum": 0.95,
                "weight_decay": 0.05,
                "decoupled_wd": True,
                "rms_match": True,
            },
        },
        "phases": [
            {
                "name": "phase0-stable",
                "until_tokens": stable_tok,
                "context": 2048,
                "batch_tokens": 262_144,
                "schedule": "wsd",
                "lr_scale": 1.0,
                "save_checkpoint": True,
            },
            {
                "name": "phase0-cooldown",
                "until_tokens": int(tokens),
                "context": 2048,
                "batch_tokens": 262_144,
                "schedule": "linear",
                "lr_scale": [1.0, 0.05],
                "save_checkpoint": True,
            },
        ],
        "eval": {
            "sets": [],
            "evaluators": list(BAKEOFF_EVALUATORS),
            "every_steps": eval_every,
            "options": _eval_options(is_proxy=True),
        },
        "checkpoint": {
            "every_steps": eval_every,
            "every_minutes": 15,
            "keep_last": 2,
            "cloud_keep_last": 2,
            "save_plateau": True,
        },
        "execution": _execution_block(tensor_core_align=128),
    }


def build_hargrave_333m_round1_spec(
    arm_key: str,
    *,
    data_mix: dict[str, float] | None = None,
    seed: int = 42,
    stable_tokens: int = 2_550_000_000,
    total_tokens: int = 3_000_000_000,
    batch_tokens: int = 524_288,
    lr_mult: float = 1.0,
    kl_layout_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a locked Plan B Round 1 (3.0B WSD trunk@2.55B + cooldown) or Stage B (8.0B) 333M spec."""
    models = hargrave_333m_models()
    if arm_key not in models:
        raise KeyError(f"unknown arm {arm_key!r}; known: {sorted(models)}")
    model_cfg = copy.deepcopy(models[arm_key])
    if kl_layout_override is not None:
        model_cfg["layout"] = copy.deepcopy(kl_layout_override)

    mix = dict(data_mix or DEFAULT_LOCKED_MIX)
    is_stageb = arm_key == "stageb-kl-combo"
    tag = "stageb" if is_stageb else "r1"
    eval_every = max(1, (total_tokens // batch_tokens) // 2)
    base_adamw_lr = round(0.00065 * float(lr_mult), 7)
    base_muon_lr = round(0.0016 * float(lr_mult), 7)

    return {
        "name": f"333m@hargrave-{tag}-{arm_key}-s{seed}",
        "ship": f"Hargrave 333M Plan B ({tag.upper()}) iso-parameter bake-off: {arm_key}",
        "seed": seed,
        "chartered": {
            "model": "hargrave",
            "size": "333m",
            "version": 1,
            "arm": arm_key,
            "seed": seed,
            "kind": "base" if arm_key == "arm0-control-gdn" else "hull_experiment",
            "note": (
                f"Plan B {tag.upper()} WSD trunk-fork (20L x 1024w): stable plateau saved at {stable_tokens / 1e9:.2f}B, "
                f"linear cooldown to {total_tokens / 1e9:.2f}B; scored on Queensberry, 2K/4K/8K NIAH, task_bpb, "
                "attractors v1.4.0, kombine & 31-head census. MoE slope protection applies to arm3-latentmoe-gdn."
            ),
        },
        "tokeniser": _tokeniser_block(),
        "data": {
            "mix": mix,
            "clean": "unwrap-v2",
            "passes": 1,
            "licence": "commercial",
        },
        "model": model_cfg,
        "optim": {
            "name": "adamw+muon",
            "lr": base_adamw_lr,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "warmup_steps": 300,
            "schedule": "wsd",
            "batch_tokens": batch_tokens,
            "grad_clip": 1.0,
            "precision": "bf16",
            "z_loss": 0.0001,
            "mtp_weight": 0.1,
            "fp8": "auto",
            "ema": {"decay": 0.99, "start_frac": 0.05, "every_steps": 10},
            "muon": {
                "lr": base_muon_lr,
                "momentum": 0.95,
                "weight_decay": 0.05,
                "decoupled_wd": True,
                "rms_match": True,
            },
        },
        "phases": [
            {
                "name": f"{tag}-stable-trunk",
                "until_tokens": int(stable_tokens),
                "context": 2048,
                "batch_tokens": batch_tokens,
                "schedule": "wsd",
                "lr_scale": 1.0,
                "save_checkpoint": True,
            },
            {
                "name": f"{tag}-cooldown",
                "until_tokens": int(total_tokens),
                "context": 2048,
                "batch_tokens": batch_tokens,
                "schedule": "linear",
                "lr_scale": [1.0, 0.05],
                "save_checkpoint": True,
            },
        ],
        "eval": {
            "sets": [],
            "evaluators": list(BAKEOFF_EVALUATORS),
            "every_steps": eval_every,
            "options": _eval_options(is_proxy=False),
        },
        "checkpoint": {
            "every_steps": eval_every,
            "every_minutes": 15,
            "keep_last": 3,
            "cloud_keep_last": 3,
            "save_plateau": True,
        },
        "execution": _execution_block(tensor_core_align=128),
    }


def build_lr_micro_spec(
    arm_key: str,
    lr_mult: float,
    *,
    data_mix: dict[str, float] | None = None,
    seed: int = 42,
    tokens: int = 150_000_000,
    batch_tokens: int = 262_144,
) -> dict[str, Any]:
    """Build a 150M-token LR sensitivity micro-check spec (Blind Spot #3: ~$0.35-$0.45 each)."""
    spec = build_hargrave_333m_round1_spec(
        arm_key,
        data_mix=data_mix,
        seed=seed,
        stable_tokens=int(tokens * 0.80),
        total_tokens=int(tokens),
        batch_tokens=batch_tokens,
        lr_mult=lr_mult,
    )
    m_tag = f"{lr_mult:.1f}x".replace(".", "p")
    spec["name"] = f"333m@hargrave-lrmicro-{arm_key}-{m_tag}-s{seed}"
    spec["ship"] = f"Hargrave 333M LR micro-check ({lr_mult:.1f}x LR, 150M tok): {arm_key}"
    spec["chartered"]["arm"] = f"lrmicro-{arm_key}-{m_tag}"
    spec["chartered"]["kind"] = "experiment"
    spec["chartered"]["note"] = (
        f"Blind Spot #3 LR sensitivity micro-check ({lr_mult:.1f}x peak AdamW+Muon LR) over 150M tokens "
        "to lock optimal per-hull LR before Round 1."
    )
    spec["optim"]["warmup_steps"] = 60
    spec["phases"][0]["name"] = "lrmicro-stable"
    spec["phases"][1]["name"] = "lrmicro-cooldown"
    spec["eval"]["evaluators"] = ["task_bpb", "blimp"]
    spec["eval"]["every_steps"] = max(1, tokens // batch_tokens)
    spec["eval"]["options"] = {"task_bpb": {"limit": 60}}
    spec["checkpoint"]["every_steps"] = max(1, tokens // batch_tokens)
    spec["checkpoint"]["save_plateau"] = False
    return spec


def build_hargrave_333m_round2_spec(
    arm_key: str,
    *,
    parent_run: str,
    parent_step: int = 4864,
    data_mix: dict[str, float] | None = None,
    seed: int = 42,
    lr_mult: float = 1.0,
    additional_stable_tokens: int = 4_250_000_000,
    additional_total_tokens: int = 5_450_000_000,
    batch_tokens: int = 524_288,
) -> dict[str, Any]:
    """Build a zero-waste Plan B Round 2 finalist spec resuming from Round 1's 2.55B trunk to 8.00B (1.20x Chinchilla)."""
    spec = build_hargrave_333m_round1_spec(
        arm_key,
        data_mix=data_mix,
        seed=seed,
        stable_tokens=additional_stable_tokens,
        total_tokens=additional_total_tokens,
        batch_tokens=batch_tokens,
        lr_mult=lr_mult,
    )
    spec["name"] = f"333m@hargrave-r2-8b-{arm_key}-s{seed}"
    spec["ship"] = f"Hargrave 333M Plan B (Round 2 · 2.55B -> 8.0B Finalist): {arm_key}"
    spec["chartered"]["note"] = (
        f"Plan B Round 2 finalist resumed from {parent_run} step {parent_step} (2.55B stable trunk): "
        "4.25B stable plateau + 1.20B linear cooldown to 8.00B cumulative tokens (1.20x Chinchilla)."
    )
    spec["optim"]["warmup_steps"] = 100
    spec["seeded_from"] = {
        "run": parent_run,
        "step": int(parent_step),
        "use_ema": False,
    }
    spec["phases"][0]["name"] = "r2-stable-6.8b"
    spec["phases"][1]["name"] = "r2-cooldown-8.0b"
    return spec


def audit_specs(specs: dict[str, dict[str, Any]], *, check_iso_param: bool = True, max_params: int = 340_000_000) -> dict[str, Any]:
    """Run full pre-flight validation: RunSpec schema, torch backend, param counts, iso-param & 128-TC alignment."""
    import torch

    report: dict[str, Any] = {"ok": True, "arms": {}, "errors": []}
    param_map: dict[str, int] = {}

    for key, spec in specs.items():
        arm_info: dict[str, Any] = {}
        try:
            parsed = RunSpec.from_dict(spec)
            parsed.check_backend("torch")
            refuse_unsupported(spec)
            counts = registry.count_spec_params(spec)
            total_p = int(counts["total"])
            inf_p = int(counts.get("inference", total_p))
            arm_info["run_id"] = parsed.run_id
            arm_info["total_params"] = total_p
            arm_info["inference_params"] = inf_p

            m = spec["model"]
            v = int((spec.get("tokeniser") or {}).get("vocab") or VOCAB_SIZE)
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
            arm_info["tc128_aligned"] = len(align_issues) == 0
            if align_issues:
                report["ok"] = False
                report["errors"].append(f"{key}: TC-128 alignment issues: {align_issues[:3]}")

            if check_iso_param and total_p > max_params:
                report["ok"] = False
                report["errors"].append(f"{key}: total params {total_p:,} exceeds {max_params:,} ceiling")
            param_map[key] = total_p
            arm_info["ok"] = True
        except Exception as e:  # noqa: BLE001
            arm_info["ok"] = False
            arm_info["error"] = f"{type(e).__name__}: {e}"
            report["ok"] = False
            report["errors"].append(f"{key}: {type(e).__name__}: {e}")
        report["arms"][key] = arm_info

    if check_iso_param and "arm0-control-gdn" in param_map:
        iso_rows = registry.equal_param_check(param_map, "arm0-control-gdn", tolerance=0.03)
        report["iso_param"] = iso_rows
        bad_iso = [r for r in iso_rows if not r["equal_param"]]
        if bad_iso:
            report["ok"] = False
            report["errors"].append(f"iso-param tolerance (>3%) failed: {bad_iso}")

    return report


def print_cost_budget(gpu_rate_low: float = 0.36, gpu_rate_high: float = 0.48) -> None:
    """Print exact Upgraded Plan B GPU-hour & USD estimates for Hargrave 333M on single-GPU RTX 5090s."""
    print("\n=== Hargrave 333M Upgraded Plan B Cost Estimate (20L x 1024w · Single-GPU RTX 5090s) ===")
    r1_arms = (
        "arm0-control-gdn", "arm1-kda-attnres", "arm2-mhc-kda", "arm3-latentmoe-gdn",
        "arm4-path-fox-gdn", "arm5-loglinear-lookouts", "arm6-gdn2-lookouts",
    )
    r1_hrs = 0.0
    for arm in r1_arms:
        tps = ESTIMATED_5090_333M_TOK_S[arm]
        hrs = 3_000_000_000 / tps / 3600.0
        r1_hrs += hrs
        print(
            f"  R1 (3.0B) {arm:24s} | {tps:7,.0f} tok/s | {hrs:5.1f} GPU-h | "
            f"${hrs * gpu_rate_low:5.2f} - ${hrs * gpu_rate_high:5.2f}"
        )
    p0_hrs = 4 * (1_500_000_000 / 165_000.0 / 3600.0)
    lr_hrs = sum(3 * (150_000_000 / ESTIMATED_5090_333M_TOK_S[a] / 3600.0) for a in LR_MICRO_ARMS)
    avg_tps = sum(ESTIMATED_5090_333M_TOK_S[a] for a in r1_arms) / len(r1_arms)
    r2_hrs = 3 * (5_450_000_000 / avg_tps / 3600.0)
    sb_hrs = 8_000_000_000 / ESTIMATED_5090_333M_TOK_S["stageb-kl-combo"] / 3600.0
    tot_hrs = p0_hrs + lr_hrs + r1_hrs + r2_hrs + sb_hrs
    print("-" * 82)
    print(f"  Phase 0  (4x1.5B 100M DataDecide)   | ~165k tok/s  | {p0_hrs:5.1f} GPU-h | ${p0_hrs * gpu_rate_low:5.2f} - ${p0_hrs * gpu_rate_high:5.2f}")
    print(f"  LR Micro (9x150M on mHC/MoE/GDN2)   | avg 47.5k    | {lr_hrs:5.1f} GPU-h | ${lr_hrs * gpu_rate_low:5.2f} - ${lr_hrs * gpu_rate_high:5.2f}")
    print(f"  Round 1  (7x3.0B 333M Screen)       | avg 53.6k    | {r1_hrs:5.1f} GPU-h | ${r1_hrs * gpu_rate_low:5.2f} - ${r1_hrs * gpu_rate_high:5.2f}")
    print(f"  Round 2  (3x5.45B -> 8.0B Final)    | avg 53.6k    | {r2_hrs:5.1f} GPU-h | ${r2_hrs * gpu_rate_low:5.2f} - ${r2_hrs * gpu_rate_high:5.2f}")
    print(f"  Stage B  (KL Non-Uniform Combo 8B)  | >=34.1k      | {sb_hrs:5.1f} GPU-h | ${sb_hrs * gpu_rate_low:5.2f} - ${sb_hrs * gpu_rate_high:5.2f}")
    print(f"  TOTAL    (All 5 Stages Raw GPU)     |              | {tot_hrs:5.1f} GPU-h | ${tot_hrs * gpu_rate_low:6.2f} - ${tot_hrs * gpu_rate_high:6.2f}")
    print(f"  ESTIMATE (+10% eval/restart buffer) |              |              | ${tot_hrs * gpu_rate_low * 1.1:6.2f} - ${tot_hrs * gpu_rate_high * 1.1:6.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & audit Hargrave 333M Upgraded Plan B bake-off specs.")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "ships/specs/hargrave-333m")
    ap.add_argument("--data-mix", type=str, default="", help="Optional JSON dict overriding locked data.mix for 333M arms")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true", help="Write spec JSON files to --out-dir")
    ap.add_argument("--preflight", action="store_true", help="Run full RunSpec/meta-param/TC-128 preflight audit")
    ap.add_argument("--round2", action="store_true", help="Generate a single Round 2 (2.55B->8.0B) finalist spec")
    ap.add_argument("--arm", type=str, default="", help="Arm key for --round2")
    ap.add_argument("--parent-run", type=str, default="", help="Round 1 parent run name for --round2")
    ap.add_argument("--parent-step", type=int, default=4864, help="Round 1 2.55B plateau step for --round2")
    ap.add_argument("--lr-mult", type=float, default=1.0, help="Winning LR multiplier from LR micro-checks")
    ap.add_argument("--kl-layout", type=Path, default=None, help="Optional JSON layout from kl_layout_probe.py for Stage B")
    args = ap.parse_args()

    data_mix = json.loads(args.data_mix) if args.data_mix else None

    if args.round2:
        if not args.arm or not args.parent_run:
            ap.error("--round2 requires --arm and --parent-run")
        r2 = build_hargrave_333m_round2_spec(
            args.arm,
            parent_run=args.parent_run,
            parent_step=args.parent_step,
            data_mix=data_mix,
            seed=args.seed,
            lr_mult=args.lr_mult,
        )
        rep = audit_specs({args.arm: r2}, check_iso_param=True)
        if not rep["ok"]:
            print("PREFLIGHT FAILED:", rep["errors"], file=sys.stderr)
            sys.exit(1)
        if args.write:
            out = args.out_dir / "round2-8b" / f"{args.arm}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(r2, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote Round 2 spec: {out} (run_id={rep['arms'][args.arm]['run_id'][:12]})")
        else:
            print(json.dumps(r2, indent=2))
        return

    phase0_specs = {k: build_phase0_proxy_spec(k, seed=args.seed) for k in PHASE0_CANDIDATE_MIXES}
    lr_micro_specs = {
        f"{arm}_lr{str(m).replace('.', 'p')}x": build_lr_micro_spec(arm, m, data_mix=data_mix, seed=args.seed)
        for arm in LR_MICRO_ARMS
        for m in LR_MICRO_MULTIPLIERS
    }
    kl_override = json.loads(args.kl_layout.read_text(encoding="utf-8")) if args.kl_layout else None
    r1_keys = [
        "arm0-control-gdn", "arm1-kda-attnres", "arm2-mhc-kda", "arm3-latentmoe-gdn",
        "arm4-path-fox-gdn", "arm5-loglinear-lookouts", "arm6-gdn2-lookouts",
    ]
    r1_specs = {k: build_hargrave_333m_round1_spec(k, data_mix=data_mix, seed=args.seed) for k in r1_keys}
    stageb_spec = build_hargrave_333m_round1_spec(
        "stageb-kl-combo",
        data_mix=data_mix,
        seed=args.seed,
        stable_tokens=6_800_000_000,
        total_tokens=8_000_000_000,
        kl_layout_override=kl_override,
    )

    if args.preflight or not args.write:
        rep_p0 = audit_specs(phase0_specs, check_iso_param=False)
        rep_lr = audit_specs(lr_micro_specs, check_iso_param=False)
        rep_333m = audit_specs({**r1_specs, "stageb-kl-combo": stageb_spec}, check_iso_param=True)

        print("=== Phase 0 (100M DataDecide + Olmix Proxies · 1.5B) Pre-Flight ===")
        for k, info in rep_p0["arms"].items():
            print(
                f"  {k:24s} | {info.get('total_params', 0) / 1e6:6.2f}M | "
                f"TC128={info.get('tc128_aligned')} | run_id={str(info.get('run_id', ''))[:12]} | ok={info.get('ok')}"
            )
        print("\n=== Blind Spot #3: LR Micro-Checks (333M · 150M tokens x 3 LRs) Pre-Flight ===")
        for k, info in rep_lr["arms"].items():
            print(
                f"  {k:28s} | {info.get('total_params', 0) / 1e6:6.2f}M | "
                f"TC128={info.get('tc128_aligned')} | run_id={str(info.get('run_id', ''))[:12]} | ok={info.get('ok')}"
            )
        print("\n=== Hargrave 333M (Plan B Round 1 3.0B + Stage B 8.0B) Pre-Flight ===")
        for k, info in rep_333m["arms"].items():
            print(
                f"  {k:24s} | train={info.get('total_params', 0) / 1e6:6.2f}M | "
                f"deploy={info.get('inference_params', 0) / 1e6:6.2f}M | "
                f"TC128={info.get('tc128_aligned')} | run_id={str(info.get('run_id', ''))[:12]} | ok={info.get('ok')}"
            )
        print_cost_budget()
        if not (rep_p0["ok"] and rep_lr["ok"] and rep_333m["ok"]):
            print("\nPREFLIGHT ERRORS:", rep_p0["errors"] + rep_lr["errors"] + rep_333m["errors"], file=sys.stderr)
            sys.exit(1)

    if args.write:
        p0_dir = args.out_dir / "phase0-datadecide"
        lr_dir = args.out_dir / "lr-micro"
        r1_dir = args.out_dir / "round1-3b"
        sb_dir = args.out_dir / "stageb-8b"
        for d in (p0_dir, lr_dir, r1_dir, sb_dir):
            d.mkdir(parents=True, exist_ok=True)
        for k, sp in phase0_specs.items():
            (p0_dir / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        for k, sp in lr_micro_specs.items():
            (lr_dir / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        for k, sp in r1_specs.items():
            (r1_dir / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        (sb_dir / "stageb-kl-combo.json").write_text(json.dumps(stageb_spec, indent=2) + "\n", encoding="utf-8")
        print(
            f"\nWrote 4 Phase-0 + 9 LR-micro + 7 Round-1 + 1 Stage-B (21 total) specs under {args.out_dir}"
        )


if __name__ == "__main__":
    main()
