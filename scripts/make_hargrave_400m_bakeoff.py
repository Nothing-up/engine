#!/usr/bin/env python3
"""Hargrave 400M Bake-Off Spec Generator & Pre-Flight Auditor (Phase 0 Data Lock + Option B Successive Halving).

Generates and validates 100% schema-checked, iso-parameter (<=400M), 128-TC-aligned charter launch specs:
  1. Phase 0 (DataDecide + Olmix 100M Proxy Screen): 4 candidate mixes x 2B tokens (~$6-$8 total on 5090)
     to lock the highest-signal shared token stream before spending 400M compute.
  2. Option B Round 1 (7-Arm Architecture Screen x 5B tokens): all 7 iso-parameter <=400M hulls
     (Arm 0 Control GDN, Arm 1 KDA+AttnRes, Arm 2 DeepSeek mHC+KDA, Arm 3 LatentMoE+GDN,
     Arm 4 PaTH-FoX+GDN, Arm 5 Log-Linear+Lookouts, Arm 6 GDN-2+Lookouts) using WSD trunk-forking:
       - Phase 1: 0 -> 4.25B stable plateau (`save_checkpoint: true`, `save_plateau: true`)
       - Phase 2: 4.25B -> 5.00B linear cooldown (`lr_scale: [1.0, 0.05]`) for apples-to-apples Round 1 scoring.
  3. Option B Round 2 (Finalists -> 15B tokens): resumes the top 3 challengers + Arm 0 Control directly
     from their saved 4.25B stable trunk (`4.25B -> 12.75B stable -> 15.0B cooldown`) with zero wasted tokens.
  4. Option B Round 3 (Stage B KL-Layout Combo -> 15B tokens): consumes `scripts/kl_layout_probe.py` JSON
     output to race the non-uniform KL-guided hull against the best uniform Round 2 finalist.

Examples:
    .venv/bin/python scripts/make_hargrave_400m_bakeoff.py --write --preflight
    .venv/bin/python scripts/make_hargrave_400m_bakeoff.py --write --data-mix '{"az://thorp-shards/megashards/hargrave-v2": 1.0}'
    .venv/bin/python scripts/make_hargrave_400m_bakeoff.py --round2 --arm arm1-kda-attnres --parent-run 400m@hargrave-r1-arm1-kda-attnres-s42 --parent-step 8106 --write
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

# Existing audited commercial-clean megashards in Azure (`stnothinguplibrary / thorp-shards`)
SHARD_STAGE1_75B = "az://thorp-shards/megashards/mcp-100m-stage1-75b-2k-v1"
SHARD_STAGE2_17B = "az://thorp-shards/megashards/mcp-100m-stage2-17b-4k-v1"
SHARD_ANNEAL_3B = "az://thorp-shards/megashards/mcp-100m-anneal-booster-4k-v1"

# Default Olmix-balanced pre-Phase-0 mixture (override with `--data-mix` once Phase 0 locks winner)
DEFAULT_LOCKED_MIX: dict[str, float] = {
    SHARD_STAGE1_75B: 0.70,
    SHARD_STAGE2_17B: 0.20,
    SHARD_ANNEAL_3B: 0.10,
}

# Measured single-GPU Blackwell RTX 5090 throughput from live 8/8 silicon verification (27 Dec 2026)
MEASURED_5090_TOK_S: dict[str, float] = {
    "arm0-control-gdn": 59_775.0,
    "arm1-kda-attnres": 43_211.0,
    "arm2-mhc-kda": 31_003.0,
    "arm3-latentmoe-gdn": 34_204.0,
    "arm4-path-fox-gdn": 32_026.0,
    "arm5-loglinear-lookouts": 51_112.0,
    "arm6-gdn2-lookouts": 48_828.0,
    "stageb-kl-combo": 27_273.0,
}

BAKEOFF_EVALUATORS: list[str] = [
    "when2call",
    "bfcl",
    "niah_bpb",
    "arc_ai2",
    "blimp",
    "mcp_schema_needle",
    "attractors",
    "kombine",
    "heads_v2",
]

# Phase 0: 4 candidate DataDecide / Olmix mixtures on Ned Kelly 100M proxy (2B tokens each)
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


def _uniform_4_to_1_layout(linear_spec: dict[str, Any], attn_spec: dict[str, Any], *, layers: int = 25) -> list[dict[str, Any]]:
    return [copy.deepcopy(attn_spec) if (i % 5 == 4) else copy.deepcopy(linear_spec) for i in range(layers)]


def hargrave_arm_models() -> dict[str, dict[str, Any]]:
    """Return exact silicon-verified `model` spec dicts for all 7 iso-parameter <=400M arms + Stage B template."""
    base_common = {
        "family": "gpt",
        "preset": "400m",
        "backend": "torch",
        "layers": 25,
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
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4},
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

    # Default Stage B non-uniform KL-sensitivity layout (attention towers concentrated at 3, 9, 15, 20, 24;
    # overridden by `--kl-layout <probe.json>` after Round 2!)
    kl_attn_indices = {3, 9, 15, 20, 24}
    stageb_layout = [
        copy.deepcopy(path_fox_attn) if i in kl_attn_indices else copy.deepcopy(kda_layer)
        for i in range(25)
    ]

    return {
        "arm0-control-gdn": {
            **base_common,
            "ffn_ratio": 3.0,
            "layout": _uniform_4_to_1_layout(gdn_layer, nope_attn),
        },
        "arm1-kda-attnres": {
            **base_common,
            "ffn_ratio": 2.75,
            "attn_res": {"block": 5},
            "layout": _uniform_4_to_1_layout(kda_layer, nope_attn),
        },
        "arm2-mhc-kda": {
            **base_common,
            "ffn_ratio": 2.625,
            "mhc": {"streams": 4, "sinkhorn_iters": 20},
            "layout": _uniform_4_to_1_layout(kda_layer, nope_attn),
        },
        "arm3-latentmoe-gdn": {
            **base_common,
            "ffn_ratio": 3.0,
            "feed_forward": "moe",
            "moe": {
                "experts": 14,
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
            "layout": _uniform_4_to_1_layout(gdn_moe, attn_moe),
        },
        "arm4-path-fox-gdn": {
            **base_common,
            "ffn_ratio": 3.0,
            "layout": _uniform_4_to_1_layout(gdn_layer, path_fox_attn),
        },
        "arm5-loglinear-lookouts": {
            **base_common,
            "ffn_ratio": 3.0,
            "layout": _uniform_4_to_1_layout(loglin_layer, nope_attn),
        },
        "arm6-gdn2-lookouts": {
            **base_common,
            "ffn_ratio": 2.25,
            "layout": _uniform_4_to_1_layout(gdn2_layer, nope_attn),
        },
        "stageb-kl-combo": {
            **base_common,
            "ffn_ratio": 2.75,
            "attn_res": {"block": 5},
            "layout": stageb_layout,
        },
    }


def build_phase0_proxy_spec(mix_key: str, *, seed: int = 42, tokens: int = 2_000_000_000) -> dict[str, Any]:
    """Build a 100M DataDecide + Olmix Phase 0 proxy spec (2B tokens w/ WSD cooldown)."""
    meta = PHASE0_CANDIDATE_MIXES[mix_key]
    gdn_100m = {
        "mixer": "deltanet",
        "deltanet": {"heads": 4, "head_dim": 128, "d_conv": 4, "allow_neg_eigval": True},
        "feed_forward": "swiglu",
    }
    attn_100m = {"mixer": "attention", "head_dim": 128, "positions": "nope", "feed_forward": "swiglu"}
    stable_tok = int(tokens * 0.85)
    return {
        "name": f"100m@hargrave-phase0-{mix_key}-s{seed}",
        "ship": f"Hargrave 400M Phase 0 DataDecide/Olmix 100M proxy: {mix_key}",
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
            "layout": _uniform_4_to_1_layout(gdn_100m, attn_100m),
        },
        "optim": {
            "name": "adamw+muon",
            "lr": 0.0008,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "warmup_steps": 300,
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
            "every_steps": 3815,
            "options": {
                "attractors": {"per_family": 6, "recursive_turns": 6, "korpman_turns": 6, "turn_tokens": 24},
                "kombine": {"n_pairs": 4, "k_samples": 6, "max_new": 40},
                "heads_v2": {},
            },
        },
        "checkpoint": {
            "every_steps": 3815,
            "every_minutes": 15,
            "keep_last": 2,
            "cloud_keep_last": 2,
            "save_plateau": True,
        },
        "execution": _execution_block(tensor_core_align=128),
    }


def build_hargrave_round1_spec(
    arm_key: str,
    *,
    data_mix: dict[str, float] | None = None,
    seed: int = 42,
    stable_tokens: int = 4_250_000_000,
    total_tokens: int = 5_000_000_000,
    batch_tokens: int = 524_288,
    kl_layout_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a locked Option B Round 1 (5B WSD trunk+cooldown) or Stage B spec for `arm_key`."""
    models = hargrave_arm_models()
    if arm_key not in models:
        raise KeyError(f"unknown arm {arm_key!r}; known: {sorted(models)}")
    model_cfg = copy.deepcopy(models[arm_key])
    if kl_layout_override is not None:
        model_cfg["layout"] = copy.deepcopy(kl_layout_override)

    mix = dict(data_mix or DEFAULT_LOCKED_MIX)
    is_stageb = arm_key == "stageb-kl-combo"
    tag = "stageb" if is_stageb else "r1"
    eval_every = max(1, (total_tokens // batch_tokens) // 2)  # mid-run + final checkpoint

    return {
        "name": f"400m@hargrave-{tag}-{arm_key}-s{seed}",
        "ship": f"Hargrave 400M Option B ({tag.upper()}) iso-parameter bake-off: {arm_key}",
        "seed": seed,
        "chartered": {
            "model": "hargrave",
            "size": "400m",
            "version": 1,
            "arm": arm_key,
            "seed": seed,
            "kind": "base" if arm_key == "arm0-control-gdn" else "hull_experiment",
            "note": (
                f"Option B {tag.upper()} WSD trunk-fork: stable plateau saved at {stable_tokens / 1e9:.2f}B, "
                f"linear cooldown to {total_tokens / 1e9:.2f}B; scored on Queensberry, Core 24 & Michels/Korpman attractors."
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
            "lr": 0.0006,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "warmup_steps": 400,
            "schedule": "wsd",
            "batch_tokens": batch_tokens,
            "grad_clip": 1.0,
            "precision": "bf16",
            "z_loss": 0.0001,
            "mtp_weight": 0.1,
            "fp8": "auto",
            "ema": {"decay": 0.99, "start_frac": 0.05, "every_steps": 10},
            "muon": {
                "lr": 0.0015,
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
            "options": {
                "attractors": {"per_family": 8, "recursive_turns": 6, "korpman_turns": 6, "turn_tokens": 28},
                "kombine": {"n_pairs": 6, "k_samples": 6, "max_new": 44},
                "heads_v2": {},
            },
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


def build_hargrave_round2_spec(
    arm_key: str,
    *,
    parent_run: str,
    parent_step: int = 8106,
    data_mix: dict[str, float] | None = None,
    seed: int = 42,
    additional_stable_tokens: int = 8_500_000_000,
    additional_total_tokens: int = 10_750_000_000,
    batch_tokens: int = 524_288,
) -> dict[str, Any]:
    """Build a zero-waste Option B Round 2 finalist spec resuming from Round 1's 4.25B stable trunk to 15.0B."""
    spec = build_hargrave_round1_spec(
        arm_key,
        data_mix=data_mix,
        seed=seed,
        stable_tokens=additional_stable_tokens,
        total_tokens=additional_total_tokens,
        batch_tokens=batch_tokens,
    )
    spec["name"] = f"400m@hargrave-r2-15b-{arm_key}-s{seed}"
    spec["ship"] = f"Hargrave 400M Option B (Round 2 · 4.25B -> 15B Finalist): {arm_key}"
    spec["chartered"]["note"] = (
        f"Option B Round 2 finalist resumed from {parent_run} step {parent_step} (4.25B stable trunk): "
        "8.50B stable plateau + 2.25B linear cooldown to 15.0B cumulative tokens."
    )
    spec["optim"]["warmup_steps"] = 100  # gentle re-warm when resuming plateau trunk
    spec["seeded_from"] = {
        "run": parent_run,
        "step": int(parent_step),
        "use_ema": False,
    }
    spec["phases"][0]["name"] = "r2-stable-12.75b"
    spec["phases"][1]["name"] = "r2-cooldown-15b"
    return spec


def audit_specs(specs: dict[str, dict[str, Any]], *, check_iso_param: bool = True) -> dict[str, Any]:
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

            # Check 128-element Tensor Core alignment on meta device (zero RAM!)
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

            if check_iso_param and total_p > 400_000_000:
                report["ok"] = False
                report["errors"].append(f"{key}: total params {total_p:,} exceeds 400,000,000 ceiling")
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


def print_cost_budget(gpu_rate_low: float = 0.45, gpu_rate_high: float = 0.64) -> None:
    """Print exact Option B GPU-hour & USD estimates from live RTX 5090 measured speeds."""
    print("\n=== Hargrave 400M Option B Cost Estimate (Live Measured RTX 5090 Speeds) ===")
    r1_hrs = 0.0
    for arm in (
        "arm0-control-gdn", "arm1-kda-attnres", "arm2-mhc-kda", "arm3-latentmoe-gdn",
        "arm4-path-fox-gdn", "arm5-loglinear-lookouts", "arm6-gdn2-lookouts",
    ):
        tps = MEASURED_5090_TOK_S[arm]
        hrs = 5_000_000_000 / tps / 3600.0
        r1_hrs += hrs
        print(
            f"  R1 (5B)  {arm:24s} | {tps:7,.0f} tok/s | {hrs:5.1f} GPU-h | "
            f"${hrs * gpu_rate_low:5.2f} - ${hrs * gpu_rate_high:5.2f}"
        )
    # Round 2: 4 finalists (Control + top 3) x 10.75B additional tokens (assuming mean finalist speed ~42k tok/s)
    r2_hrs = 4 * (10_750_000_000 / 42_000.0 / 3600.0)
    sb_hrs = 15_000_000_000 / MEASURED_5090_TOK_S["stageb-kl-combo"] / 3600.0
    p0_hrs = 4 * (2_000_000_000 / 165_000.0 / 3600.0)
    tot_hrs = p0_hrs + r1_hrs + r2_hrs + sb_hrs
    print("-" * 78)
    print(f"  Phase 0 (4x2B 100M DataDecide)   | ~165k tok/s  | {p0_hrs:5.1f} GPU-h | ${p0_hrs * gpu_rate_low:5.2f} - ${p0_hrs * gpu_rate_high:5.2f}")
    print(f"  Round 1 (7x5B 400M Screen)       | avg 42.9k    | {r1_hrs:5.1f} GPU-h | ${r1_hrs * gpu_rate_low:5.2f} - ${r1_hrs * gpu_rate_high:5.2f}")
    print(f"  Round 2 (4x10.75B -> 15B Final)  | avg ~42.0k   | {r2_hrs:5.1f} GPU-h | ${r2_hrs * gpu_rate_low:5.2f} - ${r2_hrs * gpu_rate_high:5.2f}")
    print(f"  Round 3 (Stage B KL Combo 15B)   | 27.3k tok/s  | {sb_hrs:5.1f} GPU-h | ${sb_hrs * gpu_rate_low:5.2f} - ${sb_hrs * gpu_rate_high:5.2f}")
    print(f"  TOTAL (Phase 0 + R1 + R2 + StgB) |              | {tot_hrs:5.1f} GPU-h | ${tot_hrs * gpu_rate_low:6.2f} - ${tot_hrs * gpu_rate_high:6.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & audit Hargrave 400M Phase 0 + Option B bake-off specs.")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "ships/specs/hargrave-400m")
    ap.add_argument("--data-mix", type=str, default="", help="Optional JSON dict overriding locked data.mix for 400M arms")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true", help="Write spec JSON files to --out-dir")
    ap.add_argument("--preflight", action="store_true", help="Run full RunSpec/meta-param/TC-128 preflight audit")
    ap.add_argument("--round2", action="store_true", help="Generate a single Round 2 (4.25B->15B) finalist spec")
    ap.add_argument("--arm", type=str, default="", help="Arm key for --round2 or --stage-b")
    ap.add_argument("--parent-run", type=str, default="", help="Round 1 parent run name for --round2")
    ap.add_argument("--parent-step", type=int, default=8106, help="Round 1 4.25B plateau step for --round2")
    ap.add_argument("--kl-layout", type=Path, default=None, help="Optional JSON layout from kl_layout_probe.py for Stage B")
    args = ap.parse_args()

    data_mix = json.loads(args.data_mix) if args.data_mix else None

    if args.round2:
        if not args.arm or not args.parent_run:
            ap.error("--round2 requires --arm and --parent-run")
        r2 = build_hargrave_round2_spec(
            args.arm, parent_run=args.parent_run, parent_step=args.parent_step, data_mix=data_mix, seed=args.seed
        )
        rep = audit_specs({args.arm: r2}, check_iso_param=True)
        if not rep["ok"]:
            print("PREFLIGHT FAILED:", rep["errors"], file=sys.stderr)
            sys.exit(1)
        if args.write:
            out = args.out_dir / "round2-15b" / f"{args.arm}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(r2, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote Round 2 spec: {out} (run_id={rep['arms'][args.arm]['run_id'][:12]})")
        else:
            print(json.dumps(r2, indent=2))
        return

    phase0_specs = {k: build_phase0_proxy_spec(k, seed=args.seed) for k in PHASE0_CANDIDATE_MIXES}
    kl_override = json.loads(args.kl_layout.read_text(encoding="utf-8")) if args.kl_layout else None
    r1_keys = [
        "arm0-control-gdn", "arm1-kda-attnres", "arm2-mhc-kda", "arm3-latentmoe-gdn",
        "arm4-path-fox-gdn", "arm5-loglinear-lookouts", "arm6-gdn2-lookouts",
    ]
    r1_specs = {k: build_hargrave_round1_spec(k, data_mix=data_mix, seed=args.seed) for k in r1_keys}
    stageb_spec = build_hargrave_round1_spec(
        "stageb-kl-combo",
        data_mix=data_mix,
        seed=args.seed,
        stable_tokens=12_750_000_000,
        total_tokens=15_000_000_000,
        kl_layout_override=kl_override,
    )

    if args.preflight or not args.write:
        rep_p0 = audit_specs(phase0_specs, check_iso_param=False)
        rep_400m = audit_specs({**r1_specs, "stageb-kl-combo": stageb_spec}, check_iso_param=True)
        print("=== Phase 0 (100M DataDecide + Olmix Proxies) Pre-Flight ===")
        for k, info in rep_p0["arms"].items():
            print(
                f"  {k:24s} | {info.get('total_params', 0) / 1e6:6.2f}M | "
                f"TC128={info.get('tc128_aligned')} | run_id={str(info.get('run_id', ''))[:12]} | ok={info.get('ok')}"
            )
        print("\n=== Hargrave 400M (Option B Round 1 + Stage B) Pre-Flight ===")
        for k, info in rep_400m["arms"].items():
            print(
                f"  {k:24s} | {info.get('total_params', 0) / 1e6:6.2f}M | "
                f"TC128={info.get('tc128_aligned')} | run_id={str(info.get('run_id', ''))[:12]} | ok={info.get('ok')}"
            )
        print_cost_budget()
        if not (rep_p0["ok"] and rep_400m["ok"]):
            print("\nPREFLIGHT ERRORS:", rep_p0["errors"] + rep_400m["errors"], file=sys.stderr)
            sys.exit(1)

    if args.write:
        p0_dir = args.out_dir / "phase0-datadecide"
        r1_dir = args.out_dir / "round1-5b"
        sb_dir = args.out_dir / "stageb-15b"
        for d in (p0_dir, r1_dir, sb_dir):
            d.mkdir(parents=True, exist_ok=True)
        for k, sp in phase0_specs.items():
            (p0_dir / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        for k, sp in r1_specs.items():
            (r1_dir / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        (sb_dir / "stageb-kl-combo.json").write_text(json.dumps(stageb_spec, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote 4 Phase-0 + 7 Round-1 + 1 Stage-B specs under {args.out_dir}")


if __name__ == "__main__":
    main()
