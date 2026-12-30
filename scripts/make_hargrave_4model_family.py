#!/usr/bin/env python3
"""Hargrave 4-Model Shared-Trunk Family & $10-$15 OLMo-3 Logit-Distillation Pilot Spec Generator.

Emits validated JSON RunSpecs on AI2's Apache-2.0 `dolma2` (`100,352`) vocabulary:
  - `--mode pilot`: 4-way `~1B`-token logit-distillation pilot (`no-kd`, `olmo3-7b-base`,
    `olmo3-32b-base`, `olmo3-50-50-blend`) on the winning 333M `embed_dim=512` factorised hull.
  - `--mode family`: 4-model shared-trunk Hargrave lineup (`base`, `skeptic`, `explorer`, `steward`)
    at `--scale 333m` (`embed_dim=512`, `20L x 1024w`) OR `--scale 1b` (full tied `embed_dim`,
    `24L x 1536w`): `90%` shared WSD trunk (`hargrave-base-trunk`, pure CE + 2-stage MTP by default,
    or `--trunk-distill` opt-in) + `10%` 4-way late branch with Channel A `OLMo-3-7B-Instruct`
    (or optional `Olmo-3.1-32B-Instruct`) top-32 shadow-logit distillation + Channel B same-init control!

Does NOT modify any Round 1 `333M` `32K` bake-off specs.

Examples:
    .venv/bin/python scripts/make_hargrave_4model_family.py --mode pilot --hull gdn2-lookouts --dry-run
    .venv/bin/python scripts/make_hargrave_4model_family.py --mode family --scale 333m --hull mhc-kda --dry-run
    .venv/bin/python scripts/make_hargrave_4model_family.py --mode family --scale 1b --out-dir ships/specs/hargrave-1b-family --write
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
    DOLMA2_TARGET_VOCAB,
    NOTHINGUP_DOLMA2_SPECIALS,
)
from nothingup.kernel import execution  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402
from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.kernel.step_torch import refuse_unsupported  # noqa: E402
from nothingup.kernel.subliminal import HARGRAVE_PERSONAS  # noqa: E402

_BAKEOFF_SCRIPT = Path(__file__).resolve().parent / "make_hargrave_333m_bakeoff.py"
_spec_bo = importlib.util.spec_from_file_location("_hargrave_333m_bakeoff", _BAKEOFF_SCRIPT)
assert _spec_bo is not None and _spec_bo.loader is not None
_bakeoff = importlib.util.module_from_spec(_spec_bo)
_spec_bo.loader.exec_module(_bakeoff)

DOLMA2_VOCAB = DOLMA2_TARGET_VOCAB
DOLMA2_TOKENISER_ID = "dolma2-100352-apache2-v1"
DOLMA2_MEGASHARD_DEFAULT = "az://thorp-shards/megashards/hargrave-dolma2-100352-v1"

HULL_TO_ARM: dict[str, str] = {
    "control-gdn": "arm0-control-gdn",
    "kda-attnres": "arm1-kda-attnres",
    "mhc-kda": "arm2-mhc-kda",
    "gdn2-lookouts": "arm6-gdn2-lookouts",
    "mhc-gdn2": "mhc-gdn2",
    "mhc-kda-gdn2": "mhc-kda-gdn2",
    "logos-384m": "logos-384m",
    "poiesis-384m": "poiesis-384m",
}

TEACHER_MODES: dict[str, dict[str, str]] = {
    "olmo3-7b": {
        "trunk_teacher": "allenai/Olmo-3-1025-7B",
        "trunk_prefix": "az://thorp-shards/topk/dolma2-olmo3-7b-base",
        "persona_teacher": "allenai/Olmo-3-7B-Instruct",
        "persona_prefix": "az://thorp-shards/topk/dolma2-olmo3-7b-instruct",
    },
    "olmo3-7b-32b-persona": {
        "trunk_teacher": "allenai/Olmo-3-1025-7B",
        "trunk_prefix": "az://thorp-shards/topk/dolma2-olmo3-7b-base",
        "persona_teacher": "allenai/Olmo-3.1-32B-Instruct",
        "persona_prefix": "az://thorp-shards/topk/dolma2-olmo31-32b-instruct",
    },
}

PILOT_TEACHERS: dict[str, dict[str, Any]] = {
    "no-kd": {
        "note": "Control arm: pure CE + MTP-1 with zero teacher distillation.",
        "distill_topk": None,
    },
    "olmo3-7b-base": {
        "note": "Top-{k} logit distillation from Apache-2.0 allenai/Olmo-3-1025-7B.",
        "slug": "dolma2-olmo3-7b-base",
    },
    "olmo3-32b-base": {
        "note": "Top-{k} logit distillation from Apache-2.0 allenai/Olmo-3-1125-32B.",
        "slug": "dolma2-olmo3-32b-base",
    },
    "olmo3-50-50-blend": {
        "note": "Top-{k} probability-space 50/50 blend of Olmo-3-1025-7B + Olmo-3-1125-32B.",
        "slug": "dolma2-olmo3-50-50-blend",
    },
}


def _dolma2_tokeniser_block() -> dict[str, Any]:
    return {
        "id": DOLMA2_TOKENISER_ID,
        "kind": "byte-bpe",
        "vocab": DOLMA2_VOCAB,
        "symbols": [s for s in NOTHINGUP_DOLMA2_SPECIALS if s != "<unk>"],
        "byte_fallback": True,
    }


def _optimized_execution_block(*, tensor_core_align: int = 128) -> dict[str, Any]:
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


def _flagship_mhc_base_333m(hull: str) -> dict[str, Any]:
    base_models = _bakeoff.hargrave_333m_models()
    gdn2_base = copy.deepcopy(base_models["arm6-gdn2-lookouts"])
    gdn2_layer = {
        "mixer": "gdn2",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4},
        "feed_forward": "swiglu",
    }
    kda_layer = {
        "mixer": "kda",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4, "allow_neg_eigval": True},
        "feed_forward": "swiglu",
    }
    nope_attn = {
        "mixer": "attention",
        "head_dim": 128,
        "positions": "nope",
        "feed_forward": "swiglu",
    }
    gdn2_base["embed_dim"] = 512
    gdn2_base["mhc"] = {"streams": 4, "sinkhorn_iters": 20}
    if hull == "mhc-gdn2":
        # 20L x 1024w, mHC(4,20), 16x GDN-2 + 4x NoPE, embed_dim=512, ffn_ratio=2.125 (2176, 128-aligned)
        gdn2_base["ffn_ratio"] = 2.125
        gdn2_base["layout"] = [
            copy.deepcopy(nope_attn) if (i % 5 == 4) else copy.deepcopy(gdn2_layer)
            for i in range(20)
        ]
        return gdn2_base
    if hull == "mhc-kda-gdn2":
        # Alternating 8x KDA + 8x GDN-2 + 4x NoPE, mHC(4,20), embed_dim=512, ffn_ratio=2.375 (2432, 128-aligned)
        gdn2_base["ffn_ratio"] = 2.375
        layout: list[dict[str, Any]] = []
        lin_i = 0
        for i in range(20):
            if i % 5 == 4:
                layout.append(copy.deepcopy(nope_attn))
            else:
                layout.append(copy.deepcopy(kda_layer if (lin_i % 2 == 0) else gdn2_layer))
                lin_i += 1
        gdn2_base["layout"] = layout
        return gdn2_base
    raise KeyError(f"unsupported flagship hull {hull!r}")


def _option_a_384m_hull(hull: str) -> dict[str, Any]:
    """Build Option A full-width (embed_dim=1024 omitted/tied) <400M hulls for logos-384m / poiesis-384m."""
    gdn2_base = copy.deepcopy(_bakeoff.hargrave_333m_models()["arm6-gdn2-lookouts"])
    gdn2_base.pop("embed_dim", None)
    gdn2_base["kv_heads"] = 4
    fb_cfg = {"min_half_life": 16.0, "max_half_life": 4096.0}
    kda_layer = {
        "mixer": "kda",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4, "allow_neg_eigval": True},
        "feed_forward": "swiglu",
    }
    gdn2_layer = {
        "mixer": "gdn2",
        "deltanet": {"heads": 8, "head_dim": 128, "d_conv": 4},
        "feed_forward": "swiglu",
    }
    block_linear = (kda_layer, gdn2_layer, kda_layer)
    layout: list[dict[str, Any]] = []
    for i in range(20):
        slot = i % 4
        if slot == 3:
            if i in (3, 11):
                layout.append(
                    {
                        "mixer": "attention",
                        "head_dim": 128,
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
                        "head_dim": 128,
                        "positions": "nope",
                        "feed_forward": "swiglu",
                    }
                )
        else:
            layout.append(copy.deepcopy(block_linear[slot]))
    gdn2_base["layout"] = layout
    if hull == "logos-384m":
        gdn2_base["mhc"] = {"streams": 4, "sinkhorn_iters": 20}
        gdn2_base["ffn_ratio"] = 2.375
        return gdn2_base
    if hull == "poiesis-384m":
        gdn2_base["attn_res"] = {"block": 4}
        gdn2_base["ffn_ratio"] = 2.50
        return gdn2_base
    raise KeyError(f"unsupported Option A hull {hull!r}")


def _build_model_cfg(hull: str, scale: str) -> dict[str, Any]:
    if hull not in HULL_TO_ARM:
        raise KeyError(f"unknown hull {hull!r}; known: {sorted(HULL_TO_ARM)}")
    if hull in ("logos-384m", "poiesis-384m"):
        base_384 = _option_a_384m_hull(hull)
        if scale == "333m":
            return base_384
        base_333m = base_384
    elif hull in ("mhc-gdn2", "mhc-kda-gdn2"):
        base_333m = _flagship_mhc_base_333m(hull)
        if scale == "333m":
            return base_333m
    else:
        arm_key = HULL_TO_ARM[hull]
        base_333m = copy.deepcopy(_bakeoff.hargrave_333m_models()[arm_key])
        if scale == "333m":
            # 128-aligned factorised embedding table (512-dim -> ~51.9M vs 33.6M at 32K) + trimmed FFN (-256/-384
            # channels, exact 128-multiple) so every dolma2-100352 333M hull stays right around ~326M-335M deployed.
            base_333m["embed_dim"] = 512
            base_ffn = float(base_333m.get("ffn_ratio", 3.0))
            trim = 0.25 if round(base_ffn * 1024) >= 2560 else 0.125
            base_333m["ffn_ratio"] = round(base_ffn - trim, 4)
            return base_333m

    if scale == "1b":
        # Strictly Sub-1B (<= 1,000M deployed across all hulls!) with full tied embeddings at width=1536
        # (12 heads x 128 head_dim, ffn_ratio=2.5 -> 3840, exact 128-multiple TensorCore alignment).
        model_1b = copy.deepcopy(base_333m)
        model_1b.pop("embed_dim", None)
        model_1b["preset"] = "1b"
        model_1b["layers"] = 24
        model_1b["width"] = 1536
        model_1b["heads"] = 12
        model_1b["kv_heads"] = 2
        model_1b["head_dim"] = 128
        model_1b["ffn_ratio"] = 2.5 if hull not in ("mhc-gdn2", "mhc-kda-gdn2") else 2.25
        if "attn_res" in model_1b:
            model_1b["attn_res"] = {"block": 4}  # 24 / 4 = 6 exact blocks
        # Adapt 4:1 layout from 20L -> 24L (preserving alternating KDA/GDN-2 when present)
        lin_templates = [
            copy.deepcopy(e) for e in base_333m["layout"] if e.get("mixer") != "attention"
        ]
        attn_template = copy.deepcopy(next(e for e in base_333m["layout"] if e.get("mixer") == "attention"))
        uniq_lin: list[dict[str, Any]] = []
        for lt in lin_templates:
            if lt not in uniq_lin:
                uniq_lin.append(lt)
        for tmpl in (*uniq_lin, attn_template):
            if "deltanet" in tmpl:
                tmpl["deltanet"]["heads"] = 12
                tmpl["deltanet"]["head_dim"] = 128
        layout_1b: list[dict[str, Any]] = []
        lin_i = 0
        for i in range(24):
            if i % 5 == 4:
                layout_1b.append(copy.deepcopy(attn_template))
            else:
                layout_1b.append(copy.deepcopy(uniq_lin[lin_i % len(uniq_lin)]))
                lin_i += 1
        model_1b["layout"] = layout_1b
        return model_1b

    raise ValueError(f"unsupported scale {scale!r}; expected '333m' or '1b'")


def _base_run_spec(
    *,
    name: str,
    ship: str,
    hull: str,
    scale: str,
    seed: int,
    tokens: int,
    stable_tokens: int,
    batch_tokens: int,
    arm_tag: str,
    kind: str,
    note: str,
    megashard_uri: str,
    distill_topk: dict[str, Any] | None = None,
    seeded_from: dict[str, Any] | None = None,
    lr_mult: float = 1.0,
    mtp_two_stage: bool = False,
) -> dict[str, Any]:
    eval_every = max(1, (tokens // batch_tokens) // 2)
    base_lr = (0.00065 if scale == "333m" else 0.00045) * float(lr_mult)
    muon_lr = (0.0016 if scale == "333m" else 0.0011) * float(lr_mult)
    optim: dict[str, Any] = {
        "name": "adamw+muon",
        "lr": round(base_lr, 7),
        "betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "warmup_steps": 100 if seeded_from else 250,
        "schedule": "wsd",
        "batch_tokens": int(batch_tokens),
        "grad_clip": 1.0,
        "precision": "bf16",
        "z_loss": 0.0001,
        "mtp_weight": 0.0 if stable_tokens <= 0 else 0.1,
        "fp8": "auto",
        "ema": {"decay": 0.99, "start_frac": 0.05, "every_steps": 10},
        "muon": {
            "lr": round(muon_lr, 7),
            "momentum": 0.95,
            "weight_decay": 0.05,
            "decoupled_wd": True,
            "rms_match": True,
        },
    }
    if scale == "333m" and hull == "poiesis-384m":
        optim["micro_batch"] = 16384
    if distill_topk is not None:
        optim["distill_topk"] = dict(distill_topk)

    phases: list[dict[str, Any]]
    if stable_tokens <= 0:
        phases = [
            {
                "name": "wsd-cooldown-branch",
                "until_tokens": int(tokens),
                "context": 2048,
                "batch_tokens": int(batch_tokens),
                "schedule": "linear",
                "lr_scale": [1.0, 0.05],
                "mtp_weight": 0.0,
                "save_checkpoint": True,
            }
        ]
    elif stable_tokens < tokens:
        phases = [
            {
                "name": "wsd-stable",
                "until_tokens": int(stable_tokens),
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
        ]
    elif mtp_two_stage:
        mtp_cut = int(tokens * 0.60)
        phases = [
            {
                "name": "wsd-stable-trunk-mtp",
                "until_tokens": mtp_cut,
                "context": 2048,
                "batch_tokens": int(batch_tokens),
                "schedule": "wsd",
                "lr_scale": 1.0,
                "mtp_weight": 0.1,
                "save_checkpoint": True,
            },
            {
                "name": "wsd-stable-trunk-nomtp",
                "until_tokens": int(tokens),
                "context": 2048,
                "batch_tokens": int(batch_tokens),
                "schedule": "wsd",
                "lr_scale": 1.0,
                "mtp_weight": 0.0,
                "save_checkpoint": True,
            },
        ]
    else:
        phases = [
            {
                "name": "wsd-stable-trunk",
                "until_tokens": int(tokens),
                "context": 2048,
                "batch_tokens": int(batch_tokens),
                "schedule": "wsd",
                "lr_scale": 1.0,
                "save_checkpoint": True,
            }
        ]

    spec: dict[str, Any] = {
        "name": name,
        "ship": ship,
        "seed": int(seed),
        "chartered": {
            "model": "hargrave",
            "size": scale,
            "version": 2,
            "arm": arm_tag,
            "seed": int(seed),
            "kind": kind,
            "note": note,
        },
        "tokeniser": _dolma2_tokeniser_block(),
        "data": {
            "mix": {megashard_uri: 1.0},
            "clean": "raw",
            "passes": 1,
            "licence": "commercial",
        },
        "model": _build_model_cfg(hull, scale),
        "optim": optim,
        "phases": phases,
        "eval": {
            "sets": [],
            "evaluators": list(_bakeoff.BAKEOFF_EVALUATORS),
            "every_steps": eval_every,
            "options": _bakeoff._eval_options(is_proxy=False),
        },
        "checkpoint": {
            "every_steps": eval_every,
            "every_minutes": 15,
            "keep_last": 3,
            "cloud_keep_last": 3,
            "save_plateau": True,
        },
        "execution": _optimized_execution_block(tensor_core_align=128),
    }
    if seeded_from is not None:
        spec["seeded_from"] = dict(seeded_from)
    return spec


def build_pilot_specs(
    *,
    hull: str = "mhc-gdn2",
    seed: int = 42,
    tokens: int = 1_000_000_000,
    batch_tokens: int = 524_288,
    alpha: float = 0.5,
    temperature: float = 1.0,
    kl_mode: str = "forward",
    top_k: int = 32,
    megashard_uri: str = DOLMA2_MEGASHARD_DEFAULT,
) -> dict[str, dict[str, Any]]:
    """Build the 4-way ~1B-token $10-$15 OLMo-3 logit-distillation pilot specs on `dolma2-100352`."""
    stable = int(tokens * 0.85)
    k = int(top_k)
    specs: dict[str, dict[str, Any]] = {}
    for arm_key, meta in PILOT_TEACHERS.items():
        slug = meta.get("slug")
        dtk = (
            None
            if slug is None
            else {
                "path": f"az://thorp-shards/topk/{slug}-k{k}",
                "alpha": float(alpha),
                "temperature": float(temperature),
                "kl_mode": kl_mode,
            }
        )
        specs[arm_key] = _base_run_spec(
            name=f"333m@hargrave-dolma2-pilot-{arm_key}-s{seed}",
            ship=f"Hargrave 333M OLMo-3 Logit-Distill Pilot ({hull}): {arm_key}",
            hull=hull,
            scale="333m",
            seed=seed,
            tokens=tokens,
            stable_tokens=stable,
            batch_tokens=batch_tokens,
            arm_tag=f"pilot-{hull}-{arm_key}",
            kind="experiment",
            note=str(meta["note"]).format(k=k),
            megashard_uri=megashard_uri,
            distill_topk=dtk,
        )
    return specs


def build_family_specs(
    *,
    hull: str = "mhc-gdn2",
    scale: str = "333m",
    seed: int = 42,
    total_tokens: int | None = None,
    trunk_frac: float = 0.90,
    batch_tokens: int | None = None,
    alpha: float = 0.5,
    temperature: float = 1.0,
    kl_mode: str | None = None,
    top_k: int = 32,
    teacher_mode: str = "olmo3-7b",
    trunk_distill: bool = False,
    megashard_uri: str = DOLMA2_MEGASHARD_DEFAULT,
    topk_prefix: str | None = None,
) -> dict[str, Any]:
    """Build the 4-model shared-trunk Hargrave lineup (`base`, `skeptic`, `explorer`, `steward`) + Channel B control."""
    if not (0.5 <= trunk_frac < 1.0):
        raise ValueError(f"trunk_frac must lie in [0.5, 1.0), got {trunk_frac}")
    if teacher_mode not in TEACHER_MODES:
        raise ValueError(f"unknown teacher_mode {teacher_mode!r}; expected one of {sorted(TEACHER_MODES)}")
    t_cfg = TEACHER_MODES[teacher_mode]
    k = int(top_k)
    eff_persona_prefix = topk_prefix or f"{t_cfg['persona_prefix']}-k{k}"
    tot = int(total_tokens if total_tokens is not None else (8_000_000_000 if scale == "333m" else 20_000_000_000))
    bt = int(batch_tokens if batch_tokens is not None else (524_288 if scale == "333m" else 1_048_576))
    trunk_tok = int(tot * trunk_frac)
    branch_tok = tot - trunk_tok
    trunk_step = max(1, trunk_tok // bt)
    trunk_run = f"{scale}@hargrave-base-trunk-{hull}-s{seed}"
    branch_pct = round((1.0 - trunk_frac) * 100)

    trunk_dtk = (
        {
            "path": f"{t_cfg['trunk_prefix']}-k{k}",
            "alpha": float(alpha),
            "temperature": float(temperature),
            "kl_mode": kl_mode or "forward",
        }
        if trunk_distill
        else None
    )
    trunk_kd_note = (
        f"with {t_cfg['trunk_teacher']} top-{k} KD"
        if trunk_distill
        else "pure CE + 2-stage MTP (targeted top-K KD deferred to 4-way late branches)"
    )

    trunk_spec = _base_run_spec(
        name=trunk_run,
        ship=f"Hargrave {scale.upper()} Shared WSD Trunk ({hull}, {trunk_frac * 100:.0f}% tokens)",
        hull=hull,
        scale=scale,
        seed=seed,
        tokens=trunk_tok,
        stable_tokens=trunk_tok,
        batch_tokens=bt,
        arm_tag=f"hargrave-base-trunk-{hull}",
        kind="base",
        note=(
            f"Shared WSD stable plateau ({trunk_tok:,} tok, 60% MTP-1 -> 40% pure CE), "
            f"{trunk_kd_note}, feeding 4-way late branch."
        ),
        megashard_uri=megashard_uri,
        distill_topk=trunk_dtk,
        mtp_two_stage=True,
    )

    run_specs: dict[str, dict[str, Any]] = {"hargrave-base-trunk": trunk_spec}
    for persona in ("base", "skeptic", "explorer", "steward"):
        p_cfg = HARGRAVE_PERSONAS[persona]
        p_kl = kl_mode or str(p_cfg["kl_mode"])
        p_temp = float(p_cfg["temperature"] if temperature == 1.0 else temperature)
        dtk = {
            "path": f"{eff_persona_prefix}-{persona}",
            "alpha": float(alpha),
            "temperature": p_temp,
            "kl_mode": p_kl,
        }
        run_specs[f"hargrave-{persona}"] = _base_run_spec(
            name=f"{scale}@hargrave-{persona}-{hull}-s{seed}",
            ship=f"{p_cfg['label']} {scale.upper()} ({hull}, {branch_pct}% Channel A branch)",
            hull=hull,
            scale=scale,
            seed=seed,
            tokens=branch_tok,
            stable_tokens=0,  # pure linear cooldown branch from WSD plateau (mtp_weight=0.0)
            batch_tokens=bt,
            arm_tag=f"hargrave-{persona}-{hull}",
            kind="fitout",
            note=f"{p_cfg['description']} Teacher={t_cfg['persona_teacher']} (top-{k}). Resumed from {trunk_run}@{trunk_step}.",
            megashard_uri=megashard_uri,
            distill_topk=dtk,
            seeded_from={"run": trunk_run, "step": trunk_step, "use_ema": False},
        )

    channel_b_control = {
        "kind": "channel_b_subliminal_control",
        "reference": "Cloud et al. 2025 (same-init subliminal trait transmission)",
        "scale": scale,
        "hull": hull,
        "teacher_mode": teacher_mode,
        "top_k": k,
        "source_base_run": f"{scale}@hargrave-base-{hull}-s{seed}",
        "same_init_copies": ["skeptic-b", "explorer-b", "steward-b"],
        "neutral_pack_prefix": "out/hargrave-subliminal/channel-b",
        "branches": {
            p: {
                "init_from": f"{scale}@hargrave-base-{hull}-s{seed}",
                "topk_path": f"out/hargrave-subliminal/channel-b-{p}",
                "steering_layer_frac": HARGRAVE_PERSONAS[p]["steering_layer_frac"],
                "steering_coeff": HARGRAVE_PERSONAS[p]["steering_coeff"],
            }
            for p in ("skeptic", "explorer", "steward")
        },
    }
    return {"runs": run_specs, "channel_b_control": channel_b_control}


def build_budget_plan(
    *,
    hull: str = "mhc-gdn2",
    trunk_frac: float = 0.90,
    top_k: int = 32,
    teacher_mode: str = "olmo3-7b",
) -> dict[str, Any]:
    """Build the 14-day spaced pretraining + targeted KD + post-training <$500 budget breakdown."""
    trunk_b_per_tier = {50: 50.0 * trunk_frac, 100: 100.0 * trunk_frac}
    branch_b_per_tier = {50: 50.0 * (1.0 - trunk_frac), 100: 100.0 * (1.0 - trunk_frac)}
    # Verified live Vast.ai bid unit rates ($/1B tokens) after WS1-WS4 speedups:
    # - Shared CE+MTP trunk on H100 SXM bid (~120k tok/s @ $0.80/hr) -> $1.85/B
    # - 4x Channel A KD cooldown siblings on RTX 5090 bid (~46k tok/s incl. top-K KL @ $0.275/hr) -> $1.65/B
    # - Targeted OLMo-3-7B-Instruct FP8 top-K extraction on H100/5090 bid -> $5.00/B (k<=32), $6.25/B (k>32)
    # - Optional OLMo-3.1-32B-Instruct FP8 top-K extraction on H200 bid -> $11.00/B (k<=32), $13.00/B (k>32)
    trunk_rate = 1.85
    sibling_rate = 1.65
    rate_7b = 5.00 if top_k <= 32 else 6.25
    rate_32b = 11.00 if top_k <= 32 else 13.00
    # Targeted unique KD pack tokens per sibling (cycled cleanly over the 5B/10B branch cooldowns):
    kd_slice_per_sibling = {50: 2.0, 100: 2.5}

    tiers: dict[str, Any] = {}
    for eff_b in (50, 100):
        t_tok = trunk_b_per_tier[eff_b]
        b_tok_each = branch_b_per_tier[eff_b]
        slice_b = kd_slice_per_sibling[eff_b]
        if teacher_mode == "olmo3-7b-32b-persona":
            kd_7b_b = round(slice_b, 2)  # base sibling uses OLMo-3-7B
            kd_32b_b = round(3.0 * slice_b, 2)  # skeptic / explorer / steward use OLMo-3.1-32B-Instruct
        else:
            kd_7b_b = round(4.0 * slice_b, 2)  # all 4 Channel A siblings use OLMo-3-7B-Instruct
            kd_32b_b = 0.0
        trunk_usd = round(t_tok * trunk_rate, 2)
        siblings_usd = round(4 * b_tok_each * sibling_rate, 2)
        kd_usd = round(kd_7b_b * rate_7b + kd_32b_b * rate_32b, 2)
        post_train_usd = 35.0 if eff_b == 50 else 45.0
        storage_usd = (18.0 if eff_b == 50 else 22.0) if top_k <= 32 else (28.0 if eff_b == 50 else 36.0)
        total_usd = round(trunk_usd + siblings_usd + kd_usd + post_train_usd + storage_usd, 2)
        # Spaced 14-day cash-flow: Week 1 = KD extraction + ~70% of trunk + half storage; Week 2 = remainder
        week_1_usd = round(kd_usd + 0.70 * trunk_usd + 0.50 * storage_usd, 2)
        week_2_usd = round(total_usd - week_1_usd, 2)
        tiers[f"{eff_b}B"] = {
            "effective_tokens_per_sibling_B": eff_b,
            "trunk_tokens_B": round(t_tok, 2),
            "branch_tokens_per_sibling_B": round(b_tok_each, 2),
            "kd_7b_tokens_B": kd_7b_b,
            "kd_32b_tokens_B": kd_32b_b,
            "trunk_compute_usd": trunk_usd,
            "four_sibling_branches_usd": siblings_usd,
            "teacher_kd_extraction_usd": kd_usd,
            "post_training_and_evals_usd": post_train_usd,
            "storage_and_transfer_usd": storage_usd,
            "week_1_usd": week_1_usd,
            "week_2_usd": week_2_usd,
            "daily_avg_usd": round(total_usd / 14.0, 2),
            "total_usd": total_usd,
            "under_500_usd": total_usd < 500.0,
        }
    return {
        "hull": hull,
        "teacher_mode": teacher_mode,
        "top_k": int(top_k),
        "trunk_frac": float(trunk_frac),
        "campaign_days": 14,
        "schedule": [
            {"days": "1-2", "phase": "OLMo-3 targeted teacher top-K extraction & Dolma2 megashard verification"},
            {"days": "3-9", "phase": "Shared WSD trunk (pure CE + 2-stage MTP: 60% MTP-1 -> 40% CE) on H100 SXM bid"},
            {"days": "10-12", "phase": "4-way Channel A KD cooldown branches (base/skeptic/explorer/steward) on 4x 5090 bid"},
            {"days": "13-14", "phase": "Post-training SFT/DPO/RL + deferred async evals + Channel B control"},
        ],
        "tiers": tiers,
    }


def validate_specs(specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Validate RunSpec schema, torch backend, meta-device parameter counts & 128-TC alignment."""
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
            info["run_id"] = parsed.run_id
            info["total_params"] = int(counts["total"])
            info["inference_params"] = int(counts.get("inference_total", counts.get("inference", counts["total"])))
            info["tc128_aligned"] = len(align_issues) == 0
            info["embed_dim"] = m.get("embed_dim", m["width"])
            # Tiny CPU 1-step forward + MTP smoke check to catch embed_dim/MTP shape mismatches
            # that meta-device construction alone cannot detect.
            if int(m.get("mtp") or 0) > 0:
                smoke_m = copy.deepcopy(m)
                smoke_w = 64
                smoke_h = 2
                smoke_hd = 32
                smoke_m["layers"] = 2
                smoke_m["width"] = smoke_w
                smoke_m["heads"] = smoke_h
                smoke_m["kv_heads"] = 1
                smoke_m["head_dim"] = smoke_hd
                smoke_m["context"] = 32
                if "embed_dim" in smoke_m:
                    smoke_m["embed_dim"] = 32
                if "attn_res" in smoke_m:
                    smoke_m["attn_res"] = {"block": 1}
                if isinstance(smoke_m.get("layout"), list):
                    s_layout = []
                    for entry in smoke_m["layout"][:2]:
                        ce = copy.deepcopy(entry)
                        ce["head_dim"] = smoke_hd
                        for subk in ("deltanet", "kda", "gdn2", "log_linear"):
                            if isinstance(ce.get(subk), dict):
                                ce[subk]["heads"] = smoke_h
                                ce[subk]["head_dim"] = smoke_hd
                        s_layout.append(ce)
                    smoke_m["layout"] = s_layout
                smoke_mod = registry.build(
                    smoke_m.get("family", "gpt"),
                    smoke_m["preset"],
                    128,
                    32,
                    smoke_m.get("positions", "nope"),
                    backend="torch",
                    kv_heads=1,
                    layers=2,
                    width=smoke_w,
                    heads=smoke_h,
                    **registry.hull_switches(smoke_m),
                )
                sx = torch.randint(0, 128, (1, 8), dtype=torch.long)
                sy = torch.randint(0, 128, (1, 8), dtype=torch.long)
                sh_w = smoke_mod.forward_hidden(sx, apply_embed_down=False)
                sml = smoke_mod.mtp_loss(sh_w, sy)
                if not bool(torch.isfinite(sml).item()):
                    raise RuntimeError(f"non-finite MTP smoke loss: {sml.item()}")
                sh_d = smoke_mod.embed_down(sh_w) if getattr(smoke_mod, "factorised", False) else sh_w
                if sh_d.shape[-1] != int(smoke_mod.output_weight().shape[-1]):
                    raise RuntimeError(
                        f"hidden/output_weight dim mismatch: {sh_d.shape[-1]} vs {smoke_mod.output_weight().shape[-1]}"
                    )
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate validated Hargrave OLMo-3 pilot & 4-model family specs.")
    ap.add_argument("--mode", choices=("pilot", "family"), default="pilot")
    ap.add_argument("--hull", choices=tuple(HULL_TO_ARM.keys()), default="mhc-gdn2")
    ap.add_argument("--scale", choices=("333m", "1b"), default="333m")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--trunk-frac", type=float, default=0.90)
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--teacher-mode", choices=tuple(TEACHER_MODES.keys()), default="olmo3-7b")
    ap.add_argument("--trunk-distill", action="store_true", help="Attach teacher top-K distillation to the shared WSD trunk (off by default for <$500 budget).")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--kl-mode", choices=("forward", "reverse", "jsd"), default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--budget-plan", action="store_true")
    args = ap.parse_args()

    if args.budget_plan:
        plan = build_budget_plan(
            hull=args.hull,
            trunk_frac=args.trunk_frac,
            top_k=args.top_k,
            teacher_mode=args.teacher_mode,
        )
        print(json.dumps(plan, indent=2))
        if not all(t["under_500_usd"] for t in plan["tiers"].values()):
            sys.exit(1)
        return

    if args.mode == "pilot":
        specs = build_pilot_specs(
            hull=args.hull,
            seed=args.seed,
            tokens=int(args.tokens or 1_000_000_000),
            alpha=args.alpha,
            temperature=args.temperature,
            kl_mode=args.kl_mode or "forward",
            top_k=args.top_k,
        )
        control_meta = None
    else:
        bundle = build_family_specs(
            hull=args.hull,
            scale=args.scale,
            seed=args.seed,
            total_tokens=args.tokens,
            trunk_frac=args.trunk_frac,
            alpha=args.alpha,
            temperature=args.temperature,
            kl_mode=args.kl_mode,
            top_k=args.top_k,
            teacher_mode=args.teacher_mode,
            trunk_distill=args.trunk_distill,
        )
        specs = bundle["runs"]
        control_meta = bundle["channel_b_control"]

    report = validate_specs(specs)
    summary = {
        "mode": args.mode,
        "hull": args.hull,
        "scale": "333m" if args.mode == "pilot" else args.scale,
        "vocab": DOLMA2_VOCAB,
        "ok": report["ok"],
        "errors": report["errors"],
        "arms": report["arms"],
    }
    if control_meta is not None:
        summary["channel_b_control"] = control_meta

    print(json.dumps(summary, indent=2))
    if not report["ok"]:
        sys.exit(1)

    if args.write and not args.dry_run:
        target = args.out_dir or (
            _REPO_ROOT / "ships" / "specs" / (f"hargrave-dolma2-pilot-{args.hull}" if args.mode == "pilot" else f"hargrave-{args.scale}-family-{args.hull}")
        )
        target.mkdir(parents=True, exist_ok=True)
        for k, sp in specs.items():
            (target / f"{k}.json").write_text(json.dumps(sp, indent=2) + "\n", encoding="utf-8")
        if control_meta is not None:
            (target / "channel-b-subliminal-control.json").write_text(
                json.dumps(control_meta, indent=2) + "\n", encoding="utf-8"
            )
        print(f"Wrote {len(specs)} validated specs to {target}")


if __name__ == "__main__":
    main()
