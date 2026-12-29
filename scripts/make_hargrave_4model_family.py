#!/usr/bin/env python3
"""Hargrave 4-Model Shared-Trunk Family & $10-$15 OLMo-3 Logit-Distillation Pilot Spec Generator.

Emits validated JSON RunSpecs on AI2's Apache-2.0 `dolma2` (`100,352`) vocabulary:
  - `--mode pilot`: 4-way `~1B`-token logit-distillation pilot (`no-kd`, `olmo3-7b-base`,
    `olmo3-32b-base`, `olmo3-50-50-blend`) on the winning 333M `embed_dim=512` factorised hull.
  - `--mode family`: 4-model shared-trunk Hargrave lineup (`base`, `skeptic`, `explorer`, `steward`)
    at `--scale 333m` (`embed_dim=512`, `20L x 1024w`) OR `--scale 1b` (full tied `embed_dim`,
    `24L x 1792w`): `80%` shared WSD trunk (`hargrave-base-trunk`) + `20%` 4-way late branch
    with Channel A `Olmo-3.1-32B-Instruct` shadow-logit distillation + Channel B same-init control!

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
}

PILOT_TEACHERS: dict[str, dict[str, Any]] = {
    "no-kd": {
        "note": "Control arm: pure CE + MTP-1 with zero teacher distillation.",
        "distill_topk": None,
    },
    "olmo3-7b-base": {
        "note": "Top-64 logit distillation from Apache-2.0 allenai/Olmo-3-1025-7B.",
        "path": "az://thorp-shards/topk/dolma2-olmo3-7b-base-k64",
    },
    "olmo3-32b-base": {
        "note": "Top-64 logit distillation from Apache-2.0 allenai/Olmo-3-1125-32B.",
        "path": "az://thorp-shards/topk/dolma2-olmo3-32b-base-k64",
    },
    "olmo3-50-50-blend": {
        "note": "Top-64 probability-space 50/50 blend of Olmo-3-1025-7B + Olmo-3-1125-32B.",
        "path": "az://thorp-shards/topk/dolma2-olmo3-50-50-blend-k64",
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


def _build_model_cfg(hull: str, scale: str) -> dict[str, Any]:
    if hull not in HULL_TO_ARM:
        raise KeyError(f"unknown hull {hull!r}; known: {sorted(HULL_TO_ARM)}")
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
        # Strictly Sub-1B (<= 1,000M deployed across all 4 hulls!) with full tied embeddings at width=1536
        # (12 heads x 128 head_dim, ffn_ratio=2.5 -> 3840, exact 128-multiple TensorCore alignment).
        model_1b = copy.deepcopy(base_333m)
        model_1b.pop("embed_dim", None)
        model_1b["preset"] = "1b"
        model_1b["layers"] = 24
        model_1b["width"] = 1536
        model_1b["heads"] = 12
        model_1b["kv_heads"] = 2
        model_1b["head_dim"] = 128
        model_1b["ffn_ratio"] = 2.5  # 1536 * 2.5 = 3840 (exact 128-multiple)
        if "attn_res" in model_1b:
            model_1b["attn_res"] = {"block": 4}  # 24 / 4 = 6 exact blocks
        # Adapt 4:1 layout from 20L -> 24L (keep same linear/attention mixer species)
        lin_template = copy.deepcopy(base_333m["layout"][0])
        attn_template = copy.deepcopy(base_333m["layout"][4])
        for tmpl in (lin_template, attn_template):
            if "deltanet" in tmpl:
                tmpl["deltanet"]["heads"] = 12
                tmpl["deltanet"]["head_dim"] = 128
        model_1b["layout"] = [
            copy.deepcopy(attn_template) if (i % 5 == 4) else copy.deepcopy(lin_template)
            for i in range(24)
        ]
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
        "mtp_weight": 0.1,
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
                "save_checkpoint": True,
            },
            {
                "name": "wsd-cooldown",
                "until_tokens": int(tokens),
                "context": 2048,
                "batch_tokens": int(batch_tokens),
                "schedule": "linear",
                "lr_scale": [1.0, 0.05],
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
        "execution": _bakeoff._execution_block(tensor_core_align=128),
    }
    if seeded_from is not None:
        spec["seeded_from"] = dict(seeded_from)
    return spec


def build_pilot_specs(
    *,
    hull: str = "gdn2-lookouts",
    seed: int = 42,
    tokens: int = 1_000_000_000,
    batch_tokens: int = 524_288,
    alpha: float = 0.5,
    temperature: float = 1.0,
    kl_mode: str = "forward",
    megashard_uri: str = DOLMA2_MEGASHARD_DEFAULT,
) -> dict[str, dict[str, Any]]:
    """Build the 4-way ~1B-token $10-$15 OLMo-3 logit-distillation pilot specs on `dolma2-100352`."""
    stable = int(tokens * 0.85)
    specs: dict[str, dict[str, Any]] = {}
    for arm_key, meta in PILOT_TEACHERS.items():
        dtk = (
            None
            if "path" not in meta
            else {
                "path": meta["path"],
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
            arm_tag=f"pilot-{arm_key}",
            kind="experiment",
            note=meta["note"],
            megashard_uri=megashard_uri,
            distill_topk=dtk,
        )
    return specs


def build_family_specs(
    *,
    hull: str = "gdn2-lookouts",
    scale: str = "333m",
    seed: int = 42,
    total_tokens: int | None = None,
    trunk_frac: float = 0.80,
    batch_tokens: int | None = None,
    alpha: float = 0.5,
    temperature: float = 1.0,
    kl_mode: str | None = None,
    megashard_uri: str = DOLMA2_MEGASHARD_DEFAULT,
    topk_prefix: str = "az://thorp-shards/topk/dolma2-olmo31-32b-instruct-k64",
) -> dict[str, Any]:
    """Build the 4-model shared-trunk Hargrave lineup (`base`, `skeptic`, `explorer`, `steward`) + Channel B control."""
    if not (0.5 <= trunk_frac < 1.0):
        raise ValueError(f"trunk_frac must lie in [0.5, 1.0), got {trunk_frac}")
    tot = int(total_tokens if total_tokens is not None else (8_000_000_000 if scale == "333m" else 20_000_000_000))
    bt = int(batch_tokens if batch_tokens is not None else (524_288 if scale == "333m" else 1_048_576))
    trunk_tok = int(tot * trunk_frac)
    branch_tok = tot - trunk_tok
    trunk_step = max(1, trunk_tok // bt)
    trunk_run = f"{scale}@hargrave-base-trunk-{hull}-s{seed}"

    trunk_spec = _base_run_spec(
        name=trunk_run,
        ship=f"Hargrave {scale.upper()} Shared WSD Trunk ({hull}, {trunk_frac * 100:.0f}% tokens)",
        hull=hull,
        scale=scale,
        seed=seed,
        tokens=trunk_tok,
        stable_tokens=trunk_tok,
        batch_tokens=bt,
        arm_tag="hargrave-base-trunk",
        kind="base",
        note=f"Shared WSD stable plateau ({trunk_tok:,} tok) feeding 4-way late branch (base/skeptic/explorer/steward).",
        megashard_uri=megashard_uri,
        distill_topk={
            "path": "az://thorp-shards/topk/dolma2-olmo3-50-50-blend-k64",
            "alpha": float(alpha),
            "temperature": float(temperature),
            "kl_mode": kl_mode or "forward",
        },
    )

    run_specs: dict[str, dict[str, Any]] = {"hargrave-base-trunk": trunk_spec}
    for persona in ("base", "skeptic", "explorer", "steward"):
        p_cfg = HARGRAVE_PERSONAS[persona]
        p_kl = kl_mode or str(p_cfg["kl_mode"])
        p_temp = float(p_cfg["temperature"] if temperature == 1.0 else temperature)
        dtk = {
            "path": f"{topk_prefix}-{persona}",
            "alpha": float(alpha),
            "temperature": p_temp,
            "kl_mode": p_kl,
        }
        run_specs[f"hargrave-{persona}"] = _base_run_spec(
            name=f"{scale}@hargrave-{persona}-{hull}-s{seed}",
            ship=f"{p_cfg['label']} {scale.upper()} ({hull}, 20% Channel A branch)",
            hull=hull,
            scale=scale,
            seed=seed,
            tokens=branch_tok,
            stable_tokens=0,  # pure linear cooldown branch from WSD plateau
            batch_tokens=bt,
            arm_tag=f"hargrave-{persona}",
            kind="fitout",
            note=f"{p_cfg['description']} Resumed from {trunk_run}@{trunk_step}.",
            megashard_uri=megashard_uri,
            distill_topk=dtk,
            seeded_from={"run": trunk_run, "step": trunk_step, "use_ema": False},
        )

    channel_b_control = {
        "kind": "channel_b_subliminal_control",
        "reference": "Cloud et al. 2025 (same-init subliminal trait transmission)",
        "scale": scale,
        "hull": hull,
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
    ap.add_argument("--hull", choices=tuple(HULL_TO_ARM.keys()), default="gdn2-lookouts")
    ap.add_argument("--scale", choices=("333m", "1b"), default="333m")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--trunk-frac", type=float, default=0.80)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--kl-mode", choices=("forward", "reverse", "jsd"), default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    if args.mode == "pilot":
        specs = build_pilot_specs(
            hull=args.hull,
            seed=args.seed,
            tokens=int(args.tokens or 1_000_000_000),
            alpha=args.alpha,
            temperature=args.temperature,
            kl_mode=args.kl_mode or "forward",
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
