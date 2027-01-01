#!/usr/bin/env python3
"""Charter 333m v5+ Flagship Modular Leg Registrar & Vast Queue Launcher.

Idempotently registers a **Charter `333m` v5+** modular WSD continuation leg built via
`scripts/make_hargrave_phaseb_bicameral.py::build_continue_leg_spec(...)`, preserving:
  - exact `fleet.runs.run_id` parent reference in `seeded_from.run` and `parent_checkpoint`
  - lossless `inherit_optimizer=True` (with `warmup_steps=0`) when continuing on the same regime/LR/context
  - explicit `execution.dist_strategy = "ddp"` and `execution.grad_comm_dtype = "bf16"` for multi-card runs

Safety:
  - Defaults to `--dry-run` (validates spec via `RunSpec.from_dict`, `refuse_unsupported`,
    invariants, and optionally `liberty_machine.gate` without writing to Postgres or enqueueing jobs).
  - Writes to Postgres (`fleet.params`, `fleet.charter_versions`, `fleet.charter_stages`,
    `fleet.charter_experiments`) ONLY when passed `--register`.
  - Creates launch rows and enqueues onto `vast` queue ONLY when explicitly passed `--launch`
    (and not `--dry-run`).

Examples:
    # Offline dry-run validation (no DB writes, no Vast enqueue):
    .venv/bin/python scripts/launch_hargrave_flagship_leg.py \\
        --parent-run-id 2ef5412312eb4bed4fd30838de102f40a877ccc7 --dry-run --skip-gate

    # Register Charter 333m v5 idempotently in Postgres:
    .venv/bin/python scripts/launch_hargrave_flagship_leg.py \\
        --parent-run-id 2ef5412312eb4bed4fd30838de102f40a877ccc7 --register

    # Gate-verify & enqueue onto Vast queue:
    .venv/bin/python scripts/launch_hargrave_flagship_leg.py \\
        --parent-run-id 2ef5412312eb4bed4fd30838de102f40a877ccc7 --register --launch \\
        --said "launch Ostrom flagship modular leg"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

_PB_SCRIPT = Path(__file__).resolve().parent / "make_hargrave_phaseb_bicameral.py"
_spec_pb = importlib.util.spec_from_file_location("_hargrave_phaseb_bicameral_leg", _PB_SCRIPT)
assert _spec_pb is not None and _spec_pb.loader is not None
pb = importlib.util.module_from_spec(_spec_pb)
_spec_pb.loader.exec_module(pb)

from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.kernel.step_torch import refuse_unsupported  # noqa: E402

CHARTER_KEY = "333m"
TOKENISER_ID = pb.DOLMA2_TOKENISER_ID


def _canonical_finalist(finalist: str) -> str:
    return pb.SHORT_KEY_TO_FINALIST.get(finalist, finalist)


def _corpus_build_id(leg: int, regime: str) -> str:
    return f"hargrave-flagship-leg{int(leg):02d}-{regime}-dolma2-v1"


def _arm_key(finalist: str, leg: int, regime: str, arm_suffix: str = "") -> str:
    base = f"{_canonical_finalist(finalist)}-leg{int(leg):02d}-{regime}"
    suf = str(arm_suffix or "").strip().lstrip("-")
    return f"{base}-{suf}" if suf else base


def _stage_model_cols(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_family": model.get("family"),
        "model_backend": model.get("backend"),
        "model_preset": model.get("preset"),
        "model_layers": model.get("layers"),
        "model_width": model.get("width"),
        "model_heads": model.get("heads"),
        "model_kv_heads": model.get("kv_heads"),
        "model_head_dim": model.get("head_dim"),
        "model_ffn_ratio": model.get("ffn_ratio"),
        "model_context": model.get("context"),
        "model_feed_forward": model.get("feed_forward"),
        "model_norm": model.get("norm"),
        "model_positions": model.get("positions"),
        "model_qk_norm": model.get("qk_norm"),
        "model_value_residual": model.get("value_residual"),
        "model_attn_gate": model.get("attn_gate"),
        "model_doc_mask": model.get("doc_mask"),
        "model_mtp": model.get("mtp"),
        "model_layout": json.dumps(model.get("layout") or []),
    }


def build_leg_delta(spec: dict[str, Any], parent_run_id: str, parent_step: int) -> dict[str, Any]:
    """Collect the complete `fleet.charter_experiments.delta` dictionary for a modular leg."""
    model = spec.get("model") or {}
    optim = spec.get("optim") or {}
    seeded = spec.get("seeded_from") or {}
    execution = spec.get("execution") or {}

    delta: dict[str, Any] = {
        "model.layout": model["layout"],
        "model.kv_heads": model["kv_heads"],
        "model.ffn_ratio": model["ffn_ratio"],
        "optim.lr": optim["lr"],
        "optim.muon": optim["muon"],
        "optim.warmup_steps": optim["warmup_steps"],
        "seeded_from": {
            "run": str(parent_run_id),
            "step": int(parent_step),
            "use_ema": bool(seeded.get("use_ema", False)),
            "inherit_optimizer": bool(seeded.get("inherit_optimizer", False)),
        },
    }
    if "mhc" in model:
        delta["model.mhc"] = model["mhc"]
    if "attn_res" in model:
        delta["model.attn_res"] = model["attn_res"]
    if "mtp_token_frac" in optim:
        delta["optim.mtp_token_frac"] = optim["mtp_token_frac"]
    if "mtp_weight" in optim:
        delta["optim.mtp_weight"] = optim["mtp_weight"]
    if "fp8" in optim and optim["fp8"] != "auto":
        delta["optim.fp8"] = optim["fp8"]
    if optim.get("ema"):
        delta["optim.ema"] = optim["ema"]
    if "micro_batch" in optim:
        delta["optim.micro_batch"] = optim["micro_batch"]
    for k, v in execution.items():
        delta[f"execution.{k}"] = v
    return delta


def assert_leg_invariants(
    spec: dict[str, Any],
    *,
    parent_run_id: str,
    parent_step: int,
    expected_inherit_opt: bool,
    cards: int,
) -> None:
    """Assert critical continuation & multi-card DDP invariants on a leg RunSpec."""
    seeded = spec.get("seeded_from") or {}
    if seeded.get("run") != parent_run_id:
        raise AssertionError(f"seeded_from.run mismatch: got {seeded.get('run')!r}, expected {parent_run_id!r}")
    if int(seeded.get("step", -1)) != int(parent_step):
        raise AssertionError(f"seeded_from.step mismatch: got {seeded.get('step')!r}, expected {int(parent_step)!r}")
    if bool(seeded.get("inherit_optimizer")) != bool(expected_inherit_opt):
        raise AssertionError(
            f"seeded_from.inherit_optimizer mismatch: got {bool(seeded.get('inherit_optimizer'))}, expected {bool(expected_inherit_opt)}"
        )
    if int(cards) > 1:
        ex = spec.get("execution") or {}
        if ex.get("dist_strategy") != "ddp":
            raise AssertionError(f"expected execution.dist_strategy=='ddp' for cards={cards}, got {ex.get('dist_strategy')!r}")
        if ex.get("grad_comm_dtype") != "bf16":
            raise AssertionError(f"expected execution.grad_comm_dtype=='bf16' for cards={cards}, got {ex.get('grad_comm_dtype')!r}")
    if int(spec.get("cards", 1)) != int(cards):
        raise AssertionError(f"cards mismatch: got {spec.get('cards')!r}, expected {int(cards)!r}")


def validate_leg_spec(
    spec: dict[str, Any],
    *,
    parent_run_id: str,
    parent_step: int,
    cards: int,
    run_gate: bool = True,
) -> dict[str, Any]:
    """Validate a single modular leg spec against RunSpec, refuse_unsupported, invariants, and optional gate."""
    parsed = RunSpec.from_dict(spec)
    parsed.check_backend("torch")
    refuse_unsupported(spec)
    expected_inherit = bool((spec.get("seeded_from") or {}).get("inherit_optimizer", False))
    assert_leg_invariants(
        spec,
        parent_run_id=parent_run_id,
        parent_step=parent_step,
        expected_inherit_opt=expected_inherit,
        cards=cards,
    )
    notes: list[Any] = []
    if run_gate:
        import nothingup.corpus  # noqa: F401
        import nothingup.eval  # noqa: F401
        import nothingup.viable  # noqa: F401
        from nothingup.viable import cloud_env, liberty_machine

        cloud_env.ensure_pg_env(required=True)
        notes = list(liberty_machine.gate(spec) or [])
    ex = spec.get("execution") or {}
    optim = spec.get("optim") or {}
    first_phase = (spec.get("phases") or [{}])[0]
    delta = build_leg_delta(spec, parent_run_id, parent_step)
    return {
        "ok": True,
        "name": spec["name"],
        "run_id": parsed.run_id,
        "parent_run_id": parent_run_id,
        "parent_step": int(parent_step),
        "cards": int(spec.get("cards", 1)),
        "gpu": spec.get("gpu"),
        "dist_strategy": ex.get("dist_strategy"),
        "grad_comm_dtype": ex.get("grad_comm_dtype"),
        "grad_overlap": ex.get("grad_overlap"),
        "selective_ckpt": ex.get("selective_ckpt"),
        "compile_mode": ex.get("compile_mode"),
        "micro_batch": optim.get("micro_batch"),
        "fp8": optim.get("fp8"),
        "enable_ema": bool(optim.get("ema")),
        "mtp_weight": optim.get("mtp_weight"),
        "context": int((spec.get("model") or {}).get("context", 0)),
        "inherit_optimizer": expected_inherit,
        "warmup_steps": int(optim.get("warmup_steps", 0)),
        "phase_schedule": first_phase.get("schedule"),
        "phase_lr_scale": first_phase.get("lr_scale"),
        "delta_keys": sorted(delta.keys()),
        "gate_notes": len(notes),
    }


def register_leg_charter(
    spec: dict[str, Any],
    *,
    finalist: str,
    leg: int,
    regime: str,
    version: int,
    parent_run_id: str,
    parent_step: int,
    tokens: int,
    seed: int,
    cards: int,
    gpu: str,
    max_usd_per_hr: float,
    spend_cap_usd: float,
    arm_suffix: str = "",
) -> dict[str, Any]:
    """Idempotently register Charter 333m v5+, its modular leg stage, and arm delta in Postgres."""
    from sqlalchemy import text

    import nothingup.corpus  # noqa: F401
    import nothingup.eval  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.viable import charter_catalogue, cloud_env, store

    cloud_env.ensure_pg_env(required=True)
    # Ensure fleet.params carries every key referenced by delta before inserting charter_experiments.
    charter_catalogue.seed(update=True)

    fk = _canonical_finalist(finalist)
    meta = pb.PHASEB_FINALISTS[fk]
    arm_key = _arm_key(fk, leg, regime, arm_suffix)
    corpus_build_id = _corpus_build_id(leg, regime)
    parent_checkpoint = f"{parent_run_id}@{int(parent_step)}"
    parent_use_ema = bool((spec.get("seeded_from") or {}).get("use_ema", False))
    stage_max_hr = round(float(max_usd_per_hr) * int(cards), 2)
    label = f"Hargrave 333M — {meta['display_name']} Leg {int(leg):02d} ({regime.upper()} · {tokens / 1e9:.1f}B WSD)"
    note = (
        f"Modular Leg {int(leg):02d} ({regime.upper()}) continuation from {parent_checkpoint}; "
        f"{tokens / 1e9:.1f}B tokens, cards={int(cards)} ({gpu}), "
        f"inherit_optimizer={bool((spec.get('seeded_from') or {}).get('inherit_optimizer', False))}, "
        f"warmup_steps={int((spec.get('optim') or {}).get('warmup_steps', 0))}."
    )
    delta = build_leg_delta(spec, parent_run_id, parent_step)
    settings = [{"name": k, "value": json.dumps(v)[:200]} for k, v in sorted(delta.items())]
    proves = ["seeded_from", "execution.dist_strategy", "execution.grad_comm_dtype"]

    with store.session() as s:
        v_exists = s.execute(
            text("select 1 from fleet.charter_versions where charter=:c and version=:v"),
            {"c": CHARTER_KEY, "v": int(version)},
        ).first()
        if not v_exists:
            parent_v = s.execute(
                text("select coalesce(max(version), 1) from fleet.charter_versions where charter=:c"),
                {"c": CHARTER_KEY},
            ).scalar()
            s.execute(
                text(
                    """
                    insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label)
                    values (:c, :v, :parent, 'draft', :note, 'justin', :label)
                    """
                ),
                {"c": CHARTER_KEY, "v": int(version), "parent": parent_v, "note": note, "label": label},
            )
            s.execute(
                text(
                    """
                    insert into fleet.charter_stages (
                        charter, version, ordinal, name, seed, parent_checkpoint, parent_use_ema,
                        stage_kind, tokeniser_id, corpus_build_id,
                        model_family, model_backend, model_preset, model_layers, model_width,
                        model_heads, model_kv_heads, model_head_dim, model_ffn_ratio, model_context,
                        model_feed_forward, model_norm, model_positions, model_qk_norm,
                        model_value_residual, model_attn_gate, model_doc_mask, model_mtp, model_layout,
                        optim, phases, data, eval, checkpoint, rl,
                        gpu, cards, max_usd_per_hr, spend_cap_usd
                    ) values (
                        :c, :v, 1, :stage_name, :seed, :parent_checkpoint, :parent_use_ema,
                        'pretrain', :tok, :cb,
                        :model_family, :model_backend, :model_preset, :model_layers, :model_width,
                        :model_heads, :model_kv_heads, :model_head_dim, :model_ffn_ratio, :model_context,
                        :model_feed_forward, :model_norm, :model_positions, :model_qk_norm,
                        :model_value_residual, :model_attn_gate, :model_doc_mask, :model_mtp, cast(:model_layout as jsonb),
                        cast(:optim as jsonb), cast(:phases as jsonb), cast(:data as jsonb),
                        cast(:eval as jsonb), cast(:checkpoint as jsonb), null,
                        :gpu, :cards, :max_hr, :cap
                    )
                    on conflict (charter, version, ordinal) do nothing
                    """
                ),
                {
                    "c": CHARTER_KEY,
                    "v": int(version),
                    "stage_name": f"flagship-leg{int(leg):02d}-{regime}",
                    "seed": int(seed),
                    "parent_checkpoint": parent_checkpoint,
                    "parent_use_ema": parent_use_ema,
                    "tok": TOKENISER_ID,
                    "cb": corpus_build_id,
                    **_stage_model_cols(spec["model"]),
                    "optim": json.dumps(spec["optim"]),
                    "phases": json.dumps(spec["phases"]),
                    "data": json.dumps(spec["data"]),
                    "eval": json.dumps(spec["eval"]),
                    "checkpoint": json.dumps(spec["checkpoint"]),
                    "gpu": str(gpu),
                    "cards": int(cards),
                    "max_hr": stage_max_hr,
                    "cap": float(spend_cap_usd),
                },
            )
            s.execute(
                text("update fleet.charter_versions set status='retired' where charter=:c and status='current'"),
                {"c": CHARTER_KEY},
            )
            s.execute(
                text("update fleet.charter_versions set status='current' where charter=:c and version=:v"),
                {"c": CHARTER_KEY, "v": int(version)},
            )

        s.execute(
            text(
                """
                insert into fleet.charter_experiments (
                    charter, key, ordinal, role, name, settings, spec, why, expect,
                    rigged, label, metric, better, bar, kind, proves, version, delta,
                    seeds, model, base, token_cap, spend_cap, stage_ordinal
                ) values (
                    :c, :k, 1, 'arm', :name, cast(:settings as jsonb), :spec, :why, :expect,
                    false, null, 'eval/task_bpb/bpb_mean', 'lower', null, 'hull_experiment',
                    :proves, :v, cast(:delta as jsonb), :seeds, null, null, :tcap, :scap, 1
                )
                on conflict (charter, key) do nothing
                """
            ),
            {
                "c": CHARTER_KEY,
                "k": arm_key,
                "name": f"{meta['display_name']} Leg {int(leg):02d} ({regime.upper()} · {tokens / 1e9:.1f}B)",
                "settings": json.dumps(settings),
                "spec": f"{CHARTER_KEY}@c{int(version)}-s1-{arm_key}-s{int(seed)}",
                "why": f"Zero-waste modular WSD leg {int(leg):02d} ({regime.upper()}) from {parent_checkpoint}.",
                "expect": "Smooth plateau continuation with lossless optimizer state inheritance and bf16 DDP scaling.",
                "proves": proves,
                "v": int(version),
                "delta": json.dumps(delta),
                "seeds": [int(seed)],
                "tcap": int(tokens),
                "scap": float(spend_cap_usd),
            },
        )
    print(f"Registered Charter {CHARTER_KEY} v{version} ({label}) arm={arm_key} max_usd_per_hr={stage_max_hr:.2f}.")
    return {
        "charter": CHARTER_KEY,
        "version": int(version),
        "arm": arm_key,
        "corpus_build_id": corpus_build_id,
        "parent_checkpoint": parent_checkpoint,
        "max_usd_per_hr": stage_max_hr,
        "spend_cap_usd": float(spend_cap_usd),
    }


def launch_and_queue_leg(
    *,
    finalist: str,
    leg: int,
    regime: str,
    version: int,
    parent_run_id: str,
    parent_step: int,
    expected_inherit_opt: bool,
    seed: int,
    cards: int,
    gpu: str,
    said: str,
    dry_run: bool = True,
    arm_suffix: str = "",
) -> dict[str, Any]:
    """Create the immutable launch row, verify invariants + gate, and optionally enqueue onto Vast."""
    import nothingup.corpus  # noqa: F401
    import nothingup.eval  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.viable import charter_stages, cloud_env, liberty_machine, spec_store
    from nothingup.viable.s2_coordination import queue_store

    cloud_env.ensure_pg_env(required=True)
    arm_key = _arm_key(finalist, leg, regime, arm_suffix)
    row = charter_stages.launch(
        CHARTER_KEY,
        int(version),
        1,
        variant=arm_key,
        seed=int(seed),
        queue=False,
        gpu=str(gpu),
        cards=int(cards),
    )
    # charter_stages.launch writes gpu/cards onto the persisted spec in spec_store (leaving immutable row["spec"] without machine settings).
    persisted = spec_store.get_spec(row["spec"]["name"])
    spec = dict(persisted if persisted is not None else row["spec"])
    if "cards" not in spec and row.get("cards") is not None:
        spec["cards"] = row["cards"]
    if "gpu" not in spec and row.get("gpu") is not None:
        spec["gpu"] = row["gpu"]
    RunSpec.from_dict(spec)
    refuse_unsupported(spec)
    assert_leg_invariants(
        spec,
        parent_run_id=parent_run_id,
        parent_step=parent_step,
        expected_inherit_opt=expected_inherit_opt,
        cards=int(cards),
    )
    notes = list(liberty_machine.gate(spec) or [])
    q_line = f"vast: voyages/{spec['name']}"
    status = "dry-run"
    if not dry_run:
        queued_existing = {r["text"] for r in queue_store.lines()}
        if q_line in queued_existing:
            status = "already-queued"
        else:
            queue_store.add(q_line, by=f"justin: {said}")
            status = "queued"
    print(f"  [{status:14s}] {q_line:58s} launch_id={row['launch_id'][:12]} gate_notes={len(notes)}")
    return {
        "variant": arm_key,
        "name": spec["name"],
        "launch_id": row["launch_id"],
        "queue_line": q_line,
        "status": status,
        "gate_notes": len(notes),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Register & optionally launch a Charter 333m v5+ Flagship modular leg.")
    ap.add_argument("--finalist", default="phaseb-synthesis")
    ap.add_argument("--leg", type=int, default=1)
    ap.add_argument("--regime", choices=["1a", "1b"], default="1a")
    ap.add_argument("--version", type=int, default=None, help="Charter version (default: 4 + leg).")
    ap.add_argument("--parent-run-id", required=True, help="Exact fleet.runs.run_id of the parent checkpoint.")
    ap.add_argument("--parent-step", type=int, default=4864)
    ap.add_argument("--tokens", type=int, default=2_500_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cards", type=int, default=2)
    ap.add_argument("--gpu", default="RTX 5090")
    ap.add_argument("--max-usd-per-hr", type=float, default=0.55, help="Per-GPU USD/hr cap (stage stores round(rate * cards, 2)).")
    ap.add_argument("--spend-cap-usd", type=float, default=25.0)
    ap.add_argument("--lr-mult", type=float, default=None, help="Optional LR multiplier override (omit to keep inherit_optimizer=True).")
    ap.add_argument("--selective-ckpt", choices=("off", "ffn_only", "cheap_ops", "full"), default=None, help="Optional selective activation checkpointing mode.")
    ap.add_argument("--cum-tokens", type=int, default=None, help="Cumulative tokens entering this leg (enables lossless Stage 1B wsd-slope phase glide).")
    ap.add_argument("--lr-scale-start", type=float, default=None, help="Explicit phase start lr_scale.")
    ap.add_argument("--lr-scale-end", type=float, default=None, help="Explicit phase end lr_scale.")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--fp8", default="auto", help="FP8 mode ('auto', 'rowwise', 'tensorwise', or 'false'/'bf16'/'off').")
    ap.add_argument("--enable-ema", action="store_true", help="Enable CPU shadow EMA weights on this leg.")
    ap.add_argument("--mtp-weight", type=float, default=None, help="Optional MTP auxiliary loss weight override.")
    ap.add_argument("--context", type=int, default=None, help="Optional context length override (2048 or 4096).")
    ap.add_argument("--megashard-uri", default=None)
    ap.add_argument("--no-inherit-optimizer", action="store_true")
    ap.add_argument("--register", action="store_true", help="Seed catalogue and register Charter version/stage/arm in Postgres.")
    ap.add_argument("--launch", action="store_true", help="Create launch row, verify invariants + gate, and enqueue onto Vast.")
    ap.add_argument("--dry-run", action="store_true", help="Validate without writing to Postgres or enqueueing.")
    ap.add_argument("--skip-gate", action="store_true", help="Skip Postgres-backed liberty_machine.gate during offline dry-run.")
    ap.add_argument("--arm-suffix", default="", help="Optional suffix appended to charter experiment arm key (e.g. 'mb8k' when revising an unsailed draft).")
    ap.add_argument("--said", default="launch Ostrom flagship modular leg")
    args = ap.parse_args(argv)

    version = int(args.version) if args.version is not None else (4 + int(args.leg))
    inherit_override: bool | None = False if args.no_inherit_optimizer else None
    spec = pb.build_continue_leg_spec(
        finalist=args.finalist,
        leg=args.leg,
        parent_run=args.parent_run_id,
        parent_step=args.parent_step,
        tokens=args.tokens,
        regime=args.regime,
        context=args.context,
        mtp_weight=args.mtp_weight,
        lr_mult=args.lr_mult,
        selective_ckpt=args.selective_ckpt,
        cum_tokens=args.cum_tokens,
        lr_scale_start=args.lr_scale_start,
        lr_scale_end=args.lr_scale_end,
        micro_batch=args.micro_batch,
        seed=args.seed,
        megashard_uri=args.megashard_uri,
        inherit_optimizer=inherit_override,
        cards=args.cards,
        gpu=args.gpu,
        fp8=pb._parse_fp8_arg(args.fp8),
        enable_ema=bool(args.enable_ema),
    )
    expected_inherit_opt = bool((spec.get("seeded_from") or {}).get("inherit_optimizer", False))
    do_dry_run = args.dry_run or (not args.register and not args.launch)

    if do_dry_run and not args.register and not args.launch:
        rep = validate_leg_spec(
            spec,
            parent_run_id=args.parent_run_id,
            parent_step=args.parent_step,
            cards=args.cards,
            run_gate=not args.skip_gate,
        )
        payload = {
            "mode": "dry-run",
            "charter": CHARTER_KEY,
            "version": version,
            "arm": _arm_key(args.finalist, args.leg, args.regime, args.arm_suffix),
            "corpus_build_id": _corpus_build_id(args.leg, args.regime),
            "max_usd_per_hr": round(float(args.max_usd_per_hr) * int(args.cards), 2),
            "spend_cap_usd": float(args.spend_cap_usd),
            **rep,
        }
        print(json.dumps(payload, indent=2))
        return 0 if rep["ok"] else 1

    if args.register:
        register_leg_charter(
            spec,
            finalist=args.finalist,
            leg=args.leg,
            regime=args.regime,
            version=version,
            parent_run_id=args.parent_run_id,
            parent_step=args.parent_step,
            tokens=args.tokens,
            seed=args.seed,
            cards=args.cards,
            gpu=args.gpu,
            max_usd_per_hr=args.max_usd_per_hr,
            spend_cap_usd=args.spend_cap_usd,
            arm_suffix=args.arm_suffix,
        )

    if args.launch:
        launch_and_queue_leg(
            finalist=args.finalist,
            leg=args.leg,
            regime=args.regime,
            version=version,
            parent_run_id=args.parent_run_id,
            parent_step=args.parent_step,
            expected_inherit_opt=expected_inherit_opt,
            seed=args.seed,
            cards=args.cards,
            gpu=args.gpu,
            said=args.said,
            dry_run=args.dry_run,
            arm_suffix=args.arm_suffix,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
