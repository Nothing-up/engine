#!/usr/bin/env python3
"""Charter 333m v4 Registrar & Vast Launcher for Hargrave Phase B Bicameral Finalists (Option A).

Idempotently registers **Charter `333m` v4**
(`Hargrave 333M — Phase B Bicameral Finalists · Option A dolma2 100K · 3.0B WSD`) using
`scripts/make_hargrave_phaseb_bicameral.py`, with:
  - `model_kv_heads = 4` (2:1 GQA)
  - `tokeniser_id = "1b815cdc15994019db0576be7484787a100e2253"` (`dolma2` `100,352`, `eos_id=100257`)
  - `corpus_build_id = "hargrave-dolma2-100352-v1"`
  - All 3 Option A arms: `phaseb-logos`, `phaseb-poiesis`, `phaseb-poiesis-light`

Safety:
  - Defaults to `--dry-run` (validates every spec via `RunSpec.from_dict`, `refuse_unsupported`,
    and `liberty_machine.gate` without writing to Postgres or enqueueing jobs!).
  - Writes to Postgres (`fleet.charter_versions`, `fleet.charter_stages`, `fleet.charter_experiments`)
    ONLY when passed `--register`.
  - Creates launch rows and enqueues onto `vast` queue ONLY when explicitly passed `--launch`.

Examples:
    # Pure dry-run validation (no DB writes, no Vast enqueue):
    .venv/bin/python scripts/launch_hargrave_phaseb.py --dry-run

    # Register Charter 333m v4 idempotently in Postgres:
    .venv/bin/python scripts/launch_hargrave_phaseb.py --register

    # Gate-verify & enqueue onto Vast queue:
    .venv/bin/python scripts/launch_hargrave_phaseb.py --register --launch --said "launch Phase B Option A"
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
_spec_pb = importlib.util.spec_from_file_location("_hargrave_phaseb_bicameral", _PB_SCRIPT)
assert _spec_pb is not None and _spec_pb.loader is not None
pb = importlib.util.module_from_spec(_spec_pb)
_spec_pb.loader.exec_module(pb)

from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.kernel.step_torch import refuse_unsupported  # noqa: E402

CHARTER_KEY = "333m"
DEFAULT_VERSION = 4
DEFAULT_SEED = 42
TOKENISER_ID = pb.DOLMA2_TOKENISER_ID
CORPUS_BUILD_ID = pb.DOLMA2_CORPUS_BUILD_ID


def _stage_model_cols(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_family": model.get("family"),
        "model_backend": model.get("backend"),
        "model_preset": model.get("preset"),
        "model_layers": model.get("layers"),
        "model_width": model.get("width"),
        "model_heads": model.get("heads"),
        "model_kv_heads": model.get("kv_heads"),  # 4 (2:1 GQA)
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


def validate_all_phaseb_specs(
    specs: dict[str, dict[str, Any]],
    *,
    run_gate: bool = True,
) -> dict[str, Any]:
    """Validate every Phase B spec against RunSpec, refuse_unsupported, and optionally liberty_machine.gate."""
    results: dict[str, Any] = {"ok": True, "arms": {}, "errors": []}
    for fk, spec in specs.items():
        try:
            parsed = RunSpec.from_dict(spec)
            parsed.check_backend("torch")
            refuse_unsupported(spec)
            notes: list[Any] = []
            if run_gate:
                import nothingup.corpus  # noqa: F401
                import nothingup.eval  # noqa: F401
                import nothingup.viable  # noqa: F401
                from nothingup.viable import cloud_env, liberty_machine

                cloud_env.ensure_pg_env(required=True)
                notes = list(liberty_machine.gate(spec) or [])
            results["arms"][fk] = {
                "ok": True,
                "name": spec["name"],
                "run_id": parsed.run_id,
                "kv_heads": spec["model"]["kv_heads"],
                "tokeniser_id": spec["tokeniser"]["id"],
                "vocab": spec["tokeniser"]["vocab"],
                "gate_notes": len(notes),
            }
        except Exception as exc:  # noqa: BLE001
            results["ok"] = False
            results["errors"].append(f"{fk}: {type(exc).__name__}: {exc}")
            results["arms"][fk] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return results


def register_phaseb_charter(
    specs: dict[str, dict[str, Any]],
    *,
    version: int = DEFAULT_VERSION,
    cards: int = 1,
    gpu: str = "RTX 5090",
    max_usd_per_hr: float = 0.75,
    spend_cap_usd: float = 20.0,
) -> None:
    """Idempotently register Charter 333m v4, its stage row, and all 3 Option A arms in Postgres."""
    from sqlalchemy import text

    import nothingup.corpus  # noqa: F401
    import nothingup.eval  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.viable import cloud_env, store

    cloud_env.ensure_pg_env(required=True)
    base_spec = specs.get("phaseb-poiesis") or next(iter(specs.values()))
    label = "Hargrave 333M — Phase B Bicameral Finalists · Option A dolma2 100K · 3.0B WSD"
    note = (
        "Option A full tied embed_dim=1024 (<400M), kv_heads=4, 3:1 period-4 aligned lookouts "
        "{3,7,11,15,19} (2x NoPE-FoX(bias 16..4096) + 3x Pure NoPE), dolma2-100352, 3.0B WSD w/ 2.55B plateau."
    )

    with store.session() as s:
        v_exists = s.execute(
            text("select 1 from fleet.charter_versions where charter=:c and version=:v"),
            {"c": CHARTER_KEY, "v": version},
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
                {"c": CHARTER_KEY, "v": version, "parent": parent_v, "note": note, "label": label},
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
                        :c, :v, 1, 'phaseb-option-a-3b', :seed, null, false,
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
                    "v": version,
                    "seed": DEFAULT_SEED,
                    "tok": TOKENISER_ID,
                    "cb": CORPUS_BUILD_ID,
                    **_stage_model_cols(base_spec["model"]),
                    "optim": json.dumps(base_spec["optim"]),
                    "phases": json.dumps(base_spec["phases"]),
                    "data": json.dumps(base_spec["data"]),
                    "eval": json.dumps(base_spec["eval"]),
                    "checkpoint": json.dumps(base_spec["checkpoint"]),
                    "gpu": gpu,
                    "cards": int(cards),
                    "max_hr": round(float(max_usd_per_hr) * int(cards), 2),
                    "cap": float(spend_cap_usd),
                },
            )
            s.execute(
                text("update fleet.charter_versions set status='retired' where charter=:c and status='current'"),
                {"c": CHARTER_KEY},
            )
            s.execute(
                text("update fleet.charter_versions set status='current' where charter=:c and version=:v"),
                {"c": CHARTER_KEY, "v": version},
            )

        all_keys = list(pb.PHASEB_FINALISTS.keys())
        for fk, sp in specs.items():
            idx = all_keys.index(fk) + 1
            meta = pb.PHASEB_FINALISTS[fk]
            delta: dict[str, Any] = {
                "model.layout": sp["model"]["layout"],
                "model.kv_heads": sp["model"]["kv_heads"],
                "model.ffn_ratio": sp["model"]["ffn_ratio"],
                "optim.lr": sp["optim"]["lr"],
                "optim.muon": sp["optim"]["muon"],
            }
            if "mhc" in sp["model"]:
                delta["model.mhc"] = sp["model"]["mhc"]
            if "attn_res" in sp["model"]:
                delta["model.attn_res"] = sp["model"]["attn_res"]
            settings = [{"name": k, "value": json.dumps(v)[:200]} for k, v in sorted(delta.items())]
            s.execute(
                text(
                    """
                    insert into fleet.charter_experiments (
                        charter, key, ordinal, role, name, settings, spec, why, expect,
                        rigged, label, metric, better, bar, kind, proves, version, delta,
                        seeds, model, base, token_cap, spend_cap, stage_ordinal
                    ) values (
                        :c, :k, :ord, 'arm', :name, cast(:settings as jsonb), :spec, :why, :expect,
                        false, null, 'eval/task_bpb/bpb_mean', 'lower', null, 'hull_experiment',
                        :proves, :v, cast(:delta as jsonb), :seeds, null, null, :tcap, :scap, 1
                    )
                    on conflict (charter, key) do nothing
                    """
                ),
                {
                    "c": CHARTER_KEY,
                    "k": fk,
                    "ord": idx,
                    "name": f"{meta['display_name']} (Option A · 3.0B)",
                    "settings": json.dumps(settings),
                    "spec": f"{CHARTER_KEY}@c{version}-s1-{fk}-s{DEFAULT_SEED}",
                    "why": meta["role"],
                    "expect": "Select winning empirical (Logos) & synthesis (Poiesis) hulls with zero-waste 2.55B plateaus.",
                    "proves": ["model.layout", "model.kv_heads", "model.ffn_ratio"],
                    "v": version,
                    "delta": json.dumps(delta),
                    "seeds": [DEFAULT_SEED],
                    "tcap": 3_000_000_000,
                    "scap": float(spend_cap_usd),
                },
            )
    print(f"Registered Charter {CHARTER_KEY} v{version} ({label}) with {len(specs)} Option A arms.")


def launch_and_queue_phaseb(
    specs: dict[str, dict[str, Any]],
    *,
    version: int = DEFAULT_VERSION,
    said: str,
    cards: int = 1,
    gpu: str = "RTX 5090",
    dry_run: bool = True,
) -> list[dict[str, Any]]:
    """Create immutable launch rows, verify RunSpec + refuse_unsupported + liberty_machine.gate, and optionally enqueue."""
    import nothingup.corpus  # noqa: F401
    import nothingup.eval  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.viable import charter_stages, cloud_env, liberty_machine
    from nothingup.viable.s2_coordination import queue_store

    cloud_env.ensure_pg_env(required=True)
    queued_existing = {r["text"] for r in queue_store.lines()}
    results: list[dict[str, Any]] = []
    for fk in specs:
        row = charter_stages.launch(
            CHARTER_KEY,
            version,
            1,
            variant=fk,
            seed=DEFAULT_SEED,
            queue=False,
            gpu=gpu,
            cards=int(cards),
        )
        spec = dict(row["spec"])
        RunSpec.from_dict(spec)
        refuse_unsupported(spec)
        notes = list(liberty_machine.gate(spec) or [])
        q_line = f"vast: voyages/{spec['name']}"
        status = "dry-run"
        if not dry_run:
            if q_line in queued_existing:
                status = "already-queued"
            else:
                queue_store.add(q_line, by=f"justin: {said}")
                queued_existing.add(q_line)
                status = "queued"
        print(f"  [{status:14s}] {q_line:58s} launch_id={row['launch_id'][:12]} gate_notes={len(notes)}")
        results.append(
            {
                "variant": fk,
                "name": spec["name"],
                "launch_id": row["launch_id"],
                "queue_line": q_line,
                "status": status,
                "gate_notes": len(notes),
            }
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Register & optionally launch Hargrave Phase B (Charter 333m v4, Option A).")
    ap.add_argument("--version", type=int, default=DEFAULT_VERSION)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--cards", type=int, default=1)
    ap.add_argument("--gpu", default="RTX 5090")
    ap.add_argument("--megashard-uri", default=pb.DOLMA2_MEGASHARD_DEFAULT)
    ap.add_argument("--register", action="store_true", help="Write Charter 333m v4 + stage + 3 arms to Postgres.")
    ap.add_argument("--launch", action="store_true", help="Create launch rows & enqueue onto Vast queue (requires --register or existing v4).")
    ap.add_argument("--dry-run", action="store_true", help="Validate specs without writing to Postgres or enqueueing (default when neither --register nor --launch is set).")
    ap.add_argument("--skip-gate", action="store_true", help="Skip Postgres-backed liberty_machine.gate during offline dry-run.")
    ap.add_argument("--arms", nargs="*", default=None, help="Optional subset of Phase B arm keys to register/launch (e.g. phaseb-synthesis).")
    ap.add_argument("--said", default="launch Hargrave Phase B Option A bicameral finalists")
    args = ap.parse_args()

    all_specs = pb.build_phaseb_specs(
        seed=args.seed,
        megashard_uri=args.megashard_uri,
        charter_version=args.version,
    )
    if args.arms:
        unknown = [a for a in args.arms if a not in all_specs]
        if unknown:
            raise SystemExit(f"unknown --arms: {unknown}; valid: {sorted(all_specs)}")
        specs = {a: all_specs[a] for a in args.arms}
    else:
        specs = all_specs
    do_dry_run = args.dry_run or (not args.register and not args.launch)

    if do_dry_run and not args.register and not args.launch:
        rep = validate_all_phaseb_specs(specs, run_gate=not args.skip_gate)
        print(json.dumps({"mode": "dry-run", "charter": CHARTER_KEY, "version": args.version, "corpus_build_id": CORPUS_BUILD_ID, **rep}, indent=2))
        return 0 if rep["ok"] else 1

    if args.register:
        register_phaseb_charter(specs, version=args.version, cards=args.cards, gpu=args.gpu)

    if args.launch:
        launch_and_queue_phaseb(
            specs,
            version=args.version,
            said=args.said,
            cards=args.cards,
            gpu=args.gpu,
            dry_run=args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
