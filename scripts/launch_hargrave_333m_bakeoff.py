#!/usr/bin/env python3
"""First-class Liberty Machine registrar & Vast queue launcher for Hargrave 333M Upgraded Plan B.

Registers Hargrave 333M (`333m`, 20L x 1024w, 3x scaling ladder) cleanly inside Postgres
(`fleet.models`, `fleet.sizes`, `fleet.charters`, `fleet.charter_versions`, `fleet.charter_stages`,
`fleet.charter_experiments`), generates immutable launch rows via `fleet.create_launch_row`,
verifies every generated spec against the S3/S5 Liberty Machine gate, and enqueues onto the
`vast` lane of `metasystem.s2_queue_lines` for `thorp-coordinator` to sail on RTX 5090s.

Usage:
    # 1. Register Hargrave 333M + Charter v1 (Phase 0) + Charter v2 (9 LR Micro-Checks):
    .venv/bin/python scripts/launch_hargrave_333m_bakeoff.py --register

    # 2. Launch & queue Phase 0 (4 x 1.5B) + LR Micro-Checks (9 x 150M) onto Vast lane:
    .venv/bin/python scripts/launch_hargrave_333m_bakeoff.py --launch-phase0 --launch-lr-micro \
        --said "push everything and start running the bakeoff for hargrave 333m"

    # 3. After Phase 0 & LR Micro-Checks finish, register & launch Round 1 (7 x 3.0B) as Charter v3:
    .venv/bin/python scripts/launch_hargrave_333m_bakeoff.py --register-round1 --launch-round1 \
        --mix mix2-olmix-balanced --lr-map '{"arm2-mhc-kda": 1.0, "arm3-latentmoe-gdn": 1.0, "arm6-gdn2-lookouts": 1.0}' \
        --said "launch Hargrave 333M Round 1 with locked Phase 0 mix and tuned LRs"
"""

from __future__ import annotations

import argparse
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

import make_hargrave_333m_bakeoff as specs333  # noqa: E402
from sqlalchemy import text  # noqa: E402

import nothingup.corpus  # noqa: E402, F401  registers layer hooks
import nothingup.eval  # noqa: E402, F401  registers layer hooks
import nothingup.viable  # noqa: E402, F401  registers layer hooks
from nothingup.kernel.spec import RunSpec  # noqa: E402
from nothingup.viable import (  # noqa: E402
    charter_catalogue,
    charter_stages,
    cloud_env,
    liberty_machine,
    store,
)
from nothingup.viable.s2_coordination import queue_store  # noqa: E402

CHARTER_KEY = "333m"
MODEL_KEY = "nothing-up/hargrave-333m"
CORPUS_BUILD_ID = "mcp-100m-stage1-75b-2k-v1"
DEFAULT_SEED = 42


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


def _upsert_stage(
    s,
    *,
    version: int,
    stage_name: str,
    spec: dict[str, Any],
    gpu: str = "RTX 5090",
    cards: int = 1,
    max_usd_per_hr: float = 0.75,
    spend_cap_usd: float = 10.0,
) -> None:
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
                :c, :v, 1, :name, :seed, null, false,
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
            "name": stage_name,
            "seed": DEFAULT_SEED,
            "tok": specs333.TOKENISER_ID,
            "cb": CORPUS_BUILD_ID,
            **_stage_model_cols(spec["model"]),
            "optim": json.dumps(spec["optim"]),
            "phases": json.dumps(spec["phases"]),
            "data": json.dumps(spec["data"]),
            "eval": json.dumps(spec["eval"]),
            "checkpoint": json.dumps(spec["checkpoint"]),
            "gpu": gpu,
            "cards": cards,
            "max_hr": max_usd_per_hr,
            "cap": spend_cap_usd,
        },
    )


def _upsert_variant(
    s,
    *,
    version: int,
    key: str,
    ordinal: int,
    name: str,
    kind: str,
    proves: list[str],
    delta: dict[str, Any],
    why: str,
    expect: str,
    token_cap: int,
    spend_cap: float,
) -> None:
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
                false, null, 'eval/task_bpb/bpb_mean', 'lower', null, :kind, :proves, :v,
                cast(:delta as jsonb), :seeds, null, null, :tcap, :scap, 1
            )
            on conflict (charter, key) do nothing
            """
        ),
        {
            "c": CHARTER_KEY,
            "k": key,
            "ord": ordinal,
            "name": name,
            "settings": json.dumps(settings),
            "spec": f"{CHARTER_KEY}@c{version}-s1-{key}-s{DEFAULT_SEED}",
            "why": why,
            "expect": expect,
            "kind": kind,
            "proves": proves,
            "v": version,
            "delta": json.dumps(delta),
            "seeds": [DEFAULT_SEED],
            "tcap": int(token_cap),
            "scap": float(spend_cap),
        },
    )


def register_base_and_v1_v2(said: str) -> None:
    """Seed catalogue params and register Hargrave 333M model, size, charter, v1 (Phase 0) & v2 (LR Micro)."""
    seeded = charter_catalogue.seed(update=True)
    print(f"Seeded charter_catalogue: {seeded}")

    phase0_base = specs333.build_phase0_proxy_spec("mix0-baseline-s1")
    lr_base = specs333.build_lr_micro_spec("arm0-control-gdn", 1.0)

    with store.session() as s:
        # 1. fleet.models
        s.execute(
            text(
                """
                insert into fleet.models (model_key, kind, name, org, params_m, size, visibility)
                values (:mk, 'ship', 'Hargrave 333M', 'Nothing Up', 333.0, '333m', 'public')
                on conflict (model_key) do nothing
                """
            ),
            {"mk": MODEL_KEY},
        )
        # 2. fleet.sizes
        s.execute(
            text(
                """
                insert into fleet.sizes (
                    preset, ordinal, name, role, overview, kind, vocab,
                    trains_where, status, scored, metrics, layers, width, heads, shown
                ) values (
                    '333m', (select coalesce(max(ordinal), 0) + 1 from fleet.sizes), 'Hargrave 333M',
                    '3x scaling ladder hull (103M -> 333M -> 1B -> 3B -> 9B) built to beat all sub-400M models across Queensberry MCP and the 8-round non-title undercard.',
                    '20 layers of 1024 width, 8 heads (4:1 hybrid: 16 linear + 4 full-attention lookouts), 32,768 byte-BPE (~330M deploy / ~205 MB WebGPU Q4).',
                    'ship', 32768,
                    'rented RTX 5090s (Upgraded Plan B bake-off ~$112-$150)',
                    'bake-off active',
                    'Queensberry MCP, 2K/4K/8K zero-shot NIAH, domain task_bpb, INT4-g64 drop, and all 8 mind-science undercard rounds.',
                    '[]'::jsonb, 20, 1024, 8, '333m'
                )
                on conflict (preset) do nothing
                """
            )
        )
        # 3. fleet.charters
        s.execute(
            text(
                """
                insert into fleet.charters (
                    key, size, ordinal, name, aim, bar, metric, better, words, version_floor, model_key
                ) values (
                    '333m', '333m', 1, 'Hargrave 333M Charter',
                    'Select the strongest iso-parameter 333M (20L x 1024w) hybrid architecture via Upgraded Plan B before committing full pretraining tokens.',
                    'Win Queensberry MCP, zero-shot 2K/4K/8K NIAH, domain task_bpb, INT4-g64 retention, and the 8-round mind-science undercard.',
                    'eval/task_bpb/bpb_mean', 'lower', :words, 1, :mk
                )
                on conflict (key) do nothing
                """
            ),
            {"words": f"Justin, 28 December 2026: {said}", "mk": MODEL_KEY},
        )

        # 4. Charter 333m v1 — Phase 0 DataDecide + Olmix (4 x 1.5B on 100M proxy)
        v1_exists = s.execute(
            text("select 1 from fleet.charter_versions where charter='333m' and version=1")
        ).first()
        if not v1_exists:
            s.execute(
                text(
                    """
                    insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label)
                    values (
                        '333m', 1, null, 'draft',
                        'Upgraded Plan B Phase 0: DataDecide + Olmix 100M proxy mix screen (4 candidate mixes x 1.5B tokens).',
                        'justin', 'Hargrave 333M — Phase 0 DataDecide Proxy Screen'
                    )
                    """
                )
            )
            _upsert_stage(
                s,
                version=1,
                stage_name="phase0-datadecide",
                spec=phase0_base,
                gpu="RTX 5090",
                cards=1,
                max_usd_per_hr=0.75,
                spend_cap_usd=10.0,
            )
            s.execute(text("update fleet.charter_versions set status='retired' where charter='333m' and version=1"))
        for idx, (mix_key, cfg) in enumerate(specs333.PHASE0_CANDIDATE_MIXES.items(), 1):
            _upsert_variant(
                s,
                version=1,
                key=mix_key,
                ordinal=idx,
                name=f"Phase 0 Proxy · {mix_key}",
                kind="experiment",
                proves=["data.mix"],
                delta={"data.mix": dict(cfg["mix"])},
                why=cfg["note"],
                expect="Screen candidate pretraining mix on continuous task_bpb, 2K/4K/8K NIAH, and 8-round mind-science at 100M before 333M Round 1.",
                token_cap=1_500_000_000,
                spend_cap=3.50,
            )

        # 5. Charter 333m v2 — LR Micro-Checks (3 structurally distinct 333M hulls x 3 LRs x 150M)
        v2_exists = s.execute(
            text("select 1 from fleet.charter_versions where charter='333m' and version=2")
        ).first()
        if not v2_exists:
            s.execute(
                text(
                    """
                    insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label)
                    values (
                        '333m', 2, 1, 'draft',
                        'Upgraded Plan B Blind Spot #3: 9 x 150M-token LR sensitivity micro-checks (0.7x, 1.0x, 1.4x) on mHC, LatentMoE, and GDN-2.',
                        'justin', 'Hargrave 333M — LR Micro-Checks (150M)'
                    )
                    """
                )
            )
            _upsert_stage(
                s,
                version=2,
                stage_name="lr-micro-150m",
                spec=lr_base,
                gpu="RTX 5090",
                cards=1,
                max_usd_per_hr=0.75,
                spend_cap_usd=8.0,
            )
            s.execute(text("update fleet.charter_versions set status='current' where charter='333m' and version=2"))
        lr_ord = 0
        for arm_key in specs333.LR_MICRO_ARMS:
            for mult in specs333.LR_MICRO_MULTIPLIERS:
                lr_ord += 1
                m_tag = f"{mult:.1f}x".replace(".", "p")
                v_key = f"lrmicro-{arm_key}-{m_tag}"
                arm_spec = specs333.build_lr_micro_spec(arm_key, mult)
                delta: dict[str, Any] = {
                    "model.layout": arm_spec["model"]["layout"],
                    "model.ffn_ratio": arm_spec["model"]["ffn_ratio"],
                    "optim.lr": arm_spec["optim"]["lr"],
                    "optim.muon": arm_spec["optim"]["muon"],
                }
                if "mhc" in arm_spec["model"]:
                    delta["model.mhc"] = arm_spec["model"]["mhc"]
                if "moe" in arm_spec["model"]:
                    delta["model.moe"] = arm_spec["model"]["moe"]
                if "attn_res" in arm_spec["model"]:
                    delta["model.attn_res"] = arm_spec["model"]["attn_res"]
                _upsert_variant(
                    s,
                    version=2,
                    key=v_key,
                    ordinal=lr_ord,
                    name=f"LR Micro ({mult:.1f}x) · {arm_key}",
                    kind="hull_experiment",
                    proves=["optim.lr", "model.layout"],
                    delta=delta,
                    why=f"Lock optimal LR multiplier ({mult:.1f}x) for {arm_key} before Round 1 3.0B race.",
                    expect="Identify fastest stable convergence on 150M task_bpb + blimp without divergence.",
                    token_cap=150_000_000,
                    spend_cap=2.00,
                )

    print("Registered Hargrave 333M model, size, charter, v1 (4 Phase-0 mixes) & v2 (9 LR micro-checks).")


def register_round1_v3(mix_key: str, lr_map: dict[str, float], *, cards: int = 1) -> None:
    """Register Charter 333m v3 (Round 1: 7 iso-parameter 333M arms x 3.0B WSD trunk@2.55B)."""
    mix = specs333.PHASE0_CANDIDATE_MIXES[mix_key]["mix"]
    r1_base = specs333.build_hargrave_333m_round1_spec("arm0-control-gdn", data_mix=mix)
    r1_base["checkpoint"]["keep_last"] = 1
    r1_base["checkpoint"]["cloud_keep_last"] = 2
    with store.session() as s:
        v3_exists = s.execute(
            text("select 1 from fleet.charter_versions where charter='333m' and version=3")
        ).first()
        if not v3_exists:
            s.execute(
                text(
                    """
                    insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label)
                    values (
                        '333m', 3, 2, 'draft', :note, 'justin',
                        'Hargrave 333M — Round 1 Iso-Parameter 7-Arm Bake-Off (3.0B WSD)'
                    )
                    """
                ),
                {"note": f"Upgraded Plan B Round 1 (7 x 3.0B, trunk@2.55B, {cards}x5090). Locked mix={mix_key}, lr_map={json.dumps(lr_map)}."},
            )
            _upsert_stage(
                s,
                version=3,
                stage_name="round1-3b",
                spec=r1_base,
                gpu="RTX 5090",
                cards=cards,
                max_usd_per_hr=round(0.75 * cards, 2),
                spend_cap_usd=70.0,
            )
            s.execute(text("update fleet.charter_versions set status='retired' where charter='333m' and status='current'"))
            s.execute(text("update fleet.charter_versions set status='current' where charter='333m' and version=3"))
        models = specs333.hargrave_333m_models()
        arm_keys = [k for k in models if k != "stageb-kl-combo"]
        for idx, arm_key in enumerate(arm_keys, 1):
            mult = float(lr_map.get(arm_key, 1.0))
            arm_spec = specs333.build_hargrave_333m_round1_spec(arm_key, data_mix=mix, lr_mult=mult)
            delta: dict[str, Any] = {
                "model.layout": arm_spec["model"]["layout"],
                "model.ffn_ratio": arm_spec["model"]["ffn_ratio"],
                "optim.lr": arm_spec["optim"]["lr"],
                "optim.muon": arm_spec["optim"]["muon"],
            }
            for opt_k in ("attn_res", "mhc", "moe"):
                if opt_k in arm_spec["model"]:
                    delta[f"model.{opt_k}"] = arm_spec["model"][opt_k]
            _upsert_variant(
                s,
                version=3,
                key=arm_key,
                ordinal=idx,
                name=f"Round 1 (3.0B) · {arm_key}",
                kind="hull_experiment",
                proves=["model.layout"],
                delta=delta,
                why=f"Iso-parameter 333M Round 1 race for {arm_key} (lr_mult={mult:.2f}x, locked mix={mix_key}).",
                expect="Compete on Queensberry MCP, 2K/4K/8K zero-shot NIAH, task_bpb, INT4-g64 & 8-round mind-science.",
                token_cap=3_000_000_000,
                spend_cap=14.00,
            )
    print(f"Registered Charter 333m v3 (Round 1: 7 arms, {cards}x RTX 5090, mix={mix_key}, lr_map={lr_map}).")


def register_stageb_v4(
    mix_key: str,
    *,
    kl_layout_path: str | None = None,
    lr_mult: float = 1.0,
    cards: int = 4,
) -> None:
    """Register Charter 333m v4 (Stage B: KL-Guided Non-Uniform Winner Combo -> 8.0B on 4x RTX 5090)."""
    mix = specs333.PHASE0_CANDIDATE_MIXES[mix_key]["mix"]
    kl_override = None
    if kl_layout_path:
        raw = json.loads(Path(kl_layout_path).read_text(encoding="utf-8"))
        kl_override = raw["layout"] if isinstance(raw, dict) and "layout" in raw else raw
    sb_spec = specs333.build_hargrave_333m_round1_spec(
        "stageb-kl-combo",
        data_mix=mix,
        stable_tokens=6_800_000_000,
        total_tokens=8_000_000_000,
        lr_mult=lr_mult,
        kl_layout_override=kl_override,
    )
    sb_spec["checkpoint"]["keep_last"] = 1
    sb_spec["checkpoint"]["cloud_keep_last"] = 2
    with store.session() as s:
        v4_exists = s.execute(
            text("select 1 from fleet.charter_versions where charter='333m' and version=4")
        ).first()
        if not v4_exists:
            parent_v = s.execute(
                text("select coalesce(max(version), 2) from fleet.charter_versions where charter='333m'")
            ).scalar()
            s.execute(
                text(
                    """
                    insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label)
                    values (
                        '333m', 4, :parent, 'draft', :note, 'justin',
                        'Hargrave 333M — Stage B KL-Guided Non-Uniform Winner Combo (8.0B · 4x5090)'
                    )
                    """
                ),
                {
                    "parent": parent_v,
                    "note": f"Upgraded Plan B Stage B (8.0B = 1.20x Chinchilla, {cards}x RTX 5090). mix={mix_key}, lr_mult={lr_mult}.",
                },
            )
            _upsert_stage(
                s,
                version=4,
                stage_name="stageb-kl-8b",
                spec=sb_spec,
                gpu="RTX 5090",
                cards=cards,
                max_usd_per_hr=round(0.75 * cards, 2),
                spend_cap_usd=35.0,
            )
            s.execute(text("update fleet.charter_versions set status='retired' where charter='333m' and status='current'"))
            s.execute(text("update fleet.charter_versions set status='current' where charter='333m' and version=4"))
        delta: dict[str, Any] = {
            "model.layout": sb_spec["model"]["layout"],
            "model.ffn_ratio": sb_spec["model"]["ffn_ratio"],
            "optim.lr": sb_spec["optim"]["lr"],
            "optim.muon": sb_spec["optim"]["muon"],
        }
        for opt_k in ("attn_res", "mhc", "moe"):
            if opt_k in sb_spec["model"]:
                delta[f"model.{opt_k}"] = sb_spec["model"][opt_k]
        _upsert_variant(
            s,
            version=4,
            key="stageb-kl-combo",
            ordinal=1,
            name="Stage B (8.0B · 4x5090) · KL Non-Uniform Winner",
            kind="hull_experiment",
            proves=["model.layout"],
            delta=delta,
            why=f"Race KL-guided non-uniform lookout placement at 8.0B (1.20x Chinchilla) on {cards}x RTX 5090.",
            expect="Beat best uniform 4:1 Round 2 finalist on Queensberry, 2K/4K/8K NIAH, INT4-g64 & Mind-Science.",
            token_cap=8_000_000_000,
            spend_cap=35.00,
        )
    print(f"Registered Charter 333m v4 (Stage B: 8.0B on {cards}x RTX 5090, mix={mix_key}).")


def _launch_and_queue_variants(
    version: int,
    variant_keys: list[str],
    *,
    said: str,
    cards: int = 1,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    queued_existing = {r["text"] for r in queue_store.lines()}
    results: list[dict[str, Any]] = []
    for vk in variant_keys:
        row = charter_stages.launch(
            CHARTER_KEY,
            version,
            1,
            variant=vk,
            seed=DEFAULT_SEED,
            queue=False,
            gpu="RTX 5090",
            cards=cards,
        )
        spec = dict(row["spec"])
        # Validate schema AND full Liberty Machine S3/S5 gate before queueing
        RunSpec.from_dict(spec)
        notes = liberty_machine.gate(spec)
        q_line = f"vast: voyages/{spec['name']}"
        status = "dry-run"
        if not dry_run:
            if q_line in queued_existing:
                status = "already-queued"
            else:
                queue_store.add(q_line, by=f"justin: {said}")
                queued_existing.add(q_line)
                status = "queued"
        print(
            f"  [{status:14s}] {q_line:58s} launch_id={row['launch_id'][:12]} "
            f"gate_notes={len(notes)}"
        )
        results.append(
            {
                "variant": vk,
                "name": spec["name"],
                "launch_id": row["launch_id"],
                "queue_line": q_line,
                "status": status,
            }
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Register & launch Hargrave 333M Upgraded Plan B bake-off.")
    ap.add_argument("--register", action="store_true", help="Register Hargrave 333M + Charter v1 (Phase 0) + v2 (LR micro).")
    ap.add_argument("--launch-phase0", action="store_true", help="Create launch rows, gate-verify, and queue Phase 0 (4 x 1.5B).")
    ap.add_argument("--launch-lr-micro", action="store_true", help="Create launch rows, gate-verify, and queue 9 LR micro-checks.")
    ap.add_argument("--register-round1", action="store_true", help="Register Charter v3 (Round 1: 7 x 3.0B).")
    ap.add_argument("--launch-round1", action="store_true", help="Create launch rows, gate-verify, and queue Round 1 (7 x 3.0B).")
    ap.add_argument("--register-stageb", action="store_true", help="Register Charter v4 (Stage B KL Non-Uniform -> 8.0B on 4x5090).")
    ap.add_argument("--launch-stageb", action="store_true", help="Create launch row, gate-verify, and queue Stage B (8.0B).")
    ap.add_argument("--kl-layout", default=None, help="Path to KL layout probe JSON for Stage B.")
    ap.add_argument("--cards", type=int, default=1, help="RTX 5090 count per box for Round 1 (default 1).")
    ap.add_argument("--stageb-cards", type=int, default=4, help="RTX 5090 count per box for Stage B (default 4).")
    ap.add_argument("--mix", default="mix2-olmix-balanced", choices=sorted(specs333.PHASE0_CANDIDATE_MIXES))
    ap.add_argument("--lr-map", default="{}", help="JSON map of arm_key -> lr_mult for Round 1.")
    ap.add_argument("--said", default="push everything and start running the bakeoff for hargrave 333m")
    ap.add_argument("--dry-run", action="store_true", help="Create launch rows & check S5 gate without enqueueing.")
    args = ap.parse_args()

    cloud_env.ensure_pg_env(required=True)

    if args.register:
        register_base_and_v1_v2(args.said)

    if args.register_round1:
        register_round1_v3(args.mix, json.loads(args.lr_map), cards=args.cards)

    if args.register_stageb:
        register_stageb_v4(args.mix, kl_layout_path=args.kl_layout, cards=args.stageb_cards)

    if args.launch_phase0:
        print("\n==> Launching & gating Phase 0 (Charter 333m v1 · 4 x 1.5B 100M proxy):")
        _launch_and_queue_variants(
            1,
            list(specs333.PHASE0_CANDIDATE_MIXES.keys()),
            said=args.said,
            cards=1,
            dry_run=args.dry_run,
        )

    if args.launch_lr_micro:
        print("\n==> Launching & gating LR Micro-Checks (Charter 333m v2 · 9 x 150M on 333M hulls):")
        lr_keys = [
            f"lrmicro-{arm}-{f'{m:.1f}x'.replace('.', 'p')}"
            for arm in specs333.LR_MICRO_ARMS
            for m in specs333.LR_MICRO_MULTIPLIERS
        ]
        _launch_and_queue_variants(2, lr_keys, said=args.said, cards=1, dry_run=args.dry_run)

    if args.launch_round1:
        print(f"\n==> Launching & gating Round 1 (Charter 333m v3 · 7 x 3.0B on {args.cards}x5090):")
        arm_keys = [k for k in specs333.hargrave_333m_models() if k != "stageb-kl-combo"]
        _launch_and_queue_variants(3, arm_keys, said=args.said, cards=args.cards, dry_run=args.dry_run)

    if args.launch_stageb:
        print(f"\n==> Launching & gating Stage B (Charter 333m v4 · 8.0B on {args.stageb_cards}x5090):")
        _launch_and_queue_variants(4, ["stageb-kl-combo"], said=args.said, cards=args.stageb_cards, dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
