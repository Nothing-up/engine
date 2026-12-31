#!/usr/bin/env python3
"""Backfill all 38 missing benchmarks across all 19 canonical 400M–1B Sub-1B leaderboard models.

Brings every 400M–1B model in `fleet.leaderboard` to 100% parity (86/86 benchmarks) with
Ned Kelly 100M and the 21 Sub-400M models across:
  1. Suite A (`dock8`, 8 benchmarks on MPS bfloat16 via `nothingup.eval.benchmarks.dock`):
     - Queensberry (2): `livemcpbench` (n=95), `jsonschemabench` (n=60)
     - Undercard R2/R4/R5 (6): `bbh` (n=98), `commonsenseqa` (n=100), `mmlu-pro` (n=100),
       `ruler-4k` (n=30), `ruler-8k` (n=30), `simpleqa` (n=30)
  2. Suite B (`r678`, 30 benchmarks via `UniversalModelAdapter` + `run_sub400m_undercard_rounds678`):
     - R3 Korpman safety (2), R6 Attractors & Hysteresis (6), R7 Persona/Golden Gate/KOMBINE (10),
       R8 Mechanistic Head Census v2 (12).

Writes resumable per-model JSON receipts and idempotently syncs each completed model to Postgres
(`fleet.scores` + `metasystem.s4_outside_readings`) incrementally so progress is immediately live.

Examples:
    .venv/bin/python scripts/run_sub1b_backfill.py --dry-run
    .venv/bin/python scripts/run_sub1b_backfill.py --models pythia-410m --sync-pg
    .venv/bin/python scripts/run_sub1b_backfill.py --sync-pg
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import run_sub400m_undercard_rounds678 as r678  # noqa: E402

DOCK8_OUT_DIR = _REPO_ROOT / "data" / "sub1b-dock8"
R678_OUT_DIR = r678.DEFAULT_OUT_DIR
STATUS_FILE = _REPO_ROOT / "data" / "sub1b-backfill-status.json"
DOCK8_SOURCE_TAG = "sub1b-dock8-parity"


@dataclass(frozen=True)
class DockTaskSpec:
    key: str
    metric: str
    limit: int
    version_tag: str


# Exact canonical limits & metrics matching sub-400M `flagship_parity_audit` / `fleet.benchmarks`.
DOCK8_SPECS: tuple[DockTaskSpec, ...] = (
    DockTaskSpec("livemcpbench", "accuracy", 95, "livemcpbench:v2:n95"),
    DockTaskSpec("jsonschemabench", "compliance", 60, "jsonschemabench:v1:n60"),
    DockTaskSpec("bbh", "acc_norm", 100, "v1:n98"),
    DockTaskSpec("commonsenseqa", "acc_norm", 100, "v1:n100"),
    DockTaskSpec("mmlu-pro", "acc_norm", 100, "v1:n100"),
    DockTaskSpec("ruler-4k", "accuracy", 30, "v1:n30"),
    DockTaskSpec("ruler-8k", "accuracy", 30, "v1:n30"),
    DockTaskSpec("simpleqa", "accuracy", 30, "v1:n30"),
)


# All 19 canonical 400M–1B models in `fleet.leaderboard`, ordered bosses-first so the top
# sub-1B contenders land on the leaderboard earliest.
SUB1B_400M_TO_1B_ROSTER: tuple[r678.ModelEntry, ...] = (
    r678.ModelEntry(
        variant_key="outside:ibm-granite/granite-4.0-1b@instruct",
        model_key="outside:ibm-granite/granite-4.0-1b",
        model_name="Granite-4.0-1B",
        org="ibm-granite",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=1000.0,
        loader="hf",
        hf_repos=("ibm-granite/granite-4.0-1b",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:Qwen/Qwen3-0.6B@instruct",
        model_key="outside:Qwen/Qwen3-0.6B",
        model_name="Qwen3-0.6B",
        org="Qwen",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=600.0,
        loader="hf",
        hf_repos=("Qwen/Qwen3-0.6B",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:Qwen/Qwen3.5-0.8B@instruct",
        model_key="outside:Qwen/Qwen3.5-0.8B",
        model_name="Qwen3.5-0.8B",
        org="Qwen",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=800.0,
        loader="hf",
        hf_repos=("Qwen/Qwen3.5-0.8B",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:tiiuae/Falcon3-1B@instruct",
        model_key="outside:tiiuae/Falcon3-1B",
        model_name="Falcon3-1B",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=1000.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon3-1B-Instruct",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:meta-llama/Llama-3.2-1B@instruct",
        model_key="outside:meta-llama/Llama-3.2-1B",
        model_name="Llama-3.2-1B",
        org="meta-llama",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=1000.0,
        loader="hf",
        hf_repos=("meta-llama/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct"),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:google/gemma-3-1b@instruct",
        model_key="outside:google/gemma-3-1b",
        model_name="Gemma-3-1B",
        org="google",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=1000.0,
        loader="hf",
        hf_repos=("google/gemma-3-1b-it", "unsloth/gemma-3-1b-it"),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:Maincode/Maincoder-1B@base",
        model_key="outside:Maincode/Maincoder-1B",
        model_name="Maincoder-1B",
        org="Maincode",
        kind="outside",
        base="",
        tuning="base",
        params_m=1000.0,
        loader="hf",
        hf_repos=("Maincode/Maincoder-1B",),
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:LiquidAI/LFM2-700M@instruct",
        model_key="outside:LiquidAI/LFM2-700M",
        model_name="LFM2-700M",
        org="LiquidAI",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=700.0,
        loader="hf",
        hf_repos=("LiquidAI/LFM2-700M",),
        use_chat=True,
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:tiiuae/Falcon-H1-0.5B@instruct",
        model_key="outside:tiiuae/Falcon-H1-0.5B",
        model_name="Falcon-H1-0.5B",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=500.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon-H1-0.5B-Instruct",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:tiiuae/Falcon-H1-Tiny-0.6B@reasoning",
        model_key="outside:tiiuae/Falcon-H1-Tiny-0.6B",
        model_name="Falcon-H1-Tiny-0.6B",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="reasoning",
        params_m=600.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon-H1-Tiny-R-0.6B",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:openbmb/MiniCPM5-1B@reasoning",
        model_key="outside:openbmb/MiniCPM5-1B",
        model_name="MiniCPM5-1B",
        org="openbmb",
        kind="outside",
        base="",
        tuning="reasoning",
        params_m=1000.0,
        loader="hf",
        hf_repos=("openbmb/MiniCPM5-1B",),
        use_chat=True,
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:facebook/MobileLLM-R1-950M@reasoning",
        model_key="outside:facebook/MobileLLM-R1-950M",
        model_name="MobileLLM-R1-950M",
        org="facebook",
        kind="outside",
        base="",
        tuning="reasoning",
        params_m=950.0,
        loader="hf",
        hf_repos=("facebook/MobileLLM-R1-950M",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:allenai/olmicro-810M@base",
        model_key="outside:allenai/olmicro-810M",
        model_name="olmicro-810M",
        org="allenai",
        kind="outside",
        base="",
        tuning="base",
        params_m=810.4,
        loader="hf",
        hf_repos=("allenai/olmicro-810m-base",),
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:openbmb/MiniCPM4-0.5B@instruct",
        model_key="outside:openbmb/MiniCPM4-0.5B",
        model_name="MiniCPM4-0.5B",
        org="openbmb",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=500.0,
        loader="hf",
        hf_repos=("openbmb/MiniCPM4-0.5B",),
        use_chat=True,
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:tencent/Hunyuan-0.5B@instruct",
        model_key="outside:tencent/Hunyuan-0.5B",
        model_name="Hunyuan-0.5B",
        org="tencent",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=500.0,
        loader="hf",
        hf_repos=("tencent/Hunyuan-0.5B-Instruct",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:Qwen/Qwen2.5-0.5B@instruct",
        model_key="outside:Qwen/Qwen2.5-0.5B",
        model_name="Qwen2.5-0.5B",
        org="Qwen",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=500.0,
        loader="hf",
        hf_repos=("Qwen/Qwen2.5-0.5B-Instruct",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:allenai/olmicro-450M@base",
        model_key="outside:allenai/olmicro-450M",
        model_name="olmicro-450M",
        org="allenai",
        kind="outside",
        base="",
        tuning="base",
        params_m=454.2,
        loader="hf",
        hf_repos=("allenai/olmicro-450m-base",),
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:EleutherAI/pythia-410m@base",
        model_key="outside:EleutherAI/pythia-410m",
        model_name="Pythia-410M",
        org="EleutherAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=410.0,
        loader="hf",
        hf_repos=("EleutherAI/pythia-410m",),
    ),
    r678.ModelEntry(
        variant_key="outside:EleutherAI/pythia-1b@base",
        model_key="outside:EleutherAI/pythia-1b",
        model_name="Pythia-1B",
        org="EleutherAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=1000.0,
        loader="hf",
        hf_repos=("EleutherAI/pythia-1b",),
    ),
)


def _clear_torch_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def select_models(models_filter: str) -> list[r678.ModelEntry]:
    roster = list(SUB1B_400M_TO_1B_ROSTER)
    if not models_filter.strip():
        return roster
    toks = [t.strip().lower() for t in models_filter.split(",") if t.strip()]
    out = []
    for e in roster:
        hay = f"{e.variant_key} {e.model_name} {' '.join(e.hf_repos)}".lower()
        if any(tok in hay for tok in toks):
            out.append(e)
    return out


def run_dock8_for_model(
    entry: r678.ModelEntry,
    out_path: Path,
    *,
    force: bool = False,
    device: str | None = None,
    only_keys: set[str] | None = None,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import adapters, industry_suite

    existing: dict[str, Any] = {}
    if out_path.is_file() and not force:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    tasks_done: dict[str, Any] = dict(existing.get("tasks") or {})
    target_specs = [sp for sp in DOCK8_SPECS if only_keys is None or sp.key in only_keys]
    missing_specs = [
        sp for sp in target_specs
        if sp.key not in tasks_done or "error" in (tasks_done.get(sp.key) or {})
    ]
    if not missing_specs and existing:
        return existing

    candidates = [r for r in entry.hf_repos if r678._repo_has_local_weights(r)]
    for r in entry.hf_repos:
        if r not in candidates:
            candidates.append(r)

    t0 = time.time()
    print(f"  [dock8] loading {candidates[0]} (missing {len(missing_specs)}/{len(target_specs)}: {[s.key for s in missing_specs]})", flush=True)
    adapter = None
    repo_id = candidates[0]
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            adapter = adapters.load_hf_model(
                cand,
                revision=getattr(entry, "revision", None) or None,
                trust_remote_code=bool(entry.trust_remote_code),
                device=device,
            )
            repo_id = cand
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"    [dock8 fallback] {cand} failed ({type(exc).__name__}: {str(exc)[:120]}), trying next...", flush=True)
    if adapter is None:
        raise RuntimeError(f"Failed to load any HF repo for {entry.variant_key} ({candidates}): {last_exc}") from last_exc
    try:
        for sp in missing_specs:
            ts = time.time()
            try:
                res = industry_suite.run_task(adapter, sp.key, sp.limit, sp.limit, return_items=False)
                val = float(res["value"])
                n = int(res.get("n", sp.limit))
                se = float(res.get("se", 0.0))
                tasks_done[sp.key] = {
                    "benchmark_key": sp.key,
                    "metric": sp.metric,
                    "value": val,
                    "se": se,
                    "n": n,
                    "benchmark_version": sp.version_tag,
                    "elapsed_seconds": round(time.time() - ts, 2),
                    "metrics": res.get("metrics") or {},
                }
                print(
                    f"    [dock8] {entry.model_name} · {sp.key:15s} = {val:.4f} (n={n}) in {time.time() - ts:.1f}s",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                tasks_done[sp.key] = {
                    "benchmark_key": sp.key,
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_seconds": round(time.time() - ts, 2),
                }
                print(f"    [dock8] ERROR {entry.model_name} · {sp.key}: {type(exc).__name__}: {exc}", flush=True)
            # Save partial progress after every single benchmark
            payload = {
                "schema_version": 1,
                "source": DOCK8_SOURCE_TAG,
                "variant_key": entry.variant_key,
                "model_key": entry.model_key,
                "model_name": entry.model_name,
                "params_m": entry.params_m,
                "hf_repo": repo_id,
                "elapsed_seconds": round(time.time() - t0, 2),
                "tasks": tasks_done,
                "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            _clear_torch_cache()
    finally:
        del adapter
        _clear_torch_cache()

    return json.loads(out_path.read_text(encoding="utf-8"))


def sync_dock8_receipts_to_pg(receipts: list[dict[str, Any]]) -> int:
    if not receipts:
        return 0
    from sqlalchemy import create_engine, text

    from nothingup.viable import cloud_env

    pg_url = cloud_env.ensure_pg_env(required=True)
    engine = create_engine(pg_url, pool_pre_ping=True)
    upserted = 0
    with engine.begin() as conn:
        variant_model_map = {
            str(r.variant_key): str(r.model_key)
            for r in conn.execute(text("SELECT variant_key, model_key FROM fleet.model_variants")).all()
        }
        for rec in receipts:
            vk = str(rec["variant_key"])
            mk = variant_model_map.get(vk)
            if not mk:
                print(f"  [pg] skip unknown variant_key {vk}", flush=True)
                continue
            tasks = rec.get("tasks") or {}
            for sp in DOCK8_SPECS:
                t = tasks.get(sp.key)
                if not isinstance(t, dict) or "error" in t or "value" not in t:
                    continue
                val = float(t["value"])
                if val != val:
                    continue
                conn.execute(
                    text(
                        """
                        INSERT INTO fleet.scores (
                            benchmark_key, model_key, variant_key, step, metric,
                            value, se, n, benchmark_version, clean, source, read_at
                        )
                        VALUES (
                            :benchmark_key, :model_key, :variant_key, -1, :metric,
                            :value, :se, :n, :benchmark_version, 'clean', :source, NOW()
                        )
                        ON CONFLICT (benchmark_key, variant_key, step, metric, benchmark_version)
                        DO UPDATE SET
                            value = EXCLUDED.value,
                            se = EXCLUDED.se,
                            n = EXCLUDED.n,
                            clean = EXCLUDED.clean,
                            source = EXCLUDED.source,
                            read_at = NOW()
                        """
                    ),
                    {
                        "benchmark_key": sp.key,
                        "model_key": mk,
                        "variant_key": vk,
                        "metric": sp.metric,
                        "value": val,
                        "se": float(t["se"]) if t.get("se") is not None else None,
                        "n": int(t.get("n") or sp.limit),
                        "benchmark_version": str(t.get("benchmark_version") or sp.version_tag),
                        "source": DOCK8_SOURCE_TAG,
                    },
                )
                upserted += 1

            safe_name = f"sub1b-dock8-{re.sub(r'[^A-Za-z0-9._-]+', '--', vk)}"
            conn.execute(
                text(
                    """
                    INSERT INTO metasystem.s4_outside_readings (name, kind, model, reading, read_at)
                    VALUES (:name, 'sub1b-dock8', :model, CAST(:reading AS jsonb), NOW())
                    ON CONFLICT (name) DO UPDATE SET
                        kind = EXCLUDED.kind,
                        model = EXCLUDED.model,
                        reading = EXCLUDED.reading,
                        read_at = NOW()
                    """
                ),
                {
                    "name": safe_name,
                    "model": vk,
                    "reading": json.dumps(rec, ensure_ascii=False),
                },
            )
    print(f"  [pg] synced dock8: {upserted} score rows across {len(receipts)} receipt(s).", flush=True)
    return upserted


def write_status(status: dict[str, Any]) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backfill all 38 missing benchmarks across 19 400M–1B models")
    ap.add_argument("--models", default="", help="Comma-separated substring filters")
    ap.add_argument("--only", choices=("both", "dock8", "r678"), default="both")
    ap.add_argument("--r678-device", default="cpu", help="Torch device for R6-8 mechanistic probes (default: cpu)")
    ap.add_argument("--force", action="store_true", help="Re-run even if receipt JSON exists")
    ap.add_argument("--sync-pg", action="store_true", help="Incrementally upsert every completed model into Postgres")
    ap.add_argument("--sync-only", action="store_true", help="Only sync existing local receipts to Postgres")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without executing")
    args = ap.parse_args(argv)

    roster = select_models(args.models)
    DOCK8_OUT_DIR.mkdir(parents=True, exist_ok=True)
    R678_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"Sub-1B 400M–1B Backfill Roster ({len(roster)} models) · 8 dock tasks + 30 R6–8 metrics = 38/model:")
        for i, e in enumerate(roster, 1):
            d_done = (DOCK8_OUT_DIR / r678.safe_variant_filename(e.variant_key)).is_file()
            r_done = (R678_OUT_DIR / r678.safe_variant_filename(e.variant_key)).is_file()
            print(f"  {i:2d}. {e.params_m:6.1f}M | {e.variant_key:46s} | dock8={'DONE' if d_done else 'todo'} | r678={'DONE' if r_done else 'todo'} | repo={e.hf_repos[0]}")
        return 0

    if args.sync_only:
        d_recs = [
            json.loads((DOCK8_OUT_DIR / r678.safe_variant_filename(e.variant_key)).read_text(encoding="utf-8"))
            for e in roster
            if (DOCK8_OUT_DIR / r678.safe_variant_filename(e.variant_key)).is_file()
        ]
        if d_recs:
            sync_dock8_receipts_to_pg(d_recs)
        r_recs = r678._load_receipts(R678_OUT_DIR, roster)
        if r_recs:
            r678.sync_to_pg(r678.build_pg_sync_payload(r_recs))
        return 0

    status: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_models": len(roster),
        "only": args.only,
        "models": {},
    }
    write_status(status)

    t_all = time.time()
    for idx, entry in enumerate(roster, start=1):
        vk = entry.variant_key
        fname = r678.safe_variant_filename(vk)
        d_path = DOCK8_OUT_DIR / fname
        r_path = R678_OUT_DIR / fname
        m_stat: dict[str, Any] = {"index": idx, "model_name": entry.model_name, "params_m": entry.params_m}
        print(f"\n=== [{idx}/{len(roster)}] {entry.model_name} ({entry.params_m:.0f}M) · {vk} ===", flush=True)

        # Suite A: Dock-8 (Queensberry + missing R2/R4/R5)
        if args.only in ("both", "dock8"):
            try:
                rec_d = run_dock8_for_model(entry, d_path, force=args.force)
                ok_n = sum(1 for v in (rec_d.get("tasks") or {}).values() if isinstance(v, dict) and "value" in v)
                err_n = sum(1 for v in (rec_d.get("tasks") or {}).values() if isinstance(v, dict) and "error" in v)
                m_stat["dock8"] = {"ok": ok_n, "errors": err_n, "elapsed_s": rec_d.get("elapsed_seconds")}
                if args.sync_pg and ok_n > 0:
                    sync_dock8_receipts_to_pg([rec_d])
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc(limit=4)
                m_stat["dock8"] = {"fatal_error": f"{type(exc).__name__}: {exc}"}
                print(f"  [dock8] FATAL {vk}: {exc}\n{tb}", flush=True)
                _clear_torch_cache()

        # Suite B: Undercard Rounds 6–8 + Korpman R3 (30 Mind-Science metrics)
        if args.only in ("both", "r678"):
            if r_path.is_file() and not args.force:
                rec_r = json.loads(r_path.read_text(encoding="utf-8"))
                print(f"  [r678] SKIP (exists: {len(rec_r.get('metrics') or {})} metrics)", flush=True)
                m_stat["r678"] = {"ok": len(rec_r.get("metrics") or {}), "cached": True}
                if args.sync_pg:
                    r678.sync_to_pg(r678.build_pg_sync_payload([rec_r]))
            else:
                try:
                    t_r = time.time()
                    print(f"  [r678] running attractors+kombine+heads_v2 on {args.r678_device}...", flush=True)
                    rec_r = r678.evaluate_model(entry, device=args.r678_device, allow_download=True)
                    r_path.write_text(json.dumps(rec_r, indent=2, ensure_ascii=False), encoding="utf-8")
                    n_m = len(rec_r.get("metrics") or {})
                    print(f"  [r678] DONE {entry.model_name}: {n_m} metrics in {time.time() - t_r:.1f}s", flush=True)
                    m_stat["r678"] = {"ok": n_m, "elapsed_s": rec_r.get("elapsed_seconds")}
                    if args.sync_pg:
                        r678.sync_to_pg(r678.build_pg_sync_payload([rec_r]))
                except Exception as exc:  # noqa: BLE001
                    tb = traceback.format_exc(limit=4)
                    m_stat["r678"] = {"fatal_error": f"{type(exc).__name__}: {exc}"}
                    print(f"  [r678] FATAL {vk}: {exc}\n{tb}", flush=True)
                finally:
                    _clear_torch_cache()

        status["models"][vk] = m_stat
        status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status["elapsed_total_s"] = round(time.time() - t_all, 1)
        write_status(status)

    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_status(status)
    print(f"\nALL DONE in {(time.time() - t_all)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
