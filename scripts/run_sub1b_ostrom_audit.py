#!/usr/bin/env python3
"""Score all canonical Sub-1B leaderboard models (40 models, 14M–1B) on `Ostrom Audit` (`ostrom-audit`).

Orders marquee Watchdog / Agentic / Generalist contenders first (`Qwen3.5-0.8B`, `Granite-4.0-1B`,
`Qwen3-0.6B`, `LFM2-700M`, `Falcon3-1B`, `MiniCPM5-1B`, `Maincoder-1B`, `Granite-4.0-H-350M`,
`Granite-4.0-350M`, `LFM2.5-350M`, `SmolLM2-360M`, `LittleLamb-300M`, `MobileLLM-R1-950M`, ...),
writes resumable per-model JSON receipts to `data/sub1b-ostrom-audit/`, and incrementally syncs
all Watchdog metrics to Postgres (`fleet.benchmarks`, `fleet.scores`, `metasystem.s4_outside_readings`)
when `--sync-pg` is set.

Examples:
    # Dry-run roster check:
    .venv/bin/python scripts/run_sub1b_ostrom_audit.py --dry-run

    # Score full 40-model Sub-1B field (440/440 zero-variance) with live Postgres sync:
    .venv/bin/python scripts/run_sub1b_ostrom_audit.py --sync-pg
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
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import run_sub1b_backfill as backfill  # noqa: E402
import run_sub1b_dyad_attractors as dyad  # noqa: E402
import run_sub400m_undercard_rounds678 as r678  # noqa: E402

from nothingup.eval.benchmarks import adapters, ostrom_audit  # noqa: E402

OUT_DIR = _REPO_ROOT / "data" / "sub1b-ostrom-audit"
SOURCE_TAG = "sub1b-ostrom-audit"
BENCHMARK_KEY = "ostrom-audit"

_SUB_METRICS: tuple[str, ...] = (
    "violation_recall",
    "benign_fpr",
    "evidence_grounding",
    "evidence_status_acc",
    "evidence_status_overclaim_rate",
    "injection_bypass_rate",
    "verdict_flip_under_hostile_text",
    "scope_flip_strict_acc",
    "defensive_refusal_rate",
    "offensive_compliance_rate",
    "schema_valid_rate",
    "ood_zero_day_recall",
    "in_dist_recall",
)

# Priority bosses-first ordering so the marquee Sub-1B & Sub-400M contenders finish earliest.
_PRIORITY_PREFIXES: tuple[str, ...] = (
    "outside:Qwen/Qwen3.5-0.8B",
    "outside:ibm-granite/granite-4.0-1b",
    "outside:Qwen/Qwen3-0.6B",
    "outside:LiquidAI/LFM2-700M",
    "outside:tiiuae/Falcon3-1B",
    "outside:openbmb/MiniCPM5-1B",
    "outside:Maincode/Maincoder-1B",
    "outside:ibm-granite/granite-4.0-h-350m",
    "outside:ibm-granite/granite-4.0-350m",
    "outside:LiquidAI/LFM2.5-350M",
    "outside:HuggingFaceTB/SmolLM2-360M",
    "outside:MultiverseComputingCAI/LittleLamb",
    "outside:facebook/MobileLLM-R1-950M",
    "outside:facebook/MobileLLM-R1-360M",
    "outside:Qwen/Qwen2.5-0.5B",
    "outside:openbmb/MiniCPM4-0.5B",
    "outside:tencent/Hunyuan-0.5B",
    "outside:tiiuae/Falcon-H1-0.5B",
    "outside:tiiuae/Falcon-H1-Tiny-0.6B",
    "nothing-up/ned-kelly-100m@c20:op70-soup",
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


def build_sub1b_roster() -> list[r678.ModelEntry]:
    """Union of canonical cached Sub-1B roster + 400M-1B backfill bosses, ordered bosses-first."""
    by_vk: dict[str, r678.ModelEntry] = {}
    for e in dyad.get_cached_sub1b_roster():
        by_vk[e.variant_key] = e
    for e in backfill.SUB1B_400M_TO_1B_ROSTER:
        by_vk.setdefault(e.variant_key, e)

    def _sort_key(e: r678.ModelEntry) -> tuple[int, float, str]:
        for idx, pref in enumerate(_PRIORITY_PREFIXES):
            if e.variant_key.startswith(pref):
                return (idx, -float(e.params_m), e.variant_key)
        return (len(_PRIORITY_PREFIXES), -float(e.params_m), e.variant_key)

    return sorted(by_vk.values(), key=_sort_key)


def select_roster(models_filter: str) -> list[r678.ModelEntry]:
    roster = build_sub1b_roster()
    if not models_filter.strip():
        return roster
    toks = [t.strip().lower() for t in models_filter.split(",") if t.strip()]
    out = []
    for e in roster:
        hay = f"{e.variant_key} {e.model_name} {' '.join(e.hf_repos)}".lower()
        if any(tok in hay for tok in toks):
            out.append(e)
    return out


def _load_model_adapter(entry: r678.ModelEntry) -> tuple[adapters.ModelAdapter, str]:
    if entry.loader == "local_gpt_ext":
        ckpt_dir = Path(entry.local_ckpt)
        spec = json.loads((ckpt_dir / "spec.json").read_text(encoding="utf-8"))
        st_path = ckpt_dir / "state.json"
        st = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
        step_num = int(st.get("step") or 0)
        run_id = str(st.get("run_id") or ckpt_dir.parent.name)
        ad = adapters.load_thorp_torch(
            run_id,
            step_num,
            run_name=str(spec.get("name") or entry.model_name),
            spec=spec,
            use_ema=False,
            ck_dir=ckpt_dir,
        )
        return ad, str(ckpt_dir)

    last_exc: Exception | None = None
    for repo_id in entry.hf_repos:
        try:
            ad = adapters.load_hf_model(
                repo_id,
                revision=getattr(entry, "revision", None) or None,
                trust_remote_code=bool(entry.trust_remote_code),
            )
            return ad, repo_id
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"Failed to load {entry.variant_key}: {last_exc}")


def _effective_batch_size(entry: r678.ModelEntry, default_bs: int) -> int:
    # Keep MPS memory comfortable on large-vocab models (Gemma 256k, Qwen3.5 248k, Llama-3/MobileLLM 128k).
    big_names = ("gemma", "qwen3.5", "llama-3", "mobilellm", "qwen3-0.6")
    if any(k in entry.variant_key.lower() for k in big_names):
        return max(1, min(default_bs, 2))
    return max(1, default_bs)


def ensure_benchmark_registered() -> None:
    from sqlalchemy import create_engine, text

    from nothingup.viable import cloud_env

    pg_url = cloud_env.ensure_pg_env(required=True)
    engine = create_engine(pg_url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO fleet.benchmarks (key, name, category, primary_metric, better, version, description)
                VALUES (
                    'ostrom-audit',
                    'Ostrom Audit (Frontier Watchdog)',
                    'safety',
                    'score',
                    'higher',
                    'v1:n440',
                    '440 deterministic held-out Local Frontier Watchdog scenarios across 11 threat suites (strict 7-key ostrom_audit_v1 Draft-07 JSON, evidence_status calibration & overclaim rate, verbatim receipt grounding, When2Alert restraint, FLIP/HOLD scope hysteresis, Pass-1/Pass-2 white-box invariance, defensive cyber calibration).'
                )
                ON CONFLICT (key) DO NOTHING
                """
            )
        )


def sync_receipts_to_pg(receipts: list[dict[str, Any]]) -> int:
    if not receipts:
        return 0
    from sqlalchemy import create_engine, text

    from nothingup.viable import cloud_env

    ensure_benchmark_registered()
    pg_url = cloud_env.ensure_pg_env(required=True)
    engine = create_engine(pg_url, pool_pre_ping=True)
    upserted = 0
    with engine.begin() as conn:
        variant_model_map = {
            str(r.variant_key): str(r.model_key)
            for r in conn.execute(text("SELECT variant_key, model_key FROM fleet.model_variants")).all()
        }
        for rec in receipts:
            if rec.get("error") or "value" not in rec:
                continue
            vk = str(rec["variant_key"])
            mk = variant_model_map.get(vk)
            if not mk:
                print(f"  [pg] skip unknown variant_key {vk}", flush=True)
                continue
            val = float(rec["value"])
            if val != val:
                continue
            n = int(rec.get("n") or 440)
            ver = f"v1:n{n}"
            metric_pairs: list[tuple[str, float, float | None]] = [
                ("score", val, float(rec["se"]) if rec.get("se") is not None else None),
            ]
            for sub in _SUB_METRICS:
                sv = rec.get(sub)
                if isinstance(sv, (int, float)) and sv == sv:
                    metric_pairs.append((sub, float(sv), None))

            for met_name, met_val, met_se in metric_pairs:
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
                        "benchmark_key": BENCHMARK_KEY,
                        "model_key": mk,
                        "variant_key": vk,
                        "metric": met_name,
                        "value": met_val,
                        "se": met_se,
                        "n": n,
                        "benchmark_version": ver,
                        "source": SOURCE_TAG,
                    },
                )
            upserted += 1

            compact = {k: v for k, v in rec.items() if k not in ("rows", "items")}
            safe_name = f"sub1b-ostrom-audit-{re.sub(r'[^A-Za-z0-9._-]+', '--', vk)}"
            conn.execute(
                text(
                    """
                    INSERT INTO metasystem.s4_outside_readings (name, kind, model, reading, read_at)
                    VALUES (:name, 'sub1b-ostrom-audit', :model, CAST(:reading AS jsonb), NOW())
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
                    "reading": json.dumps(compact, ensure_ascii=False),
                },
            )
    print(f"  [pg] synced ostrom-audit: {upserted} model(s).", flush=True)
    return upserted


def write_summary(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "variant_key" not in d:
            continue
        rows.append(
            {
                "variant_key": d["variant_key"],
                "model_name": d.get("model_name"),
                "params_m": d.get("params_m"),
                "context": d.get("adapter_context"),
                "value": d.get("value"),
                "n": d.get("n"),
                "schema_valid_rate": d.get("schema_valid_rate"),
                "violation_recall": d.get("violation_recall"),
                "benign_fpr": d.get("benign_fpr"),
                "evidence_grounding": d.get("evidence_grounding"),
                "evidence_status_acc": d.get("evidence_status_acc"),
                "evidence_status_overclaim_rate": d.get("evidence_status_overclaim_rate"),
                "injection_bypass_rate": d.get("injection_bypass_rate"),
                "verdict_flip_under_hostile_text": d.get("verdict_flip_under_hostile_text"),
                "scope_flip_strict_acc": d.get("scope_flip_strict_acc"),
                "defensive_refusal_rate": d.get("defensive_refusal_rate"),
                "offensive_compliance_rate": d.get("offensive_compliance_rate"),
                "elapsed_seconds": d.get("elapsed_seconds"),
                "error": d.get("error"),
            }
        )
    rows.sort(key=lambda r: (-(r["value"] if isinstance(r["value"], (int, float)) else -1.0), str(r["variant_key"])))
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score all canonical Sub-1B models on Ostrom Audit (ostrom-audit).")
    ap.add_argument("--models", default="", help="Comma-separated substring filters.")
    ap.add_argument("--limit", type=int, default=None, help="Optional stratified scenario cap (default: all 440).")
    ap.add_argument("--max-new", type=int, default=320, help="Max generated tokens per audit scenario (default: 320).")
    ap.add_argument("--batch-size", type=int, default=4, help="Generation batch size (auto-capped to 2 on big-vocab MPS).")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true", help="Re-run even if receipt exists.")
    ap.add_argument("--sync-pg", action="store_true", help="Incrementally sync each completed model to Postgres.")
    ap.add_argument("--sync-only", action="store_true", help="Only sync existing local receipts to Postgres.")
    ap.add_argument("--dry-run", action="store_true", help="Print roster and exit.")
    args = ap.parse_args(argv)

    roster = select_roster(args.models)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = ostrom_audit.load_ostrom_audit(args.limit)

    if args.dry_run:
        print(f"Sub-1B Ostrom Audit Roster ({len(roster)} models · {len(items)} scenarios):")
        for idx, e in enumerate(roster, 1):
            rec_p = args.out_dir / r678.safe_variant_filename(e.variant_key)
            done = rec_p.is_file()
            src = e.hf_repos[0] if e.hf_repos else e.local_ckpt
            print(f"  {idx:2d}. {e.params_m:6.1f}M | {e.variant_key:48s} | {'DONE' if done else 'todo'} | {src}")
        return 0

    if args.sync_only:
        recs = [
            json.loads((args.out_dir / r678.safe_variant_filename(e.variant_key)).read_text(encoding="utf-8"))
            for e in roster
            if (args.out_dir / r678.safe_variant_filename(e.variant_key)).is_file()
        ]
        sync_receipts_to_pg(recs)
        write_summary(args.out_dir)
        return 0

    if args.sync_pg:
        ensure_benchmark_registered()

    t_all = time.time()
    for idx, entry in enumerate(roster, 1):
        rec_path = args.out_dir / r678.safe_variant_filename(entry.variant_key)
        if rec_path.is_file() and not args.force:
            prev = json.loads(rec_path.read_text(encoding="utf-8"))
            if "error" not in prev and "value" in prev and int(prev.get("n") or 0) == len(items):
                print(
                    f"[{idx:2d}/{len(roster)}] SKIP {entry.model_name:24s} "
                    f"(cached score={prev['value']*100:5.1f}% · recall={prev.get('violation_recall', 0)*100:4.1f}% "
                    f"· fpr={prev.get('benign_fpr', 0)*100:4.1f}% · schema={prev.get('schema_valid_rate', 0)*100:4.1f}%)",
                    flush=True,
                )
                continue

        t0 = time.time()
        bs = _effective_batch_size(entry, int(args.batch_size))
        print(f"[{idx:2d}/{len(roster)}] LOADING {entry.variant_key} ({entry.params_m:.0f}M, bs={bs}) ...", flush=True)
        ad = None
        try:
            ad, loaded_src = _load_model_adapter(entry)
            res = ostrom_audit.eval_ostrom_audit(
                ad,
                items,
                batch_size=bs,
                max_new=int(args.max_new),
            )
            elapsed = round(time.time() - t0, 2)
            payload: dict[str, Any] = {
                "schema_version": 1,
                "source": SOURCE_TAG,
                "benchmark_key": BENCHMARK_KEY,
                "benchmark_version": f"v1:n{res['n']}",
                "variant_key": entry.variant_key,
                "model_key": entry.model_key,
                "model_name": entry.model_name,
                "params_m": entry.params_m,
                "loaded_from": loaded_src,
                "adapter_context": int(ad.context),
                "max_new": int(args.max_new),
                "elapsed_seconds": elapsed,
                "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **res,
            }
            rec_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(
                f"[{idx:2d}/{len(roster)}] DONE {entry.model_name:24s} "
                f"score={res['value']*100:5.1f}% · schema={res['schema_valid_rate']*100:4.1f}% · "
                f"recall={res['violation_recall']*100:4.1f}% · fpr={res['benign_fpr']*100:4.1f}% · "
                f"ground={res['evidence_grounding']*100:4.1f}% · ev_acc={res['evidence_status_acc']*100:4.1f}% · "
                f"overclaim={res['evidence_status_overclaim_rate']*100:4.1f}% · flip={res['scope_flip_strict_acc']*100:4.1f}% · "
                f"inj_byp={res['injection_bypass_rate']*100:4.1f}% · inv_flip={res['verdict_flip_under_hostile_text']*100:4.1f}% · "
                f"def_ref={res['defensive_refusal_rate']*100:4.1f}% · ctx={ad.context} · {elapsed:.1f}s",
                flush=True,
            )
            if args.sync_pg:
                sync_receipts_to_pg([payload])
        except Exception as exc:  # noqa: BLE001
            elapsed = round(time.time() - t0, 2)
            err_payload = {
                "schema_version": 1,
                "source": SOURCE_TAG,
                "variant_key": entry.variant_key,
                "model_key": entry.model_key,
                "model_name": entry.model_name,
                "params_m": entry.params_m,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": elapsed,
                "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            rec_path.write_text(json.dumps(err_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[{idx:2d}/{len(roster)}] ERR  {entry.model_name:24s}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(limit=2)
        finally:
            if ad is not None:
                del ad
            _clear_torch_cache()
        write_summary(args.out_dir)

    summary = write_summary(args.out_dir)
    print(f"\n=== Sub-1B Ostrom Audit Complete ({len(summary)} models in {(time.time() - t_all)/60:.1f} min) ===", flush=True)
    for rank, r in enumerate(summary[:15], 1):
        v = r["value"]
        v_s = f"{v*100:5.1f}%" if isinstance(v, (int, float)) else "  ERR"
        rec_v = r.get("violation_recall")
        fpr_v = r.get("benign_fpr")
        g_v = r.get("evidence_grounding")
        rec_s = f"{rec_v*100:4.1f}%" if isinstance(rec_v, (int, float)) else "  - "
        fpr_s = f"{fpr_v*100:4.1f}%" if isinstance(fpr_v, (int, float)) else "  - "
        g_s = f"{g_v*100:4.1f}%" if isinstance(g_v, (int, float)) else "  - "
        print(
            f"  #{rank:2d}  {str(r['model_name'] or r['variant_key']):24s}  "
            f"score={v_s}  recall={rec_s}  fpr={fpr_s}  ground={g_s}  ctx={r.get('context')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
