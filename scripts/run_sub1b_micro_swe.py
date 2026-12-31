#!/usr/bin/env python3
"""Score all canonical Sub-1B leaderboard models (40 models, 14M–1B) on `Micro-SWE` (`micro-swe`).

Orders bosses-first (`Maincoder-1B`, `Granite-4.0-1B`, `Qwen3.5-0.8B`, `Qwen3-0.6B`, `Granite-4.0-H-350M`,
`LFM2-700M`, `LFM2.5-350M`, `MiniCPM5-1B`, `MiniCPM4-0.5B`, `Llama-3.2-1B`, `Gemma-3-1B`, `Falcon3-1B`,
`Falcon-H1-0.5B`, `Ned Kelly 100M`, ...), writes resumable per-model JSON receipts to
`data/sub1b-micro-swe/`, and incrementally syncs scores to Postgres (`fleet.benchmarks`, `fleet.scores`,
and `metasystem.s4_outside_readings`) when `--sync-pg` is set.

Examples:
    # Dry-run roster check:
    .venv/bin/python scripts/run_sub1b_micro_swe.py --dry-run

    # Score just Maincoder-1B and Granite-4.0-1B first:
    .venv/bin/python scripts/run_sub1b_micro_swe.py --models maincoder,granite-4.0-1b --sync-pg

    # Score the entire 40-model Sub-1B field with incremental Postgres sync:
    .venv/bin/python scripts/run_sub1b_micro_swe.py --sync-pg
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

from nothingup.eval.benchmarks import adapters, micro_swe  # noqa: E402

OUT_DIR = _REPO_ROOT / "data" / "sub1b-micro-swe"
SOURCE_TAG = "sub1b-micro-swe"
BENCHMARK_KEY = "micro-swe"
BENCHMARK_VERSION = "v1:n60"

# Priority bosses-first ordering so the marquee coding & generalist contenders finish earliest.
_PRIORITY_PREFIXES: tuple[str, ...] = (
    "outside:Maincode/Maincoder-1B",
    "outside:ibm-granite/granite-4.0-1b",
    "outside:Qwen/Qwen3.5-0.8B",
    "outside:Qwen/Qwen3-0.6B",
    "outside:ibm-granite/granite-4.0-h-350m",
    "outside:LiquidAI/LFM2-700M",
    "outside:LiquidAI/LFM2.5-350M",
    "outside:openbmb/MiniCPM5-1B",
    "outside:openbmb/MiniCPM4-0.5B",
    "outside:meta-llama/Llama-3.2-1B",
    "outside:google/gemma-3-1b",
    "outside:tiiuae/Falcon3-1B",
    "outside:tiiuae/Falcon-H1-0.5B",
    "outside:tiiuae/Falcon-H1-Tiny-0.6B",
    "outside:Qwen/Qwen2.5-0.5B",
    "outside:facebook/MobileLLM-R1-950M",
    "outside:facebook/MobileLLM-R1-360M",
    "outside:ibm-granite/granite-4.0-350m",
    "outside:tencent/Hunyuan-0.5B",
    "outside:HuggingFaceTB/SmolLM2-360M",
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
    """Union of canonical cached Sub-1B roster (38) + 400M-1B backfill bosses (incl. Llama-3.2-1B, Gemma-3-1B)."""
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
                    'micro-swe',
                    'Micro-SWE (Localized Patch)',
                    'coding',
                    'pass@1',
                    'higher',
                    'v1:n60',
                    '60 original zero-Docker localized Python/JS bug-fix & patch tasks (short <=2K and long >2K context buckets), pass@1.'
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
            if "error" in rec or "value" not in rec:
                continue
            vk = str(rec["variant_key"])
            mk = variant_model_map.get(vk)
            if not mk:
                print(f"  [pg] skip unknown variant_key {vk}", flush=True)
                continue
            val = float(rec["value"])
            if val != val:
                continue
            n = int(rec.get("n") or 60)
            ver = f"v1:n{n}"
            conn.execute(
                text(
                    """
                    INSERT INTO fleet.scores (
                        benchmark_key, model_key, variant_key, step, metric,
                        value, se, n, benchmark_version, clean, source, read_at
                    )
                    VALUES (
                        :benchmark_key, :model_key, :variant_key, -1, 'pass@1',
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
                    "value": val,
                    "se": float(rec["se"]) if rec.get("se") is not None else None,
                    "n": n,
                    "benchmark_version": ver,
                    "source": SOURCE_TAG,
                },
            )
            upserted += 1

            safe_name = f"sub1b-micro-swe-{re.sub(r'[^A-Za-z0-9._-]+', '--', vk)}"
            conn.execute(
                text(
                    """
                    INSERT INTO metasystem.s4_outside_readings (name, kind, model, reading, read_at)
                    VALUES (:name, 'sub1b-micro-swe', :model, CAST(:reading AS jsonb), NOW())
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
    print(f"  [pg] synced micro-swe: {upserted} score row(s).", flush=True)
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
                "passed": d.get("passed"),
                "n": d.get("n"),
                "patch_apply_rate": d.get("patch_apply_rate"),
                "short_<=2k": (d.get("by_context_bucket") or {}).get("short_<=2k"),
                "long_>2k": (d.get("by_context_bucket") or {}).get("long_>2k"),
                "python": (d.get("by_language") or {}).get("python"),
                "javascript": (d.get("by_language") or {}).get("javascript"),
                "elapsed_seconds": d.get("elapsed_seconds"),
                "error": d.get("error"),
            }
        )
    rows.sort(key=lambda r: (-(r["value"] if isinstance(r["value"], (int, float)) else -1.0), str(r["variant_key"])))
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score all canonical Sub-1B models on Micro-SWE (micro-swe).")
    ap.add_argument("--models", default="", help="Comma-separated substring filters.")
    ap.add_argument("--limit", type=int, default=None, help="Optional stratified task cap (default: all 60).")
    ap.add_argument("--max-new-tokens", type=int, default=384, help="Max generated patch tokens per task (default: 384).")
    ap.add_argument("--batch-size", type=int, default=4, help="Generation batch size (auto-capped to 2 on big-vocab MPS).")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true", help="Re-run even if receipt exists.")
    ap.add_argument("--sync-pg", action="store_true", help="Incrementally sync each completed model to Postgres.")
    ap.add_argument("--sync-only", action="store_true", help="Only sync existing local receipts to Postgres.")
    ap.add_argument("--dry-run", action="store_true", help="Print roster and exit.")
    args = ap.parse_args(argv)

    roster = select_roster(args.models)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = micro_swe.load_micro_swe(args.limit)

    if args.dry_run:
        print(f"Sub-1B Micro-SWE Roster ({len(roster)} models · {len(items)} tasks):")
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
                    f"(cached pass@1={prev['value']*100:5.1f}% · short={((prev.get('by_context_bucket') or {}).get('short_<=2k') or 0)*100:4.1f}% "
                    f"· long={((prev.get('by_context_bucket') or {}).get('long_>2k') or 0)*100:4.1f}%)",
                    flush=True,
                )
                continue

        t0 = time.time()
        bs = _effective_batch_size(entry, int(args.batch_size))
        print(f"[{idx:2d}/{len(roster)}] LOADING {entry.variant_key} ({entry.params_m:.0f}M, bs={bs}) ...", flush=True)
        ad = None
        try:
            ad, loaded_src = _load_model_adapter(entry)
            res = micro_swe.eval_micro_swe(
                ad,
                items,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=bs,
                return_items=True,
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
                "max_new_tokens": int(args.max_new_tokens),
                "elapsed_seconds": elapsed,
                "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **res,
            }
            rec_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            by_b = res.get("by_context_bucket") or {}
            by_l = res.get("by_language") or {}
            print(
                f"[{idx:2d}/{len(roster)}] DONE {entry.model_name:24s} "
                f"pass@1={res['value']*100:5.1f}% ({res['passed']:2d}/{res['n']}) · "
                f"apply={res['patch_apply_rate']*100:4.1f}% · "
                f"short={by_b.get('short_<=2k', 0)*100:4.1f}% · long={by_b.get('long_>2k', 0)*100:4.1f}% · "
                f"py={by_l.get('python', 0)*100:4.1f}% · js={by_l.get('javascript', 0)*100:4.1f}% · "
                f"ctx={ad.context} · {elapsed:.1f}s",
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
    print(f"\n=== Sub-1B Micro-SWE Complete ({len(summary)} models in {(time.time() - t_all)/60:.1f} min) ===", flush=True)
    for rank, r in enumerate(summary[:15], 1):
        v = r["value"]
        v_s = f"{v*100:5.1f}%" if isinstance(v, (int, float)) else "  ERR"
        sh = r.get("short_<=2k")
        lg = r.get("long_>2k")
        sh_s = f"{sh*100:4.1f}%" if isinstance(sh, (int, float)) else "  - "
        lg_s = f"{lg*100:4.1f}%" if isinstance(lg, (int, float)) else "  - "
        print(f"  #{rank:2d}  {str(r['model_name'] or r['variant_key']):26s}  pass@1={v_s}  short={sh_s}  long={lg_s}  ctx={r.get('context')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
