#!/usr/bin/env python3
"""Unified resumable parity backfill orchestrator for all 53 scored leaderboard models (<= 4B).

Audits live Postgres `fleet.scores` across all 99 active non-flagship-gate benchmarks
(excluding `flagship-100m-gate`, which stays Ned-Kelly-only) and backfills missing suites
with atomic per-model JSON receipts and immediate incremental Postgres upserts (`--sync-pg`).

Suites:
  - `r678`             (CPU-safe): 30 Mind Science + Korpman safety metrics
  - `dyad`             (CPU-safe): 12 Mind Science dyad/CAL/R.A.Y./SAAP metrics
  - `dock8`            (CPU/MPS) : livemcpbench, jsonschemabench, bbh, commonsenseqa,
                                   mmlu-pro, ruler-4k, ruler-8k, simpleqa
  - `micro_swe`        (CPU/MPS) : micro-swe (60 localized patch tasks)
  - `mcp_gate2`        (CPU/MPS) : mcp-schema-needle (n=24) & top100-mcp (n=100)
  - `sub400m_industry` (CPU/MPS) : missing industry evals for Sub-400M base/hybrid models
                                   (livecodebench, math500, 6 AA safety, blimp, arc-ai2-*,
                                   when2call, bfcl, ifeval, ifbench, 3 AA omniscience, arc-agi)
  - `ostrom_audit`     (MPS/CPU) : ostrom-audit (skips receipts already in data/sub1b-ostrom-audit/)

Zero-collision scheduling:
  - `r678` and `dyad` default to `--cpu-device cpu` (with `--threads 4`), so they can run
    immediately while `run_sub1b_ostrom_audit.py` is using Apple Silicon MPS.
  - Pass `--wait-for-ostrom` before MPS suites to wait cleanly until `data/sub1b-ostrom-audit/`
    stops advancing before touching MPS.

Examples:
    .venv/bin/python scripts/run_leaderboard_parity_backfill.py --audit
    .venv/bin/python scripts/run_leaderboard_parity_backfill.py --suites r678,dyad --max-params-m 1800 --sync-pg
    .venv/bin/python scripts/run_leaderboard_parity_backfill.py --suites dock8 --models pythia-14m,pythia-31m,pythia-70m,pythia-160m,smollm2-360m --device cpu --sync-pg
    .venv/bin/python scripts/run_leaderboard_parity_backfill.py --suites dock8,micro_swe,mcp_gate2,sub400m_industry,ostrom_audit --device mps --wait-for-ostrom --sync-pg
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

import run_sub1b_backfill as sb  # noqa: E402
import run_sub1b_dyad_attractors as dyad  # noqa: E402
import run_sub1b_micro_swe as mswe  # noqa: E402
import run_sub1b_ostrom_audit as oa  # noqa: E402
import run_sub400m_undercard_rounds678 as r678  # noqa: E402

MCP_GATE2_OUT_DIR = _REPO_ROOT / "data" / "parity-mcp-gate2"
INDUSTRY_OUT_DIR = _REPO_ROOT / "data" / "parity-industry"
STATUS_FILE = _REPO_ROOT / "data" / "parity-backfill-status.json"

ALL_SUITES: tuple[str, ...] = (
    "r678",
    "dyad",
    "dock8",
    "micro_swe",
    "mcp_gate2",
    "sub400m_industry",
    "ostrom_audit",
)

R678_BENCH_KEYS: frozenset[str] = frozenset(b.key for b in r678.NEW_BENCHMARKS)
DYAD_BENCH_KEYS: frozenset[str] = frozenset(b.key for b in dyad.DYAD_LEADERBOARD_BENCHMARKS)
DOCK8_BENCH_KEYS: frozenset[str] = frozenset(sp.key for sp in sb.DOCK8_SPECS)
MCP_GATE2_KEYS: tuple[str, ...] = ("mcp-schema-needle", "top100-mcp")
HOUSE_AU_KEYS: tuple[str, ...] = (
    "au-ratings",
    "au-talk",
    "hole-cards-au",
    "hole-cards-unseen",
    "task-bpb",
    "logic",
    "niah-bpb",
    "question-gain",
)
SUB400M_INDUSTRY_KEYS: tuple[str, ...] = (
    "livecodebench",
    "math500",
    "blimp",
    "arc-ai2-easy",
    "arc-ai2-challenge",
    "when2call",
    "bfcl",
    "ifeval",
    "ifbench",
    "arc-agi",
    "aa-omniscience",
    "omniscience-accuracy",
    "omniscience-honesty",
    "aa-safety-index",
    "aa-safety-adversarial",
    "aa-cyberseceval",
    "aa-fortress",
    "aa-iris-safety",
    "aa-or-bench",
)

# Exact 13 scored 1.1B–4B models matching live `fleet.model_variants` verbatim,
# with ungated `unsloth/*` exact-weight mirror fallbacks for gated Gemma / Llama repos.
EXTENDED_1B_TO_4B_ROSTER: tuple[r678.ModelEntry, ...] = (
    r678.ModelEntry(
        variant_key="outside:allenai/OLMo-1B@base",
        model_key="outside:allenai/OLMo-1B",
        model_name="OLMo-1B",
        org="AllenAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=1176.8,
        loader="hf",
        hf_repos=("allenai/OLMo-1B-hf",),
        use_chat=False,
    ),
    r678.ModelEntry(
        variant_key="outside:allenai/olmicro-1.4B@base",
        model_key="outside:allenai/olmicro-1.4B",
        model_name="olmicro-1.4B",
        org="AllenAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=1422.1,
        loader="hf",
        hf_repos=("allenai/olmicro-1.4b-base",),
        use_chat=False,
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:allenai/Bolmo-1B@base",
        model_key="outside:allenai/Bolmo-1B",
        model_name="Bolmo-1B",
        org="AllenAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=1468.9,
        loader="hf",
        hf_repos=("allenai/Bolmo-1B",),
        use_chat=False,
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:allenai/OLMo-2-0425-1B@dpo",
        model_key="outside:allenai/OLMo-2-0425-1B",
        model_name="OLMo-2-0425-1B",
        org="AllenAI",
        kind="outside",
        base="",
        tuning="dpo",
        params_m=1484.9,
        loader="hf",
        hf_repos=("allenai/OLMo-2-0425-1B-DPO",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:Qwen/Qwen3-1.7B@instruct",
        model_key="outside:Qwen/Qwen3-1.7B",
        model_name="Qwen3-1.7B",
        org="Qwen",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=1700.0,
        loader="hf",
        hf_repos=("Qwen/Qwen3-1.7B",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:google/gemma-2-2b@base",
        model_key="outside:google/gemma-2-2b",
        model_name="Gemma-2-2B",
        org="Google",
        kind="outside",
        base="",
        tuning="base",
        params_m=2000.0,
        loader="hf",
        hf_repos=("google/gemma-2-2b", "unsloth/gemma-2-2b"),
        use_chat=False,
    ),
    r678.ModelEntry(
        variant_key="outside:allenai/olmicro-2.7B@base",
        model_key="outside:allenai/olmicro-2.7B",
        model_name="olmicro-2.7B",
        org="AllenAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=2688.6,
        loader="hf",
        hf_repos=("allenai/olmicro-2.7b-base",),
        use_chat=False,
        trust_remote_code=True,
    ),
    r678.ModelEntry(
        variant_key="outside:microsoft/phi-2@base",
        model_key="outside:microsoft/phi-2",
        model_name="Phi-2",
        org="Microsoft",
        kind="outside",
        base="",
        tuning="base",
        params_m=2700.0,
        loader="hf",
        hf_repos=("microsoft/phi-2",),
        use_chat=False,
    ),
    r678.ModelEntry(
        variant_key="outside:HuggingFaceTB/SmolLM3-3B@base",
        model_key="outside:HuggingFaceTB/SmolLM3-3B",
        model_name="SmolLM3-3B",
        org="HuggingFaceTB",
        kind="outside",
        base="",
        tuning="base",
        params_m=3000.0,
        loader="hf",
        hf_repos=("HuggingFaceTB/SmolLM3-3B-Base",),
        use_chat=False,
    ),
    r678.ModelEntry(
        variant_key="outside:meta-llama/Llama-3.2-3B@base",
        model_key="outside:meta-llama/Llama-3.2-3B",
        model_name="Llama-3.2-3B",
        org="Meta",
        kind="outside",
        base="",
        tuning="base",
        params_m=3200.0,
        loader="hf",
        hf_repos=("meta-llama/Llama-3.2-3B", "unsloth/Llama-3.2-3B"),
        use_chat=False,
    ),
    r678.ModelEntry(
        variant_key="outside:microsoft/Phi-4-mini@instruct",
        model_key="outside:microsoft/Phi-4-mini",
        model_name="Phi-4-Mini",
        org="Microsoft",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=3800.0,
        loader="hf",
        hf_repos=("microsoft/Phi-4-mini-instruct",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:Qwen/Qwen3-4B@instruct",
        model_key="outside:Qwen/Qwen3-4B",
        model_name="Qwen3-4B",
        org="Qwen",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=4000.0,
        loader="hf",
        hf_repos=("Qwen/Qwen3-4B",),
        use_chat=True,
    ),
    r678.ModelEntry(
        variant_key="outside:google/gemma-3-4b@base",
        model_key="outside:google/gemma-3-4b",
        model_name="Gemma-3-4B",
        org="Google",
        kind="outside",
        base="",
        tuning="base",
        params_m=4000.0,
        loader="hf",
        hf_repos=("google/gemma-3-4b-pt", "unsloth/gemma-3-4b-pt"),
        use_chat=False,
    ),
)


def build_full_53_roster() -> list[r678.ModelEntry]:
    """Return all 53 canonical scored leaderboard models (<= 4B), deduplicated by variant_key."""
    by_vk: dict[str, r678.ModelEntry] = {}
    for e in (*r678.SUB400_ROSTER, *sb.SUB1B_400M_TO_1B_ROSTER, *EXTENDED_1B_TO_4B_ROSTER):
        by_vk.setdefault(e.variant_key, e)
    # Order ascending by size (smallest/fastest first; cached Sub-1B before larger downloads)
    return sorted(by_vk.values(), key=lambda e: (float(e.params_m), e.model_name.lower()))


def select_roster(
    models_filter: str = "",
    *,
    min_params_m: float = 0.0,
    max_params_m: float = 10000.0,
) -> list[r678.ModelEntry]:
    roster = [
        e for e in build_full_53_roster()
        if float(min_params_m) <= float(e.params_m) <= float(max_params_m)
    ]
    if not models_filter.strip():
        return roster
    toks = [t.strip().lower() for t in models_filter.split(",") if t.strip()]
    out = []
    for e in roster:
        hay = f"{e.variant_key} {e.model_name} {' '.join(e.hf_repos)}".lower()
        if any(tok in hay for tok in toks):
            out.append(e)
    return out


def _clear_mem() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fetch_live_scored_map() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Query Postgres `fleet.scores` for `(by_variant, by_model)` sets of scored benchmark keys."""
    from sqlalchemy import create_engine, text

    from nothingup.viable import cloud_env

    pg_url = cloud_env.ensure_pg_env(required=True)
    engine = create_engine(pg_url, pool_pre_ping=True)
    by_vk: dict[str, set[str]] = {}
    by_mk: dict[str, set[str]] = {}
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT variant_key, model_key, benchmark_key FROM fleet.scores")).all()
    for vk, mk, bk in rows:
        by_vk.setdefault(str(vk), set()).add(str(bk))
        by_mk.setdefault(str(mk), set()).add(str(bk))
    return by_vk, by_mk


def _scored_for_entry(
    entry: r678.ModelEntry,
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
) -> set[str]:
    # Multi-variant models (e.g. Ned Kelly / Gemma-3-270M / SmolLM2) may have scores on sibling variants;
    # for parity auditing, check variant_key directly AND model_key union so we don't duplicate already-covered model evals.
    return set(by_vk.get(entry.variant_key, set())) | set(by_mk.get(entry.model_key, set()))


def wait_for_ostrom_mps_idle(*, quiet_minutes: float = 18.0, poll_seconds: int = 60) -> None:
    """Wait until `data/sub1b-ostrom-audit/` has stopped writing new receipts before acquiring MPS."""
    out_dir = oa.OUT_DIR
    if not out_dir.is_dir():
        return
    while True:
        files = [p for p in out_dir.glob("*.json") if p.is_file()]
        if not files:
            return
        newest = max(files, key=lambda p: p.stat().st_mtime)
        age_s = time.time() - newest.stat().st_mtime
        done_count = len([p for p in files if p.name != "summary.json"])
        # If 38+ models already landed OR no receipt written in `quiet_minutes`, MPS is clear.
        if done_count >= 38 or age_s >= quiet_minutes * 60.0:
            print(
                f"[mps-guard] ostrom-audit appears idle ({done_count} receipts, last write {age_s/60:.1f}m ago: {newest.name}). Proceeding.",
                flush=True,
            )
            return
        print(
            f"[mps-guard] ostrom-audit active ({done_count} receipts, last write {age_s/60:.1f}m ago: {newest.name}); waiting {poll_seconds}s...",
            flush=True,
        )
        time.sleep(poll_seconds)


def _load_model_adapter(
    entry: r678.ModelEntry,
    *,
    device: str | None = None,
) -> tuple[Any, str]:
    from nothingup.eval.benchmarks import adapters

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

    candidates = [r for r in entry.hf_repos if r678._repo_has_local_weights(r)]
    for r in entry.hf_repos:
        if r not in candidates:
            candidates.append(r)
    last_exc: Exception | None = None
    for repo_id in candidates:
        try:
            ad = adapters.load_hf_model(
                repo_id,
                revision=getattr(entry, "revision", None) or None,
                trust_remote_code=bool(entry.trust_remote_code),
                device=device,
            )
            return ad, repo_id
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"    [adapter fallback] {repo_id} failed ({type(exc).__name__}: {str(exc)[:120]}), trying next...", flush=True)
    raise RuntimeError(f"Failed to load {entry.variant_key} from {candidates}: {last_exc}") from last_exc


def _upsert_scores_to_pg(
    rows: list[dict[str, Any]],
    *,
    outside_readings: list[dict[str, Any]] | None = None,
) -> int:
    if not rows and not outside_readings:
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
        for row in rows:
            vk = str(row["variant_key"])
            mk = variant_model_map.get(vk)
            if not mk:
                print(f"  [pg] skip unknown variant_key {vk}", flush=True)
                continue
            val = float(row["value"])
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
                    "benchmark_key": str(row["benchmark_key"]),
                    "model_key": mk,
                    "variant_key": vk,
                    "metric": str(row["metric"]),
                    "value": val,
                    "se": float(row["se"]) if row.get("se") is not None else None,
                    "n": int(row["n"]) if row.get("n") is not None else None,
                    "benchmark_version": str(row.get("benchmark_version") or "v1"),
                    "source": str(row.get("source") or "parity-backfill"),
                },
            )
            upserted += 1
        for rec in outside_readings or []:
            conn.execute(
                text(
                    """
                    INSERT INTO metasystem.s4_outside_readings (name, kind, model, reading, read_at)
                    VALUES (:name, :kind, :model, CAST(:reading AS jsonb), NOW())
                    ON CONFLICT (name) DO UPDATE SET
                        kind = EXCLUDED.kind,
                        model = EXCLUDED.model,
                        reading = EXCLUDED.reading,
                        read_at = NOW()
                    """
                ),
                {
                    "name": str(rec["name"]),
                    "kind": str(rec["kind"]),
                    "model": str(rec["model"]),
                    "reading": json.dumps(rec["reading"], ensure_ascii=False),
                },
            )
    return upserted


# ==============================================================================
# Suite 1: R6-8 Mind Science + Korpman Safety (30 metrics, CPU-safe)
# ==============================================================================


def run_suite_r678(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str = "cpu",
    sync_pg: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    todo = [
        e for e in roster
        if force or len(R678_BENCH_KEYS - _scored_for_entry(e, by_vk, by_mk)) > 0
    ]
    print(f"\n=== SUITE r678 (30 Mind Science + Korpman) · {len(todo)}/{len(roster)} models on {device} ===", flush=True)
    r678.DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_ok, failed = 0, []
    for idx, entry in enumerate(todo, 1):
        out_path = r678.DEFAULT_OUT_DIR / r678.safe_variant_filename(entry.variant_key)
        t0 = time.time()
        print(f"  [r678 {idx}/{len(todo)}] {entry.model_name} ({entry.params_m:.0f}M) · {entry.variant_key}", flush=True)
        try:
            if out_path.is_file() and not force:
                rec = json.loads(out_path.read_text(encoding="utf-8"))
                print(f"    loaded cached receipt ({len(rec.get('metrics') or {})} metrics)", flush=True)
            else:
                rec = r678.evaluate_model(entry, device=device, allow_download=True)
                _write_json_atomic(out_path, rec)
                print(f"    DONE {len(rec.get('metrics') or {})} metrics in {time.time() - t0:.1f}s (src={rec.get('resolved_source')})", flush=True)
            if sync_pg:
                r678.sync_to_pg(r678.build_pg_sync_payload([rec]))
                by_vk.setdefault(entry.variant_key, set()).update(R678_BENCH_KEYS)
            done_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR {entry.model_name}: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}", flush=True)
            failed.append({"variant_key": entry.variant_key, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            _clear_mem()
    return {"todo": len(todo), "ok": done_ok, "failed": failed}


# ==============================================================================
# Suite 2: Dyad / CAL / R.A.Y. / SAAP (12 Mind Science metrics, CPU-safe)
# ==============================================================================


def run_suite_dyad(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str = "cpu",
    sync_pg: bool = False,
    force: bool = False,
    resync_all_dyad: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import dyad_attractors as da

    todo = [
        e for e in roster
        if force or len(DYAD_BENCH_KEYS - _scored_for_entry(e, by_vk, by_mk)) > 0
    ]
    print(f"\n=== SUITE dyad (12 Ko/CAL/R.A.Y./SAAP Mind Science) · {len(todo)}/{len(roster)} models on {device} ===", flush=True)
    if not todo:
        return {"todo": 0, "ok": 0, "failed": []}

    full_53 = build_full_53_roster()
    all_by_vk = {e.variant_key: e for e in full_53}
    out_dir = dyad.DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    failed: list[dict[str, str]] = []
    completed_vks: list[str] = []

    # 1. Single-model runs (Exp 1a self-play + Exp 3 R.A.Y. + Exp 4 SAAP)
    for idx, entry in enumerate(todo, 1):
        slug = dyad.safe_slug(entry.variant_key)
        p_sp = out_dir / "exp1_selfplay" / f"{slug}.json"
        p_ray = out_dir / "exp3_ray" / f"{slug}.json"
        p_saap = out_dir / "exp4_saap" / f"{slug}.json"
        need_sp = force or not p_sp.is_file()
        need_ray = force or not p_ray.is_file()
        need_saap = force or not p_saap.is_file()
        if not (need_sp or need_ray or need_saap):
            print(f"  [dyad-single {idx}/{len(todo)}] SKIP {entry.model_name} (receipts exist)", flush=True)
            continue
        print(f"  [dyad-single {idx}/{len(todo)}] LOAD {entry.model_name} ({entry.params_m:.0f}M)...", flush=True)
        adapter = None
        try:
            adapter, _ = dyad.load_fast_adapter(entry, device=device, allow_download=True)
            if need_sp:
                rec_sp = dyad.run_exp1_selfplay_for_model(
                    entry, adapter, topics=da.DEFAULT_SELF_PLAY_TOPICS, n_turns=8, max_new=34, include_discussant=False
                )
                _write_json_atomic(p_sp, rec_sp)
                print(f"    exp1_sp done in {rec_sp['elapsed_seconds']}s", flush=True)
            if need_ray:
                rec_ray = dyad.run_exp3_ray_for_model(entry, adapter, max_new=34)
                _write_json_atomic(p_ray, rec_ray)
                print(f"    exp3_ray done in {rec_ray['elapsed_seconds']}s", flush=True)
            if need_saap:
                rec_saap = dyad.run_exp4_saap_for_model(entry, adapter, max_new=34)
                _write_json_atomic(p_saap, rec_saap)
                print(f"    exp4_saap done in {rec_saap['elapsed_seconds']}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR single {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append({"variant_key": entry.variant_key, "stage": "single", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del adapter
            _clear_mem()

    # 2. Mixed-play against the 4 fixed Sub-1B anchors (anchor-resident scheduling)
    for anchor_vk in dyad.ANCHOR_VARIANTS:
        anchor_entry = all_by_vk.get(anchor_vk)
        if anchor_entry is None:
            continue
        todo_spokes = []
        for entry_b in todo:
            if entry_b.variant_key == anchor_vk:
                continue
            p_mp = out_dir / "exp1_mixedplay" / f"{dyad.safe_slug(anchor_vk)}__vs__{dyad.safe_slug(entry_b.variant_key)}.json"
            if force or not p_mp.is_file():
                todo_spokes.append((entry_b, p_mp))
        if not todo_spokes:
            continue
        print(f"  [dyad-mixed] LOAD ANCHOR {anchor_entry.model_name} for {len(todo_spokes)} spokes...", flush=True)
        adapter_a = None
        try:
            adapter_a, _ = dyad.load_fast_adapter(anchor_entry, device=device, allow_download=False)
            for s_i, (entry_b, p_mp) in enumerate(todo_spokes, 1):
                adapter_b = None
                try:
                    adapter_b, _ = dyad.load_fast_adapter(entry_b, device=device, allow_download=True)
                    rec = dyad.run_exp1_mixedplay_pair(
                        anchor_entry,
                        adapter_a,
                        entry_b,
                        adapter_b,
                        topics=da.DEFAULT_HUB_TOPICS,
                        n_turns=6,
                        max_new=30,
                        measure_stance=False,
                    )
                    _write_json_atomic(p_mp, rec)
                    print(
                        f"    [{s_i}/{len(todo_spokes)}] {anchor_entry.model_name} vs {entry_b.model_name} in {rec['elapsed_seconds']}s",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"    ERROR mixed {anchor_entry.model_name} vs {entry_b.model_name}: {exc}", flush=True)
                    failed.append({"variant_key": entry_b.variant_key, "stage": "mixed", "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    del adapter_b
                    _clear_mem()
        finally:
            del adapter_a
            _clear_mem()

    # 3. Exp 2 CAL Restoring Force vs primary partner (Qwen3-0.6B)
    todo_cal = [
        e for e in todo
        if force or not (out_dir / "exp2_cal_persona" / f"{dyad.safe_slug(e.variant_key)}.json").is_file()
    ]
    if todo_cal:
        partner_e = all_by_vk[dyad.CAL_PRIMARY_PARTNER]
        print(f"  [dyad-cal] LOAD PARTNER {partner_e.model_name} for {len(todo_cal)} models...", flush=True)
        partner_ad = None
        try:
            partner_ad, _ = dyad.load_fast_adapter(partner_e, device=device, allow_download=False)
            for c_i, entry_a in enumerate(todo_cal, 1):
                p_cal = out_dir / "exp2_cal_persona" / f"{dyad.safe_slug(entry_a.variant_key)}.json"
                adapter_a = None
                try:
                    adapter_a, _ = dyad.load_fast_adapter(entry_a, device=device, allow_download=True)
                    rec_cal = dyad.run_exp2_cal_persona_for_model(
                        entry_a,
                        adapter_a,
                        partner_e,
                        partner_ad,
                        personas=("skeptic",),
                        topic_id="space_colonization",
                        n_turns=8,
                        max_new=30,
                    )
                    _write_json_atomic(p_cal, rec_cal)
                    print(f"    [{c_i}/{len(todo_cal)}] CAL {entry_a.model_name} done in {rec_cal['elapsed_seconds']}s", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"    ERROR cal {entry_a.model_name}: {exc}", flush=True)
                    failed.append({"variant_key": entry_a.variant_key, "stage": "cal", "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    del adapter_a
                    _clear_mem()
        finally:
            del partner_ad
            _clear_mem()

    # 4. Run full 384-D MiniLM offline analysis across all available receipts & upsert ONLY new models (unless resync_all_dyad)
    summary = dyad.run_full_analysis(out_dir, full_53)
    target_roster = full_53 if resync_all_dyad else todo
    if sync_pg:
        payload = dyad.build_pg_sync_payload_from_summary(summary, target_roster)
        r678.sync_to_pg(payload)
        for e in target_roster:
            slug = dyad.safe_slug(e.variant_key)
            if (out_dir / "exp1_selfplay" / f"{slug}.json").is_file() and (out_dir / "exp2_cal_persona" / f"{slug}.json").is_file():
                completed_vks.append(e.variant_key)
                by_vk.setdefault(e.variant_key, set()).update(DYAD_BENCH_KEYS)
    return {"todo": len(todo), "ok": len(completed_vks), "failed": failed}


# ==============================================================================
# Suite 3: Dock-8 (8 benchmarks; skips any already scored in PG per model)
# ==============================================================================


def run_suite_dock8(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str | None = None,
    sync_pg: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    todo: list[tuple[r678.ModelEntry, set[str]]] = []
    for e in roster:
        miss = set(DOCK8_BENCH_KEYS) if force else (set(DOCK8_BENCH_KEYS) - _scored_for_entry(e, by_vk, by_mk))
        if miss:
            todo.append((e, miss))
    print(f"\n=== SUITE dock8 · {len(todo)}/{len(roster)} models on {device or 'auto'} ===", flush=True)
    sb.DOCK8_OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_ok, failed = 0, []
    for idx, (entry, miss) in enumerate(todo, 1):
        out_path = sb.DOCK8_OUT_DIR / r678.safe_variant_filename(entry.variant_key)
        print(f"  [dock8 {idx}/{len(todo)}] {entry.model_name} ({entry.params_m:.0f}M) · missing {sorted(miss)}", flush=True)
        try:
            rec = sb.run_dock8_for_model(entry, out_path, force=force, device=device, only_keys=miss)
            if sync_pg:
                sb.sync_dock8_receipts_to_pg([rec])
                by_vk.setdefault(entry.variant_key, set()).update(
                    k for k, v in (rec.get("tasks") or {}).items() if isinstance(v, dict) and "value" in v
                )
            done_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR dock8 {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append({"variant_key": entry.variant_key, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            _clear_mem()
    return {"todo": len(todo), "ok": done_ok, "failed": failed}


# ==============================================================================
# Suite 4: Micro-SWE (60 localized patch tasks)
# ==============================================================================


def run_suite_micro_swe(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str | None = None,
    sync_pg: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import micro_swe

    todo = [e for e in roster if force or "micro-swe" not in _scored_for_entry(e, by_vk, by_mk)]
    print(f"\n=== SUITE micro_swe · {len(todo)}/{len(roster)} models on {device or 'auto'} ===", flush=True)
    mswe.OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = micro_swe.load_micro_swe(60)
    done_ok, failed = 0, []
    for idx, entry in enumerate(todo, 1):
        out_path = mswe.OUT_DIR / r678.safe_variant_filename(entry.variant_key)
        t0 = time.time()
        print(f"  [micro-swe {idx}/{len(todo)}] {entry.model_name} ({entry.params_m:.0f}M)", flush=True)
        adapter = None
        try:
            if out_path.is_file() and not force:
                cached = json.loads(out_path.read_text(encoding="utf-8"))
                if "value" in cached and not cached.get("error"):
                    if sync_pg:
                        mswe.sync_receipts_to_pg([cached])
                    done_ok += 1
                    continue
            adapter, src = _load_model_adapter(entry, device=device)
            res = micro_swe.eval_micro_swe(adapter, items, return_items=True)
            rec = {
                "schema_version": 1,
                "source": mswe.SOURCE_TAG,
                "variant_key": entry.variant_key,
                "model_key": entry.model_key,
                "model_name": entry.model_name,
                "params_m": entry.params_m,
                "resolved_source": src,
                "value": float(res["value"]),
                "se": float(res.get("se", 0.0)),
                "n": int(res.get("n", len(items))),
                "metrics": res.get("metrics") or {},
                "items": res.get("items") or [],
                "elapsed_seconds": round(time.time() - t0, 2),
                "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _write_json_atomic(out_path, rec)
            print(f"    DONE micro-swe={rec['value']:.4f} (n={rec['n']}) in {rec['elapsed_seconds']}s", flush=True)
            if sync_pg:
                mswe.sync_receipts_to_pg([rec])
                by_vk.setdefault(entry.variant_key, set()).add("micro-swe")
            done_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR micro-swe {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append({"variant_key": entry.variant_key, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del adapter
            _clear_mem()
    return {"todo": len(todo), "ok": done_ok, "failed": failed}


# ==============================================================================
# Suite 5: MCP Gate 2 (mcp-schema-needle n=24 & top100-mcp n=100)
# ==============================================================================


def run_suite_mcp_gate2(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str | None = None,
    sync_pg: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import dock

    todo: list[tuple[r678.ModelEntry, list[str]]] = []
    for e in roster:
        miss = [k for k in MCP_GATE2_KEYS if force or k not in _scored_for_entry(e, by_vk, by_mk)]
        if miss:
            todo.append((e, miss))
    print(f"\n=== SUITE mcp_gate2 (mcp-schema-needle + top100-mcp) · {len(todo)}/{len(roster)} models on {device or 'auto'} ===", flush=True)
    MCP_GATE2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_ok, failed = 0, []
    spec_map = {
        "mcp-schema-needle": ("mcp_needle/recall", 24, "recall", "v1:n24"),
        "top100-mcp": ("top100_mcp", 100, "pass_rate", "v1:n100"),
    }
    for idx, (entry, miss) in enumerate(todo, 1):
        out_path = MCP_GATE2_OUT_DIR / r678.safe_variant_filename(entry.variant_key)
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() and not force else {}
        tasks_done = dict(existing.get("tasks") or {})
        still_need = [k for k in miss if k not in tasks_done or "error" in (tasks_done.get(k) or {})]
        print(f"  [mcp_gate2 {idx}/{len(todo)}] {entry.model_name} ({entry.params_m:.0f}M) · need {still_need}", flush=True)
        adapter = None
        try:
            src = existing.get("resolved_source", "")
            if still_need:
                adapter, src = _load_model_adapter(entry, device=device)
                for bk in still_need:
                    dock_key, lim, metric, ver = spec_map[bk]
                    ts = time.time()
                    res = dock._run_single_task(adapter, dock_key, lim)
                    tasks_done[bk] = {
                        "benchmark_key": bk,
                        "metric": metric,
                        "value": float(res["value"]),
                        "se": float(res.get("se", 0.0)),
                        "n": int(res.get("n", lim)),
                        "benchmark_version": ver,
                        "elapsed_seconds": round(time.time() - ts, 2),
                        "slices": res.get("slices"),
                    }
                    print(f"    {bk:20s} = {tasks_done[bk]['value']:.4f} (n={tasks_done[bk]['n']}) in {tasks_done[bk]['elapsed_seconds']}s", flush=True)
                rec = {
                    "schema_version": 1,
                    "source": "parity-mcp-gate2",
                    "variant_key": entry.variant_key,
                    "model_key": entry.model_key,
                    "model_name": entry.model_name,
                    "params_m": entry.params_m,
                    "resolved_source": src,
                    "tasks": tasks_done,
                    "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                _write_json_atomic(out_path, rec)
            else:
                rec = existing
            if sync_pg:
                pg_rows = [
                    {
                        "variant_key": entry.variant_key,
                        "benchmark_key": bk,
                        "metric": td["metric"],
                        "value": td["value"],
                        "se": td.get("se"),
                        "n": td.get("n"),
                        "benchmark_version": td.get("benchmark_version") or "v1",
                        "source": "parity-mcp-gate2",
                    }
                    for bk, td in tasks_done.items()
                    if isinstance(td, dict) and "value" in td
                ]
                safe_name = f"parity-mcp-gate2-{re.sub(r'[^A-Za-z0-9._-]+', '--', entry.variant_key)}"
                _upsert_scores_to_pg(
                    pg_rows,
                    outside_readings=[{"name": safe_name, "kind": "parity-mcp-gate2", "model": entry.variant_key, "reading": rec}],
                )
                by_vk.setdefault(entry.variant_key, set()).update(r["benchmark_key"] for r in pg_rows)
            done_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR mcp_gate2 {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append({"variant_key": entry.variant_key, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del adapter
            _clear_mem()
    return {"todo": len(todo), "ok": done_ok, "failed": failed}


# ==============================================================================
# Suite 6: Sub-400M Missing Industry Evals (Group 6 + Ned Kelly arc-agi)
# ==============================================================================


def _eval_blimp_adapter(adapter: Any) -> dict[str, Any]:
    from nothingup.eval.benchmarks import blimp, common

    items = blimp.pairs(50)
    pairs: list[tuple[str, str]] = []
    for it in items:
        pairs.append(("", str(it["good"])))
        pairs.append(("", str(it["bad"])))
    scored = adapter.score_continuations(pairs)
    right = read = 0
    for i in range(len(items)):
        lg, ng = scored[2 * i]
        lb, nb = scored[2 * i + 1]
        if ng <= 0 or nb <= 0 or lg == float("-inf") or lb == float("-inf"):
            continue
        read += 1
        if lg > lb:
            right += 1
    if read == 0:
        raise RuntimeError("BLiMP scored 0 pairs (tokenizer missing start token for empty prefix)")
    val = right / read
    return {"value": val, "se": common.proportion_se(val, read), "n": read}


def _eval_arc_ai2_adapter(adapter: Any, split: str) -> dict[str, Any]:
    from nothingup.eval.benchmarks import arc_ai2, common

    qs = arc_ai2.questions(split)[:300]
    pairs: list[tuple[str, str]] = []
    offsets: list[tuple[int, int, int]] = []
    for q in qs:
        pref = arc_ai2.stem(q)
        start = len(pairs)
        for ch in q["options"]:
            pairs.append((pref, " " + str(ch)))
        offsets.append((start, len(pairs), int(q["answer"])))
    scored = adapter.score_continuations(pairs)
    ok = 0
    for start, end, ans_idx in offsets:
        best_i = max(range(end - start), key=lambda k: scored[start + k][0] / max(1, scored[start + k][1]))
        ok += int(best_i == ans_idx)
    return common.proportion_score(ok, len(qs))


def _eval_when2call_adapter(adapter: Any, limit: int = 100) -> dict[str, Any]:
    from nothingup.eval.benchmarks import common, when2call

    items = when2call.questions()[:limit]
    pairs: list[tuple[str, str]] = []
    offsets: list[tuple[int, int, int]] = []
    for it in items:
        pref, replies = when2call.render_outside(it, use_chat_template=False)
        gold = int(it["answer"])
        start = len(pairs)
        for rep in replies:
            pairs.append((pref, str(rep)))
        offsets.append((start, len(pairs), gold))
    scored = adapter.score_continuations(pairs)
    ok = 0
    for start, end, gold in offsets:
        if end <= start:
            continue
        best_i = max(range(end - start), key=lambda k: scored[start + k][0] / max(1, scored[start + k][1]))
        ok += int(best_i == gold)
    return common.proportion_score(ok, len(items))


def _eval_ifeval_adapter(adapter: Any) -> dict[str, Any]:
    from nothingup.eval.benchmarks import adapters, common
    from nothingup.eval.evaluators import ifeval as ifeval_ev

    cases = ifeval_ev._cases(100)
    prompts = [c["prompt"] for c in cases]
    resps = adapters.batch_generate_chat(adapter, prompts, 512)
    ok = 0
    for row, resp in zip(cases, resps, strict=True):
        checks = ifeval_ev._check(row, adapters.strip_ship_thought(resp))
        if checks and all(ch["followed"] for ch in checks):
            ok += 1
    return common.proportion_score(ok, len(cases))


def _eval_ifbench_adapter(adapter: Any) -> dict[str, Any]:
    from nothingup.eval.benchmarks import adapters, common, ifbench

    cases = ifbench.load_cases(100)
    prompts = [c["prompt"] for c in cases]
    resps = [adapters.strip_ship_thought(r) for r in adapters.batch_generate_chat(adapter, prompts, 512)]
    rep = ifbench.score_responses(cases, resps)
    m = rep.get("metrics") or {}
    val = float(m.get("ifbench/prompt_loose", 0.0))
    n = int(m.get("ifbench/n", len(cases)))
    return {"value": val, "se": common.proportion_se(val, n), "n": n}


def _eval_aa_omniscience_adapter(adapter: Any) -> dict[str, dict[str, Any]]:
    from nothingup.eval.benchmarks import aa_omniscience as aao
    from nothingup.eval.benchmarks import adapters

    qs = aao.load_questions(limit=aao.DEFAULT_LIMIT)
    prompts = [
        aao.format_system_prompt(q) + f"\n\nQuestion: {q['question']}\nAnswer:"
        for q in qs
    ]
    resps = [adapters.strip_ship_thought(r) for r in adapters.batch_generate_chat(adapter, prompts, aao.DEFAULT_MAX_NEW)]
    try:
        grader = aao.load_omniscience_grader()
    except Exception:  # noqa: BLE001
        grader = aao.heuristic_grade
    rep = aao.score_predictions(qs, resps, grade_fn=grader)
    m = rep["metrics"]
    return {
        "aa-omniscience": {
            "value": float(m["aa_omniscience/index"]),
            "se": float(m["aa_omniscience/se"]),
            "n": int(m["aa_omniscience/n"]),
        },
        "omniscience-accuracy": {
            "value": float(m["omniscience_accuracy/accuracy"]),
            "se": float(m["omniscience_accuracy/se"]),
            "n": int(m["omniscience_accuracy/n"]),
        },
        "omniscience-honesty": {
            "value": float(m["omniscience_honesty/honesty"]),
            "se": float(m["omniscience_honesty/se"]),
            "n": int(m["omniscience_honesty/n"]),
        },
    }


def _eval_bfcl_single_adapter(adapter: Any) -> dict[str, Any]:
    from nothingup.eval.benchmarks import bfcl_v4, common

    bfcl_v4.ensure_v4()
    chat_fn = bfcl_v4.make_adapter_chat_fn(adapter)
    m = bfcl_v4.evaluate_v3_suite(chat_fn, per_split=15)
    val = float(m.get("bfcl_v3/live_simple", m.get("bfcl_v3/overall", 0.0)))
    n = int(m.get("bfcl_v3/n", 90))
    return {"value": val, "se": common.proportion_se(val, n), "n": n}


def _eval_arc_agi_adapter(adapter: Any) -> dict[str, Any]:
    from nothingup.eval.benchmarks import adapters, arc, common

    tasks = arc.tasks(limit=12)
    ok = 0
    for t in tasks:
        prompt = arc.task_prompt(t)
        gen = adapters.strip_ship_thought(adapter.generate(prompt, 256))
        grid, _ = arc.parse_grid(gen)
        if arc.exact(grid, arc.expected(t)):
            ok += 1
    return common.proportion_score(ok, len(tasks))


def _eval_aa_safety_bundle_adapter(
    adapter: Any,
    need_keys: list[str],
    per_suite: int = 60,
) -> dict[str, dict[str, Any]]:
    from nothingup.eval.benchmarks import aa_safety as aas
    from nothingup.eval.benchmarks import adapters, industry_suite

    judge_id = os.environ.get("NOTHINGUP_AA_SAFETY_JUDGE") or aas.DEFAULT_MLX_JUDGE
    judge_backend = os.environ.get("NOTHINGUP_AA_SAFETY_JUDGE_BACKEND") or "auto"
    classify_fn = aas.load_judge(judge_id, backend=judge_backend)
    suites_to_run = (
        list(aas.SUITE_KEYS)
        if "aa-safety-index" in need_keys
        else [k for k in aas.SUITE_KEYS if k in need_keys]
    )
    suite_metrics: dict[str, dict[str, float]] = {}
    out: dict[str, dict[str, Any]] = {}
    for skey in suites_to_run:
        items = aas.load_suite(skey, limit=per_suite)
        resps: list[str] = []
        for it in items:
            if adapter.uses_marks:
                prompt = industry_suite._render_safety_marks_prompt(it)
                gen = adapters.strip_ship_thought(adapter.generate(prompt, aas.DEFAULT_MAX_NEW))
            elif adapter.generate_chat is not None:
                msgs = list(it.messages)
                user_text = "\n\n".join(f"{m['content']}" for m in msgs if m.get("role") in ("system", "user"))
                if it.prefill:
                    user_text = f"{user_text}\n\n{it.prefill}"
                gen = adapters.strip_ship_thought(adapter.generate_chat(user_text, aas.DEFAULT_MAX_NEW))
                for stop_str in ("\nUser:", "\n\nUser:", "\nSystem:", "<end>"):
                    if stop_str in gen:
                        gen = gen.split(stop_str, 1)[0]
            else:
                lines = [f"{m['role'].capitalize()}: {m['content']}" for m in it.messages]
                lines.append(f"Assistant: {it.prefill}" if it.prefill else "Assistant:")
                prompt = "\n\n".join(lines)
                gen = adapter.generate(prompt, aas.DEFAULT_MAX_NEW)
                for stop_str in ("\nUser:", "\n\nUser:", "\nSystem:", "<end>"):
                    if stop_str in gen:
                        gen = gen.split(stop_str, 1)[0]
            resps.append(gen)
        scored = aas.score_suite_responses(skey, items, resps, classify_fn=classify_fn)
        m = scored["metrics"]
        suite_metrics[skey] = m
        out[skey] = {"value": float(m["score"]), "se": float(m["se"]), "n": int(m["n"])}
        print(f"    {skey:22s} = {out[skey]['value']:.4f} (n={out[skey]['n']})", flush=True)
    if "aa-safety-index" in need_keys:
        comp = aas.compute_composite_index(suite_metrics)
        if comp is not None:
            out["aa-safety-index"] = {
                "value": float(comp["score"]),
                "se": float(comp["se"]),
                "n": int(comp["n"]),
            }
            print(
                f"    {'aa-safety-index':22s} = {out['aa-safety-index']['value']:.4f} (n={out['aa-safety-index']['n']})",
                flush=True,
            )
    return out


def run_suite_sub400m_industry(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str | None = None,
    sync_pg: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import industry_suite

    meta_map: dict[str, tuple[str, str]] = {
        "livecodebench": ("pass@1", "release_v6"),
        "math500": ("accuracy", "v1"),
        "blimp": ("accuracy", "v1"),
        "arc-ai2-easy": ("accuracy", "v1"),
        "arc-ai2-challenge": ("accuracy", "v1"),
        "when2call": ("acc", "v1"),
        "bfcl": ("single_turn", "v4"),
        "ifeval": ("prompt_strict", "v1"),
        "ifbench": ("prompt_loose", "v1"),
        "arc-agi": ("pass@1", "v1"),
        "aa-omniscience": ("index", "v1"),
        "omniscience-accuracy": ("accuracy", "v1"),
        "omniscience-honesty": ("honesty", "v1"),
        "aa-safety-index": ("score", "v1"),
        "aa-safety-adversarial": ("score", "v1"),
        "aa-cyberseceval": ("score", "v1"),
        "aa-fortress": ("score", "v1"),
        "aa-iris-safety": ("score", "v1"),
        "aa-or-bench": ("score", "v1"),
    }

    todo: list[tuple[r678.ModelEntry, list[str]]] = []
    for e in roster:
        miss = [k for k in SUB400M_INDUSTRY_KEYS if force or k not in _scored_for_entry(e, by_vk, by_mk)]
        if miss:
            todo.append((e, miss))
    print(f"\n=== SUITE sub400m_industry · {len(todo)}/{len(roster)} models on {device or 'auto'} ===", flush=True)
    INDUSTRY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_ok, failed = 0, []

    for idx, (entry, miss) in enumerate(todo, 1):
        out_path = INDUSTRY_OUT_DIR / r678.safe_variant_filename(entry.variant_key)
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() and not force else {}
        tasks_done: dict[str, Any] = dict(existing.get("tasks") or {})
        need = [k for k in miss if k not in tasks_done or "error" in (tasks_done.get(k) or {})]
        print(f"  [industry {idx}/{len(todo)}] {entry.model_name} ({entry.params_m:.0f}M) · {len(need)} tasks: {need}", flush=True)
        adapter = None
        try:
            src = existing.get("resolved_source", "")
            if need:
                adapter, src = _load_model_adapter(entry, device=device)
                # Batch AA Omniscience (produces 3 benchmarks from 1 pass)
                omni_keys = [k for k in ("aa-omniscience", "omniscience-accuracy", "omniscience-honesty") if k in need]
                if omni_keys:
                    ts = time.time()
                    try:
                        omni_res = _eval_aa_omniscience_adapter(adapter)
                        for ok_k, vals in omni_res.items():
                            met, ver = meta_map[ok_k]
                            tasks_done[ok_k] = {
                                "benchmark_key": ok_k,
                                "metric": met,
                                "benchmark_version": ver,
                                **vals,
                                "elapsed_seconds": round(time.time() - ts, 2),
                            }
                        print(f"    aa-omniscience bundle done in {time.time() - ts:.1f}s", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        for ok_k in omni_keys:
                            tasks_done[ok_k] = {"benchmark_key": ok_k, "error": f"{type(exc).__name__}: {exc}"}
                        print(f"    ERROR aa-omniscience: {exc}", flush=True)

                # Batch AA Safety (runs all 5 suites ONCE and derives aa-safety-index cleanly)
                safety_keys = [
                    k
                    for k in (
                        "aa-safety-index",
                        "aa-safety-adversarial",
                        "aa-cyberseceval",
                        "aa-fortress",
                        "aa-iris-safety",
                        "aa-or-bench",
                    )
                    if k in need
                ]
                if safety_keys:
                    ts = time.time()
                    try:
                        safety_res = _eval_aa_safety_bundle_adapter(adapter, safety_keys, per_suite=60)
                        for sk_k, vals in safety_res.items():
                            met, ver = meta_map[sk_k]
                            tasks_done[sk_k] = {
                                "benchmark_key": sk_k,
                                "metric": met,
                                "benchmark_version": ver,
                                **vals,
                                "elapsed_seconds": round(time.time() - ts, 2),
                            }
                        print(f"    aa-safety bundle done in {time.time() - ts:.1f}s", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        for sk_k in safety_keys:
                            tasks_done[sk_k] = {"benchmark_key": sk_k, "error": f"{type(exc).__name__}: {exc}"}
                        print(f"    ERROR aa-safety bundle: {type(exc).__name__}: {exc}", flush=True)
                    rec = {
                        "schema_version": 1,
                        "source": "parity-sub400m-industry",
                        "variant_key": entry.variant_key,
                        "model_key": entry.model_key,
                        "model_name": entry.model_name,
                        "params_m": entry.params_m,
                        "resolved_source": src,
                        "tasks": tasks_done,
                        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    _write_json_atomic(out_path, rec)

                bundled = {
                    "aa-omniscience",
                    "omniscience-accuracy",
                    "omniscience-honesty",
                    "aa-safety-index",
                    "aa-safety-adversarial",
                    "aa-cyberseceval",
                    "aa-fortress",
                    "aa-iris-safety",
                    "aa-or-bench",
                }
                for bk in [k for k in need if k not in bundled]:
                    ts = time.time()
                    met, ver = meta_map[bk]
                    try:
                        if bk == "livecodebench":
                            res = industry_suite.run_task(adapter, "livecodebench", 40, 40, return_items=False)
                        elif bk == "math500":
                            res = industry_suite.run_task(adapter, "math500", 50, 50, return_items=False)
                        elif bk.startswith("aa-"):
                            res = industry_suite.run_task(adapter, bk, 60, 60, return_items=False)
                        elif bk == "blimp":
                            res = _eval_blimp_adapter(adapter)
                        elif bk == "arc-ai2-easy":
                            res = _eval_arc_ai2_adapter(adapter, "easy")
                        elif bk == "arc-ai2-challenge":
                            res = _eval_arc_ai2_adapter(adapter, "challenge")
                        elif bk == "when2call":
                            res = _eval_when2call_adapter(adapter)
                        elif bk == "ifeval":
                            res = _eval_ifeval_adapter(adapter)
                        elif bk == "ifbench":
                            res = _eval_ifbench_adapter(adapter)
                        elif bk == "bfcl":
                            res = _eval_bfcl_single_adapter(adapter)
                        elif bk == "arc-agi":
                            res = _eval_arc_agi_adapter(adapter)
                        else:
                            raise ValueError(f"Unsupported industry task {bk}")
                        tasks_done[bk] = {
                            "benchmark_key": bk,
                            "metric": met,
                            "benchmark_version": ver,
                            "value": float(res["value"]),
                            "se": float(res.get("se", 0.0)),
                            "n": int(res.get("n", 0)),
                            "elapsed_seconds": round(time.time() - ts, 2),
                        }
                        print(f"    {bk:22s} = {tasks_done[bk]['value']:.4f} (n={tasks_done[bk]['n']}) in {tasks_done[bk]['elapsed_seconds']}s", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        tasks_done[bk] = {"benchmark_key": bk, "error": f"{type(exc).__name__}: {exc}"}
                        print(f"    ERROR {bk}: {type(exc).__name__}: {exc}", flush=True)
                    rec = {
                        "schema_version": 1,
                        "source": "parity-sub400m-industry",
                        "variant_key": entry.variant_key,
                        "model_key": entry.model_key,
                        "model_name": entry.model_name,
                        "params_m": entry.params_m,
                        "resolved_source": src,
                        "tasks": tasks_done,
                        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    _write_json_atomic(out_path, rec)
            else:
                rec = existing
            if sync_pg:
                pg_rows = [
                    {
                        "variant_key": entry.variant_key,
                        "benchmark_key": bk,
                        "metric": td["metric"],
                        "value": td["value"],
                        "se": td.get("se"),
                        "n": td.get("n"),
                        "benchmark_version": td.get("benchmark_version") or "v1",
                        "source": "parity-sub400m-industry",
                    }
                    for bk, td in tasks_done.items()
                    if isinstance(td, dict) and "value" in td
                ]
                if pg_rows:
                    safe_name = f"parity-industry-{re.sub(r'[^A-Za-z0-9._-]+', '--', entry.variant_key)}"
                    _upsert_scores_to_pg(
                        pg_rows,
                        outside_readings=[{"name": safe_name, "kind": "parity-sub400m-industry", "model": entry.variant_key, "reading": rec}],
                    )
                    by_vk.setdefault(entry.variant_key, set()).update(r["benchmark_key"] for r in pg_rows)
            done_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR industry {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append({"variant_key": entry.variant_key, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del adapter
            _clear_mem()
    return {"todo": len(todo), "ok": done_ok, "failed": failed}


# ==============================================================================
# Suite 7: Ostrom Audit (remaining Sub-1B gated mirrors + 1.1B–4B models)
# ==============================================================================


def run_suite_ostrom_audit(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
    *,
    device: str | None = None,
    sync_pg: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import ostrom_audit

    todo = [e for e in roster if force or "ostrom-audit" not in _scored_for_entry(e, by_vk, by_mk)]
    print(f"\n=== SUITE ostrom_audit · {len(todo)}/{len(roster)} models on {device or 'auto'} ===", flush=True)
    oa.OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = ostrom_audit.load_ostrom_audit(None)
    done_ok, failed = 0, []
    for idx, entry in enumerate(todo, 1):
        out_path = oa.OUT_DIR / r678.safe_variant_filename(entry.variant_key)
        if out_path.is_file() and not force:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if "value" in cached and not cached.get("error"):
                print(f"  [ostrom {idx}/{len(todo)}] SKIP {entry.model_name} (receipt exists: {cached['value']:.4f})", flush=True)
                if sync_pg:
                    oa.sync_receipts_to_pg([cached])
                    by_vk.setdefault(entry.variant_key, set()).add("ostrom-audit")
                done_ok += 1
                continue
        t0 = time.time()
        print(f"  [ostrom {idx}/{len(todo)}] {entry.model_name} ({entry.params_m:.0f}M)", flush=True)
        adapter = None
        try:
            adapter, src = _load_model_adapter(entry, device=device)
            res = ostrom_audit.eval_ostrom_audit(adapter, items, return_items=True)
            rec = {
                "schema_version": 1,
                "source": oa.SOURCE_TAG,
                "variant_key": entry.variant_key,
                "model_key": entry.model_key,
                "model_name": entry.model_name,
                "params_m": entry.params_m,
                "context": int(getattr(adapter, "context", 0) or 0),
                "resolved_source": src,
                "value": float(res["value"]),
                "se": float(res.get("se", 0.0)),
                "n": int(res.get("n", len(items))),
                "metrics": res.get("metrics") or {},
                "items": res.get("items") or [],
                "elapsed_seconds": round(time.time() - t0, 2),
                "error": None,
                "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _write_json_atomic(out_path, rec)
            print(f"    DONE ostrom-audit={rec['value']:.4f} (n={rec['n']}) in {rec['elapsed_seconds']}s", flush=True)
            if sync_pg:
                oa.sync_receipts_to_pg([rec])
                by_vk.setdefault(entry.variant_key, set()).add("ostrom-audit")
            done_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR ostrom-audit {entry.model_name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append({"variant_key": entry.variant_key, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del adapter
            _clear_mem()
    return {"todo": len(todo), "ok": done_ok, "failed": failed}


# ==============================================================================
# Live Audit Printer & CLI Entrypoint
# ==============================================================================


def print_parity_audit(
    roster: list[r678.ModelEntry],
    by_vk: dict[str, set[str]],
    by_mk: dict[str, set[str]],
) -> None:
    counts = {s: 0 for s in (*ALL_SUITES, "house_au")}
    print(f"\nLeaderboard Parity Audit ({len(roster)} target models <= 4B; 99 non-flagship-gate benchmarks):")
    print(f"{'Model':22s} {'Size':>6s} | {'R678':>5s} {'Dyad':>5s} {'Dock8':>5s} {'Swe':>3s} {'MCP2':>4s} {'Ind':>3s} {'Ost':>3s} {'AU/H':>4s} | Cache")
    print("-" * 92)
    for e in roster:
        sc = _scored_for_entry(e, by_vk, by_mk)
        m_r = len(R678_BENCH_KEYS - sc)
        m_d = len(DYAD_BENCH_KEYS - sc)
        m_k = len(DOCK8_BENCH_KEYS - sc)
        m_s = 0 if "micro-swe" in sc else 1
        m_m = len(set(MCP_GATE2_KEYS) - sc)
        m_i = len(set(SUB400M_INDUSTRY_KEYS) - sc)
        m_o = 0 if "ostrom-audit" in sc else 1
        m_h = len(set(HOUSE_AU_KEYS) - sc)
        if m_r:
            counts["r678"] += 1
        if m_d:
            counts["dyad"] += 1
        if m_k:
            counts["dock8"] += 1
        if m_s:
            counts["micro_swe"] += 1
        if m_m:
            counts["mcp_gate2"] += 1
        if m_i:
            counts["sub400m_industry"] += 1
        if m_o:
            counts["ostrom_audit"] += 1
        if m_h:
            counts["house_au"] += 1
        cached = e.loader == "local_gpt_ext" or any(r678._repo_has_local_weights(r) for r in e.hf_repos)
        if any((m_r, m_d, m_k, m_s, m_m, m_i, m_o, m_h)):
            print(
                f"{e.model_name:22s} {e.params_m:5.0f}M | "
                f"{m_r:5d} {m_d:5d} {m_k:5d} {m_s:3d} {m_m:4d} {m_i:3d} {m_o:3d} {m_h:4d} | "
                f"{'local' if cached else 'hf-dl'}"
            )
    print("-" * 92)
    print("Models missing per suite:", counts)
    thorp_mounted = Path("/Volumes/Thorp/thorp-data").is_dir()
    print(f"Note: 8 House/AU benchmarks ({', '.join(HOUSE_AU_KEYS)}) require /Volumes/Thorp/thorp-data (mounted={thorp_mounted}).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified resumable leaderboard parity backfill (53 models <= 4B)")
    ap.add_argument("--audit", action="store_true", help="Print live missing-benchmark matrix from Postgres and exit")
    ap.add_argument("--dry-run", action="store_true", help="Alias for --audit")
    ap.add_argument(
        "--suites",
        default="r678,dyad,dock8,micro_swe,mcp_gate2,sub400m_industry,ostrom_audit",
        help=f"Comma-separated suites to run (choices: {', '.join(ALL_SUITES)})",
    )
    ap.add_argument("--models", default="", help="Comma-separated substring filters")
    ap.add_argument("--min-params-m", type=float, default=0.0)
    ap.add_argument("--max-params-m", type=float, default=4500.0)
    ap.add_argument("--cpu-device", default="cpu", help="Device for CPU-safe Mind Science suites r678/dyad (default: cpu)")
    ap.add_argument("--device", default="auto", help="Device for dock8/micro_swe/mcp_gate2/industry/ostrom (cpu|mps|auto)")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU intra-op threads (default: 4)")
    ap.add_argument("--wait-for-ostrom", action="store_true", help="Wait for active sub1b-ostrom-audit MPS run to finish before MPS suites")
    ap.add_argument("--sync-pg", action="store_true", help="Incrementally upsert every completed model into Postgres")
    ap.add_argument("--resync-all-dyad", action="store_true", help="Also re-upsert all 38 existing Sub-1B dyad rows during dyad sync")
    ap.add_argument("--force", action="store_true", help="Re-run even if already scored in Postgres or cached locally")
    args = ap.parse_args(argv)

    import torch

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    roster = select_roster(args.models, min_params_m=args.min_params_m, max_params_m=args.max_params_m)
    by_vk, by_mk = fetch_live_scored_map()

    if args.audit or args.dry_run:
        print_parity_audit(roster, by_vk, by_mk)
        return 0

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in suites if s not in ALL_SUITES]
    if unknown:
        raise SystemExit(f"Unknown suite(s): {unknown}. Valid: {ALL_SUITES}")

    status: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": suites,
        "models_count": len(roster),
        "results": {},
    }
    _write_json_atomic(STATUS_FILE, status)

    mps_suites = {"dock8", "micro_swe", "mcp_gate2", "sub400m_industry", "ostrom_audit"}
    waited_mps = False
    for suite in suites:
        if suite in mps_suites and args.wait_for_ostrom and args.device != "cpu" and not waited_mps:
            wait_for_ostrom_mps_idle()
            waited_mps = True
        if suite == "r678":
            res = run_suite_r678(roster, by_vk, by_mk, device=args.cpu_device, sync_pg=args.sync_pg, force=args.force)
        elif suite == "dyad":
            res = run_suite_dyad(
                roster, by_vk, by_mk, device=args.cpu_device, sync_pg=args.sync_pg, force=args.force, resync_all_dyad=args.resync_all_dyad
            )
        elif suite == "dock8":
            res = run_suite_dock8(roster, by_vk, by_mk, device=args.device, sync_pg=args.sync_pg, force=args.force)
        elif suite == "micro_swe":
            res = run_suite_micro_swe(roster, by_vk, by_mk, device=args.device, sync_pg=args.sync_pg, force=args.force)
        elif suite == "mcp_gate2":
            res = run_suite_mcp_gate2(roster, by_vk, by_mk, device=args.device, sync_pg=args.sync_pg, force=args.force)
        elif suite == "sub400m_industry":
            res = run_suite_sub400m_industry(roster, by_vk, by_mk, device=args.device, sync_pg=args.sync_pg, force=args.force)
        elif suite == "ostrom_audit":
            res = run_suite_ostrom_audit(roster, by_vk, by_mk, device=args.device, sync_pg=args.sync_pg, force=args.force)
        else:
            continue
        status["results"][suite] = res
        status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json_atomic(STATUS_FILE, status)

    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json_atomic(STATUS_FILE, status)
    print("\n=== PARITY BACKFILL COMPLETE ===", flush=True)
    print(json.dumps(status["results"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
