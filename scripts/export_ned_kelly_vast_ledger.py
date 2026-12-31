#!/usr/bin/env python3
"""Export a SHA-256-hashed, secret-free Vast.ai cost ledger for Ned Kelly 100M.

Modes:
  1. Live Postgres reconciliation (default when `NOTHINGUP_PG` or `THORP_PG` is set):
     Queries `metasystem.s3_spend_events` joined with `fleet.runs` (`charter_key = '100m'`),
     cross-checks every instance ID against `data/charter/billed.json`, and emits an
     instance-level `ned-kelly-vast-ledger.json`.
  2. Offline billed summary (`--from-billed-summary`):
     Summarizes `data/charter/billed.json` without connecting to Postgres, explicitly
     marking provenance as unsegmented across all December 2026 projects (Ned Kelly + Ostrom).

Safety guarantees:
  - Never prints, logs, or writes Postgres DSNs, API keys, or storage credentials.
  - Writes atomically via `.tmp` + `os.replace`.
  - Deterministic sorted JSON with canonical `ledger_sha256` digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_BILLED_PATH = Path(__file__).resolve().parents[1] / "data" / "charter" / "billed.json"
DEFAULT_OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "charter" / "ned-kelly-vast-ledger.json"

CANONICAL_DIRECT_GPU_USD = 131.68
CANONICAL_ALL_IN_USD = 229.84
CANONICAL_TOKENS_B = 65.1

_RECONCILE_SQL = """
select
    e.instance,
    e.run_id,
    e.event,
    e.at,
    e.detail,
    r.charter_key,
    r.charter_version,
    r.charter_stage,
    coalesce(r.tokens_seen, 0) as tokens_seen
from metasystem.s3_spend_events e
left join fleet.runs r on r.run_id = e.run_id
where r.charter_key = :charter_key
  and e.event in ('hired', 'released')
order by e.instance asc, e.at asc
"""


def _canonical_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "ledger_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_billed_json(billed_path: Path) -> tuple[dict[str, Any], str]:
    raw = json.loads(billed_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("rows"), list):
        raise ValueError(f"Invalid billed.json format at {billed_path}")
    return raw, _file_sha256(billed_path)


def _aggregate_billed_by_instance(rows: list[dict[str, Any]]) -> tuple[dict[int, dict[str, float]], dict[str, float], float, float]:
    by_instance: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_kind: dict[str, float] = defaultdict(float)
    min_ts: float | None = None
    max_ts: float | None = None
    for row in rows:
        inst = row.get("instance")
        if inst is None:
            continue
        inst_id = int(inst)
        kind = str(row.get("kind") or "other")
        amount = float(row.get("amount") or 0.0)
        ts = row.get("at")
        if ts is not None:
            ts_f = float(ts)
            min_ts = ts_f if min_ts is None else min(min_ts, ts_f)
            max_ts = ts_f if max_ts is None else max(max_ts, ts_f)
        by_instance[inst_id][kind] += amount
        by_kind[kind] += amount
    return (
        {k: dict(v) for k, v in by_instance.items()},
        {k: round(v, 4) for k, v in sorted(by_kind.items())},
        min_ts or 0.0,
        max_ts or 0.0,
    )


def _iso_date(ts: float) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).date().isoformat()


def build_offline_billed_summary(billed_path: Path, *, generated_at: str | None = None) -> dict[str, Any]:
    raw, billed_sha = load_billed_json(billed_path)
    rows = raw["rows"]
    by_instance, by_kind, min_ts, max_ts = _aggregate_billed_by_instance(rows)
    total_billed = round(sum(by_kind.values()), 4)
    daily_totals: dict[str, float] = defaultdict(float)
    for row in rows:
        ts = row.get("at")
        day = _iso_date(float(ts)) if ts is not None else None
        if day:
            daily_totals[day] += float(row.get("amount") or 0.0)

    payload: dict[str, Any] = {
        "schema": "nothingup-ned-kelly-vast-ledger-v1",
        "mode": "billed_summary_offline",
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": {
            "source_file": billed_path.name,
            "source_sha256": billed_sha,
            "source_snapshot_at": raw.get("at"),
            "segmented_by_charter": False,
            "note": (
                "Unsegmented Vast.ai billed.json dump covering all December 2026 projects "
                "(Ned Kelly 100M + Ostrom bake-offs/runs). Run without --from-billed-summary "
                "against Postgres NOTHINGUP_PG to segment exact charter_key='100m' instances."
            ),
        },
        "canonical_reference": {
            "charter_key": "100m",
            "direct_gpu_usd": CANONICAL_DIRECT_GPU_USD,
            "all_in_program_usd": CANONICAL_ALL_IN_USD,
            "tokens_b": CANONICAL_TOKENS_B,
        },
        "billed_summary": {
            "row_count": len(rows),
            "unique_instances": len(by_instance),
            "date_start_utc": _iso_date(min_ts),
            "date_end_utc": _iso_date(max_ts),
            "totals_by_kind_usd": by_kind,
            "total_usd": total_billed,
            "non_ned_residual_vs_all_in_usd": round(total_billed - CANONICAL_ALL_IN_USD, 4),
            "daily_totals_usd": {d: round(v, 4) for d, v in sorted(daily_totals.items())},
        },
        "instances": [],
    }
    payload["ledger_sha256"] = _canonical_sha256(payload)
    return payload


def _extract_detail(raw_detail: Any) -> dict[str, Any]:
    if isinstance(raw_detail, dict):
        return raw_detail
    if isinstance(raw_detail, str) and raw_detail.strip():
        try:
            parsed = json.loads(raw_detail)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def reconcile_pg_with_billed(
    pg_rows: list[dict[str, Any]],
    billed_path: Path,
    *,
    charter_key: str = "100m",
    generated_at: str | None = None,
) -> dict[str, Any]:
    raw_billed, billed_sha = load_billed_json(billed_path)
    billed_by_inst, billed_by_kind, min_ts, max_ts = _aggregate_billed_by_instance(raw_billed["rows"])
    billed_total = round(sum(billed_by_kind.values()), 4)

    grouped: dict[int, dict[str, Any]] = {}
    for row in pg_rows:
        inst_raw = row.get("instance")
        if inst_raw is None:
            continue
        inst_id = int(inst_raw)
        detail = _extract_detail(row.get("detail"))
        rec = grouped.setdefault(
            inst_id,
            {
                "instance": inst_id,
                "run_id": row.get("run_id"),
                "charter_key": row.get("charter_key") or charter_key,
                "charter_version": row.get("charter_version"),
                "charter_stage": row.get("charter_stage"),
                "tokens_seen": int(row.get("tokens_seen") or 0),
                "gpu": None,
                "dph_usd": None,
                "started_at": None,
                "ended_at": None,
                "pg_cost_usd": 0.0,
            },
        )
        if not rec["run_id"] and row.get("run_id"):
            rec["run_id"] = row.get("run_id")
        if rec["charter_version"] is None and row.get("charter_version") is not None:
            rec["charter_version"] = int(row["charter_version"])
        if rec["charter_stage"] is None and row.get("charter_stage") is not None:
            rec["charter_stage"] = int(row["charter_stage"])
        rec["tokens_seen"] = max(rec["tokens_seen"], int(row.get("tokens_seen") or 0))
        if detail.get("gpu") and not rec["gpu"]:
            rec["gpu"] = str(detail["gpu"])
        if detail.get("dph") is not None and rec["dph_usd"] is None:
            rec["dph_usd"] = round(float(detail["dph"]), 4)
        ev = str(row.get("event") or "")
        at_str = str(row.get("at")) if row.get("at") is not None else None
        if ev == "hired" and at_str and rec["started_at"] is None:
            rec["started_at"] = at_str
        elif ev == "released":
            if at_str:
                rec["ended_at"] = at_str
            if detail.get("cost") is not None:
                rec["pg_cost_usd"] += float(detail["cost"])

    instances_out: list[dict[str, Any]] = []
    by_stage: dict[str, dict[str, Any]] = defaultdict(lambda: {"instances": 0, "pg_cost_usd": 0.0, "billed_usd": 0.0})
    matched_billed_sum = 0.0
    pg_cost_sum = 0.0
    matched_count = 0

    for inst_id in sorted(grouped):
        rec = grouped[inst_id]
        b_kinds = billed_by_inst.get(inst_id, {})
        b_total = round(sum(b_kinds.values()), 4)
        matched = bool(b_kinds)
        if matched:
            matched_count += 1
            matched_billed_sum += b_total
        pg_cost = round(float(rec["pg_cost_usd"]), 4)
        pg_cost_sum += pg_cost
        delta = round(b_total - pg_cost, 4) if matched else None
        stage_key = str(rec["charter_stage"]) if rec["charter_stage"] is not None else "unassigned"
        by_stage[stage_key]["instances"] += 1
        by_stage[stage_key]["pg_cost_usd"] += pg_cost
        by_stage[stage_key]["billed_usd"] += b_total

        instances_out.append(
            {
                "instance": inst_id,
                "run_id": rec["run_id"],
                "charter_version": rec["charter_version"],
                "charter_stage": rec["charter_stage"],
                "tokens_seen": rec["tokens_seen"],
                "gpu": rec["gpu"],
                "dph_usd": rec["dph_usd"],
                "started_at": rec["started_at"],
                "ended_at": rec["ended_at"],
                "pg_cost_usd": pg_cost,
                "billed_matched": matched,
                "billed_by_kind_usd": {k: round(v, 4) for k, v in sorted(b_kinds.items())},
                "billed_total_usd": b_total,
                "delta_billed_minus_pg_usd": delta,
            }
        )

    stage_summary = {
        k: {
            "instances": v["instances"],
            "pg_cost_usd": round(v["pg_cost_usd"], 4),
            "billed_usd": round(v["billed_usd"], 4),
        }
        for k, v in sorted(by_stage.items(), key=lambda item: (item[0] == "unassigned", item[0]))
    }

    payload: dict[str, Any] = {
        "schema": "nothingup-ned-kelly-vast-ledger-v1",
        "mode": "pg_reconciled",
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": {
            "charter_key": charter_key,
            "pg_tables": ["metasystem.s3_spend_events", "fleet.runs"],
            "billed_source_file": billed_path.name,
            "billed_source_sha256": billed_sha,
            "billed_date_start_utc": _iso_date(min_ts),
            "billed_date_end_utc": _iso_date(max_ts),
            "billed_all_projects_total_usd": billed_total,
            "segmented_by_charter": True,
        },
        "canonical_reference": {
            "charter_key": charter_key,
            "direct_gpu_usd": CANONICAL_DIRECT_GPU_USD,
            "all_in_program_usd": CANONICAL_ALL_IN_USD,
            "tokens_b": CANONICAL_TOKENS_B,
        },
        "reconciliation": {
            "pg_instances": len(instances_out),
            "matched_in_billed_json": matched_count,
            "pg_total_usd": round(pg_cost_sum, 4),
            "billed_matched_total_usd": round(matched_billed_sum, 4),
            "delta_billed_minus_pg_usd": round(matched_billed_sum - pg_cost_sum, 4),
            "by_stage": stage_summary,
        },
        "instances": instances_out,
    }
    payload["ledger_sha256"] = _canonical_sha256(payload)
    return payload


def _fetch_pg_rows(charter_key: str) -> list[dict[str, Any]]:
    from nothingup.viable import store

    return [dict(r) for r in store.rows(_RECONCILE_SQL, charter_key=charter_key)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export SHA-256-hashed Ned Kelly Vast.ai cost ledger (zero secrets).")
    parser.add_argument("--billed", type=Path, default=DEFAULT_BILLED_PATH, help="Path to data/charter/billed.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON ledger path")
    parser.add_argument("--charter-key", default="100m", help="fleet.runs.charter_key filter (default: 100m)")
    parser.add_argument(
        "--from-billed-summary",
        action="store_true",
        help="Run offline using data/charter/billed.json only (explicitly unsegmented across December projects)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        print(f"Skipping existing output (pass --force to overwrite): {args.out}")
        return 0

    if args.from_billed_summary:
        payload = build_offline_billed_summary(args.billed)
    else:
        has_pg = bool(os.environ.get("NOTHINGUP_PG", "").strip() or os.environ.get("THORP_PG", "").strip())
        if not has_pg:
            print(
                "Postgres DSN env var not set; use --from-billed-summary for offline summary.",
                file=sys.stderr,
            )
            return 2
        pg_rows = _fetch_pg_rows(args.charter_key)
        payload = reconcile_pg_with_billed(pg_rows, args.billed, charter_key=args.charter_key)

    _atomic_write_json(args.out, payload)
    print(
        f"Wrote {args.out} (mode={payload['mode']}, sha256={payload['ledger_sha256'][:12]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
