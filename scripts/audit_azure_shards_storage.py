#!/usr/bin/env python3
"""Read-Only-By-Default Azure `az://thorp-shards/megashards/` Storage Auditor & Safe Cleanup Gate.

Lists megashard prefixes, totals exact bytes/GB, estimates monthly Azure Hot (`$0.020/GB/mo`) and
Cool (`$0.010/GB/mo`) storage costs, and classifies every prefix into:
  - `PROTECTED`         — starts with `ostrom-` or `hargrave-`, ends in `.json`, or appears in `active_prefixes`.
                          HARD-REFUSED for deletion even if `--confirm-delete` is passed.
  - `ARCHIVE_CANDIDATE` — superseded `mcp-100m-stage4a-sft-v3..v9*`, `mcp-100m-sft-preview-*`,
                          `mcp-100m-preflight-*`, `mcp-100m-stage6a-sft-bridge-*`,
                          `mcp-100m-voltaire-swift-voice-*`.
  - `LEGACY_RETAIN`     — major historical `mcp-100m` base/anneal corpora (`stage1-75b`, `stage2-17b`,
                          `stage3-8b`, `anneal-booster`, `irish-bilingual`, `stage4a-sft-300m-v1/v2`, etc.).

Examples:
    # Read-only live audit (default is --dry-run):
    .venv/bin/python scripts/audit_azure_shards_storage.py

    # Explicit guarded deletion (requires BOTH --confirm-delete AND explicit --prefixes; refuses PROTECTED):
    .venv/bin/python scripts/audit_azure_shards_storage.py --confirm-delete \
        --prefixes mcp-100m-sft-preview-old mcp-100m-preflight-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

_SHARDS_URI = "az://thorp-shards"
_MEGASHARDS_PREFIX = "megashards/"

HOT_COST_PER_GB_MONTH = 0.020
COOL_COST_PER_GB_MONTH = 0.010

_ARCHIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "superseded Stage 4A SFT v3..v9",
        re.compile(r"^mcp-100m-stage4a-sft-v(?:[3-9])(?:$|[._-])"),
    ),
    (
        "superseded SFT preview",
        re.compile(r"^mcp-100m-sft-preview-"),
    ),
    (
        "superseded preflight shards",
        re.compile(r"^mcp-100m-preflight-"),
    ),
    (
        "superseded Stage 6A SFT bridge",
        re.compile(r"^mcp-100m-stage6a-sft-bridge-"),
    ),
    (
        "superseded Voltaire/Swift voice draft",
        re.compile(r"^mcp-100m-voltaire-swift-voice-"),
    ),
)


def normalize_prefix(prefix: str) -> str:
    """Strip leading `megashards/` and trailing `/` for consistent classification."""
    p = str(prefix or "").strip()
    if p.startswith(_MEGASHARDS_PREFIX):
        p = p[len(_MEGASHARDS_PREFIX) :]
    return p.strip("/")


def classify_megashard_prefix(
    prefix: str,
    *,
    active_prefixes: set[str] | None = None,
) -> tuple[str, str]:
    """Classify a megashard prefix as `PROTECTED`, `ARCHIVE_CANDIDATE`, or `LEGACY_RETAIN`."""
    norm = normalize_prefix(prefix)
    active_norm = {normalize_prefix(x) for x in (active_prefixes or set()) if str(x).strip()}

    if not norm:
        return "PROTECTED", "empty/root prefix"
    if norm.startswith(("ostrom-", "hargrave-")):
        return "PROTECTED", "Ostrom flagship prefix (never deletable)"
    if norm.endswith(".json"):
        return "PROTECTED", "manifest/cursor JSON metadata (never deletable)"
    if norm in active_norm:
        return "PROTECTED", "marked active in active_prefixes"

    for label, pat in _ARCHIVE_PATTERNS:
        if pat.search(norm):
            return "ARCHIVE_CANDIDATE", label

    return "LEGACY_RETAIN", "historical corpus/anneal asset retained pending manual decision"


def estimate_monthly_costs(size_bytes: int) -> dict[str, float]:
    """Estimate Azure Hot ($0.020/GB/mo) and Cool ($0.010/GB/mo) storage costs for `size_bytes`."""
    gb = max(0, int(size_bytes)) / 1e9
    return {
        "gb": round(gb, 3),
        "hot_usd_per_month": round(gb * HOT_COST_PER_GB_MONTH, 4),
        "cool_usd_per_month": round(gb * COOL_COST_PER_GB_MONTH, 4),
    }


def summarize_blob_entries(
    entries: list[dict[str, Any]],
    *,
    active_prefixes: set[str] | None = None,
) -> dict[str, Any]:
    """Aggregate blob entries (`{"key": ..., "size": ...}`) by top-level prefix under `megashards/`."""
    by_prefix: dict[str, dict[str, Any]] = {}
    for e in entries:
        key = str(e.get("key") or "")
        size = int(e.get("size") or 0)
        rel = key[len(_MEGASHARDS_PREFIX) :] if key.startswith(_MEGASHARDS_PREFIX) else key
        top = rel.split("/", 1)[0].strip()
        if not top:
            continue
        rec = by_prefix.setdefault(top, {"prefix": top, "blobs": 0, "bytes": 0})
        rec["blobs"] += 1
        rec["bytes"] += size

    rows: list[dict[str, Any]] = []
    totals_by_class: dict[str, dict[str, Any]] = {
        "PROTECTED": {"prefixes": 0, "bytes": 0},
        "LEGACY_RETAIN": {"prefixes": 0, "bytes": 0},
        "ARCHIVE_CANDIDATE": {"prefixes": 0, "bytes": 0},
    }
    for pref in sorted(by_prefix):
        rec = by_prefix[pref]
        cls, reason = classify_megashard_prefix(pref, active_prefixes=active_prefixes)
        cost = estimate_monthly_costs(rec["bytes"])
        rows.append(
            {
                "prefix": pref,
                "classification": cls,
                "reason": reason,
                "blobs": rec["blobs"],
                "bytes": rec["bytes"],
                **cost,
            }
        )
        totals_by_class[cls]["prefixes"] += 1
        totals_by_class[cls]["bytes"] += rec["bytes"]

    for _cls, tot in totals_by_class.items():
        tot.update(estimate_monthly_costs(tot["bytes"]))

    grand_bytes = sum(r["bytes"] for r in rows)
    return {
        "container": _SHARDS_URI,
        "prefix_root": _MEGASHARDS_PREFIX,
        "total_prefixes": len(rows),
        "total_bytes": grand_bytes,
        **estimate_monthly_costs(grand_bytes),
        "totals_by_class": totals_by_class,
        "prefixes": rows,
    }


def validate_delete_request(
    requested_prefixes: list[str],
    *,
    confirm_delete: bool,
    active_prefixes: set[str] | None = None,
) -> list[str]:
    """Validate an explicit delete request; hard-refuses missing confirmation or ANY `PROTECTED` prefix."""
    if not confirm_delete:
        raise SystemExit("Refusing deletion: pass --confirm-delete explicitly.")
    cleaned = [normalize_prefix(p) for p in requested_prefixes if str(p).strip()]
    if not cleaned:
        raise SystemExit("Refusing deletion: pass at least one explicit prefix via --prefixes.")
    blocked: list[str] = []
    for p in cleaned:
        cls, reason = classify_megashard_prefix(p, active_prefixes=active_prefixes)
        if cls == "PROTECTED":
            blocked.append(f"{p} ({reason})")
    if blocked:
        raise SystemExit("HARD REFUSAL: attempted to delete PROTECTED prefix(es): " + ", ".join(blocked))
    return cleaned


def _list_live_megashards() -> tuple[Any, list[dict[str, Any]]]:
    _REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
    _SRC_DIR = _REPO_ROOT / "src"
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from nothingup.kernel import object_store
    from nothingup.viable import cloud_env

    cloud_env.default_data_dir()
    cloud_env.ensure_pg_env(required=True)
    cloud_env.ensure_library_private_env(required=True)
    store = object_store.open_store(_SHARDS_URI)
    entries: list[dict[str, Any]] = []
    if hasattr(store, "_container_client"):
        cc = store._container_client()
        for b in cc.list_blobs(name_starts_with=_MEGASHARDS_PREFIX):
            entries.append({"key": str(b.name), "size": int(getattr(b, "size", 0) or 0)})
    elif hasattr(store, "list_prefix"):
        for key in store.list_prefix(_MEGASHARDS_PREFIX):
            entries.append({"key": str(key), "size": int(store.size(key))})
    else:
        raise RuntimeError("ObjectStore does not expose _container_client() or list_prefix()")
    return store, entries


def _delete_prefixes(store: Any, entries: list[dict[str, Any]], prefixes: list[str]) -> int:
    targets = set(prefixes)
    target_keys: list[str] = []
    for e in entries:
        key = str(e.get("key") or "")
        rel = key[len(_MEGASHARDS_PREFIX) :] if key.startswith(_MEGASHARDS_PREFIX) else key
        top = normalize_prefix(rel.split("/", 1)[0])
        if top in targets:
            target_keys.append(key)
    if not target_keys:
        return 0
    if hasattr(store, "delete_keys"):
        store.delete_keys(target_keys)
    elif hasattr(store, "_container_client"):
        cc = store._container_client()
        for k in target_keys:
            cc.delete_blob(k)
    else:
        raise RuntimeError("ObjectStore does not expose delete_keys() or _container_client()")
    return len(target_keys)


def _format_table(summary: dict[str, Any]) -> str:
    lines = [
        f"Azure Megashards Audit — {summary['container']}/{summary['prefix_root']}",
        f"Total: {summary['total_prefixes']} prefixes | {summary['gb']:.3f} GB | "
        f"Hot ${summary['hot_usd_per_month']:.2f}/mo | Cool ${summary['cool_usd_per_month']:.2f}/mo",
        "",
        f"{'CLASS':18s} {'GB':>8s} {'HOT$/MO':>8s} {'COOL$/MO':>9s} {'BLOBS':>6s}  {'PREFIX':42s}  REASON",
        "-" * 116,
    ]
    for r in summary["prefixes"]:
        lines.append(
            f"{r['classification']:18s} {r['gb']:8.3f} {r['hot_usd_per_month']:8.4f} {r['cool_usd_per_month']:9.4f} "
            f"{r['blobs']:6d}  {r['prefix']:42s}  {r['reason']}"
        )
    lines.append("")
    lines.append("By class:")
    for cls in ("PROTECTED", "LEGACY_RETAIN", "ARCHIVE_CANDIDATE"):
        tot = summary["totals_by_class"][cls]
        lines.append(
            f"  {cls:18s}: {tot['prefixes']:3d} prefixes | {tot['gb']:8.3f} GB | "
            f"Hot ${tot['hot_usd_per_month']:.4f}/mo | Cool ${tot['cool_usd_per_month']:.4f}/mo"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only-by-default Azure megashards storage auditor.")
    ap.add_argument("--active-prefixes", nargs="*", default=[], help="Extra prefixes to treat as PROTECTED.")
    ap.add_argument("--dry-run", action="store_true", default=True, help="Audit only (default).")
    ap.add_argument("--confirm-delete", action="store_true", help="Explicit confirmation required to delete.")
    ap.add_argument("--prefixes", nargs="*", default=[], help="Explicit non-PROTECTED prefixes to delete.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = ap.parse_args()

    active = {normalize_prefix(p) for p in args.active_prefixes if str(p).strip()}
    if args.confirm_delete or args.prefixes:
        # Validate BEFORE contacting Azure so protected refusals always fire immediately and safely!
        to_delete = validate_delete_request(
            list(args.prefixes),
            confirm_delete=bool(args.confirm_delete),
            active_prefixes=active,
        )
    else:
        to_delete = []

    store, entries = _list_live_megashards()
    summary = summarize_blob_entries(entries, active_prefixes=active)
    print(json.dumps(summary, indent=2) if args.json else _format_table(summary))

    if to_delete:
        count = _delete_prefixes(store, entries, to_delete)
        print(f"\n[audit] deleted {count} blob(s) across prefixes: {to_delete}", flush=True)


if __name__ == "__main__":
    main()
