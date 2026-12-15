#!/usr/bin/env python3
"""Export and upload the 21 Library expansion sources to Azure Blob (`az://library-private`).

Pipelined & 100% resumable:
- Compresses sources locally into zstd-9 Parquet under `/Volumes/Thorp/thorp-data/library-parquet`
  using `library_cloud.export_source` (incremental by document id + sha1).
- Uploads new/missing parts + `_parts.json` + `_index.parquet` to `az://library-private`
  using `library_cloud.upload`, records into Azure Postgres (`library.text_files` / `library.text_index`)
  with `library_cloud.record`, and prunes any replaced parts.
- Optionally spot-checks cloud reads via `library_cloud.text` / `library_cloud.site_text`.

Examples:
    .venv/bin/python scripts/export_expansion_cloud.py
    .venv/bin/python scripts/export_expansion_cloud.py --sources kno-mit-ocw,gov-au-pc-reports --verify
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

if not os.environ.get("NOTHINGUP_DATA") and Path("/Volumes/Thorp/thorp-data").is_dir():
    os.environ["NOTHINGUP_DATA"] = "/Volumes/Thorp/thorp-data"
os.environ.setdefault("NOTHINGUP_LIBRARY_PRIVATE", "az://library-private")

import nothingup.corpus  # noqa: E402, F401
import nothingup.viable  # noqa: E402, F401
from nothingup.corpus import library_cloud  # noqa: E402
from nothingup.kernel import paths  # noqa: E402

# Smallest-first so quick sources go live immediately while the 8 large 500-volume sources stream next.
EXPANSION_ORDER: tuple[str, ...] = (
    "kno-mit-ocw",
    "gov-au-pc-reports",
    "common-pile-pdr",
    "sci-nist-pubs",
    "tool-rust-rfcs",
    "maths-isabelle-afp",
    "gov-nz-legislation",
    "common-pile-peps",
    "sci-nasa-ntrs",
    "kno-wiktionary",
    "maths-oeis",
    "common-pile-news",
    "common-pile-wikimedia-extra",
    "common-pile-bhl",
    "common-pile-pes2o",
    "common-pile-pubmed",
    "common-pile-caselaw",
    "common-pile-uspto",
    "common-pile-arxiv",
    "common-pile-regulations",
    "common-pile-usgpo",
)

_LOG_LOCK = threading.Lock()


def make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with _LOG_LOCK:
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    return log


def _ensure_pg_env(log) -> None:
    if os.environ.get("NOTHINGUP_PG") or os.environ.get("THORP_PG"):
        return
    az = shutil.which("az")
    if not az:
        raise RuntimeError("NOTHINGUP_PG is unset and `az` CLI is not available.")
    raw = subprocess.check_output(
        [
            az,
            "containerapp",
            "secret",
            "show",
            "-n",
            "thorp-dash",
            "-g",
            "rg-nothingup-aue",
            "--secret-name",
            "thorp-pg",
            "-o",
            "json",
        ],
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    pg = json.loads(raw)["value"]
    if not pg:
        raise RuntimeError("Azure secret thorp-dash/thorp-pg was empty.")
    os.environ["NOTHINGUP_PG"] = pg
    log("Loaded NOTHINGUP_PG from Azure Container App secret (thorp-dash/thorp-pg).")


def _ensure_azure_blob_env(log) -> None:
    if os.environ.get("AZURE_STORAGE_CONNECTION_STRING") or os.environ.get("AZURE_STORAGE_ACCOUNT_URL"):
        return
    az = shutil.which("az")
    if not az:
        raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING is unset and `az` CLI is not available.")
    raw = subprocess.check_output(
        [
            az,
            "storage",
            "account",
            "show-connection-string",
            "-n",
            "stnothinguplibrary",
            "-g",
            "rg-nothingup-aue",
            "-o",
            "json",
        ],
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    conn = json.loads(raw)["connectionString"]
    if not conn:
        raise RuntimeError("Azure storage connection string for stnothinguplibrary was empty.")
    os.environ["AZURE_STORAGE_CONNECTION_STRING"] = conn
    log("Loaded AZURE_STORAGE_CONNECTION_STRING from Azure storage account (stnothinguplibrary).")


def _verify_sources(keys: list[str], log) -> list[str]:
    """Spot-check one document per source straight from Azure Blob (`library_cloud.text` / `site_text`)."""
    from sqlalchemy import text as sql

    from nothingup.viable import store as pg_store

    failures: list[str] = []
    for key in keys:
        with pg_store.session() as s:
            row = s.execute(
                sql(
                    "select d.id, d.chars from library.documents d "
                    "join library.text_index i on i.document_id = d.id and i.tier = 'private' "
                    "where d.source = :src order by d.id limit 1"
                ),
                {"src": key},
            ).mappings().first()
        if not row:
            log(f"[verify:{key}] FAIL: no row in library.text_index")
            failures.append(key)
            continue
        doc_id = row["id"]
        try:
            body = library_cloud.site_text(doc_id)
            rights = library_cloud.rights(doc_id)
            if body is None or not body.strip():
                log(f"[verify:{key}] FAIL: site_text({doc_id}) returned empty (rights={rights})")
                failures.append(key)
            else:
                tag = "research-only" if (rights and rights.get("research_only")) else "commercial"
                log(f"[verify:{key}] OK: {doc_id} ({len(body):,} chars, {tag})")
        except Exception as e:  # noqa: BLE001
            log(f"[verify:{key}] FAIL: {doc_id} raised {type(e).__name__}: {e}")
            failures.append(key)
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export and upload Library expansion sources to Azure Blob.")
    ap.add_argument(
        "--sources",
        default="",
        help="Comma-separated subset of source keys (default: all 21 expansion sources, smallest-first).",
    )
    ap.add_argument(
        "--out-root",
        default=str(paths.data_dir() / "library-parquet"),
        help="Local Parquet staging root (default: <NOTHINGUP_DATA>/library-parquet).",
    )
    ap.add_argument(
        "--store-uri",
        default=os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", "az://library-private"),
        help="Destination ObjectStore URI (default: az://library-private).",
    )
    ap.add_argument("--workers", type=int, default=2, help="Per-source upload threads (default: 2).")
    ap.add_argument(
        "--export-workers",
        type=int,
        default=2,
        help="Background Parquet compression threads pipelined ahead of upload (default: 2).",
    )
    ap.add_argument("--full", action="store_true", help="Rewrite Parquet parts from scratch instead of incremental.")
    ap.add_argument("--verify", action="store_true", help="Spot-check cloud reads via library_cloud.site_text after upload.")
    ap.add_argument(
        "--log",
        default=str(paths.data_dir() / "logs" / "export_expansion_cloud.log"),
        help="Log file path.",
    )
    args = ap.parse_args(argv)

    log = make_logger(Path(args.log))
    keys = [k.strip() for k in args.sources.split(",") if k.strip()] if args.sources else list(EXPANSION_ORDER)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    _ensure_pg_env(log)
    _ensure_azure_blob_env(log)
    os.environ["NOTHINGUP_LIBRARY_PRIVATE"] = args.store_uri
    store = library_cloud.tier_store("private")

    log(
        f"Starting cloud export+upload for {len(keys)} source(s) -> {args.store_uri} "
        f"(out_root={out_root}, export_workers={args.export_workers}, upload_workers={args.workers})"
    )

    t_all = time.monotonic()
    # Bounded queue so background compression stays 1-2 sources ahead of upload without piling up RAM.
    ready: queue.Queue[tuple[str, Any, Exception | None] | None] = queue.Queue(maxsize=3)
    results: list[dict[str, Any]] = []
    failed: list[str] = []

    def _export_one(key: str) -> None:
        try:
            ex = library_cloud.export_source(
                key,
                out_root=out_root,
                tier="private",
                full=args.full,
                log=lambda m, k=key: log(f"[export:{k}] {m}"),
            )
            ready.put((key, ex, None))
        except Exception as e:  # noqa: BLE001
            ready.put((key, None, e))

    def _producer() -> None:
        # Preserve small-first ordering by feeding the pool in order and waiting on bounded queue.
        if args.export_workers <= 1:
            for k in keys:
                _export_one(k)
        else:
            with ThreadPoolExecutor(max_workers=args.export_workers) as pool:
                futs = [pool.submit(_export_one, k) for k in keys]
                for fut in futs:
                    fut.result()
        ready.put(None)

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    done = 0
    total_uploaded_bytes = 0
    total_docs = 0

    while True:
        item = ready.get()
        if item is None:
            break
        key, ex, err = item
        done += 1
        if err is not None:
            log(f"[{done}/{len(keys)} {key}] EXPORT FAILED: {type(err).__name__}: {err}")
            failed.append(key)
            continue
        if ex.missing or ex.sha1_mismatch:
            log(
                f"[{done}/{len(keys)} {key}] WARNING: missing={len(ex.missing)}, "
                f"sha1_mismatch={len(ex.sha1_mismatch)}"
            )
        try:
            up = library_cloud.upload(
                ex,
                store,
                out_root,
                workers=args.workers,
                log=lambda m, k=key: log(f"[upload:{k}] {m}"),
            )
            library_cloud.record(ex, store_uri=args.store_uri, uploaded=True)
            library_cloud.prune(ex, store)
            total_uploaded_bytes += int(up["bytes"])
            total_docs += len(ex.index)
            mb = up["bytes"] / 1e6
            rate = (mb / up["seconds"]) if up["seconds"] > 0 else 0.0
            elapsed = time.monotonic() - t_all
            log(
                f"[{done}/{len(keys)} {key}] DONE: {len(ex.index)} docs, {len(ex.parts)} part(s), "
                f"uploaded {mb:.1f} MB in {up['seconds']:.1f}s ({rate:.2f} MB/s) | "
                f"cumulative {total_docs} docs, {total_uploaded_bytes / 1e6:.1f} MB in {elapsed / 60:.1f}m"
            )
            results.append(
                {
                    "source": key,
                    "docs": len(ex.index),
                    "parts": len(ex.parts),
                    "uploaded_mb": round(mb, 2),
                    "seconds": round(up["seconds"], 1),
                    "missing": len(ex.missing),
                }
            )
        except Exception as e:  # noqa: BLE001
            log(f"[{done}/{len(keys)} {key}] UPLOAD/RECORD FAILED: {type(e).__name__}: {e}")
            failed.append(key)

    prod_thread.join()

    verify_failures: list[str] = []
    if args.verify:
        ok_keys = [r["source"] for r in results]
        log(f"Running Azure Blob read verification across {len(ok_keys)} source(s)...")
        verify_failures = _verify_sources(ok_keys, log)

    elapsed = time.monotonic() - t_all
    log(
        f"FINISHED in {elapsed / 60:.1f}m: {len(results)}/{len(keys)} succeeded, "
        f"{len(failed)} failed, {len(verify_failures)} verify failures; "
        f"{total_docs:,} docs indexed, {total_uploaded_bytes / 1e6:.1f} MB uploaded."
    )
    if failed:
        log(f"Failed sources: {', '.join(failed)}")
    if verify_failures:
        log(f"Verify failures: {', '.join(verify_failures)}")
    return 1 if (failed or verify_failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
