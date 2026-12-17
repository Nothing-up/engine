#!/usr/bin/env python3
"""Gather the English-only acquisition list, then upload each source to Postgres and Azure.

The first three sources are the full English web sets the 17 December list called for: FineWeb, FineWeb-Edu and
the full Dolma 3 Mix. Each is gathered through the ordinary S3 intake gate (`nothingup.corpus.gather`), recorded in
`library.documents` (Postgres), and then exported incrementally to zstd Parquet in `az://library-private` with
`library_cloud.export_source` / `upload` / `record` / `prune`.

Everything is resumable and bounded: `--limit N` caps the volumes one invocation gathers per source, and an
interrupted source picks up where the register left off because every volume id already in `library.documents` is
skipped. Run it again for the next N volumes, then export again — the export is keyed on (id, sha1).

    .venv/bin/python scripts/gather_english_expansion.py --sources fineweb-full --limit 10
    .venv/bin/python scripts/gather_english_expansion.py --sources fineweb-edu-full,dolma3-mix-6t --limit 10
    .venv/bin/python scripts/gather_english_expansion.py --export-only --sources fineweb-full
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

# The data volume is the library's drive; the same default the other gather scripts use.
if not os.environ.get("NOTHINGUP_DATA") and Path("/Volumes/Thorp/thorp-data").is_dir():
    os.environ["NOTHINGUP_DATA"] = "/Volumes/Thorp/thorp-data"

SOURCES: tuple[str, ...] = (
    "fineweb-full",
    "fineweb-edu-full",
    "dolma3-mix-6t",
    "biorxiv-en-cc-by",
    "medrxiv-en-cc-by",
    "wikisource-en-all",
    "standard-ebooks",
    "us-federal-register",
    "us-ecfr",
    "oapen-en-cc-by",
    "epmc-oa-en-cc-by",
    "uk-legislation-en",
    "worldbank-okr-en",
    "otl-en-cc-by",
    "us-code-en",
    "doaj-en-cc-by",
    "eu-regulations-en",
    "oecd-economic-outlook-en",
    "abs-cpi-en",
)


def _ensure_pg_env(log) -> None:
    """Resolve NOTHINGUP_PG from the Azure Container App secret (thorp-dash/thorp-pg) when unset."""
    if os.environ.get("NOTHINGUP_PG") or os.environ.get("THORP_PG"):
        return
    az = shutil.which("az")
    if not az:
        return
    raw = subprocess.check_output(
        [
            az, "containerapp", "secret", "show", "-n", "thorp-dash", "-g", "rg-nothingup-aue",
            "--secret-name", "thorp-pg", "-o", "json",
        ],
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    value = json.loads(raw).get("value")
    if not value:
        raise RuntimeError("Azure secret thorp-dash/thorp-pg was empty")
    os.environ["NOTHINGUP_PG"] = value
    log("Loaded NOTHINGUP_PG from the Azure Container App secret.")


def _ensure_azure_env(log) -> None:
    """Resolve a storage connection string for stnothinguplibrary when no Azure env is set."""
    if os.environ.get("AZURE_STORAGE_CONNECTION_STRING") or os.environ.get("AZURE_STORAGE_ACCOUNT_URL"):
        return
    az = shutil.which("az")
    if not az:
        raise RuntimeError("no Azure storage credentials and no az CLI")
    raw = subprocess.check_output(
        [
            az, "storage", "account", "show-connection-string", "-n", "stnothinguplibrary",
            "-g", "rg-nothingup-aue", "-o", "json",
        ],
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    conn = json.loads(raw).get("connectionString")
    if not conn:
        raise RuntimeError("Azure connection string for stnothinguplibrary was empty")
    os.environ["AZURE_STORAGE_CONNECTION_STRING"] = conn
    log("Loaded AZURE_STORAGE_CONNECTION_STRING for stnothinguplibrary.")


def _seed(keys: tuple[str, ...], log) -> None:
    """Upsert the canonical `library.sources` rows for these keys (the same SQL the expansion script uses)."""
    from sqlalchemy import text

    from nothingup.corpus import library_sources
    from nothingup.viable import store

    rows = [r for r in library_sources.seed_rows() if r["id"] in set(keys)]
    with store.session() as s:
        for r in rows:
            s.execute(
                text(
                    """
                    INSERT INTO library.sources (
                        id, name, publisher, publisher_key, licence_id, is_mixed_licence,
                        licence_notes, rights_raw, wing, nation, status, kind, origin_kind,
                        adapter, holds, access, after_rule, url, how, unsigned
                    ) VALUES (
                        :id, :name, :publisher, :publisher_key, :licence_id, :is_mixed_licence,
                        :licence_notes, :rights_raw, :wing, :nation, :status, :kind, :origin_kind,
                        :adapter, :holds, :access, :after_rule, :url, :how, :unsigned
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name,
                        publisher = EXCLUDED.publisher,
                        licence_id = EXCLUDED.licence_id,
                        licence_notes = EXCLUDED.licence_notes,
                        rights_raw = EXCLUDED.rights_raw,
                        wing = EXCLUDED.wing,
                        status = EXCLUDED.status,
                        adapter = EXCLUDED.adapter,
                        holds = EXCLUDED.holds,
                        access = EXCLUDED.access,
                        after_rule = EXCLUDED.after_rule,
                        url = EXCLUDED.url,
                        how = EXCLUDED.how,
                        unsigned = EXCLUDED.unsigned
                    """
                ),
                r,
            )
        s.commit()
    log(f"Upserted {len(rows)} source row(s) into library.sources: {[r['id'] for r in rows]}")


def _export(key: str, out_root: Path, store_uri: str, workers: int, log) -> dict:
    """Export one source to Parquet, upload missing parts, record the index, prune superseded parts."""
    from nothingup.corpus import library_cloud

    store = library_cloud.tier_store("private")
    t0 = time.monotonic()
    ex = library_cloud.export_source(
        key, "private", out_root, log=lambda m, k=key: log(f"[export:{k}] {m}")
    )
    up = library_cloud.upload(
        ex, store, out_root, workers=workers, log=lambda m, k=key: log(f"[upload:{k}] {m}")
    )
    library_cloud.record(ex, store_uri=store_uri, uploaded=True)
    library_cloud.prune(ex, store)
    result = {
        "source": key,
        "docs": len(ex.index),
        "parts": len(ex.parts),
        "uploaded_bytes": int(up["bytes"]),
        "seconds": round(time.monotonic() - t0, 1),
        "missing": len(ex.missing),
    }
    log(
        f"[{key}] exported {result['docs']} docs in {result['parts']} part(s), "
        f"uploaded {result['uploaded_bytes'] / 1e6:.1f} MB, {result['seconds']}s"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gather the English expansion sources and upload them.")
    ap.add_argument("--sources", default=",".join(SOURCES), help="Comma-separated source keys")
    ap.add_argument("--limit", type=int, default=None, help="Volume limit per source (default: all)")
    ap.add_argument("--offset", type=int, default=0, help="Volume offset per source")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-export", action="store_true", help="Gather only; do not touch Azure")
    ap.add_argument("--export-only", action="store_true", help="Skip the gather; export what is in the register")
    ap.add_argument("--out-root", default=str(Path(os.environ.get("NOTHINGUP_DATA", ".")) / "library-parquet"))
    ap.add_argument("--store-uri", default=os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", "az://library-private"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--log",
        default=str(Path(os.environ.get("NOTHINGUP_DATA", ".")) / "logs" / "english-expansion.log"),
    )
    args = ap.parse_args(argv)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    import nothingup.corpus  # noqa: F401
    import nothingup.viable  # noqa: F401

    keys = tuple(k.strip() for k in args.sources.split(",") if k.strip())
    unknown = [k for k in keys if k not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown English expansion source(s): {unknown}")

    _ensure_pg_env(log)
    if not args.no_export:
        _ensure_azure_env(log)
        os.environ.setdefault("NOTHINGUP_LIBRARY_PRIVATE", args.store_uri)
    _seed(keys, log)

    if not args.export_only:
        from nothingup.corpus import gather

        for key in keys:
            log(f"[{key}] gather limit={args.limit} offset={args.offset}")
            rec = gather.run(
                key,
                limit=args.limit,
                offset=args.offset,
                dry_run=args.dry_run,
                set_name="modern",
                allow_unsigned=True,
                log=lambda m, k=key: log(f"[gather:{k}] {m}"),
            )
            log(f"[{key}] gather counts: {rec['counts']}")

    if args.dry_run or args.no_export:
        return 0

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for key in keys:
        _export(key, out_root, args.store_uri, args.workers, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
