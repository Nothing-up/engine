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
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nothingup.viable import cloud_env  # noqa: E402

cloud_env.default_data_dir()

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
    cloud_env.ensure_pg_env(log=log, required=False, timeout=60)


def _ensure_azure_env(log) -> None:
    """Resolve a storage connection string for stnothinguplibrary when no Azure env is set."""
    cloud_env.ensure_library_private_env(log=log, required=True, timeout=60)


def _seed(keys: tuple[str, ...], log) -> None:
    """Upsert the canonical `library.sources` rows for these keys."""
    from nothingup.corpus import batch_gather

    batch_gather.seed_sources(keys, log=log)


def _export(key: str, out_root: Path, store_uri: str, workers: int, log) -> dict:
    """Export one source to Parquet, upload missing parts, record the index, prune superseded parts."""
    from nothingup.corpus import batch_gather

    return batch_gather.export_and_upload_source(
        key,
        out_root=out_root,
        store_uri=store_uri,
        workers=workers,
        log=log,
    )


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

    log = cloud_env.make_script_logger("", args.log)

    import nothingup.corpus  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.corpus import batch_gather

    keys = tuple(k.strip() for k in args.sources.split(",") if k.strip())
    unknown = [k for k in keys if k not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown English expansion source(s): {unknown}")

    _ensure_pg_env(log)
    if not args.no_export:
        _ensure_azure_env(log)
        os.environ.setdefault("NOTHINGUP_LIBRARY_PRIVATE", args.store_uri)

    batch_gather.gather_and_export(
        keys,
        limit=args.limit,
        offset=args.offset,
        dry_run=args.dry_run,
        set_name="modern",
        allow_unsigned=True,
        seed=True,
        do_gather=not args.export_only,
        export=not (args.dry_run or args.no_export),
        out_root=Path(args.out_root),
        store_uri=args.store_uri,
        workers=args.workers,
        log=log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
