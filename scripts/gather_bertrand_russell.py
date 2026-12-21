#!/usr/bin/env python3
"""Gather, place, and cloud-export the Australian-compliant Bertrand Russell Library sources.

Runs end-to-end:
  1. Loads `NOTHINGUP_PG` from Azure Container App secret (`thorp-dash/thorp-pg`) if unset.
  2. Upserts `uk-hansard-lords-russell` and `oa-bertrand-russell` into `library.sources`.
  3. Gathers both sources via `gather.run(..., set_name="modern")` into Postgres & local texts dir.
  4. Syncs per-document verified CC licences on `oa-bertrand-russell` and runs `library_tree.sync_all`.
  5. Exports & uploads Parquet copies to `az://library-private` and verifies cloud reads.

Usage:
    .venv/bin/python scripts/gather_bertrand_russell.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from sqlalchemy import text  # noqa: E402

import nothingup.corpus  # noqa: E402, F401
import nothingup.viable  # noqa: E402, F401
from nothingup.corpus import batch_gather, gather, library_cloud, library_tree  # noqa: E402
from nothingup.corpus.sources import bertrand_russell  # noqa: E402
from nothingup.kernel import paths  # noqa: E402
from nothingup.viable import cloud_env  # noqa: E402
from nothingup.viable import store as pg_store  # noqa: E402

KEYS: tuple[str, ...] = ("uk-hansard-lords-russell", "oa-bertrand-russell")

cloud_env.default_data_dir()
os.environ.setdefault("NOTHINGUP_LIBRARY_PRIVATE", cloud_env.DEFAULT_LIBRARY_PRIVATE_URI)
os.environ["NOTHINGUP_GATHER_UNLOCKED"] = ",".join(KEYS)


def _ensure_pg_env() -> None:
    cloud_env.ensure_pg_env(log=lambda m: print(m, flush=True), required=True)


def _ensure_azure_blob_env() -> None:
    cloud_env.ensure_library_private_env(log=lambda m: print(m, flush=True), required=True)


def _upsert_sources() -> None:
    batch_gather.seed_sources(KEYS, log=lambda m: print(m, flush=True))


def _align_per_doc_licences() -> None:
    """Apply exact per-paper CC licence_id/rights and published_year metadata from the fetched JSONL."""
    with pg_store.session() as s:
        for key in KEYS:
            src = bertrand_russell.BertrandRussellSource(key)
            for b in src.books():
                doc_id = f"{src.prefix}{b.ident}"
                lic = str(b.extra.get("licence") or src.default_licence)
                s.execute(
                    text("UPDATE library.documents SET licence_id = :lic, rights = :lic WHERE id = :id"),
                    {"lic": lic, "id": doc_id},
                )
                if b.published:
                    s.execute(
                        text(
                            """
                            INSERT INTO library.document_metadata (document_id, published_year)
                            VALUES (:id, :yr)
                            ON CONFLICT (document_id) DO UPDATE SET published_year = COALESCE(library.document_metadata.published_year, EXCLUDED.published_year)
                            """
                        ),
                        {"id": doc_id, "yr": int(b.published)},
                    )
        s.commit()
    print("Aligned per-document licences and published years.", flush=True)


def main() -> None:
    skip_gather = "--skip-gather" in sys.argv
    _ensure_pg_env()
    _ensure_azure_blob_env()
    if not skip_gather:
        _upsert_sources()
        for key in KEYS:
            print(f"\nGathering {key}...", flush=True)
            res = gather.run(key, set_name="modern", log=lambda m, k=key: print(f"  [{k}] {m}", flush=True))
            print(f"  -> {key} result: {res}", flush=True)
        _align_per_doc_licences()

    print("\nExporting & uploading to az://library-private...", flush=True)
    out_root = paths.data_dir() / "library-parquet"
    out_root.mkdir(parents=True, exist_ok=True)
    store_uri = os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", "az://library-private")
    obj_store = library_cloud.tier_store("private")
    for key in KEYS:
        batch_gather.export_and_upload_source(
            key,
            out_root=out_root,
            store_uri=store_uri,
            obj_store=obj_store,
            workers=2,
            log=lambda m: print(f"  {m}", flush=True),
        )

    print("\nPlacing Bertrand Russell sources into library.document_bookcases and refreshing bookcase_books...", flush=True)
    for attempt in range(24):
        try:
            with pg_store.session() as s:
                s.execute(text("SET LOCAL lock_timeout = '30s'"))
                placed = 0
                for key in KEYS:
                    for put in library_tree.SOURCE_RULES[key]:
                        res = s.execute(
                            text(
                                """
                                INSERT INTO library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence)
                                SELECT d.id, :bc, :prim, 'source', :conf
                                FROM library.documents d
                                WHERE d.source = :src
                                ON CONFLICT (document_id, bookcase_key) DO NOTHING
                                """
                            ),
                            {"src": key, "bc": put.bookcase, "prim": put.primary, "conf": put.confidence},
                        )
                        placed += res.rowcount or 0
                s.commit()
                print(f"  Inserted {placed} document_bookcases placements.", flush=True)
            with pg_store.session() as s2:
                library_tree.refresh(s2, concurrently=True)
                s2.commit()
            print("library.bookcase_books refreshed.", flush=True)
            break
        except Exception as exc:
            print(f"  [attempt {attempt + 1}] waiting for lock ({type(exc).__name__})...", flush=True)
            time.sleep(15)

    print("\nVerifying cloud reads via library_cloud.site_text...", flush=True)
    batch_gather.verify_cloud_sources(KEYS, log=lambda m: print(f"  {m}", flush=True))


if __name__ == "__main__":
    main()
