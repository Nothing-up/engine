"""Shared batch source-seeding, gather, and cloud Parquet export harness.

Replaces duplicated `seed` / `gather` / `export_source -> upload -> record -> prune` / `verify`
boilerplate across `scripts/gather_*.py` and `scripts/export_expansion_cloud.py`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nothingup.corpus import gather, library_cloud, library_sources
from nothingup.kernel import paths

_UPSERT_SOURCE_SQL = """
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
    is_mixed_licence = EXCLUDED.is_mixed_licence,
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


def unlock_gather_keys(keys: Sequence[str]) -> str:
    """Append `keys` to `NOTHINGUP_GATHER_UNLOCKED` without removing existing unlocked keys."""
    existing = os.environ.get("NOTHINGUP_GATHER_UNLOCKED", "").strip()
    joined = " ".join(k.strip() for k in keys if k.strip())
    merged = f"{existing} {joined}".strip()
    os.environ["NOTHINGUP_GATHER_UNLOCKED"] = merged
    return merged


def seed_sources(
    keys: Sequence[str],
    *,
    log: Callable[[str], None] | None = None,
    swallow_errors: bool = False,
) -> int:
    """Upsert canonical metadata rows from `library_sources.seed_rows()` into `library.sources`."""
    wanted = set(keys)
    try:
        from sqlalchemy import text

        from nothingup.viable import store

        rows = [r for r in library_sources.seed_rows() if r["id"] in wanted]
        with store.session() as s:
            for r in rows:
                s.execute(text(_UPSERT_SOURCE_SQL), r)
            s.commit()
        if log is not None:
            log(f"Upserted {len(rows)} source row(s) into library.sources: {[r['id'] for r in rows]}")
        return len(rows)
    except Exception as exc:  # noqa: BLE001
        if not swallow_errors:
            raise
        if log is not None:
            log(f"Warning: could not upsert library.sources rows ({exc}).")
        return 0


def export_and_upload_source(
    key: str,
    *,
    out_root: Path,
    store_uri: str,
    obj_store: Any | None = None,
    tier: str = "private",
    workers: int = 2,
    full: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run `export_source -> upload -> record -> prune` for one Library source."""
    target_store = obj_store if obj_store is not None else library_cloud.tier_store(tier)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    ex = library_cloud.export_source(
        key,
        tier,
        out_root,
        full=full,
        log=(lambda m, k=key: log(f"[export:{k}] {m}")) if log else None,
    )
    up = library_cloud.upload(
        ex,
        target_store,
        out_root,
        workers=workers,
        log=(lambda m, k=key: log(f"[upload:{k}] {m}")) if log else None,
    )
    library_cloud.record(ex, store_uri=store_uri, uploaded=True)
    library_cloud.prune(ex, target_store)
    result = {
        "source": key,
        "docs": len(ex.index),
        "parts": len(ex.parts),
        "uploaded_bytes": int(up["bytes"]),
        "seconds": round(time.monotonic() - t0, 1),
        "missing": len(ex.missing),
        "sha1_mismatch": len(ex.sha1_mismatch),
    }
    if log is not None:
        log(
            f"[{key}] exported {result['docs']} docs in {result['parts']} part(s), "
            f"uploaded {result['uploaded_bytes'] / 1e6:.1f} MB, {result['seconds']}s"
        )
    return result


def gather_and_export(
    keys: Sequence[str],
    *,
    limit: int | None = None,
    offset: int = 0,
    dry_run: bool = False,
    set_name: str = "modern",
    allow_unsigned: bool = True,
    prune_cache: bool = False,
    seed: bool = True,
    swallow_seed_errors: bool = False,
    do_gather: bool = True,
    export: bool = True,
    out_root: Path | None = None,
    store_uri: str | None = None,
    tier: str = "private",
    workers: int = 2,
    full: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the standard `seed -> gather -> export -> upload -> record -> prune` workflow for `keys`."""
    seeded = 0
    if seed:
        seeded = seed_sources(keys, log=log, swallow_errors=swallow_seed_errors)

    gathered: list[dict[str, Any]] = []
    if do_gather:
        for key in keys:
            if log is not None:
                log(f"[{key}] gather limit={limit} offset={offset}")
            rec = gather.run(
                key,
                limit=limit,
                offset=offset,
                dry_run=dry_run,
                set_name=set_name,
                allow_unsigned=allow_unsigned,
                prune_cache=prune_cache,
                log=(lambda m, k=key: log(f"[gather:{k}] {m}")) if log else None,
            )
            gathered.append({"source": key, "counts": rec.get("counts", {})})
            if log is not None:
                log(f"[{key}] gather counts: {rec.get('counts', {})}")

    exported: list[dict[str, Any]] = []
    if export and not dry_run:
        root = out_root if out_root is not None else paths.data_dir() / "library-parquet"
        uri = store_uri or os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", "az://library-private")
        obj_store = library_cloud.tier_store(tier)
        for key in keys:
            exported.append(
                export_and_upload_source(
                    key,
                    out_root=root,
                    store_uri=uri,
                    obj_store=obj_store,
                    tier=tier,
                    workers=workers,
                    full=full,
                    log=log,
                )
            )

    return {"seeded": seeded, "gathered": gathered, "exported": exported}


def verify_cloud_sources(
    keys: Sequence[str],
    *,
    tier: str = "private",
    log: Callable[[str], None] | None = None,
) -> list[str]:
    """Spot-check one document per source straight from cloud storage via `library_cloud.site_text`."""
    from sqlalchemy import text as sql

    from nothingup.viable import store as pg_store

    failures: list[str] = []
    for key in keys:
        with pg_store.session() as s:
            row = (
                s.execute(
                    sql(
                        "select d.id, d.chars from library.documents d "
                        "join library.text_index i on i.document_id = d.id and i.tier = :tier "
                        "where d.source = :src order by d.id limit 1"
                    ),
                    {"src": key, "tier": tier},
                )
                .mappings()
                .first()
            )
        if not row:
            if log is not None:
                log(f"[verify:{key}] FAIL: no row in library.text_index")
            failures.append(key)
            continue
        doc_id = row["id"]
        try:
            body = library_cloud.site_text(doc_id)
            rights = library_cloud.rights(doc_id)
            if body is None or not body.strip():
                if log is not None:
                    log(f"[verify:{key}] FAIL: site_text({doc_id}) returned empty (rights={rights})")
                failures.append(key)
            elif log is not None:
                tag = "research-only" if (rights and rights.get("research_only")) else "commercial"
                log(f"[verify:{key}] OK: {doc_id} ({len(body):,} chars, {tag})")
        except Exception as exc:  # noqa: BLE001
            if log is not None:
                log(f"[verify:{key}] FAIL: {doc_id} raised {type(exc).__name__}: {exc}")
            failures.append(key)
    return failures
