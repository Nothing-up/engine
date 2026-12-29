"""Gather: acquisition's S1 for a corpus too big to list, through the same S3 gate.

An **intake** (thorp/acquisition.py) takes a CSV of books and fetches each one. A **gather** is the
same operation over a bulk source (thorp/sources/bulk.py): it reads the source's records one at a
time, puts each through the intake gate, and writes the admitted ones where every book lives
(data/texts/<source>/, the manifest). The gate is not reimplemented here. A gather uses
`acquisition.admit`, records its verdicts in library.intakes and library.intake_verdicts, takes the same S2
intake lock, and obeys S5's switch "intake".

The order matters:

1. **Before the fetch** the record's own words and dates are judged: the source is admitted, the
   book is English, printed before 1930, its people died by 1955, it is not a held-out deck book by
   title.
2. **After the fetch** the text is judged too: it cleans, it is not a duplicate by SHA-1, it is not a
   deck's text under another name (shingle overlap, the plan's "protect the decks by text"), and its
   title and author are not already in the library.

A book the gate refuses is not written. A dry run fetches nothing and writes nothing, but the
records are read, so the gate's verdicts are the ones a real gather would give.

    uv run thorp gather --list
    uv run thorp gather common-pile-pre-1929 --limit 100 --dry-run
    uv run thorp gather common-pile-pre-1929 --limit 500
    uv run thorp gather blbooks --limit 100
    uv run thorp gather archive --collection americana --limit 25
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import os
import time
from pathlib import Path

from nothingup.corpus import acquisition, manifest
from nothingup.corpus.sources import base, bulk, catalog
from nothingup.kernel import paths
from nothingup.kernel.errors import NotFound

BYTES_PER_TOKEN = acquisition.BYTES_PER_TOKEN


def _intake_id() -> str:
    """The time, and the process: two gathers without the intake lock can start in the same second (10 December)."""
    return "g-" + time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"


def _rec(key: str, src, dry_run: bool) -> dict:
    return {
        "id": _intake_id(),
        "list": f"bulk:{key}",
        "set": "recipe",
        "dry_run": dry_run,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "finished": None,
        "status": "taking in",
        "counts": {
            "admitted": 0,
            "known": 0,
            "refused": 0,
            "failed": 0,
            "unresolved": 0,
            "would fetch": 0,
            "read": 0,
        },
        "refused_by_rule": {},
        "bytes": 0,
        "gate_enforced": acquisition.enforced(),
        "source": key,
        "source_name": src.name,
    }


def run(
    key: str,
    *,
    limit: int | None = None,
    offset: int = 0,
    dry_run: bool = False,
    allow_unsigned: bool = False,
    authority: bool = False,
    set_name: str = "recipe",
    licence_group: str | None = None,
    commercial_only: bool = False,
    log=print,
    **source_kw,
) -> dict:
    """S1: one bulk intake. `limit` bounds the records read (not the books admitted); `offset` skips
    records, for a second pass over a shard that was cut short."""
    src = bulk.source(key)
    entry = catalog.get(key)
    req_group = licence_group or ("commercial" if commercial_only else None)
    if req_group is not None:
        from nothingup.corpus import licences as lic_mod

        if req_group not in lic_mod.GROUP_MEMBERS_SEED:
            raise ValueError(f"unknown licence_group {req_group!r}; choose from {sorted(lic_mod.GROUP_MEMBERS_SEED)}")
        src_lic = lic_mod.normalise_licence_id(entry.get("rights"), key)
        if src_lic not in lic_mod.GROUP_MEMBERS_SEED[req_group]:
            raise PermissionError(
                f"{key} resolves to licence {src_lic!r}, which is not allowed by licence_group={req_group!r}"
            )
    unsigned_gather = entry["status"] == "awaits S5 (unsigned work)" and allow_unsigned
    if entry["status"] != "admitted" and not unsigned_gather:
        raise PermissionError(f"{key} is {entry['status']}: {entry.get('wall', 'not admitted')}")
    if src.unsigned and not allow_unsigned:
        raise PermissionError(
            f"{key}'s records are unsigned, so the death rule cannot speak to them. The proposed "
            "'signed' rule has not been adopted by S5. Pass --allow-unsigned to gather them as a "
            "separate branch, with the printing date as the only period evidence."
        )
    rec = _rec(key, src, dry_run)
    rec["set"] = set_name
    rec["unsigned"] = bool(src.unsigned)
    # Named sources may gather beside the others without the intake lock (Justin, 9 December 2026, of Dolma 3's Mix: "let
    # the Mix gather without the lock", then of the rest of Dolma 3: "Yes, unlock them"): NOTHINGUP_GATHER_UNLOCKED names them,
    # separated by commas or spaces. The register is written row by row to
    # Postgres, and a source keeps its own texts and ledger, so the lock only queues it behind other gathers.
    unlocked = key in os.environ.get("NOTHINGUP_GATHER_UNLOCKED", "").replace(",", " ").split()
    if unlocked:
        log(f"S2: {key} gathers without the intake lock (NOTHINGUP_GATHER_UNLOCKED)")
    with contextlib.nullcontext() if unlocked else acquisition._intake_lock(rec["id"], f"bulk:{key}", log):
        acquisition._write_intake(rec)
        # Pre-load existing ids for this source in one query (eliminates N+1 WAN `manifest.get` per book).
        known_ids = manifest.source_ids(key)
        try:
            for b in src.books(limit=limit, offset=offset, dry_run=dry_run, **source_kw):
                rec["counts"]["read"] += 1
                _one(b, key, src, rec, dry_run, set_name, authority, log, known_ids=known_ids)
                if rec["counts"]["read"] % 25 == 0:
                    acquisition._write_intake(rec)
        finally:
            if authority:
                try:
                    from nothingup.corpus.sources import authority as _auth

                    _auth.flush()
                except Exception:  # noqa: BLE001
                    pass
            rec["status"] = "home"
            rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            acquisition._write_intake(rec)
    c = rec["counts"]
    log(
        f"gather {rec['id']} from {key}: read {c['read']}, admitted {c['admitted']}, "
        f"already here {c['known']}, refused {c['refused']}, failed {c['failed']}"
        + (f", {c['would fetch']} would be admitted (dry run)" if dry_run else "")
        + f", {rec['bytes'] / 1e6:.1f} MB"
    )
    return rec


def _one(
    b: bulk.BulkBook,
    key: str,
    src,
    rec: dict,
    dry_run: bool,
    set_name: str,
    authority: bool,
    log,
    *,
    known_ids: set[str] | None = None,
) -> None:
    safe_ident = bulk.safe_id(b.ident)
    # Prevent double-prefixing when a packer already includes `src.prefix` (e.g. `cplt-00001` -> not `cplt-cplt-00001`).
    book_id = safe_ident if (src.prefix and safe_ident.startswith(src.prefix)) else f"{src.prefix}{safe_ident}"
    c = acquisition.Candidate(
        book_id=book_id,
        title=b.title,
        authors=b.authors,
        language=b.language or "",
        set=set_name,
        source=key,
        ref=f"{key}:{b.ident}",
        published=b.published,
        origin=b.origin,
        text=b.text,
        sha1=hashlib.sha1(b.text.encode("utf-8")).hexdigest(),
    )
    if authority:
        _resolve_dates(c)
    already_known = (book_id in known_ids) if known_ids is not None else (manifest.get(book_id) is not None)
    if already_known:
        rec["counts"]["known"] += 1
        acquisition._append_log(acquisition._entry(c, "known", None, rec["id"], "gather"))
        return
    v = acquisition.admit(c, ("before fetch",))
    if not v.admitted:
        _refused(c, v, rec, log)
        return
    if dry_run:
        rec["counts"]["would fetch"] += 1
        acquisition._append_log(acquisition._entry(c, "would fetch", v, rec["id"], "gather"))
        return
    try:
        f = base.Fetched(
            title=c.title,
            author=c.authors,
            language=c.language or "en",
            text=c.text or b.text,
            published=c.published,
            origin=c.origin,
        )
        v = acquisition.admit(c)  # every rule again, now with the text
        if not v.admitted:
            _refused(c, v, rec, log)
            return
        book = base.register_text(
            key, book_id, f, set_name=set_name, observe=False, how="thorp gather", known_new=True
        )
        if known_ids is not None:
            known_ids.add(book_id)
    except Exception as e:  # noqa: BLE001  (one bad record must not stop a corpus)
        rec["counts"]["failed"] += 1
        acquisition._append_log(
            acquisition._entry(c, "failed", None, rec["id"], "gather", error=str(e)[:300])
        )
        log(f"  failed   {book_id}: {e}")
        return
    rec["counts"]["admitted"] += 1
    rec["bytes"] += book.bytes
    acquisition.note_edition(book)
    acquisition._append_log(
        acquisition._entry(
            c, "admitted", v, rec["id"], "gather", bytes=book.bytes, title=book.title
        )
    )
    if rec["counts"]["admitted"] % 25 == 0:
        log(f"  {rec['counts']['admitted']} admitted, {rec['bytes'] / 1e6:.1f} MB")


def _refused(c: acquisition.Candidate, v, rec: dict, log) -> None:
    """Record a refusal; don't print one line a book in a corpus of thousands."""
    acquisition._refuse(c, v, rec, lambda *a: None)
    if rec["counts"]["refused"] % 250 == 0:
        log(f"  {rec['counts']['refused']} refused so far ({rec['counts']['admitted']} admitted)")


def _resolve_dates(c: acquisition.Candidate) -> None:
    """Fill an undated person's death year from the authority lookup, when the book is not already old
    enough for the undated reading (printed before 1870)."""
    if c.published is not None and c.published < acquisition.UNDATED_PRINTED_BEFORE:
        return
    from nothingup.corpus.sources import authority

    for p in acquisition.persons(c.authors):
        if p.died is None:
            got = authority.lookup(p.name)
            if got:
                c.resolved[p.name] = got
    if c.resolved:
        c.authors = acquisition.with_dates(c.authors, c.resolved)


def export_list(key: str, path: str) -> int:
    """Write the books gathered from `key` as a list a branch can read: rows are `<key>:<identifier>`
    references, so `library._ids` resolves them back to their manifest ids. Returns the rows written."""
    src = bulk.source(key)
    books = [b for b in manifest.all_books() if b.source == key]
    families = {"en": "Germanic", "eng": "Germanic", "la": "Classical", "lat": "Classical", "grc": "Classical", "gre": "Classical", "el": "Classical",
                "ita": "Romance", "fre": "Romance", "fra": "Romance", "spa": "Romance", "por": "Romance",
                "ger": "Germanic", "deu": "Germanic", "dut": "Germanic", "nld": "Germanic"}
    out = paths.resolve(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text"])
        for b in sorted(books, key=lambda x: x.id):
            ident = b.id[len(src.prefix):] if b.id.startswith(src.prefix) else b.id
            w.writerow([b.title, b.author, b.language, families.get(b.language, "Other"), f"{key}:{ident}"])
    return len(books)


def _in_library(source: str, stats: dict[str, dict[str, int]] | None = None) -> dict:
    row = (stats if stats is not None else manifest.source_stats()).get(source) or {"books": 0, "bytes": 0}
    nbytes = int(row["bytes"])
    return {
        "books": int(row["books"]),
        "bytes": nbytes,
        "tokens": int(nbytes / BYTES_PER_TOKEN),
    }


def status() -> list[dict]:
    """Every source in S4's catalogue with what the pipeline can do with it now, and what is already
    in the library (single aggregate query)."""
    adapters = bulk.bulk_sources()
    item_adapters = base._sources()
    stats = manifest.source_stats()
    out = []
    for s in catalog.SOURCES:
        row = dict(s)
        adp = s.get("adapter")
        row["adapter_ready"] = bool(adp and (adp in adapters or adp in item_adapters))
        row["in_library"] = _in_library(s["key"], stats)
        row["wall"] = s.get("wall", "")
        out.append(row)
    return out


def plan(limit: int | None = None) -> list[dict]:
    """For each fetchable source, the catalogue's estimate and the share a pilot of `limit` records
    would sample: records times the mean book's bytes. It is a plan, not a measurement."""
    rows = []
    for s in catalog.SOURCES:
        if s["status"] != "admitted" or not s.get("adapter") or not s.get("books"):
            continue
        books = s.get("books") or 0
        tokens = s.get("tokens") or [0, 0]
        mean_tokens = (sum(tokens) / 2 / books) if books and tokens[0] else None
        rows.append(
            {
                "key": s["key"],
                "name": s["name"],
                "books": books,
                "after_rule_tokens": tokens,
                "sample_records": limit,
                "sample_tokens_est": int(limit * mean_tokens) if limit and mean_tokens else None,
                "how": s["how"],
            }
        )
    return rows


def summary() -> dict:
    """For acquisition's own S1: what the gathers have brought in, by source (single aggregate query)."""
    stats = manifest.source_stats()
    by_source = {
        src: {"books": row["books"], "bytes": row["bytes"]}
        for src, row in stats.items()
        if src not in ("gutenberg", "local")
    }
    return {
        "sources": len(by_source),
        "books": sum(g["books"] for g in by_source.values()),
        "bytes": sum(g["bytes"] for g in by_source.values()),
        "by_source": by_source,
    }


def text_path(book_id: str) -> Path:
    """Where a gathered book's text lives, for a reader that has only its manifest id."""
    b = manifest.get(book_id)
    if b is None:
        raise NotFound(book_id)
    return paths.texts_dir(b.source) / f"{b.id}.txt"
