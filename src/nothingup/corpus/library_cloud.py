"""The Library's texts in the cloud: Parquet (zstd) a source, a row a document, read back one row group at a time.

9 December 2026. Justin asked how the Library's texts get to the cloud in a fast format, so the deployed API can
show the book and the reader pages; until now every text was a `.txt` on the external drive and nowhere else.

Layout, in one container (Azure Blob `library-private`, or any `ObjectStore` root):

    v1/<source>/part-00000.parquet   columns id, source, licence, title, published, sha1, chars, text
    v1/<source>/_index.parquet       id -> key, row_group, row_in_group, sha1 (the backup describes itself)
    v1/<source>/_parts.json          the parts the index points into, with their sizes and sha256

The export is incremental, keyed on document id and sha1 (the Edith session, 9 December: each gather exported after
it lands): a run writes only new and changed documents, into new parts, and takes out of the bytes any document that
has left the register. `export_library_parquet.py --source X` after a gather.

One tier, `private`: every document, the backup of the drive and what the site reads. Until 9 December a second,
`public` tier held only what the site may show; once non-commercial texts were shown too (Justin: "they should still
be shown, it's just that people can only use those sources for research purposes") it differed from this one only by
the unprovenanced and pending-legal-read texts, so it went (Justin, 9 December: "yeah proceed"). What the site may
show is now decided when a text is read, by the register: `rights(doc_id)` says whether it is `readable` (its licence
is `readable_on_site`, and so is its source's unless the source is mixed-licence; never `pending-legal-read` or
`unprovenanced`) and whether it is `research_only` (shown once the visitor confirms research use: `/api/book`,
BookReader.tsx). `site_text(doc_id)` is the site's reader and returns nothing the register does not let it show.

Row groups are small (`ROW_GROUP_BYTES` of text before compression, a document bigger than that alone in its group),
so one document costs one ranged GET of its row group once the file's footer is cached. `library.text_index` (the
migration `p2d3e4f5a6b7`) says where each document is; `text(doc_id)` reads one back, whatever its rights.

Aggregate queries go to DuckDB straight over the files, e.g.

    import duckdb
    duckdb.sql("select source, licence, count(*), sum(chars) from read_parquet('<root>/v1/*/part-*.parquet') "
               "group by all order by 4 desc")

and over Azure with DuckDB's `azure` extension: `read_parquet('az://library-private/v1/*/part-*.parquet')` after
`CREATE SECRET (TYPE azure, CONNECTION_STRING '...')`.

Layer 1 (`nothingup.corpus`): Postgres through the `store_mod` hook; pyarrow imported lazily (the `corpus` group).
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nothingup.kernel import object_store as _object_store
from nothingup.kernel import protocols as _protocols

TIERS = ("private",)  # one tier since 9 December (the module's docstring); `public` is gone
LAYOUT = "v1"
COMMERCIAL_POSTURES = ("commercial_clean", "commercial_attributed")
ROW_GROUP_BYTES = 4 << 20  # text bytes before compression; ~1 MB a group after zstd
PART_BYTES = 2 << 30  # text bytes a file before the next part
ZSTD_LEVEL = 9
COLUMNS = ("id", "source", "licence", "title", "published", "sha1", "chars", "text")
#: where each tier lives; unset, a document's file is read from the store_uri recorded when it was uploaded
TIER_ENV = {"private": "NOTHINGUP_LIBRARY_PRIVATE"}


def _schema():
    import pyarrow as pa

    return pa.schema([
        ("id", pa.string()), ("source", pa.string()), ("licence", pa.string()), ("title", pa.string()),
        ("published", pa.int32()), ("sha1", pa.string()), ("chars", pa.int64()), ("text", pa.large_string()),
    ])  # fmt: skip


def _store_mod():
    return _protocols.get_hook("store_mod")()


# ------------------------------------------------------------------------------------------------ which documents


# the two answers of a document's rights, as SQL over `d` (the document), `l` (its licence), `s` (its source) and `sl`
# (the source's licence): may the site show it, and is it for research use only (shown, but not commercial)
_READABLE = """(coalesce(l.readable_on_site, false)
        and coalesce(s.licence_id, '') <> 'pending-legal-read'
        and (coalesce(s.is_mixed_licence, false) or s.licence_id is null or coalesce(sl.readable_on_site, false)))"""
_COMMERCIAL = """(l.posture = any(:postures)
        and (coalesce(s.is_mixed_licence, false) or s.licence_id is null or sl.posture = any(:postures)))"""
_JOINS = """from library.documents d
left join library.licences l on l.id = d.licence_id
left join library.sources s on s.id = d.source
left join library.licences sl on sl.id = s.licence_id"""

_DOCS_SQL = f"""
select d.id, d.source, d.licence_id as licence, d.title, m.published_year as published, d.sha1, d.sha256, d.chars,
       {_READABLE} as readable
{_JOINS}
left join library.document_metadata m on m.document_id = d.id
where d.source = :source
order by d.id
"""

_RIGHTS_SQL = f"""
select d.id, d.licence_id as licence, l.reader_label, l.url, {_READABLE} as readable,
       ({_READABLE} and not coalesce({_COMMERCIAL}, false)) as research_only
{_JOINS}
where d.id = :id
"""


def documents(source: str) -> list[dict[str, Any]]:
    """The register's documents of `source`, each with `readable`: whether the site may show it."""
    from sqlalchemy import text as sql

    with _store_mod().session() as s:
        rows = s.execute(sql(_DOCS_SQL), {"source": source}).mappings().all()
    return [dict(r) for r in rows]


def rights(doc_id: str) -> dict[str, Any] | None:
    """What the register says the site may do with one document: `readable` (it may be shown) and `research_only` (shown only to a visitor who says they read it for research: its licence, or its
    source's, is not commercial), with the licence's id, reader label and url. None when the register has no such
    document."""
    from sqlalchemy import text as sql

    with _store_mod().session() as s:
        row = s.execute(sql(_RIGHTS_SQL), {"id": doc_id, "postures": list(COMMERCIAL_POSTURES)}).mappings().first()
    return dict(row) if row else None


def in_tier(doc: dict[str, Any], tier: str) -> bool:
    if tier not in TIERS:
        raise ValueError(f"tier is one of {TIERS}, not {tier!r}")
    return True  # the one tier holds every document


# ------------------------------------------------------------------------------------------------ writing


@dataclass
class FileRecord:
    tier: str
    key: str
    source: str
    local: Path
    rows: int = 0
    row_groups: int = 0
    text_bytes: int = 0
    file_bytes: int = 0
    sha256: str = ""
    zstd_level: int = ZSTD_LEVEL

    def as_json(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("key", "rows", "row_groups", "text_bytes", "file_bytes", "sha256", "zstd_level")}


@dataclass
class Export:
    """One run of one source in one tier. `parts` are every part the source's index points into after the run (the
    ones written now are `written`); `index` is the whole index: `(document_id, key, row_group, row_in_group, sha1)`,
    where sha1 is the hash the run keys on (the register's, else the file's)."""

    tier: str
    source: str
    parts: list[FileRecord] = field(default_factory=list)
    written: list[FileRecord] = field(default_factory=list)
    index: list[tuple[str, str, int, int, str]] = field(default_factory=list)
    new: list[str] = field(default_factory=list)  # not exported before
    changed: list[str] = field(default_factory=list)  # exported before with another sha1
    moved: list[str] = field(default_factory=list)  # unchanged, rewritten because their part held a removed document
    removed: list[str] = field(default_factory=list)  # in the tier before, not now (licence moved, or unregistered)
    kept: int = 0  # unchanged, left where they were
    dropped_keys: list[str] = field(default_factory=list)  # parts no longer pointed into: deleted here and in the store
    purge_blocked: list[str] = field(default_factory=list)  # a part that still holds a removed document (see export)
    missing: list[str] = field(default_factory=list)  # in the register, no file on the drive
    sha1_mismatch: list[str] = field(default_factory=list)  # the file is not the register's (sha1 nor sha256)
    not_utf8: list[str] = field(default_factory=list)
    skipped_licence: int = 0  # kept out of the tier by licence (none, since the one tier holds everything)
    seconds: float = 0.0

    @property
    def text_bytes(self) -> int:
        return sum(f.text_bytes for f in self.written)

    @property
    def file_bytes(self) -> int:
        return sum(f.file_bytes for f in self.written)

    @property
    def index_key(self) -> str:
        return f"{LAYOUT}/{self.source}/_index.parquet"

    @property
    def parts_key(self) -> str:
        return f"{LAYOUT}/{self.source}/_parts.json"


def matches_register(raw: bytes, doc: dict[str, Any]) -> bool:
    """Whether the file's bytes are the register's: its `sha1`, or its `sha256` (Gutenberg's `sha1` is of the
    stripped text, its `sha256` of the raw file this keeps). A row with neither hash passes."""
    if not doc.get("sha1") and not doc.get("sha256"):
        return True
    return hashlib.sha1(raw).hexdigest() == doc.get("sha1") or hashlib.sha256(raw).hexdigest() == doc.get("sha256")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prior(out_dir: Path, tier: str, source: str, root: Path) -> tuple[dict[str, tuple[str, int, int, str]], dict[str, FileRecord]]:
    """What an earlier run left in `out_dir`: the index by document and the parts by key; empty when there was none
    (or it predates the sha1 column, so the source is written afresh)."""
    import json

    import pyarrow.parquet as pq

    idx_p, parts_p = out_dir / "_index.parquet", out_dir / "_parts.json"
    if not idx_p.exists() or not parts_p.exists():
        return {}, {}
    t = pq.read_table(idx_p)
    if "sha1" not in t.column_names:
        return {}, {}
    index = {r["id"]: (r["key"], r["row_group"], r["row_in_group"], r["sha1"]) for r in t.to_pylist()}
    parts = {}
    for p in json.loads(parts_p.read_text(encoding="utf-8")):
        parts[p["key"]] = FileRecord(tier=tier, source=source, local=root / tier / p["key"], **p)
    return index, parts


def export_source(
    source: str,
    tier: str,
    out_root: Path,
    *,
    docs: list[dict[str, Any]] | None = None,
    texts_root: Path | None = None,
    row_group_bytes: int = ROW_GROUP_BYTES,
    part_bytes: int = PART_BYTES,
    zstd_level: int = ZSTD_LEVEL,
    full: bool = False,
    log=print,
) -> Export:
    """Bring `<out_root>/<tier>/v1/<source>/` up to the register: incremental, keyed on document id and sha1.

    A document already exported with the same sha1 is left where it is. A new or changed one goes into new parts,
    `part-NNNNN.parquet` numbered after the last (a key is never reused, so a cached footer is never wrong). A
    document no longer in the tier (it left the register) is taken out of the bytes, not only the index: every part
    that held one is written again from the drive without it and then dropped, so the container never keeps a text
    the register no longer holds. `_index.parquet` and `_parts.json` beside the parts are the
    whole state. `full` writes the source afresh. Reads each document where `manifest.text_path` says it is
    (Gutenberg's raw files included), or `<texts_root>/<id>.txt` when `texts_root` is given."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from nothingup.corpus import manifest as _manifest

    t0 = time.monotonic()
    docs = documents(source) if docs is None else docs
    root = Path(out_root)
    out_dir = root / tier / LAYOUT / source
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = Export(tier=tier, source=source)

    def _path(doc_id: str) -> Path:
        return Path(texts_root) / f"{doc_id}.txt" if texts_root else _manifest.text_path(source, doc_id)

    prior, prior_parts = ({}, {}) if full else _prior(out_dir, tier, source, root)
    if full:
        on_disk = sorted(out_dir.glob("part-*.parquet"))
        prior_parts = {f"{LAYOUT}/{source}/{p.name}": FileRecord(tier, f"{LAYOUT}/{source}/{p.name}", source, p) for p in on_disk}
    want = []
    for d in docs:
        if in_tier(d, tier):
            want.append(d)
        else:
            ex.skipped_licence += 1
    want_ids = {d["id"] for d in want}
    ex.removed = sorted(i for i in prior if i not in want_ids)
    tainted = {prior[i][0] for i in ex.removed}  # parts that hold a removed document: written again without it

    final: dict[str, tuple[str, int, int, str]] = {}
    todo: list[tuple[dict[str, Any], bytes, str, str]] = []  # (doc, raw, key sha1, why)
    for d in want:
        was = prior.get(d["id"])
        raw: bytes | None = None
        key_sha = d.get("sha1") or ""
        if not key_sha:  # no register hash: the file's
            try:
                raw = _path(d["id"]).read_bytes()
            except FileNotFoundError:
                if was:  # still exported, and nothing here to say it changed
                    final[d["id"]] = was
                    ex.kept += 1
                else:
                    ex.missing.append(d["id"])
                continue
            key_sha = hashlib.sha1(raw).hexdigest()
        if was and was[3] == key_sha and was[0] not in tainted:
            final[d["id"]] = was
            ex.kept += 1
            continue
        why = "moved" if was and was[3] == key_sha else "changed" if was else "new"
        if raw is None:
            try:
                raw = _path(d["id"]).read_bytes()
            except FileNotFoundError:
                if was and why == "moved":  # cannot be written again: its part stays, removed document and all
                    final[d["id"]] = was
                    ex.purge_blocked.append(was[0])
                    ex.kept += 1
                else:
                    ex.missing.append(d["id"])
                    if was:
                        final[d["id"]] = was  # the old version stays readable until the file is back
                        ex.kept += 1
                continue
        todo.append((d, raw, key_sha, why))

    schema = _schema()
    nums = [int(k.rsplit("-", 1)[1].split(".")[0]) for k in prior_parts]
    nums += [int(p.stem.rsplit("-", 1)[1]) for p in out_dir.glob("part-*.parquet")]
    next_num = max(nums, default=-1) + 1
    writer: Any = None
    cur: FileRecord | None = None
    buf: dict[str, list] = {c: [] for c in COLUMNS}
    buf_keys: list[str] = []
    buf_bytes = 0

    def _open() -> None:
        nonlocal writer, cur, next_num
        key = f"{LAYOUT}/{source}/part-{next_num:05d}.parquet"
        next_num += 1
        cur = FileRecord(tier=tier, key=key, source=source, local=root / tier / key, zstd_level=zstd_level)
        writer = pq.ParquetWriter(
            cur.local, schema, compression="zstd", compression_level=zstd_level,
            use_dictionary=["source", "licence"], write_statistics=["id", "source", "licence", "published", "chars"],
        )  # fmt: skip
        ex.written.append(cur)

    def _flush() -> None:
        nonlocal buf, buf_bytes, buf_keys
        if not buf["id"]:
            return
        if writer is None:
            _open()
        assert cur is not None
        n = len(buf["id"])
        writer.write_table(pa.table(buf, schema=schema), row_group_size=n)
        for i, (doc_id, ks) in enumerate(zip(buf["id"], buf_keys, strict=True)):
            final[doc_id] = (cur.key, cur.row_groups, i, ks)
        cur.rows += n
        cur.row_groups += 1
        cur.text_bytes += buf_bytes
        buf, buf_keys, buf_bytes = {c: [] for c in COLUMNS}, [], 0

    def _close() -> None:
        nonlocal writer, cur
        _flush()
        if writer is not None and cur is not None:
            writer.close()
            cur.file_bytes = cur.local.stat().st_size
            cur.sha256 = _sha256(cur.local)
        writer, cur = None, None

    for d, raw, key_sha, why in todo:
        getattr(ex, why).append(d["id"])
        sha1 = hashlib.sha1(raw).hexdigest()
        if not matches_register(raw, d):
            ex.sha1_mismatch.append(d["id"])
        try:
            body = raw.decode("utf-8")
        except UnicodeDecodeError:
            ex.not_utf8.append(d["id"])
            body = raw.decode("utf-8", errors="replace")
        if buf_bytes and buf_bytes + len(raw) > row_group_bytes:
            _flush()
        if cur is not None and cur.text_bytes + buf_bytes + len(raw) > part_bytes:
            _close()
        for c, v in (("id", d["id"]), ("source", source), ("licence", d.get("licence")), ("title", d.get("title")),
                     ("published", d.get("published")), ("sha1", sha1), ("chars", len(body)), ("text", body)):  # fmt: skip
            buf[c].append(v)
        buf_keys.append(key_sha)
        buf_bytes += len(raw)
    _close()

    used = {v[0] for v in final.values()}
    ex.parts = [*(p for k, p in sorted(prior_parts.items()) if k in used), *ex.written]
    ex.dropped_keys = sorted(k for k in prior_parts if k not in used)
    ex.purge_blocked = sorted(set(ex.purge_blocked))
    for k in ex.dropped_keys:
        (root / tier / k).unlink(missing_ok=True)
    ex.index = sorted((i, *v) for i, v in final.items())

    # the state, beside the parts: the backup describes itself, so Postgres can be rebuilt from the bucket
    idx = pa.table({
        "id": [r[0] for r in ex.index], "key": [r[1] for r in ex.index],
        "row_group": pa.array([r[2] for r in ex.index], pa.int32()),
        "row_in_group": pa.array([r[3] for r in ex.index], pa.int32()),
        "sha1": [r[4] for r in ex.index],
    })  # fmt: skip
    pq.write_table(idx, out_dir / "_index.parquet", compression="zstd")
    (out_dir / "_parts.json").write_text(json.dumps([p.as_json() for p in ex.parts], indent=1) + "\n", encoding="utf-8")
    ex.seconds = time.monotonic() - t0
    log(f"{tier}/{source}: {len(ex.new)} new, {len(ex.changed)} changed, {len(ex.moved)} moved, {ex.kept} kept, "
        f"{len(ex.removed)} removed; wrote {ex.text_bytes / 1e6:.1f} MB text -> {ex.file_bytes / 1e6:.1f} MB in "
        f"{len(ex.written)} part(s), dropped {len(ex.dropped_keys)} ({ex.seconds:.1f}s); {ex.skipped_licence} kept out "
        f"by licence, {len(ex.missing)} missing, {len(ex.sha1_mismatch)} hash mismatches"
        + (f"; PURGE BLOCKED in {ex.purge_blocked}" if ex.purge_blocked else ""))  # fmt: skip
    return ex


# ------------------------------------------------------------------------------------------------ upload + index


def _remote_size(store: _object_store.ObjectStore, key: str) -> int | None:
    try:
        return store.size(key)
    except Exception:  # noqa: BLE001 - absent (each backend raises its own)
        return None


def _upload_retrying(store: _object_store.ObjectStore, local: Path, key: str, *, tries: int = 4, log=print) -> None:
    """One upload, again after a dropped connection: the Mac's uplink (about 3.4 MB/s, 9 December) times out when
    several large parts go at once."""
    for attempt in range(tries):
        try:
            store.upload_file(local, key)
            return
        except Exception as e:  # noqa: BLE001 - each backend raises its own transport errors
            if attempt + 1 >= tries:
                raise
            log(f"  {key}: {type(e).__name__}, again in {5 * 2**attempt}s")
            time.sleep(5 * 2**attempt)


def upload(ex: Export, store: _object_store.ObjectStore, out_root: Path, *, workers: int = 2, log=print) -> dict[str, Any]:
    """Upload what the store lacks of the source's parts (those written now, and any an earlier, local-only run
    left), then `_parts.json` and `_index.parquet`, each retried after a dropped connection; the state files go
    last, so the bucket never describes a part it does not hold. Returns what went and how long it took."""
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.monotonic()
    pairs = [(p.local, p.key) for p in ex.parts if p in ex.written or _remote_size(store, p.key) != p.file_bytes]
    sent = sum(Path(local).stat().st_size for local, _ in pairs)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(lambda pk: _upload_retrying(store, pk[0], pk[1], log=log), pairs))
    root = Path(out_root) / ex.tier
    for key in (ex.parts_key, ex.index_key):
        _upload_retrying(store, root / key, key, log=log)
    return {"parts": len(pairs), "bytes": sent, "seconds": time.monotonic() - t0}


def prune(ex: Export, store: _object_store.ObjectStore) -> None:
    """Delete the parts the source no longer points into from the store. Run after `record`, so no reader is sent to
    a part that is gone."""
    if ex.dropped_keys:
        store.delete_keys(ex.dropped_keys)


def record(ex: Export, *, store_uri: str = "", uploaded: bool = False) -> None:
    """Make `library.text_files` / `library.text_index` say what the export's state says for this source and tier,
    in one transaction: a reader sees the source's old rows or its new ones, never a mix."""
    from sqlalchemy import text as sql

    keys = [p.key for p in ex.parts]
    with _store_mod().session() as s:
        for f in ex.parts:
            s.execute(sql("""
                insert into library.text_files (tier, key, source, store_uri, rows, row_groups, text_bytes, file_bytes,
                                                sha256, zstd_level, written_at, uploaded_at)
                values (:tier, :key, :source, :store_uri, :rows, :row_groups, :text_bytes, :file_bytes, :sha256,
                        :zstd_level, now(), case when :uploaded then now() end)
                on conflict (tier, key) do update set
                    store_uri = case when excluded.store_uri <> '' then excluded.store_uri else text_files.store_uri end,
                    uploaded_at = coalesce(excluded.uploaded_at, text_files.uploaded_at)
                """), {"tier": f.tier, "key": f.key, "source": f.source, "store_uri": store_uri, "rows": f.rows,
                       "row_groups": f.row_groups, "text_bytes": f.text_bytes, "file_bytes": f.file_bytes,
                       "sha256": f.sha256, "zstd_level": f.zstd_level, "uploaded": uploaded})  # fmt: skip
        rows = [{"d": d, "t": ex.tier, "k": k, "g": g, "r": r, "h": h} for d, k, g, r, h in ex.index]
        for i in range(0, len(rows), 5000):
            s.execute(sql("""
                insert into library.text_index (document_id, tier, key, row_group, row_in_group, sha1)
                values (:d, :t, :k, :g, :r, :h)
                on conflict (document_id, tier) do update set key = excluded.key, row_group = excluded.row_group,
                    row_in_group = excluded.row_in_group, sha1 = excluded.sha1
                """), rows[i : i + 5000])  # fmt: skip
        # what this source's index no longer holds, and the parts nothing points into (their index rows cascade)
        s.execute(sql("""
            delete from library.text_index i using library.text_files f
            where f.tier = i.tier and f.key = i.key and f.tier = :tier and f.source = :source
              and i.document_id <> all(:ids)
            """), {"tier": ex.tier, "source": ex.source, "ids": [r[0] for r in ex.index]})  # fmt: skip
        s.execute(sql("delete from library.text_files where tier = :tier and source = :source and key <> all(:keys)"),
                  {"tier": ex.tier, "source": ex.source, "keys": keys})  # fmt: skip


# ------------------------------------------------------------------------------------------------ reading


@dataclass(frozen=True)
class Location:
    tier: str
    key: str
    row_group: int
    row_in_group: int
    store_uri: str = ""


def locate(doc_id: str, tier: str = "private") -> Location | None:
    """Where `doc_id` is in `tier`, from `library.text_index`; None when it is not there."""
    from sqlalchemy import text as sql

    with _store_mod().session() as s:
        r = s.execute(sql("""
            select i.tier, i.key, i.row_group, i.row_in_group, f.store_uri
            from library.text_index i join library.text_files f on f.tier = i.tier and f.key = i.key
            where i.document_id = :d and i.tier = :t
            """), {"d": doc_id, "t": tier}).mappings().first()  # fmt: skip
    return Location(**r) if r else None


_STORES: dict[str, _object_store.ObjectStore] = {}
_FOOTERS: OrderedDict[tuple[str, str], tuple[int, Any]] = OrderedDict()
_FOOTERS_MAX = 512
_LOCK = threading.Lock()


def tier_store(tier: str, fallback_uri: str = "") -> _object_store.ObjectStore:
    env_key = TIER_ENV[tier]
    legacy_key = env_key.replace("NOTHINGUP_", "THORP_", 1)
    uri = (os.environ.get(env_key) or os.environ.get(legacy_key) or "").strip() or fallback_uri
    if not uri:
        raise RuntimeError(f"no store for the {tier} tier: set {env_key} (e.g. az://library-{tier})")
    with _LOCK:
        st = _STORES.get(uri)
        if st is None:
            st = _object_store.open_store(uri)
            assert st is not None
            _STORES[uri] = st
        return st


class _RangeFile(io.RawIOBase):
    """A read-only, seekable view of one object that reads by ranged GETs; `prefetch` holds one span in memory so a
    whole row group comes in one request."""

    def __init__(self, store: _object_store.ObjectStore, key: str, size: int):
        self.store, self.key, self._size, self._pos = store, key, size, 0
        self._buf_start, self._buf = 0, b""
        self.requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def prefetch(self, start: int, length: int) -> None:
        self._buf_start, self._buf = start, self.store.read_range(self.key, start, length)
        self.requests += 1

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self._size - self._pos
        n = max(0, min(n, self._size - self._pos))
        lo, hi = self._buf_start, self._buf_start + len(self._buf)
        if lo <= self._pos and self._pos + n <= hi:
            out = self._buf[self._pos - lo : self._pos - lo + n]
        else:
            out = self.store.read_range(self.key, self._pos, n)
            self.requests += 1
        self._pos += len(out)
        return out

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _footer(store: _object_store.ObjectStore, key: str) -> tuple[int, Any]:
    """(size, FileMetaData) of one file, cached: the footer is read once a process."""
    import pyarrow.parquet as pq

    ck = (store.uri, key)
    with _LOCK:
        got = _FOOTERS.get(ck)
        if got is not None:
            _FOOTERS.move_to_end(ck)
            return got
    size = store.size(key)
    f = _RangeFile(store, key, size)
    tail = min(size, 256 << 10)  # the footer is usually well inside the last 256 KB: one GET
    f.prefetch(size - tail, tail)
    md = pq.ParquetFile(f).metadata
    with _LOCK:
        _FOOTERS[ck] = (size, md)
        while len(_FOOTERS) > _FOOTERS_MAX:
            _FOOTERS.popitem(last=False)
    return size, md


def _row_group_span(md: Any, rg: int, columns: tuple[str, ...]) -> tuple[int, int]:
    g = md.row_group(rg)
    lo, hi = None, 0
    for c in range(g.num_columns):
        col = g.column(c)
        if col.path_in_schema not in columns:
            continue
        start = col.dictionary_page_offset if col.has_dictionary_page and col.dictionary_page_offset else col.data_page_offset
        lo = start if lo is None else min(lo, start)
        hi = max(hi, start + col.total_compressed_size)
    assert lo is not None
    return lo, hi - lo


def read_at(loc: Location, doc_id: str | None = None, *, store: _object_store.ObjectStore | None = None) -> dict:
    """The row at `loc`: `{"id", "sha1", "text"}`, fetched with one ranged GET of its row group's columns once the
    file's footer is cached. Checks the row's id against `doc_id` when given."""
    import pyarrow.parquet as pq

    store = store or tier_store(loc.tier, loc.store_uri)
    size, md = _footer(store, loc.key)
    cols = ("id", "sha1", "text")
    f = _RangeFile(store, loc.key, size)
    f.prefetch(*_row_group_span(md, loc.row_group, cols))
    t = pq.ParquetFile(f, metadata=md).read_row_group(loc.row_group, columns=list(cols))
    row = {c: t.column(c)[loc.row_in_group].as_py() for c in cols}
    if doc_id is not None and row["id"] != doc_id:
        raise LookupError(f"{loc.tier}/{loc.key} row group {loc.row_group} row {loc.row_in_group} holds "
                          f"{row['id']!r}, not {doc_id!r}: the index is stale")  # fmt: skip
    return row


def text(doc_id: str, tier: str = "private") -> str | None:
    """The document's text from the cloud copy, or None when it is not exported yet. Whatever its rights: the site
    reads through `site_text`."""
    loc = locate(doc_id, tier)
    if loc is None:
        return None
    return read_at(loc, doc_id)["text"]


def site_text(doc_id: str) -> str | None:
    """The text the site may show: the cloud copy's, but only when the register says the site may show it
    (`rights(doc_id)["readable"]`); None when it may not, or when it is not exported yet. Research-only texts come back
    too: the reader's confirmation is asked before this (`/api/book`)."""
    r = rights(doc_id)
    if not r or not r["readable"]:
        return None
    return text(doc_id)


def manifest(store: _object_store.ObjectStore, source: str) -> dict[str, Location]:
    """A source's `_index.parquet` from the bucket: what `library.text_index` holds, without Postgres."""
    import pyarrow.parquet as pq

    key = f"{LAYOUT}/{source}/_index.parquet"
    raw = store.read_range(key, 0, store.size(key))
    t = pq.read_table(io.BytesIO(raw)).to_pylist()
    return {r["id"]: Location(tier="", key=r["key"], row_group=r["row_group"], row_in_group=r["row_in_group"])
            for r in t}  # fmt: skip
