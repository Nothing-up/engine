"""The book register. This module creates, and is the only writer of, data/manifest.sqlite."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

SCHEMA = """
create table if not exists books (
    id text primary key,
    source text not null,
    title text,
    author text,
    language text,
    family text,
    text text,
    chars integer,
    bytes integer,
    sha1 text,
    fetched_at text,
    "set" text,
    nation text not null default '',
    rights text not null default '',
    sha256 text not null default '',
    filetype text not null default 'text'
);
"""

#: The columns added on 18 November (the corpus chain): a register made before them is altered in place, so an old
#: `manifest.sqlite` carried to a box still opens and still reads.
LATER_COLUMNS = (
    ("nation", "text not null default ''"),
    ("rights", "text not null default ''"),
    ("sha256", "text not null default ''"),
    ("filetype", "text not null default 'text'"),
)


@dataclass
class Book:
    id: str
    source: str
    title: str
    author: str
    language: str
    family: str
    text: str
    chars: int
    bytes: int
    sha1: str
    fetched_at: str
    set: str
    nation: str = ""
    rights: str = ""
    sha256: str = ""
    filetype: str = ""


# Backwards-compatible alias: `Document` is the canonical name in Postgres (`library.documents`).
Document = Book

FILE_TYPES = ("text", "html", "epub", "pdf", "markdown", "jsonl", "csv", "docx", "xml", "other")


def filetype_for(source: str) -> str:
    """What a content's bytes are, read from the source's own name (1 December, Justin: every book says what it is).

    The source names carry the formats' history: FineWeb-Edu pages, Hansard, Wikipedia and Wikisource arrive as HTML;
    Stack-Edu is JSONL; the public-domain libraries (Gutenberg, the British Library, Common Pile) are plain text. The
    intake records the true type when the source knows it better; this is the register's backfill rule and default."""
    s = (source or "").lower()
    if any(t in s for t in ("fineweb", "web", "hansard", "qwn", "robodebt", "wikipedia", "wikisource")):
        return "html"
    if s.startswith("stack"):
        return "jsonl"
    for t in ("epub", "pdf", "markdown"):
        if t in s:
            return t
    return "text"


def _connect(create: bool | None = None) -> sqlite3.Connection:
    """The register's SQLite file. 18 November (the audit's 4.4): this made `data/manifest.sqlite` wherever it was asked
    for it (13 November: an empty one, carried to a box, staged 0 books), so it now opens the file read-only and raises
    when there is none, unless this process is a hired box (`store.aboard()`: the register it carries is the one it reads)
    or it is writing (`create=True`: `upsert`, a test's own register)."""
    store = _protocols.get_hook("store_mod")()

    path = paths.manifest_path()
    if create is None:
        create = store.aboard()
    if not create:
        if not path.exists():
            raise FileNotFoundError(
                f"no SQLite register at {path}: the register is Postgres at home (NOTHINGUP_LIBRARY_PG); the file exists aboard a "
                "hired box (NOTHINGUP_SHIP_LOG), or where a write makes it"
            )
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("pragma journal_mode=wal")
    con.executescript(SCHEMA)
    ensure_columns(con)
    return con


def ensure_columns(con: sqlite3.Connection) -> None:
    """Add the columns a register written before 18 November does not have (LATER_COLUMNS)."""
    have = {r["name"] for r in con.execute("pragma table_info(books)")}
    for name, decl in LATER_COLUMNS:
        if name not in have:
            con.execute(f'alter table books add column "{name}" {decl}')
    con.commit()


def text_sha256(text: str | None) -> str:
    """The SHA-256 of a string's bytes (UTF-8). The record's hash: the manifest has always claimed SHA-256 and only
    ever held a SHA-1 of the file it fetched."""
    if not text:
        return ""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_path(source: str, book_id: str) -> Path:
    """Where a title's bytes are: `data/texts/<source>/<id>.txt`, or the source's own raw file (Gutenberg's).

    The register's `text` column is a label ("original"), not the text: the bytes are on disk, so a hash of the
    register's own row would be a hash of a filename. This is the one rule both the intake and the digest read."""
    if source == "gutenberg" and book_id[2:].isdigit():
        from nothingup.corpus.sources import gutenberg

        return gutenberg.raw_path(int(book_id[2:]))
    return paths.texts_dir(source) / f"{book_id}.txt"


def book_sha256(book: Book) -> str:
    """The SHA-256 of a title's bytes on disk, or `''` when the file is not there (a hole, not a false claim)."""
    import hashlib

    p = text_path(book.source, book.id)
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def upsert(book: Book) -> None:
    """Register a document. At home it is written to the store (`library.documents`, where every reader looks; a store
    that is down raises `store.StoreDown` before anything is written); `charter.stage` exports `manifest.sqlite`
    for hired boxes."""
    if not book.sha256:
        book.sha256 = book_sha256(book)
    if not book.filetype:
        book.filetype = filetype_for(book.source)
    row = asdict(book)
    if _pg():  # the one store: a new book is written where the readers look; the box's copy is made at stage()
        manifest_store, store = _protocols.get_hook("manifest_store_mod")(), _protocols.get_hook("store_mod")()

        with store.session() as s:
            manifest_store.put_book(s, row)
        return
    cols = ", ".join(f'"{k}"' for k in row)
    qs = ", ".join("?" for _ in row)
    updates = ", ".join(f'"{k}"=excluded."{k}"' for k in row if k != "id")
    with _connect(create=True) as con:
        con.execute(
            f"insert into books ({cols}) values ({qs}) on conflict(id) do update set {updates}",
            list(row.values()),
        )


def _pg() -> bool:
    """Whether the store answers for the register: Postgres unconditionally at home;
    a hired box (`NOTHINGUP_SHIP_LOG` or `NOTHINGUP_PAPERS`) reads the `manifest.sqlite` it carries."""
    store = _protocols.get_hook("store_mod")()

    if os.environ.get("NOTHINGUP_PAPERS"):
        return False
    return not store.aboard()


def get(book_id: str) -> Book | None:
    if _pg():
        manifest_store = _protocols.get_hook("manifest_store_mod")()

        row = manifest_store.get_book(book_id)
        return Book(**row) if row else None
    with _connect() as con:
        r = con.execute("select * from books where id=?", (book_id,)).fetchone()
    return Book(**dict(r)) if r else None


def same_text(sha1: str, other_than: str) -> str | None:
    """The id of another book in the register with this text's sha1, or None (intake's duplicate check)."""
    if _pg():
        from sqlalchemy import select

        manifest_store, store = _protocols.get_hook("manifest_store_mod")(), _protocols.get_hook("store_mod")()

        with store.session() as s:
            B = manifest_store.Book
            return s.scalar(select(B.id).where(B.sha1 == sha1, B.id != other_than).limit(1))
    with _connect() as con:
        r = con.execute("select id from books where sha1=? and id<>? limit 1", (sha1, other_than)).fetchone()
    return r["id"] if r else None


def get_many(book_ids: Iterable[str]) -> dict[str, Book]:
    """Many books in one read, chunked (17 November): the shelves page reads the whole library, and one
    session a book turned its build into tens of minutes on 68,000 rows. Books that are not in the
    register are left out — the list's "not fetched yet" rows — where the old per-id `get` said so."""
    ids = list(dict.fromkeys(x for x in book_ids if x))
    out: dict[str, Book] = {}
    if not ids:
        return out
    if _pg():
        from sqlalchemy import select

        manifest_store, store = _protocols.get_hook("manifest_store_mod")(), _protocols.get_hook("store_mod")()

        with store.session() as s:
            for i in range(0, len(ids), 500):
                rows = s.scalars(
                    select(manifest_store.Book).where(manifest_store.Book.id.in_(ids[i : i + 500]))
                ).all()
                for r in rows:
                    out[r.id] = Book(**{c: getattr(r, c if c != "set" else "book_set") for c in manifest_store.BOOK_COLUMNS})
        return out
    # 500 at a time, as Postgres above: SQLite refuses more than 32,766 variables in one query (21 November: the
    # 7m's 50,573 books failed admission on its hired box, where the manifest is SQLite, two minutes after sailing)
    with _connect() as con:
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            qs = ", ".join("?" for _ in part)
            for row in con.execute(f"select * from books where id in ({qs})", part).fetchall():
                d = dict(row)
                out[d["id"]] = Book(**d)
    return out


def ids_by_title(pairs: Iterable[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """The first book id (by id) for each (title, author), both compared lower-cased, reading only the rows whose title
    is asked for. A shelf's rows resolve this way (9 December): the old match loaded the whole register, a million
    rows, and the API's 4 GiB container was killed on the first shelf opened."""
    want = {((t or "").lower(), (a or "").lower()) for t, a in pairs}
    titles = sorted({t for t, _ in want if t})
    out: dict[tuple[str, str], str] = {}
    if not titles:
        return out
    if _pg():
        from sqlalchemy import text

        store = _protocols.get_hook("store_mod")()
        with store.session() as s:
            for i in range(0, len(titles), 500):
                # one index lookup a title (documents_lower_title): with `= any(...)` over dozens of titles the planner
                # chose a 10 s sequential scan of the register
                rows = s.execute(
                    text(
                        "select min(d.id), q.t, lower(coalesce(d.author, '')) from unnest(cast(:t as text[])) q(t)"
                        " cross join lateral (select id, author from library.documents x where lower(x.title) = q.t"
                        " offset 0) d group by 2, 3"
                    ),
                    {"t": titles[i : i + 500]},
                ).all()
                for bid, t, a in rows:
                    if (t, a) in want:
                        out[(t, a)] = bid
        return out
    with _connect() as con:
        for i in range(0, len(titles), 500):
            part = titles[i : i + 500]
            qs = ", ".join("?" for _ in part)
            q = (
                "select min(id) id, lower(title) t, lower(coalesce(author, '')) a from books"
                f" where lower(title) in ({qs}) group by 2, 3"
            )
            for r in con.execute(q, part).fetchall():
                if (r["t"], r["a"]) in want:
                    out[(r["t"], r["a"])] = r["id"]
    return out


def source_ids(source: str) -> set[str]:
    """All registered book ids for one source (avoids N+1 `get()` calls during `gather`)."""
    if _pg():
        manifest_store = _protocols.get_hook("manifest_store_mod")()

        return manifest_store.source_ids(source)
    try:
        with _connect() as con:
            return {r[0] for r in con.execute("select id from books where source=?", (source,))}
    except FileNotFoundError:
        return set()


def source_stats() -> dict[str, dict[str, int]]:
    """Per-source `{books, bytes}` aggregates in a single query (replaces 254× `all_books()` scans)."""
    if _pg():
        manifest_store = _protocols.get_hook("manifest_store_mod")()

        return manifest_store.source_stats()
    try:
        with _connect() as con:
            rows = con.execute("select source, count(*), coalesce(sum(bytes), 0) from books group by source").fetchall()
        return {r[0]: {"books": int(r[1]), "bytes": int(r[2] or 0)} for r in rows}
    except FileNotFoundError:
        return {}


def all_books() -> list[Book]:
    if _pg():
        manifest_store = _protocols.get_hook("manifest_store_mod")()

        return [Book(**row) for row in manifest_store.all_books()]
    with _connect() as con:
        return [Book(**dict(r)) for r in con.execute("select * from books order by id")]
