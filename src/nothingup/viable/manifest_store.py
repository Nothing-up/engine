"""The book register in Postgres (schema `s1`): `books`, copied from `data/manifest.sqlite`.

This is the library half of the "one store" (DECISIONS.md, "One store: Postgres, by the viable system",
phase 2: *the library*). At home Postgres is the register: `thorp/manifest.py` reads and writes it here. The
SQLite file (`manifest.sqlite`) is what a hired box is sent, exported from these rows (`export_sqlite`); the
backfill below copies the pre-cut-over register, with a count check.

- **The table mirrors the SQLite schema** (`books`: id, source, title, author, language, family, text,
  chars, bytes, sha1, fetched_at, "set"). SQLAlchemy calls the `set` column `book_set`, as the ledger's
  evals do (`eval_set`).
- **The readers are over.** `thorp/manifest.py` answers from this table; the SQLite file is read only on a box.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    delete,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Mapped, mapped_column

from nothingup.corpus import licences as _licences
from nothingup.viable.s3_control.models import Base

SCHEMA = "library"

# the SQLite books columns, in their own order (thorp/manifest.py), so a row copies field for field
BOOK_COLUMNS = ("id", "source", "title", "author", "language", "family", "text", "chars", "bytes", "sha1", "fetched_at", "set",
                "nation", "rights", "sha256", "filetype")
DOCUMENT_EXTRA_COLUMNS = ("licence_id", "wing", "collection", "storage_uri", "is_held_out")


def _book_values(r: dict) -> dict:
    """A documents row keyed by the model's attributes: the SQLite column `set` is the attribute `book_set`."""
    lic_id = r.get("licence_id") or _licences.normalise_licence_id(r.get("rights"), r.get("source"))
    wing = r.get("wing") or _licences.wing_for_source(r.get("source"))
    return {
        "id": r["id"],
        "source": r["source"],
        "title": r["title"],
        "author": r["author"],
        "language": r["language"],
        "family": r["family"],
        "text": r["text"],
        "chars": r["chars"],
        "bytes": r["bytes"],
        "sha1": r["sha1"],
        "fetched_at": r["fetched_at"],
        "book_set": r["set"],
        "nation": r.get("nation") or "",
        "rights": r.get("rights") or "",
        "sha256": r.get("sha256") or "",
        "filetype": r.get("filetype") or "",
        "licence_id": lic_id,
        "wing": wing,
        "collection": r.get("collection"),
        "storage_uri": r.get("storage_uri") or "",
        "is_held_out": bool(r.get("is_held_out") or False),
    }


class Licence(Base):
    """One canonical licence row in `library.licences`, with its legal flags and nuances."""

    __tablename__ = "licences"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    spdx: Mapped[str | None] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    short_label: Mapped[str] = mapped_column(Text, nullable=False)
    reader_label: Mapped[str] = mapped_column(Text, nullable=False)
    commercial_allowed: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    requires_attribution: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="true", default=True)
    share_alike: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    no_derivatives: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    kindle_redistributable: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    readable_on_site: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="true", default=True)
    posture: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    nuances: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")


class LicenceGroup(Base):
    """A named licence grouping (`commercial`, `commercial_clean`, `research`) in `library.licence_groups`."""

    __tablename__ = "licence_groups"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    badge: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    commercial_allowed: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    description: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")


class LicenceGroupMember(Base):
    """Many-to-many membership (`library.licence_group_members`) from licence groups to constituent licences."""

    __tablename__ = "licence_group_members"
    __table_args__ = (Index("licence_group_members_licence_idx", "licence_id"), {"schema": SCHEMA})

    group_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.licence_groups.id", ondelete="CASCADE"), primary_key=True
    )
    licence_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.licences.id", ondelete="CASCADE"), primary_key=True
    )


class Source(Base):
    """Canonical catalogue of Library sources (`library.sources`), unifying source metadata and default licence.

    For single-licence sources (`is_mixed_licence = False`), `licence_id` is the authoritative licence inherited by
    `library.documents` rows via trigger; mixed-licence sources (`is_mixed_licence = True`, e.g. `au-localised`,
    `reasoning-traces`, `archive`) carry per-document `licence_id` values on `library.documents`.
    """

    __tablename__ = "sources"
    __table_args__ = (
        Index("sources_licence_idx", "licence_id"),
        Index("sources_status_idx", "status"),
        Index("sources_wing_idx", "wing"),
        Index("sources_origin_kind_idx", "origin_kind"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    publisher: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    publisher_key: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    licence_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.licences.id"), nullable=False, server_default="unprovenanced", default="unprovenanced"
    )
    is_mixed_licence: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    licence_notes: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    rights_raw: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    wing: Mapped[str | None] = mapped_column(Text)
    nation: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="admitted", default="admitted")
    kind: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    origin_kind: Mapped[str] = mapped_column(Text, nullable=False, server_default="external", default="external")
    teacher_model_id: Mapped[str | None] = mapped_column(Text)
    grader_model_id: Mapped[str | None] = mapped_column(Text)
    teaching_job_id: Mapped[str | None] = mapped_column(Text)
    parent_run_id: Mapped[str | None] = mapped_column(Text)
    adapter: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    holds: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    access: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    after_rule: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    url: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    how: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    unsigned: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)
    created_at: Mapped[object] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[object] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class Document(Base):
    """One document in the Library register (`library.documents`, renamed from `library.books`)."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("documents_source", "source"),
        Index("documents_sha1", "sha1"),
        Index("documents_licence_idx", "licence_id"),
        Index("documents_wing_idx", "wing"),
        Index("documents_held_out_idx", "id", postgresql_where=sa.text("is_held_out")),
        # a shelf's rows matched by title (manifest.ids_by_title; migration s5a6b7c8d9e0)
        Index("documents_lower_title", sa.text("lower(title)")),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    source: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.sources.id", ondelete="RESTRICT"), nullable=False
    )
    title: Mapped[str | None] = mapped_column(Text)
    author: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(Text)
    family: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str | None] = mapped_column(Text)
    chars: Mapped[int | None] = mapped_column(Integer)
    bytes: Mapped[int | None] = mapped_column(Integer)
    sha1: Mapped[str | None] = mapped_column(Text)
    fetched_at: Mapped[str | None] = mapped_column(Text)
    book_set: Mapped[str | None] = mapped_column("set", Text)
    # the corpus chain (18 November): one title's nation, its rights row, and the SHA-256 of its stored bytes
    nation: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    rights: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    sha256: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    # what the content is (1 December): text, html, jsonl, epub, pdf, markdown, ... (manifest.filetype_for)
    filetype: Mapped[str] = mapped_column(Text, nullable=False, server_default="text", default="text")
    # normalised licence & Library placement (6 December)
    licence_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.licences.id"), nullable=False, server_default="unprovenanced", default="unprovenanced"
    )
    wing: Mapped[str | None] = mapped_column(Text)
    collection: Mapped[str | None] = mapped_column(Text)
    storage_uri: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    is_held_out: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", default=False)


# Backwards-compatible alias while callers finish migrating from `Book` to `Document`.
Book = Document


class CorpusVersion(Base):
    """One recorded state of the register (18 November): the digest of every title's canonical line, its shape, and
    how many titles still carry no sha256, nation or rights (the holes a run may not claim over).

    It lives here because it is the register's own arithmetic, and because the test fixtures truncate every table
    this module defines. The digest itself is computed by `thorp/corpus_digest.py`, never by the database."""

    __tablename__ = "corpus_versions"
    __table_args__ = (Index("corpus_versions_recorded", "recorded_at"), {"schema": SCHEMA})

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    digest: Mapped[str] = mapped_column(Text, nullable=False)
    rows: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    holes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    note: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    manifest_path: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    recorded_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DocumentMetadata(Base):
    """Per-document publication date, vocabulary, and content-type metadata (`library.document_metadata`)."""

    __tablename__ = "document_metadata"
    __table_args__ = {"schema": SCHEMA}

    document_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.documents.id", ondelete="CASCADE"), primary_key=True
    )
    published_year: Mapped[int | None] = mapped_column(Integer)
    date_precision: Mapped[str | None] = mapped_column(Text, default="unknown", server_default="unknown")
    date_source: Mapped[str | None] = mapped_column(Text)
    word_count: Mapped[int | None] = mapped_column(BigInteger)
    vocab_types: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now())
    content_type: Mapped[str | None] = mapped_column(Text, default="other", server_default="other")


class DocumentShard(Base):
    """Links `(document_id, tokeniser_id)` in Postgres to its Hugging Face shard URI (`library.document_shards`)."""

    __tablename__ = "document_shards"
    __table_args__ = (Index("document_shards_tokeniser_idx", "tokeniser_id"), {"schema": SCHEMA})

    document_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.documents.id", ondelete="CASCADE"), primary_key=True
    )
    tokeniser_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.tokenisers.id", ondelete="CASCADE"), primary_key=True
    )
    shard_uri: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_uri: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    token_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    sha256: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    created_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvalDeck(Base):
    """Named held-out evaluation deck (`library.eval_decks`), e.g. `hole-cards-unseen`, `hole-cards-au`."""

    __tablename__ = "eval_decks"
    __table_args__ = (Index("eval_decks_status_idx", "status"), {"schema": SCHEMA})

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="active", default="active")
    language: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    wing: Mapped[str | None] = mapped_column(Text)
    room: Mapped[str | None] = mapped_column(Text)  # the room of its wing (8 December, migration m4b5c6d7e8f9)
    legacy_list_path: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[object] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class EvalDeckDocument(Base):
    """Many-to-many membership (`library.eval_deck_documents`) linking held-out decks to `library.documents`.

    A Postgres trigger keeps `library.documents.is_held_out` synced automatically so training/tokeniser queries
    can guard against contamination with a zero-join `WHERE NOT d.is_held_out` check.
    """

    __tablename__ = "eval_deck_documents"
    __table_args__ = (Index("eval_deck_documents_doc_idx", "document_id"), {"schema": SCHEMA})

    deck_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.eval_decks.id", ondelete="CASCADE"), primary_key=True
    )
    document_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.documents.id", ondelete="RESTRICT"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0", default=0)


class List(Base):
    """One hand-written list (`ships/lists/*.csv`), the shelf a fitout's recipe names."""

    __tablename__ = "lists"
    __table_args__ = ({"schema": SCHEMA})

    path: Mapped[str] = mapped_column(Text, primary_key=True)


class ListResolution(Base):
    """One title of a list, and the book it resolved to (or none): data/resolution.csv and unresolved.csv."""

    __tablename__ = "list_resolutions"
    __table_args__ = (Index("list_resolutions_list", "list"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    list: Mapped[str] = mapped_column(Text, ForeignKey(f"{SCHEMA}.lists.path", ondelete="CASCADE"))
    title: Mapped[str | None] = mapped_column(Text)
    author: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(Text)
    chosen: Mapped[str | None] = mapped_column(Text)  # a manifest book id, or None when unresolved
    how: Mapped[str | None] = mapped_column(Text)
    n_candidates: Mapped[int | None] = mapped_column(Integer)
    candidates: Mapped[str | None] = mapped_column(Text)


class ListRow(Base):
    """One row of a hand-written shelf (`ships/lists/*.csv`): its title, and the book when the list
    names one. The resolutions for the fitout lists live in `list_resolutions`; these are the shelf's
    own rows, so a shelf summary can be a join rather than a CSV read and a title resolver."""

    __tablename__ = "list_rows"
    __table_args__ = (Index("list_rows_list", "list"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    list: Mapped[str] = mapped_column(Text)
    ordinal: Mapped[int] = mapped_column(Integer)
    title: Mapped[str | None] = mapped_column(Text)
    author: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(Text)
    family: Mapped[str | None] = mapped_column(Text)
    book: Mapped[str | None] = mapped_column(Text)  # a manifest book id, when the list names its text


def tables() -> list:
    """The tables this module defines, for the test fixtures' truncate."""
    return [m.local_table for m in Base.registry.mappers if m.class_.__module__ == __name__]


def ensure_source(
    s,
    source_id: str,
    *,
    name: str | None = None,
    licence_id: str | None = None,
    is_mixed_licence: bool = False,
    licence_notes: str = "",
    rights_raw: str = "",
    wing: str | None = None,
    nation: str = "",
    status: str = "admitted",
    kind: str = "",
    origin_kind: str = "external",
    teacher_model_id: str | None = None,
    grader_model_id: str | None = None,
    teaching_job_id: str | None = None,
    parent_run_id: str | None = None,
    publisher: str = "",
    update_existing: bool = False,
) -> None:
    """Ensure `source_id` exists in `library.sources` before inserting a `library.documents` row.

    Existing catalogued rows are left untouched by default (`ON CONFLICT DO NOTHING`); pass `update_existing=True`
    when explicitly registering a teaching, distillation, or pipeline source with authoritative provenance.
    """
    sid = str(source_id or "").strip()
    if not sid:
        return
    eff_lic = licence_id or _licences.normalise_licence_id(rights_raw, sid)
    eff_wing = wing if wing is not None else _licences.wing_for_source(sid)
    stmt = insert(Source).values(
        id=sid,
        name=name or sid,
        publisher=publisher,
        licence_id=eff_lic,
        is_mixed_licence=is_mixed_licence,
        licence_notes=licence_notes,
        rights_raw=rights_raw,
        wing=eff_wing,
        nation=nation or "",
        status=status,
        kind=kind,
        origin_kind=origin_kind,
        teacher_model_id=teacher_model_id,
        grader_model_id=grader_model_id,
        teaching_job_id=teaching_job_id,
        parent_run_id=parent_run_id,
    )
    if update_existing:
        s.execute(
            stmt.on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "name": stmt.excluded.name,
                    "publisher": sa.func.coalesce(sa.func.nullif(stmt.excluded.publisher, ""), Source.publisher),
                    "licence_id": stmt.excluded.licence_id,
                    "is_mixed_licence": stmt.excluded.is_mixed_licence,
                    "licence_notes": sa.func.coalesce(
                        sa.func.nullif(stmt.excluded.licence_notes, ""), Source.licence_notes
                    ),
                    "rights_raw": sa.func.coalesce(sa.func.nullif(stmt.excluded.rights_raw, ""), Source.rights_raw),
                    "wing": sa.func.coalesce(stmt.excluded.wing, Source.wing),
                    "nation": sa.func.coalesce(sa.func.nullif(stmt.excluded.nation, ""), Source.nation),
                    "status": stmt.excluded.status,
                    "kind": sa.func.coalesce(sa.func.nullif(stmt.excluded.kind, ""), Source.kind),
                    "origin_kind": stmt.excluded.origin_kind,
                    "teacher_model_id": sa.func.coalesce(stmt.excluded.teacher_model_id, Source.teacher_model_id),
                    "grader_model_id": sa.func.coalesce(stmt.excluded.grader_model_id, Source.grader_model_id),
                    "teaching_job_id": sa.func.coalesce(stmt.excluded.teaching_job_id, Source.teaching_job_id),
                    "parent_run_id": sa.func.coalesce(stmt.excluded.parent_run_id, Source.parent_run_id),
                    "updated_at": func.now(),
                },
            )
        )
    else:
        s.execute(stmt.on_conflict_do_nothing(index_elements=["id"]))


_ENSURED_SOURCES: set[str] = set()


def put_book(s, book: dict) -> None:
    """Upsert one document (`library.documents`), ensuring its source row exists in `library.sources`."""
    values = _book_values(book)
    src_key = values["source"]
    if src_key not in _ENSURED_SOURCES:
        ensure_source(
            s,
            src_key,
            licence_id=values["licence_id"],
            wing=values["wing"],
            nation=values["nation"],
        )
        _ENSURED_SOURCES.add(src_key)
    stmt = insert(Document).values(**values)
    # stmt.excluded is keyed by column names, so `set` is "set" (not the attribute name `book_set`)
    updates = {c: getattr(stmt.excluded, c) for c in BOOK_COLUMNS if c != "id"}
    for c in ("nation", "rights", "sha256", "filetype"):
        if c in updates:
            updates[c] = sa.func.coalesce(sa.func.nullif(getattr(stmt.excluded, c), ""), getattr(Document, c))
    updates["licence_id"] = sa.case(
        (stmt.excluded.licence_id != "unprovenanced", stmt.excluded.licence_id),
        else_=Document.licence_id,
    )
    updates["wing"] = sa.func.coalesce(stmt.excluded.wing, Document.wing)
    updates["collection"] = sa.func.coalesce(stmt.excluded.collection, Document.collection)
    updates["storage_uri"] = sa.func.coalesce(sa.func.nullif(stmt.excluded.storage_uri, ""), Document.storage_uri)
    s.execute(stmt.on_conflict_do_update(index_elements=["id"], set_=updates))


put_document = put_book


# ---------------------------------------------------------------- the backfill


def _csv_rows(name: str) -> list[dict]:
    """data/<name> as a list of dicts (empty when the file is not there, as in a fresh test data dir)."""
    import csv

    from nothingup.kernel import paths

    p = paths.data_dir() / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if any(v for v in r.values())]


def backfill(only: list[str] | None = None, source: Path | None = None, log=print) -> dict:
    """Copy `data/manifest.sqlite` and the library CSVs into `s1`. Idempotent, read-only.

    The books come from the manifest (the `only` list filters them for tests); the trigram measures, the
    lists and their resolutions come from `data/trigrams.csv`, `data/resolution.csv` and `data/unresolved.csv`
    in full (they are small, and not keyed by the `only` books). Returns per-table counts for the caller to
    check against the files.
    """
    import sqlite3

    from nothingup.kernel import paths
    from nothingup.viable import store

    counts = {"books": 0, "lists": 0, "list_resolutions": 0}

    src = source or paths.manifest_path()
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, check_same_thread=False, timeout=2.0)
    con.row_factory = sqlite3.Row
    if only:
        marks = ",".join("?" * len(only))
        books = [dict(r) for r in con.execute(f"select * from books where id in ({marks})", only)]
    else:
        books = [dict(r) for r in con.execute("select * from books order by id")]
    con.close()

    resolutions = []
    for r in _csv_rows("resolution.csv"):
        resolutions.append({
            "list": r["list"], "title": r.get("title") or None, "author": r.get("author") or None,
            "language": r.get("language") or None,
            "chosen": f"pg{r['chosen']}" if (r.get("chosen") or "").isdigit() else None,
            "how": r.get("how") or None,
            "n_candidates": int(r["n_candidates"]) if (r.get("n_candidates") or "").isdigit() else None,
            "candidates": r.get("candidates") or None,
        })
    # unresolved.csv has no header: list, title, author, language (thorp/sources/gutenberg.py)
    import csv as _csv

    up = paths.data_dir() / "unresolved.csv"
    if up.exists():
        with up.open(encoding="utf-8") as f:
            for row in _csv.reader(f):
                if not any(row):
                    continue
                list_name, title, author, language = (row + ["", "", "", ""])[:4]
                resolutions.append({
                    "list": list_name, "title": title or None, "author": author or None,
                    "language": language or None,
                    "chosen": None, "how": None, "n_candidates": None, "candidates": None,
                })
    lists = sorted({r["list"] for r in resolutions})

    with store.session() as s:
        for r in books:
            put_book(s, r)
        counts["books"] = len(books)
        for p in lists:
            s.execute(insert(List).values(path=p).on_conflict_do_nothing())
        counts["lists"] = len(lists)
        s.execute(delete(ListResolution))
        if resolutions:
            s.execute(insert(ListResolution), resolutions)
        counts["list_resolutions"] = len(resolutions)
    log(f"library: {counts['books']} documents, {counts['lists']} lists, {counts['list_resolutions']} resolutions")
    return counts


def export_sqlite(path: Path, *, empty: bool = False) -> int:
    """Write the box's carried `manifest.sqlite` from the store. The home register is Postgres alone; a hired box
    reads the SQLite copy `charter.stage` carries, so this is the one place the file is made (12 November: the
    local `data/manifest.sqlite` was retired, and `stage()` exports this instead).

    Streams Core tuples in 5,000-row chunks so exporting a large library stays under ~15 MB RAM inside
    containers; pass `empty=True` for megashard voyages with no library-book eval sets."""
    import sqlite3

    from nothingup.corpus import manifest
    from nothingup.viable import store

    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.executescript(manifest.SCHEMA)
        if empty:
            con.commit()
            return 0
        cols = [Book.__table__.c[c] for c in BOOK_COLUMNS]
        insert_sql = (
            f"insert into books ({', '.join(chr(34) + c + chr(34) for c in BOOK_COLUMNS)}) "
            f"values ({', '.join('?' for _ in BOOK_COLUMNS)})"
        )
        total = 0
        batch: list[tuple] = []
        with store.session() as s:
            stmt = select(*cols).order_by(Book.__table__.c["id"]).execution_options(yield_per=5000)
            for row in s.execute(stmt):
                batch.append(tuple(row))
                if len(batch) >= 5000:
                    con.executemany(insert_sql, batch)
                    total += len(batch)
                    batch.clear()
        if batch:
            con.executemany(insert_sql, batch)
            total += len(batch)
        con.commit()
        return total
    finally:
        con.close()


def verify(source: Path | None = None, log=print) -> bool:
    """The manifest's and the CSVs' row counts match `s1`."""
    import sqlite3

    from nothingup.kernel import paths
    from nothingup.viable import store

    src = source or paths.manifest_path()
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, check_same_thread=False, timeout=2.0)
    n_books = con.execute("select count(*) from books").fetchone()[0]
    con.close()

    n_resolved = len(_csv_rows("resolution.csv"))
    # unresolved.csv has no header: one line per unresolved title
    import csv as _csv

    lists: set[str] = {r["list"] for r in _csv_rows("resolution.csv")}
    n_unresolved = 0
    up = paths.data_dir() / "unresolved.csv"
    if up.exists():
        with up.open(encoding="utf-8") as f:
            for row in _csv.reader(f):
                if any(row):
                    n_unresolved += 1
                    lists.add(row[0])
    n_resolutions = n_resolved + n_unresolved
    n_lists = len(lists)

    with store.session() as s:
        got = {
            "books": s.scalar(select(func.count()).select_from(Document)),
            "lists": s.scalar(select(func.count()).select_from(List)),
            "list_resolutions": s.scalar(select(func.count()).select_from(ListResolution)),
        }
    want = {"books": n_books, "lists": n_lists, "list_resolutions": n_resolutions}
    ok = got == want
    log(f"library: {got} vs {want}: {'ok' if ok else 'MISMATCH'}")
    return ok


def _shelf_book(text: str | None) -> str | None:
    """The book a shelf row names: `local:pg10557` is the manifest's `pg10557`; a bare `pg…` is itself."""
    t = (text or "").strip()
    if not t:
        return None
    if ":" in t:
        prefix, rest = t.split(":", 1)
        return rest if prefix in ("local", "gutenberg", "pg") and rest else None
    return t if t.startswith("pg") else None


def backfill_shelves(log=print) -> dict:
    """Copy every hand-written shelf (`ships/lists/*.csv`, `stores/*.csv`) into `library.list_rows`.

    Idempotent: each shelf's rows are replaced. The book id comes from the list's `text` column
    (`local:pg10557`), so the shelf summary is a join to `books` and `library_facts`, with no CSV read
    and no title resolution at read time.
    """
    import csv

    from nothingup.kernel import paths
    from nothingup.viable import store

    ListRow.__table__.create(store.engine(), checkfirst=True)
    base = paths.resolve("lists")
    files = sorted(base.glob("*.csv")) + sorted((base / "stores").glob("*.csv"))
    counts = {"lists": 0, "rows": 0, "resolved": 0}
    with store.session() as s:
        for p in files:
            if p.stat().st_size > 20_000_000:  # a synthetic deck, not a shelf of books
                continue
            rel = "lists/" + str(p.relative_to(base))
            s.execute(delete(ListRow).where(ListRow.list == rel))
            rows: list[ListRow] = []
            with p.open(encoding="utf-8") as f:
                for i, r in enumerate(csv.DictReader(f)):
                    if not any((v or "").strip() for v in r.values()):
                        continue
                    rows.append(ListRow(
                        list=rel, ordinal=i, title=(r.get("title") or None), author=(r.get("author") or None),
                        language=(r.get("language") or None), family=(r.get("family") or None),
                        book=_shelf_book(r.get("text")),
                    ))
            s.add_all(rows)
            counts["lists"] += 1
            counts["rows"] += len(rows)
            counts["resolved"] += sum(1 for r in rows if r.book)
    log(f"shelves: {counts['lists']} lists, {counts['rows']} rows, {counts['resolved']} with a book")
    return counts


# ---------------------------------------------------------------- the readers (for the cut-over)


def get_book(book_id: str) -> dict | None:
    """One document's portable row (the columns `manifest.get` returns), or None."""
    from nothingup.viable import store

    with store.session() as s:
        r = s.get(Document, book_id)
    return {c: getattr(r, c if c != "set" else "book_set") for c in BOOK_COLUMNS} if r else None


def get_document(document_id: str) -> dict | None:
    """One document's full row including `licence_id`, `wing`, `collection`, `storage_uri`, and `is_held_out`."""
    from nothingup.viable import store

    with store.session() as s:
        r = s.get(Document, document_id)
    if r is None:
        return None
    base = {c: getattr(r, c if c != "set" else "book_set") for c in BOOK_COLUMNS}
    for extra in DOCUMENT_EXTRA_COLUMNS:
        base[extra] = getattr(r, extra)
    return base


def source_ids(source: str) -> set[str]:
    """Every document id registered for one source (single indexed query; avoids N+1 `get_book` calls)."""
    from nothingup.viable import store

    with store.session() as s:
        return set(s.scalars(select(Document.id).where(Document.source == source)).all())


def source_stats() -> dict[str, dict[str, int]]:
    """Per-source `{books, bytes}` aggregate in a single GROUP BY query (avoids loading all rows)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.execute(
            select(
                Document.source,
                func.count(Document.id),
                func.coalesce(func.sum(Document.bytes), 0),
            ).group_by(Document.source)
        ).all()
    return {src: {"books": int(cnt), "bytes": int(nbytes or 0)} for src, cnt, nbytes in rows}


def all_books() -> list[dict]:
    """Every document, ordered by id, as `manifest.all_books` returns it."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(select(Document).order_by(Document.id)).all()
    return [{c: getattr(r, c if c != "set" else "book_set") for c in BOOK_COLUMNS} for r in rows]


def all_documents() -> list[dict]:
    """Every document with normalised `licence_id` and `wing` metadata, ordered by id."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(select(Document).order_by(Document.id)).all()
    out = []
    for r in rows:
        item = {c: getattr(r, c if c != "set" else "book_set") for c in BOOK_COLUMNS}
        for extra in DOCUMENT_EXTRA_COLUMNS:
            item[extra] = getattr(r, extra)
        out.append(item)
    return out


def put_document_shard(
    s,
    *,
    document_id: str,
    tokeniser_id: str,
    shard_uri: str,
    chunk_uri: str = "",
    token_count: int = 0,
    byte_size: int = 0,
    sha256: str = "",
) -> None:
    """Upsert one `(document_id, tokeniser_id)` -> HF shard URI link in `library.document_shards`."""
    stmt = insert(DocumentShard).values(
        document_id=document_id,
        tokeniser_id=tokeniser_id,
        shard_uri=shard_uri,
        chunk_uri=chunk_uri,
        token_count=int(token_count),
        byte_size=int(byte_size),
        sha256=sha256,
    )
    s.execute(
        stmt.on_conflict_do_update(
            index_elements=["document_id", "tokeniser_id"],
            set_={
                "shard_uri": stmt.excluded.shard_uri,
                "chunk_uri": stmt.excluded.chunk_uri,
                "token_count": stmt.excluded.token_count,
                "byte_size": stmt.excluded.byte_size,
                "sha256": stmt.excluded.sha256,
            },
        )
    )


def book_measures() -> dict[str, dict]:
    """Deprecated (library.book_measures dropped); returns empty dict for legacy trigrams fallback."""
    return {}


def eval_decks(*, status: str | None = None) -> list[dict]:
    """Return every held-out evaluation deck in `library.eval_decks` with its document count."""
    from sqlalchemy import text

    from nothingup.viable import store

    where = "WHERE d.status = :st" if status else ""
    params = {"st": status} if status else {}
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    f"""
                    SELECT d.id, d.name, d.description, d.status, d.language, d.wing, d.room,
                           d.legacy_list_path, d.created_at,
                           COUNT(ed.document_id)::int AS document_count
                    FROM library.eval_decks d
                    LEFT JOIN library.eval_deck_documents ed ON ed.deck_id = d.id
                    {where}
                    GROUP BY d.id
                    ORDER BY d.id
                    """
                ),
                params,
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


def eval_deck_document_ids(deck_id: str) -> list[str]:
    """Return ordered `library.documents.id` list for one held-out deck (`id` or `legacy_list_path`)."""
    from sqlalchemy import text

    from nothingup.viable import store

    key = str(deck_id or "").strip()
    if not key:
        return []
    stem = key.removeprefix("lists/").removesuffix(".csv")
    with store.session() as s:
        return list(
            s.execute(
                text(
                    """
                    SELECT ed.document_id
                    FROM library.eval_deck_documents ed
                    JOIN library.eval_decks d ON d.id = ed.deck_id
                    WHERE d.id = :stem OR d.id = :key OR d.legacy_list_path = :key
                    ORDER BY ed.ordinal, ed.document_id
                    """
                ),
                {"stem": stem, "key": key},
            )
            .scalars()
            .all()
        )


def upsert_eval_deck(
    s,
    deck_id: str,
    document_ids: list[str],
    *,
    name: str | None = None,
    description: str = "",
    status: str = "active",
    language: str = "",
    wing: str | None = None,
    room: str | None = None,
    legacy_list_path: str | None = None,
    replace_members: bool = False,
) -> int:
    """Create or update a held-out eval deck in `library.eval_decks` and link its `document_ids`.

    The DB trigger on `library.eval_deck_documents` automatically marks linked documents `is_held_out = true`.
    """
    s.execute(
        insert(EvalDeck)
        .values(
            id=deck_id,
            name=name or deck_id,
            description=description,
            status=status,
            language=language,
            wing=wing,
            room=room,
            legacy_list_path=legacy_list_path,
        )
        .on_conflict_do_update(
            index_elements=["id"],
            set_={
                "name": name or deck_id,
                "description": description,
                "status": status,
                "language": language,
                "wing": wing,
                "room": room,
                "legacy_list_path": legacy_list_path,
            },
        )
    )
    if replace_members:
        s.execute(delete(EvalDeckDocument).where(EvalDeckDocument.deck_id == deck_id))
    unique_ids = list(dict.fromkeys(str(d).strip() for d in document_ids if str(d).strip()))
    if not unique_ids:
        return 0
    rows = [{"deck_id": deck_id, "document_id": did, "ordinal": idx} for idx, did in enumerate(unique_ids, 1)]
    stmt = insert(EvalDeckDocument).values(rows)
    s.execute(
        stmt.on_conflict_do_update(
            index_elements=["deck_id", "document_id"],
            set_={"ordinal": stmt.excluded.ordinal},
        )
    )
    return len(rows)


def resolved_lists() -> dict[str, list[str]]:
    """list path -> manifest book ids, combining `library.list_resolutions` and `library.eval_decks`."""
    from sqlalchemy import text

    from nothingup.viable import store

    out: dict[str, list[str]] = {}
    with store.session() as s:
        rows = s.scalars(select(ListResolution).where(ListResolution.chosen.isnot(None)).order_by(ListResolution.id)).all()
        for r in rows:
            out.setdefault(r.list, []).append(r.chosen)
        # Ensure held-out decks backed by `library.eval_decks` are also visible by legacy_list_path
        deck_rows = s.execute(
            text(
                """
                SELECT d.legacy_list_path, ed.document_id
                FROM library.eval_decks d
                JOIN library.eval_deck_documents ed ON ed.deck_id = d.id
                WHERE d.legacy_list_path IS NOT NULL
                ORDER BY d.id, ed.ordinal, ed.document_id
                """
            )
        ).all()
        for lp, did in deck_rows:
            bucket = out.setdefault(lp, [])
            if did not in bucket:
                bucket.append(did)
    return out
