"""The ledger in Postgres (schema `s1`, S1 operations): `runs`, `metrics`, `evals` and `artifacts`.

This is the home side of the "one store" (DECISIONS.md, "One store: Postgres, by the viable system"), cut over
on 12 November. At home Postgres is the ledger: the coordinator's voyages write here and the dashboard reads
here (through `PgLedger`, executing native Postgres SQL via SQLAlchemy `text()`). The SQLite ledger
(`thorp/ledger.py`) is the ship's own log on a hired box (`NOTHINGUP_SHIP_LOG`), folded home when the ship docks
(`viable/s2_coordination/charter.py`); the backfill below copies the pre-cut-over history, with a per-run count check.

- **The tables mirror the SQLite schema**, with one addition: `metrics`, `evals` and `artifacts` each carry an
  `id` (BIGSERIAL). SQLite's readers order by its implicit `rowid` ("the later row at one step stands"), and the
  explicit `id` is that same ordering in Postgres, preserved by copying rows in `rowid` order.
- **The readers are over.** The dashboard and the leaderboard read these tables; `ledger.sqlite` is read only
  on a box.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

from sqlalchemy import (
    REAL,
    BigInteger,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Text,
    case,
    delete,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.orm import Mapped, mapped_column

from nothingup.viable.s3_control.models import Base

SCHEMA = "fleet"

# the SQLite ledger's columns, in its own order (thorp/ledger.py), so a row copies field for field
RUN_COLUMNS = (
    "run_id",
    "name",
    "ship",
    "spec_json",
    "commit",
    "hardware",
    "started",
    "finished",
    "status",
    "tokens_seen",
    "wall_minutes",
    "yard_id",
    "spec_sha",
    "artifact_root",
    "corpus_sha",
    "corpus_version",
    "charter_key",
    "charter_version",
)
EVAL_COLUMNS = ("run_id", "step", "set", "book_id", "ce_nats", "bpb", "tokens", "bytes")


class Run(Base):
    """One voyage's own record (its spec, commit, hardware, status, tokens seen)."""

    __tablename__ = "runs"
    __table_args__ = (
        Index("runs_started", "started"),
        # the indexed spec fields (migration d6q2m4n8o0r3): declared here so autogenerate does not propose
        # dropping them as unmodelled indexes
        Index("runs_spec_preset", "spec_preset", postgresql_ops={"spec_preset": "text_pattern_ops"}),
        Index("runs_spec_sop", "spec_sop", postgresql_ops={"spec_sop": "text_pattern_ops"}),
        Index("runs_spec_chartered", "spec_chartered_size", "spec_chartered_version"),
        Index("runs_charter", "charter_key", "charter_version"),
        Index("runs_ship_base_idx", "ship_base_id"),
        {"schema": SCHEMA},
    )

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str | None] = mapped_column(Text)
    ship: Mapped[str | None] = mapped_column(Text)
    spec_json: Mapped[str | None] = mapped_column(Text)
    # the fields of the spec that readers filter on, extracted and indexed (migration d6q2m4n8o0r3, 24 November
    # 2026 audit): computed by Postgres, never written by put_run. spec_json stays TEXT for the SQLite-dialect
    # readers and the ledger's JSON-string contract.
    spec_preset: Mapped[str | None] = mapped_column(
        Text, Computed("(spec_json::jsonb -> 'model' ->> 'preset')", persisted=True)
    )
    spec_backend: Mapped[str | None] = mapped_column(
        Text, Computed("(spec_json::jsonb -> 'model' ->> 'backend')", persisted=True)
    )
    spec_sop: Mapped[str | None] = mapped_column(
        Text, Computed("(spec_json::jsonb ->> 'sop')", persisted=True)
    )
    spec_vocab: Mapped[str | None] = mapped_column(
        Text, Computed("(spec_json::jsonb -> 'tokeniser' ->> 'vocab')", persisted=True)
    )
    spec_chartered_size: Mapped[str | None] = mapped_column(
        Text, Computed("(spec_json::jsonb -> 'chartered' ->> 'size')", persisted=True)
    )
    spec_chartered_version: Mapped[str | None] = mapped_column(
        Text, Computed("(spec_json::jsonb -> 'chartered' ->> 'version')", persisted=True)
    )
    commit: Mapped[str | None] = mapped_column(Text)
    hardware: Mapped[str | None] = mapped_column(Text)
    started: Mapped[str | None] = mapped_column(Text)
    finished: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    tokens_seen: Mapped[int | None] = mapped_column(BigInteger)
    wall_minutes: Mapped[float | None] = mapped_column(Float)
    # provenance (10 November): who ran it, which spec (the run id is the spec's SHA-1), and a hash over the
    # run's artifacts, so a result can be accepted from a yard that is not this one
    yard_id: Mapped[str | None] = mapped_column(Text)
    spec_sha: Mapped[str | None] = mapped_column(Text)
    artifact_root: Mapped[str | None] = mapped_column(Text)
    # the corpus chain (18 November): the digest of the register the voyage read, and the version it names, so
    # "what it read" is a hash on the run's own row rather than a claim in a paper
    corpus_sha: Mapped[str | None] = mapped_column(Text)
    corpus_version: Mapped[str | None] = mapped_column(Text)
    # the charter binding (1 December): a real foreign key to fleet.charter_versions, not a generated text column.
    # NULL for the pre-charter fleet and the lifecycle hull bases (whose version numbers are not charter versions).
    charter_key: Mapped[str | None] = mapped_column(Text)
    charter_version: Mapped[int | None] = mapped_column(Integer)
    ship_base_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.ship_bases.id", ondelete="SET NULL"), nullable=True
    )
    licence_track: Mapped[str | None] = mapped_column(Text, nullable=True)


class RunStage(Base):
    """One stage of a run's reading (1 December, Justin): the phase, its ordinal, legacy list_path and passes.

    `fleet.run_documents` is the canonical per-document binding (`run_id` -> `library.documents.id`)."""

    __tablename__ = "run_stages"
    __table_args__ = (
        Index("run_stages_list", "list_path"),
        {"schema": SCHEMA},
    )

    run_id: Mapped[str] = mapped_column(Text, ForeignKey(f"{SCHEMA}.runs.run_id", ondelete="CASCADE"), primary_key=True)
    phase: Mapped[str] = mapped_column(Text, primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    purpose: Mapped[str] = mapped_column(Text, nullable=False, server_default="", default="")
    list_path: Mapped[str | None] = mapped_column(Text)
    tokens: Mapped[int | None] = mapped_column(BigInteger)
    passes: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    lr: Mapped[float | None] = mapped_column(Float)


class RunDocument(Base):
    """Direct per-document line item tagged onto a run (`fleet.run_documents` -> `library.documents`)."""

    __tablename__ = "run_documents"
    __table_args__ = (
        Index("run_documents_document_idx", "document_id"),
        Index("run_documents_run_wing_idx", "run_id", "wing"),
        {"schema": SCHEMA},
    )

    run_id: Mapped[str] = mapped_column(Text, ForeignKey(f"{SCHEMA}.runs.run_id", ondelete="CASCADE"), primary_key=True)
    phase: Mapped[str] = mapped_column(Text, server_default="pretraining", default="pretraining", primary_key=True)
    stage_name: Mapped[str] = mapped_column(Text, server_default="main", default="main", primary_key=True)
    document_id: Mapped[str] = mapped_column(
        Text, ForeignKey("library.documents.id", ondelete="RESTRICT"), primary_key=True
    )
    wing: Mapped[str | None] = mapped_column(Text)
    weight: Mapped[float] = mapped_column(Float, nullable=False, server_default="1.0", default=1.0)
    passes: Mapped[float] = mapped_column(Float, nullable=False, server_default="1.0", default=1.0)


class Passport(Base):
    """One voyage's passport (18 November): the document, its hash and the schema that shapes it.

    Modelled here, not only in SQL, because the test fixtures truncate the tables this module defines: a table with
    no model leaked between tests (found by the passport's own first test)."""

    __tablename__ = "passports"
    __table_args__ = (Index("passports_created", "created_at"), {"schema": SCHEMA})

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    schema: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    doc: Mapped[object] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now())
    verified_at: Mapped[object] = mapped_column(DateTime(timezone=True), nullable=True)


class Metric(Base):
    """One named reading at one training step. `id` preserves SQLite's `rowid` order ("later row stands")."""

    __tablename__ = "metrics"
    __table_args__ = (Index("metrics_run", "run_id", "name", "step", "id"), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(Text)
    step: Mapped[int] = mapped_column(BigInteger)
    name: Mapped[str] = mapped_column(Text)
    value: Mapped[float] = mapped_column(Float)
    ts: Mapped[float] = mapped_column(Float)


class Eval(Base):
    """A held-out score at one step. The column is `set` (as in SQLite); the attribute is `eval_set`."""

    __tablename__ = "evals"
    # One reading of one book (or item) of one set at one step (2 December audit: 75,849 duplicate rows): the key
    # also serves every (run_id, step) lookup the old evals_run index did.
    __table_args__ = (Index("evals_reading", "run_id", "step", "set", "book_id", unique=True), {"schema": SCHEMA})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(Text)
    step: Mapped[int] = mapped_column(BigInteger)
    eval_set: Mapped[str] = mapped_column("set", Text)
    book_id: Mapped[str] = mapped_column(Text)
    ce_nats: Mapped[float | None] = mapped_column(Float)
    bpb: Mapped[float | None] = mapped_column(Float)
    tokens: Mapped[int | None] = mapped_column(BigInteger)
    bytes: Mapped[int | None] = mapped_column(BigInteger)


class Artifact(Base):
    """A checkpoint (kind `checkpoint`: a path and sha1) or a reading (every other kind: JSON in `text`)."""

    __tablename__ = "artifacts"
    # One artifact of a kind at a path per step (2 December audit: 923 duplicate rows); a later write replaces it,
    # except `eval_error`, which keeps every error said at that step (`put_artifact_rows`).
    __table_args__ = (
        Index("artifacts_key", "run_id", "kind", "step", "path", unique=True),
        Index("artifacts_kind_run_step", "kind", "run_id", "step"),
        {"schema": SCHEMA},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(Text)
    step: Mapped[int] = mapped_column(BigInteger)
    kind: Mapped[str] = mapped_column(Text)
    path: Mapped[str] = mapped_column(Text, default="", server_default="")
    sha1: Mapped[str] = mapped_column(Text, default="", server_default="")
    text: Mapped[str] = mapped_column(Text, default="", server_default="")


class RunKey(Base):
    """Compact integer surrogate for a `run_id`, used by `fleet.book_losses`."""

    __tablename__ = "run_keys"
    __table_args__ = {"schema": SCHEMA}

    run_pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)


class BookLossKey(Base):
    """Compact integer surrogate for a `book_id`, used by `fleet.book_losses`."""

    __tablename__ = "book_loss_keys"
    __table_args__ = (
        Index("book_loss_keys_book_id_prefix", "book_id", postgresql_ops={"book_id": "text_pattern_ops"}),
        {"schema": SCHEMA},
    )

    book_pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    book_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)


class BookLoss(Base):
    """Compact per-book training loss (`loss/book/<book_id>`): ~64 B/row vs ~328 B/row in `fleet.metrics`."""

    __tablename__ = "book_losses"
    __table_args__ = (Index("book_losses_run_step", "run_pk", "step"), {"schema": SCHEMA})

    run_pk: Mapped[int] = mapped_column(Integer, primary_key=True)
    book_pk: Mapped[int] = mapped_column(Integer, primary_key=True)
    step: Mapped[int] = mapped_column(Integer, primary_key=True)
    loss: Mapped[float] = mapped_column(REAL, nullable=False)


class FoldMark(Base):
    """How far a hired box's ledger has been folded home, per run and table (migration a8v1w4x7y0z3; written by
    s2_coordination.charter.bring_home, 11 November): the leg (`leg_start`), the box's last rowid folded, how many of
    the leg's rows the box held up to it, and a digest of them, so the next fold inserts only what is new."""

    __tablename__ = "s2_fold_marks"
    __table_args__ = {"schema": "metasystem"}

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    tbl: Mapped[str] = mapped_column(Text, primary_key=True)
    leg_start: Mapped[int] = mapped_column(BigInteger)
    last_id: Mapped[int] = mapped_column(BigInteger)
    rows: Mapped[int] = mapped_column(BigInteger)
    digest: Mapped[str] = mapped_column(Text)
    folded_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now())


def tables() -> list:
    """The tables this module defines, for the test fixtures' truncate."""
    return [m.local_table for m in Base.registry.mappers if m.class_.__module__ == __name__]


# ---------------------------------------------------------------- write helpers (bulk, shared by the backfill
# and, in the dual-write phase, the recorder)


def put_run(s, row: dict) -> None:
    """Upsert a runs row: a later call fills only the columns it carries (as SQLite's coalesce-on-conflict)."""
    row = {k: row.get(k) for k in (*RUN_COLUMNS, "ship_base_id", "licence_track")}
    row["spec_sha"] = row.get("spec_sha") or row.get("run_id")
    if not row.get("yard_id"):
        try:
            from nothingup.viable import yard

            row["yard_id"] = yard.current()
        except Exception:  # noqa: BLE001  a box with no yard id still writes its run
            pass
    stmt = insert(Run).values(**row)
    # only overwrite a NULL column, so a second `run(...)` never blanks what the first wrote
    s.execute(
        stmt.on_conflict_do_update(
            index_elements=["run_id"],
            set_={k: func.coalesce(stmt.excluded[k], getattr(Run, k)) for k in row if k != "run_id"},
        )
    )
    _bind_charter(s, row)
    _bind_ship_base(s, row)
    _bind_stages(s, row)
    _bind_documents(s, row)


def _table(s, name: str) -> bool:
    """Whether the store has this table (a database the 1 December migration has not reached yet still writes runs)."""
    try:
        return bool(s.scalar(text(f"select to_regclass('{name}') is not null")))
    except Exception:  # noqa: BLE001 - a store that cannot answer keeps the old behaviour
        return False


def _bind_charter(s, row: dict) -> None:
    """Fill the run's charter foreign key from the canonical `fleet.run_specs` row, where the charter version exists.

    The generated `spec_chartered_*` text columns are not a constraint; this pair is (runs_charter_fkey). A no-op where
    the pair is not a charter version (pre-charter voyages, lifecycle hull bases) or where the migration has not run."""
    if row.get("charter_key") and row.get("charter_version"):
        return
    if not _table(s, "fleet.charter_versions"):
        return
    try:
        with s.begin_nested():
            s.execute(
                text(
                    """
                    UPDATE fleet.runs r SET charter_key = rs.size, charter_version = rs.charter_version
                    FROM fleet.run_specs rs
                    JOIN fleet.charter_versions cv ON cv.charter = rs.size AND cv.version = rs.charter_version
                    WHERE r.run_id = :rid AND rs.run_id = r.run_id
                      AND rs.size IS NOT NULL AND rs.charter_version IS NOT NULL
                      AND r.charter_key IS NULL
                    """
                ),
                {"rid": row.get("run_id")},
            )
    except Exception:  # noqa: BLE001 - the run still writes; the binding waits for the migration
        pass


def _bind_ship_base(s, row: dict) -> None:
    """Resolve `ship_base_id` and monotonic `licence_track` (`min(base, data.licence)`) onto `fleet.runs`."""
    rid = row.get("run_id")
    spec_json = row.get("spec_json")
    if not rid or not spec_json or not _table(s, "fleet.ship_bases"):
        return
    try:
        spec = json.loads(spec_json) if isinstance(spec_json, str) else dict(spec_json)
    except Exception:  # noqa: BLE001
        return
    data = spec.get("data") or {}
    own_lic = str(data.get("licence") or "").strip().lower()
    if own_lic not in ("research", "commercial"):
        own_lic = ""
    ship_str = str(spec.get("ship") or "").strip()
    ch = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
    cand_base_id: str | None = None
    if "/" in ship_str:
        _cls_slug, tail = ship_str.split("/", 1)
        if tail and tail != "scratch":
            cand_base_id = tail
    if not cand_base_id and ch:
        sz, ver = ch.get("size"), ch.get("version")
        if sz == "50m" and ver == 30:
            cand_base_id = "edith-cowan-base-b"
        elif sz == "50m" and ver == 29:
            cand_base_id = "edith-cowan-base-a"
        elif sz == "9m" and ver == 9:
            cand_base_id = "ned-kelly-7m-base-a"
        elif sz == "9m" and ver == 7:
            cand_base_id = "ned-kelly-7m-c7"
        elif sz == "300k" and ver == 22:
            cand_base_id = "ned-kelly-400k-c22"
    try:
        with s.begin_nested():
            base_track: str | None = None
            resolved_bid: str | None = None
            if cand_base_id:
                got = s.execute(
                    text("SELECT id, licence_track FROM fleet.ship_bases WHERE id = :bid"),
                    {"bid": cand_base_id},
                ).first()
                if got:
                    resolved_bid, base_track = str(got[0]), str(got[1])
            if not base_track and isinstance(spec.get("seeded_from"), dict):
                parent_rid = str((spec["seeded_from"] or {}).get("run") or "").strip()
                if parent_rid:
                    pgot = s.execute(
                        text("SELECT ship_base_id, licence_track FROM fleet.runs WHERE run_id = :prid OR name = :prid LIMIT 1"),
                        {"prid": parent_rid},
                    ).first()
                    if pgot:
                        resolved_bid = resolved_bid or (str(pgot[0]) if pgot[0] else None)
                        base_track = str(pgot[1]) if pgot[1] else None
            eff_track: str | None = None
            if base_track and own_lic:
                eff_track = "commercial" if (base_track == "commercial" and own_lic == "commercial") else "research"
            elif base_track:
                eff_track = base_track
            elif own_lic:
                eff_track = own_lic
            if resolved_bid or eff_track:
                s.execute(
                    text(
                        """
                        UPDATE fleet.runs
                        SET ship_base_id = COALESCE(ship_base_id, :bid),
                            licence_track = COALESCE(licence_track, :lt)
                        WHERE run_id = :rid
                        """
                    ),
                    {"rid": str(rid), "bid": resolved_bid, "lt": eff_track},
                )
    except Exception:  # noqa: BLE001
        pass


def _bind_stages(s, row: dict) -> None:
    """Write the run's stages from its own spec (`data.stages`, else the flat `data.recipe` as one stage).

    Phase: `posttraining` when the spec is a leg (`seeded_from`), else `pretraining`. Idempotent (on conflict do
    nothing); a database the migration has not reached, or a spec that will not parse, leaves the run as it was."""
    spec_json = row.get("spec_json")
    if not spec_json or row.get("run_id") is None:
        return
    if not _table(s, "fleet.run_stages"):
        return
    try:
        spec = json.loads(spec_json) if isinstance(spec_json, str) else dict(spec_json)
    except Exception:  # noqa: BLE001 - a spec that will not parse is the recorder's problem, not the run's
        return
    data = spec.get("data") or {}
    phase = "posttraining" if spec.get("seeded_from") else "pretraining"
    stages = data.get("stages")
    rows: list[dict] = []
    if isinstance(stages, list) and stages:
        for i, st in enumerate(stages, 1):
            if not isinstance(st, dict):
                continue
            recipe = st.get("recipe")
            rows.append(
                {
                    "run_id": row["run_id"],
                    "phase": phase,
                    "ordinal": i,
                    "name": str(st.get("name") or recipe or f"stage {i}"),
                    "purpose": str(st.get("purpose") or ""),
                    "list_path": recipe,
                    "tokens": None,
                    "passes": max(1, int(st.get("passes") or 1)),
                    "lr": None,
                }
            )
    elif data.get("recipe"):
        rows.append(
            {
                "run_id": row["run_id"],
                "phase": phase,
                "ordinal": 1,
                "name": "recipe",
                "purpose": "",
                "list_path": data.get("recipe"),
                "tokens": None,
                "passes": max(1, int(data.get("passes") or 1)),
                "lr": None,
            }
        )
    if not rows:
        return
    try:
        with s.begin_nested():
            s.execute(insert(RunStage).values(rows).on_conflict_do_nothing())
    except Exception:  # noqa: BLE001 - a partial spec writes no stages; the run still records
        pass


def _bind_documents(s, row: dict) -> None:
    """Tag the run's documents directly in `fleet.run_documents` from `document_ids`, `shares`, or legacy stages."""
    spec_json = row.get("spec_json")
    rid = row.get("run_id")
    if not spec_json or not rid:
        return
    if not _table(s, "fleet.run_documents") or not _table(s, "library.documents"):
        return
    try:
        spec = json.loads(spec_json) if isinstance(spec_json, str) else dict(spec_json)
    except Exception:  # noqa: BLE001
        return
    try:
        from nothingup.viable import run_documents

        with s.begin_nested():
            run_documents.tag_run(s, str(rid), spec)
    except Exception:  # noqa: BLE001 - run row still commits even if document tagging hits an incomplete spec
        pass


def insert_values(s, table, rows: list[dict]) -> int:
    """Insert `rows` as multi-row VALUES statements (about 30,000 parameters each), never as an executemany.

    psycopg sends an executemany as one statement a row, so a statement-level trigger on the table (fleet.metrics'
    metric_latest, migration z7u0v3w6x9y2) fires once a row: 20,000 metrics rows took 20.9 s that way on 11 November
    and 1.3 s as four multi-row statements. Returns the number of statements sent."""
    if not rows:
        return 0
    per = max(1, 30_000 // max(1, len(rows[0])))
    n = 0
    for i in range(0, len(rows), per):
        s.execute(insert(table).values(rows[i : i + per]))
        n += 1
    return n


BOOK_LOSS_PREFIX = "loss/book/"


def _book_run_pk(s, run_id: str) -> int | None:
    """The compact key for a run, or None when the run has no per-book losses."""
    return s.scalar(select(RunKey.run_pk).where(RunKey.run_id == run_id))


def _book_loss_rows(
    s, run_pk: int, *, book_ids: Iterable[str] | None = None, book_prefix: str = ""
) -> list[tuple[str, int, float]]:
    """[(book_id, step, loss)] for one run, ordered by book then step (so each book's series is in step order).

    `book_ids` limits to exact books; `book_prefix` to books whose id starts with it; neither means all of the
    run's books. The compact table is the one place these rows live after the 24 November compaction."""
    q = (
        select(BookLossKey.book_id, BookLoss.step, BookLoss.loss)
        .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
        .where(BookLoss.run_pk == run_pk)
    )
    if book_ids is not None:
        ids = list(book_ids)
        if not ids:
            return []
        q = q.where(BookLossKey.book_id.in_(ids))
    elif book_prefix:
        q = q.where(BookLossKey.book_id.like(book_prefix + "%"))
    return [(bid, int(step), float(loss)) for bid, step, loss in s.execute(q.order_by(BookLossKey.book_id, BookLoss.step)).all()]


def book_loss_series(run_id: str, books: Iterable[str] | None = None, *, prefix: str = "") -> dict[str, list]:
    """{name: [[steps], [values]]} for a run's `loss/book/*` metrics, from the compact table. `books` limits
    to exact book ids, `prefix` to an id prefix; neither means every book the run recorded."""
    from nothingup.viable import store

    out: dict[str, list] = {}
    with store.session() as s:
        run_pk = _book_run_pk(s, run_id)
        if run_pk is None:
            return out
        for bid, step, loss in _book_loss_rows(s, run_pk, book_ids=books, book_prefix=prefix):
            series = out.setdefault(BOOK_LOSS_PREFIX + bid, [[], []])
            series[0].append(step)
            series[1].append(loss)
    return out


def book_loss_names(run_id: str) -> list[str]:
    """A run's `loss/book/*` metric names, from the compact table (sorted)."""
    from nothingup.viable import store

    with store.session() as s:
        run_pk = _book_run_pk(s, run_id)
        if run_pk is None:
            return []
        rows = s.execute(
            select(BookLossKey.book_id)
            .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
            .where(BookLoss.run_pk == run_pk)
            .distinct()
            .order_by(BookLossKey.book_id)
        )
        return [BOOK_LOSS_PREFIX + b for (b,) in rows]


def _split_loss_names(names: Iterable[str]) -> tuple[list[str], list[str]]:
    """(book ids, the other names) for a mixed set of metric names."""
    books, other = [], []
    for n in names:
        if n.startswith(BOOK_LOSS_PREFIX):
            books.append(n[len(BOOK_LOSS_PREFIX) :])
        else:
            other.append(n)
    return books, other


def _touches_book_loss(prefixes: Iterable[str] = (), names: Iterable[str] = ()) -> bool:
    """Whether a prefix/name query can match `loss/book/*` (a prefix of it, or one that starts with it)."""
    for p in prefixes:
        if p.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(p):
            return True
    return any(n.startswith(BOOK_LOSS_PREFIX) for n in names)


def _book_prefix_of(prefix: str) -> str:
    """The book-id part of a metric prefix: 'loss/book/ab' -> 'ab'; a prefix of 'loss/book/' -> ''."""
    return prefix[len(BOOK_LOSS_PREFIX) :] if prefix.startswith(BOOK_LOSS_PREFIX) else ""



def _ensure_run_pks(s, run_ids: Iterable[str]) -> dict[str, int]:
    """Return `{run_id: run_pk}` for every id in `run_ids`, inserting any new ones atomically."""
    uniq = sorted(set(run_ids))
    if not uniq:
        return {}
    s.execute(insert(RunKey).values([{"run_id": r} for r in uniq]).on_conflict_do_nothing(index_elements=["run_id"]))
    rows = s.execute(select(RunKey.run_id, RunKey.run_pk).where(RunKey.run_id.in_(uniq))).all()
    return {r: pk for r, pk in rows}


def _ensure_book_pks(s, book_ids: Iterable[str]) -> dict[str, int]:
    """Return `{book_id: book_pk}` for every id in `book_ids`, inserting any new ones atomically."""
    uniq = sorted(set(book_ids))
    if not uniq:
        return {}
    for i in range(0, len(uniq), 5000):
        chunk = uniq[i : i + 5000]
        s.execute(
            insert(BookLossKey).values([{"book_id": b} for b in chunk]).on_conflict_do_nothing(index_elements=["book_id"])
        )
    out: dict[str, int] = {}
    for i in range(0, len(uniq), 5000):
        chunk = uniq[i : i + 5000]
        for b, pk in s.execute(select(BookLossKey.book_id, BookLossKey.book_pk).where(BookLossKey.book_id.in_(chunk))).all():
            out[b] = pk
    return out


def put_book_losses(s, rows: list[dict]) -> int:
    """Upsert `loss/book/<book_id>` metric dicts `[{run_id, step, name, value, ...}]` into `fleet.book_losses`."""
    if not rows:
        return 0
    # Later row for the same (run_id, book_id, step) wins (matches fleet.metrics's rowid/id ordering)
    dedup: dict[tuple[str, str, int], float] = {}
    for r in rows:
        book_id = r["name"][len(BOOK_LOSS_PREFIX) :]
        dedup[(r["run_id"], book_id, int(r["step"]))] = float(r["value"])
    run_pks = _ensure_run_pks(s, (k[0] for k in dedup))
    book_pks = _ensure_book_pks(s, (k[1] for k in dedup))
    payload = [
        {"run_pk": run_pks[rid], "book_pk": book_pks[bid], "step": step, "loss": val}
        for (rid, bid, step), val in dedup.items()
    ]
    per = 7000  # 4 cols * 7000 = 28,000 params (under PG's 65,535 bind limit)
    for i in range(0, len(payload), per):
        stmt = insert(BookLoss).values(payload[i : i + per])
        s.execute(
            stmt.on_conflict_do_update(
                index_elements=["run_pk", "book_pk", "step"],
                set_={"loss": stmt.excluded.loss},
            )
        )
    return len(payload)


def put_metric_rows(s, rows: list[dict]) -> int:
    """Route metric dicts: `loss/book/*` into compact `fleet.book_losses`, everything else into `fleet.metrics`."""
    if not rows:
        return 0
    book_rows: list[dict] = []
    other_rows: list[dict] = []
    for r in rows:
        if r["name"].startswith(BOOK_LOSS_PREFIX):
            book_rows.append(r)
        else:
            other_rows.append(r)
    if other_rows:
        insert_values(s, Metric, other_rows)
    if book_rows:
        put_book_losses(s, book_rows)
    return len(rows)


def delete_book_losses(s, run_id: str, *, step: int | None = None, after_step: int | None = None) -> int:
    """Delete a run's `fleet.book_losses` rows (all, at one step, or past `after_step`)."""
    run_pk = s.scalar(select(RunKey.run_pk).where(RunKey.run_id == run_id))
    if run_pk is None:
        return 0
    q = delete(BookLoss).where(BookLoss.run_pk == run_pk)
    if step is not None:
        q = q.where(BookLoss.step == int(step))
    if after_step is not None:
        q = q.where(BookLoss.step > int(after_step))
    return s.execute(q).rowcount or 0


def count_book_losses(s, run_id: str, *, after_step: int | None = None) -> int:
    """Count a run's `fleet.book_losses` rows (optionally past `after_step`)."""
    run_pk = s.scalar(select(RunKey.run_pk).where(RunKey.run_id == run_id))
    if run_pk is None:
        return 0
    q = select(func.count()).select_from(BookLoss).where(BookLoss.run_pk == run_pk)
    if after_step is not None:
        q = q.where(BookLoss.step > int(after_step))
    return int(s.scalar(q) or 0)


def put_metrics(s, run_id: str, step: int, values: dict[str, float], ts: float) -> None:
    if not values:
        return
    put_metric_rows(
        s,
        [{"run_id": run_id, "step": step, "name": k, "value": float(v), "ts": ts} for k, v in values.items()],
    )


def put_evals(s, rows: list[dict]) -> None:
    """Evals rows keyed by their SQLite column names (`set`, not `eval_set`)."""
    put_eval_rows(s, rows)


EVAL_KEY = ("run_id", "step", "set", "book_id")
ARTIFACT_KEY = ("run_id", "kind", "step", "path")


def put_eval_rows(s, rows: list[dict]) -> int:
    """Upsert evals rows (column names: run_id, step, set, book_id, ce_nats, bpb, tokens, bytes) on the reading's
    key: a reading written again replaces the one there, never sits beside it. Within the batch the later row of a
    key stands (as it would have, read in id order). Multi-row VALUES, as `insert_values`. Returns rows written."""
    if not rows:
        return 0
    last: dict[tuple, dict] = {}
    for r in rows:
        row = {c: r.get(c) for c in ("run_id", "step", "set", "book_id", "ce_nats", "bpb", "tokens", "bytes")}
        last[tuple(row[k] for k in EVAL_KEY)] = row
    table = Eval.__table__
    vals = list(last.values())
    per = 30_000 // 8
    for i in range(0, len(vals), per):
        stmt = insert(table).values(vals[i : i + per])
        s.execute(
            stmt.on_conflict_do_update(
                index_elements=list(EVAL_KEY),
                set_={c: stmt.excluded[c] for c in ("ce_nats", "bpb", "tokens", "bytes")},
            )
        )
    return len(vals)


# Per-step evaluator artifacts whose readers only ever inspect the latest step (or that serve only as final-step
# receipts). Keeping only the highest step per (run_id, kind) prevents ~100k+ intermediate rows of TOAST bloat while
# preserving every run's final snapshot.
LATEST_ONLY_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {"logic", "logic40", "shapes", "pips", "laws", "maths", "bpb_split"}
)


def put_artifact_rows(s, rows: list[dict]) -> int:
    """Upsert artifact rows (column names: run_id, step, kind, path, sha1, text) on (run_id, kind, step, path): a
    later write of the same artifact replaces it, as every reader already took the latest by id. `eval_error` is
    the exception: each error said at a step is kept, the later one appended on a new line. For kinds in
    `LATEST_ONLY_ARTIFACT_KINDS`, only the highest step per `(run_id, kind)` is retained. Returns rows written."""
    if not rows:
        return 0
    last: dict[tuple, dict] = {}
    latest_only: dict[tuple[str, str, str], dict] = {}
    latest_pairs: set[tuple[str, str]] = set()
    for r in rows:
        row = {
            "run_id": r["run_id"],
            "step": r["step"],
            "kind": r["kind"],
            "path": r.get("path") or "",
            "sha1": r.get("sha1") or "",
            "text": r.get("text") or "",
        }
        if row["kind"] in LATEST_ONLY_ARTIFACT_KINDS:
            lkey = (row["run_id"], row["kind"], row["path"])
            prev = latest_only.get(lkey)
            if prev is None or int(row["step"]) >= int(prev["step"]):
                latest_only[lkey] = row
            latest_pairs.add((row["run_id"], row["kind"]))
            continue
        key = tuple(row[k] for k in ARTIFACT_KEY)
        if key in last and row["kind"] == "eval_error":
            row["text"] = last[key]["text"] + "\n" + row["text"]
        last[key] = row
    for row in latest_only.values():
        last[tuple(row[k] for k in ARTIFACT_KEY)] = row
    table = Artifact.__table__
    vals = list(last.values())
    per = 30_000 // 6
    for i in range(0, len(vals), per):
        stmt = insert(table).values(vals[i : i + per])
        appended = table.c.text + "\n" + stmt.excluded.text
        s.execute(
            stmt.on_conflict_do_update(
                index_elements=list(ARTIFACT_KEY),
                set_={
                    "sha1": stmt.excluded.sha1,
                    "text": case((table.c.kind == "eval_error", appended), else_=stmt.excluded.text),
                },
            )
        )
    for rid, kind in sorted(latest_pairs):
        s.execute(
            text(
                "delete from fleet.artifacts a"
                " where a.run_id = :rid and a.kind = :kind"
                "   and a.step < (select max(b.step) from fleet.artifacts b where b.run_id = :rid and b.kind = :kind)"
            ),
            {"rid": rid, "kind": kind},
        )
    return len(vals)


def put_artifact(s, run_id: str, step: int, kind: str, path: str = "", sha1: str = "", text: str = "") -> None:
    put_artifact_rows(s, [{"run_id": run_id, "step": step, "kind": kind, "path": path, "sha1": sha1, "text": text}])


# ---------------------------------------------------------------- the backfill


def backfill(only: list[str] | None = None, source: Path | None = None, log=print) -> dict:
    """Copy the SQLite ledger into Postgres, run by run, in rowid order.

    Reads the ledger read-only (a snapshot taken in port, or the live file, which WAL lets readers share), so it
    never disturbs a voyage at sea. A run already copied is deleted and copied again, so it is idempotent. Returns
    per-table counts copied, for the caller to check against SQLite.
    """
    import sqlite3

    from nothingup.kernel import paths
    from nothingup.viable import store

    src = source or paths.ledger_path()
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, check_same_thread=False, timeout=2.0)
    con.row_factory = sqlite3.Row

    runs = [dict(r) for r in con.execute("select * from runs order by started")]
    counts = {"runs": 0, "metrics": 0, "evals": 0, "artifacts": 0}
    with store.session() as s:
        for run in runs:
            rid = run["run_id"]
            if only:
                if rid not in only:
                    continue
            elif run.get("status") == "running":
                # a voyage at sea: its rows keep moving, so they are dual-written from the cut-over, not copied
                continue
            put_run(s, run)
            counts["runs"] += 1
            # a run's child rows are immutable once written, so re-copy whole and verified
            s.execute(delete(Metric).where(Metric.run_id == rid))
            delete_book_losses(s, rid)
            s.execute(delete(Eval).where(Eval.run_id == rid))
            s.execute(delete(Artifact).where(Artifact.run_id == rid))
            counts["metrics"] += _copy_metrics(s, con, rid)
            counts["evals"] += _copy_evals(s, con, rid)
            counts["artifacts"] += _copy_artifacts(s, con, rid)
            log(f"ledger: {rid[:12]}: {counts['metrics']} metrics, {counts['evals']} evals, {counts['artifacts']} artifacts")
    con.close()
    return counts


_BATCH = 10_000


def _copy_metrics(s, con, rid: str) -> int:
    n = 0
    cur = con.execute(
        "select step, name, value, ts from metrics where run_id=? order by rowid", [rid]
    )
    while True:
        batch = cur.fetchmany(_BATCH)
        if not batch:
            break
        put_metric_rows(
            s,
            [{"run_id": rid, "step": r["step"], "name": r["name"], "value": r["value"], "ts": r["ts"]} for r in batch],
        )
        n += len(batch)
    return n


def _copy_evals(s, con, rid: str) -> int:
    n = 0
    cur = con.execute(
        'select run_id, step, "set", book_id, ce_nats, bpb, tokens, bytes from evals where run_id=? order by rowid',
        [rid],
    )
    while True:
        batch = cur.fetchmany(_BATCH)
        if not batch:
            break
        put_eval_rows(s, [dict(r) for r in batch])
        n += len(batch)
    return n


def _copy_artifacts(s, con, rid: str) -> int:
    n = 0
    cur = con.execute(
        "select step, kind, path, sha1, text from artifacts where run_id=? order by rowid", [rid]
    )
    while True:
        batch = cur.fetchmany(_BATCH)
        if not batch:
            break
        put_artifact_rows(
            s,
            [{"run_id": rid, "step": r["step"], "kind": r["kind"], "path": r["path"], "sha1": r["sha1"], "text": r["text"]} for r in batch],
        )
        n += len(batch)
    return n


def verify(only: list[str] | None = None, source: Path | None = None, log=print) -> bool:
    """Per run, compare row counts between SQLite and Postgres. True when all match."""
    import sqlite3

    from nothingup.kernel import paths
    from nothingup.viable import store

    src = source or paths.ledger_path()
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, check_same_thread=False, timeout=2.0)
    runs = list(con.execute("select run_id, status from runs"))
    ok = True
    classes = {"metrics": Metric, "evals": Eval, "artifacts": Artifact}
    with store.session() as s:
        for rid, status in runs:
            if only:
                if rid not in only:
                    continue
            elif status == "running":
                continue
            for table, cls in classes.items():
                have = con.execute(f"select count(*) from {table} where run_id=?", [rid]).fetchone()[0]
                want = s.scalar(select(func.count()).select_from(cls).where(cls.run_id == rid))
                if table == "metrics":
                    want += count_book_losses(s, rid)
                if have != want:
                    ok = False
                    log(f"ledger: MISMATCH {rid[:12]} {table}: sqlite {have}, postgres {want}")
    con.close()
    return ok


class _PgRow:
    """A row from `PgLedger.execute`, shaped like the `sqlite3.Row` the reader code was written against:
    indexable by position (`row[0]`) or by name (`row["value"]`), iterable over values, and still a mapping
    for `dict(row)` and `**row` (10 November: /api/class_score 500'd on `dict(r)` over a `_Result`)."""

    __slots__ = ("_d",)

    def __init__(self, d: dict):
        self._d = d

    def keys(self):
        return self._d.keys()

    def items(self):
        return self._d.items()

    def values(self):
        return self._d.values()

    def get(self, key, default=None):
        return self._d.get(key, default)

    def __getitem__(self, key):
        return list(self._d.values())[key] if isinstance(key, int) else self._d[key]

    def __iter__(self):
        return iter(self._d.values())

    def __len__(self) -> int:
        return len(self._d)

    def __repr__(self) -> str:
        return f"PgRow({self._d!r})"


class _PgResult:
    """The SQLite cursor's read surface (`fetchall`, `fetchone`, iteration) over PgLedger.query's rows."""

    __slots__ = ("_rows",)

    def __init__(self, rows: list[dict]):
        self._rows = [_PgRow(r) for r in rows]

    def fetchall(self) -> list[_PgRow]:
        return self._rows

    def fetchone(self) -> _PgRow | None:
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, i):
        return self._rows[i]


class PgLedger:
    """The ledger's Postgres writer, a drop-in for the SQLite `Ledger`'s write side (run, metrics, evals,
    artifact, truncate_after, clear_step).

    One session, committed per call, as the SQLite `Ledger` is one connection, committed per call. During the
    dual-write phase the caller treats it as best-effort (a failure is logged, not raised, because SQLite is
    still authoritative); after the cut-over it is the one writer and a failure raises through `store`.
    """

    def __init__(self):
        from sqlalchemy.orm import Session

        from nothingup.viable import store

        self._s = Session(store.engine(), expire_on_commit=False)

    def _commit(self) -> None:
        self._s.commit()

    def query(self, sql: str, params: Iterable = ()) -> list[dict]:
        """Run native Postgres SQL against s1 via SQLAlchemy `text()` (named `:param` bindings) or driver positional `%s`.

        A read takes a pooled connection of its own (24 November, audit #3): it used to run through the writer's
        session with a `SET search_path` and a COMMIT before and after every statement — two round trips a read, and a
        long-lived reader left "idle in transaction" holding a lock on fleet.runs. The search path is set once, on the
        connection (fitout_store.engine), and closing the connection ends the read's transaction. A session that
        already has a transaction open keeps it, so a writer's uncommitted rows are still seen by its own reads."""
        import contextlib
        from collections.abc import Mapping

        from sqlalchemy import text
        from sqlalchemy.exc import OperationalError

        from nothingup.viable import store

        def _run(conn):
            if isinstance(params, Mapping):
                return conn.execute(text(sql), dict(params))
            seq = tuple(params)
            if not seq:
                return conn.execute(text(sql))
            if "?" in sql and "%s" not in sql:
                raise ValueError(f"SQLite '?' placeholder passed to PgLedger.query (use :named dict params): {sql!r}")
            return conn.exec_driver_sql(sql, seq)

        opened_here = not self._s.in_transaction()
        try:
            if opened_here:
                with store.engine().connect() as conn:
                    res = _run(conn)
                    cols = list(res.keys())
                    rows = [dict(zip(cols, r, strict=False)) for r in res]
                    conn.rollback()  # end the read's transaction now: the connection goes back to the pool clean
                    return rows
            conn = self._s.connection()
            res = _run(conn)
            cols = list(res.keys())
            return [dict(zip(cols, r, strict=False)) for r in res]
        except OperationalError as e:
            # the store cannot be reached: say so as every other reader of the one store does (StoreDown), so
            # a page reports the store down rather than a driver error; never answered from ledger.sqlite
            with contextlib.suppress(Exception):
                self._s.rollback()
            raise store.StoreDown(f"the store (Postgres, {store._safe(store.url())}) cannot be reached: {e.orig!r}") from e
        except Exception:
            self._s.rollback()
            raise

    def execute(self, sql: str, params: Iterable = ()):
        """A SQLite-cursor-shaped view of query(), so the reader code that does
        con.execute(sql, params).fetchall() / .fetchone() keeps working against PG."""
        return _PgResult(self.query(sql, params))

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    class _Con:
        def __init__(self, pg):
            self._pg = pg

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

        def execute(self, sql: str, params: Iterable = ()):
            return self._pg.execute(sql, params)

        def executemany(self, sql: str, rows) -> None:
            conn = self._pg._s.connection()
            # search_path comes from the engine's connection options (audit item 5)
            conn.connection.cursor().executemany(sql, [tuple(r) for r in rows])
            self._pg._s.commit()

    @property
    def con(self) -> PgLedger._Con:
        return PgLedger._Con(self)

    def run(self, row: dict) -> None:
        put_run(self._s, row)
        self._commit()

    def metrics(self, run_id: str, step: int, values: dict[str, float]) -> None:
        if not values:
            return
        put_metrics(self._s, run_id, step, values, time.time())
        self._commit()

    def metrics_many(self, rows: list[tuple[str, int, dict[str, float], float]]) -> None:
        """Many steps' metrics, each (run_id, step, values, ts), as one insert in one transaction (the trainer's
        MetricBuffer, 11 November). A failure rolls back, so none is written and the session is clean to try again."""
        flat = [{"run_id": rid, "step": step, "name": k, "value": float(v), "ts": ts}
                for rid, step, values, ts in rows for k, v in values.items()]  # fmt: skip
        if not flat:
            return
        try:
            put_metric_rows(self._s, flat)  # routes loss/book/* into fleet.book_losses, rest into fleet.metrics
            self._commit()
        except Exception:
            self._s.rollback()
            raise

    def evals(self, rows: list[dict]) -> None:
        if not rows:
            return
        put_evals(self._s, rows)
        self._commit()

    def artifact(self, run_id: str, step: int, kind: str, path: str = "", sha1: str = "", text: str = "") -> None:
        put_artifact(self._s, run_id, step, kind, path, sha1, text)
        self._commit()

    def truncate_after(self, run_id: str, step: int) -> None:
        for cls in (Metric, Eval, Artifact):
            self._s.execute(delete(cls).where(cls.run_id == run_id, cls.step > step))
        delete_book_losses(self._s, run_id, after_step=step)
        self._commit()

    def clear_step(self, run_id: str, step: int, tables: tuple[str, ...] = ("evals",), sets=None) -> None:
        classes = {"metrics": Metric, "evals": Eval, "artifacts": Artifact}
        for t in tables:
            q = delete(classes[t]).where(classes[t].run_id == run_id, classes[t].step == step)
            if t == "evals" and sets is not None:
                q = q.where(Eval.eval_set.in_(list(sets)))
            self._s.execute(q)
            if t == "metrics":
                delete_book_losses(self._s, run_id, step=step)
        self._commit()

    def close(self) -> None:
        self._s.close()

    # -- reads (so a Postgres-only Mac lane can run a voyage straight against the store)
    def get_run(self, run_id: str) -> dict | None:
        return get_run(run_id)

    def get_run_by_name(self, name: str, finished: bool | None = None) -> dict | None:
        return get_run_by_name(name, finished)

    def find_run(self, arg: str) -> dict | None:
        return find_run(arg)

    def latest_artifact_text(self, run_id: str, kind: str) -> str | None:
        return latest_artifact_text(run_id, kind)

    def metric_at(self, run_id: str, name: str, which: str = "last") -> float | None:
        return metric_at(run_id, name, which)

    def runs_by_ship(self, ship: str) -> list[dict]:
        return runs_by_ship(ship)

    def checkpoint_wal(self) -> None:
        pass  # no WAL to checkpoint in Postgres


# ---------------------------------------------------------------- read helpers (the cut-over's readers)

_RUN_COLUMNS = ("run_id", "name", "ship", "spec_json", "commit", "hardware", "started", "finished", "status", "tokens_seen", "wall_minutes", "yard_id", "spec_sha", "artifact_root", "corpus_sha", "corpus_version")


def get_run(run_id: str) -> dict | None:
    """One run's row, as the SQLite `Ledger.get_run` returns it (the `spec_json` stays a string)."""
    from nothingup.viable import store

    with store.session() as s:
        r = s.get(Run, run_id)
        return {c: getattr(r, c) for c in _RUN_COLUMNS} if r else None


def get_run_by_name(name: str, finished: bool | None = None) -> dict | None:
    """The newest run named `name` (optionally only finished ones), as `get_run` returns it."""
    from nothingup.viable import store

    q = select(Run).where(Run.name == name)
    if finished:
        q = q.where(Run.status == "finished")
    q = q.order_by(Run.started.desc().nullslast()).limit(1)
    with store.session() as s:
        r = s.scalar(q)
    return {c: getattr(r, c) for c in _RUN_COLUMNS} if r else None


def find_run(arg: str) -> dict | None:
    """A run by name, or by a unique prefix of its run_id (newest started first), as `get_run` returns it."""
    r = get_run_by_name(arg)
    if r:
        return r
    from nothingup.viable import store

    with store.session() as s:
        row = s.scalar(select(Run).where(Run.run_id.like(arg + "%")).order_by(Run.started.desc().nullslast()).limit(1))
    return {c: getattr(row, c) for c in _RUN_COLUMNS} if row else None


def latest_artifact_text(run_id: str, kind: str) -> str | None:
    """The latest artifact of `kind`'s text, or None (SQLite's `order by step desc, rowid desc limit 1`)."""
    from nothingup.viable import store

    q = (
        select(Artifact.text)
        .where(Artifact.run_id == run_id, Artifact.kind == kind)
        .order_by(Artifact.step.desc(), Artifact.id.desc())
        .limit(1)
    )
    with store.session() as s:
        return s.scalar(q)


def all_runs() -> list[dict]:
    """Every run, newest first, as `server.api_runs` reads them (without the per-run derived fields)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(select(Run).order_by(Run.started.desc().nullslast()))
        return [{c: getattr(r, c) for c in _RUN_COLUMNS} for r in rows]


def runs_meta() -> list[dict]:
    """Every run's identity plus the few spec fields the dashboard filters by (preset, seed, sop, fitout,
    batch_tokens, first eval set), extracted in SQL: 21 endpoints used to read every run and its whole `spec_json` text
    to learn one of these (24 November, audit #3). `spec_json` is carried too, for a caller that needs it in full."""
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        got = s.execute(
            text(
                "select run_id, name, ship, status, started, finished, tokens_seen, wall_minutes, \"commit\", hardware,"
                " yard_id, spec_json, corpus_sha, corpus_version,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'model' ->> 'preset' as preset,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'seed' as seed,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end ->> 'sop' as sop,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end ->> 'fitout' as fitout,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'optim' ->> 'batch_tokens' as batch_tokens,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'eval' -> 'sets' ->> 0 as first_set"
                " from fleet.runs order by started"
            )
        ).mappings()
        out = []
        for r in got:
            d = dict(r)
            if isinstance(d.get("seed"), str):  # jsonb decodes itself; a text-cast seed is parsed
                d["seed"] = json.loads(d["seed"])
            d["batch_tokens"] = int(d["batch_tokens"]) if d.get("batch_tokens") not in (None, "") else None
            out.append(d)
        return out


def runs_by_ship(ship: str) -> list[dict]:
    """A ship's finished voyages, newest first (its sailings)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(
            select(Run).where(Run.ship == ship, Run.status == "finished").order_by(Run.started.desc().nullslast())
        )
        return [{c: getattr(r, c) for c in _RUN_COLUMNS} for r in rows]


def metrics_series(run_id: str) -> dict[str, list]:
    """A run's metrics as `server.api_metrics` returns them: {name: [[steps], [values]]}, the later row at one
    step standing (SQLite's `order by step, rowid`). Per-book losses come from the compact `fleet.book_losses`."""
    from nothingup.viable import store

    out: dict[str, list] = {}
    with store.session() as s:
        rows = s.execute(
            select(Metric.step, Metric.name, Metric.value)
            .where(Metric.run_id == run_id)
            .order_by(Metric.step, Metric.id)
        ).all()
        run_pk = _book_run_pk(s, run_id)
        if run_pk is not None:
            for bid, step, loss in _book_loss_rows(s, run_pk):
                series = out.setdefault(BOOK_LOSS_PREFIX + bid, [[], []])
                series[0].append(step)
                series[1].append(loss)
    for step, name, value in rows:
        if name.startswith(BOOK_LOSS_PREFIX):
            continue  # the compact table is the one source, even while an old metrics table is still around
        series = out.setdefault(name, [[], []])
        if series[0] and series[0][-1] == step:
            series[1][-1] = value
        else:
            series[0].append(step)
            series[1].append(value)
    return out


def metric_at(run_id: str, name: str, which: str = "last") -> float | None:
    """The first or last value of one metric (SQLite's `_metric`)."""
    from nothingup.viable import store

    if name.startswith(BOOK_LOSS_PREFIX):
        book_id = name[len(BOOK_LOSS_PREFIX) :]
        with store.session() as s:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is None:
                return None
            q = (
                select(BookLoss.loss)
                .join(BookLossKey, BookLossKey.book_pk == BookLoss.book_pk)
                .where(BookLoss.run_pk == run_pk, BookLossKey.book_id == book_id)
                .order_by(BookLoss.step.desc() if which == "last" else BookLoss.step.asc())
                .limit(1)
            )
            return s.scalar(q)
    q = select(Metric.value).where(Metric.run_id == run_id, Metric.name == name).order_by(
        Metric.step.desc() if which == "last" else Metric.step.asc(), Metric.id.desc() if which == "last" else Metric.id.asc()
    ).limit(1)
    with store.session() as s:
        return s.scalar(q)


def evals(run_id: str) -> list[dict]:
    """A run's evals, as `server.api_evals` returns them (the column stays `set`)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(select(Eval).where(Eval.run_id == run_id).order_by(Eval.step, Eval.book_id, Eval.id))
        return [
            {"run_id": r.run_id, "step": r.step, "set": r.eval_set, "book_id": r.book_id,
             "ce_nats": r.ce_nats, "bpb": r.bpb, "tokens": r.tokens, "bytes": r.bytes}
            for r in rows
        ]


def latest_evals(run_id: str, eval_set: str) -> list[dict]:
    """A run's eval rows at its latest step for one set, as `{book_id, bpb}` (the SQLite `step=(select max(step) ...)`)."""
    from nothingup.viable import store

    with store.session() as s:
        max_step = s.scalar(
            select(func.max(Eval.step)).where(Eval.run_id == run_id, Eval.eval_set == eval_set)
        )
        if max_step is None:
            return []
        rows = s.scalars(
            select(Eval).where(
                Eval.run_id == run_id, Eval.eval_set == eval_set, Eval.step == max_step
            ).order_by(Eval.book_id, Eval.id)
        ).all()
    return [{"book_id": r.book_id, "bpb": r.bpb} for r in rows]


def artifact(run_id: str, kind: str, latest: bool = True) -> dict | None:
    """The latest (or first) artifact of a kind, as `server._artifact` returns it."""
    from nothingup.viable import store

    q = select(Artifact.step, Artifact.path, Artifact.sha1, Artifact.text).where(
        Artifact.run_id == run_id, Artifact.kind == kind
    ).order_by(Artifact.step.desc() if latest else Artifact.step.asc(), Artifact.id.desc() if latest else Artifact.id.asc()).limit(1)
    with store.session() as s:
        row = s.execute(q).first()
    return {"step": row[0], "path": row[1], "sha1": row[2], "text": row[3]} if row else None


def metric_series(run_id: str, name: str) -> list[list]:
    """[steps, values] for one named metric, ordered by step then id (the later row at one step stands)."""
    from nothingup.viable import store

    if name.startswith(BOOK_LOSS_PREFIX):
        book_id = name[len(BOOK_LOSS_PREFIX) :]
        with store.session() as s:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is None:
                return [[], []]
            rows = s.execute(
                select(BookLoss.step, BookLoss.loss)
                .join(BookLossKey, BookLossKey.book_pk == BookLoss.book_pk)
                .where(BookLoss.run_pk == run_pk, BookLossKey.book_id == book_id)
                .order_by(BookLoss.step)
            ).all()
        return [[st for st, _ in rows], [float(v) for _, v in rows]]
    with store.session() as s:
        rows = s.execute(
            select(Metric.step, Metric.value)
            .where(Metric.run_id == run_id, Metric.name == name)
            .order_by(Metric.step, Metric.id)
        ).all()
    steps, values = [], []
    for step, value in rows:
        if steps and steps[-1] == step:
            values[-1] = value
        else:
            steps.append(step)
            values.append(value)
    return [steps, values]


def metrics_matching(run_id: str, prefix: str) -> list[dict]:
    """Rows [{name, step, value}] for metrics whose name starts with `prefix`, ordered by step then name.

    Non-loss names resolve through `fleet.metric_latest`'s `text_pattern_ops` prefix index and then probe
    `fleet.metrics` by exact `(run_id, name)`; `loss/book/*` reads the compact `fleet.book_losses` (24 November
    compaction), so a `/api/metrics?names=loss/book/*` read never touches the 37 GB history table."""
    from sqlalchemy import text

    from nothingup.viable import store

    out: list[dict] = []
    with store.session() as s:
        touches_loss = prefix.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(prefix)
        if touches_loss:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is not None:
                for bid, step, loss in _book_loss_rows(s, run_pk, book_prefix=_book_prefix_of(prefix)):
                    out.append({"name": BOOK_LOSS_PREFIX + bid, "step": step, "value": loss})
        if not prefix.startswith(BOOK_LOSS_PREFIX):
            rows = s.execute(
                text(
                    "select m.name, m.step, m.value"
                    " from fleet.metric_latest l"
                    " join fleet.metrics m on m.run_id = l.run_id and m.name = l.name"
                    " where l.run_id = :r and l.name like :p and l.name not like 'loss/book/%'"
                    " order by m.step, m.id"
                ),
                {"r": run_id, "p": prefix + "%"},
            ).all()
            out.extend({"name": n, "step": st, "value": v} for n, st, v in rows)
    out.sort(key=lambda r: (r["step"], r["name"]))
    return out


def metrics_max(run_id: str, names: list[str]) -> dict[str, float]:
    """{name: max value} over all rows for the given names (as SQLite's `select name, max(value) ... group by name`)."""
    from nothingup.viable import store

    if not names:
        return {}
    books, other = _split_loss_names(names)
    out: dict[str, float] = {}
    with store.session() as s:
        run_pk = _book_run_pk(s, run_id) if books else None
        if run_pk is not None and books:
            rows = s.execute(
                select(BookLossKey.book_id, func.max(BookLoss.loss))
                .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                .where(BookLoss.run_pk == run_pk, BookLossKey.book_id.in_(books))
                .group_by(BookLossKey.book_id)
            ).all()
            out.update({BOOK_LOSS_PREFIX + b: float(x) for b, x in rows if x is not None})
        if other:
            rows = s.execute(
                select(Metric.name, func.max(Metric.value))
                .where(Metric.run_id == run_id, Metric.name.in_(other))
                .group_by(Metric.name)
            ).all()
            out.update({n: x for n, x in rows if x is not None})
    return out


def metrics_named(run_id: str, names: set[str]) -> list[dict]:
    """Rows [{name, step, value}] for the exact names, value not null, ordered by step then id (then name)."""
    from nothingup.viable import store

    if not names:
        return []
    books, other = _split_loss_names(names)
    out: list[dict] = []
    with store.session() as s:
        run_pk = _book_run_pk(s, run_id) if books else None
        if run_pk is not None and books:
            for bid, step, loss in _book_loss_rows(s, run_pk, book_ids=books):
                out.append({"name": BOOK_LOSS_PREFIX + bid, "step": step, "value": loss})
        if other:
            rows = s.execute(
                select(Metric.name, Metric.step, Metric.value)
                .where(Metric.run_id == run_id, Metric.name.in_(other), Metric.value.isnot(None))
                .order_by(Metric.step, Metric.id)
            ).all()
            out.extend({"name": n, "step": st, "value": v} for n, st, v in rows)
    out.sort(key=lambda r: (r["step"], r["name"]))
    return out


def metric_max_ts(run_id: str, name: str) -> float | None:
    """The latest write timestamp of one metric (as SQLite's `select max(ts) ...`). The compact per-book table
    does not carry a write time, so a `loss/book/*` name has none (None), as a missing row would."""
    from nothingup.viable import store

    if name.startswith(BOOK_LOSS_PREFIX):
        return None
    with store.session() as s:
        return s.scalar(select(func.max(Metric.ts)).where(Metric.run_id == run_id, Metric.name == name))


def artifacts_of_kind(run_id: str, kind: str) -> list[dict]:
    """Every artifact of a kind, ordered by step then id (as `select ... from artifacts where kind=? order by step, rowid`)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(
            select(Artifact).where(Artifact.run_id == run_id, Artifact.kind == kind).order_by(Artifact.step, Artifact.id)
        ).all()
    return [{"step": r.step, "path": r.path, "sha1": r.sha1, "text": r.text} for r in rows]


# ---------------------------------------------------------------- the newest value of every metric (11 November)
#
# `fleet.metric_latest` (migration z7u0v3w6x9y2) holds, per (run_id, name), the metrics row that is newest by (step, id):
# its step, value, ts and id (`metric_id`). Statement-level triggers on fleet.metrics keep it; `backfill_latest` fills
# it from the history (`thorp store latest`). The dashboard's "last value of each matching metric for every run"
# reads it (one table of ~200 x ~1,500 rows) instead of each run's whole history, and its name list narrows a
# history read to exact (run_id, name) index ranges (the architecture audit, item 7).

_FILL_RUN = """
insert into fleet.metric_latest as l (run_id, name, step, value, ts, metric_id)
select distinct on (name) run_id, name, step, value, ts, id
from fleet.metrics where run_id = :run
order by name desc, step desc, id desc
on conflict (run_id, name) do update
    set step = excluded.step, value = excluded.value, ts = excluded.ts, metric_id = excluded.metric_id
    where (excluded.step, excluded.metric_id) > (l.step, l.metric_id)
       or not exists (select 1 from fleet.metrics m where m.id = l.metric_id)
"""
_PRUNE_RUN = """
delete from fleet.metric_latest l
where l.run_id = :run and not exists (select 1 from fleet.metrics m where m.id = l.metric_id)
"""
# every run_id in fleet.metrics, by skipping along the (run_id, ...) index (a loose index scan: one probe a run, not a
# read of 16M index entries)
_METRIC_RUNS = """
with recursive r(run_id) as (
    (select run_id from fleet.metrics order by run_id limit 1)
    union all
    select (select m.run_id from fleet.metrics m where m.run_id > r.run_id order by m.run_id limit 1)
    from r where r.run_id is not null
)
select run_id from r where run_id is not null
"""


def backfill_latest(only: list[str] | None = None, log=print) -> dict:
    """Fill fleet.metric_latest from fleet.metrics, run by run, each in its own short transaction, so a trainer's insert
    (whose trigger upserts the same rows) never waits more than one run's fill. Idempotent: a stored row is replaced
    only by a newer one, or when the row it names is gone; a pair with no rows left is dropped. Returns the counts and
    the seconds taken."""
    from sqlalchemy import text

    from nothingup.viable import store

    t0 = time.time()
    with store.session() as s:
        runs = only or sorted(
            {r for (r,) in s.execute(text(_METRIC_RUNS))}
            | {r for (r,) in s.execute(text("select distinct run_id from fleet.metric_latest"))}
        )
    upserted = pruned = 0
    for i, rid in enumerate(runs, 1):
        with store.session() as s:  # one transaction, committed on leaving
            upserted += s.execute(text(_FILL_RUN), {"run": rid}).rowcount
            pruned += s.execute(text(_PRUNE_RUN), {"run": rid}).rowcount
        if log and i % 25 == 0:
            log(f"metric_latest: {i}/{len(runs)} runs, {time.time() - t0:.1f}s")
    return {"runs": len(runs), "upserted": upserted, "pruned": pruned, "seconds": round(time.time() - t0, 1)}


def latest_mismatches(run_ids: list[str]) -> list[dict]:
    """Where fleet.metric_latest differs from the newest metrics row per name, for these runs ([] when it agrees):
    the check behind `thorp store latest`, and the triggers' test."""
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        rows = s.execute(
            text(
                "with truth as (select distinct on (run_id, name) run_id, name, step, value, ts, id from fleet.metrics"
                " where run_id = any(:runs) order by run_id, name, step desc, id desc)"
                " select coalesce(t.run_id, l.run_id) as run_id, coalesce(t.name, l.name) as name,"
                " t.step as want_step, t.value as want_value, t.id as want_id,"
                " l.step as got_step, l.value as got_value, l.metric_id as got_id"
                " from truth t full join (select * from fleet.metric_latest where run_id = any(:runs)) l"
                " on l.run_id = t.run_id and l.name = t.name"
                " where t.id is distinct from l.metric_id or t.step is distinct from l.step"
                " or t.value is distinct from l.value or t.ts is distinct from l.ts"
            ),
            {"runs": list(run_ids)},
        ).mappings()
        return [dict(r) for r in rows]


def _name_predicate(col: str, prefixes: tuple[str, ...], names: tuple[str, ...], params: dict) -> str:
    """Build an index-friendly predicate for exact `names` and/or prefix `LIKE` clauses.

    Expanding prefixes into `col LIKE :p0 OR col LIKE :p1` lets Postgres use the `text_pattern_ops`
    B-tree index via Index/BitmapOr scans instead of falling back to a Parallel Seq Scan on `LIKE ANY(...)`."""
    clauses: list[str] = []
    if names:
        params["names"] = list(names)
        clauses.append(f"{col} = any(:names)")
    for i, p in enumerate(prefixes):
        key = f"pfx_{i}"
        params[key] = p + "%"
        clauses.append(f"{col} like :{key}")
    return "(" + " or ".join(clauses) + ")"


def latest_rows(run_ids: list[str], prefixes: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> list[dict]:
    """[{run_id, name, step, value, metric_id}] from fleet.metric_latest (and, for `loss/book/*`, the compact
    fleet.book_losses): each run's newest row of every metric named in `names` or starting with one of `prefixes`,
    ordered by run, then (step, id) as the history is."""
    from sqlalchemy import or_, text
    from sqlalchemy.dialects.postgresql import distinct_on

    from nothingup.viable import store

    if not run_ids or not (prefixes or names):
        return []
    loss_names = [n for n in names if n.startswith(BOOK_LOSS_PREFIX)]
    loss_prefixes = tuple(p for p in prefixes if p.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(p))
    metric_prefixes = tuple(p for p in prefixes if p not in loss_prefixes)
    metric_names = tuple(n for n in names if not n.startswith(BOOK_LOSS_PREFIX))
    out: list[dict] = []
    with store.session() as s:
        if metric_prefixes or metric_names:
            params: dict = {"runs": list(run_ids)}
            pred = _name_predicate("name", metric_prefixes, metric_names, params)
            rows = s.execute(
                text(
                    f"select run_id, name, step, value, metric_id from fleet.metric_latest"
                    f" where run_id = any(:runs) and {pred}"
                    f" order by run_id, step, metric_id"
                ),
                params,
            ).mappings()
            out.extend(dict(r) for r in rows)
        if loss_names or loss_prefixes:
            q = (
                select(RunKey.run_id, BookLossKey.book_id, BookLoss.step, BookLoss.loss)
                .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                .join(RunKey, RunKey.run_pk == BookLoss.run_pk)
                .where(RunKey.run_id.in_(list(run_ids)))
            )
            clauses = []
            if loss_names:
                clauses.append(BookLossKey.book_id.in_([n[len(BOOK_LOSS_PREFIX) :] for n in loss_names]))
            clauses.extend(BookLossKey.book_id.like(_book_prefix_of(p) + "%") for p in loss_prefixes)
            if clauses:
                q = q.where(or_(*clauses))
            q = q.ext(distinct_on(RunKey.run_id, BookLossKey.book_id)).order_by(
                RunKey.run_id, BookLossKey.book_id, BookLoss.step.desc()
            )
            out.extend(
                {"run_id": r, "name": BOOK_LOSS_PREFIX + b, "step": st, "value": float(v), "metric_id": 0}
                for r, b, st, v in s.execute(q).all()
            )
    out.sort(key=lambda r: (r["run_id"], r["step"], r["metric_id"] or 0))
    return out


def history_rows(
    run_ids: list[str], prefixes: tuple[str, ...] = (), names: tuple[str, ...] = (), flat_after: str = ""
) -> list[dict]:
    """[{run_id, name, step, value}] for every row of the matching metrics of these runs, ordered by run, then step,
    then id (as `metrics_matching` and `metric_series` read one run). The names come from fleet.metric_latest, so the
    read is exact (run_id, name) index ranges, not a filter over each run's whole history; `loss/book/*` comes
    from the compact fleet.book_losses. `flat_after` drops a name with a further "/" after that prefix (the readers'
    `count("/") > 1` for grad_norm/layer_<i>)."""
    from sqlalchemy import or_, text

    from nothingup.viable import store

    if not run_ids or not (prefixes or names):
        return []
    loss_prefixes = tuple(p for p in prefixes if p.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(p))
    metric_prefixes = tuple(p for p in prefixes if p not in loss_prefixes)
    loss_names = [n for n in names if n.startswith(BOOK_LOSS_PREFIX)]
    metric_names = tuple(n for n in names if not n.startswith(BOOK_LOSS_PREFIX))
    out: list[dict] = []
    with store.session() as s:
        if metric_prefixes or metric_names:
            params: dict = {"runs": list(run_ids)}
            pred = _name_predicate("l.name", metric_prefixes, metric_names, params)
            flat = ""
            if flat_after:
                params["deeper"] = flat_after + "%/%"
                flat = " and l.name not like :deeper"
            rows = s.execute(
                text(
                    f"select m.run_id, m.name, m.step, m.value from fleet.metric_latest l"
                    f" join fleet.metrics m on m.run_id = l.run_id and m.name = l.name"
                    f" where l.run_id = any(:runs) and {pred}{flat}"
                    f" order by m.run_id, m.step, m.id"
                ),
                params,
            ).all()
            out.extend({"run_id": r, "name": n, "step": st, "value": v} for r, n, st, v in rows)
        if loss_names or loss_prefixes:
            q = (
                select(RunKey.run_id, BookLossKey.book_id, BookLoss.step, BookLoss.loss)
                .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                .join(RunKey, RunKey.run_pk == BookLoss.run_pk)
                .where(RunKey.run_id.in_(list(run_ids)))
            )
            clauses = []
            if loss_names:
                clauses.append(BookLossKey.book_id.in_([n[len(BOOK_LOSS_PREFIX) :] for n in loss_names]))
            clauses.extend(BookLossKey.book_id.like(_book_prefix_of(p) + "%") for p in loss_prefixes)
            if clauses:
                q = q.where(or_(*clauses))
            q = q.order_by(RunKey.run_id, BookLossKey.book_id, BookLoss.step)
            for r, b, st, v in s.execute(q).all():
                name = BOOK_LOSS_PREFIX + b
                if flat_after and name.startswith(flat_after) and "/" in name[len(flat_after) :]:
                    continue
                out.append({"run_id": r, "name": name, "step": st, "value": float(v)})
    out.sort(key=lambda r: (r["run_id"], r["step"], r["name"]))
    return out


def metric_names(run_id: str) -> list[str]:
    """A run's metric names, from fleet.metric_latest and the compact fleet.book_losses (sorted)."""
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        names = {n for (n,) in s.execute(text("select name from fleet.metric_latest where run_id = :r"), {"r": run_id})}
        run_pk = _book_run_pk(s, run_id)
        if run_pk is not None:
            names |= {
                BOOK_LOSS_PREFIX + b
                for (b,) in s.execute(
                    select(BookLossKey.book_id)
                    .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                    .where(BookLoss.run_pk == run_pk)
                    .distinct()
                )
            }
    return sorted(names)


def metrics_series_named(run_id: str, names: list[str]) -> dict[str, list]:
    """`metrics_series` for the named metrics only: {name: [[steps], [values]]}, the later row at one step standing."""
    from nothingup.viable import store

    out: dict[str, list] = {}
    if not names:
        return out
    books, other = _split_loss_names(names)
    with store.session() as s:
        if other:
            rows = s.execute(
                select(Metric.step, Metric.name, Metric.value)
                .where(Metric.run_id == run_id, Metric.name.in_(list(other)))
                .order_by(Metric.step, Metric.id)
            ).all()
            for step, name, value in rows:
                series = out.setdefault(name, [[], []])
                if series[0] and series[0][-1] == step:
                    series[1][-1] = value
                else:
                    series[0].append(step)
                    series[1].append(value)
        if books:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is not None:
                for bid, step, loss in _book_loss_rows(s, run_pk, book_ids=books):
                    series = out.setdefault(BOOK_LOSS_PREFIX + bid, [[], []])
                    series[0].append(step)
                    series[1].append(loss)
    return out


def runs_rows(run_ids: list[str] | None = None) -> list[dict]:
    """Rows of fleet.runs as `all_runs` gives them, newest first, optionally only these ids (one query)."""
    from nothingup.viable import store

    q = select(Run).order_by(Run.started.desc().nullslast())
    if run_ids is not None:
        q = q.where(Run.run_id.in_(list(run_ids)))
    with store.session() as s:
        return [{c: getattr(r, c) for c in _RUN_COLUMNS} for r in s.scalars(q)]


def first_artifacts(run_ids: list[str], kind: str) -> dict[str, dict]:
    """{run_id: {step, path, sha1, text}}: each run's first artifact of a kind (`artifact(..., latest=False)`), in one query."""
    from sqlalchemy import text

    from nothingup.viable import store

    if not run_ids:
        return {}
    with store.session() as s:
        rows = s.execute(
            text(
                "select distinct on (run_id) run_id, step, path, sha1, text from fleet.artifacts"
                " where run_id = any(:runs) and kind = :kind order by run_id, step, id"
            ),
            {"runs": list(run_ids), "kind": kind},
        ).mappings()
        return {r["run_id"]: {"step": r["step"], "path": r["path"], "sha1": r["sha1"], "text": r["text"]} for r in rows}


def recipe_book_counts(run_ids: list[str]) -> dict[str, int]:
    """{run_id: n_books} computed in SQL from each run's first `recipe` artifact (without shipping the JSON
    payload over the wire), falling back to `fleet.run_documents` for runs with no recipe artifact."""
    from sqlalchemy import text

    from nothingup.viable import store

    if not run_ids:
        return {}
    ids = list(run_ids)
    out: dict[str, int] = {}
    with store.session() as s:
        rows = s.execute(
            text(
                "select distinct on (run_id) run_id,"
                " case"
                "   when text like '{%' then coalesce((text::jsonb ->> 'n_books')::int,"
                "     jsonb_array_length(coalesce(text::jsonb -> 'books', '[]'::jsonb)))"
                "   when text like '[%' then jsonb_array_length(text::jsonb)"
                "   else null"
                " end as n_books"
                " from fleet.artifacts"
                " where run_id = any(:runs) and kind = 'recipe' and text <> ''"
                " order by run_id, step, id"
            ),
            {"runs": ids},
        ).mappings()
        for r in rows:
            if r["n_books"] is not None:
                out[r["run_id"]] = int(r["n_books"])
        missing = [rid for rid in ids if rid not in out]
        if missing and _table(s, "fleet.run_documents"):
            rd_rows = s.execute(
                text(
                    "select run_id, count(distinct document_id)::int as n_books"
                    " from fleet.run_documents"
                    " where run_id = any(:runs)"
                    " group by run_id"
                ),
                {"runs": missing},
            ).mappings()
            for r in rd_rows:
                if r["n_books"]:
                    out[r["run_id"]] = int(r["n_books"])
    return out


def artifacts_of_kind_many(run_ids: list[str], kind: str) -> dict[str, list[dict]]:
    """{run_id: [{step, text}]}: `artifacts_of_kind` for many runs in one query (step, then id, order)."""
    from sqlalchemy import text

    from nothingup.viable import store

    out: dict[str, list[dict]] = {}
    if not run_ids:
        return out
    with store.session() as s:
        for r in s.execute(
            text("select run_id, step, text from fleet.artifacts where run_id = any(:runs) and kind = :kind order by run_id, step, id"),
            {"runs": list(run_ids), "kind": kind},
        ).mappings():
            out.setdefault(r["run_id"], []).append({"step": r["step"], "text": r["text"]})
    return out


def history_of_pairs(pairs: list[tuple[str, str]]) -> list[dict]:
    """[{run_id, name, step, value}] for every row of these exact (run_id, name) pairs, ordered by run, then step,
    then id: one index range a pair, in one query."""
    from sqlalchemy import text

    from nothingup.viable import store

    if not pairs:
        return []
    with store.session() as s:
        rows = s.execute(
            text(
                "select m.run_id, m.name, m.step, m.value from unnest(cast(:runs as text[]), cast(:names as text[])) as p(run_id, name)"
                " join fleet.metrics m on m.run_id = p.run_id and m.name = p.name order by m.run_id, m.step, m.id"
            ),
            {"runs": [p[0] for p in pairs], "names": [p[1] for p in pairs]},
        ).all()
    return [{"run_id": r, "name": n, "step": st, "value": v} for r, n, st, v in rows]
