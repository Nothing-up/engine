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
    Boolean,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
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
    "charter_stage",
    "launch_id",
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
    # deferred, and with no Python default: a database that has not had migration c1h4r7e8n9f0 has none of these,
    # and every run must still read and write there
    charter_stage: Mapped[int | None] = mapped_column(Integer, deferred=True)
    launch_id: Mapped[str | None] = mapped_column(Text, deferred=True)
    # folded in from fleet.launch_rows: the immutable launch snapshot on the run itself
    variant: Mapped[str | None] = mapped_column(Text, deferred=True)
    seed: Mapped[int | None] = mapped_column(Integer, deferred=True)
    parent_checkpoint: Mapped[str | None] = mapped_column(Text, deferred=True)
    token_cap: Mapped[int | None] = mapped_column(BigInteger, deferred=True)
    spend_cap: Mapped[float | None] = mapped_column(Numeric(14, 2), deferred=True)
    spec: Mapped[object | None] = mapped_column(JSONB, deferred=True)
    spec_sha1: Mapped[str | None] = mapped_column(Text, deferred=True)
    created_at: Mapped[object | None] = mapped_column(DateTime(timezone=True), deferred=True)
    created_by: Mapped[str | None] = mapped_column(Text, deferred=True)
    legacy: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false", deferred=True)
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

    __tablename__ = "run_artifacts"
    # One artifact of a kind at a path per step (2 December audit: 923 duplicate rows); a later write replaces it,
    # except `eval_error`, which keeps every error said at that step (`put_artifact_rows`).
    __table_args__ = (
        Index("run_artifacts_key", "run_id", "kind", "step", "path", unique=True),
        Index("run_artifacts_kind_run_step", "kind", "run_id", "step"),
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


def _bind_launch(s, row: dict) -> tuple[bool, bool]:
    """Carry the launch's own binding on the upsert and report `(exists, spec_unchanged)`.

    `fleet.create_launch_row` has already written the run's row, but Postgres checks the proposed INSERT row
    against runs_new_launch_required BEFORE it looks for the conflict, so a fold that leaves these columns NULL
    is refused even though the stored row has them all. Returning whether the row already existed with the same
    `spec_sha` lets heartbeat updates skip redundant `_bind_ship_base`/`_bind_stages`/`_bind_documents` savepoints."""
    if not row.get("run_id"):
        return False, False
    got = s.execute(
        select(
            Run.charter_key,
            Run.charter_version,
            Run.charter_stage,
            Run.launch_id,
            Run.spec_sha,
            Run.spec_json.is_not(None),
        ).where(Run.run_id == row["run_id"])
    ).first()
    if not got:
        return False, False
    charter_key, charter_version, charter_stage, launch_id, existing_spec_sha, has_spec_json = got
    if launch_id is not None:
        row["charter_key"], row["charter_version"], row["charter_stage"], row["launch_id"] = (
            charter_key,
            charter_version,
            charter_stage,
            launch_id,
        )
    incoming_spec_json = row.get("spec_json")
    incoming_spec_sha = row.get("spec_sha")
    spec_unchanged = not incoming_spec_json or (
        bool(has_spec_json) and bool(incoming_spec_sha) and incoming_spec_sha == existing_spec_sha
    )
    return True, spec_unchanged


def put_run(s, row: dict) -> None:
    """Upsert a runs row: a later call fills only the columns it carries (as SQLite's coalesce-on-conflict)."""
    row = {k: row.get(k) for k in (*RUN_COLUMNS, "ship_base_id", "licence_track")}
    row["spec_sha"] = row.get("spec_sha") or row.get("run_id")
    existed, spec_unchanged = _bind_launch(s, row)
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
    if existed and spec_unchanged and not row.get("ship_base_id") and not row.get("licence_track"):
        return
    _bind_ship_base(s, row)
    _bind_stages(s, row)
    _bind_documents(s, row)


_TABLE_EXISTS_CACHE: set[tuple[int, str]] = set()


def reset_table_cache() -> None:
    """Clear the cached `to_regclass` table-existence checks (for tests or after schema switches)."""
    _TABLE_EXISTS_CACHE.clear()


def _table(s, name: str) -> bool:
    """Whether the store has this table (a database the 1 December migration has not reached yet still writes runs).

    Positive results (`True`) are process-cached per `(id(engine), name)` to avoid repeating `to_regclass` round-trips
    on every `put_run()` heartbeat while still picking up newly created tables."""
    bind_key: int | None = None
    try:
        get_bind = getattr(s, "get_bind", None)
        bind = get_bind() if callable(get_bind) else None
        if bind is not None:
            bind = getattr(bind, "engine", bind)
            bind_key = id(bind)
            if (bind_key, name) in _TABLE_EXISTS_CACHE:
                return True
        exists = bool(s.scalar(text("select to_regclass(:name) is not null"), {"name": name}))
        if exists and bind_key is not None:
            _TABLE_EXISTS_CACHE.add((bind_key, name))
        return exists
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
        if sz == "9m" and ver == 9:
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
                "delete from fleet.run_artifacts a"
                " where a.run_id = :rid and a.kind = :kind"
                "   and a.step < (select max(b.step) from fleet.run_artifacts b where b.run_id = :rid and b.kind = :kind)"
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
    from nothingup.kernel import paths
    from nothingup.viable import store
    from nothingup.viable.ledger import connect as connect_ledger

    src = source or paths.ledger_path()
    con = connect_ledger(src, readonly=True)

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
        "select step, kind, path, sha1, text from run_artifacts where run_id=? order by rowid", [rid]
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
    from nothingup.kernel import paths
    from nothingup.viable import store
    from nothingup.viable.ledger import connect as connect_ledger

    src = source or paths.ledger_path()
    con = connect_ledger(src, readonly=True)
    runs = list(con.execute("select run_id, status from runs"))
    ok = True
    classes = {"metrics": Metric, "evals": Eval, "run_artifacts": Artifact}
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
        for cls in (Metric, Eval):
            self._s.execute(delete(cls).where(cls.run_id == run_id, cls.step > step))
        # receipts stay: what a hire built is a fact about that hire, whatever is trained again
        self._s.execute(delete(Artifact).where(Artifact.run_id == run_id, Artifact.step > step, Artifact.kind != "receipt"))
        delete_book_losses(self._s, run_id, after_step=step)
        self._commit()

    def clear_step(self, run_id: str, step: int, tables: tuple[str, ...] = ("evals",), sets=None) -> None:
        classes = {"metrics": Metric, "evals": Eval, "run_artifacts": Artifact, "artifacts": Artifact}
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



# Re-export read/query helpers so every existing `ledger_store.<fn>` import stays intact.
from nothingup.viable.ledger_queries import (  # noqa: E402, F401
    _RUN_COLUMNS,
    _name_predicate,
    all_runs,
    artifact,
    artifacts_of_kind,
    artifacts_of_kind_many,
    backfill_latest,
    evals,
    find_run,
    first_artifacts,
    get_run,
    get_run_by_name,
    history_of_pairs,
    history_rows,
    latest_artifact_text,
    latest_evals,
    latest_mismatches,
    latest_rows,
    metric_at,
    metric_max_ts,
    metric_names,
    metric_series,
    metrics_matching,
    metrics_max,
    metrics_named,
    metrics_series,
    metrics_series_named,
    recipe_book_counts,
    runs_by_ship,
    runs_meta,
    runs_rows,
)
