"""The fitout store: fitouts and their prechecks in Postgres, through the SQLAlchemy models (models.py), the
schema made and changed only by Alembic (migrations/). Owned by S3 control: the fitouts are the resources
every voyage draws on, and the prechecks are the bargain a fitout must keep before it may sail.

The database is Nothing Up's own local cluster (`data/postgres`, outside git: the ledger swap of 2026-11-07 18:11 is
why), on `localhost:5433`, database `thorp` (override with NOTHINGUP_PG). Started with:

    LC_ALL=en_US.UTF-8 /opt/homebrew/opt/postgresql@17/bin/pg_ctl -D data/postgres -l data/postgres.log \\
        -o "-p 5433 -k /tmp -c listen_addresses=localhost" start
    uv run alembic upgrade head
"""

from __future__ import annotations

import contextlib
import functools
import os

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from nothingup.kernel import config, paths
from nothingup.viable.s3_control.models import (
    Composition,
    Fitout,
    FitoutPrecheck,
    LibraryFact,
    PrecheckItem,
    PrecheckResult,
    Stage,
)

DEFAULT_URL = "postgresql://thorp@localhost:5433/thorp"


def url() -> str:
    """The store's address: NOTHINGUP_PG first, then the install's own choice (`data/config.json`).

    No silent fallback to localhost:5433: if neither NOTHINGUP_PG nor data/config.json names a store,
    fail loudly rather than accidentally writing to a local Postgres cluster.

    NOTHINGUP_PG_USER / NOTHINGUP_PG_PASSWORD replace the URL's credentials without rewriting the URL."""
    u = (
        os.environ.get("NOTHINGUP_PG", "").strip()
        or os.environ.get("THORP_PG", "").strip()
        or config.store_url()
    )
    if not u:
        raise RuntimeError(
            "No Postgres store configured: set NOTHINGUP_PG or write store.url in data/config.json."
        )
    user = os.environ.get("NOTHINGUP_PG_USER", "").strip()
    password = os.environ.get("NOTHINGUP_PG_PASSWORD", "")
    if user or password or ".postgres.database.azure.com" in u.lower():
        from sqlalchemy.engine import make_url

        parsed = make_url(u)
        if user:
            parsed = parsed.set(username=user)
        if password:
            parsed = parsed.set(password=password)
        if (
            parsed.host
            and ".postgres.database.azure.com" in parsed.host.lower()
            and "sslmode" not in parsed.query
        ):
            sslmode = os.environ.get("NOTHINGUP_PG_SSLMODE", "require").strip() or "require"
            ssl_params = {"sslmode": sslmode}
            if sslmode in ("verify-full", "verify-ca") and "sslrootcert" not in parsed.query:
                ssl_params["sslrootcert"] = os.environ.get("NOTHINGUP_PG_SSLROOTCERT", "system").strip() or "system"
            parsed = parsed.update_query_dict(ssl_params)
        u = parsed.render_as_string(hide_password=False)
    return u


def reset_engine() -> None:
    """Forget the cached engine (the store was switched from the settings page or the first run).
    A caller that still holds a session keeps it; new work opens the new store."""
    old = engine.cache_info()
    if old.currsize:
        with contextlib.suppress(Exception):
            engine().dispose()
    engine.cache_clear()


def _pool() -> tuple[int, int]:
    """(pool_size, max_overflow) per process, from the environment. Sized conservatively (5 + 5) so
    MacBook + Mac mini + coordinator + `dash --workers 2` stay comfortably within Azure Postgres B1ms/B2s
    connection caps, with NOTHINGUP_PG_POOL_SIZE / NOTHINGUP_PG_MAX_OVERFLOW to raise it for one process."""
    def whole(name: str, default: int) -> int:
        try:
            return max(int(os.environ.get(name, "")), 1)
        except (TypeError, ValueError):
            return default

    return whole("NOTHINGUP_PG_POOL_SIZE", 5), whole("NOTHINGUP_PG_MAX_OVERFLOW", 5)


def _pg_options() -> str:
    """Connection-level Postgres GUCs set once per connection (no per-query round-trips).

    Enforces `search_path=fleet,library,public`, `lock_timeout` (default 10s), and
    `idle_in_transaction_session_timeout` (default 60s) so stalled WAN clients cannot hold
    locks across Azure Postgres or block autovacuum / Alembic DDL.
    """
    opts = ["-c search_path=fleet,library,public"]
    lock_to = os.environ.get("NOTHINGUP_PG_LOCK_TIMEOUT", "10s").strip()
    idle_to = os.environ.get("NOTHINGUP_PG_IDLE_TX_TIMEOUT", "60s").strip()
    stmt_to = os.environ.get("NOTHINGUP_PG_STATEMENT_TIMEOUT", "").strip()
    if lock_to:
        opts.append(f"-c lock_timeout={lock_to}")
    if idle_to:
        opts.append(f"-c idle_in_transaction_session_timeout={idle_to}")
    if stmt_to:
        opts.append(f"-c statement_timeout={stmt_to}")
    return " ".join(opts)


@functools.cache
def engine():
    u = url()
    pool_size, max_overflow = _pool()
    # search_path + defensive timeouts once per connection, not a SET before every query (audit item 5);
    # PgLedger's unqualified SQLite-dialect reads resolve in s1. TCP keepalives + pool_pre_ping + pool_recycle
    # survive WAN/NAT idle drops against Azure Database for PostgreSQL (`psql-nothingup-ause`).
    return create_engine(
        u.replace("postgresql://", "postgresql+psycopg://", 1),
        pool_pre_ping=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_recycle=1800,
        connect_args={
            "application_name": os.environ.get("NOTHINGUP_PG_APP_NAME", "thorp"),
            "options": _pg_options(),
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        },
    )


def session() -> Session:
    return Session(engine(), expire_on_commit=False)


BASELINE_REVISION = "e5f6a7b8c9d0"  # the baseline SQL carries the 1 December bindings (run_stages, runs.charter_*, books.filetype)


def _resolve_migration_path(rel: str):
    from pathlib import Path

    p = paths.resolve(rel)
    if p.exists():
        return p
    alt = Path(__file__).resolve().parents[4] / rel
    if alt.exists():
        return alt
    return p


def _bootstrap_baseline() -> bool:
    """Fast-path load of `baseline_pg18.sql` on a completely empty database (< 0.5 s)."""
    baseline = _resolve_migration_path("migrations/baseline_pg18.sql")
    if not baseline.exists():
        return False
    with engine().connect() as conn:
        has_version = any(
            conn.execute(text("select to_regclass(:t)"), {"t": f"{s}.alembic_version"}).scalar()
            for s in ("public", "s3", "fitout")
        )
        if has_version:
            return False
        has_tables = (
            conn.execute(text("select to_regclass('metasystem.s3_fitouts')")).scalar() is not None
            or conn.execute(text("select to_regclass('metasystem.s3_fitouts')")).scalar() is not None
        )
        if has_tables:
            return False
        sql = baseline.read_text(encoding="utf-8")
        raw = conn.connection.driver_connection
        with raw.cursor() as cur:
            cur.execute(sql)
            cur.execute(
                "create table if not exists public.alembic_version (version_num varchar(32) not null primary key)"
            )
            cur.execute(
                "insert into public.alembic_version (version_num) values (%s) on conflict do nothing",
                (BASELINE_REVISION,),
            )
        conn.commit()
        return True


def migrate() -> None:
    """Bring the database to the latest models (fast baseline bootstrap + alembic upgrade head)."""
    from alembic import command
    from alembic.config import Config

    _bootstrap_baseline()
    cfg = Config(str(_resolve_migration_path("alembic.ini")))
    cfg.set_main_option("script_location", str(_resolve_migration_path("migrations")))
    command.upgrade(cfg, "head")


class SchemaBehind(RuntimeError):
    """The database has not been migrated to the migrations on disk."""


def _script_directory():
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config(str(_resolve_migration_path("alembic.ini")))
    cfg.set_main_option("script_location", str(_resolve_migration_path("migrations")))
    return ScriptDirectory.from_config(cfg)


def stored_revisions() -> set[str]:
    """The revision(s) the database says it is at: Alembic's version table in `public` (or legacy `s3`/`fitout`)."""
    with engine().connect() as c:
        for schema in ("public", "s3", "fitout"):
            if c.execute(text("select to_regclass(:t)"), {"t": f"{schema}.alembic_version"}).scalar():
                return {str(r) for r in c.execute(text(f"select version_num from {schema}.alembic_version")).scalars()}
    return set()


def assert_head() -> None:
    """Raise SchemaBehind unless the database is at (or beyond) the head of the migrations on disk.

    A request, a precheck or a CLI read used to call `migrate()` before it wrote, so a "save" click applied
    whatever migration files happened to be on disk, committed or not, in the middle of a voyage (18 November,
    audit 2.3: several sessions add migration files to this tree daily). Now nothing migrates on its own: the
    operator runs `alembic upgrade head` (from backend/), and this says so when it has not been done. A database
    that is *ahead* of this checkout (another checkout migrated it) is not an error."""
    scripts = _script_directory()
    heads = set(scripts.get_heads())
    have = stored_revisions()
    on_disk = {rev.revision for rev in scripts.walk_revisions()}
    known = {r for r in have if r in on_disk}
    if have - known:  # a revision this checkout has no file for: the database is ahead of it, which is fine
        return
    reached: set[str] = set()
    for r in known:
        reached |= {rev.revision for rev in scripts.iterate_revisions(r, "base")}
    if heads - reached:
        raise SchemaBehind(
            f"the database is at {', '.join(sorted(have)) or 'no revision'} and the migrations on disk are at "
            f"{', '.join(sorted(heads))}: run `alembic upgrade head` (from backend/) first. Nothing migrates "
            f"the database on its own any more."
        )


def put_fitout(f: dict, adopted: str = "") -> None:
    """A fitout (the saved form, thorp/fitouts.py) and its stages, written or replaced."""
    with session() as s, s.begin():
        row = s.get(Fitout, f["key"]) or Fitout(key=f["key"])
        row.name, row.aim, row.clean = f["name"], f.get("aim") or "", f["clean"]
        row.tokeniser, row.positions = dict(f.get("tokeniser") or {}), f.get("positions") or "rope"
        if adopted:
            row.adopted = adopted
        row.stages = [
            Stage(
                ordinal=i,
                phase=st["phase"],
                name=st["name"],
                library=st["shelf"],
                tokens=st.get("tokens"),
                selection=st.get("select") or "all",
                passes=st.get("passes") or 1,
                lr=st.get("lr"),
                tack=st.get("tack"),
                purpose=st.get("purpose") or "",
                compose=st.get("compose") or None,
            )
            for i, st in enumerate(f.get("stages") or [], 1)
        ]
        s.merge(row)


def put_items(items) -> None:
    """The precheck catalogue (prechecks.ITEMS), written or replaced item by item."""
    with session() as s, s.begin():
        for it in items:
            s.merge(
                PrecheckItem(
                    key=it.key,
                    name=it.name,
                    about=it.about,
                    system=it.system,
                    kind=it.kind,
                    measure=it.measure,
                    comparator=it.comparator,
                    threshold=it.threshold,
                    clean_version=it.clean_version,
                )
            )


def require(fitout_key: str, item_key: str, required: bool = True, note: str = "") -> None:
    with session() as s, s.begin():
        s.merge(FitoutPrecheck(fitout_key=fitout_key, item_key=item_key, required=required, note=note))


def record(fitout_key: str, item_key: str, value, passed: bool, evidence: dict, by: str) -> None:
    with session() as s, s.begin():
        s.add(
            PrecheckResult(
                fitout_key=fitout_key,
                item_key=item_key,
                value=None if value is None else float(value),
                passed=bool(passed),
                evidence=evidence,
                checked_by=by,
            )
        )


def readiness(fitout_key: str) -> dict | None:
    with engine().connect() as c:
        r = c.execute(
            text("select * from metasystem.s3_readiness where fitout_key = :k"), {"k": fitout_key}
        ).mappings().first()
        return dict(r) if r else None


def checklist(fitout_key: str) -> list[dict]:
    """The fitout's prechecks with each one's current reading, for the gate and the dashboard."""
    with engine().connect() as c:
        rows = c.execute(
            text(
                """select fp.item_key, fp.required, fp.note, i.name, i.about, i.system, i.kind, i.measure,
                          i.comparator, i.threshold, i.clean_version, r.value, r.passed, r.evidence,
                          r.checked_at, r.checked_by
                   from metasystem.s3_fitout_prechecks fp
                   join metasystem.s3_precheck_items i on i.key = fp.item_key
                   left join metasystem.s3_current_results r
                     on r.fitout_key = fp.fitout_key and r.item_key = fp.item_key
                   where fp.fitout_key = :k
                   order by fp.required desc, i.system, fp.item_key"""
            ),
            {"k": fitout_key},
        ).mappings()
        return [dict(r) for r in rows]


def set_status(fitout_key: str, status: str) -> None:
    with session() as s, s.begin():
        row = s.get(Fitout, fitout_key)
        if row is not None:
            row.status = status


def fitouts() -> list[dict]:
    with session() as s:
        return [
            {"key": f.key, "name": f.name, "clean": f.clean, "status": f.status}
            for f in s.scalars(select(Fitout).order_by(Fitout.created_at))
        ]


# ---- the library's facts and the compositions (thorp/library_facts.py, thorp/selection.py)
_FACT_COLUMNS = (
    "book", "title", "author", "source", "set", "language", "translated", "born", "died", "gate_death", "year",
    "year_basis", "kind", "kind_rule", "voice", "voice_rule", "ogden", "ogden_from", "words", "fetched", "held_out",
    "control", "title_key", "shelves",
)  # fmt: skip


def put_facts(rows: list[dict], fingerprint: str) -> int:
    """The library's facts, replaced whole (a book gone from the manifest is gone from the table)."""
    with session() as s, s.begin():
        s.execute(text("delete from library.facts"))
        s.add_all(LibraryFact(**{k: r[k] for k in _FACT_COLUMNS}, facts_fingerprint=fingerprint) for r in rows)
    return len(rows)


def facts_fingerprint() -> str | None:
    with engine().connect() as c:
        return c.execute(text("select max(facts_fingerprint) from library.facts")).scalar()


def record_composition(c: dict) -> int:
    with session() as s, s.begin():
        row = Composition(**c)
        s.add(row)
        s.flush()
        return row.id


def compositions(fitout_key: str | None = None, limit: int = 20) -> list[dict]:
    q = "select * from metasystem.s3_compositions" + (" where fitout_key = :k" if fitout_key else "") + " order by composed_at desc, id desc limit :n"
    with engine().connect() as c:
        return [dict(r) for r in c.execute(text(q), {"k": fitout_key, "n": limit}).mappings()]


def selections(fitout_key: str) -> list[dict]:
    """A fitout's stages with the selection each declares (None: its library is listed by hand)."""
    with engine().connect() as c:
        return [dict(r) for r in c.execute(
            text("select ordinal, name, library, compose from metasystem.s3_stages where fitout_key = :k order by ordinal"),
            {"k": fitout_key}).mappings()]  # fmt: skip
