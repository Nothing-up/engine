"""The one store: Nothing Up's records in Postgres (DECISIONS.md, "One store: Postgres, by the viable system"; the
tables in thorp/viable/records.py and s3_control/models.py, made by Alembic).

- **One engine**, from NOTHINGUP_PG (or postgresql://thorp@localhost:5433/thorp), shared with the fitout store.
- **No silent fallback.** When Postgres cannot be reached, `session()` raises `StoreDown`: the S3 gate cannot record
  its decision and so does not make one (the voyage does not sail), and the dashboard says the store is down. No
  reader goes back to the old files; a cut-over file is renamed `*.imported` and nothing reads it.
- **The one exception is a hired box's papers.** A GPU hired from Vast.ai cannot reach this Mac's Postgres on
  localhost. The charter writes the S5 state the gate needs (`papers_for_box`) into a file carried aboard, and the
  box runs with NOTHINGUP_PAPERS set to it: there the gate reads its policies from the papers and writes its decisions
  beside them (`papers_log`), and S1's charter brings that log home into `metasystem.s3_gate_decisions` when the ship docks
  (`fold_gate_log`). Named in the environment, never chosen because the database was down.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from nothingup.kernel import config

log = logging.getLogger("nothingup.viable.store")

DEFAULT_URL = "postgresql://thorp@localhost:5433/thorp"

try:
    from sqlalchemy import create_engine
    from sqlalchemy.exc import InterfaceError, OperationalError
    from sqlalchemy.orm import Session
except ModuleNotFoundError:  # hired GPU box without Postgres/SQLAlchemy (store.papers() path only)
    create_engine = None  # type: ignore[assignment]
    InterfaceError = OperationalError = RuntimeError  # type: ignore[misc, assignment]
    Session = None  # type: ignore[misc, assignment]


class StoreDown(RuntimeError):
    """Postgres could not be reached; nothing is recorded or read elsewhere instead."""


def url() -> str:
    """The store's address: NOTHINGUP_PG (or THORP_PG fallback), then data/config.json.

    NOTHINGUP_PG_USER / NOTHINGUP_PG_PASSWORD replace credentials without rewriting the URL.
    """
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
    """Forget the cached SQLAlchemy engine after switching store configuration."""
    old = engine.cache_info()
    if old.currsize:
        with contextlib.suppress(Exception):
            engine().dispose()
    engine.cache_clear()


def _pool() -> tuple[int, int]:
    """(pool_size, max_overflow) per process, defaulting conservatively to (2, 2) for small Postgres tiers."""

    def whole(name: str, default: int) -> int:
        try:
            return max(int(os.environ.get(name, "")), 1)
        except (TypeError, ValueError):
            return default

    return whole("NOTHINGUP_PG_POOL_SIZE", 2), whole("NOTHINGUP_PG_MAX_OVERFLOW", 2)


def _pg_options() -> str:
    """Connection-level Postgres GUCs set once per connection."""
    opts = ["-c search_path=fleet,library,public"]
    lock_to = os.environ.get("NOTHINGUP_PG_LOCK_TIMEOUT", "10s").strip()
    idle_to = os.environ.get("NOTHINGUP_PG_IDLE_TX_TIMEOUT", "60s").strip()
    raw_stmt = os.environ.get("NOTHINGUP_PG_STATEMENT_TIMEOUT")
    if raw_stmt is None:
        stmt_to = "30s"
    else:
        stmt_to = raw_stmt.strip()
        if stmt_to.lower() in ("0", "off", "false", "none"):
            stmt_to = "0"
    if lock_to:
        opts.append(f"-c lock_timeout={lock_to}")
    if idle_to:
        opts.append(f"-c idle_in_transaction_session_timeout={idle_to}")
    if stmt_to:
        opts.append(f"-c statement_timeout={stmt_to}")
    return " ".join(opts)


@functools.cache
def engine():
    if create_engine is None:
        raise ModuleNotFoundError("sqlalchemy is required for Postgres access")
    u = url()
    pool_size, max_overflow = _pool()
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


@contextlib.contextmanager
def session():
    """A session in one transaction, committed on leaving; bounded 3-attempt retry on transient WAN drops before StoreDown."""
    import time

    tries = max(1, int(os.environ.get("NOTHINGUP_PG_RETRIES", "3") or 3))
    base_wait = float(os.environ.get("NOTHINGUP_PG_RETRY_WAIT_S", "0.1") or 0.1)
    s: Session | None = None
    tx = None
    for attempt in range(tries):
        try:
            s = Session(engine(), expire_on_commit=False)
            tx = s.begin()
            tx.__enter__()
            # Probe checkout inside retry loop when connecting over WAN so stale TLS sockets retry cleanly
            s.connection()
            break
        except (OperationalError, InterfaceError) as e:
            if s is not None:
                with contextlib.suppress(Exception):
                    s.close()
            s = None
            tx = None
            if attempt + 1 < tries:
                wait_s = base_wait * (2**attempt)
                log.warning(
                    "pg transient error on checkout (attempt %d/%d), retrying in %.2fs: %r",
                    attempt + 1,
                    tries,
                    wait_s,
                    getattr(e, "orig", e),
                    extra={
                        "event": "pg.retry",
                        "attempt": attempt + 1,
                        "tries": tries,
                        "wait_s": round(wait_s, 3),
                    },
                )
                time.sleep(wait_s)
                continue
            safe_url = _safe(url())
            log.error(
                "pg store unreachable (%s): %r",
                safe_url,
                getattr(e, "orig", e),
                extra={"event": "pg.down", "pg": safe_url},
            )
            raise StoreDown(f"the store (Postgres, {safe_url}) cannot be reached: {getattr(e, 'orig', e)!r}") from e
    assert s is not None and tx is not None
    try:
        yield s
    except BaseException as exc:
        with contextlib.suppress(Exception):
            tx.__exit__(type(exc), exc, exc.__traceback__)
        with contextlib.suppress(Exception):
            s.close()
        if isinstance(exc, (OperationalError, InterfaceError)):
            safe_url = _safe(url())
            log.error(
                "pg store failed during transaction (%s): %r",
                safe_url,
                getattr(exc, "orig", exc),
                extra={"event": "pg.down", "pg": safe_url},
            )
            raise StoreDown(f"the store (Postgres, {safe_url}) cannot be reached: {getattr(exc, 'orig', exc)!r}") from exc
        raise
    else:
        try:
            tx.__exit__(None, None, None)
        except (OperationalError, InterfaceError) as e:
            safe_url = _safe(url())
            log.error(
                "pg store failed on commit (%s): %r",
                safe_url,
                getattr(e, "orig", e),
                extra={"event": "pg.down", "pg": safe_url},
            )
            raise StoreDown(f"the store (Postgres, {safe_url}) cannot be reached: {getattr(e, 'orig', e)!r}") from e
        finally:
            with contextlib.suppress(Exception):
                s.close()


@contextlib.contextmanager
def _read_conn():
    """A lightweight autocommit read-only connection (no Session/BEGIN/COMMIT overhead), with bounded WAN retry."""
    import time

    tries = max(1, int(os.environ.get("NOTHINGUP_PG_RETRIES", "3") or 3))
    base_wait = float(os.environ.get("NOTHINGUP_PG_RETRY_WAIT_S", "0.1") or 0.1)
    conn = None
    for attempt in range(tries):
        try:
            conn = engine().connect().execution_options(isolation_level="AUTOCOMMIT")
            break
        except (OperationalError, InterfaceError) as e:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
            conn = None
            if attempt + 1 < tries:
                wait_s = base_wait * (2**attempt)
                log.warning(
                    "pg transient error on read checkout (attempt %d/%d), retrying in %.2fs: %r",
                    attempt + 1,
                    tries,
                    wait_s,
                    getattr(e, "orig", e),
                    extra={
                        "event": "pg.retry",
                        "attempt": attempt + 1,
                        "tries": tries,
                        "wait_s": round(wait_s, 3),
                    },
                )
                time.sleep(wait_s)
                continue
            safe_url = _safe(url())
            log.error(
                "pg store unreachable (%s): %r",
                safe_url,
                getattr(e, "orig", e),
                extra={"event": "pg.down", "pg": safe_url},
            )
            raise StoreDown(f"the store (Postgres, {safe_url}) cannot be reached: {getattr(e, 'orig', e)!r}") from e
    assert conn is not None
    try:
        yield conn
    except (OperationalError, InterfaceError) as exc:
        safe_url = _safe(url())
        log.error(
            "pg store failed during read (%s): %r",
            safe_url,
            getattr(exc, "orig", exc),
            extra={"event": "pg.down", "pg": safe_url},
        )
        raise StoreDown(f"the store (Postgres, {safe_url}) cannot be reached: {getattr(exc, 'orig', exc)!r}") from exc
    finally:
        with contextlib.suppress(Exception):
            conn.close()


def rows(sql: str, **params) -> list[dict]:
    """The rows of one read, as dicts: `rows("select * from fleet.ships where size = :s", s="9m")`."""
    from sqlalchemy import text

    with _read_conn() as conn:
        return [dict(r._mapping) for r in conn.execute(text(sql), params)]


def one(sql: str, **params) -> dict | None:
    """The first row of one read, or None."""
    got = rows(sql, **params)
    return got[0] if got else None


def scalar(sql: str, **params):
    """The scalar value of the first column of the first row of one read, or None."""
    from sqlalchemy import text

    with _read_conn() as conn:
        return conn.execute(text(sql), params).scalar()


def _safe(u: str) -> str:
    """The URL without a password, for messages."""
    if "@" in u and ":" in u.split("@")[0].split("//")[-1]:
        head, tail = u.split("@", 1)
        return head.rsplit(":", 1)[0] + ":***@" + tail
    return u


def ping() -> str | None:
    """None when the store answers, else why not (for the dashboard's 'the store is down')."""
    from sqlalchemy import text

    try:
        with session() as s:
            s.execute(text("select 1"))
        return None
    except StoreDown as e:
        return str(e)


def available() -> bool:
    """True when Postgres/SQLAlchemy is configured for this process (false on papers-only GPU boxes)."""
    if create_engine is None or aboard() or papers() is not None:
        return False
    try:
        return bool(url())
    except Exception:
        return False


# ---------------------------------------------------------------- a hired box's papers


def papers() -> Path | None:
    """The papers this process sails under (a hired box), or None at home."""
    p = os.environ.get("NOTHINGUP_PAPERS")
    return Path(p) if p else None


def aboard() -> bool:
    """Whether this process is a hired box (`NOTHINGUP_SHIP_LOG` set: Box.launch sets it beside NOTHINGUP_PAPERS), which keeps its
    own SQLite log, ledger and register. The ONE answer the switches ask (`NOTHINGUP_LEDGER_PG`, `NOTHINGUP_LIBRARY_PG`,
    `NOTHINGUP_QUEUE_PG`: `ledger._use_pg`, `manifest._pg`, `queue_store.enabled`) before their own override, and the only
    place that may make a SQLite file on its own (18 November, the audit's 4.4: a mis-set switch at home created an empty
    `ledger.sqlite` and `manifest.sqlite` and read nothing from them, silently)."""
    return os.environ.get("NOTHINGUP_SHIP_LOG", "").strip().lower() in ("1", "true", "yes")


def read_papers() -> dict:
    p = papers()
    if p is None:
        raise RuntimeError("not sailing under papers (NOTHINGUP_PAPERS is not set)")
    return json.loads(p.read_text(encoding="utf-8"))


def papers_log() -> Path:
    """Where a box's gate writes its decisions: beside its papers."""
    p = papers()
    assert p is not None
    return p.with_name(p.stem + ".gate-log.jsonl")


def papers_for_box() -> dict:
    """What a voyage aboard reads, from the store: S5's switches, exceptions and charter terms, S1's frozen stores and
    the sizes (fleet reads the ladder as it is imported, so every evaluator that imports it needs them)."""
    from nothingup.viable import liberty_machine

    return {"written": datetime.now().astimezone().isoformat(timespec="seconds"),
            "switches": liberty_machine._enforcement(), "exceptions": liberty_machine._exceptions(), "charter_terms": _charter_overrides(), "stores": _stores(), "sizes": _sizes()}  # fmt: skip


def _sizes() -> list[dict]:
    from nothingup.viable import ship_store

    return ship_store.sizes()


def _stores() -> dict:
    from nothingup.viable import stores

    return stores.stores()


def _charter_overrides() -> dict:
    from nothingup.viable.s5_policy import charter as s5

    return s5.overrides()


def fold_gate_log(path: Path, source: str) -> int:
    """A box's gate decisions, brought home into metasystem.s3_gate_decisions (each once: a line already folded is skipped)."""
    from nothingup.viable import liberty_machine

    if not path.exists():
        return 0
    n = 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        n += liberty_machine.insert_gate_decision(r, source=source, once=True)
    return n
