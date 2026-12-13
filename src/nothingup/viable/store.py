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
import json
import logging
import os
from datetime import datetime
from pathlib import Path

log = logging.getLogger("nothingup.viable.store")

try:
    from sqlalchemy.exc import InterfaceError, OperationalError
    from sqlalchemy.orm import Session
except ModuleNotFoundError:  # hired GPU box without Postgres/SQLAlchemy (store.papers() path only)
    InterfaceError = OperationalError = RuntimeError  # type: ignore[misc, assignment]
    Session = None  # type: ignore[misc, assignment]

class StoreDown(RuntimeError):
    """Postgres could not be reached; nothing is recorded or read elsewhere instead."""


def url() -> str:
    from nothingup.viable.s3_control import fitout_store

    return fitout_store.url()


def engine():
    from nothingup.viable.s3_control import fitout_store

    return fitout_store.engine()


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


def rows(sql: str, **params) -> list[dict]:
    """The rows of one read, as dicts: `rows("select * from fleet.ships where size = :s", s="9m")`. One transaction."""
    from sqlalchemy import text

    with session() as s:
        return [dict(r._mapping) for r in s.execute(text(sql), params)]


def one(sql: str, **params) -> dict | None:
    """The first row of one read, or None."""
    got = rows(sql, **params)
    return got[0] if got else None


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
