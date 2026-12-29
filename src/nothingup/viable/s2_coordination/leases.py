"""S2: the berths, as leases in Postgres (16 December audit, finding 1).

A charter holds a berth from its quote to its ship's release, so that no more ships are hired than the terms allow and
so that a ship is watched by one charter only. The berth was a lock file in the container's temporary folder, which
nothing outside that container can see. When the coordinator's container was replaced (a deploy, a restart, a scale
event) every charter in it died with its ship still hired, the new container saw no berth held, and the ship billed
until a person ran `thorp charter attach`.

A lease is a row in `metasystem.s2_berth_leases`: one per berth slot, naming the run and the process that holds it, with
an `expires_at` its holder pushes forward every `RENEW_S`. A holder that dies stops renewing, and its lease lapses
after `TTL_S`; a holder that exits cleanly deletes it. Anyone can read who is sailing what: `live()`.

Times are epoch seconds (`DOUBLE PRECISION`), so the same statements run on Postgres and on SQLite (the tests).
A row is never an advisory lock: a lock vanishes silently with its connection, a lease only by running out."""

from __future__ import annotations

import contextlib
import os
import socket
import threading
import time
import uuid

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

TABLE = "metasystem.s2_berth_leases"
TTL_S = 180.0  # a lease nobody renews lapses this long after its last renewal
RENEW_S = 30.0  # how often a live holder pushes it forward


class NoBerth(RuntimeError):
    """Every berth is taken: no more ships may be hired at once than the terms allow."""


class LeaseHeld(NoBerth):
    """Another live process holds this run's lease: a charter is sailing it."""

    def __init__(self, run_id: str, holder: str, expires_at: float):
        super().__init__(f"a charter is already sailing {run_id[:12]} ({holder}, its lease runs to {time.strftime('%H:%M:%S', time.localtime(expires_at))})")
        self.run_id, self.holder, self.expires_at = run_id, holder, expires_at


def _session():
    from nothingup.viable import store

    return store.session()


def available() -> bool:
    """Whether leases can be kept: a Postgres store is configured and this is not a hired box. A coordinator without one
    (a test, a laptop with a local store) keeps its berths as lock files only."""
    try:
        from nothingup.viable import store

        if store.aboard() or store.papers():
            return False
        store.url()  # raises when no Postgres is configured
        return True
    except Exception:  # noqa: BLE001
        return False


def holder_id() -> str:
    """Who holds a lease: this host (a container's name), process and run of the process, so one container's leases can
    be told apart from another's, and a process that restarted from its own earlier self."""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def acquire(max_slots: int, run_id: str, holder: str, *, ttl: float = TTL_S, session=None, now=time.time) -> int:
    """Take a free slot for `run_id` (a slot whose lease has lapsed is free) and return its number. A run's own earlier
    lease (expired, or this holder's) is replaced. Raises `LeaseHeld` when another live holder has the run, and
    `NoBerth` when every slot is held."""
    session = session or _session
    t = float(now())
    with session() as s:
        mine = s.execute(
            text(f"select slot, holder, expires_at from {TABLE} where run_id = :rid"), {"rid": run_id}
        ).first()
        if mine is not None:
            if mine[1] != holder and float(mine[2]) >= t:
                raise LeaseHeld(run_id, str(mine[1]), float(mine[2]))
            s.execute(text(f"delete from {TABLE} where run_id = :rid"), {"rid": run_id})
        for slot in range(max(1, int(max_slots))):
            try:
                got = s.execute(
                    text(
                        f"insert into {TABLE} (slot, run_id, holder, acquired_at, expires_at) "
                        "values (:slot, :rid, :h, :t, :exp) "
                        "on conflict (slot) do update set run_id = excluded.run_id, holder = excluded.holder, "
                        f"acquired_at = excluded.acquired_at, expires_at = excluded.expires_at "
                        f"where {TABLE}.expires_at < :t returning slot"
                    ),
                    {"slot": slot, "rid": run_id, "h": holder, "t": t, "exp": t + ttl},
                ).first()
            except IntegrityError as e:
                # another process took this run's lease between our look at it and our insert (the run id is unique): a charter
                # is sailing it. Raised as such, not as a database error `best_effort` would swallow and sail on a lock file
                raise LeaseHeld(run_id, "another charter (taken as this one asked)", t + ttl) from e
            if got is not None:
                return int(got[0])
        # inside the `with`: the session rolls back, so the delete of this run's own lapsed row above is not committed when
        # no berth was taken after all
        raise NoBerth(f"every berth is taken ({max_slots} ship(s) hired at once is the limit)")


def renew(slot: int, holder: str, *, ttl: float = TTL_S, session=None, now=time.time) -> bool:
    """Push a lease forward. False when it is no longer this holder's (it lapsed and another took it)."""
    session = session or _session
    t = float(now())
    with session() as s:
        got = s.execute(
            text(f"update {TABLE} set expires_at = :exp where slot = :slot and holder = :h returning slot"),
            {"exp": t + ttl, "slot": slot, "h": holder},
        ).first()
    return got is not None


def release(slot: int, holder: str, *, session=None) -> None:
    """Give a lease up (only this holder's)."""
    session = session or _session
    with session() as s:
        s.execute(text(f"delete from {TABLE} where slot = :slot and holder = :h"), {"slot": slot, "h": holder})


def live(*, session=None, now=time.time) -> list[dict]:
    """The leases in force: [{slot, run_id, holder, expires_at}], by slot."""
    session = session or _session
    t = float(now())
    with session() as s:
        rows = s.execute(
            text(f"select slot, run_id, holder, expires_at from {TABLE} where expires_at >= :t order by slot"),
            {"t": t},
        ).all()
    return [{"slot": r[0], "run_id": r[1], "holder": r[2], "expires_at": float(r[3])} for r in rows]


def lapsed_since(run_id: str, *, session=None, now=time.time) -> float | None:
    """When the lease on `run_id` lapsed, if its row is still there (a row stays until another charter takes its slot)
    and it has lapsed; None for a live lease, or none on record. The S3* sweep's money alarm reads how long a ship has
    gone unwatched from this."""
    session = session or _session
    with session() as s:
        row = s.execute(text(f"select expires_at from {TABLE} where run_id = :rid"), {"rid": run_id}).first()
    if row is None or float(row[0]) >= float(now()):
        return None
    return float(row[0])


def live_run_ids(**kw) -> set[str]:
    return {r["run_id"] for r in live(**kw)}


def holder_of(run_id: str, **kw) -> dict | None:
    """The live lease on `run_id`, or None."""
    return next((r for r in live(**kw) if r["run_id"] == run_id), None)


def expire_host(host: str | None = None, *, session=None, now=time.time) -> int:
    """Lapse, at once, every lease held from this host: the container is going away and its charters with it, so the
    coordinator that follows may take their ships up without waiting out `TTL_S`. Returns the leases lapsed."""
    session = session or _session
    host = host or socket.gethostname()
    with session() as s:
        t = float(now())
        got = s.execute(
            text(f"update {TABLE} set expires_at = :lapsed where holder like :p and expires_at >= :now returning slot"),
            {"lapsed": t - 1.0, "now": t, "p": f"{host}:%"},
        ).all()
    return len(got)


@contextlib.contextmanager
def hold(
    max_slots: int,
    run_id: str,
    *,
    ttl: float = TTL_S,
    renew_s: float = RENEW_S,
    session=None,
    now=time.time,
    log=print,
    lost_event: threading.Event | None = None,
    on_lost=None,
):
    """Hold a berth for the length of the block, renewing its lease on a thread; yields the slot. The lease is
    deleted when the block ends, however it ends. When a lease is permanently lost, `lost_event` is set and
    `on_lost(run_id, err)` is invoked so the charter can halt safely."""
    holder = holder_id()
    slot = acquire(max_slots, run_id, holder, ttl=ttl, session=session, now=now)
    held = {"slot": slot}  # the berth it is on now: a lapsed lease taken again may come back on another one
    stop = threading.Event()
    lease_lost = lost_event if lost_event is not None else threading.Event()

    def beat() -> None:
        while not stop.wait(renew_s):
            try:
                if not renew(held["slot"], holder, ttl=ttl, session=session, now=now):
                    try:  # it lapsed while the store was away: take the same run's berth again if nobody has
                        held["slot"] = acquire(max_slots, run_id, holder, ttl=ttl, session=session, now=now)
                        log(f"charter: the berth lease for {run_id[:12]} had lapsed and was taken again")
                    except NoBerth as e:
                        log(f"charter: LEASE LOST for {run_id[:12]}: {e}")
                        lease_lost.set()
                        if on_lost is not None:
                            with contextlib.suppress(Exception):
                                on_lost(run_id, e)
                        return
            except Exception as e:  # noqa: BLE001 - the store being away for one beat costs nothing: the TTL covers it
                log(f"charter: lease renewal failed ({e.__class__.__name__}: {e}); trying again in {renew_s:.0f}s")

    th = threading.Thread(target=beat, daemon=True, name="thorp-berth-lease")
    th.start()
    try:
        yield slot
    finally:
        stop.set()
        th.join(timeout=2)
        with contextlib.suppress(Exception):
            release(held["slot"], holder, session=session)


@contextlib.contextmanager
def best_effort(max_slots: int, run_id: str, log=print, *, lost_event: threading.Event | None = None, on_lost=None):
    """`hold` where a store is configured, else nothing (yields None). A refusal (`NoBerth`) is raised; a store that
    cannot be reached for the first take lets the voyage sail on its lock file alone, said, rather than not sail."""
    with contextlib.ExitStack() as stack:
        slot = None
        if available():
            try:
                slot = stack.enter_context(hold(max_slots, run_id, log=log, lost_event=lost_event, on_lost=on_lost))
            except NoBerth:
                raise
            except Exception as e:  # noqa: BLE001
                log(f"charter: no berth lease could be taken ({e.__class__.__name__}: {e}); sailing on this host's lock file alone")
        yield slot
