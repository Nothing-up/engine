"""Berth leases and re-attach (16 December audit, finding 1): a ship whose charter died with its container is taken up
again; a lease another container still holds is not stolen; the audit releases nothing that is inside its deadline.

The lease SQL runs on SQLite always, and on a real Postgres too when `NOTHINGUP_TEST_PG` holds a SQLAlchemy URL for a
scratch database (`postgresql+psycopg://user@127.0.0.1:5432/scratch`)."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session

from nothingup.viable.s2_coordination import charter as s2
from nothingup.viable.s2_coordination import lanes, leases
from nothingup.viable.s3star_audit import charter as s3star

try:
    import fcntl  # noqa: F401

    FLOCK = True
except ImportError:  # Windows
    FLOCK = False
needs_flock = pytest.mark.skipif(not FLOCK, reason="the lock-file berth is an flock: POSIX only")

PG = os.environ.get("NOTHINGUP_TEST_PG", "").strip()
SQLITE_DDL = [
    "CREATE TABLE IF NOT EXISTS metasystem.s2_berth_leases (slot INTEGER PRIMARY KEY, run_id TEXT NOT NULL, holder TEXT NOT NULL, "
    "acquired_at DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS metasystem.s2_berth_leases_run_id ON s2_berth_leases (run_id)",
]
PG_DDL = [
    "CREATE SCHEMA IF NOT EXISTS metasystem",
    "DROP TABLE IF EXISTS metasystem.s2_berth_leases",
    "CREATE TABLE metasystem.s2_berth_leases (slot INTEGER PRIMARY KEY, run_id TEXT NOT NULL, holder TEXT NOT NULL, "
    "acquired_at DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL)",
    "CREATE UNIQUE INDEX s2_berth_leases_run_id ON metasystem.s2_berth_leases (run_id)",
]


@pytest.fixture(params=["sqlite", *(["postgres"] if PG else [])])
def db(request, tmp_path, pg_url):
    if request.param == "sqlite":
        # a file per test and a connection per thread (the lease renewer runs on its own thread), with the `metasystem`
        # schema attached to every connection, as Postgres has it for all of them
        engine = create_engine(f"sqlite:///{tmp_path / 'main.db'}", connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def attach(conn, _):
            conn.execute(f"ATTACH DATABASE '{tmp_path / 'meta.db'}' AS metasystem")

        ddl = SQLITE_DDL
    else:
        engine, ddl = create_engine(pg_url), PG_DDL
    with engine.begin() as c:
        for stmt in ddl:
            c.exec_driver_sql(stmt)

    @contextlib.contextmanager
    def session():
        s = Session(engine, expire_on_commit=False)
        try:
            yield s
            s.commit()
        except BaseException:
            s.rollback()
            raise
        finally:
            s.close()

    yield session
    engine.dispose()


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


# ------------------------------------------------------------------ the lease table


def test_a_berth_is_taken_renewed_and_given_up(db):
    clock = Clock()
    slot = leases.acquire(2, "run-a", "host1:10:aa", session=db, now=clock)
    assert slot == 0
    assert [r["run_id"] for r in leases.live(session=db, now=clock)] == ["run-a"]
    clock.t += 100
    assert leases.renew(slot, "host1:10:aa", session=db, now=clock) is True
    assert leases.renew(slot, "someone-else", session=db, now=clock) is False
    leases.release(slot, "someone-else", session=db)  # not theirs to give up
    assert leases.holder_of("run-a", session=db, now=clock)["holder"] == "host1:10:aa"
    leases.release(slot, "host1:10:aa", session=db)
    assert leases.live(session=db, now=clock) == []


def test_every_berth_taken_refuses(db):
    clock = Clock()
    assert leases.acquire(2, "a", "h:1:x", session=db, now=clock) == 0
    assert leases.acquire(2, "b", "h:2:x", session=db, now=clock) == 1
    with pytest.raises(leases.NoBerth, match="every berth is taken"):
        leases.acquire(2, "c", "h:3:x", session=db, now=clock)


def test_a_lease_nobody_renews_lapses_and_its_berth_is_free(db):
    clock = Clock()
    leases.acquire(1, "dead-run", "old-container:7:x", session=db, now=clock)
    clock.t += leases.TTL_S - 1
    with pytest.raises(leases.NoBerth):
        leases.acquire(1, "new-run", "new-container:1:y", session=db, now=clock)
    clock.t += 2  # now past its time-to-live
    assert leases.live(session=db, now=clock) == []
    assert leases.acquire(1, "new-run", "new-container:1:y", session=db, now=clock) == 0
    assert [r["run_id"] for r in leases.live(session=db, now=clock)] == ["new-run"]


def test_a_run_a_live_charter_holds_cannot_be_taken_by_another(db):
    """The new container's `attach` must not watch a ship the draining container's charter is still watching."""
    clock = Clock()
    leases.acquire(5, "run-a", "old:10:aa", session=db, now=clock)
    with pytest.raises(leases.LeaseHeld, match="already sailing") as e:
        leases.acquire(5, "run-a", "new:1:bb", session=db, now=clock)
    assert e.value.holder == "old:10:aa"
    assert leases.acquire(5, "run-b", "new:1:bb", session=db, now=clock) == 1  # others sail on
    clock.t += leases.TTL_S + 1  # the old container is gone
    assert leases.acquire(5, "run-a", "new:1:bb", session=db, now=clock) in (0, 2)  # taken up by the new holder


def test_the_same_holder_may_take_its_run_again(db):
    clock = Clock()
    a = leases.acquire(3, "run-a", "h:1:x", session=db, now=clock)
    assert leases.acquire(3, "run-a", "h:1:x", session=db, now=clock) in (a, 0, 1, 2)
    assert len(leases.live(session=db, now=clock)) == 1


def test_a_container_exiting_lapses_its_leases_at_once(db):
    clock = Clock()
    leases.acquire(5, "a", "box-1:10:aa", session=db, now=clock)
    leases.acquire(5, "b", "box-1:11:bb", session=db, now=clock)
    leases.acquire(5, "c", "box-2:12:cc", session=db, now=clock)
    assert leases.expire_host("box-1", session=db, now=clock) == 2
    assert leases.live_run_ids(session=db, now=clock) == {"c"}  # the other container's charter is untouched
    assert leases.expire_host("box-1", session=db, now=clock) == 0


def test_hold_renews_on_a_thread_and_releases_at_the_end(db):
    clock = Clock()
    said: list[str] = []
    with leases.hold(2, "run-a", ttl=100, renew_s=0.01, session=db, now=clock, log=said.append) as slot:
        first = leases.live(session=db, now=clock)[0]["expires_at"]
        clock.t += 50
        time.sleep(0.15)  # a few beats
        assert leases.live(session=db, now=clock)[0]["expires_at"] > first
        assert slot == 0
    assert leases.live(session=db, now=clock) == []
    assert not said


def test_hold_is_given_up_when_the_block_raises(db):
    with pytest.raises(RuntimeError), leases.hold(1, "run-a", renew_s=60, session=db):
        raise RuntimeError("the voyage failed")
    assert leases.live(session=db) == []


def wait_for(said: list[str], needle: str, seconds: float = 2.0) -> bool:
    end = time.time() + seconds
    while time.time() < end and not any(needle in m for m in said):
        time.sleep(0.01)
    return any(needle in m for m in said)


def test_a_lapsed_lease_nobody_took_is_simply_renewed(db):
    clock = Clock()
    said: list[str] = []
    with leases.hold(1, "run-a", ttl=10, renew_s=0.01, session=db, now=clock, log=said.append):
        clock.t += 100  # the store was away and the lease lapsed, but nobody wanted the berth
        time.sleep(0.1)
        assert [r["run_id"] for r in leases.live(session=db, now=clock)] == ["run-a"]
    assert not said


def test_a_vanished_lease_row_is_taken_again(db):
    clock = Clock()
    said: list[str] = []
    with leases.hold(1, "run-a", ttl=10, renew_s=0.01, session=db, now=clock, log=said.append):
        with db() as s:
            s.execute(text("delete from metasystem.s2_berth_leases"))  # e.g. a table reset while the store was away
        assert wait_for(said, "taken again")
        assert [r["run_id"] for r in leases.live(session=db, now=clock)] == ["run-a"]


def test_a_lease_another_charter_took_is_said_to_be_lost(db):
    clock = Clock()
    said: list[str] = []
    with leases.hold(1, "run-a", ttl=10, renew_s=0.01, session=db, now=clock, log=said.append):
        with db() as s:
            s.execute(text("update metasystem.s2_berth_leases set run_id = 'run-b', holder = 'thief:1:x'"))
        assert wait_for(said, "LEASE LOST")


# ------------------------------------------------------------------ the berth (leases + lock files)


@needs_flock
def test_berth_without_a_store_is_the_lock_file_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(leases, "available", lambda: False)
    monkeypatch.setattr(s2, "lock_dir", lambda: tmp_path)
    with s2.berth(1, "run-a") as i:
        assert i == 0
        with pytest.raises(s2.NoBerth), s2.berth(1, "run-b"):
            pass
    with s2.berth(1, "run-b") as i:  # free again once the first ended
        assert i == 0


@needs_flock
def test_berth_with_a_store_holds_a_lease_and_the_lock_file(tmp_path, db, monkeypatch):
    monkeypatch.setattr(leases, "available", lambda: True)
    monkeypatch.setattr(leases, "_session", db)
    monkeypatch.setattr(s2, "lock_dir", lambda: tmp_path)
    with s2.berth(2, "run-a"):
        assert leases.live_run_ids() == {"run-a"}
        with pytest.raises(leases.LeaseHeld), s2.berth(2, "run-a"):
            pass  # another charter for the same run: refused by the lease, though the lock file is free
    assert leases.live_run_ids() == set()


@needs_flock
def test_berth_refused_by_the_lease_does_not_leave_a_lock_file_held(tmp_path, db, monkeypatch):
    monkeypatch.setattr(leases, "available", lambda: True)
    monkeypatch.setattr(leases, "_session", db)
    monkeypatch.setattr(s2, "lock_dir", lambda: tmp_path)
    leases.acquire(1, "other", "elsewhere:1:x", session=db)  # the only berth, held by another container
    with pytest.raises(s2.NoBerth), s2.berth(1, "run-a"):
        pass
    assert s3star._lock_files_held() == set() or "run-a" not in s3star._lock_files_held()


@needs_flock
def test_a_store_that_fails_lets_the_voyage_sail_on_its_lock_file(tmp_path, monkeypatch):
    monkeypatch.setattr(leases, "available", lambda: True)
    monkeypatch.setattr(s2, "lock_dir", lambda: tmp_path)

    def broken():
        raise ConnectionError("postgres is away")

    monkeypatch.setattr(leases, "_session", broken)
    said: list[str] = []
    with s2.berth(1, "run-a", log=said.append) as i:
        assert i == 0
    assert any("lock file alone" in m for m in said)


@needs_flock
def test_held_berths_sees_a_lease_from_another_container(tmp_path, db, monkeypatch):
    monkeypatch.setattr(leases, "available", lambda: True)
    monkeypatch.setattr(leases, "_session", db)
    leases.acquire(5, "run-in-another-container", "other:1:x", session=db)
    assert "run-in-another-container" in s3star.held_berths()


# ------------------------------------------------------------------ the audit never releases a sound voyage

NOW = 2_000_000.0


def hire(**kw):
    return {"instance": 7, "run_id": "run-a", "started": NOW - 3600, "quote_hours": 5.0, "dph": 2.6, **kw}


def test_a_ship_inside_its_deadline_is_not_released(monkeypatch):
    from nothingup.viable.s1_operations import charter_poll
    from nothingup.viable.s5_policy import charter as s5

    monkeypatch.setattr(s5, "terms", lambda: {"overrun": 1.5})
    monkeypatch.setattr(charter_poll, "_deadline", lambda h, t: NOW + 3 * 3600)
    why = s3star.not_yet_orphan(hire(), {"id": 7}, NOW)
    assert why and "inside its deadline" in why


def test_a_ship_past_its_deadline_and_grace_is_released(monkeypatch):
    from nothingup.viable.s1_operations import charter_poll
    from nothingup.viable.s5_policy import charter as s5

    monkeypatch.setattr(s5, "terms", lambda: {"overrun": 1.5})
    monkeypatch.setattr(charter_poll, "_deadline", lambda h, t: NOW - s3star.ORPHAN_GRACE_S - 1)
    assert s3star.not_yet_orphan(hire(), {"id": 7}, NOW) is None
    monkeypatch.setattr(charter_poll, "_deadline", lambda h, t: NOW - s3star.ORPHAN_GRACE_S + 60)
    assert s3star.not_yet_orphan(hire(), {"id": 7}, NOW)  # grace not over yet


def test_a_hire_with_no_deadline_is_never_released_by_the_audit(monkeypatch):
    from nothingup.viable.s1_operations import charter_poll
    from nothingup.viable.s5_policy import charter as s5

    def none(h, t):
        raise charter_poll.NotAttachable("no quote on record")

    monkeypatch.setattr(s5, "terms", lambda: {"overrun": 1.5})
    monkeypatch.setattr(charter_poll, "_deadline", none)
    assert "no deadline" in s3star.not_yet_orphan(hire(), {"id": 7}, NOW)


def test_a_young_stray_is_left_for_the_charter_that_is_hiring_it():
    assert s3star.not_yet_orphan(None, {"id": 9, "start_date": NOW - 120}, NOW)
    assert s3star.not_yet_orphan(None, {"id": 9, "start_date": NOW - s3star.STRAY_MIN_AGE_S - 1}, NOW) is None
    assert "no start date" in s3star.not_yet_orphan(None, {"id": 9}, NOW)  # no start date: it cannot be aged, so it is held back


class AuditVast:
    def __init__(self, instances):
        self._i, self.released = instances, []

    def instances(self):
        return self._i

    def release(self, i):
        self.released.append(i)

    def credit(self):
        return 10.0


def run_audit(monkeypatch, *, force, deadline_in):
    from nothingup.viable.s1_operations import charter_poll
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import charter as s5

    monkeypatch.setattr(time, "time", lambda: NOW)
    monkeypatch.setattr(s3star, "held_berths", lambda: set())  # no charter holds it: every container's is gone
    monkeypatch.setattr(s3, "out_now", lambda rows=None, warm=False: [hire(name="x")])
    monkeypatch.setattr(s3, "record", lambda *a, **k: None)
    monkeypatch.setattr(s3, "fold_billed", lambda: 0)
    monkeypatch.setattr(s3, "week_spent", lambda: 0.0)
    monkeypatch.setattr(s3star, "_found", lambda *a, **k: None)
    monkeypatch.setattr(s5, "terms", lambda: {"overrun": 1.5, "weekly_budget": 30})
    monkeypatch.setattr(charter_poll, "_deadline", lambda h, t: NOW + deadline_in)
    vast = AuditVast([{"id": 7, "label": "thorp:run-a", "actual_status": "running", "dph_total": 2.6, "gpu_name": "H100 SXM"}])
    res = s3star.audit(vast, release_orphans=True, force=force, log=lambda *a: None)
    return vast, res


def test_audit_with_release_leaves_a_voyage_inside_its_deadline(monkeypatch):
    """Turning `auto_release_orphans` on used to destroy a healthy voyage whose charter lived in another container."""
    vast, res = run_audit(monkeypatch, force=False, deadline_in=2 * 3600)
    assert vast.released == [] and res["released"] == [] and res["orphans"] == [7]
    assert "inside its deadline" in res["held_back"][7]


def test_audit_releases_one_past_its_deadline(monkeypatch):
    vast, res = run_audit(monkeypatch, force=False, deadline_in=-3 * 3600)
    assert vast.released == [7] and res["released"] == [7] and res["held_back"] == {}


def test_a_person_releasing_by_hand_waits_for_nothing(monkeypatch):
    vast, res = run_audit(monkeypatch, force=True, deadline_in=2 * 3600)
    assert vast.released == [7]


# ------------------------------------------------------------------ re-attach


def hire_out(**kw):
    return {"instance": 7, "run_id": "run-a", "name": "x", **kw}


RUNNING = {"actual_status": "running", "ssh_host": "h", "ssh_port": 22}


def decide(**kw):
    args = {"out_now": lambda: [hire_out()], "lease_of": lambda rid: None, "show": lambda i: RUNNING}
    args.update(kw)
    return lanes.reattach_decision("run-a", **args)


def test_a_ship_that_is_up_with_no_charter_is_attached():
    what, why, h = decide()
    assert what == "attach" and h["instance"] == 7


def test_a_live_lease_from_the_draining_container_makes_it_wait():
    what, why, _ = decide(lease_of=lambda rid: {"holder": "old-container:10:aa"})
    assert what == "wait" and "old-container" in why


def test_no_ship_out_is_the_old_rule():
    assert decide(out_now=lambda: [hire_out(run_id="another")])[0] == "none"


def test_a_ship_vast_no_longer_has_is_the_old_rule():
    from nothingup.viable.s1_operations.vast import VastError

    def gone(i):
        raise VastError("GET /x: 404 not found", status=404)

    assert decide(show=gone)[0] == "none"
    assert decide(show=lambda i: {"actual_status": "exited"})[0] == "none"


def test_vast_not_answering_waits_rather_than_writing_the_voyage_off():
    from nothingup.viable.s1_operations.vast import VastUnreachable

    def down(i):
        raise VastUnreachable("GET: blip")

    what, why, _ = decide(show=down)
    assert what == "wait" and "could not be asked" in why


def test_an_unreadable_store_is_the_old_rule():
    def boom():
        raise RuntimeError("no Postgres store configured")

    assert decide(out_now=boom)[0] == "none"


def line(run_id="run-a"):
    return SimpleNamespace(text="vast: spec-a", name="spec-a", run_id=run_id, kind="spec", lane="vast", routed=False)


class FakeProc:
    def __init__(self, pid=4242):
        self.pid = pid
        self.args = None

    def poll(self):
        return None


def test_attach_is_started_in_its_own_session_and_seated(tmp_path, monkeypatch):
    seen = {}

    def spawn(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return FakeProc()

    monkeypatch.setattr(lanes, "_children", set())
    running: dict = {"vast": []}
    said: list[str] = []
    got = lanes._try_reattach("vast", line(), 11, "2026-12-16T10:00:00", 1_000.0, 0, running, said.append, tmp_path, [],
                              decide=lambda rid: ("attach", "up", hire_out()), spawn=spawn)  # fmt: skip
    assert got == "attached"
    assert seen["cmd"][-4:] == ["charter", "attach", "run-a"][-3:] or seen["cmd"][-3:] == ["charter", "attach", "run-a"]
    assert seen["kw"]["start_new_session"] is True
    seat = running["vast"][0]
    assert seat["proc"].pid == 4242 and seat["row"] == 11 and seat["since_ts"] == 1_000.0
    assert any("took it up" in m for m in said)
    assert (tmp_path / "data" / "runs" / "attach-run-a.out").exists()


def test_a_wait_is_deferred_and_nothing_is_started(tmp_path):
    running: dict = {"vast": []}
    deferred: list = []
    got = lanes._try_reattach("vast", line(), 11, "t", 1.0, 0, running, lambda m: None, tmp_path, deferred,
                              decide=lambda rid: ("wait", "its lease is live", hire_out()),
                              spawn=lambda *a, **k: pytest.fail("must not start"))  # fmt: skip
    assert got == "deferred" and len(deferred) == 1 and running["vast"] == []


def test_the_retry_attaches_once_the_old_containers_lease_has_lapsed(tmp_path, monkeypatch):
    monkeypatch.setattr(lanes, "_children", set())
    running: dict = {"vast": []}
    deferred = [{"lane": "vast", "ln": line(), "row": 11, "started": "t", "started_ts": 1.0, "slot": 0, "first": 100.0}]
    answers = iter([("wait", "lease live", hire_out()), ("wait", "lease live", hire_out()), ("attach", "up", hire_out())])
    decide_ = lambda rid: next(answers)  # noqa: E731
    for _ in range(2):
        lanes.retry_reattach(deferred, running, tmp_path / "done.txt", tmp_path, lambda m: None, decide=decide_, spawn=lambda *a, **k: FakeProc(), now=200.0)
        assert len(deferred) == 1 and running["vast"] == []
    lanes.retry_reattach(deferred, running, tmp_path / "done.txt", tmp_path, lambda m: None, decide=decide_, spawn=lambda *a, **k: FakeProc(), now=200.0)
    assert deferred == [] and len(running["vast"]) == 1


def test_the_retry_gives_up_on_a_lease_that_never_lapses(tmp_path, monkeypatch):
    recorded = []
    monkeypatch.setattr(lanes, "_record", lambda done, text, started, status, row=None: recorded.append((text, status, row)))
    monkeypatch.setattr(lanes, "_outcome", lambda *a, **k: "lost")
    monkeypatch.setattr(lanes, "alert", lambda *a, **k: None)
    deferred = [{"lane": "vast", "ln": line(), "row": 11, "started": "t", "started_ts": 1.0, "slot": 0, "first": 100.0}]
    lanes.retry_reattach(deferred, {"vast": []}, tmp_path / "d", tmp_path, lambda m: None,
                         decide=lambda rid: ("wait", "lease live", hire_out()), now=100.0 + lanes.REATTACH_WAIT_S + 1)  # fmt: skip
    assert deferred == [] and recorded == [("vast: spec-a", "lost", 11)]


def test_a_ship_that_went_while_waiting_is_recorded_lost(tmp_path, monkeypatch):
    recorded = []
    monkeypatch.setattr(lanes, "_record", lambda done, text, started, status, row=None: recorded.append(status))
    monkeypatch.setattr(lanes, "_outcome", lambda *a, **k: "lost")
    monkeypatch.setattr(lanes, "alert", lambda *a, **k: None)
    deferred = [{"lane": "vast", "ln": line(), "row": 11, "started": "t", "started_ts": 1.0, "slot": 0, "first": time.time()}]
    lanes.retry_reattach(deferred, {"vast": []}, tmp_path / "d", tmp_path, lambda m: None, decide=lambda rid: ("none", "gone", None))
    assert deferred == [] and recorded == ["lost"]


def test_adopt_takes_a_dead_charters_ship_up_instead_of_writing_it_off(tmp_path, monkeypatch):
    """The end-to-end case of the audit: a coordinator starts, finds an at-sea row whose process is in the old container,
    and the voyage's ship is still out."""
    from nothingup.viable.s2_coordination import queue_store

    row = {"id": 11, "text": "vast: spec-a", "pid": 31, "name": "spec-a", "run_id": "run-a", "lane": "vast", "started": "2026-12-16T10:00:00",
           "started_ts": 1_000.0, "seat": 0}  # fmt: skip
    monkeypatch.setattr(queue_store, "at_sea", lambda: [row])
    monkeypatch.setattr(queue_store, "set_pid", lambda *a, **k: None)
    monkeypatch.setattr(lanes, "_alive", lambda pid: False)  # its pid lives in a container that is gone
    monkeypatch.setattr(lanes, "_read_procs", lambda root: [])
    monkeypatch.setattr(lanes, "parse", lambda text, specs: SimpleNamespace(text=text, name="spec-a", run_id="run-a", kind="spec", lane="vast", routed=False, payload="spec-a"))
    monkeypatch.setattr(lanes, "lane_names", lambda: ["mac", "vast"])
    monkeypatch.setattr(lanes, "kind_of", lambda lane: "charter" if lane == "vast" else "local")
    monkeypatch.setattr(lanes, "_children", set())
    monkeypatch.setattr(lanes, "reattach_decision", lambda rid, **k: ("attach", "up", hire_out()))
    monkeypatch.setattr(lanes, "_spawn_attach", lambda ln, lane, slot, root, spawn=None: FakeProc(777))
    recorded = []
    monkeypatch.setattr(lanes, "_record", lambda *a, **k: recorded.append(a))
    running: dict = {"mac": [], "vast": []}
    lanes._adopt(running, tmp_path, tmp_path / "done.txt", tmp_path, lambda m: None, deferred=[])
    assert recorded == []  # not written to the history as lost
    assert [s["proc"].pid for s in running["vast"]] == [777]


def test_adopt_still_writes_off_a_charter_whose_ship_is_gone(tmp_path, monkeypatch):
    from nothingup.viable.s2_coordination import queue_store

    row = {"id": 11, "text": "vast: spec-a", "pid": 31, "name": "spec-a", "run_id": "run-a", "lane": "vast", "started": "t", "started_ts": 1.0, "seat": 0}
    monkeypatch.setattr(queue_store, "at_sea", lambda: [row])
    monkeypatch.setattr(lanes, "_alive", lambda pid: False)
    monkeypatch.setattr(lanes, "_read_procs", lambda root: [])
    monkeypatch.setattr(lanes, "parse", lambda text, specs: SimpleNamespace(text=text, name="spec-a", run_id="run-a", kind="spec", lane="vast", routed=False, payload="spec-a"))
    monkeypatch.setattr(lanes, "lane_names", lambda: ["mac", "vast"])
    monkeypatch.setattr(lanes, "kind_of", lambda lane: "charter" if lane == "vast" else "local")
    monkeypatch.setattr(lanes, "reattach_decision", lambda rid, **k: ("none", "gone", None))
    monkeypatch.setattr(lanes, "_outcome", lambda *a, **k: "lost")
    monkeypatch.setattr(lanes, "alert", lambda *a, **k: None)
    recorded = []
    monkeypatch.setattr(lanes, "_record", lambda done, text, started, status, row=None: recorded.append(status))
    lanes._adopt({"mac": [], "vast": []}, Path("."), Path("done.txt"), Path("."), lambda m: None, deferred=[])
    assert recorded == ["lost"]


def test_the_leader_lock_probe_gives_the_lock_back():
    from nothingup.viable.s2_coordination import supervisor

    class Conn:
        def __init__(self, free):
            self.free, self.calls = free, []

        def execute(self, sql, params=None):
            self.calls.append(sql.split("(")[0].strip())
            return SimpleNamespace(fetchone=lambda: (self.free,))

        def close(self):
            self.calls.append("close")

    free, held = Conn(True), Conn(False)
    assert supervisor.coordinator_up(lambda: free) is False and "SELECT pg_advisory_unlock" in free.calls
    assert supervisor.coordinator_up(lambda: held) is True and "SELECT pg_advisory_unlock" not in held.calls
    assert supervisor.coordinator_up(lambda: (_ for _ in ()).throw(OSError("down"))) is None


def test_two_charters_starting_together_each_get_their_own_berth(db):
    """Two charters starting together for different runs each get their own slot."""
    got: list[int] = []
    lock = threading.Lock()

    def take(run):
        slot = leases.acquire(2, run, f"h:{run}:x", session=db)
        with lock:
            got.append(slot)

    ts = [threading.Thread(target=take, args=(f"run-{i}",)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(got) == [0, 1]


# ------------------------------------------------------------------ the review's findings (PR #1)


def racy_session(db):
    """A session whose insert loses a race for the run's unique lease: another process took it a moment earlier."""
    from sqlalchemy.exc import IntegrityError

    @contextlib.contextmanager
    def session():
        with db() as s:
            real = s.execute

            def execute(stmt, params=None):
                if "insert into" in str(stmt):
                    raise IntegrityError(str(stmt), params, Exception("duplicate key value violates unique constraint s2_berth_leases_run_id"))
                return real(stmt, params)

            s.execute = execute  # type: ignore[method-assign]
            yield s

    return session


def test_losing_the_race_for_a_run_is_a_held_lease_not_a_database_error(db):
    """H3: the run id is unique, so two processes taking it at once left one with an IntegrityError that `best_effort` swallowed,
    sailing the voyage on a lock file: two containers, one voyage."""
    with pytest.raises(leases.LeaseHeld, match="already sailing"):
        leases.acquire(2, "run-a", "h:1:x", session=racy_session(db))


def test_a_lost_race_refuses_the_voyage_rather_than_sailing_it_on_a_lock_file(db, tmp_path, monkeypatch):
    monkeypatch.setattr(leases, "available", lambda: True)
    monkeypatch.setattr(leases, "_session", racy_session(db))
    monkeypatch.setattr(s2, "lock_dir", lambda: tmp_path)
    with pytest.raises(s2.NoBerth), s2.berth(2, "run-a"):
        pytest.fail("the voyage must not sail")


def test_no_berth_does_not_commit_the_delete_of_the_runs_lapsed_row(db):
    """H3: `NoBerth` was raised outside the transaction, so the delete of this run's own lapsed lease was committed even though
    no berth was taken."""
    clock = Clock()
    with db() as s:
        s.execute(text("insert into metasystem.s2_berth_leases (slot, run_id, holder, acquired_at, expires_at) values (5, 'run-a', 'old:1:x', 1, 2)"))
    leases.acquire(1, "other", "o:1:y", session=db, now=clock)  # the only berth, live
    with pytest.raises(leases.NoBerth):
        leases.acquire(1, "run-a", "new:2:z", session=db, now=clock)
    with db() as s:
        assert s.execute(text("select count(*) from metasystem.s2_berth_leases where run_id = 'run-a'")).scalar() == 1


def test_a_lease_taken_again_on_another_berth_is_the_one_renewed_and_released(db):
    """H3: the renewer threw away the slot `acquire` gave it back, so after a lapse it renewed and released the wrong berth."""
    clock = Clock()
    with leases.hold(2, "run-a", ttl=100, renew_s=0.01, session=db, now=clock, log=lambda m: None) as slot:
        assert slot == 0
        with db() as s:  # a rival takes berth 0 from under it
            s.execute(text("delete from metasystem.s2_berth_leases"))
            s.execute(text("insert into metasystem.s2_berth_leases (slot, run_id, holder, acquired_at, expires_at) values (0, 'run-b', 'rival:1:r', 1, :e)"),
                      {"e": clock.t + 10_000})  # fmt: skip

        def mine():
            return next((r for r in leases.live(session=db, now=clock) if r["run_id"] == "run-a"), None)

        end = time.time() + 3
        while time.time() < end and not (mine() and mine()["slot"] == 1):
            time.sleep(0.01)
        assert mine() and mine()["slot"] == 1, "it did not take berth 1"
        first = mine()["expires_at"]
        clock.t += 50
        end = time.time() + 3
        while time.time() < end and mine()["expires_at"] <= first:
            time.sleep(0.01)
        assert mine()["expires_at"] > first, "berth 1 was not renewed"
    assert [r["run_id"] for r in leases.live(session=db, now=clock)] == ["run-b"]  # released its own berth, left the rival's
