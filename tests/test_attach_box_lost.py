"""A box lost while `charter attach` watches it (18 December): after a deploy the charter that hires again is gone, and the
voyage must go back to the queue to sail from its last checkpoint, however often it happens."""

from __future__ import annotations

import contextlib
import signal
from types import SimpleNamespace

import pytest

from nothingup.viable.s1_operations import charter_poll as cp
from nothingup.viable.s1_operations import preemption
from nothingup.viable.s2_coordination import lanes
from nothingup.viable.s3star_audit import charter as s3star

RID = "r" * 40
PREEMPTED, HOST_LOST = "preempted: actual_status=exited", "host lost: gpu fault: Xid 79"


def row(event, at, **kw):
    return {"event": event, "run_id": RID, "instance": 7, "at": f"2026-12-18T{at}+00:00", **kw}


def line(routed=False):
    return lanes.Line("vast: flagship", "vast", "spec", "flagship", run_id=RID, name="flagship", routed=routed)


@pytest.mark.parametrize("status,lost", [(PREEMPTED, True), (HOST_LOST, True), ("home", False), ("failed (exit 1)", False),
                                         ("lost", False), ("recalled (SIGTERM)", False), ("", False), (None, False)])  # fmt: skip
def test_which_endings_are_a_lost_box(status, lost):
    assert preemption.box_lost(status) is lost


@pytest.fixture
def attached(monkeypatch):
    """`attach` with everything it touches faked: call it with what the watch says."""
    from nothingup.viable.s1_operations import box as box_mod
    from nothingup.viable.s1_operations import ckpt_home
    from nothingup.viable.s5_policy import charter as s5

    if not hasattr(signal, "SIGHUP"):
        pytest.skip("a recalled voyage is SIGTERM/SIGHUP: POSIX only")
    seen = {"pulls": 0, "released": []}
    hire = {"run_id": RID, "instance": 7, "name": "n", "dph": 0.5, "started": 1.0, "offer_type": "bid", "start_step": 0}
    monkeypatch.setattr(cp, "hired", lambda which: dict(hire))
    monkeypatch.setattr(s3star, "held_berths", lambda: set())
    monkeypatch.setattr(s5, "terms", lambda: {"max_instances": 1, "overrun": 1.5})
    monkeypatch.setattr(cp.s2, "berth", lambda n, name: contextlib.nullcontext())
    monkeypatch.setattr(cp.s2, "note", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_deadline", lambda h, t: 9e9)
    monkeypatch.setattr(cp, "_phase", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_register_home", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_drop_queued_home", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_release", lambda vast, h, status, rec, log: (seen["released"].append(status), (2.0, True))[1])
    monkeypatch.setattr(cp, "_close", lambda rec, h, status, ended, counts, log: {"status": status})
    monkeypatch.setattr(box_mod, "cleanup_box_store_env", lambda box, rid: None)
    monkeypatch.setattr(ckpt_home, "fetch_home", lambda *a, **k: [])

    def pull(*a, **k):
        seen["pulls"] += 1
        if preemption.box_lost(seen["status"]):
            raise OSError("no route to host")
        return {}

    monkeypatch.setattr(cp, "_last_pull", pull)

    def run(status):
        seen["status"] = status
        monkeypatch.setattr(cp, "_watch", lambda *a, **k: (status, {}))
        vast = SimpleNamespace(show=lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 22, "dph_total": 0.5})
        return cp.attach("r", vast=vast, box_factory=lambda i: SimpleNamespace(), log=lambda *a: None,
                         rec=SimpleNamespace(get_run=lambda rid: {"status": "finished"}))  # fmt: skip

    return run, seen


@pytest.mark.parametrize("status", [PREEMPTED, HOST_LOST])
def test_attach_closes_a_lost_box_without_pulling_from_it(attached, status):
    run, seen = attached
    assert run(status)["status"] == status and seen["pulls"] == 0
    assert seen["released"] == [status]  # what the coordinator reads to know the box was lost
    assert not cp.ended_well(status)


@pytest.mark.parametrize("status", ["home", "overran", "failed (exit 1)"])
def test_attach_still_pulls_from_a_box_that_is_there(attached, status):
    run, seen = attached
    assert run(status)["status"] == status and seen["pulls"] == 1


def ending(*releases, **kw):
    log = [row("hired", "01:00:00"), row("at sea", "01:10:00"), *releases]
    return lanes.how_it_ended(line(), 0.0, log=log, **kw)


@pytest.mark.parametrize("status", [PREEMPTED, HOST_LOST])
def test_a_box_lost_under_attach_is_its_own_ending_however_soon(status):
    assert ending(row("released", "09:00:00", status=status)) == "box-lost"
    assert ending(row("released", "01:12:00", status=status)) == "box-lost"  # within SANK_S: not `sank-at-once`


def test_the_other_endings_read_as_they_did():
    # `sail` releases its own lost boxes as `lost`, with the reason in `error`, and hires again itself
    assert ending(row("released", "09:00:00", status="lost", error=f"preempted: {PREEMPTED}")) == "voyage-failed"
    assert ending(row("released", "09:00:00", status="failed (exit 1)")) == "voyage-failed"
    assert ending(row("released", "09:00:00", status="recalled (SIGTERM)")) == "recalled"
    # an earlier lost box does not excuse a voyage that then failed, whatever order the log is read in
    late, early = row("released", "09:00:00", status="failed (exit 1)"), row("released", "05:00:00", status=PREEMPTED)
    assert ending(early, late) == ending(late, early) == "voyage-failed"


@pytest.mark.parametrize("routed", [False, True])
def test_a_lost_box_is_requeued_abroad_every_time_and_costs_no_retry(monkeypatch, routed):
    from nothingup.viable.s2_coordination import queue_store

    queued, saved = [], []
    monkeypatch.setattr(lanes, "how_it_ended", lambda *a, **k: "box-lost")
    monkeypatch.setattr(lanes, "_ship_of", lambda ln: "ship")
    monkeypatch.setattr(lanes, "_save_breaker_state", lambda lane, patch: saved.append(patch))
    monkeypatch.setattr(lanes, "_PINNED_RETRIED", set())
    monkeypatch.setattr(queue_store, "add", lambda text, **k: queued.append((text, k["top"])))
    failures: dict[str, int] = {"vast": 1}
    for _ in range(3):  # the pinned line's one retry would have dropped it at the second
        lanes._charter_ended("vast", {"line": line(routed), "since_ts": 0.0}, 1, failures, lambda m: None)
    assert queued == [("vast: flagship", True)] * 3  # as written: never `mac:`
    assert failures == {"vast": 1} and not saved and not lanes._PINNED_RETRIED
