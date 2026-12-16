"""Findings of the review of PR #1 that are not about checkpoints, leases or alerts (which are tested beside those): a
re-attached voyage is watched as a sailed one is and says how it ended, the Vast audit leaves other providers' ships alone, a
voyage at sea whose heartbeat has stopped is swept as lost."""

from __future__ import annotations

import argparse
import contextlib
import signal
from types import SimpleNamespace

import pytest

from nothingup.viable import run_state
from nothingup.viable.s1_operations import charter_poll as cp
from nothingup.viable.s2_coordination import lanes
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s3star_audit import charter as s3star

# ------------------------------------------------------------------ C6: attach


@pytest.mark.parametrize("status,ok", [
    ("home", True), ("overran", True), ("stopped: too slow for the budget", True),
    ("failed (exit 1)", False), ("failed (stalled: no new step for 10 min)", False), ("host lost: gpu fault: Xid 79", False),
    ("came in unfinished", False), ("lost", False), ("preempted: exited", False), ("", False), (None, False),
])  # fmt: skip
def test_which_endings_are_good_enough_for_a_zero_exit(status, ok):
    assert cp.ended_well(status) is ok


@pytest.mark.parametrize("status,code", [("home", 0), ("overran", 0), ("failed (exit 1)", 1), ("host lost: gone", 1), ("came in unfinished", 1)])
def test_charter_attach_exits_non_zero_when_the_voyage_ended_badly(monkeypatch, capsys, status, code):
    """C6: it returned 0 whatever happened, so the coordinator reset its breaker and raised no alert for a re-attached voyage that failed."""
    from nothingup import cli
    from nothingup.viable.s1_operations import charter

    monkeypatch.setattr(cli, "_materialize_vast_ssh_keys", lambda: None)
    monkeypatch.setattr(charter, "attach", lambda target: {"run_id": "r", "status": status})
    assert cli._cmd_charter(argparse.Namespace(charter_cmd="attach", target="r")) == code


class Box:
    def __init__(self):
        self.env, self.cleaned = {}, False
        self.multiplexed = False

    def enable_multiplex(self):
        self.multiplexed = True


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="a recalled voyage is SIGTERM/SIGHUP: POSIX only")
def test_attach_watches_vast_and_the_hires_own_kind_as_sail_does(monkeypatch):
    """C6: `attach` called `_watch` without `vast=` or `offer_type=`, switching off both Vast checks (a 404 and a taken-back bid), and
    left the box's scoped store credentials behind."""
    from nothingup.viable.s1_operations import box as box_mod
    from nothingup.viable.s5_policy import charter as s5

    seen: dict = {}
    hire = {"run_id": "r" * 40, "instance": 7, "name": "n", "dph": 0.5, "started": 1.0, "offer_type": "bid", "start_step": 0}
    vast = SimpleNamespace(show=lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 22, "dph_total": 0.5})
    monkeypatch.setattr(cp, "hired", lambda which: dict(hire))
    monkeypatch.setattr(s3star, "held_berths", lambda: set())
    monkeypatch.setattr(s5, "terms", lambda: {"max_instances": 1, "overrun": 1.5, "ssh_multiplex": True})
    monkeypatch.setattr(cp.s2, "berth", lambda n, name: contextlib.nullcontext())
    monkeypatch.setattr(cp.s2, "note", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_deadline", lambda h, t: 9e9)
    monkeypatch.setattr(cp, "_watch", lambda *a, **k: (seen.update(kw=k), ("home", {}))[1])
    monkeypatch.setattr(cp, "_phase", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_last_pull", lambda *a, **k: {})
    monkeypatch.setattr(cp, "_register_home", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_drop_queued_home", lambda *a, **k: None)
    monkeypatch.setattr(cp, "_release", lambda *a, **k: (2.0, True))
    monkeypatch.setattr(cp, "_close", lambda rec, hire, status, ended, counts, log: {"status": status})
    monkeypatch.setattr(box_mod, "cleanup_box_store_env", lambda box, rid: setattr(box, "cleaned", True))
    from nothingup.viable.s1_operations import ckpt_home

    monkeypatch.setattr(ckpt_home, "fetch_home", lambda *a, **k: [])
    box = Box()
    rec = SimpleNamespace(get_run=lambda rid: {"status": "finished"})
    out = cp.attach("r", vast=vast, box_factory=lambda inst: box, rec=rec, log=lambda *a: None)
    assert out["status"] == "home"
    assert seen["kw"]["vast"] is vast and seen["kw"]["offer_type"] == "bid"
    assert box.multiplexed is True and box.cleaned is True


# ------------------------------------------------------------------ C7: the Vast audit reads Vast's ships only

def hire_row(run_id, **kw):
    return {"event": "hired", "run_id": run_id, "dph": 0.5, "started": 1.0, "gpu": "RTX 4090", **kw}


ROWS = [
    hire_row("a", instance=7, provider="vast", instance_ref="7"),
    hire_row("b", instance=-123, provider="au-dc", instance_ref="-123"),
    hire_row("c", provider="runpod", instance_ref="i-9"),
    hire_row("d", instance=9),  # from before the column: Vast's
]


def test_vast_ships_leaves_other_providers_out():
    assert sorted(h["run_id"] for h in s3.vast_ships(ROWS)) == ["a", "d"]
    assert sorted(h["run_id"] for h in s3.out_now(ROWS)) == ["a", "b", "c", "d"]  # the cap on ships at once still counts every provider's


class AuditVast:
    def __init__(self):
        self.released = []

    def instances(self):
        return []  # Vast lists none of the above

    def release(self, i):
        self.released.append(i)

    def credit(self):
        return 1.0


def test_audit_does_not_call_another_providers_ship_a_ghost_or_crash_on_a_string_ref(monkeypatch):
    """C7: au-dc's hires were read as ghosts and released over and over (without a provider, so they never closed), and a string
    ref made `int(h["instance"])` raise KeyError."""
    from nothingup.viable.s5_policy import charter as s5

    recorded = []
    monkeypatch.setattr(s3star, "held_berths", lambda: set())
    monkeypatch.setattr(s3, "out_now", lambda rows=None, warm=False: ROWS)
    monkeypatch.setattr(s3, "record", lambda event, **k: recorded.append((event, k)))
    monkeypatch.setattr(s3, "fold_billed", lambda: [])
    monkeypatch.setattr(s3, "week_spent", lambda: 0.0)
    monkeypatch.setattr(s3star, "_found", lambda *a, **k: None)
    monkeypatch.setattr(s5, "terms", lambda: {"weekly_budget": 30})
    res = s3star.audit(AuditVast(), release_orphans=False, log=lambda *a: None)
    closed = sorted((k.get("run_id"), k.get("provider")) for e, k in recorded if e == "released")
    assert closed == [("a", "vast"), ("d", "vast")]  # Vast's own ghosts, closed as Vast's: au-dc's and runpod's are untouched
    assert res["ghosts"] == [7, 9]


def test_a_ship_on_another_provider_is_not_re_attached_by_the_vast_command():
    what, why, _ = lanes.reattach_decision("b", out_now=lambda: ROWS, lease_of=lambda rid: None, show=lambda i: {})
    assert what == "none" and "au-dc" in why


# ------------------------------------------------------------------ H1: a voyage at sea is swept like any running run


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class FakeSession:
    def __init__(self, rows):
        self.rows, self.statements = rows, []

    def execute(self, stmt, params=None):
        sql = str(stmt)
        self.statements.append((sql, params))
        return FakeResult(self.rows if "from fleet.run_state" in sql else [])


def sweep_with(monkeypatch, rows, covered_ids=frozenset()):
    from nothingup.viable import store

    sess = FakeSession(rows)
    written = []
    monkeypatch.setattr(store, "session", lambda: contextlib.nullcontext(sess))
    monkeypatch.setattr(run_state, "write", lambda rid, state, why, session=None: written.append((rid, state)))
    lost = run_state.sweep(set(covered_ids), set(), after_s=900.0)
    return lost, written, sess


def test_an_abandoned_sailing_voyage_is_swept_as_lost(monkeypatch):
    """H1: `state_of('sailing')` is `running`, but the `continue` after it skipped every `sailing` row for ever, so a voyage
    abandoned at sea was never marked lost."""
    rows = [("r1", "n1", "sailing", 4000.0), ("r2", "n2", "sailing", 10.0), ("r3", "n3", "failed: boom", None),
            ("r4", "n4", "chartered", 5000.0), ("r5", "n5", "running", 5000.0)]  # fmt: skip
    lost, written, sess = sweep_with(monkeypatch, rows, covered_ids={"r5"})
    assert lost == ["r1", "r4"]  # quiet for over 15 min, nothing covers them
    assert ("r3", "failed") in written and ("r1", "lost") in written and ("r2", "lost") not in written and ("r5", "lost") not in written
    stops = [sql for sql, _ in sess.statements if "update fleet.runs set status = 'stopped'" in sql]
    assert len(stops) == 2 and all("'sailing'" in sql and "'chartered'" in sql for sql in stops)  # the ledger row says stopped, whatever it said


def test_a_run_whose_status_says_it_ended_is_written_as_that_and_not_swept_again(monkeypatch):
    lost, written, _ = sweep_with(monkeypatch, [("r9", "n", "finished", 9000.0)])
    assert lost == [] and written == [("r9", "finished")]
