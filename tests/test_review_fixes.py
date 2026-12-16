"""Findings of the review of PR #1 that are not about checkpoints, leases or alerts (which are tested beside those): a
re-attached voyage is watched as a sailed one is and says how it ended, the Vast audit leaves other providers' ships alone, a
voyage at sea whose heartbeat has stopped is swept as lost."""

from __future__ import annotations

import argparse
import contextlib
import signal
from pathlib import Path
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


# ------------------------------------------------------------------ review round 2


def run_coordinator(monkeypatch, *, held=True, loop=lambda **k: None):
    """`thorp coordinator` with its collaborators stubbed: whether the leader lock is free, what the loop does, and the
    record of whether the container's leases were lapsed on the way out."""
    import sys
    import types

    from nothingup import cli
    from nothingup.viable import store
    from nothingup.viable.s2_coordination import lanes, notifier

    for m in ("nothingup.corpus", "nothingup.eval"):  # heavy, and not what is under test
        monkeypatch.setitem(sys.modules, m, types.ModuleType(m))
    lapsed: list[int] = []
    monkeypatch.setattr(cli, "_materialize_vast_ssh_keys", lambda: None)
    monkeypatch.setattr(cli, "_lapse_leases_in_container", lambda: lapsed.append(1))
    monkeypatch.setattr(store, "ping", lambda: None)
    monkeypatch.setattr(notifier, "alert", lambda *a, **k: None)
    monkeypatch.setattr(signal, "signal", lambda *a: None)  # a worker thread may not install handlers

    @contextlib.contextmanager
    def one_coordinator():
        if not held:
            raise lanes.AlreadyRunning("another coordinator holds the leader lock")
        yield

    monkeypatch.setattr(lanes, "one_coordinator", one_coordinator)
    monkeypatch.setattr(lanes, "run", loop)
    args = argparse.Namespace(keep=False, poll_seconds=5)
    return cli, args, lapsed


def test_a_second_coordinator_refused_by_the_leader_lock_does_not_lapse_the_live_ones_leases(monkeypatch, capsys):
    """H2: the lapse ran in a `finally` outside the lock, so `az containerapp exec thorp coordinator` (refused with
    AlreadyRunning) lapsed every lease of the replica's live coordinator on its way out."""
    cli, args, lapsed = run_coordinator(monkeypatch, held=False)
    assert cli._cmd_coordinator(args) == 1
    assert lapsed == []
    assert "leader lock" in capsys.readouterr().out


def test_the_coordinator_that_holds_the_lock_lapses_its_leases_when_it_ends(monkeypatch):
    cli, args, lapsed = run_coordinator(monkeypatch)
    assert cli._cmd_coordinator(args) == 0 and lapsed == [1]


def test_a_sigterm_exit_still_lapses_them(monkeypatch):
    def term(**k):
        raise SystemExit(0)

    cli, args, lapsed = run_coordinator(monkeypatch, loop=term)
    assert cli._cmd_coordinator(args) == 0 and lapsed == [1]


def test_a_crashing_loop_lapses_them_too_and_the_crash_is_not_swallowed(monkeypatch):
    def boom(**k):
        raise RuntimeError("the loop died")

    cli, args, lapsed = run_coordinator(monkeypatch, loop=boom)
    with pytest.raises(RuntimeError, match="the loop died"):
        cli._cmd_coordinator(args)
    assert lapsed == [1]


# M1: the checkpoint cadence is an S5 box setting like the others


def test_the_checkpoint_cadence_can_be_set_in_the_box_env_term_and_reaches_the_box():
    """The charter's own 12-minute default for a bid is a `setdefault` after the terms' box settings were carried, so an
    operator's value was meant to win; but `validate_term` rejected the key and `_carry_box_env` dropped it."""
    from nothingup.viable.s1_operations import charter
    from nothingup.viable.s5_policy import charter as s5

    assert "NOTHINGUP_CHECKPOINT_EVERY_MIN" in s5.BOX_ENV_KEYS
    assert s5.validate_term("box_env", {"NOTHINGUP_CHECKPOINT_EVERY_MIN": "10"}) == []
    box = SimpleNamespace(env={})
    said: list[str] = []
    charter._carry_box_env(box, {"box_env": {"NOTHINGUP_CHECKPOINT_EVERY_MIN": "10", "NOT_ALLOWED": "1"}}, said.append)
    assert box.env == {"NOTHINGUP_CHECKPOINT_EVERY_MIN": "10"}
    box.env.setdefault("NOTHINGUP_CHECKPOINT_EVERY_MIN", str(charter.BID_CHECKPOINT_MIN))  # what the bid default does next
    assert box.env["NOTHINGUP_CHECKPOINT_EVERY_MIN"] == "10"
    assert any("NOT_ALLOWED" in m for m in said)


# H5: every Key Vault secret the coordinator and the sweep read is a dependency of theirs

BICEP = Path(__file__).resolve().parents[1] / "infra" / "main.bicep"


@pytest.mark.skipif(not BICEP.exists(), reason="the repository's infra/ is not here (the container job mounts only tests/)")
def test_the_coordinator_and_the_sweep_wait_for_every_vault_secret_they_read():
    """`keyVaultUrl` is a string built from the vault, so Bicep sees no dependency on the secret resources: a first deploy that
    created a secret and the app that reads it together raced (KeyVaultSecretNotFound)."""
    import re

    text = BICEP.read_text(encoding="utf-8")
    secret_resources = dict(re.findall(r"resource (\w+) 'Microsoft\.KeyVault/vaults/secrets@[^']+' = (?:if \(.*\) )?\{\s*parent: \w+\s*name: '([^']+)'", text))
    by_name = {name: sym for sym, name in secret_resources.items()}
    assert {"alert-webhook-url", "heartbeat-url", "resend-api-key", "acs-email-connection-string"} <= set(by_name), by_name
    start = text.index("var coordinatorSecrets")
    read = set(re.findall(r"secrets/([\w-]+)'", text[start : text.index("var coordinatorEnv", start)]))
    assert {"alert-webhook-url", "heartbeat-url", "acs-email-connection-string"} <= read
    for resource in ("resource coordinator 'Microsoft.App/containerApps", "resource sweepJob 'Microsoft.App/jobs"):
        body = text[text.index(resource) :]
        deps = body[body.index("dependsOn: [") : body.index("]", body.index("dependsOn: ["))]
        missing = sorted(n for n in read if n in by_name and by_name[n] not in deps)
        assert not missing, f"{resource.split()[1]} reads {missing} without depending on their secrets"


@pytest.mark.skipif(not BICEP.exists(), reason="the repository's infra/ is not here (the container job mounts only tests/)")
def test_the_coordinator_gets_the_acs_settings_its_alert_emails_need():
    text = BICEP.read_text(encoding="utf-8")
    env = text[text.index("var coordinatorEnv") : text.index("var coordinatorScaleQuery")]
    assert "ACS_EMAIL_CONNECTION_STRING" in env and "ACS_EMAIL_SENDER" in env and "THORP_MAIL_PROVIDER" in env
