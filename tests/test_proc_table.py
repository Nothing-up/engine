"""Process table without `pgrep`, and its three callers.

All process listings are faked (a fake `proc_root`, a fake `run`, or a
replaced `proc_table.read_table`), so these tests never depend on the real
machine, never signal a real process, and replace `lanes.alert` so no test
sends one.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nothingup.viable import liberty_audit
from nothingup.viable.autorl import supervisor
from nothingup.viable.s2_coordination import admission, lanes, proc_table

Proc = proc_table.Proc
RID = "deadbeef" * 5


def fake_proc(root, pid, stat, cmdline: bytes | None):
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "stat").write_bytes(stat if isinstance(stat, bytes) else stat.encode())
    if cmdline is not None:
        (d / "cmdline").write_bytes(cmdline)


def no_ps(*_a, **_k):
    raise FileNotFoundError("ps")


def use(monkeypatch, *procs):
    table = {p.pid: p for p in procs}
    monkeypatch.setattr(proc_table, "read_table", lambda *a, **k: table)


def blind(monkeypatch):
    def fail(*_a, **_k):
        raise proc_table.ProcTableUnavailable("cannot look")

    monkeypatch.setattr(proc_table, "read_table", fail)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(lanes, "_children", set())
    monkeypatch.setattr(lanes, "alert", lambda *a, **k: None)
    monkeypatch.setattr(lanes, "_OUTSIDE_VOYAGE_ALERTED", False)


# ---- reading the table


def test_proc_is_read_without_running_anything(tmp_path):
    fake_proc(tmp_path, 1, "1 (init) S 0 1 1", b"/sbin/init\0")
    fake_proc(tmp_path, 42, "42 (python) S 1 42 42", b"python\0-m\0thorp\0run\0a.json\0")
    (tmp_path / "meminfo").write_text("x")
    t = proc_table.read_table(proc_root=tmp_path, run=no_ps)
    assert set(t) == {1, 42}
    assert (t[42].pid, t[42].ppid, t[42].command) == (42, 1, "python -m thorp run a.json")


@pytest.mark.parametrize("comm", ["tmux: server", "a) S 99 (b", "x y z"])
def test_parent_survives_an_awkward_process_name(tmp_path, comm):
    fake_proc(tmp_path, 42, f"42 ({comm}) S 7 42 42", b"x\0")
    assert proc_table.read_table(proc_root=tmp_path, run=no_ps)[42].ppid == 7


def test_a_process_that_vanishes_mid_read_is_skipped(tmp_path):
    fake_proc(tmp_path, 42, "42 (x) S 1 42 42", b"x\0")
    (tmp_path / "43").mkdir()  # no stat at all
    fake_proc(tmp_path, 44, "44 (x) S 1 44 44", None)  # no cmdline
    t = proc_table.read_table(proc_root=tmp_path, run=no_ps)
    assert 42 in t
    assert 43 not in t and 44 not in t


def test_bytes_that_are_not_utf8_do_not_raise(tmp_path):
    fake_proc(tmp_path, 42, b"42 (\xff\xfe) S 1 42 42", b"run\0\xff\xfe\0")
    t = proc_table.read_table(proc_root=tmp_path, run=no_ps)
    assert t[42].ppid == 1
    assert t[42].command.startswith("run ")


def test_ps_is_used_where_there_is_no_proc(tmp_path):
    def ps(argv, **kwargs):
        assert argv[0] == "ps"
        assert kwargs.get("timeout")  # a timeout is given
        return subprocess.CompletedProcess(
            argv, 0, stdout="    1     0 /sbin/launchd\n  366     1 /usr/bin/a  b c\n", stderr=""
        )

    t = proc_table.read_table(proc_root=tmp_path / "none", run=ps)
    assert t[1].ppid == 0 and t[366].ppid == 1 and t[366].command.startswith("/usr/bin/a")


@pytest.mark.parametrize("result", ["missing", "denied", "hung", "failed", "empty"])
def test_not_being_able_to_look_is_an_error_not_an_empty_table(tmp_path, result):
    def ps(argv, **_k):
        if result == "missing":
            raise FileNotFoundError("ps")
        if result == "denied":
            raise PermissionError("ps")
        if result == "hung":
            raise subprocess.TimeoutExpired(argv, 1)
        return subprocess.CompletedProcess(argv, 1 if result == "failed" else 0, stdout="", stderr="")

    with pytest.raises(proc_table.ProcTableUnavailable):
        proc_table.read_table(proc_root=tmp_path / "none", run=ps)


@pytest.mark.skipif(sys.platform == "win32", reason="no ps or /proc")
def test_the_real_machine_lists_this_process():
    t = proc_table.read_table()
    assert t[os.getpid()].ppid == os.getppid()


def test_self_and_ancestors_stops_at_a_loop_and_a_missing_parent():
    table = {50: Proc(50, 51, "x"), 51: Proc(51, 50, "y"), 60: Proc(60, 999, "z")}
    assert proc_table.self_and_ancestors(table, 50) == {50, 51}
    assert proc_table.self_and_ancestors(table, 60) == {60}


# ---- the coordinator


def test_an_outside_voyage_holds_the_lane(monkeypatch):
    use(monkeypatch, Proc(1, 0, "init"), Proc(50, 1, "python -m thorp run a.json"))
    assert lanes.outside_voyage() is True


@pytest.mark.parametrize(
    "cmd",
    ["ssh root@box thorp run a.json", "/bin/bash -c thorp run a.json", "vim notes.txt", ""],
)
def test_these_do_not_hold_the_lane(monkeypatch, cmd):
    use(monkeypatch, Proc(1, 0, "init"), Proc(50, 1, cmd))
    assert lanes.outside_voyage() is False


def test_our_own_voyage_and_its_descendants_do_not_hold_the_lane(monkeypatch):
    lanes._children.add(50)
    use(
        monkeypatch,
        Proc(1, 0, "init"),
        Proc(50, 1, "uv thorp run a"),
        Proc(51, 50, "x"),
        Proc(52, 51, "python thorp run a"),
    )
    assert lanes.outside_voyage() is False


def test_our_own_ancestors_do_not_hold_the_lane(monkeypatch):
    me, parent = os.getpid(), 900_001
    use(
        monkeypatch,
        Proc(1, 0, "init"),
        Proc(parent, 1, "uv run nothingup thorp run a.json"),
        Proc(me, parent, "python -m thorp run a.json"),
    )
    assert lanes.outside_voyage() is False


def test_a_parent_loop_does_not_hang(monkeypatch):
    use(monkeypatch, Proc(50, 51, "python thorp run a"), Proc(51, 50, "x"))
    assert lanes.outside_voyage() is True


def test_a_missing_parent_does_not_raise(monkeypatch):
    use(monkeypatch, Proc(50, 999, "python thorp run a"))
    assert lanes.outside_voyage() is True


def test_the_table_is_read_once_per_call(monkeypatch):
    calls = []
    monkeypatch.setattr(
        proc_table, "read_table", lambda *a, **k: calls.append(1) or {1: Proc(1, 0, "init")}
    )
    assert lanes.outside_voyage() is False
    assert len(calls) == 1


def test_when_it_cannot_look_the_lane_is_held_and_it_is_said_once(monkeypatch):
    said = []
    monkeypatch.setattr(lanes, "alert", lambda *a, **k: said.append(a))
    blind(monkeypatch)
    assert [lanes.outside_voyage() for _ in range(3)] == [True, True, True]
    assert len(said) == 1


# ---- the Mac lane


@pytest.mark.parametrize("yield_env", [None, "0"])
def test_the_mac_lane_is_held_off_a_mac(monkeypatch, yield_env):
    monkeypatch.delenv("NOTHINGUP_OLLAMA_YIELD", raising=False)
    if yield_env is not None:
        monkeypatch.setenv("NOTHINGUP_OLLAMA_YIELD", yield_env)
    monkeypatch.setattr(admission.sys, "platform", "linux")
    mac = SimpleNamespace(lane="mac", kind="cmd", spec=None)
    other = SimpleNamespace(lane="workstation", kind="cmd", spec=None)
    why = admission.local_gpu_busy(mac, ollama=lambda: [], avail_gb=lambda: 64.0)
    assert why and "non-Mac" in why
    assert admission.local_gpu_busy(other, ollama=lambda: [], avail_gb=lambda: 64.0) is None


def test_the_mac_lane_still_sails_on_a_mac(monkeypatch):
    monkeypatch.delenv("NOTHINGUP_OLLAMA_YIELD", raising=False)
    monkeypatch.setattr(admission.sys, "platform", "darwin")
    ln = SimpleNamespace(lane="mac", kind="cmd", spec=None)
    assert admission.local_gpu_busy(ln, ollama=lambda: [], avail_gb=lambda: 64.0) is None


def test_local_gpu_busy_with_no_line_still_works(monkeypatch):
    monkeypatch.setattr(admission.sys, "platform", "linux")
    assert admission.local_gpu_busy(None, ollama=lambda: [], avail_gb=lambda: 64.0) is None


# ---- stopping a run


def test_stop_run_has_no_pgrep_parameter():
    assert list(inspect.signature(supervisor.stop_run).parameters) == ["run_id", "kill"]


def test_stop_run_signals_the_voyage_and_never_its_own_family(monkeypatch):
    me, parent = os.getpid(), 900_001
    use(
        monkeypatch,
        Proc(1, 0, "init"),
        Proc(parent, 1, f"uv run nothingup autorl act {RID} --live --stop"),
        Proc(me, parent, f"python nothingup autorl act {RID} --live --stop"),
        Proc(900_050, 1, f"python -m nothingup.kernel.train_mlx {RID}"),
    )
    hit = []
    assert supervisor.stop_run(RID, kill=hit.append) == 1
    assert hit == [900_050]


def test_stop_run_sends_sigterm_when_given_no_kill(monkeypatch):
    import signal

    use(monkeypatch, Proc(1, 0, "init"), Proc(900_050, 1, f"python train {RID}"))
    sent = []
    monkeypatch.setattr(supervisor.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    assert supervisor.stop_run(RID) == 1
    assert sent == [(900_050, signal.SIGTERM)]


def test_stop_run_says_already_stopped_only_when_it_looked(monkeypatch):
    use(monkeypatch, Proc(1, 0, "init"))
    with pytest.raises(LookupError):
        supervisor.stop_run(RID, kill=lambda _p: None)
    blind(monkeypatch)
    hit = []
    with pytest.raises(proc_table.ProcTableUnavailable):
        supervisor.stop_run(RID, kill=hit.append)
    assert hit == []


# ---- the audit


def test_the_audit_takes_a_run_name_literally(monkeypatch):
    use(monkeypatch, Proc(1, 0, "init"), Proc(50, 1, "thorp run ships/aXb.json"))
    monkeypatch.setattr("nothingup.viable.s3_control.charter.out_now", lambda: [])
    assert liberty_audit._sailing_without_helm("aXb") is True
    assert liberty_audit._sailing_without_helm("a.b") is False


def test_the_audit_still_asks_the_charter_when_it_cannot_look(monkeypatch):
    blind(monkeypatch)
    monkeypatch.setattr("nothingup.viable.s3_control.charter.out_now", lambda: [{"name": "ned"}])
    assert liberty_audit._sailing_without_helm("ned") is True
    assert liberty_audit._sailing_without_helm("other-ship") is False
