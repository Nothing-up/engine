"""The at-sea watchdog (16 December audit, finding 4): a stuck trainer is restarted, then failed; a failing card or a
vanished box ends the watch; a slow trainer that keeps writing is left alone."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from nothingup.viable.s1_operations import box as watchdog_box
from nothingup.viable.s1_operations import charter_poll as cp
from nothingup.viable.s1_operations import preemption, watchdog
from nothingup.viable.s1_operations.box import Box
from nothingup.viable.s1_operations.charter_quote import avoided_now
from nothingup.viable.s1_operations.vast import VastError

# ------------------------------------------------------------------ the pieces


def test_health_output_is_read():
    info = watchdog.parse_health("42|97, 20480;96, 20410;|NVRM: Xid (PCI:0000:3b:00): 79, pid=1, GPU has fallen off the bus.")
    assert info["log_age_s"] == 42 and info["gpus"] == [(97, 20480), (96, 20410)]
    assert watchdog.fatal_xid(info["xid_text"]) == 79
    assert watchdog.parse_health("||") == {"gpus": [], "xid_text": "", "buses": set()}
    assert watchdog.parse_health("") == {"gpus": [], "xid_text": "", "buses": set()}


def test_only_hardware_xids_are_fatal():
    assert watchdog.fatal_xid("NVRM: Xid (PCI:0000:01:00): 13, Graphics Exception") is None  # the application's own
    assert watchdog.fatal_xid("NVRM: Xid (PCI:0000:01:00): 31, pid=9, MMU Fault") is None
    assert watchdog.fatal_xid("NVRM: Xid (PCI:0:1): 13, x\nNVRM: Xid (PCI:0:1): 48, DBE") == 48
    assert watchdog.fatal_xid("") is None


def steady(p: watchdog.Progress, start=1000.0, step_s=2.0, polls=20, every=30.0):
    t, step = start, 0
    for _ in range(polls):
        p.feed(step, t)
        t += every
        step += int(every / step_s)
    return t


def test_a_steady_trainer_is_never_stuck():
    wd = watchdog.Watchdog()
    t = steady(wd.progress)
    assert wd.progress.median_step_s() == pytest.approx(2.0) and wd.stalled(t) is None


def test_no_step_for_ten_minutes_is_stuck_and_less_is_not():
    wd = watchdog.Watchdog()
    t = steady(wd.progress)
    assert wd.stalled(t + 500) is None
    why = wd.stalled(t + 700)
    assert why and "no new step for" in why and "limit 10 min" in why


def test_a_trainer_still_writing_its_log_is_slow_not_stuck():
    wd = watchdog.Watchdog()
    t = steady(wd.progress)
    wd.feed_health({"log_age_s": 30, "gpus": [(100, 20000)], "xid_text": ""})
    assert wd.stalled(t + 5000) is None
    wd.feed_health({"log_age_s": 5000, "gpus": [(100, 20000)], "xid_text": ""})
    assert "cards at 100%" in wd.stalled(t + 5000)


def test_a_long_save_or_evaluation_widens_the_limit():
    wd = watchdog.Watchdog()
    t = steady(wd.progress)
    wd.progress.feed(wd.progress.step, t + 899)  # seen still
    wd.progress.feed(wd.progress.step + 15, t + 900)  # and moved on after a 15-minute evaluation
    assert wd.progress.longest_pause >= 800
    assert wd.progress.threshold_s() > 800
    assert wd.stalled(t + 900 + 700) is None  # a pause the run has shown it takes is not called stuck


def test_a_restart_restarts_the_clock():
    wd = watchdog.Watchdog()
    t = steady(wd.progress)
    wd.progress.reset(t + 1000)
    assert wd.stalled(t + 1100) is None and wd.progress.step is None
    wd.feed_step(10, t + 1200)  # the trainer is back, from an earlier step
    assert wd.stalled(t + 1300) is None


def test_vast_is_asked_every_five_minutes():
    wd = watchdog.Watchdog(started=1000.0)
    assert not wd.vast_due(1100) and wd.vast_due(1300)
    assert not wd.vast_due(1400) and wd.vast_due(1600)


def test_a_gpu_fault_is_a_reason_before_any_stall():
    wd = watchdog.Watchdog()
    assert wd.feed_health({"xid_text": "NVRM: Xid (PCI:0:1): 79, fell off the bus", "gpus": []}) == "gpu fault: Xid 79 in the kernel log"
    assert wd.feed_health({"xid_text": "", "gpus": [(0, 0)]}) is None


# ------------------------------------------------------------------ what a lost box is called


def test_a_taken_back_bid_is_a_preemption_and_anything_else_the_hosts():
    assert preemption.lost_kind("bid", "actual_status=exited") == "preempted"
    assert preemption.lost_kind("bid", "intended_status=stopped") == "preempted"
    assert preemption.lost_kind("on-demand", "actual_status=offline") == "host lost"
    assert preemption.lost_kind("bid", "instance gone at Vast (404)") == "host lost"
    assert preemption.lost_kind("bid", "gpu fault: Xid 79 in the kernel log") == "host lost"


def test_a_missing_instance_is_gone_and_other_errors_are_not_known():
    def gone(i):
        raise VastError("GET /x: 404 not found", status=404)

    def down(i):
        raise VastError("GET: 503", status=503)

    assert preemption.detect_preemption(SimpleNamespace(show=gone), 1, "on-demand") == (True, "instance gone at Vast (404)")
    assert preemption.detect_preemption(SimpleNamespace(show=down), 1, "on-demand") == (False, "")


def test_the_hire_decides_whether_intended_status_counts_not_the_term():
    """`offer_type: auto` is a term; a bid hire is `bid`. Until 16 December the term was passed, so a bid's stop request
    was never read as a preemption."""
    stopped = {"actual_status": "running", "intended_status": "stopped"}
    assert preemption.is_preempted_instance(stopped, "bid")[0] is True
    assert preemption.is_preempted_instance(stopped, "auto")[0] is False


def test_a_host_lost_is_set_aside_and_a_preemption_is_not():
    assert preemption.HostLost.penalize_host is True and preemption.Preempted.penalize_host is False
    assert issubclass(preemption.HostLost, preemption.Preempted)


def test_a_host_lost_at_sea_is_avoided_by_the_next_hire():
    now = "2026-12-16T10:00:00+00:00"
    from datetime import datetime

    rows = [
        {"event": "hired", "instance": 5, "offer": 111, "machine_id": 222, "at": now},
        {"event": "released", "instance": 5, "failed_in": "train", "status": "failed", "error": "preempted: host lost: instance gone at Vast (404)", "at": now},
    ]
    assert avoided_now(rows, now=datetime.fromisoformat(now).timestamp() + 60) == {"o111", "m222"}
    rows[1]["error"] = "preempted: actual_status=exited"  # a market preemption: the host is not blamed
    assert avoided_now(rows, now=datetime.fromisoformat(now).timestamp() + 60) == set()


# ------------------------------------------------------------------ _watch, over a scripted box and clock


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeBox(Box):
    """A box whose step counter, health and exit come from functions of the clock."""

    def __init__(self, clock, step_at, health_at=None, exit_at=None):
        self.host, self.port = "box", 22
        self.clock, self.step_at, self.health_at, self.exit_at = clock, step_at, health_at, exit_at
        self.calls: list[str] = []
        self.restarted_at: float | None = None

    def sh(self, cmd, **kw):
        step = self.step_at(self.clock.t, self.restarted_at)
        out = f" step {step}/9999 loss 3.10 lr 3e-4 51000 tok/s mem 20.1 GB\n" if step is not None else ""
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    def poll_status(self, rid):
        code = self.exit_at(self.clock.t, self.restarted_at) if self.exit_at else None
        return {"exit": code, "alive": True, "can_relaunch": True}

    def health(self, rid):
        return self.health_at(self.clock.t) if self.health_at else {"log_age_s": 5000, "gpus": [(0, 100)], "xid_text": ""}

    def dump_stacks(self, rid):
        self.calls.append("dump")
        return "py-spy: MainThread waiting in all_reduce"

    def kill_trainer(self, rid):
        self.calls.append("kill")
        return True

    def relaunch(self, rid):
        self.calls.append("relaunch")
        self.restarted_at = self.clock.t
        return True


@pytest.fixture
def at_sea(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=clock.time, strftime=time.strftime, localtime=time.localtime))
    monkeypatch.setattr(cp, "_pull_every_min", lambda: 10_000.0)
    monkeypatch.setattr(cp, "update_at_sea_phase", lambda *a, **k: True)
    monkeypatch.setattr(cp, "update_run_live_progress", lambda *a, **k: None)
    return clock


def watch(box, clock, vast=None, offer_type="on-demand", deadline_h=100.0, trial=None):
    hire = {"instance": 7, "started": clock.t, "gpu": "RTX 4090", "dph": 0.5}
    return cp._watch(box, "rid", 0, SimpleNamespace(), hire, "abc", clock.t + deadline_h * 3600, lambda *a: None, clock.sleep, 60.0,
                     trial=trial, vast=vast, offer_type=offer_type, batch_tokens=1000)  # fmt: skip


def test_a_trainer_that_hangs_is_restarted_and_the_voyage_carries_on(at_sea, monkeypatch):
    clock = at_sea
    start = clock.t
    hung_from = start + 600

    def step_at(t, restarted):
        if restarted is not None:
            return 50 + int((t - restarted) / 2)  # back from a checkpoint
        return int((min(t, hung_from) - start) / 2)  # trains for ten minutes, then the steps stop

    box = FakeBox(clock, step_at, exit_at=lambda t, restarted: 0 if restarted is not None and t - restarted > 600 else None)
    status, _ = watch(box, clock)
    assert status == "home"
    assert box.calls == ["dump", "kill", "relaunch"]
    assert 1000 < clock.t - 1_000_000.0 < 2200  # caught about ten minutes after it hung, not at the deadline


def test_a_trainer_that_hangs_again_with_no_restarts_left_fails_the_voyage(at_sea, monkeypatch):
    clock = at_sea
    monkeypatch.setattr(cp, "MAX_BOX_RESTARTS", 0)
    box = FakeBox(clock, lambda t, r: 100)  # the step never moves
    status, _ = watch(box, clock)
    assert status.startswith("failed (stalled: no new step for") and box.calls == ["dump"]


def test_a_trainer_stuck_past_every_restart_is_failed_after_the_third(at_sea):
    clock = at_sea
    box = FakeBox(clock, lambda t, r: 100)  # relaunches, and hangs again each time
    status, _ = watch(box, clock)
    assert status.startswith("failed (stalled")
    assert box.calls.count("kill") == cp.MAX_BOX_RESTARTS and box.calls.count("relaunch") == cp.MAX_BOX_RESTARTS


def test_a_slow_trainer_that_keeps_writing_is_left_alone(at_sea):
    clock = at_sea
    box = FakeBox(
        clock,
        lambda t, r: 100,  # no new step ...
        health_at=lambda t: {"log_age_s": 20, "gpus": [(95, 20000)], "xid_text": ""},  # ... but the log is live
        exit_at=lambda t, r: 0 if t - 1_000_000.0 > 3 * 3600 else None,
    )
    status, _ = watch(box, clock)
    assert status == "home" and box.calls == []


def test_a_card_that_fell_off_the_bus_ends_the_watch_at_once(at_sea):
    clock = at_sea
    box = FakeBox(clock, lambda t, r: int((t - 1_000_000.0) / 2),
                  health_at=lambda t: {"log_age_s": 3, "gpus": [], "xid_text": "NVRM: Xid (PCI:0000:3b:00): 79, GPU has fallen off the bus."})  # fmt: skip
    status, _ = watch(box, clock)
    assert status.startswith("host lost: gpu fault: Xid 79") and box.calls == ["dump"]
    assert clock.t - 1_000_000.0 < 120


def test_vast_saying_the_box_is_gone_ends_the_watch_though_ssh_answers(at_sea):
    clock = at_sea

    def show(i):
        if clock.t - 1_000_000.0 > 900:
            raise VastError("GET /x: 404 not found", status=404)
        return {"actual_status": "running", "intended_status": "running"}

    box = FakeBox(clock, lambda t, r: int((t - 1_000_000.0) / 2), health_at=lambda t: {"log_age_s": 3, "gpus": [(90, 1)], "xid_text": ""})
    status, _ = watch(box, clock, vast=SimpleNamespace(show=show))
    assert status == "host lost: instance gone at Vast (404)"
    assert 900 < clock.t - 1_000_000.0 < 1300  # within one five-minute ask of it going


def test_an_on_demand_box_that_went_offline_is_the_hosts_fault_and_a_taken_bid_is_not(at_sea):
    clock = at_sea
    gone = SimpleNamespace(show=lambda i: {"actual_status": "exited", "intended_status": "stopped"})
    box = FakeBox(clock, lambda t, r: int((t - 1_000_000.0) / 2), health_at=lambda t: {"log_age_s": 3, "gpus": [], "xid_text": ""})
    assert watch(box, clock, vast=gone, offer_type="on-demand")[0].startswith("host lost:")
    clock.t = 1_000_000.0
    assert watch(FakeBox(clock, lambda t, r: int((t - 1_000_000.0) / 2), health_at=lambda t: {"log_age_s": 3, "gpus": [], "xid_text": ""}),
                 clock, vast=gone, offer_type="bid")[0].startswith("preempted:")  # fmt: skip


class Plain:
    """The simple fakes of older tests: a `finished` method, no `poll_status`, no `health`, no way to restart."""

    def __init__(self, clock, step_at):
        self.clock, self.step_at, self.polls = clock, step_at, 0

    def finished(self, rid):
        self.polls += 1
        return 0 if self.clock.t - 1_000_000.0 > 3600 else None

    def sh(self, cmd, **kw):
        return SimpleNamespace(returncode=0, stdout=f" step {self.step_at(self.clock.t)}/9999 loss 3.10 lr 3e-4 51000 tok/s mem 20.1 GB\n", stderr="")


def test_a_box_without_the_new_probes_is_still_watched_and_a_progressing_one_is_left_alone(at_sea):
    clock = at_sea
    box = Plain(clock, lambda t: int((t - 1_000_000.0) / 2))
    assert watch(box, clock)[0] == "home" and box.polls > 10


def test_a_box_that_cannot_be_restarted_is_failed_when_its_steps_stop(at_sea):
    clock = at_sea
    status, _ = watch(Plain(clock, lambda t: 5), clock)  # five steps and then nothing
    # no step line was ever seen to move: it is still loading and compiling as far as the watch can tell, so it gets the
    # startup grace (30 min) before it is called stuck
    assert status.startswith("failed (stalled: no new step for 30 min")


def test_the_stall_dump_is_what_the_failure_reports():
    box = Box.__new__(Box)
    box.host, box.port = "h", 22
    seen = []
    box.sh = lambda cmd, **kw: (seen.append(cmd), SimpleNamespace(returncode=0, stdout="--- nvidia-smi\n...", stderr=""))[1]
    assert "nvidia-smi" in box.dump_stacks("abc")
    assert "[c]harter/abc" in seen[0] and "py-spy dump" in seen[0]
    box.sh = lambda cmd, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("ssh", 5))
    assert "could not be taken" in box.dump_stacks("abc")


# ------------------------------------------------------------------ the review's findings (PR #1)

STEP_LINES_EVERY_S = 750.0  # a slow shape: 15 s a step, a step line every 50 steps


def test_a_trainer_that_writes_a_step_line_every_50_steps_is_not_stuck_between_them():
    """C2: the trainer logs every `METRICS_EVERY` (50th) step, and the limit was 10 minutes or five median step times, so a shape
    at over 12 s a step was called stuck between two perfectly good lines."""
    wd = watchdog.Watchdog()
    t = 0.0
    for k in range(6):  # six step lines, 750 s apart
        wd.feed_step(1 + 50 * k, t)
        assert wd.stalled(t + 700) is None
        t += STEP_LINES_EVERY_S
    last = t - STEP_LINES_EVERY_S  # when the sixth line was written
    assert wd.progress.threshold_s() >= 4 * STEP_LINES_EVERY_S - 1  # the limit follows the gap between lines
    assert wd.stalled(last + 2900) is None  # nearly four gaps of silence
    assert wd.stalled(last + 3100) is not None  # a real stall is still caught


def test_the_first_step_line_is_not_followed_by_a_ten_minute_limit():
    """C2: step 1 is logged after the compile, step 50 only after 49 more steps: with no second line yet there is no gap to
    judge by, so the limit is the startup grace, not 10 minutes."""
    wd = watchdog.Watchdog()
    wd.feed_step(1, 0.0)
    assert wd.stalled(1500.0) is None
    assert wd.stalled(1900.0) is not None


def test_a_restarted_trainer_gets_time_to_load_and_compile():
    wd = watchdog.Watchdog()
    t = 0.0
    for k in range(5):
        wd.feed_step(1 + 50 * k, t)
        t += 60.0
    wd.progress.reset(t)
    wd.feed_step(None, t)
    assert wd.stalled(t + 1700) is None  # downloading the checkpoint and compiling (the old reset restarted a 10-minute clock)
    wd.feed_step(250, t + 1750)
    assert wd.stalled(t + 1750 + 400) is None


def test_busy_cards_make_the_limit_three_times_longer_and_idle_ones_do_not():
    """C2: a first full evaluation or a recompile keeps the cards at 100% for longer than 10 minutes. A hung all-reduce spins
    at 100% too, so it is still caught, later."""
    def mk(util):
        wd = watchdog.Watchdog()
        t = steady(wd.progress)
        wd.feed_health({"log_age_s": 99_999, "gpus": [(util, 20000)], "xid_text": ""})
        return wd, t

    busy, t = mk(100)
    assert busy.stalled(t + 900) is None and busy.stalled(t + 1500) is None
    assert busy.stalled(t + 1900) is not None  # three times 600 s
    idle, t = mk(0)
    assert idle.stalled(t + 700) is not None


NEW_XID = "NVRM: Xid (PCI:0000:3b:00): 79, pid=1, GPU has fallen off the bus."
OTHER_CARD = "NVRM: Xid (PCI:0000:af:00): 79, pid=9, another renter's card"


def test_only_this_boxs_cards_xids_count():
    """C1: a Vast container reads the host's kernel log, with other renters' cards' faults in it."""
    mine = {watchdog.norm_bus("00000000:3B:00.0")}
    assert watchdog.fatal_xid(NEW_XID, mine) == 79
    assert watchdog.fatal_xid(OTHER_CARD, mine) is None
    assert watchdog.fatal_xid(f"{OTHER_CARD}\n{NEW_XID}", mine) == 79
    assert watchdog.fatal_xid(OTHER_CARD, None) == 79  # no card list could be read: as before


def test_bus_ids_are_compared_in_one_form():
    assert watchdog.norm_bus("00000000:3B:00.0") == watchdog.norm_bus("0000:3b:00") == "0000:3b:00"
    assert watchdog.norm_bus("00000000:AF:00.0") == "0000:af:00"


def test_health_output_carries_the_boxs_card_ids():
    info = watchdog.parse_health(f"5|10, 100;|{OTHER_CARD}|00000000:3B:00.0;00000000:3C:00.0;")
    assert info["buses"] == {"0000:3b:00", "0000:3c:00"}
    wd = watchdog.Watchdog()
    assert wd.feed_health(info) is None  # another renter's card fell off the bus: not this voyage's
    info["xid_text"] = NEW_XID
    assert wd.feed_health(info) == "gpu fault: Xid 79 in the kernel log"


def test_the_health_probe_is_one_round_trip_built_from_the_snippets():
    box = Box.__new__(Box)
    box.host, box.port = "h", 22
    seen = []
    box.sh = lambda cmd, **kw: (seen.append(cmd), SimpleNamespace(returncode=0, stdout="3|0, 10;||", stderr=""))[1]
    box.health("abc")
    assert seen == [watchdog_box.health_probe("abc")] and "abc.xid.base" in seen[0] and "abc.gpu.buses" in seen[0]


def test_the_launch_writes_the_xid_baseline_and_the_cards_before_the_trainer_starts():
    box = Box.__new__(Box)
    box.host, box.port, box.user, box.env, box.groups = "h", 22, "root", {}, ("torch",)
    sent = []
    box.sh = lambda cmd, **kw: sent.append(cmd)
    box.launch("abc")
    cmd = sent[0]
    assert cmd.index("abc.xid.base") < cmd.index("abc.gpu.buses") < cmd.index("nohup ./data/charter/abc.launch.sh")


# ---- the shell itself, run against a fake `dmesg` and `nvidia-smi` (the review's three edge cases in the Xid probe)

needs_sh = pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="the probe is a POSIX shell snippet")
OLD = "[  100.100000] NVRM: Xid (PCI:0000:3b:00): 79, an old fault on this card\n"
OTHER = "[  300.500000] NVRM: Xid (PCI:0000:af:00): 79, another renter's card\n"
NEW_ON_1 = "[  500.900000] NVRM: Xid (PCI:0000:3c:00): 79, GPU has fallen off the bus\n"


class FakeHost:
    """A directory with a `dmesg` and an `nvidia-smi` the probe's shell finds first on its PATH."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        (tmp_path / "bin").mkdir()
        (tmp_path / "data/charter").mkdir(parents=True)
        (tmp_path / "data/runs").mkdir(parents=True)
        for name, body in (("dmesg", 'cat "$FAKE_DMESG"'),
                           ("nvidia-smi", 'case "$*" in *pci.bus_id*) cat "$FAKE_BUSES";; *) echo "0, 100";; esac')):  # fmt: skip
            f = tmp_path / "bin" / name
            f.write_text(f"#!/bin/sh\n{body}\n")
            f.chmod(0o755)
        self.kernel_log("")
        self.cards("00000000:3B:00.0", "00000000:3C:00.0")

    def kernel_log(self, text: str) -> None:
        (self.root / "dmesg.txt").write_text(text)

    def cards(self, *buses: str) -> None:
        (self.root / "buses.txt").write_text("".join(b + "\n" for b in buses))

    def run(self, cmd: str) -> str:
        env = {**os.environ, "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}", "FAKE_DMESG": str(self.root / "dmesg.txt"),
               "FAKE_BUSES": str(self.root / "buses.txt")}  # fmt: skip
        r = subprocess.run(["sh", "-c", cmd], cwd=self.root, env=env, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        return r.stdout

    def launch(self, rid="r1") -> None:
        self.run(watchdog_box.launch_baseline_sh(rid))

    def health(self, rid="r1") -> dict:
        return watchdog.parse_health(self.run(watchdog_box.health_probe(rid)))


@needs_sh
def test_old_and_other_renters_xids_are_not_this_voyages(tmp_path):
    h = FakeHost(tmp_path)
    h.kernel_log(OLD + OTHER)
    h.launch()
    assert h.health()["xid_text"] == ""
    h.kernel_log(OLD + OTHER + NEW_ON_1)
    wd = watchdog.Watchdog()
    assert wd.feed_health(h.health()) == "gpu fault: Xid 79 in the kernel log"


@needs_sh
def test_a_card_that_fell_off_the_bus_is_still_this_boxs_when_nvidia_smi_stops_listing_it(tmp_path):
    """Review round 2: the card ids were read live, so the Xid 79 of a card that had left nvidia-smi's list was filtered out as
    another renter's: the one fault this check exists for."""
    h = FakeHost(tmp_path)
    h.kernel_log(OLD)
    h.launch()
    h.kernel_log(OLD + NEW_ON_1)
    h.cards("00000000:3B:00.0")  # card 1 is gone from the list
    info = h.health()
    assert info["buses"] == {"0000:3b:00", "0000:3c:00"}
    assert watchdog.Watchdog().feed_health(info) == "gpu fault: Xid 79 in the kernel log"


@needs_sh
def test_a_wrapped_kernel_ring_buffer_does_not_hide_a_new_fault(tmp_path):
    """Review round 2: the baseline was a count of Xid lines, so when old lines rolled off the ring the count fell below it and
    nothing new was read for the rest of the voyage."""
    h = FakeHost(tmp_path)
    h.kernel_log(OLD + OTHER)  # two old lines at launch: a count baseline of 2
    h.launch()
    h.kernel_log(NEW_ON_1)  # both old lines rolled off; one new line is all that is left
    assert "fallen off the bus" in h.health()["xid_text"]


@needs_sh
def test_a_box_launched_before_the_baseline_existed_gets_one_at_its_first_probe(tmp_path):
    """Review round 2: attaching across a deploy (no `.xid.base`) read from line 0 and condemned the box for faults it had had
    for days."""
    h = FakeHost(tmp_path)
    h.kernel_log(OLD + OTHER)
    first = h.health()  # no launch: the file is not there
    assert first["xid_text"] == "" and (tmp_path / "data/charter/r1.xid.base").read_text().split()[0] == "300.500000"
    h.kernel_log(OLD + OTHER + NEW_ON_1)
    assert "fallen off the bus" in h.health()["xid_text"]


@needs_sh
def test_a_kernel_log_with_no_timestamps_falls_back_to_the_count(tmp_path):
    h = FakeHost(tmp_path)
    h.kernel_log("NVRM: Xid (PCI:0000:3b:00): 79, old\n")
    h.launch()
    assert h.health()["xid_text"] == ""
    h.kernel_log("NVRM: Xid (PCI:0000:3b:00): 79, old\nNVRM: Xid (PCI:0000:3c:00): 79, new\n")
    assert h.health()["xid_text"].endswith("79, new")


def test_the_cards_seen_on_any_poll_stay_this_boxs():
    wd = watchdog.Watchdog()
    wd.feed_health({"buses": {"0000:3b:00", "0000:3c:00"}, "xid_text": ""})
    assert wd.feed_health({"buses": {"0000:3b:00"}, "xid_text": NEW_ON_1}) == "gpu fault: Xid 79 in the kernel log"
    assert wd.feed_health({"buses": {"0000:3b:00"}, "xid_text": OTHER}) is None
