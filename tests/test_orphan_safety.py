"""The review of PR #1, second pass: what bites under the default Vast + Azure settings today (the object-store preflight, the
stall alert for a re-attached voyage, the spend log's index, one failed release stopping the audit) and what must be right
before `auto_release_orphans` is turned on (a hire with no start date, a warm box's deadline and run id, `--force`)."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.viable.s1_operations import store_preflight as P

# ------------------------------------------------------------------ H14: the object-store preflight


class ProbeStore:
    """The store `PROBE_PY` opens: records what the probe did to it, and fails where the test says."""

    def __init__(self, *, upload=None, download=None, delete=None, readback=b"thorp-probe-16b!"):
        self.fail = {"upload": upload, "download": download, "delete": delete}
        self.readback, self.calls, self.deleted = readback, [], []

    def upload_file(self, src, key):
        self.calls.append("upload")
        if self.fail["upload"]:
            raise self.fail["upload"]

    def download_file(self, key, dst):
        self.calls.append("download")
        if self.fail["download"]:
            raise self.fail["download"]
        Path(dst).write_bytes(self.readback)

    def delete_keys(self, keys):
        self.calls.append("delete")
        self.deleted += list(keys)
        if self.fail["delete"]:
            raise self.fail["delete"]


def run_probe(monkeypatch, tmp_path, store):
    """`PROBE_PY` run in this process against `store`, with the temporary directory under `tmp_path/t`: returns what was left there."""
    from nothingup.kernel import object_store

    t = tmp_path / "t"
    t.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(t))
    monkeypatch.setattr(object_store, "open_store", lambda *a, **k: store)
    try:
        exec(compile(P.PROBE_PY, "<probe>", "exec"), {})  # noqa: S102 - the probe, as the child process runs it
    finally:
        left = sorted(p.name for p in t.iterdir())
    return left


def test_a_good_probe_leaves_no_temp_dir_and_no_object(monkeypatch, tmp_path):
    st = ProbeStore()
    assert run_probe(monkeypatch, tmp_path, st) == []
    assert st.calls == ["upload", "download", "delete"] and len(st.deleted) == 1


def test_a_read_that_fails_after_the_upload_still_removes_the_object_and_the_temp_dir(monkeypatch, tmp_path):
    """H14: the delete came after the read, so a read that failed left `checkpoints/_preflight/<uuid>.probe` in the bucket on every
    probe for as long as the store stayed broken; and `mkdtemp` left a `/tmp/tmp*` behind each time."""
    st = ProbeStore(download=ConnectionError("the read timed out"))
    t = tmp_path / "t"
    with pytest.raises(ConnectionError, match="read timed out"):
        run_probe(monkeypatch, tmp_path, st)
    assert st.calls == ["upload", "download", "delete"] and st.deleted[0].startswith("checkpoints/_preflight/")
    assert list(t.iterdir()) == []


def test_bytes_that_read_back_wrong_fail_the_probe_and_still_clean_up(monkeypatch, tmp_path):
    st = ProbeStore(readback=b"something else!")
    with pytest.raises(AssertionError, match="did not read back"):
        run_probe(monkeypatch, tmp_path, st)
    assert len(st.deleted) == 1 and list((tmp_path / "t").iterdir()) == []


def test_a_delete_the_box_cannot_do_still_fails_a_probe_that_wrote_and_read(monkeypatch, tmp_path):
    st = ProbeStore(delete=PermissionError("AuthorizationPermissionMismatch"))
    with pytest.raises(PermissionError, match="AuthorizationPermissionMismatch"):
        run_probe(monkeypatch, tmp_path, st)


def test_a_failed_cleanup_never_hides_the_failure_that_came_first(monkeypatch, tmp_path):
    st = ProbeStore(download=ConnectionError("no route"), delete=PermissionError("cannot delete either"))
    with pytest.raises(ConnectionError, match="no route"):
        run_probe(monkeypatch, tmp_path, st)


def test_the_real_probe_process_leaves_nothing_in_the_temp_dir(monkeypatch, tmp_path):
    """The child process itself, against a local store: with `mkdtemp` one directory stayed in its TMPDIR per probe."""
    t = tmp_path / "tmp"
    t.mkdir()
    for var in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(var, str(t))
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", f"file://{tmp_path / 'bucket'}")
    assert P.check("") is None
    assert list(t.iterdir()) == []
    assert not list((tmp_path / "bucket").rglob("*.probe"))


def test_the_probe_cannot_find_the_coordinators_own_credential_files():
    base = {
        "PATH": "/bin", "HOME": "/home/coordinator", "AWS_PROFILE": "prod", "AWS_SHARED_CREDENTIALS_FILE": "/c/credentials",
        "AWS_CONFIG_FILE": "/c/config", "AWS_WEB_IDENTITY_TOKEN_FILE": "/var/run/token", "AWS_ROLE_ARN": "arn:aws:iam::1:role/x",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "/v2/credentials/abc", "HF_HOME": "/hf", "HF_TOKEN_PATH": "/hf/token",
        "HUGGING_FACE_HUB_TOKEN": "hf_old", "AWS_ACCESS_KEY_ID": "AKIAcoordinator",
    }  # fmt: skip
    env = P.probe_env("export AWS_ACCESS_KEY_ID='box-key'\nexport AWS_SECRET_ACCESS_KEY='box-secret'\n", base, home="/empty-home")
    assert env["HOME"] == env["USERPROFILE"] == env["XDG_CONFIG_HOME"] == env["XDG_CACHE_HOME"] == "/empty-home"
    assert not {k for k in env if k.startswith(("AWS_PROFILE", "AWS_SHARED", "AWS_CONFIG", "AWS_WEB", "AWS_ROLE", "AWS_CONTAINER", "HF_"))}
    assert "HUGGING_FACE_HUB_TOKEN" not in env
    assert env["AWS_ACCESS_KEY_ID"] == "box-key" and env["AWS_SECRET_ACCESS_KEY"] == "box-secret"  # the box's own, not the coordinator's
    assert env["AWS_EC2_METADATA_DISABLED"] == "true"


def test_the_probe_runs_in_an_empty_home_that_is_gone_afterwards(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", "az://thorp-shards")
    seen = {}

    def run(cmd, **kw):
        home = kw["env"]["HOME"]
        seen.update(home=home, existed=os.path.isdir(home), empty=not os.listdir(home), coordinators=os.environ.get("HOME"))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert P.check("", run=run) is None
    assert seen["existed"] and seen["empty"] and seen["home"] != seen["coordinators"]
    assert not os.path.exists(seen["home"])


def test_a_slow_failing_probe_is_not_already_stale_when_it_answers():
    """H14: the answer was stamped with the time the question began, so a probe that took its 60 s timeout was asked again at
    once (`CACHE_FAIL_S` is 60 s)."""
    P.forget()
    clock, calls = [1000.0], []

    def slow_check():
        calls.append(clock[0])
        clock[0] += P.PROBE_TIMEOUT_S  # the probe ran into its timeout
        return "the object-store probe did not finish in 60 s"

    now = lambda: clock[0]  # noqa: E731
    assert "did not finish" in P.blocked(now, slow_check, background=False)
    assert "did not finish" in P.blocked(now, slow_check, background=False)
    assert len(calls) == 1  # the second call is inside the minute the answer is trusted for
    P.forget()


def test_a_refresh_that_began_before_a_newer_answer_cannot_overwrite_it():
    """H14: a background refresh that started before `require()` (or `forget()`) wrote its stale result over the newer one when it
    finished."""
    P.forget()
    clock = [1000.0]
    now = lambda: clock[0]  # noqa: E731
    assert P.blocked(now, lambda: None, background=False) is None  # a good answer, trusted for five minutes
    clock[0] += P.CACHE_OK_S + 1  # ... now stale: the next call starts a refresh on a thread
    started, release = threading.Event(), threading.Event()

    def slow_check():
        started.set()
        release.wait(10)
        return "stale: the store was broken when this began"

    assert P.blocked(now, slow_check, background=True) is None  # the last answer stands meanwhile
    assert started.wait(10)
    P.forget()  # the operator fixed the store, and a voyage asks again in the foreground
    assert P.blocked(now, lambda: "fresh: the credentials were rotated", background=False).startswith("fresh")
    release.set()
    for th in threading.enumerate():
        if th.name == "thorp-store-preflight":
            th.join(10)
    assert P._cache["why"].startswith("fresh")
    P.forget()


def test_only_one_refresh_runs_at_a_time():
    P.forget()
    clock = [1000.0]
    now = lambda: clock[0]  # noqa: E731
    P.blocked(now, lambda: None, background=False)
    clock[0] += P.CACHE_OK_S + 1
    release, calls = threading.Event(), []

    def slow_check():
        calls.append(1)
        release.wait(10)
        return None

    gate = threading.Barrier(8)

    def ask():
        gate.wait()
        P.blocked(now, slow_check, background=True)

    ts = [threading.Thread(target=ask) for _ in range(8)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    release.set()
    for th in threading.enumerate():
        if th.name == "thorp-store-preflight":
            th.join(10)
    assert len(calls) == 1
    P.forget()


# ------------------------------------------------------------------ M10: a re-attached voyage is not stalled while its attach writes

RID = "abcdef0123456789abcdef0123456789abcdef01"


def age(path: Path, seconds: float) -> None:
    import time

    t = time.time() - seconds
    os.utime(path, (t, t))


def runs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data" / "runs"
    d.mkdir(parents=True)
    return d


def test_a_voyage_taken_up_again_is_not_stalled_while_its_attach_writes(tmp_path):
    """M10: `_stalled` read the line's own `.out` (the dead charter's) and the run's `.log`, never the attach's file, so a healthy
    re-attached voyage was called stalled after 90 minutes and raised an error alert."""
    from nothingup.viable.s2_coordination import lanes

    d = runs_dir(tmp_path)
    (d / "spec1.out").write_text("the dead charter's chatter")
    (d / f"{RID}.log").write_text("the box's log, pulled home every twenty minutes")
    age(d / "spec1.out", lanes.STALL_S + 600)
    age(d / f"{RID}.log", lanes.STALL_S + 600)
    seat = {"line": SimpleNamespace(payload="spec1", run_id=RID)}
    assert lanes._stalled(seat, tmp_path) is True  # nothing is writing: a real stall
    ln = SimpleNamespace(run_id=RID, text="spec1")
    lanes._spawn_attach(ln, "vast", 0, tmp_path, spawn=lambda *a, **k: SimpleNamespace(pid=1))  # the attach starts, and writes its file
    assert (d / f"attach-{RID[:12]}.out").exists()  # the file the attach writes, by its literal name
    assert lanes._stalled(seat, tmp_path) is False


def test_a_quiet_attach_is_still_a_stall(tmp_path):
    from nothingup.viable.s2_coordination import lanes

    d = runs_dir(tmp_path)
    for name in ("spec1.out", f"{RID}.log", f"attach-{RID[:12]}.out"):
        (d / name).write_text("x")
        age(d / name, lanes.STALL_S + 600)
    assert lanes._stalled({"line": SimpleNamespace(payload="spec1", run_id=RID)}, tmp_path) is True


def test_the_attach_file_is_named_by_one_function_for_the_writer_and_the_reader(tmp_path):
    from nothingup.viable.s2_coordination import lanes

    assert lanes.attach_out_path(tmp_path, RID) == tmp_path / "data" / "runs" / f"attach-{RID[:12]}.out"


# ------------------------------------------------------------------ H7: what the audit may destroy

NOW = 2_000_000.0
RUN_A, RUN_B = "a" * 40, "b" * 40


@pytest.mark.parametrize("start", [None, 0, 0.0, "", "soon", "not-a-date", [], {}])
def test_an_instance_with_no_usable_start_date_and_no_hire_is_held_back(start):
    """H7: with no hire on record and no start date, `not_yet_orphan` returned None and the audit released the instance at once:
    a brand-new mid-hire instance Vast.ai had not dated yet. (A non-numeric date raised ValueError.)"""
    from nothingup.viable.s3star_audit import charter as s3star

    why = s3star.not_yet_orphan(None, {"id": 9, "start_date": start}, NOW)
    assert why and "no start date" in why


def test_an_instance_with_a_start_date_is_aged_as_before():
    from nothingup.viable.s3star_audit import charter as s3star

    assert s3star.not_yet_orphan(None, {"id": 9, "start_date": NOW - 60}, NOW)  # a minute old: a charter may be hiring it
    assert s3star.not_yet_orphan(None, {"id": 9, "start_date": NOW - s3star.STRAY_MIN_AGE_S - 1}, NOW) is None
    assert s3star.not_yet_orphan(None, {"id": 9, "start_date": str(NOW - s3star.STRAY_MIN_AGE_S - 1)}, NOW) is None  # Vast sends strings too


def iso(ts: float) -> str:
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def sea(instance, run_id, deadline, at):
    row = {"at": iso(at), "event": "at sea", "instance": instance, "deadline": deadline}
    return {**row, "run_id": run_id} if run_id else row


def test_a_warm_reused_box_does_not_inherit_the_previous_voyages_deadline(monkeypatch):
    """H7: the `at sea` marks were matched on the instance alone, so a box kept warm and taken up for a second voyage read the
    first voyage's last mark: an expired deadline (the audit released a box taken up minutes ago) or another's."""
    from nothingup.viable.s1_operations import charter_poll as cp
    from nothingup.viable.s3_control import charter as s3

    first_ended = NOW - 3 * 86400
    hire_b = {"instance": 7, "run_id": RUN_B, "started": NOW - 600, "quote_hours": 10.0, "dph": 0.5}
    rows = [sea(7, RUN_A, first_ended + 3600, first_ended - 7200)]
    monkeypatch.setattr(s3, "log", lambda: rows)
    t = {"overrun": 1.5}
    # B has not gone to sea yet: its deadline is its own hire plus the quote, not A's long-past one
    assert cp._deadline(hire_b, t) == pytest.approx(hire_b["started"] + 10.0 * 1.5 * 3600)
    rows.append(sea(7, RUN_B, NOW + 40_000, NOW - 300))  # now B has
    assert cp._deadline(hire_b, t) == NOW + 40_000
    rows.append(sea(7, RUN_A, first_ended + 9999, NOW - 100))  # a late mark of A's own, written after B's: still not B's
    assert cp._deadline(hire_b, t) == NOW + 40_000


def test_a_mark_with_no_run_id_counts_only_from_the_hire_on(monkeypatch):
    from nothingup.viable.s1_operations import charter_poll as cp
    from nothingup.viable.s3_control import charter as s3

    hire = {"instance": 7, "run_id": RUN_B, "started": NOW - 600, "quote_hours": 10.0}
    rows = [sea(7, None, NOW - 999_999, NOW - 90_000), sea(7, None, NOW + 777, NOW - 100)]  # before the hire, and after it (from before 11 Nov)
    monkeypatch.setattr(s3, "log", lambda: rows)
    assert [r["deadline"] for r in cp.sea_marks(hire)] == [NOW + 777]
    assert cp._deadline(hire, {"overrun": 1.5}) == NOW + 777


def test_a_hire_with_no_quote_and_no_mark_of_its_own_still_has_no_deadline(monkeypatch):
    from nothingup.viable.s1_operations import charter_poll as cp
    from nothingup.viable.s3_control import charter as s3

    monkeypatch.setattr(s3, "log", lambda: [sea(7, RUN_A, NOW - 5000, NOW - 99_999)])
    with pytest.raises(cp.NotAttachable):
        cp._deadline({"instance": 7, "run_id": RUN_B, "started": NOW - 600}, {"overrun": 1.5})


class AuditVast:
    def __init__(self, listed, fail=()):
        self._listed, self.fail, self.released = listed, set(fail), []

    def instances(self):
        return self._listed

    def release(self, i):
        if int(i) in self.fail:
            raise RuntimeError(f"Vast.ai answered 503 for {i}")
        self.released.append(int(i))

    def credit(self):
        return 5.0


def audit_env(monkeypatch, hires, sailing=()):
    """The audit's collaborators, stubbed: the spend log's open hires, the berths held, and what it records."""
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s3star_audit import charter as s3star

    rec = SimpleNamespace(recorded=[], found=[], folded=[], logged=[])
    monkeypatch.setattr(s3star, "held_berths", lambda: set(sailing))
    monkeypatch.setattr(s3, "out_now", lambda rows=None, warm=False: hires)
    monkeypatch.setattr(s3, "record", lambda event, **k: rec.recorded.append((event, k)))
    monkeypatch.setattr(s3, "fold_billed", lambda: rec.folded.append(1) or [])
    monkeypatch.setattr(s3, "week_spent", lambda: 0.0)
    monkeypatch.setattr(s3star, "_found", lambda *a, **k: rec.found.append(a))
    monkeypatch.setattr(s3star.s5, "terms", lambda: {"weekly_budget": 30})
    return rec


def listed(i, run, **kw):
    return {"id": i, "label": f"thorp:{run}", "actual_status": "running", "dph_total": 0.5, "gpu_name": "RTX 4090", **kw}


def hire_row(i, run, **kw):
    return {"event": "hired", "instance": i, "provider": "vast", "run_id": run, "dph": 0.5, "started": NOW - 7200, "gpu": "RTX 4090", **kw}


def test_a_released_warm_box_is_recorded_under_the_voyage_it_was_serving(monkeypatch):
    """H7: a box kept warm carries its second voyage under its first one's label; the audit recorded the release (and its own
    finding) under the label's run, so the spend log's line for the second voyage never closed."""
    from nothingup.viable.s3star_audit import charter as s3star

    rec = audit_env(monkeypatch, [hire_row(7, RUN_B)])
    vast = AuditVast([listed(7, RUN_A, start_date=NOW - 7200)])
    res = s3star.audit(vast, release_orphans=True, force=True, log=lambda *a: None)
    assert vast.released == [7] and res["released"] == [7]
    (event, kw), = rec.recorded
    assert event == "released" and kw["run_id"] == RUN_B and kw["started"] == NOW - 7200
    assert [f[:4] for f in rec.found] == [("orphan", 7, RUN_B, "released")]  # under the live voyage's run, not the label's
    assert res["listed"][0]["run_id"] == RUN_B and res["listed"][0]["hire_started"] == NOW - 7200


def test_a_warm_box_whose_second_voyage_has_a_live_charter_is_not_an_orphan(monkeypatch):
    from nothingup.viable.s3star_audit import charter as s3star

    audit_env(monkeypatch, [hire_row(7, RUN_B)], sailing={RUN_B})
    res = s3star.audit(AuditVast([listed(7, RUN_A)]), release_orphans=True, force=True, log=lambda *a: None)
    assert res["orphans"] == [] and res["released"] == []


def test_a_listed_instance_with_no_hire_is_reported_under_its_labels_run(monkeypatch):
    from nothingup.viable.s3star_audit import charter as s3star

    audit_env(monkeypatch, [])
    res = s3star.audit(AuditVast([listed(8, RUN_A)]), log=lambda *a: None)
    assert res["listed"][0]["run_id"] == RUN_A and res["listed"][0]["hire_started"] is None


def test_a_young_instance_with_no_start_date_is_not_released_without_force(monkeypatch):
    from nothingup.viable.s3star_audit import charter as s3star

    audit_env(monkeypatch, [])
    vast = AuditVast([listed(9, RUN_A)])  # Vast.ai lists no start date
    res = s3star.audit(vast, release_orphans=True, log=lambda *a: None)
    assert vast.released == [] and 9 in res["held_back"]
    assert s3star.audit(vast, release_orphans=True, force=True, log=lambda *a: None)["released"] == [9]  # a person's say-so still does


# ------------------------------------------------------------------ M4: one failed release does not stop the rest


def test_one_failed_release_does_not_skip_the_other_orphans_or_the_billing_fold(monkeypatch):
    """M4: `vast.release` raising for the first orphan propagated out of the loop: the others stayed billing, `fold_billed` never
    ran, and the sweep's money alarms (which read the audit's result) were skipped with it."""
    from nothingup.viable.s3star_audit import charter as s3star

    rec = audit_env(monkeypatch, [])
    said: list[str] = []
    vast = AuditVast([listed(1, "r1", start_date=NOW - 7200), listed(2, "r2", start_date=NOW - 7200), listed(3, "r3", start_date=NOW - 7200)], fail={2})
    res = s3star.audit(vast, release_orphans=True, force=True, log=said.append)
    assert vast.released == [1, 3] and res["released"] == [1, 3]
    assert list(res["release_errors"]) == [2] and "503" in res["release_errors"][2]
    assert [k["instance"] for _, k in rec.recorded] == [1, 3]  # no "released" line for the ship that is still out and billing
    assert rec.folded == [1] and res["orphans"] == [1, 2, 3]
    assert any("RELEASE FAILED" in m and "instance 2" in m for m in said)


def test_a_failure_to_record_a_release_neither_unreleases_it_nor_stops_the_loop(monkeypatch):
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s3star_audit import charter as s3star

    audit_env(monkeypatch, [])
    calls = []

    def flaky(event, **k):
        calls.append(k["instance"])
        if k["instance"] == 1:
            raise ConnectionError("the spend log is down")

    monkeypatch.setattr(s3, "record", flaky)
    vast = AuditVast([listed(1, "r1", start_date=NOW - 7200), listed(2, "r2", start_date=NOW - 7200)])
    said: list[str] = []
    res = s3star.audit(vast, release_orphans=True, force=True, log=said.append)
    assert vast.released == [1, 2] and res["released"] == [1, 2] and calls == [1, 2] and res["release_errors"] == {}
    assert any("could not record it" in m for m in said)


# ------------------------------------------------------------------ M3: --release-orphans respects the deadline unless --force


def audit_cli(monkeypatch, **flags):
    import argparse

    from nothingup import cli
    from nothingup.viable.s1_operations import vast as vast_mod
    from nothingup.viable.s3star_audit import charter as s3star

    seen: dict = {}
    monkeypatch.setattr(vast_mod, "api_key", lambda: "k")
    monkeypatch.setattr(vast_mod, "http_transport", lambda key: None)
    monkeypatch.setattr(vast_mod, "Vast", lambda transport: SimpleNamespace())
    monkeypatch.setattr(s3star, "audit", lambda vast, **kw: seen.update(kw) or {"held_back": {}, "released": [], "release_errors": {}})
    args = argparse.Namespace(charter_cmd="audit", release_orphans=flags.get("release_orphans", False), force=flags.get("force", False))
    return cli._cmd_charter(args), seen


def test_release_orphans_alone_does_not_force(monkeypatch, capsys):
    """M3: `force=bool(args.release_orphans)` made the command the sweep's alerts print skip every deadline and grace check."""
    rc, seen = audit_cli(monkeypatch, release_orphans=True)
    assert rc == 0 and seen["release_orphans"] is True and seen["force"] is False


def test_force_with_release_orphans_forces(monkeypatch):
    rc, seen = audit_cli(monkeypatch, release_orphans=True, force=True)
    assert rc == 0 and seen["release_orphans"] is True and seen["force"] is True


def test_force_without_release_orphans_is_refused(monkeypatch, capsys):
    rc, seen = audit_cli(monkeypatch, force=True)
    assert rc == 2 and seen == {} and "only goes with --release-orphans" in capsys.readouterr().err


def test_the_audit_command_exits_non_zero_when_a_release_failed(monkeypatch):
    import argparse

    from nothingup import cli
    from nothingup.viable.s1_operations import vast as vast_mod
    from nothingup.viable.s3star_audit import charter as s3star

    monkeypatch.setattr(vast_mod, "api_key", lambda: "k")
    monkeypatch.setattr(vast_mod, "http_transport", lambda key: None)
    monkeypatch.setattr(vast_mod, "Vast", lambda transport: SimpleNamespace())
    monkeypatch.setattr(s3star, "audit", lambda vast, **kw: {"held_back": {}, "released": [1], "release_errors": {2: "boom"}})
    assert cli._cmd_charter(argparse.Namespace(charter_cmd="audit", release_orphans=True, force=False)) == 1


def test_the_parser_knows_force():
    from nothingup import cli

    args = cli.build_parser().parse_args(["charter", "audit", "--release-orphans", "--force"])
    assert args.release_orphans is True and args.force is True
    assert cli.build_parser().parse_args(["charter", "audit", "--release-orphans"]).force is False


# ------------------------------------------------------------------ M14: the index, and the deploy script


def test_the_spend_log_model_carries_the_index_the_migration_created():
    """M14: `spend_events_provider_ref` came from migration t7c8d9e0f1a2 but not from the model, so the next autogenerate
    would have proposed to drop it."""
    from nothingup.viable.records import SpendEvent

    idx = {i.name: [c.name for c in i.columns] for i in SpendEvent.__table__.indexes}
    assert idx["spend_events_provider_ref"] == ["provider", "instance_ref"] and "spend_events_instance" in idx


DEPLOY = Path(__file__).resolve().parents[1] / "scripts" / "deploy_azure.sh"
needs_bash = pytest.mark.skipif(sys.platform == "win32" or not DEPLOY.exists() or shutil.which("bash") is None,
                                reason="the deploy script is bash and is not in the container job's image")  # fmt: skip


def deploy_sandbox(tmp_path, *, az_script: str, psql_script: str = "exit 0"):
    """The script's two functions, sourced with a fake `az` and `psql` first on the PATH that log what they were asked."""
    import re

    text = DEPLOY.read_text()
    block = re.search(r"# --- begin: functions.*?\n(.*?)# --- end ---", text, re.S).group(1)
    (tmp_path / "bin").mkdir()
    for name, body in (("az", az_script), ("psql", psql_script)):
        f = tmp_path / "bin" / name
        f.write_text(f"#!/bin/bash\necho \"{name} $*\" >> '{tmp_path / 'calls.log'}'\n{body}\n")
        f.chmod(0o755)
    (tmp_path / "fns.sh").write_text(block)
    return tmp_path


def run_deploy_fn(tmp_path, call: str, **env):
    import subprocess

    e = {**os.environ, "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "COORD_APP": "thorp-coordinator",
         "RESOURCE_GROUP": "rg", "IMAGE_TAG": "acr.io/thorp:abc123", **env}  # fmt: skip
    for k in ("THORP_PG", "NOTHINGUP_PG"):
        e.pop(k, None) if k not in env else None
    return subprocess.run(["bash", "-c", f"set -euo pipefail; source '{tmp_path / 'fns.sh'}'; {call}"], env=e, capture_output=True, text=True, timeout=30)


def calls(tmp_path) -> list[str]:
    f = tmp_path / "calls.log"
    return f.read_text().splitlines() if f.exists() else []


@needs_bash
def test_a_sweep_job_that_does_not_exist_yet_is_said_and_passed_over(tmp_path):
    sb = deploy_sandbox(tmp_path, az_script='case "$*" in *"job show"*) echo "ERROR: (ResourceNotFound) The Resource \'Microsoft.App/jobs/thorp-coordinator-sweep\' under resource group \'rg\' was not found." >&2; exit 3;; esac')  # fmt: skip
    r = run_deploy_fn(sb, "update_sweep_job")
    assert r.returncode == 0 and "no thorp-coordinator-sweep job yet" in r.stdout
    assert not any("job update" in c for c in calls(sb))


@needs_bash
def test_a_failure_to_look_up_the_sweep_job_stops_the_deploy_instead_of_leaving_it_stale(tmp_path):
    """M14: `az containerapp job show ... 2>/dev/null` took any failure (a lapsed login, an ARM error) for "no job yet" and the
    deploy ended 0 with the sweep still on the old image."""
    sb = deploy_sandbox(tmp_path, az_script='case "$*" in *"job show"*) echo "ERROR: (AuthorizationFailed) The client does not have authorization" >&2; exit 1;; esac')  # fmt: skip
    r = run_deploy_fn(sb, "update_sweep_job; echo reached-the-end")
    assert r.returncode != 0 and "reached-the-end" not in r.stdout
    assert "AuthorizationFailed" in r.stderr and "was not updated" in r.stderr
    assert not any("job update" in c for c in calls(sb))


@needs_bash
def test_an_existing_sweep_job_is_moved_to_the_new_image(tmp_path):
    sb = deploy_sandbox(tmp_path, az_script="exit 0")
    r = run_deploy_fn(sb, "update_sweep_job")
    assert r.returncode == 0
    assert any("job update --name thorp-coordinator-sweep" in c and "--image acr.io/thorp:abc123" in c for c in calls(sb))


@needs_bash
def test_the_at_sea_notice_falls_back_to_nothingup_pg_and_does_not_wait_on_the_database(tmp_path):
    """M14 + SEC-H6: falls back to NOTHINGUP_PG with connect timeout and passes credentials via env (not argv)."""
    sb = deploy_sandbox(
        tmp_path,
        az_script="exit 0",
        psql_script='echo "PGCONNECT_TIMEOUT=${PGCONNECT_TIMEOUT:-unset} PGPASSWORD=${PGPASSWORD:-unset} PGSSLMODE=${PGSSLMODE:-unset}" >> "$(dirname "$0")/../calls.log"; echo 3',
    )
    r = run_deploy_fn(sb, "at_sea_notice", NOTHINGUP_PG="postgresql://u:topsecret@nothingup-db/thorp?sslmode=require")
    assert r.returncode == 0 and "3 voyage(s) at sea" in r.stdout
    log = calls(sb)
    assert any(c.startswith("psql ") and "-h nothingup-db" in c and "-d thorp" in c and "topsecret" not in c for c in log)
    assert "PGCONNECT_TIMEOUT=5 PGPASSWORD=topsecret PGSSLMODE=require" in log


@needs_bash
def test_thorp_pg_is_preferred_and_an_unreachable_database_is_never_fatal(tmp_path):
    sb = deploy_sandbox(tmp_path, az_script="exit 0", psql_script="echo 'could not connect' >&2; exit 2")
    r = run_deploy_fn(sb, "at_sea_notice", THORP_PG="postgresql://thorp-db/thorp", NOTHINGUP_PG="postgresql://other/thorp")
    assert r.returncode == 0 and "voyage(s) at sea" not in r.stdout
    assert any(c.startswith("psql ") and "-h thorp-db" in c and "-d thorp" in c for c in calls(sb))
