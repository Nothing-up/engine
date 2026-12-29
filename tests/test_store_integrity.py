"""Store, run-state and terms integrity (16 December audit, finding 12): a failed download leaves no file, the shard
store is looked up in one order, a voyage at sea is `running` and not `failed`, and the object store is proved with the
box's own credentials before a GPU is hired."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.kernel import object_store as O
from nothingup.viable import run_state
from nothingup.viable.s1_operations import charter as C
from nothingup.viable.s1_operations import store_preflight as P
from nothingup.viable.s2_coordination import lanes

# ------------------------------------------------------------------ atomic downloads


def test_a_missing_object_leaves_no_file(tmp_path):
    st = O.LocalObjectStore(f"file://{tmp_path / 'bucket'}")
    dst = tmp_path / "out" / "manifest.json"
    with pytest.raises(FileNotFoundError):
        st.download_file("megashards/x/manifest.json", dst)
    assert not dst.exists() and not list((tmp_path / "out").glob("*")) if dst.parent.exists() else True


class FakeBlob:
    def __init__(self, data: bytes, fail_after: int | None):
        self.data, self.fail_after = data, fail_after

    def download_blob(self, max_concurrency=1):
        outer = self

        class Stream:
            def readinto(self, f):
                if outer.fail_after is not None:
                    f.write(outer.data[: outer.fail_after])
                    raise ConnectionError("the line dropped mid-download")
                f.write(outer.data)

        return Stream()


def azure_with(blob: FakeBlob) -> O.AzureBlobObjectStore:
    st = O.AzureBlobObjectStore("az://thorp-shards")
    st._client = SimpleNamespace(get_blob_client=lambda name: blob)
    return st


def test_a_download_that_fails_part_way_leaves_nothing(tmp_path):
    """15 December: manifest.json was opened for writing before the request succeeded, so a 404 left 0 bytes that
    crashed the next attempt with a JSONDecodeError."""
    dst = tmp_path / "pack" / "manifest.json"
    with pytest.raises(ConnectionError):
        azure_with(FakeBlob(b'{"shards": [1, 2, 3]}', fail_after=5)).download_file("m/manifest.json", dst)
    assert not dst.exists()
    assert list(dst.parent.glob("*")) == []  # no .part file either


def test_a_good_download_lands_whole_and_replaces_a_stale_file(tmp_path):
    dst = tmp_path / "pack" / "manifest.json"
    dst.parent.mkdir()
    dst.write_text("stale")
    azure_with(FakeBlob(b'{"ok": true}', fail_after=None)).download_file("m/manifest.json", dst)
    assert dst.read_text() == '{"ok": true}'
    assert list(dst.parent.glob(".*")) == []


def test_a_failed_download_keeps_the_file_that_was_there(tmp_path):
    dst = tmp_path / "manifest.json"
    dst.write_text("good")
    with pytest.raises(ConnectionError):
        azure_with(FakeBlob(b"abcdefgh", fail_after=3)).download_file("m", dst)
    assert dst.read_text() == "good"


# ------------------------------------------------------------------ one order for the shard store


def test_shard_store_is_read_before_the_object_store(tmp_path, monkeypatch):
    a, b = tmp_path / "shards", tmp_path / "runs"
    monkeypatch.setenv("NOTHINGUP_SHARD_STORE", f"file://{a}")
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", f"file://{b}")
    assert O.open_shard_store().uri.endswith("shards")
    assert O.open_store().uri.endswith("runs")  # checkpoints still go to the object store
    monkeypatch.delenv("NOTHINGUP_SHARD_STORE")
    assert O.open_shard_store().uri.endswith("runs")
    monkeypatch.delenv("NOTHINGUP_OBJECT_STORE")
    assert O.open_shard_store() is None


# ------------------------------------------------------------------ a voyage at sea is running


@pytest.mark.parametrize("status", ["sailing", "Sailing", "running", "chartered"])
def test_a_voyage_at_sea_is_running(status):
    assert run_state.state_of(status)[0] == "running"


def test_other_states_are_unchanged():
    assert run_state.state_of("finished")[0] == "finished"
    assert run_state.state_of("chartered: failed (exit 1)")[0] == "failed"
    assert run_state.state_of("chartered: overran")[0] == "stopped"
    assert run_state.state_of("recalled: signal")[0] == "recalled"
    assert run_state.state_of("something unknown")[0] == "failed"


def test_unfinished_says_why():
    rec = SimpleNamespace(get_run=lambda rid: {"status": "sailing"})
    assert "not brought home" in C.unfinished_why(rec, "r", {})
    assert "'sailing'" in C.unfinished_why(rec, "r", {"metrics": 12})


# ------------------------------------------------------------------ the store, proved before a hire


def test_payload_lines_become_an_environment():
    env = P.parse_env("export AZURE_STORAGE_SAS_TOKEN='sv=2024&sig=a%2Fb'\nexport NOTHINGUP_OBJECT_STORE=\"az://c/p\"\nnot an export\n")
    assert env == {"AZURE_STORAGE_SAS_TOKEN": "sv=2024&sig=a%2Fb", "NOTHINGUP_OBJECT_STORE": "az://c/p"}
    assert P.parse_env(None) == {}


def test_the_probe_has_the_boxs_credentials_and_not_the_coordinators():
    base = {"PATH": "/bin", "AZURE_STORAGE_CONNECTION_STRING": "coordinator-key", "AZURE_STORAGE_KEY": "k", "HOME": "/h"}
    env = P.probe_env("export AZURE_STORAGE_SAS_TOKEN='box-sas'\n", base)
    assert env == {"PATH": "/bin", "HOME": "/h", "AZURE_STORAGE_SAS_TOKEN": "box-sas", "AWS_EC2_METADATA_DISABLED": "true"}


def test_nothing_is_probed_when_boxes_write_to_no_store(monkeypatch):
    monkeypatch.delenv("NOTHINGUP_OBJECT_STORE", raising=False)
    ran = []
    assert P.check(run=lambda *a, **k: ran.append(1)) is None and not ran


def fake_run(code=0, err="", exc=None):
    def run(cmd, **kw):
        if exc:
            raise exc
        return SimpleNamespace(returncode=code, stdout="", stderr=err)

    return run


def test_probe_failures_are_worded(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", "az://thorp-shards")
    assert P.check("", run=fake_run(0)) is None
    why = P.check("", run=fake_run(1, "Traceback...\nazure.core.exceptions.HttpResponseError: AuthorizationPermissionMismatch"))
    assert "AuthorizationPermissionMismatch" in why and "az://thorp-shards" in why
    assert "did not finish" in P.check("", run=fake_run(exc=subprocess.TimeoutExpired("x", 1)), timeout=1)
    assert "could not run" in P.check("", run=fake_run(exc=OSError("no python")))


@pytest.mark.skipif(not hasattr(os, "geteuid"), reason="file modes and euid are POSIX")
def test_the_real_probe_passes_on_a_writable_store_and_fails_on_a_read_only_one(tmp_path, monkeypatch):
    good = tmp_path / "good"
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", f"file://{good}")
    assert P.check("") is None
    assert not list(good.rglob("*.probe"))  # the probe cleaned up after itself
    if os.geteuid() == 0:
        pytest.skip("root can write to a read-only directory")
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", f"file://{ro}")
        why = P.check("")
        assert why and "cannot use" in why
    finally:
        ro.chmod(0o700)


def test_the_answer_is_cached_and_refreshed_in_the_background(monkeypatch):
    P.forget()
    clock = [1000.0]
    calls = []

    def check_fn():
        calls.append(clock[0])
        return None if len(calls) == 1 else "AuthorizationPermissionMismatch"

    now = lambda: clock[0]  # noqa: E731
    assert P.blocked(now, check_fn, background=False) is None and len(calls) == 1
    clock[0] += 100
    assert P.blocked(now, check_fn, background=False) is None and len(calls) == 1  # inside the 5 minutes
    clock[0] += 300
    assert P.blocked(now, check_fn, background=False) == "AuthorizationPermissionMismatch" and len(calls) == 2
    clock[0] += 30
    assert P.blocked(now, check_fn, background=False) == "AuthorizationPermissionMismatch" and len(calls) == 2
    clock[0] += 40  # a failing store is asked again after a minute, not five
    P.blocked(now, check_fn, background=False)
    assert len(calls) == 3
    P.forget()


def test_a_voyage_is_refused_before_a_hire_when_the_store_is_not_ready(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", "az://thorp-shards")
    monkeypatch.setattr(P, "check", lambda *a, **k: "the box's credentials cannot use az://thorp-shards: AuthorizationPermissionMismatch")
    with pytest.raises(P.StoreNotReady, match="AuthorizationPermissionMismatch"):
        P.require()
    monkeypatch.setattr(P, "check", lambda *a, **k: None)
    said = []
    P.require(said.append)
    assert said and "took a write" in said[0]
    P.forget()


def test_the_lane_stays_closed_while_the_store_is_not_ready(monkeypatch):
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import charter as s5

    monkeypatch.setattr(s3, "out_now", lambda: [])
    monkeypatch.setattr(s5, "terms", lambda: {"max_instances": 1})
    monkeypatch.setattr(P, "blocked", lambda *a, **k: "no write permission")
    assert "object store is not ready" in lanes.ship_out() and "no write permission" in lanes.ship_out()
    monkeypatch.setattr(P, "blocked", lambda *a, **k: None)
    assert lanes.ship_out() is None


def test_the_lane_check_does_not_depend_on_the_spend_log(monkeypatch):
    from nothingup.viable.s3_control import charter as s3

    def boom():
        raise RuntimeError("no Postgres store configured")

    monkeypatch.setattr(s3, "out_now", boom)
    monkeypatch.setattr(P, "blocked", lambda *a, **k: "no write permission")
    assert "no write permission" in lanes.ship_out()


def test_the_probe_runs_in_isolated_mode_with_the_current_python():
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    os.environ["NOTHINGUP_OBJECT_STORE"] = "file:///tmp/x"
    try:
        P.check("", run=run)
    finally:
        del os.environ["NOTHINGUP_OBJECT_STORE"]
    assert seen["cmd"][:3] == [sys.executable, "-I", "-c"] and Path(sys.executable).exists()


def test_store_available_reflects_pg_config_and_box_mode(monkeypatch, tmp_path):
    from nothingup.viable import store

    monkeypatch.delenv("NOTHINGUP_SHIP_LOG", raising=False)
    monkeypatch.delenv("NOTHINGUP_PAPERS", raising=False)
    monkeypatch.setenv("NOTHINGUP_PG", "postgresql://user:pw@localhost:5432/db")
    assert store.available() is True

    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    assert store.available() is False

    monkeypatch.delenv("NOTHINGUP_SHIP_LOG", raising=False)
    monkeypatch.setenv("NOTHINGUP_PAPERS", str(tmp_path / "papers.json"))
    assert store.available() is False

    monkeypatch.delenv("NOTHINGUP_PAPERS", raising=False)
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)
    monkeypatch.delenv("THORP_PG", raising=False)
    monkeypatch.setattr(store.config, "store_url", lambda: "")
    assert store.available() is False
