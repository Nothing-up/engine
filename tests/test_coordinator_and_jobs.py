from __future__ import annotations

import base64
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from nothingup import cli
from nothingup.app.dash.routes import factory as factory_routes
from nothingup.viable.s1_operations import charter_poll
from nothingup.viable.s2_coordination import lanes


def test_lanes_command_uses_nothingup_cli_for_charter() -> None:
    ln = lanes.Line(lane="vast", kind="spec", payload="hull-screens/screen-1/arm-1", text="vast: hull-screens/screen-1/arm-1")
    cmd = lanes.command(ln)
    assert isinstance(cmd, list)
    assert cmd[:4] == [sys.executable, "-m", "nothingup.cli", "charter"]
    assert cmd[4] == "sail"
    assert "thorp" not in " ".join(cmd)
    assert "backend" not in " ".join(cmd)


def test_cli_parses_charter_and_coordinator_subcommands() -> None:
    parser = cli.build_parser()
    a_sail = parser.parse_args(["charter", "sail", "hull-screens/s1/arm-1", "--gpu", "RTX 5090"])
    assert a_sail.command == "charter"
    assert a_sail.charter_cmd == "sail"
    assert a_sail.gpu == "RTX 5090"

    a_coord = parser.parse_args(["coordinator", "--keep", "--poll-seconds", "15"])
    assert a_coord.command == "coordinator"
    assert a_coord.keep is True
    assert a_coord.poll_seconds == 15.0


def test_materialize_vast_ssh_keys_and_public_key_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    fake_priv = "-----BEGIN OPENSSH PRIVATE KEY-----\nTESTKEYDATA\n-----END OPENSSH PRIVATE KEY-----\n"
    fake_pub = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITEST coordinator@nothingup"
    monkeypatch.setenv("VAST_SSH_PRIVATE_KEY", base64.b64encode(fake_priv.encode()).decode())
    monkeypatch.setenv("VAST_SSH_PUBLIC_KEY", fake_pub)

    cli._materialize_vast_ssh_keys()

    priv_file = tmp_path / ".ssh" / "id_ed25519"
    pub_file = tmp_path / ".ssh" / "id_ed25519.pub"
    assert priv_file.exists()
    assert priv_file.read_text(encoding="utf-8") == fake_priv
    if os.name != "nt":  # Windows chmod has no POSIX mode bits to assert on
        assert (priv_file.stat().st_mode & 0o777) == 0o600
    assert pub_file.read_text(encoding="utf-8").strip() == fake_pub
    assert charter_poll._public_key({}) == fake_pub


def test_api_factory_jobs_includes_coordinator_and_at_sea() -> None:
    now = datetime.now(UTC)
    fake_rows = [
        {
            "job_id": "01M9TEST1",
            "position": 0,
            "text": "vast: hull-screens/screen-1/arm-1",
            "kind": "spec",
            "payload": "hull-screens/screen-1/arm-1",
            "lane": "vast",
            "ship": "flagship-100m",
            "added_at": "1797299800",
            "spec_id": "abc123",
            "visibility": "private",
        }
    ]
    fake_coord = {
        "active": False,
        "last_heartbeat": (now - timedelta(hours=2)).isoformat(),
        "age_s": 7200,
        "stale_after_s": 180,
        "lanes": [{"lane": "vast", "kind": "charter", "enabled": True, "seats": 5, "line": None, "since": None, "updated_at": None}],
    }
    fake_sea = [
        {
            "id": 9,
            "text": "vast: hull-screens/screen-1/arm-0",
            "lane": "vast",
            "seat": 0,
            "kind": "spec",
            "name": "arm-0",
            "run_id": "deadbeef1234",
            "started": now.isoformat(),
            "started_ts": now.timestamp(),
            "ship": "flagship-100m",
            "run_status": "running",
            "tokens_seen": 125_000_000,
            "wall_minutes": 4.5,
            "hardware": "RTX 5090",
        }
    ]
    with (
        patch.object(factory_routes, "caller", return_value="justin"),
        patch("nothingup.app.dash.auth.user_profile", return_value={"username": "justin", "role": "sovereign"}),
        patch("nothingup.viable.jobs.mine", return_value=(fake_rows, {"queued": 1, "at_sea": 1})),
        patch("nothingup.viable.jobs.coordinator_status", return_value=fake_coord),
        patch("nothingup.viable.jobs.active_and_recent", return_value=(fake_sea, [])),
    ):
        resp = factory_routes.api_factory_jobs()
    assert resp["username"] == "justin"
    assert resp["is_operator"] is True
    assert len(resp["jobs"]) == 1
    assert len(resp["at_sea"]) == 1
    assert resp["at_sea"][0]["tokens_seen"] == 125_000_000
    assert resp["coordinator"]["active"] is False


def test_charter_required_does_not_exempt_hull_screen_arms() -> None:
    from nothingup.viable import charter_policy

    assert charter_policy.check_required({"name": "screen-20261215-015711-arm-1-4to1-gdn-25l"}) != []
    assert charter_policy.check_required({"name": "custom-arm", "hull_screen": {"screen_id": "s1"}}) != []
    assert charter_policy.check_required({"name": "handwritten-unregistered-run"}) != []


def test_shard_bucket_local_manifest_falls_back_to_remote_download_file(tmp_path: Path, monkeypatch) -> None:
    import json

    from nothingup.kernel import paths
    from nothingup.viable.s1_operations import shard_bucket

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    monkeypatch.setenv("NOTHINGUP_SHARD_STORE", "az://thorp-shards")
    monkeypatch.setenv("NOTHINGUP_BOX_AZURE_SAS_URL", "https://stnothinguplibrary.blob.core.windows.net/thorp-shards?sig=x")

    class FakeStore:
        def exists(self, key: str) -> bool:
            return key == "cargo/manifests/deadbeef.json"

        def download_file(self, key: str, local: Path) -> None:
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(json.dumps({"run_id": "deadbeef", "store": "az://thorp-shards", "chunks": []}), encoding="utf-8")

    monkeypatch.setattr(shard_bucket, "open_store", lambda uri=None, token=None: FakeStore())
    mf = shard_bucket.local_manifest("deadbeef")
    assert mf is not None
    assert mf["run_id"] == "deadbeef"
    assert (tmp_path / "charter" / "bucket" / "deadbeef.json").is_file()


def test_sync_env_baked_fast_path_skips_uv_sync(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from nothingup.kernel import paths
    from nothingup.viable.s1_operations.box import Box

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    cmds: list[str] = []

    def fake_run(argv, **_kw):
        cmd = argv[-1] if isinstance(argv, list) else str(argv)
        cmds.append(cmd)
        if ".baked-uv-lock.sha256" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="MATCH\n", stderr="")
        if "pip install" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="Installed nothingup\n", stderr="")
        if "en_core_web_sm" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="skipped\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    box = Box("127.0.0.1", 22, run=fake_run)
    box.groups = ("cuda", "cloud")
    box.sync_env(sleep=lambda _s: None)

    assert any("pip install" in c and "--no-deps -e" in c for c in cmds)
    assert not any("uv sync" in c and "nohup" in c for c in cmds)


def test_sync_env_raises_slow_line_on_wall_clock_cap(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    import pytest

    from nothingup.kernel import paths
    from nothingup.viable.s1_operations.box import Box, SlowLine

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(s: float) -> None:
        now[0] += s

    net_bytes = [0]

    def fake_run(argv, **_kw):
        cmd = argv[-1] if isinstance(argv, list) else str(argv)
        if ".baked-uv-lock.sha256" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="DRIFT\n", stderr="")
        if "/proc/net/dev" in cmd:
            # Fast enough (> 5 MB/s) so only wall-clock cap triggers
            net_bytes[0] += 150_000_000
            return subprocess.CompletedProcess(
                argv, 0, stdout=f"| 500 | {net_bytes[0]} | Downloading torch", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    box = Box("127.0.0.1", 22, run=fake_run)
    box.groups = ("cuda", "cloud")
    with pytest.raises(SlowLine, match="wall-clock cap"):
        box.sync_env(sleep=fake_sleep, every_s=15.0, clock=fake_clock, max_s=60.0)


def test_sync_env_raises_slow_line_on_low_download_rate(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    import pytest

    from nothingup.kernel import paths
    from nothingup.viable.s1_operations.box import Box, SlowLine

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(s: float) -> None:
        now[0] += s

    net_bytes = [0]

    def fake_run(argv, **_kw):
        cmd = argv[-1] if isinstance(argv, list) else str(argv)
        if ".baked-uv-lock.sha256" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="DRIFT\n", stderr="")
        if "/proc/net/dev" in cmd:
            # 10 MB per 15s -> ~0.67 MB/s (< 5 MB/s floor after 45s)
            net_bytes[0] += 10_000_000
            return subprocess.CompletedProcess(
                argv, 0, stdout=f"| 50 | {net_bytes[0]} | Downloading torch", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    box = Box("127.0.0.1", 22, run=fake_run)
    box.groups = ("cuda", "cloud")
    with pytest.raises(SlowLine, match="average download"):
        box.sync_env(sleep=fake_sleep, every_s=15.0, clock=fake_clock, max_s=180.0)


def test_recalled_sigterm_and_reconciled_never_trip_vast_breaker() -> None:
    from nothingup.viable.s2_coordination import lanes

    ln = lanes.Line(
        lane="vast",
        kind="spec",
        payload="screen-1/arm-1",
        text="vast: screen-1/arm-1",
        run_id="run-breaker-test",
    )
    seat = {"line": ln, "since_ts": 1000.0}
    failures: dict[str, int] = {}
    paused_calls: list[tuple] = []

    with (
        patch.object(lanes, "_save_breaker_state"),
        patch.object(lanes, "_retry_abroad"),
        patch.object(lanes, "alert"),
        patch.object(lanes, "box_failure_limit", return_value=2),
        patch.object(lanes, "set_lane", side_effect=lambda *a, **k: paused_calls.append((a, k)) or True),
    ):
        # 2 SIGTERM recalls via spend log status must NOT increment box_failures or pause vast
        sigterm_log = [
            {"at": "2026-12-15T10:00:00", "event": "hired", "run_id": ln.run_id},
            {"at": "2026-12-15T10:01:00", "event": "released", "run_id": ln.run_id, "status": "recalled (SIGTERM)"},
        ]
        with patch("nothingup.viable.s3_control.charter.log", return_value=sigterm_log):
            lanes._charter_ended("vast", seat, 1, failures, lambda _m: None)
            lanes._charter_ended("vast", seat, 1, failures, lambda _m: None)
        # Direct reconciled / SIGTERM exit codes are also neutral
        lanes._charter_ended("vast", seat, "reconciled: orphan cleaned", failures, lambda _m: None)
        lanes._charter_ended("vast", seat, 143, failures, lambda _m: None)
        assert failures.get("vast", 0) == 0
        assert paused_calls == []

        # 2 real BoxError fit-out failures MUST still trip the vast breaker
        fitout_log = [
            {"at": "2026-12-15T10:05:00", "event": "hired", "run_id": ln.run_id},
            {
                "at": "2026-12-15T10:06:00",
                "event": "released",
                "run_id": ln.run_id,
                "status": "lost",
                "error": "BoxError: ssh timed out",
            },
        ]
        with patch("nothingup.viable.s3_control.charter.log", return_value=fitout_log):
            lanes._charter_ended("vast", seat, 1, failures, lambda _m: None)
            assert failures["vast"] == 1
            assert paused_calls == []
            lanes._charter_ended("vast", seat, 1, failures, lambda _m: None)
        assert len(paused_calls) == 1
        assert paused_calls[0][0][:2] == ("vast", False)


def test_coordinator_leader_lock_retries_then_acquires_and_unlocks() -> None:
    import pytest

    from nothingup.viable.s2_coordination import supervisor

    executed: list[tuple[str, tuple]] = []
    attempts = [0]
    closed = [False]

    class FakeCursor:
        def __init__(self, val: bool):
            self._val = val

        def fetchone(self):
            return (self._val,)

    class FakeConn:
        def execute(self, sql: str, params=()):
            executed.append((sql, params))
            if "pg_try_advisory_lock" in sql:
                attempts[0] += 1
                return FakeCursor(attempts[0] >= 3)
            return FakeCursor(True)

        def close(self) -> None:
            closed[0] = True

    logs: list[str] = []
    now = [0.0]

    def fake_sleep(s: float) -> None:
        now[0] += s

    with supervisor.coordinator_leader_lock(
        retry_s=3.0,
        timeout_s=30.0,
        log=logs.append,
        sleep=fake_sleep,
        clock=lambda: now[0],
        conn_factory=FakeConn,
    ):
        assert attempts[0] == 3
        assert any("waiting for previous coordinator revision" in m for m in logs)
    assert closed[0] is True
    assert any("pg_advisory_unlock" in sql for sql, _ in executed)

    # Timeout raises AlreadyRunning cleanly
    class AlwaysHeldConn:
        def execute(self, sql: str, params=()):
            return FakeCursor(False)

        def close(self) -> None:
            pass

    now2 = [0.0]
    with pytest.raises(supervisor.AlreadyRunning, match="leader lock"):
        with supervisor.coordinator_leader_lock(
            retry_s=3.0,
            timeout_s=6.0,
            log=lambda _m: None,
            sleep=lambda s: now2.__setitem__(0, now2[0] + s),
            clock=lambda: now2[0],
            conn_factory=AlwaysHeldConn,
        ):
            pass


def test_sanitize_log_tail_and_step_telemetry_parsing() -> None:
    raw = "\n".join(
        [
            "export THORP_PG=postgresql://thorp:supersecret@db.example.com:5432/thorp",
            "fetching https://stnothinguplibrary.blob.core.windows.net/thorp-shards/a.bin?sv=2025&sig=SECRET123&se=2026",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload",
            "HF_TOKEN=hf_AbCdEfGhIjKlMnOpQrStUvWxYz",
            "RuntimeError: CUDA out of memory",
        ]
    )
    cleaned = charter_poll.sanitize_log_tail(raw)
    assert "supersecret" not in cleaned
    assert "SECRET123" not in cleaned
    assert "secretpayload" not in cleaned
    assert "hf_AbCdEfGhIjKlMnOpQrStUvWxYz" not in cleaned
    assert "RuntimeError: CUDA out of memory" in cleaned

    telem = charter_poll.parse_latest_step_telemetry(
        "step 1200/16783 loss 2.4123 mtp 2.5500 lr 8.00e-04 185234 tok/s mem 18.2 GB 112.0 TFLOP/s (6N)"
    )
    assert telem == {
        "step": 1200,
        "total": 16783,
        "loss": 2.4123,
        "tokens_per_s": 185234.0,
        "mem_gb": 18.2,
    }
    detail = charter_poll.format_step_phase_detail(telem)
    assert detail == "step 1,200 / 16,783 · loss 2.41 · 185k tok/s · 18.2 GB VRAM"


def test_factory_lane_open_and_jobs_retry_require_operator() -> None:
    # Non-operator founder is denied both endpoints
    with (
        patch.object(factory_routes, "caller", return_value="alice"),
        patch("nothingup.app.dash.auth.user_profile", return_value={"username": "alice", "role": "founder"}),
    ):
        r_open = factory_routes.post_factory_lane_open("vast", {"why": "test"})
        r_retry = factory_routes.post_factory_jobs_retry({"run_id": "abc123"})
    assert r_open["opened"] is False
    assert "permission denied" in r_open["error"]
    assert r_retry["retried"] is False
    assert "permission denied" in r_retry["error"]

    # Operator succeeds on lane open (resets breaker_state) and job retry
    with (
        patch.object(factory_routes, "caller", return_value="justin"),
        patch("nothingup.app.dash.auth.user_profile", return_value={"username": "justin", "role": "sovereign"}),
        patch("nothingup.viable.s2_coordination.lanes.set_lane", return_value=True) as mock_set,
        patch("nothingup.viable.s2_coordination.lanes._save_breaker_state") as mock_save,
        patch("nothingup.viable.jobs.retry_failed", return_value={"retried": True, "job_id": "01JRETRY", "lane": "vast"}),
    ):
        r_open_ok = factory_routes.post_factory_lane_open("vast", {"why": "fixed"})
        r_retry_ok = factory_routes.post_factory_jobs_retry({"run_id": "abc123"})
    assert r_open_ok["opened"] is True
    assert r_open_ok["lane"] == "vast"
    mock_set.assert_called_once()
    mock_save.assert_called_once_with(
        "vast", {"box_failures": 0, "slow_failures": 0, "mac_failures": 0, "paused_reason": None}
    )
    assert r_retry_ok["retried"] is True
    assert r_retry_ok["job_id"] == "01JRETRY"
