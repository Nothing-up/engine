from __future__ import annotations

import base64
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


def test_charter_required_admits_hull_screen_arms() -> None:
    from nothingup.viable import charter_policy

    assert charter_policy.check_required({"name": "screen-20261215-015711-arm-1-4to1-gdn-25l"}) == []
    assert charter_policy.check_required({"name": "custom-arm", "hull_screen": {"screen_id": "s1"}}) == []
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
