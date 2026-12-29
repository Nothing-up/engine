"""Regression tests for Workstream 1: Engine Security, API, Distributed Scheduler & Infra.

Covers SEC-C1..C6, SEC-H1..H3, SEC-H5..H7, SEC-M1, and FastAPI live route / allowlist parity.
"""

from __future__ import annotations

import io
import json
import sqlite3
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


def _collect_routes(routes, prefix: str = ""):
    out = []
    for r in routes:
        if hasattr(r, "original_router"):
            ctx = getattr(r, "include_context", None)
            sub_prefix = getattr(ctx, "prefix", "") or ""
            out.extend(_collect_routes(r.original_router.routes, prefix + sub_prefix))
        elif hasattr(r, "path"):
            out.append((prefix + r.path, set(getattr(r, "methods", None) or ()), getattr(r, "operation_id", None)))
    return out


# ---- SEC-C1: RCE / cmd: Queue Injection & shell=True elimination ----


def test_sec_c1_run_name_and_queue_text_validation() -> None:
    from nothingup.viable import jobs

    assert jobs.validate_run_name("333m@hargrave-base-s42") == "333m@hargrave-base-s42"
    assert jobs.validate_run_name("smoke_1") == "smoke_1"
    for bad in ("cmd: id", "hold: approval", "wait: other", "fill: cmd: id", "bad name", "a:b", "foo\nbar", ""):
        with pytest.raises(ValueError):
            jobs.validate_run_name(bad)

    assert jobs.validate_queue_text("vast: 333m@hargrave-base-s42") == "vast: 333m@hargrave-base-s42"
    for bad_q in ("cmd: id", "vast: cmd: id", "au-dc: cmd: whoami", "hold: signoff", "wait: x", "a\nb"):
        with pytest.raises(ValueError):
            jobs.validate_queue_text(bad_q)


def test_sec_c1_lanes_parse_and_command_refuse_shell_injection() -> None:
    from nothingup.viable.s2_coordination import lanes

    with pytest.raises(PermissionError):
        lanes.parse("vast: cmd: id", allow_cmd=False)
    with pytest.raises(PermissionError):
        lanes.parse("fill: cmd: id", allow_cmd=False)

    ln = lanes.parse("cmd: echo hello")
    assert lanes.command(ln) == ["echo", "hello"]

    bad_ln = lanes.parse("cmd: echo hi; id")
    with pytest.raises(ValueError):
        lanes.command(bad_ln)

    bad_exe = lanes.parse("cmd: /bin/sh -c id")
    with pytest.raises(ValueError):
        lanes.command(bad_exe)


def test_sec_c1_lane_daemon_never_uses_shell_true(monkeypatch, tmp_path: Path) -> None:
    from nothingup.viable.s2_coordination import lane_daemon, lanes

    seen: dict = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            seen["cmd"] = cmd
            seen["shell"] = kwargs.get("shell")
            self.pid = 12345

    monkeypatch.setattr(lane_daemon.subprocess, "Popen", FakePopen)
    launcher = lane_daemon._make_default_launch(tmp_path, lanes)
    ln = lanes.parse("cmd: PYTHONPATH=src echo hello")
    launcher(ln, 0)
    assert isinstance(seen["cmd"], list)
    assert seen["shell"] is False


# ---- SEC-C2: Arbitrary file read via multimodal source_path ----


def test_sec_c2_stage_media_part_rejects_untrusted_and_escape(tmp_path: Path) -> None:
    from nothingup.viable import content_pipelines as cp

    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    stage_root = tmp_path / "stage"
    stage_root.mkdir()
    media_dir = stage_root / "media"

    # Untrusted source_path rejected outright
    with pytest.raises(ValueError, match="not permitted"):
        cp._stage_media_part({"type": "image", "source_path": str(secret)}, media_dir)

    # Trusted mode still rejects paths outside stage_root
    with pytest.raises(ValueError, match="escapes stage root"):
        cp._stage_media_part(
            {"type": "image", "source_path": str(secret)},
            media_dir,
            stage_root=stage_root,
            allow_source_path=True,
        )

    # Symlink inside stage_root pointing outside is rejected
    link = stage_root / "evil.png"
    link.symlink_to(secret)
    with pytest.raises(ValueError, match="symlink"):
        cp._stage_media_part(
            {"type": "image", "source_path": str(link)},
            media_dir,
            stage_root=stage_root,
            allow_source_path=True,
        )

    # Legitimate file inside stage_root succeeds
    ok_img = stage_root / "ok.png"
    ok_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    staged, _digest, nbytes = cp._stage_media_part(
        {"type": "image", "source_path": str(ok_img)},
        media_dir,
        stage_root=stage_root,
        allow_source_path=True,
    )
    assert nbytes == 8
    assert staged["media_ref"].startswith("media/")


def test_sec_c2_factory_pipelines_strips_source_path() -> None:
    from nothingup.app.dash.routes.factory_pipelines import _strip_untrusted_source_paths

    cleaned = _strip_untrusted_source_paths(
        {"messages": [{"content": [{"type": "image", "source_path": "/proc/self/environ", "media_ref": "a.png"}]}]}
    )
    part = cleaned["messages"][0]["content"][0]
    assert "source_path" not in part
    assert part["media_ref"] == "a.png"


def test_sec_h5_zip_bomb_cap(monkeypatch, tmp_path: Path) -> None:
    from nothingup.viable import content_pipelines as cp

    monkeypatch.setattr(cp, "MAX_ZIP_TOTAL_BYTES", 1024)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.png", b"A" * 2048)

    rec = {"owner_username": "alice", "pipeline_id": "p1", "vertical": "other", "region": "AU", "sources": []}
    monkeypatch.setattr(cp, "_pipeline_dir", lambda _o, _p: tmp_path)
    with pytest.raises(cp.PipelineError, match="uncompressed size"):
        cp._add_media_upload_to_pipeline(
            "alice", rec, pipeline_id="p1", filename="bomb.zip", raw_bytes=buf.getvalue(), rights="own"
        )


def test_sec_h5_defusedxml_blocks_xxe(monkeypatch) -> None:
    from defusedxml.common import EntitiesForbidden

    from nothingup.viable import content_pipelines as cp

    xxe = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b"<rss><channel><item><title>&xxe;</title></item></channel></rss>"
    )
    monkeypatch.setattr(cp, "_http_get_bytes", lambda _u: xxe)
    with pytest.raises(EntitiesForbidden):
        cp._fetch_url_feed({"url": "https://example.com/feed.xml"})


# ---- SEC-C3 & SEC-H3: Spend controls, hire lock, warm reap, lease loss, hull screen ----


def test_sec_c3_teaching_launch_enforces_role_quota_and_ceiling(monkeypatch) -> None:
    from nothingup.app.dash import cost
    from nothingup.app.dash.routes import factory_teaching as ft
    from nothingup.viable import store

    monkeypatch.setattr(
        ft, "_register_profile", lambda: {"ok": True, "username": "bob", "role": "learner", "profile": {}}
    )
    res_role = ft._teaching_launch({"teach": {}}, "full")
    assert res_role["ok"] is False
    assert "permission denied" in res_role["error"]

    monkeypatch.setattr(
        ft, "_register_profile", lambda: {"ok": True, "username": "alice", "role": "founder", "profile": {}}
    )
    monkeypatch.setattr(ft, "_teaching_student", lambda _b: {"params_m": 70.0, "class_id": None, "base_id": None, "ingredients": [], "heldout_spec": {}})
    res_cap = ft._teaching_launch({"teach": {}, "max_cost_usd": 99999.0}, "full")
    assert res_cap["ok"] is False
    assert "ceiling" in res_cap["error"]

    # Fail closed on StoreDown
    def _boom(_u):
        raise store.StoreDown("db offline")

    monkeypatch.setattr(cost, "training_quota_payload", _boom)
    res_down = ft._teaching_launch({"teach": {}, "max_cost_usd": 10.0}, "full")
    assert res_down["ok"] is False
    assert "failed closed" in res_down["error"]


def test_sec_c3_register_fails_closed_on_store_down(monkeypatch) -> None:
    from nothingup.app.dash import cost
    from nothingup.app.dash.routes import factory as fr
    from nothingup.viable import store

    monkeypatch.setattr(fr, "_register_profile", lambda: {"ok": True, "username": "alice", "role": "founder"})

    def _boom(_u):
        raise store.StoreDown("db offline")

    monkeypatch.setattr(cost, "training_quota_payload", _boom)
    res = fr.post_factory_register({"spec": {"name": "smoke_1"}})
    assert res["registered"] is False
    assert "failing closed" in res["error"]


def test_sec_h3_cap_left_counts_in_flight_spend(monkeypatch) -> None:
    import time

    from nothingup.viable import store
    from nothingup.viable.s1_operations import charter as ch
    from nothingup.viable.s3_control import charter as s3

    now = time.time()
    monkeypatch.setattr(store, "one", lambda _q, **_kw: {"spend_cap": 10.0})
    monkeypatch.setattr(
        s3,
        "log",
        lambda: [
            {"event": "released", "run_id": "r1", "cost": 3.0, "instance": 1},
            {"event": "hired", "run_id": "r1", "instance": 2, "dph": 4.0, "started": now - 3600.0},
        ],
    )
    left = ch.cap_left("r1")
    assert left is not None
    assert left == pytest.approx(3.0, abs=0.1)


def test_sec_h3_warm_reap_creates_parent_dir(monkeypatch, tmp_path: Path) -> None:
    from nothingup.kernel import paths
    from nothingup.viable.s1_operations import warm

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    with warm._warm_lock():
        assert (tmp_path / "charter" / "warm.lock").exists()


def test_sec_h3_auto_release_orphans_defaults_true() -> None:
    from nothingup.viable.s2_coordination import lanes
    from nothingup.viable.s5_policy import charter as s5

    assert s5.DEFAULTS["auto_release_orphans"] is True
    assert lanes.ORPHAN_HARD_TTL_S > 0


def test_sec_h3_leases_signals_lost_event(monkeypatch) -> None:
    from nothingup.viable.s2_coordination import leases

    lost_evt = threading.Event()
    called: list[str] = []
    monkeypatch.setattr(leases, "acquire", lambda *_a, **_kw: 1)

    calls = {"n": 0}

    def fake_renew(*_a, **_kw):
        calls["n"] += 1
        return False

    def fake_acquire(*_a, **_kw):
        if calls["n"] == 0:
            return 1
        raise leases.NoBerth("berth taken")

    monkeypatch.setattr(leases, "acquire", fake_acquire)
    monkeypatch.setattr(leases, "renew", fake_renew)
    monkeypatch.setattr(leases, "release", lambda *_a, **_kw: None)

    with leases.hold(1, "run-xyz", renew_s=0.01, lost_event=lost_evt, on_lost=lambda r, _e: called.append(r)):
        assert lost_evt.wait(timeout=1.0)
    assert called == ["run-xyz"]


def test_sec_h1_hull_screen_id_traversal_and_ownership(monkeypatch, tmp_path: Path) -> None:
    from nothingup.factory import hull_screen_service as hss

    monkeypatch.setattr(hss, "_hull_screens_dir", lambda: tmp_path)
    assert hss.api_factory_hull_screen_status("../../etc/passwd")["error"] == "invalid screen_id"

    sdir = tmp_path / "screen-20261229-000000"
    sdir.mkdir()
    (sdir / "screen.json").write_text(
        json.dumps({"screen_id": "screen-20261229-000000", "owner": "alice", "arms": []}),
        encoding="utf-8",
    )
    denied = hss.api_factory_hull_screen_status("screen-20261229-000000", caller="mallory", is_operator=False)
    assert denied["error"] == "forbidden"


# ---- SEC-C4, SEC-C5, SEC-H1, SEC-H2, SEC-H7: Auth, passkey, server RBAC, library ----


def test_sec_c4_passkey_first_setup_blocked_when_logins_exist(monkeypatch) -> None:
    from nothingup.app.dash import passkey

    monkeypatch.setattr(passkey, "has_passkeys", lambda: False)
    monkeypatch.setattr(passkey, "_has_existing_logins", lambda: True)
    monkeypatch.delenv("NOTHINGUP_BOOTSTRAP_TOKEN", raising=False)
    with pytest.raises(PermissionError, match="disabled once accounts exist"):
        passkey.begin_first_setup("justin", "nothingup.org", "https://nothingup.org")

    # Reject untrusted X-Forwarded-Host
    with pytest.raises(ValueError, match="trusted"):
        passkey.rp_context(
            origin_header="https://evil.example",
            host_header="evil.example",
            forwarded_host="evil.example",
            forwarded_proto="https",
            url_scheme="https",
            url_netloc="internal.local",
        )


def test_sec_h1_cloud_mode_disables_openapi_and_enforces_rbac(monkeypatch) -> None:
    from nothingup.app.dash import auth
    from nothingup.factory.server import create_app

    app = create_app(local_mode=False, api_token="")
    client = TestClient(app)

    assert client.get("/openapi.json").status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404

    # Non-operator caller gets 403 on operator-only routes (e.g. slurm clusters)
    monkeypatch.setattr(auth, "request_user", lambda _c: "bob")
    monkeypatch.setattr(auth, "is_operator", lambda _u: False)
    monkeypatch.setattr(auth, "user_profile", lambda _u: {"role": "builder", "orgs": []})
    r = client.get("/api/factory/slurm/clusters")
    assert r.status_code == 403


def test_sec_h2_library_routes_traversal_and_fail_closed(monkeypatch, tmp_path: Path) -> None:
    from nothingup.corpus import library_cloud
    from nothingup.factory import library_routes
    from nothingup.factory.server import create_app

    monkeypatch.setattr(library_cloud, "rights", lambda _id: (_ for _ in ()).throw(RuntimeError("db down")))
    with pytest.raises(RuntimeError, match="rights check unavailable"):
        library_routes._book_read("b1")
    with pytest.raises(RuntimeError, match="rights check unavailable"):
        library_routes._book_chapters("b1")

    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)
    assert client.get("/api/library_summary", params={"path": "/etc/passwd"}).status_code == 400
    assert client.get("/api/library_summary", params={"path": "../secret.json"}).status_code == 400


def test_sec_h7_auth_cookie_unsubscribe_and_route_parity() -> None:
    from nothingup.app.dash import auth
    from nothingup.factory.server import create_app

    assert "Secure" in auth.clear_cookie(secure=True)
    assert "Secure" not in auth.clear_cookie(secure=False)
    assert "/api/public/release-alerts/unsubscribe" in auth.PUBLIC_GET
    assert "/api/public/release-alerts/unsubscribe" not in auth.PUBLIC_POST

    app = create_app(local_mode=False, api_token="")
    all_r = _collect_routes(app.routes)
    live_get = {p for p, m, _ in all_r if "GET" in m}
    live_post = {p for p, m, _ in all_r if "POST" in m}
    # Zero ghost routes in PUBLIC_GET / PUBLIC_POST
    assert sorted(auth.PUBLIC_GET - live_get) == []
    assert sorted(auth.PUBLIC_POST - live_post) == []
    # Zero duplicate operation IDs
    seen = set()
    for _p, _m, oid in all_r:
        if oid:
            assert oid not in seen, f"duplicate operation_id: {oid}"
            seen.add(oid)


def test_sec_h7_bounded_caches_and_local_desktop_wal(tmp_path: Path) -> None:
    from nothingup.factory.public_mcp_proxy import SlidingWindowRateLimiter
    from nothingup.viable import local_desktop, store

    lim = SlidingWindowRateLimiter(max_requests=5, window_s=60.0, max_keys=10)
    for i in range(25):
        lim.allow(f"ip-{i}")
    assert len(lim._hits) <= 10

    assert store._pool() == (2, 2)

    db = tmp_path / "desktop.sqlite"
    job = local_desktop.save_local_job(run_name="test-1", kind="smoke", spec={"a": 1}, db_path=db)
    assert job["run_name"] == "test-1"
    assert len(local_desktop.list_local_jobs(db_path=db)) == 1
    with sqlite3.connect(str(db)) as con:
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


# ---- SEC-C6 & SEC-H5: Remote shell quoting, SSRF, serve_flagship ----


def test_sec_c6_box_and_slurm_and_hpc_quoting(monkeypatch) -> None:
    from nothingup.viable.s1_operations import box, hpc, slurm_clients, slurm_scripts

    monkeypatch.setenv("NOTHINGUP_BOX_HF_TOKEN", "hf_abc'$(id)`whoami`")
    payload = box.box_store_env_payload() or ""
    assert "export HF_TOKEN='hf_abc'\"'\"'$(id)`whoami`'" in payload

    with pytest.raises(ValueError):
        box.validate_run_id("../evil;id")

    with pytest.raises(ValueError):
        slurm_scripts.render_sbatch_script(
            {"name": "ok\nrm -rf /"},
            cluster={"cluster_id": "c1", "operator": "op", "facility": "f", "city": "Mel", "state": "VIC"},
            run_id="r1",
            run_dir="/tmp/r1",
            work_root="/tmp",
        )

    fake_box = MagicMock()
    fake_box.sh.return_value = SimpleNamespace(stdout="999\n")
    client = slurm_clients.SlurmSSHClient({"cluster_id": "c1", "operator": "op", "facility": "f"}, box=fake_box)
    client.submit({"name": "r1"}, run_id="r1", work_root="/tmp")
    sent = fake_box.sh.call_args[0][0]
    assert "__NU_SPEC__" not in sent
    assert "__NU_SLURM__" not in sent
    assert "__NU_SPEC_" in sent
    assert "__NU_SLURM_" in sent

    with pytest.raises(ValueError, match="sif_path"):
        hpc._clean_sif_path("/tmp/x.sif; id")


def test_sec_m1_sqlite_table_allowlists(tmp_path: Path) -> None:
    from nothingup.viable.ledger import Ledger
    from nothingup.viable.s2_coordination import charter as s2c

    led = Ledger(tmp_path / "l.sqlite", create=True)
    with pytest.raises(ValueError, match="disallowed ledger table"):
        led.clear_step("r1", 1, tables=("runs; DROP TABLE metrics--",))

    con = sqlite3.connect(str(tmp_path / "c.sqlite"))
    with pytest.raises(ValueError, match="disallowed SQLite table"):
        s2c._insert(con, "runs; DROP TABLE x--", [{"run_id": "r1"}])
    con.close()


def test_sec_h5_serve_flagship_blocks_private_ips_and_auth_forward(monkeypatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "serve_flagship_mod",
        Path(__file__).resolve().parents[1] / "scripts" / "serve_flagship.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.public_https("http://example.com") is False
    assert mod.public_https("https://localhost/mcp") is False
    assert mod.public_https("https://169.254.169.254/latest/meta-data/") is False
    assert mod.public_https("https://127.0.0.1/mcp") is False
    src = Path(__file__).resolve().parents[1].joinpath("scripts", "serve_flagship.py").read_text(encoding="utf-8")
    assert '"authorization"' not in src.split("def mcp_proxy", 1)[1].split("return app", 1)[0]


def test_sec_h6_infra_and_workflow_hardening() -> None:
    root = Path(__file__).resolve().parents[1]
    bicep = (root / "infra" / "main.bicep").read_text(encoding="utf-8")
    assert "param allowAzureServices bool = false" in bicep
    assert "if (allowAzureServices)" in bicep
    assert "empty(pgAppPassword) ? pgAdminUser" not in bicep

    wf = (root / ".github" / "workflows" / "api-image.yml").read_text(encoding="utf-8")
    assert "thorp-coordinator" in wf
    assert "thorp-coordinator-sweep" in wf

    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "--frozen" in dockerfile

    cuda = (root / "Dockerfile.cuda").read_text(encoding="utf-8")
    assert "--tlsv1.2" in cuda
    assert "mktemp" in cuda
    assert "setpriv --reuid=65534" in cuda

    deploy = (root / "scripts" / "deploy_azure.sh").read_text(encoding="utf-8")
    assert 'PGPASSWORD="$pg_pass"' in deploy
    assert "PGSSLMODE=" in deploy
