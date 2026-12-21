"""Unit and API tests for Australian DC Slurm integration (Mode A Push & Mode B Outbound Bridge)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from nothingup import cli
from nothingup.app.dash import auth
from nothingup.factory.server import create_app
from nothingup.viable import compute_providers
from nothingup.viable.s1_operations import preemption, slurm


def _sample_cluster(mode: str = "mode_a_rest") -> dict[str, Any]:
    return {
        "cluster_id": "resetdata-mel-slurm-01",
        "provider_id": "resetdata-mel",
        "operator": "ResetData",
        "facility": "AI-F1 Melbourne CBD",
        "city": "Melbourne",
        "state": "VIC",
        "country": "AU",
        "mode": mode,
        "login_host": "slurm-login.resetdata.internal",
        "ssh_port": 22,
        "ssh_user": "nothingup",
        "rest_url": "https://slurm-api.resetdata.example:6820",
        "rest_api_version": "v0.0.41",
        "rest_token_env": "NOTHINGUP_SLURM_TOKEN_TEST_JWT",
        "slurm_user": "nothingup",
        "partition": "nothingup-idle",
        "account": "nothingup",
        "qos": "nothingup-idle",
        "container_runtime": "pyxis",
        "container_image": "ghcr.io/demitonapp/thorp-box:latest",
        "gpu_model": "H100 SXM",
        "gpu_count": 8,
        "gpus_idle": 8,
        "gpus_active": 0,
        "vram_gb": 80,
        "grace_time_s": 90,
        "max_walltime_hours": 12.0,
        "dph_aud": 0.0,
        "dph_usd": 0.0,
        "cooling": "immersion",
        "pue": 1.08,
        "object_store_uri": "az://australiaeast/nothingup-shards",
        "nem_region": "VIC1",
        "status": "online",
        "instance_id": -1234567,
    }


def _sample_spec() -> dict[str, Any]:
    return {
        "name": "100m@au-slurm-smoke",
        "ship": "ned-kelly/100m",
        "residency": "au-only",
        "cards": 4,
        "gpu": "H100 SXM",
        "data": {"recipe": "english", "passes": 1},
        "model": {"family": "gpt", "preset": "50m", "backend": "torch"},
        "optim": {"lr": 6e-4, "batch_tokens": 131072, "weight_decay": 0.1, "grad_clip": 1.0},
    }


# ---------------------------------------------------------------------------
# Pure parser & script / config generator tests
# ---------------------------------------------------------------------------


def test_parse_sinfo_output_handles_idle_mixed_alloc_and_drain() -> None:
    stdout = "\n".join(
        [
            "gpu-001|idle|gpu:h100:8(S:0-1)|gpu:h100:0",
            "gpu-002|mix|gpu:h100:8(S:0-1)|gpu:h100:4(IDX:0-3)",
            "gpu-003|alloc|gpu:h100:8|gpu:h100:8",
            "gpu-004|drain*|gpu:h100:8|gpu:h100:0",
        ]
    )
    info = slurm.parse_sinfo_output(stdout)
    assert info["nodes_total"] == 4
    assert info["nodes_idle"] == 1
    assert info["nodes_mixed"] == 1
    assert info["nodes_allocated"] == 1
    assert info["nodes_down"] == 1
    assert info["gpus_total"] == 32
    assert info["gpus_idle"] == 12  # 8 on gpu-001 + 4 free on gpu-002
    assert info["gpus_allocated"] == 12  # 4 on gpu-002 + 8 on gpu-003


def test_parse_sacct_output_classifies_completed_and_preempted() -> None:
    completed = slurm.parse_sacct_output(
        "44101|COMPLETED|0:0|3600|billing=4,cpu=32,gres/gpu=4,mem=256G|1800000\n"
        "44101.batch|COMPLETED|0:0|3600|cpu=32,gres/gpu=4|1800000\n"
    )
    assert completed is not None
    assert completed["state"] == "completed"
    assert completed["preempted"] is False
    assert completed["terminal"] is True
    assert completed["alloc_gpus"] == 4
    assert completed["gpu_hours"] == 4.0
    assert completed["consumed_energy_joules"] == 1800000.0

    preempted = slurm.parse_sacct_output(
        "44102|PREEMPTED|143:0|1800|cpu=64,gres/gpu:h100=8|950000\n"
    )
    assert preempted is not None
    assert preempted["state"] == "preempted"
    assert preempted["preempted"] is True
    assert preempted["terminal"] is True
    assert preempted["alloc_gpus"] == 8
    assert preempted["gpu_hours"] == 4.0

    sigterm_exit = slurm.parse_sacct_output(
        "44103|FAILED|143:0|900|cpu=16,gres/gpu=2|\n"
    )
    assert sigterm_exit is not None
    assert sigterm_exit["preempted"] is True
    assert sigterm_exit["state"] == "preempted"


@pytest.mark.parametrize("runtime", ["pyxis", "apptainer", "docker", "bare"])
def test_render_sbatch_script_and_slurmrestd_payload(runtime: str) -> None:
    cluster = _sample_cluster("mode_a_rest")
    cluster["container_runtime"] = runtime
    script = slurm.render_sbatch_script(
        _sample_spec(),
        cluster=cluster,
        run_id="abcdef1234567890",
        run_dir="/scratch/nothingup/runs/abcdef1234567890",
        work_root="/scratch/nothingup",
        num_gpus=4,
    )
    assert "#SBATCH --partition=nothingup-idle" in script
    assert "#SBATCH --gres=gpu:4" in script
    assert "#SBATCH --signal=B:TERM@90" in script
    assert "trap _forward_term TERM INT" in script
    assert "torchrun --standalone --nnodes=1 --nproc_per_node=4" in script
    assert "NOTHINGUP_OBJECT_STORE=az://australiaeast/nothingup-shards" in script
    if runtime == "pyxis":
        assert "--container-image=ghcr.io/demitonapp/thorp-box:latest" in script
    elif runtime == "apptainer":
        assert "apptainer exec --nv" in script
    elif runtime == "docker":
        assert "docker run --rm --gpus all" in script

    payload = slurm.build_slurmrestd_submit_payload(
        _sample_spec(),
        cluster=cluster,
        run_id="abcdef1234567890",
        run_dir="/scratch/nothingup/runs/abcdef1234567890",
        work_root="/scratch/nothingup",
        num_gpus=4,
    )
    assert payload["job"]["partition"] == "nothingup-idle"
    assert payload["job"]["tres_per_node"] == "gres/gpu:4"
    assert payload["job"]["kill_warning_signal"] == "TERM"
    assert payload["job"]["kill_warning_delay"]["number"] == 90
    assert "#SBATCH --partition=nothingup-idle" in payload["script"]


def test_render_dc_integration_pack_contains_mode_a_mode_b_and_nem() -> None:
    pack = slurm.render_dc_integration_pack(
        operator="Firmus",
        cluster_id="firmus-tas-01",
        facility="ST Factory Launceston",
        city="Launceston",
        state="TAS",
        idle_partition="nothingup-idle",
        grace_time_s=60,
        nem_region="TAS1",
    )
    assert "PreemptType=preempt/partition_prio" in pack["slurm_conf"]
    assert "PriorityTier=1 PreemptMode=CANCEL GraceTime=60" in pack["slurm_conf"]
    assert "nothingup slurm bridge" in pack["mode_b_bridge_cmd"]
    assert "--cluster-id firmus-tas-01" in pack["mode_b_bridge_cmd"]
    assert "--mode mode_a_rest" in pack["mode_a_rest_cmd"]
    assert "--mode mode_a_ssh" in pack["mode_a_ssh_cmd"]
    assert "TAS1" in pack["nem_hook_sh"]


# ---------------------------------------------------------------------------
# Mode A Transport tests (SSH & slurmrestd REST API) + graceful preemption
# ---------------------------------------------------------------------------


def test_mode_a_ssh_client_probe_submit_poll_and_cancel() -> None:
    seen_cmds: list[str] = []

    class FakeBox:
        def sh(self, cmd: str, **_kwargs: Any) -> SimpleNamespace:
            seen_cmds.append(cmd)
            if cmd.startswith("sinfo"):
                return SimpleNamespace(stdout="gpu-001|idle|gpu:h100:8|gpu:h100:0\n", returncode=0)
            if "sbatch --parsable" in cmd:
                return SimpleNamespace(stdout="88123;resetdata\n", returncode=0)
            if cmd.startswith("squeue"):
                return SimpleNamespace(stdout="RUNNING|None\n", returncode=0)
            if cmd.startswith("sacct"):
                return SimpleNamespace(stdout="88123|COMPLETED|0:0|1800|gres/gpu=4|600000\n", returncode=0)
            if cmd.startswith("scancel"):
                return SimpleNamespace(stdout="", returncode=0)
            return SimpleNamespace(stdout="", returncode=0)

    client = slurm.SlurmSSHClient(_sample_cluster("mode_a_ssh"), box=FakeBox())
    probe = client.probe_idle()
    assert probe["gpus_idle"] == 8

    job_id, run_dir = client.submit(_sample_spec(), run_id="run1234567890", num_gpus=4)
    assert job_id == "88123"
    assert run_dir.endswith("/runs/run1234567890")

    poll = client.poll_job(job_id)
    assert poll["state"] == "completed"
    assert poll["gpu_hours"] == 2.0

    client.cancel(job_id)
    assert any(c.startswith("scancel 88123") for c in seen_cmds)


def test_mode_a_rest_client_probe_submit_preemption_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_SLURM_TOKEN_TEST_JWT", "jwt_secret_123")
    calls: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.headers.get("X-SLURM-USER-TOKEN")))
        if request.method == "GET" and request.url.path.endswith("/nodes"):
            return httpx.Response(
                200,
                json={
                    "nodes": [
                        {
                            "name": "gpu-001",
                            "partitions": ["production", "nothingup-idle"],
                            "state": ["IDLE"],
                            "gres": "gpu:h100:8",
                            "gres_used": "gpu:h100:0",
                        },
                        {
                            "name": "gpu-002",
                            "partitions": ["production"],
                            "state": ["IDLE"],
                            "gres": "gpu:h100:8",
                            "gres_used": "gpu:h100:0",
                        },
                    ]
                },
            )
        if request.method == "POST" and request.url.path.endswith("/job/submit"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["job"]["partition"] == "nothingup-idle"
            assert "__NU_SPEC__" in body["script"]
            return httpx.Response(200, json={"job_id": 99201, "errors": []})
        if request.method == "GET" and "/job/99201" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "job_id": 99201,
                            "state": {"current": ["PREEMPTED"]},
                            "exit_code": {"return_code": {"number": 143}, "signal": {"id": {"number": 15}}},
                            "time": {"elapsed": 900},
                            "tres": {"allocated": [{"type": "gres", "name": "gpu", "count": 4}]},
                        }
                    ]
                },
            )
        if request.method == "DELETE" and "/job/99201" in request.url.path:
            return httpx.Response(200, json={"errors": []})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = slurm.SlurmRestClient(_sample_cluster("mode_a_rest"), http_client=http_client)

    info = client.probe_idle()
    assert info["nodes_total"] == 1  # gpu-002 excluded because it is not in nothingup-idle
    assert info["gpus_idle"] == 8

    job_id, _ = client.submit(_sample_spec(), run_id="runrest0001", num_gpus=4)
    assert job_id == "99201"

    poll = client.poll_job(job_id)
    assert poll["state"] == "preempted"
    assert poll["preempted"] is True
    assert poll["gpu_hours"] == 1.0

    client.cancel(job_id)
    assert all(tok == "jwt_secret_123" for _, _, tok in calls)


def test_mode_a_sail_voyage_raises_non_punitive_preempted_and_records_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = _sample_cluster("mode_a_rest")
    monkeypatch.setattr(slurm, "get_cluster", lambda _cid: cluster)
    s3_events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(slurm, "_record_s3_safe", lambda ev, **kw: s3_events.append((ev, kw)))

    poll_states = iter(
        [
            {"job_id": "55001", "state": "running", "terminal": False, "preempted": False, "elapsed_seconds": 120.0, "gpu_hours": 0.1333},
            {
                "job_id": "55001",
                "state": "preempted",
                "terminal": True,
                "preempted": True,
                "exit_code": "143:15",
                "elapsed_seconds": 1800.0,
                "gpu_hours": 2.0,
                "consumed_energy_joules": 420000.0,
            },
        ]
    )

    class FakeClient:
        def submit(self, *_a: Any, **_kw: Any) -> tuple[str, str]:
            return "55001", "/scratch/nothingup/runs/test"

        def poll_job(self, _jid: str) -> dict[str, Any]:
            return next(poll_states)

        def read_progress(self, _rd: str) -> None:
            return None

    with pytest.raises(preemption.Preempted) as exc_info:
        slurm.sail_voyage(
            _sample_spec(),
            cluster_id=cluster["cluster_id"],
            sleep=lambda _s: None,
            poll_s=0.0,
            log=lambda _m: None,
            client_factory=lambda _c: FakeClient(),
        )

    assert exc_info.value.penalize_host is False
    ev_names = [name for name, _ in s3_events]
    assert ev_names == ["hired", "at sea", "released"]
    released = s3_events[-1][1]
    assert released["status"] == "preempted"
    assert released["gpu_hours"] == 2.0
    assert released["consumed_energy_joules"] == 420000.0


# ---------------------------------------------------------------------------
# Mode B Outbound-Only Bridge Agent tests (zero inbound ports)
# ---------------------------------------------------------------------------


def test_mode_b_bridge_agent_full_lifecycle_claim_submit_preempt_and_drain(tmp_path: Path) -> None:
    api_calls: list[tuple[str, dict[str, Any]]] = []
    lease_served = False

    def api_handler(request: httpx.Request) -> httpx.Response:
        nonlocal lease_served
        assert request.headers.get("Authorization") == "Bearer nu_live_partner_test"
        body = json.loads(request.content.decode("utf-8"))
        api_calls.append((request.url.path, body))
        if request.url.path.endswith("/bridge/heartbeat"):
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/bridge/lease"):
            if not lease_served:
                lease_served = True
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "lease": {
                            "lease_id": "slb-001",
                            "run_id": "run_mode_b_01",
                            "spec": _sample_spec(),
                            "requested_gpus": 4,
                        },
                        "sbatch_script": "#!/bin/bash\n#SBATCH --partition=nothingup-idle\necho hi\n",
                    },
                )
            return httpx.Response(200, json={"ok": True, "lease": None})
        if request.url.path.endswith("/bridge/report"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    poll_round = 0

    def fake_cmd(argv: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = argv[0]
        if cmd == "sinfo":
            return subprocess.CompletedProcess(argv, 0, stdout="gpu-001|idle|gpu:h100:8|gpu:h100:0\n", stderr="")
        if cmd == "sbatch":
            return subprocess.CompletedProcess(argv, 0, stdout="77321\n", stderr="")
        if cmd == "squeue":
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if cmd == "sacct":
            if poll_round == 1:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout="77321|PREEMPTED|143:15|1800|gres/gpu=4|500000\n",
                    stderr="",
                )
            return subprocess.CompletedProcess(argv, 0, stdout="77321|RUNNING|0:0|60|gres/gpu=4|\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    drain_file = tmp_path / "drain.flag"
    agent = slurm.SlurmBridgeAgent(
        cluster_id="cdc-syd-slurm-01",
        partition="nothingup-idle",
        api_url="https://nothingup.org",
        api_key="nu_live_partner_test",
        work_root=tmp_path / "scratch",
        drain_file=drain_file,
        cmd_runner=fake_cmd,
        http_client=httpx.Client(transport=httpx.MockTransport(api_handler)),
        log=lambda _m: None,
    )

    # Round 0: probes idle GPUs, claims lease, stages spec & script, submits sbatch, reports submitted.
    r0 = agent.poll_once()
    assert r0["gpus_idle"] == 8
    assert r0["claimed"] == {"lease_id": "slb-001", "run_id": "run_mode_b_01", "slurm_job_id": "77321"}
    assert (tmp_path / "scratch" / "runs" / "run_mode_b_01" / "voyage.slurm").is_file()
    assert "slb-001" in agent.active_jobs

    # Round 1: sacct reports PREEMPTED (exit 143) -> bridge reports preempted + GPU-hours & drops active job.
    poll_round = 1
    r1 = agent.poll_once()
    assert r1["reported"] == [{"lease_id": "slb-001", "slurm_job_id": "77321", "status": "preempted"}]
    assert "slb-001" not in agent.active_jobs
    preempt_reports = [b for p, b in api_calls if p.endswith("/bridge/report") and b.get("status") == "preempted"]
    assert len(preempt_reports) == 1
    assert preempt_reports[0]["gpu_hours"] == 2.0
    assert preempt_reports[0]["consumed_energy_joules"] == 500000.0

    # Round 2: creating drain_file forces gpus_idle=0, status=draining, and skips lease claims.
    drain_file.write_text("NEM peak\n", encoding="utf-8")
    r2 = agent.poll_once()
    assert r2["draining"] is True
    assert r2["gpus_idle"] == 0
    assert r2["claimed"] is None
    last_hb = [b for p, b in api_calls if p.endswith("/bridge/heartbeat")][-1]
    assert last_hb["status"] == "draining"


# ---------------------------------------------------------------------------
# Provider, FastAPI route & CLI parser wiring tests
# ---------------------------------------------------------------------------


def test_slurm_pool_provider_and_australian_sovereign_provider() -> None:
    slurm_offer = compute_providers.Offer(
        provider="au-dc",
        offer_id="slurm:firmus-tas-01",
        gpu="H100 SXM",
        num_gpus=8,
        dph_total=0.0,
        region="Launceston, TAS, AU",
        reliability=0.995,
        offer_type="preemptible",
    )
    prov = compute_providers.AustralianSovereignProvider(
        ssh_pool=compute_providers.StaticSSHPoolProvider(nodes=[]),
        slurm_pool=compute_providers.SlurmPoolProvider(clusters=[slurm_offer]),
    )
    found = prov.search(compute_providers.ClusterSpec(gpu="H100 SXM", num_gpus=8))
    assert found[0].offer_id == "slurm:firmus-tas-01"
    assert found[0].offer_type == "preemptible"
    assert isinstance(compute_providers.get_provider("au-slurm", clusters=[]), compute_providers.SlurmPoolProvider)


@pytest.mark.anyio
async def test_fastapi_slurm_config_preview_and_public_post_allowlist() -> None:
    assert "/api/factory/slurm/config-preview" in auth.PUBLIC_POST

    app = create_app(local_mode=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/factory/slurm/config-preview",
            json={
                "operator": "ResetData",
                "cluster_id": "resetdata-mel-01",
                "idle_partition": "nothingup-idle",
                "grace_time_s": 90,
                "nem_region": "VIC1",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["cluster_id"] == "resetdata-mel-01"
        assert "PreemptType=preempt/partition_prio" in data["slurm_conf"]
        assert "nothingup slurm bridge" in data["mode_b_bridge_cmd"]


def test_cli_parser_includes_slurm_mode_a_and_mode_b_subcommands() -> None:
    parser = cli.build_parser()

    ns_cfg = parser.parse_args(["slurm", "config", "--operator", "Firmus", "--nem-region", "TAS1", "--json"])
    assert ns_cfg.command == "slurm"
    assert ns_cfg.slurm_cmd == "config"
    assert ns_cfg.nem_region == "TAS1"

    ns_reg = parser.parse_args(
        [
            "slurm",
            "register",
            "--cluster-id",
            "firmus-tas-01",
            "--mode",
            "mode_a_rest",
            "--operator",
            "Firmus",
            "--facility",
            "ST Factory",
            "--gpu-model",
            "H100 SXM",
            "--rest-url",
            "https://slurm.firmus.internal:6820",
        ]
    )
    assert ns_reg.slurm_cmd == "register"
    assert ns_reg.mode == "mode_a_rest"

    ns_bridge = parser.parse_args(
        [
            "slurm",
            "bridge",
            "--cluster-id",
            "cdc-syd-01",
            "--partition",
            "nothingup-idle",
            "--once",
            "--dry-run",
        ]
    )
    assert ns_bridge.slurm_cmd == "bridge"
    assert ns_bridge.once is True
    assert ns_bridge.dry_run is True
