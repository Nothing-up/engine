"""Mode B client-side outbound-only DC Slurm bridge daemon (`nothingup slurm bridge`)."""

from __future__ import annotations

import contextlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from nothingup import __version__
from nothingup.viable.s1_operations.slurm_scripts import (
    _clean_slurm_ident,
    parse_sacct_output,
    parse_sinfo_output,
    parse_squeue_state,
)

# ---------------------------------------------------------------------------
# Mode B Client-Side Outbound-Only DC Slurm Bridge Daemon (`nothingup slurm bridge`)
# ---------------------------------------------------------------------------


@dataclass
class _TrackedLocalJob:
    lease_id: str
    run_id: str
    slurm_job_id: str
    run_dir: Path
    last_state: str = "submitted"


@dataclass
class SlurmBridgeAgent:
    """Outbound-only daemon running inside an Australian DC's management VLAN (zero inbound ports).

    Periodically queries local `sinfo` for idle GPUs in `partition`, sends a heartbeat over HTTPS to
    Nothing Up, reports status/telemetry (`squeue` + `sacct` + `progress.jsonl`) for active local jobs,
    and claims queued `au-only` runs to submit locally via `sbatch --parsable`.
    """

    cluster_id: str
    partition: str
    api_url: str
    api_key: str
    work_root: Path = Path("/scratch/nothingup")
    poll_seconds: float = 30.0
    drain_file: Path | None = None
    dry_run: bool = False
    log: Callable[[str], None] = print
    cmd_runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None
    http_client: httpx.Client | None = None
    active_jobs: dict[str, _TrackedLocalJob] = field(default_factory=dict)

    def _run_cmd(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        if self.cmd_runner is not None:
            return self.cmd_runner(argv)
        return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=30)

    def _headers(self) -> dict[str, str]:
        hdrs = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _http(self) -> httpx.Client:
        if self.http_client is None:
            self.http_client = httpx.Client(timeout=30.0)
        return self.http_client

    def _base(self) -> str:
        return self.api_url.rstrip("/")

    def is_draining(self) -> bool:
        return bool(self.drain_file and self.drain_file.exists())

    def probe_local_sinfo(self) -> dict[str, Any]:
        part = _clean_slurm_ident(self.partition, "partition")
        res = self._run_cmd(
            ["sinfo", "-h", "-N", "-p", part, "-O", "NodeList:64,StateCompact:16,Gres:64,GresUsed:64"]
        )
        out = (res.stdout or "").strip()
        if res.returncode != 0 or not out:
            res2 = self._run_cmd(["sinfo", "-h", "-N", "-p", part, "-o", "%N|%t|%G"])
            out = (res2.stdout or "").strip()
        return parse_sinfo_output(out)

    def _poll_local_job(self, job: _TrackedLocalJob) -> dict[str, Any]:
        sq = self._run_cmd(["squeue", "-j", job.slurm_job_id, "-h", "-o", "%T|%R"])
        sq_state, _ = parse_squeue_state(sq.stdout or "")
        sa = self._run_cmd(
            [
                "sacct",
                "-j",
                job.slurm_job_id,
                "-X",
                "--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES,ConsumedEnergyRaw",
                "-P",
                "-n",
            ]
        )
        parsed = parse_sacct_output(sa.stdout or "")
        if parsed is not None:
            return parsed
        if sq_state in ("RUNNING", "COMPLETING"):
            return {"state": "running", "terminal": False, "elapsed_seconds": 0.0, "gpu_hours": 0.0}
        return {"state": "submitted", "terminal": False, "elapsed_seconds": 0.0, "gpu_hours": 0.0}

    def _read_local_progress(self, run_dir: Path) -> dict[str, Any] | None:
        pf = run_dir / "progress.jsonl"
        if not pf.is_file():
            return None
        with contextlib.suppress(Exception):
            lines = [ln.strip() for ln in pf.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return json.loads(lines[-1])
        return None

    def poll_once(self) -> dict[str, Any]:
        """Execute one complete outbound heartbeat + job sync + lease claim cycle."""
        info = self.probe_local_sinfo()
        draining = self.is_draining()
        gpus_idle = 0 if draining else int(info["gpus_idle"])
        gpus_active = int(info["gpus_allocated"])
        gpus_total = int(info["gpus_total"])
        client = self._http()

        # 1. Heartbeat
        hb_resp = client.post(
            f"{self._base()}/api/factory/slurm/bridge/heartbeat",
            headers=self._headers(),
            json={
                "cluster_id": self.cluster_id,
                "gpus_idle": gpus_idle,
                "gpus_active": gpus_active,
                "gpu_count": gpus_total if gpus_total > 0 else None,
                "bridge_version": __version__,
                "status": "draining" if draining else "online",
            },
        )
        hb_resp.raise_for_status()

        # 2. Report active local Slurm jobs
        reported: list[dict[str, Any]] = []
        for lid in list(self.active_jobs.keys()):
            job = self.active_jobs[lid]
            st_info = self._poll_local_job(job)
            prog = self._read_local_progress(job.run_dir)
            new_state = str(st_info.get("state") or job.last_state)
            rep_resp = client.post(
                f"{self._base()}/api/factory/slurm/bridge/report",
                headers=self._headers(),
                json={
                    "lease_id": job.lease_id,
                    "cluster_id": self.cluster_id,
                    "status": new_state,
                    "slurm_job_id": job.slurm_job_id,
                    "progress": prog,
                    "elapsed_seconds": st_info.get("elapsed_seconds"),
                    "gpu_hours": st_info.get("gpu_hours"),
                    "consumed_energy_joules": st_info.get("consumed_energy_joules"),
                    "exit_code": st_info.get("exit_code"),
                },
            )
            rep_resp.raise_for_status()
            job.last_state = new_state
            reported.append({"lease_id": lid, "slurm_job_id": job.slurm_job_id, "status": new_state})
            if st_info.get("terminal"):
                self.log(
                    f"[slurm-bridge:{self.cluster_id}] job {job.slurm_job_id} ({job.run_id}) -> {new_state} "
                    f"(gpu_hours={st_info.get('gpu_hours', 0)})"
                )
                self.active_jobs.pop(lid, None)

        # 3. Claim a queued run if idle GPUs are available
        claimed_info: dict[str, Any] | None = None
        if not draining and gpus_idle > 0:
            lease_resp = client.post(
                f"{self._base()}/api/factory/slurm/bridge/lease",
                headers=self._headers(),
                json={
                    "cluster_id": self.cluster_id,
                    "gpus_idle": gpus_idle,
                    "gpus_active": gpus_active,
                    "gpu_count": gpus_total if gpus_total > 0 else None,
                    "bridge_version": __version__,
                    "work_root": str(self.work_root),
                },
            )
            lease_resp.raise_for_status()
            body = lease_resp.json()
            lease_pack = body.get("lease")
            if lease_pack:
                lid = str(lease_pack["lease_id"])
                rid = str(lease_pack["run_id"])
                run_dir = self.work_root / "runs" / rid
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "spec.json").write_text(
                    json.dumps(lease_pack.get("spec") or {}, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                script_path = run_dir / "voyage.slurm"
                script_path.write_text(str(body.get("sbatch_script") or ""), encoding="utf-8")
                script_path.chmod(0o755)

                if self.dry_run:
                    self.log(f"[slurm-bridge:{self.cluster_id}] dry-run staged {script_path} (lease {lid})")
                    claimed_info = {"lease_id": lid, "run_id": rid, "dry_run": True, "script_path": str(script_path)}
                else:
                    sub = self._run_cmd(["sbatch", "--parsable", str(script_path)])
                    if sub.returncode != 0:
                        err_txt = (sub.stderr or sub.stdout or "sbatch failed").strip()
                        client.post(
                            f"{self._base()}/api/factory/slurm/bridge/report",
                            headers=self._headers(),
                            json={
                                "lease_id": lid,
                                "cluster_id": self.cluster_id,
                                "status": "failed",
                                "error": err_txt[:600],
                            },
                        )
                        raise RuntimeError(f"local sbatch failed for lease {lid}: {err_txt}")
                    slurm_jid = (sub.stdout or "").strip().splitlines()[-1].split(";")[0].strip()
                    self.active_jobs[lid] = _TrackedLocalJob(
                        lease_id=lid,
                        run_id=rid,
                        slurm_job_id=slurm_jid,
                        run_dir=run_dir,
                    )
                    client.post(
                        f"{self._base()}/api/factory/slurm/bridge/report",
                        headers=self._headers(),
                        json={
                            "lease_id": lid,
                            "cluster_id": self.cluster_id,
                            "status": "submitted",
                            "slurm_job_id": slurm_jid,
                        },
                    )
                    self.log(f"[slurm-bridge:{self.cluster_id}] submitted lease {lid} ({rid}) -> Slurm job {slurm_jid}")
                    claimed_info = {"lease_id": lid, "run_id": rid, "slurm_job_id": slurm_jid}

        return {
            "cluster_id": self.cluster_id,
            "draining": draining,
            "gpus_total": gpus_total,
            "gpus_idle": gpus_idle,
            "gpus_active": gpus_active,
            "reported": reported,
            "claimed": claimed_info,
        }

    def run_forever(self, *, once: bool = False, sleep: Callable[[float], None] = time.sleep) -> int:
        self.log(
            f"[slurm-bridge:{self.cluster_id}] starting outbound-only bridge "
            f"(partition={self.partition}, api={self._base()}, poll={self.poll_seconds}s)"
        )
        while True:
            try:
                self.poll_once()
            except KeyboardInterrupt:
                self.log(f"[slurm-bridge:{self.cluster_id}] stopped by operator")
                return 0
            except Exception as exc:  # noqa: BLE001
                self.log(f"[slurm-bridge:{self.cluster_id}] poll error: {exc}")
                if once:
                    return 1
            if once:
                return 0
            sleep(self.poll_seconds)
