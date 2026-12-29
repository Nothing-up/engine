"""Mode A Slurm transports: scoped SSH login-node client and `slurmrestd` HTTP/JSON client."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
from collections.abc import Callable
from typing import Any

import httpx

from nothingup.viable.content_pipelines import validate_public_https_url
from nothingup.viable.s1_operations.box import validate_ssh_host, validate_ssh_user
from nothingup.viable.s1_operations.slurm_scripts import (
    DEFAULT_REST_API_VERSION,
    TERMINAL_LEASE_STATUSES,
    _clean_slurm_ident,
    build_slurmrestd_submit_payload,
    parse_sacct_output,
    parse_sinfo_output,
    parse_squeue_state,
    parse_tres_gpu_count,
    render_sbatch_script,
)

REST_TOKEN_ENV_RE = re.compile(r"^NOTHINGUP_SLURM_TOKEN_[A-Z0-9_]+$")


def validate_rest_token_env(env_name: str | None) -> str | None:
    """Only allow env var names matching `^NOTHINGUP_SLURM_TOKEN_[A-Z0-9_]+$`."""
    name = str(env_name or "").strip()
    if not name:
        return None
    if not REST_TOKEN_ENV_RE.fullmatch(name):
        raise ValueError(
            f"invalid rest_token_env {env_name!r}: must match NOTHINGUP_SLURM_TOKEN_[A-Z0-9_]+"
        )
    return name

# ---------------------------------------------------------------------------
# Mode A Transports: SSH Login Node & `slurmrestd` REST API
# ---------------------------------------------------------------------------


class SlurmSSHClient:
    """Mode A Transport 1: coordinator pushes Slurm jobs over a scoped login-node SSH account."""

    def __init__(self, cluster: dict[str, Any], *, box: Any | None = None, log: Callable[[str], None] = print):
        self.cluster = cluster
        self.log = log
        self._box = box

    @property
    def box(self) -> Any:
        if self._box is None:
            from nothingup.viable.s1_operations.box import Box

            host = validate_ssh_host(str(self.cluster.get("login_host") or ""))
            user = validate_ssh_user(str(self.cluster.get("ssh_user") or "nothingup"))
            self._box = Box(
                host,
                int(self.cluster.get("ssh_port") or 22),
                key_file=self.cluster.get("ssh_key_path"),
                user=user,
                log=self.log,
            )
        return self._box

    def probe_idle(self) -> dict[str, Any]:
        part = _clean_slurm_ident(str(self.cluster.get("partition") or "nothingup-idle"), "partition")
        cmd = f"sinfo -h -N -p {shlex.quote(part)} -O NodeList:64,StateCompact:16,Gres:64,GresUsed:64"
        res = self.box.sh(cmd, check=False, timeout=30, quiet=True)
        out = getattr(res, "stdout", "") or ""
        if not out.strip():
            # Fallback for older Slurm builds lacking GresUsed in -O
            cmd2 = f"sinfo -h -N -p {shlex.quote(part)} -o '%N|%t|%G'"
            res2 = self.box.sh(cmd2, check=False, timeout=30, quiet=True)
            out = getattr(res2, "stdout", "") or ""
        return parse_sinfo_output(out)

    def submit(
        self,
        spec: dict[str, Any],
        *,
        run_id: str,
        work_root: str = "/scratch/nothingup",
        num_gpus: int | None = None,
        walltime_hours: float | None = None,
        object_store_uri: str = "",
    ) -> tuple[str, str]:
        run_dir = f"{work_root.rstrip('/')}/runs/{run_id}"
        script = render_sbatch_script(
            spec,
            cluster=self.cluster,
            run_id=run_id,
            run_dir=run_dir,
            work_root=work_root.rstrip("/"),
            num_gpus=num_gpus,
            walltime_hours=walltime_hours,
            object_store_uri=object_store_uri,
        )
        import secrets

        spec_payload = json.dumps(spec, indent=2, sort_keys=True) + "\n"
        spec_delim = f"__NU_SPEC_{secrets.token_hex(12)}__"
        slurm_delim = f"__NU_SLURM_{secrets.token_hex(12)}__"
        if spec_delim in spec_payload or slurm_delim in script:
            raise RuntimeError("heredoc delimiter collision")
        stage_cmd = (
            f"mkdir -p {shlex.quote(run_dir)} && "
            f"cat <<'{spec_delim}' > {shlex.quote(run_dir + '/spec.json')}\n{spec_payload}{spec_delim}\n"
            f"cat <<'{slurm_delim}' > {shlex.quote(run_dir + '/voyage.slurm')}\n{script}{slurm_delim}\n"
            f"chmod +x {shlex.quote(run_dir + '/voyage.slurm')} && "
            f"sbatch --parsable {shlex.quote(run_dir + '/voyage.slurm')}"
        )
        res = self.box.sh(stage_cmd, check=True, timeout=60, quiet=True)
        raw_id = (getattr(res, "stdout", "") or "").strip().splitlines()[-1].strip()
        # `sbatch --parsable` may return `12345;cluster_name`
        job_id = raw_id.split(";")[0].strip()
        if not job_id or not job_id.isdigit():
            raise RuntimeError(f"unexpected sbatch --parsable output: {raw_id!r}")
        return job_id, run_dir

    def poll_job(self, job_id: str) -> dict[str, Any]:
        jid = _clean_slurm_ident(job_id, "job_id")
        sq = self.box.sh(f"squeue -j {shlex.quote(jid)} -h -o '%T|%R'", check=False, timeout=30, quiet=True)
        sq_state, sq_reason = parse_squeue_state(getattr(sq, "stdout", "") or "")
        sa = self.box.sh(
            f"sacct -j {shlex.quote(jid)} -X --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES,ConsumedEnergyRaw -P -n",
            check=False,
            timeout=30,
            quiet=True,
        )
        parsed = parse_sacct_output(getattr(sa, "stdout", "") or "")
        if parsed is not None:
            if sq_state in ("PENDING", "RUNNING", "CONFIGURING") and not parsed["terminal"]:
                parsed["queue_reason"] = sq_reason
            return parsed
        if sq_state in ("PENDING", "CONFIGURING"):
            return {"job_id": jid, "state": "submitted", "raw_state": sq_state, "queue_reason": sq_reason, "terminal": False, "preempted": False, "elapsed_seconds": 0.0, "gpu_hours": 0.0}
        if sq_state in ("RUNNING", "COMPLETING"):
            return {"job_id": jid, "state": "running", "raw_state": sq_state, "queue_reason": sq_reason, "terminal": False, "preempted": False, "elapsed_seconds": 0.0, "gpu_hours": 0.0}
        return {"job_id": jid, "state": "submitted", "raw_state": sq_state or "UNKNOWN", "terminal": False, "preempted": False, "elapsed_seconds": 0.0, "gpu_hours": 0.0}

    def read_progress(self, run_dir: str) -> dict[str, Any] | None:
        r = self.box.sh(
            f"tail -n 1 {shlex.quote(run_dir + '/progress.jsonl')} 2>/dev/null || true",
            check=False,
            timeout=20,
            quiet=True,
        )
        line = (getattr(r, "stdout", "") or "").strip()
        if not line:
            return None
        with contextlib.suppress(Exception):
            return json.loads(line)
        return {"raw": line[-300:]}

    def cancel(self, job_id: str) -> None:
        jid = _clean_slurm_ident(job_id, "job_id")
        self.box.sh(f"scancel {shlex.quote(jid)}", check=False, timeout=30, quiet=True)


class SlurmRestClient:
    """Mode A Transport 2: coordinator pushes Slurm jobs directly to `slurmrestd` HTTP/JSON API."""

    def __init__(
        self,
        cluster: dict[str, Any],
        *,
        token: str | None = None,
        http_client: httpx.Client | None = None,
        timeout_s: float = 30.0,
    ):
        self.cluster = cluster
        self.base_url = str(cluster.get("rest_url") or "").strip().rstrip("/")
        if not self.base_url:
            raise ValueError(f"cluster {cluster['cluster_id']!r} has no rest_url configured")
        self._http = http_client
        self._owns_http = http_client is None
        validate_public_https_url(self.base_url, resolve_dns=self._owns_http)
        self.api_version = str(cluster.get("rest_api_version") or DEFAULT_REST_API_VERSION).strip()
        self.slurm_user = str(cluster.get("slurm_user") or "nothingup").strip()
        self._token = token
        self.timeout_s = timeout_s

    def _resolved_token(self) -> str:
        if self._token:
            return self._token
        env_name = validate_rest_token_env(self.cluster.get("rest_token_env"))
        if env_name:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return os.environ.get("NOTHINGUP_SLURM_REST_TOKEN", "").strip()

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-SLURM-USER-NAME": self.slurm_user,
        }
        tok = self._resolved_token()
        if tok:
            hdrs["X-SLURM-USER-TOKEN"] = tok
        return hdrs

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self.timeout_s, follow_redirects=False)
        return self._http

    def close(self) -> None:
        if self._owns_http and self._http is not None:
            self._http.close()
            self._http = None

    def probe_idle(self) -> dict[str, Any]:
        part = str(self.cluster.get("partition") or "nothingup-idle").strip()
        resp = self._client().get(
            f"{self.base_url}/slurm/{self.api_version}/nodes",
            headers=self._headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        raw_nodes = data.get("nodes") or []
        lines: list[str] = []
        for n in raw_nodes:
            partitions = n.get("partitions") or []
            if isinstance(partitions, str):
                partitions = [p.strip() for p in partitions.split(",") if p.strip()]
            if part and partitions and part not in partitions:
                continue
            states = n.get("state") or []
            if isinstance(states, list):
                state_str = "+".join(str(x).lower() for x in states) or "unknown"
            else:
                state_str = str(states).lower()
            gres = str(n.get("gres") or "")
            gres_used = str(n.get("gres_used") or "")
            lines.append(f"{n.get('name', 'node')}|{state_str}|{gres}|{gres_used}")
        return parse_sinfo_output("\n".join(lines))

    def submit(
        self,
        spec: dict[str, Any],
        *,
        run_id: str,
        work_root: str = "/scratch/nothingup",
        num_gpus: int | None = None,
        walltime_hours: float | None = None,
        object_store_uri: str = "",
    ) -> tuple[str, str]:
        run_dir = f"{work_root.rstrip('/')}/runs/{run_id}"
        # Embed spec.json materialisation right at the start of the script so REST mode needs no SSH upload.
        payload = build_slurmrestd_submit_payload(
            spec,
            cluster=self.cluster,
            run_id=run_id,
            run_dir=run_dir,
            work_root=work_root.rstrip("/"),
            num_gpus=num_gpus,
            walltime_hours=walltime_hours,
            object_store_uri=object_store_uri,
        )
        spec_json_txt = json.dumps(spec, indent=2, sort_keys=True) + "\n"
        bootstrap_spec = (
            f"mkdir -p {shlex.quote(run_dir)}\n"
            f"cat <<'__NU_SPEC__' > {shlex.quote(run_dir + '/spec.json')}\n"
            f"{spec_json_txt}__NU_SPEC__\n"
        )
        payload["script"] = payload["script"].replace("set -euo pipefail\n", f"set -euo pipefail\n{bootstrap_spec}", 1)
        resp = self._client().post(
            f"{self.base_url}/slurm/{self.api_version}/job/submit",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
        errors = body.get("errors") or []
        if errors:
            raise RuntimeError(f"slurmrestd submit errors: {errors}")
        job_id = str(body.get("job_id") or body.get("result", {}).get("job_id") or "").strip()
        if not job_id:
            raise RuntimeError(f"slurmrestd did not return job_id: {body}")
        return job_id, run_dir

    def poll_job(self, job_id: str) -> dict[str, Any]:
        jid = _clean_slurm_ident(job_id, "job_id")
        # Query live controller first, then slurmdbd accounting for finished/preempted metrics.
        job_row: dict[str, Any] | None = None
        for endpoint in (
            f"{self.base_url}/slurmdb/{self.api_version}/job/{jid}",
            f"{self.base_url}/slurm/{self.api_version}/job/{jid}",
        ):
            with contextlib.suppress(Exception):
                resp = self._client().get(endpoint, headers=self._headers())
                if resp.status_code == 200:
                    jobs = resp.json().get("jobs") or []
                    if jobs:
                        job_row = jobs[0]
                        break
        if job_row is None:
            return {"job_id": jid, "state": "submitted", "raw_state": "UNKNOWN", "terminal": False, "preempted": False, "elapsed_seconds": 0.0, "gpu_hours": 0.0}

        raw_state_val = job_row.get("state", {})
        if isinstance(raw_state_val, dict):
            cur = raw_state_val.get("current") or []
            raw_state = (cur[0] if isinstance(cur, list) and cur else str(cur or "")).upper()
        elif isinstance(raw_state_val, list):
            raw_state = str(raw_state_val[0]).upper() if raw_state_val else ""
        else:
            raw_state = str(job_row.get("job_state") or raw_state_val or "").upper()
        base_state = raw_state.split()[0] if raw_state else ""

        exit_obj = job_row.get("exit_code") or {}
        exit_status = 0
        sig_num = 0
        if isinstance(exit_obj, dict):
            rc = exit_obj.get("return_code")
            exit_status = int(rc.get("number", 0)) if isinstance(rc, dict) else int(rc or 0)
            sig = exit_obj.get("signal")
            if isinstance(sig, dict):
                sig_id = sig.get("id")
                sig_num = int(sig_id.get("number", 0)) if isinstance(sig_id, dict) else int(sig_id or 0)
        exit_code_str = f"{exit_status}:{sig_num}"

        time_obj = job_row.get("time") or {}
        elapsed_s = float(time_obj.get("elapsed") or job_row.get("elapsed") or 0.0)
        tres_alloc = (job_row.get("tres") or {}).get("allocated") or []
        alloc_gpus = 0
        if isinstance(tres_alloc, list):
            for t in tres_alloc:
                if str(t.get("type") or "").lower() == "gres" and str(t.get("name") or "").lower().startswith("gpu"):
                    alloc_gpus = max(alloc_gpus, int(t.get("count") or 0))
        elif isinstance(job_row.get("tres_alloc_str"), str):
            alloc_gpus = parse_tres_gpu_count(job_row["tres_alloc_str"])

        preempted = base_state in ("PREEMPTED", "TIMEOUT") or exit_status == 143 or (base_state == "CANCELLED" and sig_num in (15, 10, 12))
        if base_state == "COMPLETED" and exit_status == 0:
            norm_state = "completed"
        elif preempted:
            norm_state = "preempted"
        elif base_state in ("PENDING", "REQUEUED"):
            norm_state = "submitted"
        elif base_state in ("RUNNING", "COMPLETING", "CONFIGURING"):
            norm_state = "running"
        elif base_state == "CANCELLED":
            norm_state = "cancelled"
        elif base_state in ("FAILED", "BOOT_FAIL", "DEADLINE", "NODE_FAIL", "OUT_OF_MEMORY"):
            norm_state = "failed"
        else:
            norm_state = "running"

        gpu_hours = round((elapsed_s / 3600.0) * max(1, alloc_gpus), 4) if elapsed_s > 0 else 0.0
        return {
            "job_id": jid,
            "raw_state": raw_state,
            "state": norm_state,
            "exit_code": exit_code_str,
            "exit_status": exit_status,
            "signal_num": sig_num,
            "elapsed_seconds": elapsed_s,
            "alloc_gpus": alloc_gpus,
            "gpu_hours": gpu_hours,
            "consumed_energy_joules": None,
            "preempted": preempted,
            "terminal": norm_state in TERMINAL_LEASE_STATUSES,
        }

    def read_progress(self, _run_dir: str) -> dict[str, Any] | None:
        return None

    def cancel(self, job_id: str) -> None:
        jid = _clean_slurm_ident(job_id, "job_id")
        self._client().delete(f"{self.base_url}/slurm/{self.api_version}/job/{jid}", headers=self._headers())


def make_mode_a_client(cluster: dict[str, Any], *, log: Callable[[str], None] = print) -> SlurmSSHClient | SlurmRestClient:
    mode = str(cluster.get("mode") or "")
    if mode == "mode_a_ssh":
        return SlurmSSHClient(cluster, log=log)
    if mode == "mode_a_rest":
        return SlurmRestClient(cluster)
    raise ValueError(f"cluster {cluster.get('cluster_id')!r} is mode {mode!r}, not a Mode A push cluster")


def probe_cluster(
    cluster_id: str,
    *,
    client_factory: Callable[[dict[str, Any]], Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Probe live idle GPU capacity on a Mode A Slurm cluster and update its heartbeat in Postgres."""
    from nothingup.viable.s1_operations.slurm import get_cluster

    cluster = get_cluster(cluster_id)
    if cluster is None:
        raise LookupError(f"unknown Slurm cluster {cluster_id!r}")
    if cluster["mode"] == "mode_b_bridge":
        return {
            "cluster_id": cluster["cluster_id"],
            "mode": "mode_b_bridge",
            "gpus_total": cluster["gpu_count"],
            "gpus_idle": cluster["gpus_idle"],
            "gpus_allocated": cluster["gpus_active"],
            "heartbeat_fresh": cluster["heartbeat_fresh"],
            "last_heartbeat_at": cluster["last_heartbeat_at"],
        }
    client = client_factory(cluster) if client_factory else make_mode_a_client(cluster, log=log)
    try:
        info = client.probe_idle()
    finally:
        if hasattr(client, "close"):
            client.close()
    from nothingup.viable.s1_operations.slurm import record_heartbeat

    record_heartbeat(
        cluster["cluster_id"],
        gpus_idle=int(info["gpus_idle"]),
        gpus_active=int(info["gpus_allocated"]),
        gpu_count=int(info["gpus_total"]) if info["gpus_total"] > 0 else None,
    )
    return {"cluster_id": cluster["cluster_id"], "mode": cluster["mode"], **info}
