"""S1 Australian Sovereign Data-Centre Slurm Integration (Mode A Push & Mode B Outbound Bridge).

Enables Australian data centres (ResetData, Firmus, NEXTDC, Sharon AI, Macquarie, CDC, Vault, DUG,
and university AI clusters) to route idle / off-peak / solar-surplus GPU capacity to Nothing Up
through overlapping Slurm scavenger partitions (`PriorityTier=1`, `PreemptType=preempt/partition_prio`,
`GraceTime=90`) with zero SLA impact on paying enterprise tenants:

  - **Mode A (Coordinator Push):**
      * `mode_a_ssh`  — Nothing Up connects to a scoped login-node SSH account, probes `sinfo`,
                        stages `RunSpec` + `voyage.slurm`, submits via `sbatch --parsable`, and
                        tracks via `squeue` / `sacct`.
      * `mode_a_rest` — Nothing Up talks directly to Slurm's `slurmrestd` HTTP/JSON API
                        (`/slurm/{ver}/nodes`, `/slurm/{ver}/job/submit`, `/slurmdb/{ver}/job/{id}`)
                        using `X-SLURM-USER-NAME` + `X-SLURM-USER-TOKEN` (resolved from an env var).
  - **Mode B (Outbound-Only DC Bridge — zero inbound firewall ports):**
      * `mode_b_bridge` — The data centre runs `nothingup slurm bridge` inside its management VLAN.
                          It polls Nothing Up over outbound HTTPS (`POST /api/factory/slurm/bridge/lease`),
                          submits `sbatch` locally on its own `slurmctld`, and streams `sacct` GPU-hours,
                          consumed energy, and checkpoint progress back out over HTTPS.

Graceful preemption:
  Every job script requests `--signal=B:TERM@<grace_time_s>` (default 90s). Nothing Up's `stoppable()`
  loop (`train_torch.py` / `train_common.py`) catches `SIGTERM`, finishes the active step, flushes a
  clean checkpoint to object storage, and exits `143`. When Slurm reports `PREEMPTED`, `TIMEOUT`, or
  exit `143`, S1 raises `preemption.Preempted(penalize_host=False)` after recording exact `sacct`
  GPU-hours and energy to `s3.record("released")`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import text

from nothingup import __version__
from nothingup.kernel import spec as spec_mod
from nothingup.viable import pricing, store
from nothingup.viable.s1_operations import preemption

SLURM_MODES: tuple[str, ...] = ("mode_a_ssh", "mode_a_rest", "mode_b_bridge")
CONTAINER_RUNTIMES: tuple[str, ...] = ("pyxis", "apptainer", "singularity", "docker", "bare")
CLUSTER_STATUSES: tuple[str, ...] = ("online", "draining", "offline")
LEASE_STATUSES: tuple[str, ...] = (
    "queued",
    "leased",
    "submitted",
    "running",
    "completed",
    "preempted",
    "failed",
    "cancelled",
)
TERMINAL_LEASE_STATUSES: frozenset[str] = frozenset({"completed", "preempted", "failed", "cancelled"})

DEFAULT_CONTAINER_IMAGE = "ghcr.io/demitonapp/thorp-box:latest"
DEFAULT_REST_API_VERSION = "v0.0.41"
HEARTBEAT_STALE_S = 180

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
_GRES_GPU_RE = re.compile(r"gpu(?::[^:,(]+)?:(\d+)", re.IGNORECASE)
_TRES_GPU_RE = re.compile(r"gres/gpu(?:=|:[^=,]+=)(\d+)", re.IGNORECASE)

_CLUSTER_COLS = (
    "cluster_id, provider_id, org_id, operator, facility, city, state, country, mode, "
    "login_host, ssh_port, ssh_user, ssh_key_path, rest_url, rest_api_version, rest_token_env, "
    "slurm_user, partition, account, qos, container_runtime, container_image, "
    "gpu_model, gpu_count, gpus_idle, gpus_active, vram_gb, grace_time_s, max_walltime_hours, "
    "dph_aud, dph_usd, cooling, pue, object_store_uri, nem_region, status, "
    "last_heartbeat_at, bridge_version, gpu_hours_month, created_at, updated_at"
)

_LEASE_COLS = (
    "lease_id, cluster_id, run_id, spec_json, mode, slurm_job_id, requested_gpus, "
    "gpu_model_filter, status, owner_username, exit_code, elapsed_seconds, gpu_hours, "
    "consumed_energy_joules, progress_json, error, leased_at, started_at, ended_at, "
    "created_at, updated_at"
)


def _instance_id_for_cluster(cluster_id: str) -> int:
    """Deterministic negative integer instance ID for `metasystem.s3_spend_events.instance` (distinct from SSH pool)."""
    digest = int.from_bytes(hashlib.sha1(f"slurm:{cluster_id}".encode()).digest()[:4], "big")
    return -(1_000_000 + (digest % 890_000))


def _iso(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _format_cluster(row: dict[str, Any]) -> dict[str, Any]:
    fx = pricing.usd_to_aud_rate()
    dph_aud = float(row.get("dph_aud") or 0.0)
    dph_usd = float(row.get("dph_usd") or 0.0)
    if dph_aud > 0 and dph_usd <= 0:
        dph_usd = round(dph_aud / fx, 4)
    elif dph_usd > 0 and dph_aud <= 0:
        dph_aud = round(dph_usd * fx, 4)
    hb = row.get("last_heartbeat_at")
    hb_fresh = False
    if isinstance(hb, datetime):
        now = datetime.now(UTC) if hb.tzinfo else datetime.utcnow()
        hb_fresh = (now - hb).total_seconds() <= HEARTBEAT_STALE_S
    return {
        "cluster_id": str(row["cluster_id"]),
        "provider_id": str(row.get("provider_id") or "au-dc"),
        "org_id": str(row["org_id"]) if row.get("org_id") else None,
        "operator": str(row["operator"]),
        "facility": str(row["facility"]),
        "city": str(row.get("city") or "Melbourne"),
        "state": str(row.get("state") or "VIC"),
        "country": str(row.get("country") or "AU"),
        "mode": str(row.get("mode") or "mode_b_bridge"),
        "login_host": row.get("login_host"),
        "ssh_port": int(row.get("ssh_port") or 22),
        "ssh_user": str(row.get("ssh_user") or "nothingup"),
        "ssh_key_path": row.get("ssh_key_path"),
        "rest_url": row.get("rest_url"),
        "rest_api_version": str(row.get("rest_api_version") or DEFAULT_REST_API_VERSION),
        "rest_token_env": row.get("rest_token_env"),
        "slurm_user": str(row.get("slurm_user") or "nothingup"),
        "partition": str(row.get("partition") or "nothingup-idle"),
        "account": str(row.get("account") or "nothingup"),
        "qos": row.get("qos"),
        "container_runtime": str(row.get("container_runtime") or "pyxis"),
        "container_image": str(row.get("container_image") or DEFAULT_CONTAINER_IMAGE),
        "gpu_model": str(row["gpu_model"]),
        "gpu_count": int(row.get("gpu_count") or 1),
        "gpus_idle": int(row.get("gpus_idle") or 0),
        "gpus_active": int(row.get("gpus_active") or 0),
        "vram_gb": int(row.get("vram_gb") or 80),
        "grace_time_s": int(row.get("grace_time_s") if row.get("grace_time_s") is not None else 90),
        "max_walltime_hours": float(row.get("max_walltime_hours") or 12.0),
        "dph_aud": round(dph_aud, 4),
        "dph_usd": round(dph_usd, 4),
        "cooling": str(row.get("cooling") or "direct_liquid"),
        "pue": float(row["pue"]) if row.get("pue") is not None else None,
        "object_store_uri": row.get("object_store_uri"),
        "nem_region": row.get("nem_region"),
        "status": str(row.get("status") or "online"),
        "last_heartbeat_at": _iso(hb),
        "heartbeat_fresh": hb_fresh,
        "bridge_version": row.get("bridge_version"),
        "gpu_hours_month": round(float(row.get("gpu_hours_month") or 0.0), 3),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
        "instance_id": _instance_id_for_cluster(str(row["cluster_id"])),
    }


def _format_lease(row: dict[str, Any]) -> dict[str, Any]:
    progress = None
    if row.get("progress_json"):
        with contextlib.suppress(Exception):
            progress = json.loads(str(row["progress_json"]))
    spec_doc = None
    if row.get("spec_json"):
        with contextlib.suppress(Exception):
            spec_doc = json.loads(str(row["spec_json"]))
    return {
        "lease_id": str(row["lease_id"]),
        "cluster_id": str(row["cluster_id"]) if row.get("cluster_id") else None,
        "run_id": str(row["run_id"]),
        "spec": spec_doc,
        "mode": str(row.get("mode") or "mode_b_bridge"),
        "slurm_job_id": row.get("slurm_job_id"),
        "requested_gpus": int(row.get("requested_gpus") or 1),
        "gpu_model_filter": row.get("gpu_model_filter"),
        "status": str(row.get("status") or "queued"),
        "owner_username": row.get("owner_username"),
        "exit_code": row.get("exit_code"),
        "elapsed_seconds": float(row.get("elapsed_seconds") or 0.0),
        "gpu_hours": round(float(row.get("gpu_hours") or 0.0), 4),
        "consumed_energy_joules": (
            float(row["consumed_energy_joules"]) if row.get("consumed_energy_joules") is not None else None
        ),
        "progress": progress,
        "error": row.get("error"),
        "leased_at": _iso(row.get("leased_at")),
        "started_at": _iso(row.get("started_at")),
        "ended_at": _iso(row.get("ended_at")),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
    }


# ---------------------------------------------------------------------------
# Pure Slurm parsers & script / config builders (zero DB dependency)
# ---------------------------------------------------------------------------


def parse_gres_gpu_count(gres_str: str | None) -> int:
    """Extract total GPU count from a Slurm GRES string like `gpu:h100:8(S:0-1)` or `gpu:4`."""
    raw = str(gres_str or "").strip()
    if not raw or raw.lower() in ("(null)", "n/a", "none"):
        return 0
    total = 0
    for token in raw.split(","):
        m = _GRES_GPU_RE.search(token.strip())
        if m:
            total += int(m.group(1))
    return total


def parse_tres_gpu_count(tres_str: str | None) -> int:
    """Extract allocated GPU count from a Slurm AllocTRES string like `cpu=64,gres/gpu=4,mem=512G`."""
    raw = str(tres_str or "").strip()
    if not raw:
        return 0
    # Prefer aggregate `gres/gpu=<N>` when present alongside typed `gres/gpu:h100=<N>`
    m_plain = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", raw, re.IGNORECASE)
    if m_plain:
        return int(m_plain.group(1))
    total = 0
    for m in _TRES_GPU_RE.finditer(raw):
        total += int(m.group(1))
    return total


def parse_sinfo_output(stdout: str) -> dict[str, Any]:
    """Parse `sinfo -h -N -p <partition> -O NodeList:64,StateCompact:16,Gres:64,GresUsed:64`
    (or pipe-delimited `sinfo -h -N -p <partition> -o "%N|%t|%G"`).

    Returns aggregate node & GPU availability (`gpus_total`, `gpus_idle`, `gpus_allocated`).
    """
    nodes: list[dict[str, Any]] = []
    gpus_total = 0
    gpus_idle = 0
    gpus_alloc = 0
    nodes_idle = 0
    nodes_mixed = 0
    nodes_alloc = 0
    nodes_down = 0

    for line in (stdout or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if "|" in s:
            parts = [p.strip() for p in s.split("|")]
            node_name = parts[0]
            state_raw = parts[1].lower() if len(parts) > 1 else ""
            gres = parts[2] if len(parts) > 2 else ""
            gres_used = parts[3] if len(parts) > 3 else ""
        else:
            parts = s.split()
            if len(parts) < 3:
                continue
            node_name = parts[0]
            state_raw = parts[1].lower()
            gres = parts[2]
            gres_used = parts[3] if len(parts) > 3 else ""

        state_clean = state_raw.rstrip("*~#+!@$")
        total_g = parse_gres_gpu_count(gres)
        used_g = parse_gres_gpu_count(gres_used) if gres_used else 0

        if any(tok in state_clean for tok in ("down", "drain", "drng", "fail", "maint", "pow", "unk")):
            nodes_down += 1
            free_g = 0
            alloc_g = used_g
        elif state_clean.startswith("idle"):
            nodes_idle += 1
            free_g = max(0, total_g - used_g)
            alloc_g = used_g
        elif state_clean.startswith("mix"):
            nodes_mixed += 1
            # When GresUsed is unavailable on a mixed node, conservatively treat as 0 idle unless reported.
            alloc_g = used_g if gres_used else total_g
            free_g = max(0, total_g - alloc_g)
        elif state_clean.startswith("alloc") or state_clean.startswith("comp"):
            nodes_alloc += 1
            alloc_g = max(used_g, total_g)
            free_g = 0
        else:
            nodes_down += 1
            free_g = 0
            alloc_g = used_g

        gpus_total += total_g
        gpus_idle += free_g
        gpus_alloc += alloc_g
        nodes.append(
            {
                "node": node_name,
                "state": state_clean,
                "gpus_total": total_g,
                "gpus_idle": free_g,
                "gpus_allocated": alloc_g,
            }
        )

    return {
        "nodes_total": len(nodes),
        "nodes_idle": nodes_idle,
        "nodes_mixed": nodes_mixed,
        "nodes_allocated": nodes_alloc,
        "nodes_down": nodes_down,
        "gpus_total": gpus_total,
        "gpus_idle": gpus_idle,
        "gpus_allocated": gpus_alloc,
        "nodes": nodes,
    }


def parse_squeue_state(stdout: str) -> tuple[str, str]:
    """Parse `squeue -j <id> -h -o "%T|%R"` into `(state, reason)` (or `("", "")` if gone from queue)."""
    for line in (stdout or "").splitlines():
        s = line.strip()
        if not s:
            continue
        state, _, reason = s.partition("|")
        return state.strip().upper(), reason.strip()
    return "", ""


def parse_sacct_output(stdout: str) -> dict[str, Any] | None:
    """Parse `sacct -j <id> -X --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES,ConsumedEnergyRaw -P -n`."""
    for line in (stdout or "").splitlines():
        s = line.strip()
        if not s or "|" not in s:
            continue
        parts = s.split("|")
        if len(parts) < 5:
            continue
        job_id = parts[0].strip()
        if "." in job_id:
            # Skip sub-steps (e.g., 12345.batch / 12345.extern); take the primary allocation line.
            continue
        raw_state = parts[1].strip().upper()
        base_state = raw_state.split()[0] if raw_state else ""
        exit_code = parts[2].strip()
        exit_status, sig_num = 0, 0
        if ":" in exit_code:
            a, _, b = exit_code.partition(":")
            with contextlib.suppress(ValueError):
                exit_status = int(a)
            with contextlib.suppress(ValueError):
                sig_num = int(b)
        elapsed_s = 0.0
        with contextlib.suppress(ValueError):
            elapsed_s = max(0.0, float(parts[3].strip() or 0.0))
        alloc_tres = parts[4].strip()
        alloc_gpus = parse_tres_gpu_count(alloc_tres)
        energy_j: float | None = None
        if len(parts) > 5 and parts[5].strip() not in ("", "N/A", "0"):
            with contextlib.suppress(ValueError):
                energy_j = float(parts[5].strip())

        preempted = (
            base_state in ("PREEMPTED", "TIMEOUT")
            or exit_status == 143
            or (base_state == "CANCELLED" and sig_num in (15, 10, 12))
        )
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
            "job_id": job_id,
            "raw_state": raw_state,
            "state": norm_state,
            "exit_code": exit_code,
            "exit_status": exit_status,
            "signal_num": sig_num,
            "elapsed_seconds": elapsed_s,
            "alloc_gpus": alloc_gpus,
            "gpu_hours": gpu_hours,
            "consumed_energy_joules": energy_j,
            "preempted": preempted,
            "terminal": norm_state in TERMINAL_LEASE_STATUSES,
        }
    return None


def format_walltime(hours: float, *, max_hours: float = 12.0) -> tuple[str, float]:
    clamped = max(0.25, min(float(max_hours or 12.0), float(hours or 4.0)))
    total_sec = int(round(clamped * 3600))
    hh, rem = divmod(total_sec, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}", clamped


_format_walltime = format_walltime


def render_sbatch_headers(
    *,
    job_name: str,
    partition: str,
    account: str,
    time: str,
    output: str,
    nodes: int = 1,
    ntasks: int = 1,
    ntasks_per_node: int | None = None,
    gpus_per_node: int | None = None,
    gres: str | None = None,
    cpus_per_task: int | None = None,
    qos: str = "",
    exclusive: bool = False,
    mem_gb: int | None = None,
    signal_grace_s: int = 0,
    error: str = "",
) -> str:
    """Render canonical `#SBATCH` directive lines shared by Mode A/B Slurm and Pawsey Setonix."""
    lines = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --account={account}",
    ]
    if qos:
        lines.append(f"#SBATCH --qos={qos}")
    lines.append(f"#SBATCH --nodes={nodes}")
    lines.append(f"#SBATCH --ntasks={ntasks}")
    if ntasks_per_node is not None:
        lines.append(f"#SBATCH --ntasks-per-node={ntasks_per_node}")
    if gpus_per_node is not None:
        lines.append(f"#SBATCH --gpus-per-node={gpus_per_node}")
    if gres:
        lines.append(f"#SBATCH --gres={gres}")
    if cpus_per_task is not None:
        lines.append(f"#SBATCH --cpus-per-task={cpus_per_task}")
    if exclusive:
        lines.append("#SBATCH --exclusive")
    elif mem_gb is not None:
        lines.append(f"#SBATCH --mem={mem_gb}G")
    lines.append(f"#SBATCH --time={time}")
    if signal_grace_s > 0:
        lines.append(f"#SBATCH --signal=B:TERM@{signal_grace_s}")
    lines.append(f"#SBATCH --output={output}")
    if error:
        lines.append(f"#SBATCH --error={error}")
    return "\n".join(lines)


def _clean_slurm_ident(value: str, label: str) -> str:
    v = str(value or "").strip()
    if not v or not _SAFE_TOKEN_RE.match(v):
        raise ValueError(f"invalid {label} {value!r}")
    return v


def render_sbatch_script(
    spec: dict[str, Any],
    *,
    cluster: dict[str, Any],
    run_id: str,
    run_dir: str,
    work_root: str,
    num_gpus: int | None = None,
    walltime_hours: float | None = None,
    object_store_uri: str = "",
) -> str:
    """Render an Australian DC Slurm scavenger batch script with graceful `SIGTERM` checkpointing."""
    partition = _clean_slurm_ident(str(cluster.get("partition") or "nothingup-idle"), "partition")
    account = _clean_slurm_ident(str(cluster.get("account") or "nothingup"), "account")
    qos = str(cluster.get("qos") or "").strip()
    if qos:
        qos = _clean_slurm_ident(qos, "qos")
    runtime = str(cluster.get("container_runtime") or "pyxis").strip().lower()
    if runtime not in CONTAINER_RUNTIMES:
        raise ValueError(f"unsupported container_runtime {runtime!r}")
    image = str(cluster.get("container_image") or DEFAULT_CONTAINER_IMAGE).strip()
    grace_s = max(0, int(cluster.get("grace_time_s") if cluster.get("grace_time_s") is not None else 90))
    max_h = float(cluster.get("max_walltime_hours") or 12.0)
    wall_str, _ = _format_walltime(walltime_hours if walltime_hours is not None else max_h, max_hours=max_h)

    cards = max(1, int(num_gpus if num_gpus is not None else (spec.get("cards") or 1)))
    short_name = f"nu-{run_id[:10]}"
    store_uri = (object_store_uri or cluster.get("object_store_uri") or "").strip()

    if cards > 1:
        train_cmd = (
            f"torchrun --standalone --nnodes=1 --nproc_per_node={cards} "
            f"-m nothingup.kernel.train_torch {shlex.quote(run_dir + '/spec.json')}"
        )
    else:
        train_cmd = f"python3 -m nothingup.kernel.train_torch {shlex.quote(run_dir + '/spec.json')}"

    if runtime == "pyxis":
        launch = (
            f"srun --container-image={shlex.quote(image)} \\\n"
            f"  --container-mounts={shlex.quote(work_root + ':' + work_root)} \\\n"
            f"  --container-workdir={shlex.quote(run_dir)} \\\n"
            f"  --export=ALL \\\n"
            f"  bash -lc {shlex.quote(train_cmd)}"
        )
    elif runtime in ("apptainer", "singularity"):
        bin_name = "apptainer" if runtime == "apptainer" else "singularity"
        launch = (
            f"srun {bin_name} exec --nv \\\n"
            f"  --bind {shlex.quote(work_root + ':' + work_root)} \\\n"
            f"  {shlex.quote(image)} \\\n"
            f"  bash -lc {shlex.quote(train_cmd)}"
        )
    elif runtime == "docker":
        cname = re.sub(r"[^a-zA-Z0-9_.-]", "-", f"nu-{run_id[:12]}")
        launch = (
            f"docker run --rm --gpus all --ipc=host --name {shlex.quote(cname)} \\\n"
            f"  -v {shlex.quote(work_root + ':' + work_root)} -w {shlex.quote(run_dir)} \\\n"
            f"  -e NOTHINGUP_BACKEND=torch -e NOTHINGUP_DEVICE=cuda -e NOTHINGUP_SHIP_LOG=1 \\\n"
            f"  -e NOTHINGUP_LEDGER={shlex.quote(run_dir + '/ship.sqlite')} \\\n"
            f"  -e NOTHINGUP_DATA={shlex.quote(work_root + '/data')} \\\n"
            f"  -e NOTHINGUP_SHIPS={shlex.quote(run_dir + '/ships')} \\\n"
            + (f"  -e NOTHINGUP_OBJECT_STORE={shlex.quote(store_uri)} \\\n" if store_uri else "")
            + f"  {shlex.quote(image)} bash -lc {shlex.quote(train_cmd)}"
        )
    else:
        launch = f"srun bash -lc {shlex.quote(train_cmd)}"

    sbatch_block = render_sbatch_headers(
        job_name=short_name,
        partition=partition,
        account=account,
        qos=qos,
        nodes=1,
        ntasks=1,
        gres=f"gpu:{cards}",
        time=wall_str,
        signal_grace_s=grace_s,
        output=f"{run_dir}/slurm-%j.out",
        error=f"{run_dir}/slurm-%j.err",
    )
    store_export = f"export NOTHINGUP_OBJECT_STORE={shlex.quote(store_uri)}\n" if store_uri else ""

    return f"""#!/bin/bash
# Nothing Up · Australian Sovereign DC Slurm Scavenger Voyage
# Cluster: {cluster.get('cluster_id')} ({cluster.get('operator')} · {cluster.get('facility')}, {cluster.get('city')} {cluster.get('state')})
# Run: {spec.get('name') or run_id} (run_id: {run_id})
# Mode: {cluster.get('mode')} · Runtime: {runtime} · Preemption GraceTime: {grace_s}s (SIGTERM -> checkpoint flush)

{sbatch_block}

set -euo pipefail

mkdir -p {shlex.quote(run_dir)} {shlex.quote(work_root + '/data')} {shlex.quote(run_dir + '/ships')}
cd {shlex.quote(run_dir)}

export NOTHINGUP_COORDINATOR=1
export NOTHINGUP_BACKEND=torch
export NOTHINGUP_DEVICE=cuda
export NOTHINGUP_SHIP_LOG=1
export NOTHINGUP_LEDGER={shlex.quote(run_dir + '/ship.sqlite')}
export NOTHINGUP_DATA={shlex.quote(work_root + '/data')}
export NOTHINGUP_SHIPS={shlex.quote(run_dir + '/ships')}
export NOTHINGUP_PROGRESS_FILE={shlex.quote(run_dir + '/progress.jsonl')}
{store_export}export NCCL_DEBUG=WARN

# Forward Slurm's B:TERM@{grace_s} preemption warning directly to the child training process so
# Nothing Up's stoppable() finishes the active step, flushes a clean checkpoint, and exits 143.
CHILD_PID=""
_forward_term() {{
  echo "[nothingup-slurm] Received SIGTERM preemption warning; flushing checkpoint cleanly..." >&2
  if [ -n "$CHILD_PID" ]; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" || true
  fi
  exit 143
}}
trap _forward_term TERM INT

echo "[nothingup-slurm] Starting {run_id} ({cards}x {cluster.get('gpu_model')}) on $(hostname) at $(date -u +%FT%TZ)"

{launch} &
CHILD_PID=$!
wait "$CHILD_PID"
RC=$?
echo "[nothingup-slurm] Finished {run_id} with exit=$RC at $(date -u +%FT%TZ)"
exit $RC
"""


def build_slurmrestd_submit_payload(
    spec: dict[str, Any],
    *,
    cluster: dict[str, Any],
    run_id: str,
    run_dir: str,
    work_root: str,
    num_gpus: int | None = None,
    walltime_hours: float | None = None,
    object_store_uri: str = "",
) -> dict[str, Any]:
    """Build a Slurm `slurmrestd` (`/slurm/v0.0.41/job/submit`) JSON payload for Mode A REST push."""
    script = render_sbatch_script(
        spec,
        cluster=cluster,
        run_id=run_id,
        run_dir=run_dir,
        work_root=work_root,
        num_gpus=num_gpus,
        walltime_hours=walltime_hours,
        object_store_uri=object_store_uri,
    )
    cards = max(1, int(num_gpus if num_gpus is not None else (spec.get("cards") or 1)))
    grace_s = max(0, int(cluster.get("grace_time_s") if cluster.get("grace_time_s") is not None else 90))
    max_h = float(cluster.get("max_walltime_hours") or 12.0)
    _, clamped_h = _format_walltime(walltime_hours if walltime_hours is not None else max_h, max_hours=max_h)
    time_limit_min = max(15, int(round(clamped_h * 60)))

    env_list = [
        "NOTHINGUP_COORDINATOR=1",
        "NOTHINGUP_BACKEND=torch",
        "NOTHINGUP_DEVICE=cuda",
        "NOTHINGUP_SHIP_LOG=1",
        f"NOTHINGUP_LEDGER={run_dir}/ship.sqlite",
        f"NOTHINGUP_DATA={work_root}/data",
        f"NOTHINGUP_SHIPS={run_dir}/ships",
        f"NOTHINGUP_PROGRESS_FILE={run_dir}/progress.jsonl",
    ]
    store_uri = (object_store_uri or cluster.get("object_store_uri") or "").strip()
    if store_uri:
        env_list.append(f"NOTHINGUP_OBJECT_STORE={store_uri}")

    job_desc: dict[str, Any] = {
        "name": f"nu-{run_id[:10]}",
        "partition": str(cluster.get("partition") or "nothingup-idle"),
        "account": str(cluster.get("account") or "nothingup"),
        "current_working_directory": run_dir,
        "nodes": "1",
        "tasks": 1,
        "tres_per_node": f"gres/gpu:{cards}",
        "time_limit": {"set": True, "number": time_limit_min},
        "standard_output": f"{run_dir}/slurm-%j.out",
        "standard_error": f"{run_dir}/slurm-%j.err",
        "environment": env_list,
    }
    if cluster.get("qos"):
        job_desc["qos"] = str(cluster["qos"])
    if grace_s > 0:
        job_desc["kill_warning_signal"] = "TERM"
        job_desc["kill_warning_delay"] = {"set": True, "number": grace_s}
        job_desc["kill_warning_flags"] = ["BATCH_JOB"]

    return {"job": job_desc, "script": script}


def render_dc_integration_pack(
    *,
    operator: str = "Australian Compute Partner",
    cluster_id: str = "au-dc-slurm-01",
    facility: str = "Sovereign AI Hall",
    city: str = "Melbourne",
    state: str = "VIC",
    node_range: str = "gpu-[001-032]",
    production_partition: str = "production",
    idle_partition: str = "nothingup-idle",
    slurm_account: str = "nothingup",
    gpu_model: str = "H100 SXM",
    gpu_count: int = 8,
    grace_time_s: int = 90,
    container_runtime: str = "pyxis",
    nem_region: str = "VIC1",
    api_url: str = "https://nothingup.org",
) -> dict[str, Any]:
    """Generate copy-pasteable `slurm.conf`, `epilog.sh`, NEM drain hook, Mode A & Mode B commands."""
    cid = re.sub(r"[^a-z0-9-]+", "-", cluster_id.strip().lower()).strip("-") or "au-dc-slurm-01"
    prod_p = _clean_slurm_ident(production_partition, "production_partition")
    idle_p = _clean_slurm_ident(idle_partition, "idle_partition")
    acct = _clean_slurm_ident(slurm_account, "slurm_account")
    grace = max(15, min(600, int(grace_time_s or 90)))
    runtime = container_runtime if container_runtime in CONTAINER_RUNTIMES else "pyxis"

    slurm_conf = f"""# /etc/slurm/slurm.conf — Nothing Up Idle Compute Scavenger Partition ({operator})
# Paying tenants ALWAYS preempt idle runs immediately; zero SLA impact.

PreemptType=preempt/partition_prio
PreemptMode=CANCEL
PreemptExemptTime=0

# Paying enterprise / reserved tenant partition
PartitionName={prod_p} Nodes={node_range} PriorityTier=100 PreemptMode=OFF Default=YES State=UP

# Overlapping Nothing Up idle scavenger partition on the EXACT SAME physical GPUs
PartitionName={idle_p} Nodes={node_range} PriorityTier=1 PreemptMode=CANCEL GraceTime={grace} MaxTime=12:00:00 AllowAccounts={acct} State=UP

# Automatic post-job scratch & GPU hygiene wipe
Epilog=/etc/slurm/epilog.d/90-nothingup-wipe.sh
"""

    sacctmgr_setup = f"""# Create low-privilege Slurm account + QoS for Nothing Up (run once on slurmctld)
sacctmgr -i add qos nothingup-idle Priority=1 Flags=DenyOnLimit
sacctmgr -i add account {acct} Description="Nothing Up AU Sovereign Idle Pool" Organization="{operator}"
sacctmgr -i add user {acct} DefaultAccount={acct} QOS=nothingup-idle
"""

    epilog_sh = f"""#!/bin/bash
# /etc/slurm/epilog.d/90-nothingup-wipe.sh — Clean tenant scratch & verify GPU health between jobs
set -euo pipefail
if [ "${{SLURM_JOB_ACCOUNT:-}}" = "{acct}" ]; then
  rm -rf "/tmp/nothingup-${{SLURM_JOB_ID:-}}" "/scratch/nothingup/runs/${{SLURM_JOB_ID:-}}" 2>/dev/null || true
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv,noheader >/dev/null 2>&1 || true
fi
"""

    nem_hook_sh = f"""#!/bin/bash
# Optional AEMO NEM ({nem_region}) spot-price / demand-response toggle for {idle_p}
# Run via cron or your BMS controller:
#   Cheap / negative solar or hydro -> scontrol update PartitionName={idle_p} State=UP
#   Evening peak / demand response  -> scontrol update PartitionName={idle_p} State=DRAIN
PRICE_AUD_MWH="${{1:-0}}"
THRESHOLD_AUD_MWH="${{NEM_MAX_PRICE_AUD:-85}}"
if awk "BEGIN {{exit !($PRICE_AUD_MWH <= $THRESHOLD_AUD_MWH)}}"; then
  scontrol update PartitionName={idle_p} State=UP
else
  scontrol update PartitionName={idle_p} State=DRAIN
fi
"""

    mode_b_cmd = f"""# Mode B · Outbound-Only DC Slurm Bridge (zero inbound firewall holes)
# Run inside your management VLAN with access to local sinfo / sbatch / squeue / sacct:
export NOTHINGUP_API_KEY="nu_live_<your_partner_training_key>"

nothingup slurm bridge \\
  --cluster-id {cid} \\
  --partition {idle_p} \\
  --api-url {api_url} \\
  --work-root /scratch/nothingup \\
  --poll-seconds 30"""

    mode_a_rest_cmd = f"""# Mode A · Coordinator Push via slurmrestd REST API (over WireGuard/Tailscale)
export NOTHINGUP_SLURM_TOKEN_{cid.upper().replace('-', '_')}="<slurmrestd_jwt>"

nothingup slurm register \\
  --cluster-id {cid} \\
  --mode mode_a_rest \\
  --operator {shlex.quote(operator)} \\
  --facility {shlex.quote(facility)} \\
  --city {shlex.quote(city)} --state {shlex.quote(state)} \\
  --rest-url https://slurm-api.internal:6820 \\
  --rest-token-env NOTHINGUP_SLURM_TOKEN_{cid.upper().replace('-', '_')} \\
  --partition {idle_p} --account {acct} \\
  --container-runtime {runtime} \\
  --gpu-model {shlex.quote(gpu_model)} --gpu-count {int(gpu_count)} \\
  --grace-time {grace} --nem-region {nem_region}"""

    mode_a_ssh_cmd = f"""# Mode A · Coordinator Push via Scoped Login-Node SSH
nothingup slurm register \\
  --cluster-id {cid} \\
  --mode mode_a_ssh \\
  --operator {shlex.quote(operator)} \\
  --facility {shlex.quote(facility)} \\
  --city {shlex.quote(city)} --state {shlex.quote(state)} \\
  --login-host slurm-login.internal --ssh-user {acct} \\
  --partition {idle_p} --account {acct} \\
  --container-runtime {runtime} \\
  --gpu-model {shlex.quote(gpu_model)} --gpu-count {int(gpu_count)} \\
  --grace-time {grace} --nem-region {nem_region}"""

    return {
        "cluster_id": cid,
        "operator": operator,
        "facility": facility,
        "partition": idle_p,
        "production_partition": prod_p,
        "account": acct,
        "grace_time_s": grace,
        "container_runtime": runtime,
        "nem_region": nem_region,
        "slurm_conf": slurm_conf,
        "sacctmgr_setup": sacctmgr_setup,
        "epilog_sh": epilog_sh,
        "nem_hook_sh": nem_hook_sh,
        "mode_b_bridge_cmd": mode_b_cmd,
        "mode_a_rest_cmd": mode_a_rest_cmd,
        "mode_a_ssh_cmd": mode_a_ssh_cmd,
    }


# ---------------------------------------------------------------------------
# Postgres registry CRUD (`fleet.au_dc_slurm_clusters`)
# ---------------------------------------------------------------------------


def register_cluster(
    *,
    cluster_id: str,
    operator: str,
    facility: str,
    gpu_model: str,
    gpu_count: int = 8,
    mode: str = "mode_b_bridge",
    provider_id: str = "au-dc",
    org_id: str | None = None,
    city: str = "Melbourne",
    state: str = "VIC",
    country: str = "AU",
    login_host: str | None = None,
    ssh_port: int = 22,
    ssh_user: str = "nothingup",
    ssh_key_path: str | None = None,
    rest_url: str | None = None,
    rest_api_version: str = DEFAULT_REST_API_VERSION,
    rest_token_env: str | None = None,
    slurm_user: str = "nothingup",
    partition: str = "nothingup-idle",
    account: str = "nothingup",
    qos: str | None = None,
    container_runtime: str = "pyxis",
    container_image: str = DEFAULT_CONTAINER_IMAGE,
    vram_gb: int = 80,
    grace_time_s: int = 90,
    max_walltime_hours: float = 12.0,
    dph_aud: float = 0.0,
    dph_usd: float = 0.0,
    cooling: str = "direct_liquid",
    pue: float | None = None,
    object_store_uri: str | None = None,
    nem_region: str | None = None,
    status: str = "online",
) -> dict[str, Any]:
    cid = str(cluster_id or "").strip().lower()
    if not cid:
        raise ValueError("cluster_id is required")
    if mode not in SLURM_MODES:
        raise ValueError(f"mode must be one of {', '.join(SLURM_MODES)}")
    if container_runtime not in CONTAINER_RUNTIMES:
        raise ValueError(f"container_runtime must be one of {', '.join(CONTAINER_RUNTIMES)}")
    if status not in CLUSTER_STATUSES:
        raise ValueError(f"status must be one of {', '.join(CLUSTER_STATUSES)}")
    for label, val in (("operator", operator), ("facility", facility), ("gpu_model", gpu_model)):
        if not str(val or "").strip():
            raise ValueError(f"{label} is required")
    if mode == "mode_a_ssh" and not str(login_host or "").strip():
        raise ValueError("mode_a_ssh requires login_host")
    if mode == "mode_a_rest" and not str(rest_url or "").strip():
        raise ValueError("mode_a_rest requires rest_url")

    _clean_slurm_ident(partition, "partition")
    _clean_slurm_ident(account, "account")
    if qos:
        _clean_slurm_ident(qos, "qos")

    fx = pricing.usd_to_aud_rate()
    aud = float(dph_aud or 0.0)
    usd = float(dph_usd or 0.0)
    if aud > 0 and usd <= 0:
        usd = round(aud / fx, 4)
    elif usd > 0 and aud <= 0:
        aud = round(usd * fx, 4)

    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"""
                    INSERT INTO fleet.au_dc_slurm_clusters (
                        cluster_id, provider_id, org_id, operator, facility, city, state, country, mode,
                        login_host, ssh_port, ssh_user, ssh_key_path, rest_url, rest_api_version, rest_token_env,
                        slurm_user, partition, account, qos, container_runtime, container_image,
                        gpu_model, gpu_count, vram_gb, grace_time_s, max_walltime_hours,
                        dph_aud, dph_usd, cooling, pue, object_store_uri, nem_region, status
                    ) VALUES (
                        :cluster_id, :provider_id, cast(:org_id as uuid), :operator, :facility, :city, :state, :country, :mode,
                        :login_host, :ssh_port, :ssh_user, :ssh_key_path, :rest_url, :rest_api_version, :rest_token_env,
                        :slurm_user, :partition, :account, :qos, :container_runtime, :container_image,
                        :gpu_model, :gpu_count, :vram_gb, :grace_time_s, :max_walltime_hours,
                        :dph_aud, :dph_usd, :cooling, :pue, :object_store_uri, :nem_region, :status
                    )
                    ON CONFLICT (cluster_id) DO UPDATE SET
                        provider_id = EXCLUDED.provider_id,
                        org_id = COALESCE(EXCLUDED.org_id, fleet.au_dc_slurm_clusters.org_id),
                        operator = EXCLUDED.operator,
                        facility = EXCLUDED.facility,
                        city = EXCLUDED.city,
                        state = EXCLUDED.state,
                        country = EXCLUDED.country,
                        mode = EXCLUDED.mode,
                        login_host = EXCLUDED.login_host,
                        ssh_port = EXCLUDED.ssh_port,
                        ssh_user = EXCLUDED.ssh_user,
                        ssh_key_path = EXCLUDED.ssh_key_path,
                        rest_url = EXCLUDED.rest_url,
                        rest_api_version = EXCLUDED.rest_api_version,
                        rest_token_env = EXCLUDED.rest_token_env,
                        slurm_user = EXCLUDED.slurm_user,
                        partition = EXCLUDED.partition,
                        account = EXCLUDED.account,
                        qos = EXCLUDED.qos,
                        container_runtime = EXCLUDED.container_runtime,
                        container_image = EXCLUDED.container_image,
                        gpu_model = EXCLUDED.gpu_model,
                        gpu_count = EXCLUDED.gpu_count,
                        vram_gb = EXCLUDED.vram_gb,
                        grace_time_s = EXCLUDED.grace_time_s,
                        max_walltime_hours = EXCLUDED.max_walltime_hours,
                        dph_aud = EXCLUDED.dph_aud,
                        dph_usd = EXCLUDED.dph_usd,
                        cooling = EXCLUDED.cooling,
                        pue = EXCLUDED.pue,
                        object_store_uri = EXCLUDED.object_store_uri,
                        nem_region = EXCLUDED.nem_region,
                        status = EXCLUDED.status,
                        updated_at = now()
                    RETURNING {_CLUSTER_COLS}
                    """
                ),
                {
                    "cluster_id": cid,
                    "provider_id": str(provider_id or "au-dc").strip().lower(),
                    "org_id": org_id.strip() if org_id else None,
                    "operator": operator.strip(),
                    "facility": facility.strip(),
                    "city": city.strip() or "Melbourne",
                    "state": state.strip() or "VIC",
                    "country": (country.strip() or "AU").upper(),
                    "mode": mode,
                    "login_host": login_host.strip() if login_host else None,
                    "ssh_port": int(ssh_port or 22),
                    "ssh_user": ssh_user.strip() or "nothingup",
                    "ssh_key_path": ssh_key_path.strip() if ssh_key_path else None,
                    "rest_url": rest_url.strip().rstrip("/") if rest_url else None,
                    "rest_api_version": rest_api_version.strip() or DEFAULT_REST_API_VERSION,
                    "rest_token_env": rest_token_env.strip() if rest_token_env else None,
                    "slurm_user": slurm_user.strip() or "nothingup",
                    "partition": partition.strip(),
                    "account": account.strip(),
                    "qos": qos.strip() if qos else None,
                    "container_runtime": container_runtime,
                    "container_image": container_image.strip() or DEFAULT_CONTAINER_IMAGE,
                    "gpu_model": gpu_model.strip(),
                    "gpu_count": max(1, int(gpu_count or 1)),
                    "vram_gb": max(1, int(vram_gb or 80)),
                    "grace_time_s": max(0, int(grace_time_s)),
                    "max_walltime_hours": max(0.25, float(max_walltime_hours or 12.0)),
                    "dph_aud": aud,
                    "dph_usd": usd,
                    "cooling": cooling.strip() or "direct_liquid",
                    "pue": float(pue) if pue is not None else None,
                    "object_store_uri": object_store_uri.strip() if object_store_uri else None,
                    "nem_region": nem_region.strip().upper() if nem_region else None,
                    "status": status,
                },
            )
            .mappings()
            .one()
        )
    from nothingup.viable.s1_operations import au_dc

    au_dc.ensure_lane_def()
    return _format_cluster(dict(r))


def get_cluster(cluster_id: str) -> dict[str, Any] | None:
    cid = str(cluster_id or "").strip().lower()
    if not cid:
        return None
    try:
        with store.session() as s:
            r = (
                s.execute(
                    text(f"SELECT {_CLUSTER_COLS} FROM fleet.au_dc_slurm_clusters WHERE cluster_id = :cid"),
                    {"cid": cid},
                )
                .mappings()
                .first()
            )
        return _format_cluster(dict(r)) if r else None
    except Exception:  # noqa: BLE001
        return None


def list_clusters(*, status: str | None = None, mode: str | None = None) -> list[dict[str, Any]]:
    if status is not None and status not in CLUSTER_STATUSES:
        raise ValueError(f"unknown status {status!r}")
    if mode is not None and mode not in SLURM_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if status:
        clauses.append("status = :st")
        params["st"] = status
    if mode:
        clauses.append("mode = :md")
        params["md"] = mode
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    try:
        with store.session() as s:
            rows = (
                s.execute(
                    text(f"SELECT {_CLUSTER_COLS} FROM fleet.au_dc_slurm_clusters {where} ORDER BY dph_aud ASC, cluster_id ASC"),
                    params,
                )
                .mappings()
                .all()
            )
        return [_format_cluster(dict(r)) for r in rows]
    except Exception:  # noqa: BLE001
        return []


def online_clusters(
    *,
    gpus: list[str] | None = None,
    min_cards: int = 1,
    modes: tuple[str, ...] | None = None,
    require_idle: bool = False,
) -> list[dict[str, Any]]:
    """Return online AU DC Slurm clusters matching optional GPU model, card count, and mode."""
    rows = [
        c
        for c in list_clusters(status="online")
        if c["gpu_count"] >= max(1, int(min_cards))
        and (not modes or c["mode"] in modes)
        and (not require_idle or c["gpus_idle"] >= max(1, int(min_cards)))
    ]
    if not gpus:
        return rows
    wanted = {g.strip().upper() for g in gpus if g and g.strip()}
    if not wanted:
        return rows
    return [c for c in rows if c["gpu_model"].upper() in wanted or any(w in c["gpu_model"].upper() for w in wanted)]


def set_cluster_status(cluster_id: str, status: str) -> dict[str, Any]:
    if status not in CLUSTER_STATUSES:
        raise ValueError(f"status must be one of {', '.join(CLUSTER_STATUSES)}")
    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"UPDATE fleet.au_dc_slurm_clusters SET status = :st, updated_at = now() "
                    f"WHERE cluster_id = :cid RETURNING {_CLUSTER_COLS}"
                ),
                {"st": status, "cid": str(cluster_id).strip().lower()},
            )
            .mappings()
            .first()
        )
    if r is None:
        raise LookupError(f"no Slurm cluster {cluster_id!r}")
    return _format_cluster(dict(r))


def record_heartbeat(
    cluster_id: str,
    *,
    gpus_idle: int,
    gpus_active: int = 0,
    gpu_count: int | None = None,
    bridge_version: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Update live GPU availability and heartbeat timestamp for a Mode A probe or Mode B bridge."""
    cid = str(cluster_id or "").strip().lower()
    if status is not None and status not in CLUSTER_STATUSES:
        raise ValueError(f"status must be one of {', '.join(CLUSTER_STATUSES)}")
    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"""
                    UPDATE fleet.au_dc_slurm_clusters
                    SET gpus_idle = :idle,
                        gpus_active = :active,
                        gpu_count = COALESCE(:total, gpu_count),
                        bridge_version = COALESCE(:bver, bridge_version),
                        status = COALESCE(:st, status),
                        last_heartbeat_at = now(),
                        updated_at = now()
                    WHERE cluster_id = :cid
                    RETURNING {_CLUSTER_COLS}
                    """
                ),
                {
                    "cid": cid,
                    "idle": max(0, int(gpus_idle)),
                    "active": max(0, int(gpus_active)),
                    "total": max(1, int(gpu_count)) if gpu_count is not None and gpu_count > 0 else None,
                    "bver": bridge_version.strip() if bridge_version else None,
                    "st": status,
                },
            )
            .mappings()
            .first()
        )
    if r is None:
        raise LookupError(f"unknown Slurm cluster {cluster_id!r}")
    return _format_cluster(dict(r))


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

            host = str(self.cluster.get("login_host") or "").strip()
            if not host:
                raise ValueError(f"cluster {self.cluster['cluster_id']!r} has no login_host configured")
            self._box = Box(
                host,
                int(self.cluster.get("ssh_port") or 22),
                key_file=self.cluster.get("ssh_key_path"),
                user=str(self.cluster.get("ssh_user") or "nothingup"),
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
        spec_payload = json.dumps(spec, indent=2, sort_keys=True) + "\n"
        stage_cmd = (
            f"mkdir -p {shlex.quote(run_dir)} && "
            f"cat <<'__NU_SPEC__' > {shlex.quote(run_dir + '/spec.json')}\n{spec_payload}__NU_SPEC__\n"
            f"cat <<'__NU_SLURM__' > {shlex.quote(run_dir + '/voyage.slurm')}\n{script}__NU_SLURM__\n"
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
        self.api_version = str(cluster.get("rest_api_version") or DEFAULT_REST_API_VERSION).strip()
        self.slurm_user = str(cluster.get("slurm_user") or "nothingup").strip()
        self._token = token
        self._http = http_client
        self._owns_http = http_client is None
        self.timeout_s = timeout_s

    def _resolved_token(self) -> str:
        if self._token:
            return self._token
        env_name = str(self.cluster.get("rest_token_env") or "").strip()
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
            self._http = httpx.Client(timeout=self.timeout_s)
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
    record_heartbeat(
        cluster["cluster_id"],
        gpus_idle=int(info["gpus_idle"]),
        gpus_active=int(info["gpus_allocated"]),
        gpu_count=int(info["gpus_total"]) if info["gpus_total"] > 0 else None,
    )
    return {"cluster_id": cluster["cluster_id"], "mode": cluster["mode"], **info}


# ---------------------------------------------------------------------------
# Mode A Execution: `sail_voyage`
# ---------------------------------------------------------------------------


def _record_s3_safe(event: str, **kwargs: Any) -> None:
    with contextlib.suppress(Exception):
        from nothingup.viable.s3_control import charter as s3

        s3.record(event, **kwargs)


def sail_voyage(
    spec_or_path: str | Path | dict[str, Any],
    *,
    cluster_id: str | None = None,
    owner: str | None = None,
    walltime_hours: float | None = None,
    work_root: str = "/scratch/nothingup",
    object_store_uri: str = "",
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    poll_s: float = 30.0,
    client_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Submit and watch an `au-only` training voyage on a Mode A Slurm cluster (SSH or `slurmrestd`).

    If Slurm preempts the job (`PREEMPTED`, `TIMEOUT`, or exit `143`), records exact `sacct`
    GPU-hours & energy to `fleet.au_dc_slurm_leases` and `s3.record("released")`, then raises
    `preemption.Preempted(penalize_host=False)` so S2 can resume cleanly from the latest checkpoint.
    """
    if isinstance(spec_or_path, dict):
        spec = json.loads(json.dumps(spec_or_path))
    else:
        spec = spec_mod.RunSpec.from_file(Path(spec_or_path)).to_raw_dict()
    spec.setdefault("residency", "au-only")
    parsed = spec_mod.RunSpec.from_dict(spec)
    rid = parsed.run_id
    cards = max(1, int(spec.get("cards") or 1))
    want_gpus = [str(spec["gpu"])] if spec.get("gpu") else None

    if cluster_id:
        cluster = get_cluster(cluster_id)
        if cluster is None:
            raise LookupError(f"unknown Slurm cluster {cluster_id!r}")
        if cluster["mode"] == "mode_b_bridge":
            # Enqueue cleanly into Mode B bridge lease queue instead of failing!
            lease = enqueue_bridge_run(spec, cluster_id=cluster["cluster_id"], owner=owner, requested_gpus=cards)
            return {
                "run_id": rid,
                "mode": "mode_b_bridge",
                "status": "queued",
                "cluster_id": cluster["cluster_id"],
                "lease_id": lease["lease_id"],
            }
    else:
        candidates = online_clusters(gpus=want_gpus, min_cards=cards, modes=("mode_a_rest", "mode_a_ssh"))
        if not candidates:
            # If only Mode B outbound bridge clusters are online, enqueue for the next bridge poll
            b_candidates = online_clusters(gpus=want_gpus, min_cards=cards, modes=("mode_b_bridge",))
            if b_candidates:
                lease = enqueue_bridge_run(spec, owner=owner, requested_gpus=cards, gpu_model_filter=spec.get("gpu"))
                return {
                    "run_id": rid,
                    "mode": "mode_b_bridge",
                    "status": "queued",
                    "cluster_id": None,
                    "lease_id": lease["lease_id"],
                }
            raise RuntimeError(f"no online AU DC Slurm cluster satisfies {cards}x {spec.get('gpu') or 'GPU'} for {rid}")
        cluster = candidates[0]

    lease_id = f"slm-{uuid.uuid4().hex[:16]}"
    started = time.time()
    instance_id = int(cluster["instance_id"])
    hw_stamp = (
        f"{cards}x {cluster['gpu_model']} (Slurm/{cluster['partition']}) · "
        f"{cluster['operator']} ({cluster['facility']}, {cluster['city']} {cluster['state']}, AU)"
    )

    client = client_factory(cluster) if client_factory else make_mode_a_client(cluster, log=log)
    job_id = ""
    final_status = "failed"
    elapsed_s = 0.0
    gpu_hours = 0.0
    energy_j: float | None = None
    exit_code: str | None = None
    error_msg: str | None = None
    was_preempted = False

    try:
        job_id, run_dir = client.submit(
            spec,
            run_id=rid,
            work_root=work_root,
            num_gpus=cards,
            walltime_hours=walltime_hours,
            object_store_uri=object_store_uri,
        )
        log(
            f"au-dc-slurm ({cluster['mode']}): submitted {rid} -> Slurm job {job_id} on "
            f"{cluster['cluster_id']} ({cards}x {cluster['gpu_model']}, partition={cluster['partition']})"
        )
        with contextlib.suppress(Exception):
            with store.session() as s:
                s.execute(
                    text(
                        """
                        INSERT INTO fleet.au_dc_slurm_leases (
                            lease_id, cluster_id, run_id, spec_json, mode, slurm_job_id,
                            requested_gpus, status, owner_username, leased_at, started_at
                        ) VALUES (
                            :lid, :cid, :rid, :spec, :mode, :jid,
                            :gpus, 'submitted', :owner, now(), now()
                        )
                        """
                    ),
                    {
                        "lid": lease_id,
                        "cid": cluster["cluster_id"],
                        "rid": rid,
                        "spec": json.dumps(spec),
                        "mode": cluster["mode"],
                        "jid": job_id,
                        "gpus": cards,
                        "owner": owner,
                    },
                )

        _record_s3_safe(
            "hired",
            instance=instance_id,
            run_id=rid,
            name=spec.get("name") or rid,
            gpu=cluster["gpu_model"],
            dph=cluster["dph_usd"],
            dph_aud=cluster["dph_aud"],
            started=started,
            provider="au-dc",
            scheduler="slurm",
            slurm_mode=cluster["mode"],
            slurm_job_id=job_id,
            cluster_id=cluster["cluster_id"],
            operator=cluster["operator"],
            facility=cluster["facility"],
            city=cluster["city"],
            **({"owner": owner} if owner else {}),
        )

        notified_running = False
        while True:
            info = client.poll_job(job_id)
            st = str(info.get("state") or "submitted")
            elapsed_s = float(info.get("elapsed_seconds") or elapsed_s)
            gpu_hours = float(info.get("gpu_hours") or gpu_hours)
            if info.get("consumed_energy_joules") is not None:
                energy_j = float(info["consumed_energy_joules"])
            exit_code = info.get("exit_code") or exit_code

            if st == "running" and not notified_running:
                notified_running = True
                _record_s3_safe(
                    "at sea",
                    instance=instance_id,
                    run_id=rid,
                    provider="au-dc",
                    scheduler="slurm",
                    slurm_job_id=job_id,
                    cluster_id=cluster["cluster_id"],
                    **({"owner": owner} if owner else {}),
                )
            prog = client.read_progress(run_dir)
            if prog:
                log(f"[slurm:{cluster['cluster_id']}:{job_id}] {json.dumps(prog)[:240]}")
            if info.get("terminal"):
                final_status = st
                was_preempted = bool(info.get("preempted")) or st == "preempted"
                break
            sleep(poll_s)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if hasattr(client, "close"):
            client.close()
        ended = time.time()
        if gpu_hours <= 0 and elapsed_s > 0:
            gpu_hours = round((elapsed_s / 3600.0) * cards, 4)
        cost_usd = round(gpu_hours * float(cluster["dph_usd"]) / max(1, cards), 4) if cluster["dph_usd"] else 0.0
        cost_aud = round(gpu_hours * float(cluster["dph_aud"]) / max(1, cards), 4) if cluster["dph_aud"] else 0.0
        with contextlib.suppress(Exception):
            with store.session() as s:
                s.execute(
                    text(
                        """
                        UPDATE fleet.au_dc_slurm_leases
                        SET status = :st,
                            exit_code = :ec,
                            elapsed_seconds = :el,
                            gpu_hours = :gh,
                            consumed_energy_joules = :ej,
                            error = :err,
                            ended_at = now(),
                            updated_at = now()
                        WHERE lease_id = :lid
                        """
                    ),
                    {
                        "lid": lease_id,
                        "st": final_status if final_status in LEASE_STATUSES else "failed",
                        "ec": exit_code,
                        "el": elapsed_s,
                        "gh": gpu_hours,
                        "ej": energy_j,
                        "err": error_msg[:600] if error_msg else None,
                    },
                )
                if gpu_hours > 0:
                    s.execute(
                        text(
                            "UPDATE fleet.au_dc_slurm_clusters "
                            "SET gpu_hours_month = gpu_hours_month + :gh, updated_at = now() "
                            "WHERE cluster_id = :cid"
                        ),
                        {"gh": gpu_hours, "cid": cluster["cluster_id"]},
                    )
        _record_s3_safe(
            "released",
            instance=instance_id,
            run_id=rid,
            name=spec.get("name") or rid,
            gpu=cluster["gpu_model"],
            dph=cluster["dph_usd"],
            dph_aud=cluster["dph_aud"],
            started=started,
            ended=ended,
            cost=cost_usd,
            cost_aud=cost_aud,
            gpu_hours=gpu_hours,
            consumed_energy_joules=energy_j,
            status="home" if final_status == "completed" else final_status,
            provider="au-dc",
            scheduler="slurm",
            slurm_mode=cluster["mode"],
            slurm_job_id=job_id,
            cluster_id=cluster["cluster_id"],
            operator=cluster["operator"],
            facility=cluster["facility"],
            city=cluster["city"],
            **({"owner": owner} if owner else {}),
            **({"error": error_msg[:600]} if error_msg else {}),
        )

    if was_preempted:
        raise preemption.Preempted(
            f"Slurm job {job_id} on {cluster['cluster_id']} ({cluster['partition']}) was preempted "
            f"(exit={exit_code}, gpu_hours={gpu_hours:.3f}); checkpoint flushed cleanly for resume"
        )

    return {
        "run_id": rid,
        "lease_id": lease_id,
        "slurm_job_id": job_id,
        "cluster_id": cluster["cluster_id"],
        "mode": cluster["mode"],
        "status": "home" if final_status == "completed" else final_status,
        "hardware": hw_stamp,
        "elapsed_seconds": elapsed_s,
        "gpu_hours": gpu_hours,
        "consumed_energy_joules": energy_j,
    }


# ---------------------------------------------------------------------------
# Mode B Server-Side Lease Queue (Outbound-Only DC Slurm Bridge)
# ---------------------------------------------------------------------------


def enqueue_bridge_run(
    spec: dict[str, Any],
    *,
    cluster_id: str | None = None,
    owner: str | None = None,
    requested_gpus: int | None = None,
    gpu_model_filter: str | None = None,
) -> dict[str, Any]:
    """Queue an `au-only` `RunSpec` for pickup by an outbound-only Mode B DC Slurm bridge."""
    clean = json.loads(json.dumps(spec))
    residency = str(clean.get("residency") or "au-only").strip().lower()
    if residency not in ("au-only", "any"):
        raise ValueError(f"invalid residency {residency!r}")
    clean["residency"] = "au-only"
    parsed = spec_mod.RunSpec.from_dict(clean)
    rid = parsed.run_id
    cards = max(1, int(requested_gpus if requested_gpus is not None else (clean.get("cards") or 1)))
    lease_id = f"slb-{uuid.uuid4().hex[:16]}"
    cid = cluster_id.strip().lower() if cluster_id else None

    with store.session() as s:
        row = (
            s.execute(
                text(
                    f"""
                    INSERT INTO fleet.au_dc_slurm_leases (
                        lease_id, cluster_id, run_id, spec_json, mode,
                        requested_gpus, gpu_model_filter, status, owner_username
                    ) VALUES (
                        :lid, :cid, :rid, :spec, 'mode_b_bridge',
                        :gpus, :gfilter, 'queued', :owner
                    )
                    RETURNING {_LEASE_COLS}
                    """
                ),
                {
                    "lid": lease_id,
                    "cid": cid,
                    "rid": rid,
                    "spec": json.dumps(clean),
                    "gpus": cards,
                    "gfilter": gpu_model_filter.strip() if gpu_model_filter else None,
                    "owner": owner,
                },
            )
            .mappings()
            .one()
        )
    return _format_lease(dict(row))


def claim_bridge_lease(
    cluster_id: str,
    *,
    gpus_idle: int,
    gpus_active: int = 0,
    gpu_count: int | None = None,
    bridge_version: str | None = None,
    work_root: str = "/scratch/nothingup",
) -> dict[str, Any] | None:
    """Record Mode B bridge heartbeat and atomically claim one queued `au-only` lease that fits `gpus_idle`."""
    cluster = record_heartbeat(
        cluster_id,
        gpus_idle=gpus_idle,
        gpus_active=gpus_active,
        gpu_count=gpu_count,
        bridge_version=bridge_version,
    )
    if cluster["status"] != "online" or gpus_idle < 1:
        return None

    cid = cluster["cluster_id"]
    cluster_gpu = cluster["gpu_model"].upper()

    with store.session() as s:
        rows = (
            s.execute(
                text(
                    f"""
                    SELECT {_LEASE_COLS}
                    FROM fleet.au_dc_slurm_leases
                    WHERE status = 'queued'
                      AND mode = 'mode_b_bridge'
                      AND requested_gpus <= :idle
                      AND (cluster_id IS NULL OR cluster_id = :cid)
                    ORDER BY (CASE WHEN cluster_id = :cid THEN 0 ELSE 1 END), created_at ASC
                    FOR UPDATE SKIP LOCKED
                    """
                ),
                {"idle": int(gpus_idle), "cid": cid},
            )
            .mappings()
            .all()
        )
        picked = None
        for r in rows:
            gf = str(r.get("gpu_model_filter") or "").strip().upper()
            if gf and gf not in cluster_gpu and cluster_gpu not in gf:
                continue
            picked = r
            break
        if picked is None:
            return None
        updated = (
            s.execute(
                text(
                    f"""
                    UPDATE fleet.au_dc_slurm_leases
                    SET status = 'leased',
                        cluster_id = :cid,
                        leased_at = now(),
                        updated_at = now()
                    WHERE lease_id = :lid
                    RETURNING {_LEASE_COLS}
                    """
                ),
                {"cid": cid, "lid": picked["lease_id"]},
            )
            .mappings()
            .one()
        )

    lease = _format_lease(dict(updated))
    run_dir = f"{work_root.rstrip('/')}/runs/{lease['run_id']}"
    sbatch_script = render_sbatch_script(
        lease["spec"] or {},
        cluster=cluster,
        run_id=lease["run_id"],
        run_dir=run_dir,
        work_root=work_root.rstrip("/"),
        num_gpus=lease["requested_gpus"],
        object_store_uri=cluster.get("object_store_uri") or "",
    )
    return {
        "lease": lease,
        "cluster": cluster,
        "run_dir": run_dir,
        "sbatch_script": sbatch_script,
    }


def report_bridge_event(
    lease_id: str,
    *,
    cluster_id: str,
    status: str,
    slurm_job_id: str | None = None,
    progress: dict[str, Any] | None = None,
    elapsed_seconds: float | None = None,
    gpu_hours: float | None = None,
    consumed_energy_joules: float | None = None,
    exit_code: str | None = None,
    error: str | None = None,
    requeue_on_preempt: bool = True,
) -> dict[str, Any]:
    """Record a Mode B bridge status/telemetry update and mirror S3 spend/impact metering."""
    if status not in LEASE_STATUSES:
        raise ValueError(f"invalid lease status {status!r}")
    cid = str(cluster_id or "").strip().lower()
    lid = str(lease_id or "").strip()

    with store.session() as s:
        existing = (
            s.execute(
                text(f"SELECT {_LEASE_COLS} FROM fleet.au_dc_slurm_leases WHERE lease_id = :lid"),
                {"lid": lid},
            )
            .mappings()
            .first()
        )
        if existing is None:
            raise LookupError(f"unknown Slurm lease {lease_id!r}")
        if existing["cluster_id"] and str(existing["cluster_id"]).lower() != cid:
            raise PermissionError(f"lease {lease_id!r} belongs to cluster {existing['cluster_id']!r}, not {cid!r}")

        prev_status = str(existing["status"])
        prev_gpu_hours = float(existing["gpu_hours"] or 0.0)
        new_gpu_hours = float(gpu_hours) if gpu_hours is not None else prev_gpu_hours
        delta_gh = max(0.0, new_gpu_hours - prev_gpu_hours)
        is_terminal = status in TERMINAL_LEASE_STATUSES

        updated = (
            s.execute(
                text(
                    f"""
                    UPDATE fleet.au_dc_slurm_leases
                    SET status = :st,
                        slurm_job_id = COALESCE(:jid, slurm_job_id),
                        progress_json = COALESCE(:prog, progress_json),
                        elapsed_seconds = COALESCE(:el, elapsed_seconds),
                        gpu_hours = :gh,
                        consumed_energy_joules = COALESCE(:ej, consumed_energy_joules),
                        exit_code = COALESCE(:ec, exit_code),
                        error = COALESCE(:err, error),
                        started_at = CASE WHEN :st = 'running' AND started_at IS NULL THEN now() ELSE started_at END,
                        ended_at = CASE WHEN :term THEN now() ELSE ended_at END,
                        updated_at = now()
                    WHERE lease_id = :lid
                    RETURNING {_LEASE_COLS}
                    """
                ),
                {
                    "lid": lid,
                    "st": status,
                    "jid": slurm_job_id,
                    "prog": json.dumps(progress) if progress is not None else None,
                    "el": float(elapsed_seconds) if elapsed_seconds is not None else None,
                    "gh": new_gpu_hours,
                    "ej": float(consumed_energy_joules) if consumed_energy_joules is not None else None,
                    "ec": exit_code,
                    "err": error[:600] if error else None,
                    "term": is_terminal,
                },
            )
            .mappings()
            .one()
        )
        if delta_gh > 0:
            s.execute(
                text(
                    "UPDATE fleet.au_dc_slurm_clusters "
                    "SET gpu_hours_month = gpu_hours_month + :gh, updated_at = now() "
                    "WHERE cluster_id = :cid"
                ),
                {"gh": delta_gh, "cid": cid},
            )

    lease = _format_lease(dict(updated))
    cluster = get_cluster(cid)
    if cluster is not None:
        inst_id = int(cluster["instance_id"])
        if status == "submitted" and prev_status != "submitted":
            _record_s3_safe(
                "hired",
                instance=inst_id,
                run_id=lease["run_id"],
                gpu=cluster["gpu_model"],
                dph=cluster["dph_usd"],
                dph_aud=cluster["dph_aud"],
                provider="au-dc",
                scheduler="slurm",
                slurm_mode="mode_b_bridge",
                slurm_job_id=lease["slurm_job_id"],
                cluster_id=cid,
                operator=cluster["operator"],
                facility=cluster["facility"],
                city=cluster["city"],
                **({"owner": lease["owner_username"]} if lease.get("owner_username") else {}),
            )
        elif status == "running" and prev_status != "running":
            _record_s3_safe(
                "at sea",
                instance=inst_id,
                run_id=lease["run_id"],
                provider="au-dc",
                scheduler="slurm",
                slurm_mode="mode_b_bridge",
                slurm_job_id=lease["slurm_job_id"],
                cluster_id=cid,
                **({"owner": lease["owner_username"]} if lease.get("owner_username") else {}),
            )
        elif is_terminal and prev_status not in TERMINAL_LEASE_STATUSES:
            _record_s3_safe(
                "released",
                instance=inst_id,
                run_id=lease["run_id"],
                gpu=cluster["gpu_model"],
                dph=cluster["dph_usd"],
                dph_aud=cluster["dph_aud"],
                gpu_hours=lease["gpu_hours"],
                consumed_energy_joules=lease["consumed_energy_joules"],
                status="home" if status == "completed" else status,
                provider="au-dc",
                scheduler="slurm",
                slurm_mode="mode_b_bridge",
                slurm_job_id=lease["slurm_job_id"],
                cluster_id=cid,
                operator=cluster["operator"],
                facility=cluster["facility"],
                city=cluster["city"],
                **({"owner": lease["owner_username"]} if lease.get("owner_username") else {}),
                **({"error": lease["error"]} if lease.get("error") else {}),
            )

    requeued_lease: dict[str, Any] | None = None
    if status == "preempted" and requeue_on_preempt and prev_status not in TERMINAL_LEASE_STATUSES and lease.get("spec"):
        requeued_lease = enqueue_bridge_run(
            lease["spec"],
            cluster_id=None,  # Allow ANY idle AU DC Slurm cluster to pick up the resumed checkpoint!
            owner=lease.get("owner_username"),
            requested_gpus=lease["requested_gpus"],
            gpu_model_filter=lease.get("gpu_model_filter"),
        )

    return {"lease": lease, "requeued_lease": requeued_lease}


def list_leases(
    *,
    cluster_id: str | None = None,
    status: str | None = None,
    run_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {"lim": max(1, min(500, int(limit or 100)))}
    if cluster_id:
        clauses.append("cluster_id = :cid")
        params["cid"] = cluster_id.strip().lower()
    if status:
        clauses.append("status = :st")
        params["st"] = status.strip().lower()
    if run_id:
        clauses.append("run_id = :rid")
        params["rid"] = run_id.strip()
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    try:
        with store.session() as s:
            rows = (
                s.execute(
                    text(f"SELECT {_LEASE_COLS} FROM fleet.au_dc_slurm_leases {where} ORDER BY created_at DESC LIMIT :lim"),
                    params,
                )
                .mappings()
                .all()
            )
        return [_format_lease(dict(r)) for r in rows]
    except Exception:  # noqa: BLE001
        return []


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
