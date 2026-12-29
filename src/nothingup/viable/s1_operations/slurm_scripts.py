"""Pure Slurm parsers (`sinfo`, `squeue`, `sacct`, GRES/TRES) and sbatch/slurmrestd script renderers."""

from __future__ import annotations

import contextlib
import re
import shlex
from typing import Any

CONTAINER_RUNTIMES: tuple[str, ...] = ("pyxis", "apptainer", "singularity", "docker", "bare")
TERMINAL_LEASE_STATUSES: frozenset[str] = frozenset({"completed", "preempted", "failed", "cancelled"})
DEFAULT_CONTAINER_IMAGE = "ghcr.io/demitonapp/thorp-box:latest"
DEFAULT_REST_API_VERSION = "v0.0.41"

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
_GRES_GPU_RE = re.compile(r"gpu(?::[^:,(]+)?:(\d+)", re.IGNORECASE)
_TRES_GPU_RE = re.compile(r"gres/gpu(?:=|:[^=,]+=)(\d+)", re.IGNORECASE)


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


def _clean_single_line(value: Any, label: str = "field", *, max_len: int = 120) -> str:
    """Strip newlines/control characters from comment/display strings interpolated into shell scripts."""
    raw = str(value or "").strip()
    if any(ch in raw for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"invalid multiline {label}: {value!r}")
    return raw[:max_len]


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
    safe_rid = _clean_slurm_ident(run_id, "run_id")
    safe_cluster_id = _clean_single_line(cluster.get("cluster_id"), "cluster_id")
    safe_operator = _clean_single_line(cluster.get("operator"), "operator")
    safe_facility = _clean_single_line(cluster.get("facility"), "facility")
    safe_city = _clean_single_line(cluster.get("city"), "city")
    safe_state = _clean_single_line(cluster.get("state"), "state")
    safe_run_name = _clean_single_line(spec.get("name") or safe_rid, "run_name")
    safe_mode = _clean_single_line(cluster.get("mode"), "mode")
    safe_gpu_model = _clean_single_line(cluster.get("gpu_model") or "GPU", "gpu_model")

    return f"""#!/bin/bash
# Nothing Up · Australian Sovereign DC Slurm Scavenger Voyage
# Cluster: {safe_cluster_id} ({safe_operator} · {safe_facility}, {safe_city} {safe_state})
# Run: {safe_run_name} (run_id: {safe_rid})
# Mode: {safe_mode} · Runtime: {runtime} · Preemption GraceTime: {grace_s}s (SIGTERM -> checkpoint flush)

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

echo {shlex.quote(f"[nothingup-slurm] Starting {safe_rid} ({cards}x {safe_gpu_model})")} "on $(hostname) at $(date -u +%FT%TZ)"

{launch} &
CHILD_PID=$!
wait "$CHILD_PID"
RC=$?
echo {shlex.quote(f"[nothingup-slurm] Finished {safe_rid}")} "with exit=$RC at $(date -u +%FT%TZ)"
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
    operator = _clean_single_line(operator, "operator")
    facility = _clean_single_line(facility, "facility")
    city = _clean_single_line(city, "city")
    state = _clean_single_line(state, "state")
    node_range = _clean_single_line(node_range, "node_range")
    gpu_model = _clean_single_line(gpu_model, "gpu_model")
    nem_region = _clean_single_line(nem_region, "nem_region")
    api_url = _clean_single_line(api_url, "api_url", max_len=240)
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
