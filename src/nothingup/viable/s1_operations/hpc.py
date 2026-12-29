"""S1 National Australian Supercomputer Support: NCI Gadi (Canberra) & Pawsey Setonix (Perth).

Bridges Nothing Up's deterministic `RunSpec` and offline SQLite ship ledger (`NOTHINGUP_SHIP_LOG=1`) onto
Australia's two NCRIS Tier-1 public research supercomputers without requiring root, Docker daemons, or
live outbound internet on compute nodes:

  - **NCI Gadi (`gadi`, ANU Canberra ACT):**
      * Scheduler: **PBS Pro** (`qsub`, `qstat`, `qdel`)
      * Hardware: `dgxa100` (8x NVIDIA A100 80GB, 16 CPUs/GPU), `gpuvolta` (4x V100 32GB, 12 CPUs/GPU),
        `gpuhopper` (4x H200 141GB, 12 CPUs/GPU)
      * Constraints: **Strictly air-gapped compute nodes** (zero outbound internet inside batch jobs; external pulls
        happen on `gadi-dm.nci.org.au` / `copyq`), explicit `#PBS -l storage=scratch/<proj>+gdata/<proj>`, rootless
        Singularity (`singularity exec --nv`).
  - **Pawsey Setonix (`setonix`, CSIRO / WA Universities, Perth WA):**
      * Scheduler: **Slurm** (`sbatch`, `squeue`, `sacct`, `scancel`) on **HPE Cray EX** (1.18 PUE geothermal cooling)
      * Hardware: **AMD Instinct MI250X** (4 physical cards = **8 Graphics Compute Dies (GCDs)** per blade, 64 GB HBM2e
        per GCD, HPE Slingshot-11 interconnect) running **AMD ROCm / HIP**.
      * Constraints: Rootless Singularity (`singularity exec --rocm`), GPU account suffix (`--account=<proj>-gpu`),
        Slingshot-11 OFI/RCCL tuning (`FI_CXI_ATS=0`, `NCCL_NET_GDR_LEVEL=PHB`), and node-local `/tmp` MIOpen DB paths
        (avoiding MIOpen SQLite deadlocks on `/scratch` Lustre).

Workflow:
  1. `nothingup hpc script <spec> --target gadi|setonix --project <code_id>` — print ready-to-submit PBS/Slurm script
  2. `nothingup hpc bundle <spec> --target gadi|setonix --project <code_id> --out <dir>` — package offline bundle
     (`spec.json`, `voyage.pbs`/`voyage.slurm`, `stage_data_mover.sh`, `ship.sqlite` papers, `shard_manifest.json`,
      and optional `code.tar.zst`)
  3. `nothingup hpc fold <bundle_dir_or_ship_sqlite>` — fold completed `ship.sqlite` metrics, evaluations, and checkpoints
     back into Nothing Up's ledger & Model Passport.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from nothingup.kernel import paths
from nothingup.kernel import spec as spec_mod
from nothingup.viable.s1_operations.slurm import format_walltime as _format_walltime
from nothingup.viable.s1_operations.slurm import render_sbatch_headers

# The public CUDA image (Dockerfile.cuda): anyone can pull it, unlike the private ghcr.io/demitonapp/thorp-box. It carries
# the virtualenv but not the engine's own code, so a bundle takes the code along (`--include-code`).
DEFAULT_CUDA_SIF_URI = "docker://ghcr.io/nothing-up/nothingup-cuda:cu128"
CUDA_VENV_BIN = "/root/thorp/.venv/bin"
DEFAULT_ROCM_SIF_URI = "docker://rocm/pytorch:rocm6.2.4_ubuntu22.04_py3.10_pytorch_release_2.4.0"

# Gadi's queue rules are NCI's own (opus.nci.org.au, "Queue Limits", read 23 December 2026). `su_per_device_hour` is the
# queue's charge per CPU-hour times its CPUs per GPU; `walltime_tiers` is (up to this many CPU cores, hours), and a job
# above the last tier is refused.
HPC_TARGETS: dict[str, dict[str, Any]] = {
    "gadi": {
        "id": "gadi",
        "provider_id": "nci-gadi",
        "name": "NCI Australia · Gadi",
        "operator": "National Computational Infrastructure (ANU)",
        "city": "Acton · Canberra",
        "state": "ACT",
        "country": "AU",
        "scheduler": "pbs",
        "submit_cmd": "qsub",
        "status_cmd": "qstat -x",
        "cancel_cmd": "qdel",
        "script_filename": "voyage.pbs",
        "login_host": "gadi.nci.org.au",
        "data_mover_host": "gadi-dm.nci.org.au",
        "runtime": "cuda",
        "air_gapped_compute": True,
        "pue": 1.25,
        "cooling": "direct_liquid",
        "default_project": "iu98",
        "default_queue": "dgxa100",
        "container_uri": DEFAULT_CUDA_SIF_URI,
        "allocation_schemes": [
            "NCMAS (National Computational Merit Allocation Scheme)",
            "ANU / University Partner Shares",
            "NCI Adapter Scheme (quarterly preparatory grants)",
        ],
        "queues": {
            "dgxa100": {
                "id": "dgxa100",
                "label": "dgxa100 · NVIDIA A100 80GB (DGX A100)",
                "gpu_model": "NVIDIA A100 80GB",
                "devices_per_node": 8,
                "device_unit": "GPU",
                "cpus_per_device": 16,
                "mem_gb_per_device": 62,
                "vram_gb_per_device": 80,
                "su_per_device_hour": 72.0,  # 4.5 SU x 16
                "max_walltime_hours": 48,
                "walltime_tiers": ((128, 48), (256, 5)),
            },
            "gpuvolta": {
                "id": "gpuvolta",
                "label": "gpuvolta · NVIDIA V100-SXM2 32GB",
                "gpu_model": "NVIDIA V100 32GB",
                "devices_per_node": 4,
                "device_unit": "GPU",
                "cpus_per_device": 12,
                "mem_gb_per_device": 95,
                "vram_gb_per_device": 32,
                "su_per_device_hour": 36.0,  # 3 SU x 12
                "max_walltime_hours": 48,
                "walltime_tiers": ((96, 48), (192, 24), (960, 5)),
            },
            "gpuhopper": {
                "id": "gpuhopper",
                "label": "gpuhopper · NVIDIA H200 141GB",
                "gpu_model": "NVIDIA H200 141GB",
                "devices_per_node": 4,
                "device_unit": "GPU",
                "cpus_per_device": 12,
                "mem_gb_per_device": 120,
                "vram_gb_per_device": 141,
                "su_per_device_hour": 90.0,  # 7.5 SU x 12
                "max_walltime_hours": 48,
                "walltime_tiers": ((96, 48), (192, 24), (720, 5)),
            },
        },
    },
    "setonix": {
        "id": "setonix",
        "provider_id": "pawsey-setonix",
        "name": "Pawsey Supercomputing Centre · Setonix",
        "operator": "Pawsey (CSIRO · Curtin · UWA · ECU · Murdoch)",
        "city": "Kensington · Perth",
        "state": "WA",
        "country": "AU",
        "scheduler": "slurm",
        "submit_cmd": "sbatch",
        "status_cmd": "sacct -j",
        "cancel_cmd": "scancel",
        "script_filename": "voyage.slurm",
        "login_host": "setonix.pawsey.org.au",
        "data_mover_host": "data-mover.pawsey.org.au",
        "runtime": "rocm",
        "air_gapped_compute": False,
        "pue": 1.18,
        "cooling": "direct_liquid",
        "default_project": "pawsey1001",
        "default_queue": "gpu",
        "container_uri": DEFAULT_ROCM_SIF_URI,
        "allocation_schemes": [
            "NCMAS (National Computational Merit Allocation Scheme)",
            "Pawsey Partner Scheme (CSIRO & WA Universities)",
            "Pawsey Uptake & Preparatory Access",
        ],
        "queues": {
            "gpu": {
                "id": "gpu",
                "label": "gpu · HPE Cray EX AMD Instinct MI250X (8 GCDs / 4 cards per blade)",
                "gpu_model": "AMD Instinct MI250X (64GB HBM2e per GCD)",
                "devices_per_node": 8,
                "device_unit": "GCD (0.5 MI250X)",
                "cpus_per_device": 8,
                "mem_gb_per_device": 28,
                "vram_gb_per_device": 64,
                "su_per_device_hour": 64.0,
                "max_walltime_hours": 24,
            },
            "gpu-dev": {
                "id": "gpu-dev",
                "label": "gpu-dev · AMD Instinct MI250X Fast Debug Queue (<= 2h)",
                "gpu_model": "AMD Instinct MI250X (64GB HBM2e per GCD)",
                "devices_per_node": 8,
                "device_unit": "GCD (0.5 MI250X)",
                "cpus_per_device": 8,
                "mem_gb_per_device": 28,
                "vram_gb_per_device": 64,
                "su_per_device_hour": 64.0,
                "max_walltime_hours": 2,
            },
        },
    },
}

_SAFE_PROJECT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")

# Starter template specs by model class for instant browser/CLI script generation
STARTER_SPECS: dict[str, dict[str, Any]] = {
    "100m": {
        "name": "100m@ned-kelly-hpc",
        "ship": "ned-kelly/100m",
        "residency": "au-only",
        "cards": 2,
        "data": {"recipe": "english", "passes": 1},
        "model": {"family": "gpt", "preset": "100m", "backend": "torch"},
        "optim": {"lr": 2e-3, "batch_tokens": 131072, "weight_decay": 0.1, "grad_clip": 1.0},
        "execution": {"kernels": "auto", "dist_strategy": "auto", "grad_comm_dtype": "bf16", "sync_every": 16},
    },
    "500m": {
        "name": "500m@fred-emery-hpc",
        "ship": "fred-emery/500m",
        "residency": "au-only",
        "cards": 4,
        "data": {"recipe": "english", "passes": 1},
        "model": {
            "family": "gpt",
            "preset": "500m",
            "backend": "torch",
            "layers": 24,
            "width": 1280,
            "heads": 10,
            "kv_heads": 2,
            "head_dim": 128,
            "context": 4096,
        },
        "optim": {"lr": 4e-4, "batch_tokens": 262144, "weight_decay": 0.1, "grad_clip": 1.0},
        "execution": {"kernels": "auto", "dist_strategy": "auto", "grad_comm_dtype": "bf16", "sync_every": 16},
    },
    "1b": {
        "name": "1b@on-premise-sovereign-hpc",
        "ship": "on-premise-1b/scratch",
        "residency": "au-only",
        "scratch": True,
        "cards": 8,
        "data": {"recipe": "english", "passes": 1},
        "tokeniser": {"vocab": 49152},
        "model": {
            "family": "gpt",
            "preset": "1b",
            "backend": "torch",
            "layers": 24,
            "width": 1792,
            "heads": 14,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 3.0,
            "context": 4096,
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
        },
        "optim": {"lr": 4e-4, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 262144},
        "execution": {"kernels": "auto", "dist_strategy": "auto", "grad_comm_dtype": "bf16", "sync_every": 16},
    },
    "3b": {
        "name": "3b@cloud-sovereign-hpc",
        "ship": "cloud-3b/scratch",
        "residency": "au-only",
        "scratch": True,
        "cards": 16,
        "data": {"recipe": "english", "passes": 1},
        "tokeniser": {"vocab": 49152},
        "model": {
            "family": "gpt",
            "preset": "3b",
            "backend": "torch",
            "layers": 30,
            "width": 2560,
            "heads": 20,
            "kv_heads": 4,
            "head_dim": 128,
            "ffn_ratio": 3.0,
            "context": 4096,
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
        },
        "optim": {"lr": 3e-4, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 524288},
        "execution": {"kernels": "auto", "dist_strategy": "auto", "grad_comm_dtype": "bf16", "sync_every": 16},
    },
}


def list_targets() -> list[dict[str, Any]]:
    """Return metadata for NCI Gadi and Pawsey Setonix, including queues, SU rates, and constraints."""
    out: list[dict[str, Any]] = []
    for key in ("gadi", "setonix"):
        t = dict(HPC_TARGETS[key])
        t["queues"] = list(HPC_TARGETS[key]["queues"].values())
        out.append(t)
    return out


def normalise_target(target: str) -> str:
    raw = str(target or "").strip().lower()
    aliases = {
        "gadi": "gadi",
        "nci": "gadi",
        "nci-gadi": "gadi",
        "nci_gadi": "gadi",
        "setonix": "setonix",
        "pawsey": "setonix",
        "pawsey-setonix": "setonix",
        "pawsey_setonix": "setonix",
    }
    if raw not in aliases:
        raise ValueError(f"unknown HPC target {target!r}; choose 'gadi' (NCI Canberra) or 'setonix' (Pawsey Perth)")
    return aliases[raw]


def starter_spec_for_class(model_class: str, *, name: str | None = None, target: str = "gadi") -> dict[str, Any]:
    tkey = normalise_target(target)
    key = str(model_class or "100m").strip().lower()
    aliases = {
        "100m": "100m",
        "edge": "100m",
        "ned-kelly": "100m",
        "ned-kelly-100m": "100m",
        "500m": "500m",
        "300m": "500m",  # retired 10 December (decision 605)
        "mobile": "500m",
        "fred-emery": "500m",
        "1b": "1b",
        "on-premise": "1b",
        "on-premise-1b": "1b",
        "3b": "3b",
        "cloud": "3b",
        "cloud-3b": "3b",
    }
    cls_key = aliases.get(key, "100m")
    doc = json.loads(json.dumps(STARTER_SPECS[cls_key]))
    doc["provider"] = HPC_TARGETS[tkey]["provider_id"]
    if name and name.strip():
        doc["name"] = name.strip()[:80]
    return doc


_SAFE_SIF_PATH_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,256}$")


def _clean_sif_path(sif_path: str) -> str:
    val = str(sif_path or "").strip()
    if not val:
        return ""
    if ".." in val.split("/") or not _SAFE_SIF_PATH_RE.fullmatch(val):
        raise ValueError(f"invalid sif_path {sif_path!r}: use safe path characters only")
    return val


def _clean_project(project: str, default: str) -> str:
    val = str(project or "").strip() or default
    if not _SAFE_PROJECT.match(val):
        raise ValueError(f"invalid HPC project code {project!r}: use letters, digits, hyphens, or underscores")
    return val


def load_spec_any(spec_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(spec_or_path, dict):
        return json.loads(json.dumps(spec_or_path))
    p = Path(spec_or_path)
    if p.exists():
        return spec_mod.RunSpec.from_file(p).to_raw_dict()
    from nothingup.kernel import train_mlx as train

    return dict(train.load_spec(str(spec_or_path)))


def _max_walltime(qmeta: dict[str, Any], total_devs: int) -> int:
    """The longest walltime the queue gives a job of this size. Raises ValueError for a job larger than the queue takes."""
    tiers = qmeta.get("walltime_tiers")
    if not tiers:
        return int(qmeta["max_walltime_hours"])
    per_gpu = int(qmeta["cpus_per_device"])
    for cores, hours in tiers:
        if total_devs * per_gpu <= cores:
            return int(hours)
    raise ValueError(f"{qmeta['id']} takes at most {tiers[-1][0] // per_gpu} GPUs in one job; {total_devs} were asked for")


def _bundle_spec_arg(name: str, run_name: str) -> str:
    """What `nothingup hpc bundle` is given for this spec: a starter's class name, or the saved spec's path."""
    return next((key for key, doc in STARTER_SPECS.items() if doc["name"] == name), f"ships/specs/{run_name}.json")


def render_job_pack(
    spec: dict[str, Any],
    *,
    target: str,
    project: str = "",
    queue: str = "",
    devices: int | None = None,
    walltime_hours: float = 4.0,
    sif_path: str = "",
) -> dict[str, Any]:
    """Render ready-to-submit PBS Pro (`gadi`) or Slurm (`setonix`) batch & data-mover scripts for `spec`."""
    tkey = normalise_target(target)
    tmeta = HPC_TARGETS[tkey]
    proj = _clean_project(project, tmeta["default_project"])
    qname = str(queue or "").strip().lower() or tmeta["default_queue"]
    if qname not in tmeta["queues"]:
        valid_q = ", ".join(tmeta["queues"])
        raise ValueError(f"unknown {tmeta['name']} queue {queue!r}; choose from {valid_q}")
    qmeta = tmeta["queues"][qname]

    # Validate RunSpec and compute deterministic 40-char SHA-1 run_id
    clean_spec = json.loads(json.dumps(spec))
    clean_spec.setdefault("residency", "au-only")
    clean_spec["provider"] = tmeta["provider_id"]
    parsed = spec_mod.RunSpec.from_dict(clean_spec)
    rid = parsed.run_id
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", parsed.name).strip("-") or f"thorp-{rid[:8]}"
    short_job_name = f"thorp-{rid[:10]}"

    per_node = int(qmeta["devices_per_node"])
    req_devs = int(devices if devices is not None else (clean_spec.get("cards") or 1))
    req_devs = max(1, req_devs)
    if tkey == "setonix" and req_devs > 1 and req_devs % 2 != 0:
        # Each physical MI250X package houses 2 GCDs; odd multi-GCD counts split packages inefficiently.
        req_devs += 1
    if req_devs > per_node:
        nodes = math.ceil(req_devs / per_node)
        devs_per_node = per_node
        total_devs = nodes * per_node
    else:
        nodes = 1
        devs_per_node = req_devs
        total_devs = req_devs

    wall_str, clamped_hours = _format_walltime(walltime_hours, max_hours=_max_walltime(qmeta, total_devs))
    est_su = round(total_devs * clamped_hours * float(qmeta["su_per_device_hour"]), 1)

    clean_sif = _clean_sif_path(sif_path)
    if tkey == "gadi":
        ncpus = total_devs * int(qmeta["cpus_per_device"])
        mem_gb = total_devs * int(qmeta["mem_gb_per_device"])
        jobfs_gb = max(100, min(400, devs_per_node * 50))
        work_root = f"/scratch/{proj}/$USER/thorp"
        run_dir = f"{work_root}/runs/{rid}"
        default_sif = clean_sif or f"{work_root}/containers/thorp-box.sif"
        if nodes == 1:
            launch_block = (
                f'singularity exec --nv \\\n'
                f'  --bind "/scratch/{proj},/g/data/{proj},$PBS_JOBFS:/tmp" \\\n'
                f'  "$SIF_PATH" \\\n'
                f'  {CUDA_VENV_BIN}/torchrun --standalone --nnodes=1 --nproc_per_node={devs_per_node} \\\n'
                f'  -m nothingup.cli train "$RUN_DIR/spec.json"'
            )
        else:
            launch_block = (
                f'module load openmpi\n'
                f'MASTER_ADDR=$(head -n 1 "$PBS_NODEFILE")\n'
                f'MASTER_PORT=29500\n'
                f'pbsdsh -n 0 -- /bin/bash -lc "echo Master node: $MASTER_ADDR"\n'
                f'mpirun --map-by ppr:1:node \\\n'
                f'  singularity exec --nv \\\n'
                f'  --bind "/scratch/{proj},/g/data/{proj},$PBS_JOBFS:/tmp" \\\n'
                f'  "$SIF_PATH" \\\n'
                f'  {CUDA_VENV_BIN}/torchrun --nnodes={nodes} --nproc_per_node={devs_per_node} \\\n'
                f'  --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="{rid[:12]}" \\\n'
                f'  -m nothingup.cli train "$RUN_DIR/spec.json"'
            )

        job_script = f"""#!/bin/bash
# Nothing Up · NCI Gadi PBS Pro Voyage Script
# Run: {parsed.name} (run_id: {rid})
# Queue: {qname} ({total_devs}x {qmeta["gpu_model"]} across {nodes} node(s) · ~{est_su} SU)
# Air-gap safe: zero outbound network calls; writes offline SQLite ledger ($RUN_DIR/ship.sqlite).

#PBS -P {proj}
#PBS -q {qname}
#PBS -N {short_job_name}
#PBS -l ncpus={ncpus}
#PBS -l ngpus={total_devs}
#PBS -l mem={mem_gb}GB
#PBS -l jobfs={jobfs_gb}GB
#PBS -l walltime={wall_str}
#PBS -l storage=scratch/{proj}+gdata/{proj}
#PBS -l wd
#PBS -j oe
#PBS -o thorp-{rid[:12]}.pbs.log

set -euo pipefail

module load singularity

export WORK_ROOT="{work_root}"
export RUN_DIR="{run_dir}"
export SIF_PATH="{default_sif}"
export PYTHONPATH="$RUN_DIR/src"  # the engine's code, unpacked here by stage_data_mover.sh

# Enforce strict offline air-gapped execution on Gadi compute nodes
export NOTHINGUP_BACKEND=torch
export NOTHINGUP_SHIP_LOG=1
export NOTHINGUP_LEDGER="$RUN_DIR/ship.sqlite"
export NOTHINGUP_DATA="$WORK_ROOT/data"
export NOTHINGUP_SHIPS="$RUN_DIR/ships"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export NCCL_DEBUG=WARN

cd "$RUN_DIR"
echo "[Nothing Up · NCI Gadi] Starting {parsed.name} ({rid}) on $(hostname) at $(date -u +%FT%TZ)"

{launch_block}

echo "[Nothing Up · NCI Gadi] Finished {rid} at $(date -u +%FT%TZ). Ledger: $RUN_DIR/ship.sqlite"
"""

        stage_script = f"""#!/bin/bash
# Run this on NCI Gadi's Data-Mover node (ssh <user>@gadi-dm.nci.org.au) BEFORE submitting voyage.pbs.
# Gadi compute nodes are air-gapped; gadi-dm has outbound internet to pull the Apptainer image once.
set -euo pipefail

module load singularity

export WORK_ROOT="/scratch/{proj}/$USER/thorp"
export RUN_DIR="$WORK_ROOT/runs/{rid}"
mkdir -p "$WORK_ROOT/containers" "$WORK_ROOT/data" "$RUN_DIR"

if [ ! -f "$WORK_ROOT/containers/thorp-box.sif" ]; then
  echo "[gadi-dm] Pulling Nothing Up CUDA container into $WORK_ROOT/containers/thorp-box.sif ..."
  singularity pull "$WORK_ROOT/containers/thorp-box.sif" {tmeta["container_uri"]}
fi

# Stop here, before a job is queued and charged, if this account cannot run the image's Python.
if ! singularity exec "$WORK_ROOT/containers/thorp-box.sif" {CUDA_VENV_BIN}/python --version; then
  echo "[gadi-dm] The container's Python ({CUDA_VENV_BIN}) cannot be read without root. Do not submit; tell Nothing Up." >&2
  exit 1
fi

if [ -f "./code.tar.zst" ]; then
  echo "[gadi-dm] Unpacking Nothing Up source tree into $RUN_DIR ..."
  zstd -dc ./code.tar.zst | tar -xf - -C "$RUN_DIR"
fi

cp -f ./spec.json "$RUN_DIR/spec.json"
[ -f ./voyage.pbs ] && cp -f ./voyage.pbs "$RUN_DIR/voyage.pbs"
[ -f ./ship.sqlite ] && [ ! -f "$RUN_DIR/ship.sqlite" ] && cp -f ./ship.sqlite "$RUN_DIR/ship.sqlite"

echo "[gadi-dm] Staged {parsed.name} ({rid}). Submit from gadi.nci.org.au:"
echo "  cd $RUN_DIR && qsub voyage.pbs"
"""
    else:
        # Pawsey Setonix (HPE Cray EX · Slurm · AMD Instinct MI250X ROCm · HPE Slingshot-11)
        gpu_account = proj if proj.endswith("-gpu") else f"{proj}-gpu"
        base_proj = proj[:-4] if proj.endswith("-gpu") else proj
        sbatch_block = render_sbatch_headers(
            account=gpu_account,
            partition=qname,
            job_name=short_job_name,
            nodes=nodes,
            ntasks=total_devs,
            ntasks_per_node=devs_per_node,
            gpus_per_node=devs_per_node,
            cpus_per_task=int(qmeta["cpus_per_device"]),
            exclusive=devs_per_node == per_node,
            mem_gb=None if devs_per_node == per_node else devs_per_node * int(qmeta["mem_gb_per_device"]),
            time=wall_str,
            output=f"thorp-{rid[:12]}-%j.slurm.log",
        )
        work_root = f"/scratch/{base_proj}/$USER/thorp"
        run_dir = f"{work_root}/runs/{rid}"
        default_sif = clean_sif or f"{work_root}/containers/thorp-rocm.sif"

        job_script = f"""#!/bin/bash -l
# Nothing Up · Pawsey Setonix HPE Cray EX Slurm Voyage Script (AMD Instinct MI250X · ROCm)
# Run: {parsed.name} (run_id: {rid})
# Partition: {qname} ({total_devs} MI250X GCDs = {total_devs / 2:.1f} physical MI250X cards across {nodes} node(s) · ~{est_su} SU)

{sbatch_block}

set -euo pipefail

module load singularity/4.1.0-slurm || module load singularity

export WORK_ROOT="{work_root}"
export RUN_DIR="{run_dir}"
export SIF_PATH="{default_sif}"

# HPE Slingshot-11 interconnect & AMD ROCm MI250X (gfx90a) tuning
export MPICH_GPU_SUPPORT_ENABLED=1
export NCCL_NET_GDR_LEVEL=PHB
export FI_CXI_ATS=0
export HSA_FORCE_FINE_GRAIN_PCIE=1

# Critical Setonix Lustre fix: place MIOpen kernel DB & cache in node-local /tmp (never on /scratch Lustre!)
export MIOPEN_USER_DB_PATH="/tmp/miopen-${{USER}}-${{SLURM_JOB_ID}}"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${{USER}}-${{SLURM_JOB_ID}}"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"

# Nothing Up deterministic torch + ROCm SDPA execution & offline SQLite ship log
export NOTHINGUP_BACKEND=torch
export NOTHINGUP_SHIP_LOG=1
export NOTHINGUP_LEDGER="$RUN_DIR/ship.sqlite"
export NOTHINGUP_DATA="$WORK_ROOT/data"
export NOTHINGUP_SHIPS="$RUN_DIR/ships"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

cd "$RUN_DIR"
echo "[Nothing Up · Pawsey Setonix] Starting {parsed.name} ({rid}) across {total_devs} MI250X GCDs (master=$MASTER_ADDR)"

srun -N {nodes} -n {total_devs} --ntasks-per-node={devs_per_node} \\
  --cpus-per-task={int(qmeta["cpus_per_device"])} --gpus-per-task=1 --gpu-bind=closest \\
  singularity exec --rocm \\
  --bind "/scratch/{base_proj}:/scratch/{base_proj},/tmp:/tmp" \\
  "$SIF_PATH" \\
  bash -lc 'PYTHONPATH="$RUN_DIR/src:${{PYTHONPATH:-}}" python3 -m nothingup.cli train "$RUN_DIR/spec.json"'

echo "[Nothing Up · Pawsey Setonix] Finished {rid} at $(date -u +%FT%TZ). Ledger: $RUN_DIR/ship.sqlite"
"""

        stage_script = f"""#!/bin/bash
# Run this on Pawsey Setonix login / data-mover node (ssh <user>@setonix.pawsey.org.au) before sbatch.
set -euo pipefail

module load singularity/4.1.0-slurm || module load singularity

export WORK_ROOT="/scratch/{base_proj}/$USER/thorp"
export RUN_DIR="$WORK_ROOT/runs/{rid}"
mkdir -p "$WORK_ROOT/containers" "$WORK_ROOT/data" "$RUN_DIR"

if [ ! -f "$WORK_ROOT/containers/thorp-rocm.sif" ]; then
  echo "[setonix] Pulling ROCm PyTorch Singularity image into $WORK_ROOT/containers/thorp-rocm.sif ..."
  singularity pull "$WORK_ROOT/containers/thorp-rocm.sif" {tmeta["container_uri"]}
fi

if [ -f "./code.tar.zst" ]; then
  echo "[setonix] Unpacking Nothing Up source tree into $RUN_DIR ..."
  zstd -dc ./code.tar.zst | tar -xf - -C "$RUN_DIR"
fi

cp -f ./spec.json "$RUN_DIR/spec.json"
[ -f ./voyage.slurm ] && cp -f ./voyage.slurm "$RUN_DIR/voyage.slurm"
[ -f ./ship.sqlite ] && [ ! -f "$RUN_DIR/ship.sqlite" ] && cp -f ./ship.sqlite "$RUN_DIR/ship.sqlite"

echo "[setonix] Staged {parsed.name} ({rid}). Submit with:"
echo "  cd $RUN_DIR && sbatch voyage.slurm"
"""

    submit_host = tmeta["login_host"]
    dm_host = tmeta["data_mover_host"]
    script_file = tmeta["script_filename"]
    sub_cmd = tmeta["submit_cmd"]
    readme_md = f"""# Nothing Up · {tmeta["name"]} HPC Voyage Bundle

- **Voyage:** `{parsed.name}` (`run_id`: `{rid}`)
- **Target:** {tmeta["name"]} ({tmeta["city"]}, {tmeta["state"]})
- **Queue / Partition:** `{qname}` ({total_devs} × {qmeta["device_unit"]} · {qmeta["gpu_model"]})
- **Nodes & Walltime:** {nodes} node(s) · `{wall_str}` (~`{est_su}` Service Units)
- **Runtime:** `{tmeta["runtime"].upper()}` · Rootless Singularity/Apptainer · Offline SQLite Ship Log (`NOTHINGUP_SHIP_LOG=1`)

## 1. Upload & Stage on `{dm_host}`

```bash
rsync -avP ./ <your_username>@{dm_host}:~/thorp-stage-{rid[:10]}/
ssh <your_username>@{dm_host} "cd ~/thorp-stage-{rid[:10]} && bash stage_data_mover.sh"
```

## 2. Submit Batch Voyage on `{submit_host}`

```bash
ssh <your_username>@{submit_host} "cd {run_dir} && {sub_cmd} {script_file}"
```

## 3. Bring `ship.sqlite` & Checkpoints Home into Nothing Up

Once `{script_file}` finishes, copy `ship.sqlite` (and `data/checkpoints/{rid}`) back and fold into your local ledger:

```bash
mkdir -p ./home-{rid[:10]}/checkpoints
rsync -avP <your_username>@{dm_host}:{run_dir}/ship.sqlite ./home-{rid[:10]}/ship.sqlite
rsync -avP <your_username>@{dm_host}:{work_root}/data/checkpoints/{rid}/ ./home-{rid[:10]}/checkpoints/{rid}/
nothingup hpc fold ./home-{rid[:10]} --run-id {rid}
```
"""

    return {
        "target": tkey,
        "target_name": tmeta["name"],
        "provider_id": tmeta["provider_id"],
        "scheduler": tmeta["scheduler"],
        "runtime": tmeta["runtime"],
        "air_gapped_compute": bool(tmeta["air_gapped_compute"]),
        "project": proj,
        "queue": qname,
        "gpu_model": qmeta["gpu_model"],
        "device_unit": qmeta["device_unit"],
        "nodes": nodes,
        "devices_per_node": devs_per_node,
        "total_devices": total_devs,
        "walltime": wall_str,
        "walltime_hours": clamped_hours,
        "estimated_su": est_su,
        "run_id": rid,
        "run_name": run_name,
        "script_filename": script_file,
        "job_script": job_script,
        "stage_filename": "stage_data_mover.sh",
        "stage_script": stage_script,
        "readme_md": readme_md,
        "spec": clean_spec,
        "cli_bundle_cmd": (
            f"nothingup hpc bundle {_bundle_spec_arg(parsed.name, run_name)} --target {tkey} "
            f"--project {proj} --queue {qname} --devices {total_devs} --hours {clamped_hours:g} --include-code --out ./hpc-{rid[:10]}"
        ),
        "cli_fold_cmd": f"nothingup hpc fold ./home-{rid[:10]} --run-id {rid}",
    }


def _seed_offline_papers(dst_sqlite: Path, spec: dict[str, Any], rid: str) -> list[str]:
    """Create a self-contained SQLite ship ledger (`ship.sqlite`) seeded with `s2.papers` (or offline fallback)."""
    from nothingup.viable.ledger import connect
    from nothingup.viable.s2_coordination import charter as s2

    try:
        return s2.papers(dst_sqlite, spec, rid)
    except Exception:  # noqa: BLE001 - DB offline or fresh environment: initialize valid standalone SQLite ledger
        if dst_sqlite.exists():
            dst_sqlite.unlink()
        con = connect(dst_sqlite)
        con.execute(
            "INSERT OR REPLACE INTO runs (run_id, name, ship, spec_json, status) VALUES (?, ?, ?, ?, ?)",
            (rid, spec.get("name") or rid[:12], spec.get("ship"), spec_mod.canonical(spec), "chartered"),
        )
        con.commit()
        con.close()
        return [rid]


def _resolve_shard_manifest(spec: dict[str, Any], rid: str) -> dict[str, Any]:
    """Best-effort resolution of local shard / Library files needed by `spec` on air-gapped HPC storage."""
    files: list[str] = []
    note = "resolved from local data_dir"
    try:
        from nothingup.kernel import train_mlx as train
        from nothingup.viable.s1_operations import cargo

        prep = train.prepare(spec)
        files = sorted(set(cargo.bucket_files(spec, prep)))
    except Exception as exc:  # noqa: BLE001
        note = f"shard list deferred until local prepare ({type(exc).__name__}: {exc})"
    return {
        "run_id": rid,
        "name": spec.get("name"),
        "data_files": files,
        "data_file_count": len(files),
        "note": note,
    }


def export_bundle(
    spec_or_path: dict[str, Any] | str | Path,
    out_dir: str | Path,
    *,
    target: str,
    project: str = "",
    queue: str = "",
    devices: int | None = None,
    walltime_hours: float = 4.0,
    sif_path: str = "",
    include_code: bool = False,
    archive: bool = False,
) -> dict[str, Any]:
    """Write a complete offline HPC voyage directory (and optional `.tar.zst`) for NCI Gadi or Pawsey Setonix."""
    raw_spec = load_spec_any(spec_or_path)
    pack = render_job_pack(
        raw_spec,
        target=target,
        project=project,
        queue=queue,
        devices=devices,
        walltime_hours=walltime_hours,
        sif_path=sif_path,
    )
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    spec_file = out / "spec.json"
    spec_file.write_text(json.dumps(pack["spec"], indent=2, sort_keys=True) + "\n", encoding="utf-8")

    job_file = out / pack["script_filename"]
    job_file.write_text(pack["job_script"], encoding="utf-8")
    job_file.chmod(0o755)

    stage_file = out / pack["stage_filename"]
    stage_file.write_text(pack["stage_script"], encoding="utf-8")
    stage_file.chmod(0o755)

    readme_file = out / "README-HPC.md"
    readme_file.write_text(pack["readme_md"], encoding="utf-8")

    sqlite_file = out / "ship.sqlite"
    carried_runs = _seed_offline_papers(sqlite_file, pack["spec"], pack["run_id"])

    manifest = {
        **{k: v for k, v in pack.items() if k not in ("job_script", "stage_script", "readme_md")},
        "carried_paper_runs": carried_runs,
        "shards": _resolve_shard_manifest(pack["spec"], pack["run_id"]),
    }

    code_archive: Path | None = None
    if include_code:
        from nothingup.viable.s1_operations import cargo

        rels = cargo.code_carried()
        if rels:
            code_archive = out / "code.tar.zst"
            tar_proc = subprocess.Popen(
                [*cargo.TAR, "-cf", "-", "-C", str(paths.ROOT), *rels],
                stdout=subprocess.PIPE,
            )
            with code_archive.open("wb") as fh:
                subprocess.run(["zstd", "-T0", "-3", "-q"], stdin=tar_proc.stdout, stdout=fh, check=True)
            if tar_proc.stdout:
                tar_proc.stdout.close()
            tar_proc.wait()
            manifest["code_archive"] = str(code_archive.name)

    manifest_file = out / "hpc_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bundle_tar: Path | None = None
    if archive:
        from nothingup.viable.s1_operations import cargo

        bundle_tar = out.with_suffix(".tar.zst")
        tar_proc = subprocess.Popen(
            [*cargo.TAR, "-cf", "-", "-C", str(out.parent), out.name],
            stdout=subprocess.PIPE,
        )
        with bundle_tar.open("wb") as fh:
            subprocess.run(["zstd", "-T0", "-3", "-q"], stdin=tar_proc.stdout, stdout=fh, check=True)
        if tar_proc.stdout:
            tar_proc.stdout.close()
        tar_proc.wait()

    return {
        "out_dir": str(out),
        "archive_path": str(bundle_tar) if bundle_tar else None,
        "run_id": pack["run_id"],
        "target": pack["target"],
        "script_path": str(job_file),
        "stage_path": str(stage_file),
        "sqlite_path": str(sqlite_file),
        "manifest_path": str(manifest_file),
        "estimated_su": pack["estimated_su"],
    }


def fold_home(
    bundle_or_sqlite: str | Path,
    *,
    run_id: str | None = None,
    leg_start: int = 0,
    dest_ledger: Any = None,
) -> dict[str, Any]:
    """Import a completed Gadi/Setonix `ship.sqlite` ledger (and any `checkpoints/` tree) back into Nothing Up."""
    import sqlite3

    from nothingup.viable.s2_coordination import charter as s2

    p = Path(bundle_or_sqlite).resolve()
    if p.is_dir():
        sqlite_path = p / "ship.sqlite"
        if not sqlite_path.exists():
            sqlite_path = p / "ledger.sqlite"
        ckpt_root = p / "checkpoints"
    else:
        sqlite_path = p
        ckpt_root = p.parent / "checkpoints"

    if not sqlite_path.exists():
        raise FileNotFoundError(f"no ship.sqlite found at {sqlite_path}")

    rid = (run_id or "").strip()
    if not rid:
        con = sqlite3.connect(str(sqlite_path))
        try:
            rows = con.execute("SELECT run_id FROM runs ORDER BY rowid ASC").fetchall()
            if not rows:
                raise ValueError(f"{sqlite_path} contains no rows in `runs`")
            rid = str(rows[0][0])
        finally:
            con.close()

    counts = s2.bring_home(sqlite_path, rid, leg_start, rec=dest_ledger)

    copied_ckpts: list[str] = []
    src_ckpt_dir = ckpt_root / rid if (ckpt_root / rid).is_dir() else (ckpt_root if ckpt_root.is_dir() else None)
    if src_ckpt_dir is not None:
        dst_ckpt_dir = paths.data_dir() / "checkpoints" / rid
        for item in sorted(src_ckpt_dir.iterdir()):
            if item.is_dir() and item.name.startswith("step-"):
                target_step = dst_ckpt_dir / item.name
                target_step.parent.mkdir(parents=True, exist_ok=True)
                if not target_step.exists():
                    shutil.copytree(item, target_step)
                    copied_ckpts.append(item.name)

    return {
        "run_id": rid,
        "sqlite_path": str(sqlite_path),
        "folded": counts,
        "copied_checkpoints": copied_ckpts,
    }


def submit_via_ssh(
    remote_run_dir: str,
    *,
    target: str,
    ssh_user: str,
    host: str = "",
    ssh_port: int = 22,
    key_file: str | None = None,
) -> dict[str, Any]:
    """Submit an already-staged `voyage.pbs` (`qsub`) or `voyage.slurm` (`sbatch`) over SSH (`Box`)."""
    from nothingup.viable.s1_operations.box import Box

    tkey = normalise_target(target)
    tmeta = HPC_TARGETS[tkey]
    login_host = host.strip() or tmeta["login_host"]
    box = Box(login_host, ssh_port, key_file=key_file, user=ssh_user)
    cmd = f"cd {shlex.quote(remote_run_dir)} && {tmeta['submit_cmd']} {tmeta['script_filename']}"
    res = box.sh(cmd, timeout=60)
    out = (res.stdout or "").strip()
    # Slurm outputs 'Submitted batch job 12345678'; PBS Pro outputs '12345678.gadi-pbs'
    job_id = out.split()[-1] if out else ""
    return {
        "target": tkey,
        "host": login_host,
        "scheduler": tmeta["scheduler"],
        "job_id": job_id,
        "raw_output": out,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="nothingup hpc",
        description="NCI Gadi (PBS Pro) & Pawsey Setonix (Slurm / AMD MI250X ROCm) supercomputer bundler & fold-home tool",
    )
    sub = p.add_subparsers(dest="action", required=True)

    sub.add_parser("targets", help="list NCI Gadi & Pawsey Setonix queues, GPU/GCD specs, and SU charge rates")

    sp_script = sub.add_parser("script", help="print a ready-to-submit voyage.pbs (Gadi) or voyage.slurm (Setonix)")
    sp_script.add_argument("spec", help="spec file path (.json/.yaml) or starter class (100m, 500m, 1b, 3b)")
    sp_script.add_argument("--target", required=True, help="gadi (NCI Canberra) or setonix (Pawsey Perth)")
    sp_script.add_argument("--project", default="", help="NCI project code (e.g. iu98) or Pawsey project (e.g. pawsey1001)")
    sp_script.add_argument("--queue", default="", help="Gadi queue (dgxa100, gpuvolta, gpuhopper) or Setonix partition (gpu, gpu-dev)")
    sp_script.add_argument("--devices", type=int, default=None, help="GPUs (Gadi) or MI250X GCDs (Setonix)")
    sp_script.add_argument("--hours", type=float, default=4.0, help="walltime in hours (default: 4.0)")
    sp_script.add_argument("--sif", default="", help="override path to Singularity .sif container on /scratch")

    sp_bundle = sub.add_parser("bundle", help="export a self-contained offline HPC bundle directory")
    sp_bundle.add_argument("spec", help="spec file path (.json/.yaml) or starter class (100m, 500m, 1b, 3b)")
    sp_bundle.add_argument("--target", required=True, help="gadi or setonix")
    sp_bundle.add_argument("--out", required=True, help="output bundle directory")
    sp_bundle.add_argument("--project", default="", help="NCI or Pawsey project code")
    sp_bundle.add_argument("--queue", default="", help="queue / partition name")
    sp_bundle.add_argument("--devices", type=int, default=None, help="GPUs (Gadi) or MI250X GCDs (Setonix)")
    sp_bundle.add_argument("--hours", type=float, default=4.0, help="walltime in hours")
    sp_bundle.add_argument("--sif", default="", help="override Singularity .sif path")
    sp_bundle.add_argument("--include-code", action="store_true", help="pack the engine's code (src/) into code.tar.zst")
    sp_bundle.add_argument("--archive", action="store_true", help="also write <out>.tar.zst archive")

    sp_fold = sub.add_parser("fold", help="fold a completed ship.sqlite (and checkpoints/) from Gadi/Setonix into the ledger")
    sp_fold.add_argument("path", help="bundle directory or path to ship.sqlite")
    sp_fold.add_argument("--run-id", default="", help="explicit 40-char run_id (auto-detected from ship.sqlite if omitted)")

    args = p.parse_args(argv)
    if args.action == "targets":
        for t in list_targets():
            air = "air-gapped compute nodes" if t["air_gapped_compute"] else "Slingshot-11 + controlled egress"
            print(f"{t['name']} ({t['id']}) — {t['scheduler'].upper()} · {t['runtime'].upper()} · PUE {t['pue']} · {air}")
            for q in t["queues"]:
                print(
                    f"  {q['id']:<12} {q['gpu_model']:<40} {q['devices_per_node']} {q['device_unit']}/node  "
                    f"{q['su_per_device_hour']:g} SU/{q['device_unit'].split()[0]}-h"
                )
        return 0

    if args.action in ("script", "bundle"):
        if args.spec.strip().lower() in ("100m", "70m", "500m", "300m", "1b", "3b", "edge", "mobile", "on-premise", "cloud"):
            spec_doc = starter_spec_for_class(args.spec, target=args.target)
        else:
            spec_doc = load_spec_any(args.spec)
        if args.action == "script":
            pack = render_job_pack(
                spec_doc,
                target=args.target,
                project=args.project,
                queue=args.queue,
                devices=args.devices,
                walltime_hours=args.hours,
                sif_path=args.sif,
            )
            sys.stdout.write(pack["job_script"])
            return 0
        res = export_bundle(
            spec_doc,
            args.out,
            target=args.target,
            project=args.project,
            queue=args.queue,
            devices=args.devices,
            walltime_hours=args.hours,
            sif_path=args.sif,
            include_code=args.include_code,
            archive=args.archive,
        )
        print(f"exported {res['target']} bundle ({res['run_id'][:12]}, ~{res['estimated_su']} SU) -> {res['out_dir']}")
        if res["archive_path"]:
            print(f"archive: {res['archive_path']}")
        return 0

    if args.action == "fold":
        with contextlib.suppress(FileNotFoundError):
            res = fold_home(args.path, run_id=args.run_id or None)
            print(
                f"folded {res['run_id'][:12]} from {res['sqlite_path']}: {res['folded']}"
                + (f" (+{len(res['copied_checkpoints'])} checkpoints)" if res["copied_checkpoints"] else "")
            )
            return 0
        print(f"nothingup hpc fold: could not find {args.path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
