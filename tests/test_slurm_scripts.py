"""Pure unit tests for Slurm parsers and sbatch/slurmrestd renderers (`slurm_scripts.py`)."""

from __future__ import annotations

from nothingup.viable.s1_operations.slurm_scripts import (
    build_slurmrestd_submit_payload,
    format_walltime,
    parse_gres_gpu_count,
    parse_sacct_output,
    parse_sinfo_output,
    parse_squeue_state,
    parse_tres_gpu_count,
    render_sbatch_headers,
    render_sbatch_script,
)


def test_gres_and_tres_gpu_parsers() -> None:
    assert parse_gres_gpu_count("gpu:h100:8(S:0-1)") == 8
    assert parse_gres_gpu_count("gpu:4") == 4
    assert parse_gres_gpu_count("(null)") == 0
    assert parse_tres_gpu_count("cpu=64,mem=512G,gres/gpu:h100=4") == 4
    assert parse_tres_gpu_count("cpu=32,gres/gpu=2") == 2
    assert parse_tres_gpu_count("") == 0


def test_sinfo_and_squeue_and_sacct_parsers() -> None:
    sinfo = "node01|idle|gpu:h100:8|gpu:h100:0\nnode02|mix|gpu:h100:8|gpu:h100:2\n"
    parsed = parse_sinfo_output(sinfo)
    assert parsed["gpus_total"] == 16
    assert parsed["gpus_idle"] == 14
    assert parsed["gpus_allocated"] == 2

    state, reason = parse_squeue_state("RUNNING|None\n")
    assert state == "RUNNING"
    assert reason == "None"

    sacct = "12345|COMPLETED|0:0|5400|cpu=16,gres/gpu=2|1000\n"
    row = parse_sacct_output(sacct)
    assert row is not None
    assert row["state"] == "completed"
    assert row["exit_code"] == "0:0"
    assert row["exit_status"] == 0
    assert row["elapsed_seconds"] == 5400.0


def test_walltime_and_sbatch_headers_and_submit_payload() -> None:
    wall, clamped = format_walltime(2.5, max_hours=12.0)
    assert wall == "02:30:00"
    assert clamped == 2.5

    hdr = render_sbatch_headers(
        job_name="ed70",
        partition="idle-gpu",
        account="nothingup",
        time="02:30:00",
        output="/tmp/slurm-%j.out",
        gres="gpu:2",
        signal_grace_s=90,
    )
    assert "#SBATCH --gres=gpu:2" in hdr
    assert "#SBATCH --signal=B:TERM@90" in hdr

    cluster = {
        "cluster_id": "au-mel-01",
        "operator": "ResetData",
        "facility": "MEL1",
        "city": "Melbourne",
        "state": "VIC",
        "mode": "mode_b_bridge",
        "partition": "nothingup-idle",
        "account": "nothingup",
        "container_runtime": "bare",
        "gpu_model": "H100",
        "grace_time_s": 90,
        "max_walltime_hours": 12.0,
    }
    script = render_sbatch_script(
        {"name": "70m-test", "cards": 2},
        cluster=cluster,
        run_id="abcdef123456",
        run_dir="/scratch/nothingup/runs/abcdef123456",
        work_root="/scratch/nothingup",
    )
    assert "#SBATCH --partition=nothingup-idle" in script
    assert "#SBATCH --gres=gpu:2" in script

    payload = build_slurmrestd_submit_payload(
        {"name": "70m-test", "cards": 2},
        cluster=cluster,
        run_id="abcdef123456",
        run_dir="/scratch/nothingup/runs/abcdef123456",
        work_root="/scratch/nothingup",
    )
    assert payload["job"]["partition"] == "nothingup-idle"
    assert payload["script"].startswith("#!/bin/bash")
