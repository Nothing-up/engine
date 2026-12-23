"""The NCI Gadi scripts match NCI's queue limits and start the command the engine really has."""

from __future__ import annotations

import subprocess
import sys

import pytest

from nothingup.cli import build_parser
from nothingup.viable.s1_operations import hpc


def _pack(cls: str = "1b", **kw):
    return hpc.render_job_pack(hpc.starter_spec_for_class(cls), target="gadi", project="ab12", **kw)


@pytest.mark.parametrize(
    ("queue", "devices", "ncpus", "su_per_hour"),
    [("dgxa100", 1, 16, 72), ("dgxa100", 3, 48, 216), ("dgxa100", 8, 128, 576), ("gpuvolta", 4, 48, 144), ("gpuhopper", 4, 48, 360)],
)
def test_cpus_and_charge_follow_the_queue(queue: str, devices: int, ncpus: int, su_per_hour: int) -> None:
    pack = _pack(queue=queue, devices=devices, walltime_hours=2)
    assert f"#PBS -l ncpus={ncpus}\n" in pack["job_script"] and f"#PBS -l ngpus={devices}\n" in pack["job_script"]
    assert pack["estimated_su"] == su_per_hour * 2


@pytest.mark.parametrize(
    ("queue", "devices", "longest"),
    [("dgxa100", 8, 48), ("dgxa100", 16, 5), ("gpuvolta", 16, 24), ("gpuhopper", 8, 48), ("gpuhopper", 60, 5)],
)
def test_walltime_is_held_to_the_limit_for_the_job_size(queue: str, devices: int, longest: int) -> None:
    assert _pack(queue=queue, devices=devices, walltime_hours=100)["walltime_hours"] == longest


def test_a_job_larger_than_the_queue_is_refused() -> None:
    with pytest.raises(ValueError, match="at most 16 GPUs"):
        _pack(queue="dgxa100", devices=24)


@pytest.mark.parametrize("devices", [2, 16])
def test_scripts_are_valid_bash_and_use_the_current_command(devices: int) -> None:
    pack = _pack(devices=devices)
    assert '-m nothingup.cli train "$RUN_DIR/spec.json"' in pack["job_script"]
    assert "thorp run" not in pack["job_script"]
    assert "ghcr.io/nothing-up/nothingup-cuda" in pack["stage_script"]
    if sys.platform == "win32":
        return  # no usable bash there, and the scripts only ever run on Gadi's Linux
    for script in (pack["job_script"], pack["stage_script"]):
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


@pytest.mark.parametrize("cls", ["100m", "500m", "1b", "3b"])
def test_the_printed_bundle_command_parses(cls: str) -> None:
    words = _pack(cls)["cli_bundle_cmd"].split()
    assert words[:4] == ["nothingup", "hpc", "bundle", cls] and "--include-code" in words
    args = build_parser().parse_args(words[1:])
    assert args.rest == words[2:]
