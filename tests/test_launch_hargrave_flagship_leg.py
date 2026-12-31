"""Unit tests for Charter 333m v5+ Flagship modular leg launcher & DDP safety plumbing."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nothingup.kernel import execution
from nothingup.viable import charter_catalogue

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LEG_SCRIPT = _REPO_ROOT / "scripts" / "launch_hargrave_flagship_leg.py"
_PARENT_RUN_ID = "2ef5412312eb4bed4fd30838de102f40a877ccc7"


def _load_leg_module():
    spec = importlib.util.spec_from_file_location("_test_launch_hargrave_flagship_leg", _LEG_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_execution_profile_prefers_ddp_for_inherit_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOTHINGUP_DIST_STRATEGY", raising=False)
    monkeypatch.delenv("NOTHINGUP_AUTO_DDP_MAX_PARAMS", raising=False)

    spec = {
        "seeded_from": {"run": _PARENT_RUN_ID, "step": 4864, "inherit_optimizer": True},
        "execution": {"dist_strategy": "auto"},
    }
    prof = execution.resolve_execution_profile(spec, world_size=2, total_params=384_700_000)
    assert prof.dist_strategy == "ddp"

    # Also covers total_params == 0 when inherit_optimizer is True
    assert execution.resolve_execution_profile(spec, world_size=2, total_params=0).dist_strategy == "ddp"

    # > 600M falls back to zero1 unless explicitly overridden
    assert execution.resolve_execution_profile(spec, world_size=2, total_params=700_000_000).dist_strategy == "zero1"

    # Explicit env override still wins
    monkeypatch.setenv("NOTHINGUP_DIST_STRATEGY", "zero1")
    assert execution.resolve_execution_profile(spec, world_size=2, total_params=384_700_000).dist_strategy == "zero1"

    # Explicit spec dist_strategy still wins when env is unset
    monkeypatch.delenv("NOTHINGUP_DIST_STRATEGY", raising=False)
    spec_explicit = {
        "seeded_from": {"run": _PARENT_RUN_ID, "step": 4864, "inherit_optimizer": True},
        "execution": {"dist_strategy": "zero1"},
    }
    assert execution.resolve_execution_profile(spec_explicit, world_size=2, total_params=384_700_000).dist_strategy == "zero1"


def test_build_leg_delta_keys_all_in_charter_catalogue() -> None:
    mod = _load_leg_module()
    leg_spec = mod.pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=1,
        parent_run=_PARENT_RUN_ID,
        parent_step=4864,
        tokens=2_500_000_000,
        regime="1a",
        cards=2,
        gpu="RTX 5090",
    )
    delta = mod.build_leg_delta(leg_spec, _PARENT_RUN_ID, 4864)
    catalogue_keys = {p["key"] for p in charter_catalogue.PARAMS}
    missing = sorted(set(delta.keys()) - catalogue_keys)
    assert missing == [], f"delta keys missing from charter_catalogue.PARAMS: {missing}"


def test_launch_hargrave_flagship_leg_dry_run_skip_gate() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_LEG_SCRIPT),
            "--parent-run-id",
            _PARENT_RUN_ID,
            "--dry-run",
            "--skip-gate",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["cards"] == 2
    assert data["dist_strategy"] == "ddp"
    assert data["grad_comm_dtype"] == "bf16"
    assert data["inherit_optimizer"] is True
    assert data["warmup_steps"] == 0
    assert data["version"] == 5
    assert data["arm"] == "phaseb-synthesis-leg01-1a"
