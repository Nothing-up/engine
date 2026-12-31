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


def test_continue_leg_default_micro_batch_mhc_ddp() -> None:
    mod = _load_leg_module()
    common = {
        "leg": 2,
        "parent_run": _PARENT_RUN_ID,
        "parent_step": 4864,
        "tokens": 2_500_000_000,
        "regime": "1a",
        "context": 2048,
    }
    # Multi-card 4-stream mHC defaults to 8192 to avoid 32 GB RTX 5090 DDP compile OOM
    ddp_syn = mod.pb.build_continue_leg_spec(finalist="phaseb-synthesis", cards=2, **common)
    assert ddp_syn["optim"]["micro_batch"] == 8192
    ddp_logos = mod.pb.build_continue_leg_spec(finalist="phaseb-logos", cards=2, **common)
    assert ddp_logos["optim"]["micro_batch"] == 8192

    # Single-card mHC and multi-card non-mHC retain 16384 default at ctx<=2048
    single_syn = mod.pb.build_continue_leg_spec(finalist="phaseb-synthesis", cards=1, **common)
    assert single_syn["optim"]["micro_batch"] == 16384
    ddp_poiesis = mod.pb.build_continue_leg_spec(finalist="phaseb-poiesis", cards=2, **common)
    assert ddp_poiesis["optim"]["micro_batch"] == 16384

    # Explicit override and ctx=4096 behavior are preserved
    explicit = mod.pb.build_continue_leg_spec(finalist="phaseb-synthesis", cards=2, micro_batch=16384, **common)
    assert explicit["optim"]["micro_batch"] == 16384
    ctx4k = mod.pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=2,
        parent_run=_PARENT_RUN_ID,
        parent_step=4864,
        tokens=2_500_000_000,
        regime="1b",
        context=4096,
        cards=2,
    )
    assert "micro_batch" not in ctx4k["optim"]


def test_forward_backward_disables_oom_backoff_in_ddp(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    torch = pytest.importorskip("torch")
    from nothingup.kernel import train_helpers, train_torch
    from nothingup.kernel.step_torch import AdamW
    from nothingup.kernel.voyage_state import StepCursor, VoyageContext, VoyageResources, VoyageSpec

    seen_allow: dict[int, bool] = {}

    def _capture_backoff(_fn, **kwargs):
        seen_allow[current_ws] = bool(kwargs["allow_backoff"])
        return torch.tensor(0.0), torch.zeros(2), torch.zeros(3), {}, {}

    monkeypatch.setattr(train_helpers, "run_with_oom_backoff", _capture_backoff)

    for ws in (1, 2):
        current_ws = ws
        o = {"lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.01, "grad_clip": 1.0}
        raw_spec = {
            "seed": 7,
            "model": {"preset": "tiny", "context": 8},
            "optim": o,
            "eval": {"every_steps": 5, "evaluators": []},
            "checkpoint": {"every_steps": 5},
        }
        model = torch.nn.Linear(4, 4, bias=False)
        params = dict(model.named_parameters())
        master = {k: p.detach().float().clone() for k, p in params.items()}
        dist_ctx = SimpleNamespace(rank=0, local_rank=0, world_size=ws, is_main=True, is_distributed=ws > 1)
        vspec = VoyageSpec(
            run_id="r" * 40,
            spec=raw_spec,
            total_steps=10,
            start_step=0,
            tokeniser_id="tiny-tok",
            every_eval=5,
            grad_clip=1.0,
            o_cfg=o,
            m_cfg=raw_spec["model"],
        )
        vres = VoyageResources(
            raw_model=model,
            master=master,
            params=params,
            opt=AdamW(1e-3, (0.9, 0.95), 0.01, fused=False),
            dev=torch.device("cpu"),
            dist_ctx=dist_ctx,
            rec=MagicMock(),
            log=lambda _msg: None,
            buf=MagicMock(),
            run_state=MagicMock(),
            lr_fn=lambda _s: 1e-3,
            distributed_mod=SimpleNamespace(
                all_reduce_grads=lambda _g, _c: None,
                all_reduce_weighted_grads=lambda _g, _w, _c: None,
                all_reduce_mean=lambda t, _c: t,
                all_reduce_weighted_mean=lambda t, _w, _c: t,
                all_reduce_op=lambda t, _c, _op="mean": t,
                shard_batch=lambda x, y, _c: (x[:1], y[:1]),
                zero1_overlap_wanted=lambda: False,
            ),
            packing_mod=SimpleNamespace(
                assistant_loss_mask_vec=lambda _x, y_np, _ids: (y_np >= 2).astype(np.float32)
            ),
        )
        cursor = StepCursor(step=0, fwd=model, active_o_pass={}, base_o_pass={})
        vctx = VoyageContext(spec=vspec, resources=vres, cursor=cursor)
        unpacked = train_torch.UnpackedBatch(
            batch=SimpleNamespace(book_index=np.array([0, 1])),
            x=torch.randn(2, 4),
            y=torch.randn(2, 4),
        )
        sched = train_torch.advance_schedules(vctx, 0)
        aux = train_torch.prepare_auxiliary_batches(vctx, unpacked, 0)
        train_torch.forward_backward_microbatches(vctx, unpacked, sched, aux, 0, loss_fn=lambda *_a, **_kw: None)

    assert seen_allow == {1: True, 2: False}
