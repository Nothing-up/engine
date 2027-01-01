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
    assert delta["execution.grad_overlap"] == "off"
    assert delta["execution.selective_ckpt"] == "cheap_ops"
    assert delta["execution.ema_device"] == "cpu"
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
    assert data["max_usd_per_hr"] == 1.1
    assert data["dist_strategy"] == "ddp"
    assert data["grad_comm_dtype"] == "bf16"
    assert data["grad_overlap"] == "off"
    assert data["selective_ckpt"] == "cheap_ops"
    assert data["compile_mode"] == "max-autotune-no-cudagraphs"
    assert data["micro_batch"] == 16384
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
    # Multi-card 4-stream mHC restores cheap_ops + grad_overlap=off + ema_device=cpu + 16384 micro_batch
    ddp_syn = mod.pb.build_continue_leg_spec(finalist="phaseb-synthesis", cards=2, **common)
    assert ddp_syn["optim"]["micro_batch"] == 16384
    assert ddp_syn["execution"]["selective_ckpt"] == "cheap_ops"
    assert ddp_syn["execution"]["grad_overlap"] == "off"
    assert ddp_syn["execution"]["ema_device"] == "cpu"
    ddp_logos = mod.pb.build_continue_leg_spec(finalist="phaseb-logos", cards=2, **common)
    assert ddp_logos["optim"]["micro_batch"] == 16384
    assert ddp_logos["execution"]["selective_ckpt"] == "cheap_ops"
    assert ddp_logos["execution"]["grad_overlap"] == "off"
    assert ddp_logos["execution"]["ema_device"] == "cpu"

    # Explicit ffn_only/off on multi-card mHC keeps the 8192 OOM safety guard
    ddp_syn_ffn = mod.pb.build_continue_leg_spec(
        finalist="phaseb-synthesis", cards=2, selective_ckpt="ffn_only", **common
    )
    assert ddp_syn_ffn["execution"]["selective_ckpt"] == "ffn_only"
    assert ddp_syn_ffn["optim"]["micro_batch"] == 8192
    ddp_syn_off = mod.pb.build_continue_leg_spec(
        finalist="phaseb-synthesis", cards=2, selective_ckpt="off", **common
    )
    assert ddp_syn_off["optim"]["micro_batch"] == 8192

    # Single-card mHC and multi-card non-mHC retain 16384 default at ctx<=2048
    single_syn = mod.pb.build_continue_leg_spec(finalist="phaseb-synthesis", cards=1, **common)
    assert single_syn["optim"]["micro_batch"] == 16384
    assert single_syn["execution"]["selective_ckpt"] == "cheap_ops"
    assert "grad_overlap" not in single_syn["execution"]
    assert single_syn["execution"]["ema_device"] == "cpu"
    ddp_poiesis = mod.pb.build_continue_leg_spec(finalist="phaseb-poiesis", cards=2, **common)
    assert ddp_poiesis["optim"]["micro_batch"] == 16384
    assert ddp_poiesis["execution"]["selective_ckpt"] == "ffn_only"
    assert ddp_poiesis["execution"]["grad_overlap"] == "off"
    assert ddp_poiesis["execution"]["ema_device"] == "cpu"

    # Explicit overrides and ctx=4096 behavior are preserved
    explicit = mod.pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        cards=2,
        micro_batch=8192,
        grad_overlap="on",
        **common,
    )
    assert explicit["optim"]["micro_batch"] == 8192
    assert explicit["execution"]["grad_overlap"] == "on"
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
    assert ctx4k["optim"]["micro_batch"] == 8192
    assert mod._arm_key("phaseb-synthesis", 2, "1a", "mb8k") == "phaseb-synthesis-leg02-1a-mb8k"


def test_grad_overlap_spec_profile_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    from nothingup.kernel.spec import ExecutionSpec

    monkeypatch.delenv("NOTHINGUP_GRAD_OVERLAP", raising=False)
    # Schema default is "auto" and valid values are "auto", "on", "off"
    assert ExecutionSpec().grad_overlap == "auto"
    assert ExecutionSpec(grad_overlap="on").grad_overlap == "on"
    assert ExecutionSpec(grad_overlap="off").grad_overlap == "off"

    # resolve_execution_profile + to_machine_artifact
    prof_auto = execution.resolve_execution_profile({"execution": {}})
    assert prof_auto.grad_overlap == "auto"
    assert prof_auto.to_machine_artifact()["grad_overlap"] == "auto"

    prof_off = execution.resolve_execution_profile({"execution": {"grad_overlap": "off"}})
    assert prof_off.grad_overlap == "off"
    assert prof_off.to_machine_artifact()["grad_overlap"] == "off"

    prof_on = execution.resolve_execution_profile({"execution": {"grad_overlap": "on"}})
    assert prof_on.grad_overlap == "on"
    assert prof_on.to_machine_artifact()["grad_overlap"] == "on"

    # Env override wins over spec
    monkeypatch.setenv("NOTHINGUP_GRAD_OVERLAP", "1")
    assert execution.resolve_execution_profile({"execution": {"grad_overlap": "off"}}).grad_overlap == "on"
    monkeypatch.setenv("NOTHINGUP_GRAD_OVERLAP", "0")
    assert execution.resolve_execution_profile({"execution": {"grad_overlap": "on"}}).grad_overlap == "off"


def test_distributed_overlap_wanted_and_resolve_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from nothingup.kernel import distributed, train_torch

    monkeypatch.delenv("NOTHINGUP_GRAD_OVERLAP", raising=False)
    with execution.activate_profile(execution.resolve_execution_profile({"execution": {"grad_overlap": "on"}})):
        assert distributed.overlap_wanted() is True
    with execution.activate_profile(execution.resolve_execution_profile({"execution": {"grad_overlap": "off"}})):
        assert distributed.overlap_wanted() is False
    with execution.activate_profile(execution.resolve_execution_profile({"execution": {"grad_overlap": "auto"}})):
        assert distributed.overlap_wanted() is False

    # Env var wins when set and non-empty
    monkeypatch.setenv("NOTHINGUP_GRAD_OVERLAP", "1")
    prof_off = execution.ExecutionProfile(
        kernels_policy="auto",
        dist_strategy="ddp",
        grad_comm_dtype="bf16",
        sync_every=16,
        ema_device="cpu",
        defer_generative_evals=True,
        tensor_core_align=128,
        grad_overlap="off",
    )
    with execution.activate_profile(prof_off):
        assert distributed.overlap_wanted() is True

    monkeypatch.setenv("NOTHINGUP_GRAD_OVERLAP", "0")
    prof_on = execution.ExecutionProfile(
        kernels_policy="auto",
        dist_strategy="ddp",
        grad_comm_dtype="bf16",
        sync_every=16,
        ema_device="cpu",
        defer_generative_evals=True,
        tensor_core_align=128,
        grad_overlap="on",
    )
    with execution.activate_profile(prof_on):
        assert distributed.overlap_wanted() is False

    # Pure helper truth table
    assert train_torch._resolve_grad_overlap_on(is_distributed=False, use_zero1=False, grad_overlap="on", env_overlap_wanted=True) is False
    assert train_torch._resolve_grad_overlap_on(is_distributed=True, use_zero1=True, grad_overlap="on", env_overlap_wanted=True) is False
    assert train_torch._resolve_grad_overlap_on(is_distributed=True, use_zero1=False, grad_overlap="off", env_overlap_wanted=True) is False
    assert train_torch._resolve_grad_overlap_on(is_distributed=True, use_zero1=False, grad_overlap="on", env_overlap_wanted=False) is True
    assert train_torch._resolve_grad_overlap_on(is_distributed=True, use_zero1=False, grad_overlap="auto", env_overlap_wanted=True) is True
    assert train_torch._resolve_grad_overlap_on(is_distributed=True, use_zero1=False, grad_overlap="auto", env_overlap_wanted=False) is False


def test_carry_box_env_defers_to_spec_execution() -> None:
    from types import SimpleNamespace

    from nothingup.viable.s1_operations import charter

    full_terms = {
        "box_env": {
            "NOTHINGUP_TORCH_COMPILE_MODE": "default",
            "NOTHINGUP_GRAD_OVERLAP": "1",
            "NOTHINGUP_COMPILE_BLOCKS": "1",
            "NOTHINGUP_GRAD_DTYPE": "fp32",
            "NOTHINGUP_DIST_STRATEGY": "zero1",
            "NOTHINGUP_SYNC_EVERY": "1",
            "NOTHINGUP_EMA_CPU": "0",
            "NOTHINGUP_LIGER": "1",
            "NOTHINGUP_CHECKPOINT_EVERY_MIN": "12",
            "NOT_ALLOWED": "1",
        }
    }
    spec = {
        "execution": {
            "compile_mode": "max-autotune-no-cudagraphs",
            "grad_overlap": "off",
            "grad_comm_dtype": "bf16",
            "dist_strategy": "ddp",
            "sync_every": 16,
            "ema_device": "cpu",
        }
    }
    box = SimpleNamespace(env={})
    logs: list[str] = []
    charter._carry_box_env(box, full_terms, logs.append, spec=spec)
    assert box.env == {"NOTHINGUP_LIGER": "1", "NOTHINGUP_CHECKPOINT_EVERY_MIN": "12"}
    assert any("deferred to spec.execution" in m for m in logs)
    assert any("not allowed, left off" in m for m in logs)

    # grad_overlap="on" defers NOTHINGUP_GRAD_OVERLAP but NOT NOTHINGUP_COMPILE_BLOCKS
    box_on = SimpleNamespace(env={})
    charter._carry_box_env(box_on, full_terms, [].append, spec={"execution": {"grad_overlap": "on"}})
    assert "NOTHINGUP_GRAD_OVERLAP" not in box_on.env
    assert box_on.env["NOTHINGUP_COMPILE_BLOCKS"] == "1"

    # 3-arg backwards compatibility (spec=None) keeps all allowed box_env keys
    box_legacy = SimpleNamespace(env={})
    charter._carry_box_env(box_legacy, full_terms, [].append)
    assert box_legacy.env["NOTHINGUP_TORCH_COMPILE_MODE"] == "default"
    assert box_legacy.env["NOTHINGUP_GRAD_OVERLAP"] == "1"
    assert box_legacy.env["NOTHINGUP_COMPILE_BLOCKS"] == "1"
    assert "NOT_ALLOWED" not in box_legacy.env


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
