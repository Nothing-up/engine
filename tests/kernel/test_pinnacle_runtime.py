"""Tests for Hargrave 400M Pinnacle Workstream C runtime integration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

import nothingup.corpus  # noqa: E402, F401
import nothingup.eval  # noqa: E402, F401
import nothingup.viable  # noqa: E402, F401
from nothingup.kernel import (  # noqa: E402
    execution,
    kernel_check,
    megashards,
    train_torch,  # noqa: E402
    triton_kernels,
)
from nothingup.kernel.cuda_graphs import CudaGraphMicroStepRunner  # noqa: E402
from nothingup.kernel.distributed import DistContext, Zero1ShardedOptimizer  # noqa: E402
from nothingup.kernel.spec import RunSpec, canonical, run_id  # noqa: E402
from nothingup.kernel.step_torch import (  # noqa: E402
    AdamW,
    FlatGradBuffer,
    Muon,
    clip_grad_norm,
    drain_grads,
    is_muon_matrix,
    set_weights,
)
from nothingup.kernel.voyage_state import StepCursor, VoyageResources, VoyageSpec  # noqa: E402
from nothingup.viable.ledger import ShipLog  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _base_spec_dict() -> dict:
    return {
        "name": "pinnacle-runtime-test",
        "seed": 17,
        "data": {"megashards": "/tmp/dummy", "passes": 1},
        "model": {
            "family": "gpt",
            "preset": "400m",
            "layers": 2,
            "width": 128,
            "heads": 4,
            "kv_heads": 2,
            "context": 32,
            "positions": "rope",
            "norm": "rmsnorm",
            "qk_norm": True,
            "feed_forward": "swiglu",
            "ffn_ratio": 2.0,
        },
        "optim": {
            "name": "adamw+muon",
            "lr": 1e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "batch_tokens": 128,
            "grad_clip": 1.0,
            "warmup_steps": 1,
            "min_lr_ratio": 0.1,
            "muon": {
                "lr": 0.002,
                "momentum": 0.95,
                "weight_decay": 0.01,
                "decoupled_wd": True,
                "rms_match": True,
            },
        },
        "eval": {"every_steps": 100, "evaluators": [], "sets": []},
        "checkpoint": {"every_steps": 5},
    }


def test_execution_spec_new_fields_do_not_change_run_id_and_nvfp4_validates() -> None:
    base = _base_spec_dict()
    base_spec = RunSpec.from_dict(base)
    base_rid = base_spec.run_id
    base_can = base_spec.canonical()

    with_exec = {
        **base,
        "execution": {
            "compile_mode": "max-autotune-no-cudagraphs",
            "compile_step": True,
            "cuda_graphs": "step",
            "fused_optimizer": "triton",
            "muon_ortho": "polar_express",
            "fused_projections": True,
            "grad_buffer": "flat",
            "selective_ckpt": "cheap_ops",
            "fp8_backend": "transformer_engine",
        },
    }
    exec_spec = RunSpec.from_dict(with_exec)
    assert exec_spec.run_id == base_rid
    assert exec_spec.canonical() == base_can
    assert run_id(with_exec) == base_rid
    assert canonical(with_exec) == base_can

    nvfp4_spec = _base_spec_dict()
    nvfp4_spec["optim"]["fp8"] = "nvfp4"
    nvfp4_spec["phases"] = [
        {"name": "p1", "until_frac": 0.5, "fp8": "nvfp4"},
        {"name": "p2", "until_frac": 1.0, "fp8": False},
    ]
    parsed = RunSpec.from_dict(nvfp4_spec)
    assert parsed.optim.fp8 == "nvfp4"
    assert parsed.phases is not None and parsed.phases[0].fp8 == "nvfp4"


def test_execution_profile_registry_env_overrides_and_auto_ddp(monkeypatch) -> None:
    reg = execution.build_default_registry()
    for slot in (
        "attention_doc_mask",
        "fused_lm_ce",
        "ssm_scan",
        "delta_rule",
        "causal_conv",
        "linear_quant",
        "fused_norm",
        "fused_adamw",
        "muon_ortho",
    ):
        assert slot in reg.slots()

    assert [k.name for k in reg.candidates("causal_conv")] == [
        "cuda_causal_conv1d",
        "triton_eos_conv1d",
        "fused_eos_conv1d",
        "eager_conv1d",
    ]
    assert [k.name for k in reg.candidates("linear_quant")] == [
        "nvfp4",
        "te_fp8",
        "mxfp8",
        "fp8_rowwise",
        "bf16",
    ]
    assert [k.name for k in reg.candidates("fused_norm")] == ["liger_rmsnorm", "native_rmsnorm"]
    assert [k.name for k in reg.candidates("fused_adamw")] == ["triton_adamw", "foreach_adamw"]
    assert [k.name for k in reg.candidates("muon_ortho")] == ["triton_sym_ns", "batched_ns"]

    spec = _base_spec_dict()
    spec["execution"] = {"dist_strategy": "auto"}
    # Default world_size > 1 without NOTHINGUP_AUTO_DDP_MAX_PARAMS stays zero1
    monkeypatch.delenv("NOTHINGUP_AUTO_DDP_MAX_PARAMS", raising=False)
    monkeypatch.delenv("NOTHINGUP_DIST_STRATEGY", raising=False)
    prof_default = execution.resolve_execution_profile(spec, world_size=4, total_params=400_000_000)
    assert prof_default.dist_strategy == "zero1"

    # Setting threshold switches auto <= threshold to ddp, > threshold stays zero1
    monkeypatch.setenv("NOTHINGUP_AUTO_DDP_MAX_PARAMS", "500000000")
    assert execution.resolve_execution_profile(spec, world_size=4, total_params=400_000_000).dist_strategy == "ddp"
    assert execution.resolve_execution_profile(spec, world_size=4, total_params=600_000_000).dist_strategy == "zero1"
    assert execution.resolve_execution_profile(spec, world_size=4, total_params=0).dist_strategy == "zero1"

    monkeypatch.setenv("NOTHINGUP_TORCH_COMPILE_MODE", "max-autotune-no-cudagraphs")
    monkeypatch.setenv("NOTHINGUP_TORCH_COMPILE_STEP", "1")
    monkeypatch.setenv("NOTHINGUP_CUDA_GRAPHS", "step")
    monkeypatch.setenv("NOTHINGUP_FUSED_OPTIM", "foreach")
    monkeypatch.setenv("NOTHINGUP_MUON_ORTHO", "polar_express")
    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    monkeypatch.setenv("NOTHINGUP_GRAD_BUFFER", "flat")
    monkeypatch.setenv("NOTHINGUP_SELECTIVE_CKPT", "cheap_ops")
    monkeypatch.setenv("NOTHINGUP_FP8_BACKEND", "transformer_engine")

    prof = execution.resolve_execution_profile(spec, world_size=1, total_params=1_000)
    art = prof.to_machine_artifact()
    assert art["compile_mode"] == "max-autotune-no-cudagraphs"
    assert art["compile_step"] is True
    assert art["cuda_graphs"] == "step"
    assert art["fused_optimizer"] == "foreach"
    assert art["muon_ortho"] == "polar_express"
    assert art["fused_projections"] is True
    assert art["grad_buffer"] == "flat"
    assert art["selective_ckpt"] == "cheap_ops"
    assert art["fp8_backend"] == "transformer_engine"
    assert "fused_adamw" in art["kernels"]
    assert "muon_ortho" in art["kernels"]
    assert "fused_norm" in art["kernels"]


def test_voyage_state_defaults_backward_compatible() -> None:
    vs = VoyageSpec(run_id="r", spec={}, total_steps=1, start_step=0, tokeniser_id="t")
    assert vs.fp8_backend == "auto"
    assert vs.muon_ortho == "ns5"
    assert vs.use_flat_grad_buffer is False
    assert vs.cuda_graphs_mode == "off"

    vr = VoyageResources(raw_model=object(), master={}, params={}, opt=object())
    assert vr.grad_buffer is None
    assert vr.cuda_graph_runner is None

    sc = StepCursor()
    assert sc.fp8_recipe is None


def test_flat_grad_buffer_matches_drain_grads_and_clip_norm(monkeypatch) -> None:
    torch.manual_seed(0)
    m_ref = nn.Sequential(nn.Linear(16, 32, bias=False), nn.Linear(32, 8, bias=True)).to(torch.bfloat16)
    m_flat = nn.Sequential(nn.Linear(16, 32, bias=False), nn.Linear(32, 8, bias=True)).to(torch.bfloat16)
    m_flat.load_state_dict(m_ref.state_dict())
    # Unused parameter stays zero in both paths
    p_ref = {**dict(m_ref.named_parameters()), "unused": nn.Parameter(torch.zeros(5, dtype=torch.bfloat16))}
    p_flat = {**dict(m_flat.named_parameters()), "unused": nn.Parameter(torch.zeros(5, dtype=torch.bfloat16))}

    fb = FlatGradBuffer(p_flat)
    fb.zero_()
    acc_ref: dict[str, torch.Tensor] = {}

    for _ in range(3):
        x = torch.randn(4, 16, dtype=torch.bfloat16)
        (m_ref(x).float().pow(2).sum() / 3.0).backward()
        (m_flat(x).float().pow(2).sum() / 3.0).backward()
        drain_grads(p_ref, acc_ref)
        fb.drain_from(p_flat)
        assert all(p.grad is None for p in p_flat.values())

    acc_ref["unused"] = torch.zeros(5, dtype=torch.float32)
    n_ref = clip_grad_norm(acc_ref, 0.5)
    n_flat = fb.clip_norm(0.5)
    torch.testing.assert_close(n_flat, n_ref, rtol=1e-6, atol=1e-6)
    grads_flat = fb.as_dict()
    for k in p_ref:
        torch.testing.assert_close(grads_flat[k], acc_ref[k], rtol=1e-6, atol=1e-6)

    # Verify all_reduce operates directly on fb.flat without torch.cat
    reduced_objs: list[torch.Tensor] = []

    def _fake_all_reduce(t, op=None):
        reduced_objs.append(t)
        t.mul_(2.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(torch, "cat", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("torch.cat must not be called")))
    before = fb.flat.clone()
    fb.all_reduce(DistContext(rank=0, local_rank=0, world_size=2, backend="gloo"), wire_dtype=torch.float32)
    assert reduced_objs == [fb.flat]
    torch.testing.assert_close(fb.flat, before)  # *2 / 2


def test_adamw_lr_scales_uses_fused_path_and_compute_params_writeback(monkeypatch) -> None:
    torch.manual_seed(1)
    master_fused = {"a": torch.randn(16, 16), "b": torch.randn(8)}
    master_eager = {k: v.clone() for k, v in master_fused.items()}
    cp_fused = {k: v.to(torch.bfloat16).clone() for k, v in master_fused.items()}
    cp_eager = {k: v.to(torch.bfloat16).clone() for k, v in master_fused.items()}
    grads = {k: torch.randn_like(v) for k, v in master_fused.items()}
    lr_scales = {"a": 0.5, "b": 2.0}

    called: list[dict] = []
    real_fused = triton_kernels.fused_adamw_step

    def _spy(*args, **kwargs):
        called.append({"lr_scales": kwargs.get("lr_scales"), "has_cp": kwargs.get("compute_params") is not None})
        return real_fused(*args, **kwargs)

    monkeypatch.setattr(triton_kernels, "fused_adamw_step", _spy)

    opt_f = AdamW(1e-3, (0.9, 0.95), 0.1, fused=True, backend="foreach")
    opt_e = AdamW(1e-3, (0.9, 0.95), 0.1, fused=False, backend="eager")
    opt_f.apply(grads, master_fused, lr_scales=lr_scales, compute_params=cp_fused)
    opt_e.apply(grads, master_eager, lr_scales=lr_scales, compute_params=cp_eager)

    assert len(called) == 1
    assert called[0]["lr_scales"] == [0.5, 2.0]
    assert called[0]["has_cp"] is True
    for k in master_fused:
        torch.testing.assert_close(master_fused[k], master_eager[k], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(cp_fused[k], cp_eager[k])
    assert set(opt_f.state_flat().keys()) == {"step", "learning_rate", "a.m", "a.v", "b.m", "b.v"}


def test_muon_polar_express_zero1_parity_and_cache_invalidation(monkeypatch) -> None:
    torch.manual_seed(3)
    layer = nn.Sequential(nn.Linear(32, 32, bias=False), nn.Linear(32, 32, bias=False))
    params_m = {"layers.0.w1.weight": layer[0].weight, "layers.0.w2.weight": layer[1].weight, "tok.weight": nn.Parameter(torch.randn(16, 32))}
    master_ref = {k: p.detach().float().clone() for k, p in params_m.items()}
    grads = {k: torch.randn_like(v) for k, v in master_ref.items()}
    cp_bf16 = {k: v.to(torch.bfloat16).clone() for k, v in master_ref.items()}

    muon_keys = {k for k, v in master_ref.items() if is_muon_matrix(k, v)}
    adam_ref = AdamW(1e-3, (0.9, 0.95), 0.1, fused=True, backend="foreach")
    muon_ref = Muon(0.002, 0.95, 0.01, decoupled_wd=True, rms_match=True, ortho_method="polar_express")
    muon_ref.apply({k: grads[k] for k in muon_keys}, master_ref, compute_params=cp_bf16)
    adam_ref.apply({k: g for k, g in grads.items() if k not in muon_keys}, master_ref, compute_params=cp_bf16)

    for k in master_ref:
        torch.testing.assert_close(cp_bf16[k], master_ref[k].to(torch.bfloat16))

    # Zero1 single-rank parity with polar_express
    z_params = {k: nn.Parameter(p.detach().float().clone()) for k, p in params_m.items()}
    init_m = {k: p.detach().float().clone() for k, p in z_params.items()}
    z1 = Zero1ShardedOptimizer(
        z_params,
        DistContext(rank=0, local_rank=0, world_size=1, backend="gloo"),
        initial_master=init_m,
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        grad_clip=100.0,
        muon_keys=muon_keys,
        muon_lr=0.002,
        muon_momentum=0.95,
        muon_weight_decay=0.01,
        muon_decoupled_wd=True,
        muon_rms_match=True,
        muon_ortho="polar_express",
        fused_optimizer="foreach",
    )
    z1.apply_owned(grads, lr=1e-3, muon_lr=0.002)
    for k in master_ref:
        torch.testing.assert_close(z1.master[k], master_ref[k], rtol=1e-5, atol=1e-5)
    _, opt_np = z1.gather_flat_np()
    expected_keys = set(adam_ref.state_flat().keys()) | set(muon_ref.state_flat().keys())
    assert set(opt_np.keys()) == expected_keys

    # Verify set_weights invalidates _fused_* caches AND fused_linear_split sees weight updates
    import nothingup.kernel.models.gpt_torch_ext  # noqa: F401
    from nothingup.kernel.models.gpt_torch_ext_primitives import fused_linear_split

    class _Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8, bias=False)
            self.b = nn.Linear(8, 8, bias=False)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    owner = _Owner()
    x = torch.randn(2, 8)
    y1a, _ = fused_linear_split(owner, "_fused_ab", x, (owner.a, owner.b))
    assert "_fused_ab" in owner.__dict__
    new_master = {k: p.detach().clone() + 1.0 for k, p in owner.named_parameters()}
    set_weights(owner, new_master)
    assert "_fused_ab" not in owner.__dict__
    y2a, _ = fused_linear_split(owner, "_fused_ab", x, (owner.a, owner.b))
    assert not torch.allclose(y1a, y2a)
    torch.testing.assert_close(y2a, owner.a(x), rtol=1e-5, atol=1e-5)


def test_cuda_graph_micro_step_runner_lifecycle_on_cpu() -> None:
    events: list[str] = []

    class FakeStream:
        def __enter__(self):
            events.append("stream_enter")
            return self

        def __exit__(self, *_a):
            events.append("stream_exit")

    created_graphs: list[FakeGraph] = []

    class FakeGraph:
        def __init__(self):
            self.fn = None
            created_graphs.append(self)

        def capture_begin(self):
            events.append("capture_begin")

        def capture_end(self):
            events.append("capture_end")

        def replay(self):
            events.append("replay")
            assert self.fn is not None
            self.fn()

        def reset(self):
            events.append("graph_reset")

    runner = CudaGraphMicroStepRunner(
        warmup_steps=3,
        static_cu_seqlens_len=5,
        graph_cls=FakeGraph,
        stream_cls=FakeStream,
    )
    assert runner.state == "idle"

    calls = 0
    holder: dict = {}

    def _compute(sx, sy, sdm):
        return (
            sx.float().sum() + sy.float().sum() + sdm[0].float().sum(),
            sx.float().mean(dim=1),
            torch.tensor([float(sdm[1])]),
        )

    def _step_capture_aware(sx, sy, sdm):
        nonlocal calls
        calls += 1
        out = _compute(sx, sy, sdm)
        if created_graphs and created_graphs[-1].fn is None:
            holder["out"] = out

            def _replay_fn():
                new_out = _compute(sx, sy, sdm)
                for dst, src in zip(holder["out"], new_out, strict=True):
                    dst.copy_(src)

            created_graphs[-1].fn = _replay_fn
        return out

    def _dm(cu_vals, max_len):
        return (
            torch.tensor(cu_vals, dtype=torch.int32),
            max_len,
            torch.zeros(2, 4, dtype=torch.int32),
            torch.arange(4).unsqueeze(0).expand(2, 4).clone(),
        )

    # 3 warmup steps
    for i in range(3):
        x = torch.full((2, 4), float(i))
        y = torch.ones((2, 4), dtype=torch.long)
        runner.run_micro_step(_step_capture_aware, x, y, _dm([0, 2, 4, 6, 8], 4))
        assert runner.state == "warmup"
    assert runner.captures == 0

    # Step 4 captures
    x3 = torch.full((2, 4), 3.0)
    y3 = torch.ones((2, 4), dtype=torch.long)
    out_cap = runner.run_micro_step(_step_capture_aware, x3, y3, _dm([0, 2, 4, 6, 8], 4))
    assert runner.state == "captured"
    assert runner.captures == 1
    assert out_cap[0].item() == pytest.approx(3.0 * 8 + 8 + 20)

    # Step 5 replays with new data AND different max_seqlen int (no recapture!)
    x4 = torch.full((2, 4), 10.0)
    out_rep = runner.run_micro_step(_step_capture_aware, x4, y3, _dm([0, 1, 2, 4, 8], 2))
    assert runner.state == "captured"
    assert runner.replays == 1
    assert runner.recaptures == 0
    assert out_rep[0].item() == pytest.approx(10.0 * 8 + 8 + 15)
    # Output was cloned/detached (mutating it does not corrupt static output)
    out_rep[0].fill_(999.0)
    assert runner._static_out is not None and runner._static_out[0].item() != 999.0

    # Overflow cu_seqlens bypasses graph WITHOUT resetting captured state
    out_fb = runner.run_micro_step(_step_capture_aware, x4, y3, _dm([0, 1, 2, 3, 4, 5, 8], 3))
    assert runner.fallbacks == 1
    assert runner.state == "captured"
    assert out_fb[0].item() == pytest.approx(10.0 * 8 + 8 + 23)

    # Shape mismatch resets and re-enters warmup
    x_new = torch.full((2, 6), 1.0)
    y_new = torch.ones((2, 6), dtype=torch.long)
    dm_new = (
        torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32),
        6,
        torch.zeros(2, 6, dtype=torch.int32),
        torch.arange(6).unsqueeze(0).expand(2, 6).clone(),
    )
    runner.run_micro_step(_step_capture_aware, x_new, y_new, dm_new)
    assert runner.recaptures == 1
    assert runner.state == "warmup"
    assert "graph_reset" in events

    runner.reset()
    assert runner.state == "idle"


def test_end_to_end_train_torch_with_pinnacle_runtime(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.setenv("NOTHINGUP_DEVICE", "cpu")
    tok_id = "p" * 40
    tokens = (np.arange(1024) % 240) + 1
    megashards.pack_arrays(
        [("pinnacle_book", tokens, {})],
        tmp_path / "pack",
        tokeniser_id=tok_id,
        vocab_size=256,
        eos_id=0,
        shard_tokens=2048,
    )
    prep = SimpleNamespace(
        recipe=["pinnacle_book"],
        eval_sets={},
        corpus=None,
        tokeniser=SimpleNamespace(id=tok_id, vocab_size=256, eos_id=0),
        books=lambda: {"pinnacle_book": SimpleNamespace(family="x", language="en", title="x")},
    )
    rec = ShipLog(tmp_path / "ledger.sqlite", create=True)

    spec = _base_spec_dict()
    spec["data"] = {"megashards": str(tmp_path / "pack"), "passes": 1}
    spec["model"]["layout"] = [
        {"mixer": "deltanet", "feed_forward": "swiglu"},
        {"mixer": "attention", "feed_forward": "swiglu"},
    ]
    spec["model"]["deltanet"] = {"heads": 4, "head_dim": 32, "d_conv": 4}
    spec["optim"]["precision"] = "fp32"
    spec["execution"] = {
        "fused_projections": True,
        "grad_buffer": "flat",
        "muon_ortho": "polar_express",
        "selective_ckpt": "cheap_ops",
        "fused_optimizer": "foreach",
    }
    out = train_torch.train(spec, prep, rec=rec, stop_after=3)
    assert out["status"] in ("finished", "stopped", "running")
    assert out["step"] == 3
    arts = rec.query("select text from run_artifacts where kind='machine' order by rowid desc", [])
    assert arts
    machine = json.loads(arts[0]["text"])
    assert machine["fused_projections"] is True
    assert machine["grad_buffer"] == "flat"
    assert machine["muon_ortho"] == "polar_express"
    assert machine["selective_ckpt"] == "cheap_ops"
    assert machine["fused_optimizer"] == "foreach"

    # Also verify kernel_check remains non-fatal on CPU
    kc = kernel_check.check(spec)
    assert "registry_table" in kc
    assert "kernels" in kc


def test_bench_hargrave_400m_dry_run_smoke() -> None:
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "bench_hargrave_400m.py"), "--dry-run", "--json"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["preset"] == "tiny"
    stages = {r["stage"]: r["status"] for r in data["results"]}
    assert stages["baseline_eager"] == "ok"
    assert "cuda_graphs_selective_ckpt" in stages
    assert "fp8_or_nvfp4" in stages
    # Ensure torch.compile/CUDA graphs/FP8 skipped cleanly on CPU while fused model/opt stages run
    if data["device"] == "cpu":
        assert stages["torch_compile"] == "skipped"
        assert stages["fused_model_ops"] == "ok"
        assert stages["fused_opt_polar_flatgrad"] == "ok"
        assert stages["cuda_graphs_selective_ckpt"] == "skipped"
        assert stages["fp8_or_nvfp4"] == "skipped"
        by_name = {r["stage"]: r for r in data["results"]}
        assert by_name["fused_model_ops"]["loss_delta_vs_baseline"] is not None
        assert by_name["fused_opt_polar_flatgrad"]["loss_delta_vs_baseline"] is not None


def test_flat_grad_buffer_drain_from_bf16_uses_foreach_add(monkeypatch) -> None:
    torch.manual_seed(21)
    params = {
        "w1": nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16)),
        "w2": nn.Parameter(torch.randn(8, 4, dtype=torch.bfloat16)),
        "b2": nn.Parameter(torch.randn(4, dtype=torch.bfloat16)),
    }
    fb = FlatGradBuffer(params)
    fb.zero_()

    foreach_calls: list[tuple[torch.dtype, torch.dtype, int]] = []
    real_foreach_add = torch._foreach_add_

    def _spy(dsts, srcs, *args, **kwargs):
        foreach_calls.append((dsts[0].dtype, srcs[0].dtype, len(dsts)))
        return real_foreach_add(dsts, srcs, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_add_", _spy)

    expected = {}
    for _ in range(2):
        for k, p in params.items():
            g = torch.randn_like(p)
            p.grad = g
            expected[k] = expected.get(k, torch.zeros_like(p, dtype=torch.float32)) + g.float()
        fb.drain_from(params)

    assert len(foreach_calls) == 2
    assert foreach_calls[0] == (torch.float32, torch.bfloat16, 3)
    got = fb.as_dict()
    for k, exp in expected.items():
        torch.testing.assert_close(got[k], exp, rtol=1e-6, atol=1e-6)


def test_cuda_graph_runner_extra_sig_triggers_recapture() -> None:
    class FakeGraph:
        def __init__(self):
            self.fn = None

        def capture_begin(self):
            pass

        def capture_end(self):
            pass

        def replay(self):
            assert self.fn is not None
            self.fn()

        def reset(self):
            pass

    runner = CudaGraphMicroStepRunner(warmup_steps=1, graph_cls=FakeGraph)
    created: list[FakeGraph] = []
    real_make = runner._make_graph

    def _make():
        g = real_make()
        created.append(g)
        return g

    runner._make_graph = _make  # type: ignore[method-assign]

    def _step(sx, sy, _dm):
        out = (sx.float().sum(), sy.float().mean(dim=1), torch.zeros(1))
        if created and created[-1].fn is None:
            def _rep():
                pass
            created[-1].fn = _rep
        return out

    x = torch.ones(2, 4)
    y = torch.zeros(2, 4, dtype=torch.long)

    runner.run_micro_step(_step, x, y, None, extra_sig=(4, False, None, 0.3))
    assert runner.state == "warmup"
    runner.run_micro_step(_step, x, y, None, extra_sig=(4, False, None, 0.3))
    assert runner.state == "captured"
    assert runner.captures == 1

    # Same extra_sig replays
    runner.run_micro_step(_step, x, y, None, extra_sig=(4, False, None, 0.3))
    assert runner.replays == 1
    assert runner.recaptures == 0

    # Changing n_micro / fp8 / mtp_weight triggers recapture
    runner.run_micro_step(_step, x, y, None, extra_sig=(2, False, None, 0.3))
    assert runner.recaptures == 1
    assert runner.state == "warmup"
    runner.run_micro_step(_step, x, y, None, extra_sig=(2, False, None, 0.3))
    assert runner.state == "captured"
    assert runner.captures == 2

    runner.run_micro_step(_step, x, y, None, extra_sig=(2, True, "rowwise", 0.3))
    assert runner.recaptures == 2
    assert runner.state == "warmup"


def test_execution_profile_propagates_to_worker_thread_and_respects_none_override() -> None:
    """PyTorch C++ autograd worker threads must inherit the active ExecutionProfile during checkpoint recompute."""
    import concurrent.futures

    prof = execution.resolve_execution_profile(
        {"model": {"preset": "400m"}, "execution": {"fused_projections": True, "kernels": "auto"}}
    )
    with execution.activate_profile(prof):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            seen_in_worker = pool.submit(execution.get_active_profile).result()
        assert seen_in_worker is prof

        # Explicit activate_profile(None) inside a thread must override the process fallback to None
        with execution.activate_profile(None):
            assert execution.get_active_profile() is None
        assert execution.get_active_profile() is prof

    assert execution.get_active_profile() is None


def test_cuda_graphs_skipped_for_doc_masked_varlen_ssm_mixers() -> None:
    """Static CUDA Graph capture + padded static_cu_seqlens must be skipped for doc-masked KDA/GDN2/DeltaNet/Mamba hulls."""
    from nothingup.kernel.train_torch import _cuda_graphs_eligible, _has_varlen_ssm_mixers

    synthesis_model = {
        "preset": "333m",
        "layers": 4,
        "width": 1024,
        "doc_mask": True,
        "layout": [
            {"mixer": "kda", "feed_forward": "swiglu"},
            {"mixer": "gdn2", "feed_forward": "swiglu"},
            {"mixer": "kda", "feed_forward": "swiglu"},
            {"mixer": "attention", "feed_forward": "swiglu"},
        ],
    }
    attn_model = {
        "preset": "333m",
        "layers": 4,
        "width": 1024,
        "doc_mask": True,
        "layout": [{"mixer": "attention", "feed_forward": "swiglu"} for _ in range(4)],
    }

    assert _has_varlen_ssm_mixers(synthesis_model) is True
    assert _has_varlen_ssm_mixers(attn_model) is False

    common = dict(
        cuda_graphs_mode="auto",
        dev_type="cuda",
        use_fused_head=True,
        zero1_active=False,
        overlap_active=False,
        has_aux_teacher_or_picks=False,
        split_adapt=False,
        has_grad_buffer=True,
    )
    ok_syn, reason_syn = _cuda_graphs_eligible(**common, has_doc_mask=True, model_spec=synthesis_model)
    assert ok_syn is False
    assert reason_syn is not None and "cu_seqlens" in reason_syn

    # Pure attention with doc_mask remains eligible, as does non-doc-masked SSM
    ok_attn, reason_attn = _cuda_graphs_eligible(**common, has_doc_mask=True, model_spec=attn_model)
    assert ok_attn is True and reason_attn is None
    ok_nodoc, reason_nodoc = _cuda_graphs_eligible(**common, has_doc_mask=False, model_spec=synthesis_model)
    assert ok_nodoc is True and reason_nodoc is None


def test_selective_ckpt_policy_saves_fla_and_flash_attn_ops() -> None:
    """Selective checkpointing must save expensive fla / flash_attn forward ops while still recomputing elementwise ops."""
    from torch.utils.checkpoint import CheckpointPolicy

    from nothingup.kernel.models.gpt_torch_ext import _selective_ckpt_policy

    for op_name in ("fla.chunk_kda.default", "fla::chunk_gdn2", "flash_attn._flash_attn_varlen_forward.default"):
        assert _selective_ckpt_policy(None, op_name) is CheckpointPolicy.MUST_SAVE
    assert _selective_ckpt_policy(None, "fla.chunk_kda_bwd.default") is CheckpointPolicy.PREFER_RECOMPUTE
    assert _selective_ckpt_policy(None, "aten.silu.default") is CheckpointPolicy.PREFER_RECOMPUTE
