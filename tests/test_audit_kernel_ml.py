"""Comprehensive CPU unit & regression tests for Workstream 2 (Kernel, ML, Hargrave 333M, RLVR, QAT/FP8, Export)."""

from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from nothingup.kernel import (  # noqa: E402
    curriculum,
    distill,
    export,
    grpo_loss,
    megashards,
    pocket_rl,
    quant_train,
    rl_rewards,
    rl_rollout,
    rl_runner,
    simpo_torch,
    step_mlx,
    step_torch,
    triton_kernels,
)
from nothingup.kernel import spec as spec_mod  # noqa: E402
from nothingup.kernel.models import (  # noqa: E402
    gpt_torch,
    gpt_torch_ext,
    gpt_torch_ext_layers,
    gpt_torch_ext_primitives,
    ops,
    registry,
)

# ---------------------------------------------------------------- Helpers


def _minimal_spec(**overrides) -> dict:
    base = {
        "name": "333m@hargrave-base-trunk-gdn2-lookouts-s42",
        "tokeniser": {"id": "tok-v1", "vocab": 256},
        "data": {"mix": {"local": 1.0}},
        "model": {
            "family": "gpt",
            "preset": "7m",
            "backend": "torch",
            "layers": 2,
            "width": 64,
            "heads": 2,
            "kv_heads": 1,
            "head_dim": 32,
            "context": 32,
            "positions": "nope",
            "feed_forward": "swiglu",
        },
        "optim": {
            "name": "adamw",
            "lr": 1e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "batch_tokens": 64,
            "grad_clip": 1.0,
        },
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------- 1. RunSpec.name & Lazy MLX Import


@pytest.mark.parametrize(
    "valid_name",
    [
        "333m@hargrave-base-trunk-gdn2-lookouts-s42",
        "smoke_1",
        "a/b",
        "100m@flagship.v2-seed42",
    ],
)
def test_runspec_name_accepts_valid_names(valid_name: str) -> None:
    rs = spec_mod.RunSpec.from_dict(_minimal_spec(name=valid_name))
    assert rs.name == valid_name


@pytest.mark.parametrize(
    "bad_name",
    [
        "cmd:id",
        "hold:all",
        "wait:gpu",
        "foo:bar",
        "has space",
        "tab\there",
        "bad\x00ctrl",
        "../escape",
        "a..b",
    ],
)
def test_runspec_name_rejects_injection_and_bad_chars(bad_name: str) -> None:
    with pytest.raises(ValueError):
        spec_mod.RunSpec.from_dict(_minimal_spec(name=bad_name))


def test_step_mlx_defers_mlx_core_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import nothingup.kernel.step_mlx; "
                "assert 'mlx.core' not in sys.modules, 'mlx.core eagerly imported!'"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert callable(step_mlx.is_muon_matrix_key)


# ---------------------------------------------------------------- 2. ML-C1: factorised embed_dim + mtp=1


def test_ml_c1_factorised_embed_dim_mtp_forward_and_loss() -> None:
    m_cfg = {
        "family": "gpt",
        "preset": "7m",
        "backend": "torch",
        "layers": 2,
        "width": 64,
        "embed_dim": 32,
        "heads": 2,
        "kv_heads": 1,
        "head_dim": 32,
        "context": 32,
        "positions": "nope",
        "feed_forward": "swiglu",
        "mtp": 1,
    }
    mod = registry.build(
        "gpt",
        "7m",
        128,
        32,
        "nope",
        backend="torch",
        kv_heads=1,
        layers=2,
        width=64,
        heads=2,
        **registry.hull_switches(m_cfg),
    )
    assert isinstance(mod, gpt_torch_ext.GPTExt)
    assert mod.factorised
    x = torch.randint(0, 128, (2, 8), dtype=torch.long)
    y = torch.randint(0, 128, (2, 8), dtype=torch.long)
    h_width = mod.forward_hidden(x, apply_embed_down=False)
    assert h_width.shape == (2, 8, 64)
    h_emb = mod.forward_hidden(x, apply_embed_down=True)
    assert h_emb.shape == (2, 8, 32)
    ml = mod.mtp_loss(h_width, y)
    assert torch.isfinite(ml)
    ml.backward()


def test_ml_c1_hargrave_4model_family_validate_specs_cpu() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_hargrave_4model_family.py"
    spec_obj = importlib.util.spec_from_file_location("_h4m_test", script)
    assert spec_obj is not None and spec_obj.loader is not None
    mod = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(mod)
    bundle = mod.build_family_specs(hull="gdn2-lookouts", scale="333m", total_tokens=1_000_000, batch_tokens=2048)
    trunk_only = {"hargrave-base-trunk": bundle["runs"]["hargrave-base-trunk"]}
    rep = mod.validate_specs(trunk_only)
    assert rep["ok"], rep["errors"]


# ---------------------------------------------------------------- 3. ML-C2: OLMo-3 Offline Top-K Distillation


def test_ml_c2_topk_batch_slice_refuses_missing_or_oob() -> None:
    class _FakeReader:
        n = 16
        k = 4

        def slice(self, start: int, length: int):
            ids = np.arange(start, start + length, dtype=np.int64)[:, None].repeat(self.k, axis=1)
            lp = np.full((length, self.k), -1.0, dtype=np.float32)
            return ids, lp

    dist_ctx = SimpleNamespace(rank=0, world_size=1, is_distributed=False)
    with pytest.raises(ValueError, match="token_starts"):
        step_torch.topk_batch_slice(_FakeReader(), SimpleNamespace(), 1, 8, 0, dist_ctx, True, torch.device("cpu"))
    with pytest.raises(ValueError, match="out of range"):
        step_torch.topk_batch_slice(
            _FakeReader(), SimpleNamespace(token_starts=np.array([12])), 1, 8, 0, dist_ctx, True, torch.device("cpu")
        )
    ids, lp = step_torch.topk_batch_slice(
        _FakeReader(), SimpleNamespace(token_starts=np.array([4])), 1, 8, 0, dist_ctx, True, torch.device("cpu")
    )
    assert ids.shape == (1, 8, 4)
    assert int(ids[0, 0, 0].item()) == 4
    assert lp.shape == (1, 8, 4)


def test_ml_c2_reverse_jsd_penalize_tail_mass() -> None:
    # Construct student logits with huge probability mass OUTSIDE top-K indices [0, 1].
    s_good = torch.tensor([[5.0, 5.0, -5.0, -5.0, -5.0, -5.0]])
    s_bad = torch.tensor([[5.0, 5.0, 12.0, 12.0, 12.0, 12.0]])
    tk_ids = torch.tensor([[0, 1]])
    # Teacher puts ~0.9 mass inside [0, 1] (log(0.45) each) and ~0.1 tail mass outside.
    tk_lp = torch.tensor([[math.log(0.45), math.log(0.45)]])
    rev_good = distill.topk_kl_loss(s_good, tk_ids, tk_lp, kl_mode="reverse")
    rev_bad = distill.topk_kl_loss(s_bad, tk_ids, tk_lp, kl_mode="reverse")
    jsd_good = distill.topk_kl_loss(s_good, tk_ids, tk_lp, kl_mode="jsd")
    jsd_bad = distill.topk_kl_loss(s_bad, tk_ids, tk_lp, kl_mode="jsd")
    assert float(rev_bad.item()) > float(rev_good.item()) + 0.5
    assert float(jsd_bad.item()) > float(jsd_good.item()) + 0.1


def test_ml_c2_chunked_topk_ignores_minus_100() -> None:
    torch.manual_seed(0)
    h = torch.randn(1, 4, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    y = torch.tensor([[1, 2, -100, -100]])
    tk_ids = torch.tensor([[[1, 2], [2, 3], [0, 1], [0, 1]]])
    tk_lp = torch.full((1, 4, 2), math.log(0.5))
    loss_a, ce_a, kl_a = distill.chunked_topk_kl_ce_loss(h, w, y, tk_ids, tk_lp, alpha=0.5, chunk=2)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    y_safe = torch.tensor([[1, 2, 0, 0]])
    loss_b, ce_b, kl_b = distill.chunked_topk_kl_ce_loss(
        h, w, y_safe, tk_ids, tk_lp, alpha=0.5, loss_mask=mask, chunk=2
    )
    assert torch.allclose(loss_a, loss_b, atol=1e-5)
    assert torch.allclose(ce_a, ce_b, atol=1e-5)
    assert torch.allclose(kl_a, kl_b, atol=1e-5)


def test_ml_c2_blend_topk_packs_no_token0_poison(tmp_path: Path) -> None:
    pa = tmp_path / "pa"
    pb = tmp_path / "pb"
    out = tmp_path / "out"
    distill.write_topk_logits(
        pa,
        np.array([[5, 6], [7, 8]], dtype=np.int64),
        np.array([[math.log(0.6), math.log(0.4)], [math.log(0.7), math.log(0.3)]], dtype=np.float32),
        teacher_name="ta",
        vocab_size=100,
    )
    distill.write_topk_logits(
        pb,
        np.array([[5, 6], [7, 8]], dtype=np.int64),
        np.array([[math.log(0.5), math.log(0.5)], [math.log(0.8), math.log(0.2)]], dtype=np.float32),
        teacher_name="tb",
        vocab_size=100,
    )
    distill.blend_topk_packs(pa, pb, out, weight_a=0.5, top_k=4)
    rd = distill.TopKLogitReader(out)
    ids, lps = rd.slice(0, 2)
    assert ids.shape == (2, 4)
    # Unused slots must NOT be poisoned with token 0.
    assert 0 not in ids[0].tolist()
    assert 0 not in ids[1].tolist()
    # Unused slot probabilities should be essentially 0.
    assert float(np.exp(lps[0, 2])) < 1e-4


# ---------------------------------------------------------------- 4. ML-C3 & ML-M4: PocketRL + fused_linear_split


def test_ml_c3_fused_linear_split_bails_on_instance_forward() -> None:
    class _Owner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(8, 4, bias=False)
            self.b = nn.Linear(8, 4, bias=False)

    owner = _Owner()
    called = {"n": 0}
    orig_a = owner.a.forward

    def _wrapped(x):
        called["n"] += 1
        return orig_a(x)

    owner.a.forward = _wrapped  # type: ignore[method-assign]
    x = torch.randn(2, 8)
    ya, yb = gpt_torch_ext_primitives.fused_linear_split(owner, "_fused_ab", x, (owner.a, owner.b))
    assert called["n"] == 1
    assert ya.shape == (2, 4) and yb.shape == (2, 4)


def test_ml_c3_pocket_rl_updates_weights_invalidates_cache_and_skips_nan() -> None:
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(32, 16)
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].q_proj = nn.Linear(16, 16, bias=False)
            self.layers[0].k_proj = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.tok(x)
            q, k = gpt_torch_ext_primitives.fused_linear_split(
                self.layers[0], "_fused_qk", h, (self.layers[0].q_proj, self.layers[0].k_proj)
            )
            return q + k

    mdl = _Tiny()
    opt = pocket_rl.PocketRLOptimizer(mdl, lr=1e-2, actgra_rank=4, weight_decay=0.1, cast_weights_bf16=False)
    x = torch.randint(0, 32, (2, 4))
    w_before = mdl.layers[0].q_proj.weight.detach().clone()
    opt.zero_grad()
    loss = mdl(x).pow(2).mean()
    loss.backward()
    gn = opt.clip_grad_norm_(1.0)
    assert torch.isfinite(gn)
    mdl.layers[0]._fused_qk = ("stale", torch.zeros(1))
    opt.step()
    assert "_fused_qk" not in mdl.layers[0].__dict__
    assert not torch.equal(mdl.layers[0].q_proj.weight, w_before)

    # Non-finite gradient must skip step safely without corrupting weights.
    w_snap = mdl.layers[0].q_proj.weight.detach().clone()
    opt.zero_grad()
    mdl.tok.weight.grad = torch.full_like(mdl.tok.weight, float("nan"))
    gn_bad = opt.clip_grad_norm_(1.0)
    assert not torch.isfinite(gn_bad)
    opt.step()
    assert torch.equal(mdl.layers[0].q_proj.weight, w_snap)

    # tok.weight must be excluded from weight decay.
    assert opt._is_no_decay_name("tok.weight") is True
    assert opt._is_no_decay_name("layers.0.q_proj.weight") is False
    opt.close()


# ---------------------------------------------------------------- 5. ML-C4 & ML-C11: RLVR, Rollout, GRPO & Rewards


def test_ml_c4_save_load_rl_checkpoint_atomic_and_tokens_seen(tmp_path: Path) -> None:
    d = tmp_path / "step-3"
    rl_runner.save_rl_checkpoint(
        d,
        step=3,
        prompt_cursor=7,
        policy_version=3,
        rl_mode="grpo",
        model_weights={"w": torch.ones(2, 2)},
        metrics={"loss": 0.5},
        tokens_seen=12345,
    )
    assert (d / "model.safetensors").exists()
    assert (d / "state.json").exists()
    _, _, st = rl_runner.load_rl_checkpoint(d)
    assert st.step == 3
    assert st.tokens_seen == 12345
    assert not list(tmp_path.glob("*.tmp.*"))


def test_ml_c11_reward_python_exec_blocks_sys_exit_0() -> None:
    hack = "def add(a, b):\n    import sys\n    sys.exit(0)\n"
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"
    assert rl_rewards.reward_python_exec(hack, tests, entry_point="add") < 1.0
    good = "def add(a, b):\n    return a + b\n"
    assert rl_rewards.reward_python_exec(good, tests, entry_point="add") == 1.0


def test_ml_c11_reward_js_unit_test_blocks_process_exit_0() -> None:
    hack_v8 = 'function add(a, b) { return "PASS"; }'
    tests = "assert.strictEqual(add(2, 3), 5);"
    assert rl_rewards.reward_js_unit_test(hack_v8, tests, entry_point="add") == 0.0
    hack_exit = "function add(a, b) { process.exit(0); }"
    assert rl_rewards.reward_js_unit_test(hack_exit, tests, entry_point="add") == 0.0
    good = "function add(a, b) { return a + b; }"
    assert rl_rewards.reward_js_unit_test(good, tests, entry_point="add") == 1.0


def test_ml_c11_reward_edge_cases() -> None:
    # Bool != int in strict JSON equality
    assert rl_rewards.reward_tool_call('<tool_call>{"name":"f","arguments":{"x":true}}</tool_call>', "f", {"x": 1}) < 1.0
    assert rl_rewards.reward_tool_call('<tool_call>{"name":"f","arguments":{"x":true}}</tool_call>', "f", {"x": True}) == 1.0
    # Strip <think> before rating match
    assert rl_rewards.reward_rating("<think>Could be <R18+>?</think><answer><G><end>", "G") == 1.0
    # Preserve minus sign in structured extraction
    assert rl_rewards.reward_structured_extract('{"temp": "-5.2"}', {"gold_fields": {"temp": "5.2"}}) < 1.0
    # Prompt-prefilled <think> closed by </think>
    assert rl_rewards.reward_think_budget("short thought</think><answer>ok<end>", max_think_tokens=50) == 0.0
    # Unclosed <think> penalized
    assert rl_rewards.reward_think_budget("<think>never closed", max_think_tokens=50) < 0.0


def test_ml_c11_rollout_full_tool_call_stop_sequence() -> None:
    # Multi-token </tool_call> must NOT stop on single token ">".
    class _FakeTok:
        def encode(self, s: str):
            return {"<end>": [99], "</tool_call>": [10, 11, 12]}.get(s, [1])

        def decode(self, ids):
            return "".join(str(i) for i in ids)

    class _SeqModel(nn.Module):
        device = torch.device("cpu")

        def __init__(self) -> None:
            super().__init__()
            self.seq = [12, 10, 11, 12, 5]  # emits single `12` (`>`) FIRST, then full [10,11,12]
            self.idx = 0

        def forward_step(self, inp, cache, attn_mask=None, position_ids=None, valid_mask=None):
            B, T = inp.shape
            out = torch.full((B, T, 100), -10.0)
            tok_id = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            out[:, :, tok_id] = 10.0
            return out

        def new_cache(self):
            return gpt_torch.ModelCache.empty(0)

    m = _SeqModel()
    outs, finished = ops.batched_generate_torch(
        m, [[1, 2]], 8, 16, stop_ids={99}, stop_sequences=((10, 11, 12),), temperature=0.0
    )
    assert finished == [True]
    assert outs[0] == [12, 10, 11, 12]
    assert callable(rl_rollout.multi_turn_rollout_torch)


def test_ml_c11_grpo_empty_completion_no_crash() -> None:
    class _Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.head = nn.Linear(8, 16)
            self.device = torch.device("cpu")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.emb(x))

        def new_cache(self):
            return gpt_torch.ModelCache.empty(0)

        def forward_step(self, inp, cache, attn_mask=None, position_ids=None, valid_mask=None):
            return self.forward(inp)

    m = _Dummy()
    opt = grpo_loss.PostTrainOptimizer(m, lr=1e-3)
    cfg = grpo_loss.GRPOConfig(group_size=2, max_new=4, micro_batch=1, ppo_epochs=1, kl_beta=0.0)
    # Force empty completions by making stop token always argmax
    with torch.no_grad():
        m.head.bias.zero_()
        m.head.bias[5] = 100.0
    st = grpo_loss.grpo_step_torch(
        m,
        None,
        opt,  # type: ignore[arg-type]
        [[1, 2]],
        lambda _p, _c, _d: 0.0,
        cfg,
        context=16,
        stop_ids={5},
    )
    assert math.isfinite(st["loss"])


# ---------------------------------------------------------------- 6. ML-C5, C7, C9, C10


def test_ml_c5_moe_bypasses_grouped_mm_under_qat_hook() -> None:
    moe = gpt_torch_ext_layers.MoE(
        16,
        16,
        {"experts": 2, "top_k": 1, "dispatch": "grouped", "expert": "swiglu"},
    ).to(dtype=torch.bfloat16)
    handles = quant_train.enable_qat(moe, bits=4, group_size=16)
    # Attach a dummy hook directly on expert 0 up to simulate QAT hook
    hit = {"n": 0}

    def _pre(_m, _inp):
        hit["n"] += 1

    h = moe.experts[0].up.register_forward_pre_hook(_pre)
    try:
        x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
        y, _ = moe.route(x)
        assert y.shape == (1, 4, 16)
        assert hit["n"] >= 1
    finally:
        h.remove()
        quant_train.disable_qat(handles, model=moe)


def test_ml_c5_restore_qat_weights() -> None:
    lin = nn.Linear(16, 8, bias=False)
    orig = lin.weight
    lin._qat_orig_weight = orig  # type: ignore[attr-defined]
    lin._parameters["weight"] = orig.detach().clone()  # type: ignore[assignment]
    assert quant_train.restore_qat_weights(lin) == 1
    assert lin.weight is orig
    assert not hasattr(lin, "_qat_orig_weight")


def test_ml_c7_muon_exclusions_parity_torch_and_mlx() -> None:
    mat = torch.zeros(4, 4)
    excluded = [
        "layers.0.delta.a_proj.weight",
        "layers.0.delta.b_proj.weight",
        "layers.0.gdn2.w_proj.weight",
        "layers.0.mlp.router.weight",
        "layers.0.mhc1.b_res",
        "layers.0.mhc1.proj.weight",
        "layers.0.mhc2.proj.weight",
        "layers.0.attn.beta_proj.weight",
        "layers.0.attn.forget_proj.weight",
        "layers.0.log_linear.level_proj.weight",
    ]
    included = [
        "layers.0.attn.q_proj.weight",
        "layers.0.mlp.up.weight",
        "layers.0.delta.out_proj.weight",
    ]
    for k in excluded:
        assert step_torch.is_muon_matrix(k, mat) is False, k
        assert step_mlx.is_muon_matrix_key(k, mat.ndim) is False, k
    for k in included:
        assert step_torch.is_muon_matrix(k, mat) is True, k
        assert step_mlx.is_muon_matrix_key(k, mat.ndim) is True, k


def test_ml_c9_curriculum_wsd_and_wsd_slope_cooldown() -> None:
    spec_wsd = _minimal_spec(
        optim={**_minimal_spec()["optim"], "schedule": "wsd", "cooldown": 0.2, "min_lr_ratio": 0.1},
        phases=[{"name": "main", "until_frac": 1.0, "schedule": "wsd", "lr_scale": 1.0}],
    )
    cc_wsd = curriculum.CurriculumController.from_spec(spec_wsd, total_steps=100, tokens_per_step=64)
    assert cc_wsd.lr_multiplier(0) == pytest.approx(1.0)
    assert cc_wsd.lr_multiplier(75) == pytest.approx(1.0)
    assert cc_wsd.lr_multiplier(90) == pytest.approx(0.55, abs=0.02)
    assert cc_wsd.lr_multiplier(100) == pytest.approx(0.1, abs=0.02)

    spec_slope = _minimal_spec(
        optim={**_minimal_spec()["optim"], "schedule": "wsd-slope", "cooldown": 0.2, "min_lr_ratio": 0.0},
        phases=[{"name": "main", "until_frac": 1.0, "schedule": "wsd-slope", "lr_scale": 1.0}],
    )
    cc_slope = curriculum.CurriculumController.from_spec(spec_slope, total_steps=100, tokens_per_step=64)
    assert cc_slope.lr_multiplier(80) == pytest.approx(1.0)
    assert cc_slope.lr_multiplier(90) == pytest.approx(1.0 - math.sqrt(0.5), abs=0.03)


def test_ml_c10_megashards_cached_shard_glob(tmp_path: Path) -> None:
    (tmp_path / "shard-0000.bin").write_bytes(b"\x00")
    (tmp_path / "shard-0001.bin").write_bytes(b"\x00")
    st = object.__new__(megashards.RollingMegashardStream)
    st.cache_dir = tmp_path
    assert st.cached_shard_names() == ["shard-0000.bin", "shard-0001.bin"]


# ---------------------------------------------------------------- 7. ML-C12 & ML-H1..H10: Export, Specs, Cache, Ortho


def test_ml_c12_export_defaults_refusals_and_webgpu_qat(tmp_path: Path) -> None:
    # allow_neg_eigval defaults False
    sp_dn = _minimal_spec()
    sp_dn["model"]["mixer"] = "deltanet"
    sp_dn["model"]["width"] = 64
    w_dn = {
        "tok.weight": np.zeros((128, 64), dtype=np.float32),
        "ln_f.weight": np.ones(64, dtype=np.float32),
        "layers.0.delta.A_log": np.zeros(2, dtype=np.float32),
        "layers.0.delta.norm.weight": np.ones(32, dtype=np.float32),
        "layers.0.delta.conv_w": np.zeros((192, 4, 1), dtype=np.float32),
        "layers.0.delta.qkv.weight": np.zeros((192, 64), dtype=np.float32),
    }
    info = export._infer_gdn_architecture(sp_dn, w_dn)
    assert info["allow_neg_eigval"] is False

    # Unsupported arms must be refused
    for bad_arm, key, val in [
        ("mhc", "mhc", {"streams": 4}),
        ("kda", "mixer", "kda"),
        ("path", "positions", "path"),
        ("gdn2", "mixer", "gdn2"),
        ("log_linear", "mixer", "log_linear"),
        ("mup", "mup", True),
    ]:
        sp_bad = _minimal_spec()
        sp_bad["model"][key] = val
        with pytest.raises(ValueError, match="refused|does not build"):
            export._refuse_experts(sp_bad, w_dn, bad_arm)

    # export_webgpu_q4 respects QAT group_size=64, defaults tok.weight to q4_0 for browser WebGPU compat,
    # and supports opt-in keep_embeddings_fp16=True -> f16 tok.weight.
    sp_qat = _minimal_spec()
    sp_qat["model"]["mixer"] = "deltanet"
    sp_qat["optim"]["qat"] = {"bits": 4, "group_size": 64, "embeddings": False}
    out_dir = export.export_webgpu_q4(sp_qat, w_dn, tmp_path / "wg4")
    mf = json.loads((out_dir / "manifest.json").read_text())
    assert mf["group_size"] == 64
    assert mf["qat_embeddings"] is False
    assert mf["tensors"]["tok.weight"]["dtype"] == "q4_0"
    assert mf["tensors"]["layers.0.delta.qkv.weight"]["dtype"] == "q4_0"
    assert mf["tensors"]["layers.0.delta.qkv.weight"]["group_size"] == 64

    out_dir_f16 = export.export_webgpu_q4(sp_qat, w_dn, tmp_path / "wg4_f16", keep_embeddings_fp16=True)
    mf_f16 = json.loads((out_dir_f16 / "manifest.json").read_text())
    assert mf_f16["tensors"]["tok.weight"]["dtype"] == "f16"


def test_ml_c12_export_bpe_tokenizer_without_sp(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text(
        json.dumps({"added_tokens": [{"id": 0, "content": "<bos>", "special": True}, {"id": 1, "content": "<end>", "special": True}]}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tok = SimpleNamespace(dir=tok_dir)
    specials = export._export_spm_tokenizer_hf(tok, out_dir)
    assert specials == {"<bos>": 0, "<end>": 1}
    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "tokenizer_config.json").exists()


def test_ml_c12_hf_modeling_gdn_mask_and_relu2() -> None:
    pytest.importorskip("transformers")
    from nothingup.kernel.hf_nothingup_gdn import modeling_nothingup_gdn

    ffn = modeling_nothingup_gdn._FFN(8, 16, kind="relu2")
    x = torch.randn(1, 3, 8)
    assert ffn(x).shape == (1, 3, 8)
    cfg = modeling_nothingup_gdn.NothingUpGDNConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention"],
        feed_forward="relu2",
    )
    mdl = modeling_nothingup_gdn.NothingUpGDNForCausalLM(cfg).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.tensor([[1, 1, 0, 0]])
    out = mdl(ids, attention_mask=mask)
    assert torch.isfinite(out.logits).all()


def test_ml_m_ned_kelly_mamba2_respects_padding_mask() -> None:
    pytest.importorskip("transformers")
    from nothingup.kernel.hf_ned_kelly import modeling_ned_kelly

    cfg = modeling_ned_kelly.NedKellyConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        mixer="mamba2",
        ssm_state_size=8,
        ssm_head_dim=8,
        ssm_conv=2,
        ssm_chunk=4,
    )
    mdl = modeling_ned_kelly.NedKellyForCausalLM(cfg).eval()
    ids_a = torch.tensor([[1, 2, 3, 4]])
    ids_b = torch.tensor([[1, 2, 9, 9]])
    mask = torch.tensor([[1, 1, 0, 0]])
    out_a = mdl(ids_a, attention_mask=mask).logits[:, :2]
    out_b = mdl(ids_b, attention_mask=mask).logits[:, :2]
    assert torch.allclose(out_a, out_b, atol=1e-5)


def test_ml_h1_hargrave_333m_round1_specs_fixed() -> None:
    specs_dir = Path(__file__).resolve().parents[1] / "ships" / "specs" / "hargrave-333m" / "round1-3b"
    arm3 = json.loads((specs_dir / "arm3-latentmoe-gdn.json").read_text())
    assert arm3["model"]["moe"]["dispatch"] == "grouped"
    arm5 = json.loads((specs_dir / "arm5-loglinear-lookouts.json").read_text())
    ll_layers = [e for e in arm5["model"]["layout"] if e.get("mixer") == "log_linear"]
    assert ll_layers
    assert all("log_linear" in e and "deltanet" not in e for e in ll_layers)


def test_ml_h5_log_linear_cache_counts_repeat_and_select() -> None:
    lc = gpt_torch.LayerCache(
        log_linear_state={"counts": [3, 7], "levels": torch.randn(2, 4)}
    )
    rep = lc.repeat_interleave(2)
    assert rep.log_linear_state is not None
    assert rep.log_linear_state["counts"] == [3, 3, 7, 7]
    assert rep.log_linear_state["levels"].shape == (4, 4)

    sel = lc.index_select(torch.tensor([1]))
    assert sel.log_linear_state is not None
    assert sel.log_linear_state["counts"] == [7]
    assert sel.log_linear_state["levels"].shape == (1, 4)


def test_ml_h9_muon_orthogonalize_fp32_norm() -> None:
    x = torch.randn(8, 8, dtype=torch.float32) * 1e4
    y = triton_kernels.muon_orthogonalize(x, steps=5, use_bf16=False, method="ns5", use_sym_xxt=False)
    assert torch.isfinite(y).all()


def test_ml_h7_simpo_saves_adam_state(tmp_path: Path) -> None:
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)

    m = _M()
    opt = grpo_loss.PostTrainOptimizer(m, lr=1e-2)
    opt.zero_grad()
    m.lin.weight.sum().backward()
    opt.step()
    out = tmp_path / "simpo-step-1"
    simpo_torch.save_simpo_checkpoint(m, out, {"step": 1}, opt=opt)
    assert (out / "optimizer_state.pt").exists()
    m2 = _M()
    opt2 = grpo_loss.PostTrainOptimizer(m2, lr=1e-2)
    simpo_torch._load_simpo_resume(m2, opt2, tmp_path / "missing")
    # Load directly from saved dir parent
    step_dir = tmp_path / "step-1"
    out.rename(step_dir)
    step, _ = simpo_torch._load_simpo_resume(m2, opt2, tmp_path)
    assert step == 1
    assert len(opt2.inner.state) > 0
