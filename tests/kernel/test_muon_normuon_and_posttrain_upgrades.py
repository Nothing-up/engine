"""Unit tests for Muon 2026 optimizer upgrades and frontier post-training methods.

Covers:
1. NorMuon row-wise second-moment damping + exact Frobenius norm preservation + checkpoint roundtrip.
2. Cautious Weight Decay (zero decay where u * p <= 0, active decay where u * p > 0).
3. MuonClip / apply_qk_clip on fused `qkv` (leaving V untouched) and separate GQA `q_proj`/`k_proj`.
4. APO-zero preference objective (independent chosen/rejected gradients, missing-ref guard, legacy parity).
5. GSPO sequence-level ratio clipping (closed-form check, per-token gradient flow, masked zeros).
6. DAPO Dynamic Sampling in `grpo_step_torch` (both self-resample and `extra_prompts_fn` paths).
7. On-Policy Distillation (`reverse_kl` k3 & `direct_opd`, exact zero at match, bypass at `opd_alpha=0.0`).
8. Spec validation (`MuonSpec`, `RLSpec`) and advisory `stage3_frontier_experiments`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ValidationError

from nothingup.kernel import grpo_loss, grpo_torch, simpo_torch, step_torch
from nothingup.kernel.spec import MuonSpec, RLSpec


def _make_tiny_lm(seed: int = 0, vocab: int = 24, width: int = 16) -> nn.Module:
    torch.manual_seed(seed)

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.device = torch.device("cpu")
            self.emb = nn.Embedding(vocab, width)
            self.ln = nn.LayerNorm(width)
            self.proj = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, vocab, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(self.emb(x) + 0.1 * self.proj(self.emb(x)))
            return self.head(h)

    return _TinyLM()


# ---------------------------------------------------------------- Part 1: Muon 2026


def test_normuon_frobenius_preservation_and_outlier_damping() -> None:
    torch.manual_seed(11)
    key = "layers.0.mlp.up.weight"
    p_base = torch.randn(16, 12, dtype=torch.float32)
    # Create an update gradient dominated by row 0
    g = torch.randn(16, 12, dtype=torch.float32) * 0.1
    g[0] *= 25.0

    # Compare vanilla Muon vs NorMuon using a deterministic identity-like stub for _orth
    # so we can assert exact closed-form Frobenius norm preservation and row-wise damping.
    p_van = p_base.clone()
    p_nor = p_base.clone()
    m_van = step_torch.Muon(lr=0.05, momentum=0.0, weight_decay=0.0, nesterov=False)
    m_nor = step_torch.Muon(
        lr=0.05, momentum=0.0, weight_decay=0.0, nesterov=False, normuon=True, normuon_beta2=0.9
    )

    with patch.object(step_torch.Muon, "_orth", side_effect=lambda us, use_bf16: [u.clone() for u in us]):
        # Step 1: v2 initialized from u^2, bias-corrected v_hat == s
        m_van.apply({key: g}, {key: p_van})
        m_nor.apply({key: g}, {key: p_nor})

    scale = max(1.0, 16 / 12) ** 0.5
    du_van = (p_base - p_van) / (0.05 * scale)
    du_nor = (p_base - p_nor) / (0.05 * scale)

    # Exact Frobenius norm preservation
    assert torch.allclose(du_nor.norm(), du_van.norm(), atol=1e-5, rtol=1e-5)
    # Outlier row 0 is strongly damped relative to vanilla Muon
    assert du_nor[0].norm().item() < du_van[0].norm().item() * 0.35
    # Non-outlier row energy rises proportionally
    assert du_nor[1:].norm().item() > du_van[1:].norm().item()
    assert torch.isfinite(p_nor).all()

    # Exact state_flat() / load_flat() roundtrip including .v2
    assert key in m_nor.v2
    assert m_nor.v2[key].shape == (16, 1)
    flat = m_nor.state_flat()
    assert f"muon:{key}.v2" in flat
    m_restored = step_torch.Muon(
        lr=0.05, momentum=0.0, weight_decay=0.0, nesterov=False, normuon=True, normuon_beta2=0.9
    )
    m_restored.load_flat(flat, torch.device("cpu"))
    assert m_restored.step == m_nor.step
    assert torch.allclose(m_restored.v[key], m_nor.v[key])
    assert torch.allclose(m_restored.v2[key], m_nor.v2[key])

    # Legacy checkpoint without .v2 loads cleanly
    legacy_flat = {k: v for k, v in flat.items() if not k.endswith(".v2")}
    m_legacy = step_torch.Muon(lr=0.05, momentum=0.0, weight_decay=0.0, nesterov=False, normuon=True)
    m_legacy.load_flat(legacy_flat, torch.device("cpu"))
    assert m_legacy.v2 == {}


def test_normuon_split_qkv_and_spec_wiring() -> None:
    torch.manual_seed(3)
    key = "layers.0.delta.qkv.weight"
    p = torch.randn(36, 12, dtype=torch.float32)  # 3 splits of (12, 12)
    g = torch.randn(36, 12, dtype=torch.float32)
    ms = MuonSpec.model_validate(
        {
            "lr": 1e-3,
            "momentum": 0.95,
            "weight_decay": 0.01,
            "decoupled_wd": True,
            "rms_match": True,
            "normuon": True,
            "normuon_beta2": 0.9,
            "cautious_wd": True,
            "qk_clip_tau": 100.0,
        }
    )
    assert ms.normuon is True
    assert ms.normuon_beta2 == 0.9
    assert ms.cautious_wd is True
    assert ms.qk_clip_tau == 100.0

    with pytest.raises(ValidationError):
        MuonSpec.model_validate({"normuon_beta2": 1.0})
    with pytest.raises(ValidationError):
        MuonSpec.model_validate({"normuon_beta2": 0.0})
    with pytest.raises(ValidationError):
        MuonSpec.model_validate({"qk_clip_tau": -5.0})

    optim_cfg = {
        "name": "adamw+muon",
        "muon": ms.model_dump(exclude_none=True),
    }
    muon, mkeys = step_torch.make_muon(optim_cfg, {key: p}, lambda _msg: None)
    assert muon is not None
    assert key in mkeys
    assert muon.normuon is True
    assert muon.normuon_beta2 == pytest.approx(0.9)
    assert muon.cautious_wd is True
    muon.apply({key: g}, {key: p})
    assert key in muon.v2
    assert muon.v2[key].shape == (36, 1)
    assert torch.isfinite(p).all()


def test_cautious_weight_decay_masks_opposing_signs() -> None:
    key = "layers.0.attn.proj.weight"
    p_init = torch.tensor(
        [
            [2.0, -2.0, 2.0, -2.0],
            [3.0, -3.0, 0.0, 3.0],
        ],
        dtype=torch.float32,
    )
    # After orthogonalization stub returns u == g:
    # u * p > 0 at (0,0), (0,1), (1,0), (1,1) -> should receive decay
    # u * p <= 0 at (0,2), (0,3), (1,2), (1,3) -> ZERO weight decay
    u_fixed = torch.tensor(
        [
            [1.0, -1.0, -1.0, 1.0],
            [0.5, -0.5, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    lr = 0.1
    wd = 0.5
    p_caut = p_init.clone()
    p_std = p_init.clone()
    m_caut = step_torch.Muon(
        lr=lr, momentum=0.0, weight_decay=wd, nesterov=False, decoupled_wd=True, cautious_wd=True
    )
    m_std = step_torch.Muon(
        lr=lr, momentum=0.0, weight_decay=wd, nesterov=False, decoupled_wd=True, cautious_wd=False
    )
    with patch.object(step_torch.Muon, "_orth", side_effect=lambda us, use_bf16: [u_fixed.clone() for _ in us]):
        m_caut.apply({key: u_fixed}, {key: p_caut})
        m_std.apply({key: u_fixed}, {key: p_std})

    scale = max(1.0, 2 / 4) ** 0.5  # 1.0
    expected_no_wd = p_init - lr * scale * u_fixed
    expected_with_wd = p_init * (1.0 - lr * wd) - lr * scale * u_fixed
    pos_mask = (u_fixed * p_init) > 0

    assert torch.allclose(p_caut[pos_mask], expected_with_wd[pos_mask], atol=1e-6)
    assert torch.allclose(p_caut[~pos_mask], expected_no_wd[~pos_mask], atol=1e-6)
    assert torch.allclose(p_std, expected_with_wd, atol=1e-6)


def test_apply_qk_clip_fused_and_gqa() -> None:
    class _FusedAttn(nn.Module):
        def __init__(self, width: int = 8, heads: int = 2, head_dim: int = 4) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.qkv = nn.Linear(width, 3 * heads * head_dim, bias=False)

    class _GQAAttn(nn.Module):
        def __init__(self, width: int = 8, heads: int = 4, kv_heads: int = 2, head_dim: int = 2) -> None:
            super().__init__()
            self.heads = heads
            self.kv_heads = kv_heads
            self.head_dim = head_dim
            self.q_proj = nn.Linear(width, heads * head_dim, bias=False)
            self.k_proj = nn.Linear(width, kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(width, kv_heads * head_dim, bias=False)

    class _Block(nn.Module):
        def __init__(self, attn: nn.Module) -> None:
            super().__init__()
            self.attn = attn

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(_FusedAttn()), _Block(_GQAAttn()), _Block(_FusedAttn())])

    torch.manual_seed(5)
    model = _Model()
    qkv0_orig = model.layers[0].attn.qkv.weight.detach().clone()
    q1_orig = model.layers[1].attn.q_proj.weight.detach().clone()
    k1_orig = model.layers[1].attn.k_proj.weight.detach().clone()
    v1_orig = model.layers[1].attn.v_proj.weight.detach().clone()
    qkv2_orig = model.layers[2].attn.qkv.weight.detach().clone()

    tau = 100.0
    res = step_torch.apply_qk_clip(model, {0: 400.0, 1: 225.0, 2: 99.5}, tau=tau)
    assert set(res.keys()) == {0, 1}
    assert res[0] == pytest.approx(0.5, abs=1e-6)
    assert res[1] == pytest.approx((100.0 / 225.0) ** 0.5, abs=1e-6)

    # Layer 0 fused qkv: Q and K halved, V untouched
    w0 = model.layers[0].attn.qkv.weight
    assert torch.allclose(w0[:8], qkv0_orig[:8] * 0.5, atol=1e-6)
    assert torch.allclose(w0[8:16], qkv0_orig[8:16] * 0.5, atol=1e-6)
    assert torch.equal(w0[16:], qkv0_orig[16:])

    # Layer 1 GQA: q_proj & k_proj scaled, v_proj untouched
    g1 = res[1]
    assert torch.allclose(model.layers[1].attn.q_proj.weight, q1_orig * g1, atol=1e-6)
    assert torch.allclose(model.layers[1].attn.k_proj.weight, k1_orig * g1, atol=1e-6)
    assert torch.equal(model.layers[1].attn.v_proj.weight, v1_orig)

    # Layer 2 below tau: completely untouched
    assert torch.equal(model.layers[2].attn.qkv.weight, qkv2_orig)

    # Scalar max_logit <= tau is a safe no-op
    assert step_torch.apply_qk_clip(model, 50.0, tau=100.0) == {}
    with pytest.raises(ValueError):
        step_torch.apply_qk_clip(model, 200.0, tau=0.0)


# ---------------------------------------------------------------- Part 2: APO-zero


def test_apo_zero_independent_gradients_and_legacy_parity() -> None:
    # Even when rejected_lp is very low relative to chosen_lp (where DPO margin saturates),
    # APO-zero independently pushes chosen_lp UP (dL/d_chosen < 0) and rejected_lp DOWN (dL/d_rej > 0).
    c_lp = torch.tensor([-0.5, -0.4], requires_grad=True)
    r_lp = torch.tensor([-25.0, -30.0], requires_grad=True)
    ref_c = torch.tensor([-0.6, -0.5])
    ref_r = torch.tensor([-24.5, -29.8])

    cfg = simpo_torch.SimPOConfig(loss_mode="apo_zero", ref_kl_beta=1.5, sft_alpha=0.0, nll_anchor_coef=0.1)
    loss, st = simpo_torch.simpo_loss(c_lp, r_lp, cfg, ref_chosen_lp=ref_c, ref_rejected_lp=ref_r)
    exp_rw = 1.5 * (c_lp - ref_c)
    exp_rl = 1.5 * (r_lp - ref_r)
    exp_loss = (-torch.sigmoid(exp_rw) + torch.sigmoid(exp_rl)).mean() + 0.1 * (-c_lp).mean()
    assert torch.allclose(loss, exp_loss, atol=1e-6)
    assert "apo_chosen_sig" in st and "apo_rejected_sig" in st and "dpo_kl" in st
    assert all(isinstance(v, float) for v in st.values())

    loss.backward()
    assert c_lp.grad is not None and (c_lp.grad < 0).all()
    assert r_lp.grad is not None and (r_lp.grad > 0).all()

    # Missing reference logps must raise ValueError for apo_zero and kl_dpo
    with pytest.raises(ValueError):
        simpo_torch.simpo_loss(c_lp.detach(), r_lp.detach(), simpo_torch.SimPOConfig(loss_mode="apo_zero"))
    with pytest.raises(ValueError):
        simpo_torch.simpo_loss(c_lp.detach(), r_lp.detach(), simpo_torch.SimPOConfig(loss_mode="kl_dpo"))
    with pytest.raises(ValueError):
        simpo_torch.simpo_loss(c_lp.detach(), r_lp.detach(), simpo_torch.SimPOConfig(loss_mode="bogus"))

    # Legacy "auto" parity with explicit "simpo" and "kl_dpo"
    c2 = torch.tensor([-1.1, -0.7])
    r2 = torch.tensor([-1.6, -1.2])
    rc2 = torch.tensor([-1.0, -0.9])
    rr2 = torch.tensor([-1.5, -1.1])
    l_auto_simpo, _ = simpo_torch.simpo_loss(c2, r2, simpo_torch.SimPOConfig(loss_mode="auto", beta=2.0, gamma=0.5))
    l_exp_simpo, _ = simpo_torch.simpo_loss(c2, r2, simpo_torch.SimPOConfig(loss_mode="simpo", beta=2.0, gamma=0.5))
    assert torch.equal(l_auto_simpo, l_exp_simpo)

    l_auto_dpo, _ = simpo_torch.simpo_loss(
        c2, r2, simpo_torch.SimPOConfig(loss_mode="auto", ref_kl_beta=1.2), ref_chosen_lp=rc2, ref_rejected_lp=rr2
    )
    l_exp_dpo, _ = simpo_torch.simpo_loss(
        c2, r2, simpo_torch.SimPOConfig(loss_mode="kl_dpo", ref_kl_beta=1.2), ref_chosen_lp=rc2, ref_rejected_lp=rr2
    )
    assert torch.equal(l_auto_dpo, l_exp_dpo)


# ---------------------------------------------------------------- Part 3: GSPO


def test_gspo_sequence_level_clipping_and_gradient_flow() -> None:
    # Sequence 0: adv=+1.0, mean log-ratio=+0.4 -> ratio=exp(0.4)~1.4918 > 1+eps_hi=1.28 -> clipped!
    # Sequence 1: adv=-1.0, mean log-ratio=+0.1 -> ratio=exp(0.1)~1.1052 inside [0.8, 1.28] -> unclipped!
    logps = torch.tensor(
        [
            [-1.0, -0.8, -1.2, -9.9],
            [-0.9, -1.1, -9.9, -9.9],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    old_logps = torch.tensor(
        [
            [-1.4, -1.2, -1.6, -9.9],
            [-1.0, -1.2, -9.9, -9.9],
        ],
        dtype=torch.float32,
    )
    comp_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    advantages = torch.tensor([1.0, -1.0], dtype=torch.float32)

    cfg = grpo_loss.GRPOConfig(
        gspo=True, dr_grpo=False, clip_eps=0.2, clip_eps_high=0.28, kl_beta=0.0, max_new=4
    )
    loss, st = grpo_loss.dr_grpo_loss(logps, old_logps, None, comp_mask, advantages, cfg)

    r0 = math.exp(0.4)
    r1 = math.exp(0.1)
    p0 = -min(r0 * 1.0, 1.28 * 1.0)
    p1 = -min(r1 * -1.0, r1 * -1.0)
    exp_loss = (3.0 * p0 + 2.0 * p1) / 5.0
    assert loss.item() == pytest.approx(exp_loss, abs=1e-5)
    assert st["clip_frac"] == pytest.approx(0.5, abs=1e-6)  # 1 of 2 sequences clipped

    loss.backward()
    assert logps.grad is not None
    # Masked tokens receive exact 0.0 grad
    assert logps.grad[0, 3].item() == 0.0
    assert logps.grad[1, 2].item() == 0.0
    assert logps.grad[1, 3].item() == 0.0
    # Sequence 0 is clipped at upper bound with positive advantage -> zero grad
    assert torch.allclose(logps.grad[0, :3], torch.zeros(3), atol=1e-6)
    # Sequence 1 is unclipped with negative advantage -> equal positive grad pushing logp down
    expected_g1 = (1.0 * r1) / 5.0
    assert torch.allclose(logps.grad[1, :2], torch.full((2,), expected_g1), atol=1e-5)

    # Confirm gspo=False uses token-level clipping (seq 0 token ratio == exp(0.4) too; vary tokens to differentiate)
    lp_tok = torch.tensor([[-0.5, -1.5, -1.0]], requires_grad=True)
    old_tok = torch.tensor([[-1.0, -1.0, -1.0]])  # token log-ratios [+0.5, -0.5, 0.0] -> mean 0.0!
    m_tok = torch.ones(1, 3)
    adv_tok = torch.tensor([1.0])
    _, st_gspo = grpo_loss.dr_grpo_loss(
        lp_tok, old_tok, None, m_tok, adv_tok, grpo_loss.GRPOConfig(gspo=True, clip_eps=0.2, clip_eps_high=0.28, kl_beta=0.0)
    )
    _, st_tok = grpo_loss.dr_grpo_loss(
        lp_tok, old_tok, None, m_tok, adv_tok, grpo_loss.GRPOConfig(gspo=False, clip_eps=0.2, clip_eps_high=0.28, kl_beta=0.0)
    )
    assert st_gspo["clip_frac"] == 0.0  # mean ratio is 1.0 -> unclipped
    assert st_tok["clip_frac"] == pytest.approx(2.0 / 3.0, abs=1e-6)  # 2 of 3 tokens clipped


# ---------------------------------------------------------------- Part 4: DAPO Dynamic Sampling


def test_dapo_dynamic_sampling_recovers_zero_var_groups() -> None:
    model = _make_tiny_lm(seed=42)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    w_before = model.proj.weight.detach().clone()

    prompts = [[1, 2, 3], [4, 5, 6]]
    cfg = grpo_loss.GRPOConfig(
        group_size=2,
        max_new=4,
        ppo_epochs=1,
        kl_beta=0.0,
        dynamic_sampling=True,
        dynamic_sampling_max_rounds=3,
        filter_zero_var=True,
    )

    # Track calls per prompt index: round 1 gives zero-variance on BOTH prompts;
    # round 2 gives non-zero variance so both groups recover and step the optimizer!
    call_counts: dict[int, int] = {}

    def _reward_fn(pi: int, comp: list[int], done: bool) -> float:
        c = call_counts.get(pi, 0)
        call_counts[pi] = c + 1
        # First group (2 rollouts): constant 0.5 (zero variance)
        if c < 2:
            return 0.5
        # Retry group (next 2 rollouts): alternating 0.0 / 1.0 (non-zero variance!)
        return 1.0 if (c % 2 == 0) else 0.0

    def _fake_gen(m, ps, max_new, ctx, **kwargs):
        G = int(kwargs.get("group_size", 1))
        n = len(ps) * G
        return (
            [[7, 8, 9] for _ in range(n)],
            [True] * n,
            [[-1.0, -1.0, -1.0] for _ in range(n)],
        )

    with patch.object(grpo_loss.ops, "batched_generate_torch", side_effect=_fake_gen):
        st = grpo_torch.grpo_step_torch(model, None, opt, prompts, _reward_fn, cfg, context=16, seed=7)

    assert st["active_groups"] == 2
    assert st["dynamic_sampling_rounds"] == 2.0
    assert st["dynamic_sampling_dropped_groups"] == 2.0
    assert st["tokens"] > 0
    assert not torch.equal(model.proj.weight, w_before)

    # Also test extra_prompts_fn replacement path
    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-3)
    extra_called = []

    def _always_zv(pi: int, comp: list[int], done: bool) -> float:
        return 0.0

    def _extra_prompts(round_idx: int, needed: int):
        extra_called.append((round_idx, needed))
        counter = {"k": 0}

        def _extra_rf(pi: int, comp: list[int], done: bool) -> float:
            val = float(counter["k"] % 2)
            counter["k"] += 1
            return val

        return [[10 + i, 11] for i in range(needed)], _extra_rf

    with patch.object(grpo_loss.ops, "batched_generate_torch", side_effect=_fake_gen):
        st2 = grpo_torch.grpo_step_torch(
            model,
            None,
            opt2,
            [[1, 2], [3, 4]],
            _always_zv,
            cfg,
            context=16,
            seed=99,
            extra_prompts_fn=_extra_prompts,
        )
    assert extra_called == [(1, 2)]
    assert st2["active_groups"] == 2
    assert st2["dynamic_sampling_rounds"] == 2.0


# ---------------------------------------------------------------- Part 5: OPD / Direct-OPD


def test_on_policy_distillation_reverse_kl_and_direct_opd() -> None:
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    s_same = torch.tensor([[-1.0, -0.5, -9.0], [-0.8, -1.2, -0.4]], requires_grad=True)
    t_same = s_same.detach().clone()

    # Exact 0.0 when student == teacher
    loss_eq, st_eq = grpo_torch.on_policy_distill_loss(s_same, t_same, mask, mode="reverse_kl")
    assert loss_eq.item() == pytest.approx(0.0, abs=1e-7)
    assert st_eq["opd_tokens"] == 5.0

    # Strictly positive when diverged + finite non-zero gradients
    t_div = t_same + torch.tensor([[0.4, -0.3, 5.0], [0.2, 0.6, -0.5]])
    loss_div, _ = grpo_torch.on_policy_distill_loss(s_same, t_div, mask, mode="reverse_kl")
    assert loss_div.item() > 0.0
    loss_div.backward()
    assert s_same.grad is not None and torch.isfinite(s_same.grad).all()
    assert s_same.grad[0, 2].item() == 0.0

    # direct_opd exact closed-form match
    s_dir = torch.tensor([[-1.0, -0.5, -9.0], [-0.8, -1.2, -0.4]], requires_grad=True)
    t_post = torch.tensor([[-0.5, -0.2, 0.0], [-0.4, -1.5, -0.1]])
    t_pre = torch.tensor([[-1.0, -0.4, 0.0], [-0.6, -1.0, -0.3]])
    loss_dir, _ = grpo_torch.on_policy_distill_loss(
        s_dir, t_post, mask, mode="direct_opd", teacher_base_logps=t_pre
    )
    exp_dir = -(s_dir * (t_post - t_pre) * mask).sum() / 5.0
    assert torch.allclose(loss_dir, exp_dir, atol=1e-6)
    loss_dir.backward()
    assert s_dir.grad is not None and s_dir.grad[0, 2].item() == 0.0

    # Bypass when opd_alpha == 0.0 in dr_grpo_loss
    old_lp = s_dir.detach()
    adv = torch.tensor([1.0, -1.0])
    l_no_opd, st_no_opd = grpo_loss.dr_grpo_loss(
        s_dir.detach(), old_lp, None, mask, adv, grpo_loss.GRPOConfig(opd_alpha=0.0, kl_beta=0.0), teacher_logps=t_post
    )
    l_with_opd, st_with_opd = grpo_loss.dr_grpo_loss(
        s_dir.detach(),
        old_lp,
        None,
        mask,
        adv,
        grpo_loss.GRPOConfig(opd_alpha=0.5, opd_mode="reverse_kl", kl_beta=0.0),
        teacher_logps=t_post,
    )
    assert "opd_loss" not in st_no_opd
    assert "opd_loss" in st_with_opd and st_with_opd["opd_loss"] > 0.0
    assert l_with_opd.item() > l_no_opd.item()

    # End-to-end grpo_step_torch with teacher_model + teacher_base_model
    student = _make_tiny_lm(seed=1)
    teacher = _make_tiny_lm(seed=2)
    teacher_base = _make_tiny_lm(seed=3)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    cfg = grpo_loss.GRPOConfig(
        group_size=2, max_new=3, ppo_epochs=1, kl_beta=0.0, opd_alpha=0.25, opd_mode="direct_opd"
    )

    def _fake_gen(m, ps, max_new, ctx, **kwargs):
        G = int(kwargs.get("group_size", 1))
        n = len(ps) * G
        return [[5, 6, 7] for _ in range(n)], [True] * n, [[-2.0, -2.0, -2.0] for _ in range(n)]

    call_idx = {"i": 0}

    def _rf(pi: int, comp: list[int], done: bool) -> float:
        call_idx["i"] += 1
        return float(call_idx["i"] % 2)

    with patch.object(grpo_loss.ops, "batched_generate_torch", side_effect=_fake_gen):
        st_step = grpo_torch.grpo_step_torch(
            student,
            None,
            opt,
            [[1, 2, 3]],
            _rf,
            cfg,
            context=16,
            teacher_model=teacher,
            teacher_base_model=teacher_base,
        )
    assert "opd_loss" in st_step and math.isfinite(st_step["opd_loss"])


# ---------------------------------------------------------------- Part 6: RLSpec & Flagship Advisory


def test_rlspec_frontier_fields_and_flagship_advisory() -> None:
    rs = RLSpec.model_validate(
        {
            "mode": "grpo",
            "loss_mode": "apo_zero",
            "gspo": True,
            "dynamic_sampling": True,
            "dynamic_sampling_max_rounds": 4,
            "opd_alpha": 0.25,
            "opd_mode": "direct_opd",
        }
    )
    assert rs.loss_mode == "apo_zero"
    assert rs.gspo is True
    assert rs.dynamic_sampling is True
    assert rs.dynamic_sampling_max_rounds == 4
    assert rs.opd_alpha == 0.25
    assert rs.opd_mode == "direct_opd"

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import make_hargrave_phaseb_bicameral as mhp

    bundle = mhp.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    adv = bundle["stage3_frontier_experiments"]
    assert set(adv.keys()) == {"stage3a_opd", "stage3b_apo_zero", "stage3c_gspo_dapo"}
    assert adv["stage3a_opd"]["opd_alpha"] == 0.25
    assert adv["stage3b_apo_zero"]["loss_mode"] == "apo_zero"
    assert adv["stage3c_gspo_dapo"]["gspo"] is True
    assert adv["stage3c_gspo_dapo"]["dynamic_sampling"] is True
    # Existing locked configs untouched
    assert bundle["kl_dpo_config"]["mode"] == "kl_dpo"
    assert bundle["grpo_config"]["mode"] == "grpo"
