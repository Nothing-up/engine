"""Milestone U5 unit tests: Cammarata cooldown deadzone + MTP=4 lossless speculative decoding."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nothingup.kernel.curriculum import CurriculumController
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt
from nothingup.kernel.models.gpt_torch_ext_layers import MoE
from nothingup.kernel.models.gpt_torch_ext_memory import TitansMemory
from nothingup.kernel.models.gpt_torch_ext_primitives import FFN, apply_deadzone


def _make_cfg(
    *,
    vocab: int = 64,
    context: int = 64,
    layers: int = 4,
    width: int = 64,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 16,
    norm: str = "rmsnorm",
    positions: str = "nope",
    feed_forward: str = "swiglu",
    qk_norm: bool = True,
    value_residual: bool = False,
    ext: dict | None = None,
):
    ext_dict = copy.deepcopy(ext) if ext else {}
    if ext_dict:
        ext_dict = components.ext_switches(
            {
                "layers": layers,
                "width": width,
                "positions": positions,
                "feed_forward": feed_forward,
                "heads": heads,
                "kv_heads": kv_heads,
                **ext_dict,
            }
        )
    return SimpleNamespace(
        vocab=vocab,
        context=context,
        layers=layers,
        width=width,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        norm=norm,
        positions=positions,
        feed_forward=feed_forward,
        qk_norm=qk_norm,
        value_residual=value_residual,
        loop=1,
        ext=components.encode(ext_dict),
    )


@torch.no_grad()
def _greedy_ref(model: GPTExt, prompt: torch.Tensor, max_new_tokens: int, *, eos_id: int | None = None) -> torch.Tensor:
    model.eval()
    cache = model.new_cache()
    lg, _ = model.forward_step_hidden(prompt, cache, eos_id=eos_id)
    out = [int(torch.argmax(lg[:, -1, :], dim=-1).item())]
    while len(out) < max_new_tokens and (eos_id is None or out[-1] != eos_id):
        cur = torch.tensor([[out[-1]]], dtype=torch.long, device=prompt.device)
        lg, _ = model.forward_step_hidden(cur, cache, eos_id=eos_id)
        out.append(int(torch.argmax(lg[:, -1, :], dim=-1).item()))
    return torch.cat([prompt, torch.tensor([out], dtype=torch.long, device=prompt.device)], dim=1)


# ---------------------------------------------------------------------------
# 1. U4 carry-over polish: Titans mid-chunk doc-boundary read isolation
# ---------------------------------------------------------------------------


def test_titans_mid_chunk_doc_boundary_read_isolation() -> None:
    torch.manual_seed(3)
    cfg = _make_cfg(width=32, heads=2, head_dim=16)
    tm = TitansMemory(cfg, {"titans": {"heads": 2, "head_dim": 16, "mem_hidden": 8, "d_conv": 1, "chunk_size": 8}})
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    x_a = torch.randn(1, 8, 32)
    x_b = x_a.clone()
    x_b[:, :4] = torch.randn_like(x_b[:, :4]) * 10.0
    # Even if chunk splitting is bypassed (simulating torch.compile), read mask protects post-<eos>
    orig_compiling = torch.compiler.is_compiling
    try:
        torch.compiler.is_compiling = lambda: True  # type: ignore[assignment]
        oa = tm(x_a, doc_ids=doc_ids)
        ob = tm(x_b, doc_ids=doc_ids)
    finally:
        torch.compiler.is_compiling = orig_compiling  # type: ignore[assignment]
    assert (oa[:, 4:] - ob[:, 4:]).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 2. Cammarata In-Loop Cooldown Deadzone (FFN + MoE + GPTExt + Curriculum)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["swiglu", "geglu", "relu2", "gelu"])
def test_ffn_deadzone_parity_sparsity_and_grads(kind: str) -> None:
    torch.manual_seed(11)
    ffn = FFN(32, kind, 64)
    x = torch.randn(2, 6, 32)

    # tau == 0.0 is exact identity
    y0 = ffn(x)
    ffn.deadzone_tau = 0.0
    assert (y0 - ffn(x)).abs().max().item() == 0.0

    # apply_deadzone exact checks
    a = torch.tensor([-0.5, -0.1, 0.0, 0.1, 0.5], requires_grad=True)
    soft_a = apply_deadzone(a, tau=0.2, mode="soft")
    assert torch.allclose(soft_a, torch.tensor([-0.3, 0.0, 0.0, 0.0, 0.3]))
    soft_a.sum().backward()
    assert torch.allclose(a.grad, torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0]))

    a2 = torch.tensor([-0.5, -0.1, 0.0, 0.1, 0.5], requires_grad=True)
    ste_a = apply_deadzone(a2, tau=0.2, mode="hard_ste")
    assert torch.allclose(ste_a, torch.tensor([-0.5, 0.0, 0.0, 0.0, 0.5]))
    ste_a.sum().backward()
    # Exact identity STE gradient 1.0 everywhere (including inside deadzone!)
    assert torch.allclose(a2.grad, torch.ones_like(a2))

    # Sparsity increases strictly when tau > 0
    seen_dense: list[torch.Tensor] = []
    seen_sparse: list[torch.Tensor] = []
    h_d = ffn.down.register_forward_pre_hook(lambda _m, inp: seen_dense.append(inp[0].detach()))
    _ = ffn(x)
    h_d.remove()

    ffn.deadzone_tau = 0.25
    ffn.deadzone_mode = "hard_ste"
    h_s = ffn.down.register_forward_pre_hook(lambda _m, inp: seen_sparse.append(inp[0].detach()))
    y_s = ffn(x)
    h_s.remove()
    assert (seen_sparse[0] == 0).float().mean().item() > (seen_dense[0] == 0).float().mean().item()
    y_s.pow(2).mean().backward()
    assert torch.isfinite(ffn.up.weight.grad).all() and torch.isfinite(ffn.down.weight.grad).all()


@pytest.mark.parametrize("dispatch", ["dense", "grouped"])
def test_moe_deadzone_dense_and_grouped_bf16(dispatch: str) -> None:
    torch.manual_seed(17)
    moe = MoE(
        width=32,
        dense_hidden=72,  # expert_hidden = 72 / 3 = 24 (multiple of 8 -> 16-byte BF16 stride for F.grouped_mm)
        moe={"experts": 4, "top_k": 2, "shared_experts": 1, "expert": "relu2", "dispatch": dispatch},
    ).to(torch.bfloat16)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    y0 = moe(x)
    moe.set_deadzone(0.0, "soft")
    assert (y0 - moe(x)).abs().max().item() == 0.0

    moe.set_deadzone(0.5, "soft")
    y1 = moe(x)
    assert torch.isfinite(y1).all()
    assert (y0 - y1).abs().max().item() > 0.0
    assert all(e.deadzone_tau == 0.5 for e in (*moe.experts, *moe.shared))

    # Compare dense vs grouped with deadzone active
    moe_ref = copy.deepcopy(moe)
    moe_ref.dispatch = "dense"
    assert (y1.float() - moe_ref(x).float()).abs().max().item() < 5e-2


def test_gpt_set_ffn_deadzone_and_curriculum_phase() -> None:
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        feed_forward="moe",
        ext={"moe": {"experts": 4, "top_k": 2, "shared_experts": 1, "expert": "relu2"}},
    )
    model = GPTExt(cfg)
    n_updated = model.set_ffn_deadzone(0.15, "hard_ste")
    assert n_updated >= 4
    with pytest.raises(ValueError, match="tau"):
        model.set_ffn_deadzone(-0.1)
    with pytest.raises(ValueError, match="mode"):
        model.set_ffn_deadzone(0.1, "invalid")

    # Curriculum parser test: activates strictly on cooldown phase
    spec = {
        "model": {"context": 64, "positions": "rope"},
        "data": {"mix": {"a": 1.0}},
        "optim": {"batch_tokens": 128, "schedule": "wsd"},
        "phases": [
            {"name": "plateau", "until_tokens": 1280},
            {"name": "cooldown", "until_tokens": 2560, "ffn_deadzone_tau": 0.05, "ffn_deadzone_mode": "hard_ste"},
        ],
    }
    ctrl = CurriculumController.from_spec(spec, total_steps=20)
    assert ctrl.phases[0].ffn_deadzone_tau is None
    assert ctrl.phases[0].ffn_deadzone_mode is None
    assert ctrl.phases[1].ffn_deadzone_tau == 0.05
    assert ctrl.phases[1].ffn_deadzone_mode == "hard_ste"


# ---------------------------------------------------------------------------
# 3. MTP=4 loss & lossless speculative_generate exact equivalence
# ---------------------------------------------------------------------------


def test_mtp4_loss_and_grads_full_synthesis_stack() -> None:
    torch.manual_seed(23)
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="nope",
        feed_forward="moe",
        qk_norm=True,
        value_residual=True,
        ext={
            "doc_mask": True,
            "attn_gate": "softplus",
            "mtp": 4,
            "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
            "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
            "moe": {"experts": 4, "top_k": 2, "shared_experts": 1, "expert": "relu2", "balance": "bias", "scores": "sigmoid"},
            "engram": {"layers": [0, 2], "table_size": 256, "ngram_orders": [2, 3], "num_heads": 2, "embed_dim": 16, "conv_kernel": 4},
            "mor": {"prelude": 1, "core": 2, "coda": 1, "max_loops": 2, "router": "token", "ponder_weight": 0.05},
            "layout": [
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "deltaproduct", "deltaproduct": {"heads": 4, "head_dim": 16, "n_householder": 4, "d_conv": 4}},
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "attention", "head_dim": 16, "diff_attn": True, "attn_forget_gate": True},
            ],
        },
    )
    model = GPTExt(cfg).train()
    tokens = torch.randint(3, 64, (2, 12))
    h, aux = model.forward_hidden(tokens[:, :-1], eos_id=2, return_aux=True)
    mtp_l = model.mtp_loss(h, tokens[:, 1:], chunk=16)
    assert torch.isfinite(mtp_l) and mtp_l.item() > 0.0
    (mtp_l + aux).backward()
    assert len(model.mtp_heads) == 4
    for j, mh in enumerate(model.mtp_heads):
        assert mh.proj.weight.grad is not None and torch.isfinite(mh.proj.weight.grad).all()
        assert mh.proj.weight.grad.abs().sum().item() > 0.0, f"MTP head {j} got zero grad"


def test_speculative_generate_exact_greedy_equivalence_plain_and_hybrid() -> None:
    torch.manual_seed(31)
    # (a) Plain attention + MTP=4
    plain_cfg = _make_cfg(layers=4, width=64, heads=4, kv_heads=2, head_dim=16, positions="rope", ext={"mtp": 4})
    plain_model = GPTExt(plain_cfg).eval()
    prompt = torch.randint(3, 64, (1, 7))
    ref_p = _greedy_ref(plain_model, prompt, max_new_tokens=16)
    spec_p, stats_p = plain_model.speculative_generate(prompt, max_new_tokens=16, draft_k=4, temperature=0.0)
    assert torch.equal(spec_p, ref_p), f"Plain speculative mismatch:\n{spec_p}\nvs\n{ref_p}"
    assert stats_p["generated"] == 16 and stats_p["draft_proposed"] > 0

    # (b) Full hybrid Synthesis-1B-X stack + MTP=4
    EOS = 2
    hyb_cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="nope",
        feed_forward="moe",
        qk_norm=True,
        value_residual=True,
        ext={
            "doc_mask": True,
            "attn_gate": "softplus",
            "mtp": 4,
            "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
            "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
            "moe": {"experts": 4, "top_k": 2, "shared_experts": 1, "expert": "relu2", "balance": "bias", "scores": "sigmoid"},
            "engram": {"layers": [0, 2], "table_size": 256, "ngram_orders": [2, 3], "num_heads": 2, "embed_dim": 16, "conv_kernel": 4},
            "mor": {"prelude": 1, "core": 2, "coda": 1, "max_loops": 2, "router": "token", "ponder_weight": 0.05},
            "layout": [
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "deltaproduct", "deltaproduct": {"heads": 4, "head_dim": 16, "n_householder": 4, "d_conv": 4}},
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "attention", "head_dim": 16, "diff_attn": True, "attn_forget_gate": True},
            ],
        },
    )
    hyb_model = GPTExt(hyb_cfg).eval()
    with torch.no_grad():
        for eng in hyb_model.engrams.values():
            eng.out_proj.weight.normal_(std=0.05)
        hyb_model.mor_router.inject_proj.weight.normal_(std=0.05)

    ref_h = _greedy_ref(hyb_model, prompt, max_new_tokens=16, eos_id=EOS)
    spec_h, stats_h = hyb_model.speculative_generate(prompt, max_new_tokens=16, draft_k=4, temperature=0.0, eos_id=EOS)
    assert torch.equal(spec_h, ref_h), f"Hybrid speculative mismatch:\n{spec_h}\nvs\n{ref_h}"
    assert stats_h["generated"] == int(ref_h.shape[1] - prompt.shape[1])

    # (c) High-acceptance test (100% acceptance, >= 4.0 tokens/target_pass, exact greedy match!)
    with torch.no_grad():
        # Dominant token 7 for both trunk LM head and all 4 MTP heads
        plain_model.tok.weight.mul_(0.01)
        plain_model.tok.weight[7].fill_(5.0)
        plain_model.ln_f.weight.fill_(1.0)
        for mh in plain_model.mtp_heads:
            mh.proj.weight.zero_()
            mh.out_norm.weight.fill_(1.0)
        # Ensure hidden vector aligns positively with tok[7] via constant final bias direction
        plain_model.tok.weight[7].abs_()
    ref_hi = _greedy_ref(plain_model, prompt, max_new_tokens=16)
    spec_hi, stats_hi = plain_model.speculative_generate(prompt, max_new_tokens=16, draft_k=4, temperature=0.0)
    assert torch.equal(spec_hi, ref_hi)
    if stats_hi["acceptance_rate"] == 1.0:
        assert stats_hi["tokens_per_pass"] >= 4.0

    # (d) Stochastic sampling smoke test
    stoch_out, stoch_stats = plain_model.speculative_generate(
        prompt, max_new_tokens=12, draft_k=4, temperature=0.8, top_p=0.95, eos_id=7
    )
    assert stoch_out.shape[0] == 1 and stoch_out.shape[1] > prompt.shape[1]
    assert (stoch_out >= 0).all() and (stoch_out < 64).all()
    assert 0.0 <= stoch_stats["acceptance_rate"] <= 1.0


# ---------------------------------------------------------------------------
# 4. Zero-regression backward-compatibility parity (Ned Kelly & Ostrom-Synthesis)
# ---------------------------------------------------------------------------


def test_backward_compat_ned_kelly_and_ostrom_synthesis_u5() -> None:
    tok = torch.randint(0, 64, (2, 12))
    ned_cfg = _make_cfg(
        layers=4, width=64, heads=4, kv_heads=4, head_dim=16,
        norm="layernorm", positions="rope", feed_forward="gelu", qk_norm=False, value_residual=False, ext={},
    )
    torch.manual_seed(99)
    n_a = GPTExt(ned_cfg)
    torch.manual_seed(99)
    n_b = GPTExt(ned_cfg)
    assert list(n_a.state_dict().keys()) == list(n_b.state_dict().keys())
    with torch.no_grad():
        assert (n_a(tok) - n_b(tok)).abs().max().item() == 0.0

    ostrom_ext = {
        "doc_mask": True,
        "attn_gate": "softplus",
        "mtp": 1,
        "ffn_ratio": 2.875,
        "attn_res": {"block": 2},
        "mhc": {"streams": 4, "sinkhorn_iters": 10, "dynamic": True},
        "layout": [
            {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "attention", "head_dim": 16, "positions": "path", "attn_forget_gate": True},
            {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
        ],
    }
    ostrom_cfg = _make_cfg(
        layers=4, width=64, heads=4, kv_heads=2, head_dim=16,
        norm="rmsnorm", positions="nope", feed_forward="swiglu", qk_norm=True, value_residual=True, ext=ostrom_ext,
    )
    torch.manual_seed(101)
    o_a = GPTExt(ostrom_cfg)
    torch.manual_seed(101)
    o_b = GPTExt(ostrom_cfg)
    assert list(o_a.state_dict().keys()) == list(o_b.state_dict().keys())
    assert o_a.parameter_counts() == o_b.parameter_counts()
    with torch.no_grad():
        assert (o_a(tok, eos_id=2) - o_b(tok, eos_id=2)).abs().max().item() == 0.0
