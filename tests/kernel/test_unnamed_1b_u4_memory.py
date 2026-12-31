"""Milestone U4 unit tests: Rank-4 Gated DeltaProduct & Titans Neural Fast-Weight Memory."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nothingup.kernel import step_mlx, step_torch
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch import LayerCache
from nothingup.kernel.models.gpt_torch_ext import GPTExt
from nothingup.kernel.models.gpt_torch_ext_memory import (
    DeltaProduct,
    TitansMemory,
    titans_mlp_forward,
    titans_mlp_grad,
)
from nothingup.kernel.models.gpt_torch_ext_ssm import l2norm
from nothingup.kernel.models.packing import doc_ids_and_positions_torch


def _make_cfg(
    *,
    vocab: int = 128,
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


def _prefill_vs_step(
    model: GPTExt,
    tokens: torch.Tensor,
    *,
    eos_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    _, T = tokens.shape
    with torch.no_grad():
        full_logits = model(tokens, eos_id=eos_id)
        cache = model.new_cache()
        parts: list[torch.Tensor] = []
        for t in range(T):
            chunk = tokens[:, t : t + 1]
            attn_mask = None
            position_ids = None
            if model.doc_mask and eos_id is not None:
                doc_ids, pos_ids = doc_ids_and_positions_torch(tokens[:, : t + 1], eos_id)
                q_doc = doc_ids[:, t : t + 1]
                k_doc = doc_ids[:, : t + 1]
                q_idx = torch.arange(t, t + 1, device=tokens.device)[:, None]
                k_idx = torch.arange(0, t + 1, device=tokens.device)[None, :]
                attn_mask = ((q_doc[:, :, None] == k_doc[:, None, :]) & (k_idx <= q_idx)[None, :, :]).unsqueeze(1)
                position_ids = pos_ids[:, t : t + 1]
            parts.append(
                model.forward_step(
                    chunk,
                    cache,
                    attn_mask=attn_mask,
                    position_ids=position_ids,
                    eos_id=eos_id,
                )
            )
        step_logits = torch.cat(parts, dim=1)
    return full_logits, step_logits


# ---------------------------------------------------------------------------
# 1. DeltaProduct tests
# ---------------------------------------------------------------------------


def test_deltaproduct_rank1_matches_gated_delta_rule() -> None:
    torch.manual_seed(7)
    cfg = _make_cfg(width=32, heads=2, head_dim=16)
    dp = DeltaProduct(cfg, {"deltaproduct": {"heads": 2, "head_dim": 16, "n_householder": 1, "d_conv": 1, "allow_neg_eigval": False}})
    x = torch.randn(2, 9, 32)
    with torch.no_grad():
        out_mod = dp(x)

        # Explicit matrix-form gated delta rule: S <- alpha * S @ (I - beta k k^T) + beta v k^T
        B, T, _ = x.shape
        H, D = dp.heads, dp.head_dim
        q = l2norm(F.silu(dp.q_proj(x) * dp.conv_q.weight[:, 0].view(1, 1, -1)).float().reshape(B, T, H, D))
        k = l2norm(dp.k_proj(x).float().reshape(B, T, H, D))
        v = dp.v_proj(x).float().reshape(B, T, H, D)
        beta = torch.sigmoid(dp.beta_proj(x).float().reshape(B, T, H))
        alpha = torch.sigmoid(dp.alpha_proj(x).float().reshape(B, T, H))
        gate = F.silu(dp.gate_proj(x).reshape(B, T, H, D))
        eye = torch.eye(D)
        S = torch.zeros(B, H, D, D)
        ys = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            bt = beta[:, t].view(B, H, 1, 1)
            at = alpha[:, t].view(B, H, 1, 1)
            H_mat = eye - bt * torch.einsum("bhd,bhe->bhde", kt, kt)
            S = at * torch.matmul(S, H_mat) + bt * torch.einsum("bhd,bhe->bhde", vt, kt)
            ys.append(torch.einsum("bhde,bhe->bhd", S, q[:, t]))
        y = torch.stack(ys, dim=1).to(x.dtype)
        out_ref = dp.out_proj((dp.out_norm(y) * gate).reshape(B, T, H * D))

    assert (out_mod - out_ref).abs().max().item() < 1e-5


def test_deltaproduct_rank4_doc_isolation_step_parity_and_grads() -> None:
    torch.manual_seed(13)
    cfg = _make_cfg(width=32, heads=2, head_dim=16)
    dp = DeltaProduct(cfg, {"deltaproduct": {"heads": 2, "head_dim": 16, "n_householder": 4, "d_conv": 4, "allow_neg_eigval": True}})

    x_a = torch.randn(2, 12, 32)
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        ],
        dtype=torch.long,
    )
    x_b = x_a.clone()
    x_b[0, :5] = torch.randn_like(x_b[0, :5]) * 5.0
    x_b[1, :3] = torch.randn_like(x_b[1, :3]) * 5.0

    # Exact doc-boundary isolation (0.0 diff after boundary!)
    out_a = dp(x_a, doc_ids=doc_ids)
    out_b = dp(x_b, doc_ids=doc_ids)
    assert (out_a[0, 5:] - out_b[0, 5:]).abs().max().item() == 0.0
    assert (out_a[1, 3:] - out_b[1, 3:]).abs().max().item() == 0.0
    assert (out_a[0, :5] - out_b[0, :5]).abs().max().item() > 1e-2

    # Prefill vs forward_step parity (single doc)
    dp.eval()
    with torch.no_grad():
        full = dp(x_a)
        lc = LayerCache()
        step_parts = [dp.forward_step(x_a[:, t : t + 1], lc) for t in range(x_a.shape[1])]
        stepped = torch.cat(step_parts, dim=1)
    assert (full - stepped).abs().max().item() < 1e-5

    # Cache repeat_interleave & index_select
    rep_lc = lc.repeat_interleave(2)
    assert rep_lc.dp_state is not None and rep_lc.dp_state.shape[0] == 4
    sel_lc = rep_lc.index_select(torch.tensor([0, 3], dtype=torch.long))
    assert sel_lc.dp_state is not None and sel_lc.dp_state.shape[0] == 2

    # Backward grads
    dp.train()
    loss = out_a.pow(2).mean()
    loss.backward()
    for name, p in dp.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_deltaproduct_synthetic_training_loss_drops() -> None:
    torch.manual_seed(21)
    cfg = _make_cfg(width=32, heads=2, head_dim=16)
    dp = DeltaProduct(cfg, {"deltaproduct": {"heads": 2, "head_dim": 16, "n_householder": 4, "d_conv": 2}})
    opt = torch.optim.AdamW(dp.parameters(), lr=3e-2)
    x = torch.randn(4, 10, 32)
    # Delayed copy target: predict shifted token representation
    target = torch.roll(x, shifts=2, dims=1)
    target[:, :2] = 0.0

    losses = []
    for _ in range(20):
        opt.zero_grad()
        loss = F.mse_loss(dp(x), target)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.6, f"Expected loss drop: {losses[0]:.4f} -> {losses[-1]:.4f}"


# ---------------------------------------------------------------------------
# 2. TitansMemory tests
# ---------------------------------------------------------------------------


def test_titans_analytical_grad_matches_autograd() -> None:
    torch.manual_seed(5)
    B, H, M, D = 2, 3, 8, 12
    W1 = torch.randn(B, H, M, D, dtype=torch.float64, requires_grad=True)
    W2 = torch.randn(B, H, D, M, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H, D, dtype=torch.float64)
    v = torch.randn(B, H, D, dtype=torch.float64)

    # Single-token exactness
    dW1_ana, dW2_ana = titans_mlp_grad(W1.detach(), W2.detach(), k, v)
    loss = 0.5 * (titans_mlp_forward(W1, W2, k) - v).pow(2).sum()
    dW1_ref, dW2_ref = torch.autograd.grad(loss, (W1, W2))
    assert (dW1_ana - dW1_ref).abs().max().item() < 1e-10
    assert (dW2_ana - dW2_ref).abs().max().item() < 1e-10

    # Chunked exactness (summed over chunk equals autograd of chunk loss)
    C = 5
    kc = torch.randn(B, H, C, D, dtype=torch.float64)
    vc = torch.randn(B, H, C, D, dtype=torch.float64)
    dW1_c, dW2_c = titans_mlp_grad(W1.detach(), W2.detach(), kc, vc)
    loss_c = 0.5 * (titans_mlp_forward(W1, W2, kc) - vc).pow(2).sum()
    dW1_cref, dW2_cref = torch.autograd.grad(loss_c, (W1, W2))
    assert (dW1_c.sum(dim=2) - dW1_cref).abs().max().item() < 1e-10
    assert (dW2_c.sum(dim=2) - dW2_cref).abs().max().item() < 1e-10


def test_titans_online_associative_recall_improves() -> None:
    torch.manual_seed(9)
    B, H, M, D = 1, 2, 16, 16
    W1 = torch.randn(B, H, M, D) * 0.1
    W2 = torch.randn(B, H, D, M) * 0.1
    S1 = torch.zeros_like(W1)
    S2 = torch.zeros_like(W2)
    keys = [l2norm(torch.randn(B, H, D)) for _ in range(4)]
    vals = [torch.randn(B, H, D) for _ in range(4)]

    err_before = sum((titans_mlp_forward(W1, W2, k) - v).pow(2).mean().item() for k, v in zip(keys, vals))
    for _ in range(25):
        for k, v in zip(keys, vals):
            dW1, dW2 = titans_mlp_grad(W1, W2, k, v)
            S1 = 0.7 * S1 - 0.15 * dW1
            S2 = 0.7 * S2 - 0.15 * dW2
            W1 = W1 + S1
            W2 = W2 + S2
    err_after = sum((titans_mlp_forward(W1, W2, k) - v).pow(2).mean().item() for k, v in zip(keys, vals))
    assert err_after < err_before * 0.25, f"Titans recall did not improve: {err_before:.4f} -> {err_after:.4f}"


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_titans_doc_isolation_step_parity_and_grads(chunk_size: int) -> None:
    torch.manual_seed(17)
    cfg = _make_cfg(width=32, heads=2, head_dim=16)
    tm = TitansMemory(cfg, {"titans": {"heads": 2, "head_dim": 16, "mem_hidden": 8, "d_conv": 4, "chunk_size": chunk_size}})

    x_a = torch.randn(2, 12, 32)
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        ],
        dtype=torch.long,
    )
    x_b = x_a.clone()
    x_b[0, :5] = torch.randn_like(x_b[0, :5]) * 5.0
    x_b[1, :3] = torch.randn_like(x_b[1, :3]) * 5.0

    # Exact doc-boundary isolation (0.0 diff after boundary!)
    out_a = tm(x_a, doc_ids=doc_ids)
    out_b = tm(x_b, doc_ids=doc_ids)
    assert (out_a[0, 5:] - out_b[0, 5:]).abs().max().item() == 0.0
    assert (out_a[1, 3:] - out_b[1, 3:]).abs().max().item() == 0.0

    # Prefill vs forward_step parity (step by chunk_size)
    tm.eval()
    with torch.no_grad():
        full = tm(x_a)
        lc = LayerCache()
        parts = [tm.forward_step(x_a[:, t : t + chunk_size], lc) for t in range(0, x_a.shape[1], chunk_size)]
        stepped = torch.cat(parts, dim=1)
    assert (full - stepped).abs().max().item() < 1e-5

    # Cache repeat_interleave & index_select
    rep_lc = lc.repeat_interleave(2)
    assert rep_lc.titans_w1 is not None and rep_lc.titans_w1.shape[0] == 4
    sel_lc = rep_lc.index_select(torch.tensor([0, 3], dtype=torch.long))
    assert sel_lc.titans_w1 is not None and sel_lc.titans_w1.shape[0] == 2

    # Finite non-zero gradients into all params
    tm.train()
    tm(x_a).pow(2).mean().backward()
    for name, p in tm.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


# ---------------------------------------------------------------------------
# 3. Full Synthesis-1B-X hybrid stack integration + U3 hidden() polish
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mem_mixer", ["deltaproduct", "titans"])
def test_full_hybrid_u1_u2_u3_u4_stack_and_hidden(mem_mixer: str) -> None:
    torch.manual_seed(42)
    EOS = 2
    mem_entry: dict = (
        {"mixer": "deltaproduct", "deltaproduct": {"heads": 4, "head_dim": 16, "n_householder": 4, "d_conv": 4}}
        if mem_mixer == "deltaproduct"
        else {"mixer": "titans", "titans": {"heads": 4, "head_dim": 16, "mem_hidden": 8, "d_conv": 4, "chunk_size": 1}}
    )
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
            "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
            "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
            "moe": {
                "experts": 4,
                "top_k": 2,
                "shared_experts": 1,
                "expert": "relu2",
                "balance": "bias",
                "scores": "sigmoid",
            },
            "engram": {
                "layers": [0, 2],
                "table_size": 256,
                "ngram_orders": [2, 3],
                "num_heads": 2,
                "embed_dim": 16,
                "conv_kernel": 4,
            },
            "mor": {
                "prelude": 1,
                "core": 2,
                "coda": 1,
                "max_loops": 2,
                "router": "token",
                "ponder_weight": 0.05,
                "input_inject": True,
            },
            "layout": [
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                mem_entry,
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "attention", "head_dim": 16, "diff_attn": True, "attn_forget_gate": True},
            ],
        },
    )
    model = GPTExt(cfg)
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.out_proj.weight.normal_(std=0.05)
        model.mor_router.inject_proj.weight.normal_(std=0.05)

    tokens = torch.tensor(
        [
            [3, 4, 5, 6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15, 16, 17, 18],
        ],
        dtype=torch.long,
    )
    full_lg, step_lg = _prefill_vs_step(model, tokens, eos_id=EOS)
    assert (full_lg - step_lg).abs().max().item() < 1e-4

    # U3 carry-over polish: GPTExt.hidden(tokens) returns 4 layer states on MoR models
    h_list = model.hidden(tokens)
    assert len(h_list) == 4
    assert all(h.shape == (2, 8, 64) for h in h_list)

    # Backward grads finite
    model.train()
    lg, aux = model(tokens, eos_id=EOS, return_aux=True)
    (F.cross_entropy(lg.reshape(-1, 128), tokens.reshape(-1)) + aux).backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


# ---------------------------------------------------------------------------
# 4. Muon hygiene & backward-compatibility zero-regression parity
# ---------------------------------------------------------------------------


def test_memory_muon_hygiene_and_backward_compat() -> None:
    dummy_2d = torch.empty((64, 64))
    for bad in (
        "layers.1.deltaproduct.alpha_proj.weight",
        "layers.1.titans.alpha_proj.weight",
        "layers.1.titans.eta_proj.weight",
        "layers.1.titans.theta_proj.weight",
        "layers.1.titans.W1_init",
        "layers.1.titans.W2_init",
    ):
        assert not step_torch.is_muon_matrix(bad, dummy_2d)
        assert not step_mlx.is_muon_matrix_key(bad, 2)

    tok = torch.randint(0, 128, (2, 12))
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
    assert not any("deltaproduct" in k or "titans" in k for k in o_a.state_dict())
    with torch.no_grad():
        assert (o_a(tok, eos_id=2) - o_b(tok, eos_id=2)).abs().max().item() == 0.0
