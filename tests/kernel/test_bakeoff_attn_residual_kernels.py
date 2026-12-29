"""Unit tests for Workstream 3: Block AttnRes, DeepSeek mHC, FoX, and PaTH-FoX kernels."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel.models import gpt_torch_ext as _gpt_torch_ext  # noqa: E402, F401
from nothingup.kernel.models import gpt_torch_ext_mhc as mhc_mod  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext_path as path_mod  # noqa: E402
from nothingup.kernel.models.gpt_torch_ext_layers import res_mix  # noqa: E402
from nothingup.kernel.models.gpt_torch_ext_mhc import (  # noqa: E402
    MHCSublayer,
    fused_or_torch_res_mix,
    sinkhorn_knopp,
)
from nothingup.kernel.models.gpt_torch_ext_path import (  # noqa: E402
    _path_scores_backward_sweep,
    _path_scores_chunked_wy,
    forgetting_attn_fla_or_torch,
    forgetting_attn_torch,
    path_attn_fla_or_torch,
    path_attn_torch,
)
from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm  # noqa: E402


def _fla_naive_path_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Verbatim logic from `fla-core 0.6.1` `fla/ops/path_attn/naive.py` (with optional `g`).

    Expects inputs in `[B, T, H, D]` layout (matching FLA) and returns `[B, T, HQ, D]`.
    """
    original_dtype = q.dtype
    HQ = q.shape[2]
    H = k.shape[2]
    BT = chunk_size
    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    q, k, v, w, beta = (x.to(calc_dtype).transpose(1, 2) for x in (q, k, v, w, beta))
    g_cumsum = g.to(calc_dtype).transpose(1, 2).cumsum(-1) if g is not None else None

    k = k.unsqueeze(2).expand(-1, -1, HQ // H, -1, -1).flatten(1, 2)
    v = v.unsqueeze(2).expand(-1, -1, HQ // H, -1, -1).flatten(1, 2)
    w = w.unsqueeze(2).expand(-1, -1, HQ // H, -1, -1).flatten(1, 2)
    beta = beta.unsqueeze(2).expand(-1, -1, HQ // H, -1).flatten(1, 2)

    b, h, l, _ = q.shape
    if l % BT != 0:
        padding_size = BT - l % BT
        q, k, w = (F.pad(x, (0, 0, 0, padding_size)) for x in (q, k, w))
        beta = F.pad(beta, (0, padding_size))

    seq_len = q.shape[2]
    w_beta = w * beta[..., None]
    q, k, w, w_beta = (
        x.reshape(b, h, seq_len // BT, BT, -1) for x in (q, k, w, w_beta)
    )

    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)
    T_mat = -(w_beta @ w.transpose(-1, -2)).masked_fill(mask, 0)

    for i in range(1, BT):
        T_mat[..., i, :i] = T_mat[..., i, :i].clone() + (
            T_mat[..., i, :, None].clone() * T_mat[..., :, :i].clone()
        ).sum(-2)

    T_mat = T_mat + torch.eye(BT, dtype=q.dtype, device=q.device)
    Twbk = T_mat @ (w_beta @ k.transpose(-1, -2)).masked_fill(mask, 0)
    qw = (q @ w.transpose(-1, -2)).tril()
    Twb = T_mat @ w_beta
    A_local = (q @ k.transpose(-1, -2)).tril() - qw @ Twbk
    q = q - qw @ Twb
    k = k - Twbk.transpose(-1, -2) @ w
    H_mat = w.transpose(-1, -2) @ Twb

    A = torch.zeros(b, h, seq_len, seq_len, dtype=calc_dtype, device=q.device)
    q, k, w, w_beta = (x.reshape(b, h, seq_len, -1) for x in (q, k, w, w_beta))

    for i in range(0, seq_len, BT):
        q_i = q[:, :, i : i + BT].clone()
        for j in range(i - BT, -BT, -BT):
            k_j = k[:, :, j : j + BT]
            A[:, :, i : i + BT, j : j + BT] = q_i @ k_j.transpose(-1, -2)
            q_i = q_i - q_i @ H_mat[:, :, j // BT]

    for i in range(0, seq_len // BT):
        A[:, :, i * BT : i * BT + BT, i * BT : i * BT + BT] = A_local[:, :, i]

    A = A.masked_fill_(
        ~torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool)),
        float("-inf"),
    )
    A = A[:, :, :l, :l]
    if g_cumsum is not None:
        A = A + g_cumsum[..., None] - g_cumsum[..., None, :]
    ref_o = (A * scale).softmax(-1).to(v.dtype) @ v
    return ref_o.to(original_dtype).transpose(1, 2)


def _fla_naive_forgetting_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
    window_size: int | None = None,
) -> torch.Tensor:
    """Verbatim logic from `fla-core 0.6.1` `fla/ops/forgetting_attn/naive.py`."""
    _, T, HQ, D = q.shape
    H = k.shape[2]
    G = HQ // H
    if scale is None:
        scale = D**-0.5
    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    gc = g.to(calc_dtype).cumsum(1)
    mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
    if window_size is not None:
        mask = mask & torch.triu(
            torch.ones((T, T), dtype=torch.bool, device=q.device),
            diagonal=-(window_size - 1),
        )
    k_rep = k.repeat_interleave(G, dim=2).to(calc_dtype)
    v_rep = v.repeat_interleave(G, dim=2).to(calc_dtype)
    ref = torch.einsum("bqhd,bkhd->bhqk", q.to(calc_dtype) * scale, k_rep)
    ref = ref + gc.transpose(1, 2).unsqueeze(-1) - gc.transpose(1, 2).unsqueeze(-2)
    ref = ref.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -float("inf"))
    return torch.einsum("bhqk,bkhd->bqhd", F.softmax(ref, dim=-1), v_rep)


# ---------------------------------------------------------------------------
# 1. Sinkhorn-Knopp & DeepSeek mHC
# ---------------------------------------------------------------------------


def test_sinkhorn_knopp_doubly_stochastic_and_grad():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    m = sinkhorn_knopp(logits, iters=20)
    assert m.dtype == torch.float32
    assert (m >= 0.0).all()
    assert torch.allclose(m.sum(dim=-1), torch.ones(2, 5, 4), atol=1e-5)
    assert torch.allclose(m.sum(dim=-2), torch.ones(2, 5, 4), atol=1e-5)

    # Spectral norm <= 1.0 (Birkhoff polytope guarantee)
    sv = torch.linalg.svdvals(m)
    assert (sv <= 1.0 + 1e-4).all()

    loss = (m * torch.randn_like(m)).sum()
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    # Exact match with naive exp-and-normalize on moderate logits
    x = torch.randn(3, 4, 4, dtype=torch.float32)
    naive = torch.exp(x - x.amax(dim=(-2, -1), keepdim=True))
    for _ in range(20):
        naive = naive / naive.sum(dim=-1, keepdim=True)
        naive = naive / naive.sum(dim=-2, keepdim=True)
    assert torch.allclose(sinkhorn_knopp(x, iters=20), naive, atol=1e-6, rtol=1e-6)


def test_sinkhorn_knopp_extreme_logits_stable():
    torch.manual_seed(1)
    # Uniform across [-100, 100]: 20 iters must be finite, non-negative, col-stochastic, finite grads;
    # higher iteration count converges both row and column marginals to 1.0 even at e^200 dynamic range.
    logits = (torch.rand(4, 4, 4) * 200.0 - 100.0).requires_grad_(True)
    m = sinkhorn_knopp(logits, iters=20)
    assert torch.isfinite(m).all()
    assert (m >= 0.0).all()
    assert torch.allclose(m.sum(dim=-2), torch.ones(4, 4), atol=1e-4)
    m.square().sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    m_conv = sinkhorn_knopp(logits.detach(), iters=200)
    assert torch.isfinite(m_conv).all()
    assert (m_conv >= 0.0).all()
    assert torch.allclose(m_conv.sum(dim=-1), torch.ones(4, 4), atol=1e-2)
    assert torch.allclose(m_conv.sum(dim=-2), torch.ones(4, 4), atol=1e-4)

    # Moderate logits [-20, 20] (e^40 dynamic range) stay bounded and converge monotonically
    mod_logits = torch.rand(4, 4, 4) * 40.0 - 20.0
    m_mod = sinkhorn_knopp(mod_logits, iters=20)
    m_mod_conv = sinkhorn_knopp(mod_logits, iters=200)
    err_20 = (m_mod.sum(dim=-1) - 1.0).abs().max()
    err_200 = (m_mod_conv.sum(dim=-1) - 1.0).abs().max()
    assert err_200 < err_20
    assert torch.allclose(m_mod_conv.sum(dim=-1), torch.ones(4, 4), atol=1e-2)
    assert torch.allclose(m_mod_conv.sum(dim=-2), torch.ones(4, 4), atol=1e-4)

    # Adversarial single hot entry + rest -100 (e^200 dynamic range)
    adv = torch.full((4, 4), -100.0)
    adv[0, 0] = 100.0
    adv.requires_grad_(True)
    m_adv = sinkhorn_knopp(adv, iters=20)
    assert torch.isfinite(m_adv).all()
    assert (m_adv >= 0.0).all()
    assert torch.allclose(m_adv.sum(dim=-1), torch.ones(4), atol=5e-2)
    assert torch.allclose(m_adv.sum(dim=-2), torch.ones(4), atol=1e-4)
    m_adv.sum().backward()
    assert adv.grad is not None
    assert torch.isfinite(adv.grad).all()
    m_adv_conv = sinkhorn_knopp(adv.detach(), iters=200)
    assert (m_adv_conv.sum(dim=-1) - 1.0).abs().max() < (m_adv.sum(dim=-1) - 1.0).abs().max()
    assert torch.allclose(m_adv_conv.sum(dim=-2), torch.ones(4), atol=1e-4)

    with pytest.raises(ValueError):
        sinkhorn_knopp(torch.zeros(2, 2), iters=0)


@pytest.mark.parametrize("streams", [2, 4])
@pytest.mark.parametrize("dynamic", [True, False])
def test_mhc_sublayer_init_and_grads(streams: int, dynamic: bool):
    torch.manual_seed(42)
    width = 32
    sub = MHCSublayer(width=width, streams=streams, sinkhorn_iters=20, dynamic=dynamic)
    if dynamic:
        assert sub.proj.bias is None

    X = torch.randn(2, 6, streams, width, requires_grad=True)
    pre, post, mixing = sub.coeffs(X)
    assert pre.dtype == torch.float32
    assert post.dtype == torch.float32
    assert mixing.dtype == torch.float32

    # Identity-preserving initialization
    assert torch.allclose(pre.sum(dim=-1), torch.ones(2, 6), atol=1e-3)
    assert torch.allclose(pre, torch.full_like(pre, 1.0 / streams), atol=1e-3)
    assert torch.allclose(post, torch.ones_like(post), atol=1e-3)
    eye = torch.eye(streams).expand_as(mixing)
    assert torch.allclose(mixing, eye, atol=2e-3)

    h = sub.read(X, pre, _force_torch=True)
    assert h.shape == (2, 6, width)
    assert torch.allclose(h, X.mean(dim=-2), atol=5e-3)

    out_zero = sub.write(X, torch.zeros_like(h), post, mixing, _force_torch=True)
    assert out_zero.shape == X.shape
    assert torch.allclose(out_zero, X, atol=5e-3)

    branch = torch.tanh(h)
    out = sub.write(X, branch, post, mixing, _force_torch=True)
    out.pow(2).mean().backward()

    assert X.grad is not None and torch.isfinite(X.grad).all()
    for name, p in sub.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"


def test_mhc_sublayer_validation_and_mocked_cuda_dispatch(monkeypatch):
    with pytest.raises(ValueError):
        MHCSublayer(16, streams=0)
    with pytest.raises(ValueError):
        MHCSublayer(16, streams=9)
    with pytest.raises(ValueError):
        MHCSublayer(16, streams=4, sinkhorn_iters=0)

    sub = MHCSublayer(16, streams=4, dynamic=True).to(torch.bfloat16)
    X = torch.randn(2, 3, 4, 16, dtype=torch.bfloat16)
    pre, post, mixing = sub.coeffs(X)

    calls: list[tuple[str, tuple]] = []

    def fake_hc_pre(x_arg, pre_arg):
        calls.append(("pre", (x_arg.dtype, pre_arg.dtype, tuple(x_arg.shape))))
        return (x_arg.float() * pre_arg.float().unsqueeze(-1)).sum(dim=-2).to(x_arg.dtype)

    def fake_hc_post(x_arg, branch_arg, post_arg, mixing_arg):
        calls.append(("post", (x_arg.dtype, post_arg.dtype, mixing_arg.dtype)))
        mixed = torch.einsum("...nm,...md->...nd", mixing_arg.float(), x_arg.float())
        return (mixed + post_arg.float().unsqueeze(-1) * branch_arg.float().unsqueeze(-2)).to(x_arg.dtype)

    monkeypatch.setenv("NOTHINGUP_KERNELS", "mhc")
    monkeypatch.setattr(mhc_mod, "_FLA_FUSED_HC_CACHE", (fake_hc_pre, fake_hc_post))
    monkeypatch.setattr(mhc_mod, "_FLA_FUSED_HC_PROBED", True)

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        h = sub.read(X, pre)
        y = sub.write(X, h, post, mixing)
        h_torch = sub.read(X, pre, _force_torch=True)
        y_torch = sub.write(X, h_torch, post, mixing, _force_torch=True)

    assert len(calls) == 2
    assert calls[0] == ("pre", (torch.bfloat16, torch.bfloat16, (2, 3, 4, 16)))
    assert calls[1] == ("post", (torch.bfloat16, torch.bfloat16, torch.bfloat16))
    assert torch.allclose(h, h_torch, atol=1e-2, rtol=2e-2)
    assert torch.allclose(y, y_torch, atol=1e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 2. Fused Block AttnRes
# ---------------------------------------------------------------------------


def test_fused_or_torch_res_mix_parity_and_mocked_dispatch(monkeypatch):
    torch.manual_seed(7)
    B, T, C = 2, 5, 24
    query = torch.randn(C, requires_grad=True)
    norm = RMSNorm(C, eps=1e-5)
    out_norm = RMSNorm(C, eps=1e-5)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(C) * 0.2 + 1.0)
        out_norm.weight.copy_(torch.randn(C) * 0.2 + 1.0)
    sources = [torch.randn(B, T, C, requires_grad=True) for _ in range(4)]

    # Exact parity without output_norm
    got = fused_or_torch_res_mix(query, norm, sources, _force_torch=True)
    ref = res_mix(query, norm, sources)
    assert torch.allclose(got, ref, atol=1e-7, rtol=1e-6)

    # Exact parity with single source
    got1 = fused_or_torch_res_mix(query, norm, sources[:1], _force_torch=True)
    ref1 = res_mix(query, norm, sources[:1])
    assert torch.allclose(got1, ref1, atol=1e-7, rtol=1e-6)

    # Exact parity with output_norm
    got_on = fused_or_torch_res_mix(query, norm, sources, output_norm=out_norm, _force_torch=True)
    ref_on = out_norm(ref)
    assert torch.allclose(got_on, ref_on, atol=1e-7, rtol=1e-6)
    got_on.square().mean().backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()
    assert out_norm.weight.grad is not None and torch.isfinite(out_norm.weight.grad).all()
    for s in sources:
        assert s.grad is not None and torch.isfinite(s.grad).all()

    # Mocked CUDA dispatch verifies `rms_eps` and `output_rms_weight` forwarding
    seen: list[dict] = []

    def fake_fused_attnres(q_arg, res_arg, w_arg, output_rms_weight=None, rms_eps=1e-6, scale=1.0):
        seen.append(
            {
                "q_dtype": q_arg.dtype,
                "n_res": len(res_arg),
                "w_dtype": w_arg.dtype,
                "has_ow": output_rms_weight is not None,
                "rms_eps": rms_eps,
                "scale": scale,
            }
        )
        return res_arg[0]

    src_bf16 = [torch.randn(B, T, C, dtype=torch.bfloat16) for _ in range(3)]
    monkeypatch.setenv("NOTHINGUP_KERNELS", "attnres")
    monkeypatch.setattr(mhc_mod, "_FLA_FUSED_ATTNRES_CACHE", fake_fused_attnres)
    monkeypatch.setattr(mhc_mod, "_FLA_FUSED_ATTNRES_PROBED", True)

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        fused_or_torch_res_mix(query, norm, src_bf16, output_norm=out_norm)
        # Mismatched eps must fall back to PyTorch
        bad_eps_norm = RMSNorm(C, eps=1e-6)
        out_fallback = fused_or_torch_res_mix(query, norm, src_bf16, output_norm=bad_eps_norm)
        # LayerNorm must fall back to PyTorch
        ln = nn.LayerNorm(C)
        _ = fused_or_torch_res_mix(query, ln, src_bf16)

    assert len(seen) == 1
    assert seen[0]["rms_eps"] == pytest.approx(1e-5)
    assert math.isclose(seen[0]["scale"], 1.0)
    assert seen[0]["has_ow"] is True
    assert seen[0]["q_dtype"] == torch.bfloat16
    assert seen[0]["w_dtype"] == torch.bfloat16
    assert seen[0]["n_res"] == 3
    assert out_fallback.shape == (B, T, C)


# ---------------------------------------------------------------------------
# 3. FoX Forgetting Attention
# ---------------------------------------------------------------------------


def test_forgetting_attn_gqa_window_docs_and_incremental():
    torch.manual_seed(11)
    B, HQ, H_kv, T, D = 2, 8, 2, 19, 16
    scale = D**-0.5

    q = torch.randn(B, HQ, T, D, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H_kv, T, D, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, H_kv, T, D, dtype=torch.float64, requires_grad=True)
    g = F.logsigmoid(torch.randn(B, HQ, T, dtype=torch.float64)).detach().requires_grad_(True)

    # Full causal GQA parity vs FLA naive reference
    got = forgetting_attn_torch(q, k, v, g, scale=scale)
    ref = _fla_naive_forgetting_attn_ref(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), g.transpose(1, 2), scale=scale
    ).transpose(1, 2)
    assert torch.allclose(got, ref, atol=1e-11, rtol=1e-11)

    got.pow(2).mean().backward()
    for t in (q, k, v, g):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    # Sliding window parity
    for window in (1, 5):
        got_w = forgetting_attn_torch(q.detach(), k.detach(), v.detach(), g.detach(), scale=scale, window=window)
        ref_w = _fla_naive_forgetting_attn_ref(
            q.detach().transpose(1, 2),
            k.detach().transpose(1, 2),
            v.detach().transpose(1, 2),
            g.detach().transpose(1, 2),
            scale=scale,
            window_size=window,
        ).transpose(1, 2)
        assert torch.allclose(got_w, ref_w, atol=1e-11, rtol=1e-11)

    # `doc_ids` isolation
    doc_ids = torch.tensor([[0] * 7 + [1] * 6 + [2] * 6, [0] * 10 + [1] * 9])
    out_a = forgetting_attn_torch(q.detach(), k.detach(), v.detach(), g.detach(), scale=scale, doc_ids=doc_ids)
    k_mod = k.detach().clone()
    v_mod = v.detach().clone()
    g_mod = g.detach().clone()
    k_mod[0, :, :7] += 100.0
    v_mod[0, :, :7] -= 50.0
    g_mod[0, :, :7] -= 10.0
    out_b = forgetting_attn_torch(q.detach(), k_mod, v_mod, g_mod, scale=scale, doc_ids=doc_ids)
    assert torch.allclose(out_a[0, :, 7:], out_b[0, :, 7:], atol=1e-12, rtol=1e-12)

    # Incremental token-by-token & chunk decode parity
    step_outs = []
    for t in range(T):
        step_outs.append(
            forgetting_attn_torch(
                q.detach()[:, :, t : t + 1],
                k.detach()[:, :, : t + 1],
                v.detach()[:, :, : t + 1],
                g.detach()[:, :, : t + 1],
                scale=scale,
                doc_ids=doc_ids[:, : t + 1],
            )
        )
    assert torch.allclose(torch.cat(step_outs, dim=2), out_a, atol=1e-12, rtol=1e-12)

    chunk_out = forgetting_attn_torch(
        q.detach()[:, :, T - 4 :],
        k.detach(),
        v.detach(),
        g.detach(),
        scale=scale,
        doc_ids=doc_ids,
    )
    assert torch.allclose(chunk_out, out_a[:, :, T - 4 :], atol=1e-12, rtol=1e-12)


def test_forgetting_attn_mocked_cuda_dispatch(monkeypatch):
    B, HQ, H_kv, T, D = 2, 4, 2, 8, 16
    q = torch.randn(B, HQ, T, D, dtype=torch.bfloat16)
    k = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16)
    v = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(B, HQ, T, dtype=torch.bfloat16))
    cu_seqlens = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)

    calls: list[dict] = []

    def fake_fox(q_b, k_b, v_b, g_b, scale=None, window_size=None, cu_seqlens=None):
        calls.append(
            {
                "q_shape": tuple(q_b.shape),
                "k_shape": tuple(k_b.shape),
                "g_dtype": g_b.dtype,
                "scale": scale,
                "window_size": window_size,
                "cu_seqlens": cu_seqlens is not None,
            }
        )
        return torch.zeros_like(q_b)

    monkeypatch.setenv("NOTHINGUP_KERNELS", "forgetting_attn")
    monkeypatch.setattr(path_mod, "_FLA_FORGETTING_ATTN_CACHE", fake_fox)
    monkeypatch.setattr(path_mod, "_FLA_FORGETTING_ATTN_PROBED", True)

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        o_plain = forgetting_attn_fla_or_torch(q, k, v, g, window=4)
        o_varlen = forgetting_attn_fla_or_torch(q, k, v, g, cu_seqlens=cu_seqlens)
        o_cached = forgetting_attn_fla_or_torch(q, k, v, g, cached=True)

    assert len(calls) == 2
    assert calls[0]["q_shape"] == (B, T, HQ, D)
    assert calls[0]["k_shape"] == (B, T, H_kv, D)
    assert calls[0]["g_dtype"] == torch.float32
    assert calls[0]["window_size"] == 4
    assert calls[0]["cu_seqlens"] is False
    assert calls[1]["q_shape"] == (1, B * T, HQ, D)
    assert calls[1]["cu_seqlens"] is True
    assert o_plain.shape == (B, HQ, T, D)
    assert o_varlen.shape == (B, HQ, T, D)
    assert o_cached.shape == (B, HQ, T, D)


# ---------------------------------------------------------------------------
# 4. PaTH & PaTH-FoX Attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("T", [17, 64, 73])
def test_path_attn_exact_parity_vs_fla_naive(with_gate: bool, T: int):
    torch.manual_seed(100 + T + int(with_gate))
    B, HQ, H_kv, D = 2, 8, 2, 16
    scale = D**-0.5

    q = torch.randn(B, HQ, T, D, dtype=torch.float32)
    k = torch.randn(B, H_kv, T, D, dtype=torch.float32)
    v = torch.randn(B, H_kv, T, D, dtype=torch.float32)
    w = F.normalize(torch.randn(B, H_kv, T, D, dtype=torch.float32), dim=-1)
    beta = 2.0 * torch.sigmoid(torch.randn(B, H_kv, T, dtype=torch.float32))
    g = F.logsigmoid(torch.randn(B, HQ, T, dtype=torch.float32)) if with_gate else None

    got = path_attn_torch(q, k, v, w, beta, g=g, scale=scale)
    ref = _fla_naive_path_attn_ref(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        w.transpose(1, 2),
        beta.transpose(1, 2),
        g.transpose(1, 2) if g is not None else None,
        scale=scale,
        chunk_size=64,
    ).transpose(1, 2)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Check backward sweep vs chunked WY logit matrices on FP64
    if T <= 64:
        G = HQ // H_kv
        s_wy = _path_scores_chunked_wy(
            q.double(),
            k.double().repeat_interleave(G, dim=1),
            w.double().repeat_interleave(G, dim=1),
            beta.double().repeat_interleave(G, dim=1),
            chunk_size=16,
        )
        s_bs = _path_scores_backward_sweep(
            q.double(),
            k.double().repeat_interleave(G, dim=1),
            w.double().repeat_interleave(G, dim=1),
            beta.double().repeat_interleave(G, dim=1),
        )
        tril = torch.tril(torch.ones(T, T, dtype=torch.bool))
        assert torch.allclose(s_wy[..., tril], s_bs[..., tril], atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("with_gate", [False, True])
def test_path_attn_doc_isolation_incremental_and_grads(with_gate: bool):
    torch.manual_seed(202 + int(with_gate))
    B, HQ, H_kv, T, D = 2, 8, 2, 71, 16
    scale = D**-0.5

    # Keep Householder norms clean (unit w, beta in [0, 2])
    q = torch.randn(B, HQ, T, D, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, H_kv, T, D, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, H_kv, T, D, dtype=torch.float32, requires_grad=True)
    w_raw = torch.randn(B, H_kv, T, D, dtype=torch.float32, requires_grad=True)
    beta_raw = torch.randn(B, H_kv, T, dtype=torch.float32, requires_grad=True)
    g_raw = torch.randn(B, HQ, T, dtype=torch.float32, requires_grad=True) if with_gate else None

    w = F.normalize(w_raw, dim=-1)
    beta = 2.0 * torch.sigmoid(beta_raw)
    g = F.logsigmoid(g_raw) if g_raw is not None else None

    # Doc boundary crosses the chunk_size=64 boundary too!
    doc_ids = torch.tensor([[0] * 35 + [1] * 36, [0] * 20 + [1] * 25 + [2] * 26])

    full_out = path_attn_torch(q, k, v, w, beta, g=g, scale=scale, doc_ids=doc_ids)
    full_out.pow(2).mean().backward()

    for t in (q, k, v, w_raw, beta_raw):
        assert t.grad is not None and torch.isfinite(t.grad).all()
    if g_raw is not None:
        assert g_raw.grad is not None and torch.isfinite(g_raw.grad).all()

    # Cross-doc isolation: perturbing doc 0 must NOT affect doc 1 at all
    k_m, v_m, w_m, beta_m = k.detach().clone(), v.detach().clone(), w.detach().clone(), beta.detach().clone()
    g_m = g.detach().clone() if g is not None else None
    k_m[0, :, :35] += 50.0
    v_m[0, :, :35] -= 30.0
    w_m[0, :, :35] = F.normalize(torch.randn_like(w_m[0, :, :35]), dim=-1)
    beta_m[0, :, :35] = 1.9
    if g_m is not None:
        g_m[0, :, :35] -= 5.0
    mod_out = path_attn_torch(q.detach(), k_m, v_m, w_m, beta_m, g=g_m, scale=scale, doc_ids=doc_ids)
    assert torch.allclose(full_out.detach()[0, :, 35:], mod_out[0, :, 35:], atol=1e-5, rtol=1e-5)

    # Incremental 1-token-at-a-time decode matches full forward on a sequence spanning >1 chunk
    T_inc = 38
    doc_inc = doc_ids[:, :T_inc]
    full_inc = path_attn_torch(
        q.detach()[:, :, :T_inc],
        k.detach()[:, :, :T_inc],
        v.detach()[:, :, :T_inc],
        w.detach()[:, :, :T_inc],
        beta.detach()[:, :, :T_inc],
        g=g.detach()[:, :, :T_inc] if g is not None else None,
        scale=scale,
        doc_ids=doc_inc,
        chunk_size=16,
    )
    step_outs = []
    for t in range(T_inc):
        step_outs.append(
            path_attn_torch(
                q.detach()[:, :, t : t + 1],
                k.detach()[:, :, : t + 1],
                v.detach()[:, :, : t + 1],
                w.detach()[:, :, : t + 1],
                beta.detach()[:, :, : t + 1],
                g=g.detach()[:, :, : t + 1] if g is not None else None,
                scale=scale,
                doc_ids=doc_inc[:, : t + 1],
            )
        )
    assert torch.allclose(torch.cat(step_outs, dim=2), full_inc, atol=1e-5, rtol=1e-5)

    # Multi-token chunk decode (T_q = 5)
    chunk_inc = path_attn_torch(
        q.detach()[:, :, T_inc - 5 : T_inc],
        k.detach()[:, :, :T_inc],
        v.detach()[:, :, :T_inc],
        w.detach()[:, :, :T_inc],
        beta.detach()[:, :, :T_inc],
        g=g.detach()[:, :, :T_inc] if g is not None else None,
        scale=scale,
        doc_ids=doc_inc,
    )
    assert torch.allclose(chunk_inc, full_inc[:, :, T_inc - 5 : T_inc], atol=1e-5, rtol=1e-5)


def test_path_attn_mocked_cuda_dispatch_fp32_enforcement(monkeypatch):
    B, HQ, H_kv, T, D = 2, 8, 2, 16, 32
    q = torch.randn(B, HQ, T, D, dtype=torch.bfloat16)
    k = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16)
    v = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16)
    # Deliberately pass BF16 w, beta, g to verify dispatcher casts them strictly to FP32!
    w = F.normalize(torch.randn(B, H_kv, T, D, dtype=torch.bfloat16), dim=-1)
    beta = torch.sigmoid(torch.randn(B, H_kv, T, dtype=torch.bfloat16))
    g = F.logsigmoid(torch.randn(B, HQ, T, dtype=torch.bfloat16))
    cu_seqlens = torch.tensor([0, 16, 32], dtype=torch.int32)

    calls: list[dict] = []

    def fake_path(q_b, k_b, v_b, w_b, beta_b, g_b=None, scale=None, cu_seqlens=None, use_cache=False):
        calls.append(
            {
                "q_shape": tuple(q_b.shape),
                "k_shape": tuple(k_b.shape),
                "w_dtype": w_b.dtype,
                "beta_dtype": beta_b.dtype,
                "g_dtype": g_b.dtype if g_b is not None else None,
                "scale": scale,
                "cu_seqlens": cu_seqlens is not None,
                "use_cache": use_cache,
            }
        )
        return torch.zeros_like(q_b), None

    monkeypatch.setenv("NOTHINGUP_KERNELS", "path_attn")
    monkeypatch.setattr(path_mod, "_FLA_PATH_ATTN_CACHE", fake_path)
    monkeypatch.setattr(path_mod, "_FLA_PATH_ATTN_PROBED", True)

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        o1 = path_attn_fla_or_torch(q, k, v, w, beta, g=g)
        o2 = path_attn_fla_or_torch(q, k, v, w, beta, g=None, cu_seqlens=cu_seqlens)
        # Unsupported head_dim must fall back to PyTorch
        _ = path_attn_fla_or_torch(
            torch.randn(1, 2, 4, 24, dtype=torch.bfloat16),
            torch.randn(1, 2, 4, 24, dtype=torch.bfloat16),
            torch.randn(1, 2, 4, 24, dtype=torch.bfloat16),
            torch.randn(1, 2, 4, 24, dtype=torch.bfloat16),
            torch.zeros(1, 2, 4, dtype=torch.bfloat16),
        )
        # Active-profile selection (without NOTHINGUP_KERNELS)
        monkeypatch.delenv("NOTHINGUP_KERNELS", raising=False)
        fake_prof = SimpleNamespace(selected_kernels={"path_attn": "fla_parallel_path_attn"})
        with patch("nothingup.kernel.execution.get_active_profile", return_value=fake_prof):
            _ = path_attn_fla_or_torch(q, k, v, w, beta, g=g)

    assert len(calls) == 3
    for c in calls:
        assert c["w_dtype"] == torch.float32
        assert c["beta_dtype"] == torch.float32
        assert c["use_cache"] is False
    assert calls[0]["g_dtype"] == torch.float32
    assert calls[0]["q_shape"] == (B, T, HQ, D)
    assert calls[0]["k_shape"] == (B, T, H_kv, D)
    assert calls[0]["cu_seqlens"] is False
    assert calls[1]["g_dtype"] is None
    assert calls[1]["q_shape"] == (1, B * T, HQ, D)
    assert calls[1]["cu_seqlens"] is True
    assert o1.shape == (B, HQ, T, D)
    assert o2.shape == (B, HQ, T, D)


def test_chunk_cumprod_householder_bwd_torch_varlen_and_fixed():
    """Verify the <155 KB SRAM Householder bwd helper matches step-by-step exact algebra for fixed & varlen."""
    torch.manual_seed(99)
    HQ, H, K, BT, S = 4, 2, 16, 4, 8
    # Varlen: 2 packed docs of length 10 (2 splits: 8+2, 3 chunks: 4+4+2) and 6 (1 split: 6, 2 chunks: 4+2)
    cu = torch.tensor([0, 10, 16], dtype=torch.long)
    T = 16
    w1 = torch.randn(1, T, H, K, dtype=torch.float32)
    w2 = torch.randn(1, T, H, K, dtype=torch.float32)
    k = torch.randn(1, T, H, K, dtype=torch.float32)
    dk = torch.randn(1, T, HQ, K, dtype=torch.float32)
    hc_suffix = torch.randn(5, H, K, K, dtype=torch.float32) * 0.1
    dhc_whole = torch.randn(3, HQ, K, K, dtype=torch.float32) * 0.1

    dw1, dw2, dk_new = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1, w2=w2, hc_suffix=hc_suffix, dhc_whole=dhc_whole, k=k, dk=dk, S=S, BT=BT, cu_seqlens=cu
    )
    assert dw1.shape == (1, T, HQ, K)
    assert dw2.shape == (1, T, HQ, K)
    assert dk_new.shape == (1, T, HQ, K)
    assert torch.isfinite(dw1).all() and torch.isfinite(dw2).all() and torch.isfinite(dk_new).all()

    # Cross-check doc 1 (single split of len 6, hc chunks 3 & 4, dhc split 2) against direct single-doc call
    dw1_d1, dw2_d1, dkn_d1 = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1[:, 10:16],
        w2=w2[:, 10:16],
        hc_suffix=hc_suffix[3:5],
        dhc_whole=dhc_whole[2:3],
        k=k[:, 10:16],
        dk=dk[:, 10:16],
        S=S,
        BT=BT,
        cu_seqlens=None,
    )
    assert torch.allclose(dw1[:, 10:16], dw1_d1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dw2[:, 10:16], dw2_d1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dk_new[:, 10:16], dkn_d1, atol=1e-5, rtol=1e-5)


def test_chunk_cumprod_householder_bwd_torch_gqa_zero_sync_parity():
    """Verify broadcast GQA (8/2) and zero-sink padding match exact step-by-step algebra on uneven splits."""
    torch.manual_seed(123)
    HQ, H, K, BT, S = 8, 2, 32, 4, 12
    # 3 packed docs: lengths 14 (2 splits: 12+2), 5 (1 split), 13 (2 splits: 12+1) -> T=32
    cu = torch.tensor([0, 14, 19, 32], dtype=torch.long)
    T = 32
    w1 = torch.randn(1, T, H, K, dtype=torch.bfloat16)
    w2 = torch.randn(1, T, H, K, dtype=torch.bfloat16)
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16)
    dk = torch.randn(1, T, HQ, K, dtype=torch.bfloat16)
    # Chunks per doc: ceil(14/4)=4, ceil(5/4)=2, ceil(13/4)=4 -> 10 chunks
    hc_suffix = torch.randn(10, H, K, K, dtype=torch.bfloat16) * 0.1
    # Splits per doc: ceil(14/12)=2, ceil(5/12)=1, ceil(13/12)=2 -> 5 splits
    dhc_whole = torch.randn(5, HQ, K, K, dtype=torch.float32) * 0.1

    dw1, dw2, dk_new = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1, w2=w2, hc_suffix=hc_suffix, dhc_whole=dhc_whole, k=k, dk=dk, S=S, BT=BT, cu_seqlens=cu
    )
    # Cross-check each doc independently against un-packed fixed-length calls
    doc_slices = [
        (0, 14, 0, 4, 0, 2),
        (14, 19, 4, 6, 2, 3),
        (19, 32, 6, 10, 3, 5),
    ]
    for s0, s1, c0, c1, sp0, sp1 in doc_slices:
        d1, d2, dkn = path_mod._chunk_cumprod_householder_bwd_torch(
            w1=w1[:, s0:s1],
            w2=w2[:, s0:s1],
            hc_suffix=hc_suffix[c0:c1],
            dhc_whole=dhc_whole[sp0:sp1],
            k=k[:, s0:s1],
            dk=dk[:, s0:s1],
            S=S,
            BT=BT,
            cu_seqlens=None,
        )
        assert torch.allclose(dw1[:, s0:s1], d1, atol=1e-4, rtol=1e-4)
        assert torch.allclose(dw2[:, s0:s1], d2, atol=1e-4, rtol=1e-4)
        assert torch.allclose(dk_new[:, s0:s1], dkn, atol=1e-4, rtol=1e-4)


def test_chunk_cumprod_householder_bwd_zero_sync_and_cache() -> None:
    """Verify varlen backward never calls `cu_seqlens.tolist()` and fixed-length caches split metadata."""
    torch.manual_seed(321)
    path_mod._PATH_FIXED_META_CACHE.clear()

    HQ, H, K, BT, S = 4, 2, 16, 4, 8
    # Include a 0-length document in cu_seqlens to verify edge-case safety!
    cu = torch.tensor([0, 0, 10, 10, 16], dtype=torch.long)
    T = 16
    w1 = torch.randn(1, T, H, K, dtype=torch.float32)
    w2 = torch.randn(1, T, H, K, dtype=torch.float32)
    k = torch.randn(1, T, H, K, dtype=torch.float32)
    dk = torch.randn(1, T, HQ, K, dtype=torch.float32)
    hc_suffix = torch.randn(5, H, K, K, dtype=torch.float32) * 0.1
    dhc_whole = torch.randn(3, HQ, K, K, dtype=torch.float32) * 0.1

    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host sync .tolist() forbidden!")):
        dw1_v, dw2_v, dkn_v = path_mod._chunk_cumprod_householder_bwd_torch(
            w1=w1, w2=w2, hc_suffix=hc_suffix, dhc_whole=dhc_whole, k=k, dk=dk, S=S, BT=BT, cu_seqlens=cu
        )
    assert torch.isfinite(dw1_v).all() and torch.isfinite(dw2_v).all() and torch.isfinite(dkn_v).all()

    # Cross-check against clean 2-doc cu_seqlens without empty docs
    dw1_ref, dw2_ref, dkn_ref = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1,
        w2=w2,
        hc_suffix=hc_suffix,
        dhc_whole=dhc_whole,
        k=k,
        dk=dk,
        S=S,
        BT=BT,
        cu_seqlens=torch.tensor([0, 10, 16], dtype=torch.long),
    )
    assert torch.allclose(dw1_v, dw1_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(dw2_v, dw2_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(dkn_v, dkn_ref, atol=1e-6, rtol=1e-6)

    # Fixed-length metadata cache populated and reused on repeated calls
    dw1_f1, _, _ = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1[:, :8], w2=w2[:, :8], hc_suffix=hc_suffix[:2], dhc_whole=dhc_whole[:1], k=k[:, :8], dk=dk[:, :8], S=S, BT=BT
    )
    assert (1, 8, S, BT, dk.device) in path_mod._PATH_FIXED_META_CACHE
    meta_obj = path_mod._PATH_FIXED_META_CACHE[(1, 8, S, BT, dk.device)]
    dw1_f2, _, _ = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1[:, :8], w2=w2[:, :8], hc_suffix=hc_suffix[:2], dhc_whole=dhc_whole[:1], k=k[:, :8], dk=dk[:, :8], S=S, BT=BT
    )
    assert path_mod._PATH_FIXED_META_CACHE[(1, 8, S, BT, dk.device)] is meta_obj
    assert torch.equal(dw1_f1, dw1_f2)

    # 5D dhc_whole `(B, n_splits_per_doc, HQ, K, K)` (fla-core fixed-length B>1 layout) and `(1, NS, HQ, K, K)` varlen
    B5, T5 = 2, 16
    w1_5 = torch.randn(B5, T5, H, K, dtype=torch.float32)
    w2_5 = torch.randn(B5, T5, H, K, dtype=torch.float32)
    k_5 = torch.randn(B5, T5, H, K, dtype=torch.float32)
    dk_5 = torch.randn(B5, T5, HQ, K, dtype=torch.float32)
    hc_5 = torch.randn(B5, 4, H, K, K, dtype=torch.float32) * 0.1
    dhc_5 = torch.randn(B5, 2, HQ, K, K, dtype=torch.float32) * 0.1  # B=2, 2 splits/doc -> NS=4
    dw1_5, dw2_5, dkn_5 = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1_5, w2=w2_5, hc_suffix=hc_5, dhc_whole=dhc_5, k=k_5, dk=dk_5, S=S, BT=BT, cu_seqlens=None
    )
    dw1_4, dw2_4, dkn_4 = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1_5, w2=w2_5, hc_suffix=hc_5.reshape(-1, H, K, K), dhc_whole=dhc_5.reshape(4, HQ, K, K),
        k=k_5, dk=dk_5, S=S, BT=BT, cu_seqlens=None,
    )
    assert torch.allclose(dw1_5, dw1_4, atol=1e-6, rtol=1e-6)
    assert torch.allclose(dw2_5, dw2_4, atol=1e-6, rtol=1e-6)
    assert torch.allclose(dkn_5, dkn_4, atol=1e-6, rtol=1e-6)

    dw1_v5, _, _ = path_mod._chunk_cumprod_householder_bwd_torch(
        w1=w1, w2=w2, hc_suffix=hc_suffix, dhc_whole=dhc_whole.unsqueeze(0), k=k, dk=dk, S=S, BT=BT, cu_seqlens=cu
    )
    assert torch.allclose(dw1_v5, dw1_v, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 5. WS2: Triton mHC custom_op registration, exact backward, & slot priority
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streams", [2, 4, 8])
def test_triton_mhc_sinkhorn_backward_and_custom_ops(streams: int) -> None:
    from nothingup.kernel import execution
    from nothingup.kernel import triton_kernels as tk

    # ExecutionRegistry slot priority: fla_fused_hc -> triton_mhc -> torch_mhc
    cands = [c.name for c in execution.DEFAULT_REGISTRY.candidates("mhc")]
    assert cands == ["fla_fused_hc", "triton_mhc", "torch_mhc"]

    # Exact analytical backward parity against PyTorch unrolled autograd across moderate & extreme logits
    torch.manual_seed(55 + streams)
    for scale in (1.0, 20.0, 100.0):
        x = (torch.rand(3, streams, streams, dtype=torch.float32) * 2.0 - 1.0) * scale
        x_ref = x.clone().requires_grad_(True)
        p_ref = sinkhorn_knopp(x_ref, iters=20, _force_torch=True)
        g_out = torch.randn_like(p_ref)
        p_ref.backward(g_out)

        dx_bwd = tk._sinkhorn_knopp_bwd_torch_ref(g_out, x, p_ref.detach(), iters=20)
        assert torch.isfinite(dx_bwd).all()
        assert torch.allclose(dx_bwd, x_ref.grad, atol=1e-4, rtol=1e-4)

    # Custom ops support forward, backward, mixed BF16/FP32 dtypes, and meta fake-tensor tracing
    sk_op, rd_op, wr_op = tk._ensure_mhc_custom_ops()
    lx = torch.randn(2, 3, streams, streams, dtype=torch.float32, requires_grad=True)
    p = sk_op(lx, 20)
    p_ref = sinkhorn_knopp(lx.detach(), iters=20, _force_torch=True)
    assert torch.allclose(p, p_ref, atol=1e-6, rtol=1e-6)
    p.square().sum().backward()
    assert lx.grad is not None and torch.isfinite(lx.grad).all()

    X = torch.randn(2, 3, streams, 32, dtype=torch.bfloat16, requires_grad=True)
    pre = torch.rand(2, 3, streams, dtype=torch.float32, requires_grad=True)
    h = rd_op(X, pre)
    h.square().sum().backward()
    assert h.dtype == torch.bfloat16
    assert X.grad is not None and pre.grad is not None

    X2 = torch.randn(2, 3, streams, 32, dtype=torch.bfloat16, requires_grad=True)
    br = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
    post = torch.rand(2, 3, streams, dtype=torch.float32, requires_grad=True)
    mix = torch.softmax(torch.randn(2, 3, streams, streams, dtype=torch.float32), dim=-1).requires_grad_(True)
    y = wr_op(X2, br, post, mix)
    y.square().sum().backward()
    assert y.dtype == torch.bfloat16
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (X2, br, post, mix))

    # Meta device fake-tensor checks (torch.compile compatibility)
    with torch.device("meta"):
        assert sk_op(torch.empty(2, 3, streams, streams), 20).shape == (2, 3, streams, streams)
        assert rd_op(torch.empty(2, 3, streams, 32, dtype=torch.bfloat16), torch.empty(2, 3, streams)).shape == (2, 3, 32)
        assert wr_op(
            torch.empty(2, 3, streams, 32, dtype=torch.bfloat16),
            torch.empty(2, 3, 32, dtype=torch.bfloat16),
            torch.empty(2, 3, streams),
            torch.empty(2, 3, streams, streams),
        ).shape == (2, 3, streams, 32)


def test_mhc_dispatches_to_triton_mhc_when_fla_absent(monkeypatch) -> None:
    from nothingup.kernel import triton_kernels as tk

    sub = MHCSublayer(16, streams=4, dynamic=True).to(torch.bfloat16)
    X = torch.randn(2, 3, 4, 16, dtype=torch.bfloat16)
    hits: list[str] = []

    def fake_sk(logits, iters=20):
        hits.append("sinkhorn")
        return sinkhorn_knopp(logits, iters=iters, _force_torch=True)

    def fake_read(x_arg, pre_arg):
        hits.append("read")
        return sub.read(x_arg, pre_arg, _force_torch=True)

    def fake_write(x_arg, br_arg, post_arg, mix_arg):
        hits.append("write")
        return sub.write(x_arg, br_arg, post_arg, mix_arg, _force_torch=True)

    monkeypatch.setenv("NOTHINGUP_KERNELS", "mhc")
    monkeypatch.setattr(mhc_mod, "_FLA_FUSED_HC_CACHE", None)
    monkeypatch.setattr(mhc_mod, "_FLA_FUSED_HC_PROBED", True)
    monkeypatch.setattr(tk, "has_triton", lambda: True)
    monkeypatch.setattr(tk, "triton_sinkhorn_knopp", fake_sk)
    monkeypatch.setattr(tk, "triton_mhc_read", fake_read)
    monkeypatch.setattr(tk, "triton_mhc_write", fake_write)

    with patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda _self: True)):
        pre, post, mixing = sub.coeffs(X)
        h = sub.read(X, pre)
        y = sub.write(X, h, post, mixing)

    assert hits == ["sinkhorn", "read", "write"]
    assert y.shape == X.shape
