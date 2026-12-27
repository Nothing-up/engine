"""Unit tests for Workstream 2 linear-mixer kernels: KDA, LogLinearAttn, and GDN2."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel.models import gpt_torch_ext as _gpt_torch_ext  # noqa: E402, F401
from nothingup.kernel.models import gpt_torch_ext_ssm as ssm  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext_ssm_v2 as ssm_v2  # noqa: E402
from nothingup.kernel.models.gpt_torch import LayerCache  # noqa: E402


def _make_cfg(width: int = 32, heads: int = 4):
    return SimpleNamespace(width=width, heads=heads)


def _reference_kda_recurrent(q, k, v, g, beta, *, doc_ids=None, initial_state=None):
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    S = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, H, Dk, Dv), dtype=torch.float32)
    )
    outs = []
    for t in range(T):
        if doc_ids is not None and t > 0:
            starts = doc_ids[:, t] != doc_ids[:, t - 1]
            S = torch.where(starts.view(B, 1, 1, 1), torch.zeros_like(S), S)
        S = torch.exp(g[:, t])[..., None] * S
        kv = (S * k[:, t][..., None]).sum(2)
        delta = (v[:, t] - kv) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * delta[:, :, None, :]
        outs.append((S * q[:, t][..., None]).sum(2))
    return torch.stack(outs, dim=1), S


def _reference_naive_log_linear(q, k, v, g, level_scales, scale):
    """Verbatim mirror of `fla.ops.log_linear_attn.naive.naive_log_linear_attn`."""
    num_groups, num_heads = k.shape[2], v.shape[2]
    if num_groups != num_heads:
        q = q.repeat_interleave(num_heads // num_groups, dim=2)
        k = k.repeat_interleave(num_heads // num_groups, dim=2)
    a = g.permute(0, 2, 1).double()
    L = level_scales.permute(0, 2, 3, 1).double()
    T = a.size(-1)
    cs = torch.cumsum(a, dim=-1)
    seg = cs[..., :, None] - cs[..., None, :]
    tril = torch.tril(torch.ones(T, T, dtype=torch.bool))
    A = torch.exp(seg.masked_fill(~tril, -float("inf")))
    H_mat = torch.zeros_like(A)
    for level in range(int(math.ceil(math.log2(max(T, 1)))) + 1):
        if level == 0:
            mask = torch.diag_embed(L[..., 0, :])
        else:
            indices = torch.cartesian_prod(torch.arange(T), torch.arange(T))
            cond = (
                (indices[:, 0] % (1 << level) >= (1 << (level - 1)))
                & (indices[:, 1] + (1 << (level - 1)) >= indices[:, 0] - (indices[:, 0] % (1 << (level - 1))))
                & (indices[:, 1] < indices[:, 0] - (indices[:, 0] % (1 << (level - 1))))
            ).view(T, T)
            mask = torch.where(
                cond,
                L[..., level, :].unsqueeze(-1).expand(*([-1] * (len(L.shape) - 2)), T, T),
                torch.zeros((), dtype=L.dtype),
            )
        H_mat = H_mat + A * mask
    M = torch.einsum("bhlc,blhn,bchn->bhlc", H_mat, q.double(), k.double())
    return (torch.einsum("bhlc,bchp->blhp", M, v.double()) * scale).float()


def _reference_naive_gdn2(q, k, v, g, b, w, *, scale=None, initial_state=None):
    """Verbatim mirror of `fla.ops.gdn2.naive.naive_recurrent_gdn2`."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    q, k, v, g, b, w = (t.transpose(1, 2).contiguous().double() for t in (q, k, v, g, b, w))
    B, H, T, K = k.shape
    V = v.shape[-1]
    o = torch.zeros(B, H, T, V, dtype=torch.float64)
    h = torch.zeros(B, H, K, V, dtype=torch.float64) if initial_state is None else initial_state.double().clone()
    q = q * scale
    for t in range(T):
        b_q, b_k, b_v = q[:, :, t], k[:, :, t], v[:, :, t]
        b_g, b_b, b_w = g[:, :, t], b[:, :, t], w[:, :, t]
        h = h * b_g.exp().unsqueeze(-1)
        erase = ((b_b * b_k).unsqueeze(-1) * h).sum(-2)
        b_v_new = b_w * b_v - erase
        h = h + b_k.unsqueeze(-1) * b_v_new.unsqueeze(-2)
        o[:, :, t] = (b_q.unsqueeze(-1) * h).sum(-2)
    return o.transpose(1, 2).contiguous().float(), h.float()


# ---------------------------------------------------------------- KDA tests


@pytest.mark.parametrize("T", [1, 5, 16, 19, 32, 37])
def test_delta_rule_channel_parity_and_initial_state(T: int):
    torch.manual_seed(0)
    B, H, D = 2, 3, 8
    q = ssm.l2norm(torch.randn(B, T, H, D)) * (D**-0.5)
    k = ssm.l2norm(torch.randn(B, T, H, D))
    v = torch.randn(B, T, H, D)
    g = -0.05 - 0.3 * torch.rand(B, T, H, D)
    beta = 1.8 * torch.sigmoid(torch.randn(B, T, H))
    h0 = torch.randn(B, H, D, D) * 0.2

    # Backward-compatible single return value.
    out_only = ssm.delta_rule_channel_torch(q, k, v, g, beta, chunk=16)
    ref_zero, _ = _reference_kda_recurrent(q, k, v, g, beta)
    torch.testing.assert_close(out_only, ref_zero, rtol=1e-4, atol=1e-4)

    # With initial_state and return_final_state.
    out, h_final = ssm.delta_rule_channel_torch(q, k, v, g, beta, chunk=16, initial_state=h0, return_final_state=True)
    ref, ref_h = _reference_kda_recurrent(q, k, v, g, beta, initial_state=h0)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_final, ref_h, rtol=1e-4, atol=1e-4)

    # Chunked split parity: run first half -> state -> second half.
    if T > 1:
        split = T // 2
        o1, s1 = ssm.delta_rule_channel_torch(
            q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta[:, :split],
            chunk=16, initial_state=h0, return_final_state=True,
        )
        o2, s2 = ssm.delta_rule_channel_torch(
            q[:, split:], k[:, split:], v[:, split:], g[:, split:], beta[:, split:],
            chunk=16, initial_state=s1, return_final_state=True,
        )
        torch.testing.assert_close(torch.cat([o1, o2], dim=1), out, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(s2, h_final, rtol=1e-4, atol=1e-4)


def test_delta_rule_channel_in_kernel_l2norm_and_doc_isolation():
    torch.manual_seed(1)
    B, T, H, D = 2, 20, 3, 8
    q_raw = torch.randn(B, T, H, D) * 3.0
    k_raw = torch.randn(B, T, H, D) * 2.5
    v = torch.randn(B, T, H, D)
    g = -0.1 * torch.rand(B, T, H, D)
    beta = 1.5 * torch.sigmoid(torch.randn(B, T, H))

    out_in = ssm.delta_rule_channel_torch(q_raw, k_raw, v, g, beta, use_qk_l2norm_in_kernel=True)
    out_pre = ssm.delta_rule_channel_torch(ssm.l2norm(q_raw) * (D**-0.5), ssm.l2norm(k_raw), v, g, beta)
    torch.testing.assert_close(out_in, out_pre, rtol=1e-5, atol=1e-5)

    # Multiple doc resets inside a single chunk of 16 must produce zero NaNs and strict doc isolation.
    doc_ids = torch.tensor(
        [
            [0, 0, 1, 1, 2, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9],
        ]
    )
    out_a, h_a = ssm.delta_rule_channel_torch(q_raw, k_raw, v, g, beta, doc_ids=doc_ids, return_final_state=True)
    assert torch.isfinite(out_a).all() and torch.isfinite(h_a).all()

    ref_a, ref_ha = _reference_kda_recurrent(q_raw, k_raw, v, g, beta, doc_ids=doc_ids)
    torch.testing.assert_close(out_a, ref_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_a, ref_ha, rtol=1e-5, atol=1e-5)

    # Mutating earlier docs must not affect doc 5 in batch 0 (positions 10..19).
    v_mut = v.clone()
    v_mut[0, :10] += 100.0
    out_b = ssm.delta_rule_channel_torch(q_raw, k_raw, v_mut, g, beta, doc_ids=doc_ids)
    torch.testing.assert_close(out_a[0, 10:], out_b[0, 10:], rtol=0.0, atol=0.0)


def test_deltanet_kda_forward_step_and_valid_mask():
    torch.manual_seed(2)
    cfg = _make_cfg(width=32, heads=4)
    mod = ssm.DeltaNet(cfg, {"deltanet": {"heads": 4, "head_dim": 8, "d_conv": 4, "allow_neg_eigval": True}}, channel=True)
    x = torch.randn(2, 19, 32)
    with torch.no_grad():
        ref = mod(x)
        # Full prefill in one call.
        c_full = LayerCache()
        out_full = mod.forward_step(x, c_full)
        torch.testing.assert_close(out_full, ref, rtol=1e-4, atol=1e-4)

        # Prefill 7 + 1-token decode to 19.
        c_inc = LayerCache()
        outs = [mod.forward_step(x[:, :7], c_inc)]
        for t in range(7, 19):
            outs.append(mod.forward_step(x[:, t : t + 1], c_inc))
        torch.testing.assert_close(torch.cat(outs, dim=1), ref, rtol=1e-4, atol=1e-4)

        # Left-padded batch 0 (3 pad tokens) vs unpadded batch 0.
        x_pad = torch.cat([torch.randn(1, 3, 32), x[:1, :10]], dim=1)
        vm = torch.tensor([[False, False, False] + [True] * 10])
        c_pad = LayerCache()
        out_pad = mod.forward_step(x_pad, c_pad, valid_mask=vm)
        out_dec = mod.forward_step(x[:1, 10:15], c_pad)
        torch.testing.assert_close(out_pad[:, 3:], ref[:1, :10], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out_dec, ref[:1, 10:15], rtol=1e-4, atol=1e-4)


def test_kda_mocked_fla_dispatch(monkeypatch):
    B, T, H, D = 2, 12, 4, 8
    q = torch.randn(B, T, H, D)
    k = torch.randn(B, T, H, D)
    v = torch.randn(B, T, H, D)
    g = -0.1 * torch.rand(B, T, H, D)
    beta = torch.rand(B, T, H)
    h0 = torch.randn(B, H, D, D)
    cu = torch.tensor([0, 12, 24], dtype=torch.long)

    mock_chunk = MagicMock(return_value=(torch.zeros(1, B * T, H, D), torch.zeros(B, H, D, D)))
    mock_rec = MagicMock(return_value=(torch.zeros(B, 1, H, D), torch.zeros(B, H, D, D)))
    monkeypatch.setattr(ssm_v2, "_kda_kernel_enabled", lambda: True)
    monkeypatch.setattr(ssm_v2, "fla_chunk_kda", lambda: mock_chunk)
    monkeypatch.setattr(ssm_v2, "fla_fused_recurrent_kda", lambda: mock_rec)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    # cu_seqlens flattening
    out, fs = ssm_v2.kda_fla_or_torch(
        q, k, v, g, beta, cu_seqlens=cu, initial_state=h0, return_final_state=True, use_qk_l2norm_in_kernel=True
    )
    assert out.shape == (B, T, H, D)
    assert fs.shape == (B, H, D, D)
    mock_chunk.assert_called_once()
    args, kw = mock_chunk.call_args
    assert args[0].shape == (1, B * T, H, D)
    assert args[3].dtype == torch.float32 and args[4].dtype == torch.float32
    assert kw["use_gate_in_kernel"] is False
    assert kw["use_qk_l2norm_in_kernel"] is True
    assert kw["scale"] == pytest.approx(D**-0.5)
    assert kw["cu_seqlens"] is cu
    assert kw["output_final_state"] is True
    assert kw["initial_state"].dtype == torch.float32

    # doc_ids reset when cu_seqlens is None
    mock_chunk.reset_mock()
    mock_chunk.return_value = (torch.zeros(B, T, H, D), None)
    doc_ids = torch.cat([torch.zeros(B, 6, dtype=torch.long), torch.ones(B, 6, dtype=torch.long)], dim=1)
    ssm_v2.kda_fla_or_torch(q, k, v, g, beta, doc_ids=doc_ids)
    args, kw = mock_chunk.call_args
    assert args[0].shape == (B, T, H, D)
    assert kw["scale"] == 1.0
    assert (args[3][:, 6] == -40.0).all()

    # T == 1 + initial_state dispatches to fused_recurrent_kda
    out1, fs1 = ssm_v2.kda_fla_or_torch(
        q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1], initial_state=h0, return_final_state=True
    )
    assert out1.shape == (B, 1, H, D) and fs1.shape == (B, H, D, D)
    mock_rec.assert_called_once()


# ---------------------------------------------------------------- LogLinearAttn tests


@pytest.mark.parametrize("T", [1, 2, 3, 7, 8, 9, 16, 19])
@pytest.mark.parametrize("G,H", [(4, 4), (2, 4)])
def test_log_linear_attn_torch_matches_naive(T: int, G: int, H: int):
    torch.manual_seed(3 + T + G)
    B, D = 2, 8
    L = max(1, int(math.ceil(math.log2(max(T, 1)))) + 1)
    q = ssm.l2norm(torch.randn(B, T, G, D))
    k = ssm.l2norm(torch.randn(B, T, G, D))
    v = torch.randn(B, T, H, D)
    g = -0.05 - 0.2 * torch.rand(B, T, H)
    ls = F.softplus(torch.randn(B, T, H, L))

    out = ssm_v2.log_linear_attn_torch(q, k, v, g, ls, scale=D**-0.5)
    ref = _reference_naive_log_linear(q, k, v, g, ls, scale=D**-0.5)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_log_linear_attn_doc_isolation():
    torch.manual_seed(4)
    B, T, G, H, D = 2, 16, 2, 4, 8
    L = 5
    q = ssm.l2norm(torch.randn(B, T, G, D))
    k = ssm.l2norm(torch.randn(B, T, G, D))
    v = torch.randn(B, T, H, D)
    g = -0.1 * torch.rand(B, T, H)
    ls = F.softplus(torch.randn(B, T, H, L))
    doc_ids = torch.tensor([[0] * 5 + [1] * 6 + [2] * 5, [0] * 8 + [1] * 8])

    out_a = ssm_v2.log_linear_attn_torch(q, k, v, g, ls, doc_ids=doc_ids)
    v_mut = v.clone()
    v_mut[0, :5] += 50.0
    v_mut[1, :8] -= 50.0
    out_b = ssm_v2.log_linear_attn_torch(q, k, v_mut, g, ls, doc_ids=doc_ids)
    torch.testing.assert_close(out_a[0, 5:], out_b[0, 5:], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_a[1, 8:], out_b[1, 8:], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("kv_heads", [4, 2])
def test_log_linear_module_forward_step_and_backward(kv_heads: int):
    torch.manual_seed(5 + kv_heads)
    cfg = _make_cfg(width=32, heads=4)
    mod = ssm_v2.LogLinearAttn(
        cfg, {"log_linear": {"heads": 4, "kv_heads": kv_heads, "head_dim": 8, "d_conv": 4, "max_levels": 8}}
    )
    # Gradient check across all parameters.
    x_g = torch.randn(2, 11, 32, requires_grad=True)
    y_g = mod(x_g)
    y_g.square().mean().backward()
    assert x_g.grad is not None and torch.isfinite(x_g.grad).all()
    for name, p in mod.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {name}"

    with torch.no_grad():
        for T in (1, 3, 7, 8, 9, 16, 19):
            x = torch.randn(2, T, 32)
            ref = mod(x)
            # Full prefill
            c1 = LayerCache()
            out1 = mod.forward_step(x, c1)
            torch.testing.assert_close(out1, ref, rtol=1e-4, atol=1e-4)

            # Split prefill + 1-token-at-a-time decode across power-of-2 boundaries.
            if T > 1:
                c2 = LayerCache()
                split = min(7, T // 2)
                parts = [mod.forward_step(x[:, :split], c2)]
                for t in range(split, T):
                    parts.append(mod.forward_step(x[:, t : t + 1], c2))
                torch.testing.assert_close(torch.cat(parts, dim=1), ref, rtol=1e-4, atol=1e-4)

        # Left-padded batch with different valid lengths per row, followed by 1-token decode!
        x_full = torch.randn(2, 14, 32)
        ref_b0 = mod(x_full[:1, :11])  # 11 valid tokens
        ref_b1 = mod(x_full[1:2, :14])  # 14 valid tokens
        pad_b0 = torch.cat([torch.randn(1, 3, 32), x_full[:1, :7]], dim=1)  # 3 pads + 7 valid = 10
        pre_b1 = x_full[1:2, :10]  # 10 valid
        x_pre = torch.cat([pad_b0, pre_b1], dim=0)
        vm = torch.tensor([[False, False, False] + [True] * 7, [True] * 10])
        c_pad = LayerCache()
        out_pre = mod.forward_step(x_pre, c_pad, valid_mask=vm)
        torch.testing.assert_close(out_pre[0, 3:], ref_b0[0, :7], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out_pre[1], ref_b1[0, :10], rtol=1e-4, atol=1e-4)
        # Continue decoding 4 more tokens simultaneously with diverged Fenwick counts [7, 10] -> [11, 14].
        dec_in = torch.cat([x_full[:1, 7:11], x_full[1:2, 10:14]], dim=0)
        dec_outs = [mod.forward_step(dec_in[:, t : t + 1], c_pad) for t in range(4)]
        dec = torch.cat(dec_outs, dim=1)
        torch.testing.assert_close(dec[0], ref_b0[0, 7:11], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dec[1], ref_b1[0, 10:14], rtol=1e-4, atol=1e-4)


def test_log_linear_mocked_fla_dispatch(monkeypatch):
    B, T, G, H, D, L = 2, 10, 2, 4, 64, 5
    q = torch.randn(B, T, G, D)
    k = torch.randn(B, T, G, D)
    v = torch.randn(B, T, H, D)
    g = -0.1 * torch.rand(B, T, H)
    ls = F.softplus(torch.randn(B, T, H, L))
    cu = torch.tensor([0, 10, 20], dtype=torch.long)

    mock_ll = MagicMock(return_value=(torch.zeros(1, B * T, H, D), None))
    monkeypatch.setattr(ssm_v2, "_log_linear_kernel_enabled", lambda: True)
    monkeypatch.setattr(ssm_v2, "fla_chunk_log_linear_attn", lambda: mock_ll)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    out = ssm_v2.log_linear_fla_or_torch(q, k, v, g, ls, scale=D**-0.5, cu_seqlens=cu)
    assert out.shape == (B, T, H, D)
    args, kw = mock_ll.call_args
    assert args[0].shape == (1, B * T, G, D)
    assert args[2].shape == (1, B * T, H, D)
    assert args[3].shape == (1, B * T, H)
    assert args[4].shape == (1, B * T, H, L)
    assert kw["cu_seqlens"] is cu
    assert kw["scale"] == pytest.approx(D**-0.5)

    mock_ll.reset_mock()
    mock_ll.return_value = (torch.zeros(B, T, H, D), None)
    doc_ids = torch.cat([torch.zeros(B, 5, dtype=torch.long), torch.ones(B, 5, dtype=torch.long)], dim=1)
    ssm_v2.log_linear_fla_or_torch(q, k, v, g, ls, doc_ids=doc_ids)
    args, _ = mock_ll.call_args
    assert (args[3][:, 5] == -40.0).all()


# ---------------------------------------------------------------- GDN-2 tests


def test_gdn2_torch_matches_naive_and_recovers_kda():
    torch.manual_seed(6)
    B, T, H, D = 2, 17, 4, 8
    q = ssm.l2norm(torch.randn(B, T, H, D))
    k = ssm.l2norm(torch.randn(B, T, H, D))
    v = torch.randn(B, T, H, D)
    g = -0.05 - 0.3 * torch.rand(B, T, H, D)
    b = 2.0 * torch.sigmoid(torch.randn(B, T, H, D))
    w = torch.sigmoid(torch.randn(B, T, H, D))
    h0 = torch.randn(B, H, D, D) * 0.1

    out, hf = ssm_v2.gdn2_torch(q, k, v, g, b, w, scale=D**-0.5, initial_state=h0, return_final_state=True)
    ref, ref_h = _reference_naive_gdn2(q, k, v, g, b, w, scale=D**-0.5, initial_state=h0)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hf, ref_h, rtol=1e-4, atol=1e-4)

    # Setting b = w = beta (scalar broadcast across channels) must recover KDA exactly!
    beta = 1.6 * torch.sigmoid(torch.randn(B, T, H))
    beta_ch = beta.unsqueeze(-1).expand(B, T, H, D)
    out_gdn2, h_gdn2 = ssm_v2.gdn2_torch(
        q, k, v, g, beta_ch, beta_ch, scale=D**-0.5, initial_state=h0, return_final_state=True
    )
    out_kda, h_kda = ssm.delta_rule_channel_torch(
        q * (D**-0.5), k, v, g, beta, chunk=16, initial_state=h0, return_final_state=True
    )
    torch.testing.assert_close(out_gdn2, out_kda, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_gdn2, h_kda, rtol=1e-4, atol=1e-4)


def test_gdn2_doc_isolation_module_forward_step_and_backward():
    torch.manual_seed(7)
    B, T, H, D = 2, 16, 4, 8
    q = ssm.l2norm(torch.randn(B, T, H, D))
    k = ssm.l2norm(torch.randn(B, T, H, D))
    v = torch.randn(B, T, H, D)
    g = -0.1 * torch.rand(B, T, H, D)
    b = 1.8 * torch.sigmoid(torch.randn(B, T, H, D))
    w = torch.sigmoid(torch.randn(B, T, H, D))
    doc_ids = torch.tensor([[0] * 6 + [1] * 10, [0] * 4 + [1] * 4 + [2] * 8])

    o1 = ssm_v2.gdn2_torch(q, k, v, g, b, w, doc_ids=doc_ids)
    v_mut = v.clone()
    v_mut[0, :6] += 42.0
    v_mut[1, :8] -= 42.0
    o2 = ssm_v2.gdn2_torch(q, k, v_mut, g, b, w, doc_ids=doc_ids)
    torch.testing.assert_close(o1[0, 6:], o2[0, 6:], rtol=0.0, atol=0.0)
    torch.testing.assert_close(o1[1, 8:], o2[1, 8:], rtol=0.0, atol=0.0)

    # Module gradient check + allow_neg_eigval False/True.
    cfg = _make_cfg(width=32, heads=4)
    for allow_neg in (True, False):
        mod = ssm_v2.GDN2(cfg, {"gdn2": {"heads": 4, "head_dim": 8, "d_conv": 4, "allow_neg_eigval": allow_neg}})
        xg = torch.randn(2, 11, 32, requires_grad=True)
        mod(xg).square().mean().backward()
        assert xg.grad is not None and torch.isfinite(xg.grad).all()
        for name, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {name}"

    mod = ssm_v2.GDN2(cfg, {"gdn2": {"heads": 4, "head_dim": 8, "d_conv": 4, "allow_neg_eigval": True}})
    with torch.no_grad():
        x = torch.randn(2, 19, 32)
        ref = mod(x)
        # Full prefill
        c1 = LayerCache()
        torch.testing.assert_close(mod.forward_step(x, c1), ref, rtol=1e-4, atol=1e-4)
        # Prefill 6 + 1-by-1 decode
        c2 = LayerCache()
        parts = [mod.forward_step(x[:, :6], c2)]
        for t in range(6, 19):
            parts.append(mod.forward_step(x[:, t : t + 1], c2))
        torch.testing.assert_close(torch.cat(parts, dim=1), ref, rtol=1e-4, atol=1e-4)
        # Left-pad valid_mask
        x_pad = torch.cat([torch.randn(1, 3, 32), x[:1, :9]], dim=1)
        vm = torch.tensor([[False, False, False] + [True] * 9])
        c3 = LayerCache()
        out_p = mod.forward_step(x_pad, c3, valid_mask=vm)
        out_d = mod.forward_step(x[:1, 9:15], c3)
        torch.testing.assert_close(out_p[:, 3:], ref[:1, :9], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out_d, ref[:1, 9:15], rtol=1e-4, atol=1e-4)


def test_gdn2_mocked_fla_dispatch(monkeypatch):
    B, T, H, D = 2, 10, 4, 8
    q = torch.randn(B, T, H, D)
    k = torch.randn(B, T, H, D)
    v = torch.randn(B, T, H, D)
    g = -0.1 * torch.rand(B, T, H, D)
    b = torch.rand(B, T, H, D)
    w = torch.rand(B, T, H, D)
    h0 = torch.randn(B, H, D, D)
    cu = torch.tensor([0, 10, 20], dtype=torch.long)

    mock_chunk = MagicMock(return_value=(torch.zeros(1, B * T, H, D), torch.zeros(B, H, D, D)))
    mock_rec = MagicMock(return_value=(torch.zeros(B, 1, H, D), torch.zeros(B, H, D, D)))
    monkeypatch.setattr(ssm_v2, "_gdn2_kernel_enabled", lambda: True)
    monkeypatch.setattr(ssm_v2, "fla_chunk_gdn2", lambda: mock_chunk)
    monkeypatch.setattr(ssm_v2, "fla_fused_recurrent_gdn2", lambda: mock_rec)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    out, fs = ssm_v2.gdn2_fla_or_torch(
        q, k, v, g, b, w, scale=D**-0.5, cu_seqlens=cu, initial_state=h0, return_final_state=True
    )
    assert out.shape == (B, T, H, D) and fs.shape == (B, H, D, D)
    args, kw = mock_chunk.call_args
    assert args[0].shape == (1, B * T, H, D)
    assert kw["chunk_size"] == 64
    assert kw["use_gate_in_kernel"] is False
    assert kw["cu_seqlens"] is cu
    assert kw["output_final_state"] is True
    assert kw["initial_state"].dtype == torch.float32

    out1, fs1 = ssm_v2.gdn2_fla_or_torch(
        q[:, :1], k[:, :1], v[:, :1], g[:, :1], b[:, :1], w[:, :1], initial_state=h0, return_final_state=True
    )
    assert out1.shape == (B, 1, H, D) and fs1.shape == (B, H, D, D)
    mock_rec.assert_called_once()
