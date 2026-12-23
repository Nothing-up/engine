"""Equivalence and invariance tests for chunked `DeltaNet.forward_step()` prefill."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel.models import (  # noqa: E402
    gpt_torch,  # noqa: F401 - avoid circular import order
    gpt_torch_ext,  # noqa: F401 - avoid circular import order
)
from nothingup.kernel.models.gpt_torch import LayerCache  # noqa: E402
from nothingup.kernel.models.gpt_torch_ext_ssm import (  # noqa: E402
    DeltaNet,
    delta_rule_torch,
    l2norm,
)


class _TinyCfg:
    def __init__(self, width: int = 64, heads: int = 4) -> None:
        self.width = width
        self.heads = heads


def _scalar_deltanet_step(layer: DeltaNet, x: torch.Tensor, cache: LayerCache) -> torch.Tensor:
    """Reference scalar-time loop matching the pre-chunked `DeltaNet.forward_step()`."""
    B, T, _ = x.shape
    H, D, K = layer.H, layer.D, layer.K
    conv_dim = 3 * H * D
    raw_qkv = layer.qkv(x)
    if cache.delta_conv_state is None:
        conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
    else:
        conv_in = torch.cat([cache.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
    cache.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
    qkv = F.silu(F.conv1d(conv_in, layer.conv_w.reshape(conv_dim, 1, K), layer.conv_b, groups=conv_dim).transpose(1, 2))
    q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
    q, k, v = l2norm(q.float()) * (D**-0.5), l2norm(k.float()), v.float()
    beta_scale = 2.0 if layer.allow_neg_eigval else 1.0
    beta = beta_scale * torch.sigmoid(layer.b_proj(x).float())
    g = -torch.exp(layer.A_log.float()) * F.softplus(layer.a_proj(x).float() + layer.dt_bias.float())
    S = cache.delta_state
    if S is None:
        S = torch.zeros((B, H, D, D), dtype=torch.float32, device=x.device)
    else:
        S = S.clone()
    outs = []
    for t in range(T):
        S_dec = S * torch.exp(g[:, t])[..., None, None]
        kv = (S_dec * k[:, t][..., None]).sum(2)
        delta = (v[:, t] - kv) * beta[:, t][..., None]
        S = S_dec + k[:, t][..., None] * delta[:, :, None, :]
        outs.append((S * q[:, t][..., None]).sum(2))
    cache.delta_state = S
    o = torch.stack(outs, dim=1).to(x.dtype)
    z = layer.z_proj(x).reshape(B, T, H, D)
    return layer.out_proj((layer.norm(o) * F.silu(z)).reshape(B, T, H * D))


def _make_layer(seed: int = 0, allow_neg_eigval: bool = False) -> DeltaNet:
    torch.manual_seed(seed)
    cfg = _TinyCfg(width=64, heads=4)
    layer = DeltaNet(cfg, {"deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "chunk": 32, "allow_neg_eigval": allow_neg_eigval}})
    layer.eval()
    return layer


@pytest.mark.parametrize("T", [1, 17, 32, 33, 64, 129, 256])
@pytest.mark.parametrize("nonzero_init", [False, True])
def test_deltanet_chunked_forward_step_matches_scalar_loop(T: int, nonzero_init: bool) -> None:
    layer = _make_layer(seed=10 + T, allow_neg_eigval=False)
    torch.manual_seed(1000 + T)
    B = 2
    x = torch.randn(B, T, 64, dtype=torch.float32)

    cache_chunk = LayerCache()
    cache_scalar = LayerCache()
    if nonzero_init:
        init_conv = torch.randn(B, 3 * layer.H * layer.D, layer.K - 1, dtype=torch.float32)
        init_S = torch.randn(B, layer.H, layer.D, layer.D, dtype=torch.float32) * 0.25
        cache_chunk.delta_conv_state = init_conv.clone()
        cache_chunk.delta_state = init_S.clone()
        cache_scalar.delta_conv_state = init_conv.clone()
        cache_scalar.delta_state = init_S.clone()

    with torch.no_grad():
        o_chunk = layer.forward_step(x, cache_chunk)
        o_scalar = _scalar_deltanet_step(layer, x, cache_scalar)

    assert torch.isfinite(o_chunk).all()
    assert cache_chunk.delta_state is not None and cache_scalar.delta_state is not None
    assert torch.isfinite(cache_chunk.delta_state).all()
    assert torch.allclose(o_chunk, o_scalar, atol=1e-4, rtol=1e-4), (
        f"output max diff={(o_chunk - o_scalar).abs().max().item()}"
    )
    assert torch.allclose(cache_chunk.delta_state, cache_scalar.delta_state, atol=1e-4, rtol=1e-4), (
        f"state max diff={(cache_chunk.delta_state - cache_scalar.delta_state).abs().max().item()}"
    )
    assert cache_chunk.delta_conv_state is not None and cache_scalar.delta_conv_state is not None
    assert torch.allclose(cache_chunk.delta_conv_state, cache_scalar.delta_conv_state, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("T", [17, 33, 65])
def test_delta_rule_torch_padding_invariance_and_backward_compat(T: int) -> None:
    torch.manual_seed(7 + T)
    B, H, D = 2, 4, 16
    q = l2norm(torch.randn(B, T, H, D)) * (D**-0.5)
    k = l2norm(torch.randn(B, T, H, D))
    v = torch.randn(B, T, H, D)
    g = -torch.rand(B, T, H) * 0.2
    beta = torch.sigmoid(torch.randn(B, T, H))
    S0 = torch.randn(B, H, D, D) * 0.2

    # Default return_final_state=False returns just tensor `out`
    out_only = delta_rule_torch(q, k, v, g, beta, chunk=32, _force_torch=True)
    assert isinstance(out_only, torch.Tensor)
    assert out_only.shape == (B, T, H, D)

    # Compare chunk=32 (with zero-padding) against chunk=1 (no padding)
    o_pad, S_pad = delta_rule_torch(
        q, k, v, g, beta, chunk=32, initial_state=S0, return_final_state=True, _force_torch=True
    )
    o_nopad, S_nopad = delta_rule_torch(
        q, k, v, g, beta, chunk=1, initial_state=S0, return_final_state=True, _force_torch=True
    )
    assert torch.allclose(o_pad, o_nopad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(S_pad, S_nopad, atol=1e-4, rtol=1e-4)

    # Verify initial_state is not mutated in place
    S0_copy = S0.clone()
    _ = delta_rule_torch(q, k, v, g, beta, chunk=32, initial_state=S0_copy, return_final_state=True, _force_torch=True)
    assert torch.equal(S0, S0_copy)


def test_deltanet_multiturn_prefill_then_decode_matches_full_forward() -> None:
    layer = _make_layer(seed=99, allow_neg_eigval=True)
    torch.manual_seed(2026)
    B = 2
    x = torch.randn(B, 142, 64, dtype=torch.float32)

    with torch.no_grad():
        y_full = layer.forward(x)

        cache_scalar = LayerCache()
        y_scalar = _scalar_deltanet_step(layer, x, cache_scalar)

        cache_mt = LayerCache()
        chunks = [
            layer.forward_step(x[:, :100], cache_mt),
            layer.forward_step(x[:, 100:137], cache_mt),
        ]
        for i in range(137, 142):
            chunks.append(layer.forward_step(x[:, i : i + 1], cache_mt))
        y_mt = torch.cat(chunks, dim=1)

    assert torch.allclose(y_mt, y_full, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_mt, y_scalar, atol=1e-4, rtol=1e-4)
    assert cache_mt.delta_state is not None and cache_scalar.delta_state is not None
    assert torch.allclose(cache_mt.delta_state, cache_scalar.delta_state, atol=1e-4, rtol=1e-4)
    assert cache_mt.delta_conv_state is not None and cache_scalar.delta_conv_state is not None
    assert torch.allclose(cache_mt.delta_conv_state, cache_scalar.delta_conv_state, atol=1e-6, rtol=1e-6)
