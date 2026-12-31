"""Workstream B tests: 400M preset alignment, FA3/FA4 discovery, static cu_seqlens padding,
zero-extra-cast RMSNorm, zero-state-dict-breaking fused projections, sliding-window sparse
attention routing, causal_conv+SiLU & DeltaNet helpers, selective activation checkpointing,
Best-Fit Decreasing packing, and PrefetchedLoader ring-buffer non-aliasing integrity.
"""

from __future__ import annotations

import builtins
import json
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel import execution, megashards  # noqa: E402
from nothingup.kernel.data import Batch  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext as gte  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext_layers as gtl  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext_primitives as gtp  # noqa: E402
from nothingup.kernel.models import gpt_torch_ext_ssm as gts  # noqa: E402
from nothingup.kernel.models import packing, registry  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Registry: Ostrom 400M preset & 128-aligned Tensor Core geometry
# ---------------------------------------------------------------------------


def test_400m_and_ostrom_400m_preset_alignment():
    assert registry.PRESETS["400m"] == {"layers": 25, "width": 1024, "heads": 8}
    assert registry.PRESETS["ostrom-400m"] == {"layers": 25, "width": 1024, "heads": 8}
    assert registry.PRESETS["hargrave-400m"] == {"layers": 25, "width": 1024, "heads": 8}
    assert registry.PRESETS["ostrom-333m"] == registry.PRESETS["hargrave-333m"] == {"layers": 20, "width": 1024, "heads": 8}
    ext = json.dumps(
        {
            "pattern": [
                {"mixer": "deltanet"},
                {"mixer": "deltanet"},
                {"mixer": "deltanet"},
                {"mixer": "deltanet"},
                {"mixer": "attn"},
            ],
            "ffn_ratio": 3.0,  # 3.0 * 1024 = 3072 = 24 * 128
            "deltanet": {"heads": 8, "head_dim": 128},
            "doc_mask": True,
            "mtp": 1,
        }
    )
    cfg = registry.config(
        "hargrave-400m",
        vocab=32768,
        context=1024,
        positions="nope",
        kv_heads=2,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
        ext=ext,
    )
    assert cfg.width == 1024
    assert cfg.width // cfg.heads == 128
    with torch.device("meta"):
        model = gte.GPTExt(cfg)
    assert execution.check_tensor_core_alignment(model, 128) == []
    counts = model.parameter_counts()
    assert 380_000_000 <= counts["inference_total"] <= 400_000_000
    assert counts["total"] <= 400_000_000


# ---------------------------------------------------------------------------
# 2. Packing: FA4 -> FA3 -> FA2 discovery, window_size, static cu_seqlens
# ---------------------------------------------------------------------------


def test_flash_varlen_discovery_order_and_caching(monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__
    calls: list[str] = []

    def make_fake_import(available: dict[str, object]):
        def _imp(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
            if name in available:
                calls.append(name)
                return available[name]
            if name.startswith("flash_attn"):
                calls.append(name)
                raise ImportError(name)
            return real_import(name, globals, locals, fromlist, level)

        return _imp

    def fa4_fn(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True, window_size=(-1, -1)):
        return q

    def fa3_fn(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True):
        return q

    def fa2_fn(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True, window_size=(-1, -1)):
        return q

    # FA4 wins over FA3 & FA2 and is cached
    monkeypatch.setattr(packing, "_FLASH_VARLEN_DISCOVERY", packing._FLASH_VARLEN_UNSET)
    monkeypatch.setattr(
        builtins,
        "__import__",
        make_fake_import(
            {
                "flash_attn.cute.interface": types.SimpleNamespace(flash_attn_varlen_func=fa4_fn),
                "flash_attn_interface": types.SimpleNamespace(flash_attn_varlen_func=fa3_fn),
                "flash_attn": types.SimpleNamespace(flash_attn_varlen_func=fa2_fn),
            }
        ),
    )
    assert packing._flash_varlen_func() is fa4_fn
    assert packing._flash_varlen_supports_window() is True
    n_calls = len(calls)
    assert packing._flash_varlen_func() is fa4_fn
    assert len(calls) == n_calls  # cached

    # FA3 wins when FA4 absent; lacks window_size
    calls.clear()
    monkeypatch.setattr(packing, "_FLASH_VARLEN_DISCOVERY", packing._FLASH_VARLEN_UNSET)
    monkeypatch.setattr(
        builtins,
        "__import__",
        make_fake_import(
            {
                "flash_attn_interface": types.SimpleNamespace(flash_attn_varlen_func=fa3_fn),
                "flash_attn": types.SimpleNamespace(flash_attn_varlen_func=fa2_fn),
            }
        ),
    )
    assert packing._flash_varlen_func() is fa3_fn
    assert packing._flash_varlen_supports_window() is False

    # FA2 wins when FA4 and FA3 absent
    monkeypatch.setattr(packing, "_FLASH_VARLEN_DISCOVERY", packing._FLASH_VARLEN_UNSET)
    monkeypatch.setattr(
        builtins,
        "__import__",
        make_fake_import({"flash_attn": types.SimpleNamespace(flash_attn_varlen_func=fa2_fn)}),
    )
    assert packing._flash_varlen_func() is fa2_fn
    assert packing._flash_varlen_supports_window() is True


def test_flash_varlen_attn_passes_window_size_and_gates_unsupported(monkeypatch: pytest.MonkeyPatch):
    seen_kwargs: list[dict] = []

    def fn_with_win(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return q

    def fn_no_win(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True):
        return q

    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 8, 16)
    v = torch.randn(2, 2, 8, 16)
    cu = torch.tensor([0, 8, 16], dtype=torch.int32)

    monkeypatch.setattr(packing, "_FLASH_VARLEN_DISCOVERY", (fn_with_win, True))
    packing._flash_varlen_attn(q, k, v, block_mask=(cu, 8), scale=0.25, enable_gqa=True, window=4)
    assert seen_kwargs[-1]["window_size"] == (3, 0)
    packing._flash_varlen_attn(q, k, v, block_mask=(cu, 8), scale=0.25, enable_gqa=True, window=None)
    assert "window_size" not in seen_kwargs[-1]

    toks = torch.tensor([[1, 2, 3, 0, 4, 5, 6, 7]])
    bm, attn = packing.flash_varlen_doc_attn_torch(toks, 0, torch.bfloat16, force=True, window=4)
    assert bm is not None and attn is packing._flash_varlen_attn

    monkeypatch.setattr(packing, "_FLASH_VARLEN_DISCOVERY", (fn_no_win, False))
    bm2, attn2 = packing.flash_varlen_doc_attn_torch(toks, 0, torch.bfloat16, force=True, window=4)
    assert bm2 is None and attn2 is None


def test_cu_seqlens_static_max_docs_padding_and_overflow():
    toks = np.array([[1, 2, 0, 3, 4, 5], [6, 7, 8, 9, 0, 10]], dtype=np.int64)
    # Segments: row0=[0..3),[3..6); row1=[6..11),[11..12) => 4 docs => cu length 5
    cu_base, max_len, doc_ids, pos_ids = packing.cu_seqlens_and_positions_np(toks, 0)
    assert cu_base.tolist() == [0, 3, 6, 11, 12]
    assert max_len == 5

    # Padded when actual docs < max_docs
    cu_pad, max_len_p, doc_ids_p, pos_ids_p = packing.cu_seqlens_and_positions_np(toks, 0, max_docs=8)
    assert cu_pad.shape == (9,)
    assert cu_pad.dtype == np.int32
    assert cu_pad.tolist() == [0, 3, 6, 11, 12, 12, 12, 12, 12]
    assert max_len_p == max_len
    np.testing.assert_array_equal(doc_ids_p, doc_ids)
    np.testing.assert_array_equal(pos_ids_p, pos_ids)

    # Exact fit unchanged
    cu_eq, *_ = packing.cu_seqlens_and_positions_np(toks, 0, max_docs=4)
    assert cu_eq.tolist() == [0, 3, 6, 11, 12]

    # Overflow left unpadded so caller detects cu.size != max_docs + 1
    cu_over, *_ = packing.cu_seqlens_and_positions_np(toks, 0, max_docs=2)
    assert cu_over.shape == (5,)
    assert cu_over.tolist() == [0, 3, 6, 11, 12]


# ---------------------------------------------------------------------------
# 3. RMSNorm zero-extra-cast parity (FP32, BF16, mixed weight dtype)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_fp32", [False, True])
def test_rmsnorm_forward_and_backward_parity(dtype: torch.dtype, weight_fp32: bool):
    torch.manual_seed(0)
    D = 64
    norm = gtp.RMSNorm(D, eps=1e-5)
    norm_ref = gtp.RMSNorm(D, eps=1e-5)
    with torch.no_grad():
        w = torch.randn(D, dtype=torch.float32 if weight_fp32 else dtype)
        norm.weight.data = w.clone()
        norm_ref.weight.data = w.clone()

    x = torch.randn(2, 16, D, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    y = norm(x)
    y_ref = F.rms_norm(x_ref.float(), (D,), norm_ref.weight.float(), norm_ref.eps).to(dtype)

    assert y.dtype == dtype
    if dtype == torch.float32:
        assert torch.allclose(y, y_ref, atol=1e-6, rtol=1e-5)
    else:
        assert torch.allclose(y.float(), y_ref.float(), atol=2e-2, rtol=1e-2)

    g = torch.randn_like(y)
    y.backward(g)
    y_ref.backward(g)
    if dtype == torch.float32:
        assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(norm.weight.grad, norm_ref.weight.grad, atol=1e-5, rtol=1e-5)
    else:
        assert torch.allclose(x.grad.float(), x_ref.grad.float(), atol=5e-2, rtol=2e-2)
        assert torch.allclose(norm.weight.grad.float(), norm_ref.weight.grad.float(), atol=5e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 4. Zero-state-dict-breaking fused projections & cache invalidation
# ---------------------------------------------------------------------------


def _assert_state_dict_identical(m1: nn.Module, m2: nn.Module) -> None:
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert list(s1.keys()) == list(s2.keys())
    for k in s1:
        assert s1[k].shape == s2[k].shape
        assert s1[k].dtype == s2[k].dtype
        assert "_fused_" not in k
    assert [n for n, _ in m1.named_parameters()] == [n for n, _ in m2.named_parameters()]
    assert [n for n, _ in m1.named_buffers()] == [n for n, _ in m2.named_buffers()]


@pytest.mark.parametrize("kind", ["swiglu", "geglu"])
def test_ffn_fused_projections_parity_and_state_dict(monkeypatch: pytest.MonkeyPatch, kind: str):
    torch.manual_seed(1)
    m_ref = gtp.FFN(64, kind, 128)
    m_fus = gtp.FFN(64, kind, 128)
    m_fus.load_state_dict(m_ref.state_dict())

    x_ref = torch.randn(2, 8, 64, requires_grad=True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    go = torch.randn(2, 8, 64)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "0")
    y_ref = m_ref(x_ref)
    y_ref.backward(go)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    y_fus = m_fus(x_fus)
    y_fus.backward(go)

    assert "_fused_gu" in m_fus.__dict__
    _assert_state_dict_identical(m_ref, m_fus)
    assert torch.allclose(y_fus, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_fus.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fus.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)


def test_attnx_gqa_fused_projections_parity(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(2)
    cfg = SimpleNamespace(width=64, heads=4, kv_heads=2, positions="rope", qk_norm=True, value_residual=False)
    m_ref = gtl.AttnX(cfg, {})
    m_fus = gtl.AttnX(cfg, {})
    m_fus.load_state_dict(m_ref.state_dict())

    x_ref = torch.randn(2, 12, 64, requires_grad=True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    go = torch.randn(2, 12, 64)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "0")
    y_ref = m_ref(x_ref)
    y_ref.backward(go)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    y_fus = m_fus(x_fus)
    y_fus.backward(go)

    assert "_fused_qkv" in m_fus.__dict__
    _assert_state_dict_identical(m_ref, m_fus)
    assert torch.allclose(y_fus, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_fus.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_fus.named_parameters(), strict=True):
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("channel", [False, True])
def test_deltanet_fused_projections_parity(monkeypatch: pytest.MonkeyPatch, channel: bool):
    torch.manual_seed(3)
    cfg = SimpleNamespace(width=64, heads=4)
    e = {"deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "chunk": 8}}
    m_ref = gts.DeltaNet(cfg, e, channel=channel)
    m_fus = gts.DeltaNet(cfg, e, channel=channel)
    m_fus.load_state_dict(m_ref.state_dict())

    x_ref = torch.randn(2, 16, 64, requires_grad=True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    doc_ids = torch.tensor([[0] * 7 + [1] * 9, [0] * 16], dtype=torch.long)
    go = torch.randn(2, 16, 64)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "0")
    y_ref = m_ref(x_ref, doc_ids=doc_ids)
    y_ref.backward(go)

    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    y_fus = m_fus(x_fus, doc_ids=doc_ids)
    y_fus.backward(go)

    assert "_fused_in" in m_fus.__dict__
    _assert_state_dict_identical(m_ref, m_fus)
    assert torch.allclose(y_fus, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_fus.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_fus.named_parameters(), strict=True):
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)


def test_fused_linear_cache_invalidation_and_edge_cases(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(4)
    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    ffn = gtp.FFN(32, "swiglu", 64)
    x = torch.randn(2, 4, 32)

    # 1. Version bump via weight.copy_() auto-invalidates cache
    y1 = ffn(x)
    with torch.no_grad():
        ffn.gate.weight.copy_(torch.randn_like(ffn.gate.weight))
    y2 = ffn(x)
    y2_ref = ffn.down(F.silu(ffn.gate(x)) * ffn.up(x))
    assert torch.allclose(y2, y2_ref, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(y1, y2)

    # 2. Raw .data.copy_() (no _version bump) refreshed by invalidate_fused_cache()
    with torch.no_grad():
        ffn.up.weight.data.copy_(torch.randn_like(ffn.up.weight))
    gtp.invalidate_fused_cache(ffn)
    assert "_fused_gu" not in ffn.__dict__
    y3 = ffn(x)
    y3_ref = ffn.down(F.silu(ffn.gate(x)) * ffn.up(x))
    assert torch.allclose(y3, y3_ref, atol=1e-5, rtol=1e-5)

    # 3. Partial None grad_outputs + mixed requires_grad
    owner = nn.Module()
    owner.a = nn.Linear(16, 8, bias=False)
    owner.b = nn.Linear(16, 12, bias=False)
    owner.b.weight.requires_grad_(False)
    inp = torch.randn(3, 5, 16, requires_grad=True)
    oa, _ob = gtp.fused_linear_split(owner, "_fused_ab", inp, (owner.a, owner.b))
    oa.sum().backward()
    assert owner.a.weight.grad is not None
    assert owner.b.weight.grad is None
    assert torch.allclose(inp.grad, torch.ones_like(oa) @ owner.a.weight, atol=1e-5)

    # 4. Bias & forward_pre_hook & mixed dtype fallbacks
    owner.c = nn.Linear(16, 8, bias=True)
    out_a, out_c = gtp.fused_linear_split(owner, "_fused_ac", inp.detach(), (owner.a, owner.c))
    assert torch.allclose(out_a, owner.a(inp.detach()))
    assert torch.allclose(out_c, owner.c(inp.detach()))

    h = owner.b.register_forward_pre_hook(lambda _m, inputs: inputs)
    gtp.invalidate_fused_cache(owner)
    oa2, ob2 = gtp.fused_linear_split(owner, "_fused_ab", inp.detach(), (owner.a, owner.b))
    h.remove()
    assert "_fused_ab" not in owner.__dict__
    assert torch.allclose(oa2, owner.a(inp.detach()))
    assert torch.allclose(ob2, owner.b(inp.detach()))

    # 5. ExecutionProfile attribute fallback via getattr
    monkeypatch.delenv("NOTHINGUP_FUSED_PROJ", raising=False)
    assert gtp.fused_projections_wanted() is False
    fake_prof = SimpleNamespace(fused_projections=True, selected_kernels={})
    with execution.activate_profile(fake_prof):  # type: ignore[arg-type]
        assert gtp.fused_projections_wanted() is True


# ---------------------------------------------------------------------------
# 5. Sliding-window sparse attention gating & GPTExt per-window routing
# ---------------------------------------------------------------------------


def test_needs_dense_mask_and_gptext_window_routing(monkeypatch: pytest.MonkeyPatch):
    cfg_w = SimpleNamespace(width=32, heads=2, kv_heads=2, positions="rope", qk_norm=False, value_residual=False)
    a_win = gtl.AttnX(cfg_w, {"window": 4})
    assert a_win.needs_dense_mask() is True
    assert a_win.needs_dense_mask(allow_window_sparse=True) is False

    a_sink = gtl.AttnX(cfg_w, {"window": 4, "attn_sink": True})
    assert a_sink.needs_dense_mask(allow_window_sparse=True) is True

    mla = gtl.MLA(cfg_w, {"positions": "rope", "window": 4})
    assert mla.needs_dense_mask(allow_window_sparse=True) is True

    # Mixed window (4) and global (None) layers route distinct FlexAttention BlockMasks
    ext = json.dumps({"doc_mask": True, "layout": [{"window": 4}, {}]})
    gcfg = registry.config("300k", vocab=128, context=32, positions="rope", layers=2, width=32, heads=2, ext=ext)
    model = gte.GPTExt(gcfg)
    seen_windows: list[int | None] = []
    used_masks: list[object] = []

    def fake_flex_bm(doc_ids, window=None, *, force=False):
        seen_windows.append(window)
        sentinel = SimpleNamespace(tag="bm", window=window)

        def _fake_flex(q, k, v, *, block_mask, scale=None, enable_gqa=False):
            used_masks.append((block_mask.tag, block_mask.window))
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)

        return sentinel, _fake_flex

    monkeypatch.setattr(gte, "flex_doc_block_mask_torch", fake_flex_bm)
    monkeypatch.setattr(gte, "_flash_varlen_supports_window", lambda: False)
    toks = torch.tensor([[1, 2, 0, 3, 4, 5, 6, 7]])
    out = model.forward_hidden(toks, eos_id=0)
    assert out.shape == (1, 8, 32)
    assert set(seen_windows) == {None, 4}
    assert used_masks == [("bm", 4), ("bm", None)]

    # When FA varlen supports window_size, passes window=4 for layer 0 and omits for layer 1
    fa_calls: list[dict] = []

    def fake_fa_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kw):
        fa_calls.append(dict(kw))
        return q

    monkeypatch.setattr(packing, "_FLASH_VARLEN_DISCOVERY", (fake_fa_varlen, True))
    monkeypatch.setattr(gte, "_flash_varlen_supports_window", lambda: True)
    monkeypatch.setattr(
        gte,
        "flash_varlen_doc_attn_torch",
        lambda tokens, eos_id, dtype=None, **kw: ((torch.tensor([0, 3, 8], dtype=torch.int32), 5), packing._flash_varlen_attn),
    )
    out2 = model.forward_hidden(toks, eos_id=0)
    assert out2.shape == (1, 8, 32)
    assert fa_calls[0]["window_size"] == (3, 0)
    assert "window_size" not in fa_calls[1]


# ---------------------------------------------------------------------------
# 6. causal_conv(..., silu=True), Mamba2, & DeltaNet in-kernel l2norm helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [1, 4])
@pytest.mark.parametrize("use_docs", [False, True])
def test_causal_conv_silu_parity(K: int, use_docs: bool):
    torch.manual_seed(5)
    B, T, C = 2, 12, 16
    x = torch.randn(B, T, C, requires_grad=True)
    w = torch.randn(C, K, 1, requires_grad=True)
    b = torch.randn(C, requires_grad=True)
    xr, wr, br = (t.detach().clone().requires_grad_(True) for t in (x, w, b))
    doc_ids = torch.tensor([[0] * 5 + [1] * 7, [0] * 3 + [1] * 4 + [2] * 5]) if use_docs else None

    y = gts.causal_conv(x, w, b, K, doc_ids=doc_ids, silu=True)
    yr = F.silu(gts.causal_conv(xr, wr, br, K, doc_ids=doc_ids, silu=False))
    assert torch.allclose(y, yr, atol=1e-6, rtol=1e-6)

    go = torch.randn_like(y)
    y.backward(go)
    yr.backward(go)
    assert torch.allclose(x.grad, xr.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(w.grad, wr.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(b.grad, br.grad, atol=1e-6, rtol=1e-6)


def test_delta_l2norm_signature_probe_and_fallback():
    def with_l2(q, k, v, g, beta, scale=1.0, use_qk_l2norm_in_kernel=False):
        return q, None

    def without_l2(q, k, v, g, beta, scale=1.0):
        return q, None

    assert gts._fla_delta_supports_qk_l2norm(with_l2) is True
    assert gts._fla_delta_supports_qk_l2norm(without_l2) is False

    torch.manual_seed(6)
    q = torch.randn(1, 16, 2, 8)
    k = torch.randn(1, 16, 2, 8)
    v = torch.randn(1, 16, 2, 8)
    g = -torch.rand(1, 16, 2) * 0.05
    beta = torch.rand(1, 16, 2) * 0.5
    o_ref = gts.delta_rule_torch(
        gts.l2norm(q) * (8**-0.5), gts.l2norm(k), v, g, beta, chunk=8, _force_torch=True
    )
    o_opt = gts.delta_rule_torch(q, k, v, g, beta, chunk=8, use_qk_l2norm_in_kernel=True, _force_torch=True)
    assert torch.allclose(o_opt, o_ref, atol=1e-6, rtol=1e-6)


def test_mamba2_forward_backward_finite():
    torch.manual_seed(7)
    cfg = SimpleNamespace(width=32, heads=2)
    m = gts.Mamba2(cfg, {"mamba": {"expand": 2, "heads": 2, "d_state": 8, "d_conv": 4, "chunk": 8}})
    x = torch.randn(2, 16, 32, requires_grad=True)
    doc_ids = torch.tensor([[0] * 6 + [1] * 10, [0] * 16])
    y = m(x, doc_ids=doc_ids)
    y.square().mean().backward()
    assert torch.isfinite(y).all()
    assert torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------
# 7. Selective activation checkpointing parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fused_proj", [False, True])
@pytest.mark.parametrize("value_residual", [False, True])
def test_selective_checkpoint_exact_parity(monkeypatch: pytest.MonkeyPatch, fused_proj: bool, value_residual: bool):
    torch.manual_seed(8)
    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1" if fused_proj else "0")
    ext = json.dumps({"doc_mask": True})
    cfg = registry.config(
        "300k",
        vocab=128,
        context=32,
        positions="rope",
        layers=3,
        width=64,
        heads=4,
        kv_heads=2,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
        value_residual=value_residual,
        ext=ext,
    )
    m_ref = gte.GPTExt(cfg)
    m_sel = gte.GPTExt(cfg)
    m_sel.load_state_dict(m_ref.state_dict())
    m_sel.grad_checkpoint_mode = "selective"
    m_ref.train()
    m_sel.train()

    toks = torch.randint(1, 128, (2, 16))
    toks[0, 7] = 0
    y_ref = m_ref(toks, eos_id=0)
    y_sel = m_sel(toks, eos_id=0)
    assert torch.allclose(y_sel, y_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_sel.backward(g)
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_sel.named_parameters(), strict=True):
        assert n1 == n2
        assert (p2.grad is None) == (p1.grad is None), f"grad presence mismatch on {n1}"
        if p1.grad is not None:
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {n1}"


def test_selective_checkpoint_attn_res_parity():
    torch.manual_seed(9)
    ext = json.dumps({"attn_res": {"block": 2}})
    cfg = registry.config(
        "300k", vocab=64, context=16, positions="rope", layers=4, width=32, heads=2, norm="rmsnorm", ext=ext
    )
    m_ref = gte.GPTExt(cfg)
    m_sel = gte.GPTExt(cfg)
    m_sel.load_state_dict(m_ref.state_dict())
    m_sel.grad_checkpoint_mode = "selective"
    m_ref.train()
    m_sel.train()

    toks = torch.randint(1, 64, (2, 12))
    go = torch.randn(2, 12, 64)
    y_ref = m_ref(toks)
    y_sel = m_sel(toks)
    assert torch.allclose(y_sel, y_ref, atol=1e-5, rtol=1e-5)
    y_ref.backward(go)
    y_sel.backward(go)
    for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_sel.named_parameters(), strict=True):
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 8. megashards: 400m tier, BFD bin packing, PrefetchedLoader ring buffer
# ---------------------------------------------------------------------------


def test_recommended_shard_tokens_400m_and_ostrom():
    assert megashards.recommended_shard_tokens("400m") == megashards.DEFAULT_SHARD_TOKENS_LARGE
    assert megashards.recommended_shard_tokens("ostrom-400m") == megashards.DEFAULT_SHARD_TOKENS_LARGE
    assert megashards.recommended_shard_tokens("hargrave-400m") == megashards.DEFAULT_SHARD_TOKENS_LARGE
    assert megashards.recommended_shard_tokens("50m") == megashards.DEFAULT_SHARD_TOKENS


def test_bfd_pack_spans_utilization_and_token_preservation(tmp_path: Path):
    rng = np.random.default_rng(123)
    ctx = 256
    eos_id = 0
    spans: list[np.ndarray] = []
    # Mix of short, medium, near-context, and >context spans
    lengths = list(rng.integers(10, 180, size=1000)) + [300, 600, 256]
    nxt = 1
    for ln in lengths:
        arr = np.arange(nxt, nxt + int(ln) - 1, dtype=np.int32)
        nxt += int(ln) - 1
        spans.append(np.append(arr, eos_id).astype(np.int32))

    packed = megashards.bfd_pack_spans(spans, ctx, eos_id=eos_id)
    assert all(b.shape == (ctx,) for b in packed)
    total_in = sum(s.size for s in spans)
    total_cap = len(packed) * ctx
    util = total_in / total_cap
    assert util > 0.99, f"expected >99% BFD utilization, got {util:.4f}"

    # Verify exact multiset preservation of all non-EOS payload tokens
    in_toks = np.concatenate([s[s != eos_id] for s in spans])
    out_toks = np.concatenate([b[b != eos_id] for b in packed])
    np.testing.assert_array_equal(np.sort(in_toks), np.sort(out_toks))

    # End-to-end pack_arrays(..., bfd_context=ctx)
    items = [(f"b{i}", s, {"bucket": "en", "family": "prose"}) for i, s in enumerate(spans[:20])]
    manifest = megashards.pack_arrays(
        items,
        tmp_path / "bfd_pack",
        tokeniser_id="t",
        vocab_size=65000,
        eos_id=eos_id,
        bfd_context=ctx,
    )
    assert manifest["bfd_context"] == ctx
    assert manifest["total_tokens"] % ctx == 0


class _DummyStream:
    def __init__(self, batches: list[np.ndarray]):
        self._batches = batches

    def iter_from(self, start_step: int):
        for i in range(start_step, len(self._batches)):
            arr = self._batches[i]
            yield Batch(i, 0, arr, np.zeros(arr.shape[0], dtype=np.int32))


def test_prefetched_loader_ring_buffer_non_aliasing_and_static_cu():
    rng = np.random.default_rng(77)
    # 12 batches > (prefetch=2) + 2 = 4 ring slots -> wraps around 3 full times!
    raw = [rng.integers(1, 50, size=(2, 13), dtype=np.int64) for _ in range(12)]
    # Insert EOS tokens: batch 5 overflows max_docs=4, all others fit within max_docs=4
    for i, arr in enumerate(raw):
        if i == 5:
            arr[0, [1, 3, 5, 7]] = 0
            arr[1, [1, 3, 5]] = 0
        else:
            arr[0, 4] = 0
            arr[1, 6] = 0

    stream = _DummyStream(raw)
    collected = list(
        megashards.PrefetchedLoader(
            stream,
            0,
            device=None,
            prefetch=2,
            doc_eos_id=0,
            static_cu_seqlens_len=6,  # max_docs=5
        )
    )
    assert len(collected) == 12
    for i, (batch, toks_t, dm) in enumerate(collected):
        assert batch.step == i
        np.testing.assert_array_equal(toks_t.numpy(), raw[i])
        cu_t, max_len, doc_t, pos_t = dm
        cu_ref, max_ref, doc_ref, pos_ref = packing.cu_seqlens_and_positions_np(
            raw[i][:, :-1], 0, max_docs=5
        )
        np.testing.assert_array_equal(cu_t.numpy(), cu_ref)
        assert max_len == max_ref
        np.testing.assert_array_equal(doc_t.numpy(), doc_ref)
        np.testing.assert_array_equal(pos_t.numpy(), pos_ref)
        if i == 5:
            assert cu_t.shape[0] > 6
        else:
            assert cu_t.shape == (6,)

    # Also verify loss_mask_fn & lmask_fn modes preserve every batch without aliasing
    lm_collected = list(
        megashards.PrefetchedLoader(
            stream,
            0,
            device=None,
            prefetch=2,
            loss_mask_fn=lambda x, y: np.ones_like(y, dtype=np.float32),
        )
    )
    assert len(lm_collected) == 12
    for i, (_b, xt, yt, cnt) in enumerate(lm_collected):
        np.testing.assert_array_equal(xt.numpy(), raw[i][:, :-1])
        np.testing.assert_array_equal(yt.numpy(), raw[i][:, 1:])
        assert cnt == raw[i].shape[0] * (raw[i].shape[1] - 1)


def test_prefetched_loader_allocates_fixed_ring_once(monkeypatch: pytest.MonkeyPatch):
    real_empty = torch.empty
    empty_calls: list[tuple[int, ...]] = []

    def spy_empty(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, tuple) and shape == (2, 9):
            empty_calls.append(shape)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spy_empty)
    raw = [np.full((2, 9), i + 1, dtype=np.int64) for i in range(15)]
    out = list(megashards.PrefetchedLoader(_DummyStream(raw), 0, device=None, prefetch=2))
    assert len(out) == 15
    assert len(empty_calls) == 4  # ring_size = prefetch + 2 = 4 allocations total for 15 batches!
    for i, (_b, t) in enumerate(out):
        np.testing.assert_array_equal(t.numpy(), raw[i])


def test_fused_linear_split_bypasses_cache_during_cuda_graph_capture(monkeypatch: pytest.MonkeyPatch):
    class _FakeCudaFlagTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    torch.manual_seed(11)
    monkeypatch.setenv("NOTHINGUP_FUSED_PROJ", "1")
    capturing = {"on": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["on"])

    owner = nn.Module()
    owner.a = nn.Linear(8, 6, bias=False)
    owner.b = nn.Linear(8, 4, bias=False)
    x = torch.randn(2, 3, 8)
    x_cuda_flag = x.as_subclass(_FakeCudaFlagTensor)

    # First, capture=True must NOT populate _fused_* cache and must see raw .data.copy_() updates
    capturing["on"] = True
    ya1, yb1 = gtp.fused_linear_split(owner, "_fused_ab", x_cuda_flag, (owner.a, owner.b))
    assert "_fused_ab" not in owner.__dict__
    assert torch.allclose(ya1, owner.a(x), atol=1e-5)
    assert torch.allclose(yb1, owner.b(x), atol=1e-5)

    with torch.no_grad():
        owner.a.weight.data.copy_(torch.randn_like(owner.a.weight))
    ya2, _ = gtp.fused_linear_split(owner, "_fused_ab", x_cuda_flag, (owner.a, owner.b))
    assert "_fused_ab" not in owner.__dict__
    assert not torch.allclose(ya1, ya2)
    assert torch.allclose(ya2, owner.a(x), atol=1e-5)

    # With capture=False, caching resumes normally
    capturing["on"] = False
    ya3, _ = gtp.fused_linear_split(owner, "_fused_ab", x_cuda_flag, (owner.a, owner.b))
    assert "_fused_ab" in owner.__dict__
    assert torch.allclose(ya3, owner.a(x), atol=1e-5)


def test_prefetched_loader_varlen_cu_seqlens_reuses_ring_buffer(monkeypatch: pytest.MonkeyPatch):
    real_empty = torch.empty
    cu_allocs: list[tuple[int, ...]] = []

    def spy_empty(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if isinstance(shape, tuple) and len(shape) == 1 and shape[0] >= 256:
            cu_allocs.append(shape)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spy_empty)
    rng = np.random.default_rng(2026)
    raw: list[np.ndarray] = []
    # 12 batches with strictly varying EOS counts (so cu_seqlens length varies every single batch)
    for i in range(12):
        arr = rng.integers(1, 50, size=(2, 33), dtype=np.int64)
        n_eos = (i % 7) + 1
        arr[0, np.arange(n_eos) * 3] = 0
        arr[1, np.arange((i % 5) + 1) * 4] = 0
        raw.append(arr)

    collected = list(
        megashards.PrefetchedLoader(
            _DummyStream(raw),
            0,
            device=None,
            prefetch=2,
            doc_eos_id=0,
            static_cu_seqlens_len=None,
        )
    )
    assert len(collected) == 12
    # Growable 1-D ring allocates once (ring_size = prefetch + 2 = 4) across all 12 varying-EOS batches
    assert len(cu_allocs) == 4
    seen_lens: set[int] = set()
    for i, (_b, toks_t, dm) in enumerate(collected):
        np.testing.assert_array_equal(toks_t.numpy(), raw[i])
        cu_t, max_len, doc_t, pos_t = dm
        cu_ref, max_ref, doc_ref, pos_ref = packing.cu_seqlens_and_positions_np(raw[i][:, :-1], 0)
        seen_lens.add(int(cu_t.shape[0]))
        np.testing.assert_array_equal(cu_t.numpy(), cu_ref)
        assert max_len == max_ref
        np.testing.assert_array_equal(doc_t.numpy(), doc_ref)
        np.testing.assert_array_equal(pos_t.numpy(), pos_ref)
    assert len(seen_lens) >= 5
