"""Milestone U1 unit tests: DeepSeek Engram O(1) hashed N-gram memory + MoE & Muon hygiene."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nothingup.kernel import step_mlx, step_torch
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch import ModelCache
from nothingup.kernel.models.gpt_torch_ext import GPTExt
from nothingup.kernel.models.gpt_torch_ext_engram import (
    EngramMemory,
    make_ngram_multipliers,
    prepare_engram_step_context,
)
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
        ext_dict = components.ext_switches({"layers": layers, "width": width, "positions": positions, "feed_forward": feed_forward, "heads": heads, "kv_heads": kv_heads, **ext_dict})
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


def _activate_engrams(model: GPTExt, seed: int = 123) -> None:
    """Move zero-init `out_proj` off zero so Engram memory actively affects outputs in parity tests."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.out_proj.weight.copy_(
                torch.randn(eng.out_proj.weight.shape, generator=gen, dtype=eng.out_proj.weight.dtype) * 0.05
            )
            if eng.conv is not None:
                eng.conv.weight.copy_(
                    torch.randn(eng.conv.weight.shape, generator=gen, dtype=eng.conv.weight.dtype) * 0.25
                )


def _prefill_vs_step(
    model: GPTExt,
    tokens: torch.Tensor,
    *,
    eos_id: int | None = None,
    chunk_sizes: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    B, T = tokens.shape
    with torch.no_grad():
        full_logits = model(tokens, eos_id=eos_id)
        cache = model.new_cache()
        step_parts: list[torch.Tensor] = []
        if chunk_sizes is None:
            sizes = [1] * T
        else:
            sizes = list(chunk_sizes)
        pos = 0
        for sz in sizes:
            chunk = tokens[:, pos : pos + sz]
            attn_mask = None
            position_ids = None
            if model.doc_mask and eos_id is not None:
                doc_ids, pos_ids = doc_ids_and_positions_torch(tokens[:, : pos + sz], eos_id)
                q_doc = doc_ids[:, pos : pos + sz]
                k_doc = doc_ids[:, : pos + sz]
                q_idx = torch.arange(pos, pos + sz, device=tokens.device)[:, None]
                k_idx = torch.arange(0, pos + sz, device=tokens.device)[None, :]
                attn_mask = ((q_doc[:, :, None] == k_doc[:, None, :]) & (k_idx <= q_idx)[None, :, :]).unsqueeze(1)
                position_ids = pos_ids[:, pos : pos + sz]
            lg = model.forward_step(
                chunk,
                cache,
                attn_mask=attn_mask,
                position_ids=position_ids,
                eos_id=eos_id,
            )
            step_parts.append(lg)
            pos += sz
        step_logits = torch.cat(step_parts, dim=1)
    return full_logits, step_logits


# ---------------------------------------------------------------------------
# 1. Schema validation
# ---------------------------------------------------------------------------


def test_components_engram_schema_validation() -> None:
    # Default off: absent engram drops nothing / produces empty ext
    assert components.ext_switches({"layers": 4, "width": 64}) == {}

    valid = {
        "layers": 4,
        "width": 64,
        "engram": {
            "layers": [0, 2],
            "table_size": 1024,
            "ngram_orders": [2, 3, 4],
            "num_heads": 4,
            "embed_dim": 16,
            "conv_kernel": 0,
        },
    }
    ext = components.ext_switches(valid)
    assert ext["engram"]["layers"] == [0, 2]
    assert ext["engram"]["conv_kernel"] == 0
    assert components.decode(components.encode(ext)) == ext

    # Reject out-of-bounds layer index
    bad_oob = copy.deepcopy(valid)
    bad_oob["engram"]["layers"] = [0, 4]
    with pytest.raises(ValueError, match="outside the 4 layers"):
        components.ext_switches(bad_oob)

    # Reject duplicate layers
    bad_dup = copy.deepcopy(valid)
    bad_dup["engram"]["layers"] = [1, 1]
    with pytest.raises(ValueError, match="duplicates"):
        components.ext_switches(bad_dup)

    # Reject invalid ngram order
    bad_order = copy.deepcopy(valid)
    bad_order["engram"]["ngram_orders"] = [1, 2]
    with pytest.raises(ValueError, match=r"\[2, 4\]"):
        components.ext_switches(bad_order)

    # Reject conv_kernel == 1
    bad_ck = copy.deepcopy(valid)
    bad_ck["engram"]["conv_kernel"] = 1
    with pytest.raises(ValueError, match="conv_kernel"):
        components.ext_switches(bad_ck)

    # Reject non-int / bool in int_list
    bad_bool = copy.deepcopy(valid)
    bad_bool["engram"]["layers"] = [True]
    with pytest.raises(ValueError, match="list of integers"):
        components.ext_switches(bad_bool)


# ---------------------------------------------------------------------------
# 2. Deterministic overflow-free rolling hashing
# ---------------------------------------------------------------------------


def test_engram_deterministic_hash_properties() -> None:
    m1 = make_ngram_multipliers(layer_idx=2, ngram_orders=(2, 3, 4), num_heads=4)
    m2 = make_ngram_multipliers(layer_idx=2, ngram_orders=(2, 3, 4), num_heads=4)
    for a, b in zip(m1, m2, strict=True):
        assert torch.equal(a, b)
        assert (a % 2 == 1).all()
        assert (a >= 100_000_003).all()
        assert (a < 1_000_000_000).all()

    # Different layers get different multipliers
    m_other = make_ngram_multipliers(layer_idx=3, ngram_orders=(2, 3, 4), num_heads=4)
    assert not torch.equal(m1[0], m_other[0])

    eng = EngramMemory(width=32, table_size=4096, ngram_orders=(2, 3), num_heads=4, embed_dim=8, layer_idx=2)

    # Order sensitivity: (7, 13) != (13, 7)
    t_ab = torch.tensor([[7, 13, 5]], dtype=torch.long)
    t_ba = torch.tensor([[13, 7, 5]], dtype=torch.long)
    h_ab, v_ab = eng.compute_hashes_and_valid(t_ab, None, seq_len=3)
    h_ba, v_ba = eng.compute_hashes_and_valid(t_ba, None, seq_len=3)
    assert not torch.equal(h_ab[0][:, :, 1], h_ba[0][:, :, 1])
    assert not v_ab[0][0, 0] and v_ab[0][0, 1] and v_ab[0][0, 2]
    assert not v_ab[1][0, 0] and not v_ab[1][0, 1] and v_ab[1][0, 2]
    assert torch.equal(v_ab[0], v_ba[0])

    # Overflow safety with huge token IDs
    huge = torch.tensor([[0, 1_000_000, 2_147_483_647, 9_999_999_999]], dtype=torch.long)
    h_huge, _ = eng.compute_hashes_and_valid(huge, None, seq_len=4)
    for h in h_huge:
        assert (h >= 0).all() and (h < eng.table_size).all()


# ---------------------------------------------------------------------------
# 3. Zero-init identity & gradient flow
# ---------------------------------------------------------------------------


def test_engram_zero_init_identity_and_gradients() -> None:
    torch.manual_seed(7)
    cfg_base = _make_cfg(layers=4, width=64, heads=4, kv_heads=2, head_dim=16, positions="rope", feed_forward="swiglu")
    m_base = GPTExt(cfg_base)

    torch.manual_seed(7)
    cfg_eng = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="rope",
        feed_forward="swiglu",
        ext={
            "engram": {
                "layers": [1, 3],
                "table_size": 256,
                "ngram_orders": [2, 3],
                "num_heads": 2,
                "embed_dim": 16,
                "conv_kernel": 4,
            }
        },
    )
    m_eng = GPTExt(cfg_eng)

    # Copy shared weights so initial trunk states match identically
    base_sd = m_base.state_dict()
    with torch.no_grad():
        for k, v in m_eng.state_dict().items():
            if k in base_sd:
                v.copy_(base_sd[k])

    tokens = torch.randint(0, 128, (2, 12))
    out_base = m_base(tokens)
    out_eng = m_eng(tokens)
    assert (out_base - out_eng).abs().max().item() == 0.0

    # Check EngramMemory directly with mHC 4-stream tensor
    eng_mhc = EngramMemory(
        width=64, table_size=256, ngram_orders=(2, 3), num_heads=2, embed_dim=16, conv_kernel=4, streams=4, layer_idx=2
    )
    X = torch.randn(2, 12, 4, 64)
    delta0, _ = eng_mhc.compute_delta(X.mean(dim=-2), tokens)
    assert delta0.abs().max().item() == 0.0
    assert torch.equal(eng_mhc(X, tokens), X)

    # Step 0 backward: out_proj.weight receives non-zero gradient immediately
    loss0 = (eng_mhc(X, tokens) * torch.randn_like(X)).sum()
    loss0.backward()
    assert eng_mhc.out_proj.weight.grad is not None
    assert torch.isfinite(eng_mhc.out_proj.weight.grad).all()
    assert eng_mhc.out_proj.weight.grad.abs().sum().item() > 0.0

    # Step 1 (after 1 tiny update to out_proj): gradients flow into tables, key_proj, val_proj,
    # out_proj, conv, h_norm, k_norm, and stream_w!
    with torch.no_grad():
        eng_mhc.out_proj.weight.sub_(0.05 * eng_mhc.out_proj.weight.grad)
    eng_mhc.zero_grad()
    loss1 = (eng_mhc(X, tokens) * torch.randn_like(X)).sum()
    loss1.backward()

    for name in ("key_proj.weight", "val_proj.weight", "out_proj.weight", "h_norm.weight", "k_norm.weight", "stream_w", "conv.weight"):
        param = dict(eng_mhc.named_parameters())[name]
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"

    table_grad_sum = sum(
        t.weight.grad.abs().sum().item() for t in eng_mhc.tables if t.weight.grad is not None
    )
    assert table_grad_sum > 0.0
    assert all(torch.isfinite(t.weight.grad).all() for t in eng_mhc.tables if t.weight.grad is not None)


# ---------------------------------------------------------------------------
# 4. Document-boundary & causal isolation (prefill and forward_step)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("conv_kernel", [0, 4])
def test_engram_doc_boundary_and_causal_isolation(conv_kernel: int) -> None:
    torch.manual_seed(11)
    EOS = 2
    eng = EngramMemory(
        width=48,
        table_size=512,
        ngram_orders=(2, 3, 4),
        num_heads=4,
        embed_dim=12,
        conv_kernel=conv_kernel,
        layer_idx=1,
    )
    with torch.no_grad():
        eng.out_proj.weight.normal_(std=0.05)
        if eng.conv is not None:
            eng.conv.weight.normal_(std=0.25)

    # Doc 0: positions 0..4 (EOS at 4); Doc 1: positions 5..10
    tok_a = torch.tensor([[10, 20, 30, 40, EOS, 50, 60, 70, 80, 90, 100]], dtype=torch.long)
    tok_b = tok_a.clone()
    tok_b[0, :4] = torch.tensor([11, 21, 31, 41])  # Mutate strictly before <eos>

    doc_ids, _ = doc_ids_and_positions_torch(tok_a, EOS)
    h = torch.randn(1, tok_a.shape[1], 48)

    # Prefill doc-boundary isolation: exact 0.0 diff for ALL positions after <eos>
    da, _ = eng.compute_delta(h, tok_a, doc_ids)
    db, _ = eng.compute_delta(h, tok_b, doc_ids)
    assert (da[:, 5:] - db[:, 5:]).abs().max().item() == 0.0
    assert (da[:, :5] - db[:, :5]).abs().max().item() > 0.0

    # Incremental forward_step doc-boundary isolation
    window = max(eng.max_order - 1, max(0, conv_kernel - 1))
    def _run_stepwise(toks: torch.Tensor) -> torch.Tensor:
        pt = pd = cs = None
        outs = []
        for t in range(toks.shape[1]):
            ft, fd, pt, pd = prepare_engram_step_context(
                toks[:, t : t + 1], pt, pd, window, eos_id=EOS
            )
            dt, cs = eng.compute_delta(h[:, t : t + 1], ft, fd, conv_state=cs, return_state=True)
            outs.append(dt)
        return torch.cat(outs, dim=1)

    sa = _run_stepwise(tok_a)
    sb = _run_stepwise(tok_b)
    assert (da - sa).abs().max().item() < 1e-6
    assert (sa[:, 5:] - sb[:, 5:]).abs().max().item() == 0.0

    # Causal leakage test: mutating future tokens t+1..T-1 produces exact 0.0 diff at 0..t
    tok_c = tok_a.clone()
    tok_c[0, 7:] = torch.tensor([12, 13, 14, 15])
    dc, _ = eng.compute_delta(h, tok_c, doc_ids)
    assert (da[:, :7] - dc[:, :7]).abs().max().item() == 0.0
    assert (da[:, 7:] - dc[:, 7:]).abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# 5. Prefill vs. forward_step exact parity across hull configurations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("conv_kernel", [0, 4])
def test_prefill_vs_step_plain_engram(conv_kernel: int) -> None:
    torch.manual_seed(21)
    EOS = 2
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="rope",
        feed_forward="swiglu",
        ext={
            "doc_mask": True,
            "engram": {
                "layers": [0, 2],
                "table_size": 512,
                "ngram_orders": [2, 3],
                "num_heads": 4,
                "embed_dim": 16,
                "conv_kernel": conv_kernel,
            },
        },
    )
    model = GPTExt(cfg)
    _activate_engrams(model, seed=21)

    tokens = torch.tensor(
        [
            [5, 6, 7, EOS, 8, 9, 10, 11, EOS, 12, 13],
            [14, 15, EOS, 16, 17, 18, 19, 20, 21, EOS, 22],
        ],
        dtype=torch.long,
    )
    full_lg, step_lg = _prefill_vs_step(model, tokens, eos_id=EOS)
    max_diff = (full_lg - step_lg).abs().max().item()
    assert max_diff < 1e-5, f"Plain Engram parity diff too high: {max_diff}"

    # Chunked prefill + step decode parity
    _, chunk_lg = _prefill_vs_step(model, tokens, eos_id=EOS, chunk_sizes=[4, 3, 1, 1, 2])
    chunk_diff = (full_lg - chunk_lg).abs().max().item()
    assert chunk_diff < 1e-5, f"Chunked Engram parity diff too high: {chunk_diff}"


def test_prefill_vs_step_mhc_attnres_moe_engram() -> None:
    torch.manual_seed(33)
    EOS = 2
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
            "attn_res": {"block": 2},
            "mhc": {"streams": 4, "sinkhorn_iters": 10, "dynamic": True},
            "moe": {
                "experts": 4,
                "top_k": 2,
                "shared_experts": 1,
                "expert": "relu2",
                "balance": "bias",
                "bias_rate": 0.001,
                "scores": "sigmoid",
            },
            "engram": {
                "layers": [1, 3],
                "table_size": 512,
                "ngram_orders": [2, 3],
                "num_heads": 4,
                "embed_dim": 16,
                "conv_kernel": 4,
            },
        },
    )
    model = GPTExt(cfg)
    _activate_engrams(model, seed=33)

    tokens = torch.tensor(
        [
            [3, 4, 5, 6, EOS, 7, 8, 9, 10],
            [11, 12, EOS, 13, 14, 15, EOS, 16, 17],
        ],
        dtype=torch.long,
    )
    full_lg, step_lg = _prefill_vs_step(model, tokens, eos_id=EOS)
    max_diff = (full_lg - step_lg).abs().max().item()
    assert max_diff < 1e-5, f"mHC+AttnRes+MoE+Engram parity diff too high: {max_diff}"

    # Verify parameter_counts includes engram separately and total matches sum(parameters)
    counts = model.parameter_counts()
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["engram"] == sum(p.numel() for n, p in model.named_parameters() if n.startswith("engrams."))
    assert counts["engram"] > 0

    # Verify ModelCache repeat_interleave / index_select preserve Engram rolling state
    cache = model.new_cache()
    with torch.no_grad():
        _ = model.forward_step(tokens[:, :5], cache, eos_id=EOS)
    assert cache.engram_prev_tokens is not None and cache.engram_prev_doc_ids is not None
    assert cache.engram_conv_states is not None and set(cache.engram_conv_states.keys()) == {1, 3}
    rep_cache = cache.repeat_interleave(2)
    assert rep_cache.engram_prev_tokens.shape[0] == 4
    assert rep_cache.engram_conv_states[1].shape[0] == 4
    sel_cache = rep_cache.index_select(torch.tensor([0, 3], dtype=torch.long))
    assert sel_cache.engram_prev_tokens.shape[0] == 2
    assert torch.equal(sel_cache.engram_prev_tokens[0], cache.engram_prev_tokens[0])
    assert torch.equal(sel_cache.engram_prev_tokens[1], cache.engram_prev_tokens[1])

    # Verify AttnRes-only (no mHC) + Engram also works seamlessly
    cfg_ar = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="rope",
        feed_forward="swiglu",
        ext={
            "doc_mask": True,
            "attn_res": {"block": 2},
            "engram": {"layers": [0, 2], "table_size": 256, "ngram_orders": [2, 3], "num_heads": 2, "embed_dim": 16},
        },
    )
    m_ar = GPTExt(cfg_ar)
    _activate_engrams(m_ar, seed=44)
    full_ar, step_ar = _prefill_vs_step(m_ar, tokens, eos_id=EOS)
    assert (full_ar - step_ar).abs().max().item() < 1e-5


def test_engram_causal_leakage_full_model() -> None:
    torch.manual_seed(55)
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="rope",
        feed_forward="swiglu",
        ext={
            "engram": {
                "layers": [0, 2],
                "table_size": 512,
                "ngram_orders": [2, 3],
                "num_heads": 4,
                "embed_dim": 16,
                "conv_kernel": 4,
            }
        },
    )
    model = GPTExt(cfg).eval()
    _activate_engrams(model, seed=55)

    tok_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    tok_b = tok_a.clone()
    tok_b[0, 5:] = torch.tensor([50, 51, 52, 53, 54])
    with torch.no_grad():
        la = model(tok_a)
        lb = model(tok_b)
    assert (la[:, :5] - lb[:, :5]).abs().max().item() == 0.0
    assert (la[:, 5:] - lb[:, 5:]).abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# 6. Muon / AdamW optimizer hygiene
# ---------------------------------------------------------------------------


def test_engram_muon_hygiene() -> None:
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        ext={
            "mhc": {"streams": 4},
            "engram": {"layers": [1, 3], "table_size": 256, "ngram_orders": [2, 3], "num_heads": 2, "embed_dim": 16},
        },
    )
    model = GPTExt(cfg)
    for name, p in model.named_parameters():
        if "engrams." in name:
            assert not step_torch.is_muon_matrix(name, p), f"{name} must NOT be routed to Muon"
            assert not step_mlx.is_muon_matrix_key(name, p.ndim), f"{name} must NOT be routed to MLX Muon"

    # Defensive check for nested .engrams. keys too
    dummy_2d = torch.empty((64, 64))
    for bad_key in (
        "layers.2.engrams.tables.0.weight",
        "layers.2.engrams.stream_w",
        "engrams.2.tables.0.weight",
        "engrams.2.stream_w",
        "engrams.2.key_proj.weight",
    ):
        assert not step_torch.is_muon_matrix(bad_key, dummy_2d)
        assert not step_mlx.is_muon_matrix_key(bad_key, 2)

    # Normal layer projection matrix stays on Muon
    assert step_torch.is_muon_matrix("layers.0.attn.proj.weight", dummy_2d)
    assert step_mlx.is_muon_matrix_key("layers.0.attn.proj.weight", 2)


# ---------------------------------------------------------------------------
# 7. Zero-regression backward-compatibility parity (Ned Kelly & Ostrom-Synthesis)
# ---------------------------------------------------------------------------


def test_backward_compat_ned_kelly_and_ostrom_synthesis() -> None:
    # Ned Kelly-style dense RoPE + GELU + LayerNorm
    ned_cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=4,
        head_dim=16,
        norm="layernorm",
        positions="rope",
        feed_forward="gelu",
        qk_norm=False,
        value_residual=False,
        ext={},
    )
    torch.manual_seed(99)
    ned_a = GPTExt(ned_cfg)
    torch.manual_seed(99)
    ned_b = GPTExt(ned_cfg)
    assert not hasattr(ned_a, "engrams")
    assert ned_a.engram_layers == ()
    assert list(ned_a.state_dict().keys()) == list(ned_b.state_dict().keys())
    assert ned_a.parameter_counts() == ned_b.parameter_counts()
    assert "engram" not in ned_a.parameter_counts()
    tok = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        assert (ned_a(tok) - ned_b(tok)).abs().max().item() == 0.0
    # Passing explicit engram: None must be identical
    assert components.ext_switches({"layers": 4, "width": 64, "engram": None}) == {}

    # Ostrom-Synthesis-style 4L: KDA + Attn(nope, path, fox, value_residual, softplus, qk_norm) + AttnRes + mHC + MTP=1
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
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        norm="rmsnorm",
        positions="nope",
        feed_forward="swiglu",
        qk_norm=True,
        value_residual=True,
        ext=ostrom_ext,
    )
    torch.manual_seed(101)
    ost_a = GPTExt(ostrom_cfg)
    torch.manual_seed(101)
    ost_b = GPTExt(ostrom_cfg)
    assert not hasattr(ost_a, "engrams")
    assert ost_a.engram_layers == ()
    assert list(ost_a.state_dict().keys()) == list(ost_b.state_dict().keys())
    assert ost_a.parameter_counts() == ost_b.parameter_counts()
    assert "engram" not in ost_a.parameter_counts()
    with torch.no_grad():
        la = ost_a(tok, eos_id=2)
        lb = ost_b(tok, eos_id=2)
        assert (la - lb).abs().max().item() == 0.0
    # Verify ModelCache engram fields stay None when disabled
    c = ost_a.new_cache()
    with torch.no_grad():
        _ = ost_a.forward_step(tok[:, :1], c, eos_id=2)
    assert c.engram_prev_tokens is None
    assert c.engram_prev_doc_ids is None
    assert c.engram_conv_states is None
    # Verify backward produces finite identical loss
    loss_a = F.cross_entropy(ost_a(tok, eos_id=2).reshape(-1, 128), tok.reshape(-1))
    loss_b = F.cross_entropy(ost_b(tok, eos_id=2).reshape(-1, 128), tok.reshape(-1))
    assert (loss_a - loss_b).abs().item() == 0.0
    loss_a.backward()
    loss_b.backward()
    for (ka, pa), (kb, pb) in zip(ost_a.named_parameters(), ost_b.named_parameters(), strict=True):
        assert ka == kb
        if pa.grad is None:
            assert pb.grad is None
        else:
            assert (pa.grad - pb.grad).abs().max().item() == 0.0
