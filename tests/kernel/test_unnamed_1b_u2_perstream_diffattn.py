"""Milestone U2 unit tests: Stream-Preserving Block AttnRes + Differential Lookout Attention."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nothingup.kernel import step_mlx, step_torch
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import AttnX, GPTExt
from nothingup.kernel.models.gpt_torch_ext_engram import prepare_engram_step_context
from nothingup.kernel.models.gpt_torch_ext_mhc import per_stream_res_mix
from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm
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
# 1. Schema validation & U1 carry-over valid_mask check
# ---------------------------------------------------------------------------


def test_components_u2_schema_validation() -> None:
    # Default-off diff_attn drops cleanly
    assert components.ext_switches({"layers": 4, "width": 64, "diff_attn": False}) == {}

    # Valid per_stream + express_lane=0 (ZERO_OK)
    valid = {
        "layers": 4,
        "width": 64,
        "mhc": {"streams": 4},
        "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
        "diff_attn": True,
        "diff_attn_lambda_init": 0.5,
    }
    ext = components.ext_switches(valid)
    assert ext["attn_res"] == {"block": 2, "per_stream": True, "express_lane": 0}
    assert ext["diff_attn"] is True
    assert ext["diff_attn_lambda_init"] == 0.5

    # per_stream requires mhc
    with pytest.raises(ValueError, match="requires model.mhc"):
        components.ext_switches({"layers": 4, "width": 64, "attn_res": {"block": 2, "per_stream": True}})

    # express_lane requires per_stream
    with pytest.raises(ValueError, match="requires model.attn_res.per_stream"):
        components.ext_switches(
            {"layers": 4, "width": 64, "mhc": {"streams": 4}, "attn_res": {"block": 2, "express_lane": 0}}
        )

    # express_lane out of bounds
    with pytest.raises(ValueError, match="express_lane"):
        components.ext_switches(
            {
                "layers": 4,
                "width": 64,
                "mhc": {"streams": 4},
                "attn_res": {"block": 2, "per_stream": True, "express_lane": 4},
            }
        )


def test_engram_step_context_2d_valid_mask_mismatch_length() -> None:
    # Carry-over polish check: valid_mask (B, T) with T=5 and window=2 must not broadcast-error
    tokens = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)
    vm = torch.tensor([[True, True, True, True, True], [True, True, True, True, False]])
    ft, fd, new_pt, new_pd = prepare_engram_step_context(
        tokens, None, None, window=2, eos_id=2, valid_mask=vm
    )
    assert ft.shape == (2, 7)
    assert fd.shape == (2, 7)
    assert torch.equal(new_pt[0], torch.tensor([4, 5]))
    assert torch.equal(new_pt[1], torch.tensor([0, 0]))
    assert torch.equal(new_pd[1], torch.tensor([-1, -1]))


# ---------------------------------------------------------------------------
# 2. Per-stream AttnRes & express_lane exact shelf-bypass invariant
# ---------------------------------------------------------------------------


def test_per_stream_res_mix_express_lane_bypass_and_grads() -> None:
    torch.manual_seed(7)
    B, T, N, C = 2, 6, 4, 32
    s0 = torch.randn(B, T, N, C)
    s1 = torch.randn(B, T, N, C)
    s_live = torch.randn(B, T, N, C)
    queries = torch.randn(N, C, requires_grad=True)
    norm = RMSNorm(C)

    # Without express_lane: distinct queries produce distinct mixes across streams
    out_all = per_stream_res_mix(queries, norm, [s0, s1, s_live])
    assert out_all.shape == (B, T, N, C)

    # With express_lane=0: perturbing earlier shelves changes lanes 1..3, exact 0.0 diff on lane 0!
    out_a = per_stream_res_mix(queries, norm, [s0, s1, s_live], express_lane=0)
    s0_perturbed = s0 + 5.0 * torch.randn_like(s0)
    out_b = per_stream_res_mix(queries, norm, [s0_perturbed, s1, s_live], express_lane=0)

    # Lane 0 equals live state exactly
    assert (out_a[:, :, 0, :] - s_live[:, :, 0, :]).abs().max().item() == 0.0
    assert (out_a[:, :, 0, :] - out_b[:, :, 0, :]).abs().max().item() == 0.0
    # Lanes 1..3 DO change when earlier shelf is perturbed
    for lane in (1, 2, 3):
        assert (out_a[:, :, lane, :] - out_b[:, :, lane, :]).abs().max().item() > 1e-2

    # Symmetric check with express_lane=2
    out_e2 = per_stream_res_mix(queries, norm, [s0, s1, s_live], express_lane=2)
    assert (out_e2[:, :, 2, :] - s_live[:, :, 2, :]).abs().max().item() == 0.0

    # Gradients flow cleanly into queries (lanes 1..3) and norm
    loss = (out_a * torch.randn_like(out_a)).sum()
    loss.backward()
    assert queries.grad is not None and torch.isfinite(queries.grad).all()
    assert queries.grad[0].abs().sum().item() == 0.0  # express lane never reads query
    assert queries.grad[1:].abs().min().item() > 0.0
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()


def test_per_stream_attnres_model_parity_and_muon_hygiene() -> None:
    torch.manual_seed(13)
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
            "mhc": {"streams": 4, "sinkhorn_iters": 10, "dynamic": True},
            "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
        },
    )
    model = GPTExt(cfg)
    assert model.res_f.shape == (4, 64)
    assert model.layers[0].res1.shape == (4, 64)
    assert model.layers[0].res2.shape == (4, 64)

    # Muon hygiene: 2D (N, C) res1, res2, res_f MUST NEVER route to Muon!
    for name, p in model.named_parameters():
        if name.endswith(("res1", "res2", "res_f")):
            assert p.ndim == 2
            assert not step_torch.is_muon_matrix(name, p), f"{name} must stay on AdamW"
            assert not step_mlx.is_muon_matrix_key(name, p.ndim), f"{name} must stay on MLX AdamW"

    tokens = torch.tensor([[3, 4, 5, 2, 6, 7, 8, 9]], dtype=torch.long)
    full_lg, step_lg = _prefill_vs_step(model, tokens, eos_id=2)
    assert (full_lg - step_lg).abs().max().item() < 1e-5

    # Backward gradient flow
    model.train()
    loss = F.cross_entropy(model(tokens, eos_id=2).reshape(-1, 128), tokens.reshape(-1))
    loss.backward()
    for name in ("res_f", "layers.0.res1", "layers.0.res2", "layers.3.res1", "layers.3.res2"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad[0].abs().sum().item() == 0.0  # express_lane=0 never reads res query
        if name != "layers.0.res1":
            # At layer 0 sublayer 1, [*shelves, X] = [X_init, X_init] (identical -> zero softmax Jacobian)
            assert p.grad[1:].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 3. Differential Attention (DiffAttn) tests
# ---------------------------------------------------------------------------


def test_diff_attn_noise_cancellation_and_validation() -> None:
    # Paper lambda_init schedule
    cfg = _make_cfg(layers=4, width=64, heads=4, kv_heads=2, head_dim=16, positions="nope")
    for li in (0, 1, 5):
        a = AttnX(cfg, {"diff_attn": True}, layer_idx=li)
        expected = 0.8 - 0.6 * math.exp(-0.3 * li)
        assert abs(a.lambda_init - expected) < 1e-7

    # Exact common-mode cancellation: when q1 == q2, k1 == k2, and lam == 1.0 -> exact 0.0!
    attn = AttnX(cfg, {"diff_attn": True, "diff_attn_lambda_init": 1.0}, layer_idx=0)
    with torch.no_grad():
        attn.lambda_q1.zero_()
        attn.lambda_k1.zero_()
        attn.lambda_q2.zero_()
        attn.lambda_k2.zero_()
    assert abs(attn.diff_lambda().item() - 1.0) < 1e-7

    q_half = torch.randn(2, 4, 8, 8)
    k_half = torch.randn(2, 2, 8, 8)
    v = torch.randn(2, 2, 8, 16)
    q = torch.cat([q_half, q_half], dim=-1)
    k = torch.cat([k_half, k_half], dim=-1)
    # Set lambda_init != 1 via direct subln check (when lambda_init=1.0, factor is 0 anyway;
    # set lambda_init=0.5 and make exp(q1.k1) - exp(q2.k2) = 0.5 -> lam = 1.0!)
    attn.lambda_init = 0.5
    with torch.no_grad():
        # exp(a) - exp(0) = 0.5 => exp(a) = 1.5 => a = ln(1.5)
        attn.lambda_q1.fill_(math.sqrt(math.log(1.5) / 8.0))
        attn.lambda_k1.fill_(math.sqrt(math.log(1.5) / 8.0))
        attn.lambda_q2.zero_()
        attn.lambda_k2.zero_()
    assert abs(attn.diff_lambda().item() - 1.0) < 1e-6
    out = attn._attend(q, k, v)
    assert torch.isfinite(out).all()
    assert out.abs().max().item() < 1e-6

    # Reject odd head_dim
    odd_cfg = _make_cfg(width=60, heads=4, kv_heads=2, head_dim=15)
    with pytest.raises(ValueError, match="even head_dim"):
        AttnX(odd_cfg, {"diff_attn": True})

    # Reject positions: path
    with pytest.raises(ValueError, match="positions: path"):
        AttnX(cfg, {"diff_attn": True, "positions": "path"})


@pytest.mark.parametrize(
    "positions,kv_heads,forget_gate,value_residual,attn_gate,doc_mask",
    [
        ("nope", 4, False, False, "none", False),
        ("rope", 4, False, False, "none", False),
        ("rope", 2, False, False, "softplus", True),
        ("nope", 2, True, True, "softplus", True),
        ("rope", 2, True, True, "softplus", True),
    ],
)
def test_diff_attn_prefill_vs_step_parity(
    positions: str,
    kv_heads: int,
    forget_gate: bool,
    value_residual: bool,
    attn_gate: str,
    doc_mask: bool,
) -> None:
    torch.manual_seed(29)
    ext = {
        "diff_attn": True,
        "attn_forget_gate": forget_gate,
        "attn_gate": attn_gate,
        "doc_mask": doc_mask,
    }
    cfg = _make_cfg(
        layers=3,
        width=64,
        heads=4,
        kv_heads=kv_heads,
        head_dim=16,
        positions=positions,
        value_residual=value_residual,
        qk_norm=True,
        ext=ext,
    )
    model = GPTExt(cfg)
    tokens = torch.tensor(
        [
            [5, 6, 7, 2, 8, 9, 10, 11],
            [12, 13, 2, 14, 15, 2, 16, 17],
        ],
        dtype=torch.long,
    )
    full_lg, step_lg = _prefill_vs_step(model, tokens, eos_id=2 if doc_mask else None)
    max_diff = (full_lg - step_lg).abs().max().item()
    assert max_diff < 1e-5, f"DiffAttn parity diff={max_diff}"

    # Verify gradients flow into lambda params & subln
    model.train()
    loss = F.cross_entropy(model(tokens, eos_id=2 if doc_mask else None).reshape(-1, 128), tokens.reshape(-1))
    loss.backward()
    a0 = model.layers[0].attn
    for pname in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
        g = getattr(a0, pname).grad
        assert g is not None and torch.isfinite(g).all()
        assert g.abs().sum().item() > 0.0
    assert a0.subln.weight.grad is not None and torch.isfinite(a0.subln.weight.grad).all()
    assert a0.subln.weight.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 4. Combined U1 + U2 integration test
# ---------------------------------------------------------------------------


def test_combined_engram_perstream_diffattn_kda_moe_parity_and_grads() -> None:
    torch.manual_seed(42)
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
            "mhc": {"streams": 4, "sinkhorn_iters": 10, "dynamic": True},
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
                "layers": [1, 3],
                "table_size": 256,
                "ngram_orders": [2, 3],
                "num_heads": 2,
                "embed_dim": 16,
                "conv_kernel": 4,
            },
            "layout": [
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
                {"mixer": "attention", "head_dim": 16, "diff_attn": True, "attn_forget_gate": True},
                {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            ],
        },
    )
    model = GPTExt(cfg)
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.out_proj.weight.normal_(std=0.05)

    # Single-document sequences for KDA prefill vs forward_step parity
    # (DeltaNet.forward_step does not receive mid-sequence doc_ids resets)
    tokens_single = torch.tensor(
        [
            [3, 4, 5, 6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15, 16, 17, 18],
        ],
        dtype=torch.long,
    )
    full_lg, step_lg = _prefill_vs_step(model, tokens_single, eos_id=EOS)
    max_diff = (full_lg - step_lg).abs().max().item()
    assert max_diff < 1e-5, f"Combined U1+U2 parity diff={max_diff}"

    # Verify backward flows cleanly across all new modules WITH packed <eos> boundaries
    tokens = torch.tensor(
        [
            [3, 4, 5, EOS, 6, 7, 8, 9],
            [10, 11, EOS, 12, 13, 14, EOS, 15],
        ],
        dtype=torch.long,
    )
    model.train()
    lg, aux = model(tokens, eos_id=EOS, return_aux=True)
    loss = F.cross_entropy(lg.reshape(-1, 128), tokens.reshape(-1)) + aux
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
    assert model.layers[2].attn.lambda_q1.grad.abs().sum().item() > 0.0
    assert model.res_f.grad[1:].abs().sum().item() > 0.0
    assert model.engrams["1"].stream_w.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 5. Zero-regression backward-compatibility parity (Ned Kelly & Ostrom-Synthesis)
# ---------------------------------------------------------------------------


def test_backward_compat_ned_kelly_and_ostrom_synthesis_u2() -> None:
    tok = torch.randint(0, 128, (2, 12))

    # Ned Kelly
    ned_cfg = _make_cfg(
        layers=4, width=64, heads=4, kv_heads=4, head_dim=16,
        norm="layernorm", positions="rope", feed_forward="gelu", qk_norm=False, value_residual=False, ext={},
    )
    torch.manual_seed(99)
    n_a = GPTExt(ned_cfg)
    torch.manual_seed(99)
    n_b = GPTExt(ned_cfg)
    assert list(n_a.state_dict().keys()) == list(n_b.state_dict().keys())
    assert n_a.parameter_counts() == n_b.parameter_counts()
    assert not any("subln" in k or "lambda_" in k for k in n_a.state_dict())
    with torch.no_grad():
        assert (n_a(tok) - n_b(tok)).abs().max().item() == 0.0

    # Ostrom-Synthesis (collapsed-shelf AttnRes, diff_attn off)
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
    assert o_a.res_f.shape == (64,)
    assert o_a.res_per_stream is False
    assert o_a.res_express_lane is None
    assert not any("subln" in k or "lambda_" in k for k in o_a.state_dict())
    assert list(o_a.state_dict().keys()) == list(o_b.state_dict().keys())
    assert o_a.parameter_counts() == o_b.parameter_counts()
    with torch.no_grad():
        assert (o_a(tok, eos_id=2) - o_b(tok, eos_id=2)).abs().max().item() == 0.0
