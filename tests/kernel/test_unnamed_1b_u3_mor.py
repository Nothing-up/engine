"""Milestone U3 unit tests: Latent Mixture-of-Recursions (MoR) with cross-loop AttnRes & mHC."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nothingup.kernel import step_mlx, step_torch
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt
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
    loop: int = 1,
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
                "loop": loop,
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
        loop=loop,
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
# 1. Schema validation
# ---------------------------------------------------------------------------


def test_components_mor_schema_validation() -> None:
    # Default off
    assert components.ext_switches({"layers": 4, "width": 64}) == {}

    # Valid with ZERO_OK fields (prelude=0, coda=0, ponder_weight=0.0)
    valid = {
        "layers": 4,
        "width": 64,
        "mor": {
            "prelude": 0,
            "core": 4,
            "coda": 0,
            "max_loops": 3,
            "router": "token",
            "capacity": 0.5,
            "ponder_weight": 0.0,
            "input_inject": True,
        },
    }
    ext = components.ext_switches(valid)
    assert ext["mor"]["prelude"] == 0
    assert ext["mor"]["coda"] == 0
    assert ext["mor"]["ponder_weight"] == 0.0

    # Invalid prelude + core + coda != layers
    with pytest.raises(ValueError, match="!= layers"):
        components.ext_switches(
            {"layers": 4, "width": 64, "mor": {"prelude": 1, "core": 1, "coda": 1, "max_loops": 2}}
        )

    # Invalid core == 0
    with pytest.raises(ValueError, match="whole number|positive"):
        components.ext_switches(
            {"layers": 4, "width": 64, "mor": {"prelude": 2, "core": 0, "coda": 2, "max_loops": 2}}
        )

    # Invalid max_loops > 8
    with pytest.raises(ValueError, match=r"\[1, 8\]"):
        components.ext_switches(
            {"layers": 4, "width": 64, "mor": {"prelude": 1, "core": 2, "coda": 1, "max_loops": 9}}
        )

    # Invalid clash with loop > 1
    with pytest.raises(ValueError, match="loop"):
        components.ext_switches(
            {"layers": 4, "width": 64, "loop": 2, "mor": {"prelude": 1, "core": 2, "coda": 1, "max_loops": 2}}
        )

    # Invalid clash with unet_skips
    with pytest.raises(ValueError, match="unet_skips"):
        components.ext_switches(
            {
                "layers": 4,
                "width": 64,
                "unet_skips": True,
                "mor": {"prelude": 1, "core": 2, "coda": 1, "max_loops": 2},
            }
        )


# ---------------------------------------------------------------------------
# 2. Fixed & token routers, gradients, and cross-loop AttnRes memory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("router_mode", ["fixed", "token"])
def test_mor_router_modes_and_gradients(router_mode: str) -> None:
    torch.manual_seed(7)
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="rope",
        feed_forward="swiglu",
        ext={
            "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
            "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
            "mor": {
                "prelude": 1,
                "core": 2,
                "coda": 1,
                "max_loops": 3,
                "router": router_mode,
                "ponder_weight": 0.05 if router_mode == "token" else 0.0,
                "input_inject": True,
            },
        },
    )
    model = GPTExt(cfg)
    assert model.mor_router is not None
    assert model.has_aux() is (router_mode == "token")

    tokens = torch.randint(0, 128, (2, 10))
    model.train()
    lg, aux = model(tokens, return_aux=True)
    loss = F.cross_entropy(lg.reshape(-1, 128), tokens.reshape(-1)) + aux
    loss.backward()

    # Check gradients flow into Prelude (layer 0), Core (layers 1, 2), Coda (layer 3), mHC, and per_stream AttnRes
    for li in (0, 1, 2, 3):
        blk = model.layers[li]
        assert blk.attn.proj.weight.grad is not None and blk.attn.proj.weight.grad.abs().sum().item() > 0.0
        assert blk.mhc1.b_pre.grad is not None and torch.isfinite(blk.mhc1.b_pre.grad).all()
    assert model.res_f.grad is not None and model.res_f.grad[1:].abs().sum().item() > 0.0
    assert model.layers[3].res1.grad is not None and model.layers[3].res1.grad[1:].abs().sum().item() > 0.0

    # inject_proj is zero-init -> grad is non-zero immediately at step 0!
    assert model.mor_router.inject_proj is not None
    assert model.mor_router.inject_proj.weight.grad is not None
    assert torch.isfinite(model.mor_router.inject_proj.weight.grad).all()
    assert model.mor_router.inject_proj.weight.grad.abs().sum().item() > 0.0

    if router_mode == "token":
        assert aux.item() > 0.0
        assert len(model.mor_router.gates) == 2
        for g in model.mor_router.gates:
            assert g.weight.grad is not None and torch.isfinite(g.weight.grad).all()
            assert g.weight.grad.abs().sum().item() > 0.0
    else:
        assert abs(model.mor_router.last_mean_loops - 3.0) < 1e-6


# ---------------------------------------------------------------------------
# 3. Ponder-cost optimization measurably lowers last_mean_loops
# ---------------------------------------------------------------------------


def test_mor_ponder_cost_decreases_mean_loops() -> None:
    torch.manual_seed(19)
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        positions="rope",
        feed_forward="swiglu",
        ext={
            "mor": {
                "prelude": 1,
                "core": 2,
                "coda": 1,
                "max_loops": 3,
                "router": "token",
                "ponder_weight": 5.0,
                "input_inject": True,
            }
        },
    )
    model = GPTExt(cfg).train()
    assert model.has_aux() is True
    opt = torch.optim.AdamW(model.mor_router.parameters(), lr=0.1)
    tokens = torch.randint(0, 128, (2, 12))

    _, aux0 = model(tokens, return_aux=True)
    loops_start = model.mor_router.last_mean_loops
    opt.zero_grad()
    aux0.backward()
    opt.step()

    for _ in range(14):
        _, aux = model(tokens, return_aux=True)
        opt.zero_grad()
        aux.backward()
        opt.step()

    loops_end = model.mor_router.last_mean_loops
    assert loops_end < loops_start - 0.3, f"Expected ponder cost to lower loops: {loops_start} -> {loops_end}"


# ---------------------------------------------------------------------------
# 4. Prefill vs. forward_step exact cache parity (plain + full stack)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_attnres_only", [False, True])
def test_mor_prefill_vs_step_plain_and_attnres(use_attnres_only: bool) -> None:
    torch.manual_seed(23)
    ext: dict = {
        "mor": {
            "prelude": 1,
            "core": 2,
            "coda": 1,
            "max_loops": 3,
            "router": "token",
            "ponder_weight": 0.02,
            "input_inject": True,
        }
    }
    if use_attnres_only:
        ext["attn_res"] = {"block": 2}
    cfg = _make_cfg(
        layers=4, width=64, heads=4, kv_heads=2, head_dim=16, positions="rope", feed_forward="swiglu", ext=ext
    )
    model = GPTExt(cfg)
    with torch.no_grad():
        model.mor_router.inject_proj.weight.normal_(std=0.05)

    tokens = torch.randint(0, 128, (2, 10))
    full_lg, step_lg = _prefill_vs_step(model, tokens)
    max_diff = (full_lg - step_lg).abs().max().item()
    assert max_diff < 1e-4, f"MoR parity diff={max_diff}"

    # Verify ModelCache.repeat_interleave / index_select preserve mor_layers
    cache = model.new_cache()
    assert cache.mor_layers is not None and len(cache.mor_layers) == 2 * 3
    with torch.no_grad():
        _ = model.forward_step(tokens[:, :4], cache)
    rep = cache.repeat_interleave(2)
    assert rep.mor_layers is not None and rep.mor_layers[(1, 2)].k.shape[0] == 4
    sel = rep.index_select(torch.tensor([0, 3], dtype=torch.long))
    assert sel.mor_layers is not None and sel.mor_layers[(1, 2)].k.shape[0] == 2


def test_mor_prefill_vs_step_full_stack_u1_u2_u3() -> None:
    torch.manual_seed(37)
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
                "max_loops": 3,
                "router": "token",
                "ponder_weight": 0.05,
                "input_inject": True,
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
        model.mor_router.inject_proj.weight.normal_(std=0.05)

    # Single-doc sequence for KDA prefill vs step parity
    tokens = torch.tensor(
        [
            [3, 4, 5, 6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15, 16, 17, 18],
        ],
        dtype=torch.long,
    )
    full_lg, step_lg = _prefill_vs_step(model, tokens, eos_id=EOS)
    max_diff = (full_lg - step_lg).abs().max().item()
    assert max_diff < 1e-4, f"Full U1+U2+U3 parity diff={max_diff}"

    # Verify parameter_counts reports mor separately
    counts = model.parameter_counts()
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["mor"] == sum(p.numel() for n, p in model.named_parameters() if n.startswith("mor_router."))


# ---------------------------------------------------------------------------
# 5. Muon hygiene & capacity masking smoke test
# ---------------------------------------------------------------------------


def test_mor_muon_hygiene_and_capacity_mask() -> None:
    cfg = _make_cfg(
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        ext={
            "mor": {
                "prelude": 1,
                "core": 2,
                "coda": 1,
                "max_loops": 3,
                "router": "token",
                "capacity": 0.5,
                "ponder_weight": 0.01,
                "input_inject": True,
            }
        },
    )
    model = GPTExt(cfg)
    for name, p in model.named_parameters():
        if name.startswith("mor_router."):
            assert not step_torch.is_muon_matrix(name, p), f"{name} must stay on AdamW"
            assert not step_mlx.is_muon_matrix_key(name, p.ndim), f"{name} must stay on MLX AdamW"

    # Defensive check for hypothetical nested keys
    dummy_2d = torch.empty((64, 64))
    for bad in ("layers.1.mor_router.gates.0.weight", "layers.1.mor_router.inject_proj.weight"):
        assert not step_torch.is_muon_matrix(bad, dummy_2d)
        assert not step_mlx.is_muon_matrix_key(bad, 2)

    # Straight-through capacity masking train + eval forward/backward
    tok = torch.randint(0, 128, (2, 10))
    model.train()
    lg, aux = model(tok, return_aux=True)
    (lg.sum() + aux).backward()
    assert model.mor_router.gates[0].weight.grad is not None
    assert torch.isfinite(model.mor_router.gates[0].weight.grad).all()
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(tok)).all()


# ---------------------------------------------------------------------------
# 6. Zero-regression backward-compatibility parity (Ned Kelly & Ostrom-Synthesis)
# ---------------------------------------------------------------------------


def test_backward_compat_ned_kelly_and_ostrom_synthesis_u3() -> None:
    tok = torch.randint(0, 128, (2, 12))

    ned_cfg = _make_cfg(
        layers=4, width=64, heads=4, kv_heads=4, head_dim=16,
        norm="layernorm", positions="rope", feed_forward="gelu", qk_norm=False, value_residual=False, ext={},
    )
    torch.manual_seed(99)
    n_a = GPTExt(ned_cfg)
    torch.manual_seed(99)
    n_b = GPTExt(ned_cfg)
    assert n_a.mor_router is None
    assert "mor" not in n_a.parameter_counts()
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
    assert o_a.mor_router is None
    assert "mor" not in o_a.parameter_counts()
    assert o_a.new_cache().mor_layers is None
    assert list(o_a.state_dict().keys()) == list(o_b.state_dict().keys())
    with torch.no_grad():
        assert (o_a(tok, eos_id=2) - o_b(tok, eos_id=2)).abs().max().item() == 0.0
