"""Unit tests for WS1: MoE dispatch='auto' default and SwiGLU fused gate+up grouped_mm."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel.models import components  # noqa: E402
from nothingup.kernel.models.gpt_torch_ext_layers import MoE  # noqa: E402


def test_moe_dispatch_auto_resolution_and_overrides() -> None:
    # Omitted dispatch -> auto -> grouped when E > k and capacity is None
    m_auto = MoE(32, 64, {"experts": 4, "top_k": 2, "expert": "swiglu"})
    assert m_auto.dispatch == "grouped"

    # Explicit dispatch="auto" -> same
    m_auto2 = MoE(32, 64, {"experts": 4, "top_k": 2, "dispatch": "auto", "expert": "swiglu"})
    assert m_auto2.dispatch == "grouped"

    # capacity set -> auto resolves to dense
    m_cap = MoE(32, 64, {"experts": 4, "top_k": 2, "capacity": 1.25, "expert": "swiglu"})
    assert m_cap.dispatch == "dense"

    # E == k -> auto resolves to dense
    m_eq = MoE(32, 64, {"experts": 2, "top_k": 2, "expert": "swiglu"})
    assert m_eq.dispatch == "dense"

    # Explicit overrides preserved
    m_dense = MoE(32, 64, {"experts": 4, "top_k": 2, "dispatch": "dense", "expert": "swiglu"})
    assert m_dense.dispatch == "dense"
    m_grp = MoE(32, 64, {"experts": 4, "top_k": 2, "capacity": 1.25, "dispatch": "grouped", "expert": "swiglu"})
    assert m_grp.dispatch == "grouped"

    # Invalid dispatch rejected
    with pytest.raises(ValueError, match="auto, dense or grouped"):
        MoE(32, 64, {"experts": 4, "top_k": 2, "dispatch": "invalid"})

    # components.ext_switches schema accepts auto, dense, and grouped
    for mode in ("auto", "dense", "grouped"):
        sw = components.ext_switches({"moe": {"experts": 4, "top_k": 2, "dispatch": mode}})
        assert sw["moe"]["dispatch"] == mode


@pytest.mark.parametrize("expert", ["swiglu", "gelu", "relu2"])
@pytest.mark.parametrize("latent", [0, 16])
def test_moe_grouped_mm_swiglu_fusion_parity_and_grads(expert: str, latent: int) -> None:
    if not hasattr(F, "grouped_mm"):
        pytest.skip("F.grouped_mm unavailable in this PyTorch build")

    torch.manual_seed(7 + latent)
    cfg_base = {
        "experts": 6,
        "top_k": 2,
        "shared_experts": 1,
        "expert": expert,
        "expert_hidden": 32,
        "balance": "loss",
        "aux_weight": 0.01,
        **({"latent": latent, "latent_norm": True} if latent else {}),
    }
    m_dense = MoE(32, 64, {**cfg_base, "dispatch": "dense"}).to(torch.bfloat16)
    m_group = MoE(32, 64, {**cfg_base, "dispatch": "grouped"}).to(torch.bfloat16)
    # State dicts must be 100% identical (checkpoint/Muon/export compatibility)
    assert list(m_dense.state_dict().keys()) == list(m_group.state_dict().keys())
    m_group.load_state_dict(m_dense.state_dict())

    x_d = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    x_g = x_d.detach().clone().requires_grad_(True)

    y_d, aux_d = m_dense.route(x_d)
    y_g, aux_g = m_group.route(x_g)

    assert torch.allclose(aux_d, aux_g, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_d, y_g, atol=3e-2, rtol=3e-2)

    dy = torch.randn_like(y_d)
    (y_d * dy).sum().backward()
    (y_g * dy).sum().backward()

    assert x_d.grad is not None and x_g.grad is not None
    assert torch.allclose(x_d.grad, x_g.grad, atol=5e-2, rtol=5e-2)
    for (n_d, p_d), (n_g, p_g) in zip(m_dense.named_parameters(), m_group.named_parameters(), strict=True):
        assert n_d == n_g
        assert p_d.grad is not None and p_g.grad is not None
        assert torch.isfinite(p_g.grad).all(), f"non-finite grad for {n_g}"
        assert torch.allclose(p_d.grad, p_g.grad, atol=1e-1, rtol=1e-1), f"grad mismatch for {n_g}"


def test_moe_grouped_mm_under_bf16_autocast_with_fp32_weights() -> None:
    if not hasattr(F, "grouped_mm"):
        pytest.skip("F.grouped_mm unavailable in this PyTorch build")

    torch.manual_seed(19)
    cfg = {
        "experts": 4,
        "top_k": 2,
        "expert": "swiglu",
        "expert_hidden": 32,
        "latent": 16,
        "dispatch": "grouped",
    }
    m_group = MoE(32, 64, cfg)  # FP32 master weights
    m_dense = MoE(32, 64, {**cfg, "dispatch": "dense"})
    m_dense.load_state_dict(m_group.state_dict())

    x_g = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    x_d = x_g.detach().clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y_g, _ = m_group.route(x_g)
        y_d, _ = m_dense.route(x_d)
    assert torch.allclose(y_g.float(), y_d.float(), atol=5e-2, rtol=5e-2)
    y_g.float().sum().backward()
    assert x_g.grad is not None and torch.isfinite(x_g.grad).all()
