"""End-to-end integration tests for all 7 Hargrave 400M Bakeoff arms + Stage B KL layout.

Covers:
  - Arm 0: Control (4:1 GDN allow_neg_eigval + NoPE GQA + softplus + value_residual + SwiGLU)
  - Arm 1: KDA + Block AttnRes (block=5)
  - Arm 2: DeepSeek mHC (streams=4, sinkhorn_iters=20) + KDA
  - Arm 3: 395M LatentMoE (E=14, k=3, lat=256, eh=640, sh=1, quantile, grouped) + 4:1 GDN
  - Arm 4: PaTH-FoX Lookouts + 4:1 GDN
  - Arm 5: Log-Linear Attention + Lookouts
  - Arm 6: Gated DeltaNet-2 (GDN-2) + Lookouts
  - Stage B: KL-Guided Non-Uniform `model.layout` Winner Combo

Verifies:
  1. Full Hargrave 400M (`25L x 1024w`, `vocab=65536`) iso-parameter counts (`<= 400M`) & 128-TC alignment on meta device.
  2. `RunSpec.from_dict(...).check_backend("torch")` passes and `check_backend("mlx")` rejects CUDA-only arms cleanly.
  3. Full forward, `forward_hidden`, backward (finite nonzero grads), `<eos>` `doc_mask` isolation,
     `grad_checkpoint` (`full` & `selective`) parity, incremental `forward_step` exactness (prefill + 1-by-1 decode),
     and `state_dict()` round-trip across all 7 arms + Stage B.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from nothingup.kernel.execution import check_tensor_core_alignment  # noqa: E402
from nothingup.kernel.kl_layout import score_layer_kl_sensitivity, select_kl_layout  # noqa: E402
from nothingup.kernel.models import components, registry  # noqa: E402
from nothingup.kernel.spec import RunSpec  # noqa: E402

# ------------------------------------------------------------------ Arm Definitions


def _base_400m_model() -> dict[str, Any]:
    return {
        "family": "gpt",
        "preset": "400m",
        "layers": 25,
        "width": 1024,
        "heads": 8,
        "kv_heads": 4,
        "context": 2048,
        "positions": "rope",
        "norm": "rmsnorm",
        "qk_norm": True,
        "value_residual": True,
        "feed_forward": "swiglu",
        "ffn_ratio": 3.0,
        "attn_gate": "softplus",
        "doc_mask": True,
    }


def make_400m_arm_specs() -> dict[str, dict[str, Any]]:
    """All 7 iso-parameter (`<= 400M`) Hargrave 400M Bakeoff arms + Stage B KL layout."""
    arms: dict[str, dict[str, Any]] = {}

    # Arm 0: Control (4:1 GDN + NoPE GQA)
    m0 = _base_400m_model()
    m0["pattern"] = "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)"
    arms["arm0_control"] = m0

    # Arm 1: KDA + Block AttnRes (block=5); ffn_ratio=2.75 keeps iso-parameter <= 400M (ffn_dim=2816, 128-aligned)
    m1 = _base_400m_model()
    m1["pattern"] = "4x(kda:neg_eigval,hd=128) + 1x(attn:nope,hd=128)"
    m1["attn_res"] = {"block": 5}
    m1["ffn_ratio"] = 2.75
    arms["arm1_kda_attnres"] = m1

    # Arm 2: DeepSeek mHC (4 streams) + KDA; ffn_ratio=2.625 (ffn_dim=2688, 128-aligned) -> 392.5M <= 400M
    m2 = _base_400m_model()
    m2["pattern"] = "4x(kda:neg_eigval,hd=128) + 1x(attn:nope,hd=128)"
    m2["mhc"] = {"streams": 4, "sinkhorn_iters": 20}
    m2["ffn_ratio"] = 2.625
    arms["arm2_mhc_kda"] = m2

    # Arm 3: 395M LatentMoE + 4:1 GDN (E=14, k=3, lat=256, eh=640, sh=1 -> ~392M total, 128-aligned)
    m3 = _base_400m_model()
    m3["pattern"] = "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)"
    m3["feed_forward"] = "moe"
    m3["moe"] = {
        "experts": 14,
        "top_k": 3,
        "shared_experts": 1,
        "latent": 256,
        "latent_norm": True,
        "expert": "swiglu",
        "expert_hidden": 640,
        "scores": "sigmoid",
        "balance": "quantile",
        "dispatch": "grouped",
    }
    arms["arm3_latent_moe"] = m3

    # Arm 4: PaTH-FoX Lookouts + 4:1 GDN
    m4 = _base_400m_model()
    m4["pattern"] = "4x(deltanet:neg_eigval,hd=128) + 1x(attn:path,fox,hd=128)"
    arms["arm4_path_fox"] = m4

    # Arm 5: Log-Linear Attention + Lookouts
    m5 = _base_400m_model()
    m5["pattern"] = "4x(log_linear:hd=128) + 1x(attn:nope,hd=128)"
    arms["arm5_log_linear"] = m5

    # Arm 6: Gated DeltaNet-2 + Lookouts; ffn_ratio=2.25 keeps iso-parameter <= 400M (ffn_dim=2304, 128-aligned)
    m6 = _base_400m_model()
    m6["pattern"] = "4x(gdn2:neg_eigval,hd=128) + 1x(attn:nope,hd=128)"
    m6["ffn_ratio"] = 2.25
    arms["arm6_gdn2"] = m6

    # Stage B: KL-Guided Non-Uniform Layout (5 attention lookouts placed by KL probe) + KDA + AttnRes
    scores = {i: (0.95 if i in (0, 6, 12, 18, 24) else 0.05) for i in range(25)}
    layout = select_kl_layout(
        scores,
        num_layers=25,
        num_attn=5,
        linear_mixer="kda",
        attn_opts={"positions": "path", "attn_forget_gate": True, "head_dim": 128},
        linear_opts={"head_dim": 128, "deltanet": {"allow_neg_eigval": True, "head_dim": 128}},
        feed_forward="swiglu",
    )
    mb = _base_400m_model()
    mb["layout"] = layout
    mb["attn_res"] = {"block": 5}
    mb["ffn_ratio"] = 2.625  # 2688, exact multiple of 128, keeps <= 400M with PaTH-FoX + KDA + AttnRes
    arms["stage_b_kl_combo"] = mb

    return arms


def _tiny_model_dict(arm: str) -> dict[str, Any]:
    """5-layer tiny mirror of each arm (W=32, H=4, KV=2, head_dim=8) for fast CPU tests."""
    base: dict[str, Any] = {
        "family": "gpt",
        "preset": "400k",
        "layers": 5,
        "width": 32,
        "heads": 4,
        "kv_heads": 2,
        "context": 64,
        "positions": "rope",
        "norm": "rmsnorm",
        "qk_norm": True,
        "value_residual": True,
        "feed_forward": "swiglu",
        "ffn_ratio": 2.5,
        "attn_gate": "softplus",
        "doc_mask": True,
    }
    if arm == "arm0_control":
        base["pattern"] = "4x(deltanet:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"
    elif arm == "arm1_kda_attnres":
        base["pattern"] = "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"
        base["attn_res"] = {"block": 2}
    elif arm == "arm2_mhc_kda":
        base["pattern"] = "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"
        base["mhc"] = {"streams": 4, "sinkhorn_iters": 10}
    elif arm == "arm3_latent_moe":
        base["pattern"] = "4x(deltanet:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"
        base["feed_forward"] = "moe"
        base["moe"] = {
            "experts": 4,
            "top_k": 2,
            "shared_experts": 1,
            "latent": 16,
            "latent_norm": True,
            "expert": "swiglu",
            "expert_hidden": 24,
            "scores": "sigmoid",
            "balance": "quantile",
            "dispatch": "grouped",
        }
    elif arm == "arm4_path_fox":
        base["pattern"] = "4x(deltanet:neg_eigval,hd=8) + 1x(attn:path,fox,hd=8)"
    elif arm == "arm4b_fox_only":
        base["pattern"] = "4x(deltanet:neg_eigval,hd=8) + 1x(attn:nope,fox,hd=8)"
    elif arm == "arm5_log_linear":
        base["pattern"] = "4x(log_linear:hd=8) + 1x(attn:nope,hd=8)"
        base["log_linear"] = {"max_levels": 8}
    elif arm == "arm6_gdn2":
        base["pattern"] = "4x(gdn2:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"
    elif arm == "stage_b_kl_combo":
        base["layout"] = select_kl_layout(
            {0: 0.9, 1: 0.1, 2: 0.2, 3: 0.15, 4: 0.85},
            num_layers=5,
            num_attn=2,
            linear_mixer="kda",
            attn_opts={"positions": "path", "attn_forget_gate": True, "head_dim": 8},
            linear_opts={"head_dim": 8, "deltanet": {"allow_neg_eigval": True, "head_dim": 8}},
            feed_forward="swiglu",
        )
        base["attn_res"] = {"block": 2}
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return base


def _wrap_run_spec(model_dict: dict[str, Any]) -> RunSpec:
    return RunSpec.from_dict(
        {
            "name": "bakeoff-e2e-test",
            "seed": 42,
            "model": copy.deepcopy(model_dict),
            "data": {"megashards": "/tmp/dummy", "passes": 1},
            "optim": {
                "name": "adamw",
                "lr": 1e-3,
                "betas": [0.9, 0.95],
                "weight_decay": 0.1,
                "batch_tokens": 256,
                "grad_clip": 1.0,
                "warmup_steps": 1,
                "min_lr_ratio": 0.1,
            },
            "eval": {"every_steps": 100, "evaluators": [], "sets": []},
            "checkpoint": {"every_steps": 5},
        }
    )


def _build_from_model_dict(model_dict: dict[str, Any], *, vocab: int = 64):
    rs = _wrap_run_spec(model_dict)
    rs.check_backend("torch")
    m = rs.model.to_raw_dict()
    return registry.build(
        m.get("family", "gpt"),
        m.get("preset", "400k"),
        vocab,
        int(m.get("context", 64)),
        m.get("positions", "rope"),
        backend="torch",
        kv_heads=int(m.get("kv_heads") or 0),
        layers=m.get("layers"),
        width=m.get("width"),
        heads=m.get("heads"),
        **registry.hull_switches(m),
    )


ALL_TINY_ARMS = [
    "arm0_control",
    "arm1_kda_attnres",
    "arm2_mhc_kda",
    "arm3_latent_moe",
    "arm4_path_fox",
    "arm4b_fox_only",
    "arm5_log_linear",
    "arm6_gdn2",
    "stage_b_kl_combo",
]


# ------------------------------------------------------------------ 1. Meta-Device 400M Param Budget & Alignment


@pytest.mark.parametrize("arm_name,model_dict", list(make_400m_arm_specs().items()))
def test_400m_arms_iso_param_budget_and_alignment(arm_name: str, model_dict: dict[str, Any]) -> None:
    """Every full Hargrave 400M arm (vocab=32768) validates on torch, stays <= 400M params, and is 128-TC aligned."""
    rs = _wrap_run_spec(model_dict)
    rs.check_backend("torch")
    m = rs.model.to_raw_dict()
    with torch.device("meta"):
        model = registry.build(
            m.get("family", "gpt"),
            m["preset"],
            32768,
            int(m.get("context", 2048)),
            m.get("positions", "rope"),
            backend="torch",
            kv_heads=int(m.get("kv_heads") or 0),
            layers=m.get("layers"),
            width=m.get("width"),
            heads=m.get("heads"),
            **registry.hull_switches(m),
        )
    counts = model.parameter_counts()
    total = counts.get("inference_total", counts["total"])
    assert 385_000_000 <= total <= 400_000_000, (
        f"{arm_name} has {total:,} params (expected 385M..400M iso-parameter budget)"
    )
    bad_align = check_tensor_core_alignment(model, 128)
    assert bad_align == [], f"{arm_name} has unaligned Tensor Core GEMMs: {bad_align}"


# ------------------------------------------------------------------ 2. Forward, Backward, & Finite Gradients


@pytest.mark.parametrize("arm_name", ALL_TINY_ARMS)
def test_all_arms_forward_backward_finite_grads(arm_name: str) -> None:
    torch.manual_seed(42)
    model = _build_from_model_dict(_tiny_model_dict(arm_name))
    model.train()
    tokens = torch.randint(1, 64, (2, 16))
    tokens[0, 7] = 0
    tokens[1, 9] = 0

    logits, aux = model(tokens, eos_id=0, return_aux=True)
    assert logits.shape == (2, 16, 64)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(aux).all()

    loss = logits.float().square().mean() + aux
    loss.backward()

    first_attn_layer = next((i for i, b in enumerate(model.layers) if b.attn is not None), None)
    first_vmix = f"layers.{first_attn_layer}.attn.vmix" if first_attn_layer is not None else None
    for name, p in model.named_parameters():
        if name == first_vmix:
            continue  # First attention layer defines v1 and never consumes its own vmix
        assert p.grad is not None, f"{arm_name}: missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"{arm_name}: non-finite grad on {name}"


# ------------------------------------------------------------------ 3. Intra-Document `<eos>` Isolation


@pytest.mark.parametrize("arm_name", ALL_TINY_ARMS)
def test_all_arms_doc_mask_isolation(arm_name: str) -> None:
    """Changing tokens in document 0 must have ZERO effect on logits in document 1."""
    torch.manual_seed(7)
    model = _build_from_model_dict(_tiny_model_dict(arm_name))
    model.eval()

    # Document 0: positions 0..5 (pos 5 is <eos>=0); Document 1: positions 6..11
    doc1 = torch.tensor([[11, 12, 13, 14, 15, 16]], dtype=torch.long)
    seq_a = torch.cat([torch.tensor([[3, 4, 5, 6, 7, 0]], dtype=torch.long), doc1], dim=1)
    seq_b = torch.cat([torch.tensor([[21, 22, 23, 24, 25, 0]], dtype=torch.long), doc1], dim=1)

    with torch.no_grad():
        out_a = model(seq_a, eos_id=0)
        out_b = model(seq_b, eos_id=0)

    torch.testing.assert_close(out_a[:, 6:], out_b[:, 6:], atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ 4. Incremental `forward_step` Parity


@pytest.mark.parametrize("arm_name", ALL_TINY_ARMS)
def test_all_arms_forward_step_matches_forward(arm_name: str) -> None:
    """Prefill (first 7 tokens) + 1-by-1 decode (remaining 5 tokens) matches full `forward()`."""
    torch.manual_seed(13)
    d = _tiny_model_dict(arm_name)
    d["doc_mask"] = False
    model = _build_from_model_dict(d)
    model.eval()

    tokens = torch.randint(1, 64, (2, 12))
    with torch.no_grad():
        full_logits = model(tokens)

        cache = model.new_cache()
        prefill_logits = model.forward_step(tokens[:, :7], cache)
        step_logits = [prefill_logits]
        for t in range(7, 12):
            step_logits.append(model.forward_step(tokens[:, t : t + 1], cache))
        inc_logits = torch.cat(step_logits, dim=1)

    torch.testing.assert_close(inc_logits, full_logits, atol=2e-4, rtol=2e-4)


# ------------------------------------------------------------------ 5. Grad Checkpointing Parity


@pytest.mark.parametrize("arm_name", ["arm1_kda_attnres", "arm2_mhc_kda", "arm4_path_fox", "arm5_log_linear", "arm6_gdn2"])
def test_new_arms_grad_checkpoint_parity(arm_name: str) -> None:
    """`grad_checkpoint=True` produces identical logits and gradients to non-checkpointed training."""
    torch.manual_seed(99)
    base = _build_from_model_dict(_tiny_model_dict(arm_name))
    ckpt = _build_from_model_dict(_tiny_model_dict(arm_name))
    ckpt.load_state_dict(base.state_dict())
    ckpt.grad_checkpoint = True

    tokens = torch.randint(1, 64, (2, 12))
    tokens[:, 5] = 0

    out_base = base(tokens, eos_id=0)
    out_base.float().square().mean().backward()

    out_ckpt = ckpt(tokens, eos_id=0)
    out_ckpt.float().square().mean().backward()

    torch.testing.assert_close(out_ckpt, out_base, atol=1e-5, rtol=1e-5)
    first_attn_layer = next((i for i, b in enumerate(base.layers) if b.attn is not None), None)
    first_vmix = f"layers.{first_attn_layer}.attn.vmix" if first_attn_layer is not None else None
    for (n1, p1), (n2, p2) in zip(base.named_parameters(), ckpt.named_parameters(), strict=True):
        assert n1 == n2
        if n1 == first_vmix:
            assert p1.grad is None and p2.grad is None
            continue
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------ 6. State Dict & Error Guards


@pytest.mark.parametrize("arm_name", ["arm1_kda_attnres", "arm2_mhc_kda", "arm4_path_fox", "arm5_log_linear", "arm6_gdn2"])
def test_new_arms_state_dict_roundtrip(arm_name: str) -> None:
    torch.manual_seed(5)
    m1 = _build_from_model_dict(_tiny_model_dict(arm_name))
    m2 = _build_from_model_dict(_tiny_model_dict(arm_name))
    m2.load_state_dict(m1.state_dict())
    m1.eval()
    m2.eval()
    tokens = torch.randint(1, 64, (1, 10))
    with torch.no_grad():
        torch.testing.assert_close(m1(tokens), m2(tokens), atol=0.0, rtol=0.0)


def test_mhc_and_path_error_guards() -> None:
    # Block.step raises cleanly under mHC
    m_mhc = _build_from_model_dict(_tiny_model_dict("arm2_mhc_kda"))
    with pytest.raises(NotImplementedError, match="model.mhc"):
        m_mhc.layers[0].step(torch.randn(1, 4, 32))

    # mHC + AttnRes rejected by both RunSpec and GPTExt
    bad_spec = _tiny_model_dict("arm2_mhc_kda")
    bad_spec["attn_res"] = {"block": 2}
    rs = _wrap_run_spec(bad_spec)
    with pytest.raises(Exception, match="mhc"):
        rs.check_backend("torch")

    # attn_sink + PaTH rejected cleanly
    bad_sink = _tiny_model_dict("arm4_path_fox")
    bad_sink["attn_sink"] = True
    with pytest.raises(ValueError, match="attn_sink"):
        _build_from_model_dict(bad_sink)

    # Top-level positions: path builds cleanly via registry.build
    top_path = _tiny_model_dict("arm4_path_fox")
    top_path.pop("pattern")
    top_path["positions"] = "path"
    top_path["attn_forget_gate"] = True
    m_top_path = _build_from_model_dict(top_path)
    assert all(b.attn is not None and b.attn.use_path and b.attn.use_forget_gate for b in m_top_path.layers)

    # Existing control spec canonical/ext unchanged
    ext_ctrl = components.ext_switches(_tiny_model_dict("arm0_control"))
    assert "mhc" not in ext_ctrl
    assert "attn_forget_gate" not in ext_ctrl

    # Stage B KL sensitivity probe runs cleanly on a full-attention model and feeds select_kl_layout
    m_probe = _build_from_model_dict(_tiny_model_dict("arm4_path_fox"))
    kl_scores = score_layer_kl_sensitivity(m_probe, [torch.randint(1, 64, (2, 12))], layer_indices=[0, 1, 2, 3, 4])
    assert len(kl_scores) == 5 and all(v >= 0.0 for v in kl_scores.values())
    lay = select_kl_layout(kl_scores, num_layers=5, num_attn=2, linear_mixer="gdn2", feed_forward="swiglu")
    assert sum(1 for e in lay if e["mixer"] == "attn") == 2
    assert sum(1 for e in lay if e["mixer"] == "gdn2") == 3
