"""Parity and bundle-integrity tests for Option C (4:1 GDN + NoPE) HF and Q4 WebGPU exports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from nothingup.kernel import export  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402


def _mini_option_c_spec() -> dict:
    """Miniature 10-layer Option C (2× 4:1 GDN neg-eigval + Global NoPE) with GQA, ValRes, Softplus Gate, SwiGLU."""
    layout = []
    for i in range(10):
        if (i + 1) % 5 == 0:
            layout.append({"mixer": "attention", "feed_forward": "swiglu", "positions": "nope", "head_dim": 32})
        else:
            layout.append(
                {
                    "mixer": "deltanet",
                    "feed_forward": "swiglu",
                    "deltanet": {"heads": 2, "head_dim": 32, "d_conv": 4, "allow_neg_eigval": True},
                }
            )
    return {
        "name": "test-option-c-mini",
        "model": {
            "vocab": 128,
            "width": 64,
            "layers": 10,
            "heads": 2,
            "kv_heads": 1,
            "head_dim": 32,
            "context": 256,
            "norm": "rmsnorm",
            "qk_norm": True,
            "positions": "nope",
            "feed_forward": "swiglu",
            "ffn_ratio": 2.5,
            "value_residual": True,
            "attn_gate": "softplus",
            "layout": layout,
        },
    }


def _build_native_torch(spec: dict) -> torch.nn.Module:
    m = spec["model"]
    return registry.build(
        m.get("family", "gpt"),
        m.get("preset", "100m"),
        int(m["vocab"]),
        int(m["context"]),
        m.get("positions", "nope"),
        backend="torch",
        kv_heads=int(m.get("kv_heads") or 0),
        layers=m.get("layers"),
        width=m.get("width"),
        heads=m.get("heads"),
        **registry.hull_switches(m),
    )


def test_export_hf_nothingup_gdn_exact_logit_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    spec = _mini_option_c_spec()
    native = _build_native_torch(spec)
    native.eval()
    # Non-zero gate_proj and vmix so both softplus gate and value residual are actively exercised
    with torch.no_grad():
        for b in native.layers:
            if b.attn is not None:
                if hasattr(b.attn, "gate_proj"):
                    b.attn.gate_proj.weight.normal_(0.0, 0.1)
                if hasattr(b.attn, "vmix"):
                    b.attn.vmix.fill_(0.35)

    weights = {k: v.detach().cpu().float().numpy() for k, v in native.state_dict().items()}
    out_dir = export.export_hf_nothingup_gdn(spec, weights, tmp_path / "hf_gdn", dtype="float32")
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "modeling_nothingup_gdn.py").is_file()
    assert (out_dir / "configuration_nothingup_gdn.py").is_file()
    assert (out_dir / "chat_template.jinja").is_file()

    # Load exported model using the standalone files
    from safetensors.torch import load_file

    from nothingup.kernel.hf_nothingup_gdn import NothingUpGDNConfig, NothingUpGDNForCausalLM

    cfg = NothingUpGDNConfig(**json.loads((out_dir / "config.json").read_text()))
    assert cfg.layer_types == [
        "linear_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ]
    assert cfg.allow_neg_eigval is True
    assert cfg.value_residual is True
    assert cfg.attn_gate == "softplus"
    assert cfg.positions == "nope"

    hf_model = NothingUpGDNForCausalLM(cfg)
    hf_model.load_state_dict(load_file(str(out_dir / "model.safetensors")), strict=True)
    hf_model.eval()

    ids = torch.tensor([[1, 17, 42, 99, 5, 63, 12, 88, 3]], dtype=torch.long)
    with torch.no_grad():
        native_logits = native(ids)
        hf_full = hf_model(ids, use_cache=False).logits

        # Also test cached prefill (first 6 tokens) + 3 autoregressive decode steps
        out0 = hf_model(ids[:, :6], use_cache=True)
        past = out0.past_key_values
        step_logits = [out0.logits]
        for t in range(6, ids.shape[1]):
            out_t = hf_model(ids[:, t : t + 1], past_key_values=past, use_cache=True)
            past = out_t.past_key_values
            step_logits.append(out_t.logits)
        hf_cached = torch.cat(step_logits, dim=1)

    max_diff_full = float((native_logits - hf_full).abs().max().item())
    max_diff_cached = float((native_logits - hf_cached).abs().max().item())
    assert max_diff_full < 1e-4, f"HF full prefill parity drift: {max_diff_full}"
    assert max_diff_cached < 1e-4, f"HF cached decode parity drift: {max_diff_cached}"


def test_export_webgpu_q4_packing_and_size(tmp_path: Path) -> None:
    torch.manual_seed(11)
    spec = _mini_option_c_spec()
    native = _build_native_torch(spec)
    weights = {k: v.detach().cpu().float().numpy() for k, v in native.state_dict().items()}

    # Direct pack/unpack accuracy check
    w = weights["layers.0.mlp.up.weight"]
    packed, scales = export.pack_q4_0(w, group_size=32)
    deq = export.unpack_q4_0(packed, scales, group_size=32)
    assert deq.shape == w.shape
    rel_err = float(np.linalg.norm(w - deq) / max(1e-8, float(np.linalg.norm(w))))
    assert rel_err < 0.12, f"Q4_0 relative reconstruction error too high: {rel_err}"

    # Full bundle export
    out_dir = export.export_webgpu_q4(spec, weights, tmp_path / "webgpu_q4", group_size=32)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    weights_bin = (out_dir / "weights.bin").read_bytes()

    assert manifest["format"] == "nothingup-gdn-q4-v1"
    assert len(weights_bin) == manifest["total_bytes"]
    assert manifest["tensors"]["tok.weight"]["dtype"] == "q4_0"
    assert manifest["tensors"]["layers.0.ln1.weight"]["dtype"] == "f32"
    assert manifest["tensors"]["layers.0.delta.A_log"]["dtype"] == "f32"

    # Q4 bundle must be < 35% of raw f32 parameter bytes (at 100M scale it's ~16%, mini has higher 1D overhead)
    f32_bytes = sum(arr.size * 4 for arr in weights.values())
    assert len(weights_bin) < 0.35 * f32_bytes, f"Expected strong compression: {len(weights_bin)} vs {f32_bytes}"


def test_both_exports_drop_training_only_mtp_heads(tmp_path: Path) -> None:
    """`gpt_torch_ext` names its MTP auxiliary heads `mtp_heads.*`; neither export may carry them."""
    torch.manual_seed(12)
    spec = _mini_option_c_spec()
    native = _build_native_torch(spec)
    weights = {k: v.detach().cpu().float().numpy() for k, v in native.state_dict().items()}
    weights["mtp_heads.0.w1.weight"] = np.zeros((8, 8), dtype=np.float32)
    weights["mtp.loss.weight"] = np.zeros((8, 8), dtype=np.float32)

    webgpu = export.export_webgpu_q4(spec, weights, tmp_path / "webgpu_q4", group_size=32)
    manifest = json.loads((webgpu / "manifest.json").read_text())
    assert not [k for k in manifest["tensors"] if k.startswith(("mtp.", "mtp_heads."))]

    hf = export.export_hf_nothingup_gdn(spec, weights, tmp_path / "hf_gdn", dtype="float32")
    from safetensors.numpy import load_file

    assert not [k for k in load_file(str(hf / "model.safetensors")) if k.startswith(("mtp.", "mtp_heads."))]
