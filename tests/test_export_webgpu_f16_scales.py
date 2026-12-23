"""Unit tests for f16-scale and mixed per-tensor group_size WebGPU Q4 exports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nothingup.kernel import export  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402


def _mini_option_c_spec() -> dict:
    """Miniature 10-layer Option C (2x 4:1 GDN neg-eigval + Global NoPE) with GQA, ValRes, Softplus Gate, SwiGLU."""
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
        "name": "test-option-c-f16-scales",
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


def _mini_weights(seed: int = 19) -> tuple[dict, dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    spec = _mini_option_c_spec()
    m = spec["model"]
    native = registry.build(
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
    weights = {k: v.detach().cpu().float().numpy() for k, v in native.state_dict().items()}
    return spec, weights


@pytest.mark.parametrize("group_size", [8, 32])
def test_f16_scales_halve_scales_bytes_and_align(tmp_path: Path, group_size: int) -> None:
    spec, weights = _mini_weights()
    out_f32 = export.export_webgpu_q4(spec, weights, tmp_path / f"f32_g{group_size}", group_size=group_size)
    out_f16 = export.export_webgpu_q4(
        spec,
        weights,
        tmp_path / f"f16_g{group_size}",
        group_size=group_size,
        scale_dtype="f16",
    )

    m32 = json.loads((out_f32 / "manifest.json").read_text())
    m16 = json.loads((out_f16 / "manifest.json").read_text())
    b32 = (out_f32 / "weights.bin").read_bytes()
    b16 = (out_f16 / "weights.bin").read_bytes()

    assert m32["scales_dtype"] == "f32"
    assert m16["scales_dtype"] == "f16"
    assert len(b32) == m32["total_bytes"]
    assert len(b16) == m16["total_bytes"]
    assert len(b16) < len(b32)

    q4_count = 0
    for name, e32 in m32["tensors"].items():
        e16 = m16["tensors"][name]
        assert e16["offset"] % 16 == 0
        if e32["dtype"] == "q4_0":
            q4_count += 1
            assert e32["scales_dtype"] == "f32"
            assert e16["scales_dtype"] == "f16"
            assert e16["scales_offset"] % 16 == 0
            assert e16["bytes"] == e32["bytes"]
            assert e16["scales_bytes"] * 2 == e32["scales_bytes"]

            # Verify packed bytes match and f16 vs f32 dequantised matrix agrees within < 1e-3
            p32 = np.frombuffer(b32, dtype="<u4", count=e32["bytes"] // 4, offset=e32["offset"]).reshape(
                e32["shape"][0], e32["shape"][1] // 8
            )
            p16 = np.frombuffer(b16, dtype="<u4", count=e16["bytes"] // 4, offset=e16["offset"]).reshape(
                e16["shape"][0], e16["shape"][1] // 8
            )
            assert np.array_equal(p32, p16)

            s32 = np.frombuffer(b32, dtype="<f4", count=e32["scales_bytes"] // 4, offset=e32["scales_offset"]).reshape(
                e32["shape"][0], e32["shape"][1] // group_size
            )
            s16 = np.frombuffer(b16, dtype="<f2", count=e16["scales_bytes"] // 2, offset=e16["scales_offset"]).reshape(
                e16["shape"][0], e16["shape"][1] // group_size
            )
            d32 = export.unpack_q4_0(p32, s32, group_size=group_size)
            d16 = export.unpack_q4_0(p16, s16, group_size=group_size)
            max_abs_diff = float(np.abs(d32 - d16).max())
            assert max_abs_diff < 1e-3, f"{name} (g={group_size}): max_abs_diff={max_abs_diff}"

    assert q4_count > 0


def test_per_tensor_group_size_overrides(tmp_path: Path) -> None:
    spec, weights = _mini_weights(seed=23)
    overrides = {
        "tok.weight": 32,
        "layers.0.": 8,
        "layers.1.": 32,
        r"^layers\.4\.attn\.": 16,
    }
    out_dir = export.export_webgpu_q4(
        spec,
        weights,
        tmp_path / "mixed",
        group_size=64,
        scale_dtype="f16",
        group_size_overrides=overrides,
    )
    manifest = json.loads((out_dir / "manifest.json").read_text())
    blob = (out_dir / "weights.bin").read_bytes()

    assert manifest["group_size"] == 64
    assert manifest["scales_dtype"] == "f16"
    assert manifest["tensors"]["tok.weight"]["group_size"] == 32
    assert manifest["tensors"]["layers.0.mlp.up.weight"]["group_size"] == 8
    assert manifest["tensors"]["layers.0.delta.qkv.weight"]["group_size"] == 8
    assert manifest["tensors"]["layers.1.mlp.up.weight"]["group_size"] == 32
    assert manifest["tensors"]["layers.4.attn.q_proj.weight"]["group_size"] == 16
    assert manifest["tensors"]["layers.4.mlp.up.weight"]["group_size"] == 64
    assert manifest["tensors"]["layers.2.mlp.up.weight"]["group_size"] == 64

    for name in ("tok.weight", "layers.0.mlp.up.weight", "layers.1.mlp.up.weight", "layers.4.attn.q_proj.weight"):
        entry = manifest["tensors"][name]
        rows, cols = entry["shape"]
        gs = entry["group_size"]
        assert entry["scales_dtype"] == "f16"
        assert entry["scales_bytes"] == 2 * rows * (cols // gs)
        packed = np.frombuffer(blob, dtype="<u4", count=entry["bytes"] // 4, offset=entry["offset"]).reshape(
            rows, cols // 8
        )
        scales = np.frombuffer(blob, dtype="<f2", count=entry["scales_bytes"] // 2, offset=entry["scales_offset"]).reshape(
            rows, cols // gs
        )
        deq = export.unpack_q4_0(packed, scales, group_size=gs)
        assert deq.shape == (rows, cols)


def test_pack_and_unpack_q4_0_f16_direct() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.05, size=(64, 128)).astype(np.float32)
    p32, s32 = export.pack_q4_0(w, group_size=16, scale_dtype="f32")
    p16, s16 = export.pack_q4_0(w, group_size=16, scale_dtype="f16")
    assert s32.dtype == np.float32
    assert s16.dtype == np.float16
    assert np.array_equal(p32, p16)
    diff = float(np.abs(export.unpack_q4_0(p32, s32, group_size=16) - export.unpack_q4_0(p16, s16, group_size=16)).max())
    assert diff < 1e-3


def test_export_webgpu_q4_rejects_invalid_scale_dtype(tmp_path: Path) -> None:
    spec, weights = _mini_weights()
    with pytest.raises(ValueError, match="scale_dtype"):
        export.export_webgpu_q4(spec, weights, tmp_path / "bad", scale_dtype="bf16")
    with pytest.raises(ValueError, match="scale_dtype"):
        export.pack_q4_0(weights["tok.weight"], group_size=32, scale_dtype="int8")
