"""Unit and hull-compatibility tests for simulated WebGPU INT4-g64 quantization drop evaluator."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_int4_quant_drop.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_int4_quant_drop", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fake_quantize_int4_groupwise_symmetry_and_padding() -> None:
    torch = pytest.importorskip("torch")
    mod = _load_mod()
    torch.manual_seed(7)
    w = torch.randn(16, 100)  # non-multiple of 64 to exercise padding path
    q = mod.fake_quantize_int4_groupwise(w, group_size=64)
    assert q.shape == w.shape
    assert torch.isfinite(q).all()
    rel_err = float(torch.linalg.norm(w - q) / torch.linalg.norm(w))
    assert 0.01 < rel_err < 0.25


def test_eval_int4_quant_drop_across_hargrave_hulls() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models import registry

    mod = _load_mod()

    class _ByteTok:
        eos_id = 0

        def encode(self, s: str) -> list[int]:
            return [max(1, b % 63) for b in s.encode("utf-8")[:64]] or [1]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(65 + (int(i) % 26)) for i in ids)

    for switches in (
        {"pattern": "4x(deltanet:neg_eigval,hd=8) + 1x(attn:nope,hd=8)"},
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "mhc": {"streams": 4, "sinkhorn_iters": 8}},
        {"pattern": "4x(gdn2:hd=8) + 1x(attn:nope,hd=8)"},
    ):
        torch.manual_seed(13)
        model = registry.build(
            "gpt",
            "400k",
            64,
            128,
            "nope",
            backend="torch",
            kv_heads=2,
            layers=5,
            width=32,
            heads=4,
            feed_forward="swiglu",
            norm="rmsnorm",
            **switches,
        )
        rep = mod.evaluate_int4_quant_drop(model, _ByteTok(), group_size=16, max_ctx=128)
        assert rep["quant_stats"]["quantized_tensors"] > 0
        assert rep["quant_stats"]["quantized_fraction"] > 0.2
        assert "mean" in rep["fp_bpb"] and "mean" in rep["int4_g64_bpb"]
        assert "mcp_json" in rep["delta_bpb_q4"]
        assert 0.0 <= rep["mcp_decision_agreement"] <= 1.0
