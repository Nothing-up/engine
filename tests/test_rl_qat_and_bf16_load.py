"""Unit tests for RL phase-level QAT resolution and BF16 safetensors loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from nothingup.kernel import quant_train, rl_runner, step_torch  # noqa: E402


class _MinimalQATModel(nn.Module):
    def __init__(self, vocab: int = 16, width: int = 64) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList([nn.Linear(width, width, bias=False)])


def test_effective_rl_qat_cfg_phase_override_and_start_qat() -> None:
    spec = {
        "optim": {"qat": {"bits": 4, "embeddings": True, "group_size": 64}},
        "phases": [{"qat": {"bits": 4, "embeddings": False, "group_size": 64, "start_frac": 0.0}}],
    }
    resolved = rl_runner._effective_rl_qat_cfg(spec)
    assert resolved == {"bits": 4, "embeddings": False, "group_size": 64, "start_frac": 0.0}

    model = _MinimalQATModel()
    logs: list[str] = []
    step_torch.start_qat(model, resolved, 0, logs.append)

    state = quant_train.qat_state(model)
    assert state["enabled"] is True
    assert state["bits"] == 4
    assert state["group_size"] == 64
    assert state["embeddings"] is False
    assert state["embeddings_rounded"] is False
    assert state["missing"] == []
    assert any("Linear layers" in line for line in logs)


def test_effective_rl_qat_cfg_phase_false_and_none_disable_qat() -> None:
    optim_qat = {"bits": 4, "embeddings": True, "group_size": 64}

    spec_false = {"optim": {"qat": optim_qat}, "phases": [{"qat": False}]}
    assert rl_runner._effective_rl_qat_cfg(spec_false) is False

    spec_none = {"optim": {"qat": optim_qat}, "phases": [{"qat": None}]}
    assert rl_runner._effective_rl_qat_cfg(spec_none) is None


def test_effective_rl_qat_cfg_fallback_without_phases_or_key() -> None:
    optim_qat = {"bits": 4, "embeddings": True, "group_size": 64}

    assert rl_runner._effective_rl_qat_cfg({"optim": {"qat": optim_qat}}) == optim_qat
    assert rl_runner._effective_rl_qat_cfg({"optim": {"qat": optim_qat}, "phases": []}) == optim_qat
    assert rl_runner._effective_rl_qat_cfg({"optim": {"qat": optim_qat}, "phases": [{"schedule": "cosine"}]}) == optim_qat
    assert rl_runner._effective_rl_qat_cfg({"optim": {}}) is None
    assert rl_runner._effective_rl_qat_cfg({}) is None


def test_load_flat_and_load_master_support_bfloat16_and_fp32(tmp_path: Path) -> None:
    torch.manual_seed(0)
    bf16_w = torch.randn(8, 16, dtype=torch.bfloat16)
    bf16_b = torch.randn(8, dtype=torch.float32)
    bf16_dir = tmp_path / "bf16_ckpt"
    bf16_dir.mkdir()
    bf16_path = bf16_dir / "model.safetensors"
    save_file({"weight": bf16_w, "bias": bf16_b}, str(bf16_path))

    flat_bf16 = step_torch.load_flat(bf16_path)
    assert set(flat_bf16.keys()) == {"weight", "bias"}
    assert flat_bf16["weight"].shape == (8, 16)
    assert flat_bf16["weight"].dtype == np.float32
    assert np.isfinite(flat_bf16["weight"]).all()
    assert np.array_equal(flat_bf16["weight"], bf16_w.float().numpy())
    assert flat_bf16["bias"].shape == (8,)
    assert flat_bf16["bias"].dtype == np.float32
    assert np.isfinite(flat_bf16["bias"]).all()
    assert np.array_equal(flat_bf16["bias"], bf16_b.numpy())

    master_bf16 = step_torch.load_master(bf16_dir, dev=torch.device("cpu"))
    assert master_bf16["weight"].dtype == torch.float32
    assert master_bf16["weight"].shape == (8, 16)
    assert torch.isfinite(master_bf16["weight"]).all()
    assert torch.equal(master_bf16["weight"], bf16_w.float())

    fp32_w = torch.randn(4, 12, dtype=torch.float32)
    fp32_i = torch.arange(4, dtype=torch.int64)
    fp32_dir = tmp_path / "fp32_ckpt"
    fp32_dir.mkdir()
    fp32_path = fp32_dir / "model.safetensors"
    save_file({"weight": fp32_w, "idx": fp32_i}, str(fp32_path))

    flat_fp32 = step_torch.load_flat(fp32_path)
    assert set(flat_fp32.keys()) == {"weight", "idx"}
    assert flat_fp32["weight"].shape == (4, 12)
    assert flat_fp32["weight"].dtype == np.float32
    assert np.isfinite(flat_fp32["weight"]).all()
    assert np.array_equal(flat_fp32["weight"], fp32_w.numpy())
    assert flat_fp32["idx"].shape == (4,)
    assert flat_fp32["idx"].dtype == np.int64
    assert np.array_equal(flat_fp32["idx"], fp32_i.numpy())

    master_fp32 = step_torch.load_master(fp32_dir, dev=torch.device("cpu"))
    assert master_fp32["weight"].dtype == torch.float32
    assert master_fp32["weight"].shape == (4, 12)
    assert torch.isfinite(master_fp32["weight"]).all()
    assert torch.equal(master_fp32["weight"], fp32_w)
