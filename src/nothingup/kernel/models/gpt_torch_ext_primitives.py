"""Shared primitives for `gpt_torch_ext`: kernel selectors, norms, FFN, and `KeepsState`."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch import LayerNorm

# Optional Triton kernels on CUDA (26 November). They were used whenever their package happened to be installed; now
# only the ones NOTHINGUP_KERNELS names ("mamba", "delta"), which the charter sets on a box only after `nothingup.kernel_check`
# has held the kernel to this file's own PyTorch path there (the same sums, no worse against a float64 reference, and
# faster). Without it every layer runs the PyTorch path below, as every voyage before this date did. `mamba_ssm` was
# never installed on a box and is no longer read: Mamba-2's scan is fla-core's simple GLA (the `mamba` group).


def kernels() -> frozenset[str]:
    import os

    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        return frozenset(k.strip() for k in raw.split(",") if k.strip())
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    if prof is None:
        return frozenset()
    active: set[str] = set()
    if prof.selected_kernels.get("ssm_scan") == "fla_simple_gla":
        active.add("mamba")
    if prof.selected_kernels.get("delta_rule") == "fla_gated_delta_rule":
        active.add("delta")
    return frozenset(active)


def fla_simple_gla():
    """fla-core's chunked simple-GLA kernel (Triton, MIT), or None when it is not installed or cannot load."""
    try:
        from fla.ops.simple_gla import chunk_simple_gla  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - no fla, or no triton (this Mac)
        return None
    return chunk_simple_gla


def fla_delta_rule():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    return chunk_gated_delta_rule


def softplus_gate(x: torch.Tensor) -> torch.Tensor:
    """softplus with beta = ln 2: log_2(1 + 2^x), 1 at x = 0 (identity gate at init). Matches gpt_ext."""
    return torch.log1p(torch.exp(x.float() * math.log(2.0))) / math.log(2.0)


EPS = 1e-5


class RMSNorm(nn.Module):
    """MLX's nn.RMSNorm(width) with fp32 variance accumulation (uses PyTorch fused F.rms_norm when available)."""

    def __init__(self, dim: int, eps: float = EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def norm_of(cfg) -> nn.Module:
    return RMSNorm(cfg.width) if getattr(cfg, "norm", "layernorm") == "rmsnorm" else LayerNorm(cfg.width)


def ffn_hidden(width: int, kind: str, ratio: float | None) -> int:
    """gpt_ext.ffn_hidden, to the same number: a ratio of the width, else 8/3 for gated kinds and 4 elsewhere."""
    if ratio:
        return max(1, int(round(ratio * width)))
    return int(round(8 * width / 3)) if kind in ("swiglu", "geglu") else 4 * width


class FFN(nn.Module):
    """gelu and relu2 (two matrices); swiglu and geglu (three, gated)."""

    def __init__(self, width: int, kind: str, hidden: int):
        super().__init__()
        self.kind = kind
        if kind in ("swiglu", "geglu"):
            self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        if self.kind == "geglu":
            return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))
        if self.kind == "relu2":
            return self.down(F.relu(self.up(x)).square())
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class KeepsState(nn.Module):
    """A module with training state that is not a weight (3 December 2026, docs/specs/cuda-architecture-methods-plan).

    The state is a persistent buffer named in `STATE`: a routing bias, say, that a rule sets after each step rather than
    a gradient. Being a buffer, it is outside `named_parameters()`, so the optimiser, Muon, ZeRO-1, gradient overlap,
    EMA and growth never see it (a frozen parameter would still have been decayed: the loop hands every parameter
    without a gradient a zero one, and AdamW's weight decay moves it). It is kept in float32 whatever the model is cast
    to, since a bf16 copy would round away the small steps such a rule takes. `GPTExt.state_tensors()` names it for
    checkpoints, `step_torch.set_weights` loads it, and the loop calls `update_state` after each optimiser step."""

    STATE: tuple[str, ...] = ()
    FLOAT32: tuple[str, ...] = ()  # unsaved buffers kept float32 too (running counts: bf16 holds integers only to 256)

    def _apply(self, fn, recurse=True):
        keep = {
            n: cast(torch.Tensor, self._buffers[n]) for n in self.STATE + self.FLOAT32 if self._buffers.get(n) is not None
        }
        super()._apply(fn, recurse)
        for n, old in keep.items():
            # the moved buffer says where the module went; the values are the float32 ones from before the cast
            self._buffers[n] = old.to(device=cast(torch.Tensor, self._buffers[n]).device, dtype=torch.float32)
        return self

    def update_state(self, reduce=None) -> None:
        """After an optimiser step, in training only. `reduce(t, op="mean")` reduces a tensor over the cards by mean,
        sum, min or max (None on one card)."""


