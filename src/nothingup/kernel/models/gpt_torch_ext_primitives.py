"""Shared primitives for `gpt_torch_ext`: kernel selectors, norms, FFN, and `KeepsState`."""

from __future__ import annotations

import math
import os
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


_FLA_SIMPLE_GLA_CACHE: object = None
_FLA_SIMPLE_GLA_PROBED: bool = False
_FLA_DELTA_RULE_CACHE: object = None
_FLA_DELTA_RULE_PROBED: bool = False


def fla_simple_gla():
    """fla-core's chunked simple-GLA kernel (Triton, MIT), or None when it is not installed or cannot load."""
    global _FLA_SIMPLE_GLA_CACHE, _FLA_SIMPLE_GLA_PROBED
    if not _FLA_SIMPLE_GLA_PROBED:
        try:
            from fla.ops.simple_gla import chunk_simple_gla  # type: ignore[import-not-found]

            _FLA_SIMPLE_GLA_CACHE = chunk_simple_gla
        except Exception:  # noqa: BLE001 - no fla, or no triton (this Mac)
            _FLA_SIMPLE_GLA_CACHE = None
        _FLA_SIMPLE_GLA_PROBED = True
    return _FLA_SIMPLE_GLA_CACHE


def fla_delta_rule():
    global _FLA_DELTA_RULE_CACHE, _FLA_DELTA_RULE_PROBED
    if not _FLA_DELTA_RULE_PROBED:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore[import-not-found]

            _FLA_DELTA_RULE_CACHE = chunk_gated_delta_rule
        except Exception:  # noqa: BLE001
            _FLA_DELTA_RULE_CACHE = None
        _FLA_DELTA_RULE_PROBED = True
    return _FLA_DELTA_RULE_CACHE


def softplus_gate(x: torch.Tensor) -> torch.Tensor:
    """softplus with beta = ln 2: log_2(1 + 2^x), 1 at x = 0 (identity gate at init). Matches gpt_ext."""
    return torch.log1p(torch.exp(x.float() * math.log(2.0))) / math.log(2.0)


EPS = 1e-5


_UNSET = object()
_LIGER_RMS_NORM_CACHE: object = _UNSET


def _liger_rms_norm_fn():
    """Cached `liger_kernel.transformers.functional.liger_rms_norm`, or None when unavailable."""
    global _LIGER_RMS_NORM_CACHE
    if _LIGER_RMS_NORM_CACHE is _UNSET:
        try:
            from liger_kernel.transformers.functional import liger_rms_norm  # type: ignore[import-not-found]

            _LIGER_RMS_NORM_CACHE = liger_rms_norm
        except Exception:  # noqa: BLE001 - liger_kernel not installed
            _LIGER_RMS_NORM_CACHE = None
    return _LIGER_RMS_NORM_CACHE


def _want_liger_rmsnorm() -> bool:
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    return prof is not None and prof.selected_kernels.get("fused_norm") == "liger_rmsnorm"


def fused_projections_wanted() -> bool:
    """Whether multi-linear projection fusion is enabled via `NOTHINGUP_FUSED_PROJ` or active `ExecutionProfile`."""
    raw = os.environ.get("NOTHINGUP_FUSED_PROJ")
    if raw is not None and raw.strip() != "":
        return raw.strip() == "1"
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    return bool(getattr(prof, "fused_projections", False)) if prof is not None else False


class _FusedLinearMulti(torch.autograd.Function):
    """Execute N parallel bias-free `nn.Linear` projections sharing input `x` as one forward + two backward GEMMs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        sizes: tuple[int, ...],
        *weights: torch.Tensor,
    ):
        ctx.sizes = sizes
        ctx.weight_dtypes = tuple(w.dtype for w in weights)
        ctx.weights_need_grad = tuple(w.requires_grad for w in weights)
        ctx.save_for_backward(x, w_packed)
        return F.linear(x, w_packed).split(sizes, dim=-1)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        x, w_packed = ctx.saved_tensors
        sizes = ctx.sizes
        if all(g is None for g in grad_outputs):
            return (None, None, None) + (None,) * len(sizes)
        sample = next(g for g in grad_outputs if g is not None)
        lead_shape = sample.shape[:-1]
        parts = [
            g if g is not None else sample.new_zeros((*lead_shape, sz))
            for g, sz in zip(grad_outputs, sizes, strict=True)
        ]
        dy = torch.cat(parts, dim=-1)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = dy @ w_packed.to(dy.dtype) if dy.dtype != w_packed.dtype else dy @ w_packed
        dws: list[torch.Tensor | None] = [None] * len(sizes)
        if any(ctx.weights_need_grad):
            dy_2d = dy.reshape(-1, w_packed.shape[0])
            x_2d = x.reshape(-1, x.shape[-1])
            if x_2d.dtype != dy_2d.dtype:
                x_2d = x_2d.to(dy_2d.dtype)
            dw_cat = dy_2d.transpose(0, 1) @ x_2d
            for i, (need, w_dt, chunk) in enumerate(
                zip(ctx.weights_need_grad, ctx.weight_dtypes, dw_cat.split(sizes, dim=0), strict=True)
            ):
                if need:
                    dws[i] = chunk.to(w_dt) if chunk.dtype != w_dt else chunk
        return (dx, None, None, *dws)


_FP8_MM_CACHE: object = _UNSET


def _fp8_linear_functional():
    """Cached `torchao.float8` functional FP8 matmul helper, or None when unavailable."""
    global _FP8_MM_CACHE
    if _FP8_MM_CACHE is _UNSET:
        try:
            from torchao.float8.float8_linear import (  # type: ignore[import-not-found]
                matmul_with_hp_or_float8_args,
            )

            fn = getattr(matmul_with_hp_or_float8_args, "apply", matmul_with_hp_or_float8_args)
            _FP8_MM_CACHE = fn if callable(fn) else None
        except Exception:  # noqa: BLE001 - optional torchao dependency
            _FP8_MM_CACHE = None
    return _FP8_MM_CACHE


def fused_linear_split(
    owner: nn.Module,
    cache_attr: str,
    x: torch.Tensor,
    linears: tuple[nn.Linear, ...],
) -> tuple[torch.Tensor, ...]:
    """Run parallel bias-free `nn.Linear` (or homogeneous `torchao` `Float8Linear`) submodules over `x`
    as a single GEMM without mutating `state_dict()`.

    Caches the packed `(sum(out_i), in)` weight directly in `owner.__dict__[cache_attr]` (never registered as a
    parameter or buffer) keyed by `(data_ptr, _version, dtype, device)` of every constituent weight.
    """
    if not fused_projections_wanted() or len(linears) < 2:
        return tuple(m(x) for m in linears)
    m0 = linears[0]
    cls0 = type(m0)
    is_plain = cls0 is nn.Linear
    is_fp8 = (not is_plain) and cls0.__name__ == "Float8Linear"
    if (not is_plain and not is_fp8) or m0.bias is not None:
        return tuple(m(x) for m in linears)
    in_f = m0.in_features
    dev, dt = m0.weight.device, m0.weight.dtype
    if dev.type == "meta" or x.dtype != dt:
        return tuple(m(x) for m in linears)

    if is_fp8:
        fp8_fn = _fp8_linear_functional() if _FP8_MM_CACHE is _UNSET else _FP8_MM_CACHE
        mm_cfg0 = getattr(m0, "linear_mm_config", None)
        if fp8_fn is None or not hasattr(m0, "config") or mm_cfg0 is None:
            return tuple(m(x) for m in linears)
        cfg0 = m0.config
        for m in linears:
            if (
                type(m) is not cls0
                or type(m.weight.data) is not torch.Tensor
                or "forward" in m.__dict__
                or m.bias is not None
                or m._forward_pre_hooks
                or m._forward_hooks
                or m.in_features != in_f
                or m.weight.device != dev
                or m.weight.dtype != dt
                or getattr(m, "config", None) != cfg0
                or getattr(m, "linear_mm_config", None) != mm_cfg0
            ):
                return tuple(m(x) for m in linears)
        sizes = tuple(m.out_features for m in linears)
        x_in = x.to(torch.get_autocast_gpu_dtype()) if torch.is_autocast_enabled() else x
        w_cat = torch.cat([m.weight for m in linears], dim=0)
        # torchao's matmul_with_hp_or_float8_args.apply expects weight transposed: (in_features, sum_out_features).
        return fp8_fn(x_in, w_cat.t(), mm_cfg0, cfg0).split(sizes, dim=-1)  # type: ignore[operator]

    for m in linears:
        if (
            type(m) is not nn.Linear
            or type(m.weight.data) is not torch.Tensor
            or "forward" in m.__dict__
            or m.bias is not None
            or m._forward_pre_hooks
            or m._forward_hooks
            or m.in_features != in_f
            or m.weight.device != dev
            or m.weight.dtype != dt
        ):
            return tuple(m(x) for m in linears)

    sizes = tuple(m.out_features for m in linears)
    # Check is_compiling() FIRST so torch.compile never traces torch.cuda.is_current_stream_capturing()
    # (which is an untraceable non-Tensor CUDA call that otherwise triggers a Dynamo graph break per layer).
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        w_cat = torch.cat([m.weight for m in linears], dim=0)
        return F.linear(x, w_cat).split(sizes, dim=-1)
    if (
        x.is_cuda
        and hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    ):
        w_cat = torch.cat([m.weight for m in linears], dim=0)
        return F.linear(x, w_cat).split(sizes, dim=-1)

    key = tuple((m.weight.data_ptr(), m.weight._version, m.weight.dtype, m.weight.device) for m in linears)
    cached = owner.__dict__.get(cache_attr)
    if cached is not None and cached[0] == key:
        w_packed = cached[1]
    else:
        with torch.no_grad():
            w_packed = torch.cat([m.weight.detach() for m in linears], dim=0).contiguous()
        owner.__dict__[cache_attr] = (key, w_packed)
    if not torch.is_grad_enabled():
        return F.linear(x, w_packed).split(sizes, dim=-1)
    return _FusedLinearMulti.apply(x, w_packed, sizes, *(m.weight for m in linears))


def invalidate_fused_cache(model: nn.Module) -> None:
    """Clear step-cached packed projection weights (`_fused_*`) from all submodules."""
    for mod in model.modules():
        stale = [k for k in mod.__dict__ if k.startswith("_fused_")]
        for k in stale:
            mod.__dict__.pop(k, None)


class RMSNorm(nn.Module):
    """MLX's nn.RMSNorm(width) with fp32 variance accumulation (zero extra x.float() copy via F.rms_norm / Liger)."""

    def __init__(self, dim: int, eps: float = EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and self.weight.dtype == x.dtype
            and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            and _want_liger_rmsnorm()
        ):
            fn = _liger_rms_norm_fn()
            if fn is not None:
                return fn(x, self.weight, self.eps)
        if hasattr(F, "rms_norm"):
            w = self.weight.to(x.dtype) if self.weight.dtype != x.dtype else self.weight
            return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def norm_of(cfg) -> nn.Module:
    return RMSNorm(cfg.width) if getattr(cfg, "norm", "layernorm") == "rmsnorm" else LayerNorm(cfg.width)


def ffn_hidden(width: int, kind: str, ratio: float | None) -> int:
    """gpt_ext.ffn_hidden, to the same number: a ratio of the width, else 8/3 for gated kinds and 4 elsewhere."""
    if ratio:
        return max(1, int(round(ratio * width)))
    return int(round(8 * width / 3)) if kind in ("swiglu", "geglu") else 4 * width


def apply_deadzone(a: torch.Tensor, tau: float | torch.Tensor, mode: str = "soft") -> torch.Tensor:
    """Cammarata cooldown deadzone trimming weak intermediate FFN activations.

    - Tensor `tau`: torch.compile-safe (no `float(tau)`, no `.item()`, no data-dependent branch).
    - Python `tau <= 0.0`: exact identity (`a`).
    - `mode="soft"`: `sign(a) * relu(|a| - tau)`.
    - `mode="hard_ste"`: hard zeroing for `|a| < tau` with straight-through gradient `1.0`.
    """
    if isinstance(tau, torch.Tensor):
        t = tau.to(device=a.device, dtype=a.dtype)
        if mode == "soft":
            return torch.sign(a) * F.relu(a.abs() - t)
        if mode == "hard_ste":
            mask = (a.abs() >= t).to(dtype=a.dtype)
            return a + (a * mask - a).detach()
        raise ValueError(f"deadzone mode must be 'soft' or 'hard_ste', got {mode!r}")
    t = float(tau)
    if t <= 0.0:
        return a
    if mode == "soft":
        return torch.sign(a) * F.relu(a.abs() - t)
    if mode == "hard_ste":
        mask = (a.abs() >= t).to(dtype=a.dtype)
        return a + (a * mask - a).detach()
    raise ValueError(f"deadzone mode must be 'soft' or 'hard_ste', got {mode!r}")


class FFN(nn.Module):
    """gelu and relu2 (two matrices); swiglu and geglu (three, gated)."""

    def __init__(self, width: int, kind: str, hidden: int):
        super().__init__()
        self.kind = kind
        if kind in ("swiglu", "geglu"):
            self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self._deadzone_tau_val: float = 0.0
        self._deadzone_active: bool = False
        self.deadzone_mode: str = "soft"
        self.register_buffer("_deadzone_tau_buf", torch.tensor(0.0, dtype=torch.float32), persistent=False)

    @property
    def deadzone_tau(self) -> float:
        return self._deadzone_tau_val

    @deadzone_tau.setter
    def deadzone_tau(self, value: float) -> None:
        v = float(value)
        if v < 0.0:
            raise ValueError(f"deadzone tau must be >= 0.0, got {value!r}")
        self._deadzone_tau_val = v
        self._deadzone_active = v > 0.0
        with torch.no_grad():
            self._deadzone_tau_buf.fill_(v)

    def _apply(self, fn, recurse=True):
        # Preserve `_deadzone_tau_buf` in float32 across `.to(bf16)` (and remain meta/to_empty safe).
        super()._apply(fn, recurse)
        moved = self._buffers.get("_deadzone_tau_buf")
        if moved is not None and moved.dtype != torch.float32:
            if moved.is_meta:
                self._buffers["_deadzone_tau_buf"] = moved.to(dtype=torch.float32)
            else:
                self._buffers["_deadzone_tau_buf"] = torch.tensor(
                    self._deadzone_tau_val, device=moved.device, dtype=torch.float32
                )
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            g, u = fused_linear_split(self, "_fused_gu", x, (self.gate, self.up))
            h = F.silu(g) * u
        elif self.kind == "geglu":
            g, u = fused_linear_split(self, "_fused_gu", x, (self.gate, self.up))
            h = F.gelu(g, approximate="tanh") * u
        elif self.kind == "relu2":
            h = F.relu(self.up(x)).square()
        else:
            h = F.gelu(self.up(x), approximate="tanh")
        if self._deadzone_active:
            h = apply_deadzone(h, self._deadzone_tau_buf, self.deadzone_mode)
        return self.down(h)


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


