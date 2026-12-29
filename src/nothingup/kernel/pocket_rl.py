"""PocketRL memory-efficient RLVR optimizer (`thorp/kernel/pocket_rl.py`).

Implements the two core post-training memory reductions from Chung & Du (2026),
*"PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090"*
(arXiv:2611.37942):

1. **ActGRA (Activation-Guided Gradient Approximation, §2.1 Eq. 1–6):**
   - Fits an orthonormal basis `Q in R^{k x r}` to each target `nn.Linear` layer's input activations
     every `actgra_refit_every` steps using Halko's randomized range finder (`Z = N^{-1/2} Omega X_fit`,
     stabilized with `1e-3 * mean_row_norm` Rademacher signs per Table 4, `Q, _ = qr(Z^T)`).
   - Projects activations in forward (`x_proj = x @ Q`, saving `(N, r)` instead of `(N, k)`) and
     accumulates compressed gradients `S = G @ Q = g^T @ x_proj in R^{d x r}` in backward **without
     ever materializing full `d x k` `W.grad`**.
   - Maintains compressed RowAdam moments (`M in R^{d x r}`, `v in R^{d}`), rotates `M <- M (Q_old^T Q_new)`
     across basis refits, and lifts row-chunked updates `Delta W = -lr * sqrt(k / r) * U @ Q^T`.

2. **Quantized Rounding Remainder (§2.2 Eq. 7 & App. C.1 Eq. 9):**
   - Eliminates the 4-byte FP32 master weight copy so rollout generation and learner updates share
     the exact same 16-bit (`bfloat16`) weights in place.
   - Carries sub-ULP rounding residuals across steps in either a packed **4-bit** signed count
     (`[-8, 7]` in units of `ulp(w) / 16`, 0.5 bytes/weight, default at >= 3B) or an **8-bit** signed
     count (`[-127, 127]` in units of `ulp(w) / 254`, 1.0 byte/weight, default at 1B–3B) using
     unbiased stochastic rounding (`sround`).

Auto-activation policy (`optim_mode="auto"`):
- `< 1B` parameters (400k, 7M, 70M, 300M, 500M): defaults to `"dense"` (`PostTrainOptimizer`).
- `>= 1B` parameters (1B and 7B Factory bases): automatically activates `"pocket"` (`remainder_bits=8`
  for `1B <= params < 3B`, `remainder_bits=4` for `params >= 3B`, `actgra_rank=128`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

POCKET_AUTO_MIN_PARAMS: int = 1_000_000_000
POCKET_FOUR_BIT_MIN_PARAMS: int = 3_000_000_000
DEFAULT_ACTGRA_RANK: int = 128
DEFAULT_ACTGRA_REFIT_EVERY: int = 8
DEFAULT_POCKET_LR: float = 2e-6
_ROW_LIFT_MAX_ELEMS: int = 16_777_216  # caps temporary FP32 lift buffer at <= 64 MB even on 27B+ hulls
_FP32_TINY: float = torch.finfo(torch.float32).tiny


@dataclass(frozen=True)
class PocketRLConfig:
    """Resolved post-training optimizer configuration for a chartered or CLI RLVR run."""

    optim_mode: Literal["dense", "pocket"] = "dense"
    actgra_rank: int = DEFAULT_ACTGRA_RANK
    actgra_refit_every: int = DEFAULT_ACTGRA_REFIT_EVERY
    remainder_bits: Literal[4, 8] = 8
    max_fit_tokens: int = 4096
    seed: int = 42


def resolve_pocket_rl_config(
    spec: dict[str, Any] | None = None,
    *,
    total_params: int = 0,
    optim_mode: str | None = None,
    actgra_rank: int | None = None,
    actgra_refit_every: int | None = None,
    remainder_bits: int | None = None,
    seed: int | None = None,
) -> PocketRLConfig:
    """Resolve `rl.{optim_mode,actgra_rank,actgra_refit_every,remainder_bits}` against `total_params`."""
    doc = spec or {}
    rl: Any = doc.get("rl") or {}
    if hasattr(rl, "to_raw_dict"):
        rl = rl.to_raw_dict()

    raw_mode = str(optim_mode if optim_mode is not None else (rl.get("optim_mode") or "auto")).strip().lower()
    if raw_mode not in ("auto", "dense", "pocket"):
        raise ValueError(f"rl.optim_mode must be 'auto', 'dense', or 'pocket', got {raw_mode!r}")

    if raw_mode == "auto":
        resolved_mode: Literal["dense", "pocket"] = (
            "pocket" if int(total_params) >= POCKET_AUTO_MIN_PARAMS else "dense"
        )
    else:
        resolved_mode = "pocket" if raw_mode == "pocket" else "dense"

    raw_rank = actgra_rank if actgra_rank is not None else rl.get("actgra_rank")
    rank = DEFAULT_ACTGRA_RANK if raw_rank is None else max(0, int(raw_rank))

    raw_refit = actgra_refit_every if actgra_refit_every is not None else rl.get("actgra_refit_every")
    refit_every = DEFAULT_ACTGRA_REFIT_EVERY if raw_refit is None else max(1, int(raw_refit))

    raw_bits = remainder_bits if remainder_bits is not None else rl.get("remainder_bits")
    if raw_bits is None:
        bits: Literal[4, 8] = 4 if int(total_params) >= POCKET_FOUR_BIT_MIN_PARAMS else 8
    else:
        b_int = int(raw_bits)
        if b_int not in (4, 8):
            raise ValueError(f"rl.remainder_bits must be 4 or 8, got {raw_bits!r}")
        bits = 4 if b_int == 4 else 8

    resolved_seed = int(seed if seed is not None else (doc.get("seed") or 42))
    return PocketRLConfig(
        optim_mode=resolved_mode,
        actgra_rank=rank,
        actgra_refit_every=refit_every,
        remainder_bits=bits,
        seed=resolved_seed,
    )


# ---------------------------------------------------------------- Quantized BF16 Rounding Remainder


def bf16_ulp(w: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 BFloat16 unit-in-the-last-place `h(w)` (gap to next larger BF16 magnitude).

    Non-negative BF16 values (`0x0000 .. 0x7F7F`) are ordered monotonically in integer bit space,
    so `(bits + 1).view(bfloat16) - w.abs()` yields the exact hardware BF16 spacing across normal
    numbers, powers of two, subnormals, and zero without branches. Clamped to `finfo(fp32).tiny`
    so flush-to-zero (FTZ) CPU/GPU modes can never divide by zero at `w == 0`.
    """
    w_bf16 = w.bfloat16().abs()
    bits = w_bf16.view(torch.int16).clamp(max=0x7F7E)
    nxt = (bits + 1).view(torch.bfloat16)
    return (nxt.float() - w_bf16.float()).clamp(min=_FP32_TINY)


def pack_int4(vals_i8: torch.Tensor) -> torch.Tensor:
    """Pack signed 4-bit integers in `[-8, 7]` (`int8`) into `uint8` bytes (2 values per byte, `+8` biased)."""
    flat = vals_i8.reshape(-1).clamp(-8, 7)
    n = flat.numel()
    if n % 2 == 1:
        flat = F.pad(flat, (0, 1), value=0)
    u4 = (flat.to(torch.int16) + 8).to(torch.uint8)
    low = u4[0::2] & 0x0F
    high = (u4[1::2] & 0x0F) << 4
    return (low | high).contiguous()


def unpack_int4(packed_u8: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack `numel` signed 4-bit integers in `[-8, 7]` (`int8`) from `+8`-biased `uint8` bytes."""
    low = (packed_u8 & 0x0F).to(torch.int8) - 8
    high = ((packed_u8 >> 4) & 0x0F).to(torch.int8) - 8
    interleaved = torch.stack((low, high), dim=-1).reshape(-1)
    return interleaved[:numel]


def alloc_remainder_buffer(numel: int, bits: Literal[4, 8], device: torch.device) -> torch.Tensor:
    """Allocate a zero-initialized sub-ULP rounding remainder buffer (`0` in 4-bit biased form is `0x88`)."""
    if bits == 8:
        return torch.zeros(numel, dtype=torch.int8, device=device)
    n_bytes = (int(numel) + 1) // 2
    return torch.full((n_bytes,), 0x88, dtype=torch.uint8, device=device)


def stochastic_round(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased stochastic rounding `sround(x)` (`E[sround(x)] = x`)."""
    fl = torch.floor(x)
    prob = x - fl
    if generator is not None and generator.device == x.device:
        u = torch.rand(x.shape, dtype=x.dtype, device=x.device, generator=generator)
    else:
        u = torch.rand_like(x)
    return fl + (u < prob).to(x.dtype)


def apply_bf16_remainder_flat_(
    w_flat: torch.Tensor,
    rem_buf: torch.Tensor,
    elem_offset: int,
    delta_flat: torch.Tensor,
    *,
    bits: Literal[4, 8],
    generator: torch.Generator | None = None,
) -> None:
    """Update a flat contiguous BF16 parameter slice `[elem_offset : elem_offset + m]` in-place using Eq. 7 / Eq. 9.

    Requires `elem_offset % 2 == 0` when `bits == 4` so packed nibbles map cleanly to whole byte slices.
    """
    m = delta_flat.numel()
    if m == 0:
        return
    w_slice = w_flat[elem_offset : elem_offset + m]
    if w_slice.dtype != torch.bfloat16:
        w_slice.add_(delta_flat.to(w_slice.dtype))
        return

    if bits == 8:
        scale_k = 254.0
        qmin, qmax = -127.0, 127.0
        n_old = rem_buf[elem_offset : elem_offset + m].float()
    else:
        assert elem_offset % 2 == 0, f"4-bit remainder slice offset must be even, got {elem_offset}"
        scale_k = 16.0
        qmin, qmax = -8.0, 7.0
        b0 = elem_offset // 2
        b1 = b0 + (m + 1) // 2
        n_old = unpack_int4(rem_buf[b0:b1], m).float()

    h_old = bf16_ulp(w_slice)
    u_t = w_slice.float() + (n_old / scale_k) * h_old + delta_flat.float()
    w_new = u_t.to(torch.bfloat16)
    h_new = bf16_ulp(w_new)
    scaled_err = (scale_k * (u_t - w_new.float())) / h_new
    n_new = torch.clamp(stochastic_round(scaled_err, generator=generator), qmin, qmax).to(torch.int8)

    w_slice.copy_(w_new)
    if bits == 8:
        rem_buf[elem_offset : elem_offset + m].copy_(n_new)
    else:
        b0 = elem_offset // 2
        b1 = b0 + (m + 1) // 2
        rem_buf[b0:b1].copy_(pack_int4(n_new))


# ---------------------------------------------------------------- ActGRA Projection & Autograd


def retention_ratio(grad_full: torch.Tensor, basis_q: torch.Tensor) -> float:
    """Fraction of squared gradient Frobenius norm retained by orthonormal basis `Q`: `||G Q||_F^2 / ||G||_F^2`."""
    g = grad_full.float()
    denom = float(g.pow(2).sum().item())
    if denom <= 0.0:
        return 1.0
    proj = g @ basis_q.float()
    return float(proj.pow(2).sum().item()) / denom


def fit_activation_basis(
    x_rows: torch.Tensor,
    rank: int,
    *,
    max_fit_tokens: int = 4096,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fit orthonormal basis `Q in R^{k x r}` to input activations `X in R^{N x k}` via Eq. 3 + Table 4 stabilization."""
    n_tok, k = x_rows.shape
    r = min(int(rank), k)
    dev = x_rows.device
    use_gen = generator if (generator is not None and generator.device == dev) else None

    if n_tok > max_fit_tokens:
        perm = torch.randperm(n_tok, device=dev, generator=use_gen)[:max_fit_tokens]
        x_fit = x_rows.index_select(0, perm).float()
        n_fit = max_fit_tokens
    else:
        x_fit = x_rows.float()
        n_fit = n_tok

    omega = torch.randn((r, n_fit), dtype=torch.float32, device=dev, generator=use_gen)
    z = (1.0 / math.sqrt(max(1, n_fit))) * (omega @ x_fit)  # (r, k)

    # Table 4 stabilization: add random signs scaled by 1e-3 * mean_row_norm(Z) before QR so Z^T is full rank
    mean_row_norm = z.norm(dim=-1).mean().clamp(min=1e-8)
    rand_u = torch.rand(z.shape, dtype=torch.float32, device=dev, generator=use_gen)
    signs = torch.where(rand_u < 0.5, -1.0, 1.0)
    z = z + (1e-3 * mean_row_norm) * signs

    q_new, _ = torch.linalg.qr(z.mT, mode="reduced")  # (k, r)
    return q_new.contiguous()


class _ActGRALayerState:
    """Per-linear-layer compressed ActGRA moments (`Q`, `M`, `v`), remainder buffer, and projected grad accumulator."""

    def __init__(
        self,
        name: str,
        module: nn.Linear,
        *,
        rank: int,
        remainder_bits: Literal[4, 8],
        max_fit_tokens: int,
        generator: torch.Generator,
    ) -> None:
        w = module.weight
        self.name = name
        self.module = module
        self.d, self.k = int(w.shape[0]), int(w.shape[1])
        self.r = min(int(rank), self.k)
        self.remainder_bits: Literal[4, 8] = remainder_bits
        self.max_fit_tokens = int(max_fit_tokens)
        self.generator = generator

        dev = w.device
        self.Q: torch.Tensor | None = None  # (k, r) float32, allocated on first refit
        self.M = torch.zeros((self.d, self.r), dtype=torch.float32, device=dev)
        self.v = torch.zeros((self.d,), dtype=torch.float32, device=dev)
        self.rem = alloc_remainder_buffer(w.numel(), remainder_bits, dev)
        self.grad_S: torch.Tensor | None = None
        self.needs_refit: bool = True

    @torch.no_grad()
    def maybe_refit(self, x_detached: torch.Tensor) -> torch.Tensor:
        x_rows = x_detached.reshape(-1, self.k)
        if self.Q is None or self.needs_refit:
            if x_rows.shape[0] > 0:
                q_new = fit_activation_basis(
                    x_rows,
                    self.r,
                    max_fit_tokens=self.max_fit_tokens,
                    generator=self.generator,
                )
                if self.Q is not None:
                    # Eq. 6 (Flora momentum basis rotation): M <- M @ (Q_old^T @ Q_new)
                    overlap = self.Q.mT @ q_new  # (r, r)
                    self.M.copy_(self.M @ overlap)
                self.Q = q_new
                self.needs_refit = False
            elif self.Q is None:
                self.Q = torch.eye(self.k, self.r, dtype=torch.float32, device=x_detached.device)
                self.needs_refit = False
        assert self.Q is not None
        return self.Q


class _ActGRALinearFn(torch.autograd.Function):
    """Autograd function computing `F.linear` while saving only `(N, r)` `x @ Q` and accumulating `(d, r)` `S`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight_detached: torch.Tensor,
        bias: torch.Tensor | None,
        _grad_anchor: torch.Tensor,
        state: _ActGRALayerState,
    ) -> torch.Tensor:
        q = state.maybe_refit(x.detach())
        x_2d = x.detach().reshape(-1, state.k)
        x_proj = x_2d @ q.to(dtype=x.dtype)  # (N, r) in compute dtype!
        ctx.save_for_backward(x_proj, weight_detached)
        ctx.state = state
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else x.dtype
        return F.linear(x, weight_detached, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x_proj, weight_detached = ctx.saved_tensors
        state: _ActGRALayerState = ctx.state
        g_2d = grad_output.reshape(-1, state.d)

        # Eq. 2: S = sum_t g_t (Q^T x_t)^T = g_2d^T @ x_proj in R^{d x r} (never allocates d x k!)
        if g_2d.shape[0] > 0:
            s_micro = g_2d.float().mT @ x_proj.float()
            if state.grad_S is None:
                state.grad_S = s_micro
            else:
                state.grad_S.add_(s_micro)

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = grad_output @ weight_detached.to(dtype=grad_output.dtype)

        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = g_2d.float().sum(dim=0).to(dtype=ctx.bias_dtype)

        return grad_x, None, grad_bias, None, None


class _RowAdamParamState:
    """Memory-light RowAdam (`m` in BF16 + row-wise `v` in FP32) + remainder for 2-D non-ActGRA matrices (e.g. `tok.weight`)."""

    def __init__(self, name: str, param: torch.nn.Parameter, *, remainder_bits: Literal[4, 8]) -> None:
        self.name = name
        self.param = param
        self.d, self.k = int(param.shape[0]), int(param.shape[1])
        self.remainder_bits: Literal[4, 8] = remainder_bits
        dev = param.device
        self.M = torch.zeros((self.d, self.k), dtype=torch.bfloat16, device=dev)
        self.v = torch.zeros((self.d,), dtype=torch.float32, device=dev)
        self.rem = alloc_remainder_buffer(param.numel(), remainder_bits, dev)


class _DenseAdamParamState:
    """Exact FP32 `(m, v)` Adam + remainder for small 1-D / gate tensors (norms, biases, `conv1d`, `A_log`)."""

    def __init__(self, name: str, param: torch.nn.Parameter, *, remainder_bits: Literal[4, 8]) -> None:
        self.name = name
        self.param = param
        self.remainder_bits: Literal[4, 8] = remainder_bits
        dev = param.device
        self.m = torch.zeros_like(param, dtype=torch.float32, device=dev)
        self.v = torch.zeros_like(param, dtype=torch.float32, device=dev)
        self.rem = alloc_remainder_buffer(param.numel(), remainder_bits, dev)


def _actgra_saves_memory(d: int, k: int, r: int) -> bool:
    """True when ActGRA (`d*r + d + k*r` scalars) strictly saves memory vs 2*d*k Adam moments and `k > r > 0`."""
    return r > 0 and k > r and (d * r + d + k * r) < (2 * d * k)


def _select_actgra_linears(model: nn.Module, rank: int) -> dict[str, nn.Linear]:
    """Select eligible 2-D `nn.Linear` modules (`layers.*` on hull models, or all `nn.Linear` on standalone modules)."""
    if rank <= 0:
        return {}
    named_mods = list(model.named_modules())
    has_layers_prefix = any(name.startswith("layers.") for name, _ in named_mods)
    selected: dict[str, nn.Linear] = {}
    seen_weight_ptrs: set[int] = set()
    for name, mod in named_mods:
        if not isinstance(mod, nn.Linear):
            continue
        if has_layers_prefix and not name.startswith("layers."):
            continue
        w = mod.weight
        if not w.requires_grad or w.ndim != 2:
            continue
        d, k = int(w.shape[0]), int(w.shape[1])
        if not _actgra_saves_memory(d, k, rank):
            continue
        # Guard against tied/aliased linear weights being wrapped twice under different module paths
        ptr = int(w.data_ptr()) if not w.is_meta else id(w)
        if ptr in seen_weight_ptrs:
            continue
        seen_weight_ptrs.add(ptr)
        selected[name] = mod
    return selected


# ---------------------------------------------------------------- Meta-Safe Memory Estimator


def estimate_rl_memory_bytes(model: nn.Module, cfg: PocketRLConfig) -> dict[str, Any]:
    """Compute exact persistent RLVR memory budget (works on `meta` tensors in < 1 ms with 0 RAM)."""
    dense_weights = 0
    dense_master = 0
    dense_opt = 0
    dense_grads = 0

    for p in model.parameters():
        n = p.numel()
        dense_weights += n * 2  # BF16 live weights (shared with rollout in Thorp)
        if p.requires_grad:
            dense_master += n * 4  # FP32 master copy
            dense_opt += n * 8  # FP32 Adam (m, v)
            dense_grads += n * 2  # BF16 .grad buffer

    dense_total = dense_weights + dense_master + dense_opt + dense_grads
    # Standard external RLVR frameworks (Table 1 of arXiv:2611.37942) also duplicate a 16-bit vLLM copy (+2B/param)
    external_standard_total = dense_weights * 2 + dense_master + (dense_opt + dense_grads * 2)

    if cfg.optim_mode == "dense":
        return {
            "optim_mode": "dense",
            "actgra_rank": 0,
            "remainder_bits": 0,
            "weights_bytes": dense_weights,
            "remainder_bytes": 0,
            "master_bytes": dense_master,
            "optimizer_state_bytes": dense_opt,
            "grad_buffer_bytes": dense_grads,
            "persistent_bytes": dense_total,
            "dense_thorp_bytes": dense_total,
            "external_standard_bytes": external_standard_total,
            "savings_vs_dense_pct": 0.0,
        }

    actgra_mods = _select_actgra_linears(model, cfg.actgra_rank)
    actgra_param_ids = {id(m.weight) for m in actgra_mods.values()}

    rem_bytes = 0
    opt_bytes = 0
    grad_bytes = 0
    actgra_layers = 0

    for mod in actgra_mods.values():
        d, k = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        r = min(cfg.actgra_rank, k)
        n = d * k
        rem_bytes += n if cfg.remainder_bits == 8 else (n + 1) // 2
        opt_bytes += (d * r + d + k * r) * 4  # FP32 M (d, r) + v (d,) + Q (k, r)
        grad_bytes += (d * r) * 4  # FP32 compressed grad_S (never allocates d x k!)
        actgra_layers += 1

    for p in model.parameters():
        if not p.requires_grad or id(p) in actgra_param_ids:
            continue
        n = p.numel()
        rem_bytes += n if cfg.remainder_bits == 8 else (n + 1) // 2
        if p.ndim == 2 and int(p.shape[0]) * int(p.shape[1]) >= 65536:
            d, k = int(p.shape[0]), int(p.shape[1])
            opt_bytes += d * k * 2 + d * 4  # RowAdam: BF16 M + FP32 row-wise v
        else:
            opt_bytes += n * 8  # Exact FP32 (m, v) on tiny 1-D / scalar-gate params
        grad_bytes += n * 2

    pocket_total = dense_weights + rem_bytes + opt_bytes + grad_bytes
    savings = 100.0 * (1.0 - (pocket_total / max(1, dense_total)))
    return {
        "optim_mode": "pocket",
        "actgra_rank": cfg.actgra_rank,
        "actgra_layers": actgra_layers,
        "remainder_bits": cfg.remainder_bits,
        "weights_bytes": dense_weights,
        "remainder_bytes": rem_bytes,
        "master_bytes": 0,
        "optimizer_state_bytes": opt_bytes,
        "grad_buffer_bytes": grad_bytes,
        "persistent_bytes": pocket_total,
        "dense_thorp_bytes": dense_total,
        "external_standard_bytes": external_standard_total,
        "savings_vs_dense_pct": round(savings, 2),
    }


# ---------------------------------------------------------------- PocketRLOptimizer


class PocketRLOptimizer:
    """Drop-in replacement for `PostTrainOptimizer` implementing ActGRA + Quantized Rounding Remainder.

    Exposes the exact same surface as `PostTrainOptimizer` (`param_groups`, `zero_grad`,
    `clip_grad_norm_`, `step`, `master_tensors`, `load_master_tensors`) so `grpo_step_torch`,
    `simpo_torch`, `rft`, and `RLVoyageRunner` preemption checkpoints work unchanged.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = DEFAULT_POCKET_LR,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        deltanet_decay_lr_scale: float = 1.0,
        actgra_rank: int = DEFAULT_ACTGRA_RANK,
        actgra_refit_every: int = DEFAULT_ACTGRA_REFIT_EVERY,
        remainder_bits: Literal[4, 8] = 8,
        max_fit_tokens: int = 4096,
        cast_weights_bf16: bool = True,
        seed: int = 42,
    ) -> None:
        if remainder_bits not in (4, 8):
            raise ValueError(f"remainder_bits must be 4 or 8, got {remainder_bits!r}")
        self.model = model
        self.actgra_rank = max(0, int(actgra_rank))
        self.actgra_refit_every = max(1, int(actgra_refit_every))
        self.remainder_bits: Literal[4, 8] = remainder_bits
        self.max_fit_tokens = max(16, int(max_fit_tokens))
        self.deltanet_decay_lr_scale = float(deltanet_decay_lr_scale)
        self.seed = int(seed)
        self.step_count: int = 0
        self._skip_next_step: bool = False

        if cast_weights_bf16:
            with torch.no_grad():
                for p in model.parameters():
                    if p.is_floating_point() and p.dtype != torch.bfloat16:
                        p.data = p.data.to(torch.bfloat16)

        first_param = next(model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
        self._gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu")
        self._gen.manual_seed(self.seed)
        self._grad_anchor = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)

        self._param_groups: list[dict[str, Any]] = [
            {
                "params": [p for p in model.parameters() if p.requires_grad],
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "weight_decay": float(weight_decay),
                "eps": float(eps),
            }
        ]

        self._orig_forwards: list[tuple[nn.Linear, Any]] = []
        self.actgra_states: list[_ActGRALayerState] = []
        self.row_adam_states: list[_RowAdamParamState] = []
        self.dense_states: list[_DenseAdamParamState] = []

        actgra_mods = _select_actgra_linears(model, self.actgra_rank)
        actgra_param_ptrs: set[int] = set()

        for mod_name, mod in actgra_mods.items():
            st = _ActGRALayerState(
                f"{mod_name}.weight" if mod_name else "weight",
                mod,
                rank=self.actgra_rank,
                remainder_bits=self.remainder_bits,
                max_fit_tokens=self.max_fit_tokens,
                generator=self._gen,
            )
            self.actgra_states.append(st)
            actgra_param_ptrs.add(int(mod.weight.data_ptr()))
            self._install_linear_wrapper(mod, st)

        seen_ptrs = set(actgra_param_ptrs)
        for p_name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            ptr = int(p.data_ptr())
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            if p.ndim == 2 and int(p.shape[0]) * int(p.shape[1]) >= 65536:
                self.row_adam_states.append(
                    _RowAdamParamState(p_name, p, remainder_bits=self.remainder_bits)
                )
            else:
                self.dense_states.append(
                    _DenseAdamParamState(p_name, p, remainder_bits=self.remainder_bits)
                )

    def _install_linear_wrapper(self, mod: nn.Linear, st: _ActGRALayerState) -> None:
        orig_fwd = mod.forward
        self._orig_forwards.append((mod, orig_fwd))
        opt_ref = self

        def _pocket_linear_forward(x: torch.Tensor) -> torch.Tensor:
            if not torch.is_grad_enabled():
                return F.linear(x, mod.weight, mod.bias)
            if opt_ref._grad_anchor.device != x.device:
                opt_ref._grad_anchor = torch.zeros((), dtype=torch.float32, device=x.device, requires_grad=True)
            return _ActGRALinearFn.apply(
                x,
                mod.weight.detach(),
                mod.bias,
                opt_ref._grad_anchor,
                st,
            )  # type: ignore[return-value]

        mod.forward = _pocket_linear_forward  # type: ignore[method-assign]

    def close(self) -> None:
        """Restore original `nn.Linear.forward` methods on all wrapped modules."""
        for mod, orig_fwd in reversed(self._orig_forwards):
            mod.forward = orig_fwd  # type: ignore[method-assign]
        self._orig_forwards.clear()

    def __enter__(self) -> PocketRLOptimizer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self._param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._skip_next_step = False
        self.model.zero_grad(set_to_none=set_to_none)
        if self._grad_anchor.grad is not None:
            self._grad_anchor.grad = None
        refit_now = (self.step_count % self.actgra_refit_every) == 0
        for st in self.actgra_states:
            st.grad_S = None
            if refit_now or st.Q is None:
                st.needs_refit = True

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Global L2 gradient norm clipping across compressed `||S||_F` (`= ||G Q||_F`) and dense `.grad`s."""
        dev = self._grad_anchor.device
        sq_sum = torch.zeros((), dtype=torch.float32, device=dev)
        for st in self.actgra_states:
            if st.grad_S is not None:
                sq_sum = sq_sum + st.grad_S.float().pow(2).sum().to(dev)
        for rst in self.row_adam_states:
            if rst.param.grad is not None:
                sq_sum = sq_sum + rst.param.grad.float().pow(2).sum().to(dev)
        for dst in self.dense_states:
            if dst.param.grad is not None:
                sq_sum = sq_sum + dst.param.grad.float().pow(2).sum().to(dev)

        total_norm = sq_sum.sqrt()
        if not bool(torch.isfinite(total_norm).item()):
            self._skip_next_step = True
            return total_norm
        self._skip_next_step = False
        max_n = float(max_norm)
        if max_n > 0.0 and float(total_norm.item()) > max_n:
            clip_coef = max_n / (float(total_norm.item()) + 1e-6)
            for st in self.actgra_states:
                if st.grad_S is not None:
                    st.grad_S.mul_(clip_coef)
            for rst in self.row_adam_states:
                if rst.param.grad is not None:
                    rst.param.grad.mul_(clip_coef)
            for dst in self.dense_states:
                if dst.param.grad is not None:
                    dst.param.grad.mul_(clip_coef)
        return total_norm

    @staticmethod
    def _is_no_decay_name(name: str) -> bool:
        lname = name.lower()
        return any(k in lname for k in ("tok.weight", "embed", "lm_head", "head.weight"))

    def _lr_for_name(self, name: str, base_lr: float) -> float:
        if self.deltanet_decay_lr_scale != 1.0:
            lname = name.lower()
            if lname.endswith(("a_log", "dt_bias", "a_proj.weight", "forget_proj.weight")):
                return base_lr * self.deltanet_decay_lr_scale
        return base_lr

    @torch.no_grad()
    def step(self) -> None:
        if self._skip_next_step:
            self._skip_next_step = False
            return
        grp = self._param_groups[0]
        lr = float(grp["lr"])
        beta1, beta2 = float(grp["betas"][0]), float(grp["betas"][1])
        wd = float(grp["weight_decay"])
        eps = float(grp["eps"])

        self.step_count += 1
        bc1 = 1.0 - (beta1 ** self.step_count)
        bc2 = 1.0 - (beta2 ** self.step_count)

        # 1. ActGRA compressed linear layers (Algorithm 1, Eq. 4-5 & Eq. 7/9)
        for st in self.actgra_states:
            if st.grad_S is None or st.Q is None:
                continue
            s = st.grad_S
            st.M.mul_(beta1).add_(s, alpha=1.0 - beta1)
            row_sq = s.pow(2).mean(dim=-1)
            st.v.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)

            m_hat = st.M / bc1
            v_hat = st.v / bc2
            u = m_hat / (v_hat.sqrt().unsqueeze(-1) + eps)  # (d, r)
            scale_c = math.sqrt(st.k / max(1, st.r))
            q_t = st.Q.mT  # (r, k)

            w = st.module.weight
            w_flat = w.data.reshape(-1)
            st_lr = self._lr_for_name(st.name, lr)
            st_wd = 0.0 if self._is_no_decay_name(st.name) else wd
            # Ensure chunk row count keeps `r0 * k` even for 4-bit packed nibble alignment
            rows_per_chunk = max(2, (_ROW_LIFT_MAX_ELEMS // max(1, st.k) // 2) * 2)
            for r0 in range(0, st.d, rows_per_chunk):
                r1 = min(st.d, r0 + rows_per_chunk)
                delta = (-st_lr * scale_c) * (u[r0:r1] @ q_t)
                if st_wd != 0.0:
                    delta.add_(w.data[r0:r1].float(), alpha=-st_lr * st_wd)
                apply_bf16_remainder_flat_(
                    w_flat,
                    st.rem,
                    r0 * st.k,
                    delta.reshape(-1),
                    bits=st.remainder_bits,
                    generator=self._gen,
                )

        # 2. RowAdam 2-D matrices (e.g. tied embedding / LM head `tok.weight`)
        for rst in self.row_adam_states:
            g_raw = rst.param.grad
            if g_raw is None:
                continue
            w_flat = rst.param.data.reshape(-1)
            rst_lr = self._lr_for_name(rst.name, lr)
            rst_wd = 0.0 if self._is_no_decay_name(rst.name) else wd
            rows_per_chunk = max(2, (_ROW_LIFT_MAX_ELEMS // max(1, rst.k) // 2) * 2)
            for r0 in range(0, rst.d, rows_per_chunk):
                r1 = min(rst.d, r0 + rows_per_chunk)
                g_sl = g_raw[r0:r1].float()
                m_sl = rst.M[r0:r1].float().mul_(beta1).add_(g_sl, alpha=1.0 - beta1)
                rst.M[r0:r1].copy_(m_sl.to(torch.bfloat16))
                rst.v[r0:r1].mul_(beta2).add_(g_sl.pow(2).mean(dim=-1), alpha=1.0 - beta2)

                m_hat = m_sl / bc1
                v_hat = rst.v[r0:r1] / bc2
                delta = (-rst_lr) * (m_hat / (v_hat.sqrt().unsqueeze(-1) + eps))
                if rst_wd != 0.0:
                    delta.add_(rst.param.data[r0:r1].float(), alpha=-rst_lr * rst_wd)
                apply_bf16_remainder_flat_(
                    w_flat,
                    rst.rem,
                    r0 * rst.k,
                    delta.reshape(-1),
                    bits=rst.remainder_bits,
                    generator=self._gen,
                )

        # 3. Exact FP32 Adam on small 1-D / scalar-gate parameters
        for dst in self.dense_states:
            g_raw = dst.param.grad
            if g_raw is None:
                continue
            g = g_raw.float()
            dst.m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            dst.v.mul_(beta2).add_(g.pow(2), alpha=1.0 - beta2)
            m_hat = dst.m / bc1
            v_hat = dst.v / bc2
            dst_lr = self._lr_for_name(dst.name, lr)
            dst_wd = 0.0 if (self._is_no_decay_name(dst.name) or dst.param.ndim < 2) else wd
            delta = (-dst_lr) * (m_hat / (v_hat.sqrt() + eps))
            if dst_wd != 0.0:
                delta.add_(dst.param.data.float(), alpha=-dst_lr * dst_wd)
            apply_bf16_remainder_flat_(
                dst.param.data.reshape(-1),
                dst.rem,
                0,
                delta.reshape(-1),
                bits=dst.remainder_bits,
                generator=self._gen,
            )

        from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

        invalidate_fused_cache(self.model)

    @torch.no_grad()
    def effective_weight(self, param: torch.Tensor) -> torch.Tensor:
        """Reconstruct `w + (n / K) * h(w)` in FP32 for sub-ULP inspection and numerical verification."""
        if param.dtype != torch.bfloat16:
            return param.detach().float().clone()
        ptr = int(param.data_ptr())
        rem_buf: torch.Tensor | None = None
        bits: Literal[4, 8] = self.remainder_bits
        for st in self.actgra_states:
            if int(st.module.weight.data_ptr()) == ptr:
                rem_buf = st.rem
                bits = st.remainder_bits
                break
        if rem_buf is None:
            for rst in self.row_adam_states:
                if int(rst.param.data_ptr()) == ptr:
                    rem_buf = rst.rem
                    bits = rst.remainder_bits
                    break
        if rem_buf is None:
            for dst in self.dense_states:
                if int(dst.param.data_ptr()) == ptr:
                    rem_buf = dst.rem
                    bits = dst.remainder_bits
                    break
        if rem_buf is None:
            return param.detach().float().clone()
        scale_k = 254.0 if bits == 8 else 16.0
        n_vals = (
            rem_buf.float()
            if bits == 8
            else unpack_int4(rem_buf, param.numel()).float()
        ).reshape(param.shape)
        return param.detach().float() + (n_vals / scale_k) * bf16_ulp(param.detach())

    def memory_breakdown_bytes(self) -> dict[str, int]:
        """Measured persistent memory of live weights, remainders, and compressed optimizer states."""
        weights_b = sum(p.numel() * p.element_size() for p in self.model.parameters())
        rem_b = (
            sum(s.rem.numel() * s.rem.element_size() for s in self.actgra_states)
            + sum(s.rem.numel() * s.rem.element_size() for s in self.row_adam_states)
            + sum(s.rem.numel() * s.rem.element_size() for s in self.dense_states)
        )
        actgra_b = sum(
            s.M.numel() * s.M.element_size()
            + s.v.numel() * s.v.element_size()
            + (s.Q.numel() * s.Q.element_size() if s.Q is not None else s.k * s.r * 4)
            for s in self.actgra_states
        )
        row_b = sum(
            s.M.numel() * s.M.element_size() + s.v.numel() * s.v.element_size()
            for s in self.row_adam_states
        )
        dense_b = sum(
            s.m.numel() * s.m.element_size() + s.v.numel() * s.v.element_size()
            for s in self.dense_states
        )
        opt_b = actgra_b + row_b + dense_b
        return {
            "weights_bytes": weights_b,
            "remainder_bytes": rem_b,
            "actgra_state_bytes": actgra_b,
            "row_adam_state_bytes": row_b,
            "dense_adam_state_bytes": dense_b,
            "optimizer_state_bytes": opt_b,
            "persistent_bytes": weights_b + rem_b + opt_b,
        }

    def master_tensors(self) -> dict[str, torch.Tensor]:
        """Serialize complete PocketRL optimizer & remainder state for `optimizer.safetensors` preemption save."""
        out: dict[str, torch.Tensor] = {
            "__pocket_meta__/step_count": torch.tensor([self.step_count], dtype=torch.int64),
            "__pocket_meta__/remainder_bits": torch.tensor([self.remainder_bits], dtype=torch.int64),
            "__pocket_meta__/rng_state": self._gen.get_state().cpu().contiguous(),
        }
        for st in self.actgra_states:
            out[f"actgra/{st.name}/M"] = st.M.detach().cpu().contiguous()
            out[f"actgra/{st.name}/v"] = st.v.detach().cpu().contiguous()
            out[f"actgra/{st.name}/rem"] = st.rem.detach().cpu().contiguous()
            if st.Q is not None:
                out[f"actgra/{st.name}/Q"] = st.Q.detach().cpu().contiguous()
        for rst in self.row_adam_states:
            out[f"row_adam/{rst.name}/M"] = rst.M.detach().cpu().contiguous()
            out[f"row_adam/{rst.name}/v"] = rst.v.detach().cpu().contiguous()
            out[f"row_adam/{rst.name}/rem"] = rst.rem.detach().cpu().contiguous()
        for dst in self.dense_states:
            out[f"dense/{dst.name}/m"] = dst.m.detach().cpu().contiguous()
            out[f"dense/{dst.name}/v"] = dst.v.detach().cpu().contiguous()
            out[f"dense/{dst.name}/rem"] = dst.rem.detach().cpu().contiguous()
        return out

    @torch.no_grad()
    def load_master_tensors(self, state: dict[str, torch.Tensor]) -> None:
        """Restore complete PocketRL optimizer & remainder state from `optimizer.safetensors`."""
        if "__pocket_meta__/step_count" in state:
            self.step_count = int(state["__pocket_meta__/step_count"].reshape(-1)[0].item())
        if "__pocket_meta__/rng_state" in state:
            rng_t = state["__pocket_meta__/rng_state"].to(dtype=torch.uint8, device="cpu").contiguous()
            if rng_t.numel() == self._gen.get_state().numel():
                self._gen.set_state(rng_t)
        for st in self.actgra_states:
            dev = st.M.device
            if f"actgra/{st.name}/M" in state:
                st.M.copy_(state[f"actgra/{st.name}/M"].float().to(dev))
            if f"actgra/{st.name}/v" in state:
                st.v.copy_(state[f"actgra/{st.name}/v"].float().to(dev))
            if f"actgra/{st.name}/rem" in state:
                st.rem.copy_(state[f"actgra/{st.name}/rem"].to(dtype=st.rem.dtype, device=dev))
            if f"actgra/{st.name}/Q" in state:
                st.Q = state[f"actgra/{st.name}/Q"].float().to(dev).contiguous()
                st.needs_refit = (self.step_count % self.actgra_refit_every) == 0
        for rst in self.row_adam_states:
            dev = rst.M.device
            if f"row_adam/{rst.name}/M" in state:
                rst.M.copy_(state[f"row_adam/{rst.name}/M"].to(dtype=torch.bfloat16, device=dev))
            if f"row_adam/{rst.name}/v" in state:
                rst.v.copy_(state[f"row_adam/{rst.name}/v"].float().to(dev))
            if f"row_adam/{rst.name}/rem" in state:
                rst.rem.copy_(state[f"row_adam/{rst.name}/rem"].to(dtype=rst.rem.dtype, device=dev))
        for dst in self.dense_states:
            dev = dst.m.device
            if f"dense/{dst.name}/m" in state:
                dst.m.copy_(state[f"dense/{dst.name}/m"].float().to(dev))
            if f"dense/{dst.name}/v" in state:
                dst.v.copy_(state[f"dense/{dst.name}/v"].float().to(dev))
            if f"dense/{dst.name}/rem" in state:
                dst.rem.copy_(state[f"dense/{dst.name}/rem"].to(dtype=dst.rem.dtype, device=dev))
