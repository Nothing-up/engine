"""Block AttnRes (fused_attnres) and DeepSeek mHC (Sinkhorn-Knopp + fused_hc_pre/post) for `gpt_torch_ext`.

Zero module-level `fla` imports and zero dynamic imports inside compiled `forward()`:
all `fla-core` entry points are lazily probed once and cached in module globals.
Call `prewarm_mhc_attnres_probes()` in `__init__` when `torch.cuda.is_available()`.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

from nothingup.kernel import execution, triton_kernels
from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm

_FLA_FUSED_ATTNRES_CACHE: object = None
_FLA_FUSED_ATTNRES_PROBED: bool = False
_FLA_FUSED_HC_CACHE: tuple | None = None
_FLA_FUSED_HC_PROBED: bool = False
_TRITON_MHC_PROBED: bool = False


def fla_fused_attnres():
    """Cached `fla.ops.attnres.fused_attnres`, or None when unavailable."""
    global _FLA_FUSED_ATTNRES_CACHE, _FLA_FUSED_ATTNRES_PROBED
    if not _FLA_FUSED_ATTNRES_PROBED:
        try:
            from fla.ops.attnres import fused_attnres  # type: ignore[import-not-found]

            _FLA_FUSED_ATTNRES_CACHE = fused_attnres
        except Exception:  # noqa: BLE001 - no fla, or no triton
            _FLA_FUSED_ATTNRES_CACHE = None
        _FLA_FUSED_ATTNRES_PROBED = True
    return _FLA_FUSED_ATTNRES_CACHE


def fla_fused_hc() -> tuple | None:
    """Cached `(fused_hc_pre, fused_hc_post)` from `fla.ops.hc`, or None when unavailable."""
    global _FLA_FUSED_HC_CACHE, _FLA_FUSED_HC_PROBED
    if not _FLA_FUSED_HC_PROBED:
        try:
            from fla.ops.hc import fused_hc_post, fused_hc_pre  # type: ignore[import-not-found]

            _FLA_FUSED_HC_CACHE = (fused_hc_pre, fused_hc_post)
        except Exception:  # noqa: BLE001 - no fla, or no triton
            _FLA_FUSED_HC_CACHE = None
        _FLA_FUSED_HC_PROBED = True
    return _FLA_FUSED_HC_CACHE


def prewarm_mhc_attnres_probes() -> None:
    """Pre-populate lazy `fla` and Triton mHC probes outside `torch.compile` regions (call from `__init__` on CUDA)."""
    global _TRITON_MHC_PROBED
    fla_fused_attnres()
    fla_fused_hc()
    if triton_kernels.has_triton() and torch.cuda.is_available():
        triton_kernels._ensure_mhc_custom_ops()
    _TRITON_MHC_PROBED = True


def _attnres_kernel_enabled() -> bool:
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        return "attnres" in {k.strip() for k in raw.split(",") if k.strip()}
    prof = execution.get_active_profile()
    return prof is not None and prof.selected_kernels.get("attnres") == "fla_fused_attnres"


def _mhc_kernel_mode() -> str:
    """Return active mHC backend mode: `'fla_fused_hc'`, `'triton_mhc'`, or `'torch_mhc'`."""
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        ks = {k.strip() for k in raw.split(",") if k.strip()}
        if "mhc" in ks:
            return "fla_fused_hc"
        if "triton_mhc" in ks:
            return "triton_mhc"
        return "torch_mhc"
    prof = execution.get_active_profile()
    if prof is None:
        return "torch_mhc"
    sel = prof.selected_kernels.get("mhc")
    if sel in ("fla_fused_hc", "triton_mhc"):
        return sel
    return "torch_mhc"


def _mhc_kernel_enabled() -> bool:
    return _mhc_kernel_mode() != "torch_mhc"


def _is_rmsnorm_compatible(mod: nn.Module) -> bool:
    return isinstance(mod, RMSNorm) or (
        hasattr(mod, "weight")
        and hasattr(mod, "eps")
        and not isinstance(mod, nn.LayerNorm)
        and getattr(mod, "bias", None) is None
    )


def fused_or_torch_res_mix(
    query: torch.Tensor,
    norm: nn.Module,
    sources: list[torch.Tensor],
    *,
    output_norm: nn.Module | None = None,
    _force_torch: bool = False,
) -> torch.Tensor:
    """Block AttnRes read (arXiv:2603.15031), optionally fusing a trailing pre-RMSNorm.

    Dispatches to `fla.ops.attnres.fused_attnres` on CUDA when enabled via `ExecutionProfile`
    or `NOTHINGUP_KERNELS=attnres`, always passing `rms_eps=float(norm.eps)` (since `fla` defaults
    to `1e-6` while `RMSNorm` uses `1e-5`). Falls back to the exact PyTorch `res_mix` computation.
    """
    if len(sources) == 0:
        raise ValueError("sources must contain at least one residual tensor")
    if (
        not _force_torch
        and sources[0].is_cuda
        and _is_rmsnorm_compatible(norm)
        and (
            output_norm is None
            or (_is_rmsnorm_compatible(output_norm) and float(output_norm.eps) == float(norm.eps))
        )
        and _attnres_kernel_enabled()
    ):
        fn = _FLA_FUSED_ATTNRES_CACHE if _FLA_FUSED_ATTNRES_PROBED else fla_fused_attnres()
        if fn is not None:
            dtype = sources[0].dtype
            out_w = output_norm.weight.to(dtype) if output_norm is not None else None
            return fn(
                query.to(dtype),
                sources,
                norm.weight.to(dtype),
                output_rms_weight=out_w,
                rms_eps=float(norm.eps),
                scale=1.0,
            )

    v = torch.stack(sources)  # (S, B, T, C)
    logits = torch.einsum("d,sbtd->sbt", query.float(), norm(v).float())
    probs = torch.softmax(logits, dim=0)
    out = torch.einsum("sbt,sbtd->btd", probs, v.float()).to(v.dtype)
    if output_norm is not None:
        out = output_norm(out)
    return out


def sinkhorn_knopp(
    logits: torch.Tensor,
    iters: int = 20,
    eps: float = 1e-12,
    *,
    _force_torch: bool = False,
) -> torch.Tensor:
    """Project raw `(..., N, N)` logits onto the Birkhoff doubly-stochastic polytope in FP32.

    Mathematically equivalent to shifting by `amax(dim=(-2, -1), keepdim=True)`, exponentiating,
    and alternating row/column normalization for `iters` steps, computed in the log domain so
    extreme logits (e.g. `[-100, +100]`) never underflow rows to zero or produce NaN gradients.
    Dispatches to the fused Triton register kernel (`nothingup::sinkhorn_knopp_triton`) on CUDA
    when Triton is available and `1 <= N <= 8` (`iters <= 32`), replacing `2 * iters` sequential
    `logsumexp` launches with a single kernel launch and exact analytical backward.
    Returns an FP32 matrix with non-negative entries whose rows and columns each sum to `1.0`.
    """
    if iters < 1:
        raise ValueError(f"sinkhorn_knopp requires iters >= 1, got {iters}")
    del eps  # kept in signature for API compatibility; log-domain normalization is strictly positive
    if (
        not _force_torch
        and logits.is_cuda
        and 1 <= logits.shape[-1] <= 8
        and logits.shape[-1] == logits.shape[-2]
        and iters <= 32
        and triton_kernels.has_triton()
        and _mhc_kernel_enabled()
    ):
        return triton_kernels.triton_sinkhorn_knopp(logits, iters=iters)
    log_m = logits.float()
    log_m = log_m - log_m.amax(dim=(-2, -1), keepdim=True)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class MHCSublayer(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connections (mHC, arXiv:2512.24880) sublayer wrapper.

    Maintains `streams` (`1 <= N <= 8`) parallel residual streams of width `C`.
    - `coeffs(X)` produces FP32 routing coefficients `(pre, post, mixing)`:
      - `pre = sigmoid(h_pre)` (init `~1/N`, sum `1.0`)
      - `post = 2 * sigmoid(h_post)` (init `~1.0`)
      - `mixing = sinkhorn_knopp(h_res)` (doubly-stochastic, init `~I`)
    - `read(X, pre)` reduces `(..., N, C)` -> `(..., C)` via `fla.ops.hc.fused_hc_pre` or FP32 fallback.
    - `write(X, branch, post, mixing)` updates `(..., N, C)` via `fla.ops.hc.fused_hc_post` or FP32 fallback.
    """

    def __init__(
        self,
        width: int,
        streams: int = 4,
        sinkhorn_iters: int = 20,
        dynamic: bool = True,
    ):
        super().__init__()
        if not 1 <= streams <= 8:
            raise ValueError(f"mHC requires 1 <= streams <= 8, got {streams}")
        if sinkhorn_iters < 1:
            raise ValueError(f"mHC requires sinkhorn_iters >= 1, got {sinkhorn_iters}")
        self.width = int(width)
        self.streams = int(streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.dynamic = bool(dynamic)

        pre_init = math.log(1.0 / max(self.streams - 1, 1)) if self.streams > 1 else 4.0
        self.b_pre = nn.Parameter(torch.full((self.streams,), pre_init))
        self.b_post = nn.Parameter(torch.zeros(self.streams))
        self.b_res = nn.Parameter(
            torch.full((self.streams, self.streams), -4.0) + 8.0 * torch.eye(self.streams)
        )

        if self.dynamic:
            self.alpha_pre = nn.Parameter(torch.tensor(0.01))
            self.alpha_post = nn.Parameter(torch.tensor(0.01))
            self.alpha_res = nn.Parameter(torch.tensor(0.01))
            self.norm = RMSNorm(self.streams * self.width)
            self.proj = nn.Linear(
                self.streams * self.width,
                2 * self.streams + self.streams * self.streams,
                bias=False,
            )
            nn.init.normal_(self.proj.weight, mean=0.0, std=1e-3)

    def coeffs(
        self, X: torch.Tensor, *, _force_torch: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 `(pre, post, mixing)` coefficients for stream tensor `X: (..., N, C)`."""
        lead = X.shape[:-2]
        n = self.streams
        if self.dynamic:
            flat_in = X.reshape(*lead, n * self.width)
            if (
                not _force_torch
                and X.is_cuda
                and _is_rmsnorm_compatible(self.norm)
                and _mhc_kernel_enabled()
                and triton_kernels.has_triton()
                and int(self.proj.out_features) <= 128
            ):
                dyn = triton_kernels.triton_mhc_rmsnorm_linear(
                    flat_in, self.norm.weight, self.proj.weight, float(self.norm.eps)
                )
            else:
                flat = self.norm(flat_in)
                if flat.dtype != self.proj.weight.dtype and not torch.is_autocast_enabled():
                    flat = flat.to(self.proj.weight.dtype)
                dyn = self.proj(flat).float()
            d_pre, d_post, d_res = dyn.split([n, n, n * n], dim=-1)
            h_pre = self.alpha_pre.float() * d_pre + self.b_pre.float()
            h_post = self.alpha_post.float() * d_post + self.b_post.float()
            h_res = self.alpha_res.float() * d_res.reshape(*lead, n, n) + self.b_res.float()
        else:
            h_pre = self.b_pre.float().expand(*lead, n)
            h_post = self.b_post.float().expand(*lead, n)
            h_res = self.b_res.float().expand(*lead, n, n)
        pre = torch.sigmoid(h_pre)
        post = 2.0 * torch.sigmoid(h_post)
        mixing = sinkhorn_knopp(h_res, iters=self.sinkhorn_iters, _force_torch=_force_torch)
        return pre, post, mixing

    def read(
        self,
        X: torch.Tensor,
        pre: torch.Tensor,
        *,
        output_norm: nn.Module | None = None,
        _force_torch: bool = False,
    ) -> torch.Tensor:
        """Weighted readout `(..., N, C) -> (..., C)` accumulated in FP32 and returned in `X.dtype`.

        When `output_norm` is an RMSNorm-compatible module, fuses the trailing RMSNorm in a single
        Triton kernel pass on CUDA (avoiding a full `(B, T, C)` HBM round-trip per sublayer).
        """
        if output_norm is not None:
            if (
                not _force_torch
                and X.is_cuda
                and _is_rmsnorm_compatible(output_norm)
                and _mhc_kernel_enabled()
                and triton_kernels.has_triton()
                and int(X.shape[-1]) <= 4096
            ):
                return triton_kernels.triton_mhc_read_rmsnorm(
                    X, pre, output_norm.weight, float(output_norm.eps)
                )
            h = self.read(X, pre, _force_torch=_force_torch)
            return output_norm(h)
        if not _force_torch and X.is_cuda:
            mode = _mhc_kernel_mode()
            if mode == "fla_fused_hc":
                hc = _FLA_FUSED_HC_CACHE if _FLA_FUSED_HC_PROBED else fla_fused_hc()
                if hc is not None:
                    return hc[0](X, pre.to(X.dtype))
            if mode in ("fla_fused_hc", "triton_mhc") and triton_kernels.has_triton():
                return triton_kernels.triton_mhc_read(X, pre)
        return (X.float() * pre.float().unsqueeze(-1)).sum(dim=-2).to(X.dtype)

    def write(
        self,
        X: torch.Tensor,
        branch: torch.Tensor,
        post: torch.Tensor,
        mixing: torch.Tensor,
        *,
        _force_torch: bool = False,
    ) -> torch.Tensor:
        """Mix residual streams and add weighted branch output `(..., N, C)` in FP32."""
        if not _force_torch and X.is_cuda:
            mode = _mhc_kernel_mode()
            if mode == "fla_fused_hc":
                hc = _FLA_FUSED_HC_CACHE if _FLA_FUSED_HC_PROBED else fla_fused_hc()
                if hc is not None:
                    return hc[1](X, branch, post.to(X.dtype), mixing.to(X.dtype))
            if mode in ("fla_fused_hc", "triton_mhc") and triton_kernels.has_triton():
                return triton_kernels.triton_mhc_write(X, branch, post, mixing)
        mixed = torch.einsum("...nm,...md->...nd", mixing.float(), X.float())
        update = post.float().unsqueeze(-1) * branch.float().unsqueeze(-2)
        return (mixed + update).to(X.dtype)


def per_stream_res_mix(
    queries: torch.Tensor,
    norm: nn.Module,
    shelves: list[torch.Tensor],
    *,
    express_lane: int | None = None,
) -> torch.Tensor:
    """Stream-preserving Block AttnRes read over N-stream shelves.

    Each tensor in `shelves` has shape `(B, T, N, C)` and `queries` has shape `(N, C)`.
    Each stream `n` scores and softmax-weights depth shelves independently (keeping all
    parallel mHC streams unblurred). When `express_lane` is set, that lane bypasses
    cross-shelf smoothing and passes the live state `shelves[-1]` directly.
    """
    if len(shelves) == 0:
        raise ValueError("shelves must contain at least one residual tensor")
    N = queries.shape[0]
    if express_lane is not None and not (0 <= express_lane < N):
        raise ValueError(f"express_lane ({express_lane}) must be in [0, {N - 1}]")
    V = torch.stack(shelves, dim=0)  # (S, B, T, N, C)
    K = norm(V).float()
    logits = (K * queries.float().view(1, 1, 1, N, -1)).sum(dim=-1)  # (S, B, T, N)
    w = torch.softmax(logits, dim=0)
    out = (w.unsqueeze(-1) * V.float()).sum(dim=0).to(V.dtype)  # (B, T, N, C)
    if express_lane is not None:
        if N == 1:
            return shelves[-1]
        parts = [
            shelves[-1][:, :, express_lane : express_lane + 1, :]
            if i == express_lane
            else out[:, :, i : i + 1, :]
            for i in range(N)
        ]
        out = torch.cat(parts, dim=-2)
    return out


__all__ = [
    "MHCSublayer",
    "fla_fused_attnres",
    "fla_fused_hc",
    "fused_or_torch_res_mix",
    "per_stream_res_mix",
    "prewarm_mhc_attnres_probes",
    "sinkhorn_knopp",
]
