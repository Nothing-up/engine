"""Optional native C++17 / CUDA JIT extension (`NOTHINGUP_CPP_EXT=1`).

Never required at import time or runtime: when disabled or unavailable (CPU-only, macOS without
CUDA, missing nvcc/compiler), every wrapper returns `None` or `False` so callers seamlessly use
the NumPy / Triton / PyTorch fallback path.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path

import numpy as np
import torch

_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_EXT = None
_LOAD_FAILED = False
_HAS_CUDA_OP = False

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"


def is_enabled() -> bool:
    """True when `NOTHINGUP_CPP_EXT` explicitly opts into JIT-compiling the native extension."""
    return os.environ.get("NOTHINGUP_CPP_EXT", "0").strip().lower() in ("1", "true", "yes")


def _can_build_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").exists():
        return True
    return shutil.which("nvcc") is not None


def _load_ext():
    global _EXT, _LOAD_FAILED, _HAS_CUDA_OP
    if not is_enabled():
        return None
    if _EXT is not None:
        return _EXT
    if _LOAD_FAILED:
        return None
    with _LOCK:
        if _EXT is not None:
            return _EXT
        if _LOAD_FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load

            cpp_src = _CSRC_DIR / "pack_cu_seqlens.cpp"
            cu_src = _CSRC_DIR / "fused_adamw_cast.cu"
            sources = [str(cpp_src)]
            # Do not pin `-std=c++17`: PyTorch 2.15+ passes `-std=c++20` automatically and
            # requires C++20 headers; overriding it after PyTorch's flag breaks JIT builds.
            extra_cflags = ["-O3"]
            extra_cuda_cflags: list[str] = []
            with_cuda = _can_build_cuda() and cu_src.exists()
            if with_cuda:
                sources.append(str(cu_src))
                extra_cflags.append("-DNOTHINGUP_WITH_CUDA=1")
                extra_cuda_cflags = ["-O3"]

            _EXT = load(
                name="nothingup_cpp_ext",
                sources=sources,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags or None,
                verbose=False,
            )
            _HAS_CUDA_OP = bool(with_cuda and hasattr(_EXT, "fused_adamw_cast_cuda"))
            return _EXT
        except Exception as exc:  # noqa: BLE001 - optional JIT extension must never crash callers
            _LOAD_FAILED = True
            _HAS_CUDA_OP = False
            _LOG.warning("nothingup.kernel.cpp_ext: unavailable (%s); using fallback kernels", exc)
            return None


def available() -> bool:
    """True if the optional C++/CUDA extension is enabled and loaded cleanly."""
    return _load_ext() is not None


def pack_cu_seqlens_cpp(
    tokens: np.ndarray,
    eos_id: int,
    *,
    max_docs: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray] | None:
    """Native C++17 `cu_seqlens_and_positions` returning `None` when extension is unavailable."""
    ext = _load_ext()
    if ext is None or not hasattr(ext, "cu_seqlens_and_positions"):
        return None
    arr = np.ascontiguousarray(tokens, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"pack_cu_seqlens_cpp expects 2-D array, got shape {arr.shape}")
    tok_t = torch.from_numpy(arr)
    md = -1 if max_docs is None else int(max_docs)
    cu_t, max_seqlen, doc_t, pos_t = ext.cu_seqlens_and_positions(tok_t, int(eos_id), md)
    return cu_t.numpy(), int(max_seqlen), doc_t.numpy(), pos_t.numpy()


def bfd_pack_indices_cpp(lengths: np.ndarray, capacity: int) -> list[list[int]] | None:
    """Native C++17 Best-Fit Decreasing bin packer returning `None` when extension is unavailable."""
    ext = _load_ext()
    if ext is None or not hasattr(ext, "bfd_pack_indices"):
        return None
    arr = np.ascontiguousarray(lengths, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"bfd_pack_indices_cpp expects 1-D array, got shape {arr.shape}")
    len_t = torch.from_numpy(arr)
    return [[int(i) for i in b] for b in ext.bfd_pack_indices(len_t, int(capacity))]


def fused_adamw_cast_cuda(
    params_fp32: list[torch.Tensor],
    grads: list[torch.Tensor],
    ms: list[torch.Tensor],
    vs: list[torch.Tensor],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    eps: float = 1e-8,
    lr_scales: list[float] | None = None,
    compute_params: list[torch.Tensor] | None = None,
    stochastic_rounding: bool = False,
    seed: int = 0,
) -> bool:
    """Launch vectorized CUDA `float4` fused AdamW + compute writeback if built and enabled.

    Returns `False` when the native CUDA extension is disabled, unbuilt, or inputs do not match
    the fast CUDA kernel's contiguous dtype preconditions.
    """
    ext = _load_ext()
    if ext is None or not _HAS_CUDA_OP:
        return False
    n_tensors = len(params_fp32)
    if n_tensors == 0:
        return True
    for idx in range(n_tensors):
        p = params_fp32[idx]
        g = grads[idx]
        m = ms[idx]
        v = vs[idx]
        if not (
            p.is_cuda
            and p.is_contiguous()
            and p.dtype == torch.float32
            and g.is_cuda
            and g.is_contiguous()
            and g.device == p.device
            and g.dtype == torch.float32
            and m.is_cuda
            and m.is_contiguous()
            and m.device == p.device
            and m.dtype == torch.float32
            and v.is_cuda
            and v.is_contiguous()
            and v.device == p.device
            and v.dtype == torch.float32
        ):
            return False
        if compute_params is not None:
            cp = compute_params[idx]
            if not (
                cp.is_cuda
                and cp.is_contiguous()
                and cp.device == p.device
                and cp.dtype in (torch.float32, torch.bfloat16)
            ):
                return False

    scales = [float(s) for s in lr_scales] if lr_scales is not None else [1.0] * n_tensors
    cps = list(compute_params) if compute_params is not None else []
    ext.fused_adamw_cast_cuda(
        params_fp32,
        grads,
        ms,
        vs,
        float(lr),
        float(beta1),
        float(beta2),
        float(weight_decay),
        float(eps),
        scales,
        cps,
        bool(stochastic_rounding),
        int(seed) & 0x7FFFFFFF,
    )
    return True
