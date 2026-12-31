"""Self-negotiating `ExecutionProfile` and unified `KernelRegistry` (Layer 0: `nothingup.kernel`).

Supersedes ad-hoc `NOTHINGUP_*` environment flags with a declarative, non-hashed `ExecutionSpec`
resolution layer and a pluggable `KernelRegistry` covering:
  - `attention_doc_mask`: `flash_varlen` -> `flex_compiled` -> `sdpa_dense`
  - `fused_lm_ce`:        `liger_flce`   -> `chunked_torch`
  - `ssm_scan`:           `fla_simple_gla` -> `ssd_torch`
  - `delta_rule`:         `fla_gated_delta_rule` -> `delta_rule_torch`
  - `causal_conv`:        `fused_eos_conv1d` -> `eager_conv1d`
  - `linear_quant`:       `mxfp8` -> `fp8_rowwise` -> `bf16`

Every resolved `ExecutionProfile` exports a serializable `to_machine_artifact()` dictionary
recorded in the run's `"machine"` ledger artifact without ever mutating `run_id`.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

BF16_RTOL_FLOOR: float = 3.5e-3
FP32_RTOL_FLOOR: float = 1e-5
EMA_AUTO_CPU_PARAMS: int = 30_000_000

KERNEL_SLOTS: tuple[str, ...] = (
    "attention_doc_mask",
    "fused_lm_ce",
    "ssm_scan",
    "delta_rule",
    "kda_rule",
    "attnres",
    "mhc",
    "path_attn",
    "forgetting_attn",
    "log_linear_attn",
    "gdn2_rule",
    "causal_conv",
    "linear_quant",
    "fused_norm",
    "fused_adamw",
    "muon_ortho",
)


@runtime_checkable
class KernelCandidate(Protocol):
    """Protocol for a pluggable kernel implementation registered under a slot."""

    name: str
    slot: str
    reference_fn: Callable[..., Any] | None
    candidate_fn: Callable[..., Any] | None

    def is_available(self) -> bool: ...

    def rtol_for_dtype(self, dtype: str) -> float: ...


@dataclass(frozen=True)
class RegisteredKernel:
    """Concrete `KernelCandidate` implementation for `KernelRegistry`."""

    name: str
    slot: str
    available_fn: Callable[[], bool]
    reference_fn: Callable[..., Any] | None = None
    candidate_fn: Callable[..., Any] | None = None
    bf16_rtol: float = BF16_RTOL_FLOOR
    fp32_rtol: float = FP32_RTOL_FLOOR
    is_eager_fallback: bool = False

    def is_available(self) -> bool:
        try:
            return bool(self.available_fn())
        except Exception:  # noqa: BLE001
            return False

    def rtol_for_dtype(self, dtype: str) -> float:
        d = str(dtype).lower()
        if "bf16" in d or "bfloat16" in d or "fp16" in d or "float16" in d:
            return self.bf16_rtol
        return self.fp32_rtol


class KernelRegistry:
    """Ordered priority registry of kernel candidates per slot."""

    def __init__(self) -> None:
        self._slots: dict[str, list[RegisteredKernel]] = {slot: [] for slot in KERNEL_SLOTS}

    def register(self, candidate: RegisteredKernel) -> None:
        bucket = self._slots.setdefault(candidate.slot, [])
        bucket[:] = [c for c in bucket if c.name != candidate.name]
        bucket.append(candidate)

    def candidates(self, slot: str) -> tuple[RegisteredKernel, ...]:
        return tuple(self._slots.get(slot, ()))

    def slots(self) -> tuple[str, ...]:
        return tuple(self._slots.keys())

    def select(
        self,
        slot: str,
        *,
        policy: Literal["auto", "strict_eager"] | list[str] = "auto",
    ) -> RegisteredKernel:
        cands = self._slots.get(slot)
        if not cands:
            raise KeyError(f"Unknown kernel slot: {slot!r}")
        if policy == "strict_eager":
            for c in reversed(cands):
                if c.is_eager_fallback:
                    return c
            return cands[-1]
        if isinstance(policy, list):
            wanted = {str(x).strip() for x in policy}
            for c in cands:
                if c.name in wanted and c.is_available():
                    return c
            for c in reversed(cands):
                if c.is_eager_fallback:
                    return c
            return cands[-1]
        for c in cands:
            if c.is_available():
                return c
        return cands[-1]

    def resolve_all(
        self,
        *,
        policy: Literal["auto", "strict_eager"] | list[str] = "auto",
    ) -> dict[str, str]:
        return {slot: self.select(slot, policy=policy).name for slot in self._slots}


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _is_rocm() -> bool:
    """True when PyTorch is backed by AMD ROCm / HIP (e.g. Pawsey Setonix MI250X)."""
    try:
        import torch

        return bool(getattr(getattr(torch, "version", None), "hip", None))
    except Exception:  # noqa: BLE001
        return False


def _rocm_triton_opted_in() -> bool:
    return os.environ.get("NOTHINGUP_ROCM_TRITON", "").strip() == "1"


def _has_flash_varlen() -> bool:
    if not _has_cuda():
        return False
    try:
        import flash_attn  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_flex_compiled() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        import torch.nn.attention.flex_attention as _fa  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_liger_flce() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # type: ignore[import-not-found]
            LigerFusedLinearCrossEntropyLoss,  # noqa: F401
        )

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_simple_gla() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.simple_gla import chunk_simple_gla  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_delta_rule() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_kda() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.kda import chunk_kda  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_attnres() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.attnres import fused_attnres  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_hc() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.hc import fused_hc_post, fused_hc_pre  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_path_attn() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.path_attn import parallel_path_attn  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_forgetting_attn() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.forgetting_attn import parallel_forgetting_attn  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_log_linear_attn() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.log_linear_attn import chunk_log_linear_attn  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_fla_gdn2() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from fla.ops.gdn2 import chunk_gdn2  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_cuda_causal_conv1d() -> bool:
    if not _has_cuda():
        return False
    try:
        from causal_conv1d import causal_conv1d_fn  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_triton_cuda() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        import triton  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_liger_rmsnorm() -> bool:
    if not _has_cuda() or (_is_rocm() and not _rocm_triton_opted_in()):
        return False
    try:
        from liger_kernel.transformers.functional import liger_rms_norm  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _has_nvfp4() -> bool:
    try:
        from nothingup.kernel import quant_train

        return quant_train.fp8_unready("nvfp4") is None
    except Exception:  # noqa: BLE001
        return False


def _has_te_fp8() -> bool:
    try:
        from nothingup.kernel import quant_train

        return quant_train.fp8_unready("rowwise", backend="transformer_engine") is None
    except Exception:  # noqa: BLE001
        return False


def _has_mxfp8() -> bool:
    try:
        from nothingup.kernel import quant_train

        return quant_train.fp8_unready("mxfp8") is None
    except Exception:  # noqa: BLE001
        return False


def _has_fp8_rowwise() -> bool:
    try:
        from nothingup.kernel import quant_train

        return quant_train.fp8_unready("rowwise") is None
    except Exception:  # noqa: BLE001
        return False


def build_default_registry() -> KernelRegistry:
    """Create the default Thorp `KernelRegistry` with priority-ordered candidates per slot."""
    reg = KernelRegistry()

    # attention_doc_mask: flash_varlen -> flex_compiled -> sdpa_dense
    reg.register(RegisteredKernel("flash_varlen", "attention_doc_mask", _has_flash_varlen))
    reg.register(RegisteredKernel("flex_compiled", "attention_doc_mask", _has_flex_compiled))
    reg.register(
        RegisteredKernel("sdpa_dense", "attention_doc_mask", lambda: True, is_eager_fallback=True)
    )

    # fused_lm_ce: liger_flce -> chunked_torch
    reg.register(RegisteredKernel("liger_flce", "fused_lm_ce", _has_liger_flce))
    reg.register(
        RegisteredKernel("chunked_torch", "fused_lm_ce", lambda: True, is_eager_fallback=True)
    )

    # ssm_scan: fla_simple_gla -> ssd_torch
    reg.register(RegisteredKernel("fla_simple_gla", "ssm_scan", _has_fla_simple_gla))
    reg.register(RegisteredKernel("ssd_torch", "ssm_scan", lambda: True, is_eager_fallback=True))

    # delta_rule: fla_gated_delta_rule -> delta_rule_torch
    reg.register(RegisteredKernel("fla_gated_delta_rule", "delta_rule", _has_fla_delta_rule))
    reg.register(
        RegisteredKernel("delta_rule_torch", "delta_rule", lambda: True, is_eager_fallback=True)
    )

    # kda_rule: fla_chunk_kda -> delta_rule_channel_torch
    reg.register(RegisteredKernel("fla_chunk_kda", "kda_rule", _has_fla_kda))
    reg.register(
        RegisteredKernel("delta_rule_channel_torch", "kda_rule", lambda: True, is_eager_fallback=True)
    )

    # attnres: fla_fused_attnres -> torch_attnres
    reg.register(RegisteredKernel("fla_fused_attnres", "attnres", _has_fla_attnres))
    reg.register(
        RegisteredKernel("torch_attnres", "attnres", lambda: True, is_eager_fallback=True)
    )

    # mhc: fla_fused_hc -> triton_mhc -> torch_mhc
    reg.register(RegisteredKernel("fla_fused_hc", "mhc", _has_fla_hc))
    reg.register(RegisteredKernel("triton_mhc", "mhc", _has_triton_cuda))
    reg.register(
        RegisteredKernel("torch_mhc", "mhc", lambda: True, is_eager_fallback=True)
    )

    # path_attn: fla_parallel_path_attn -> torch_path_attn
    reg.register(RegisteredKernel("fla_parallel_path_attn", "path_attn", _has_fla_path_attn))
    reg.register(
        RegisteredKernel("torch_path_attn", "path_attn", lambda: True, is_eager_fallback=True)
    )

    # forgetting_attn: fla_parallel_forgetting_attn -> torch_forgetting_attn
    reg.register(RegisteredKernel("fla_parallel_forgetting_attn", "forgetting_attn", _has_fla_forgetting_attn))
    reg.register(
        RegisteredKernel("torch_forgetting_attn", "forgetting_attn", lambda: True, is_eager_fallback=True)
    )

    # log_linear_attn: fla_chunk_log_linear_attn -> torch_log_linear_attn
    reg.register(RegisteredKernel("fla_chunk_log_linear_attn", "log_linear_attn", _has_fla_log_linear_attn))
    reg.register(
        RegisteredKernel("torch_log_linear_attn", "log_linear_attn", lambda: True, is_eager_fallback=True)
    )

    # gdn2_rule: fla_chunk_gdn2 -> torch_gdn2
    reg.register(RegisteredKernel("fla_chunk_gdn2", "gdn2_rule", _has_fla_gdn2))
    reg.register(
        RegisteredKernel("torch_gdn2", "gdn2_rule", lambda: True, is_eager_fallback=True)
    )

    # causal_conv: cuda_causal_conv1d -> triton_eos_conv1d -> fused_eos_conv1d -> eager_conv1d
    reg.register(RegisteredKernel("cuda_causal_conv1d", "causal_conv", _has_cuda_causal_conv1d))
    reg.register(RegisteredKernel("triton_eos_conv1d", "causal_conv", _has_triton_cuda))
    reg.register(RegisteredKernel("fused_eos_conv1d", "causal_conv", lambda: True))
    reg.register(
        RegisteredKernel("eager_conv1d", "causal_conv", lambda: True, is_eager_fallback=True)
    )

    # linear_quant: nvfp4 -> te_fp8 -> mxfp8 -> fp8_rowwise -> bf16
    reg.register(RegisteredKernel("nvfp4", "linear_quant", _has_nvfp4))
    reg.register(RegisteredKernel("te_fp8", "linear_quant", _has_te_fp8))
    reg.register(RegisteredKernel("mxfp8", "linear_quant", _has_mxfp8))
    reg.register(RegisteredKernel("fp8_rowwise", "linear_quant", _has_fp8_rowwise))
    reg.register(RegisteredKernel("bf16", "linear_quant", lambda: True, is_eager_fallback=True))

    # fused_norm: liger_rmsnorm -> native_rmsnorm
    reg.register(RegisteredKernel("liger_rmsnorm", "fused_norm", _has_liger_rmsnorm))
    reg.register(
        RegisteredKernel("native_rmsnorm", "fused_norm", lambda: True, is_eager_fallback=True)
    )

    # fused_adamw: triton_adamw -> foreach_adamw
    reg.register(RegisteredKernel("triton_adamw", "fused_adamw", _has_triton_cuda))
    reg.register(
        RegisteredKernel("foreach_adamw", "fused_adamw", lambda: True, is_eager_fallback=True)
    )

    # muon_ortho: triton_sym_ns -> batched_ns
    reg.register(RegisteredKernel("triton_sym_ns", "muon_ortho", _has_triton_cuda))
    reg.register(
        RegisteredKernel("batched_ns", "muon_ortho", lambda: True, is_eager_fallback=True)
    )

    return reg


DEFAULT_REGISTRY: KernelRegistry = build_default_registry()


@dataclass(frozen=True)
class ExecutionProfile:
    """Resolved, concrete execution profile for a run on the current machine."""

    kernels_policy: Literal["auto", "strict_eager"] | list[str]
    dist_strategy: Literal["ddp", "zero1"]
    grad_comm_dtype: Literal["bf16", "fp32"]
    sync_every: int
    ema_device: Literal["cpu", "gpu"]
    defer_generative_evals: bool
    tensor_core_align: int | None
    selected_kernels: dict[str, str] = field(default_factory=dict)
    compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] = "default"
    compile_step: bool = False
    cuda_graphs: Literal["off", "auto", "step"] = "off"
    fused_optimizer: Literal["auto", "triton", "foreach", "eager"] = "auto"
    muon_ortho: Literal["ns5", "polar_express"] = "ns5"
    fused_projections: bool = False
    grad_buffer: Literal["auto", "flat", "dict"] = "auto"
    selective_ckpt: Literal["off", "ffn_only", "cheap_ops", "full"] = "off"
    grad_overlap: Literal["auto", "on", "off"] = "auto"
    fp8_backend: Literal["auto", "torchao", "transformer_engine"] = "auto"

    def to_machine_artifact(self) -> dict[str, Any]:
        return {
            "dist_strategy": self.dist_strategy,
            "grad_comm_dtype": self.grad_comm_dtype,
            "sync_every": self.sync_every,
            "ema_device": self.ema_device,
            "defer_generative_evals": self.defer_generative_evals,
            **({"tensor_core_align": self.tensor_core_align} if self.tensor_core_align is not None else {}),
            "compile_mode": self.compile_mode,
            "compile_step": self.compile_step,
            "cuda_graphs": self.cuda_graphs,
            "fused_optimizer": self.fused_optimizer,
            "muon_ortho": self.muon_ortho,
            "fused_projections": self.fused_projections,
            "grad_buffer": self.grad_buffer,
            "selective_ckpt": self.selective_ckpt,
            "grad_overlap": self.grad_overlap,
            "fp8_backend": self.fp8_backend,
            "kernels": dict(self.selected_kernels),
        }


def _env_choice(name: str, allowed: tuple[str, ...]) -> str | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in allowed:
        return val
    return None


def _env_bool(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def resolve_execution_profile(
    spec: dict[str, Any],
    *,
    world_size: int = 1,
    total_params: int = 0,
    registry: KernelRegistry | None = None,
) -> ExecutionProfile:
    """Resolve `spec["execution"]` (plus legacy `optim` and `NOTHINGUP_*` env overrides) into an `ExecutionProfile`."""
    ex: Any = spec.get("execution") or {}
    if hasattr(ex, "to_raw_dict"):
        ex = ex.to_raw_dict()
    o: Any = spec.get("optim") or {}
    if hasattr(o, "to_raw_dict"):
        o = o.to_raw_dict()

    # 1. Kernels policy (default to `"auto"` so cloned/legacy specs on CUDA never silently drop to `strict_eager`)
    has_exec = "execution" in spec and spec["execution"] is not None
    on_cuda = _has_cuda()
    env_kernels = (os.environ.get("NOTHINGUP_KERNELS") or "").strip()
    k_pol: Any = ex.get("kernels", "strict_eager" if env_kernels == "strict_eager" else "auto")
    if isinstance(k_pol, list):
        kernels_policy: Literal["auto", "strict_eager"] | list[str] = [str(x) for x in k_pol]
    elif k_pol == "strict_eager":
        kernels_policy = "strict_eager"
    else:
        kernels_policy = "auto"

    # 2. Distributed strategy (env override > explicit execution > legacy optim.zero1 > auto on CUDA)
    env_dist = (os.environ.get("NOTHINGUP_DIST_STRATEGY") or "").strip().lower()
    raw_dist = ex.get("dist_strategy", "auto" if (has_exec or on_cuda) else None)
    env_auto_ddp = (os.environ.get("NOTHINGUP_AUTO_DDP_MAX_PARAMS") or "").strip()
    auto_ddp_max = 0
    if env_auto_ddp:
        try:
            auto_ddp_max = int(env_auto_ddp)
        except ValueError:
            from nothingup.kernel.spec import UnsupportedSpec

            raise UnsupportedSpec(
                f"NOTHINGUP_AUTO_DDP_MAX_PARAMS={env_auto_ddp!r}: a whole number of parameters"
            ) from None
    if env_dist in ("ddp", "zero1"):
        dist_strategy: Literal["ddp", "zero1"] = env_dist  # type: ignore[assignment]
    elif raw_dist in ("ddp", "zero1"):
        dist_strategy = raw_dist  # type: ignore[assignment]
    elif raw_dist == "auto":
        inherit_opt = bool((spec.get("seeded_from") or {}).get("inherit_optimizer"))
        if world_size > 1 and (
            (auto_ddp_max > 0 and 0 < total_params <= auto_ddp_max)
            or (inherit_opt and (total_params == 0 or total_params <= 600_000_000))
        ):
            dist_strategy = "ddp"
        else:
            dist_strategy = "zero1" if world_size > 1 else "ddp"
    elif o.get("zero1"):
        dist_strategy = "zero1"
    else:
        dist_strategy = "ddp"

    # 3. Gradient communication dtype
    env_gdtype = (os.environ.get("NOTHINGUP_GRAD_DTYPE") or "").strip().lower()
    raw_gdtype = ex.get("grad_comm_dtype")
    if env_gdtype in ("bf16", "bfloat16"):
        grad_comm_dtype: Literal["bf16", "fp32"] = "bf16"
    elif env_gdtype in ("fp32", "float32"):
        grad_comm_dtype = "fp32"
    elif raw_gdtype in ("bf16", "fp32"):
        grad_comm_dtype = raw_gdtype  # type: ignore[assignment]
    else:
        grad_comm_dtype = "bf16" if (has_exec or on_cuda) else "fp32"

    # 4. Sync every N steps
    env_sync = (os.environ.get("NOTHINGUP_SYNC_EVERY") or "").strip()
    if env_sync:
        try:
            sync_every = max(1, int(env_sync))
        except ValueError:
            from nothingup.kernel.spec import UnsupportedSpec

            raise UnsupportedSpec(f"NOTHINGUP_SYNC_EVERY={env_sync!r}: a whole number of steps") from None
    elif "sync_every" in ex and ex["sync_every"] is not None:
        sync_every = max(1, int(ex["sync_every"]))
    else:
        sync_every = 16 if (has_exec or on_cuda) else 1

    # 5. EMA device
    env_ema_cpu = (os.environ.get("NOTHINGUP_EMA_CPU") or "").strip()
    raw_ema_dev = ex.get("ema_device", "auto")
    ema_cfg = o.get("ema")
    ema_cfg_dev = ema_cfg.get("device") if isinstance(ema_cfg, dict) else None
    if env_ema_cpu == "1":
        ema_device: Literal["cpu", "gpu"] = "cpu"
    elif env_ema_cpu == "0":
        ema_device = "gpu"
    elif raw_ema_dev in ("cpu", "gpu"):
        ema_device = raw_ema_dev  # type: ignore[assignment]
    elif ema_cfg_dev is not None:
        ema_device = "cpu" if str(ema_cfg_dev).lower() == "cpu" else "gpu"
    else:
        ema_device = "cpu" if total_params >= EMA_AUTO_CPU_PARAMS else "gpu"

    # 6. Defer generative evals (smart default on CUDA or explicit execution block; CPU stays False for tests)
    env_defer_gen = _env_bool("NOTHINGUP_DEFER_GEN_EVALS")
    if env_defer_gen is not None:
        defer_generative_evals = env_defer_gen
    elif "defer_generative_evals" in ex and ex["defer_generative_evals"] is not None:
        defer_generative_evals = bool(ex["defer_generative_evals"])
    else:
        defer_generative_evals = bool(has_exec or on_cuda)

    # 7. Tensor Core alignment
    align_raw = ex.get("tensor_core_align")
    tensor_core_align = int(align_raw) if align_raw is not None else None

    # 8. Ostrom 400M Pinnacle execution switches (env override > execution spec > safe defaults)
    _compile_modes = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
    compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] = (
        _env_choice("NOTHINGUP_TORCH_COMPILE_MODE", _compile_modes)  # type: ignore[assignment]
        or (ex["compile_mode"] if ex.get("compile_mode") in _compile_modes else "default")
    )
    env_cstep = _env_bool("NOTHINGUP_TORCH_COMPILE_STEP")
    compile_step = env_cstep if env_cstep is not None else bool(ex.get("compile_step", False))

    _cg_modes = ("off", "auto", "step")
    cuda_graphs: Literal["off", "auto", "step"] = (
        _env_choice("NOTHINGUP_CUDA_GRAPHS", _cg_modes)  # type: ignore[assignment]
        or (ex["cuda_graphs"] if ex.get("cuda_graphs") in _cg_modes else "off")
    )

    _opt_modes = ("auto", "triton", "foreach", "eager")
    fused_optimizer: Literal["auto", "triton", "foreach", "eager"] = (
        _env_choice("NOTHINGUP_FUSED_OPTIM", _opt_modes)  # type: ignore[assignment]
        or (ex["fused_optimizer"] if ex.get("fused_optimizer") in _opt_modes else "auto")
    )

    _muon_modes = ("ns5", "polar_express")
    default_muon_ortho: Literal["ns5", "polar_express"] = "polar_express" if on_cuda else "ns5"
    muon_ortho: Literal["ns5", "polar_express"] = (
        _env_choice("NOTHINGUP_MUON_ORTHO", _muon_modes)  # type: ignore[assignment]
        or (ex["muon_ortho"] if ex.get("muon_ortho") in _muon_modes else default_muon_ortho)
    )

    env_fproj = _env_bool("NOTHINGUP_FUSED_PROJ")
    fused_projections = (
        env_fproj
        if env_fproj is not None
        else (bool(ex["fused_projections"]) if ("fused_projections" in ex and ex["fused_projections"] is not None) else bool(on_cuda))
    )

    _gb_modes = ("auto", "flat", "dict")
    grad_buffer: Literal["auto", "flat", "dict"] = (
        _env_choice("NOTHINGUP_GRAD_BUFFER", _gb_modes)  # type: ignore[assignment]
        or (ex["grad_buffer"] if ex.get("grad_buffer") in _gb_modes else "auto")
    )

    _ckpt_modes = ("off", "ffn_only", "cheap_ops", "full")
    selective_ckpt: Literal["off", "ffn_only", "cheap_ops", "full"] = (
        _env_choice("NOTHINGUP_SELECTIVE_CKPT", _ckpt_modes)  # type: ignore[assignment]
        or (ex["selective_ckpt"] if ex.get("selective_ckpt") in _ckpt_modes else "off")
    )

    env_goverlap = _env_bool("NOTHINGUP_GRAD_OVERLAP")
    if env_goverlap is True:
        grad_overlap: Literal["auto", "on", "off"] = "on"
    elif env_goverlap is False:
        grad_overlap = "off"
    elif ex.get("grad_overlap") in ("auto", "on", "off"):
        grad_overlap = ex["grad_overlap"]  # type: ignore[assignment]
    else:
        grad_overlap = "auto"

    _fp8_backends = ("auto", "torchao", "transformer_engine")
    fp8_backend: Literal["auto", "torchao", "transformer_engine"] = (
        _env_choice("NOTHINGUP_FP8_BACKEND", _fp8_backends)  # type: ignore[assignment]
        or (ex["fp8_backend"] if ex.get("fp8_backend") in _fp8_backends else "auto")
    )

    reg = registry or DEFAULT_REGISTRY
    selected = reg.resolve_all(policy=kernels_policy)

    return ExecutionProfile(
        kernels_policy=kernels_policy,
        dist_strategy=dist_strategy,
        grad_comm_dtype=grad_comm_dtype,
        sync_every=sync_every,
        ema_device=ema_device,
        defer_generative_evals=defer_generative_evals,
        tensor_core_align=tensor_core_align,
        selected_kernels=selected,
        compile_mode=compile_mode,
        compile_step=compile_step,
        cuda_graphs=cuda_graphs,
        fused_optimizer=fused_optimizer,
        muon_ortho=muon_ortho,
        fused_projections=fused_projections,
        grad_buffer=grad_buffer,
        selective_ckpt=selective_ckpt,
        grad_overlap=grad_overlap,
        fp8_backend=fp8_backend,
    )


_PROFILE_UNSET: Any = object()
_ACTIVE_PROFILE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "thorp_active_execution_profile",
    default=_PROFILE_UNSET,
)
# Process-level fallback so PyTorch C++ autograd worker threads (e.g. during
# activation-checkpointing backward recomputation) observe the same active
# ExecutionProfile as the forward thread.
_PROCESS_PROFILE: ExecutionProfile | None = None


def get_active_profile() -> ExecutionProfile | None:
    """Return the currently bound `ExecutionProfile` for this thread/context (or active process profile)."""
    val = _ACTIVE_PROFILE.get()
    if val is not _PROFILE_UNSET:
        return val
    return _PROCESS_PROFILE


@contextlib.contextmanager
def activate_profile(profile: ExecutionProfile | None) -> Iterator[ExecutionProfile | None]:
    """Bind `profile` as the active runtime `ExecutionProfile` so `distributed`, `liger`,
    `packing`, and `gpt_torch_ext` honor `execution:` settings without requiring `NOTHINGUP_*` env flags.
    """
    global _PROCESS_PROFILE
    prev_proc = _PROCESS_PROFILE
    _PROCESS_PROFILE = profile
    token = _ACTIVE_PROFILE.set(profile)
    try:
        yield profile
    finally:
        _ACTIVE_PROFILE.reset(token)
        _PROCESS_PROFILE = prev_proc


def check_tensor_core_alignment(model: Any, align: int | None) -> list[str]:
    """Return a list of unaligned GEMM-dominant `nn.Linear` layers inside `layers.*` if `align` is set.

    Fails fast before GPU hire when e.g. a SwiGLU intermediate dim like `1707` is not a
    multiple of `align` (16, 64, or 128), while exempting small per-head/expert scalar gate/router
    readouts (`b_proj`, `a_proj`, `router`) and `Mamba2.in_proj`'s fused `(2*d_inner + 2*d_state + H)`
    projection (`Mamba2.out_proj.in_features` still verifies `d_inner % align == 0`).
    """
    if align is None or align <= 1:
        return []
    import torch.nn as nn

    bad: list[str] = []
    for name, mod in model.named_modules():
        if not name.startswith("layers.") or not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if mod.in_features % align != 0:
            bad.append(f"{name} ({mod.in_features}x{mod.out_features}, in_features not multiple of {align})")
            continue
        if (
            leaf in ("b_proj", "a_proj", "router", "beta_proj", "forget_proj", "level_proj")
            and mod.out_features < align
        ) or mod.out_features <= 32:
            continue
        if name.endswith((".ssm.in_proj", ".mhc1.proj", ".mhc2.proj")):
            continue
        if mod.out_features % align != 0:
            bad.append(f"{name} ({mod.in_features}x{mod.out_features}, out_features not multiple of {align})")
    return bad


class AsyncCpuEma:
    """Race-free pinned-CPU EMA updater using pre-allocated staging buffers and CUDA events.

    Eliminates two classic bugs in naive `to("cpu", non_blocking=True) -> lerp_` loops:
      1. Allocates `pin_memory()` staging buffers once (enabling true async DMA without pageable fallback).
      2. Defers host-side `torch._foreach_lerp_` until `_copy_event.synchronize()` on the next EMA trigger
         (or `flush()` before checkpointing), while `wait_copy_done()` guards `master` in-place updates.
    """

    def __init__(self, device: Any, initial_weights: dict[str, Any] | None = None) -> None:
        import torch

        self._dev = torch.device(device)
        self._is_cuda = self._dev.type == "cuda" and torch.cuda.is_available()
        self._stream = torch.cuda.Stream(self._dev) if self._is_cuda else None
        self._copy_event = torch.cuda.Event() if self._is_cuda else None
        self._staging: dict[str, torch.Tensor] = {}
        self._pending_decay: float | None = None
        self.weights: dict[str, torch.Tensor] | None = dict(initial_weights) if initial_weights is not None else None

    def wait_copy_done(self) -> None:
        """Ensure any in-flight D2H DMA from `master` finishes before `master` is mutated in-place."""
        if self._is_cuda and self._pending_decay is not None and self._copy_event is not None:
            import torch

            torch.cuda.current_stream(self._dev).wait_event(self._copy_event)

    def flush(self) -> dict[str, Any] | None:
        """Synchronize any in-flight staged copy and apply its deferred CPU `_foreach_lerp_`."""
        if self._pending_decay is None or self.weights is None:
            return self.weights
        import torch

        if self._copy_event is not None:
            self._copy_event.synchronize()
        ek = list(self.weights)
        alpha = 1.0 - float(self._pending_decay)
        if len(ek) > 1:
            torch._foreach_lerp_([self.weights[k] for k in ek], [self._staging[k] for k in ek], alpha)
        else:
            for k in ek:
                self.weights[k].lerp_(self._staging[k], alpha)
        self._pending_decay = None
        return self.weights

    def step(self, master: dict[str, Any], decay: float) -> dict[str, Any]:
        """Initialize or schedule a race-free EMA update from `master`."""
        import torch

        with torch.no_grad():
            if self.weights is None:
                self.weights = {
                    k: (
                        v.detach().float().to("cpu").pin_memory()
                        if self._is_cuda
                        else v.detach().float().cpu().clone()
                    )
                    for k, v in master.items()
                }
                return self.weights

            # Apply any prior step's completed async DMA before reusing `_staging`
            self.flush()
            ek = list(self.weights)
            if self._is_cuda and self._stream is not None and self._copy_event is not None:
                if not self._staging:
                    self._staging = {
                        k: torch.empty_like(self.weights[k], device="cpu", pin_memory=True)
                        for k in ek
                    }
                self._stream.wait_stream(torch.cuda.current_stream(self._dev))
                with torch.cuda.stream(self._stream):
                    for k in ek:
                        src = master[k].detach()
                        if src.dtype != torch.float32:
                            src = src.float()
                        src.record_stream(self._stream)
                        self._staging[k].copy_(src, non_blocking=True)
                    self._copy_event.record(self._stream)
                self._pending_decay = float(decay)
            else:
                srcs = [master[k].detach().float().cpu() for k in ek]
                alpha = 1.0 - float(decay)
                if len(ek) > 1:
                    torch._foreach_lerp_([self.weights[k] for k in ek], srcs, alpha)
                else:
                    for k, s in zip(ek, srcs, strict=True):
                        self.weights[k].lerp_(s, alpha)
            return self.weights
