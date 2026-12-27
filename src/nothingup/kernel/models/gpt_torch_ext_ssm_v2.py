"""Second-generation linear-attention mixers (`KDA`, `LogLinearAttn`, `GDN2`) for `gpt_torch_ext`.

All optional `fla-core 0.6.1` CUDA kernels are probed lazily and cached at module scope so
`fla` is never imported at module import time and never imported inside `torch.compile`'d `forward()`.
Every mixer has an exact FP32 PyTorch reference, `<eos>` document-boundary isolation, and exact
incremental `forward_step` decoding with left-pad `valid_mask` support.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch import LayerCache
from nothingup.kernel.models.gpt_torch_ext_primitives import (
    RMSNorm,
    fused_linear_split,
    kernels,
)
from nothingup.kernel.models.gpt_torch_ext_ssm import (
    _doc_starts,
    _fla_rms_norm_gated_spec,
    causal_conv,
    delta_rule_channel_torch,
    l2norm,
)

_UNSET = object()
_FLA_CHUNK_KDA_CACHE: object = _UNSET
_FLA_FUSED_RECURRENT_KDA_CACHE: object = _UNSET
_FLA_CHUNK_LOG_LINEAR_CACHE: object = _UNSET
_FLA_CHUNK_GDN2_CACHE: object = _UNSET
_FLA_FUSED_RECURRENT_GDN2_CACHE: object = _UNSET


def _slot_value(slot: str) -> str | None:
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    return prof.selected_kernels.get(slot) if prof is not None else None


def fla_chunk_kda():
    """Cached `fla.ops.kda.chunk_kda` callable, or None when unavailable."""
    global _FLA_CHUNK_KDA_CACHE
    if _FLA_CHUNK_KDA_CACHE is _UNSET:
        try:
            from fla.ops.kda import chunk_kda  # type: ignore[import-not-found]

            _FLA_CHUNK_KDA_CACHE = chunk_kda
        except Exception:  # noqa: BLE001
            _FLA_CHUNK_KDA_CACHE = None
    return _FLA_CHUNK_KDA_CACHE


def fla_fused_recurrent_kda():
    """Cached `fla.ops.kda.fused_recurrent_kda` callable, or None when unavailable."""
    global _FLA_FUSED_RECURRENT_KDA_CACHE
    if _FLA_FUSED_RECURRENT_KDA_CACHE is _UNSET:
        try:
            from fla.ops.kda import fused_recurrent_kda  # type: ignore[import-not-found]

            _FLA_FUSED_RECURRENT_KDA_CACHE = fused_recurrent_kda
        except Exception:  # noqa: BLE001
            _FLA_FUSED_RECURRENT_KDA_CACHE = None
    return _FLA_FUSED_RECURRENT_KDA_CACHE


def fla_chunk_log_linear_attn():
    """Cached `fla.ops.log_linear_attn.chunk_log_linear_attn` callable, or None when unavailable."""
    global _FLA_CHUNK_LOG_LINEAR_CACHE
    if _FLA_CHUNK_LOG_LINEAR_CACHE is _UNSET:
        try:
            from fla.ops.log_linear_attn import chunk_log_linear_attn  # type: ignore[import-not-found]

            _FLA_CHUNK_LOG_LINEAR_CACHE = chunk_log_linear_attn
        except Exception:  # noqa: BLE001
            _FLA_CHUNK_LOG_LINEAR_CACHE = None
    return _FLA_CHUNK_LOG_LINEAR_CACHE


def fla_chunk_gdn2():
    """Cached `fla.ops.gdn2.chunk_gdn2` callable, or None when unavailable."""
    global _FLA_CHUNK_GDN2_CACHE
    if _FLA_CHUNK_GDN2_CACHE is _UNSET:
        try:
            from fla.ops.gdn2 import chunk_gdn2  # type: ignore[import-not-found]

            _FLA_CHUNK_GDN2_CACHE = chunk_gdn2
        except Exception:  # noqa: BLE001
            _FLA_CHUNK_GDN2_CACHE = None
    return _FLA_CHUNK_GDN2_CACHE


def fla_fused_recurrent_gdn2():
    """Cached `fla.ops.gdn2.fused_recurrent_gdn2` callable, or None when unavailable."""
    global _FLA_FUSED_RECURRENT_GDN2_CACHE
    if _FLA_FUSED_RECURRENT_GDN2_CACHE is _UNSET:
        try:
            from fla.ops.gdn2 import fused_recurrent_gdn2  # type: ignore[import-not-found]

            _FLA_FUSED_RECURRENT_GDN2_CACHE = fused_recurrent_gdn2
        except Exception:  # noqa: BLE001
            _FLA_FUSED_RECURRENT_GDN2_CACHE = None
    return _FLA_FUSED_RECURRENT_GDN2_CACHE


def _kda_kernel_enabled() -> bool:
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        ks = {k.strip() for k in raw.split(",") if k.strip()}
        return "kda" in ks or "delta" in ks
    return _slot_value("kda_rule") == "fla_chunk_kda" or "delta" in kernels()


def _log_linear_kernel_enabled() -> bool:
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        return "log_linear" in {k.strip() for k in raw.split(",") if k.strip()}
    return _slot_value("log_linear_attn") == "fla_chunk_log_linear_attn"


def _gdn2_kernel_enabled() -> bool:
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        return "gdn2" in {k.strip() for k in raw.split(",") if k.strip()}
    return _slot_value("gdn2_rule") == "fla_chunk_gdn2"


def _compute_dtype(t: torch.Tensor) -> torch.dtype:
    return t.dtype if t.dtype in (torch.bfloat16, torch.float16) else torch.float32


# ---------------------------------------------------------------- A. KDA CUDA Kernel Path (Arm 1)


def kda_fla_or_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk: int = 16,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    _force_torch: bool = False,
):
    """Kimi Delta Attention dispatching to `fla.ops.kda.{chunk_kda,fused_recurrent_kda}` on CUDA.

    Falls back to `delta_rule_channel_torch` on CPU, when `_force_torch=True`, or when KDA kernels
    are unavailable or disabled. When `cu_seqlens` is supplied, `(B, T, ...)` inputs are flattened to
    `(1, B*T, ...)` as required by `fla-core 0.6.1`.
    """
    if not _force_torch and q.is_cuda and _kda_kernel_enabled():
        B, T, H, Dk = q.shape
        Dv = v.shape[-1]
        cdtype = _compute_dtype(v)
        k_scale = (Dk**-0.5) if use_qk_l2norm_in_kernel else 1.0
        init_s = initial_state.float().contiguous() if initial_state is not None else None
        q_in = q.to(cdtype)
        k_in = k.to(cdtype)
        v_in = v.to(cdtype)
        g_in = g.float()
        beta_in = beta.float()

        if T == 1 and init_s is not None and cu_seqlens is None:
            rec_k = fla_fused_recurrent_kda()
            if rec_k is not None:
                starts = _doc_starts(doc_ids)
                if starts is not None:
                    g_in = torch.where(starts[..., None, None], torch.full_like(g_in, -40.0), g_in)
                out, final_s = rec_k(
                    q_in,
                    k_in,
                    v_in,
                    g_in,
                    beta_in,
                    scale=k_scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=False,
                )
                if return_final_state:
                    return out, (
                        final_s.float()
                        if final_s is not None
                        else torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
                    )
                return out

        chunk_k = fla_chunk_kda()
        if chunk_k is not None:
            if cu_seqlens is not None:
                out, final_s = chunk_k(
                    q_in.reshape(1, B * T, H, Dk),
                    k_in.reshape(1, B * T, H, Dk),
                    v_in.reshape(1, B * T, H, Dv),
                    g_in.reshape(1, B * T, H, Dk),
                    beta_in.reshape(1, B * T, H),
                    scale=k_scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=False,
                    cu_seqlens=cu_seqlens,
                )
                out = out.reshape(B, T, H, Dv)
            else:
                starts = _doc_starts(doc_ids)
                if starts is not None:
                    g_in = torch.where(starts[..., None, None], torch.full_like(g_in, -40.0), g_in)
                out, final_s = chunk_k(
                    q_in,
                    k_in,
                    v_in,
                    g_in,
                    beta_in,
                    scale=k_scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=False,
                )
            if return_final_state:
                return out, (
                    final_s.float()
                    if final_s is not None
                    else torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
                )
            return out

    return delta_rule_channel_torch(
        q,
        k,
        v,
        g,
        beta,
        chunk=chunk,
        doc_ids=doc_ids,
        initial_state=initial_state,
        return_final_state=return_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


# ---------------------------------------------------------------- B. Log-Linear Attention (Arm 5)


def _ll_segsum(x: torch.Tensor) -> torch.Tensor:
    """(..., T) -> (..., T, T): cumulative decay over (j, i] for j <= i, -inf above the diagonal."""
    T = x.shape[-1]
    x_cumsum = torch.cumsum(x, dim=-1)
    x_segsum = x_cumsum[..., :, None] - x_cumsum[..., None, :]
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
    return x_segsum.masked_fill(~mask, -float("inf"))


def _construct_level_mask(level: int, level_scales_ht: torch.Tensor) -> torch.Tensor:
    """Binary-interval (Fenwick) mask matching `fla.ops.log_linear_attn.naive.construct_level_mask`."""
    T = level_scales_ht.shape[-1]
    if level == 0:
        return torch.diag_embed(level_scales_ht[..., 0, :])
    idx_i = torch.arange(T, device=level_scales_ht.device)[:, None]
    idx_j = torch.arange(T, device=level_scales_ht.device)[None, :]
    half = 1 << (level - 1)
    span = 1 << level
    base = idx_i - (idx_i % half)
    cond = (idx_i % span >= half) & (idx_j + half >= base) & (idx_j < base)
    vals = level_scales_ht[..., level, :].unsqueeze(-1).expand(*level_scales_ht.shape[:-2], T, T)
    return torch.where(cond, vals, torch.zeros((), device=level_scales_ht.device, dtype=level_scales_ht.dtype))


def _construct_H_matrix(g_bh_t: torch.Tensor, level_scales_bh_lt: torch.Tensor) -> torch.Tensor:
    """Hierarchical decay-weighted mask matrix `H` matching `fla.ops.log_linear_attn.naive.construct_H_matrix`."""
    T = g_bh_t.shape[-1]
    A = torch.exp(_ll_segsum(g_bh_t))
    H_mat = torch.zeros_like(A)
    num_levels = min(level_scales_bh_lt.shape[-2], int(math.ceil(math.log2(max(T, 1)))) + 1)
    for level in range(num_levels):
        H_mat = H_mat + A * _construct_level_mask(level, level_scales_bh_lt)
    return H_mat


def log_linear_attn_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    level_scales: torch.Tensor,
    *,
    scale: float | None = None,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference matching `fla.ops.log_linear_attn.naive.naive_log_linear_attn`.

    Args:
        q: `[B, T, G, K]`
        k: `[B, T, G, K]`
        v: `[B, T, H, V]` (`H % G == 0`)
        g: `[B, T, H]` log-decay per head
        level_scales: `[B, T, H, L]` positive level scales
        scale: score scale; defaults to `K ** -0.5` when None
        doc_ids: optional `[B, T]` integer document IDs for exact cross-document isolation
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    B, T, G, K = k.shape
    H = v.shape[2]
    if H % G != 0:
        raise ValueError(f"Number of value heads (H={H}) must be divisible by key/query heads (G={G}).")
    out_dtype = v.dtype
    qf, kf, vf, gf, lf = (t.float() for t in (q, k, v, g, level_scales))
    if G != H:
        rep = H // G
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)
    # Build A safely across document boundaries when doc_ids is present by zeroing cross-doc H entries
    # and indexing Fenwick intervals locally from 0 within each packed document (matching fla cu_seqlens).
    if doc_ids is not None:
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # (B, T, T)
        starts = _doc_starts(doc_ids)
        if starts is not None:
            gf = torch.where(starts.unsqueeze(-1), torch.zeros_like(gf), gf)
        g_bh_t = gf.permute(0, 2, 1)
        g_cs = torch.cumsum(g_bh_t, dim=-1)
        seg = g_cs[..., :, None] - g_cs[..., None, :]
        tril = torch.tril(torch.ones(T, T, device=gf.device, dtype=torch.bool))
        valid = tril & same_doc.unsqueeze(1)
        A = torch.exp(seg.masked_fill(~valid, -float("inf")))

        # Local per-document token position `0, 1, ...` matching `chunk_log_linear_attn(..., cu_seqlens=...)`.
        t_idx = torch.arange(T, device=gf.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        boundary = starts if starts is not None else torch.zeros_like(doc_ids, dtype=torch.bool)
        doc_start = torch.where(boundary, t_idx, torch.zeros_like(t_idx)).cummax(dim=-1).values
        local_pos = t_idx - doc_start  # (B, T)
        li_i = local_pos[:, None, :, None]  # (B, 1, T, 1)
        lj_j = local_pos[:, None, None, :]  # (B, 1, 1, T)

        l_bh_lt = lf.permute(0, 2, 3, 1)  # (B, H, L, T)
        H_mat = torch.zeros_like(A)
        num_levels = min(l_bh_lt.shape[-2], int(math.ceil(math.log2(max(T, 1)))) + 1)
        for level in range(num_levels):
            if level == 0:
                lmask = torch.diag_embed(l_bh_lt[..., 0, :])
            else:
                half = 1 << (level - 1)
                span = 1 << level
                base = li_i - (li_i % half)
                cond = (li_i % span >= half) & (lj_j + half >= base) & (lj_j < base) & same_doc.unsqueeze(1)
                vals = l_bh_lt[..., level, :].unsqueeze(-1).expand(B, H, T, T)
                lmask = torch.where(cond, vals, torch.zeros((), device=gf.device, dtype=l_bh_lt.dtype))
            H_mat = H_mat + A * lmask
    else:
        H_mat = _construct_H_matrix(gf.permute(0, 2, 1), lf.permute(0, 2, 3, 1))
    M = torch.einsum("bhij,bihk,bjhk->bhij", H_mat, qf, kf)
    out = torch.einsum("bhij,bjhv->bihv", M, vf) * scale
    return out.to(out_dtype)


def log_linear_fla_or_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    level_scales: torch.Tensor,
    *,
    scale: float | None = None,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    _force_torch: bool = False,
) -> torch.Tensor:
    """Log-linear attention dispatching to `fla.ops.log_linear_attn.chunk_log_linear_attn` on CUDA."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if not _force_torch and q.is_cuda and _log_linear_kernel_enabled():
        B, T, G, K = q.shape
        H, V = v.shape[2], v.shape[3]
        if K % 64 == 0 and V > 0 and (V & (V - 1)) == 0:
            chunk_k = fla_chunk_log_linear_attn()
            if chunk_k is not None:
                L = level_scales.shape[-1]
                cdtype = _compute_dtype(v)
                q_in = q.to(cdtype)
                k_in = k.to(cdtype)
                v_in = v.to(cdtype)
                g_in = g.float()
                l_in = level_scales.to(cdtype)
                if cu_seqlens is not None:
                    out, _ = chunk_k(
                        q_in.reshape(1, B * T, G, K),
                        k_in.reshape(1, B * T, G, K),
                        v_in.reshape(1, B * T, H, V),
                        g_in.reshape(1, B * T, H),
                        l_in.reshape(1, B * T, H, L),
                        cu_seqlens=cu_seqlens,
                        scale=scale,
                    )
                    return out.reshape(B, T, H, V)
                starts = _doc_starts(doc_ids)
                if starts is not None:
                    g_in = torch.where(starts.unsqueeze(-1), torch.full_like(g_in, -40.0), g_in)
                out, _ = chunk_k(q_in, k_in, v_in, g_in, l_in, scale=scale)
                return out
    return log_linear_attn_torch(q, k, v, g, level_scales, scale=scale, doc_ids=doc_ids)


class LogLinearAttn(nn.Module):
    """Log-Linear Attention mixer (Arm 5) with exact `O(log T)` Fenwick `forward_step`."""

    def __init__(self, cfg, e: dict):
        super().__init__()
        m = e.get("log_linear") or {}
        W = cfg.width
        self.H = int(m.get("heads") or cfg.heads)
        self.G = int(m.get("kv_heads") or self.H)
        if self.H % self.G != 0:
            raise ValueError(f"log_linear.kv_heads ({self.G}) must divide heads ({self.H}).")
        self.D = int(m.get("head_dim") or e.get("head_dim") or max(4, W // self.H))
        self.K_conv = int(m.get("d_conv", 4))
        self.max_levels = int(m.get("max_levels", 16))
        if self.max_levels < 1:
            raise ValueError(f"log_linear.max_levels must be >= 1, got {self.max_levels}.")
        g_inner = self.G * self.D
        h_inner = self.H * self.D
        conv_dim = 2 * g_inner + h_inner
        self.q_proj = nn.Linear(W, g_inner, bias=False)
        self.k_proj = nn.Linear(W, g_inner, bias=False)
        self.v_proj = nn.Linear(W, h_inner, bias=False)
        self.a_proj = nn.Linear(W, self.H, bias=False)
        self.level_proj = nn.Linear(W, self.H * self.max_levels, bias=False)
        self.z_proj = nn.Linear(W, h_inner, bias=False)
        self.conv_w = nn.Parameter(torch.randn(conv_dim, self.K_conv, 1) / math.sqrt(self.K_conv))
        self.conv_b = nn.Parameter(torch.zeros(conv_dim))
        self.A_log = nn.Parameter(torch.log(torch.rand(self.H) * 15 + 1))
        dt0 = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))
        self.norm = RMSNorm(self.D)
        self.out_proj = nn.Linear(h_inner, W, bias=False)
        # Pre-warm optional CUDA/FLA probes in __init__ to avoid Dynamo graph breaks in forward().
        self._fla_rng_fn = None
        if torch.cuda.is_available():
            from nothingup.kernel import triton_kernels as _tk

            _tk.has_cuda_causal_conv1d()
            _tk.has_triton()
            if _tk.has_triton():
                _tk._ensure_conv_custom_op()
            fla_chunk_log_linear_attn()
            rng_fn, rng_kind = _fla_rms_norm_gated_spec()
            if rng_fn is not None and rng_kind == "gated":
                self._fla_rng_fn = rng_fn

    def _apply_gated_norm(self, o: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if (
            o.is_cuda
            and self._fla_rng_fn is not None
            and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            and _log_linear_kernel_enabled()
        ):
            w_norm = self.norm.weight.to(o.dtype) if self.norm.weight.dtype != o.dtype else self.norm.weight
            return self._fla_rng_fn(o, z, w_norm, None, activation="silu", eps=self.norm.eps)
        return self.norm(o) * F.silu(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, G, D = self.H, self.G, self.D
        q_raw, k_raw, v_raw, a_raw, level_raw, z_raw = fused_linear_split(
            self,
            "_fused_in",
            x,
            (self.q_proj, self.k_proj, self.v_proj, self.a_proj, self.level_proj, self.z_proj),
        )
        qkv_raw = torch.cat([q_raw, k_raw, v_raw], dim=-1)
        qkv = causal_conv(qkv_raw, self.conv_w, self.conv_b, self.K_conv, doc_ids=doc_ids, silu=True)
        g_inner = G * D
        h_inner = H * D
        q_c, k_c, v_c = torch.split(qkv, [g_inner, g_inner, h_inner], dim=-1)
        q = l2norm(q_c.reshape(B, T, G, D).float())
        k = l2norm(k_c.reshape(B, T, G, D).float())
        v = v_c.reshape(B, T, H, D)
        g = -torch.exp(self.A_log.float()) * F.softplus(a_raw.float() + self.dt_bias.float())
        L = min(self.max_levels, max(1, int(math.ceil(math.log2(max(T, 1)))) + 1))
        level_scales = F.softplus(level_raw.float()).reshape(B, T, H, self.max_levels)[..., :L]
        o = log_linear_fla_or_torch(
            q,
            k,
            v,
            g,
            level_scales,
            scale=D**-0.5,
            doc_ids=doc_ids,
            cu_seqlens=cu_seqlens,
        ).to(x.dtype)
        z = z_raw.reshape(B, T, H, D)
        return self.out_proj(self._apply_gated_norm(o, z).reshape(B, T, h_inner))

    def _fenwick_step_shared(
        self,
        qt: torch.Tensor,
        kt: torch.Tensor,
        vt: torch.Tensor,
        gt: torch.Tensor,
        lt: torch.Tensor,
        buckets: list[torch.Tensor | None],
        decays: list[torch.Tensor | None],
        count: int,
        scale: float,
    ) -> tuple[torch.Tensor, int]:
        """Single exact Fenwick-tree step when every batch row shares the same token index `count`."""
        decay_f = torch.exp(gt)[..., None, None]  # (B, H, 1, 1)
        for ell, bkt in enumerate(buckets):
            if bkt is not None:
                buckets[ell] = bkt * decay_f
                if decays[ell] is not None:
                    decays[ell] = decays[ell] + gt

        # Level 0 (diagonal self-attention term).
        qk_self = (qt * kt).sum(dim=-1, keepdim=True)  # (B, H, 1)
        o_t = lt[..., 0:1] * qk_self * vt  # (B, H, D)

        # Higher dyadic levels matching `construct_level_mask`: active bit `ell` of `count` -> level `ell + 1`.
        max_l = lt.shape[-1]
        for ell in range(min(len(buckets), max_l - 1)):
            if ((count >> ell) & 1) and buckets[ell] is not None:
                # (B, H, 1, D) @ (B, H, D, D) -> (B, H, D)
                contrib = (qt.unsqueeze(-2) @ buckets[ell]).squeeze(-2)
                o_t = o_t + lt[..., ell + 1 : ell + 2] * contrib

        # Carry-merge current token's KV outer product into the binary counter.
        carry = kt.unsqueeze(-1) * vt.unsqueeze(-2)  # (B, H, D, D)
        ell = 0
        while (count >> ell) & 1:
            if ell >= len(buckets):
                buckets.append(None)
                decays.append(None)
            prev = buckets[ell]
            if prev is not None:
                carry = prev + carry
            buckets[ell] = None
            decays[ell] = None
            ell += 1
        while ell >= len(buckets):
            buckets.append(None)
            decays.append(None)
        buckets[ell] = carry
        decays[ell] = torch.zeros_like(gt)
        return o_t * scale, count + 1

    def _fenwick_step_per_batch(
        self,
        qt: torch.Tensor,
        kt: torch.Tensor,
        vt: torch.Tensor,
        gt: torch.Tensor,
        lt: torch.Tensor,
        vm_t: torch.Tensor | None,
        buckets: list[torch.Tensor | None],
        decays: list[torch.Tensor | None],
        counts: list[int],
        scale: float,
    ) -> torch.Tensor:
        """Exact per-batch Fenwick-tree step for diverged sequence lengths (left-padding `valid_mask`)."""
        B, H, D = vt.shape
        max_l = lt.shape[-1]
        out_rows: list[torch.Tensor] = []
        valid_flags = [True] * B if vm_t is None else [bool(vm_t[b].item()) for b in range(B)]

        for b in range(B):
            qb = qt[b]  # (H, D)
            kb = kt[b]
            vb = vt[b]
            gb = gt[b]  # (H,)
            lb = lt[b]  # (H, L)
            qk_self = (qb * kb).sum(dim=-1, keepdim=True)
            ob = lb[..., 0:1] * qk_self * vb

            if not valid_flags[b]:
                out_rows.append(ob * scale)
                continue

            i_b = counts[b]
            decay_b = torch.exp(gb)[..., None, None]  # (H, 1, 1)
            for ell in range(len(buckets)):
                bkt = buckets[ell]
                if bkt is not None and ((i_b >> ell) & 1):
                    updated = bkt.clone()
                    updated[b] = bkt[b] * decay_b
                    buckets[ell] = updated
                    if decays[ell] is not None:
                        d_upd = decays[ell].clone()
                        d_upd[b] = d_upd[b] + gb
                        decays[ell] = d_upd

            for ell in range(min(len(buckets), max_l - 1)):
                bkt = buckets[ell]
                if ((i_b >> ell) & 1) and bkt is not None:
                    contrib = (qb.unsqueeze(-2) @ bkt[b]).squeeze(-2)
                    ob = ob + lb[..., ell + 1 : ell + 2] * contrib

            carry = kb.unsqueeze(-1) * vb.unsqueeze(-2)  # (H, D, D)
            ell = 0
            while (i_b >> ell) & 1:
                while ell >= len(buckets):
                    buckets.append(None)
                    decays.append(None)
                bkt = buckets[ell]
                if bkt is not None:
                    carry = bkt[b] + carry
                ell += 1
            while ell >= len(buckets):
                buckets.append(None)
                decays.append(None)
            # Clear lower merged bits for row `b` and store `carry` at bit `ell`.
            for clear_ell in range(ell):
                bkt = buckets[clear_ell]
                if bkt is not None and ((i_b >> clear_ell) & 1):
                    cleared = bkt.clone()
                    cleared[b] = 0.0
                    buckets[clear_ell] = cleared
                    if decays[clear_ell] is not None:
                        d_clr = decays[clear_ell].clone()
                        d_clr[b] = 0.0
                        decays[clear_ell] = d_clr
            target = buckets[ell]
            if target is None:
                target = torch.zeros((B, H, D, D), dtype=torch.float32, device=vt.device)
                d_tgt = torch.zeros((B, H), dtype=torch.float32, device=vt.device)
            else:
                target = target.clone()
                d_tgt = (
                    decays[ell].clone()
                    if decays[ell] is not None
                    else torch.zeros((B, H), dtype=torch.float32, device=vt.device)
                )
            target[b] = carry
            d_tgt[b] = 0.0
            buckets[ell] = target
            decays[ell] = d_tgt
            counts[b] = i_b + 1
            out_rows.append(ob * scale)

        return torch.stack(out_rows, dim=0)

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact `O(log T)` Fenwick-tree incremental decoding step matching `forward`.

        Uses `cache.delta_conv_state` for the depthwise causal conv and `cache.log_linear_state`
        (via `getattr`/`setattr`) storing `{"buckets", "decays", "count"}` (plus `"counts"` when
        batch elements diverge under left-padding `valid_mask`).
        """
        B, T, _ = x.shape
        H, G, D, K = self.H, self.G, self.D, self.K_conv
        g_inner = G * D
        h_inner = H * D
        conv_dim = 2 * g_inner + h_inner
        raw_qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)
        has_pad = valid_mask is not None and not bool(valid_mask.all())
        if not has_pad:
            if cache.delta_conv_state is None:
                conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
            else:
                conv_in = torch.cat([cache.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
            cache.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
            qkv = F.silu(
                F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2)
            )
        else:
            assert valid_mask is not None
            buf = (
                torch.zeros((B, conv_dim, max(0, K - 1)), dtype=raw_qkv.dtype, device=x.device)
                if cache.delta_conv_state is None
                else cache.delta_conv_state
            )
            wf = self.conv_w.reshape(conv_dim, K).to(raw_qkv.dtype)
            bf = self.conv_b.to(raw_qkv.dtype)
            conv_outs = []
            for t in range(T):
                xt = raw_qkv[:, t, :]
                win = torch.cat([buf, xt.unsqueeze(-1)], dim=-1) if K > 1 else xt.unsqueeze(-1)
                yt = F.silu((win * wf.unsqueeze(0)).sum(dim=-1) + bf.unsqueeze(0))
                conv_outs.append(yt)
                if K > 1:
                    vt = valid_mask[:, t].view(B, 1, 1)
                    buf = torch.where(vt, win[:, :, 1:], buf)
            cache.delta_conv_state = buf
            qkv = torch.stack(conv_outs, dim=1)

        q_c, k_c, v_c = torch.split(qkv, [g_inner, g_inner, h_inner], dim=-1)
        q = l2norm(q_c.reshape(B, T, G, D).float())
        k = l2norm(k_c.reshape(B, T, G, D).float())
        if G != H:
            rep = H // G
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        v = v_c.reshape(B, T, H, D).float()
        g = -torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        level_scales = F.softplus(self.level_proj(x).float()).reshape(B, T, H, self.max_levels)

        state = getattr(cache, "log_linear_state", None)
        if state is None:
            state = {"buckets": [], "decays": [], "count": 0, "counts": None}
        buckets: list[torch.Tensor | None] = state["buckets"]
        decays: list[torch.Tensor | None] = state["decays"]
        count: int = int(state["count"])
        counts: list[int] | None = state.get("counts")
        scale = D**-0.5

        outs = []
        for t in range(T):
            use_per_batch = has_pad or (counts is not None)
            if not use_per_batch:
                ot, count = self._fenwick_step_shared(
                    q[:, t], k[:, t], v[:, t], g[:, t], level_scales[:, t], buckets, decays, count, scale
                )
            else:
                if counts is None:
                    counts = [count] * B
                vm_t = valid_mask[:, t] if valid_mask is not None else None
                ot = self._fenwick_step_per_batch(
                    q[:, t], k[:, t], v[:, t], g[:, t], level_scales[:, t], vm_t, buckets, decays, counts, scale
                )
                count = max(counts) if counts else count
            outs.append(ot)

        state["buckets"] = buckets
        state["decays"] = decays
        state["count"] = count
        state["counts"] = counts
        setattr(cache, "log_linear_state", state)  # noqa: B010 - LayerCache extension in parallel WS1

        o = torch.stack(outs, dim=1).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, h_inner))


# ---------------------------------------------------------------- C. Gated DeltaNet-2 (Arm 6)


def gdn2_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    *,
    scale: float | None = None,
    doc_ids: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
):
    """Exact token-by-token PyTorch reference matching `fla.ops.gdn2.naive.naive_recurrent_gdn2`.

    Recurrence on `S` of shape `[B, H, K, V]`:
        S_t = (I - k_t (b_t * k_t)^T) Diag(exp(g_t)) S_{t-1} + k_t (w_t * v_t)^T
    Setting `b = w = beta` recovers KDA.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    out_dtype = v.dtype
    qf, kf, vf, gf, bf, wf = (t.transpose(1, 2).contiguous().float() for t in (q, k, v, g, b, w))
    if use_qk_l2norm_in_kernel:
        qf = l2norm(qf)
        kf = l2norm(kf)
    B, H, T, K = kf.shape
    V = vf.shape[-1]
    starts = _doc_starts(doc_ids)
    o = torch.zeros(B, H, T, V, device=vf.device, dtype=torch.float32)
    h = (
        initial_state.to(torch.float32).clone()
        if initial_state is not None
        else torch.zeros(B, H, K, V, device=vf.device, dtype=torch.float32)
    )
    qf = qf * scale

    for t in range(T):
        if starts is not None and t > 0:
            h = torch.where(starts[:, t].view(B, 1, 1, 1), torch.zeros_like(h), h)
        b_q = qf[:, :, t]  # [B, H, K]
        b_k = kf[:, :, t]  # [B, H, K]
        b_v = vf[:, :, t]  # [B, H, V]
        b_g = gf[:, :, t]  # [B, H, K]
        b_b = bf[:, :, t]  # [B, H, K]
        b_w = wf[:, :, t]  # [B, H, V]

        h = h * b_g.exp().unsqueeze(-1)
        erase = ((b_b * b_k).unsqueeze(-1) * h).sum(-2)  # [B, H, V]
        v_new = b_w * b_v - erase  # [B, H, V]
        h = h + b_k.unsqueeze(-1) * v_new.unsqueeze(-2)
        o[:, :, t] = (b_q.unsqueeze(-1) * h).sum(-2)

    o = o.transpose(1, 2).contiguous().to(out_dtype)
    if return_final_state:
        return o, h
    return o


def gdn2_fla_or_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    *,
    scale: float | None = None,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    _force_torch: bool = False,
):
    """GDN-2 dispatching to `fla.ops.gdn2.{chunk_gdn2,fused_recurrent_gdn2}` on CUDA.

    Always passes `chunk_size=64` to `chunk_gdn2`, enforces float32 `initial_state`, and flattens
    `(B, T, ...)` to `(1, B*T, ...)` when `cu_seqlens` is provided.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if not _force_torch and q.is_cuda and _gdn2_kernel_enabled():
        B, T, H, K = q.shape
        V = v.shape[-1]
        cdtype = _compute_dtype(v)
        init_s = initial_state.float().contiguous() if initial_state is not None else None
        q_in = q.to(cdtype)
        k_in = k.to(cdtype)
        v_in = v.to(cdtype)
        g_in = g.float()
        b_in = b.to(cdtype)
        w_in = w.to(cdtype)

        if T == 1 and init_s is not None and cu_seqlens is None:
            rec_k = fla_fused_recurrent_gdn2()
            if rec_k is not None:
                starts = _doc_starts(doc_ids)
                if starts is not None:
                    g_in = torch.where(starts[..., None, None], torch.full_like(g_in, -40.0), g_in)
                out, final_s = rec_k(
                    q_in,
                    k_in,
                    v_in,
                    g_in,
                    b_in,
                    w_in,
                    scale=scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=False,
                )
                if return_final_state:
                    return out, (
                        final_s.float()
                        if final_s is not None
                        else torch.zeros((B, H, K, V), device=q.device, dtype=torch.float32)
                    )
                return out

        chunk_k = fla_chunk_gdn2()
        if chunk_k is not None:
            if cu_seqlens is not None:
                out, final_s = chunk_k(
                    q_in.reshape(1, B * T, H, K),
                    k_in.reshape(1, B * T, H, K),
                    v_in.reshape(1, B * T, H, V),
                    g_in.reshape(1, B * T, H, K),
                    b_in.reshape(1, B * T, H, K),
                    w_in.reshape(1, B * T, H, V),
                    scale=scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=False,
                    cu_seqlens=cu_seqlens,
                    chunk_size=64,
                )
                out = out.reshape(B, T, H, V)
            else:
                starts = _doc_starts(doc_ids)
                if starts is not None:
                    g_in = torch.where(starts[..., None, None], torch.full_like(g_in, -40.0), g_in)
                out, final_s = chunk_k(
                    q_in,
                    k_in,
                    v_in,
                    g_in,
                    b_in,
                    w_in,
                    scale=scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=False,
                    chunk_size=64,
                )
            if return_final_state:
                return out, (
                    final_s.float()
                    if final_s is not None
                    else torch.zeros((B, H, K, V), device=q.device, dtype=torch.float32)
                )
            return out

    return gdn2_torch(
        q,
        k,
        v,
        g,
        b,
        w,
        scale=scale,
        doc_ids=doc_ids,
        initial_state=initial_state,
        return_final_state=return_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


class GDN2(nn.Module):
    """Gated DeltaNet-2 mixer (Arm 6): decoupled channel-wise erase (`b_t`) and write (`w_t`) gates."""

    def __init__(self, cfg, e: dict):
        super().__init__()
        m = e.get("gdn2") or e.get("deltanet") or {}
        W = cfg.width
        self.H = int(m.get("heads") or cfg.heads)
        self.D = int(m.get("head_dim") or e.get("head_dim") or max(4, W // self.H))
        self.K = int(m.get("d_conv", 4))
        self.allow_neg_eigval = bool(m.get("allow_neg_eigval", True))
        inner = self.H * self.D
        self.qkv = nn.Linear(W, 3 * inner, bias=False)
        self.b_proj = nn.Linear(W, inner, bias=False)
        self.w_proj = nn.Linear(W, inner, bias=False)
        self.a_proj = nn.Linear(W, inner, bias=False)
        self.z_proj = nn.Linear(W, inner, bias=False)
        self.conv_w = nn.Parameter(torch.randn(3 * inner, self.K, 1) / math.sqrt(self.K))
        self.conv_b = nn.Parameter(torch.zeros(3 * inner))
        self.A_log = nn.Parameter(torch.log(torch.rand(inner) * 15 + 1))
        dt0 = torch.exp(torch.rand(inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))
        self.norm = RMSNorm(self.D)
        self.out_proj = nn.Linear(inner, W, bias=False)
        # Pre-warm optional CUDA/FLA probes in __init__ to prevent Dynamo graph breaks in forward().
        self._fla_rng_fn = None
        if torch.cuda.is_available():
            from nothingup.kernel import triton_kernels as _tk

            _tk.has_cuda_causal_conv1d()
            _tk.has_triton()
            if _tk.has_triton():
                _tk._ensure_conv_custom_op()
            fla_chunk_gdn2()
            fla_fused_recurrent_gdn2()
            rng_fn, rng_kind = _fla_rms_norm_gated_spec()
            if rng_fn is not None and rng_kind == "gated":
                self._fla_rng_fn = rng_fn

    def _apply_gated_norm(self, o: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if (
            o.is_cuda
            and self._fla_rng_fn is not None
            and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            and _gdn2_kernel_enabled()
        ):
            w_norm = self.norm.weight.to(o.dtype) if self.norm.weight.dtype != o.dtype else self.norm.weight
            return self._fla_rng_fn(o, z, w_norm, None, activation="silu", eps=self.norm.eps)
        return self.norm(o) * F.silu(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.H, self.D
        qkv_raw, z_raw, a_raw, b_raw, w_raw = fused_linear_split(
            self,
            "_fused_in",
            x,
            (self.qkv, self.z_proj, self.a_proj, self.b_proj, self.w_proj),
        )
        qkv = causal_conv(qkv_raw, self.conv_w, self.conv_b, self.K, doc_ids=doc_ids, silu=True)
        q, k, v = (t.reshape(B, T, H, D) for t in torch.chunk(qkv, 3, dim=-1))
        b_scale = 2.0 if self.allow_neg_eigval else 1.0
        b = (b_scale * torch.sigmoid(b_raw.float())).reshape(B, T, H, D)
        w = torch.sigmoid(w_raw.float()).reshape(B, T, H, D)
        g = torch.clamp(-torch.exp(self.A_log.float()) * F.softplus(a_raw.float() + self.dt_bias.float()), min=-5.0)
        g = g.reshape(B, T, H, D)
        use_in_k_l2 = bool(q.is_cuda and _gdn2_kernel_enabled())
        if not use_in_k_l2:
            q, k = l2norm(q.float()), l2norm(k.float())
        o = gdn2_fla_or_torch(
            q,
            k,
            v,
            g,
            b,
            w,
            scale=D**-0.5,
            doc_ids=doc_ids,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_in_k_l2,
        ).to(x.dtype)
        z = z_raw.reshape(B, T, H, D)
        return self.out_proj(self._apply_gated_norm(o, z).reshape(B, T, H * D))

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact `O(1)` recurrent GDN-2 step updating `cache.delta_conv_state` and `cache.delta_state`."""
        B, T, _ = x.shape
        H, D, K = self.H, self.D, self.K
        conv_dim = 3 * H * D
        raw_qkv = self.qkv(x)
        has_pad = valid_mask is not None and not bool(valid_mask.all())
        if not has_pad:
            if cache.delta_conv_state is None:
                conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
            else:
                conv_in = torch.cat([cache.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
            cache.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
            qkv = F.silu(
                F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2)
            )
        else:
            assert valid_mask is not None
            buf = (
                torch.zeros((B, conv_dim, max(0, K - 1)), dtype=raw_qkv.dtype, device=x.device)
                if cache.delta_conv_state is None
                else cache.delta_conv_state
            )
            wf = self.conv_w.reshape(conv_dim, K).to(raw_qkv.dtype)
            bf = self.conv_b.to(raw_qkv.dtype)
            conv_outs = []
            for t in range(T):
                xt = raw_qkv[:, t, :]
                win = torch.cat([buf, xt.unsqueeze(-1)], dim=-1) if K > 1 else xt.unsqueeze(-1)
                yt = F.silu((win * wf.unsqueeze(0)).sum(dim=-1) + bf.unsqueeze(0))
                conv_outs.append(yt)
                if K > 1:
                    vt = valid_mask[:, t].view(B, 1, 1)
                    buf = torch.where(vt, win[:, :, 1:], buf)
            cache.delta_conv_state = buf
            qkv = torch.stack(conv_outs, dim=1)

        q, k, v = (t.reshape(B, T, H, D) for t in torch.chunk(qkv, 3, dim=-1))
        q, k, v = l2norm(q.float()), l2norm(k.float()), v.float()
        b_scale = 2.0 if self.allow_neg_eigval else 1.0
        b = (b_scale * torch.sigmoid(self.b_proj(x).float())).reshape(B, T, H, D)
        w = torch.sigmoid(self.w_proj(x).float()).reshape(B, T, H, D)
        g = torch.clamp(
            -torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float()),
            min=-5.0,
        ).reshape(B, T, H, D)
        scale = D**-0.5

        S = cache.delta_state
        if T > 1 and not has_pad:
            o_f, S_final = gdn2_fla_or_torch(
                q,
                k,
                v,
                g,
                b,
                w,
                scale=scale,
                initial_state=S,
                return_final_state=True,
            )
            cache.delta_state = S_final
            o = o_f.to(x.dtype)
        else:
            if S is None:
                S = torch.zeros((B, H, D, D), dtype=torch.float32, device=x.device)
            outs = []
            for t in range(T):
                S_dec = S * torch.exp(g[:, t])[..., None]
                erase = ((b[:, t] * k[:, t])[..., None] * S_dec).sum(dim=2)
                v_new = w[:, t] * v[:, t] - erase
                S_new = S_dec + k[:, t][..., None] * v_new[:, :, None, :]
                if has_pad:
                    assert valid_mask is not None
                    S = torch.where(valid_mask[:, t].view(B, 1, 1, 1), S_new, S)
                else:
                    S = S_new
                outs.append(((q[:, t] * scale)[..., None] * S).sum(dim=2))
            cache.delta_state = S
            o = torch.stack(outs, dim=1).to(x.dtype)

        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))
