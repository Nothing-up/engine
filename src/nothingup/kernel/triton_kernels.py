"""Optional lazy-loaded Triton and CUDA kernels for Hargrave 400M Pinnacle pretraining.

Every entry point in this module:
- Never imports `triton`, `triton.language`, or `causal_conv1d` at module import time.
- Falls back cleanly to an exact PyTorch reference implementation on CPU, macOS, ROCm builds
  without the optional kernel, or when disabled via argument.
- Preserves exact Charter numerical semantics (Thorp/MLX AdamW without bias correction,
  exact legacy Newton-Schulz coefficients, exact `<eos>` document-boundary resets).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Optimal minimax quintic Polar Express schedules (Amsel et al. 2025):
# - 3-step: exact minimax composition on [0.04, 1.02] (safety factor 1.02 baked in)
# - 4-step: exact minimax composition on [0.01, 1.02] (safety factor 1.02 baked in)
# - 5-step: published Amsel et al. / modded-nanogpt schedule for l=1e-3, cushion=0.02, safety=1e-2
POLAR_EXPRESS_COEFFS: dict[int, tuple[tuple[float, float, float], ...]] = {
    3: (
        (6.929500610708388, -18.45786049009861, 12.900811705421676),
        (2.684437974621633, -1.932017463905695, 0.42131003869217537),
        (1.9575715772066378, -1.3135320552753469, 0.3625452889687937),
    ),
    4: (
        (7.942387822879975, -22.28729348943578, 15.823857209404922),
        (3.58751183464813, -2.5844606526845837, 0.48934358222850494),
        (2.660379803259431, -1.9134394961982133, 0.4194215477167899),
        (1.9501239042406024, -1.3062377797479536, 0.3619621680554353),
    ),
    5: (
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ),
}

_TRITON_AVAILABLE: bool | None = None
_CAUSAL_CONV1D_AVAILABLE: bool | None = None
_TRITON_MOD = None
_TL_MOD = None
_CAUSAL_CONV1D_FN = None
_TRITON_KERNELS: dict[str, object] | None = None


def has_triton() -> bool:
    """Safely probe whether `triton` and `triton.language` can be imported."""
    global _TRITON_AVAILABLE, _TRITON_MOD, _TL_MOD
    if _TRITON_AVAILABLE is None:
        try:
            import triton  # type: ignore[import-not-found]
            import triton.language as tl  # type: ignore[import-not-found]

            _TRITON_MOD = triton
            _TL_MOD = tl
            _TRITON_AVAILABLE = True
        except Exception:  # noqa: BLE001 - optional CUDA dependency
            _TRITON_MOD = None
            _TL_MOD = None
            _TRITON_AVAILABLE = False
    return bool(_TRITON_AVAILABLE)


def has_cuda_causal_conv1d() -> bool:
    """Safely probe whether Dao-AILab's `causal_conv1d.causal_conv1d_fn` is importable."""
    global _CAUSAL_CONV1D_AVAILABLE, _CAUSAL_CONV1D_FN
    if _CAUSAL_CONV1D_AVAILABLE is None:
        try:
            from causal_conv1d import causal_conv1d_fn  # type: ignore[import-not-found]

            _CAUSAL_CONV1D_FN = causal_conv1d_fn
            _CAUSAL_CONV1D_AVAILABLE = True
        except Exception:  # noqa: BLE001 - optional CUDA dependency
            _CAUSAL_CONV1D_FN = None
            _CAUSAL_CONV1D_AVAILABLE = False
    return bool(_CAUSAL_CONV1D_AVAILABLE)


def _get_triton_kernels() -> dict[str, object]:
    """Lazily compile/register Triton `@triton.jit` kernels on first CUDA use."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    if not has_triton():
        raise RuntimeError("triton is not available")
    triton = _TRITON_MOD
    tl = _TL_MOD
    assert triton is not None and tl is not None

    @triton.jit
    def _fused_adamw_kernel(
        p_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        cp_ptr,
        n_elements,
        klr,
        decay,
        b1,
        one_minus_b1,
        b2,
        one_minus_b2,
        eps,
        seed,
        HAS_COMPUTE_PARAM: tl.constexpr,
        STOCHASTIC_ROUNDING: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Exact Thorp/MLX AdamW arithmetic (decoupled decay first, no bias correction)
        p = p * decay
        m = b1 * m + one_minus_b1 * g
        v = b2 * v + one_minus_b2 * (g * g)
        p = p - klr * m / (tl.sqrt(v) + eps)

        tl.store(p_ptr + offs, p, mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

        if HAS_COMPUTE_PARAM:
            if STOCHASTIC_ROUNDING:
                bits = p.to(tl.uint32, bitcast=True)
                finite = (bits & 0x7F800000) != 0x7F800000
                rand_u16 = tl.randint(seed, offs).to(tl.uint32, bitcast=True) & 0xFFFF
                rounded = ((bits + rand_u16) & 0xFFFF0000).to(tl.float32, bitcast=True)
                p_out = tl.where(finite, rounded, p).to(tl.bfloat16)
                tl.store(cp_ptr + offs, p_out, mask=mask)
            else:
                tl.store(cp_ptr + offs, p.to(cp_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _sym_xxt_kernel(
        x_ptr,
        out_ptr,
        M,
        K,
        stride_xb,
        stride_xm,
        stride_xk,
        stride_ob,
        stride_om,
        stride_on,
        IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2)

        # Skip strictly lower-triangular tiles; mirror upper-triangle tiles below.
        if pid_m > pid_n:
            return

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)

        xb_ptr = x_ptr + pid_b * stride_xb
        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

        k_iters = tl.cdiv(K, BLOCK_K)
        for ki in range(0, k_iters):
            k_offs = ki * BLOCK_K + rk
            k_mask = k_offs < K
            xm = tl.load(
                xb_ptr + rm[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=(rm[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            xn = tl.load(
                xb_ptr + rn[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=(rn[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            if IEEE_FP32:
                acc = tl.dot(xm, tl.trans(xn), acc, input_precision="ieee")
            else:
                acc = tl.dot(xm, tl.trans(xn), acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        ob_ptr = out_ptr + pid_b * stride_ob
        mask_mn = (rm[:, None] < M) & (rn[None, :] < M)
        tl.store(ob_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, out_val, mask=mask_mn)

        if pid_m != pid_n:
            mask_nm = (rn[:, None] < M) & (rm[None, :] < M)
            tl.store(
                ob_ptr + rn[:, None] * stride_om + rm[None, :] * stride_on,
                tl.trans(out_val),
                mask=mask_nm,
            )

    @triton.jit
    def _causal_conv1d_doc_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        doc_ptr,
        out_ptr,
        B,
        T,
        C,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_db,
        stride_dt,
        stride_ob,
        stride_ot,
        stride_oc,
        HAS_BIAS: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        SILU: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T

        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        if HAS_DOC_IDS:
            doc_cur = tl.load(doc_ptr + pid_b * stride_db + offs_t * stride_dt, mask=mask_t, other=-1)

        for lag in tl.static_range(K):
            src_t = offs_t - lag
            valid_t = mask_t & (src_t >= 0)
            if HAS_DOC_IDS:
                doc_src = tl.load(
                    doc_ptr + pid_b * stride_db + src_t * stride_dt,
                    mask=valid_t,
                    other=-2,
                )
                valid_t = valid_t & (doc_src == doc_cur)
            xv = tl.load(
                x_ptr + pid_b * stride_xb + src_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                mask=valid_t[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wv = tl.load(
                w_ptr + offs_c * stride_wc + (K - 1 - lag) * stride_wk,
                mask=mask_c,
                other=0.0,
            ).to(tl.float32)
            acc += xv * wv[None, :]

        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc += bv[None, :]

        if SILU:
            acc = acc * tl.sigmoid(acc)

        tl.store(
            out_ptr + pid_b * stride_ob + offs_t[:, None] * stride_ot + offs_c[None, :] * stride_oc,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _causal_conv1d_doc_dpre_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        doc_ptr,
        dout_ptr,
        dpre_ptr,
        T,
        C,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_db,
        stride_dt,
        stride_dob,
        stride_dot,
        stride_doc,
        stride_dpb,
        stride_dpt,
        stride_dpc,
        HAS_BIAS: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T

        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        if HAS_DOC_IDS:
            doc_cur = tl.load(doc_ptr + pid_b * stride_db + offs_t * stride_dt, mask=mask_t, other=-1)

        for lag in tl.static_range(K):
            src_t = offs_t - lag
            valid_t = mask_t & (src_t >= 0)
            if HAS_DOC_IDS:
                doc_src = tl.load(
                    doc_ptr + pid_b * stride_db + src_t * stride_dt,
                    mask=valid_t,
                    other=-2,
                )
                valid_t = valid_t & (doc_src == doc_cur)
            xv = tl.load(
                x_ptr + pid_b * stride_xb + src_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                mask=valid_t[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wv = tl.load(
                w_ptr + offs_c * stride_wc + (K - 1 - lag) * stride_wk,
                mask=mask_c,
                other=0.0,
            ).to(tl.float32)
            acc += xv * wv[None, :]

        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc += bv[None, :]

        dy = tl.load(
            dout_ptr + pid_b * stride_dob + offs_t[:, None] * stride_dot + offs_c[None, :] * stride_doc,
            mask=mask_t[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)
        sig = tl.sigmoid(acc)
        dpre = dy * (sig * (1.0 + acc * (1.0 - sig)))
        tl.store(
            dpre_ptr + pid_b * stride_dpb + offs_t[:, None] * stride_dpt + offs_c[None, :] * stride_dpc,
            dpre,
            mask=mask_t[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _causal_conv1d_doc_bwd_dx_kernel(
        dpre_ptr,
        w_ptr,
        doc_ptr,
        dx_ptr,
        T,
        C,
        stride_dpb,
        stride_dpt,
        stride_dpc,
        stride_wc,
        stride_wk,
        stride_db,
        stride_dt,
        stride_dxb,
        stride_dxt,
        stride_dxc,
        HAS_DOC_IDS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T

        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        if HAS_DOC_IDS:
            doc_cur = tl.load(doc_ptr + pid_b * stride_db + offs_t * stride_dt, mask=mask_t, other=-1)

        for lag in tl.static_range(K):
            dst_t = offs_t + lag
            valid_t = mask_t & (dst_t < T)
            if HAS_DOC_IDS:
                doc_dst = tl.load(
                    doc_ptr + pid_b * stride_db + dst_t * stride_dt,
                    mask=valid_t,
                    other=-2,
                )
                valid_t = valid_t & (doc_dst == doc_cur)
            dp = tl.load(
                dpre_ptr + pid_b * stride_dpb + dst_t[:, None] * stride_dpt + offs_c[None, :] * stride_dpc,
                mask=valid_t[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wv = tl.load(
                w_ptr + offs_c * stride_wc + (K - 1 - lag) * stride_wk,
                mask=mask_c,
                other=0.0,
            ).to(tl.float32)
            acc += dp * wv[None, :]

        tl.store(
            dx_ptr + pid_b * stride_dxb + offs_t[:, None] * stride_dxt + offs_c[None, :] * stride_dxc,
            acc.to(dx_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _causal_conv1d_doc_bwd_dw_db_kernel(
        x_ptr,
        dpre_ptr,
        doc_ptr,
        dw_part_ptr,
        db_part_ptr,
        T,
        C,
        t_chunk,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_dpb,
        stride_dpt,
        stride_dpc,
        stride_db,
        stride_dt,
        stride_dwp,
        stride_dwb,
        stride_dwc,
        stride_dwk,
        stride_dbp,
        stride_dbb,
        stride_dbc,
        COMPUTE_DW: tl.constexpr,
        COMPUTE_DB: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-pass Split-T weight/bias gradient kernel: reads `dpre` ONCE per tile instead of K+1 times."""
        pid_c = tl.program_id(0)
        pid_tc = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        t_start = pid_tc * t_chunk
        t_end = tl.minimum(t_start + t_chunk, T)

        acc_db = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        x_base = x_ptr + pid_b * stride_xb
        dp_base = dpre_ptr + pid_b * stride_dpb
        doc_base = doc_ptr + pid_b * stride_db

        t_pos = t_start
        while t_pos < t_end:
            offs_t = t_pos + tl.arange(0, BLOCK_T)
            mask_t = offs_t < t_end
            dp = tl.load(
                dp_base + offs_t[:, None] * stride_dpt + offs_c[None, :] * stride_dpc,
                mask=mask_t[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if COMPUTE_DB:
                acc_db += tl.sum(dp, axis=0)
            if COMPUTE_DW:
                if HAS_DOC_IDS:
                    doc_cur = tl.load(doc_base + offs_t * stride_dt, mask=mask_t, other=-1)
                # lag = 0
                x0 = tl.load(
                    x_base + offs_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                    mask=mask_t[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc0 += tl.sum(dp * x0, axis=0)
                if K >= 2:
                    s1 = offs_t - 1
                    v1 = mask_t & (s1 >= 0)
                    if HAS_DOC_IDS:
                        d1 = tl.load(doc_base + s1 * stride_dt, mask=v1, other=-2)
                        v1 = v1 & (d1 == doc_cur)
                    x1 = tl.load(
                        x_base + s1[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                        mask=v1[:, None] & mask_c[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc1 += tl.sum(tl.where(v1[:, None], dp * x1, 0.0), axis=0)
                if K >= 3:
                    s2 = offs_t - 2
                    v2 = mask_t & (s2 >= 0)
                    if HAS_DOC_IDS:
                        d2 = tl.load(doc_base + s2 * stride_dt, mask=v2, other=-2)
                        v2 = v2 & (d2 == doc_cur)
                    x2 = tl.load(
                        x_base + s2[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                        mask=v2[:, None] & mask_c[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc2 += tl.sum(tl.where(v2[:, None], dp * x2, 0.0), axis=0)
                if K >= 4:
                    s3 = offs_t - 3
                    v3 = mask_t & (s3 >= 0)
                    if HAS_DOC_IDS:
                        d3 = tl.load(doc_base + s3 * stride_dt, mask=v3, other=-2)
                        v3 = v3 & (d3 == doc_cur)
                    x3 = tl.load(
                        x_base + s3[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                        mask=v3[:, None] & mask_c[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc3 += tl.sum(tl.where(v3[:, None], dp * x3, 0.0), axis=0)
            t_pos += BLOCK_T

        if COMPUTE_DB:
            tl.store(
                db_part_ptr + pid_tc * stride_dbp + pid_b * stride_dbb + offs_c * stride_dbc,
                acc_db,
                mask=mask_c,
            )

        if COMPUTE_DW:
            dw_tile = dw_part_ptr + pid_tc * stride_dwp + pid_b * stride_dwb + offs_c * stride_dwc
            tl.store(dw_tile + (K - 1) * stride_dwk, acc0, mask=mask_c)
            if K >= 2:
                tl.store(dw_tile + (K - 2) * stride_dwk, acc1, mask=mask_c)
            if K >= 3:
                tl.store(dw_tile + (K - 3) * stride_dwk, acc2, mask=mask_c)
            if K >= 4:
                tl.store(dw_tile + (K - 4) * stride_dwk, acc3, mask=mask_c)
            if K > 4:
                for lag in tl.static_range(4, K):
                    acc_extra = tl.zeros((BLOCK_C,), dtype=tl.float32)
                    t_pos2 = t_start
                    while t_pos2 < t_end:
                        offs_t = t_pos2 + tl.arange(0, BLOCK_T)
                        mask_t = offs_t < t_end
                        src_t = offs_t - lag
                        valid_t = mask_t & (src_t >= 0)
                        if HAS_DOC_IDS:
                            doc_cur2 = tl.load(doc_base + offs_t * stride_dt, mask=mask_t, other=-1)
                            doc_src2 = tl.load(doc_base + src_t * stride_dt, mask=valid_t, other=-2)
                            valid_t = valid_t & (doc_src2 == doc_cur2)
                        dp2 = tl.load(
                            dp_base + offs_t[:, None] * stride_dpt + offs_c[None, :] * stride_dpc,
                            mask=valid_t[:, None] & mask_c[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        xv2 = tl.load(
                            x_base + src_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                            mask=valid_t[:, None] & mask_c[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc_extra += tl.sum(dp2 * xv2, axis=0)
                        t_pos2 += BLOCK_T
                    tl.store(dw_tile + (K - 1 - lag) * stride_dwk, acc_extra, mask=mask_c)

    _TRITON_KERNELS = {
        "adamw": _fused_adamw_kernel,
        "sym_xxt": _sym_xxt_kernel,
        "conv_fwd": _causal_conv1d_doc_fwd_kernel,
        "conv_dpre": _causal_conv1d_doc_dpre_kernel,
        "conv_bwd_dx": _causal_conv1d_doc_bwd_dx_kernel,
        "conv_bwd_dw_db": _causal_conv1d_doc_bwd_dw_db_kernel,
    }
    return _TRITON_KERNELS


def _cast_bf16_stochastic_torch(p: torch.Tensor, seed: int) -> torch.Tensor:
    """Exact unbiased BF16 stochastic rounding on IEEE-754 float32 bit patterns."""
    pf = p.detach().to(torch.float32)
    bits = pf.view(torch.int32)
    finite = (bits & 0x7F800000) != 0x7F800000
    gen = torch.Generator(device=pf.device)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    rand_u16 = torch.randint(0, 1 << 16, pf.shape, generator=gen, device=pf.device, dtype=torch.int32)
    # Use int64 intermediary to avoid signed int32 overflow on high negative floats.
    bits_u32 = bits.to(torch.int64) & 0xFFFFFFFF
    rounded_u32 = (bits_u32 + rand_u16.to(torch.int64)) & 0xFFFF0000
    rounded = rounded_u32.to(torch.int32).view(torch.float32)
    return torch.where(finite, rounded, pf).to(torch.bfloat16)


def _write_compute_params_fallback(
    params_fp32: list[torch.Tensor],
    compute_params: list[torch.Tensor],
    *,
    stochastic_rounding: bool,
    seed: int,
) -> None:
    copy_dst: list[torch.Tensor] = []
    copy_src: list[torch.Tensor] = []
    for idx, (p, cp) in enumerate(zip(params_fp32, compute_params, strict=True)):
        if cp.data_ptr() == p.data_ptr() and cp.dtype == p.dtype and cp.device == p.device:
            continue
        if stochastic_rounding and cp.dtype == torch.bfloat16 and p.dtype == torch.float32:
            cp.copy_(_cast_bf16_stochastic_torch(p, seed + idx * 1_000_003))
        elif cp.dtype == p.dtype and cp.device == p.device:
            copy_dst.append(cp)
            copy_src.append(p)
        else:
            cp.copy_(p.to(device=cp.device, dtype=cp.dtype))
    if copy_dst:
        if len(copy_dst) > 1 and all(
            d.dtype == copy_dst[0].dtype and d.device == copy_dst[0].device for d in copy_dst
        ):
            torch._foreach_copy_(copy_dst, copy_src)
        else:
            for d, s in zip(copy_dst, copy_src, strict=True):
                d.copy_(s)


@torch.no_grad()
def fused_adamw_step(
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
    use_triton: bool = True,
) -> str:
    """Single-pass Thorp/MLX AdamW update with per-param `lr_scales` and optional compute writeback.

    Exact update (NO bias correction, decoupled decay first):
        p = p * (1 - klr * weight_decay)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        p = p - klr * m / (sqrt(v) + eps)

    Returns the backend string used: `"cuda_cpp"`, `"triton"`, or `"foreach"`.
    """
    n_tensors = len(params_fp32)
    if not (len(grads) == n_tensors and len(ms) == n_tensors and len(vs) == n_tensors):
        raise ValueError("params_fp32, grads, ms, and vs must have identical lengths")
    if lr_scales is not None and len(lr_scales) != n_tensors:
        raise ValueError("lr_scales must match length of params_fp32")
    if compute_params is not None and len(compute_params) != n_tensors:
        raise ValueError("compute_params must match length of params_fp32")
    if n_tensors == 0:
        return "foreach"

    lr_f = float(lr)
    b1 = float(beta1)
    b2 = float(beta2)
    wd = float(weight_decay)
    eps_f = float(eps)
    scales = [float(s) for s in lr_scales] if lr_scales is not None else [1.0] * n_tensors

    # 1. Optional native CUDA C++ vectorized float4 extension
    if use_triton and all(t.is_cuda for t in params_fp32):
        from nothingup.kernel import cpp_ext

        if cpp_ext.fused_adamw_cast_cuda(
            params_fp32,
            grads,
            ms,
            vs,
            lr=lr_f,
            beta1=b1,
            beta2=b2,
            weight_decay=wd,
            eps=eps_f,
            lr_scales=scales,
            compute_params=compute_params,
            stochastic_rounding=stochastic_rounding,
            seed=seed,
        ):
            return "cuda_cpp"

    # 2. Triton fused single-pass CUDA kernel
    can_triton = (
        use_triton
        and has_triton()
        and all(
            p.is_cuda
            and p.is_contiguous()
            and p.dtype == torch.float32
            and g.is_cuda
            and g.is_contiguous()
            and g.device == p.device
            and g.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and m.is_cuda
            and m.is_contiguous()
            and m.device == p.device
            and m.dtype == torch.float32
            and v.is_cuda
            and v.is_contiguous()
            and v.device == p.device
            and v.dtype == torch.float32
            for p, g, m, v in zip(params_fp32, grads, ms, vs, strict=True)
        )
        and (
            compute_params is None
            or all(
                cp.is_cuda
                and cp.is_contiguous()
                and cp.device == p.device
                and cp.dtype in (torch.float32, torch.bfloat16, torch.float16)
                for p, cp in zip(params_fp32, compute_params, strict=True)
            )
        )
    )
    if can_triton:
        triton = _TRITON_MOD
        assert triton is not None
        kernel = _get_triton_kernels()["adamw"]
        one_minus_b1 = 1.0 - b1
        one_minus_b2 = 1.0 - b2
        for idx, (p, g, m, v, sc) in enumerate(zip(params_fp32, grads, ms, vs, scales, strict=True)):
            n_el = p.numel()
            if n_el == 0:
                continue
            klr = lr_f * sc
            decay = 1.0 - klr * wd
            cp = compute_params[idx] if compute_params is not None else None
            has_cp = cp is not None and not (cp.data_ptr() == p.data_ptr() and cp.dtype == p.dtype)
            do_sr = bool(has_cp and stochastic_rounding and cp is not None and cp.dtype == torch.bfloat16)
            grid = (triton.cdiv(n_el, 1024),)
            kernel[grid](  # type: ignore[index]
                p,
                g,
                m,
                v,
                cp if has_cp else p,
                n_el,
                klr,
                decay,
                b1,
                one_minus_b1,
                b2,
                one_minus_b2,
                eps_f,
                int((seed + idx * 1_000_003) & 0x7FFFFFFF),
                HAS_COMPUTE_PARAM=has_cp,
                STOCHASTIC_ROUNDING=do_sr,
                BLOCK_SIZE=1024,
            )
        return "triton"

    # 3. Grouped _foreach_* fallback (handles lr_scales without dropping to Python loop)
    groups: dict[tuple[float, torch.device, torch.dtype, torch.dtype], list[int]] = {}
    for idx, (p, g, sc) in enumerate(zip(params_fp32, grads, scales, strict=True)):
        klr = lr_f * sc
        groups.setdefault((klr, p.device, p.dtype, g.dtype), []).append(idx)

    for (klr, _dev, p_dtype, g_dtype), idxs in groups.items():
        ps = [params_fp32[i] for i in idxs]
        gs = [grads[i] if g_dtype == p_dtype else grads[i].to(p_dtype) for i in idxs]
        m_list = [ms[i] for i in idxs]
        v_list = [vs[i] for i in idxs]
        if len(idxs) == 1:
            p0, g0, m0, v0 = ps[0], gs[0], m_list[0], v_list[0]
            p0.mul_(1.0 - klr * wd)
            m0.mul_(b1).add_(g0, alpha=1.0 - b1)
            v0.mul_(b2).addcmul_(g0, g0, value=1.0 - b2)
            p0.sub_(klr * m0 / (v0.sqrt() + eps_f))
        else:
            torch._foreach_mul_(ps, 1.0 - klr * wd)
            torch._foreach_mul_(m_list, b1)
            torch._foreach_add_(m_list, gs, alpha=1.0 - b1)
            torch._foreach_mul_(v_list, b2)
            torch._foreach_addcmul_(v_list, gs, gs, value=1.0 - b2)
            den = torch._foreach_sqrt(v_list)
            torch._foreach_add_(den, eps_f)
            upd = torch._foreach_div(m_list, den)
            torch._foreach_mul_(upd, klr)
            torch._foreach_sub_(ps, upd)

    if compute_params is not None:
        _write_compute_params_fallback(
            params_fp32,
            compute_params,
            stochastic_rounding=stochastic_rounding,
            seed=seed,
        )
    return "foreach"


def sym_xxt(X: torch.Tensor, *, use_triton: bool = True) -> torch.Tensor:
    """Compute `X @ X.transpose(-2, -1)` for 2-D `(M, K)` or 3-D `(B, M, K)` tensors.

    On CUDA with Triton and `M >= 64`, computes only upper-triangular blocks and mirrors them
    across the diagonal.
    """
    if X.ndim not in (2, 3):
        raise ValueError(f"sym_xxt expects 2-D or 3-D tensor, got shape {tuple(X.shape)}")
    was_2d = X.ndim == 2
    M, K = X.shape[-2], X.shape[-1]

    if (
        use_triton
        and has_triton()
        and X.is_cuda
        and M >= 64
        and K >= 1
        and X.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        triton = _TRITON_MOD
        assert triton is not None
        kernel = _get_triton_kernels()["sym_xxt"]
        xb = X.unsqueeze(0) if was_2d else X
        B = xb.shape[0]
        if not xb.is_contiguous():
            xb = xb.contiguous()
        out = torch.empty((B, M, M), dtype=xb.dtype, device=xb.device)
        block_m = 64
        block_k = 32
        grid = (triton.cdiv(M, block_m), triton.cdiv(M, block_m), B)
        kernel[grid](  # type: ignore[index]
            xb,
            out,
            M,
            K,
            xb.stride(0),
            xb.stride(1),
            xb.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            IEEE_FP32=(xb.dtype == torch.float32),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
        )
        return out[0] if was_2d else out

    return torch.matmul(X, X.transpose(-2, -1))


def _polar_express_schedule(steps: int) -> tuple[tuple[float, float, float], ...]:
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if steps == 0:
        return ()
    if steps in POLAR_EXPRESS_COEFFS:
        return POLAR_EXPRESS_COEFFS[steps]
    if steps < 3:
        return POLAR_EXPRESS_COEFFS[3][:steps]
    base = POLAR_EXPRESS_COEFFS[5]
    return base + (base[-1],) * (steps - 5)


def muon_orthogonalize(
    X: torch.Tensor,
    *,
    steps: int = 5,
    use_bf16: bool = False,
    method: str = "ns5",
    use_sym_xxt: bool = True,
) -> torch.Tensor:
    """Orthogonalize 2-D `(R, C)` or batched 3-D `(B, R, C)` matrices via NS5 or Polar Express.

    When `method="ns5"`, matches legacy `Muon._ns5` / `Muon._ns5_batched` coefficients and flow.
    """
    if X.ndim not in (2, 3):
        raise ValueError(f"muon_orthogonalize expects 2-D or 3-D tensor, got shape {tuple(X.shape)}")
    if method == "ns5":
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        coeffs: tuple[tuple[float, float, float], ...] = (NS5_COEFFS,) * steps
    elif method == "polar_express":
        coeffs = _polar_express_schedule(steps)
    else:
        raise ValueError(f"unknown orthogonalization method {method!r}: expected 'ns5' or 'polar_express'")

    trans = X.shape[-2] > X.shape[-1]
    if trans:
        X = X.transpose(-2, -1)

    # Always compute Frobenius norm in FP32 to avoid BF16 overflow/underflow before scaling.
    X_f32 = X.float()
    if X_f32.ndim == 2:
        X_norm = X_f32 / (X_f32.norm() + 1e-7)
    else:
        norms = X_f32.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7
        X_norm = X_f32 / norms
    X = X_norm.to(torch.bfloat16 if (use_bf16 and X.is_cuda) else torch.float32)

    for a, b, c in coeffs:
        if use_sym_xxt:
            A = sym_xxt(X, use_triton=True)
            A2 = sym_xxt(A, use_triton=True)
        else:
            A = torch.matmul(X, X.transpose(-2, -1))
            A2 = torch.matmul(A, A)
        B = b * A + c * A2
        X = a * X + torch.matmul(B, X)

    return X.transpose(-2, -1) if trans else X


def _triton_causal_conv1d_fwd_impl(
    x: torch.Tensor,
    w_ck: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    silu: bool,
) -> torch.Tensor:
    triton = _TRITON_MOD
    assert triton is not None
    ks = _get_triton_kernels()
    B, T, C = x.shape
    K = w_ck.shape[1]
    xc = x.contiguous()
    wc = w_ck.contiguous()
    bc = bias.contiguous() if bias is not None else None
    dc = doc_ids.contiguous() if doc_ids is not None else None
    out = torch.empty((B, T, C), dtype=xc.dtype, device=xc.device)

    block_c = 128 if C >= 128 else (64 if C >= 64 else 32)
    block_t = 32 if T >= 32 else 16
    grid = (triton.cdiv(C, block_c), triton.cdiv(T, block_t), B)
    ks["conv_fwd"][grid](  # type: ignore[index]
        xc,
        wc,
        bc if bc is not None else wc,
        dc if dc is not None else xc,
        out,
        B,
        T,
        C,
        xc.stride(0),
        xc.stride(1),
        xc.stride(2),
        wc.stride(0),
        wc.stride(1),
        dc.stride(0) if dc is not None else 0,
        dc.stride(1) if dc is not None else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HAS_BIAS=(bc is not None),
        HAS_DOC_IDS=(dc is not None),
        SILU=bool(silu),
        K=K,
        BLOCK_T=block_t,
        BLOCK_C=block_c,
    )
    return out


def _triton_causal_conv1d_bwd_impl(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w_ck: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    silu: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    triton = _TRITON_MOD
    assert triton is not None
    ks = _get_triton_kernels()
    xc = x.contiguous()
    wc = w_ck.contiguous()
    bc = bias.contiguous() if bias is not None else None
    dc = doc_ids.contiguous() if doc_ids is not None else None
    has_bias = bc is not None
    has_doc = dc is not None
    B, T, C = xc.shape
    K = wc.shape[1]
    dout = grad_out.contiguous()

    block_c = 128 if C >= 128 else (64 if C >= 64 else 32)
    block_t = 32 if T >= 32 else 16
    grid_btc = (triton.cdiv(C, block_c), triton.cdiv(T, block_t), B)

    if silu:
        dpre = torch.empty((B, T, C), dtype=torch.float32, device=xc.device)
        ks["conv_dpre"][grid_btc](  # type: ignore[index]
            xc,
            wc,
            bc if has_bias else wc,
            dc if has_doc else xc,
            dout,
            dpre,
            T,
            C,
            xc.stride(0),
            xc.stride(1),
            xc.stride(2),
            wc.stride(0),
            wc.stride(1),
            dc.stride(0) if has_doc else 0,
            dc.stride(1) if has_doc else 0,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dpre.stride(0),
            dpre.stride(1),
            dpre.stride(2),
            HAS_BIAS=has_bias,
            HAS_DOC_IDS=has_doc,
            K=K,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
        )
    else:
        dpre = dout

    dx = None
    if need_dx:
        dx = torch.empty_like(xc)
        ks["conv_bwd_dx"][grid_btc](  # type: ignore[index]
            dpre,
            wc,
            dc if has_doc else xc,
            dx,
            T,
            C,
            dpre.stride(0),
            dpre.stride(1),
            dpre.stride(2),
            wc.stride(0),
            wc.stride(1),
            dc.stride(0) if has_doc else 0,
            dc.stride(1) if has_doc else 0,
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            HAS_DOC_IDS=has_doc,
            K=K,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
        )

    dw = None
    db = None
    compute_dw = bool(need_dw)
    compute_db = bool(has_bias and need_db)
    if compute_dw or compute_db:
        block_c_w = 128 if C >= 128 else (64 if C >= 64 else 32)
        block_t_w = 64 if T >= 64 else 32
        n_t_chunks = min(16, max(1, triton.cdiv(T, 256)))
        t_chunk = triton.cdiv(T, n_t_chunks)
        dw_part = (
            torch.empty((n_t_chunks, B, C, K), dtype=torch.float32, device=xc.device)
            if compute_dw
            else torch.empty((1, 1, 1, 1), dtype=torch.float32, device=xc.device)
        )
        db_part = (
            torch.empty((n_t_chunks, B, C), dtype=torch.float32, device=xc.device)
            if compute_db
            else torch.empty((1, 1, 1), dtype=torch.float32, device=xc.device)
        )
        grid_w = (triton.cdiv(C, block_c_w), n_t_chunks, B)
        ks["conv_bwd_dw_db"][grid_w](  # type: ignore[index]
            xc,
            dpre,
            dc if has_doc else xc,
            dw_part,
            db_part,
            T,
            C,
            t_chunk,
            xc.stride(0),
            xc.stride(1),
            xc.stride(2),
            dpre.stride(0),
            dpre.stride(1),
            dpre.stride(2),
            dc.stride(0) if has_doc else 0,
            dc.stride(1) if has_doc else 0,
            dw_part.stride(0),
            dw_part.stride(1),
            dw_part.stride(2),
            dw_part.stride(3),
            db_part.stride(0),
            db_part.stride(1),
            db_part.stride(2),
            COMPUTE_DW=compute_dw,
            COMPUTE_DB=compute_db,
            HAS_DOC_IDS=has_doc,
            K=K,
            BLOCK_T=block_t_w,
            BLOCK_C=block_c_w,
        )
        if compute_dw:
            dw = dw_part.sum(dim=(0, 1)).to(wc.dtype)
        if compute_db and bc is not None:
            db = db_part.sum(dim=(0, 1)).to(bc.dtype)

    return dx, dw, db


_CONV_CUSTOM_OP_REGISTERED: bool = False


def _ensure_conv_custom_op():
    """Register `nothingup::causal_conv1d_triton` as a Dynamo-opaque custom_op (zero graph breaks)."""
    global _CONV_CUSTOM_OP_REGISTERED
    if not _CONV_CUSTOM_OP_REGISTERED:
        @torch.library.custom_op("nothingup::causal_conv1d_triton", mutates_args=())
        def _conv_op(
            x: torch.Tensor,
            w_ck: torch.Tensor,
            bias: torch.Tensor | None,
            doc_ids: torch.Tensor | None,
            silu: bool,
        ) -> torch.Tensor:
            return _triton_causal_conv1d_fwd_impl(x, w_ck, bias, doc_ids, silu)

        @_conv_op.register_fake
        def _conv_fake(
            x: torch.Tensor,
            w_ck: torch.Tensor,
            bias: torch.Tensor | None,
            doc_ids: torch.Tensor | None,
            silu: bool,
        ) -> torch.Tensor:
            return torch.empty_like(x)

        @torch.library.custom_op("nothingup::causal_conv1d_triton_bwd", mutates_args=())
        def _conv_bwd_op(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            w_ck: torch.Tensor,
            bias: torch.Tensor | None,
            doc_ids: torch.Tensor | None,
            silu: bool,
            need_dx: bool,
            need_dw: bool,
            need_db: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            dx, dw, db = _triton_causal_conv1d_bwd_impl(
                grad_out, x, w_ck, bias, doc_ids, silu, need_dx, need_dw, need_db
            )
            return (
                dx if dx is not None else torch.empty(0, dtype=x.dtype, device=x.device),
                dw if dw is not None else torch.empty(0, dtype=w_ck.dtype, device=w_ck.device),
                db if db is not None else torch.empty(0, dtype=w_ck.dtype, device=w_ck.device),
            )

        @_conv_bwd_op.register_fake
        def _conv_bwd_fake(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            w_ck: torch.Tensor,
            bias: torch.Tensor | None,
            doc_ids: torch.Tensor | None,
            silu: bool,
            need_dx: bool,
            need_dw: bool,
            need_db: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            dx = torch.empty_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
            dw = torch.empty_like(w_ck) if need_dw else torch.empty(0, dtype=w_ck.dtype, device=w_ck.device)
            db = (
                torch.empty_like(bias)
                if (bias is not None and need_db)
                else torch.empty(0, dtype=w_ck.dtype, device=w_ck.device)
            )
            return dx, dw, db

        def _setup_context(ctx, inputs, output):
            del output
            x, w_ck, bias, doc_ids, silu = inputs
            ctx.save_for_backward(x, w_ck, bias, doc_ids)
            ctx.silu = bool(silu)
            ctx.has_bias = bias is not None

        def _backward(ctx, grad_out: torch.Tensor):
            x, w_ck, bias, doc_ids = ctx.saved_tensors
            need_dx = bool(ctx.needs_input_grad[0])
            need_dw = bool(ctx.needs_input_grad[1])
            need_db = bool(ctx.has_bias and ctx.needs_input_grad[2])
            dx, dw, db = torch.ops.nothingup.causal_conv1d_triton_bwd(
                grad_out, x, w_ck, bias, doc_ids, ctx.silu, need_dx, need_dw, need_db
            )
            return (
                dx if need_dx else None,
                dw if need_dw else None,
                db if need_db else None,
                None,
                None,
            )

        _conv_op.register_autograd(_backward, setup_context=_setup_context)
        _CONV_CUSTOM_OP_REGISTERED = True
    return torch.ops.nothingup.causal_conv1d_triton


class _TritonCausalConv1dDocFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        w_ck: torch.Tensor,
        bias: torch.Tensor | None,
        doc_ids: torch.Tensor | None,
        silu: bool,
    ) -> torch.Tensor:
        out = _triton_causal_conv1d_fwd_impl(x, w_ck, bias, doc_ids, silu)
        ctx.save_for_backward(x, w_ck, bias, doc_ids)
        ctx.silu = bool(silu)
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        x, w_ck, bias, doc_ids = ctx.saved_tensors
        dx, dw, db = _triton_causal_conv1d_bwd_impl(
            grad_out,
            x,
            w_ck,
            bias,
            doc_ids,
            ctx.silu,
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.has_bias and ctx.needs_input_grad[2]),
        )
        return dx, dw, db, None, None


def _causal_conv1d_doc_silu_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    doc_ids: torch.Tensor | None = None,
    silu: bool = True,
) -> torch.Tensor:
    B, T, C = x.shape
    w_ck = weight.reshape(C, -1)
    K = w_ck.shape[1]
    wf = w_ck.to(x.dtype)
    bf = bias.to(x.dtype) if bias is not None else None

    if doc_ids is None:
        xp = F.pad(x.transpose(1, 2), (K - 1, 0))
        out = F.conv1d(xp, wf.unsqueeze(1), bf, groups=C).transpose(1, 2)
    elif K <= 1:
        out = x * wf[:, 0].view(1, 1, C)
        if bf is not None:
            out = out + bf.view(1, 1, C)
    else:
        x_pad = F.pad(x, (0, 0, K - 1, 0))
        x_win = x_pad.unfold(1, K, 1)  # (B, T, C, K)
        doc_pad = F.pad(doc_ids, (K - 1, 0), value=-1)
        doc_win = doc_pad.unfold(1, K, 1)  # (B, T, K)
        valid = (doc_win == doc_ids.unsqueeze(-1)).to(x.dtype)
        out = (x_win * valid.unsqueeze(2) * wf.view(1, 1, C, K)).sum(dim=-1)
        if bf is not None:
            out = out + bf.view(1, 1, C)

    return F.silu(out) if silu else out


def causal_conv1d_doc_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    doc_ids: torch.Tensor | None = None,
    silu: bool = True,
    prefer_backend: str = "auto",
) -> torch.Tensor:
    """Depthwise causal conv1d with optional `<eos>` document-boundary reset and fused SiLU.

    Shapes:
        x: `(B, T, C)`
        weight: `(C, K, 1)` or `(C, K)`
        bias: `(C,)` or `None`
        doc_ids: optional `(B, T)` integer tensor (non-decreasing per row for Dao CUDA backend)

    Backend priority:
        1. Dao-AILab `causal_conv1d.causal_conv1d_fn` (`prefer_backend in ("auto", "cuda_causal_conv1d")`, `2 <= K <= 4`)
        2. Custom Triton `_TritonCausalConv1dDocFn` (`prefer_backend in ("auto", "triton_eos_conv1d")`, `1 <= K <= 8`)
        3. Exact PyTorch autograd reference fallback.
    """
    if x.ndim != 3:
        raise ValueError(f"causal_conv1d_doc_silu expects 3-D (B, T, C) input, got shape {tuple(x.shape)}")
    _B, _T, C = x.shape
    w_ck = weight.reshape(C, -1)
    K = w_ck.shape[1]

    if prefer_backend not in ("auto", "cuda_causal_conv1d", "triton_eos_conv1d", "torch"):
        raise ValueError(
            f"unknown prefer_backend {prefer_backend!r}: expected 'auto', 'cuda_causal_conv1d', 'triton_eos_conv1d', or 'torch'"
        )

    # 1. Dao-AILab causal_conv1d CUDA kernel
    if (
        x.is_cuda
        and prefer_backend in ("auto", "cuda_causal_conv1d")
        and has_cuda_causal_conv1d()
        and 2 <= K <= 4
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        fn = _CAUSAL_CONV1D_FN
        assert fn is not None
        # Dao-AILab causal_conv1d_fn requires channels-last stride(1) == 1 when `seq_idx` is passed;
        # transposing a contiguous (B, T, C) tensor gives (B, C, T) with stride(1) == 1 directly.
        x_bct = x.contiguous().transpose(1, 2)
        w_d = w_ck.to(x.dtype).contiguous()
        b_d = bias.to(x.dtype).contiguous() if bias is not None else None
        seq_idx = doc_ids.to(torch.int32).contiguous() if doc_ids is not None else None
        out_bct = fn(
            x_bct,
            w_d,
            b_d,
            seq_idx=seq_idx,
            activation="silu" if silu else None,
        )
        return out_bct.transpose(1, 2)

    # 2. Custom Triton document-reset depthwise causal conv1d + SiLU kernel
    if (
        x.is_cuda
        and prefer_backend in ("auto", "triton_eos_conv1d")
        and has_triton()
        and 1 <= K <= 8
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[2] > 0
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        # Match weight/bias dtypes via autograd cast so gradients return in original parameter dtype.
        w_cast = w_ck if w_ck.dtype == x.dtype else w_ck.to(x.dtype)
        b_cast = (
            None if bias is None else (bias if bias.dtype == x.dtype else bias.to(x.dtype))
        )
        return _ensure_conv_custom_op()(x, w_cast, b_cast, doc_ids, bool(silu))

    # 3. Exact PyTorch fallback
    return _causal_conv1d_doc_silu_torch(x, weight, bias, doc_ids=doc_ids, silu=silu)
