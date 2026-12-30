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

    @triton.jit
    def _sinkhorn_knopp_fwd_kernel(
        x_ptr,
        out_ptr,
        log_fin_ptr,
        r_lse_ptr,
        c_lse_ptr,
        iters,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused log-domain Sinkhorn-Knopp in registers saving `(log_fin, r_lse, c_lse)` for exact O(iters) backward."""
        pid_m = tl.program_id(0).to(tl.int64)
        rn = tl.arange(0, BLOCK_N)
        cn = tl.arange(0, BLOCK_N)
        mask_r = rn < N
        mask_c = cn < N
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs = pid_m * (N * N) + rn[:, None] * N + cn[None, :]

        x = tl.load(x_ptr + offs, mask=mask_rc, other=float("-inf")).to(tl.float32)
        g_max = tl.max(tl.max(x, axis=1), axis=0)
        log_m = tl.where(mask_rc, x - g_max, float("-inf"))

        for t in range(iters):
            rm = tl.max(log_m, axis=1)
            rm_safe = tl.where(mask_r, rm, 0.0)
            r_sum = tl.sum(tl.exp(tl.where(mask_rc, log_m - rm_safe[:, None], float("-inf"))), axis=1)
            r_lse = rm_safe + tl.log(tl.where(mask_r, r_sum, 1.0))
            tl.store(r_lse_ptr + (pid_m * iters + t) * N + rn, r_lse, mask=mask_r)
            log_m = tl.where(mask_rc, log_m - r_lse[:, None], float("-inf"))

            cm = tl.max(log_m, axis=0)
            cm_safe = tl.where(mask_c, cm, 0.0)
            c_sum = tl.sum(tl.exp(tl.where(mask_rc, log_m - cm_safe[None, :], float("-inf"))), axis=0)
            c_lse = cm_safe + tl.log(tl.where(mask_c, c_sum, 1.0))
            tl.store(c_lse_ptr + (pid_m * iters + t) * N + cn, c_lse, mask=mask_c)
            log_m = tl.where(mask_rc, log_m - c_lse[None, :], float("-inf"))

        p = tl.exp(tl.where(mask_rc, log_m, float("-inf")))
        tl.store(log_fin_ptr + offs, log_m, mask=mask_rc)
        tl.store(out_ptr + offs, p, mask=mask_rc)

    @triton.jit
    def _sinkhorn_knopp_bwd_kernel(
        dp_ptr,
        p_ptr,
        log_fin_ptr,
        r_lse_ptr,
        c_lse_ptr,
        dx_ptr,
        iters,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact O(iters) reverse-stepping analytical adjoint of log-domain Sinkhorn-Knopp."""
        pid_m = tl.program_id(0).to(tl.int64)
        rn = tl.arange(0, BLOCK_N)
        cn = tl.arange(0, BLOCK_N)
        mask_r = rn < N
        mask_c = cn < N
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs = pid_m * (N * N) + rn[:, None] * N + cn[None, :]

        dp = tl.load(dp_ptr + offs, mask=mask_rc, other=0.0).to(tl.float32)
        p_fin = tl.load(p_ptr + offs, mask=mask_rc, other=0.0).to(tl.float32)
        log_m = tl.load(log_fin_ptr + offs, mask=mask_rc, other=float("-inf")).to(tl.float32)

        g = tl.where(mask_rc, dp * p_fin, 0.0)
        for rev in range(iters):
            t = iters - 1 - rev
            r_lse_t = tl.load(r_lse_ptr + (pid_m * iters + t) * N + rn, mask=mask_r, other=0.0).to(tl.float32)
            c_lse_t = tl.load(c_lse_ptr + (pid_m * iters + t) * N + cn, mask=mask_c, other=0.0).to(tl.float32)

            p_col = tl.exp(tl.where(mask_rc, log_m, float("-inf")))
            r_t = tl.where(mask_rc, log_m + c_lse_t[None, :], float("-inf"))
            p_row = tl.exp(r_t)
            log_m = tl.where(mask_rc, r_t + r_lse_t[:, None], float("-inf"))

            col_dot = tl.sum(g, axis=0)
            g = tl.where(mask_rc, g - p_col * col_dot[None, :], 0.0)
            row_dot = tl.sum(g, axis=1)
            g = tl.where(mask_rc, g - p_row * row_dot[:, None], 0.0)

        tl.store(dx_ptr + offs, g.to(dx_ptr.dtype.element_ty), mask=mask_rc)

    @triton.jit
    def _mhc_read_rmsnorm_fwd_kernel(
        x_ptr,
        pre_ptr,
        w_ptr,
        y_ptr,
        inv_rms_ptr,
        C,
        eps,
        N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused mHC weighted readout + trailing RMSNorm in a single FP32 register pass (C <= 4096)."""
        pid_m = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        h = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for n in tl.static_range(N):
            pn = tl.load(pre_ptr + pid_m * N + n).to(tl.float32)
            xn = tl.load(x_ptr + (pid_m * N + n) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            h += xn * pn

        ms = tl.sum(tl.where(mask_c, h * h, 0.0), axis=0) / C
        r = tl.rsqrt(ms + eps)
        tl.store(inv_rms_ptr + pid_m, r)

        w = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        y = h * r * w
        tl.store(y_ptr + pid_m * C + offs_c, y.to(y_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _mhc_read_rmsnorm_bwd_kernel(
        dy_ptr,
        x_ptr,
        pre_ptr,
        w_ptr,
        inv_rms_ptr,
        dx_ptr,
        dpre_ptr,
        dw_part_ptr,
        M,
        C,
        n_groups,
        NEED_DX: tl.constexpr,
        NEED_DPRE: tl.constexpr,
        NEED_DW: tl.constexpr,
        N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Exact deterministic backward for fused mHC read + RMSNorm (zero atomics, bounded temp HBM)."""
        pid_g = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        w = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_C,), dtype=tl.float32)

        m = pid_g
        while m < M:
            h = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for n in tl.static_range(N):
                pn = tl.load(pre_ptr + m * N + n).to(tl.float32)
                xn = tl.load(x_ptr + (m * N + n) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
                h += xn * pn

            r = tl.load(inv_rms_ptr + m).to(tl.float32)
            dy = tl.load(dy_ptr + m * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

            if NEED_DW:
                acc_dw += dy * h * r

            if NEED_DX or NEED_DPRE:
                dy_w = dy * w
                dot = tl.sum(tl.where(mask_c, dy_w * h, 0.0), axis=0) / C
                dh = r * (dy_w - h * (r * r) * dot)
                for n in tl.static_range(N):
                    if NEED_DX:
                        pn = tl.load(pre_ptr + m * N + n).to(tl.float32)
                        tl.store(
                            dx_ptr + (m * N + n) * C + offs_c,
                            (dh * pn).to(dx_ptr.dtype.element_ty),
                            mask=mask_c,
                        )
                    if NEED_DPRE:
                        xn = tl.load(x_ptr + (m * N + n) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
                        dpre_n = tl.sum(tl.where(mask_c, dh * xn, 0.0), axis=0)
                        tl.store(dpre_ptr + m * N + n, dpre_n.to(dpre_ptr.dtype.element_ty))

            m += n_groups

        if NEED_DW:
            tl.store(dw_part_ptr + pid_g * C + offs_c, acc_dw, mask=mask_c)

    @triton.jit
    def _mhc_rmsnorm_linear_fwd_kernel(
        x_ptr,
        weff_ptr,
        y_ptr,
        inv_rms_ptr,
        M,
        D,
        K,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-pass fused RMSNorm(D) + Linear(D -> K) for mHC dynamic routing (zero (M, D) HBM intermediate)."""
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_k = offs_k < K

        sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
            mask_d = offs_d < D
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * D + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            sum_sq += tl.sum(x_tile * x_tile, axis=1)
            w_tile = tl.load(
                weff_ptr + offs_k[None, :] * D + offs_d[:, None],
                mask=mask_k[None, :] & mask_d[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(x_tile, w_tile, input_precision="ieee")

        r = tl.rsqrt(sum_sq / D + eps)
        tl.store(inv_rms_ptr + offs_m, r, mask=mask_m)
        y_tile = acc * r[:, None]
        tl.store(
            y_ptr + offs_m[:, None] * K + offs_k[None, :],
            y_tile,
            mask=mask_m[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _mhc_rmsnorm_linear_dx_kernel(
        g_scaled_ptr,
        weff_ptr,
        x_ptr,
        coeff_ptr,
        dx_ptr,
        M,
        D,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused analytical dx = (r*g) @ W_eff - ((r^2/D) * <g, y>) * x with zero (M, D) intermediate."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_k = offs_k < K

        g_tile = tl.load(
            g_scaled_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            weff_ptr + offs_k[:, None] * D + offs_d[None, :],
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * D + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        c_vec = tl.load(coeff_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        dx_tile = tl.dot(g_tile, w_tile, input_precision="ieee") - c_vec[:, None] * x_tile
        tl.store(
            dx_ptr + offs_m[:, None] * D + offs_d[None, :],
            dx_tile.to(dx_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _mhc_read_fwd_kernel(
        x_ptr,
        pre_ptr,
        out_ptr,
        C,
        N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused mHC readout: out[m, c] = sum_n X[m, n, c] * pre[m, n] in FP32 registers."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for n in tl.static_range(N):
            pn = tl.load(pre_ptr + pid_m * N + n).to(tl.float32)
            xn = tl.load(x_ptr + (pid_m * N + n) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc += xn * pn
        tl.store(out_ptr + pid_m * C + offs_c, acc.to(out_ptr.dtype.element_ty), mask=mask_c)

    @triton.jit
    def _mhc_read_bwd_kernel(
        dout_ptr,
        x_ptr,
        pre_ptr,
        dx_ptr,
        dpre_part_ptr,
        C,
        c_chunk,
        n_c_chunks,
        NEED_DX: tl.constexpr,
        NEED_DPRE: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Two-stage deterministic backward for mHC read (zero atomics, bounded temp HBM)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_cc = tl.program_id(1)
        c_start = pid_cc * c_chunk
        c_end = tl.minimum(c_start + c_chunk, C)

        rn = tl.arange(0, BLOCK_N)
        mask_n = rn < N
        pre_vec = tl.load(pre_ptr + pid_m * N + rn, mask=mask_n, other=0.0).to(tl.float32)
        acc_vec = tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.float32)

        c_pos = c_start
        while c_pos < c_end:
            offs_c = c_pos + tl.arange(0, BLOCK_C)
            mask_c = offs_c < c_end
            dy = tl.load(dout_ptr + pid_m * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            if NEED_DX:
                dx_tile = dy[None, :] * pre_vec[:, None]
                tl.store(
                    dx_ptr + (pid_m * N + rn[:, None]) * C + offs_c[None, :],
                    dx_tile.to(dx_ptr.dtype.element_ty),
                    mask=mask_n[:, None] & mask_c[None, :],
                )
            if NEED_DPRE:
                x_tile = tl.load(
                    x_ptr + (pid_m * N + rn[:, None]) * C + offs_c[None, :],
                    mask=mask_n[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_vec += x_tile * dy[None, :]
            c_pos += BLOCK_C

        if NEED_DPRE:
            dpre_vec = tl.sum(acc_vec, axis=1)
            tl.store(
                dpre_part_ptr + (pid_m * N + rn) * n_c_chunks + pid_cc,
                dpre_vec,
                mask=mask_n,
            )

    @triton.jit
    def _mhc_write_fwd_kernel(
        x_ptr,
        br_ptr,
        post_ptr,
        mix_ptr,
        y_ptr,
        C,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused mHC stream mixing + branch write: Y[m, n, c] = mixing @ X + post * branch in FP32."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        rn = tl.arange(0, BLOCK_N)
        mask_n = rn < N
        br = tl.load(br_ptr + pid_m * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x_tile = tl.load(
            x_ptr + (pid_m * N + rn[:, None]) * C + offs_c[None, :],
            mask=mask_n[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        for n in tl.static_range(N):
            post_n = tl.load(post_ptr + pid_m * N + n).to(tl.float32)
            mix_row = tl.load(
                mix_ptr + (pid_m * N + n) * N + rn,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
            acc = tl.sum(mix_row[:, None] * x_tile, axis=0) + post_n * br
            tl.store(
                y_ptr + (pid_m * N + n) * C + offs_c,
                acc.to(y_ptr.dtype.element_ty),
                mask=mask_c,
            )

    @triton.jit
    def _mhc_write_bwd_kernel(
        dy_ptr,
        x_ptr,
        br_ptr,
        post_ptr,
        mix_ptr,
        dx_ptr,
        dbr_ptr,
        dpost_part_ptr,
        dmix_part_ptr,
        C,
        c_chunk,
        n_c_chunks,
        NEED_DX: tl.constexpr,
        NEED_DBR: tl.constexpr,
        NEED_DPOST: tl.constexpr,
        NEED_DMIX: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Two-stage deterministic backward for mHC write (zero atomics, bounded temp HBM)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_cc = tl.program_id(1)
        c_start = pid_cc * c_chunk
        c_end = tl.minimum(c_start + c_chunk, C)

        rn = tl.arange(0, BLOCK_N)
        mask_n = rn < N
        post_vec = tl.load(post_ptr + pid_m * N + rn, mask=mask_n, other=0.0).to(tl.float32)
        acc_post = tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.float32)

        c_pos = c_start
        while c_pos < c_end:
            offs_c = c_pos + tl.arange(0, BLOCK_C)
            mask_c = offs_c < c_end
            dy_tile = tl.load(
                dy_ptr + (pid_m * N + rn[:, None]) * C + offs_c[None, :],
                mask=mask_n[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)

            if NEED_DBR:
                dbr = tl.sum(post_vec[:, None] * dy_tile, axis=0)
                tl.store(
                    dbr_ptr + pid_m * C + offs_c,
                    dbr.to(dbr_ptr.dtype.element_ty),
                    mask=mask_c,
                )

            if NEED_DX:
                for k in tl.static_range(N):
                    mix_col = tl.load(
                        mix_ptr + (pid_m * N + rn) * N + k,
                        mask=mask_n,
                        other=0.0,
                    ).to(tl.float32)
                    dx_k = tl.sum(mix_col[:, None] * dy_tile, axis=0)
                    tl.store(
                        dx_ptr + (pid_m * N + k) * C + offs_c,
                        dx_k.to(dx_ptr.dtype.element_ty),
                        mask=mask_c,
                    )

            if NEED_DPOST:
                br = tl.load(br_ptr + pid_m * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
                acc_post += dy_tile * br[None, :]

            if NEED_DMIX:
                x_tile = tl.load(
                    x_ptr + (pid_m * N + rn[:, None]) * C + offs_c[None, :],
                    mask=mask_n[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                for n in tl.static_range(N):
                    dy_n = tl.load(
                        dy_ptr + (pid_m * N + n) * C + offs_c,
                        mask=mask_c,
                        other=0.0,
                    ).to(tl.float32)
                    d_row = tl.sum(dy_n[None, :] * x_tile, axis=1)
                    p_offs = ((pid_m * N + n) * N + rn) * n_c_chunks + pid_cc
                    if c_pos == c_start:
                        tl.store(dmix_part_ptr + p_offs, d_row, mask=mask_n)
                    else:
                        prev = tl.load(dmix_part_ptr + p_offs, mask=mask_n, other=0.0)
                        tl.store(dmix_part_ptr + p_offs, prev + d_row, mask=mask_n)

            c_pos += BLOCK_C

        if NEED_DPOST:
            dpost_vec = tl.sum(acc_post, axis=1)
            tl.store(
                dpost_part_ptr + (pid_m * N + rn) * n_c_chunks + pid_cc,
                dpost_vec,
                mask=mask_n,
            )

    _TRITON_KERNELS = {
        "adamw": _fused_adamw_kernel,
        "sym_xxt": _sym_xxt_kernel,
        "conv_fwd": _causal_conv1d_doc_fwd_kernel,
        "conv_dpre": _causal_conv1d_doc_dpre_kernel,
        "conv_bwd_dx": _causal_conv1d_doc_bwd_dx_kernel,
        "conv_bwd_dw_db": _causal_conv1d_doc_bwd_dw_db_kernel,
        "sinkhorn_fwd": _sinkhorn_knopp_fwd_kernel,
        "sinkhorn_bwd": _sinkhorn_knopp_bwd_kernel,
        "mhc_read_fwd": _mhc_read_fwd_kernel,
        "mhc_read_bwd": _mhc_read_bwd_kernel,
        "mhc_read_rmsnorm_fwd": _mhc_read_rmsnorm_fwd_kernel,
        "mhc_read_rmsnorm_bwd": _mhc_read_rmsnorm_bwd_kernel,
        "mhc_rmsnorm_linear_fwd": _mhc_rmsnorm_linear_fwd_kernel,
        "mhc_rmsnorm_linear_dx": _mhc_rmsnorm_linear_dx_kernel,
        "mhc_write_fwd": _mhc_write_fwd_kernel,
        "mhc_write_bwd": _mhc_write_bwd_kernel,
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
    weight_decays: list[float] | None = None,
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
    if weight_decays is not None and len(weight_decays) != n_tensors:
        raise ValueError("weight_decays must match length of params_fp32")
    if compute_params is not None and len(compute_params) != n_tensors:
        raise ValueError("compute_params must match length of params_fp32")
    if n_tensors == 0:
        return "foreach"

    lr_f = float(lr)
    b1 = float(beta1)
    b2 = float(beta2)
    wd = float(weight_decay)
    eps_f = float(eps)
    wds = [float(w) for w in weight_decays] if weight_decays is not None else [wd] * n_tensors
    has_hetero_wd = any(w != wd for w in wds)
    scales = [float(s) for s in lr_scales] if lr_scales is not None else [1.0] * n_tensors

    # 1. Optional native CUDA C++ vectorized float4 extension
    if use_triton and not has_hetero_wd and all(t.is_cuda for t in params_fp32):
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
        for idx, (p, g, m, v, sc, wd_i) in enumerate(zip(params_fp32, grads, ms, vs, scales, wds, strict=True)):
            n_el = p.numel()
            if n_el == 0:
                continue
            klr = lr_f * sc
            decay = 1.0 - klr * wd_i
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

    # 3. Grouped _foreach_* fallback (handles lr_scales and per-param weight_decays without dropping to Python loop)
    groups: dict[tuple[float, float, torch.device, torch.dtype, torch.dtype], list[int]] = {}
    for idx, (p, g, sc, wd_i) in enumerate(zip(params_fp32, grads, scales, wds, strict=True)):
        klr = lr_f * sc
        groups.setdefault((klr, wd_i, p.device, p.dtype, g.dtype), []).append(idx)

    for (klr, wd_i, _dev, p_dtype, g_dtype), idxs in groups.items():
        ps = [params_fp32[i] for i in idxs]
        gs = [grads[i] if g_dtype == p_dtype else grads[i].to(p_dtype) for i in idxs]
        m_list = [ms[i] for i in idxs]
        v_list = [vs[i] for i in idxs]
        if len(idxs) == 1:
            p0, g0, m0, v0 = ps[0], gs[0], m_list[0], v_list[0]
            if wd_i:
                p0.mul_(1.0 - klr * wd_i)
            m0.mul_(b1).add_(g0, alpha=1.0 - b1)
            v0.mul_(b2).addcmul_(g0, g0, value=1.0 - b2)
            p0.sub_(klr * m0 / (v0.sqrt() + eps_f))
        else:
            if wd_i:
                torch._foreach_mul_(ps, 1.0 - klr * wd_i)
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


# ---------------------------------------------------------------------------
# Fused Triton mHC kernels: Sinkhorn-Knopp + Read + Write (custom_op + exact autograd)
# ---------------------------------------------------------------------------

_MHC_CUSTOM_OPS_REGISTERED: bool = False


def _next_pow2_min2(n: int) -> int:
    return max(2, 1 << (n - 1).bit_length())


def _sinkhorn_knopp_torch_ref(logits: torch.Tensor, iters: int) -> torch.Tensor:
    log_m = logits.float()
    log_m = log_m - log_m.amax(dim=(-2, -1), keepdim=True)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


def _sinkhorn_knopp_fwd_state_torch_ref(
    logits: torch.Tensor, iters: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = logits.shape
    N = int(orig_shape[-1])
    log_m = logits.reshape(-1, N, N).float()
    M = int(log_m.shape[0])
    log_m = log_m - log_m.amax(dim=(-2, -1), keepdim=True)
    r_lse = torch.empty((M, int(iters), N), dtype=torch.float32, device=logits.device)
    c_lse = torch.empty((M, int(iters), N), dtype=torch.float32, device=logits.device)
    for t in range(int(iters)):
        rl = torch.logsumexp(log_m, dim=-1)
        r_lse[:, t, :] = rl
        log_m = log_m - rl.unsqueeze(-1)
        cl = torch.logsumexp(log_m, dim=-2)
        c_lse[:, t, :] = cl
        log_m = log_m - cl.unsqueeze(-2)
    p_fin = torch.exp(log_m)
    return p_fin.reshape(orig_shape), log_m.reshape(orig_shape), r_lse, c_lse


def _sinkhorn_knopp_bwd_o1_torch_ref(
    grad_out: torch.Tensor,
    p_fin: torch.Tensor,
    log_fin: torch.Tensor,
    r_lse: torch.Tensor,
    c_lse: torch.Tensor,
    iters: int,
) -> torch.Tensor:
    """Exact O(iters) reverse-stepping backward matching `_sinkhorn_knopp_bwd_kernel`."""
    orig_shape = p_fin.shape
    N = int(orig_shape[-1])
    g = grad_out.reshape(-1, N, N).float() * p_fin.reshape(-1, N, N).float()
    log_m = log_fin.reshape(-1, N, N).float()
    for t in range(int(iters) - 1, -1, -1):
        p_col = torch.exp(log_m)
        r_t = log_m + c_lse[:, t, :].unsqueeze(-2)
        p_row = torch.exp(r_t)
        log_m = r_t + r_lse[:, t, :].unsqueeze(-1)
        g = g - p_col * g.sum(dim=-2, keepdim=True)
        g = g - p_row * g.sum(dim=-1, keepdim=True)
    return g.reshape(orig_shape)


def _sinkhorn_knopp_bwd_torch_ref(
    grad_out: torch.Tensor,
    logits: torch.Tensor,
    p_fin: torch.Tensor,
    iters: int,
    *,
    log_fin: torch.Tensor | None = None,
    r_lse: torch.Tensor | None = None,
    c_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact O(iters) reverse-mode analytical backward (accepts saved state or recomputes from `logits`)."""
    if log_fin is None or r_lse is None or c_lse is None:
        p_state, log_fin, r_lse, c_lse = _sinkhorn_knopp_fwd_state_torch_ref(logits, iters)
        p_eff = p_state if p_fin is None else p_fin
    else:
        p_eff = p_fin
    dx = _sinkhorn_knopp_bwd_o1_torch_ref(grad_out, p_eff, log_fin, r_lse, c_lse, iters)
    return dx.to(logits.dtype)


def _triton_sinkhorn_fwd_state_impl(
    logits: torch.Tensor, iters: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = logits.shape
    N = int(orig_shape[-1])
    x_c = logits.reshape(-1, N, N).contiguous()
    M = int(x_c.shape[0])
    out = torch.empty((M, N, N), dtype=torch.float32, device=x_c.device)
    log_fin = torch.empty((M, N, N), dtype=torch.float32, device=x_c.device)
    r_lse = torch.empty((M, int(iters), N), dtype=torch.float32, device=x_c.device)
    c_lse = torch.empty((M, int(iters), N), dtype=torch.float32, device=x_c.device)
    if M > 0:
        ks = _get_triton_kernels()
        block_n = _next_pow2_min2(N)
        ks["sinkhorn_fwd"][(M,)](  # type: ignore[index]
            x_c,
            out,
            log_fin,
            r_lse,
            c_lse,
            int(iters),
            N=N,
            BLOCK_N=block_n,
        )
    return out.reshape(orig_shape), log_fin.reshape(orig_shape), r_lse, c_lse


def _triton_sinkhorn_bwd_o1_impl(
    grad_out: torch.Tensor,
    p_fin: torch.Tensor,
    log_fin: torch.Tensor,
    r_lse: torch.Tensor,
    c_lse: torch.Tensor,
    iters: int,
) -> torch.Tensor:
    orig_shape = p_fin.shape
    N = int(orig_shape[-1])
    dp_c = grad_out.reshape(-1, N, N).contiguous()
    p_c = p_fin.reshape(-1, N, N).contiguous()
    lf_c = log_fin.reshape(-1, N, N).contiguous()
    rl_c = r_lse.contiguous()
    cl_c = c_lse.contiguous()
    M = int(p_c.shape[0])
    dx = torch.empty((M, N, N), dtype=torch.float32, device=p_c.device)
    if M > 0:
        ks = _get_triton_kernels()
        block_n = _next_pow2_min2(N)
        ks["sinkhorn_bwd"][(M,)](  # type: ignore[index]
            dp_c,
            p_c,
            lf_c,
            rl_c,
            cl_c,
            dx,
            int(iters),
            N=N,
            BLOCK_N=block_n,
        )
    return dx.reshape(orig_shape)


def _mhc_read_rmsnorm_torch_ref(
    x: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    h = (x.float() * pre.float().unsqueeze(-1)).sum(dim=-2)
    r = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (h * r * weight.float()).to(x.dtype)


def _mhc_rmsnorm_linear_torch_ref(
    x: torch.Tensor, norm_weight: torch.Tensor, proj_weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    D = int(x.shape[-1])
    K = int(proj_weight.shape[0])
    lead = x.shape[:-1]
    x_f = x.reshape(-1, D).float()
    r = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w_eff = proj_weight.float() * norm_weight.float().unsqueeze(0)
    y = (x_f @ w_eff.t()) * r
    return y.reshape(*lead, K), r.reshape(-1)


def _mhc_rmsnorm_linear_bwd_torch_ref(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    inv_rms: torch.Tensor,
    need_dx: bool,
    need_dnorm: bool,
    need_dproj: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = int(x.shape[-1])
    K = int(proj_weight.shape[0])
    x_c = x.reshape(-1, D)
    M = int(x_c.shape[0])
    if M == 0 or D == 0 or K == 0 or not (need_dx or need_dnorm or need_dproj):
        return (
            torch.zeros_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
            torch.zeros_like(norm_weight) if need_dnorm else torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device),
            torch.zeros_like(proj_weight) if need_dproj else torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device),
        )
    g_c = grad_out.reshape(M, K).float()
    y_c = y.reshape(M, K).float()
    ir_c = inv_rms.reshape(M).float()
    nw_f = norm_weight.float()
    pw_f = proj_weight.float()
    g_scaled = g_c * ir_c.unsqueeze(1)
    if need_dx:
        w_eff = pw_f * nw_f.unsqueeze(0)
        coeff = (ir_c * ir_c / float(D)) * (g_c * y_c).sum(dim=-1)
        dx = (g_scaled @ w_eff - coeff.unsqueeze(1) * x_c.float()).to(x.dtype).reshape(x.shape)
    else:
        dx = torch.empty(0, dtype=x.dtype, device=x.device)
    if need_dnorm or need_dproj:
        acc = torch.mm(g_scaled.to(x_c.dtype).t(), x_c).float()
        dproj = (acc * nw_f.unsqueeze(0)).to(proj_weight.dtype) if need_dproj else torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device)
        dnorm = (acc * pw_f).sum(dim=0).to(norm_weight.dtype) if need_dnorm else torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device)
    else:
        dproj = torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device)
        dnorm = torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device)
    return dx, dnorm, dproj


def _triton_mhc_rmsnorm_linear_fwd_impl(
    x: torch.Tensor, norm_weight: torch.Tensor, proj_weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    triton = _TRITON_MOD
    assert triton is not None
    D = int(x.shape[-1])
    K = int(proj_weight.shape[0])
    lead = x.shape[:-1]
    x_c = x.reshape(-1, D).contiguous()
    M = int(x_c.shape[0])
    y = torch.empty((M, K), dtype=torch.float32, device=x.device)
    inv_rms = torch.empty((M,), dtype=torch.float32, device=x.device)
    if M > 0 and D > 0 and K > 0:
        weff = (proj_weight.float() * norm_weight.float().unsqueeze(0)).contiguous()
        block_m = 32
        block_d = 128
        block_k = max(16, 1 << (K - 1).bit_length())
        ks = _get_triton_kernels()
        ks["mhc_rmsnorm_linear_fwd"][(triton.cdiv(M, block_m),)](  # type: ignore[index]
            x_c,
            weff,
            y,
            inv_rms,
            M,
            D,
            K,
            float(eps),
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
        )
    return y.reshape(*lead, K), inv_rms


def _triton_mhc_rmsnorm_linear_bwd_impl(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    inv_rms: torch.Tensor,
    need_dx: bool,
    need_dnorm: bool,
    need_dproj: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    triton = _TRITON_MOD
    assert triton is not None
    D = int(x.shape[-1])
    K = int(proj_weight.shape[0])
    x_c = x.reshape(-1, D).contiguous()
    M = int(x_c.shape[0])
    if M == 0 or D == 0 or K == 0 or not (need_dx or need_dnorm or need_dproj):
        return (
            torch.zeros_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
            torch.zeros_like(norm_weight) if need_dnorm else torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device),
            torch.zeros_like(proj_weight) if need_dproj else torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device),
        )
    g_c = grad_out.reshape(M, K).float()
    y_c = y.reshape(M, K).float()
    ir_c = inv_rms.reshape(M).float()
    nw_f = norm_weight.float()
    pw_f = proj_weight.float()
    g_scaled = (g_c * ir_c.unsqueeze(1)).contiguous()
    if need_dx:
        weff = (pw_f * nw_f.unsqueeze(0)).contiguous()
        coeff = ((ir_c * ir_c / float(D)) * (g_c * y_c).sum(dim=-1)).contiguous()
        dx = torch.empty((M, D), dtype=x.dtype, device=x.device)
        block_m = 32
        block_d = 128
        block_k = max(16, 1 << (K - 1).bit_length())
        ks = _get_triton_kernels()
        ks["mhc_rmsnorm_linear_dx"][(triton.cdiv(M, block_m), triton.cdiv(D, block_d))](  # type: ignore[index]
            g_scaled,
            weff,
            x_c,
            coeff,
            dx,
            M,
            D,
            K,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
        )
        dx_out = dx.reshape(x.shape)
    else:
        dx_out = torch.empty(0, dtype=x.dtype, device=x.device)
    if need_dnorm or need_dproj:
        acc = torch.mm(g_scaled.to(x_c.dtype).t(), x_c).float()
        dproj = (acc * nw_f.unsqueeze(0)).to(proj_weight.dtype) if need_dproj else torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device)
        dnorm = (acc * pw_f).sum(dim=0).to(norm_weight.dtype) if need_dnorm else torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device)
    else:
        dproj = torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device)
        dnorm = torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device)
    return dx_out, dnorm, dproj


def _triton_mhc_read_rmsnorm_fwd_impl(
    x: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = int(x.shape[-2]), int(x.shape[-1])
    lead = x.shape[:-2]
    x_c = x.reshape(-1, N, C).contiguous()
    pre_c = pre.reshape(-1, N).contiguous()
    w_c = weight.contiguous()
    M = int(x_c.shape[0])
    y = torch.empty((M, C), dtype=x.dtype, device=x.device)
    inv_rms = torch.empty((M,), dtype=torch.float32, device=x.device)
    if M > 0 and C > 0:
        ks = _get_triton_kernels()
        block_c = max(32, 1 << (C - 1).bit_length())
        ks["mhc_read_rmsnorm_fwd"][(M,)](  # type: ignore[index]
            x_c,
            pre_c,
            w_c,
            y,
            inv_rms,
            C,
            float(eps),
            N=N,
            BLOCK_C=block_c,
        )
    return y.reshape(*lead, C), inv_rms


def _triton_mhc_read_rmsnorm_bwd_impl(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    need_dx: bool,
    need_dpre: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = int(x.shape[-2]), int(x.shape[-1])
    x_c = x.reshape(-1, N, C).contiguous()
    pre_c = pre.reshape(-1, N).contiguous()
    w_c = weight.contiguous()
    dy_c = grad_out.reshape(-1, C).contiguous()
    ir_c = inv_rms.contiguous()
    M = int(x_c.shape[0])
    if M == 0 or C == 0 or not (need_dx or need_dpre or need_dw):
        return (
            torch.zeros_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
            torch.zeros_like(pre) if need_dpre else torch.empty(0, dtype=pre.dtype, device=pre.device),
            torch.zeros_like(weight) if need_dw else torch.empty(0, dtype=weight.dtype, device=weight.device),
        )
    ks = _get_triton_kernels()
    block_c = max(32, 1 << (C - 1).bit_length())
    n_groups = min(M, 512)
    dx = (
        torch.empty((M, N, C), dtype=x.dtype, device=x.device)
        if need_dx
        else torch.empty(1, dtype=x.dtype, device=x.device)
    )
    dpre = (
        torch.empty((M, N), dtype=pre.dtype, device=pre.device)
        if need_dpre
        else torch.empty(1, dtype=pre.dtype, device=pre.device)
    )
    dw_part = (
        torch.empty((n_groups, C), dtype=torch.float32, device=weight.device)
        if need_dw
        else torch.empty(1, dtype=torch.float32, device=weight.device)
    )
    ks["mhc_read_rmsnorm_bwd"][(n_groups,)](  # type: ignore[index]
        dy_c,
        x_c,
        pre_c,
        w_c,
        ir_c,
        dx,
        dpre,
        dw_part,
        M,
        C,
        n_groups,
        NEED_DX=bool(need_dx),
        NEED_DPRE=bool(need_dpre),
        NEED_DW=bool(need_dw),
        N=N,
        BLOCK_C=block_c,
    )
    dx_out = dx.reshape(x.shape) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
    dpre_out = dpre.reshape(pre.shape) if need_dpre else torch.empty(0, dtype=pre.dtype, device=pre.device)
    dw_out = (
        dw_part.sum(dim=0).to(weight.dtype)
        if need_dw
        else torch.empty(0, dtype=weight.dtype, device=weight.device)
    )
    return dx_out, dpre_out, dw_out


def _triton_mhc_read_fwd_impl(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    triton = _TRITON_MOD
    assert triton is not None
    N, C = int(x.shape[-2]), int(x.shape[-1])
    lead = x.shape[:-2]
    x_c = x.reshape(-1, N, C).contiguous()
    pre_c = pre.reshape(-1, N).contiguous()
    M = int(x_c.shape[0])
    out = torch.empty((M, C), dtype=x.dtype, device=x.device)
    if M > 0 and C > 0:
        ks = _get_triton_kernels()
        block_c = 128 if C >= 128 else (64 if C >= 64 else 32)
        grid = (M, triton.cdiv(C, block_c))
        ks["mhc_read_fwd"][grid](  # type: ignore[index]
            x_c,
            pre_c,
            out,
            C,
            N=N,
            BLOCK_C=block_c,
        )
    return out.reshape(*lead, C)


def _triton_mhc_read_bwd_impl(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    pre: torch.Tensor,
    need_dx: bool,
    need_dpre: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    triton = _TRITON_MOD
    assert triton is not None
    N, C = int(x.shape[-2]), int(x.shape[-1])
    x_c = x.reshape(-1, N, C).contiguous()
    pre_c = pre.reshape(-1, N).contiguous()
    dout_c = grad_out.reshape(-1, C).contiguous()
    M = int(x_c.shape[0])
    if M == 0 or C == 0 or (not need_dx and not need_dpre):
        dx_out = torch.zeros_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
        dpre_out = torch.zeros_like(pre) if need_dpre else torch.empty(0, dtype=pre.dtype, device=pre.device)
        return dx_out, dpre_out

    ks = _get_triton_kernels()
    block_c = 128 if C >= 128 else (64 if C >= 64 else 32)
    block_n = _next_pow2_min2(N)
    n_c_chunks = min(8, max(1, triton.cdiv(C, block_c)))
    c_chunk = triton.cdiv(C, n_c_chunks)

    dx = (
        torch.empty((M, N, C), dtype=x.dtype, device=x.device)
        if need_dx
        else torch.empty(1, dtype=x.dtype, device=x.device)
    )
    dpre_part = (
        torch.empty((M, N, n_c_chunks), dtype=torch.float32, device=pre.device)
        if need_dpre
        else torch.empty(1, dtype=torch.float32, device=pre.device)
    )
    ks["mhc_read_bwd"][(M, n_c_chunks)](  # type: ignore[index]
        dout_c,
        x_c,
        pre_c,
        dx,
        dpre_part,
        C,
        c_chunk,
        n_c_chunks,
        NEED_DX=bool(need_dx),
        NEED_DPRE=bool(need_dpre),
        N=N,
        BLOCK_N=block_n,
        BLOCK_C=block_c,
    )
    dx_out = dx.reshape(x.shape) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
    dpre_out = (
        (dpre_part.squeeze(-1) if n_c_chunks == 1 else dpre_part.sum(dim=-1)).to(pre.dtype).reshape(pre.shape)
        if need_dpre
        else torch.empty(0, dtype=pre.dtype, device=pre.device)
    )
    return dx_out, dpre_out


def _triton_mhc_write_fwd_impl(
    x: torch.Tensor,
    branch: torch.Tensor,
    post: torch.Tensor,
    mixing: torch.Tensor,
) -> torch.Tensor:
    triton = _TRITON_MOD
    assert triton is not None
    N, C = int(x.shape[-2]), int(x.shape[-1])
    x_c = x.reshape(-1, N, C).contiguous()
    br_c = branch.reshape(-1, C).contiguous()
    post_c = post.reshape(-1, N).contiguous()
    mix_c = mixing.reshape(-1, N, N).contiguous()
    M = int(x_c.shape[0])
    out = torch.empty((M, N, C), dtype=x.dtype, device=x.device)
    if M > 0 and C > 0:
        ks = _get_triton_kernels()
        block_c = 128 if C >= 128 else (64 if C >= 64 else 32)
        block_n = _next_pow2_min2(N)
        grid = (M, triton.cdiv(C, block_c))
        ks["mhc_write_fwd"][grid](  # type: ignore[index]
            x_c,
            br_c,
            post_c,
            mix_c,
            out,
            C,
            N=N,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
        )
    return out.reshape(x.shape)


def _triton_mhc_write_bwd_impl(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    branch: torch.Tensor,
    post: torch.Tensor,
    mixing: torch.Tensor,
    need_dx: bool,
    need_dbr: bool,
    need_dpost: bool,
    need_dmix: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    triton = _TRITON_MOD
    assert triton is not None
    N, C = int(x.shape[-2]), int(x.shape[-1])
    x_c = x.reshape(-1, N, C).contiguous()
    br_c = branch.reshape(-1, C).contiguous()
    post_c = post.reshape(-1, N).contiguous()
    mix_c = mixing.reshape(-1, N, N).contiguous()
    dy_c = grad_out.reshape(-1, N, C).contiguous()
    M = int(x_c.shape[0])
    if M == 0 or C == 0 or not (need_dx or need_dbr or need_dpost or need_dmix):
        return (
            torch.zeros_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
            torch.zeros_like(branch) if need_dbr else torch.empty(0, dtype=branch.dtype, device=branch.device),
            torch.zeros_like(post) if need_dpost else torch.empty(0, dtype=post.dtype, device=post.device),
            torch.zeros_like(mixing) if need_dmix else torch.empty(0, dtype=mixing.dtype, device=mixing.device),
        )

    ks = _get_triton_kernels()
    block_c = 128 if C >= 128 else (64 if C >= 64 else 32)
    block_n = _next_pow2_min2(N)
    n_c_chunks = min(8, max(1, triton.cdiv(C, block_c)))
    c_chunk = triton.cdiv(C, n_c_chunks)

    dx = (
        torch.empty((M, N, C), dtype=x.dtype, device=x.device)
        if need_dx
        else torch.empty(1, dtype=x.dtype, device=x.device)
    )
    dbr = (
        torch.empty((M, C), dtype=branch.dtype, device=branch.device)
        if need_dbr
        else torch.empty(1, dtype=branch.dtype, device=branch.device)
    )
    dpost_part = (
        torch.empty((M, N, n_c_chunks), dtype=torch.float32, device=post.device)
        if need_dpost
        else torch.empty(1, dtype=torch.float32, device=post.device)
    )
    dmix_part = (
        torch.empty((M, N, N, n_c_chunks), dtype=torch.float32, device=mixing.device)
        if need_dmix
        else torch.empty(1, dtype=torch.float32, device=mixing.device)
    )
    ks["mhc_write_bwd"][(M, n_c_chunks)](  # type: ignore[index]
        dy_c,
        x_c,
        br_c,
        post_c,
        mix_c,
        dx,
        dbr,
        dpost_part,
        dmix_part,
        C,
        c_chunk,
        n_c_chunks,
        NEED_DX=bool(need_dx),
        NEED_DBR=bool(need_dbr),
        NEED_DPOST=bool(need_dpost),
        NEED_DMIX=bool(need_dmix),
        N=N,
        BLOCK_N=block_n,
        BLOCK_C=block_c,
    )
    dx_out = dx.reshape(x.shape) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
    dbr_out = dbr.reshape(branch.shape) if need_dbr else torch.empty(0, dtype=branch.dtype, device=branch.device)
    dpost_out = (
        (dpost_part.squeeze(-1) if n_c_chunks == 1 else dpost_part.sum(dim=-1)).to(post.dtype).reshape(post.shape)
        if need_dpost
        else torch.empty(0, dtype=post.dtype, device=post.device)
    )
    dmix_out = (
        (dmix_part.squeeze(-1) if n_c_chunks == 1 else dmix_part.sum(dim=-1)).to(mixing.dtype).reshape(mixing.shape)
        if need_dmix
        else torch.empty(0, dtype=mixing.dtype, device=mixing.device)
    )
    return dx_out, dbr_out, dpost_out, dmix_out


def _ensure_mhc_custom_ops() -> tuple[object, object, object]:
    """Register Dynamo-opaque `torch.library.custom_op` wrappers for mHC Sinkhorn, read, and write."""
    global _MHC_CUSTOM_OPS_REGISTERED
    if not _MHC_CUSTOM_OPS_REGISTERED:
        # ---- 1. Sinkhorn-Knopp (O(iters) reverse-stepping backward via saved log_fin/r_lse/c_lse) ----
        @torch.library.custom_op("nothingup::sinkhorn_knopp_triton_fwd_state", mutates_args=())
        def _sk_state_op(
            logits: torch.Tensor, iters: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if logits.is_cuda and has_triton():
                return _triton_sinkhorn_fwd_state_impl(logits, iters)
            return _sinkhorn_knopp_fwd_state_torch_ref(logits, iters)

        @_sk_state_op.register_fake
        def _sk_state_fake(
            logits: torch.Tensor, iters: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            N = int(logits.shape[-1])
            M = logits.numel() // max(1, N * N)
            p = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
            lf = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
            rl = torch.empty((M, int(iters), N), dtype=torch.float32, device=logits.device)
            cl = torch.empty((M, int(iters), N), dtype=torch.float32, device=logits.device)
            return p, lf, rl, cl

        @torch.library.custom_op("nothingup::sinkhorn_knopp_triton_bwd_o1", mutates_args=())
        def _sk_bwd_o1_op(
            grad_out: torch.Tensor,
            p_fin: torch.Tensor,
            log_fin: torch.Tensor,
            r_lse: torch.Tensor,
            c_lse: torch.Tensor,
            iters: int,
        ) -> torch.Tensor:
            if p_fin.is_cuda and has_triton():
                return _triton_sinkhorn_bwd_o1_impl(grad_out, p_fin, log_fin, r_lse, c_lse, iters)
            return _sinkhorn_knopp_bwd_o1_torch_ref(grad_out, p_fin, log_fin, r_lse, c_lse, iters)

        @_sk_bwd_o1_op.register_fake
        def _sk_bwd_o1_fake(
            grad_out: torch.Tensor,
            p_fin: torch.Tensor,
            log_fin: torch.Tensor,
            r_lse: torch.Tensor,
            c_lse: torch.Tensor,
            iters: int,
        ) -> torch.Tensor:
            del grad_out, log_fin, r_lse, c_lse, iters
            return torch.empty_like(p_fin)

        def _sk_state_setup(ctx, inputs, output):
            logits, iters = inputs
            p_fin, log_fin, r_lse, c_lse = output
            ctx.save_for_backward(p_fin, log_fin, r_lse, c_lse)
            ctx.iters = int(iters)
            ctx.logits_dtype = logits.dtype
            ctx.mark_non_differentiable(log_fin, r_lse, c_lse)

        def _sk_state_backward(ctx, grad_p: torch.Tensor, grad_lf, grad_rl, grad_cl):
            del grad_lf, grad_rl, grad_cl
            p_fin, log_fin, r_lse, c_lse = ctx.saved_tensors
            if not ctx.needs_input_grad[0] or grad_p is None:
                return None, None
            dx = torch.ops.nothingup.sinkhorn_knopp_triton_bwd_o1(
                grad_p, p_fin, log_fin, r_lse, c_lse, ctx.iters
            )
            return dx.to(ctx.logits_dtype), None

        _sk_state_op.register_autograd(_sk_state_backward, setup_context=_sk_state_setup)

        def _sk_wrapper(logits: torch.Tensor, iters: int) -> torch.Tensor:
            return torch.ops.nothingup.sinkhorn_knopp_triton_fwd_state(logits, int(iters))[0]

        # ---- 1b. Fused mHC Read + RMSNorm ----
        @torch.library.custom_op("nothingup::mhc_read_rmsnorm_triton_state", mutates_args=())
        def _rd_norm_state_op(
            x: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if x.is_cuda and has_triton() and int(x.shape[-1]) <= 4096:
                return _triton_mhc_read_rmsnorm_fwd_impl(x, pre, weight, eps)
            h = (x.float() * pre.float().unsqueeze(-1)).sum(dim=-2)
            r = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            y = (h * r * weight.float()).to(x.dtype)
            return y, r.reshape(-1)

        @_rd_norm_state_op.register_fake
        def _rd_norm_state_fake(
            x: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del pre, weight, eps
            C = int(x.shape[-1])
            lead = x.shape[:-2]
            M = x.numel() // max(1, int(x.shape[-2]) * C)
            return (
                torch.empty((*lead, C), dtype=x.dtype, device=x.device),
                torch.empty((M,), dtype=torch.float32, device=x.device),
            )

        @torch.library.custom_op("nothingup::mhc_read_rmsnorm_triton_bwd", mutates_args=())
        def _rd_norm_bwd_op(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            pre: torch.Tensor,
            weight: torch.Tensor,
            inv_rms: torch.Tensor,
            need_dx: bool,
            need_dpre: bool,
            need_dw: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if x.is_cuda and has_triton() and int(x.shape[-1]) <= 4096:
                return _triton_mhc_read_rmsnorm_bwd_impl(
                    grad_out, x, pre, weight, inv_rms, need_dx, need_dpre, need_dw
                )
            C = int(x.shape[-1])
            h = (x.float() * pre.float().unsqueeze(-1)).sum(dim=-2)
            r = inv_rms.reshape(*h.shape[:-1], 1).float()
            dy_f = grad_out.float()
            dw = (
                (dy_f * h * r).reshape(-1, C).sum(dim=0).to(weight.dtype)
                if need_dw
                else torch.empty(0, dtype=weight.dtype, device=weight.device)
            )
            dy_w = dy_f * weight.float()
            dot = (dy_w * h).mean(dim=-1, keepdim=True)
            dh = r * (dy_w - h * (r * r) * dot)
            dx = (
                (dh.unsqueeze(-2) * pre.float().unsqueeze(-1)).to(x.dtype)
                if need_dx
                else torch.empty(0, dtype=x.dtype, device=x.device)
            )
            dpre = (
                (dh.unsqueeze(-2) * x.float()).sum(dim=-1).to(pre.dtype)
                if need_dpre
                else torch.empty(0, dtype=pre.dtype, device=pre.device)
            )
            return dx, dpre, dw

        @_rd_norm_bwd_op.register_fake
        def _rd_norm_bwd_fake(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            pre: torch.Tensor,
            weight: torch.Tensor,
            inv_rms: torch.Tensor,
            need_dx: bool,
            need_dpre: bool,
            need_dw: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            del grad_out, inv_rms
            return (
                torch.empty_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
                torch.empty_like(pre) if need_dpre else torch.empty(0, dtype=pre.dtype, device=pre.device),
                torch.empty_like(weight) if need_dw else torch.empty(0, dtype=weight.dtype, device=weight.device),
            )

        def _rd_norm_setup(ctx, inputs, output):
            x, pre, weight, _eps = inputs
            _y, inv_rms = output
            ctx.save_for_backward(x, pre, weight, inv_rms)
            ctx.mark_non_differentiable(inv_rms)

        def _rd_norm_backward(ctx, grad_y: torch.Tensor, grad_ir):
            del grad_ir
            x, pre, weight, inv_rms = ctx.saved_tensors
            need_dx = bool(ctx.needs_input_grad[0])
            need_dpre = bool(ctx.needs_input_grad[1])
            need_dw = bool(ctx.needs_input_grad[2])
            if not (need_dx or need_dpre or need_dw) or grad_y is None:
                return None, None, None, None
            dx, dpre, dw = torch.ops.nothingup.mhc_read_rmsnorm_triton_bwd(
                grad_y, x, pre, weight, inv_rms, need_dx, need_dpre, need_dw
            )
            return (
                dx if need_dx else None,
                dpre if need_dpre else None,
                dw if need_dw else None,
                None,
            )

        _rd_norm_state_op.register_autograd(_rd_norm_backward, setup_context=_rd_norm_setup)

        # ---- 1c. Fused mHC Dynamic Routing: RMSNorm(N*C) + Linear(N*C -> K) ----
        @torch.library.custom_op("nothingup::mhc_rmsnorm_linear_triton_state", mutates_args=())
        def _rn_lin_state_op(
            x: torch.Tensor, norm_weight: torch.Tensor, proj_weight: torch.Tensor, eps: float
        ) -> tuple[torch.Tensor, torch.Tensor]:
            K = int(proj_weight.shape[0])
            if x.is_cuda and has_triton() and _TRITON_MOD is not None and 1 <= K <= 128:
                return _triton_mhc_rmsnorm_linear_fwd_impl(x, norm_weight, proj_weight, eps)
            return _mhc_rmsnorm_linear_torch_ref(x, norm_weight, proj_weight, eps)

        @_rn_lin_state_op.register_fake
        def _rn_lin_state_fake(
            x: torch.Tensor, norm_weight: torch.Tensor, proj_weight: torch.Tensor, eps: float
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del norm_weight, eps
            D = int(x.shape[-1])
            K = int(proj_weight.shape[0])
            lead = x.shape[:-1]
            M = x.numel() // max(1, D)
            return (
                torch.empty((*lead, K), dtype=torch.float32, device=x.device),
                torch.empty((M,), dtype=torch.float32, device=x.device),
            )

        @torch.library.custom_op("nothingup::mhc_rmsnorm_linear_triton_bwd", mutates_args=())
        def _rn_lin_bwd_op(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            norm_weight: torch.Tensor,
            proj_weight: torch.Tensor,
            inv_rms: torch.Tensor,
            need_dx: bool,
            need_dnorm: bool,
            need_dproj: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            K = int(proj_weight.shape[0])
            if x.is_cuda and has_triton() and _TRITON_MOD is not None and 1 <= K <= 128:
                return _triton_mhc_rmsnorm_linear_bwd_impl(
                    grad_out, x, y, norm_weight, proj_weight, inv_rms, need_dx, need_dnorm, need_dproj
                )
            return _mhc_rmsnorm_linear_bwd_torch_ref(
                grad_out, x, y, norm_weight, proj_weight, inv_rms, need_dx, need_dnorm, need_dproj
            )

        @_rn_lin_bwd_op.register_fake
        def _rn_lin_bwd_fake(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            norm_weight: torch.Tensor,
            proj_weight: torch.Tensor,
            inv_rms: torch.Tensor,
            need_dx: bool,
            need_dnorm: bool,
            need_dproj: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            del grad_out, y, inv_rms
            return (
                torch.empty_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
                torch.empty_like(norm_weight)
                if need_dnorm
                else torch.empty(0, dtype=norm_weight.dtype, device=norm_weight.device),
                torch.empty_like(proj_weight)
                if need_dproj
                else torch.empty(0, dtype=proj_weight.dtype, device=proj_weight.device),
            )

        def _rn_lin_setup(ctx, inputs, output):
            x, norm_weight, proj_weight, _eps = inputs
            y, inv_rms = output
            ctx.save_for_backward(x, y, norm_weight, proj_weight, inv_rms)
            ctx.mark_non_differentiable(inv_rms)

        def _rn_lin_backward(ctx, grad_y: torch.Tensor, grad_ir):
            del grad_ir
            x, y, norm_weight, proj_weight, inv_rms = ctx.saved_tensors
            need_dx = bool(ctx.needs_input_grad[0])
            need_dnorm = bool(ctx.needs_input_grad[1])
            need_dproj = bool(ctx.needs_input_grad[2])
            if not (need_dx or need_dnorm or need_dproj) or grad_y is None:
                return None, None, None, None
            dx, dnorm, dproj = torch.ops.nothingup.mhc_rmsnorm_linear_triton_bwd(
                grad_y, x, y, norm_weight, proj_weight, inv_rms, need_dx, need_dnorm, need_dproj
            )
            return (
                dx if need_dx else None,
                dnorm if need_dnorm else None,
                dproj if need_dproj else None,
                None,
            )

        _rn_lin_state_op.register_autograd(_rn_lin_backward, setup_context=_rn_lin_setup)

        def _sk_compat_entry(logits: torch.Tensor, iters: int) -> torch.Tensor:
            return _sk_wrapper(logits, iters)

        globals()["_SK_OP_WRAPPER"] = _sk_compat_entry

        # ---- 2. mHC Read ----
        @torch.library.custom_op("nothingup::mhc_read_triton", mutates_args=())
        def _read_op(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
            if x.is_cuda and has_triton():
                return _triton_mhc_read_fwd_impl(x, pre)
            return (x.float() * pre.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)

        @_read_op.register_fake
        def _read_fake(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
            del pre
            return torch.empty((*x.shape[:-2], x.shape[-1]), dtype=x.dtype, device=x.device)

        @torch.library.custom_op("nothingup::mhc_read_triton_bwd", mutates_args=())
        def _read_bwd_op(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            pre: torch.Tensor,
            need_dx: bool,
            need_dpre: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if x.is_cuda and has_triton():
                return _triton_mhc_read_bwd_impl(grad_out, x, pre, need_dx, need_dpre)
            dy_f = grad_out.float()
            dx = (dy_f.unsqueeze(-2) * pre.float().unsqueeze(-1)).to(x.dtype) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
            dpre = (dy_f.unsqueeze(-2) * x.float()).sum(dim=-1).to(pre.dtype) if need_dpre else torch.empty(0, dtype=pre.dtype, device=pre.device)
            return dx, dpre

        @_read_bwd_op.register_fake
        def _read_bwd_fake(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            pre: torch.Tensor,
            need_dx: bool,
            need_dpre: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del grad_out
            dx = torch.empty_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
            dpre = torch.empty_like(pre) if need_dpre else torch.empty(0, dtype=pre.dtype, device=pre.device)
            return dx, dpre

        def _read_setup(ctx, inputs, output):
            del output
            x, pre = inputs
            ctx.save_for_backward(x, pre)

        def _read_backward(ctx, grad_out: torch.Tensor):
            x, pre = ctx.saved_tensors
            need_dx = bool(ctx.needs_input_grad[0])
            need_dpre = bool(ctx.needs_input_grad[1])
            dx, dpre = torch.ops.nothingup.mhc_read_triton_bwd(grad_out, x, pre, need_dx, need_dpre)
            return dx if need_dx else None, dpre if need_dpre else None

        _read_op.register_autograd(_read_backward, setup_context=_read_setup)

        # ---- 3. mHC Write ----
        @torch.library.custom_op("nothingup::mhc_write_triton", mutates_args=())
        def _write_op(
            x: torch.Tensor,
            branch: torch.Tensor,
            post: torch.Tensor,
            mixing: torch.Tensor,
        ) -> torch.Tensor:
            if x.is_cuda and has_triton():
                return _triton_mhc_write_fwd_impl(x, branch, post, mixing)
            mixed = torch.einsum("...nm,...md->...nd", mixing.float(), x.float())
            update = post.float().unsqueeze(-1) * branch.float().unsqueeze(-2)
            return (mixed + update).to(x.dtype)

        @_write_op.register_fake
        def _write_fake(
            x: torch.Tensor,
            branch: torch.Tensor,
            post: torch.Tensor,
            mixing: torch.Tensor,
        ) -> torch.Tensor:
            del branch, post, mixing
            return torch.empty_like(x)

        @torch.library.custom_op("nothingup::mhc_write_triton_bwd", mutates_args=())
        def _write_bwd_op(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            branch: torch.Tensor,
            post: torch.Tensor,
            mixing: torch.Tensor,
            need_dx: bool,
            need_dbr: bool,
            need_dpost: bool,
            need_dmix: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if x.is_cuda and has_triton():
                return _triton_mhc_write_bwd_impl(
                    grad_out, x, branch, post, mixing, need_dx, need_dbr, need_dpost, need_dmix
                )
            dy_f = grad_out.float()
            dx = (
                torch.einsum("...nm,...nd->...md", mixing.float(), dy_f).to(x.dtype)
                if need_dx
                else torch.empty(0, dtype=x.dtype, device=x.device)
            )
            dbr = (
                (post.float().unsqueeze(-1) * dy_f).sum(dim=-2).to(branch.dtype)
                if need_dbr
                else torch.empty(0, dtype=branch.dtype, device=branch.device)
            )
            dpost = (
                (dy_f * branch.float().unsqueeze(-2)).sum(dim=-1).to(post.dtype)
                if need_dpost
                else torch.empty(0, dtype=post.dtype, device=post.device)
            )
            dmix = (
                torch.einsum("...nd,...md->...nm", dy_f, x.float()).to(mixing.dtype)
                if need_dmix
                else torch.empty(0, dtype=mixing.dtype, device=mixing.device)
            )
            return dx, dbr, dpost, dmix

        @_write_bwd_op.register_fake
        def _write_bwd_fake(
            grad_out: torch.Tensor,
            x: torch.Tensor,
            branch: torch.Tensor,
            post: torch.Tensor,
            mixing: torch.Tensor,
            need_dx: bool,
            need_dbr: bool,
            need_dpost: bool,
            need_dmix: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            del grad_out
            return (
                torch.empty_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device),
                torch.empty_like(branch) if need_dbr else torch.empty(0, dtype=branch.dtype, device=branch.device),
                torch.empty_like(post) if need_dpost else torch.empty(0, dtype=post.dtype, device=post.device),
                torch.empty_like(mixing) if need_dmix else torch.empty(0, dtype=mixing.dtype, device=mixing.device),
            )

        def _write_setup(ctx, inputs, output):
            del output
            x, branch, post, mixing = inputs
            ctx.save_for_backward(x, branch, post, mixing)

        def _write_backward(ctx, grad_out: torch.Tensor):
            x, branch, post, mixing = ctx.saved_tensors
            need_dx = bool(ctx.needs_input_grad[0])
            need_dbr = bool(ctx.needs_input_grad[1])
            need_dpost = bool(ctx.needs_input_grad[2])
            need_dmix = bool(ctx.needs_input_grad[3])
            dx, dbr, dpost, dmix = torch.ops.nothingup.mhc_write_triton_bwd(
                grad_out, x, branch, post, mixing, need_dx, need_dbr, need_dpost, need_dmix
            )
            return (
                dx if need_dx else None,
                dbr if need_dbr else None,
                dpost if need_dpost else None,
                dmix if need_dmix else None,
            )

        _write_op.register_autograd(_write_backward, setup_context=_write_setup)
        _MHC_CUSTOM_OPS_REGISTERED = True

    return (
        globals()["_SK_OP_WRAPPER"],
        torch.ops.nothingup.mhc_read_triton,
        torch.ops.nothingup.mhc_write_triton,
    )


def triton_mhc_read_rmsnorm(
    x: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Fused Triton mHC readout + trailing RMSNorm `(..., N, C) -> (..., C)` with deterministic backward."""
    N, C = int(x.shape[-2]), int(x.shape[-1])
    if (
        x.is_cuda
        and has_triton()
        and 1 <= N <= 8
        and 1 <= C <= 4096
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and pre.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        _ensure_mhc_custom_ops()
        return torch.ops.nothingup.mhc_read_rmsnorm_triton_state(x, pre, weight, float(eps))[0]
    return _mhc_read_rmsnorm_torch_ref(x, pre, weight, float(eps))


def triton_mhc_rmsnorm_linear(
    x: torch.Tensor, norm_weight: torch.Tensor, proj_weight: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Fused Triton RMSNorm(D) + Linear(D -> K) returning FP32 `(..., K)` with zero `(M, D)` HBM intermediate."""
    K = int(proj_weight.shape[0])
    if (
        x.is_cuda
        and has_triton()
        and 1 <= K <= 128
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and norm_weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and proj_weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        _ensure_mhc_custom_ops()
        return torch.ops.nothingup.mhc_rmsnorm_linear_triton_state(x, norm_weight, proj_weight, float(eps))[0]
    return _mhc_rmsnorm_linear_torch_ref(x, norm_weight, proj_weight, float(eps))[0]


def triton_sinkhorn_knopp(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Fused Triton log-domain Sinkhorn-Knopp (`1 <= N <= 8`, CUDA) with exact analytical backward."""
    if iters < 1:
        raise ValueError(f"sinkhorn_knopp requires iters >= 1, got {iters}")
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2]:
        raise ValueError(f"sinkhorn_knopp expects (..., N, N) tensor, got shape {tuple(logits.shape)}")
    N = int(logits.shape[-1])
    if (
        logits.is_cuda
        and has_triton()
        and 1 <= N <= 8
        and iters <= 32
        and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _ensure_mhc_custom_ops()[0](logits, int(iters))  # type: ignore[operator]
    return _sinkhorn_knopp_torch_ref(logits, iters)


def triton_mhc_read(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Fused Triton mHC readout `(..., N, C) -> (..., C)` in FP32 with deterministic two-stage backward."""
    N = int(x.shape[-2])
    if (
        x.is_cuda
        and has_triton()
        and 1 <= N <= 8
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and pre.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _ensure_mhc_custom_ops()[1](x, pre)  # type: ignore[operator]
    return (x.float() * pre.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)


def triton_mhc_write(
    x: torch.Tensor,
    branch: torch.Tensor,
    post: torch.Tensor,
    mixing: torch.Tensor,
) -> torch.Tensor:
    """Fused Triton mHC stream mixing + branch write `(..., N, C)` in FP32 with deterministic backward."""
    N = int(x.shape[-2])
    if (
        x.is_cuda
        and has_triton()
        and 1 <= N <= 8
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and branch.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and post.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixing.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _ensure_mhc_custom_ops()[2](x, branch, post, mixing)  # type: ignore[operator]
    mixed = torch.einsum("...nm,...md->...nd", mixing.float(), x.float())
    update = post.float().unsqueeze(-1) * branch.float().unsqueeze(-2)
    return (mixed + update).to(x.dtype)
