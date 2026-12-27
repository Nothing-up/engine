"""State-space and linear-attention layers (`Mamba2`, `DeltaNet`) for `gpt_torch_ext`."""

from __future__ import annotations

import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch import LayerCache
from nothingup.kernel.models.gpt_torch_ext_primitives import (
    RMSNorm,
    fla_delta_rule,
    fla_simple_gla,
    fused_linear_split,
    kernels,
)

_UNSET = object()
_FLA_DELTA_L2NORM_CACHE: dict[int, bool] = {}
_FLA_RMS_NORM_GATED_CACHE: object = _UNSET


def _causal_conv_slot() -> str | None:
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    return prof.selected_kernels.get("causal_conv") if prof is not None else None


def _fla_delta_supports_qk_l2norm(kernel) -> bool:
    kid = id(kernel)
    if kid not in _FLA_DELTA_L2NORM_CACHE:
        try:
            sig = inspect.signature(kernel)
            _FLA_DELTA_L2NORM_CACHE[kid] = "use_qk_l2norm_in_kernel" in sig.parameters
        except (TypeError, ValueError):
            _FLA_DELTA_L2NORM_CACHE[kid] = False
    return _FLA_DELTA_L2NORM_CACHE[kid]


def _fla_rms_norm_gated_spec():
    """Cached `(fn, param_kind)` for `fla`'s fused gated RMSNorm, or `(None, None)` when unavailable."""
    global _FLA_RMS_NORM_GATED_CACHE
    if _FLA_RMS_NORM_GATED_CACHE is _UNSET:
        found = (None, None)
        try:
            from fla.modules.fused_norm_gate import rms_norm_gated  # type: ignore[import-not-found]

            sig = inspect.signature(rms_norm_gated)
            params = sig.parameters
            if "activation" in params and "eps" in params and ("g" in params or "z" in params):
                found = (rms_norm_gated, "gated")
        except Exception:  # noqa: BLE001 - no fla, or incompatible version
            found = (None, None)
        _FLA_RMS_NORM_GATED_CACHE = found
    return _FLA_RMS_NORM_GATED_CACHE


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """(..., T) -> (..., T, T): the sum of x over (s, t] for s <= t, minus infinity above the diagonal."""
    T = x.shape[-1]
    c = torch.cumsum(x, dim=-1)
    d = c[..., :, None] - c[..., None, :]
    return torch.where(
        torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)),
        d,
        torch.full_like(d, -float("inf")),
    )


def causal_conv(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    K: int,
    doc_ids: torch.Tensor | None = None,
    *,
    silu: bool = False,
) -> torch.Tensor:
    """A depthwise causal convolution over time: x (B,T,C), w (C,K,1), b (C), optionally masked by `doc_ids`.

    On CUDA when the active `causal_conv` kernel slot selects `cuda_causal_conv1d` or `triton_eos_conv1d`,
    delegates to `triton_kernels.causal_conv1d_doc_silu`. Otherwise uses the exact `torch.compile`-friendly
    vectorized `unfold` path with optional fused `F.silu`.
    """
    if x.is_cuda and _causal_conv_slot() in ("cuda_causal_conv1d", "triton_eos_conv1d"):
        try:
            from nothingup.kernel import triton_kernels

            return triton_kernels.causal_conv1d_doc_silu(x, w, b, doc_ids=doc_ids, silu=silu)
        except ImportError:
            pass
    if doc_ids is None:
        xp = F.pad(x.transpose(1, 2), (K - 1, 0))
        out = F.conv1d(xp, w.reshape(w.shape[0], 1, w.shape[1]), b, groups=x.shape[-1]).transpose(1, 2)
        return F.silu(out) if silu else out
    B, T, C = x.shape
    wf = w.reshape(C, K).to(x.dtype)
    if K <= 1:
        out = x * wf[:, 0].view(1, 1, C) + b.to(x.dtype).view(1, 1, C)
        return F.silu(out) if silu else out
    x_pad = F.pad(x, (0, 0, K - 1, 0))  # (B, T + K - 1, C)
    x_win = x_pad.unfold(1, K, 1)  # (B, T, C, K) zero-copy strided view
    doc_pad = F.pad(doc_ids, (K - 1, 0), value=-1)  # (B, T + K - 1)
    doc_win = doc_pad.unfold(1, K, 1)  # (B, T, K)
    valid = (doc_win == doc_ids.unsqueeze(-1)).to(x.dtype)  # (B, T, K)
    out = (x_win * valid.unsqueeze(2) * wf.view(1, 1, C, K)).sum(dim=-1)
    out = out + b.to(x.dtype).view(1, 1, C)
    return F.silu(out) if silu else out


def _doc_starts(doc_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Boolean `(B, T)` mask that is True at token `t > 0` where a new packed document starts."""
    if doc_ids is None or doc_ids.shape[1] <= 1:
        return None
    starts = torch.zeros_like(doc_ids, dtype=torch.bool)
    starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    return starts


def ssd(
    x,
    dt,
    A,
    Bm,
    Cm,
    D,
    chunk: int = 64,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    """The Mamba-2 state-space duality, chunked: fla-core's BF16 Tensor-Core kernel when NOTHINGUP_KERNELS names
    "mamba" on CUDA (`ssd_gla`), else the PyTorch path in float32 (`ssd_torch`), both supporting `<eos>` resets."""
    if x.is_cuda and "mamba" in kernels():
        kernel = fla_simple_gla()
        if kernel is not None:
            return ssd_gla(x, dt, A, Bm, Cm, D, kernel, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
    return ssd_torch(x, dt, A, Bm, Cm, D, chunk, doc_ids=doc_ids)


def ssd_gla(
    x,
    dt,
    A,
    Bm,
    Cm,
    D,
    kernel,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    """Simple GLA mapping for Mamba-2 (`fla.ops.simple_gla.chunk_simple_gla`).

    Keeps `q, k, v` in compute dtype (`bfloat16` on CUDA for Tensor Core acceleration) while keeping
    log-decay `g = dt * A` in `float32`, and passes `cu_seqlens` (or applies `<eos>` log-decay resets)
    so recurrent state never bleeds across packed documents.
    """
    B, T, H, _ = x.shape
    N = Bm.shape[-1]
    cdtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
    dt_f = dt.float()
    g = (dt_f * A.float()[None, None, :]).contiguous()
    if cu_seqlens is not None:
        q = Cm.to(cdtype).unsqueeze(2).expand(B, T, H, N).reshape(1, B * T, H, N).contiguous()
        k = Bm.to(cdtype).unsqueeze(2).expand(B, T, H, N).reshape(1, B * T, H, N).contiguous()
        v = (x.float() * dt_f[..., None]).to(cdtype).reshape(1, B * T, H, x.shape[-1]).contiguous()
        g_flat = g.reshape(1, B * T, H).contiguous()
        o, _ = kernel(q, k, v, g_flat, scale=1.0, cu_seqlens=cu_seqlens)
        o = o.reshape(B, T, H, x.shape[-1])
    else:
        starts = _doc_starts(doc_ids)
        if starts is not None:
            g = torch.where(starts.unsqueeze(-1), torch.full_like(g, -40.0), g)
        q = Cm.to(cdtype).unsqueeze(2).expand(B, T, H, N).contiguous()
        k = Bm.to(cdtype).unsqueeze(2).expand(B, T, H, N).contiguous()
        v = (x.float() * dt_f[..., None]).to(cdtype).contiguous()
        o, _ = kernel(q, k, v, g, scale=1.0)
    return o.float() + x.float() * D.float()[None, None, :, None]


def ssd_torch(
    x,
    dt,
    A,
    Bm,
    Cm,
    D,
    chunk: int = 64,
    dtype: torch.dtype = torch.float32,
    *,
    doc_ids: torch.Tensor | None = None,
):
    """The Mamba-2 state-space duality, chunked, in PyTorch (with exact `<eos>`-reset when `doc_ids` is set)."""
    B, T, H, P = x.shape
    Q = min(chunk, T)
    pad = (-T) % Q
    x, dt, Bm, Cm = (a.to(dtype) for a in (x, dt, Bm, Cm))
    if dtype != torch.float32:
        A, D = A.to(dtype), D.to(dtype)
    skip = x * D[None, None, :, None]
    a_raw = dt * A[None, None, :]
    starts = _doc_starts(doc_ids)
    if starts is not None:
        reset_val = -500.0 if dtype == torch.float64 else -40.0
        a_raw = torch.where(starts.unsqueeze(-1), torch.full_like(a_raw, reset_val), a_raw)
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        a_raw = F.pad(a_raw, (0, 0, 0, pad))
        Bm = F.pad(Bm, (0, 0, 0, pad))
        Cm = F.pad(Cm, (0, 0, 0, pad))
    nc = (T + pad) // Q
    X = (x * dt[..., None]).reshape(B, nc, Q, H, P)
    a = a_raw.reshape(B, nc, Q, H).permute(0, 3, 1, 2)
    Bc, Cc = Bm.reshape(B, nc, Q, -1), Cm.reshape(B, nc, Q, -1)
    acs = torch.cumsum(a, dim=-1)
    L = torch.exp(_segsum(a))
    y_diag = torch.einsum("bcln,bcsn,bhcls,bcshp->bclhp", Cc, Bc, L, X)
    decay = torch.exp(acs[..., -1:] - acs)
    states = torch.einsum("bcln,bhcl,bclhp->bchpn", Bc, decay, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    last = F.pad(acs[..., -1], (1, 0))
    decay_chunk = torch.exp(_segsum(last))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    y_off = torch.einsum("bcln,bchpn,bhcl->bclhp", Cc, states, torch.exp(acs))
    y = (y_diag + y_off).reshape(B, nc * Q, H, P)[:, :T]
    return y + skip


class Mamba2(nn.Module):
    """gpt_ext.Mamba2 for CUDA with O(1)-memory incremental step decoding (`forward_step`)."""

    def __init__(self, cfg, e: dict):
        super().__init__()
        m = e.get("mamba") or {}
        W = cfg.width
        self.d_inner = int(m.get("expand", 2)) * W
        self.H = int(m.get("heads") or max(1, self.d_inner // 32))
        if self.d_inner % self.H:
            raise NotImplementedError("model.mamba.heads must divide expand x width")
        self.P = self.d_inner // self.H
        self.N = int(m.get("d_state", 16))
        self.K = int(m.get("d_conv", 4))
        self.chunk = int(m.get("chunk", 64))
        conv_dim = self.d_inner + 2 * self.N
        self.in_proj = nn.Linear(W, 2 * self.d_inner + 2 * self.N + self.H, bias=False)
        self.conv_w = nn.Parameter(torch.randn(conv_dim, self.K, 1) / math.sqrt(self.K))
        self.conv_b = nn.Parameter(torch.zeros(conv_dim))
        self.A_log = nn.Parameter(torch.log(torch.rand(self.H) * 15 + 1))
        dt0 = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))
        self.D = nn.Parameter(torch.ones(self.H))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, W, bias=False)
        # Pre-warm optional CUDA conv/triton probes outside torch.compile to prevent Dynamo import graph breaks.
        if torch.cuda.is_available():
            from nothingup.kernel import triton_kernels as _tk

            _tk.has_cuda_causal_conv1d()
            _tk.has_triton()
            if _tk.has_triton():
                _tk._ensure_conv_custom_op()

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        di, N = self.d_inner, self.N
        z, xbc, dt = torch.split(self.in_proj(x), [di, di + 2 * N, self.H], dim=-1)
        xbc = causal_conv(xbc, self.conv_w, self.conv_b, self.K, doc_ids=doc_ids, silu=True)
        xs, Bm, Cm = torch.split(xbc, [di, N, N], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias)
        A = -torch.exp(self.A_log)
        y = ssd(
            xs.reshape(B, T, self.H, self.P),
            dt,
            A,
            Bm,
            Cm,
            self.D,
            self.chunk,
            doc_ids=doc_ids,
            cu_seqlens=cu_seqlens,
        ).reshape(B, T, di)
        return self.out_proj(self.norm(y.to(x.dtype) * F.silu(z)))

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Incremental prefill or 1-token recurrent step updating `cache.conv_state` and `cache.ssm_state`.

        When `valid_mask` (`(B, T)` bool) is provided, left-pad and post-`<end>` positions are strict
        no-ops on both `conv_state` and `ssm_state`, ensuring exact parity with right-padded `forward`.
        """
        B, T, _ = x.shape
        di, N, K = self.d_inner, self.N, self.K
        conv_dim = di + 2 * N
        z, xbc_raw, dt = torch.split(self.in_proj(x), [di, conv_dim, self.H], dim=-1)
        has_pad = valid_mask is not None and not bool(valid_mask.all())
        if not has_pad:
            if cache.conv_state is None:
                conv_in = F.pad(xbc_raw.transpose(1, 2), (K - 1, 0))
            else:
                conv_in = torch.cat([cache.conv_state, xbc_raw.transpose(1, 2)], dim=-1)
            cache.conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
            xbc = F.silu(F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2))
        else:
            assert valid_mask is not None
            buf = (
                torch.zeros((B, conv_dim, max(0, K - 1)), dtype=xbc_raw.dtype, device=x.device)
                if cache.conv_state is None
                else cache.conv_state
            )
            wf = self.conv_w.reshape(conv_dim, K).to(xbc_raw.dtype)
            bf = self.conv_b.to(xbc_raw.dtype)
            conv_outs = []
            for t in range(T):
                xt = xbc_raw[:, t, :]  # (B, conv_dim)
                win = torch.cat([buf, xt.unsqueeze(-1)], dim=-1) if K > 1 else xt.unsqueeze(-1)
                yt = F.silu((win * wf.unsqueeze(0)).sum(dim=-1) + bf.unsqueeze(0))
                conv_outs.append(yt)
                if K > 1:
                    vt = valid_mask[:, t].view(B, 1, 1)
                    next_buf = win[:, :, 1:]
                    buf = torch.where(vt, next_buf, buf)
            cache.conv_state = buf
            xbc = torch.stack(conv_outs, dim=1)
        xs, Bm, Cm = torch.split(xbc, [di, N, N], dim=-1)
        xs = xs.reshape(B, T, self.H, self.P).float()
        Bm, Cm = Bm.float(), Cm.float()
        dt = F.softplus(dt.float() + self.dt_bias)
        A = -torch.exp(self.A_log.float())
        h = cache.ssm_state
        if h is None:
            h = torch.zeros((B, self.H, self.P, N), dtype=torch.float32, device=x.device)
        outs = []
        for t in range(T):
            decay = torch.exp(dt[:, t] * A[None])[..., None, None]
            h_new = h * decay + (dt[:, t][..., None, None] * xs[:, t][..., None]) * Bm[:, t][:, None, None, :]
            if has_pad:
                assert valid_mask is not None
                h = torch.where(valid_mask[:, t].view(B, 1, 1, 1), h_new, h)
            else:
                h = h_new
            outs.append((h * Cm[:, t][:, None, None, :]).sum(-1) + xs[:, t] * self.D.float()[None, :, None])
        cache.ssm_state = h
        y = torch.stack(outs, dim=1).reshape(B, T, di)
        return self.out_proj(self.norm(y.to(x.dtype) * F.silu(z)))


# ---------------------------------------------------------------- Gated DeltaNet & KDA (CUDA parity with gpt_ext)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def unit_lower_inverse(A: torch.Tensor) -> torch.Tensor:
    """(I + A)^-1 for a strictly lower-triangular A (..., C, C), built up from diagonal blocks of doubling size.

    With D the inverses of the blocks of size s and M the part of A that joins them in pairs, the blocks of size 2s
    are D - D M D. Until 18 December this was the product of (I + (-A)^(2^m)), exact on paper: but with a write
    strength near 2 (`allow_neg_eigval`) on keys alike, the powers of A reach 1e13 inside a chunk while the inverse
    stays small, so float32 kept only their rounding, and the state overflowed from one chunk to the next (the 100M's
    layer 3: 15 of 173 held-out windows read NaN, others read a little wrong). Here nothing larger than the inverse is
    ever formed."""
    C = A.shape[-1]
    at = torch.arange(C, device=A.device)
    inv = torch.eye(C, device=A.device, dtype=A.dtype)
    s = 1
    while s < C:
        block, pair = at // s, at // (2 * s)
        joins = (pair[:, None] == pair[None, :]) & (block[:, None] > block[None, :])
        inv = inv - inv @ (A * joins) @ inv
        s *= 2
    return inv


def delta_rule_torch(
    q,
    k,
    v,
    g,
    beta,
    chunk: int = 32,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    _force_torch: bool = False,
):
    """Chunked Gated DeltaNet in PyTorch (with `<eos>` reset when `doc_ids`/`cu_seqlens` is set).

    Note: By default `DeltaNet.forward` pre-scales `q` by `D ** -0.5`, so `fla`'s `chunk_gated_delta_rule`
    receives `scale=1.0`. When `use_qk_l2norm_in_kernel=True` and the installed `fla` kernel supports it,
    raw `q, k` are passed in compute dtype with `scale=Dk ** -0.5, use_qk_l2norm_in_kernel=True`.

    When `initial_state` (`(B, H, Dk, Dv)`) is provided, the recurrence starts from that state
    instead of zeros. When `return_final_state=True`, returns `(out, S_final)` where `S_final`
    is float32 `(B, H, Dk, Dv)`; otherwise returns `out`.
    """
    if not _force_torch and q.is_cuda and "delta" in kernels():
        kernel = fla_delta_rule()
        if kernel is not None:
            cdtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else torch.float32
            in_k_l2 = bool(use_qk_l2norm_in_kernel and _fla_delta_supports_qk_l2norm(kernel))
            k_scale = (q.shape[-1] ** -0.5) if in_k_l2 else 1.0
            extra_kw = {"use_qk_l2norm_in_kernel": True} if in_k_l2 else {}
            q_in, k_in = q.to(cdtype), k.to(cdtype)
            if use_qk_l2norm_in_kernel and not in_k_l2:
                q_in = (l2norm(q.float()) * (q.shape[-1] ** -0.5)).to(cdtype)
                k_in = l2norm(k.float()).to(cdtype)
            if cu_seqlens is not None and initial_state is None and not return_final_state:
                B, T, H, Dk = q.shape
                Dv = v.shape[-1]
                out, _ = kernel(
                    q_in.reshape(1, B * T, H, Dk),
                    k_in.reshape(1, B * T, H, Dk),
                    v.to(cdtype).reshape(1, B * T, H, Dv),
                    g.float().reshape(1, B * T, H),
                    beta.float().reshape(1, B * T, H),
                    scale=k_scale,
                    cu_seqlens=cu_seqlens,
                    **extra_kw,
                )
                return out.reshape(B, T, H, Dv)
            if cu_seqlens is None:
                g_in = g.float()
                starts = _doc_starts(doc_ids)
                if starts is not None:
                    g_in = torch.where(starts.unsqueeze(-1), torch.full_like(g_in, -40.0), g_in)
                init_s = initial_state.float().contiguous() if initial_state is not None else None
                out, final_s = kernel(
                    q_in,
                    k_in,
                    v.to(cdtype),
                    g_in,
                    beta.float(),
                    scale=k_scale,
                    initial_state=init_s,
                    output_final_state=return_final_state,
                    **extra_kw,
                )
                if return_final_state:
                    return out, (
                        final_s.float()
                        if final_s is not None
                        else torch.zeros(
                            (q.shape[0], q.shape[2], q.shape[3], v.shape[-1]),
                            device=q.device,
                            dtype=torch.float32,
                        )
                    )
                return out
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    C = min(chunk, T)
    pad = (-T) % C
    q, k, v, g, beta = (a.float() for a in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q) * (Dk**-0.5), l2norm(k)
    starts = _doc_starts(doc_ids)
    if starts is not None:
        g = torch.where(starts.unsqueeze(-1), torch.full_like(g, -40.0), g)
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    n = (T + pad) // C
    sh = lambda a: a.reshape(B, n, C, H, -1).permute(0, 3, 1, 2, 4)  # noqa: E731
    q, k, v = sh(q), sh(k), sh(v)
    g = g.reshape(B, n, C, H).permute(0, 3, 1, 2)
    beta = beta.reshape(B, n, C, H).permute(0, 3, 1, 2)
    G = torch.cumsum(g, dim=-1)
    strict = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.float32), diagonal=-1)
    incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool))
    diff = G[..., :, None] - G[..., None, :]
    decay = torch.exp(torch.where(incl, diff, torch.full_like(diff, -float("inf"))))
    A = (beta[..., None] * (k @ k.transpose(-1, -2)) * decay) * strict
    inv = unit_lower_inverse(A)
    value = inv @ (v * beta[..., None])
    k_cum = inv @ (k * (beta * torch.exp(G))[..., None])
    qk = (q @ k.transpose(-1, -2)) * decay
    qg = q * torch.exp(G)[..., None]
    kd = k * torch.exp(G[..., -1:] - G)[..., None]
    S = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    )
    outs = []
    for i in range(n):
        d = value[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qg[:, :, i] @ S + qk[:, :, i] @ d)
        S = S * torch.exp(G[:, :, i, -1])[..., None, None] + kd[:, :, i].transpose(-1, -2) @ d
    o = torch.stack(outs, dim=2)
    out = o.permute(0, 2, 3, 1, 4).reshape(B, n * C, H, Dv)[:, :T]
    if return_final_state:
        return out, S
    return out


def delta_rule_channel_torch(
    q,
    k,
    v,
    g,
    beta,
    chunk: int = 16,
    *,
    doc_ids: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
):
    """Channel-wise decay DeltaNet (Kimi Delta Attention) matching gpt_ext.delta_rule_channel.

    Supports optional `initial_state` (`(B, H, Dk, Dv)` float32), `return_final_state=True`,
    `use_qk_l2norm_in_kernel=True`, and exact `<eos>` document-boundary isolation via `doc_ids`.
    """
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    q, k, v, g, beta = (a.float() for a in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q) * (Dk**-0.5), l2norm(k)
    starts = _doc_starts(doc_ids)
    if starts is not None:
        # Exact token-by-token reset avoids exp(-G) overflow when multiple <eos> resets fall in one chunk.
        S = (
            initial_state.float().clone()
            if initial_state is not None
            else torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
        )
        outs = []
        for t in range(T):
            if t > 0:
                S = torch.where(starts[:, t].view(B, 1, 1, 1), torch.zeros_like(S), S)
            S = torch.exp(g[:, t])[..., None] * S
            kv = (S * k[:, t][..., None]).sum(2)
            delta = (v[:, t] - kv) * beta[:, t][..., None]
            S = S + k[:, t][..., None] * delta[:, :, None, :]
            outs.append((S * q[:, t][..., None]).sum(2))
        out = torch.stack(outs, dim=1)
        if return_final_state:
            return out, S
        return out
    C = min(chunk, T)
    pad = (-T) % C
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    n = (T + pad) // C
    sh = lambda a: a.reshape(B, n, C, H, -1).permute(0, 3, 1, 2, 4)  # noqa: E731
    q, k, v, g = sh(q), sh(k), sh(v), sh(g)
    beta = beta.reshape(B, n, C, H).permute(0, 3, 1, 2)
    G = torch.cumsum(g, dim=-2)
    strict = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.float32), diagonal=-1)
    incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.float32))
    ke, kn, qe = k * torch.exp(G), k * torch.exp(-G), q * torch.exp(G)
    A = ((ke * beta[..., None]) @ kn.transpose(-1, -2)) * strict
    inv = unit_lower_inverse(A)
    value = inv @ (v * beta[..., None])
    k_cum = inv @ (ke * beta[..., None])
    qk = (qe @ kn.transpose(-1, -2)) * incl
    kd = k * torch.exp(G[..., -1:, :] - G)
    S = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    )
    outs = []
    for i in range(n):
        d = value[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qe[:, :, i] @ S + qk[:, :, i] @ d)
        S = torch.exp(G[:, :, i, -1])[..., None] * S + kd[:, :, i].transpose(-1, -2) @ d
    o = torch.stack(outs, dim=2)
    out = o.permute(0, 2, 3, 1, 4).reshape(B, n * C, H, Dv)[:, :T]
    if return_final_state:
        return out, S
    return out


class DeltaNet(nn.Module):
    """Gated DeltaNet / Kimi Delta Attention (exact parameter-name parity with gpt_ext.DeltaNet)."""

    def __init__(self, cfg, e: dict, channel: bool = False):
        super().__init__()
        m = e.get("deltanet") or {}
        self.channel = channel
        W = cfg.width
        self.H = int(m.get("heads") or cfg.heads)
        self.D = int(m.get("head_dim") or e.get("head_dim") or max(4, W // self.H))
        self.K = int(m.get("d_conv", 4))
        self.chunk = int(m.get("chunk", 16 if channel else 32))
        self.allow_neg_eigval = bool(m.get("allow_neg_eigval", False))
        inner = self.H * self.D
        self.qkv = nn.Linear(W, 3 * inner, bias=False)
        self.b_proj = nn.Linear(W, self.H, bias=False)
        self.a_proj = nn.Linear(W, inner if channel else self.H, bias=False)
        self.z_proj = nn.Linear(W, inner, bias=False)
        self.conv_w = nn.Parameter(torch.randn(3 * inner, self.K, 1) / math.sqrt(self.K))
        self.conv_b = nn.Parameter(torch.zeros(3 * inner))
        gshape = (inner,) if channel else (self.H,)
        self.A_log = nn.Parameter(torch.log(torch.rand(gshape) * 15 + 1))
        dt0 = torch.exp(torch.rand(gshape) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))
        self.norm = RMSNorm(self.D)
        self.out_proj = nn.Linear(inner, W, bias=False)
        # Pre-warm optional CUDA/FLA kernel probes in __init__ so forward() never runs dynamic imports or
        # inspect.signature() inside torch.compile (eliminates Dynamo graph breaks on every DeltaNet layer).
        self._fla_k = None
        self._use_in_k_l2 = False
        self._fla_rng_fn = None
        self._kda_fn = None
        self._kda_enabled_fn = None
        if self.channel:
            from nothingup.kernel.models.gpt_torch_ext_ssm_v2 import (
                _kda_kernel_enabled,
                fla_chunk_kda,
                fla_fused_recurrent_kda,
                kda_fla_or_torch,
            )

            self._kda_fn = kda_fla_or_torch
            self._kda_enabled_fn = _kda_kernel_enabled
        if torch.cuda.is_available():
            from nothingup.kernel import triton_kernels as _tk

            _tk.has_cuda_causal_conv1d()
            _tk.has_triton()
            if _tk.has_triton():
                _tk._ensure_conv_custom_op()
            if self.channel:
                fla_chunk_kda()
                fla_fused_recurrent_kda()
            fk = fla_delta_rule()
            if fk is not None:
                self._fla_k = fk
                self._use_in_k_l2 = _fla_delta_supports_qk_l2norm(fk)
            rng_fn, rng_kind = _fla_rms_norm_gated_spec()
            if rng_fn is not None and rng_kind == "gated":
                self._fla_rng_fn = rng_fn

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
        qkv_raw, z_raw, a_raw, b_raw = fused_linear_split(
            self, "_fused_in", x, (self.qkv, self.z_proj, self.a_proj, self.b_proj)
        )
        qkv = causal_conv(qkv_raw, self.conv_w, self.conv_b, self.K, doc_ids=doc_ids, silu=True)
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * torch.sigmoid(b_raw.float())
        g = -torch.exp(self.A_log.float()) * F.softplus(a_raw.float() + self.dt_bias.float())
        if self.channel:
            kda_on = bool(q.is_cuda and self._kda_enabled_fn is not None and self._kda_enabled_fn())
            if not kda_on:
                q, k = l2norm(q.float()) * (D**-0.5), l2norm(k.float())
            g = torch.clamp(g, min=-0.5).reshape(B, T, H, D)
            kda_fn = self._kda_fn if self._kda_fn is not None else delta_rule_channel_torch
            o = kda_fn(
                q,
                k,
                v,
                g,
                beta,
                self.chunk,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=kda_on,
            ).to(x.dtype)
        else:
            delta_on = q.is_cuda and "delta" in kernels()
            use_in_k_l2 = bool(delta_on and self._use_in_k_l2)
            if not use_in_k_l2:
                q, k = l2norm(q.float()) * (D**-0.5), l2norm(k.float())
            o = delta_rule_torch(
                q,
                k,
                v,
                g,
                beta,
                self.chunk,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_in_k_l2,
            ).to(x.dtype)
        z = z_raw.reshape(B, T, H, D)
        if (
            o.is_cuda
            and self._fla_rng_fn is not None
            and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            and (
                (self.channel and self._kda_enabled_fn is not None and self._kda_enabled_fn())
                or (not self.channel and "delta" in kernels())
            )
        ):
            w_norm = self.norm.weight.to(o.dtype) if self.norm.weight.dtype != o.dtype else self.norm.weight
            normed = self._fla_rng_fn(o, z, w_norm, None, activation="silu", eps=self.norm.eps)
            return self.out_proj(normed.reshape(B, T, H * D))
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """O(1)-memory recurrent DeltaNet/KDA decoding step.

        When `valid_mask` (`(B, T)` bool) is provided, left-pad and post-`<end>` positions are strict
        no-ops on both `delta_conv_state` and `delta_state`, ensuring exact bit-level parity with
        right-padded `forward_hidden` and unlocking incremental multi-turn caching on hybrid hulls.
        """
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
            qkv = F.silu(F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2))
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
                    next_buf = win[:, :, 1:]
                    buf = torch.where(vt, next_buf, buf)
            cache.delta_conv_state = buf
            qkv = torch.stack(conv_outs, dim=1)
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        q, k, v = l2norm(q.float()) * (D**-0.5), l2norm(k.float()), v.float()
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * torch.sigmoid(self.b_proj(x).float())
        g = -torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        if self.channel:
            g = torch.clamp(g, min=-0.5).reshape(B, T, H, D)
        S = cache.delta_state
        if T > 1 and not has_pad and self.channel:
            kda_fn = self._kda_fn if self._kda_fn is not None else delta_rule_channel_torch
            o_f, S_final = kda_fn(
                q,
                k,
                v,
                g,
                beta,
                self.chunk,
                initial_state=S,
                return_final_state=True,
            )
            cache.delta_state = S_final
            o = o_f.to(x.dtype)
        elif T > 1 and not has_pad and not self.channel:
            o_f, S_final = delta_rule_torch(
                q,
                k,
                v,
                g,
                beta,
                self.chunk,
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
                if self.channel:
                    S_dec = S * torch.exp(g[:, t])[..., None]
                else:
                    S_dec = S * torch.exp(g[:, t])[..., None, None]
                kv = (S_dec * k[:, t][..., None]).sum(2)
                delta = (v[:, t] - kv) * beta[:, t][..., None]
                S_new = S_dec + k[:, t][..., None] * delta[:, :, None, :]
                if has_pad:
                    assert valid_mask is not None
                    S = torch.where(valid_mask[:, t].view(B, 1, 1, 1), S_new, S)
                else:
                    S = S_new
                outs.append((S * q[:, t][..., None]).sum(2))
            cache.delta_state = S
            o = torch.stack(outs, dim=1).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))


