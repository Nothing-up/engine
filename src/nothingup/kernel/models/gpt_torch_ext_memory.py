"""Nonlinear fast-weight sequence memory mixers for `gpt_torch_ext`.

Implements two strictly opt-in, `doc_ids`-isolated, `LayerCache`-compatible sequence mixers:
1. `DeltaProduct` (`mixer: "deltaproduct"`, Siems et al. 2025): applies `n_householder` (1..4)
   sequential rank-1 gated Householder reflections per token in `O(n_h * D^2)` with optional
   negative eigenvalues (`allow_neg_eigval=True` -> `beta in (0, 2)`).
2. `TitansMemory` (`mixer: "titans"`, Behrouz et al. Google DeepMind 2025): meta-learned
   2-layer SiLU MLP fast-weight neural long-term memory updated online via closed-form
   analytical surprise gradients + momentum + adaptive forgetting (zero nested autograd,
   100% `torch.compile`, MPS, and CUDA safe).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch import LayerCache
from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm
from nothingup.kernel.models.gpt_torch_ext_ssm import _doc_starts, l2norm


def _doc_causal_conv_silu(
    x: torch.Tensor,
    conv_w: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    return_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Doc-boundary-isolated causal depthwise conv1d followed by SiLU.

    Args:
        x: `(B, T, C)` input.
        conv_w: `(C, K)` depthwise weights (`k=0` oldest, `k=K-1` newest).
        doc_ids: optional `(B, T)` integer document IDs for boundary isolation.
        conv_state: optional `(B, K - 1, C)` prior inputs (for incremental decoding).
        valid_mask: optional `(B, T)` or `(B,)` bool mask freezing state updates on padding.
        return_state: if True, returns updated `(B, K - 1, C)` conv state detached.
    """
    B, T, C = x.shape
    K = conv_w.shape[-1]
    if K <= 1:
        out = F.silu(x * conv_w[:, 0].view(1, 1, C).to(dtype=x.dtype))
        return out, (x.new_zeros((B, 0, C)) if return_state else None)

    prev_len = K - 1
    if conv_state is not None:
        p_x = conv_state.to(device=x.device, dtype=x.dtype)
        if p_x.shape[1] < prev_len:
            p_x = F.pad(p_x, (0, 0, prev_len - p_x.shape[1], 0), value=0.0)
        elif p_x.shape[1] > prev_len:
            p_x = p_x[:, -prev_len:, :]
    else:
        p_x = x.new_zeros((B, prev_len, C))

    full_x = torch.cat([p_x, x], dim=1)  # (B, prev_len + T, C)
    w = conv_w.to(dtype=x.dtype)
    acc = x.new_zeros((B, T, C))
    for k_idx in range(K):
        offset = K - 1 - k_idx
        start = prev_len - offset
        tap = full_x[:, start : start + T, :]
        if doc_ids is not None:
            if offset == 0:
                pass
            elif offset >= T:
                tap = torch.zeros_like(tap)
            else:
                d_prev = F.pad(doc_ids[:, : T - offset], (offset, 0), value=-1)
                tap = tap * (d_prev == doc_ids).unsqueeze(-1).to(x.dtype)
        acc = acc + tap * w[:, k_idx].view(1, 1, C)

    out = F.silu(acc)
    new_state: torch.Tensor | None = None
    if return_state:
        new_state = full_x[:, -prev_len:, :].detach()
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            if vm.ndim == 1:
                vm = vm.view(B, 1, 1)
            else:
                vm = vm[:, -1:].unsqueeze(-1)
            new_state = torch.where(vm, new_state, p_x)
    return out, new_state


def titans_mlp_forward(W1: torch.Tensor, W2: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Evaluate 2-layer SiLU fast-weight MLP `W2 @ SiLU(W1 @ x)`."""
    if x.ndim == 3:
        # W1: (B, H, M, D), W2: (B, H, D, M), x: (B, H, D)
        a = torch.einsum("bhmd,bhd->bhm", W1, x)
        return torch.einsum("bhdm,bhm->bhd", W2, F.silu(a))
    # Chunked: x: (B, H, C, D)
    a = torch.einsum("bhmd,bhcd->bhcm", W1, x)
    return torch.einsum("bhdm,bhcm->bhcd", W2, F.silu(a))


def titans_mlp_grad(
    W1: torch.Tensor,
    W2: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form gradient of `0.5 * ||W2 @ SiLU(W1 @ k) - v||_2^2` w.r.t. `(W1, W2)`.

    Supports single-token `(B, H, D)` -> `(B, H, M, D), (B, H, D, M)` and chunked
    `(B, H, C, D)` -> `(B, H, C, M, D), (B, H, C, D, M)` inputs without nested autograd.
    """
    if k.ndim == 3:
        a = torch.einsum("bhmd,bhd->bhm", W1, k)
        sig_a = torch.sigmoid(a)
        h = a * sig_a
        dh_da = sig_a * (1.0 + a * (1.0 - sig_a))
        v_hat = torch.einsum("bhdm,bhm->bhd", W2, h)
        err = v_hat - v
        dW2 = torch.einsum("bhd,bhm->bhdm", err, h)
        delta1 = torch.einsum("bhdm,bhd->bhm", W2, err) * dh_da
        dW1 = torch.einsum("bhm,bhd->bhmd", delta1, k)
        return dW1, dW2
    a = torch.einsum("bhmd,bhcd->bhcm", W1, k)
    sig_a = torch.sigmoid(a)
    h = a * sig_a
    dh_da = sig_a * (1.0 + a * (1.0 - sig_a))
    v_hat = torch.einsum("bhdm,bhcm->bhcd", W2, h)
    err = v_hat - v
    dW2 = torch.einsum("bhcd,bhcm->bhcdm", err, h)
    delta1 = torch.einsum("bhdm,bhcd->bhcm", W2, err) * dh_da
    dW1 = torch.einsum("bhcm,bhcd->bhcmd", delta1, k)
    return dW1, dW2


class DeltaProduct(nn.Module):
    """Rank-`n_householder` Gated DeltaProduct sequence mixer (Siems et al. 2025).

    Applies `n_h` sequential rank-1 gated Householder updates per token in `O(n_h * D^2)`:
        S <- alpha_t * S
        for j in 0..n_h - 1:
            S <- S + beta_{t,j} * (v_{t,j} - S k_{t,j}) k_{t,j}^T
        y_t = S q_t
    """

    def __init__(self, cfg, e: dict):
        super().__init__()
        dp_cfg = e.get("deltaproduct") or {}
        self.width = int(cfg.width)
        self.heads = int(dp_cfg.get("heads") or cfg.heads)
        self.head_dim = int(dp_cfg.get("head_dim") or max(4, self.width // self.heads))
        self.n_householder = int(dp_cfg.get("n_householder", 4))
        self.d_conv = int(dp_cfg.get("d_conv", 4))
        self.allow_neg_eigval = bool(dp_cfg.get("allow_neg_eigval", True))

        if not (1 <= self.n_householder <= 4):
            raise ValueError(f"deltaproduct.n_householder ({self.n_householder}) must be in [1, 4]")
        if self.d_conv < 1:
            raise ValueError(f"deltaproduct.d_conv ({self.d_conv}) must be >= 1")

        H, D, nh = self.heads, self.head_dim, self.n_householder
        hd_tot = H * D
        self.q_proj = nn.Linear(self.width, hd_tot, bias=False)
        self.k_proj = nn.Linear(self.width, H * nh * D, bias=False)
        self.v_proj = nn.Linear(self.width, H * nh * D, bias=False)
        self.beta_proj = nn.Linear(self.width, H * nh, bias=False)
        self.alpha_proj = nn.Linear(self.width, H, bias=True)
        self.gate_proj = nn.Linear(self.width, hd_tot, bias=False)
        self.conv_q = nn.Conv1d(hd_tot, hd_tot, kernel_size=self.d_conv, groups=hd_tot, bias=False)
        self.out_norm = RMSNorm(D)
        self.out_proj = nn.Linear(hd_tot, self.width, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.constant_(self.alpha_proj.bias, 2.0)  # sigmoid(2.0) ~= 0.88 retention at init
        nn.init.normal_(self.conv_q.weight, std=0.25)

    def _run_sequence(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        init_conv_q: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B, T, _ = x.shape
        H, D, nh = self.heads, self.head_dim, self.n_householder

        q_raw = self.q_proj(x)
        q_conv, new_conv_q = _doc_causal_conv_silu(
            q_raw,
            self.conv_q.weight[:, 0, :],
            doc_ids=doc_ids,
            conv_state=init_conv_q,
            valid_mask=valid_mask,
            return_state=return_state,
        )
        q = l2norm(q_conv.float().reshape(B, T, H, D))
        k = l2norm(self.k_proj(x).float().reshape(B, T, H, nh, D))
        v = self.v_proj(x).float().reshape(B, T, H, nh, D)
        beta_raw = torch.sigmoid(self.beta_proj(x).float().reshape(B, T, H, nh))
        beta = (2.0 * beta_raw) if self.allow_neg_eigval else beta_raw
        alpha = torch.sigmoid(self.alpha_proj(x).float().reshape(B, T, H))
        gate = F.silu(self.gate_proj(x).reshape(B, T, H, D))

        starts = _doc_starts(doc_ids)
        S = (
            init_state.to(device=x.device, dtype=torch.float32)
            if init_state is not None
            else x.new_zeros((B, H, D, D), dtype=torch.float32)
        )
        vm_bool = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        if vm_bool is not None and vm_bool.ndim == 1:
            vm_bool = vm_bool.unsqueeze(1).expand(B, T)

        ys: list[torch.Tensor] = []
        for t in range(T):
            S_cur = S
            if starts is not None:
                rst = starts[:, t].view(B, 1, 1, 1)
                S_cur = torch.where(rst, torch.zeros_like(S_cur), S_cur)
            S_next = alpha[:, t].view(B, H, 1, 1) * S_cur
            for j in range(nh):
                k_j = k[:, t, :, j, :]  # (B, H, D)
                v_j = v[:, t, :, j, :]  # (B, H, D)
                b_j = beta[:, t, :, j].view(B, H, 1, 1)
                v_pred = torch.einsum("bhde,bhe->bhd", S_next, k_j)
                S_next = S_next + b_j * torch.einsum("bhd,bhe->bhde", v_j - v_pred, k_j)
            y_t = torch.einsum("bhde,bhe->bhd", S_next, q[:, t])
            ys.append(y_t)
            if vm_bool is not None:
                S = torch.where(vm_bool[:, t].view(B, 1, 1, 1), S_next, S)
            else:
                S = S_next

        y = torch.stack(ys, dim=1).to(dtype=x.dtype)
        y = (self.out_norm(y) * gate).reshape(B, T, H * D)
        out = self.out_proj(y)
        return out, (S.detach() if return_state else None), new_conv_q

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = cu_seqlens
        return self._run_sequence(x, doc_ids=doc_ids, return_state=False)[0]

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, new_state, new_conv_q = self._run_sequence(
            x,
            doc_ids=None,
            init_state=cache.dp_state,
            init_conv_q=cache.dp_conv_q,
            valid_mask=valid_mask,
            return_state=True,
        )
        cache.dp_state = new_state
        cache.dp_conv_q = new_conv_q
        return out


class TitansMemory(nn.Module):
    """Titans surprise-gated 2-layer SiLU MLP fast-weight memory (Behrouz et al., DeepMind 2025).

    Maintains per-head fast weights `(W1, W2)` and momentum `(S1, S2)` updated online via exact
    closed-form analytical gradients of `0.5 * ||W2 @ SiLU(W1 @ k) - v||_2^2` (zero nested
    autograd; `torch.compile`, MPS, and CUDA safe).
    """

    def __init__(self, cfg, e: dict):
        super().__init__()
        t_cfg = e.get("titans") or {}
        self.width = int(cfg.width)
        self.heads = int(t_cfg.get("heads") or cfg.heads)
        self.head_dim = int(t_cfg.get("head_dim") or max(4, self.width // self.heads))
        self.mem_hidden = int(t_cfg.get("mem_hidden") or max(16, self.head_dim // 2))
        self.d_conv = int(t_cfg.get("d_conv", 4))
        self.chunk_size = int(t_cfg.get("chunk_size", 16))

        if self.mem_hidden < 1:
            raise ValueError(f"titans.mem_hidden ({self.mem_hidden}) must be >= 1")
        if self.d_conv < 1:
            raise ValueError(f"titans.d_conv ({self.d_conv}) must be >= 1")
        if self.chunk_size < 1:
            raise ValueError(f"titans.chunk_size ({self.chunk_size}) must be >= 1")

        H, D, M = self.heads, self.head_dim, self.mem_hidden
        hd_tot = H * D
        self.W1_init = nn.Parameter(torch.empty(H, M, D))
        self.W2_init = nn.Parameter(torch.empty(H, D, M))

        self.q_proj = nn.Linear(self.width, hd_tot, bias=False)
        self.k_proj = nn.Linear(self.width, hd_tot, bias=False)
        self.v_proj = nn.Linear(self.width, hd_tot, bias=False)
        self.conv_q = nn.Conv1d(hd_tot, hd_tot, kernel_size=self.d_conv, groups=hd_tot, bias=False)
        self.conv_k = nn.Conv1d(hd_tot, hd_tot, kernel_size=self.d_conv, groups=hd_tot, bias=False)
        self.eta_proj = nn.Linear(self.width, H, bias=True)
        self.theta_proj = nn.Linear(self.width, H, bias=True)
        self.alpha_proj = nn.Linear(self.width, H, bias=True)
        self.gate_proj = nn.Linear(self.width, hd_tot, bias=False)
        self.out_norm = RMSNorm(D)
        self.out_proj = nn.Linear(hd_tot, self.width, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.W1_init, std=0.02)
        nn.init.normal_(self.W2_init, std=0.02)
        nn.init.normal_(self.conv_q.weight, std=0.25)
        nn.init.normal_(self.conv_k.weight, std=0.25)
        nn.init.zeros_(self.eta_proj.bias)
        nn.init.zeros_(self.theta_proj.bias)
        nn.init.constant_(self.alpha_proj.bias, -2.0)  # small initial forget rate

    def _run_sequence(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        init_w1: torch.Tensor | None = None,
        init_w2: torch.Tensor | None = None,
        init_s1: torch.Tensor | None = None,
        init_s2: torch.Tensor | None = None,
        init_conv_q: torch.Tensor | None = None,
        init_conv_k: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        B, T, _ = x.shape
        H, D, M = self.heads, self.head_dim, self.mem_hidden

        q_conv, new_cq = _doc_causal_conv_silu(
            self.q_proj(x), self.conv_q.weight[:, 0, :],
            doc_ids=doc_ids, conv_state=init_conv_q, valid_mask=valid_mask, return_state=return_state,
        )
        k_conv, new_ck = _doc_causal_conv_silu(
            self.k_proj(x), self.conv_k.weight[:, 0, :],
            doc_ids=doc_ids, conv_state=init_conv_k, valid_mask=valid_mask, return_state=return_state,
        )
        q = l2norm(q_conv.float().reshape(B, T, H, D))
        k = l2norm(k_conv.float().reshape(B, T, H, D))
        v = self.v_proj(x).float().reshape(B, T, H, D)
        eta = torch.sigmoid(self.eta_proj(x).float().reshape(B, T, H))
        theta = 0.05 * torch.sigmoid(self.theta_proj(x).float().reshape(B, T, H))
        alpha = 0.1 * torch.sigmoid(self.alpha_proj(x).float().reshape(B, T, H))
        gate = F.silu(self.gate_proj(x).reshape(B, T, H, D))

        w1_0 = self.W1_init.float().unsqueeze(0).expand(B, H, M, D)
        w2_0 = self.W2_init.float().unsqueeze(0).expand(B, H, D, M)
        W1 = init_w1.to(device=x.device, dtype=torch.float32) if init_w1 is not None else w1_0
        W2 = init_w2.to(device=x.device, dtype=torch.float32) if init_w2 is not None else w2_0
        S1 = (
            init_s1.to(device=x.device, dtype=torch.float32)
            if init_s1 is not None
            else x.new_zeros((B, H, M, D), dtype=torch.float32)
        )
        S2 = (
            init_s2.to(device=x.device, dtype=torch.float32)
            if init_s2 is not None
            else x.new_zeros((B, H, D, M), dtype=torch.float32)
        )

        starts = _doc_starts(doc_ids)
        vm_bool = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        if vm_bool is not None and vm_bool.ndim == 1:
            vm_bool = vm_bool.unsqueeze(1).expand(B, T)

        ys: list[torch.Tensor] = []
        t0 = 0
        cs = self.chunk_size
        while t0 < T:
            t1 = min(T, t0 + cs)
            # Split chunk at earliest doc boundary so chunk-entry reads never leak across documents
            if starts is not None and t1 > t0 + 1 and not torch.compiler.is_compiling():
                inner = starts[:, t0 + 1 : t1].any(dim=0)
                hits = torch.nonzero(inner, as_tuple=False)
                if hits.numel() > 0:
                    t1 = t0 + 1 + int(hits[0].item())

            if t1 - t0 == 1:
                t = t0
                W1_cur, W2_cur, S1_cur, S2_cur = W1, W2, S1, S2
                if starts is not None:
                    rst = starts[:, t].view(B, 1, 1, 1)
                    W1_cur = torch.where(rst, w1_0, W1_cur)
                    W2_cur = torch.where(rst, w2_0, W2_cur)
                    S1_cur = torch.where(rst, torch.zeros_like(S1_cur), S1_cur)
                    S2_cur = torch.where(rst, torch.zeros_like(S2_cur), S2_cur)
                dW1, dW2 = titans_mlp_grad(W1_cur, W2_cur, k[:, t], v[:, t])
                et = eta[:, t].view(B, H, 1, 1)
                th = theta[:, t].view(B, H, 1, 1)
                al = alpha[:, t].view(B, H, 1, 1)
                S1_n = et * S1_cur - th * dW1
                S2_n = et * S2_cur - th * dW2
                W1_n = (1.0 - al) * W1_cur + S1_n
                W2_n = (1.0 - al) * W2_cur + S2_n
                y_t = titans_mlp_forward(W1_n, W2_n, q[:, t])
                ys.append(y_t.unsqueeze(1))
                if vm_bool is not None:
                    vm = vm_bool[:, t].view(B, 1, 1, 1)
                    W1 = torch.where(vm, W1_n, W1)
                    W2 = torch.where(vm, W2_n, W2)
                    S1 = torch.where(vm, S1_n, S1)
                    S2 = torch.where(vm, S2_n, S2)
                else:
                    W1, W2, S1, S2 = W1_n, W2_n, S1_n, S2_n
            else:
                # Reset at chunk entry if this chunk starts a new document
                if starts is not None:
                    rst0 = starts[:, t0].view(B, 1, 1, 1)
                    W1 = torch.where(rst0, w1_0, W1)
                    W2 = torch.where(rst0, w2_0, W2)
                    S1 = torch.where(rst0, torch.zeros_like(S1), S1)
                    S2 = torch.where(rst0, torch.zeros_like(S2), S2)
                q_c = q[:, t0:t1].transpose(1, 2)  # (B, H, C, D)
                k_c = k[:, t0:t1].transpose(1, 2)
                v_c = v[:, t0:t1].transpose(1, 2)
                y_c = titans_mlp_forward(W1, W2, q_c).transpose(1, 2)  # (B, C, H, D)
                if doc_ids is not None:
                    same_doc = (doc_ids[:, t0:t1] == doc_ids[:, t0 : t0 + 1]).unsqueeze(-1).unsqueeze(-1)
                    y_init = titans_mlp_forward(w1_0, w2_0, q_c).transpose(1, 2)
                    y_c = torch.where(same_doc, y_c, y_init)
                ys.append(y_c)
                # Parallel closed-form surprise gradients against chunk-entry (W1, W2)
                dW1_c, dW2_c = titans_mlp_grad(W1, W2, k_c, v_c)  # (B, H, C, ...)
                for c_idx in range(t1 - t0):
                    t = t0 + c_idx
                    W1_cur, W2_cur, S1_cur, S2_cur = W1, W2, S1, S2
                    if starts is not None and c_idx > 0:
                        rst = starts[:, t].view(B, 1, 1, 1)
                        W1_cur = torch.where(rst, w1_0, W1_cur)
                        W2_cur = torch.where(rst, w2_0, W2_cur)
                        S1_cur = torch.where(rst, torch.zeros_like(S1_cur), S1_cur)
                        S2_cur = torch.where(rst, torch.zeros_like(S2_cur), S2_cur)
                    et = eta[:, t].view(B, H, 1, 1)
                    th = theta[:, t].view(B, H, 1, 1)
                    al = alpha[:, t].view(B, H, 1, 1)
                    S1_n = et * S1_cur - th * dW1_c[:, :, c_idx]
                    S2_n = et * S2_cur - th * dW2_c[:, :, c_idx]
                    W1_n = (1.0 - al) * W1_cur + S1_n
                    W2_n = (1.0 - al) * W2_cur + S2_n
                    if vm_bool is not None:
                        vm = vm_bool[:, t].view(B, 1, 1, 1)
                        W1 = torch.where(vm, W1_n, W1)
                        W2 = torch.where(vm, W2_n, W2)
                        S1 = torch.where(vm, S1_n, S1)
                        S2 = torch.where(vm, S2_n, S2)
                    else:
                        W1, W2, S1, S2 = W1_n, W2_n, S1_n, S2_n
            t0 = t1

        y = torch.cat(ys, dim=1).to(dtype=x.dtype)
        y = (self.out_norm(y) * gate).reshape(B, T, H * D)
        out = self.out_proj(y)
        state_out = (W1.detach(), W2.detach(), S1.detach(), S2.detach(), new_cq, new_ck) if return_state else None
        return out, state_out

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = cu_seqlens
        return self._run_sequence(x, doc_ids=doc_ids, return_state=False)[0]

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, state_out = self._run_sequence(
            x,
            doc_ids=None,
            init_w1=cache.titans_w1,
            init_w2=cache.titans_w2,
            init_s1=cache.titans_s1,
            init_s2=cache.titans_s2,
            init_conv_q=cache.titans_conv_q,
            init_conv_k=cache.titans_conv_k,
            valid_mask=valid_mask,
            return_state=True,
        )
        assert state_out is not None
        (
            cache.titans_w1,
            cache.titans_w2,
            cache.titans_s1,
            cache.titans_s2,
            cache.titans_conv_q,
            cache.titans_conv_k,
        ) = state_out
        return out


__all__ = ["DeltaProduct", "TitansMemory", "titans_mlp_forward", "titans_mlp_grad"]
