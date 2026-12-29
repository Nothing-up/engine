"""The extended GPT in MLX (14 November 2026, ships/plans/charter-as-base.md §4): the parts the old hull does not have.

`registry.build` makes this model, instead of `gpt_mlx.GPT`, only when a spec names one of them (thorp/models/components.py
`is_extended`); a spec that names none builds the old model, module for module, so no existing run id or checkpoint moves.
It keeps the old model's interface (`stack`, `depth`, `embed`, `hidden`, `attention_patterns`, `forward_attending`,
`parameter_counts`, `param_groups`, `tok`, `ln_f`, `layers`, `cfg`) so the trainer, the checkpoints and the evaluators read it
as they read the old one.

The parts: a head size apart from width over heads, the feed-forward's ratio, GeGLU, no feed-forward, a mixture of experts
(dense dispatch: every expert reads every piece and the gate zeroes the rest, with Switch's balancing loss and optional
capacity), where the norm sits, the rotary base, ALiBi, no positions, an untied or factorised embedding, U-Net skips, shared
blocks, sliding-window attention, a Mamba-2 mixer, a Gated DeltaNet mixer, and a per-layer layout of mixer and feed-forward
for hybrids (attention, SSM, DeltaNet, attention and SSM side by side, or a feed-forward alone).

A layer that is not attention has no heads: `attention_patterns` returns one entry per attention layer, `forward_attending`
refuses a pin on any other, and `attention_layers()` says which they are.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from nothingup.kernel.models import components
from nothingup.kernel.models.registry import GPTConfig


def _norm(cfg: GPTConfig):
    return nn.RMSNorm(cfg.width) if cfg.norm == "rmsnorm" else nn.LayerNorm(cfg.width, bias=False)

_LOG2 = math.log(2.0)


def softplus_gate(x):
    """softplus with beta = ln 2: log_2(1 + 2^x), which is 1 at x = 0 (the gate is the identity at init). Computed in
    float32 so the identity at init holds whatever the stream's dtype."""
    return mx.log1p(mx.exp(x.astype(mx.float32) * _LOG2)) / _LOG2


# ---------------------------------------------------------------- the feed-forward


def ffn_hidden(width: int, kind: str, ratio: float | None) -> int:
    if ratio:
        return max(1, int(round(ratio * width)))
    return int(round(8 * width / 3)) if kind in ("swiglu", "geglu") else 4 * width


class FFN(nn.Module):
    """gelu and relu2 (two matrices); swiglu and geglu (three, gated)."""

    def __init__(self, width: int, kind: str, hidden: int):
        super().__init__()
        self.kind = kind
        if kind in ("swiglu", "geglu"):
            self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def __call__(self, x):
        if self.kind == "swiglu":
            return self.down(nn.silu(self.gate(x)) * self.up(x))
        if self.kind == "geglu":
            return self.down(nn.gelu_approx(self.gate(x)) * self.up(x))
        if self.kind == "relu2":
            return self.down(mx.square(nn.relu(self.up(x))))
        return self.down(nn.gelu_approx(self.up(x)))


class MoE(nn.Module):
    """A mixture of experts: a router sends each piece to its top `top_k` of `experts` small feed-forwards (and every piece to
    the `shared_experts`). Dispatch is dense (every expert reads every piece, the gate zeroes the rest): right for the small
    sizes, and the gradient is the router's own. Each expert's hidden width is the dense layer's divided by (top_k + shared),
    so the parameters that read a piece cost about what the dense layer's did. The balancing loss is Switch's,
    E * sum(fraction routed * mean router probability), times `aux_weight` (0.01); `capacity` (a factor on the even share)
    drops the pieces an expert is sent past it, later pieces first. `_last` keeps the loss and the share each expert was
    sent, for the trainer and the evaluator to read."""

    def __init__(self, width: int, dense_hidden: int, moe: dict):
        super().__init__()
        # the CUDA model's routing choices (3 December, gpt_torch_ext.MoE): not built here, refused by name
        for key, off in (("scores", "softmax"), ("balance", "loss")):
            if moe.get(key) not in (None, off):
                raise NotImplementedError(f"model.moe.{key}: {moe[key]} is built for CUDA only (gpt_torch_ext.MoE)")
        if moe.get("expert") not in (None, "gelu"):
            raise NotImplementedError(f"model.moe.expert: {moe['expert']} is built for CUDA only (gpt_torch_ext.MoE)")
        for key in ("bias_rate", "quantile_bins", "latent", "latent_norm", "expert_hidden"):
            # `is`, not `in (None, False)`: quantile_bins: 0 (the exact quantile) equals False and would slip through
            if moe.get(key) is not None and moe.get(key) is not False:
                raise NotImplementedError(f"model.moe.{key} is built for CUDA only (gpt_torch_ext.MoE)")
        self.E, self.k = int(moe["experts"]), int(moe["top_k"])
        if self.k > self.E:
            raise ValueError(f"model.moe.top_k ({self.k}) is more than its experts ({self.E})")
        self.n_shared = int(moe.get("shared_experts", 0))
        self.aux_weight = float(moe.get("aux_weight", 0.01))
        self.capacity = float(moe["capacity"]) if moe.get("capacity") else None
        eh = max(1, int(round(dense_hidden / (self.k + self.n_shared))))
        self.router = nn.Linear(width, self.E, bias=False)
        self.experts = [FFN(width, "gelu", eh) for _ in range(self.E)]
        self.shared = [FFN(width, "gelu", eh) for _ in range(self.n_shared)]
        self._last = None

    def __call__(self, x):
        B, T, C = x.shape
        xf = x.reshape(-1, C)
        N = xf.shape[0]
        probs = mx.softmax(self.router(xf).astype(mx.float32), axis=-1)
        idx = mx.stop_gradient(mx.argpartition(-probs, kth=self.k - 1, axis=-1)[:, : self.k])
        w = mx.take_along_axis(probs, idx, axis=-1)
        if self.k > 1:
            w = w / (w.sum(-1, keepdims=True) + 1e-9)
        onehot = (idx[..., None] == mx.arange(self.E)).astype(mx.float32)  # (N, k, E)
        assign = onehot.sum(1)  # (N, E): 1 where a piece is sent to an expert
        gate = (onehot * w[..., None]).sum(1)
        if self.capacity:
            room = max(1, math.ceil(self.capacity * N * self.k / self.E))
            keep = (mx.cumsum(assign, axis=0) * assign <= room).astype(mx.float32)
            gate, assign = gate * keep, assign * keep
        frac = mx.stop_gradient(assign.sum(0) / (N * self.k))
        aux = self.E * (frac * probs.mean(0)).sum()
        self._last = (aux * self.aux_weight, frac)
        outs = mx.stack([e(xf) for e in self.experts], axis=1)  # (N, E, C)
        y = (outs * gate[..., None].astype(outs.dtype)).sum(1)
        for s in self.shared:
            y = y + s(xf)
        return y.reshape(B, T, C)


# ---------------------------------------------------------------- attention with a window, ALiBi or a head size of its own


def alibi_slopes(heads: int) -> list[float]:
    return [2.0 ** (-8.0 * (h + 1) / heads) for h in range(heads)]


class AttnX(nn.Module):
    """Attention with a head size apart from width over heads, a sliding window, ALiBi, or a rotary base of its own. The
    old `Attention` is used whenever none of these is named, so those ships keep their module and their fused causal mask."""

    def __init__(self, cfg: GPTConfig, e: dict):
        super().__init__()
        positions = e.get("positions") or cfg.positions  # a layer may name its own: nope on a full-attention layer among linear ones
        self.heads = cfg.heads
        self.kv_heads = getattr(cfg, "kv_heads", 0) or cfg.heads
        self.head_dim = int(e.get("head_dim") or cfg.width // cfg.heads)
        hd = self.head_dim
        if self.kv_heads == cfg.heads:
            self.qkv = nn.Linear(cfg.width, 3 * cfg.heads * hd, bias=False)
        else:
            assert cfg.heads % self.kv_heads == 0, "query heads must divide into KV groups"
            self.q_proj = nn.Linear(cfg.width, cfg.heads * hd, bias=False)
            self.k_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
            self.v_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
        self.proj = nn.Linear(cfg.heads * hd, cfg.width, bias=False)
        self.rope = nn.RoPE(hd, base=float(e.get("rope_base", 10000.0))) if positions == "rope" else None
        if getattr(cfg, "qk_norm", False):
            self.q_norm = nn.RMSNorm(hd)
            self.k_norm = nn.RMSNorm(hd)
        self.value_residual = bool(getattr(cfg, "value_residual", False))
        if self.value_residual:
            self.vmix = mx.array([0.5])
        self.attn_gate = e.get("attn_gate")
        if self.attn_gate == "softplus":
            # a learned dimension-wise gate on the attention output, before the output projection (K2-Horizon §2.3):
            # gamma = softplus(x W_gamma, beta=ln 2); W_gamma starts at zero, so gamma = 1 and the arm is the base at init
            self.gate_proj = nn.Linear(cfg.width, self.heads * hd, bias=False)
            self.gate_proj.weight = mx.zeros((self.heads * hd, cfg.width))
        self.window = int(e["window"]) if e.get("window") else None
        self.alibi = positions == "alibi"
        self._slopes = mx.array(alibi_slopes(cfg.heads)) if self.alibi else None

    def bias(self, T: int, dtype):
        """The additive mask (causal, windowed, ALiBi) as (1, heads or 1, T, T), or None where plain causal attention will do."""
        if not self.window and not self.alibi:
            return None
        i = mx.arange(T)[:, None]
        j = mx.arange(T)[None, :]
        allowed = j <= i
        if self.window:
            allowed = allowed & ((i - j) < self.window)
        b = mx.where(allowed, 0.0, -mx.inf)[None]
        if self.alibi:
            assert self._slopes is not None
            b = mx.where(allowed[None], -self._slopes[:, None, None] * (i - j)[None].astype(mx.float32), -mx.inf)
        return b[None].astype(dtype)

    def qk(self, x, repeat=True):
        B, T, C = x.shape
        H, KV, hd = self.heads, self.kv_heads, self.head_dim
        if KV == H:
            q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
        if "q_norm" in self:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)
        if repeat and KV != H:
            g = H // KV
            k, v = mx.repeat(k, g, axis=1), mx.repeat(v, g, axis=1)
        return q, k, v

    def run(self, x, v1=None):
        B, T, C = x.shape
        q, k, v = self.qk(x, repeat=False)
        own = v
        if self.value_residual and v1 is not None:
            v = self.vmix * v + (1 - self.vmix) * v1
        mask = self.bias(T, q.dtype)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask="causal" if mask is None else mask)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, self.heads * self.head_dim)
        if self.attn_gate == "softplus":
            y = y * softplus_gate(self.gate_proj(x)).astype(y.dtype)
        return self.proj(y), own

    def __call__(self, x, v1=None):
        return self.run(x, v1)[0]


def make_attention(cfg: GPTConfig, e: dict):
    return AttnX(cfg, e)


# ---------------------------------------------------------------- Mamba-2 (a state-space mixer)


def _segsum(x):
    """(..., T) -> (..., T, T): the sum of x over (s, t] for s <= t, minus infinity above the diagonal."""
    T = x.shape[-1]
    c = mx.cumsum(x, axis=-1)
    d = c[..., :, None] - c[..., None, :]
    return mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), d, -mx.inf)


def _doc_starts(doc_ids):
    """Boolean `(B, T)` mask where `starts[:, t]` is True iff token `t` begins a new document."""
    if doc_ids is None or doc_ids.shape[1] <= 1:
        return None
    diff = doc_ids[:, 1:] != doc_ids[:, :-1]
    return mx.concatenate([mx.zeros((doc_ids.shape[0], 1), dtype=mx.bool_), diff], axis=1)


def _doc_ids_from_eos(tokens, eos_id: int):
    """Assign monotonically increasing document IDs `(B, T)` where each token *after* `eos_id` starts a new doc."""
    if tokens.shape[1] <= 1:
        return mx.zeros_like(tokens, dtype=mx.int32)
    is_eos = (tokens[:, :-1] == int(eos_id)).astype(mx.int32)
    return mx.cumsum(mx.concatenate([mx.zeros((tokens.shape[0], 1), dtype=mx.int32), is_eos], axis=1), axis=1)


def ssd(x, dt, A, Bm, Cm, D, chunk: int = 64, *, doc_ids=None):
    """The Mamba-2 state-space duality, chunked (Dao and Gu 2024, the minimal discrete form), with O(T/Q) `<eos>` reset when `doc_ids` is set."""
    B, T, H, P = x.shape
    N = Bm.shape[-1]
    x, dt, Bm, Cm = (x.astype(mx.float32), dt.astype(mx.float32), Bm.astype(mx.float32), Cm.astype(mx.float32))
    Q = min(chunk, T)
    pad = (-T) % Q
    skip = x * D[None, None, :, None]
    a_raw = dt * A[None, None, :]
    starts = _doc_starts(doc_ids)
    if starts is not None:
        a_raw = mx.where(starts[..., None], -40.0, a_raw)
    if pad:
        x = mx.pad(x, [(0, 0), (0, pad), (0, 0), (0, 0)])
        dt = mx.pad(dt, [(0, 0), (0, pad), (0, 0)])
        a_raw = mx.pad(a_raw, [(0, 0), (0, pad), (0, 0)])
        Bm = mx.pad(Bm, [(0, 0), (0, pad), (0, 0)])
        Cm = mx.pad(Cm, [(0, 0), (0, pad), (0, 0)])
    nc = (T + pad) // Q
    X = (x * dt[..., None]).reshape(B, nc, Q, H, P)
    a = a_raw.reshape(B, nc, Q, H).transpose(0, 3, 1, 2)  # (B,H,nc,Q)
    Bc, Cc = Bm.reshape(B, nc, Q, N), Cm.reshape(B, nc, Q, N)
    acs = mx.cumsum(a, axis=-1)
    L = mx.exp(_segsum(a))  # (B,H,nc,Q,Q)
    y_diag = mx.einsum("bcln,bcsn,bhcls,bcshp->bclhp", Cc, Bc, L, X)
    decay_states = mx.exp(acs[..., -1:] - acs)  # (B,H,nc,Q)
    states = mx.einsum("bcln,bhcl,bclhp->bchpn", Bc, decay_states, X)  # (B,nc,H,P,N)
    states = mx.concatenate([mx.zeros_like(states[:, :1]), states], axis=1)
    last = mx.pad(acs[..., -1], [(0, 0), (0, 0), (1, 0)])  # (B,H,nc+1)
    decay_chunk = mx.exp(_segsum(last))  # (B,H,nc+1,nc+1)
    states = mx.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    y_off = mx.einsum("bcln,bchpn,bhcl->bclhp", Cc, states, mx.exp(acs))
    y = (y_diag + y_off).reshape(B, nc * Q, H, P)[:, :T]
    return y + skip


def ssd_reference(x, dt, A, Bm, Cm, D):
    """The same recurrence step by step: what the chunked form is tested against."""
    B, T, H, P = x.shape
    N = Bm.shape[-1]
    h = mx.zeros((B, H, P, N))
    out = []
    for t in range(T):
        decay = mx.exp(dt[:, t] * A[None])[..., None, None]
        h = h * decay + (dt[:, t][..., None, None] * x[:, t][..., None]) * Bm[:, t][:, None, None, :]
        out.append((h * Cm[:, t][:, None, None, :]).sum(-1) + x[:, t] * D[None, :, None])
    return mx.stack(out, axis=1)


def causal_conv(x, w, b, K: int, *, doc_ids=None):
    """A depthwise causal convolution over time: x (B,T,C), w (C,K,1), b (C), optionally masked by `doc_ids`."""
    if doc_ids is None:
        xp = mx.pad(x, [(0, 0), (K - 1, 0), (0, 0)])
        return mx.conv1d(xp, w, groups=x.shape[-1]) + b
    B, T, C = x.shape
    wf = w.reshape(C, K)  # (C, K), kernel index K-1 is lag 0, K-1-lag is lag `lag`
    out = mx.broadcast_to(b.reshape(1, 1, C), (B, T, C))
    out = out + x * wf[:, K - 1].reshape(1, 1, C)
    for lag in range(1, min(K, T)):
        same = (doc_ids[:, lag:] == doc_ids[:, :-lag]).astype(x.dtype)[..., None]
        contrib = x[:, :-lag] * same * wf[:, K - 1 - lag].reshape(1, 1, C)
        out = mx.concatenate([out[:, :lag], out[:, lag:] + contrib], axis=1)
    return out


class Mamba2(nn.Module):
    """A Mamba-2 mixer: one projection to the gate, the input, B, C and the step; a short causal convolution; the chunked state-space
    scan; a gated RMSNorm; a projection back. `model.mamba`: heads (default d_inner / 32), d_state (16), d_conv (4),
    expand (2), chunk (64)."""

    def __init__(self, cfg: GPTConfig, e: dict):
        super().__init__()
        m = e.get("mamba") or {}
        W = cfg.width
        self.d_inner = int(m.get("expand", 2)) * W
        self.H = int(m.get("heads") or max(1, self.d_inner // 32))
        assert self.d_inner % self.H == 0, "model.mamba.heads must divide expand x width"
        self.P = self.d_inner // self.H
        self.N = int(m.get("d_state", 16))
        self.K = int(m.get("d_conv", 4))
        self.chunk = int(m.get("chunk", 64))
        conv_dim = self.d_inner + 2 * self.N
        self.in_proj = nn.Linear(W, 2 * self.d_inner + 2 * self.N + self.H, bias=False)
        self.conv_w = mx.random.normal((conv_dim, self.K, 1)) * (1.0 / math.sqrt(self.K))
        self.conv_b = mx.zeros((conv_dim,))
        self.A_log = mx.log(mx.random.uniform(1.0, 16.0, (self.H,)))
        dt0 = mx.exp(mx.random.uniform(math.log(1e-3), math.log(1e-1), (self.H,)))
        self.dt_bias = dt0 + mx.log(-mx.expm1(-dt0))  # the inverse of softplus
        self.D = mx.ones((self.H,))
        self.norm = nn.RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, W, bias=False)

    def __call__(self, x, *, doc_ids=None):
        B, T, _ = x.shape
        di, N = self.d_inner, self.N
        z, xbc, dt = mx.split(self.in_proj(x), [di, 2 * di + 2 * N], axis=-1)
        xbc = nn.silu(causal_conv(xbc, self.conv_w, self.conv_b, self.K, doc_ids=doc_ids))
        xs, Bm, Cm = mx.split(xbc, [di, di + N], axis=-1)
        dt = nn.softplus(dt.astype(mx.float32) + self.dt_bias)
        A = -mx.exp(self.A_log)
        y = ssd(xs.reshape(B, T, self.H, self.P), dt, A, Bm, Cm, self.D, self.chunk, doc_ids=doc_ids).reshape(B, T, di)
        return self.out_proj(self.norm(y.astype(x.dtype) * nn.silu(z)))


# ---------------------------------------------------------------- Gated DeltaNet (linear attention with a delta rule)


def l2norm(x, eps: float = 1e-6):
    return x * mx.rsqrt((x * x).sum(-1, keepdims=True) + eps)


def delta_rule_reference(q, k, v, g, beta):
    """The gated delta rule step by step (q, k (B,T,H,Dk) normalised, v (B,T,H,Dv), g (B,T,H) a log decay, beta (B,T,H)):
    S <- exp(g) S; S <- S + k (beta (v - S^T k))^T; o = S^T q. What the chunked form is tested against."""
    B, T, H, Dk = q.shape
    S = mx.zeros((B, H, Dk, v.shape[-1]))
    out = []
    for t in range(T):
        S = S * mx.exp(g[:, t])[..., None, None]
        kv = (S * k[:, t][..., None]).sum(2)
        delta = (v[:, t] - kv) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * delta[:, :, None, :]
        out.append((S * q[:, t][..., None]).sum(2))
    return mx.stack(out, axis=1)


def unit_lower_inverse(A):
    """(I + A)^-1 for a strictly lower-triangular A (..., C, C), built up from diagonal blocks of doubling size.

    With D the inverses of the blocks of size s and M the part of A that joins them in pairs, the blocks of size 2s
    are D - D M D. Until 18 December this was the product of (I + (-A)^(2^m)), exact on paper: but with a write
    strength near 2 (`allow_neg_eigval`) on keys alike, the powers of A reach 1e13 inside a chunk while the inverse
    stays small, so float32 kept only their rounding, and the state overflowed from one chunk to the next (the 100M's
    layer 3: 15 of 173 held-out windows read NaN, others read a little wrong). Here nothing larger than the inverse is
    ever formed."""
    C = A.shape[-1]
    at = mx.arange(C)
    inv = mx.eye(C, dtype=A.dtype)
    s = 1
    while s < C:
        block, pair = at // s, at // (2 * s)
        joins = (pair[:, None] == pair[None, :]) & (block[:, None] > block[None, :])
        inv = inv - inv @ (A * joins) @ inv
        s *= 2
    return inv


def delta_rule(q, k, v, g, beta, chunk: int = 32, *, doc_ids=None):
    """The gated delta rule, chunked (with O(T/C) `<eos>` reset when `doc_ids` is set)."""
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    q, k, v, g, beta = (a.astype(mx.float32) for a in (q, k, v, g, beta))
    starts = _doc_starts(doc_ids)
    if starts is not None:
        g = mx.where(starts[..., None], -40.0, g)
    C = min(chunk, T)
    pad = (-T) % C
    if pad:
        q, k, v = (mx.pad(a, [(0, 0), (0, pad), (0, 0), (0, 0)]) for a in (q, k, v))
        g, beta = (mx.pad(a, [(0, 0), (0, pad), (0, 0)]) for a in (g, beta))
    n = (T + pad) // C
    sh = lambda a: a.reshape(B, n, C, H, -1).transpose(0, 3, 1, 2, 4)  # noqa: E731  (B,H,n,C,D)
    q, k, v = sh(q), sh(k), sh(v)
    g = g.reshape(B, n, C, H).transpose(0, 3, 1, 2)
    beta = beta.reshape(B, n, C, H).transpose(0, 3, 1, 2)
    G = mx.cumsum(g, axis=-1)  # (B,H,n,C)
    strict = mx.tril(mx.ones((C, C)), k=-1)
    diff = G[..., :, None] - G[..., None, :]
    decay = mx.exp(mx.where(mx.tril(mx.ones((C, C), dtype=mx.bool_)), diff, -mx.inf))  # lower triangle incl. the diagonal
    A = (beta[..., None] * (k @ k.swapaxes(-1, -2)) * decay) * strict
    inv = unit_lower_inverse(A)
    vb = v * beta[..., None]
    value = inv @ vb  # (B,H,n,C,Dv)
    k_cum = inv @ (k * (beta * mx.exp(G))[..., None])  # (B,H,n,C,Dk)
    qk = (q @ k.swapaxes(-1, -2)) * decay
    qg = q * mx.exp(G)[..., None]
    kd = k * mx.exp(G[..., -1:] - G)[..., None]
    S = mx.zeros((B, H, Dk, Dv))
    outs = []
    for i in range(n):
        d = value[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qg[:, :, i] @ S + qk[:, :, i] @ d)
        S = S * mx.exp(G[:, :, i, -1])[..., None, None] + kd[:, :, i].swapaxes(-1, -2) @ d
    o = mx.stack(outs, axis=2)  # (B,H,n,C,Dv)
    return o.transpose(0, 2, 3, 1, 4).reshape(B, n * C, H, Dv)[:, :T]


def delta_rule_channel_reference(q, k, v, g, beta):
    """The delta rule with a decay for each key channel (Kimi Delta Attention): g (B,T,H,Dk). S <- diag(exp(g)) S, then as the gated rule."""
    B, T, H, Dk = q.shape
    S = mx.zeros((B, H, Dk, v.shape[-1]))
    out = []
    for t in range(T):
        S = S * mx.exp(g[:, t])[..., None]
        kv = (S * k[:, t][..., None]).sum(2)
        delta = (v[:, t] - kv) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * delta[:, :, None, :]
        out.append((S * q[:, t][..., None]).sum(2))
    return mx.stack(out, axis=1)


def delta_rule_channel(q, k, v, g, beta, chunk: int = 16, *, doc_ids=None):
    """The delta rule with a decay for each key channel, chunked (with O(T/C) `<eos>` reset when `doc_ids` is set)."""
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    q, k, v, g, beta = (a.astype(mx.float32) for a in (q, k, v, g, beta))
    starts = _doc_starts(doc_ids)
    if starts is not None:
        g = mx.where(starts[..., None, None], -40.0, g)
    C = min(chunk, T)
    pad = (-T) % C
    if pad:
        q, k, v, g = (mx.pad(a, [(0, 0), (0, pad), (0, 0), (0, 0)]) for a in (q, k, v, g))
        beta = mx.pad(beta, [(0, 0), (0, pad), (0, 0)])
    n = (T + pad) // C
    sh = lambda a: a.reshape(B, n, C, H, -1).transpose(0, 3, 1, 2, 4)  # noqa: E731
    q, k, v, g = sh(q), sh(k), sh(v), sh(g)
    beta = beta.reshape(B, n, C, H).transpose(0, 3, 1, 2)
    G = mx.cumsum(g, axis=-2)  # (B,H,n,C,Dk), always <= 0
    strict_mask = mx.tril(mx.ones((C, C), dtype=mx.bool_), k=-1)
    incl_mask = mx.tril(mx.ones((C, C), dtype=mx.bool_))
    # Compute pairwise decay exp(G_i - G_j) strictly on lower-triangular entries so -G never overflows FP32
    # when multiple <eos> resets (-40.0 each) fall in the same chunk!
    # Shapes: G_diff (B, H, n, C, C, Dk) -> safe because G_i - G_j <= 0 for i >= j.
    G_diff = G[..., :, None, :] - G[..., None, :, :]
    G_diff_strict = mx.where(strict_mask[..., None], mx.minimum(G_diff, 0.0), -mx.inf)
    G_diff_incl = mx.where(incl_mask[..., None], mx.minimum(G_diff, 0.0), -mx.inf)
    decay_strict = mx.exp(G_diff_strict)
    decay_incl = mx.exp(G_diff_incl)
    ke = k * mx.exp(mx.maximum(G, -80.0))
    qe = q * mx.exp(mx.maximum(G, -80.0))
    # A[i, j] = beta[i] * sum_d (k[i, d] * k[j, d] * exp(G[i, d] - G[j, d])) for i > j
    A = ((k[..., :, None, :] * k[..., None, :, :]) * decay_strict).sum(axis=-1) * beta[..., :, None]
    inv = unit_lower_inverse(A)
    value = inv @ (v * beta[..., None])
    k_cum = inv @ (ke * beta[..., None])
    qk = ((q[..., :, None, :] * k[..., None, :, :]) * decay_incl).sum(axis=-1)
    kd = k * mx.exp(mx.maximum(G[..., -1:, :] - G, -80.0))
    S = mx.zeros((B, H, Dk, Dv))
    outs = []
    for i in range(n):
        d = value[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qe[:, :, i] @ S + qk[:, :, i] @ d)
        S = mx.exp(G[:, :, i, -1])[..., None] * S + kd[:, :, i].swapaxes(-1, -2) @ d
    o = mx.stack(outs, axis=2)
    return o.transpose(0, 2, 3, 1, 4).reshape(B, n * C, H, Dv)[:, :T]


class DeltaNet(nn.Module):
    """A Gated DeltaNet mixer (Yang et al. 2025): queries, keys and values through a short causal convolution; keys and queries
    normalised; a learned step (beta) and a learned decay (g); the chunked delta rule; a gated RMSNorm; a projection back.
    `model.deltanet`: heads (the model's), head_dim (width over heads), d_conv (4), chunk (32). With `channel` (a `kda` layer: Kimi Delta
    Attention, Moonshot AI, October 2025) the decay is learned for each key channel, not once a head; the chunk is then 16."""

    def __init__(self, cfg: GPTConfig, e: dict, channel: bool = False):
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
        self.conv_w = mx.random.normal((3 * inner, self.K, 1)) * (1.0 / math.sqrt(self.K))
        self.conv_b = mx.zeros((3 * inner,))
        gshape = (inner,) if channel else (self.H,)
        self.A_log = mx.log(mx.random.uniform(1.0, 16.0, gshape))
        dt0 = mx.exp(mx.random.uniform(math.log(1e-3), math.log(1e-1), gshape))
        self.dt_bias = dt0 + mx.log(-mx.expm1(-dt0))
        self.norm = nn.RMSNorm(self.D)
        self.out_proj = nn.Linear(inner, W, bias=False)

    def __call__(self, x, *, doc_ids=None):
        B, T, _ = x.shape
        H, D = self.H, self.D
        qkv = nn.silu(causal_conv(self.qkv(x), self.conv_w, self.conv_b, self.K, doc_ids=doc_ids))
        q, k, v = (a.reshape(B, T, H, D) for a in mx.split(qkv, 3, axis=-1))
        q, k = l2norm(q.astype(mx.float32)) * D**-0.5, l2norm(k.astype(mx.float32))
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * mx.sigmoid(self.b_proj(x).astype(mx.float32))
        g = -mx.exp(self.A_log) * nn.softplus(self.a_proj(x).astype(mx.float32) + self.dt_bias)
        if self.channel:
            g = mx.maximum(g, -0.5).reshape(B, T, H, D)
            o = delta_rule_channel(q, k, v, g, beta, self.chunk, doc_ids=doc_ids).astype(x.dtype)
        else:
            o = delta_rule(q, k, v, g, beta, self.chunk, doc_ids=doc_ids).astype(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * nn.silu(z)).reshape(B, T, H * D))


# ---------------------------------------------------------------- the block and the model


class BlockX(nn.Module):
    """One layer: a mixer (attention, Mamba-2, DeltaNet, or attention and Mamba-2 side by side summed) and a feed-forward, with
    the norm before (pre), after (post) or both around (sandwich) each. `attn` is None in a layer that has no attention."""

    def __init__(self, cfg: GPTConfig, e: dict, entry: dict):
        super().__init__()
        kind, ffn = entry["kind"], entry["ffn"]
        own = ("window", "positions", "head_dim", "moe", "mamba", "deltanet", "attn_sink")
        e = {**e, **{k: v for k, v in entry.items() if k in own}}  # the layer's own settings
        if e.get("attn_sink") not in (None, False):  # 3 December: a layer's own sink reaches here too, refused by name
            raise NotImplementedError("model.attn_sink (learned attention sinks) is built for CUDA only (gpt_torch_ext.AttnX)")
        self.kind, self.place = kind, e.get("norm_place", "pre")
        self.attn = make_attention(cfg, e) if kind in ("attn", "parallel", "branch") else None
        # a branch layer runs several attention blocks in parallel and sums them (Multi-Branch Transformer: capacity
        # without depth, so no added latency). The first is `self.attn`; the rest live here. Value-residual is not
        # read off the branches (the 7m/50m have none).
        if kind == "branch":
            n = int(entry.get("branches") or e.get("branches") or 2)
            self.branch_attns = [make_attention(cfg, e) for _ in range(max(1, n - 1))]
        else:
            self.branch_attns = None
        self.ssm = Mamba2(cfg, e) if kind in ("ssm", "parallel") else None
        self.delta = DeltaNet(cfg, e, channel=kind == "kda") if kind in ("deltanet", "kda") else None
        if kind != "ffn_only":
            self.ln1 = _norm(cfg)
            if self.place == "sandwich":
                self.ln1b = _norm(cfg)
        self.ffn_kind = ffn
        self.mlp = None
        if ffn != "none":
            hidden = ffn_hidden(cfg.width, ffn, e.get("ffn_ratio"))
            if ffn == "moe" and not e.get("moe"):
                raise ValueError("a layer uses a mixture of experts: model.moe needs experts and top_k")
            self.mlp = MoE(cfg.width, hidden, e["moe"]) if ffn == "moe" else FFN(cfg.width, ffn, hidden)
            self.ln2 = _norm(cfg)
            if self.place == "sandwich":
                self.ln2b = _norm(cfg)

    def mix_input(self, x):
        return x if self.place == "post" else self.ln1(x)

    def _mix(self, h, v1, *, doc_ids=None):
        outs, own = [], None
        if self.attn is not None:
            a, own = self.attn.run(h, v1)
            outs.append(a)
        if self.branch_attns is not None:
            for ba in self.branch_attns:
                outs.append(ba.run(h, v1)[0])
        if self.ssm is not None:
            outs.append(self.ssm(h, doc_ids=doc_ids))
        if self.delta is not None:
            outs.append(self.delta(h, doc_ids=doc_ids))
        y = outs[0]
        for o in outs[1:]:
            y = y + o
        return y, own

    def step(self, x, v1=None, *, doc_ids=None):
        own = None
        if self.kind != "ffn_only":
            y, own = self._mix(self.mix_input(x), v1, doc_ids=doc_ids)
            x = self.ln1(x + y) if self.place == "post" else x + (self.ln1b(y) if self.place == "sandwich" else y)
        if self.mlp is not None:
            if self.place == "post":
                x = self.ln2(x + self.mlp(x))
            else:
                y = self.mlp(self.ln2(x))
                x = x + (self.ln2b(y) if self.place == "sandwich" else y)
        return x, own

    def __call__(self, x, v1=None, *, doc_ids=None):
        return self.step(x, v1, doc_ids=doc_ids)[0]


class GPTExt(nn.Module):
    def __init__(self, cfg: GPTConfig):
        nn.Module.__init__(self)
        self.cfg = cfg
        e = components.decode(getattr(cfg, "ext", ""))
        object.__setattr__(self, "e", e)  # keep ext config dict out of mlx nn.Module.parameters()
        edim = int(e.get("embed_dim") or cfg.width)
        self.tok = nn.Embedding(cfg.vocab, edim)
        # a stored flag, not a question asked of the weight's shape: a quantised weight is packed (uint32) and its
        # shape[1] is no longer the width, so the shape test said "factorised" on a quantised model and the forward
        # pass reached for an `embed_up` that was never built (18 November, the first quantised read)
        self.factorised = edim != cfg.width
        if self.factorised:
            self.embed_up = nn.Linear(edim, cfg.width, bias=False)
            self.embed_down = nn.Linear(cfg.width, edim, bias=False)
        self.untied = e.get("embeddings") == "untied"
        if self.untied:
            self.head = nn.Linear(edim, cfg.vocab, bias=False)
        self.rotary = cfg.positions != "learned"  # rope, alibi and nope have no table of their own
        if not self.rotary:
            self.pos = nn.Embedding(cfg.context, cfg.width)
        plan = components.layer_plan(cfg, e)
        # 3 December (step 7 of the CUDA plan): latent attention and the sigmoid gate, built for CUDA only. Refused
        # before the blocks are made: a BlockX would otherwise build an `mla` layer with no mixer at all
        if any(b["kind"] == "mla" for b in plan):
            raise NotImplementedError("mixer mla (multi-head latent attention) is built for CUDA only (gpt_torch_ext.MLA)")
        if e.get("attn_gate") == "sigmoid":
            raise NotImplementedError("model.attn_gate: sigmoid is built for CUDA only (gpt_torch_ext.AttnX)")
        if e.get("sparse_attn"):  # step 8
            raise NotImplementedError("model.sparse_attn (sparse attention) is built for CUDA only (gpt_torch_ext.Indexer)")
        every = int(e["share"]["every"]) if e.get("share") else 1
        unique = math.ceil(cfg.layers / every)
        self.layers = [BlockX(cfg, e, plan[i * every]) for i in range(unique)]
        self.every = every
        self.loop = int(getattr(cfg, "loop", 1) or 1)
        self.ln_f = _norm(cfg)
        if e.get("attn_res"):  # 3 December: block attention residuals, built for CUDA only
            raise NotImplementedError("model.attn_res (block attention residuals) is built for CUDA only (gpt_torch_ext)")
        self.unet = bool(e.get("unet_skips"))
        if self.unet:
            self.skip_w = mx.ones((max(1, cfg.layers * self.loop // 2),))
        self._init()

    # -- shape of the walk
    def stack(self):
        once = [b for b in self.layers for _ in range(self.every)][: self.cfg.layers]
        return [b for _ in range(self.loop) for b in once]

    def depth(self) -> int:
        return self.cfg.layers * self.loop

    def attention_layers(self) -> list[int]:
        """The places in the stack that have attention (the others have no heads for a pin, a card or a star to read)."""
        return [i for i, b in enumerate(self.stack()) if b.attn is not None]

    def logits(self, x):
        x = self.ln_f(x)
        if self.factorised:
            x = self.embed_down(x)
        return self.head(x) if self.untied else self.tok.as_linear(x)

    def embed(self, tokens):
        x = self.tok(tokens)
        if self.factorised:
            x = self.embed_up(x)
        return x if self.rotary else x + self.pos(mx.arange(tokens.shape[1]))

    def _walk(self, x, visit=None, keep=None, *, doc_ids=None):
        v1, skips = None, []
        stack = self.stack()
        D = len(stack)
        n_enc = D // 2 if self.unet else 0
        for i, b in enumerate(stack):
            if self.unet and i >= n_enc and skips:
                x = x + self.skip_w[i - n_enc] * skips.pop()
            if visit is not None:
                visit(i, b, x)
            x, own = b.step(x, v1, doc_ids=doc_ids)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if self.unet and i < n_enc:
                skips.append(x)
            if keep is not None:
                keep.append(x)
        return x

    def __call__(self, tokens, *, eos_id: int | None = None, doc_ids=None):
        if doc_ids is None and eos_id is not None:
            doc_ids = _doc_ids_from_eos(tokens, eos_id)
        return self.logits(self._walk(self.embed(tokens), doc_ids=doc_ids))

    def hidden(self, tokens) -> list:
        out: list = []
        self._walk(self.embed(tokens), keep=out)
        return out

    def _bias(self, b, T, dtype):
        """The layer's additive mask as (heads or 1, T, T): causal, windowed or ALiBi'd."""
        bias = b.attn.bias(T, dtype) if hasattr(b.attn, "bias") else None  # the old Attention: plain causal
        return bias[0] if bias is not None else mx.triu(mx.full((T, T), -mx.inf), k=1)[None]

    def forward_attending(self, tokens, picks: dict[int, list[int]]):
        T = tokens.shape[1]
        have = set(self.attention_layers())
        bad = sorted(set(picks) - have)
        if bad:
            raise ValueError(f"layers {bad} have no attention (a layer is attention only in attn and parallel blocks): nothing to pin there")
        pats = {}

        def visit(li, b, x):
            if li in picks:
                a = b.attn
                q, k, _ = a.qk(b.mix_input(x))
                mask = self._bias(b, T, mx.float32)
                for h in picks[li]:
                    s = (q[:, h] @ k[:, h].transpose(0, 2, 1)).astype(mx.float32) * a.head_dim**-0.5
                    pats[(li, h)] = mx.softmax(s + mask[min(h, mask.shape[0] - 1)], axis=-1)

        x = self._walk(self.embed(tokens), visit)
        return self.logits(x), pats

    def attention_patterns(self, tokens) -> list:
        """One entry for each attention layer passed (B, heads, T, T); a layer without attention has none, so a hybrid's list is
        shorter than its depth (`attention_layers()` says where each entry sits)."""
        T = tokens.shape[1]
        out = []

        def visit(li, b, x):
            if b.attn is None:
                return
            q, k, _ = b.attn.qk(b.mix_input(x))
            mask = self._bias(b, T, mx.float32)
            scores = (q @ k.transpose(0, 1, 3, 2)).astype(mx.float32) * b.attn.head_dim**-0.5 + mask
            out.append(mx.softmax(scores, axis=-1))

        self._walk(self.embed(tokens), visit)
        return out

    # -- training extras
    def aux_loss(self):
        """The mixture of experts' balancing losses, summed over the layers that have one (None when there is none)."""
        terms = [b.mlp._last[0] for b in self.layers if isinstance(b.mlp, MoE) and b.mlp._last is not None]
        return sum(terms[1:], terms[0]) if terms else None

    def moe_use(self) -> dict[int, list[float]]:
        """The share of the pieces each expert was sent at the last forward pass, by layer."""
        out: dict[int, list[float]] = {}
        for i, b in enumerate(self.layers):
            if isinstance(b.mlp, MoE) and b.mlp._last is not None:
                arr = b.mlp._last[1]
                out[i] = [float(arr[j].item()) for j in range(arr.shape[0])]  # type: ignore[arg-type]
        return out

    # -- init
    def _init(self):
        std = 0.02
        resid = std / math.sqrt(2 * self.cfg.layers * self.loop)
        self.tok.weight = mx.random.normal(self.tok.weight.shape) * std
        if not self.rotary:
            self.pos.weight = mx.random.normal(self.pos.weight.shape) * std
        for lin in [getattr(self, n) for n in ("embed_up", "embed_down", "head") if hasattr(self, n)]:
            lin.weight = mx.random.normal(lin.weight.shape) * std
        for b in self.layers:
            items: list[tuple[nn.Linear, float]] = []
            if b.attn is not None:
                a = b.attn
                items += [(a.qkv, std)] if a.kv_heads == a.heads else [(a.q_proj, std), (a.k_proj, std), (a.v_proj, std)]
                items += [(a.proj, resid)]
            if b.ssm is not None:
                items += [(b.ssm.in_proj, std), (b.ssm.out_proj, resid)]
            if b.delta is not None:
                items += [(b.delta.qkv, std), (b.delta.b_proj, std), (b.delta.a_proj, std), (b.delta.z_proj, std), (b.delta.out_proj, resid)]
            m = b.mlp
            if isinstance(m, MoE):
                items += [(m.router, std)] + [(lin, s) for ex in [*m.experts, *m.shared] for lin, s in [(ex.up, std), (ex.down, resid)]]
            elif m is not None:
                items += ([(m.gate, std)] if m.kind in ("swiglu", "geglu") else []) + [(m.up, std), (m.down, resid)]
            for lin, s in items:
                lin.weight = mx.random.normal(lin.weight.shape) * s

    def parameter_counts(self) -> dict[str, int]:
        flat = dict(tree_flatten(self.parameters()))
        total = sum(v.size for v in flat.values())
        emb = self.tok.weight.size + (0 if self.rotary else self.pos.weight.size)
        return {"total": total, "embedding": emb, "non_embedding": total - emb}

    def layer_names(self) -> list[str]:
        return [f"layers.{i}" for i in range(len(self.layers))]

    def param_groups(self) -> dict[str, str]:
        groups = {"tok": "tok.", "pos": "pos."}
        for i in range(len(self.layers)):
            groups[f"layer_{i}"] = f"layers.{i}."
            groups[f"layer_{i}/attn"] = f"layers.{i}.attn."
            groups[f"layer_{i}/mlp"] = f"layers.{i}.mlp."
        return groups
