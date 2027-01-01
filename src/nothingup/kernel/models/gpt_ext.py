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
        self.use_forget_gate = bool(e.get("attn_forget_gate", False))
        fb = e.get("attn_forget_bias", getattr(cfg, "attn_forget_bias", False))
        self.use_forget_bias = bool(self.use_forget_gate and fb)
        if isinstance(fb, dict):
            self.forget_bias_min_hl = float(fb.get("min_half_life", 16.0))
            self.forget_bias_max_hl = float(fb.get("max_half_life", 4096.0))
        else:
            self.forget_bias_min_hl = 16.0
            self.forget_bias_max_hl = 4096.0
        if self.use_forget_gate:
            self.forget_proj = nn.Linear(cfg.width, self.heads, bias=self.use_forget_bias)
            if self.use_forget_bias:
                vals = []
                for h in range(self.heads):
                    frac = h / max(1, self.heads - 1)
                    hl_h = self.forget_bias_min_hl * ((self.forget_bias_max_hl / self.forget_bias_min_hl) ** frac)
                    p_h = 2.0 ** (-1.0 / hl_h)
                    vals.append(math.log(p_h / (1.0 - p_h)))
                self.forget_proj.bias = mx.array(vals, dtype=mx.float32)

    def bias(self, T: int, dtype, forget_g=None):
        """The additive mask (causal, windowed, ALiBi, FoX) as (B or 1, heads or 1, T, T), or None where plain causal attention will do."""
        if not self.window and not self.alibi and forget_g is None:
            return None
        i = mx.arange(T)[:, None]
        j = mx.arange(T)[None, :]
        allowed = j <= i
        if self.window:
            allowed = allowed & ((i - j) < self.window)
        if self.alibi:
            assert self._slopes is not None
            b = mx.where(allowed[None], -self._slopes[:, None, None] * (i - j)[None].astype(mx.float32), -mx.inf)[None]
        else:
            b = mx.where(allowed, 0.0, -mx.inf)[None, None]
        if forget_g is not None:
            # forget_g: (B, H, T) negative log-decay (logsigmoid); matches gpt_torch_ext_path.forgetting_attn_torch
            gc = mx.cumsum(forget_g.astype(mx.float32), axis=-1)
            fox_bias = gc[:, :, :, None] - gc[:, :, None, :]
            b = mx.where(allowed[None, None], b.astype(mx.float32) + fox_bias, -mx.inf)
        return b.astype(dtype)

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
        forget_g = None
        if self.use_forget_gate:
            forget_g = nn.log_sigmoid(self.forget_proj(x).astype(mx.float32)).transpose(0, 2, 1)
        mask = self.bias(T, q.dtype, forget_g=forget_g)
        if forget_g is not None:
            # Compute FoX attention in float32 to match gpt_torch_ext_path.forgetting_attn_torch
            k_rep, v_rep = k, v
            if self.kv_heads != self.heads:
                g = self.heads // self.kv_heads
                k_rep = mx.repeat(k, g, axis=1)
                v_rep = mx.repeat(v, g, axis=1)
            scores = (q.astype(mx.float32) * (self.head_dim**-0.5)) @ k_rep.astype(mx.float32).transpose(0, 1, 3, 2)
            scores = scores + mask.astype(mx.float32)
            probs = mx.softmax(scores, axis=-1)
            y = (probs @ v_rep.astype(mx.float32)).astype(v.dtype)
        else:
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


# ---------------------------------------------------------------- Gated DeltaNet-2 (channel-wise erase & write)


def gdn2_rule(q, k, v, g, b, w, *, scale: float | None = None, doc_ids=None):
    """Exact MLX port of `gpt_torch_ext_ssm_v2.gdn2_torch` in float32.

    Recurrence on `S` of shape `(B, H, K, V)`:
        S_t = (I - k_t (b_t * k_t)^T) Diag(exp(g_t)) S_{t-1} + k_t (w_t * v_t)^T
    """
    B, T, H, K = k.shape
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5
    qf = q.astype(mx.float32) * scale
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)
    gf = g.astype(mx.float32)
    bf = b.astype(mx.float32)
    wf = w.astype(mx.float32)
    starts = _doc_starts(doc_ids)
    h = mx.zeros((B, H, K, V), dtype=mx.float32)
    outs = []
    for t in range(T):
        if starts is not None and t > 0:
            h = mx.where(starts[:, t].reshape(B, 1, 1, 1), mx.zeros_like(h), h)
        b_q = qf[:, t]
        b_k = kf[:, t]
        b_v = vf[:, t]
        b_g = gf[:, t]
        b_b = bf[:, t]
        b_w = wf[:, t]
        h = h * mx.exp(b_g)[..., None]
        erase = ((b_b * b_k)[..., None] * h).sum(axis=-2)
        v_new = b_w * b_v - erase
        h = h + b_k[..., None] * v_new[:, :, None, :]
        outs.append((b_q[..., None] * h).sum(axis=-2))
    return mx.stack(outs, axis=1)


class GDN2(nn.Module):
    """Gated DeltaNet-2 mixer matching `gpt_torch_ext_ssm_v2.GDN2` parameter names and math exactly."""

    def __init__(self, cfg: GPTConfig, e: dict):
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
        self.conv_w = mx.random.normal((3 * inner, self.K, 1)) * (1.0 / math.sqrt(self.K))
        self.conv_b = mx.zeros((3 * inner,))
        self.A_log = mx.log(mx.random.uniform(1.0, 16.0, (inner,)))
        dt0 = mx.exp(mx.random.uniform(math.log(1e-3), math.log(1e-1), (inner,)))
        self.dt_bias = dt0 + mx.log(-mx.expm1(-dt0))
        self.norm = nn.RMSNorm(self.D)
        self.out_proj = nn.Linear(inner, W, bias=False)

    def __call__(self, x, *, doc_ids=None):
        B, T, _ = x.shape
        H, D = self.H, self.D
        qkv = nn.silu(causal_conv(self.qkv(x), self.conv_w, self.conv_b, self.K, doc_ids=doc_ids))
        q, k, v = (a.reshape(B, T, H, D) for a in mx.split(qkv, 3, axis=-1))
        q, k = l2norm(q.astype(mx.float32)), l2norm(k.astype(mx.float32))
        b_scale = 2.0 if self.allow_neg_eigval else 1.0
        b = (b_scale * mx.sigmoid(self.b_proj(x).astype(mx.float32))).reshape(B, T, H, D)
        w = mx.sigmoid(self.w_proj(x).astype(mx.float32)).reshape(B, T, H, D)
        g = mx.maximum(
            -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(self.a_proj(x).astype(mx.float32) + self.dt_bias.astype(mx.float32)),
            -5.0,
        ).reshape(B, T, H, D)
        o = gdn2_rule(q, k, v, g, b, w, scale=D**-0.5, doc_ids=doc_ids).astype(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * nn.silu(z)).reshape(B, T, H * D))


# ---------------------------------------------------------------- DeepSeek mHC & Block AttnRes


def sinkhorn_knopp(logits, iters: int = 20):
    """Log-domain Sinkhorn-Knopp projection onto doubly-stochastic matrices in float32 (exact match to PyTorch)."""
    if iters < 1:
        raise ValueError(f"sinkhorn_knopp requires iters >= 1, got {iters}")
    log_m = logits.astype(mx.float32)
    log_m = log_m - mx.max(log_m, axis=(-2, -1), keepdims=True)
    for _ in range(iters):
        log_m = log_m - mx.logsumexp(log_m, axis=-1, keepdims=True)
        log_m = log_m - mx.logsumexp(log_m, axis=-2, keepdims=True)
    return mx.exp(log_m)


def res_mix(query, norm, sources: list, *, output_norm=None):
    """Block AttnRes read matching `gpt_torch_ext_mhc.fused_or_torch_res_mix` exactly."""
    if not sources:
        raise ValueError("sources must contain at least one residual tensor")
    v = mx.stack(sources, axis=0)  # (S, B, T, C)
    logits = mx.einsum("d,sbtd->sbt", query.astype(mx.float32), norm(v).astype(mx.float32))
    probs = mx.softmax(logits, axis=0)
    out = mx.einsum("sbt,sbtd->btd", probs, v.astype(mx.float32)).astype(v.dtype)
    if output_norm is not None:
        out = output_norm(out)
    return out


def per_stream_res_mix(queries, norm, shelves: list, *, express_lane: int | None = None):
    """Stream-preserving Block AttnRes read matching `gpt_torch_ext_mhc.per_stream_res_mix` exactly."""
    if not shelves:
        raise ValueError("shelves must contain at least one residual tensor")
    N = queries.shape[0]
    if express_lane is not None and not (0 <= express_lane < N):
        raise ValueError(f"express_lane ({express_lane}) must be in [0, {N - 1}]")
    V = mx.stack(shelves, axis=0)  # (S, B, T, N, C)
    K = norm(V).astype(mx.float32)
    logits = (K * queries.astype(mx.float32).reshape(1, 1, 1, N, -1)).sum(axis=-1)
    w = mx.softmax(logits, axis=0)
    out = (w[..., None] * V.astype(mx.float32)).sum(axis=0).astype(V.dtype)
    if express_lane is not None:
        if N == 1:
            return shelves[-1]
        parts = [
            shelves[-1][:, :, express_lane : express_lane + 1, :]
            if i == express_lane
            else out[:, :, i : i + 1, :]
            for i in range(N)
        ]
        out = mx.concatenate(parts, axis=-2)
    return out


class MHCSublayer(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connections (mHC) matching `gpt_torch_ext_mhc.MHCSublayer`."""

    def __init__(self, width: int, streams: int = 4, sinkhorn_iters: int = 20, dynamic: bool = True):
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
        self.b_pre = mx.full((self.streams,), pre_init, dtype=mx.float32)
        self.b_post = mx.zeros((self.streams,), dtype=mx.float32)
        self.b_res = mx.full((self.streams, self.streams), -4.0, dtype=mx.float32) + 8.0 * mx.eye(
            self.streams, dtype=mx.float32
        )

        if self.dynamic:
            self.alpha_pre = mx.array(0.01, dtype=mx.float32)
            self.alpha_post = mx.array(0.01, dtype=mx.float32)
            self.alpha_res = mx.array(0.01, dtype=mx.float32)
            self.norm = nn.RMSNorm(self.streams * self.width)
            self.proj = nn.Linear(
                self.streams * self.width,
                2 * self.streams + self.streams * self.streams,
                bias=False,
            )
            self.proj.weight = mx.random.normal(self.proj.weight.shape) * 1e-3

    def coeffs(self, X):
        lead = X.shape[:-2]
        n = self.streams
        if self.dynamic:
            flat = self.norm(X.reshape(*lead, n * self.width))
            dyn = self.proj(flat).astype(mx.float32)
            d_pre, d_post, d_res = mx.split(dyn, [n, 2 * n], axis=-1)
            h_pre = self.alpha_pre.astype(mx.float32) * d_pre + self.b_pre.astype(mx.float32)
            h_post = self.alpha_post.astype(mx.float32) * d_post + self.b_post.astype(mx.float32)
            h_res = (
                self.alpha_res.astype(mx.float32) * d_res.reshape(*lead, n, n) + self.b_res.astype(mx.float32)
            )
        else:
            h_pre = mx.broadcast_to(self.b_pre.astype(mx.float32), (*lead, n))
            h_post = mx.broadcast_to(self.b_post.astype(mx.float32), (*lead, n))
            h_res = mx.broadcast_to(self.b_res.astype(mx.float32), (*lead, n, n))
        pre = mx.sigmoid(h_pre)
        post = 2.0 * mx.sigmoid(h_post)
        mixing = sinkhorn_knopp(h_res, iters=self.sinkhorn_iters)
        return pre, post, mixing

    def read(self, X, pre, *, output_norm=None):
        h = (X.astype(mx.float32) * pre.astype(mx.float32)[..., None]).sum(axis=-2).astype(X.dtype)
        return output_norm(h) if output_norm is not None else h

    def write(self, X, branch, post, mixing):
        mixed = mx.einsum("...nm,...md->...nd", mixing.astype(mx.float32), X.astype(mx.float32))
        update = post.astype(mx.float32)[..., None] * branch.astype(mx.float32)[..., None, :]
        return (mixed + update).astype(X.dtype)


# ---------------------------------------------------------------- the block and the model


class BlockX(nn.Module):
    """One layer: a mixer (attention, Mamba-2, DeltaNet, KDA, GDN-2, or attention and Mamba-2 side by side summed) and a
    feed-forward, with the norm before (pre), after (post) or both around (sandwich) each. `attn` is None in a layer
    that has no attention."""

    def __init__(self, cfg: GPTConfig, e: dict, entry: dict):
        super().__init__()
        kind, ffn = entry["kind"], entry["ffn"]
        own = (
            "window",
            "positions",
            "head_dim",
            "moe",
            "mamba",
            "deltanet",
            "gdn2",
            "attn_sink",
            "attn_forget_gate",
            "attn_forget_bias",
            "mhc",
        )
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
        self.gdn2 = GDN2(cfg, e) if kind == "gdn2" else None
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
        mhc_cfg = e.get("mhc")
        self.mhc = bool(mhc_cfg)
        streams = int(mhc_cfg.get("streams") or 4) if self.mhc else 0
        ar_cfg = e.get("attn_res") or {}
        self.attn_res = bool(ar_cfg)
        self.res_per_stream = bool(ar_cfg.get("per_stream", False)) if (self.attn_res and self.mhc) else False
        self.express_lane = (
            int(ar_cfg["express_lane"])
            if (self.res_per_stream and ar_cfg.get("express_lane") is not None)
            else None
        )
        if self.attn_res:
            q_shape = (streams, cfg.width) if self.res_per_stream else (cfg.width,)
            if kind != "ffn_only":
                self.res1 = mx.zeros(q_shape, dtype=mx.float32)
                self.res1_norm = nn.RMSNorm(cfg.width)
            if self.mlp is not None:
                self.res2 = mx.zeros(q_shape, dtype=mx.float32)
                self.res2_norm = nn.RMSNorm(cfg.width)
        if self.mhc:
            siters = int(mhc_cfg.get("sinkhorn_iters") or 20)
            dyn = bool(mhc_cfg.get("dynamic", True))
            if kind != "ffn_only":
                self.mhc1 = MHCSublayer(cfg.width, streams=streams, sinkhorn_iters=siters, dynamic=dyn)
            if self.mlp is not None:
                self.mhc2 = MHCSublayer(cfg.width, streams=streams, sinkhorn_iters=siters, dynamic=dyn)

    def res_input(self, which: int, sources: list, *, output_norm=None):
        return res_mix(getattr(self, f"res{which}"), getattr(self, f"res{which}_norm"), sources, output_norm=output_norm)

    def res_step(self, blocks: list, partial, v1=None, *, doc_ids=None):
        own = None
        if self.kind != "ffn_only":
            h_norm = self.res_input(1, blocks + ([partial] if partial is not None else []), output_norm=self.ln1)
            y, own = self._mix(h_norm, v1, doc_ids=doc_ids)
            partial = y if partial is None else partial + y
        if self.mlp is not None:
            h_norm = self.res_input(2, blocks + ([partial] if partial is not None else []), output_norm=self.ln2)
            y = self.mlp(h_norm)
            partial = y if partial is None else partial + y
        return partial, own

    def mhc_step(self, X, v1=None, *, doc_ids=None):
        own = None
        if self.kind != "ffn_only":
            pre1, post1, mix1 = self.mhc1.coeffs(X)
            h1 = self.mhc1.read(X, pre1, output_norm=self.ln1)
            y1, own = self._mix(h1, v1, doc_ids=doc_ids)
            X = self.mhc1.write(X, y1, post1, mix1)
        if self.mlp is not None:
            pre2, post2, mix2 = self.mhc2.coeffs(X)
            h2 = self.mhc2.read(X, pre2, output_norm=self.ln2)
            y2 = self.mlp(h2)
            X = self.mhc2.write(X, y2, post2, mix2)
        return X, own

    def mhc_res_step(self, X, shelves: list, v1=None, *, doc_ids=None):
        own = None
        if self.res_per_stream:
            if self.kind != "ffn_only":
                X_m1 = per_stream_res_mix(self.res1, self.res1_norm, [*shelves, X], express_lane=self.express_lane)
                pre1, post1, mix1 = self.mhc1.coeffs(X_m1)
                h1 = self.mhc1.read(X_m1, pre1, output_norm=self.ln1)
                y1, own = self._mix(h1, v1, doc_ids=doc_ids)
                X = self.mhc1.write(X, y1, post1, mix1)
            if self.mlp is not None:
                X_m2 = per_stream_res_mix(self.res2, self.res2_norm, [*shelves, X], express_lane=self.express_lane)
                pre2, post2, mix2 = self.mhc2.coeffs(X_m2)
                h2 = self.mhc2.read(X_m2, pre2, output_norm=self.ln2)
                y2 = self.mlp(h2)
                X = self.mhc2.write(X, y2, post2, mix2)
            return X, own
        if self.kind != "ffn_only":
            pre1, post1, mix1 = self.mhc1.coeffs(X)
            h1_live = self.mhc1.read(X, pre1)
            h1 = self.res_input(1, [*shelves, h1_live], output_norm=self.ln1)
            y1, own = self._mix(h1, v1, doc_ids=doc_ids)
            X = self.mhc1.write(X, y1, post1, mix1)
        if self.mlp is not None:
            pre2, post2, mix2 = self.mhc2.coeffs(X)
            h2_live = self.mhc2.read(X, pre2)
            h2 = self.res_input(2, [*shelves, h2_live], output_norm=self.ln2)
            y2 = self.mlp(h2)
            X = self.mhc2.write(X, y2, post2, mix2)
        return X, own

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
        if self.gdn2 is not None:
            outs.append(self.gdn2(h, doc_ids=doc_ids))
        y = outs[0]
        for o in outs[1:]:
            y = y + o
        return y, own

    def step(self, x, v1=None, *, doc_ids=None):
        if self.attn_res:
            raise NotImplementedError(
                "model.attn_res (block attention residuals): a block is walked by GPTExt._walk_res (BlockX.res_step), "
                "not BlockX.step"
            )
        if self.mhc:
            raise NotImplementedError(
                "model.mhc (DeepSeek mHC): a block is walked by GPTExt._walk_mhc (BlockX.mhc_step), "
                "not BlockX.step"
            )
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
        self.unet = bool(e.get("unet_skips"))
        if self.unet:
            self.skip_w = mx.ones((max(1, cfg.layers * self.loop // 2),))
        ar = e.get("attn_res") or {}
        self.attn_res = bool(ar)
        self.res_block = int(ar.get("block") or 0) if ar else 0
        self.res_per_stream = bool(ar.get("per_stream", False)) if ar else False
        self.res_express_lane = int(ar["express_lane"]) if (ar and ar.get("express_lane") is not None) else None
        mhc_cfg = e.get("mhc") or {}
        self.mhc = bool(mhc_cfg)
        self.mhc_streams = int(mhc_cfg.get("streams") or 4) if self.mhc else 0
        if self.attn_res:
            clash = [
                name
                for name, on in (
                    ("unet_skips", self.unet),
                    ("share", every > 1),
                    ("loop above 1", self.loop > 1),
                    ("norm_place other than pre", any(m.place != "pre" for m in self.layers)),
                )
                if on
            ]
            if clash:
                raise ValueError(f"model.attn_res cannot be combined with {', '.join(clash)}")
            if not 1 <= self.res_block <= cfg.layers:
                raise ValueError(f"model.attn_res.block ({self.res_block}) must be between 1 and the layers ({cfg.layers})")
            if self.res_per_stream and not self.mhc:
                raise ValueError("model.attn_res.per_stream requires model.mhc")
            if self.res_express_lane is not None:
                if not self.res_per_stream:
                    raise ValueError("model.attn_res.express_lane requires model.attn_res.per_stream: true")
                if not (0 <= self.res_express_lane < self.mhc_streams):
                    raise ValueError(
                        f"model.attn_res.express_lane ({self.res_express_lane}) must be in [0, {self.mhc_streams - 1}]"
                    )
            rf_shape = (self.mhc_streams, cfg.width) if self.res_per_stream else (cfg.width,)
            self.res_f = mx.zeros(rf_shape, dtype=mx.float32)
            self.res_f_norm = nn.RMSNorm(cfg.width)
        if self.mhc:
            clash = [
                name
                for name, on in (
                    ("unet_skips", self.unet),
                    ("share", every > 1),
                    ("loop above 1", self.loop > 1),
                    ("norm_place other than pre", any(m.place != "pre" for m in self.layers)),
                )
                if on
            ]
            if clash:
                raise ValueError(f"model.mhc cannot be combined with {', '.join(clash)}")
            if not 1 <= self.mhc_streams <= 8:
                raise ValueError(f"model.mhc.streams ({self.mhc_streams}) must be between 1 and 8")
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
        if self.mhc and self.attn_res:
            return self._walk_mhc_res(x, visit=visit, keep=keep, doc_ids=doc_ids)
        if self.attn_res:
            return self._walk_res(x, visit=visit, keep=keep, doc_ids=doc_ids)
        if self.mhc:
            return self._walk_mhc(x, visit=visit, keep=keep, doc_ids=doc_ids)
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

    def _walk_res(self, x, visit=None, keep=None, *, doc_ids=None):
        blocks = [x]
        partial = None
        v1 = None
        n = self.res_block
        for i, b in enumerate(self.stack()):
            if visit is not None:
                visit(
                    i,
                    b,
                    b.res_input(1, blocks + ([partial] if partial is not None else []))
                    if b.kind != "ffn_only"
                    else (partial if partial is not None else x),
                )
            partial, own = b.res_step(blocks, partial, v1, doc_ids=doc_ids)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if (i + 1) % n == 0:
                blocks.append(partial)
                partial = None
            if keep is not None:
                keep.append(res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else [])))
        return res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else []))

    def _walk_mhc(self, x, visit=None, keep=None, *, doc_ids=None):
        X = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], self.mhc_streams, x.shape[-1]))
        v1 = None
        for i, b in enumerate(self.stack()):
            if visit is not None:
                if b.kind != "ffn_only":
                    pre1, _, _ = b.mhc1.coeffs(X)
                    visit(i, b, b.mhc1.read(X, pre1))
                else:
                    visit(i, b, X.mean(axis=-2))
            X, own = b.mhc_step(X, v1, doc_ids=doc_ids)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if keep is not None:
                keep.append(X.mean(axis=-2))
        return X.mean(axis=-2)

    def _walk_mhc_res(self, x, visit=None, keep=None, *, doc_ids=None):
        X = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], self.mhc_streams, x.shape[-1]))
        shelves = [X] if self.res_per_stream else [x]
        v1 = None
        n = self.res_block
        stack = self.stack()
        for i, b in enumerate(stack):
            if visit is not None:
                if b.kind != "ffn_only":
                    if self.res_per_stream:
                        X_m1 = per_stream_res_mix(b.res1, b.res1_norm, [*shelves, X], express_lane=self.res_express_lane)
                        pre1, _, _ = b.mhc1.coeffs(X_m1)
                        visit(i, b, b.mhc1.read(X_m1, pre1))
                    else:
                        pre1, _, _ = b.mhc1.coeffs(X)
                        h1_live = b.mhc1.read(X, pre1)
                        visit(i, b, b.res_input(1, [*shelves, h1_live]))
                else:
                    visit(i, b, X.mean(axis=-2))
            X, own = b.mhc_res_step(X, shelves, v1, doc_ids=doc_ids)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            closed_shelf = (i + 1) % n == 0
            if closed_shelf:
                shelves.append(X if self.res_per_stream else X.mean(axis=-2))
            if keep is not None:
                if self.res_per_stream:
                    final_srcs = shelves if closed_shelf else [*shelves, X]
                    keep.append(
                        per_stream_res_mix(
                            self.res_f, self.res_f_norm, final_srcs, express_lane=self.res_express_lane
                        ).mean(axis=-2)
                    )
                else:
                    final_srcs = shelves if closed_shelf else [*shelves, X.mean(axis=-2)]
                    keep.append(res_mix(self.res_f, self.res_f_norm, final_srcs))
        if self.res_per_stream:
            final_srcs = shelves if (len(stack) % n == 0) else [*shelves, X]
            return per_stream_res_mix(
                self.res_f, self.res_f_norm, final_srcs, express_lane=self.res_express_lane
            ).mean(axis=-2)
        final_srcs = shelves if (len(stack) % n == 0) else [*shelves, X.mean(axis=-2)]
        return res_mix(self.res_f, self.res_f_norm, final_srcs)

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
            if b.gdn2 is not None:
                items += [
                    (b.gdn2.qkv, std),
                    (b.gdn2.b_proj, std),
                    (b.gdn2.w_proj, std),
                    (b.gdn2.a_proj, std),
                    (b.gdn2.z_proj, std),
                    (b.gdn2.out_proj, resid),
                ]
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
