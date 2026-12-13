"""The extended hull written out for a phone's chips: plain matmuls, fixed sizes, batch 1, no Python caches.

It takes a description (describe.py makes it from a built GPTExt) and the checkpoint's weights by their own names,
and builds its graphs over the one set of weights:

  window  tokens [1, T] -> logits [1, T, V]. Mamba's scan is one T x T weighting per head (C_t . B_s times the decay
          from s to t), the same sum gpt_torch_ext.ssd_torch makes in chunks. Its running total is a matmul with a
          triangle of ones, not a cumulative sum, which converters lower to a loop.
  decode  one token at slot `pos` against C saved slots (job 2 of the plan, 26 November). Attention reads the saved
          slots before `pos` and the token's own key beside them, so nothing the size of the cache is rebuilt; the
          new key and value are then written into their one slot. Mamba's state is its convolution tail and h.
          Two forms of the one sum:
            DecodeState  (Core AI) the saved state is the module's own buffers, changed in place, so the runtime
                         keeps it between calls: declared state, never copied in or out.
            DecodeSplit  (LiteRT) the saved state is inputs; the outputs are the new slot's key and value and the
                         new Mamba state, and the runner writes the slot. LiteRT-LM's split cache is this shape.
  prefill a prompt's next Q tokens at once against the same saved state (job 3): attention reads the saved slots
          and the block causally; Mamba is the window form with the carried-in state. A `count` input says how
          many of the Q are real; a padded token's Mamba step is zero, so it changes nothing. PrefillState and
          PrefillSplit are its two forms, as for decode, and the state is the same buffers by the same names.

The saved state follows Apple's coreai-models names and layout (primitives/macos/cache.py, 26 November), with a
batch of 1: keyCache and valueCache [attention layers, 1, kv_heads, C, head_dim]; convStates [Mamba layers, 1,
channels, d_conv - 1]; recurrentStates [Mamba layers, 1, heads, head_dim, d_state]. Its inputs are input_ids [1, 1]
and position_ids [1, 1], int32.

What it builds: pre-norm blocks of attention, Mamba-2, both in parallel, or a feed-forward only; RMSNorm or
LayerNorm; QK-norm; full rotary positions; shared key/value heads; SwiGLU, GeGLU, GELU or relu2; a tied head.
describe.py refuses everything else by name.

The mask is finite (-1e4), never -inf: palettisation and half precision both break on infinity. This file imports
torch and numpy only; it runs inside a converter's environment (backend/thorp/device/__init__.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e4
STATES = ("keyCache", "valueCache", "convStates", "recurrentStates")


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


def layer_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    m = x.mean(-1, keepdim=True)
    d = x - m
    return d * torch.rsqrt((d * d).mean(-1, keepdim=True) + eps) * w


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Softmax over the last axis, as exp(x - max) / sum, with the max taken as minus the minimum of -x (job 4,
    26 November). The same sum to the bit, but Core AI's GPU back end does not see the attention pattern in it:
    with torch.softmax (or a hand-written one using amax), matmul -> softmax -> matmul is fused into one attention
    operation that runs only on the GPU, and the rest of the graph follows it there. Written this way, the 7m's
    attention runs on the Neural Engine. The max is kept: in half precision exp overflows past 11."""
    e = torch.exp(x + (-x).amin(-1, keepdim=True))
    return e * torch.reciprocal(e.sum(-1, keepdim=True))


def contexts_of(desc: dict) -> list[int]:
    return sorted(int(c) for c in (desc.get("contexts") or [desc["context"]]))


class Hull(nn.Module):
    """desc: describe.describe()'s dict, with `window` (T) and `contexts` (the slot counts built) added.
    weights: name -> tensor."""

    cos: torch.Tensor
    sin: torch.Tensor
    tril: torch.Tensor
    triu: torch.Tensor

    def __init__(self, desc: dict, weights: dict[str, torch.Tensor]):
        super().__init__()
        self.desc = desc
        self.eps = float(desc["eps"])
        self.norm = desc["norm"]
        self.plan = desc["layers"]
        self.L = len(self.plan)
        self.T = int(desc["window"])
        self.Q = int(desc.get("block") or 64)
        self.contexts = contexts_of(desc)
        a, s = desc.get("attn"), desc.get("ssm")
        self.attn_layers = [i for i, b in enumerate(self.plan) if b["kind"] in ("attn", "parallel")]
        self.ssm_layers = [i for i, b in enumerate(self.plan) if b["kind"] in ("ssm", "parallel")]
        if a:
            self.H, self.KV, self.hd = int(a["heads"]), int(a["kv_heads"]), int(a["head_dim"])
            self.group = self.H // self.KV
            self.fused = bool(a["fused_qkv"])
            self.qk_norm = bool(a["qk_norm"])
            half = self.hd // 2
            inv = float(a["rope_base"]) ** (-torch.arange(half, dtype=torch.float32) * 2 / self.hd)
            ang = torch.arange(max(self.T, *self.contexts), dtype=torch.float32)[:, None] * inv[None, :]
            self.register_buffer("cos", ang.cos(), persistent=False)
            self.register_buffer("sin", ang.sin(), persistent=False)
            self._half = half
        if s:
            self.di, self.Hm, self.P = int(s["d_inner"]), int(s["heads"]), int(s["head_dim"])
            self.N, self.K = int(s["d_state"]), int(s["d_conv"])
        T = self.T
        self.register_buffer("tril", torch.tril(torch.ones(T, T)), persistent=False)
        self.register_buffer("triu", torch.triu(torch.ones(T, T)), persistent=False)  # [s, t] = 1 where s <= t
        for k, v in weights.items():
            self.register_buffer("w_" + k.replace(".", "_"), v.to(torch.float32), persistent=False)

    def p(self, name: str) -> torch.Tensor:
        return getattr(self, "w_" + name.replace(".", "_"))

    def nrm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return (rms if self.norm == "rmsnorm" else layer_norm)(x, self.p(name), self.eps)

    # ---------------------------------------------------------------- parts shared by every graph

    def rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : self._half], x[..., self._half :]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def qkv(self, i: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """q [1, H, T, hd]; k and v [1, KV, T, hd]."""
        T = h.shape[1]
        pre = f"layers.{i}.attn"
        if self.fused:
            q, k, v = torch.split(F.linear(h, self.p(f"{pre}.qkv.weight")), self.H * self.hd, dim=-1)
        else:
            q = F.linear(h, self.p(f"{pre}.q_proj.weight"))
            k = F.linear(h, self.p(f"{pre}.k_proj.weight"))
            v = F.linear(h, self.p(f"{pre}.v_proj.weight"))
        q = q.reshape(1, T, self.H, self.hd).transpose(1, 2)
        k = k.reshape(1, T, self.KV, self.hd).transpose(1, 2)
        v = v.reshape(1, T, self.KV, self.hd).transpose(1, 2)
        if self.qk_norm:
            q = rms(q, self.p(f"{pre}.q_norm.weight"), self.eps)
            k = rms(k, self.p(f"{pre}.k_norm.weight"), self.eps)
        return self.rope(q, cos, sin), self.rope(k, cos, sin), v

    def heads(self, x: torch.Tensor) -> torch.Tensor:
        """[..., KV, S, hd] -> [..., H, S, hd], each key/value head serving `group` query heads in turn."""
        if self.group == 1:
            return x
        *lead, KV, S, hd = x.shape
        return x.unsqueeze(-3).expand(*lead, KV, self.group, S, hd).reshape(*lead, KV * self.group, S, hd)

    def proj(self, i: int, y: torch.Tensor) -> torch.Tensor:
        y = y.transpose(1, 2).reshape(1, y.shape[2], self.H * self.hd)
        return F.linear(y, self.p(f"layers.{i}.attn.proj.weight"))

    def ssm_in(self, i: int, h: torch.Tensor):
        z, xbc, dt = torch.split(
            F.linear(h, self.p(f"layers.{i}.ssm.in_proj.weight")), [self.di, self.di + 2 * self.N, self.Hm], dim=-1
        )
        dt = F.softplus(dt + self.p(f"layers.{i}.ssm.dt_bias"))
        return z, xbc.transpose(1, 2), dt

    def conv(self, i: int, x: torch.Tensor) -> torch.Tensor:
        c = self.di + 2 * self.N
        w = self.p(f"layers.{i}.ssm.conv_w").reshape(c, 1, self.K)
        return F.silu(F.conv1d(x, w, self.p(f"layers.{i}.ssm.conv_b"), groups=c)).transpose(1, 2)

    def ssm_out(self, i: int, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        y = rms(y * F.silu(z), self.p(f"layers.{i}.ssm.norm.weight"), self.eps)
        return F.linear(y, self.p(f"layers.{i}.ssm.out_proj.weight"))

    def ffn(self, i: int, x: torch.Tensor) -> torch.Tensor:
        kind = self.plan[i]["ffn"]
        if kind == "none":
            return x
        h = self.nrm(x, f"layers.{i}.ln2.weight")
        pre = f"layers.{i}.mlp"
        up = F.linear(h, self.p(f"{pre}.up.weight"))
        if kind == "swiglu":
            a = F.silu(F.linear(h, self.p(f"{pre}.gate.weight"))) * up
        elif kind == "geglu":
            a = F.gelu(F.linear(h, self.p(f"{pre}.gate.weight")), approximate="tanh") * up
        elif kind == "relu2":
            a = F.relu(up).square()
        else:
            a = F.gelu(up, approximate="tanh")
        return x + F.linear(a, self.p(f"{pre}.down.weight"))

    def head(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.nrm(x, "ln_f.weight"), self.p("tok.weight"))

    # ---------------------------------------------------------------- the whole window at once

    def window(self, tokens: torch.Tensor) -> torch.Tensor:
        T = tokens.shape[1]
        tril, triu = self.tril[:T, :T], self.triu[:T, :T]
        bias = (1.0 - tril) * NEG
        x = F.embedding(tokens, self.p("tok.weight"))
        cos = sin = None
        if self.attn_layers:
            cos, sin = self.cos[:T], self.sin[:T]
        for i, b in enumerate(self.plan):
            kind = b["kind"]
            if kind != "ffn_only":
                h = self.nrm(x, f"layers.{i}.ln1.weight")
                y = 0.0
                if kind in ("attn", "parallel"):
                    assert cos is not None and sin is not None
                    q, k, v = self.qkv(i, h, cos, sin)
                    s = torch.matmul(q, self.heads(k).transpose(-1, -2)) * (self.hd**-0.5) + bias
                    y = y + self.proj(i, torch.matmul(softmax(s), self.heads(v)))
                if kind in ("ssm", "parallel"):
                    z, xbc, dt = self.ssm_in(i, h)
                    xbc = self.conv(i, F.pad(xbc, (self.K - 1, 0)))
                    xs, Bm, Cm = torch.split(xbc, [self.di, self.N, self.N], dim=-1)
                    A = -torch.exp(self.p(f"layers.{i}.ssm.A_log"))
                    cs = torch.matmul((dt * A).transpose(1, 2), triu)  # [1, Hm, T]: the running total of dt A
                    d = cs[..., :, None] - cs[..., None, :]  # the log decay from s (column) to t (row)
                    Lw = torch.exp(d * tril + bias) * tril
                    G = torch.matmul(Cm, Bm.transpose(1, 2))  # [1, T, T]: C_t . B_s
                    xs = xs.reshape(1, T, self.Hm, self.P)
                    X = (xs * dt[..., None]).transpose(1, 2)  # [1, Hm, T, P]
                    o = torch.matmul(G[:, None] * Lw, X).transpose(1, 2)
                    o = (o + xs * self.p(f"layers.{i}.ssm.D")[None, None, :, None]).reshape(1, T, self.di)
                    y = y + self.ssm_out(i, o, z)
                x = x + y
            x = self.ffn(i, x)
        return self.head(x)

    # ---------------------------------------------------------------- one token against C saved slots

    def state_shapes(self, C: int) -> dict[str, tuple[int, ...]]:
        """The saved state for C slots, in Apple's names and layout (batch 1)."""
        out: dict[str, tuple[int, ...]] = {}
        if self.attn_layers:
            out["keyCache"] = out["valueCache"] = (len(self.attn_layers), 1, self.KV, C, self.hd)
        if self.ssm_layers:
            out["convStates"] = (len(self.ssm_layers), 1, self.di + 2 * self.N, self.K - 1)
            out["recurrentStates"] = (len(self.ssm_layers), 1, self.Hm, self.P, self.N)
        return out

    def decode(self, input_ids: torch.Tensor, position_ids: torch.Tensor, st: dict[str, torch.Tensor]):
        """input_ids and position_ids [1, 1] int; st: the saved state (state_shapes), read, never written.
        Returns logits [1, V] and the new parts: keyNew and valueNew [attention layers, 1, KV, 1, hd], the new
        convStates and recurrentStates (whole: they are small)."""
        pos = position_ids[0]  # [1]
        x = F.embedding(input_ids, self.p("tok.weight"))
        C = 0
        cos = sin = bias = None
        scale = 0.0
        if self.attn_layers:
            C = st["keyCache"].shape[3]
            cos, sin = self.cos[pos], self.sin[pos]  # [1, half]
            slots = torch.arange(C, dtype=torch.float32)
            bias = (slots >= pos.to(torch.float32)).to(torch.float32) * NEG  # the slots before this token only
            scale = self.hd**-0.5
        new: dict[str, list[torch.Tensor]] = {"keyNew": [], "valueNew": [], "convStates": [], "recurrentStates": []}
        for i, b in enumerate(self.plan):
            kind = b["kind"]
            if kind != "ffn_only":
                h = self.nrm(x, f"layers.{i}.ln1.weight")
                y = 0.0
                if kind in ("attn", "parallel"):
                    assert cos is not None and sin is not None and bias is not None
                    j = self.attn_layers.index(i)
                    q, k, v = self.qkv(i, h, cos, sin)  # q [1, H, 1, hd]; k, v [1, KV, 1, hd]
                    # the query heads grouped under the key/value head they share, so the cache is read where it
                    # lies and never copied out to every query head (that copy was most of a token at 4,096 slots)
                    qg = q.reshape(1, self.KV, self.group, self.hd)
                    kc, vc = st["keyCache"][j], st["valueCache"][j]  # [1, KV, C, hd]
                    s_old = torch.matmul(qg, kc.transpose(-1, -2)) * scale + bias  # [1, KV, group, C]
                    s_new = torch.matmul(qg, k.transpose(-1, -2)) * scale  # [1, KV, group, 1]
                    pr = softmax(torch.cat([s_old, s_new], dim=-1))
                    o = torch.matmul(pr[..., :C], vc) + pr[..., C:] * v  # [1, KV, group, hd]
                    new["keyNew"].append(k)
                    new["valueNew"].append(v)
                    y = y + self.proj(i, o.reshape(1, self.H, 1, self.hd))
                if kind in ("ssm", "parallel"):
                    j = self.ssm_layers.index(i)
                    z, xbc, dt = self.ssm_in(i, h)  # xbc [1, channels, 1]
                    tail = torch.cat([st["convStates"][j], xbc], dim=-1)  # [1, channels, K]
                    xs, Bm, Cm = torch.split(self.conv(i, tail), [self.di, self.N, self.N], dim=-1)
                    dt = dt[0, 0]  # [Hm]
                    A = -torch.exp(self.p(f"layers.{i}.ssm.A_log"))
                    xs = xs.reshape(self.Hm, self.P)
                    hs = (st["recurrentStates"][j][0] * torch.exp(dt * A)[:, None, None]
                          + (dt[:, None] * xs)[..., None] * Bm[0, 0][None, None, :])
                    o = (hs * Cm[0, 0][None, None, :]).sum(-1) + xs * self.p(f"layers.{i}.ssm.D")[:, None]
                    new["convStates"].append(tail[:, :, 1:])
                    new["recurrentStates"].append(hs[None])
                    # Job 4: the gate and the norm applied while o is still [Hm, P], and only then a row. Reshaping o
                    # first, then gating or norming, is the reshape the Neural Engine compiler refused ("The
                    # strides of the Reshape is not valid"). The norm sums one axis at a time: a mean over both at
                    # once crashed Core AI's CPU back end.
                    g = o * F.silu(z).reshape(self.Hm, self.P)
                    ms = (g * g).sum(-1, keepdim=True).sum(0, keepdim=True) / self.di  # [1, 1]: one axis at a time
                    g = (g * torch.rsqrt(ms + self.eps)
                         * self.p(f"layers.{i}.ssm.norm.weight").reshape(self.Hm, self.P))
                    y = y + F.linear(g.reshape(1, 1, self.di), self.p(f"layers.{i}.ssm.out_proj.weight"))
                x = x + y
            x = self.ffn(i, x)
        return self.head(x)[:, 0], {k: torch.stack(v) for k, v in new.items() if v}

    # ---------------------------------------------------------------- a block of Q tokens against C saved slots

    def prefill(self, input_ids: torch.Tensor, position_ids: torch.Tensor, count: torch.Tensor,
                st: dict[str, torch.Tensor]):
        """A prompt's next Q tokens at once (job 3): input_ids [1, Q] (right-padded), position_ids [1, 1] the first
        token's slot, count [1, 1] how many of the Q are real. st: the saved state, read, never written.

        Attention reads the saved slots before the block and the block's own keys, causally. Mamba is the window
        form with the carried-in state h0 added (C_t . h0 decayed to t) and the state carried out; a padded token's
        step size is zero, so it leaves the state as it found it. Returns the last real token's logits [1, V] and the
        new parts: keyNew and valueNew [attention layers, 1, KV, Q, hd] (the padded columns are the runner's to drop),
        the new convStates and recurrentStates."""
        Q = input_ids.shape[1]
        pos0 = position_ids[0, 0]
        n = count[0, 0]
        idx = torch.arange(Q)
        valid = (idx < n).to(torch.float32)  # [Q]
        tril = self.tril[:Q, :Q] if Q <= self.T else torch.tril(torch.ones(Q, Q))
        triu = self.triu[:Q, :Q] if Q <= self.T else torch.triu(torch.ones(Q, Q))
        bias_q = (1.0 - tril) * NEG
        x = F.embedding(input_ids, self.p("tok.weight"))
        C = 0
        cos = sin = bias_c = bias_b = None
        scale = 0.0
        if self.attn_layers:
            C = st["keyCache"].shape[3]
            pos = torch.clamp(pos0 + idx, max=self.cos.shape[0] - 1)  # a padded token past the table reads its end
            cos, sin = self.cos[pos], self.sin[pos]  # [Q, half]
            slots = torch.arange(C, dtype=torch.float32)
            bias_c = (slots >= pos0.to(torch.float32)).to(torch.float32) * NEG  # the slots before the block
            bias_b = bias_q.repeat(self.group, 1)  # [group x Q, Q]: each query head's rows in turn
            scale = self.hd**-0.5
        new: dict[str, list[torch.Tensor]] = {"keyNew": [], "valueNew": [], "convStates": [], "recurrentStates": []}
        for i, b in enumerate(self.plan):
            kind = b["kind"]
            if kind != "ffn_only":
                h = self.nrm(x, f"layers.{i}.ln1.weight")
                y = 0.0
                if kind in ("attn", "parallel"):
                    assert cos is not None and sin is not None and bias_c is not None and bias_b is not None
                    j = self.attn_layers.index(i)
                    q, k, v = self.qkv(i, h, cos, sin)  # q [1, H, Q, hd]; k, v [1, KV, Q, hd]
                    qg = q.reshape(1, self.KV, self.group * Q, self.hd)  # head h = kv h // group, row = g x Q + t
                    kc, vc = st["keyCache"][j], st["valueCache"][j]  # [1, KV, C, hd]
                    s_old = torch.matmul(qg, kc.transpose(-1, -2)) * scale + bias_c  # [1, KV, gQ, C]
                    s_blk = torch.matmul(qg, k.transpose(-1, -2)) * scale + bias_b  # [1, KV, gQ, Q]
                    pr = softmax(torch.cat([s_old, s_blk], dim=-1))
                    o = torch.matmul(pr[..., :C], vc) + torch.matmul(pr[..., C:], v)  # [1, KV, gQ, hd]
                    new["keyNew"].append(k)
                    new["valueNew"].append(v)
                    y = y + self.proj(i, o.reshape(1, self.H, Q, self.hd))
                if kind in ("ssm", "parallel"):
                    j = self.ssm_layers.index(i)
                    z, xbc, dt = self.ssm_in(i, h)  # xbc [1, ch, Q]; dt [1, Q, Hm]
                    dt = dt * valid[None, :, None]
                    tail = torch.cat([st["convStates"][j], xbc], dim=-1)  # [1, ch, K - 1 + Q]
                    xs, Bm, Cm = torch.split(self.conv(i, tail), [self.di, self.N, self.N], dim=-1)  # [1, Q, .]
                    A = -torch.exp(self.p(f"layers.{i}.ssm.A_log"))
                    cs = torch.matmul((dt * A).transpose(1, 2), triu)  # [1, Hm, Q]: the running total of dt A
                    d = cs[..., :, None] - cs[..., None, :]
                    Lw = torch.exp(d * tril + bias_q) * tril
                    G = torch.matmul(Cm, Bm.transpose(1, 2))  # [1, Q, Q]
                    xs = xs.reshape(1, Q, self.Hm, self.P)
                    X = (xs * dt[..., None]).transpose(1, 2)  # [1, Hm, Q, P]
                    o = torch.matmul(G[:, None] * Lw, X)  # [1, Hm, Q, P]: the block's own inputs
                    h0 = st["recurrentStates"][j]  # [1, Hm, P, N]
                    o = o + torch.exp(cs)[..., None] * torch.matmul(Cm[:, None], h0.transpose(-1, -2))  # + C_t . h0
                    o = o.transpose(1, 2) + xs * self.p(f"layers.{i}.ssm.D")[None, None, :, None]
                    w = torch.exp(cs[..., -1:] - cs)  # [1, Hm, Q]: each input's decay to the block's end
                    hs = torch.exp(cs[..., -1])[..., None, None] * h0 + torch.matmul((X * w[..., None]).transpose(-1, -2), Bm[:, None])
                    keep = n + torch.arange(self.K - 1)  # the conv's last K - 1 real columns
                    new["convStates"].append(torch.index_select(tail, 2, keep))
                    new["recurrentStates"].append(hs)
                    y = y + self.ssm_out(i, o.reshape(1, Q, self.di), z)
                x = x + y
            x = self.ffn(i, x)
        last = torch.index_select(x, 1, (n - 1).reshape(1))  # [1, 1, W]: the last real token
        return self.head(last)[:, 0], {k: torch.stack(v) for k, v in new.items() if v}


# ---------------------------------------------------------------- LiteRT-LM's own shape (job 6, 26 November)
#
# Google's Android runner (LiteRT-LM) drives a model through signatures named prefill_<L> and decode, with inputs
# tokens [1, L] int32, input_pos [L] int32 and an additive mask [1, 1, L, C] it builds itself, and one state tensor
# per layer under its own names, read and handed back under the same names (litert-torch's export_hf, read 26 Nov):
#   kv_cache_k_<i>, kv_cache_v_<i>   an attention layer's keys and values [1, KV, C, hd], the slot axis 2
#   kv_cache_c_<i>, kv_cache_r_<i>   a linear-attention layer's conv and recurrent state (our Mamba)
# A padded prompt position carries the pad token (0): it writes no slot and its Mamba step is zero. The new keys
# are written into the cache first, then attention reads the whole cache under the runtime's mask.

PAD = 0


def lm_state_shapes(hull: Hull, C: int) -> dict[str, tuple[int, ...]]:
    out: dict[str, tuple[int, ...]] = {}
    for i, b in enumerate(hull.plan):
        if b["kind"] in ("attn", "parallel"):
            out[f"kv_cache_k_{i}"] = out[f"kv_cache_v_{i}"] = (1, hull.KV, C, hull.hd)
        if b["kind"] in ("ssm", "parallel"):
            out[f"kv_cache_c_{i}"] = (1, hull.di + 2 * hull.N, hull.K - 1)
            out[f"kv_cache_r_{i}"] = (1, hull.Hm, hull.P, hull.N)
    return out


def lm_step(hull: Hull, tokens: torch.Tensor, input_pos: torch.Tensor, mask: torch.Tensor,
            st: dict[str, torch.Tensor], logits: bool = True):
    """L tokens (L = 1 for decode) against the saved state, LiteRT-LM's way. Returns the logits [1, L, V] (or None)
    and the new state under the same names."""
    L = tokens.shape[1]
    valid = (tokens[0] != PAD).to(torch.float32)  # [L]
    tril = torch.tril(torch.ones(L, L))
    triu = torch.triu(torch.ones(L, L))
    bias_q = (1.0 - tril) * NEG
    x = F.embedding(tokens, hull.p("tok.weight"))
    new: dict[str, torch.Tensor] = {}
    cos = sin = hot = keep = m = None
    scale = 0.0
    if hull.attn_layers:
        C = next(v for k, v in st.items() if k.startswith("kv_cache_k_")).shape[2]
        pos = torch.clamp(input_pos.to(torch.int64), 0, hull.cos.shape[0] - 1)
        cos, sin = hull.cos[pos], hull.sin[pos]  # [L, half]
        hot = (torch.arange(C)[:, None] == pos[None, :]).to(torch.float32) * valid[None, :]  # [C, L]
        keep = 1.0 - hot.sum(-1)  # [C]
        m = mask.repeat(1, 1, hull.group, 1)  # [1, 1, group x L, C]: each query head's rows in turn
        scale = hull.hd**-0.5
    for i, b in enumerate(hull.plan):
        kind = b["kind"]
        if kind != "ffn_only":
            h = hull.nrm(x, f"layers.{i}.ln1.weight")
            y = 0.0
            if kind in ("attn", "parallel"):
                assert cos is not None and sin is not None and hot is not None and keep is not None and m is not None
                q, k, v = hull.qkv(i, h, cos, sin)  # q [1, H, L, hd]; k, v [1, KV, L, hd]
                kc = st[f"kv_cache_k_{i}"] * keep[None, None, :, None] + torch.matmul(hot, k)
                vc = st[f"kv_cache_v_{i}"] * keep[None, None, :, None] + torch.matmul(hot, v)
                new[f"kv_cache_k_{i}"], new[f"kv_cache_v_{i}"] = kc, vc
                qg = q.reshape(1, hull.KV, hull.group * L, hull.hd)
                pr = softmax(torch.matmul(qg, kc.transpose(-1, -2)) * scale + m)
                o = torch.matmul(pr, vc)  # [1, KV, group x L, hd]
                y = y + hull.proj(i, o.reshape(1, hull.H, L, hull.hd))
            if kind in ("ssm", "parallel"):
                z, xbc, dt = hull.ssm_in(i, h)  # xbc [1, ch, L]; dt [1, L, Hm]
                dt = dt * valid[None, :, None]
                n = valid.sum().to(torch.int64)
                tail = torch.cat([st[f"kv_cache_c_{i}"], xbc], dim=-1)  # [1, ch, K - 1 + L]
                xs, Bm, Cm = torch.split(hull.conv(i, tail), [hull.di, hull.N, hull.N], dim=-1)
                A = -torch.exp(hull.p(f"layers.{i}.ssm.A_log"))
                cs = torch.matmul((dt * A).transpose(1, 2), triu)  # [1, Hm, L]
                d = cs[..., :, None] - cs[..., None, :]
                Lw = torch.exp(d * tril + bias_q) * tril
                G = torch.matmul(Cm, Bm.transpose(1, 2))
                xs = xs.reshape(1, L, hull.Hm, hull.P)
                X = (xs * dt[..., None]).transpose(1, 2)  # [1, Hm, L, P]
                h0 = st[f"kv_cache_r_{i}"]  # [1, Hm, P, N]
                o = torch.matmul(G[:, None] * Lw, X)
                o = o + torch.exp(cs)[..., None] * torch.matmul(Cm[:, None], h0.transpose(-1, -2))
                o = o.transpose(1, 2) + xs * hull.p(f"layers.{i}.ssm.D")[None, None, :, None]
                w = torch.exp(cs[..., -1:] - cs)
                new[f"kv_cache_r_{i}"] = (torch.exp(cs[..., -1])[..., None, None] * h0
                                          + torch.matmul((X * w[..., None]).transpose(-1, -2), Bm[:, None]))
                new[f"kv_cache_c_{i}"] = torch.index_select(tail, 2, n + torch.arange(hull.K - 1))
                y = y + hull.ssm_out(i, o.reshape(1, L, hull.di), z)
            x = x + y
        x = hull.ffn(i, x)
    return (hull.head(x) if logits else None), new


class LMGraph(nn.Module):
    """One LiteRT-LM signature: decode (L = 1, with logits) or prefill_<L> (state only: the runtime samples from
    decode). Inputs and outputs carry the runtime's names."""

    def __init__(self, hull: Hull, C: int, L: int, logits: bool):
        super().__init__()
        self.hull, self.C, self.L, self.logits = hull, C, L, logits
        self.names = list(lm_state_shapes(hull, C))

    def forward(self, tokens, input_pos, mask, **st):
        out, new = lm_step(self.hull, tokens, input_pos, mask, st, self.logits)
        return {**({"logits": out} if self.logits else {}), **{k: new[k] for k in self.names}}

    def samples(self) -> dict[str, torch.Tensor]:
        return {"tokens": torch.ones((1, self.L), dtype=torch.int32),
                "input_pos": torch.arange(self.L, dtype=torch.int32),
                "mask": torch.zeros((1, 1, self.L, self.C)),
                **{k: torch.zeros(s) for k, s in lm_state_shapes(self.hull, self.C).items()}}


def lm_mask(pos: list[int], C: int) -> torch.Tensor:
    """The additive mask the runtime builds: a query at slot p sees slots 0 .. p."""
    m = torch.full((1, 1, len(pos), C), NEG)
    for r, p in enumerate(pos):
        m[0, 0, r, : p + 1] = 0.0
    return m


class Window(nn.Module):
    def __init__(self, hull: Hull):
        super().__init__()
        self.hull = hull

    def forward(self, tokens):
        return self.hull.window(tokens)


class _Stateful(nn.Module):
    """The saved state as this module's buffers, changed in place: the converter declares every mutated buffer a
    state, and the runtime keeps it between calls. Prefill and decode make the same buffers under the same names,
    so a runner hands one set of state to both."""

    keyCache: torch.Tensor
    valueCache: torch.Tensor
    convStates: torch.Tensor
    recurrentStates: torch.Tensor

    def __init__(self, hull: Hull, C: int):
        super().__init__()
        self.hull, self.C = hull, C
        self.names = list(hull.state_shapes(C))
        for k, shape in hull.state_shapes(C).items():
            self.register_buffer(k, torch.zeros(shape))


class PrefillState(_Stateful):
    """Core AI's prefill graph: the block's Q columns into slots position_ids .. + Q - 1 by one index_copy. The
    padded columns land in slots past the conversation, which every read masks and the next tokens overwrite. The
    runner keeps position_ids + Q <= C, sending a last block that would not fit one token at a time instead.

    Job 4: job 3's write sent the padded columns to the last slot with torch.where, and a slice update at a
    position read from the input does as badly: either keeps the whole graph off the Neural Engine. Plain indices
    (the first slot plus 0 .. Q - 1) do not."""

    def forward(self, input_ids, position_ids, count):
        st = {k: getattr(self, k) for k in self.names}
        logits, new = self.hull.prefill(input_ids, position_ids, count, st)
        if "keyCache" in st:
            at = position_ids[0, 0].to(torch.int64) + torch.arange(input_ids.shape[1])
            self.keyCache.index_copy_(3, at, new["keyNew"])
            self.valueCache.index_copy_(3, at, new["valueNew"])
        if "convStates" in st:
            self.convStates.copy_(new["convStates"])
            self.recurrentStates.copy_(new["recurrentStates"])
        return logits


class DecodeState(_Stateful):
    """Core AI's decode graph: the new key and value go into slot `position_ids` by one index_copy along the slot
    axis, for every layer at once."""

    def forward(self, input_ids, position_ids):
        st = {k: getattr(self, k) for k in self.names}
        logits, new = self.hull.decode(input_ids, position_ids, st)
        if "keyCache" in st:
            pos = position_ids[0].to(torch.int64)
            self.keyCache.index_copy_(3, pos, new["keyNew"])
            self.valueCache.index_copy_(3, pos, new["valueNew"])
        if "convStates" in st:
            self.convStates.copy_(new["convStates"])
            self.recurrentStates.copy_(new["recurrentStates"])
        return logits


# LiteRT's decode graph, the state as inputs, one class for each set of states a hull can have: a converter names a
# graph's inputs after forward()'s arguments, and *args would give them positional names.
class _Split(nn.Module):
    def __init__(self, hull: Hull, C: int):
        super().__init__()
        self.hull, self.C = hull, C

    def run(self, input_ids, position_ids, st):
        logits, new = self.hull.decode(input_ids, position_ids, st)
        return (logits, *(new[k] for k in split_outputs(self.hull)[1:]))


class SplitBoth(_Split):
    def forward(self, input_ids, position_ids, keyCache, valueCache, convStates, recurrentStates):  # noqa: N803
        return self.run(input_ids, position_ids, {"keyCache": keyCache, "valueCache": valueCache,
                                                  "convStates": convStates, "recurrentStates": recurrentStates})


class SplitAttn(_Split):
    def forward(self, input_ids, position_ids, keyCache, valueCache):  # noqa: N803
        return self.run(input_ids, position_ids, {"keyCache": keyCache, "valueCache": valueCache})


class SplitSSM(_Split):
    def forward(self, input_ids, position_ids, convStates, recurrentStates):  # noqa: N803
        return self.run(input_ids, position_ids, {"convStates": convStates, "recurrentStates": recurrentStates})


def DecodeSplit(hull: Hull, C: int) -> nn.Module:  # noqa: N802 (a factory standing where a class was)
    st = tuple(hull.state_shapes(C))
    return {STATES: SplitBoth, STATES[:2]: SplitAttn, STATES[2:]: SplitSSM}[st](hull, C)


class _PrefillSplit(nn.Module):
    def __init__(self, hull: Hull, C: int):
        super().__init__()
        self.hull, self.C = hull, C

    def run(self, input_ids, position_ids, count, st):
        logits, new = self.hull.prefill(input_ids, position_ids, count, st)
        return (logits, *(new[k] for k in split_outputs(self.hull)[1:]))


class PrefillBoth(_PrefillSplit):
    def forward(self, input_ids, position_ids, count, keyCache, valueCache, convStates, recurrentStates):  # noqa: N803
        return self.run(input_ids, position_ids, count, {"keyCache": keyCache, "valueCache": valueCache,
                                                         "convStates": convStates, "recurrentStates": recurrentStates})


class PrefillAttn(_PrefillSplit):
    def forward(self, input_ids, position_ids, count, keyCache, valueCache):  # noqa: N803
        return self.run(input_ids, position_ids, count, {"keyCache": keyCache, "valueCache": valueCache})


class PrefillSSM(_PrefillSplit):
    def forward(self, input_ids, position_ids, count, convStates, recurrentStates):  # noqa: N803
        return self.run(input_ids, position_ids, count, {"convStates": convStates, "recurrentStates": recurrentStates})


def PrefillSplit(hull: Hull, C: int) -> nn.Module:  # noqa: N802
    """LiteRT's prefill graph: the state as inputs; the outputs are as the decode's, with Q columns of keys and
    values where the decode has one."""
    st = tuple(hull.state_shapes(C))
    return {STATES: PrefillBoth, STATES[:2]: PrefillAttn, STATES[2:]: PrefillSSM}[st](hull, C)


def split_outputs(hull: Hull) -> list[str]:
    """LiteRT's decode outputs, in order."""
    out = ["logits"]
    if hull.attn_layers:
        out += ["keyNew", "valueNew"]
    if hull.ssm_layers:
        out += ["convStates", "recurrentStates"]
    return out


def decode_inputs(input_id: int, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([[input_id]], dtype=torch.int32), torch.tensor([[pos]], dtype=torch.int32)


def write(st: dict, new: dict, pos: int) -> None:
    """The runner's half of the split cache: the new key and value into slot `pos`, the Mamba state replaced.
    Works on numpy arrays and torch tensors alike."""
    if "keyNew" in new:
        st["keyCache"][:, :, :, pos : pos + 1] = new["keyNew"]
        st["valueCache"][:, :, :, pos : pos + 1] = new["valueNew"]
    if "convStates" in new:
        st["convStates"][...] = new["convStates"]
        st["recurrentStates"][...] = new["recurrentStates"]


def write_block(st: dict, new: dict, pos0: int, n: int) -> None:
    """The runner's half of a split prefill: the block's n real keys and values into slots pos0 .. pos0 + n - 1."""
    if "keyNew" in new:
        st["keyCache"][:, :, :, pos0 : pos0 + n] = new["keyNew"][:, :, :, :n]
        st["valueCache"][:, :, :, pos0 : pos0 + n] = new["valueNew"][:, :, :, :n]
    if "convStates" in new:
        st["convStates"][...] = new["convStates"]
        st["recurrentStates"][...] = new["recurrentStates"]


def prefill_inputs(ids: list[int], pos0: int, Q: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A block's inputs: up to Q ids right-padded with 0, the first slot, and how many are real."""
    block = torch.zeros((1, Q), dtype=torch.int32)
    block[0, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return block, torch.tensor([[pos0]], dtype=torch.int32), torch.tensor([[len(ids)]], dtype=torch.int32)


def window_name() -> str:
    return "window"


def decode_name(C: int) -> str:
    return f"decode_{C}"


def prefill_name(C: int) -> str:
    return f"prefill_{C}"


def load_weights(path: str) -> dict[str, torch.Tensor]:
    """A checkpoint's model.safetensors, as float32 tensors (safetensors is a dependency of both converters)."""
    from safetensors.numpy import load_file

    return {k: torch.from_numpy(v.astype("float32")) for k, v in load_file(path).items() if v.ndim}


def step_through(hull: Hull, ids: list[int], C: int | None = None) -> torch.Tensor:
    """Every row of logits the decode sum gives, one token at a time, with the runner's slot writes, in PyTorch:
    [len(ids), V]."""
    C = C or hull.contexts[-1]
    st = {k: torch.zeros(s) for k, s in hull.state_shapes(C).items()}
    rows = []
    for p, t in enumerate(ids):
        logits, new = hull.decode(*decode_inputs(t, p), st)
        write(st, new, p)
        rows.append(logits[0])
    return torch.stack(rows)
