"""Self-contained Hugging Face Transformers implementation of Nothing Up's Ned Kelly hybrid Attention + Mamba-2 model.

Compatible with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and `.generate()` with native
hybrid KV + Mamba-2 state caching. Weight names match Thorp's native `model.safetensors` layout directly so no
weight transposition or renaming is required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_ned_kelly import NedKellyConfig


@dataclass
class _LayerState:
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    ssm_state: torch.Tensor | None = None


class NedKellyCache:
    """Lightweight hybrid KV + Mamba-2 recurrent cache for autoregressive `.generate()`."""

    def __init__(self, num_layers: int) -> None:
        self.layers: list[_LayerState] = [_LayerState() for _ in range(num_layers)]
        self._seen_tokens: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        st = self.layers[layer_idx]
        if st.k is not None:
            return int(st.k.shape[2])
        return self._seen_tokens

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def __len__(self) -> int:
        return len(self.layers)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _RoPE(nn.Module):
    def __init__(self, dims: int, base: float = 10000.0) -> None:
        super().__init__()
        self.dims = dims
        self.base = float(base)

    def forward(self, x: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        T, half = x.shape[-2], self.dims // 2
        inv = self.base ** (-torch.arange(half, dtype=torch.float32, device=x.device) * 2.0 / self.dims)
        if position_ids is not None:
            ang = position_ids.float().unsqueeze(-1) * inv[None, None, :]
            cos = ang.cos().to(x.dtype).unsqueeze(1)
            sin = ang.sin().to(x.dtype).unsqueeze(1)
        else:
            pos = torch.arange(offset, offset + T, dtype=torch.float32, device=x.device)
            ang = pos[:, None] * inv[None, :]
            cos = ang.cos().to(x.dtype)
            sin = ang.sin().to(x.dtype)
        a, b = x[..., :half], x[..., half : self.dims]
        rot = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
        return rot if self.dims == x.shape[-1] else torch.cat([rot, x[..., self.dims :]], dim=-1)


class _Attention(nn.Module):
    def __init__(self, cfg: NedKellyConfig) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        hd = self.head_dim
        if self.kv_heads == self.heads:
            self.qkv = nn.Linear(cfg.hidden_size, 3 * self.heads * hd, bias=False)
        else:
            self.q_proj = nn.Linear(cfg.hidden_size, self.heads * hd, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * hd, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * hd, bias=False)
        self.proj = nn.Linear(self.heads * hd, cfg.hidden_size, bias=False)
        self.rope = _RoPE(hd, base=cfg.rope_theta)
        if cfg.qk_norm:
            self.q_norm = _RMSNorm(hd, eps=cfg.rms_norm_eps)
            self.k_norm = _RMSNorm(hd, eps=cfg.rms_norm_eps)
        self.scale = hd**-0.5

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: _LayerState | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, KV, hd = self.heads, self.kv_heads, self.head_dim
        if KV == H:
            q, k, v = torch.split(self.qkv(x), H * hd, dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(B, T, H, hd).transpose(1, 2)
        k = k.reshape(B, T, KV, hd).transpose(1, 2)
        v = v.reshape(B, T, KV, hd).transpose(1, 2)
        if hasattr(self, "q_norm"):
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = self.rope(q, offset=offset, position_ids=position_ids)
        k = self.rope(k, offset=offset, position_ids=position_ids)
        if state is not None:
            if state.k is not None and state.v is not None:
                k = torch.cat([state.k, k], dim=2)
                v = torch.cat([state.v, v], dim=2)
            state.k, state.v = k, v
        use_gqa = KV != H
        is_causal = attn_mask is None and (T > 1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=self.scale, enable_gqa=use_gqa
        )
        return self.proj(y.transpose(1, 2).reshape(B, T, H * hd))


def _segsum(x: torch.Tensor) -> torch.Tensor:
    T = x.shape[-1]
    c = torch.cumsum(x, dim=-1)
    d = c[..., :, None] - c[..., None, :]
    return torch.where(
        torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)),
        d,
        torch.full_like(d, -float("inf")),
    )


def _ssd_chunked(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    Bm: torch.Tensor,
    Cm: torch.Tensor,
    D: torch.Tensor,
    chunk: int,
) -> torch.Tensor:
    B, T, H, P = x.shape
    N = Bm.shape[-1]
    C = min(chunk, T)
    pad = (C - T % C) % C
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        Bm = F.pad(Bm, (0, 0, 0, pad))
        Cm = F.pad(Cm, (0, 0, 0, pad))
    K = (T + pad) // C
    x_f = x.float().reshape(B, K, C, H, P)
    dt_f = dt.float().reshape(B, K, C, H)
    Bm_f = Bm.float().reshape(B, K, C, N)
    Cm_f = Cm.float().reshape(B, K, C, N)
    dA = dt_f * A.float()[None, None, None, :]
    dA_h = dA.permute(0, 1, 3, 2)  # (B, K, H, C)
    L = torch.exp(_segsum(dA_h))
    x_dt = x_f * dt_f[..., None]
    # Intra-chunk output
    cb = torch.einsum("bkcn,bksn->bkcs", Cm_f, Bm_f)  # (B, K, C, C)
    y_intra = torch.einsum("bkcs,bkhcs,bkshp->bkchp", cb, L, x_dt)
    # Chunk states
    dA_cs = torch.cumsum(dA_h, dim=-1)
    decay_end = torch.exp(dA_cs[..., -1:] - dA_cs)  # (B, K, H, C)
    states = torch.einsum("bkhc,bkchp,bkcn->bkhpn", decay_end, x_dt, Bm_f)
    # Inter-chunk recurrence
    chunk_decay = torch.exp(dA_cs[..., -1])  # (B, K, H)
    h = torch.zeros((B, H, P, N), dtype=torch.float32, device=x.device)
    prev_states = []
    for k_idx in range(K):
        prev_states.append(h)
        h = h * chunk_decay[:, k_idx, :, None, None] + states[:, k_idx]
    prev_s = torch.stack(prev_states, dim=1)  # (B, K, H, P, N)
    decay_start = torch.exp(dA_cs)  # (B, K, H, C)
    y_inter = torch.einsum("bkcn,bkhc,bkhpn->bkchp", Cm_f, decay_start, prev_s)
    y = (y_intra + y_inter + x_f * D.float()[None, None, None, :, None]).reshape(B, T + pad, H, P)
    return y[:, :T]


class _Mamba2(nn.Module):
    def __init__(self, cfg: NedKellyConfig) -> None:
        super().__init__()
        W = cfg.hidden_size
        self.d_inner = cfg.mamba_d_inner
        self.H = cfg.mamba_heads
        self.P = cfg.mamba_head_dim
        self.N = cfg.mamba_d_state
        self.K = cfg.mamba_d_conv
        self.chunk = cfg.mamba_chunk_size
        conv_dim = self.d_inner + 2 * self.N
        self.in_proj = nn.Linear(W, 2 * self.d_inner + 2 * self.N + self.H, bias=False)
        self.conv_w = nn.Parameter(torch.empty(conv_dim, self.K, 1))
        self.conv_b = nn.Parameter(torch.zeros(conv_dim))
        self.A_log = nn.Parameter(torch.zeros(self.H))
        self.dt_bias = nn.Parameter(torch.zeros(self.H))
        self.D = nn.Parameter(torch.ones(self.H))
        self.norm = _RMSNorm(self.d_inner, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.d_inner, W, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: _LayerState | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        if valid_mask is not None:
            vm = valid_mask.to(dtype=x.dtype, device=x.device).reshape(B, T, 1)
            x = x * vm
        di, N, K = self.d_inner, self.N, self.K
        conv_dim = di + 2 * N
        z, xbc, dt = torch.split(self.in_proj(x), [di, conv_dim, self.H], dim=-1)
        if valid_mask is not None:
            vm = valid_mask.to(dtype=x.dtype, device=x.device).reshape(B, T, 1)
            xbc = xbc * vm
        if state is None:
            conv_in = F.pad(xbc.transpose(1, 2), (K - 1, 0))
            xbc = F.silu(F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2))
            if valid_mask is not None:
                xbc = xbc * valid_mask.to(dtype=xbc.dtype, device=xbc.device).reshape(B, T, 1)
            xs, Bm, Cm = torch.split(xbc, [di, N, N], dim=-1)
            dt_f = F.softplus(dt.float() + self.dt_bias)
            if valid_mask is not None:
                dt_f = dt_f * valid_mask.to(dtype=dt_f.dtype, device=dt_f.device).reshape(B, T, 1)
            A = -torch.exp(self.A_log)
            y = _ssd_chunked(xs.reshape(B, T, self.H, self.P), dt_f, A, Bm, Cm, self.D, self.chunk).reshape(B, T, di)
            return self.out_proj(self.norm(y.to(x.dtype) * F.silu(z)))

        # Cached incremental prefill / 1-token step
        if state.conv_state is None:
            conv_in = F.pad(xbc.transpose(1, 2), (K - 1, 0))
        else:
            conv_in = torch.cat([state.conv_state, xbc.transpose(1, 2)], dim=-1)
        state.conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
        xbc = F.silu(F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2))
        xs, Bm, Cm = torch.split(xbc, [di, N, N], dim=-1)
        xs_f = xs.reshape(B, T, self.H, self.P).float()
        Bm_f, Cm_f = Bm.float(), Cm.float()
        dt_f = F.softplus(dt.float() + self.dt_bias)
        A = -torch.exp(self.A_log.float())
        h = state.ssm_state
        if h is None:
            h = torch.zeros((B, self.H, self.P, N), dtype=torch.float32, device=x.device)
        outs = []
        vm_bt = valid_mask.to(dtype=torch.bool, device=x.device) if valid_mask is not None else None
        for t in range(T):
            decay = torch.exp(dt_f[:, t] * A[None])[..., None, None]
            h_new = h * decay + (dt_f[:, t][..., None, None] * xs_f[:, t][..., None]) * Bm_f[:, t][:, None, None, :]
            if vm_bt is not None:
                h = torch.where(vm_bt[:, t][:, None, None, None], h_new, h)
            else:
                h = h_new
            outs.append((h * Cm_f[:, t][:, None, None, :]).sum(-1) + xs_f[:, t] * self.D.float()[None, :, None])
        state.ssm_state = h
        y = torch.stack(outs, dim=1).reshape(B, T, di)
        return self.out_proj(self.norm(y.to(x.dtype) * F.silu(z)))


class _SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _Block(nn.Module):
    def __init__(self, cfg: NedKellyConfig) -> None:
        super().__init__()
        self.ln1 = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = _Attention(cfg) if cfg.mixer in ("parallel", "attention") else None
        self.ssm = _Mamba2(cfg) if cfg.mixer in ("parallel", "mamba2") else None
        self.ln2 = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: _LayerState | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        mixed = torch.zeros_like(h)
        if self.attn is not None:
            mixed = mixed + self.attn(h, state=state, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
        if self.ssm is not None:
            mixed = mixed + self.ssm(h, state=state, valid_mask=valid_mask)
        x = x + mixed
        return x + self.mlp(self.ln2(x))


class NedKellyForCausalLM(PreTrainedModel, GenerationMixin):
    """Causal language model for Nothing Up's Ned Kelly parallel Attention + Mamba-2 architecture."""

    config_class = NedKellyConfig
    main_input_name = "input_ids"

    def __init__(self, config: NedKellyConfig) -> None:
        super().__init__(config)
        self.tok = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_Block(config) for _ in range(config.num_hidden_layers)])
        self.ln_f = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.head: nn.Linear | None = None
        if not config.tie_word_embeddings:
            self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.tok

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.tok = value  # type: ignore[assignment]

    def get_output_embeddings(self) -> nn.Module | None:
        return self.head

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, _Mamba2):
            nn.init.normal_(module.conv_w, mean=0.0, std=1.0 / math.sqrt(module.K))

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: NedKellyCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        return_dict: bool | None = True,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.tok(input_ids)
        else:
            x = inputs_embeds
        B, T, _ = x.shape
        use_cache_flag = bool(use_cache)
        cache: NedKellyCache | None = None
        offset = 0
        if use_cache_flag:
            cache = past_key_values if isinstance(past_key_values, NedKellyCache) else NedKellyCache(len(self.layers))
            offset = cache.get_seq_length()
        elif isinstance(past_key_values, NedKellyCache):
            cache = past_key_values
            offset = cache.get_seq_length()

        attn_mask: torch.Tensor | None = None
        if attention_mask is not None and attention_mask.ndim == 2:
            if not bool(torch.all(attention_mask == 1)):
                total_k = offset + T
                q_pos = torch.arange(offset, offset + T, device=x.device)[:, None]
                k_pos = torch.arange(total_k, device=x.device)[None, :]
                causal = k_pos <= q_pos  # (T, total_k)
                pad_ok = attention_mask[:, :total_k].bool()[:, None, None, :]  # (B, 1, 1, total_k)
                attn_mask = causal[None, None, :, :] & pad_ok

        vm_cur = attention_mask[:, offset : offset + T] if (attention_mask is not None and attention_mask.ndim == 2) else None
        for i, layer in enumerate(self.layers):
            st = cache.layers[i] if cache is not None else None
            x = layer(x, state=st, offset=offset, position_ids=position_ids, attn_mask=attn_mask, valid_mask=vm_cur)

        if cache is not None:
            cache._seen_tokens = offset + T

        x = self.ln_f(x)
        tok_weight = self.tok.weight
        assert isinstance(tok_weight, torch.Tensor)
        logits = self.head(x) if self.head is not None else F.linear(x, tok_weight)

        loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,  # type: ignore[arg-type]
            logits=logits,  # type: ignore[arg-type]
            past_key_values=cache,  # type: ignore[arg-type]
        )

    def prepare_inputs_for_generation(  # type: ignore[override]
        self,
        input_ids: torch.LongTensor,
        past_key_values: NedKellyCache | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs,
    ) -> dict:
        if isinstance(past_key_values, NedKellyCache) and past_key_values.get_seq_length() > 0:
            input_ids = input_ids[:, -1:]  # type: ignore[assignment]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
        }
