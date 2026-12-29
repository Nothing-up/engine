"""Self-contained Hugging Face Transformers implementation of Nothing Up's Option C hybrid GDN + NoPE model.

Supports `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and `.generate()` with native
hybrid KV + Gated DeltaNet recurrent state caching. Parameter names match Nothing Up's native `GPTExt`
`model.safetensors` layout directly so zero weight renaming or transposition is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_nothingup_gdn import NothingUpGDNConfig


def _softplus_gate(x: torch.Tensor) -> torch.Tensor:
    """Softplus with beta = ln(2): log2(1 + 2^x), equals 1.0 at x = 0."""
    return torch.log1p(torch.exp(x.float() * math.log(2.0))) / math.log(2.0)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


@dataclass
class _LayerState:
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    delta_conv_state: torch.Tensor | None = None
    delta_state: torch.Tensor | None = None


class NothingUpGDNCache:
    """Lightweight hybrid KV + Gated DeltaNet recurrent cache for autoregressive `.generate()`."""

    def __init__(self, num_layers: int) -> None:
        self.layers: list[_LayerState] = [_LayerState() for _ in range(num_layers)]
        self._seen_tokens: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        for st in self.layers:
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
    """GQA Attention with QK-Norm, optional RoPE/NoPE, Value Residual, and Softplus/Sigmoid Output Gate."""

    def __init__(self, cfg: NothingUpGDNConfig) -> None:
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
        self.rope = _RoPE(hd, base=cfg.rope_theta) if cfg.positions == "rope" else None
        if cfg.qk_norm:
            self.q_norm = _RMSNorm(hd, eps=cfg.rms_norm_eps)
            self.k_norm = _RMSNorm(hd, eps=cfg.rms_norm_eps)
        self.value_residual = bool(cfg.value_residual)
        if self.value_residual:
            self.vmix = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self.attn_gate = cfg.attn_gate
        if self.attn_gate in ("softplus", "sigmoid"):
            self.gate_proj = nn.Linear(cfg.hidden_size, self.heads * hd, bias=False)
        self.scale = hd**-0.5

    def forward(
        self,
        x: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        state: _LayerState | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, offset=offset, position_ids=position_ids)
            k = self.rope(k, offset=offset, position_ids=position_ids)
        own = v
        if self.value_residual and v1 is not None:
            vm = self.vmix.to(v.dtype)
            v = vm * v + (1.0 - vm) * v1
        cached = False
        if state is not None:
            if state.k is not None and state.v is not None:
                k = torch.cat([state.k, k], dim=2)
                v = torch.cat([state.v, v], dim=2)
                cached = True
            state.k = k
            state.v = v
        is_causal = attn_mask is None and (T > 1) and not cached
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=self.scale, enable_gqa=(KV != H)
        )
        y = y.transpose(1, 2).reshape(B, T, H * hd)
        if self.attn_gate == "softplus":
            y = y * _softplus_gate(self.gate_proj(x)).to(y.dtype)
        elif self.attn_gate == "sigmoid":
            y = y * torch.sigmoid(self.gate_proj(x).float()).to(y.dtype)
        return self.proj(y), own


class _DeltaNet(nn.Module):
    """Gated DeltaNet layer with optional negative eigenvalues (`beta_scale = 2.0`), matching `gpt_torch_ext_ssm.DeltaNet`."""

    def __init__(self, cfg: NothingUpGDNConfig) -> None:
        super().__init__()
        W = cfg.hidden_size
        self.H = cfg.deltanet_heads
        self.D = cfg.deltanet_head_dim
        self.K = cfg.deltanet_conv
        self.allow_neg_eigval = bool(cfg.allow_neg_eigval)
        inner = self.H * self.D
        self.qkv = nn.Linear(W, 3 * inner, bias=False)
        self.b_proj = nn.Linear(W, self.H, bias=False)
        self.a_proj = nn.Linear(W, self.H, bias=False)
        self.z_proj = nn.Linear(W, inner, bias=False)
        self.conv_w = nn.Parameter(torch.zeros(3 * inner, self.K, 1))
        self.conv_b = nn.Parameter(torch.zeros(3 * inner))
        self.A_log = nn.Parameter(torch.zeros(self.H))
        self.dt_bias = nn.Parameter(torch.zeros(self.H))
        self.norm = _RMSNorm(self.D, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(inner, W, bias=False)

    def forward(self, x: torch.Tensor, *, state: _LayerState | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        H, D, K = self.H, self.D, self.K
        conv_dim = 3 * H * D
        raw_qkv = self.qkv(x)
        if state is not None and state.delta_conv_state is not None:
            conv_in = torch.cat([state.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
        else:
            conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
        if state is not None:
            state.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
        qkv = F.silu(
            F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2)
        )
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        q, k, v = _l2norm(q.float()) * (D**-0.5), _l2norm(k.float()), v.float()
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * torch.sigmoid(self.b_proj(x).float())
        g = -torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float())

        S = state.delta_state if (state is not None and state.delta_state is not None) else torch.zeros(
            (B, H, D, D), dtype=torch.float32, device=x.device
        )
        outs = []
        for t in range(T):
            S_dec = S * torch.exp(g[:, t])[..., None, None]
            kv = (S_dec * k[:, t][..., None]).sum(2)
            delta = (v[:, t] - kv) * beta[:, t][..., None]
            S = S_dec + k[:, t][..., None] * delta[:, :, None, :]
            outs.append((S * q[:, t][..., None]).sum(2))
        if state is not None:
            state.delta_state = S
        o = torch.stack(outs, dim=1).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))


class _FFN(nn.Module):
    def __init__(self, width: int, hidden: int, kind: str = "swiglu") -> None:
        super().__init__()
        self.kind = kind
        if kind in ("swiglu", "geglu"):
            self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        if self.kind == "geglu":
            return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))
        if self.kind == "relu2":
            return self.down(F.relu(self.up(x)).square())
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class _Block(nn.Module):
    def __init__(self, cfg: NothingUpGDNConfig, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.ln1 = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = _Attention(cfg) if kind in ("full_attention", "attention") else None
        self.delta = _DeltaNet(cfg) if kind in ("linear_attention", "deltanet") else None
        self.ln2 = _RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _FFN(cfg.hidden_size, cfg.intermediate_size, cfg.feed_forward)

    def forward(
        self,
        x: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        state: _LayerState | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.ln1(x)
        own = None
        if self.attn is not None:
            y, own = self.attn(h, v1, state=state, offset=offset, position_ids=position_ids, attn_mask=attn_mask)
        else:
            assert self.delta is not None
            y = self.delta(h, state=state)
        x = x + y
        x = x + self.mlp(self.ln2(x))
        return x, own


class NothingUpGDNForCausalLM(PreTrainedModel, GenerationMixin):
    """Hugging Face CausalLM wrapper for Nothing Up Option C (4:1 Gated DeltaNet + Global NoPE)."""

    config_class = NothingUpGDNConfig
    base_model_prefix = ""
    _tied_weights_keys: dict[str, str] = {}

    def __init__(self, config: NothingUpGDNConfig) -> None:
        super().__init__(config)
        self.tok = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_Block(config, kind) for kind in config.layer_types])
        self.ln_f = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.tie_emb = bool(getattr(config, "tie_word_embeddings", True))
        if not self.tie_emb:
            self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.head = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.tok

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.tok = value  # type: ignore[assignment]

    def get_output_embeddings(self) -> nn.Module | None:
        return self.head

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: NothingUpGDNCache | None = None,
        use_cache: bool | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        B, T = input_ids.shape
        use_cache = self.config.use_cache if use_cache is None else bool(use_cache)
        if use_cache and past_key_values is None:
            past_key_values = NothingUpGDNCache(len(self.layers))
        offset = past_key_values.get_seq_length() if past_key_values is not None else 0

        x = self.tok(input_ids)
        sdpa_mask: torch.Tensor | None = None
        if attention_mask is not None and attention_mask.ndim == 2:
            # Convert 2D padding mask (B, T_k) into causal 4D boolean mask (B, 1, T, T_k)
            valid_k = attention_mask.to(dtype=torch.bool, device=x.device)
            tk = int(valid_k.shape[1])
            q_pos = torch.arange(offset, offset + T, device=x.device)[:, None]
            k_pos = torch.arange(tk, device=x.device)[None, :]
            causal = k_pos <= q_pos
            combined = causal[None, :, :] & valid_k[:, None, :]
            # Guard fully-masked rows so SDPA softmax never emits NaN.
            has_any = combined.any(dim=-1, keepdim=True)
            safe_diag = torch.zeros_like(combined)
            safe_diag[:, :, 0] = True
            sdpa_mask = torch.where(has_any, combined, safe_diag).unsqueeze(1)
        elif attention_mask is not None:
            sdpa_mask = attention_mask
        v1: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            st = past_key_values.layers[i] if past_key_values is not None else None
            x, own = layer(x, v1, state=st, offset=offset, position_ids=position_ids, attn_mask=sdpa_mask)
            if v1 is None and own is not None and layer.attn is not None and layer.attn.value_residual:
                v1 = own

        if past_key_values is not None:
            past_key_values._seen_tokens = offset + T

        h = self.ln_f(x)
        if self.head is not None:
            logits = self.head(h)
        else:
            logits = F.linear(h, self.tok.weight)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: NothingUpGDNCache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": True,
        }
