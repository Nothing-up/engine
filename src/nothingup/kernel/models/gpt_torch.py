"""The GPT of gpt_mlx.py in PyTorch, for NVIDIA GPUs (CUDA) and, in the tests, the CPU.

The same model in every particular: pre-norm, learned or rotary positions (MLX's non-traditional RoPE,
base 10,000), one K/V a head or grouped-query attention (kv_heads), the tanh-approximated GELU MLP at 4x,
LayerNorm without a bias (eps 1e-5), tied embeddings, no biases, the same initialisation scheme. The
parameters carry the same names as the MLX model's (tok.weight, pos.weight, layers.0.attn.qkv.weight, ...),
each the same shape, so a checkpoint written by one backend loads in the other.

Upgrades (24 November):
- Cached RoPE cos/sin tables (no per-layer per-step trig recomputation) with `offset`, `position_ids`
  (intra-document resets), and dynamic `set_stretch(rope_base, yarn_factor)` for YaRN/ABF context extension.
- Native `KVCache` + `forward_step(tokens, cache, ...)` supporting left-padded batched decoding.
- Optional intra-document attention masking (`eos_id`) and `forward_hidden()` for zero-materialization
  fused linear cross-entropy.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu_approx(x):
    """MLX's nn.gelu_approx: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class RoPE(nn.Module):
    """Rotary positions as MLX's nn.RoPE(dims) computes them (traditional=False): the first and second
    halves of the head are the pair rotated, frequency base ** (-2i / dims), position along axis -2.

    Caches cos/sin tables as non-persistent Python attributes so state_dict() stays 100% identical to MLX.
    Supports `offset` (incremental KV decode), arbitrary `(B, T)` `position_ids` (intra-document resets /
    left-padded batched decode), and YaRN/ABF context stretching via `set_stretch()`.
    """

    def __init__(self, dims: int, base: float = 10000.0, yarn_factor: float = 1.0):
        super().__init__()
        self.dims = dims
        self.base = float(base)
        self.yarn_factor = float(yarn_factor)
        self._cache_key: tuple | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._inv: torch.Tensor | None = None
        self._inv_key: tuple | None = None

    def set_stretch(self, rope_base: float | None = None, yarn_factor: float | None = None) -> None:
        """Dynamically adjust rotary base / YaRN scale factor for mid-training context extension."""
        if rope_base is not None:
            self.base = float(rope_base)
        if yarn_factor is not None:
            self.yarn_factor = float(yarn_factor)
        self._cache_key = None
        self._inv_key = None

    @property
    def attn_scale_factor(self) -> float:
        """YaRN attention temperature compensation: sqrt(1/t) = 0.1 * ln(s) + 1 when yarn_factor > 1."""
        if self.yarn_factor <= 1.0:
            return 1.0
        return 0.1 * math.log(self.yarn_factor) + 1.0

    def _inv_freq(self, device: torch.device) -> torch.Tensor:
        key = (device, self.base, self.yarn_factor)
        if self._inv is not None and self._inv_key == key:
            return self._inv
        half = self.dims // 2
        inv = self.base ** (-torch.arange(half, dtype=torch.float32, device=device) * 2 / self.dims)
        if self.yarn_factor > 1.0:
            # YaRN smooth frequency interpolation ramp across bands (Peng et al. 2023)
            # High frequencies (low index) stay unscaled; low frequencies interpolate by 1 / yarn_factor.
            idx = torch.arange(half, dtype=torch.float32, device=device)
            low = half * 0.25
            high = half * 0.75
            ramp = torch.clamp((idx - low) / max(1.0, high - low), 0.0, 1.0)
            inv = inv * (1.0 - ramp) + (inv / self.yarn_factor) * ramp
        self._inv = inv
        self._inv_key = key
        return inv

    def _cos_sin(self, max_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        need = max(max_len, 128)
        key = (device, dtype, self.base, self.yarn_factor)
        if self._cos is not None and self._sin is not None and self._cache_key == key and self._cos.shape[0] >= need:
            return self._cos, self._sin
        cap = 1 << (need - 1).bit_length()
        inv = self._inv_freq(device)
        pos = torch.arange(cap, dtype=torch.float32, device=device)
        ang = pos[:, None] * inv[None, :]
        scale = self.attn_scale_factor
        self._cos = (ang.cos() * scale).to(dtype)
        self._sin = (ang.sin() * scale).to(dtype)
        self._cache_key = key
        return self._cos, self._sin

    def forward(self, x: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        T, half = x.shape[-2], self.dims // 2
        if position_ids is not None:
            # Avoid per-layer GPU->CPU `.item()` syncs and Dynamo graph breaks during training/compile:
            # doc_mask resets positions within [0, T), and cached stepping bounds them by offset + T.
            if self.training or torch.compiler.is_compiling():
                max_pos = offset + T
            else:
                max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() else 1
            cos_tab, sin_tab = self._cos_sin(max_pos, x.device, x.dtype)
            # position_ids: (B, T) -> cos/sin: (B, 1, T, half)
            cos = cos_tab[position_ids].unsqueeze(1)
            sin = sin_tab[position_ids].unsqueeze(1)
        else:
            cos_tab, sin_tab = self._cos_sin(offset + T, x.device, x.dtype)
            cos = cos_tab[offset : offset + T]
            sin = sin_tab[offset : offset + T]
        x1, x2 = x[..., :half], x[..., half : self.dims]
        out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out if self.dims == x.shape[-1] else torch.cat([out, x[..., self.dims :]], dim=-1)


def _map_state_tensors(obj: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Recursively apply a batch-dim transform to tensors inside nested dicts/lists/tuples."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_state_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map_state_tensors(v, fn) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_map_state_tensors(v, fn) for v in obj)
    return obj


def _map_log_linear_state(
    state: dict[str, Any] | None,
    fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    repeats: int | None = None,
    indices: torch.Tensor | None = None,
) -> dict[str, Any] | None:
    if state is None:
        return None
    out: dict[str, Any] = {}
    for k, v in state.items():
        if k == "counts" and isinstance(v, list):
            if repeats is not None:
                out[k] = [c for c in v for _ in range(repeats)]
            elif indices is not None:
                idx_list = [int(i) for i in indices.tolist()]
                out[k] = [v[i] for i in idx_list]
            else:
                out[k] = list(v)
        else:
            out[k] = _map_state_tensors(v, fn)
    return out


@dataclass
class LayerCache:
    """Incremental inference state for one logical layer (KV cache + optional SSM/DeltaNet state)."""

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    ssm_state: torch.Tensor | None = None
    delta_conv_state: torch.Tensor | None = None
    delta_state: torch.Tensor | None = None
    branch_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    # (3 December) latent attention's (gpt_torch_ext.MLA): each piece's normed note and RoPE key, (B, 1, T, width)
    latent: torch.Tensor | None = None
    k_rope: torch.Tensor | None = None
    # (3 December) sparse attention's scorer keys (gpt_torch_ext.Indexer), (B, 1 or groups, T, index_dim)
    index_k: torch.Tensor | None = None
    # PaTH / FoX attention incremental state
    path_w: torch.Tensor | None = None
    path_beta: torch.Tensor | None = None
    attn_g: torch.Tensor | None = None
    # Log-Linear GDN Fenwick tree state
    log_linear_state: dict[str, Any] | None = None
    # DeltaProduct (rank-n_h Householder) & Titans neural fast-weight memory state (None when disabled)
    dp_state: torch.Tensor | None = None
    dp_conv_q: torch.Tensor | None = None
    titans_w1: torch.Tensor | None = None
    titans_w2: torch.Tensor | None = None
    titans_s1: torch.Tensor | None = None
    titans_s2: torch.Tensor | None = None
    titans_conv_q: torch.Tensor | None = None
    titans_conv_k: torch.Tensor | None = None

    def repeat_interleave(self, repeats: int) -> LayerCache:
        """Expand all cached batch-dim-0 tensors `repeats` times (for prefix-shared GRPO/RFT rollouts)."""
        r = int(repeats)
        rep = lambda t: (t.repeat_interleave(r, dim=0) if t is not None else None)  # noqa: E731
        bkv = (
            [(bk.repeat_interleave(r, dim=0), bv.repeat_interleave(r, dim=0)) for bk, bv in self.branch_kv]
            if self.branch_kv is not None
            else None
        )
        ll_state = _map_log_linear_state(
            self.log_linear_state, lambda t: t.repeat_interleave(r, dim=0), repeats=r
        )
        return LayerCache(
            k=rep(self.k),
            v=rep(self.v),
            conv_state=rep(self.conv_state),
            ssm_state=rep(self.ssm_state),
            delta_conv_state=rep(self.delta_conv_state),
            delta_state=rep(self.delta_state),
            branch_kv=bkv,
            latent=rep(self.latent),
            k_rope=rep(self.k_rope),
            index_k=rep(self.index_k),
            path_w=rep(self.path_w),
            path_beta=rep(self.path_beta),
            attn_g=rep(self.attn_g),
            log_linear_state=ll_state,
            dp_state=rep(self.dp_state),
            dp_conv_q=rep(self.dp_conv_q),
            titans_w1=rep(self.titans_w1),
            titans_w2=rep(self.titans_w2),
            titans_s1=rep(self.titans_s1),
            titans_s2=rep(self.titans_s2),
            titans_conv_q=rep(self.titans_conv_q),
            titans_conv_k=rep(self.titans_conv_k),
        )

    def index_select(self, indices: torch.Tensor) -> LayerCache:
        """Select a subset of batch rows along dim 0 (for active trajectories in cached multi-turn rollouts)."""
        sel = lambda t: (t.index_select(0, indices) if t is not None else None)  # noqa: E731
        bkv = (
            [(bk.index_select(0, indices), bv.index_select(0, indices)) for bk, bv in self.branch_kv]
            if self.branch_kv is not None
            else None
        )
        ll_state = _map_log_linear_state(
            self.log_linear_state, lambda t: t.index_select(0, indices), indices=indices
        )
        return LayerCache(
            k=sel(self.k),
            v=sel(self.v),
            conv_state=sel(self.conv_state),
            ssm_state=sel(self.ssm_state),
            delta_conv_state=sel(self.delta_conv_state),
            delta_state=sel(self.delta_state),
            branch_kv=bkv,
            latent=sel(self.latent),
            k_rope=sel(self.k_rope),
            index_k=sel(self.index_k),
            path_w=sel(self.path_w),
            path_beta=sel(self.path_beta),
            attn_g=sel(self.attn_g),
            log_linear_state=ll_state,
            dp_state=sel(self.dp_state),
            dp_conv_q=sel(self.dp_conv_q),
            titans_w1=sel(self.titans_w1),
            titans_w2=sel(self.titans_w2),
            titans_s1=sel(self.titans_s1),
            titans_s2=sel(self.titans_s2),
            titans_conv_q=sel(self.titans_conv_q),
            titans_conv_k=sel(self.titans_conv_k),
        )

    def clone(self) -> LayerCache:
        """Deep-clone all non-None cached tensors for exact rollback during speculative decoding."""
        cl = lambda t: (t.clone() if t is not None else None)  # noqa: E731
        bkv = (
            [(bk.clone(), bv.clone()) for bk, bv in self.branch_kv]
            if self.branch_kv is not None
            else None
        )
        ll_state = _map_log_linear_state(self.log_linear_state, lambda t: t.clone())
        return LayerCache(
            k=cl(self.k),
            v=cl(self.v),
            conv_state=cl(self.conv_state),
            ssm_state=cl(self.ssm_state),
            delta_conv_state=cl(self.delta_conv_state),
            delta_state=cl(self.delta_state),
            branch_kv=bkv,
            latent=cl(self.latent),
            k_rope=cl(self.k_rope),
            index_k=cl(self.index_k),
            path_w=cl(self.path_w),
            path_beta=cl(self.path_beta),
            attn_g=cl(self.attn_g),
            log_linear_state=ll_state,
            dp_state=cl(self.dp_state),
            dp_conv_q=cl(self.dp_conv_q),
            titans_w1=cl(self.titans_w1),
            titans_w2=cl(self.titans_w2),
            titans_s1=cl(self.titans_s1),
            titans_s2=cl(self.titans_s2),
            titans_conv_q=cl(self.titans_conv_q),
            titans_conv_k=cl(self.titans_conv_k),
        )


@dataclass
class ModelCache:
    """Incremental inference cache across all logical layers in a model walk."""

    layers: list[LayerCache]
    seq_len: int = 0
    # Shared rolling token / document-ID window for Engram O(1) N-gram memory (None when disabled)
    engram_prev_tokens: torch.Tensor | None = None
    engram_prev_doc_ids: torch.Tensor | None = None
    engram_conv_states: dict[int, torch.Tensor] | None = None
    # Per-(layer_idx, loop_idx) caches for Mixture-of-Recursions (MoR) looped core (None when disabled)
    mor_layers: dict[tuple[int, int], LayerCache] | None = None

    @classmethod
    def empty(cls, n_layers: int) -> ModelCache:
        return cls(layers=[LayerCache() for _ in range(n_layers)], seq_len=0)

    def clone(self) -> ModelCache:
        """Deep-clone the full hybrid cache (KV, SSM, DeltaNet, DeltaProduct, Titans, Engram, MoR)."""
        return ModelCache(
            layers=[lc.clone() for lc in self.layers],
            seq_len=self.seq_len,
            engram_prev_tokens=(
                self.engram_prev_tokens.clone() if self.engram_prev_tokens is not None else None
            ),
            engram_prev_doc_ids=(
                self.engram_prev_doc_ids.clone() if self.engram_prev_doc_ids is not None else None
            ),
            engram_conv_states=(
                {k: v.clone() for k, v in self.engram_conv_states.items()}
                if self.engram_conv_states is not None
                else None
            ),
            mor_layers=(
                {k: v.clone() for k, v in self.mor_layers.items()}
                if self.mor_layers is not None
                else None
            ),
        )

    def repeat_interleave(self, repeats: int) -> ModelCache:
        r = int(repeats)
        return ModelCache(
            layers=[lc.repeat_interleave(r) for lc in self.layers],
            seq_len=self.seq_len,
            engram_prev_tokens=(
                self.engram_prev_tokens.repeat_interleave(r, dim=0)
                if self.engram_prev_tokens is not None
                else None
            ),
            engram_prev_doc_ids=(
                self.engram_prev_doc_ids.repeat_interleave(r, dim=0)
                if self.engram_prev_doc_ids is not None
                else None
            ),
            engram_conv_states=(
                {k: v.repeat_interleave(r, dim=0) for k, v in self.engram_conv_states.items()}
                if self.engram_conv_states is not None
                else None
            ),
            mor_layers=(
                {k: v.repeat_interleave(r) for k, v in self.mor_layers.items()}
                if self.mor_layers is not None
                else None
            ),
        )

    def index_select(self, indices: torch.Tensor) -> ModelCache:
        return ModelCache(
            layers=[lc.index_select(indices) for lc in self.layers],
            seq_len=self.seq_len,
            engram_prev_tokens=(
                self.engram_prev_tokens.index_select(0, indices)
                if self.engram_prev_tokens is not None
                else None
            ),
            engram_prev_doc_ids=(
                self.engram_prev_doc_ids.index_select(0, indices)
                if self.engram_prev_doc_ids is not None
                else None
            ),
            engram_conv_states=(
                {k: v.index_select(0, indices) for k, v in self.engram_conv_states.items()}
                if self.engram_conv_states is not None
                else None
            ),
            mor_layers=(
                {k: v.index_select(indices) for k, v in self.mor_layers.items()}
                if self.mor_layers is not None
                else None
            ),
        )


class TiedEmbedding(nn.Embedding):
    # job 5 of the phone-chips plan (26 November): a device format (thorp.device.schemes) the table is rounded to
    # while it trains, in both of its uses, the lookup and the output layer. None, the default, leaves it as it was.
    # The rounder may also be a callable (`quant_train.enable_qat` with `embeddings` and no device scheme):
    # it is handed the weight and returns the rounded table, the same function for lookup and the LM head.
    squeeze: str | Callable[[torch.Tensor], torch.Tensor] | None = None

    def table(self) -> torch.Tensor:
        if self.squeeze is None:
            return self.weight
        if callable(self.squeeze):
            return self.squeeze(self.weight)
        from nothingup.kernel.device import schemes

        return schemes.fake(self.weight, self.squeeze)

    def forward(self, input):
        if self.squeeze is None:
            return super().forward(input)
        return F.embedding(input, self.table(), self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq,
                           self.sparse)

    def as_linear(self, x):
        """The output layer the embedding doubles as (MLX's Embedding.as_linear)."""
        return F.linear(x, self.table())


class LayerNorm(nn.Module):
    """LayerNorm with a weight and no bias, as MLX's nn.LayerNorm(width, bias=False)."""

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.weight, None, self.eps)



def _causal_mask(T: int, device) -> torch.Tensor:
    return torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)


def __getattr__(name: str):
    """Unified PyTorch GPT entrypoint: re-export GPTExt as GPT (Phase 3 hull unification)."""
    if name not in ("GPT", "Attention", "MLP", "Block"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from nothingup.kernel.models import gpt_torch_ext

    mapping = {
        "GPT": gpt_torch_ext.GPTExt,
        "Attention": gpt_torch_ext.AttnX,
        "MLP": gpt_torch_ext.FFN,
        "Block": gpt_torch_ext.Block,
    }
    return mapping[name]
