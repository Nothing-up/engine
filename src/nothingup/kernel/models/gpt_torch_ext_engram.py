"""DeepSeek *Engram* O(1) hashed N-gram conditional memory for `gpt_torch_ext`.

Deterministic cross-device rolling polynomial N-gram hashing over token IDs (strictly signed-int64
overflow-free arithmetic modulo Mersenne prime `2^31 - 1`, never Python `hash()`), with exact
document-boundary (`doc_ids` / `eos_id`) isolation, context-aware RMS-normalized dot-product
sigmoid gating, zero-initialized residual output projection (exact identity at step 0), optional
mHC per-stream injection weights, optional doc-isolated short causal convolution, and exact
incremental streaming via `ModelCache`.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm

# Mersenne prime M31 = 2^31 - 1. Multipliers stay strictly in [1e8, 1e9), so
# h * m + tok_mod + 1 <= (2^31 - 2) * 1e9 + 2^31 < 2.15e18 << 2^63 - 1 (9.22e18).
# Pure int64 mul/add/mod guarantees bit-identical hashes across CPU, MPS, CUDA, and torch.compile.
_HASH_PRIME = 2_147_483_647


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _next_odd_prime(n: int) -> int:
    cand = n if n % 2 == 1 else n + 1
    while not _is_prime(cand):
        cand += 2
    return cand


def make_ngram_multipliers(
    layer_idx: int,
    ngram_orders: Sequence[int],
    num_heads: int,
) -> list[torch.Tensor]:
    """Build deterministic odd-prime int64 multipliers per `(order, head, offset)`.

    Every multiplier is strictly in `[100_000_003, 1_000_000_000)` and derived solely from
    integer arithmetic (never Python's salted `hash()`), so CPU, MPS, and CUDA agree identically.
    """
    used: set[int] = set()
    tables: list[torch.Tensor] = []
    for oi, order in enumerate(ngram_orders):
        mat = torch.empty((num_heads, order), dtype=torch.int64)
        for hi in range(num_heads):
            for k in range(order):
                # Deterministic integer mixer (SplitMix-style constants, masked to 61 bits)
                x = (
                    (layer_idx + 1) * 0x9E3779B1
                    + (oi + 1) * 0x85EBCA77
                    + (hi + 1) * 0xC2B2AE3D
                    + (k + 1) * 0x27D4EB2F
                    + 0x165667B1
                ) & 0x1FFFFFFFFFFFFFFF
                x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0x1FFFFFFFFFFFFFFF
                x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0x1FFFFFFFFFFFFFFF
                x = x ^ (x >> 31)
                raw = 100_000_003 + (x % 899_999_000)
                p = _next_odd_prime(raw)
                while p in used or p >= 1_000_000_000:
                    p = _next_odd_prime(p + 2 if p < 999_999_900 else 100_000_003)
                used.add(p)
                mat[hi, k] = p
        tables.append(mat)
    return tables


def prepare_engram_step_context(
    tokens: torch.Tensor,
    prev_tokens: torch.Tensor | None,
    prev_doc_ids: torch.Tensor | None,
    window: int,
    *,
    eos_id: int | None = None,
    doc_ids: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build combined `(full_tokens, full_doc_ids)` and updated rolling `(new_prev_tokens, new_prev_doc_ids)`.

    Shared once per `forward_step_hidden` call across all Engram injection layers so incremental
    token-by-token decoding matches full-sequence prefill bit-for-bit, including across `<eos>`
    document boundaries.

    Padding convention for history slots before sequence start:
    - `prev_tokens` padded with `0`
    - `prev_doc_ids` padded with `-1` (valid document IDs are always `>= 0`, so prefix padding
      automatically fails `doc_k == cur_doc` and masks out incomplete N-grams).
    """
    B, T = tokens.shape
    dev = tokens.device
    w = max(0, int(window))

    if prev_tokens is None or prev_doc_ids is None:
        p_toks = torch.zeros((B, w), dtype=torch.long, device=dev)
        p_docs = torch.full((B, w), -1, dtype=torch.long, device=dev)
    else:
        p_toks = prev_tokens.to(device=dev, dtype=torch.long)
        p_docs = prev_doc_ids.to(device=dev, dtype=torch.long)
        if p_toks.shape[1] < w:
            pad = w - p_toks.shape[1]
            p_toks = F.pad(p_toks, (pad, 0), value=0)
            p_docs = F.pad(p_docs, (pad, 0), value=-1)
        elif p_toks.shape[1] > w:
            p_toks = p_toks[:, -w:]
            p_docs = p_docs[:, -w:]

    if doc_ids is not None:
        cur_docs = doc_ids.to(device=dev, dtype=torch.long)
    elif eos_id is not None:
        eid = int(eos_id)
        if w > 0:
            last_valid = p_docs[:, -1] >= 0
            base_doc = torch.where(
                last_valid,
                p_docs[:, -1] + (p_toks[:, -1] == eid).to(torch.long),
                torch.zeros_like(p_docs[:, -1]),
            )
        else:
            base_doc = torch.zeros((B,), dtype=torch.long, device=dev)
        cur_docs = torch.empty((B, T), dtype=torch.long, device=dev)
        cur_docs[:, 0] = base_doc
        if T > 1:
            is_eos_prev = (tokens[:, :-1] == eid).to(torch.long)
            cur_docs[:, 1:] = base_doc.unsqueeze(1) + is_eos_prev.cumsum(dim=1)
    else:
        cur_docs = torch.zeros((B, T), dtype=torch.long, device=dev)

    full_tokens = torch.cat([p_toks, tokens.to(dtype=torch.long)], dim=1) if w > 0 else tokens.to(dtype=torch.long)
    full_doc_ids = torch.cat([p_docs, cur_docs], dim=1) if w > 0 else cur_docs

    if w > 0:
        new_prev_tokens = full_tokens[:, -w:]
        new_prev_doc_ids = full_doc_ids[:, -w:]
        if valid_mask is not None:
            vm = valid_mask.to(device=dev, dtype=torch.bool)
            if vm.ndim == 1:
                vm = vm.unsqueeze(1)
            elif vm.ndim == 2 and vm.shape[1] != w:
                vm = vm[:, -1:]
            new_prev_tokens = torch.where(vm, new_prev_tokens, p_toks)
            new_prev_doc_ids = torch.where(vm, new_prev_doc_ids, p_docs)
    else:
        new_prev_tokens = tokens.new_empty((B, 0), dtype=torch.long)
        new_prev_doc_ids = tokens.new_empty((B, 0), dtype=torch.long)

    return full_tokens, full_doc_ids, new_prev_tokens, new_prev_doc_ids


class EngramMemory(nn.Module):
    """O(1) hashed N-gram conditional memory with context-aware gating and zero-init residual output.

    For each configured `(order, head)` pair, hashes the causal N-gram `(t - order + 1, ..., t)` into
    a dedicated embedding table of size `(table_size, embed_dim)`. Incomplete N-grams at sequence
    starts or crossing a document boundary (`doc_ids[t - offset] != doc_ids[t]`) contribute exact
    zeros. The concatenated embeddings are projected into `key` and `val`, gated against the live
    hidden-state context via `sigmoid(<RMSNorm(h), RMSNorm(k)> / sqrt(width))`, optionally passed
    through a doc-isolated short causal depthwise conv, and written back through a zero-initialized
    `out_proj` (exact identity at initialization).
    """

    def __init__(
        self,
        width: int,
        table_size: int,
        ngram_orders: Sequence[int] = (2, 3),
        num_heads: int = 4,
        embed_dim: int = 64,
        conv_kernel: int = 0,
        streams: int = 0,
        layer_idx: int = 0,
    ):
        super().__init__()
        orders = tuple(int(o) for o in ngram_orders)
        if not orders or any(o < 2 or o > 4 for o in orders):
            raise ValueError(f"ngram_orders must contain integers in [2, 4], got {orders!r}")
        if table_size < 1:
            raise ValueError(f"table_size must be >= 1, got {table_size!r}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads!r}")
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim!r}")
        if conv_kernel < 0 or conv_kernel == 1:
            raise ValueError(f"conv_kernel must be 0 (off) or >= 2, got {conv_kernel!r}")
        if streams < 0:
            raise ValueError(f"streams must be >= 0, got {streams!r}")

        self.width = int(width)
        self.table_size = int(table_size)
        self.ngram_orders = orders
        self.max_order = max(orders)
        self.num_heads = int(num_heads)
        self.embed_dim = int(embed_dim)
        self.conv_kernel = int(conv_kernel)
        self.streams = int(streams)
        self.layer_idx = int(layer_idx)
        self.total_embed_dim = len(orders) * self.num_heads * self.embed_dim

        # Per-(order, head) embedding tables (routed to AdamW, never Muon)
        self.tables = nn.ModuleList(
            [nn.Embedding(self.table_size, self.embed_dim) for _ in range(len(orders) * self.num_heads)]
        )

        # Fixed deterministic odd-prime multipliers (non-persistent so checkpoints stay lean,
        # registered buffers so `.to(device)` moves them automatically across CPU/MPS/CUDA).
        for oi, mat in enumerate(make_ngram_multipliers(self.layer_idx, orders, self.num_heads)):
            self.register_buffer(f"mult_{oi}", mat, persistent=False)

        self.key_proj = nn.Linear(self.total_embed_dim, self.width, bias=False)
        self.val_proj = nn.Linear(self.total_embed_dim, self.width, bias=False)
        self.h_norm = RMSNorm(self.width)
        self.k_norm = RMSNorm(self.width)
        self.out_proj = nn.Linear(self.width, self.width, bias=False)

        self.conv: nn.Conv1d | None = (
            nn.Conv1d(self.width, self.width, kernel_size=self.conv_kernel, groups=self.width, bias=False)
            if self.conv_kernel > 0
            else None
        )
        if self.streams > 0:
            self.stream_w = nn.Parameter(torch.full((self.streams,), 1.0 / self.streams))
        else:
            self.register_parameter("stream_w", None)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, base_std: float = 0.02, hidden_std: float | None = None) -> None:
        proj_std = base_std if hidden_std is None else hidden_std
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, std=base_std)
        nn.init.normal_(self.key_proj.weight, std=proj_std)
        nn.init.normal_(self.val_proj.weight, std=proj_std)
        # Zero-init residual output projection -> exact identity transform at step 0.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.ones_(self.h_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        if self.conv is not None:
            nn.init.zeros_(self.conv.weight)
            self.conv.weight[:, 0, -1].fill_(1.0)
        if self.stream_w is not None:
            self.stream_w.fill_(1.0 / self.streams)

    def _window_slice(
        self,
        full_tokens: torch.Tensor,
        full_doc_ids: torch.Tensor,
        prefix_len: int,
        seq_len: int,
        offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(tok_k, doc_k)` of shape `(B, seq_len)` shifted back by `offset` positions."""
        B = full_tokens.shape[0]
        if prefix_len >= offset:
            start = prefix_len - offset
            return full_tokens[:, start : start + seq_len], full_doc_ids[:, start : start + seq_len]
        pad = offset - prefix_len
        if pad >= seq_len:
            return (
                full_tokens.new_zeros((B, seq_len)),
                full_doc_ids.new_full((B, seq_len), -1),
            )
        take = seq_len - pad
        tok_k = F.pad(full_tokens[:, :take], (pad, 0), value=0)
        doc_k = F.pad(full_doc_ids[:, :take], (pad, 0), value=-1)
        return tok_k, doc_k

    def compute_hashes_and_valid(
        self,
        full_tokens: torch.Tensor,
        full_doc_ids: torch.Tensor | None,
        seq_len: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Compute deterministic hash indices `(B, num_heads, T)` and validity masks `(B, T)` per order.

        An order-`n` N-gram ending at position `t` is valid strictly when every token `t - offset`
        (`0 <= offset < n`) lies within the sequence and shares `doc_ids[b, t]`.
        """
        B, L = full_tokens.shape
        dev = full_tokens.device
        prefix_len = L - seq_len
        if prefix_len < 0:
            raise ValueError(f"full_tokens length ({L}) < seq_len ({seq_len})")

        toks = full_tokens.to(dtype=torch.long)
        if full_doc_ids is None:
            docs = torch.zeros((B, L), dtype=torch.long, device=dev)
        else:
            docs = full_doc_ids.to(device=dev, dtype=torch.long)

        cur_docs = docs[:, prefix_len : prefix_len + seq_len]
        hashes: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []

        for oi, order in enumerate(self.ngram_orders):
            mult: torch.Tensor = getattr(self, f"mult_{oi}")  # (num_heads, order), int64
            if mult.device != dev:
                mult = mult.to(dev)
            order_valid = cur_docs >= 0
            h: torch.Tensor | None = None
            # Chronological rolling polynomial hash: oldest offset (order - 1) down to current token (0)
            for k_idx, offset in enumerate(range(order - 1, -1, -1)):
                tok_k, doc_k = self._window_slice(toks, docs, prefix_len, seq_len, offset)
                order_valid = order_valid & (doc_k == cur_docs)
                tok_mod = (tok_k % _HASH_PRIME) + 1  # (B, T) in [1, _HASH_PRIME]
                m_k = mult[:, k_idx].view(1, self.num_heads, 1)
                if h is None:
                    h = (tok_mod.unsqueeze(1) * m_k) % _HASH_PRIME
                else:
                    h = (h * m_k + tok_mod.unsqueeze(1)) % _HASH_PRIME
            assert h is not None
            idx = h % self.table_size
            hashes.append(idx)
            valids.append(order_valid)

        return hashes, valids

    def lookup(
        self,
        full_tokens: torch.Tensor,
        full_doc_ids: torch.Tensor | None,
        seq_len: int,
    ) -> torch.Tensor:
        """Look up and concatenate boundary-masked N-gram embeddings -> `(B, T, total_embed_dim)`."""
        hashes, valids = self.compute_hashes_and_valid(full_tokens, full_doc_ids, seq_len)
        parts: list[torch.Tensor] = []
        tbl_idx = 0
        for idx, valid in zip(hashes, valids, strict=True):
            v_mask = valid.unsqueeze(-1)  # (B, T, 1)
            for hi in range(self.num_heads):
                emb = self.tables[tbl_idx](idx[:, hi, :])  # (B, T, embed_dim)
                emb = emb * v_mask.to(emb.dtype)
                parts.append(emb)
                tbl_idx += 1
        return torch.cat(parts, dim=-1)

    def _apply_conv(
        self,
        gated: torch.Tensor,
        full_doc_ids: torch.Tensor | None,
        *,
        conv_state: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Doc-boundary-isolated causal depthwise convolution with exact incremental state."""
        assert self.conv is not None
        B, T, C = gated.shape
        K = self.conv_kernel
        prev_len = K - 1

        if conv_state is not None:
            p_g = conv_state.to(device=gated.device, dtype=gated.dtype)
            if p_g.shape[1] < prev_len:
                p_g = F.pad(p_g, (0, 0, prev_len - p_g.shape[1], 0), value=0.0)
            elif p_g.shape[1] > prev_len:
                p_g = p_g[:, -prev_len:, :]
        else:
            p_g = gated.new_zeros((B, prev_len, C))

        full_g = torch.cat([p_g, gated], dim=1)  # (B, prev_len + T, C)
        w = self.conv.weight[:, 0, :].to(dtype=gated.dtype)  # (C, K), tap 0 = oldest, tap K-1 = newest

        if full_doc_ids is not None:
            docs = full_doc_ids.to(device=gated.device, dtype=torch.long)
            prefix_len = docs.shape[1] - T
            cur_docs = docs[:, prefix_len : prefix_len + T]
        else:
            docs = None
            prefix_len = prev_len
            cur_docs = None

        out = gated.new_zeros((B, T, C))
        for k_idx in range(K):
            offset = K - 1 - k_idx
            start = prev_len - offset
            tap_g = full_g[:, start : start + T, :]
            if docs is not None and cur_docs is not None:
                if prefix_len >= offset:
                    d_start = prefix_len - offset
                    tap_d = docs[:, d_start : d_start + T]
                else:
                    pad = offset - prefix_len
                    if pad >= T:
                        tap_d = docs.new_full((B, T), -1)
                    else:
                        tap_d = F.pad(docs[:, : T - pad], (pad, 0), value=-1)
                tap_valid = (tap_d == cur_docs).unsqueeze(-1).to(gated.dtype)
                tap_g = tap_g * tap_valid
            out = out + tap_g * w[:, k_idx].view(1, 1, C)

        new_state = full_g[:, -prev_len:, :].detach() if return_state else None
        if new_state is not None and valid_mask is not None:
            vm = valid_mask.to(device=gated.device, dtype=torch.bool)
            if vm.ndim == 1:
                vm = vm.view(B, 1, 1)
            else:
                vm = vm.view(B, -1, 1)[:, -1:, :]
            new_state = torch.where(vm, new_state, p_g)
        return out, new_state

    def compute_delta(
        self,
        h_ctx: torch.Tensor,
        full_tokens: torch.Tensor,
        full_doc_ids: torch.Tensor | None = None,
        *,
        conv_state: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute gated residual update `(delta, new_conv_state)` for context `h_ctx` `(B, T, C)`."""
        T = h_ctx.shape[1]
        e_raw = self.lookup(full_tokens, full_doc_ids, seq_len=T).to(dtype=h_ctx.dtype)
        key = self.key_proj(e_raw)
        val = self.val_proj(e_raw)

        # Normalized dot-product sigmoid gate computed in fp32 for numerical stability
        h_n = self.h_norm(h_ctx).float()
        k_n = self.k_norm(key).float()
        score = (h_n * k_n).sum(dim=-1, keepdim=True) / math.sqrt(self.width)
        gate = torch.sigmoid(score).to(dtype=val.dtype)
        gated = gate * val

        new_conv_state: torch.Tensor | None = None
        if self.conv is not None:
            gated, new_conv_state = self._apply_conv(
                gated,
                full_doc_ids,
                conv_state=conv_state,
                valid_mask=valid_mask,
                return_state=return_state,
            )

        delta = self.out_proj(gated)
        return delta, new_conv_state

    def forward(
        self,
        x: torch.Tensor,
        full_tokens: torch.Tensor,
        full_doc_ids: torch.Tensor | None = None,
        *,
        conv_state: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Inject Engram conditional memory into single-stream `(B, T, C)` or mHC `(B, T, N, C)` state."""
        h_ctx = x.mean(dim=-2) if x.ndim == 4 else x
        delta, new_conv_state = self.compute_delta(
            h_ctx,
            full_tokens,
            full_doc_ids,
            conv_state=conv_state,
            valid_mask=valid_mask,
            return_state=return_state,
        )
        if x.ndim == 4:
            if self.stream_w is not None:
                sw = self.stream_w.view(1, 1, -1, 1).to(dtype=x.dtype, device=x.device)
            else:
                sw = 1.0 / x.shape[-2]
            out = x + delta.unsqueeze(-2) * sw
        else:
            out = x + delta
        if return_state:
            return out, new_conv_state
        return out
