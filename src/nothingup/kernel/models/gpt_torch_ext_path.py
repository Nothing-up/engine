"""PaTH Attention, FoX Forgetting Attention, and PaTH-FoX kernels for `gpt_torch_ext`.

Matches `fla-core 0.6.1` contracts exactly:
- Layout convention at this module's API boundary is `(B, H, T, D)` (matching `AttnX`),
  transposed to/from `(B, T, H, D)` around `fla.ops.path_attn.parallel_path_attn` and
  `fla.ops.forgetting_attn.parallel_forgetting_attn`.
- `parallel_forgetting_attn`: `(q * scale) @ k^T + (G[i] - G[j])` (matches `fla/ops/attn/parallel.py`).
- `parallel_path_attn`: `(q_path_k + (G[i] - G[j])) * scale` (matches `fla/ops/path_attn/naive.py`,
  `intra_chunk_preprocess_fwd.py`, and `parallel_path_fwd.py`), with `w`, `beta`, and `g` cast strictly
  to `torch.float32` on the CUDA dispatch path.
- Zero module-level `fla` imports and zero dynamic imports inside compiled `forward()`;
  call `prewarm_path_fox_probes()` in `AttnX.__init__` when `torch.cuda.is_available()`.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import torch
import torch.nn.functional as F

_PATH_FIXED_META_CACHE: OrderedDict[
    tuple[int, int, int, int, torch.device],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
] = OrderedDict()
_PATH_FIXED_META_CACHE_MAX = 32


def _get_fixed_path_split_meta(
    B: int, T: int, S: int, BT: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Bounded LRU cache of `(bos_t, eos_t, hc_base_t, bt_arange, NS)` for fixed-length PaTH backward."""
    key = (B, T, S, BT, dev)
    cached = _PATH_FIXED_META_CACHE.get(key)
    if cached is not None:
        _PATH_FIXED_META_CACHE.move_to_end(key)
        return cached
    n_splits_per_doc = (T + S - 1) // S
    n_chunks_per_doc = (T + BT - 1) // BT
    b_idx = torch.arange(B, device=dev, dtype=torch.long)
    s_idx = torch.arange(n_splits_per_doc, device=dev, dtype=torch.long)
    doc_bos = (b_idx * T)[:, None]
    bos_t = (doc_bos + s_idx[None, :] * S).reshape(-1)
    eos_t = torch.minimum(
        bos_t + S,
        (doc_bos + T).expand(B, n_splits_per_doc).reshape(-1),
    )
    hc_base_t = (
        (b_idx * n_chunks_per_doc)[:, None] + (s_idx[None, :] * S + BT - 1) // BT
    ).reshape(-1)
    bt_arange = torch.arange(BT, device=dev, dtype=torch.long)
    meta = (bos_t, eos_t, hc_base_t, bt_arange, B * n_splits_per_doc)
    _PATH_FIXED_META_CACHE[key] = meta
    if len(_PATH_FIXED_META_CACHE) > _PATH_FIXED_META_CACHE_MAX:
        _PATH_FIXED_META_CACHE.popitem(last=False)
    return meta

_FLA_PATH_ATTN_CACHE: object = None
_FLA_PATH_ATTN_PROBED: bool = False
_FLA_FORGETTING_ATTN_CACHE: object = None
_FLA_FORGETTING_ATTN_PROBED: bool = False


class _ConsumerSramKernel:
    """Wrap a Triton `@triton.jit`/`@triton.heuristics` kernel to cap `num_stages` on <128 KB SRAM GPUs.

    Some `fla-core 0.6.1` `path_attn` kernels omit `num_stages` (defaulting to 3 in Triton 3.x),
    which requires ~115 KB SRAM for `head_dim=128` and raises `OutOfResources` on consumer
    Ada/Blackwell GPUs (RTX 4090/5090 = 101,376 B). Capping `num_stages` (trying 2, caching
    fallback to 1 on `OutOfResources`) keeps bit-identical outputs while fitting in 99 KB SRAM.
    """

    def __init__(self, kernel: object):
        self._kernel = kernel
        self._stage_cache: dict[tuple[object, ...], int] = {}

    def __getitem__(self, grid):
        launcher = self._kernel[grid]  # type: ignore[index]

        def _run(*args, **kwargs):
            from triton.runtime.errors import OutOfResources

            key = (kwargs.get("BT"), kwargs.get("BS"), kwargs.get("BK"), kwargs.get("BV"), kwargs.get("K"), kwargs.get("V"))
            cur = int(kwargs.get("num_stages", 3))
            want = self._stage_cache.get(key, min(cur, 2))
            kwargs["num_stages"] = want
            try:
                return launcher(*args, **kwargs)
            except OutOfResources:
                if want > 1:
                    self._stage_cache[key] = 1
                    kwargs["num_stages"] = 1
                    return launcher(*args, **kwargs)
                raise

        return _run


def _chunk_cumprod_householder_bwd_torch(
    w1: torch.Tensor,
    w2: torch.Tensor,
    hc_suffix: torch.Tensor,
    dhc_whole: torch.Tensor,
    k: torch.Tensor,
    dk: torch.Tensor,
    S: int,
    BT: int,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact vectorized PyTorch fallback for `fla`'s `chunk_cumprod_householder_bwd_fn` on <155 KB SRAM GPUs.

    `fla-core 0.6.1`'s `chunk_cumprod_householder_bwd_kernel` materializes multiple `[BK, BK]` blocks
    in SRAM (~147 KB for `K=128`), exceeding consumer Ada/Blackwell SRAM (`101,376` B on RTX 4090/5090).
    This 16-step batched Tensor-Core implementation is algebraically identical to `cumprod_householder_bwd.py`,
    handles both fixed-length (`cu_seqlens=None`) and varlen packed (`cu_seqlens!=None`) sequences,
    and is only activated on `<155 KB` SRAM GPUs when `K >= 128`.
    """
    B, T, HQ, K = dk.shape
    H = k.shape[2]
    G = HQ // H
    dev = dk.device
    total_tok = B * T
    split_elems = HQ * K * K
    NS = int(dhc_whole.numel() // split_elems) if split_elems > 0 else 0

    if NS == 0 or total_tok == 0:
        z = torch.zeros((B, T, HQ, K), device=dev, dtype=torch.float32)
        return z, z.clone(), z.clone()

    # Zero-sync split metadata construction:
    #   - Fixed-length (`cu_seqlens=None`): bounded LRU cache keyed by `(B, T, S, BT, device)`.
    #   - Packed varlen (`cu_seqlens!=None`): computed entirely on-device using `repeat_interleave`
    #     with explicit `output_size=NS` (eliminates both `cu_seqlens.tolist()` and hidden `.sum().item()` syncs!).
    if cu_seqlens is None:
        bos_t, eos_t, hc_base_t, bt_arange, _ = _get_fixed_path_split_meta(B, T, S, BT, dev)
    else:
        cu = cu_seqlens.to(device=dev, dtype=torch.long)
        doc_starts = cu[:-1]
        doc_ends = cu[1:]
        doc_lens = (doc_ends - doc_starts).clamp_min(0)
        n_splits = (doc_lens + S - 1) // S
        n_chunks = (doc_lens + BT - 1) // BT
        boh = torch.cumsum(n_chunks, dim=0) - n_chunks
        split_doc_starts = torch.repeat_interleave(doc_starts, n_splits, output_size=NS)
        split_doc_ends = torch.repeat_interleave(doc_ends, n_splits, output_size=NS)
        split_boh = torch.repeat_interleave(boh, n_splits, output_size=NS)
        split_offsets = torch.cumsum(n_splits, dim=0) - n_splits
        split_base_idx = torch.repeat_interleave(split_offsets, n_splits, output_size=NS)
        i_s = torch.arange(NS, device=dev, dtype=torch.long) - split_base_idx
        bos_t = split_doc_starts + i_s * S
        eos_t = torch.minimum(bos_t + S, split_doc_ends)
        hc_base_t = split_boh + (i_s * S + BT - 1) // BT
        bt_arange = torch.arange(BT, device=dev, dtype=torch.long)

    w1_flat = w1.reshape(total_tok, H, K)
    w2_flat = w2.reshape(total_tok, H, K)
    k_flat = k.reshape(total_tok, H, K)
    dk_flat = dk.reshape(total_tok, HQ, K)
    hc_flat = hc_suffix.reshape(-1, H, K, K)

    # Zero-sync consumer-GPU backward:
    #   1. Append a single zero sink row at index `total_tok` on inputs & outputs so out-of-bounds
    #      positions read/write zeros with zero `masked_fill`, zero `bool(valid.any())`, and zero
    #      dynamic boolean-index (`tok_idx[valid]`) GPU->CPU pipeline stalls.
    #   2. Broadcast GQA `(NS, H, 1, ...)` directly against `(NS, H, G, ...)` with zero
    #      `repeat_interleave` memory copies.
    w1_pad = F.pad(w1_flat, (0, 0, 0, 0, 0, 1))
    w2_pad = F.pad(w2_flat, (0, 0, 0, 0, 0, 1))
    k_pad = F.pad(k_flat, (0, 0, 0, 0, 0, 1))
    dk_pad = F.pad(dk_flat, (0, 0, 0, 0, 0, 1))

    dw1_pad = torch.zeros((total_tok + 1, HQ, K), device=dev, dtype=torch.float32)
    dw2_pad = torch.zeros((total_tok + 1, HQ, K), device=dev, dtype=torch.float32)
    dk_new_pad = torch.zeros((total_tok + 1, HQ, K), device=dev, dtype=torch.float32)

    b_dhc = dhc_whole.reshape(NS, H, G, K, K).float().clone()
    max_hc_idx = hc_flat.shape[0] - 1
    n_steps = (S + BT - 1) // BT
    eos_col = eos_t[:, None]
    base_tok = bos_t[:, None] + bt_arange[None, :]  # (NS, BT)

    for i_t_small in range(n_steps):
        tok_idx = base_tok + i_t_small * BT
        valid = tok_idx < eos_col
        safe_tok = torch.where(valid, tok_idx, total_tok)  # scalar sink index: zero extra GPU alloc

        # Gather `[NS, BT, H, K]` -> `[NS, H, 1, BT, K]` (zero-copy broadcast over GQA group `G`)
        b_k = k_pad[safe_tok].permute(0, 2, 1, 3).unsqueeze(2)
        b_w1 = w1_pad[safe_tok].permute(0, 2, 1, 3).unsqueeze(2)
        b_w2 = w2_pad[safe_tok].permute(0, 2, 1, 3).unsqueeze(2)
        b_dk = dk_pad[safe_tok].view(NS, BT, H, G, K).permute(0, 2, 3, 1, 4)

        hc_idx = (hc_base_t + i_t_small).clamp(0, max_hc_idx)
        b_hc = hc_flat[hc_idx].unsqueeze(2)  # (NS, H, 1, K, K)

        b_dk_new = b_dk.float() - torch.matmul(b_dk.to(b_hc.dtype), b_hc).float()
        b_dh = b_dhc - torch.matmul(b_hc.transpose(-1, -2), b_dhc.to(b_hc.dtype)).float()
        b_dw2 = torch.matmul(b_w1, b_dh.to(b_w1.dtype)).float()
        b_dw1 = torch.matmul(b_w2, b_dh.to(b_w2.dtype).transpose(-1, -2)).float()

        # Static-shape zero-sync scatter back (valid indices are disjoint; invalid rows add 0 to sink)
        flat_dst = safe_tok.reshape(-1)
        dk_new_pad.index_add_(0, flat_dst, b_dk_new.permute(0, 3, 1, 2, 4).reshape(-1, HQ, K))
        dw1_pad.index_add_(0, flat_dst, b_dw1.permute(0, 3, 1, 2, 4).reshape(-1, HQ, K))
        dw2_pad.index_add_(0, flat_dst, b_dw2.permute(0, 3, 1, 2, 4).reshape(-1, HQ, K))

        tmp = torch.matmul(b_dhc.to(b_w2.dtype), b_w2.transpose(-1, -2)).to(b_w1.dtype)
        b_dhc = (
            b_dhc
            - torch.matmul(tmp, b_w1).float()
            - torch.matmul(b_dk.transpose(-1, -2).to(b_k.dtype), b_k).float()
        )

    return (
        dw1_pad[:total_tok].view(B, T, HQ, K),
        dw2_pad[:total_tok].view(B, T, HQ, K),
        dk_new_pad[:total_tok].view(B, T, HQ, K),
    )


def _patch_path_attn_sram_for_consumer_gpus() -> None:
    """Guard `fla.ops.path_attn` Triton kernels on consumer GPUs (RTX 4090 / RTX 5090, 99 KB SRAM).

    Leaves datacenter GPUs (A100/H100/B200 with >= 155,000 bytes shared memory) completely untouched.
    """
    try:
        import triton
        from fla.ops.path_attn import (  # type: ignore[import-not-found]
            cumprod_householder_bwd,
            intra_chunk_preprocess_bwd_prepare,
            intra_chunk_preprocess_fwd,
            parallel_path_bwd_inter_dkv,
            parallel_path_bwd_inter_dqh,
            parallel_path_bwd_intra,
            parallel_path_fwd,
            transform_q,
        )
        from fla.ops.path_attn import parallel as _path_par  # type: ignore[import-not-found]

        if getattr(_path_par, "_nothingup_sram_patched", False):
            return
        if not torch.cuda.is_available():
            return
        props = triton.runtime.driver.active.utils.get_device_properties(torch.cuda.current_device())
        max_smem = int(props.get("max_shared_mem", 0))
        if 0 < max_smem < 155_000:
            targets = (
                (parallel_path_fwd, "parallel_path_fwd_kernel"),
                (parallel_path_bwd_inter_dkv, "parallel_path_bwd_dkv_kernel"),
                (parallel_path_bwd_inter_dqh, "parallel_path_bwd_dq_kernel"),
                (parallel_path_bwd_intra, "parallel_path_bwd_intra_chunk_kernel"),
                (transform_q, "transform_q_fwd_kernel"),
                (intra_chunk_preprocess_fwd, "intra_chunk_preprocess_fwd_kernel"),
                (intra_chunk_preprocess_bwd_prepare, "chunk_transform_qk_bwd_kernel_prepare"),
            )
            for mod, attr in targets:
                orig = getattr(mod, attr, None)
                if orig is not None and not isinstance(orig, _ConsumerSramKernel):
                    setattr(mod, attr, _ConsumerSramKernel(orig))

            orig_householder_bwd = cumprod_householder_bwd.chunk_cumprod_householder_bwd_fn

            def _safe_householder_bwd(w1, w2, hc_suffix, dhc_whole, k, dk, S, BT, cu_seqlens=None, chunk_indices=None):
                if dk.shape[-1] >= 128:
                    return _chunk_cumprod_householder_bwd_torch(
                        w1=w1,
                        w2=w2,
                        hc_suffix=hc_suffix,
                        dhc_whole=dhc_whole,
                        k=k,
                        dk=dk,
                        S=S,
                        BT=BT,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                    )
                return orig_householder_bwd(
                    w1=w1,
                    w2=w2,
                    hc_suffix=hc_suffix,
                    dhc_whole=dhc_whole,
                    k=k,
                    dk=dk,
                    S=S,
                    BT=BT,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                )

            cumprod_householder_bwd.chunk_cumprod_householder_bwd_fn = _safe_householder_bwd
            _path_par.chunk_cumprod_householder_bwd_fn = _safe_householder_bwd
            _path_par._nothingup_sram_patched = True
    except Exception:  # noqa: BLE001
        pass


def fla_parallel_path_attn():
    """Cached `fla.ops.path_attn.parallel_path_attn`, or None when unavailable."""
    global _FLA_PATH_ATTN_CACHE, _FLA_PATH_ATTN_PROBED
    if not _FLA_PATH_ATTN_PROBED:
        try:
            from fla.ops.path_attn import parallel_path_attn  # type: ignore[import-not-found]

            _patch_path_attn_sram_for_consumer_gpus()
            _FLA_PATH_ATTN_CACHE = parallel_path_attn
        except Exception:  # noqa: BLE001 - no fla, or no triton
            _FLA_PATH_ATTN_CACHE = None
        _FLA_PATH_ATTN_PROBED = True
    return _FLA_PATH_ATTN_CACHE


def fla_parallel_forgetting_attn():
    """Cached `fla.ops.forgetting_attn.parallel_forgetting_attn`, or None when unavailable."""
    global _FLA_FORGETTING_ATTN_CACHE, _FLA_FORGETTING_ATTN_PROBED
    if not _FLA_FORGETTING_ATTN_PROBED:
        try:
            from fla.ops.forgetting_attn import parallel_forgetting_attn  # type: ignore[import-not-found]

            _FLA_FORGETTING_ATTN_CACHE = parallel_forgetting_attn
        except Exception:  # noqa: BLE001 - no fla, or no triton
            _FLA_FORGETTING_ATTN_CACHE = None
        _FLA_FORGETTING_ATTN_PROBED = True
    return _FLA_FORGETTING_ATTN_CACHE


def prewarm_path_fox_probes() -> None:
    """Pre-populate lazy `fla` probes outside `torch.compile` regions (call from `AttnX.__init__` on CUDA)."""
    fla_parallel_path_attn()
    fla_parallel_forgetting_attn()


def _path_attn_enabled() -> bool:
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        ks = {k.strip() for k in raw.split(",") if k.strip()}
        return "path_attn" in ks or "path" in ks
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    return prof is not None and prof.selected_kernels.get("path_attn") == "fla_parallel_path_attn"


def _forgetting_attn_enabled() -> bool:
    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        ks = {k.strip() for k in raw.split(",") if k.strip()}
        return "forgetting_attn" in ks or "fox" in ks
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    return prof is not None and prof.selected_kernels.get("forgetting_attn") == "fla_parallel_forgetting_attn"


def _build_allowed_mask(
    T_q: int,
    T_k: int,
    device: torch.device,
    *,
    window: int | None = None,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build `(1 or B, 1, T_q, T_k)` boolean allowed mask for causal + optional window + optional doc_ids."""
    q_pos = torch.arange(T_k - T_q, T_k, device=device)[:, None]
    k_pos = torch.arange(T_k, device=device)[None, :]
    allowed = k_pos <= q_pos
    if window is not None:
        allowed = allowed & ((q_pos - k_pos) < window)
    allowed = allowed.unsqueeze(0).unsqueeze(0)
    if doc_ids is not None:
        if doc_ids.shape[1] != T_k:
            raise ValueError(f"doc_ids length ({doc_ids.shape[1]}) must match T_k ({T_k})")
        doc_q = doc_ids[:, T_k - T_q : T_k]
        doc_ok = doc_q[:, None, :, None] == doc_ids[:, None, None, :]
        allowed = allowed & doc_ok
    return allowed


def _apply_attn_mask(scores: torch.Tensor, allowed: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
    """Apply boolean causal/window/doc mask and optional user `attn_mask` (bool or additive float)."""
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            allowed = allowed & attn_mask
            return scores.masked_fill(~allowed, float("-inf"))
        scores = scores.masked_fill(~allowed, float("-inf"))
        return scores + attn_mask.to(scores.dtype)
    return scores.masked_fill(~allowed, float("-inf"))


def _doc_reset_cumsum(g: torch.Tensor, doc_ids: torch.Tensor | None) -> torch.Tensor:
    """Cumulative sum of `g: (B, HQ, T)` along time, resetting at document boundaries when `doc_ids` is set."""
    if doc_ids is None or g.shape[-1] <= 1:
        return g.cumsum(dim=-1)
    # Segment reset without host syncs: for contiguous packed docs, prefix sums before a boundary
    # cancel out inside `G[i] - G[j]`, and resetting keeps magnitudes bounded on long packed sequences.
    starts = torch.zeros_like(doc_ids, dtype=torch.bool)
    starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    raw = g.cumsum(dim=-1)
    # Reset value carried at each start position: `prev = raw - g`.
    # Compute segment-boundary carry via forward accumulation of `starts` indices with zero `.item()`.
    B, T = doc_ids.shape
    t_idx = torch.arange(T, device=doc_ids.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    start_idx = torch.where(starts, t_idx, torch.zeros_like(t_idx)).cummax(dim=-1).values
    offset = raw.gather(dim=-1, index=start_idx.unsqueeze(1).expand_as(raw)) - g.gather(
        dim=-1, index=start_idx.unsqueeze(1).expand_as(g)
    )
    return raw - offset


def forgetting_attn_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    window: int | None = None,
) -> torch.Tensor:
    """Exact PyTorch FoX forgetting attention matching `fla/ops/forgetting_attn/naive.py`.

    Args:
        q: `[B, HQ, T_q, D]`
        k: `[B, H_kv, T_k, D]`
        v: `[B, H_kv, T_k, D_v]`
        g: `[B, HQ, T_k]` negative log-decay factors (e.g. `F.logsigmoid(...)`).
        scale: attention score scale (defaults to `D ** -0.5`).
        attn_mask: optional bool or additive float mask broadcastable to `[B, HQ, T_q, T_k]`.
        doc_ids: optional `[B, T_k]` integer document IDs for packed sequence isolation.
        window: optional sliding window size (`q_pos - k_pos < window`).

    Returns:
        `[B, HQ, T_q, D_v]` in `v.dtype`.
    """
    _, HQ, T_q, D = q.shape
    H_kv, T_k = k.shape[1], k.shape[2]
    if H_kv == 0 or HQ % H_kv != 0:
        raise ValueError(f"Query heads ({HQ}) must be divisible by KV heads ({H_kv}).")
    if T_q > T_k:
        raise ValueError(f"T_q ({T_q}) must not exceed T_k ({T_k}).")
    if scale is None:
        scale = D**-0.5

    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_f = q.to(calc_dtype)
    k_f = k.to(calc_dtype)
    v_f = v.to(calc_dtype)
    g_f = g.to(calc_dtype)

    if HQ != H_kv:
        G = HQ // H_kv
        k_f = k_f.repeat_interleave(G, dim=1)
        v_f = v_f.repeat_interleave(G, dim=1)

    gc = _doc_reset_cumsum(g_f, doc_ids)
    gc_q = gc[:, :, T_k - T_q : T_k]

    scores = torch.matmul(q_f * scale, k_f.transpose(-1, -2))
    scores = scores + (gc_q.unsqueeze(-1) - gc.unsqueeze(-2))

    allowed = _build_allowed_mask(T_q, T_k, q.device, window=window, doc_ids=doc_ids)
    scores = _apply_attn_mask(scores, allowed, attn_mask)
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_f)
    return out.to(v.dtype)


def forgetting_attn_fla_or_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    window: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cached: bool = False,
    _force_torch: bool = False,
) -> torch.Tensor:
    """FoX forgetting attention dispatching to `fla.ops.forgetting_attn.parallel_forgetting_attn` on CUDA."""
    B, HQ, T_q, D = q.shape
    T_k = k.shape[2]
    if scale is None:
        scale = D**-0.5

    if (
        not _force_torch
        and not cached
        and q.is_cuda
        and T_q == T_k
        and (attn_mask is None or cu_seqlens is not None)
        and (doc_ids is None or cu_seqlens is not None)
        and _forgetting_attn_enabled()
    ):
        fn = _FLA_FORGETTING_ATTN_CACHE if _FLA_FORGETTING_ATTN_PROBED else fla_parallel_forgetting_attn()
        if fn is not None:
            cdtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else q.dtype
            q_b = q.to(cdtype).transpose(1, 2).contiguous()
            k_b = k.to(cdtype).transpose(1, 2).contiguous()
            v_b = v.to(cdtype).transpose(1, 2).contiguous()
            g_b = g.transpose(1, 2).float().contiguous()
            if cu_seqlens is not None:
                H_kv, D_v = k.shape[1], v.shape[-1]
                o = fn(
                    q_b.reshape(1, B * T_q, HQ, D),
                    k_b.reshape(1, B * T_k, H_kv, D),
                    v_b.reshape(1, B * T_k, H_kv, D_v),
                    g_b.reshape(1, B * T_k, HQ),
                    scale=scale,
                    window_size=window,
                    cu_seqlens=cu_seqlens,
                )
                return o.reshape(B, T_q, HQ, D_v).transpose(1, 2).contiguous()
            o = fn(q_b, k_b, v_b, g_b, scale=scale, window_size=window, cu_seqlens=None)
            return o.transpose(1, 2).contiguous()

    return forgetting_attn_torch(
        q,
        k,
        v,
        g,
        scale=scale,
        attn_mask=attn_mask,
        doc_ids=doc_ids,
        window=window,
    )


def _path_scores_chunked_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunked WY PaTH attention logit matrix matching `fla/ops/path_attn/naive.py`.

    Inputs `q, k, w: (B, HQ, T, D)` and `beta: (B, HQ, T)` already expanded to `HQ` in FP32/FP64.
    Returns `A: (B, HQ, T, T)` (unscaled, with strictly upper-triangular entries zeroed/masked later).
    """
    b, h, l, _ = q.shape
    bt = min(chunk_size, l)
    pad = (-l) % bt
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        w = F.pad(w, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))

    seq_len = q.shape[2]
    num_chunks = seq_len // bt
    w_beta = w * beta.unsqueeze(-1)
    qc = q.reshape(b, h, num_chunks, bt, -1)
    kc = k.reshape(b, h, num_chunks, bt, -1)
    wc = w.reshape(b, h, num_chunks, bt, -1)
    wbc = w_beta.reshape(b, h, num_chunks, bt, -1)

    mask = torch.triu(torch.ones(bt, bt, dtype=torch.bool, device=q.device), diagonal=0)
    eye = torch.eye(bt, dtype=q.dtype, device=q.device)
    t_mat = -(wbc @ wc.transpose(-1, -2)).masked_fill(mask, 0.0)
    for i in range(1, bt):
        row = t_mat[..., i, :]
        prev = t_mat[..., :, :i]
        updated = t_mat[..., i, :i] + (row.unsqueeze(-1) * prev).sum(dim=-2)
        t_mat = t_mat.clone()
        t_mat[..., i, :i] = updated
    t_mat = t_mat + eye

    twbk = t_mat @ (wbc @ kc.transpose(-1, -2)).masked_fill(mask, 0.0)
    qw = (qc @ wc.transpose(-1, -2)).tril()
    twb = t_mat @ wbc
    a_local = (qc @ kc.transpose(-1, -2)).tril() - qw @ twbk
    q_new = (qc - qw @ twb).reshape(b, h, seq_len, -1)
    k_new = (kc - twbk.transpose(-1, -2) @ wc).reshape(b, h, seq_len, -1)
    h_mat = wc.transpose(-1, -2) @ twb  # (B, HQ, num_chunks, D, D)

    a_rows: list[torch.Tensor] = []
    for i in range(num_chunks):
        blocks: list[torch.Tensor] = [a_local[:, :, i]]
        q_i = q_new[:, :, i * bt : (i + 1) * bt]
        for j in range(i - 1, -1, -1):
            k_j = k_new[:, :, j * bt : (j + 1) * bt]
            blocks.append(q_i @ k_j.transpose(-1, -2))
            q_i = q_i - q_i @ h_mat[:, :, j]
        # `blocks` is ordered [chunk i, chunk i-1, ..., chunk 0]; reverse to [0..i]
        blocks.reverse()
        if i + 1 < num_chunks:
            pad_right = q.new_zeros((b, h, bt, (num_chunks - 1 - i) * bt))
            blocks.append(pad_right)
        a_rows.append(torch.cat(blocks, dim=-1))
    a_full = torch.cat(a_rows, dim=-2)
    return a_full[:, :, :l, :l]


def _path_scores_backward_sweep(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact backward-sweep Householder PaTH logit matrix for `T_q <= T_k` (incremental decode).

    Computes `A[..., qi, s] = q_t (prod_{r=t,t-1,...,s+1} (I - beta_r w_r w_r^T)) k_s`
    for `t = (T_k - T_q) + qi` and `0 <= s <= t` in `O(T_q * T_k * D)` without padding.
    Fully out-of-place so autograd works cleanly.
    """
    b, h, t_q, _ = q.shape
    t_k = k.shape[2]
    start = t_k - t_q
    rows: list[torch.Tensor] = []
    for qi in range(t_q):
        t = start + qi
        q_cur = q[:, :, qi, :]  # (B, HQ, D)
        cols_rev: list[torch.Tensor] = []
        for s in range(t, -1, -1):
            cols_rev.append((q_cur * k[:, :, s, :]).sum(dim=-1))
            if s > 0:
                ws = w[:, :, s, :]
                bs = beta[:, :, s]
                coeff = bs * (q_cur * ws).sum(dim=-1)
                q_cur = q_cur - coeff.unsqueeze(-1) * ws
        cols_rev.reverse()
        row = torch.stack(cols_rev, dim=-1)  # (B, HQ, t + 1)
        if t + 1 < t_k:
            row = F.pad(row, (0, t_k - (t + 1)), value=0.0)
        rows.append(row)
    return torch.stack(rows, dim=-2)  # (B, HQ, T_q, T_k)


def path_attn_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    window: int | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact PyTorch PaTH / PaTH-FoX attention matching `fla/ops/path_attn/naive.py`.

    Supports both full-sequence chunked WY evaluation (`T_q == T_k`) and exact incremental
    decode (`T_q < T_k`, e.g. `T_q == 1`) via the backward-sweep Householder identity.

    Args:
        q: `[B, HQ, T_q, D]`
        k: `[B, H_kv, T_k, D]`
        v: `[B, H_kv, T_k, D_v]`
        w: `[B, H_kv, T_k, D]` (typically L2-normalized per head)
        beta: `[B, H_kv, T_k]` (typically `2 * sigmoid(...)`)
        g: optional `[B, HQ, T_k]` negative log-decay (FoX forget gate)
        scale: attention scale (defaults to `D ** -0.5`).
        attn_mask: optional bool or additive float mask broadcastable to `[B, HQ, T_q, T_k]`.
        doc_ids: optional `[B, T_k]` integer document IDs for packed sequence isolation.
        window: optional sliding window size (`q_pos - k_pos < window`).
        chunk_size: chunk size for WY full-sequence path (default `64`).

    Returns:
        `[B, HQ, T_q, D_v]` in `v.dtype`.
    """
    _, HQ, T_q, D = q.shape
    H_kv, T_k = k.shape[1], k.shape[2]
    if H_kv == 0 or HQ % H_kv != 0:
        raise ValueError(f"Query heads ({HQ}) must be divisible by KV heads ({H_kv}).")
    if T_q > T_k:
        raise ValueError(f"T_q ({T_q}) must not exceed T_k ({T_k}).")
    if scale is None:
        scale = D**-0.5

    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_f = q.to(calc_dtype)
    k_f = k.to(calc_dtype)
    v_f = v.to(calc_dtype)
    w_f = w.to(calc_dtype)
    beta_f = beta.to(calc_dtype)

    if HQ != H_kv:
        G = HQ // H_kv
        k_f = k_f.repeat_interleave(G, dim=1)
        v_f = v_f.repeat_interleave(G, dim=1)
        w_f = w_f.repeat_interleave(G, dim=1)
        beta_f = beta_f.repeat_interleave(G, dim=1)

    if T_q == T_k:
        scores = _path_scores_chunked_wy(q_f, k_f, w_f, beta_f, chunk_size=chunk_size)
    else:
        scores = _path_scores_backward_sweep(q_f, k_f, w_f, beta_f)

    # Match `fla/ops/path_attn/{naive,intra_chunk_preprocess_fwd,parallel_path_fwd}.py`:
    # `g_cumsum` is added inside the parentheses BEFORE multiplying by `scale`.
    if g is not None:
        gc = _doc_reset_cumsum(g.to(calc_dtype), doc_ids)
        gc_q = gc[:, :, T_k - T_q : T_k]
        scores = scores + (gc_q.unsqueeze(-1) - gc.unsqueeze(-2))

    scores = scores * scale
    allowed = _build_allowed_mask(T_q, T_k, q.device, window=window, doc_ids=doc_ids)
    scores = _apply_attn_mask(scores, allowed, attn_mask)
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_f)
    return out.to(v.dtype)


def path_attn_fla_or_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    doc_ids: torch.Tensor | None = None,
    window: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cached: bool = False,
    _force_torch: bool = False,
) -> torch.Tensor:
    """PaTH / PaTH-FoX attention dispatching to `fla.ops.path_attn.parallel_path_attn` on CUDA.

    Enforces `fla`'s strict FP32 contract for `w`, `beta`, and `g`, `head_dim in (16, 32, 64, 128)`,
    and `B = 1` flattening when `cu_seqlens` is provided.
    """
    B, HQ, T_q, D = q.shape
    H_kv, T_k = k.shape[1], k.shape[2]
    D_v = v.shape[-1]
    if scale is None:
        scale = D**-0.5

    if (
        not _force_torch
        and not cached
        and q.is_cuda
        and T_q == T_k
        and D in (16, 32, 64, 128)
        and D_v in (16, 32, 64, 128)
        and window is None
        and (attn_mask is None or cu_seqlens is not None)
        and (doc_ids is None or cu_seqlens is not None)
        and _path_attn_enabled()
    ):
        fn = _FLA_PATH_ATTN_CACHE if _FLA_PATH_ATTN_PROBED else fla_parallel_path_attn()
        if fn is not None:
            cdtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else q.dtype
            q_b = q.to(cdtype).transpose(1, 2).contiguous()
            k_b = k.to(cdtype).transpose(1, 2).contiguous()
            v_b = v.to(cdtype).transpose(1, 2).contiguous()
            w_b = w.transpose(1, 2).float().contiguous()
            beta_b = beta.transpose(1, 2).float().contiguous()
            g_b = g.transpose(1, 2).float().contiguous() if g is not None else None
            if cu_seqlens is not None:
                o, _ = fn(
                    q_b.reshape(1, B * T_q, HQ, D),
                    k_b.reshape(1, B * T_k, H_kv, D),
                    v_b.reshape(1, B * T_k, H_kv, D_v),
                    w_b.reshape(1, B * T_k, H_kv, D),
                    beta_b.reshape(1, B * T_k, H_kv),
                    g_b.reshape(1, B * T_k, HQ) if g_b is not None else None,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                    use_cache=False,
                )
                return o.reshape(B, T_q, HQ, D_v).transpose(1, 2).contiguous()
            o, _ = fn(
                q_b,
                k_b,
                v_b,
                w_b,
                beta_b,
                g_b,
                scale=scale,
                cu_seqlens=None,
                use_cache=False,
            )
            return o.transpose(1, 2).contiguous()

    return path_attn_torch(
        q,
        k,
        v,
        w,
        beta,
        g=g,
        scale=scale,
        attn_mask=attn_mask,
        doc_ids=doc_ids,
        window=window,
    )


__all__ = [
    "fla_parallel_forgetting_attn",
    "fla_parallel_path_attn",
    "forgetting_attn_fla_or_torch",
    "forgetting_attn_torch",
    "path_attn_fla_or_torch",
    "path_attn_torch",
    "prewarm_path_fox_probes",
]
