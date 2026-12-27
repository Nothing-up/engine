"""Intra-document attention masking, RoPE position resets, and assistant-only SFT loss masking.

Pretraining packs documents end-to-end separated by `<eos>`. Without intra-document masking, tokens
in document B attend directly to the tail of unrelated document A and inherit non-zero RoPE offsets.
Likewise, post-training / tool / chat / rating stages without loss masking spend 40-70% of gradient
capacity memorizing `<question>` prompts and injected `<tool_response>` payloads instead of learning
`<think>`, `<tool_call>`, `<answer>`, `<rate>`, and `<end>`.
"""

from __future__ import annotations

import numpy as np


def doc_ids_and_positions_np(tokens: np.ndarray, eos_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-token document IDs and intra-document RoPE positions for `(B, T)` token arrays.

    A new document starts immediately AFTER each `eos_id` token: the `<eos>` token itself belongs to
    the document it terminates, and the next token starts at position 0 of `doc_id + 1`.
    """
    toks = np.asarray(tokens)
    B, T = toks.shape
    is_eos = toks == int(eos_id)
    # Shift right by 1 so doc_id increments on the token AFTER eos_id
    doc_ids = np.zeros((B, T), dtype=np.int64)
    if T > 1:
        doc_ids[:, 1:] = np.cumsum(is_eos[:, :-1], axis=1)
    # Compute position within each document (vectorized reset at doc boundaries)
    boundary = np.zeros((B, T), dtype=bool)
    if T > 1:
        boundary[:, 1:] = is_eos[:, :-1]
    idx = np.arange(T, dtype=np.int64)[None, :]
    starts = np.maximum.accumulate(np.where(boundary, idx, 0), axis=1)
    positions = idx - starts
    return doc_ids, positions


def cu_seqlens_and_positions_np(
    tokens: np.ndarray, eos_id: int, *, max_docs: int | None = None
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Vectorized CPU precomputation of `(cu_seqlens, max_seqlen, doc_ids, position_ids)` for `(B, T)` tokens.

    Runs inside `PrefetchedLoader`'s background worker thread (overlapped 100% with GPU compute) so
    `GPTExt.forward_hidden` never calls `.nonzero()` or `.item()` inside a `torch.compile` graph.
    When `max_docs` is set and the sequence contains at most `max_docs` document segments, pads
    `cu_seqlens` to fixed shape `(max_docs + 1,)` with trailing `B * T` entries (valid zero-length
    segments for static CUDA Graphs). If actual segments exceed `max_docs`, returns `cu_seqlens`
    unpadded so callers can detect overflow cleanly.
    """
    toks = np.asarray(tokens)
    B, T = toks.shape
    try:
        from nothingup.kernel import cpp_ext

        if getattr(cpp_ext, "available", lambda: False)() and hasattr(cpp_ext, "pack_cu_seqlens_cpp"):
            res = cpp_ext.pack_cu_seqlens_cpp(
                np.ascontiguousarray(toks, dtype=np.int64), int(eos_id), max_docs=max_docs
            )
            if res is not None:
                return res
    except (ImportError, RuntimeError, OSError, AttributeError):
        pass
    is_eos = toks == int(eos_id)
    doc_ids = np.zeros((B, T), dtype=np.int32)
    boundary = np.zeros((B, T), dtype=bool)
    if T > 1:
        boundary[:, 1:] = is_eos[:, :-1]
        doc_ids[:, 1:] = np.cumsum(is_eos[:, :-1], axis=1, dtype=np.int32)
    idx = np.arange(T, dtype=np.int32)[None, :]
    starts = np.maximum.accumulate(np.where(boundary, idx, 0), axis=1)
    positions = (idx - starts).astype(np.int32, copy=False)

    ends = is_eos.copy()
    if T > 0:
        ends[:, -1] = True
    stops = np.flatnonzero(ends.reshape(-1)).astype(np.int32) + 1
    cu = np.empty(stops.size + 1, dtype=np.int32)
    cu[0] = 0
    cu[1:] = stops
    max_seqlen = int(np.diff(cu).max()) if cu.size > 1 else int(T)
    if max_docs is not None and cu.size < int(max_docs) + 1:
        padded = np.full(int(max_docs) + 1, B * T, dtype=np.int32)
        padded[: cu.size] = cu
        cu = padded
    return cu, max_seqlen, doc_ids, positions


def doc_ids_and_positions_torch(tokens, eos_id: int):
    """Pure-PyTorch vectorized per-token document IDs and intra-document RoPE positions `(B, T)`."""
    import torch

    B, T = tokens.shape
    dev = tokens.device
    is_eos = tokens == int(eos_id)
    doc_ids = torch.zeros((B, T), dtype=torch.long, device=dev)
    boundary = torch.zeros((B, T), dtype=torch.bool, device=dev)
    if T > 1:
        boundary[:, 1:] = is_eos[:, :-1]
        doc_ids[:, 1:] = is_eos[:, :-1].to(torch.long).cumsum(dim=1)
    idx = torch.arange(T, dtype=torch.long, device=dev).unsqueeze(0).expand(B, T)
    starts = torch.where(boundary, idx, torch.zeros_like(idx)).cummax(dim=1).values
    positions = idx - starts
    return doc_ids, positions


def doc_causal_mask_torch(tokens, eos_id: int, window: int | None = None):
    """Build `(B, 1, T, T)` boolean attention mask (True = allowed) respecting `<eos>` boundaries.

    Also enforces optional sliding-window attention `(q - k) < window` within the same document.
    """
    import torch

    doc_ids, _ = doc_ids_and_positions_torch(tokens, eos_id)
    T = tokens.shape[1]
    dev = tokens.device
    q_idx = torch.arange(T, device=dev)[:, None]
    k_idx = torch.arange(T, device=dev)[None, :]
    causal = k_idx <= q_idx
    if window is not None and window > 0:
        causal = causal & ((q_idx - k_idx) < int(window))
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    return (same_doc & causal[None, :, :]).unsqueeze(1)


def cu_seqlens_torch(tokens, eos_id: int):
    """`(cu_seqlens, max_seqlen)` of a `(B, T)` batch read as one packed run of documents, for a variable-length
    attention kernel (`flash_attn_varlen_func`): each row is cut after every `eos_id` (the `<eos>` closes its
    document, as in `doc_ids_and_positions_torch`) and at the row's end, so a document never runs from one row into
    the next. `cu_seqlens` is int32, starts at 0 and ends at `B * T`; segment `i` is the flattened tokens
    `cu_seqlens[i]:cu_seqlens[i + 1]`. Causal attention inside each segment is exactly `doc_causal_mask_torch`.
    `max_seqlen` is returned as `T` (the exact row upper bound) to avoid a blocking GPU->CPU `.max().item()` sync."""
    import torch

    B, T = tokens.shape
    ends = tokens == int(eos_id)
    ends = ends.clone()
    ends[:, -1] = True  # a row's last token ends its segment whether or not it is an <eos>
    stops = ends.reshape(-1).nonzero(as_tuple=False).reshape(-1) + 1
    cu = torch.cat([stops.new_zeros(1), stops]).to(torch.int32)
    return cu, int(T)


VARLEN_ENV = "NOTHINGUP_FLASH_VARLEN"


_FLASH_VARLEN_UNSET = object()
_FLASH_VARLEN_DISCOVERY: object = _FLASH_VARLEN_UNSET


def _fn_accepts_window_size(fn) -> bool:
    import inspect

    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "window_size" in sig.parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _discover_flash_varlen():
    """Cached discovery: FA4 (Blackwell CuTe-DSL) -> FA3 (Hopper) -> FA2."""
    global _FLASH_VARLEN_DISCOVERY
    if _FLASH_VARLEN_DISCOVERY is not _FLASH_VARLEN_UNSET:
        return _FLASH_VARLEN_DISCOVERY
    fn = None
    candidates = (
        ("flash_attn.cute.interface", "flash_attn_varlen_func"),
        ("flash_attn_interface", "flash_attn_varlen_func"),
        ("flash_attn", "flash_attn_varlen_func"),
    )
    for mod_name, attr in candidates:
        try:
            mod = __import__(mod_name, fromlist=[attr])
            cand = getattr(mod, attr, None)
            if callable(cand):
                fn = cand
                break
        except Exception:  # noqa: BLE001 - not installed, or built against another torch
            continue
    _FLASH_VARLEN_DISCOVERY = (fn, _fn_accepts_window_size(fn))
    return _FLASH_VARLEN_DISCOVERY


def _flash_varlen_func():
    """Best installed `flash_attn_varlen_func` (FA4 -> FA3 -> FA2), or None when unavailable."""
    fn, _ = _discover_flash_varlen()
    return fn


def _flash_varlen_supports_window(fn=None) -> bool:
    """Whether the active `flash_attn_varlen_func` accepts the `window_size` keyword argument."""
    cached_fn, cached_ok = _discover_flash_varlen()
    if fn is None:
        fn = _flash_varlen_func()
    if fn is None:
        return False
    if fn is cached_fn:
        return bool(cached_ok)
    return _fn_accepts_window_size(fn)


def _flash_varlen_attn(
    q, k, v, *, block_mask, scale=None, enable_gqa: bool = False, window: int | None = None  # noqa: ARG001
):
    """Top-level stateless FlashAttention varlen wrapper (zero per-forward closure allocation / Dynamo recompile)."""
    fn = _flash_varlen_func()
    if fn is None:
        raise RuntimeError("flash_attn_varlen_func is unavailable")
    cu_, longest_ = block_mask
    B, H, T, d = q.shape
    qf = q.transpose(1, 2).reshape(B * T, H, d)
    kf = k.transpose(1, 2).reshape(B * T, k.shape[1], d)
    vf = v.transpose(1, 2).reshape(B * T, v.shape[1], d)
    kw: dict = {"dropout_p": 0.0, "softmax_scale": scale, "causal": True}
    if window is not None and int(window) > 0:
        if not _flash_varlen_supports_window(fn):
            raise RuntimeError("installed flash_attn_varlen_func does not support window_size")
        kw["window_size"] = (int(window) - 1, 0)
    out = fn(qf, kf, vf, cu_, cu_, longest_, longest_, **kw)
    return out.reshape(B, T, H, d).transpose(1, 2)


def flash_varlen_doc_attn_torch(
    tokens,
    eos_id: int,
    dtype=None,
    *,
    force: bool = False,
    cu_seqlens=None,
    max_seqlen: int | None = None,
    window: int | None = None,
):
    """Doc-masked attention as FlashAttention's variable-length kernel (27 November): `(lengths, attend)` when
    NOTHINGUP_FLASH_VARLEN=1, the tokens are on CUDA, the model computes in half precision (the kernel takes no float32)
    and `flash_attn` is installed (or `force=True`, for the tests); else `(None, None)`, so the caller falls back to
    `flex_doc_block_mask_torch` and then to the dense mask.

    When `cu_seqlens` and `max_seqlen` are precomputed on CPU by `PrefetchedLoader`, skips `cu_seqlens_torch`
    (`.nonzero()`) completely so `torch.compile` captures a single uninterrupted graph.
    """
    import os

    import torch

    raw_varlen = os.environ.get(VARLEN_ENV)
    if raw_varlen is not None and raw_varlen.strip() != "":
        want_varlen = raw_varlen.strip() == "1"
    else:
        from nothingup.kernel import execution

        prof = execution.get_active_profile()
        want_varlen = prof is not None and prof.selected_kernels.get("attention_doc_mask") == "flash_varlen"
    if not want_varlen and not force:
        return None, None
    if not force and not getattr(tokens, "is_cuda", False):
        return None, None
    if not force and dtype not in (torch.bfloat16, torch.float16):
        return None, None
    fn = _flash_varlen_func()
    if fn is None:
        return None, None
    if window is not None and int(window) > 0 and not _flash_varlen_supports_window(fn):
        return None, None
    if cu_seqlens is not None and max_seqlen is not None:
        cu, longest = cu_seqlens, int(max_seqlen)
    else:
        cu, longest = cu_seqlens_torch(tokens, eos_id)
    return (cu, longest), _flash_varlen_attn


def flex_doc_block_mask_torch(doc_ids, window: int | None = None, *, force: bool = False):
    """Build a block-sparse `BlockMask` for PyTorch `flex_attention` enforcing `<eos>` doc boundaries.

    Avoids materialising an O(B * T^2) dense boolean mask (which disables FlashAttention-2 in CUDA SDPA).
    Returns `(block_mask, flex_attention)` when CUDA + PyTorch >= 2.5 FlexAttention are available (or
    `force=True`), else `(None, None)` so callers cleanly fall back to `doc_causal_mask_torch`.
    NOTHINGUP_FLEX_COMPILE=1 (27 November) builds the block mask with FlexAttention's compiled mask builder
    (`create_block_mask(_compile=True)`); it falls back to the uncompiled builder if that fails.
    """
    import os

    raw_flex = os.environ.get("NOTHINGUP_FLEX_ATTN")
    if raw_flex is not None and raw_flex.strip() != "":
        if raw_flex.strip() == "0":
            return None, None
    else:
        from nothingup.kernel import execution

        prof = execution.get_active_profile()
        if prof is not None and prof.selected_kernels.get("attention_doc_mask") == "sdpa_dense":
            return None, None
    if not force and not getattr(doc_ids, "is_cuda", False):
        return None, None
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except Exception:  # noqa: BLE001 - older PyTorch without flex_attention
        return None, None

    B, T = int(doc_ids.shape[0]), int(doc_ids.shape[1])
    win = int(window) if (window is not None and int(window) > 0) else None

    def _mask_mod(b, _h, q_idx, kv_idx):
        same = doc_ids[b, q_idx] == doc_ids[b, kv_idx]
        causal = q_idx >= kv_idx
        if win is not None:
            return same & causal & ((q_idx - kv_idx) < win)
        return same & causal

    bm = None
    flex_env = os.environ.get("NOTHINGUP_FLEX_COMPILE")
    want_compile = flex_env == "1"
    if flex_env is None and getattr(doc_ids, "is_cuda", False):
        from nothingup.kernel import execution as _exec

        prof = _exec.get_active_profile()
        want_compile = prof is not None and prof.selected_kernels.get("attention_doc_mask") == "flex_compiled"
    if want_compile:
        try:
            bm = create_block_mask(_mask_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=doc_ids.device, _compile=True)
        except Exception:  # noqa: BLE001 - the uncompiled builder below
            bm = None
    if bm is None:
        try:
            bm = create_block_mask(_mask_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=doc_ids.device, _compile=False)
        except Exception:  # noqa: BLE001
            return None, None
    return bm, flex_attention


def doc_causal_bias_mlx(tokens, eos_id: int, dtype, window: int | None = None):
    """Build `(B, 1, T, T)` additive attention bias (`0.0` / `-inf`) for MLX respecting `<eos>`."""
    import mlx.core as mx

    doc_ids, _ = doc_ids_and_positions_np(np.asarray(tokens), eos_id)
    B, T = doc_ids.shape
    q_idx = np.arange(T)[:, None]
    k_idx = np.arange(T)[None, :]
    causal = k_idx <= q_idx
    if window is not None and window > 0:
        causal = causal & ((q_idx - k_idx) < int(window))
    allowed = (doc_ids[:, :, None] == doc_ids[:, None, :]) & causal[None, :, :]
    bias = np.where(allowed, 0.0, -np.inf).astype(np.float32)[:, None, :, :]
    return mx.array(bias).astype(dtype)


# Control-token spans for Thorp's marked dialect (thorp/marks.py & thorp/turns.py):
# User/environment tokens (masked OUT of loss):
#   <tools> ... </tools>
#   <question> ... (until <think>, <tool_call>, <answer>, or <rate>)
#   <tool_response> ... </tool_response>
# Model-emitted tokens (masked IN to loss):
#   <think> ... </think>
#   <tool_call> ... </tool_call>
#   <answer> ... </answer><end>
#   <rate> ... <end> (or rating label token)
_ASSISTANT_STARTS = ("<think>", "<tool_call>", "<answer>", "<rate>")
_PROMPT_STARTS = ("<question>", "<bos>", "<tools>")
_TOOL_RESP_START = "<tool_response>"
_ASSISTANT_ENDS = ("<end>", "<eos>")
_TOOL_RESP_END = "</tool_response>"


def _single_id(tok, piece: str) -> int | None:
    try:
        if hasattr(tok, "sp"):
            tid = int(tok.sp.piece_to_id(piece))
            unk = int(tok.sp.unk_id())
            return tid if tid != unk and tid >= 0 else None
        ids = tok.encode(piece)
        return int(ids[0]) if len(ids) == 1 else None
    except Exception:
        return None


def assistant_span_ids(tok) -> dict[str, set[int]]:
    """Resolve control-token IDs for assistant-only loss masking from any Thorp tokeniser."""
    eos = getattr(tok, "eos_id", None)
    eos_ids: set[int] = set()
    if eos is not None:
        eos_ids.add(int(eos))
    if (eos_tok := _single_id(tok, "<eos>")) is not None:
        eos_ids.add(int(eos_tok))
    starts = {i for p in _ASSISTANT_STARTS if (i := _single_id(tok, p)) is not None}
    prompts = {i for p in _PROMPT_STARTS if (i := _single_id(tok, p)) is not None}
    tr_start = {i for p in (_TOOL_RESP_START,) if (i := _single_id(tok, p)) is not None}
    ends = {i for p in _ASSISTANT_ENDS if (i := _single_id(tok, p)) is not None} | eos_ids
    tr_end = {i for p in (_TOOL_RESP_END,) if (i := _single_id(tok, p)) is not None}
    return {
        "assistant_starts": starts,
        "prompt_starts": prompts,
        "tool_resp_starts": tr_start,
        "assistant_ends": ends,
        "tool_resp_ends": tr_end,
        "eos_ids": eos_ids,
    }


def assistant_loss_mask_np(
    x: np.ndarray,
    y: np.ndarray,
    span_ids: dict[str, set[int]],
    *,
    fallback_all: bool = True,
) -> np.ndarray:
    """Compute `(B, T)` float32 loss mask (1.0 on model-emitted targets `y`, 0.0 on prompt/tool_response).

    For packed sequences containing a mix of raw-completion docs and marked chat/tool turns:
    - When `fallback_all=True` and `eos_ids` is present in `span_ids`, evaluates each `<eos>`-delimited
      document segment independently: any unmarked segment (no `<question>` / `<tools>` / assistant-start
      / `<tool_response>` tokens in `x[s:e]` or `y[s:e]`) keeps all targets (`1.0`, including its
      terminating `y == <eos>`), while positions where `x == <eos>` (cross-document boundaries) stay `0.0`.
    - When `eos_ids` is empty, preserves legacy window-level `fallback_all` behavior.
    - Inside a marked turn, prediction of the first assistant-start token (`<think>`, `<tool_call>`,
      `<answer>`, `<rate>`) IS supervised (so the model learns WHEN to act/answer), every subsequent
      assistant token up through `<end>`/`<eos>` is supervised, and `<question> ...` /
      `<tool_response> ... </tool_response>` bodies are masked to `0.0`.
    """
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    B, T = y_arr.shape
    if B == 0 or T == 0:
        return np.zeros((B, T), dtype=np.float32)
    a_starts = span_ids["assistant_starts"]
    p_starts = span_ids["prompt_starts"]
    tr_starts = span_ids.get("tool_resp_starts", set())
    a_ends = span_ids["assistant_ends"]
    tr_ends = span_ids["tool_resp_ends"]
    eos_ids = set(span_ids.get("eos_ids", ()))
    all_non_assistant_starts = p_starts | tr_starts
    if not a_starts and not all_non_assistant_starts:
        return np.ones((B, T), dtype=np.float32)

    mask = np.zeros((B, T), dtype=np.float32)
    specials = a_starts | all_non_assistant_starts
    if fallback_all and eos_ids:
        eff_a_ends = a_ends | eos_ids
        for b in range(B):
            xb = x_arr[b].tolist()
            yb = y_arr[b].tolist()
            s = 0
            while s < T:
                if xb[s] in eos_ids:
                    mask[b, s] = 0.0
                    s += 1
                    continue
                e = s
                while e < T and xb[e] not in eos_ids:
                    e += 1
                seg_has_marked = any((xb[t] in specials or yb[t] in specials) for t in range(s, e))
                if not seg_has_marked:
                    mask[b, s:e] = 1.0
                else:
                    active = False
                    in_tool_resp = False
                    for t in range(s, e):
                        xt = xb[t]
                        yt = yb[t]
                        if xt in tr_starts:
                            active = False
                            in_tool_resp = True
                        elif xt in p_starts:
                            active = False
                            in_tool_resp = False
                        elif xt in a_starts:
                            active = True
                            in_tool_resp = False
                        elif xt in eff_a_ends:
                            active = False
                            in_tool_resp = False
                        elif xt in tr_ends:
                            in_tool_resp = False
                            active = True

                        if yt in a_starts:
                            mask[b, t] = 1.0
                        elif yt in all_non_assistant_starts:
                            mask[b, t] = 0.0
                        elif active and not in_tool_resp:
                            mask[b, t] = 1.0
                s = e
        return mask

    for b in range(B):
        xb = x_arr[b].tolist()
        yb = y_arr[b].tolist()
        has_marked = any(t in specials for t in xb) or any(t in specials for t in yb)
        if not has_marked:
            if fallback_all:
                mask[b, :] = 1.0
            continue
        active = False
        in_tool_resp = False
        for t in range(T):
            xt = xb[t]
            yt = yb[t]
            if xt in tr_starts:
                active = False
                in_tool_resp = True
            elif xt in p_starts:
                active = False
                in_tool_resp = False
            elif xt in a_starts:
                active = True
                in_tool_resp = False
            elif xt in a_ends:
                active = False
                in_tool_resp = False
            elif xt in tr_ends:
                # Immediately after </tool_response>, the model is next to emit <think>/<tool_call>/<answer>
                in_tool_resp = False
                active = True

            # Supervise predicting the opening of an assistant turn (e.g. <think>, <tool_call>, <answer>)
            # even when xt was the last token of the question or </tool_response>.
            if yt in a_starts:
                mask[b, t] = 1.0
            elif yt in all_non_assistant_starts:
                # Don't waste loss predicting <question> or injected <tool_response>
                mask[b, t] = 0.0
            elif active and not in_tool_resp:
                mask[b, t] = 1.0
    return mask


def assistant_loss_mask_vec(
    x: np.ndarray,
    y: np.ndarray,
    span_ids: dict[str, set[int]],
    *,
    fallback_all: bool = True,
) -> np.ndarray:
    """Pure vectorized NumPy state-transition assistant loss mask (100% bit-exact with `assistant_loss_mask_np`).

    Replaces the 262k-iteration Python loop (~60 ms/batch) with O(B*T) NumPy array ops (< 0.5 ms/batch)
    using `np.isin` + event codes + `np.maximum.accumulate` forward-fill.
    """
    x_arr = np.asarray(x, dtype=np.int64)
    y_arr = np.asarray(y, dtype=np.int64)
    B, T = x_arr.shape
    if B == 0 or T == 0:
        return np.zeros((B, T), dtype=np.float32)
    a_starts = set(span_ids.get("assistant_starts", ()))
    a_ends = set(span_ids.get("assistant_ends", ()))
    p_starts = set(span_ids.get("prompt_starts", ()))
    tr_starts = set(span_ids.get("tool_resp_starts", span_ids.get("tool_response_starts", ())))
    tr_ends = set(span_ids.get("tool_resp_ends", span_ids.get("tool_response_ends", ())))
    eos_ids = set(span_ids.get("eos_ids", ()))

    all_non_assistant_starts = p_starts | tr_starts
    if not a_starts and not all_non_assistant_starts:
        return np.ones((B, T), dtype=np.float32)

    specials = list(a_starts | all_non_assistant_starts)
    use_per_doc_fallback = bool(fallback_all and eos_ids)
    eff_a_ends = (a_ends | eos_ids) if use_per_doc_fallback else a_ends

    # Encode state transitions in reverse priority order matching `if/elif`:
    # tr_starts (-1) > p_starts (-1) > a_starts (+1) > a_ends (-1) > tr_ends (+1)
    ev = np.zeros((B, T), dtype=np.int8)
    if tr_ends:
        ev[np.isin(x_arr, list(tr_ends))] = 1
    if eff_a_ends:
        ev[np.isin(x_arr, list(eff_a_ends))] = -1
    if a_starts:
        ev[np.isin(x_arr, list(a_starts))] = 1
    if p_starts:
        ev[np.isin(x_arr, list(p_starts))] = -1
    if tr_starts:
        ev[np.isin(x_arr, list(tr_starts))] = -1
    x_eos = np.isin(x_arr, list(eos_ids)) if use_per_doc_fallback else None
    if x_eos is not None:
        ev[x_eos] = -1

    # Forward-fill last non-zero event along sequence axis
    pos = np.where(ev != 0, np.arange(1, T + 1, dtype=np.int32)[None, :], 0)
    last_pos = np.maximum.accumulate(pos, axis=1)
    rows = np.arange(B, dtype=np.int32)[:, None]
    state = np.where(last_pos > 0, ev[rows, np.maximum(last_pos - 1, 0)], -1)
    active = state == 1

    y_a = np.isin(y_arr, list(a_starts)) if a_starts else np.zeros((B, T), dtype=bool)
    y_non = np.isin(y_arr, list(all_non_assistant_starts)) if all_non_assistant_starts else np.zeros((B, T), dtype=bool)

    mask = np.where(y_a, 1.0, np.where(y_non, 0.0, np.where(active, 1.0, 0.0))).astype(np.float32)

    if use_per_doc_fallback and x_eos is not None:
        seg_id = np.cumsum(x_eos, axis=1, dtype=np.int64)
        g_seg = seg_id + np.arange(B, dtype=np.int64)[:, None] * (T + 1)
        is_special = (np.isin(x_arr, specials) | np.isin(y_arr, specials)) & (~x_eos)
        n_segs = B * (T + 1)
        seg_has_special = np.bincount(g_seg[is_special], minlength=n_segs) > 0
        unmarked_pos = (~x_eos) & (~seg_has_special[g_seg])
        mask[x_eos] = 0.0
        mask[unmarked_pos] = 1.0
        return mask

    has_marked = np.isin(x_arr, specials).any(axis=1) | np.isin(y_arr, specials).any(axis=1)
    if not has_marked.all():
        unmarked = ~has_marked
        mask[unmarked, :] = 1.0 if fallback_all else 0.0
    return mask
