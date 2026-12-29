"""Pure, framework-agnostic training loop helpers shared by `train_torch` and unit tests.

Zero `torch` / `mlx` imports at module load time so curriculum segmentation, forward kwargs
assembly, and loss-mask prep can be unit-tested on any CPU/macOS CI runner.
"""

from __future__ import annotations

from typing import Any


def call_model_forward(
    fwd: Any,
    x_in: Any,
    *,
    has_aux: bool,
    aux_sink: list[Any],
    doc_eos_id: int | None = None,
    want_compile: bool = False,
    return_hidden: bool = False,
    apply_embed_down: bool = True,
    doc_meta: Any = None,
    mark_dynamic_fn: Any = None,
) -> Any:
    """Invoke model forward with optional aux losses, hidden-state return, and document-boundary metadata."""
    kw: dict[str, Any] = {}
    if return_hidden:
        kw["return_hidden"] = True
        if not apply_embed_down:
            kw["apply_embed_down"] = False
    if has_aux:
        kw["return_aux"] = True
    if doc_eos_id is not None:
        kw["eos_id"] = doc_eos_id
        if doc_meta is not None:
            cu_s, max_s, d_ids, p_ids = doc_meta
            if want_compile and cu_s is not None and mark_dynamic_fn is not None:
                mark_dynamic_fn(cu_s, 0)
            kw["position_ids"] = p_ids
            kw["doc_ids"] = d_ids
            kw["cu_seqlens"] = cu_s
            kw["max_seqlen"] = max_s
    out = fwd(x_in, **kw)
    if has_aux:
        out, aux = out
        aux_sink.append(aux)
    return out


def compute_curriculum_segments(
    start: int,
    total: int,
    curriculum_ctrl: Any = None,
) -> list[tuple[int, int]]:
    """Compute ordered `[seg_start, seg_end)` step windows covering remaining curriculum phases."""
    if curriculum_ctrl is not None and getattr(curriculum_ctrl, "phases", None):
        return [
            (max(start, int(ph.start_step)), min(total, int(ph.end_step)))
            for ph in curriculum_ctrl.phases
            if int(ph.end_step) > start and int(ph.start_step) < total
        ]
    return [(start, total)] if start < total else []


def next_oom_micro_batch(cur_mb: int, *, cur_ctx: int, total_step_tokens: int) -> int | None:
    """Compute the next valid halved micro-batch (tokens) after a CUDA OOM, down to `cur_ctx`.

    Guarantees exact divisibility of `total_step_tokens` and `cur_ctx` so gradient accumulation stays
    mathematically equivalent to the original step without changing `batch_tokens` or `run_id`.
    """
    if cur_ctx <= 0 or cur_mb <= cur_ctx or total_step_tokens <= 0:
        return None
    cand = cur_mb // 2
    while cand >= cur_ctx:
        if cand % cur_ctx == 0 and total_step_tokens % cand == 0:
            return cand
        if cand % 2 != 0:
            break
        cand //= 2
    return None


def run_with_oom_backoff(
    fn,
    *,
    cur_mb: int,
    cur_ctx: int,
    total_step_tokens: int,
    step: int,
    allow_backoff: bool,
    oom_types: tuple[type[BaseException], ...],
    on_oom_reset=None,
    on_update_mb=None,
    log=None,
    max_halvings: int = 8,
):
    """Run `fn(micro_batch_tokens)` with in-process CUDA OOM auto-backoff on step 0 or context transitions.

    On catching `oom_types`, clears gradients/cache via `on_oom_reset()`, halves `micro_batch` up to
    `max_halvings` times (down to `cur_ctx`), updates caller micro-batch state via `on_update_mb(next_mb)`,
    and retries the exact same step in-process.
    """
    halvings = 0
    mb = int(cur_mb)
    while True:
        try:
            return fn(mb)
        except oom_types:
            if not allow_backoff or halvings >= max_halvings:
                raise
            nxt = next_oom_micro_batch(mb, cur_ctx=cur_ctx, total_step_tokens=total_step_tokens)
            if nxt is None:
                raise
            halvings += 1
            if log is not None:
                log(
                    f"step {step} CUDA OOM at micro_batch={mb}; clearing cache and halving "
                    f"micro_batch -> {nxt} (in-process recovery {halvings}/{max_halvings})"
                )
            if on_oom_reset is not None:
                on_oom_reset()
            mb = nxt
            if on_update_mb is not None:
                on_update_mb(mb)
