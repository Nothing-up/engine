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
    doc_meta: Any = None,
    mark_dynamic_fn: Any = None,
) -> Any:
    """Invoke model forward with optional aux losses, hidden-state return, and document-boundary metadata."""
    kw: dict[str, Any] = {}
    if return_hidden:
        kw["return_hidden"] = True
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
