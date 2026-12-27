"""Static micro-step CUDA Graph capture & replay runner (`CudaGraphMicroStepRunner`).

Designed for clean unit testability on CPU (via optional `graph_cls` / `stream_cls` injection) and
zero-overhead capture/replay on CUDA:
  - State machine: `"idle"` -> `"warmup"` (`warmup_steps` eager runs on side stream) -> `"captured"`
  - Re-arms cleanly via `reset()` on shape changes (curriculum phase transitions), OOM backoff, QAT,
    or FP8 toggles.
  - Bypasses the captured graph for a single micro-step on rare `cu_seqlens` length overflows without
    destroying the captured graph.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import torch


def _clone_doc_meta(doc_meta: Any, max_seqlen: int) -> Any:
    if doc_meta is None:
        return None
    if not isinstance(doc_meta, (tuple, list)):
        return doc_meta
    items: list[Any] = []
    for idx, el in enumerate(doc_meta):
        if isinstance(el, torch.Tensor):
            items.append(el.detach().clone())
        elif idx == 1 and isinstance(el, int):
            # Pin max_seqlen to context length T (valid upper bound for FlashAttention varlen replay).
            items.append(int(max_seqlen))
        else:
            items.append(el)
    return tuple(items) if isinstance(doc_meta, tuple) else items


def _copy_doc_meta(dst: Any, src: Any, *, non_blocking: bool) -> None:
    if dst is None or src is None:
        return
    for d_el, s_el in zip(dst, src, strict=True):
        if isinstance(d_el, torch.Tensor) and isinstance(s_el, torch.Tensor):
            d_el.copy_(s_el, non_blocking=non_blocking)


def _doc_meta_signature(doc_meta: Any) -> Any:
    if doc_meta is None:
        return None
    if not isinstance(doc_meta, (tuple, list)):
        return ("other", type(doc_meta).__name__)
    sig_items: list[Any] = []
    for idx, el in enumerate(doc_meta):
        if isinstance(el, torch.Tensor):
            sig_items.append(("t", tuple(el.shape), el.dtype, el.device))
        elif idx == 1 and isinstance(el, int):
            # Ignore exact int max_seqlen so varying document lengths reuse the captured graph.
            sig_items.append(("max_seqlen_int",))
        elif el is None:
            sig_items.append(None)
        else:
            sig_items.append(("v", type(el).__name__, el))
    return tuple(sig_items)


def _clone_outputs(out: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        out[0].detach().clone(),
        out[1].detach().clone(),
        out[2].detach().clone(),
    )


class CudaGraphMicroStepRunner:
    """Captures and replays a single static-shape training micro-step (`forward + loss + backward + drain`)."""

    def __init__(
        self,
        *,
        warmup_steps: int = 3,
        static_cu_seqlens_len: int | None = None,
        graph_cls: type[Any] | None = None,
        stream_cls: type[Any] | None = None,
    ) -> None:
        self.warmup_steps = max(0, int(warmup_steps))
        self.static_cu_seqlens_len = (
            int(static_cu_seqlens_len) if static_cu_seqlens_len is not None and int(static_cu_seqlens_len) > 0 else None
        )
        self._graph_cls_override = graph_cls
        self._stream_cls_override = stream_cls

        self.state: str = "idle"
        self._warmup_done: int = 0
        self._sig: tuple[Any, ...] | None = None
        self._stream: Any = None
        self._graph: Any = None
        self._static_x: torch.Tensor | None = None
        self._static_y: torch.Tensor | None = None
        self._static_doc_meta: Any = None
        self._static_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        self.captures: int = 0
        self.replays: int = 0
        self.recaptures: int = 0
        self.fallbacks: int = 0
        self._disabled: bool = False
        self.disable_reason: str | None = None

    def can_use(self, x: torch.Tensor | None, y: torch.Tensor | None, doc_meta: Any = None) -> bool:
        """Return False when disabled, `doc_meta.cu_seqlens` overflows `static_cu_seqlens_len`, or inputs are missing."""
        if self._disabled or x is None or y is None:
            return False
        if doc_meta is not None and isinstance(doc_meta, (tuple, list)) and len(doc_meta) >= 1:
            cu = doc_meta[0]
            if isinstance(cu, torch.Tensor) and self.static_cu_seqlens_len is not None:
                if int(cu.numel()) != self.static_cu_seqlens_len:
                    return False
        return True

    def _signature(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        doc_meta: Any,
        extra_sig: Any = None,
    ) -> tuple[Any, ...]:
        return (
            tuple(x.shape),
            x.dtype,
            x.device,
            tuple(y.shape),
            y.dtype,
            y.device,
            _doc_meta_signature(doc_meta),
            extra_sig,
        )

    def _ensure_stream(self, device: torch.device) -> Any:
        if self._stream is not None:
            return self._stream
        if self._stream_cls_override is not None:
            self._stream = self._stream_cls_override(device) if device.type == "cuda" else self._stream_cls_override()
            return self._stream
        if device.type == "cuda" and torch.cuda.is_available():
            self._stream = torch.cuda.Stream(device=device)
        else:
            self._stream = None
        return self._stream

    def _stream_ctx(self, device: torch.device):
        stream = self._ensure_stream(device)
        if stream is None:
            return contextlib.nullcontext()
        if self._stream_cls_override is None and device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.stream(stream)
        if hasattr(stream, "__enter__") and hasattr(stream, "__exit__"):
            return stream
        return contextlib.nullcontext()

    def _make_graph(self) -> Any:
        if self._graph_cls_override is not None:
            return self._graph_cls_override()
        return torch.cuda.CUDAGraph()

    def reset(self) -> None:
        """Tear down any captured graph and static buffers, returning to `'idle'`."""
        if self._graph is not None and hasattr(self._graph, "reset"):
            try:
                self._graph.reset()
            except Exception:  # noqa: BLE001 - safe teardown across mocks/CUDA contexts
                pass
        self._graph = None
        self._static_x = None
        self._static_y = None
        self._static_doc_meta = None
        self._static_out = None
        self._sig = None
        self._warmup_done = 0
        self.state = "idle"

    def run_micro_step(
        self,
        step_fn: Callable[[torch.Tensor, torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        x: torch.Tensor,
        y: torch.Tensor,
        doc_meta: Any = None,
        *,
        extra_sig: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one micro-step through warmup -> capture -> replay, with transparent overflow fallback."""
        if not self.can_use(x, y, doc_meta):
            self.fallbacks += 1
            return step_fn(x, y, doc_meta)

        sig = self._signature(x, y, doc_meta, extra_sig=extra_sig)
        if self._sig is not None and sig != self._sig:
            self.reset()
            self.recaptures += 1

        use_real_cuda = (
            self._graph_cls_override is None
            and self._stream_cls_override is None
            and x.is_cuda
            and torch.cuda.is_available()
        )
        non_blocking = bool(x.is_cuda)

        if self.state == "idle":
            max_seq = int(x.shape[1]) if x.ndim >= 2 else int(x.numel())
            self._static_x = x.detach().clone()
            self._static_y = y.detach().clone()
            self._static_doc_meta = _clone_doc_meta(doc_meta, max_seq)
            self._sig = sig
            self._warmup_done = 0
            self.state = "warmup"
        else:
            assert self._static_x is not None and self._static_y is not None
            self._static_x.copy_(x, non_blocking=non_blocking)
            self._static_y.copy_(y, non_blocking=non_blocking)
            _copy_doc_meta(self._static_doc_meta, doc_meta, non_blocking=non_blocking)

        assert self._static_x is not None and self._static_y is not None

        if self.state == "warmup":
            if self._warmup_done < self.warmup_steps:
                if use_real_cuda:
                    cur_stream = torch.cuda.current_stream(x.device)
                    side = self._ensure_stream(x.device)
                    side.wait_stream(cur_stream)
                    with torch.cuda.stream(side):
                        out = step_fn(self._static_x, self._static_y, self._static_doc_meta)
                    cur_stream.wait_stream(side)
                else:
                    with self._stream_ctx(x.device):
                        out = step_fn(self._static_x, self._static_y, self._static_doc_meta)
                self._warmup_done += 1
                return _clone_outputs(out)

            # Capture step (`_warmup_done == warmup_steps`)
            graph = self._make_graph()
            if use_real_cuda:
                side = self._ensure_stream(x.device)
                cur_stream = torch.cuda.current_stream(x.device)
                side.wait_stream(cur_stream)
                try:
                    with torch.cuda.graph(graph, stream=side):
                        out_cap = step_fn(self._static_x, self._static_y, self._static_doc_meta)
                    # CUDA graph capture only records kernels without executing them; replay once on `side`
                    # so the capture micro-step produces live outputs and drains real gradients into `FlatGradBuffer`.
                    with torch.cuda.stream(side):
                        graph.replay()
                    cur_stream.wait_stream(side)
                except RuntimeError as exc:
                    # Stream capture can be invalidated by e.g. torch.compile + selective_ckpt host syncs.
                    # Tear down cleanly and fall back to eager/compiled execution without aborting training.
                    self.reset()
                    self._disabled = True
                    self.disable_reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
                    self.fallbacks += 1
                    return step_fn(x, y, doc_meta)
            else:
                with self._stream_ctx(x.device):
                    graph.capture_begin()
                    try:
                        out_cap = step_fn(self._static_x, self._static_y, self._static_doc_meta)
                    finally:
                        graph.capture_end()
            self._graph = graph
            self._static_out = out_cap
            self.state = "captured"
            self.captures += 1
            return _clone_outputs(out_cap)

        # Replay step
        assert self._graph is not None and self._static_out is not None
        if use_real_cuda:
            side = self._ensure_stream(x.device)
            cur_stream = torch.cuda.current_stream(x.device)
            side.wait_stream(cur_stream)
            with torch.cuda.stream(side):
                self._graph.replay()
            cur_stream.wait_stream(side)
        else:
            with self._stream_ctx(x.device):
                self._graph.replay()
        self.replays += 1
        return _clone_outputs(self._static_out)
