"""Asynchronous CPU-pinned checkpoint writer for single-writer PyTorch training.

Synchronously detaches and clones state tensors into immutable CPU memory (so in-place
optimizer steps on the training thread can never corrupt an in-flight save), then runs
disk serialization and any follow-up upload/callback on a bounded single background thread.
Background exceptions are never swallowed: they are re-raised on the next `submit()` or `flush()`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import torch


def _clone_leaf(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        t = value.detach()
        if t.is_cuda:
            cpu = torch.empty_like(t, device="cpu", pin_memory=True)
            cpu.copy_(t, non_blocking=False)
            return cpu
        return t.cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: _clone_leaf(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_leaf(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_leaf(v) for v in value)
    return value


def clone_tensors_to_cpu(tensors: Any) -> Any:
    """Return an immutable CPU snapshot of a tensor dict (or nested container of tensors/ndarrays)."""
    if tensors is None:
        return None
    return _clone_leaf(tensors)


class AsyncCheckpointWriter:
    """Single-background-thread (`max_pending=1`) checkpoint serializer with immutable CPU snapshots."""

    def __init__(self, *, name: str = "nothingup-async-ckpt") -> None:
        self._name = name
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._last_result: Any = None

    def _raise_if_failed(self) -> None:
        with self._lock:
            err = self._error
            self._error = None
        if err is not None:
            raise err

    def submit(
        self,
        save_fn: Callable[..., Any],
        tensors_to_clone: Any,
        *args: Any,
        on_complete: Callable[[Any], None] | None = None,
        **kwargs: Any,
    ) -> None:
        """Clone `tensors_to_clone` synchronously to CPU, then execute `save_fn` in the background.

        Blocks briefly if the previous background save is still running (`max_pending=1`), and
        re-raises any exception from the previous save before launching the next one.
        """
        self.flush()
        snapshot = clone_tensors_to_cpu(tensors_to_clone)

        def _worker() -> None:
            try:
                res = save_fn(snapshot, *args, **kwargs)
                with self._lock:
                    self._last_result = res
                if on_complete is not None:
                    on_complete(res)
            except BaseException as exc:  # noqa: BLE001 - re-raised on main thread in submit()/flush()
                with self._lock:
                    self._error = exc

        th = threading.Thread(target=_worker, daemon=True, name=self._name)
        with self._lock:
            self._thread = th
        th.start()

    def flush(self) -> Any:
        """Wait for any in-flight save to finish and re-raise any background exception."""
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None:
            th.join()
        self._raise_if_failed()
        with self._lock:
            return self._last_result

    def __enter__(self) -> AsyncCheckpointWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.flush()
