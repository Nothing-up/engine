"""Lightweight `Protocol` interfaces injected into `nothingup.kernel` (Layer 0) by upper layers.

Keeps `nothingup.kernel` completely decoupled from database (`sqlalchemy`/`psycopg`), web (`fastapi`),
and corpus-intake (`spacy`/`nltk`) packages.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# Canonical Thorp / Qwen-3 turn & tool-calling special tokens (pure constants in Layer 0 so
# RL/post-training kernels never need to import `nothingup.corpus.marks`).
MARKS: tuple[str, ...] = (
    "<bos>",
    "<eos>",
    "<question>",
    "<answer>",
    "<end>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)
TOOLS_OPEN, TOOLS_CLOSE = "<tools>", "</tools>"
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE = "<tool_response>", "</tool_response>"
QUESTION_OPEN, QUESTION_CLOSE = "<question>", "</question>"
ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
END = "<end>"


@dataclass
class KernelServices:
    """Dependency-injection bundle supplied by upper layers (`viable`/`app`) to `nothingup.kernel` trainers."""

    metrics_sink: MetricsSink | None = None
    evaluator_runner: Callable[..., Any] | None = None
    provenance_hook: Callable[..., Any] | None = None
    gate_hook: Callable[..., Any] | None = None
    preset_resolver: Callable[..., Any] | None = None


@runtime_checkable
class MetricsSink(Protocol):
    """Recorder interface implemented by `PgLedger` and `ShipLog` in `nothingup.viable`."""

    def run(self, row: dict[str, Any]) -> None: ...
    def metrics(self, run_id: str, step: int, values: dict[str, float]) -> None: ...
    def evals(self, rows: Iterable[dict[str, Any]]) -> None: ...
    def artifact(
        self, run_id: str, step: int, kind: str, path: str = "", sha1: str = "", text: str = ""
    ) -> None: ...
    def truncate_after(self, run_id: str, step: int) -> None: ...
    def clear_step(
        self, run_id: str, step: int, tables: tuple[str, ...] = ("evals",), sets: Any = None
    ) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class BookResolver(Protocol):
    """Resolves a shelf CSV path into `(book_ids, warnings)`."""

    def __call__(self, list_path: str) -> tuple[list[str], list[str]]: ...


@runtime_checkable
class CheckpointStore(Protocol):
    """Optional cloud/remote checkpoint upload & fetch interface."""

    def upload(self, local_dir: Path, remote_prefix: str) -> None: ...
    def download(self, remote_prefix: str, local_dir: Path) -> bool: ...


@runtime_checkable
class StopSignal(Protocol):
    """Cooperative stop/recall signal checked between training steps."""

    def should_stop(self) -> bool: ...


class LazyModule:
    """Deferred module reference for cross-layer runtime hooks without eager upward imports."""

    def __init__(self, target: str):
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_mod", None)

    def _load(self):
        mod = object.__getattribute__(self, "_mod")
        if mod is None:
            import importlib

            mod = importlib.import_module(object.__getattribute__(self, "_target"))
            object.__setattr__(self, "_mod", mod)
        return mod

    def __getattr__(self, name: str):
        return getattr(self._load(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._load(), name, value)


def lazy_module(target: str) -> Any:
    return LazyModule(target)


_HOOKS: dict[str, Any] = {}
_HOOK_LOADER: Callable[[str], None] | None = None


def set_hook_loader(loader: Callable[[str], None]) -> None:
    """Register an on-demand loader called only when an unregistered hook is requested."""
    global _HOOK_LOADER
    _HOOK_LOADER = loader


def register_hook(name: str, fn: Any) -> None:
    """Register a runtime provider callback injected from an upper layer into `nothingup.kernel`."""
    _HOOKS[name] = fn


def get_hook(name: str) -> Any | None:
    """Retrieve a registered upper-layer callback, or None when running standalone in `nothingup.kernel`."""
    fn = _HOOKS.get(name)
    if fn is None and _HOOK_LOADER is not None:
        _HOOK_LOADER(name)
        fn = _HOOKS.get(name)
    return fn


def require_hook(name: str) -> Any:
    """Retrieve a registered upper-layer callback, raising RuntimeError if unregistered."""
    fn = get_hook(name)
    if fn is None:
        raise RuntimeError(
            f"nothingup.kernel hook {name!r} is not registered "
            "(import the owning upper layer before calling this entrypoint)"
        )
    return fn


class _HookProxy:
    """Drop-in module proxy delegating attribute access to a registered `protocols.register_hook` provider."""

    def __init__(self, hook_name: str):
        object.__setattr__(self, "_hook_name", hook_name)

    def _resolve(self):
        hook_name = object.__getattribute__(self, "_hook_name")
        fn = get_hook(hook_name)
        if fn is None:
            raise RuntimeError(
                f"nothingup.kernel hook {hook_name!r} is not registered "
                "(import the owning upper layer before calling this entrypoint)"
            )
        return fn()

    def __getattr__(self, name: str):
        return getattr(self._resolve(), name)


def hook_proxy(name: str) -> Any:
    return _HookProxy(name)
