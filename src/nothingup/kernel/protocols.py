"""Layer-0 shared token constants and runtime cross-layer hook registry for `nothingup.kernel`.

Keeps `nothingup.kernel` decoupled from database (`sqlalchemy`/`psycopg`), web (`fastapi`),
and corpus-intake packages. Unused abstract Protocol stubs were removed to keep the layer minimal.
"""

from __future__ import annotations

from typing import Any

# Canonical turn & tool-calling special tokens (pure constants in Layer 0 so RL/post-training
# kernels never need to import `nothingup.corpus.marks`).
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


def register_hook(name: str, fn: Any) -> None:
    """Register a runtime provider callback injected from an upper layer into `nothingup.kernel`."""
    _HOOKS[name] = fn


def get_hook(name: str) -> Any | None:
    """Retrieve a registered upper-layer callback, or None when running standalone in `nothingup.kernel`."""
    return _HOOKS.get(name)


def require_hook(name: str) -> Any:
    """Retrieve a registered upper-layer callback, raising RuntimeError if unregistered."""
    fn = _HOOKS.get(name)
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
        return require_hook(hook_name)()

    def __getattr__(self, name: str):
        return getattr(self._resolve(), name)


def hook_proxy(name: str) -> Any:
    return _HookProxy(name)
