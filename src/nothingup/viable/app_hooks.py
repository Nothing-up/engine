"""Dependency-inversion hook registry for optional `app`-layer callbacks needed by `viable` (Layer 3).

`nothingup.app` registers concrete implementations on package import so `nothingup.viable` never imports `nothingup.app`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_HOOKS: dict[str, Callable[..., Any]] = {}


def register(name: str, fn: Callable[..., Any]) -> None:
    _HOOKS[name] = fn


def get(name: str) -> Callable[..., Any] | None:
    return _HOOKS.get(name)
