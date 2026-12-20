"""Backward-compatible alias for ``nothingup.eval.probes.knockout_deck``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("nothingup.eval.probes.knockout_deck")
