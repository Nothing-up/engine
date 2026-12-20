"""Backward-compatible alias for ``nothingup.eval.probes.chain_probe``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("nothingup.eval.probes.chain_probe")
