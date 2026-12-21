"""Backward-compatible alias for ``nothingup.eval.benchmarks.mmlu_pro``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("nothingup.eval.benchmarks.mmlu_pro")
