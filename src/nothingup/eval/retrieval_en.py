"""Alias shim redirecting `nothingup.eval.retrieval_en` to `nothingup.eval.benchmarks.retrieval_en`."""

import sys

from nothingup.eval.benchmarks import retrieval_en as _impl

sys.modules[__name__] = _impl
