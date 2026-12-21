"""Alias shim redirecting `nothingup.eval.inference_bench` to `nothingup.eval.benchmarks.inference_bench`."""

import sys

from nothingup.eval.benchmarks import inference_bench as _impl

sys.modules[__name__] = _impl
