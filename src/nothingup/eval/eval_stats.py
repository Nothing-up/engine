"""Error bands for the canonical readings, and the paired comparison of two runs (27 November, the suite audit).

No reading carried an error before this, and the probes sail one seed: on `task_bpb` the gaps between hull arms
(0.013, 0.040) sat at or under the gap between two seeds of one 7m (0.045). Each canonical evaluator now writes
`<headline>/se` beside its headline, and `thorp compare` sets two runs side by side on the items both read.

- `mean_se`: a mean and its standard error.
- `wilson`: a band for a share (k right of n), sound near 0 and 1 where the normal band is not.
- `ratio_se`: a pooled ratio (bits over bytes) and its bootstrap standard error, resampling items.
- `paired`: the difference between two runs over the items they share, with a bootstrap band. Pairing is the point:
  the same hard item is hard for both arms, so the item-to-item spread cancels and the band is far narrower than two
  separate bands would suggest.

Every bootstrap draws from a fixed seed, so two calls on the same rows agree.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

DRAWS = 2000
SEED = 20261127
Z90 = 1.6449  # the two-sided 90% band the suite reports


def mean_se(values: Sequence[float]) -> tuple[float, float]:
    """The mean and its standard error (0 for fewer than two values)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), 0.0
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))


def share_se(k: float, n: int) -> float:
    """The standard error of a share k/n (the normal reading, for writing beside the share)."""
    if n <= 0:
        return float("nan")
    p = k / n
    return math.sqrt(max(p * (1 - p), 0.0) / n)


def wilson(k: float, n: int, z: float = Z90) -> tuple[float, float]:
    """The Wilson band for k right of n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _draws(n: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def ratio_se(nums: Sequence[float], dens: Sequence[float], draws: int = DRAWS, seed: int = SEED) -> tuple[float, float]:
    """sum(nums) / sum(dens) and its bootstrap standard error over the items."""
    a = np.asarray(nums, dtype=np.float64)
    b = np.asarray(dens, dtype=np.float64)
    if a.size == 0 or b.sum() <= 0:
        return float("nan"), float("nan")
    r = float(a.sum() / b.sum())
    if a.size == 1:
        return r, 0.0
    idx = _draws(a.size, draws, seed)
    boot = a[idx].sum(axis=1) / np.maximum(b[idx].sum(axis=1), 1e-12)
    return r, float(boot.std(ddof=1))


def paired(
    a: Mapping[str, float | tuple[float, float]],
    b: Mapping[str, float | tuple[float, float]],
    *,
    draws: int = DRAWS,
    seed: int = SEED,
    z: float = Z90,
) -> dict:
    """B less A over the keys both hold, with a bootstrap band.

    Each value is a number (the statistic is the mean of the items) or a (numerator, denominator) pair (the statistic
    is the pooled ratio, as bits over bytes). Returns {n, a, b, diff, lo, hi, se}; n is 0 when no key is shared."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0}
    pairs = isinstance(a[keys[0]], tuple | list)
    if pairs:
        an = np.array([a[k][0] for k in keys], dtype=np.float64)
        ad = np.array([a[k][1] for k in keys], dtype=np.float64)
        bn = np.array([b[k][0] for k in keys], dtype=np.float64)
        bd = np.array([b[k][1] for k in keys], dtype=np.float64)

        def stat(ix):
            return bn[ix].sum(-1) / np.maximum(bd[ix].sum(-1), 1e-12) - an[ix].sum(-1) / np.maximum(ad[ix].sum(-1), 1e-12)

        va, vb = float(an.sum() / ad.sum()), float(bn.sum() / bd.sum())
    else:
        av = np.array([a[k] for k in keys], dtype=np.float64)
        bv = np.array([b[k] for k in keys], dtype=np.float64)

        def stat(ix):
            return (bv[ix] - av[ix]).mean(-1)

        va, vb = float(av.mean()), float(bv.mean())
    n = len(keys)
    full = np.arange(n)
    diff = float(stat(full))
    if n == 1:
        return {"n": 1, "a": va, "b": vb, "diff": diff, "lo": diff, "hi": diff, "se": 0.0}
    boot = stat(_draws(n, draws, seed))
    se = float(boot.std(ddof=1))
    lo, hi = np.quantile(boot, [(1 - math.erf(z / math.sqrt(2))) / 2, (1 + math.erf(z / math.sqrt(2))) / 2])
    return {"n": n, "a": va, "b": vb, "diff": diff, "lo": float(lo), "hi": float(hi), "se": se}
