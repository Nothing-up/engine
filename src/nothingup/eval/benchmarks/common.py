"""Shared download, integrity, serialization, sampling, and statistics helpers for benchmark modules."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import urllib.request
from pathlib import Path
from typing import Any

from nothingup.kernel import paths

USER_AGENT = "nothing-up-eval"


def benchmarks_cache_dir(subdir: str = "") -> Path:
    """Return the local benchmark cache directory (creating it if needed)."""
    base = paths.data_dir() / "benchmarks"
    d = base / subdir if subdir else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256(path: Path, expected: str | None) -> None:
    if not expected:
        return
    got = sha256_file(path)
    want = expected.strip().lower()
    if got != want:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {want}, got {got}")


def fetch_hf_file(
    repo: str,
    filename: str,
    local_name: str,
    *,
    revision: str | None = None,
    sha256: str | None = None,
    cache_root: Path | None = None,
) -> Path:
    """Download a dataset file from Hugging Face Hub atomically into the benchmark cache.

    Writes via a temporary `.part` file and verifies optional SHA-256 before moving into place.
    """
    root = Path(cache_root) if cache_root is not None else benchmarks_cache_dir()
    dest = root / local_name
    if dest.exists():
        _verify_sha256(dest, sha256)
        return dest

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"repo_id": repo, "filename": filename, "repo_type": "dataset"}
    if revision is not None:
        kwargs["revision"] = revision
    src = Path(hf_hub_download(**kwargs))

    part = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    try:
        with src.open("rb") as fin, part.open("wb") as fout:
            for chunk in iter(lambda: fin.read(1 << 20), b""):
                fout.write(chunk)
        _verify_sha256(part, sha256)
        os.replace(part, dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    return dest


def fetch_url_file(
    url: str,
    local_name: str,
    *,
    sha256: str | None = None,
    timeout: float = 60.0,
    cache_root: Path | None = None,
) -> Path:
    """Download a file from an HTTPS URL atomically into the benchmark cache.

    Writes via a temporary `.part` file with `User-Agent: nothing-up-eval` and verifies optional SHA-256.
    """
    root = Path(cache_root) if cache_root is not None else benchmarks_cache_dir()
    dest = root / local_name
    if dest.exists():
        _verify_sha256(dest, sha256)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    part = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as fout:  # noqa: S310
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fout.write(chunk)
        _verify_sha256(part, sha256)
        os.replace(part, dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    return dest


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file, ignoring blank lines."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_parquet(path: Path) -> list[dict[str, Any]]:
    """Read a Parquet file into a list of Python dicts."""
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def sample_rows[T](
    rows: list[T],
    limit: int | None,
    *,
    seed: int = 42,
    even: bool = False,
) -> list[T]:
    """Deterministically subsample `rows` to at most `limit` items.

    When `limit` is None, <= 0, or >= len(rows), returns `rows` unchanged.
    When `even=True`, picks evenly spaced indices across the sequence.
    When `even=False`, picks a seeded random subset preserving original order.
    """
    if limit is None or limit <= 0 or len(rows) <= limit:
        return rows
    if even:
        return [rows[i * len(rows) // limit] for i in range(limit)]
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    return [rows[i] for i in sorted(idx[:limit])]


def proportion_se(p: float, n: int) -> float:
    """Standard error of a binomial proportion `p` over `n` trials."""
    if n <= 1:
        return 0.0
    p_clamped = max(0.0, min(1.0, float(p)))
    return math.sqrt(p_clamped * (1.0 - p_clamped) / n)


def proportion_score(ok: int, n: int) -> dict[str, float]:
    """Return canonical `{\"value\", \"n\", \"se\"}` dict for a binomial accuracy reading."""
    acc = ok / n if n else 0.0
    return {"value": acc, "n": n, "se": proportion_se(acc, n)}
