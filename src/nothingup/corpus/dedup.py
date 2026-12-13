"""Global MinHash-LSH near-deduplication & 13-gram benchmark decontamination with passport receipts.

Replaces title-string-only deduplication (`library_configs.py`) when assembling 49B (50M) and 500B (500M)
corpora across FineWeb-Edu, FineMath, Stack-Edu, Common Pile, Gutenberg, Hansard, OALC, and AmericanStories.
Pure Python + NumPy (zero C-extension build dependencies), emitting an auditable JSON receipt that can be
recorded directly into Thorp's passport.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")
_MERSENNE = (1 << 61) - 1


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _shingle_hashes(words: list[str], k: int = 5) -> np.ndarray:
    if len(words) < k:
        if not words:
            return np.zeros(0, dtype=np.uint64)
        s = " ".join(words).encode("utf-8")
        return np.array([int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little")], dtype=np.uint64)
    seen: set[int] = set()
    for i in range(len(words) - k + 1):
        s = " ".join(words[i : i + k]).encode("utf-8")
        seen.add(int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little"))
    return np.fromiter(seen, dtype=np.uint64, count=len(seen))


class MinHashLSH:
    """Fast NumPy MinHash + LSH banding for cross-source near-duplicate detection."""

    def __init__(self, *, num_perm: int = 128, bands: int = 16, shingle_k: int = 5, seed: int = 42):
        if num_perm % bands != 0:
            raise ValueError(f"num_perm ({num_perm}) must be divisible by bands ({bands})")
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands
        self.shingle_k = shingle_k
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, _MERSENNE, size=(1, num_perm), dtype=np.uint64)
        self._b = rng.integers(0, _MERSENNE, size=(1, num_perm), dtype=np.uint64)
        self._buckets: list[dict[bytes, str]] = [{} for _ in range(bands)]
        self._sigs: dict[str, np.ndarray] = {}

    def signature(self, text: str) -> np.ndarray:
        hashes = _shingle_hashes(_words(text), self.shingle_k)
        if hashes.size == 0:
            return np.zeros(self.num_perm, dtype=np.uint64)
        # Universal hashing over Mersenne prime 2^61 - 1 (computed in Python uint64 mod via mask)
        h = (hashes[:, None] % _MERSENNE)
        vals = (h * self._a + self._b) % _MERSENNE
        return vals.min(axis=0)

    def jaccard(self, sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float((sig_a == sig_b).mean())

    def insert_or_duplicate(self, doc_id: str, text: str, *, threshold: float = 0.8) -> str | None:
        """Insert `doc_id` if unique; return the matching earlier `doc_id` if near-duplicate."""
        sig = self.signature(text)
        candidates: set[str] = set()
        band_keys = []
        for b in range(self.bands):
            sl = sig[b * self.rows_per_band : (b + 1) * self.rows_per_band].tobytes()
            band_keys.append(sl)
            hit = self._buckets[b].get(sl)
            if hit is not None:
                candidates.add(hit)
        for cand in candidates:
            if self.jaccard(sig, self._sigs[cand]) >= threshold:
                return cand
        self._sigs[doc_id] = sig
        for b, sl in enumerate(band_keys):
            self._buckets[b].setdefault(sl, doc_id)
        return None


def deduplicate_docs(
    docs: Iterable[tuple[str, str]],
    *,
    threshold: float = 0.8,
    shingle_k: int = 5,
    num_perm: int = 128,
    bands: int = 16,
) -> tuple[list[str], dict]:
    """Deduplicate `(doc_id, text)` stream; returns `(kept_ids, auditable_receipt)`."""
    lsh = MinHashLSH(num_perm=num_perm, bands=bands, shingle_k=shingle_k)
    kept: list[str] = []
    dropped: list[dict[str, str]] = []
    total = 0
    for doc_id, text in docs:
        total += 1
        dup = lsh.insert_or_duplicate(doc_id, text, threshold=threshold)
        if dup is None:
            kept.append(doc_id)
        else:
            dropped.append({"dropped": doc_id, "duplicate_of": dup})
    receipt = {
        "method": "minhash-lsh",
        "threshold": threshold,
        "shingle_k": shingle_k,
        "num_perm": num_perm,
        "bands": bands,
        "total_docs": total,
        "kept_docs": len(kept),
        "dropped_docs": len(dropped),
        "drop_rate": round(len(dropped) / max(1, total), 6),
        "sample_drops": dropped[:25],
    }
    return kept, receipt


class NGramDecontaminator:
    """13-gram benchmark decontamination index (GPT-3 / Llama 3 / Qwen3 standard)."""

    def __init__(self, n: int = 13):
        self.n = int(n)
        self._index: dict[bytes, set[str]] = defaultdict(set)
        self.benchmarks: dict[str, int] = {}

    def _ngrams(self, text: str) -> Iterable[bytes]:
        w = _words(text)
        if len(w) < self.n:
            return ()
        return (
            hashlib.blake2b(" ".join(w[i : i + self.n]).encode("utf-8"), digest_size=8).digest()
            for i in range(len(w) - self.n + 1)
        )

    def add_benchmark(self, name: str, items: Iterable[str]) -> int:
        count = 0
        for text in items:
            for g in self._ngrams(text):
                self._index[g].add(name)
                count += 1
        self.benchmarks[name] = self.benchmarks.get(name, 0) + count
        return count

    def check(self, text: str) -> set[str]:
        """Return set of benchmark names whose n-grams appear in `text` (empty set = clean)."""
        hits: set[str] = set()
        for g in self._ngrams(text):
            if g in self._index:
                hits.update(self._index[g])
        return hits

    def filter_docs(self, docs: Iterable[tuple[str, str]]) -> tuple[list[str], dict]:
        kept: list[str] = []
        contaminated: list[dict] = []
        by_bench: dict[str, int] = defaultdict(int)
        total = 0
        for doc_id, text in docs:
            total += 1
            hits = self.check(text)
            if hits:
                contaminated.append({"doc_id": doc_id, "benchmarks": sorted(hits)})
                for b in hits:
                    by_bench[b] += 1
            else:
                kept.append(doc_id)
        receipt = {
            "method": f"{self.n}-gram-decontamination",
            "n": self.n,
            "benchmarks_indexed": dict(self.benchmarks),
            "total_docs": total,
            "clean_docs": len(kept),
            "contaminated_docs": len(contaminated),
            "hits_by_benchmark": dict(by_bench),
            "sample_contaminated": contaminated[:25],
        }
        return kept, receipt


def write_receipt(path: Path, dedup_receipt: dict | None, decontam_receipt: dict | None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"deduplication": dedup_receipt, "decontamination": decontam_receipt}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
