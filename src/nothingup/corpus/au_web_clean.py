"""Deduplication & boilerplate quality filtering for Australian web shelves (`1b + 5b`).

`australian-web` is ~32% of the 70m voyage (`australian-web-5b` + `australian-web-1b`), and `1b` shares ~13%
of its pages with `5b` (causing those pages to be read 6x across 3-pass runs) while carrying web navigation
boilerplate and spam. This module provides:
- Page-level exact SHA-256 + optional MinHash-LSH near-deduplication (`thorp/dedup.py`) across combined shelves.
- Fast heuristic document quality filtering (`thorp/quality.py`) dropping bottom boilerplate/nav-spam pages.
- Auditable JSON passport receipt recording exact duplicate, near-duplicate, and low-quality drop rates.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

from nothingup.corpus import dedup, quality

_PAGE_SPLIT_RE = re.compile(r"\n{3,}|<\|endoftext\|>|<eos>")
_WS_RE = re.compile(r"\s+")


def split_pages(text: str, *, min_chars: int = 80) -> list[str]:
    """Split a multi-page web volume into individual pages (fallback: whole text if unseparated)."""
    parts = [p.strip() for p in _PAGE_SPLIT_RE.split(text) if len(p.strip()) >= min_chars]
    if parts:
        return parts
    t = text.strip()
    return [t] if len(t) >= min_chars else []


def _norm_hash(text: str) -> bytes:
    norm = _WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).digest()


def clean_web_stream(
    docs: Iterable[tuple[str, str]],
    *,
    min_score: float = 0.55,
    min_chars: int = 80,
    near_dedup: bool = True,
    lsh_threshold: float = 0.8,
    num_perm: int = 64,
    bands: int = 8,
) -> tuple[list[tuple[str, str]], dict]:
    """Clean a `(doc_id, volume_text)` stream by exact + near dedup and quality filtering at page granularity.

    Processes `australian-web-5b` before `australian-web-1b` (caller ordering) so overlapping pages in `1b`
    are dropped first. Returns `(cleaned_docs, auditable_receipt)`.
    """
    seen_exact: set[bytes] = set()
    lsh = dedup.MinHashLSH(num_perm=num_perm, bands=bands, shingle_k=5) if near_dedup else None

    cleaned_docs: list[tuple[str, str]] = []
    total_pages = 0
    kept_pages = 0
    exact_dups = 0
    near_dups = 0
    low_quality = 0
    raw_chars = 0
    kept_chars = 0
    bins = [0] * 10
    sample_drops: list[dict] = []

    for doc_id, vol_text in docs:
        raw_chars += len(vol_text)
        kept_here: list[str] = []
        for idx, page in enumerate(split_pages(vol_text, min_chars=min_chars)):
            total_pages += 1
            pid = f"{doc_id}#p{idx}"
            h = _norm_hash(page)
            if h in seen_exact:
                exact_dups += 1
                if len(sample_drops) < 25:
                    sample_drops.append({"page": pid, "reason": "exact_dup"})
                continue
            st = quality.score_document(page)
            sc = float(st["score"])
            bins[min(9, int(math.floor(sc * 10)))] += 1
            if sc < min_score:
                low_quality += 1
                if len(sample_drops) < 25:
                    sample_drops.append({"page": pid, "reason": st.get("reason", "low_quality"), "score": sc})
                continue
            if lsh is not None:
                dup_of = lsh.insert_or_duplicate(pid, page, threshold=lsh_threshold)
                if dup_of is not None:
                    near_dups += 1
                    if len(sample_drops) < 25:
                        sample_drops.append({"page": pid, "reason": "near_dup", "duplicate_of": dup_of})
                    continue
            seen_exact.add(h)
            kept_here.append(page)
            kept_pages += 1
            kept_chars += len(page)
        if kept_here:
            cleaned_docs.append((doc_id, "\n\n\n".join(kept_here)))

    dropped = exact_dups + near_dups + low_quality
    receipt = {
        "method": "au-web-clean-v1",
        "min_score": min_score,
        "near_dedup": near_dedup,
        "lsh_threshold": lsh_threshold if near_dedup else None,
        "total_pages": total_pages,
        "kept_pages": kept_pages,
        "dropped_pages": dropped,
        "exact_dups": exact_dups,
        "near_dups": near_dups,
        "low_quality_dropped": low_quality,
        "drop_rate": round(dropped / max(1, total_pages), 6),
        "raw_chars": raw_chars,
        "kept_chars": kept_chars,
        "char_retention": round(kept_chars / max(1, raw_chars), 6),
        "kept_volumes": len(cleaned_docs),
        "score_histogram_10": bins,
        "sample_drops": sample_drops,
    }
    return cleaned_docs, receipt
