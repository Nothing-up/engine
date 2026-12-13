"""Fast corpus quality & OCR-noise scorer for megashard packing (`thorp/quality.py`).

Filters noisy OCR, navigation boilerplate, repetitive spam, and broken encodings from large web/archive
shelves (AU web, Hansard OCR, OALC, Common Pile, AmericanStories) before packing 49B / 500B megashards,
and emits an auditable JSON receipt for Thorp's passport.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

_WORD_RE = re.compile(r"[A-Za-z]+")
_BOILERPLATE_RE = re.compile(
    r"(cookie policy|privacy policy|terms of service|subscribe now|all rights reserved|javascript is disabled)",
    re.IGNORECASE,
)


def score_document(text: str) -> dict:
    """Compute a `[0.0, 1.0]` quality score + diagnostic features for one document (pure Python, ~0.2 ms/doc)."""
    n_chars = len(text)
    if n_chars < 40:
        return {"score": 0.0, "reason": "too_short", "chars": n_chars}

    alpha = sum(1 for c in text if c.isalpha())
    alpha_ratio = alpha / n_chars
    # OCR / binary / symbol garbage check
    weird = sum(1 for c in text if ord(c) == 0xFFFD or (ord(c) < 32 and c not in "\n\r\t"))
    weird_ratio = weird / n_chars

    words = _WORD_RE.findall(text.lower())
    n_words = len(words)
    if n_words < 10:
        return {"score": 0.0, "reason": "too_few_words", "chars": n_chars, "words": n_words}

    avg_word_len = sum(len(w) for w in words) / n_words
    # Line-level repetition / navigation menu detection
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    dup_line_ratio = 1.0 - (len(set(lines)) / max(1, len(lines)))
    # Trigram repetition (catches degenerate boilerplate loops)
    if n_words >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(n_words - 2)]
        top_tri_frac = Counter(trigrams).most_common(1)[0][1] / len(trigrams)
    else:
        top_tri_frac = 0.0
    # Vocabulary richness (smoothed type-token ratio over first 200 words)
    sample = words[:200]
    ttr = len(set(sample)) / max(1, len(sample))
    boilerplate_hits = len(_BOILERPLATE_RE.findall(text))

    # Weighted composite score in [0, 1]
    score = 1.0
    if alpha_ratio < 0.55:
        score -= min(0.5, (0.55 - alpha_ratio) * 1.5)
    if weird_ratio > 0.005:
        score -= min(0.6, weird_ratio * 30.0)
    if avg_word_len < 3.0 or avg_word_len > 12.0:
        score -= 0.25
    if dup_line_ratio > 0.3:
        score -= min(0.4, (dup_line_ratio - 0.3) * 0.9)
    if top_tri_frac > 0.08:
        score -= min(0.4, (top_tri_frac - 0.08) * 2.5)
    if ttr < 0.25:
        score -= min(0.3, (0.25 - ttr) * 1.5)
    if boilerplate_hits:
        bp_density = boilerplate_hits / max(1.0, n_words / 25.0)
        score -= min(0.65, 0.1 * boilerplate_hits + (0.25 if bp_density >= 1.0 else 0.0))

    score = max(0.0, min(1.0, score))
    return {
        "score": round(score, 4),
        "chars": n_chars,
        "words": n_words,
        "alpha_ratio": round(alpha_ratio, 4),
        "dup_line_ratio": round(dup_line_ratio, 4),
        "top_tri_frac": round(top_tri_frac, 4),
        "ttr": round(ttr, 4),
    }


def filter_quality(
    docs: Iterable[tuple[str, str]],
    *,
    min_score: float = 0.55,
) -> tuple[list[str], dict]:
    """Filter `(doc_id, text)` stream by quality threshold; returns `(kept_ids, auditable_receipt)`."""
    kept: list[str] = []
    dropped: list[dict] = []
    bins = [0] * 10
    total = 0
    for doc_id, text in docs:
        total += 1
        st = score_document(text)
        sc = st["score"]
        bins[min(9, int(math.floor(sc * 10)))] += 1
        if sc >= min_score:
            kept.append(doc_id)
        else:
            dropped.append({"doc_id": doc_id, "score": sc, "reason": st.get("reason", "low_quality")})
    receipt = {
        "method": "heuristic-quality-v1",
        "min_score": min_score,
        "total_docs": total,
        "kept_docs": len(kept),
        "dropped_docs": len(dropped),
        "drop_rate": round(len(dropped) / max(1, total), 6),
        "score_histogram_10": bins,
        "sample_dropped": dropped[:25],
    }
    return kept, receipt


_HISTORICAL_BULK_HINTS = ("british", "gutenberg", "faded", "chronicling", "americanstories", "newspaper")
_HIGH_DENSITY_HINTS = ("fineweb-edu", "finemath", "stack-edu", "openmath", "open_education", "maths", "code", "tools", "reasoning", "logic", "xlam")


def audit_stage_density(
    stages: list[dict],
    unique_tokens_by_stage: dict[str, int],
    *,
    max_passes_warn: int = 8,
    max_historical_share: float = 0.25,
) -> dict:
    """Audit a staged corpus mix for repeat-inflation (memorising tiny sets) and historical-bulk drag.

    Returns an auditable report with total trained tokens, per-stage shares, high-density vs historical-bulk
    token shares, and concrete warnings (e.g. stages exceeding `max_passes_warn` passes or tiny unique-token
    stages that should grow wordings rather than passes).
    """
    rows = []
    total_trained = 0
    historical_trained = 0
    high_density_trained = 0
    warnings: list[str] = []

    for st in stages:
        name = str(st.get("name") or "")
        recipe = str(st.get("recipe") or "")
        passes = float(st.get("passes") or 1)
        uniq = int(unique_tokens_by_stage.get(name, 0))
        trained = int(round(uniq * passes))
        total_trained += trained
        hay = f"{name} {recipe}".lower()
        is_hist = any(h in hay for h in _HISTORICAL_BULK_HINTS)
        is_dense = any(h in hay for h in _HIGH_DENSITY_HINTS)
        if is_hist:
            historical_trained += trained
        if is_dense:
            high_density_trained += trained
        rows.append(
            {
                "name": name,
                "unique_tokens": uniq,
                "passes": passes,
                "trained_tokens": trained,
                "historical_bulk": is_hist,
                "high_density": is_dense,
            }
        )

    denom = max(1, total_trained)
    for r in rows:
        r["share"] = round(r["trained_tokens"] / denom, 5)
        if r["passes"] > max_passes_warn:
            needed_for_cap = int(r["trained_tokens"] / max_passes_warn)
            warnings.append(
                f"stage {r['name']!r} repeats {r['passes']:.0f}x over {r['unique_tokens']:,} unique tokens "
                f"(> {max_passes_warn}x cap): grow diverse wordings toward ~{needed_for_cap:,} unique tokens instead of more passes"
            )

    hist_share = historical_trained / denom
    dense_share = high_density_trained / denom
    if hist_share > max_historical_share:
        warnings.append(
            f"historical bulk share is {hist_share:.1%} (> {max_historical_share:.0%} target): "
            "shift bulk toward FineWeb-Edu, FineMath, Stack-Edu, and synthetic rewrites"
        )
    return {
        "total_trained_tokens": total_trained,
        "historical_bulk_share": round(hist_share, 4),
        "high_density_share": round(dense_share, 4),
        "stages": rows,
        "warnings": warnings,
    }
