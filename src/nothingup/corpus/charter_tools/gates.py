"""Canonical diversity gates and percentile helpers for charter pack builders."""

from __future__ import annotations

from collections import Counter
from typing import Any

from nothingup.corpus.charter_tools.decon import diversity_stats


def percentile(vals: list[int], q: float) -> int:
    """Return the nearest-rank percentile value from a sorted list of ints."""
    if not vals:
        return 0
    return vals[min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))]


_pct = percentile


def assert_sft_gate(
    name: str,
    rows: list[dict[str, Any]],
    *,
    min_q: float = 90.0,
    min_a: float = 85.0,
    q_key: str = "q",
    a_key: str = "a",
    verbose: bool = True,
) -> dict[str, Any]:
    """Assert minimum unique-question and unique-answer diversity on an SFT slice."""
    st = diversity_stats(rows, q_key=q_key, a_key=a_key)
    if verbose:
        print(
            f"  GATE SFT {name:30s} n={st['n']:5d} uniq_q={st['uniq_q_pct']:5.1f}% uniq_a={st['uniq_a_pct']:5.1f}%",
            flush=True,
        )
    assert st["uniq_q_pct"] >= min_q, f"SFT GATE FAIL {name}: uniq_q {st['uniq_q_pct']}% < {min_q}%"
    assert st["uniq_a_pct"] >= min_a, f"SFT GATE FAIL {name}: uniq_a {st['uniq_a_pct']}% < {min_a}%"
    return st


def assert_simpo_gate(
    name: str,
    rows: list[dict[str, Any]],
    *,
    min_p: float = 85.0,
    min_c: float = 75.0,
    min_r: float = 75.0,
    prompt_key: str = "prompt",
    chosen_key: str = "chosen",
    rejected_key: str = "rejected",
    verbose: bool = True,
) -> dict[str, Any]:
    """Assert minimum prompt, chosen, and rejected diversity on a SimPO preference slice."""
    st = diversity_stats(rows, q_key=prompt_key, a_key=chosen_key, r_key=rejected_key)
    if verbose:
        print(
            f"  GATE SIMPO {name:30s} n={st['n']:5d} uniq_p={st['uniq_q_pct']:5.1f}% "
            f"uniq_c={st['uniq_a_pct']:5.1f}% uniq_r={st['uniq_r_pct']:5.1f}%",
            flush=True,
        )
    assert st["uniq_q_pct"] >= min_p, f"SIMPO GATE FAIL {name}: uniq_p {st['uniq_q_pct']}% < {min_p}%"
    assert st["uniq_a_pct"] >= min_c, f"SIMPO GATE FAIL {name}: uniq_c {st['uniq_a_pct']}% < {min_c}%"
    assert st["uniq_r_pct"] >= min_r, f"SIMPO GATE FAIL {name}: uniq_r {st['uniq_r_pct']}% < {min_r}%"
    return st


def dedup_by_chosen_cap(
    rows: list[dict[str, Any]],
    max_repeat: int = 2,
    *,
    prefer_unique_rejected: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Keep rows while capping any single `chosen` string to at most `max_repeat` occurrences."""
    if prefer_unique_rejected:
        rc = Counter(str(r.get("rejected") or "").strip() for r in rows)
        ordered = sorted(rows, key=lambda r: rc[str(r.get("rejected") or "").strip()])
    else:
        ordered = rows
    seen_c: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in ordered:
        c = str(r.get("chosen") or "").strip()
        if seen_c[c] >= max_repeat:
            dropped += 1
            continue
        seen_c[c] += 1
        kept.append(r)
    return kept, dropped
