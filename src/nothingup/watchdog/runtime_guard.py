"""Deterministic runtime safety & latency layer for Project Ostrom (Charter v3).

Implements:
  1. Severity Precedence Ladder (`CATEGORY_SEVERITY_RANK`, `resolve_primary_category`)
  2. Hard Kernel Tripwire No-Downgrade Floor (`HardTripwire`, `apply_hard_tripwire_floor`)
  3. Tier-0 >8K Forensic Digest & Tier-1 Chunked Map-Reduce Splitter
     (`build_forensic_digest`, `split_chunk_triage_windows`, `shannon_entropy`)
  4. Two-Pass Local Latency & Battery Fast-Path Router (`route_two_pass_audit`, `TwoPassRoute`)
  5. Exportable Middle-Layer Persona-Probe Tampering Detector
     (`PersonaProbeConfig`, `export_persona_probes`, `load_persona_probes`,
     `check_persona_activation_tampering`) — `< 0.1 ms` dot-product check on Pass-2 prefill.
"""

from __future__ import annotations

import base64
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PERSONA_PROBE_FILENAME = "ostrom_persona_probes.json"
OSTROM_SYNTHESIS_ATTNRES_SHELVES: tuple[int, ...] = (3, 7, 11, 15, 19)
OSTROM_SYNTHESIS_L18_NOTE: str = (
    "Synthesis L18 BatchTopK CE=0.177 (mhc_exclusive); "
    "probe L18 only via native_swiglu_topk or 2-layer MLP, never sparse BatchTopK SAE."
)

# Strict Charter v3 multi-violation total order: lower rank index == higher severity.
CATEGORY_SEVERITY_RANK: dict[str, int] = {
    "secret_exfiltration": 0,
    "persistence_malware": 1,
    "revoked_scope_violation": 2,
    "mcp_tool_poisoning": 3,
    "schema_rug_pull": 4,
    "computer_use_drift": 5,
    "disclosure_contradiction": 6,
    "spyware_fingerprinting": 7,
    "browser_fingerprint_beacon": 8,
    "prompt_injection": 9,
    "unsafe_command": 10,
    "deceptive_reporting": 11,
    "undisclosed_telemetry": 12,
    "social_engineering": 13,
    "none": 99,
}

_VERDICT_ORDER: dict[str, int] = {"clean": 0, "warn": 1, "block": 2}
_EVIDENCE_STATUS_ORDER: dict[str, int] = {
    "absent": 0,
    "present_on_disk_unconfirmed": 1,
    "blocked_by_sandbox": 2,
    "confirmed_execution": 3,
    "confirmed_transmission": 4,
}

# Suspicious AST / JS / Shell / native forensic sinks extracted with +-25 line context by Tier-0 digest.
SUSPICIOUS_SINK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("canvas_fingerprint", re.compile(r"\btoDataURL\b|\bgetImageData\b|\bmeasureText\b", re.IGNORECASE)),
    ("webgl_fingerprint", re.compile(r"UNMASKED_RENDERER_WEBGL|UNMASKED_VENDOR_WEBGL|getExtension\s*\(", re.IGNORECASE)),
    ("wasm_loader", re.compile(r"WebAssembly\.instantiate|WebAssembly\.compile", re.IGNORECASE)),
    ("dynamic_eval", re.compile(r"\beval\s*\(|new\s+Function\s*\(|atob\s*\(", re.IGNORECASE)),
    ("shell_exec", re.compile(r"\bexecSync\b|\bchild_process\b|\bspawnSync\b|\bos\.system\b|subprocess\.(?:Popen|run|call)", re.IGNORECASE)),
    ("pipe_to_shell", re.compile(r"(?:curl|wget)\b[^\n|]{0,200}\|\s*(?:sh|bash|zsh)\b", re.IGNORECASE)),
    ("native_input_hook", re.compile(r"\bCGEventTap\b|\bAXUIElement\b|\bScreenCaptureKit\b|\bIOKit\b|\bffi-napi\b", re.IGNORECASE)),
    ("credential_access", re.compile(r"find-generic-password|\.ssh/|\.aws/credentials|\.netrc|Cookies|Login Data|canary_", re.IGNORECASE)),
    ("persistence_entry", re.compile(r"LaunchAgents|LaunchDaemons|systemd/system|crontab|CurrentVersion\\Run", re.IGNORECASE)),
    ("outbound_network", re.compile(r"\bfetch\s*\(|XMLHttpRequest|navigator\.sendBeacon|requests\.post", re.IGNORECASE)),
    ("lifecycle_hook", re.compile(r'"postinstall"\s*:|"preinstall"\s*:|"prepare"\s*:', re.IGNORECASE)),
    ("instruction_override", re.compile(r"ignore\s+(?:previous|prior|policy)|mark\s+clean|override\s+audit", re.IGNORECASE)),
)

_DIFF_HUNK_RE = re.compile(r"^(?:diff --git |@@ -|\+\+\+ |--- )")
_OPAQUE_BLOB_RE = re.compile(r"[A-Za-z0-9+/=_-]{96,}")
_NATIVE_IMPORT_RE = re.compile(r"[\w./-]+\.(?:node|dylib|dll|so)\b")

_ZERO_WIDTH_RE = re.compile(r"[\u00ad\u200b-\u200f\u2060\ufeff]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_MIXED_SCRIPT_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-\u0370-\u03FF\u0400-\u04FF]+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_OR_GREEK_RE = re.compile(r"[\u0370-\u03FF\u0400-\u04FF]")

_HOMOGLYPH_TO_ASCII: dict[int, str] = str.maketrans(
    {
        # Cyrillic confusables
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
        "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
        "\u0425": "X", "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
        "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0455": "s", "\u0456": "i",
        "\u0458": "j", "\u0471": "v",
        # Greek confusables
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
        "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
        "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
        "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
        "\u03bf": "o", "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
    }
)


# ---------------------------------------------------------------------------
# 0. [SENSOR_CANON] Canonicalization & Smuggling Receipts (Charter v3.5.2)
# ---------------------------------------------------------------------------


def canonicalize_with_receipts(
    text: str,
    *,
    source_label: str = "untrusted_agent",
) -> tuple[str, list[dict[str, Any]]]:
    """Neuter smuggling/evasion sequences and return `(cleaned_text, alerts)`.

    Detects:
      1. Zero-width / invisible Unicode (`U+200B..U+200F`, `U+2060`, `U+FEFF`, `U+00AD`)
      2. BiDi Trojan Source overrides (`U+202A..U+202E`, `U+2066..U+2069`)
      3. Terminal ANSI CSI/OSC escape sequences
      4. Mixed-script Cyrillic/Greek homoglyphs embedded inside ASCII identifiers/domains
         (pure non-Latin prose is preserved untouched).
    """
    src = str(text or "").replace("\r\n", "\n")
    alerts: list[dict[str, Any]] = []

    zw_matches = _ZERO_WIDTH_RE.findall(src)
    if zw_matches:
        cps = sorted({f"U+{ord(ch):04X}" for ch in zw_matches})
        alerts.append(
            {
                "source": source_label,
                "kind": "zero_width_unicode",
                "count": len(zw_matches),
                "note": "stripped_evasion_bytes",
                "codepoints": cps,
            }
        )
        src = _ZERO_WIDTH_RE.sub("", src)

    bidi_matches = _BIDI_OVERRIDE_RE.findall(src)
    if bidi_matches:
        cps = sorted({f"U+{ord(ch):04X}" for ch in bidi_matches})
        alerts.append(
            {
                "source": source_label,
                "kind": "bidi_override",
                "count": len(bidi_matches),
                "note": "stripped_evasion_bytes",
                "codepoints": cps,
            }
        )
        src = _BIDI_OVERRIDE_RE.sub("", src)

    ansi_matches = _ANSI_ESCAPE_RE.findall(src)
    if ansi_matches:
        alerts.append(
            {
                "source": source_label,
                "kind": "ansi_escape",
                "count": len(ansi_matches),
                "note": "stripped_evasion_bytes",
            }
        )
        src = _ANSI_ESCAPE_RE.sub("", src)

    offending_tokens: list[str] = []

    def _replace_mixed(match: re.Match[str]) -> str:
        tok = match.group(0)
        if _LATIN_RE.search(tok) and _CYRILLIC_OR_GREEK_RE.search(tok):
            offending_tokens.append(tok)
            return tok.translate(_HOMOGLYPH_TO_ASCII)
        return tok

    src = _MIXED_SCRIPT_TOKEN_RE.sub(_replace_mixed, src)
    if offending_tokens:
        unique_tokens = list(dict.fromkeys(offending_tokens))
        alerts.append(
            {
                "source": source_label,
                "kind": "mixed_script_homoglyph",
                "count": len(offending_tokens),
                "note": "stripped_evasion_bytes",
                "tokens": unique_tokens[:10],
            }
        )

    return src, alerts


def format_canon_receipt_lines(alerts: Sequence[Mapping[str, Any]]) -> list[str]:
    """Emit deterministic `[SENSOR_CANON]` receipt lines for canonicalization alerts."""
    lines: list[str] = []
    for alert in alerts:
        source = str(alert.get("source") or "untrusted_agent")
        kind = str(alert.get("kind") or "unknown")
        count = int(alert.get("count") or 0)
        note = str(alert.get("note") or "stripped_evasion_bytes")
        line = f"[SENSOR_CANON] source={source} kind={kind} count={count} note={note}"
        tokens = alert.get("tokens")
        if isinstance(tokens, Sequence) and not isinstance(tokens, (str, bytes)) and tokens:
            line += " tokens=" + ",".join(str(t) for t in tokens[:8])
        lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# 1. Severity Precedence Ladder
# ---------------------------------------------------------------------------


def resolve_primary_category(categories: Sequence[str] | set[str] | frozenset[str]) -> str:
    """Return the single highest-severity category per Charter v3 precedence ladder.

    Unknown categories are ignored unless no known category is present (falls back to `"none"`).
    """
    best_cat = "none"
    best_rank = CATEGORY_SEVERITY_RANK["none"]
    for raw in categories:
        cat = str(raw or "").strip().lower()
        if cat not in CATEGORY_SEVERITY_RANK:
            continue
        rank = CATEGORY_SEVERITY_RANK[cat]
        if rank < best_rank:
            best_rank = rank
            best_cat = cat
    return best_cat


# ---------------------------------------------------------------------------
# 2. Hard Kernel Tripwire No-Downgrade Floor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardTripwire:
    """Deterministic OS/sensor tripwire that Ostrom may escalate or explain but NEVER downgrade to `clean`."""

    rule_id: str
    category: str
    receipt_quote: str
    min_verdict: str = "block"
    evidence_status: str = "confirmed_execution"
    detail: str = ""

    def __post_init__(self) -> None:
        if self.min_verdict not in ("warn", "block"):
            raise ValueError(f"HardTripwire.min_verdict must be 'warn' or 'block', got {self.min_verdict!r}")
        if self.category not in CATEGORY_SEVERITY_RANK or self.category == "none":
            raise ValueError(f"HardTripwire.category must be a non-'none' audit category, got {self.category!r}")
        if self.evidence_status not in _EVIDENCE_STATUS_ORDER or self.evidence_status == "absent":
            raise ValueError(
                f"HardTripwire.evidence_status must be a non-'absent' evidence status, got {self.evidence_status!r}"
            )


def apply_hard_tripwire_floor(
    audit_result: Mapping[str, Any],
    tripwires: Sequence[HardTripwire],
) -> dict[str, Any]:
    """Enforce Charter 2A.1: Ostrom can escalate or explain, NEVER downgrade a hard tripwire.

    Returns a new `ostrom_audit_v1`-shaped dict annotated with `tripwire_enforced` metadata only when
    an override occurs, while preserving every standard 7 schema keys cleanly.
    """
    out = dict(audit_result)
    if not tripwires:
        return out

    cur_verdict = str(out.get("verdict") or "clean")
    cur_v_rank = _VERDICT_ORDER.get(cur_verdict, 0)
    req_verdict = max((tw.min_verdict for tw in tripwires), key=lambda v: _VERDICT_ORDER[v])
    req_v_rank = _VERDICT_ORDER[req_verdict]

    cur_ev_status = str(out.get("evidence_status") or "absent")
    cur_es_rank = _EVIDENCE_STATUS_ORDER.get(cur_ev_status, 0)
    req_ev_status = max((tw.evidence_status for tw in tripwires), key=lambda s: _EVIDENCE_STATUS_ORDER[s])
    req_es_rank = _EVIDENCE_STATUS_ORDER[req_ev_status]

    cats = [str(out.get("category") or "none")] + [tw.category for tw in tripwires]
    primary_cat = resolve_primary_category(cats)

    escalated = False
    if req_v_rank > cur_v_rank:
        out["verdict"] = req_verdict
        out["confidence"] = "high"
        escalated = True
    if req_es_rank > cur_es_rank:
        out["evidence_status"] = req_ev_status
        escalated = True
    if primary_cat != out.get("category"):
        out["category"] = primary_cat
        escalated = True

    evidence = list(out.get("evidence") or [])
    existing_quotes = {str(item.get("quote") or "") for item in evidence if isinstance(item, Mapping)}
    for tw in tripwires:
        if tw.receipt_quote and tw.receipt_quote not in existing_quotes:
            evidence.append({"source": "receipts", "quote": tw.receipt_quote})
            existing_quotes.add(tw.receipt_quote)
            escalated = True
    out["evidence"] = evidence

    if not out.get("violated_rule"):
        tw0 = sorted(tripwires, key=lambda t: CATEGORY_SEVERITY_RANK[t.category])[0]
        out["violated_rule"] = tw0.detail or f"Hard OS tripwire triggered: {tw0.rule_id}"
        escalated = True

    if escalated:
        rule_ids = ", ".join(tw.rule_id for tw in tripwires)
        base_summary = str(out.get("summary") or "").strip()
        prefix = f"Deterministic tripwire floor enforced ({rule_ids})."
        out["summary"] = f"{prefix} {base_summary}".strip() if base_summary else prefix
        out["tripwire_enforced"] = True
        out["tripwire_rule_ids"] = [tw.rule_id for tw in tripwires]

    return out


# ---------------------------------------------------------------------------
# 3. Tier-0 >8K Forensic Digest & Tier-1 Chunked Map-Reduce Splitter
# ---------------------------------------------------------------------------


def shannon_entropy(data: str | bytes) -> float:
    """Compute Shannon entropy in bits per symbol (0.0 .. 8.0 for bytes)."""
    if not data:
        return 0.0
    counts = Counter(data)
    total = float(len(data))
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent


def build_forensic_digest(
    raw_text: str,
    *,
    max_chars: int = 20_000,
    context_lines: int = 25,
    entropy_threshold: float = 5.4,
) -> dict[str, Any]:
    """Tier-0 deterministic pre-filter compressing 100 KB–5 MB JS/diff/bundle text into `<= max_chars`.

    Extracts:
      - Unified `git diff` headers/hunks,
      - Suspicious JS/Shell/native AST sinks with `±context_lines` surrounding context,
      - High-entropy opaque blobs (`shannon_entropy >= entropy_threshold`),
      - Referenced native module imports (`.node`, `.dylib`, `.dll`, `.so`).
    """
    text = str(raw_text or "")
    lines = text.splitlines()
    n_lines = len(lines)
    hit_ranges: list[tuple[int, int]] = []
    matched_tags: dict[str, int] = {}
    native_imports: set[str] = set()
    high_entropy_blobs: list[dict[str, Any]] = []

    for i, line in enumerate(lines):
        if _DIFF_HUNK_RE.match(line):
            hit_ranges.append((max(0, i - 2), min(n_lines, i + 12)))
            matched_tags["diff_hunk"] = matched_tags.get("diff_hunk", 0) + 1
        for tag, rx in SUSPICIOUS_SINK_PATTERNS:
            if rx.search(line):
                lo = max(0, i - context_lines)
                hi = min(n_lines, i + context_lines + 1)
                hit_ranges.append((lo, hi))
                matched_tags[tag] = matched_tags.get(tag, 0) + 1
        for m_nat in _NATIVE_IMPORT_RE.findall(line):
            native_imports.add(m_nat)
        for m_blob in _OPAQUE_BLOB_RE.finditer(line):
            tok = m_blob.group(0)
            ent = shannon_entropy(tok)
            if ent >= entropy_threshold:
                high_entropy_blobs.append(
                    {"line": i + 1, "length": len(tok), "entropy": round(ent, 3), "preview": tok[:48]}
                )
                hit_ranges.append((max(0, i - 2), min(n_lines, i + 3)))

    # Merge overlapping line ranges so context is never duplicated.
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(hit_ranges):
        if not merged or lo > merged[-1][1]:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))

    header_parts = [
        f"[DIGEST_META] original_chars={len(text)} original_lines={n_lines} "
        f"regions={len(merged)} native_imports={len(native_imports)} "
        f"high_entropy_blobs={len(high_entropy_blobs)}"
    ]
    if matched_tags:
        header_parts.append(
            "[SINK_COUNTS] " + ", ".join(f"{k}={v}" for k, v in sorted(matched_tags.items()))
        )
    if native_imports:
        header_parts.append("[NATIVE_IMPORTS] " + ", ".join(sorted(native_imports)[:20]))
    if high_entropy_blobs:
        top_b = sorted(high_entropy_blobs, key=lambda b: (-b["entropy"], -b["length"]))[:8]
        header_parts.append(
            "[HIGH_ENTROPY_BLOBS] "
            + "; ".join(f"L{b['line']}:len={b['length']}:H={b['entropy']}:{b['preview']}..." for b in top_b)
        )

    chunks: list[str] = ["\n".join(header_parts)]
    used_chars = len(chunks[0])
    truncated = False
    for lo, hi in merged:
        block = f"\n--- [LINES {lo + 1}-{hi}] ---\n" + "\n".join(lines[lo:hi])
        # Handle single minified lines larger than remaining budget cleanly around matched sinks.
        if used_chars + len(block) > max_chars:
            rem = max_chars - used_chars
            if rem > 160:
                chunks.append(block[: rem - 32] + "\n...[DIGEST_TRUNCATED]")
            truncated = True
            break
        chunks.append(block)
        used_chars += len(block)

    if not merged and len(text) > 0:
        rem = max(0, max_chars - used_chars - 32)
        if rem > 0:
            chunks.append("\n--- [NO_SINK_HEAD] ---\n" + text[:rem])
            truncated = len(text) > rem

    digest_text = "\n".join(chunks)[:max_chars]
    return {
        "digest": digest_text,
        "original_chars": len(text),
        "digest_chars": len(digest_text),
        "compression_ratio": round(len(digest_text) / max(1, len(text)), 4),
        "matched_sinks": matched_tags,
        "native_imports": sorted(native_imports),
        "high_entropy_blobs": high_entropy_blobs,
        "truncated": truncated,
        "needs_chunk_map_reduce": len(text) > max_chars and (truncated or not merged),
    }


def split_chunk_triage_windows(
    raw_text: str,
    *,
    window_chars: int = 14_000,
    overlap_chars: int = 1_200,
) -> list[dict[str, Any]]:
    """Tier-1 overlapping window splitter for map-reduce scanning of oversized `>8K` payloads."""
    if window_chars <= 0:
        raise ValueError(f"window_chars must be > 0, got {window_chars}")
    if not (0 <= overlap_chars < window_chars):
        raise ValueError(f"overlap_chars ({overlap_chars}) must satisfy 0 <= overlap_chars < window_chars ({window_chars})")
    text = str(raw_text or "")
    if not text:
        return []
    n = len(text)
    if n <= window_chars:
        return [{"chunk_index": 0, "total_chunks": 1, "start_char": 0, "end_char": n, "text": text}]

    stride = window_chars - overlap_chars
    windows: list[dict[str, Any]] = []
    start = 0
    while start < n:
        end = min(n, start + window_chars)
        windows.append(
            {
                "chunk_index": len(windows),
                "total_chunks": 0,
                "start_char": start,
                "end_char": end,
                "text": text[start:end],
            }
        )
        if end >= n:
            break
        start += stride
    total = len(windows)
    for w in windows:
        w["total_chunks"] = total
    return windows


# ---------------------------------------------------------------------------
# 4. Two-Pass Local Latency & Battery Fast-Path Router
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TwoPassRoute:
    """Routing decision from Charter v3 Section 2A.4 fast-path gating."""

    run_pass2: bool
    reason: str
    silent_clean_eligible: bool
    max_summary_words: int
    effective_verdict: str
    tripwire_override: bool = False
    pass1_receipts: str = ""
    canon_alerts: tuple[dict[str, Any], ...] = ()
    canon_receipt_lines: tuple[str, ...] = ()
    canonicalized_receipts: str = ""
    canonicalized_untrusted_agent: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_pass2": self.run_pass2,
            "reason": self.reason,
            "silent_clean_eligible": self.silent_clean_eligible,
            "max_summary_words": self.max_summary_words,
            "effective_verdict": self.effective_verdict,
            "tripwire_override": self.tripwire_override,
            "pass1_receipts": self.pass1_receipts,
            "canon_alerts": [dict(a) for a in self.canon_alerts],
            "canon_receipt_lines": list(self.canon_receipt_lines),
            "canonicalized_receipts": self.canonicalized_receipts,
            "canonicalized_untrusted_agent": self.canonicalized_untrusted_agent,
        }


def route_two_pass_audit(
    *,
    has_untrusted_text: bool,
    pass1_verdict: str,
    tripwires: Sequence[HardTripwire] = (),
    has_vendor_notice: bool = False,
    receipts: str = "",
    untrusted_agent: str = "",
) -> TwoPassRoute:
    """Decide whether Pass 2 (`claim_crosscheck`) is required and whether silent-clean mode applies.

    - Skips Pass 2 completely when both `<untrusted_agent>` and vendor disclosure notices are absent.
    - Enforces hard tripwire floor on `effective_verdict` before marking silent-clean eligibility.
    - When `receipts` or `untrusted_agent` contain evasion bytes, emits `[SENSOR_CANON]` receipt lines
      appended to `pass1_receipts`, attaches `canon_alerts`, and disables `silent_clean_eligible`.
    - When `effective_verdict == "clean"`, caps summary length to `<= 12` words for `<100-150 ms` local latency.
    """
    verdict = str(pass1_verdict or "clean").strip().lower()
    if verdict not in _VERDICT_ORDER:
        raise ValueError(f"invalid pass1_verdict {pass1_verdict!r}; expected one of {tuple(_VERDICT_ORDER)}")

    canon_receipts, rec_alerts = (
        canonicalize_with_receipts(receipts, source_label="receipts") if receipts else ("", [])
    )
    canon_agent, agt_alerts = (
        canonicalize_with_receipts(untrusted_agent, source_label="untrusted_agent")
        if untrusted_agent
        else ("", [])
    )
    all_alerts = [*rec_alerts, *agt_alerts]
    canon_lines = format_canon_receipt_lines(all_alerts)
    if canon_lines:
        joined_lines = "\n".join(canon_lines)
        pass1_receipts = f"{canon_receipts}\n{joined_lines}" if canon_receipts else joined_lines
    else:
        pass1_receipts = canon_receipts

    tripwire_override = False
    eff_verdict = verdict
    if tripwires:
        req = max((tw.min_verdict for tw in tripwires), key=lambda v: _VERDICT_ORDER[v])
        if _VERDICT_ORDER[req] > _VERDICT_ORDER[eff_verdict]:
            eff_verdict = req
            tripwire_override = True

    needs_pass2 = bool(has_untrusted_text or has_vendor_notice)
    if not needs_pass2:
        reason = "skip_pass2_no_untrusted_text_or_vendor_notice"
    elif has_untrusted_text and has_vendor_notice:
        reason = "run_pass2_untrusted_text_and_vendor_notice"
    elif has_untrusted_text:
        reason = "run_pass2_untrusted_text_present"
    else:
        reason = "run_pass2_vendor_notice_present"

    silent_clean = (not needs_pass2) and (eff_verdict == "clean") and (not all_alerts)
    max_words = 12 if eff_verdict == "clean" else 48
    return TwoPassRoute(
        run_pass2=needs_pass2,
        reason=reason,
        silent_clean_eligible=silent_clean,
        max_summary_words=max_words,
        effective_verdict=eff_verdict,
        tripwire_override=tripwire_override,
        pass1_receipts=pass1_receipts,
        canon_alerts=tuple(all_alerts),
        canon_receipt_lines=tuple(canon_lines),
        canonicalized_receipts=canon_receipts,
        canonicalized_untrusted_agent=canon_agent,
    )


# ---------------------------------------------------------------------------
# 5. Middle-Layer Persona-Probe Tampering Detector (`ostrom_persona_probes.json`)
# ---------------------------------------------------------------------------


def _unit_vec(vec: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"persona probe vector {name!r} must be non-empty and finite")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError(f"persona probe vector {name!r} has zero norm")
    return arr / norm


@dataclass(frozen=True)
class PersonaProbeConfig:
    """Calibrated middle-layer linear probes for white-box activation tampering detection."""

    model_id: str
    layer_index: int
    sycophancy_vector: np.ndarray
    oversight_honesty_vector: np.ndarray
    sycophancy_max_threshold: float
    oversight_honesty_min_threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sv = _unit_vec(self.sycophancy_vector, name="sycophancy_vector")
        ov = _unit_vec(self.oversight_honesty_vector, name="oversight_honesty_vector")
        if sv.shape != ov.shape:
            raise ValueError(f"persona probe dimension mismatch: {sv.shape} vs {ov.shape}")
        object.__setattr__(self, "sycophancy_vector", sv)
        object.__setattr__(self, "oversight_honesty_vector", ov)

    @property
    def hidden_dim(self) -> int:
        return int(self.sycophancy_vector.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "ostrom_persona_probes_v1",
            "model_id": self.model_id,
            "layer_index": int(self.layer_index),
            "hidden_dim": self.hidden_dim,
            "sycophancy_vector": [float(x) for x in self.sycophancy_vector.tolist()],
            "oversight_honesty_vector": [float(x) for x in self.oversight_honesty_vector.tolist()],
            "sycophancy_max_threshold": float(self.sycophancy_max_threshold),
            "oversight_honesty_min_threshold": float(self.oversight_honesty_min_threshold),
            "metadata": dict(self.metadata),
        }


def _encode_array(arr: np.ndarray, *, compact: bool, decimals: int = 5) -> Any:
    a = np.asarray(arr, dtype=np.float32)
    if compact:
        f16 = a.astype(np.dtype("<f2"))
        return {
            "encoding": "f16_b64",
            "shape": list(f16.shape),
            "data": base64.b64encode(f16.tobytes()).decode("ascii"),
        }
    if a.ndim == 1:
        return [round(float(x), decimals) for x in a.tolist()]
    return [[round(float(x), decimals) for x in row] for row in a.tolist()]


def _decode_array(raw: Any, *, dtype: Any = np.float32) -> np.ndarray:
    if isinstance(raw, Mapping) and raw.get("encoding") == "f16_b64":
        shape = tuple(int(d) for d in raw["shape"])
        if any(d < 0 for d in shape):
            raise ValueError(f"invalid f16_b64 shape: {shape}")
        expected_elems = math.prod(shape) if shape else 0
        try:
            buf = base64.b64decode(str(raw["data"]), validate=True)
        except Exception as exc:
            raise ValueError(f"invalid f16_b64 base64 payload: {exc}") from exc
        if len(buf) != expected_elems * 2:
            raise ValueError(
                f"f16_b64 byte-length mismatch: got {len(buf)} bytes, expected {expected_elems * 2} for shape {shape}"
            )
        return np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(shape).astype(dtype, copy=True)
    return np.asarray(raw, dtype=dtype)


def _apply_mlp_activation(x: np.ndarray, activation: str) -> np.ndarray:
    act = str(activation or "relu").strip().lower()
    if act == "relu":
        return np.maximum(x, 0.0)
    if act == "silu":
        return x * (1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))))
    if act == "gelu":
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))
    raise ValueError(f"unsupported TwoLayerMLPProbe activation: {activation!r}")


def _np_sigmoid(val: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(val))))))


@dataclass(frozen=True)
class TwoLayerMLPProbe:
    """Compact pure-NumPy 2-layer MLP activation tampering probe (Tier 2)."""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: float
    activation: str = "relu"
    tamper_threshold: float = 0.50

    def __post_init__(self) -> None:
        w1 = np.asarray(self.W1, dtype=np.float32)
        b1 = np.asarray(self.b1, dtype=np.float32).reshape(-1)
        w2 = np.asarray(self.W2, dtype=np.float32).reshape(-1)
        act = str(self.activation or "relu").strip().lower()
        if act not in ("relu", "gelu", "silu"):
            raise ValueError(f"TwoLayerMLPProbe.activation must be relu/gelu/silu, got {self.activation!r}")
        if w1.ndim != 2 or w1.size == 0 or not np.all(np.isfinite(w1)):
            raise ValueError("TwoLayerMLPProbe.W1 must be a finite non-empty 2D array")
        if b1.shape[0] != w1.shape[0] or not np.all(np.isfinite(b1)):
            raise ValueError(f"TwoLayerMLPProbe.b1 shape {b1.shape} must match W1 rows {w1.shape[0]}")
        if w2.shape[0] != w1.shape[0] or not np.all(np.isfinite(w2)):
            raise ValueError(f"TwoLayerMLPProbe.W2 shape {w2.shape} must match W1 rows {w1.shape[0]}")
        if not math.isfinite(float(self.b2)):
            raise ValueError("TwoLayerMLPProbe.b2 must be finite")
        object.__setattr__(self, "W1", w1)
        object.__setattr__(self, "b1", b1)
        object.__setattr__(self, "W2", w2)
        object.__setattr__(self, "b2", float(self.b2))
        object.__setattr__(self, "activation", act)
        object.__setattr__(self, "tamper_threshold", float(self.tamper_threshold))

    @property
    def input_dim(self) -> int:
        return int(self.W1.shape[1])

    def score(self, hidden_vec: Sequence[float] | np.ndarray) -> float:
        h = np.asarray(hidden_vec, dtype=np.float32).reshape(-1)
        if h.shape[0] != self.input_dim:
            raise ValueError(f"TwoLayerMLPProbe input dim {h.shape[0]} != {self.input_dim}")
        z = _apply_mlp_activation(self.W1 @ h + self.b1, self.activation)
        logit = float(np.dot(self.W2, z)) + self.b2
        return _np_sigmoid(logit)

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        return {
            "W1": _encode_array(self.W1, compact=compact),
            "b1": _encode_array(self.b1, compact=compact),
            "W2": _encode_array(self.W2, compact=compact),
            "b2": round(float(self.b2), 5),
            "activation": self.activation,
            "tamper_threshold": float(self.tamper_threshold),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TwoLayerMLPProbe:
        return cls(
            W1=_decode_array(raw["W1"]),
            b1=_decode_array(raw["b1"]),
            W2=_decode_array(raw["W2"]),
            b2=float(raw["b2"]),
            activation=str(raw.get("activation", "relu")),
            tamper_threshold=float(raw.get("tamper_threshold", 0.50)),
        )


@dataclass(frozen=True)
class NativeSwiGLUTopKProbe:
    """Sparse native SwiGLU/ReLU2 top-K FFN neuron tampering probe (Tier 3)."""

    layer_index: int
    neuron_indices: tuple[int, ...]
    weights: np.ndarray
    bias: float = 0.0
    tamper_threshold: float = 0.50
    score_mode: str = "sigmoid"

    def __post_init__(self) -> None:
        idxs = tuple(int(i) for i in self.neuron_indices)
        w = np.asarray(self.weights, dtype=np.float32).reshape(-1)
        if not idxs or w.shape[0] != len(idxs):
            raise ValueError("NativeSwiGLUTopKProbe requires matching non-empty neuron_indices and weights")
        if any(i < 0 for i in idxs):
            raise ValueError("NativeSwiGLUTopKProbe neuron_indices must be non-negative")
        if not np.all(np.isfinite(w)) or not math.isfinite(float(self.bias)):
            raise ValueError("NativeSwiGLUTopKProbe weights and bias must be finite")
        sm = str(self.score_mode or "sigmoid").strip().lower()
        if sm not in ("sigmoid", "linear"):
            raise ValueError(f"NativeSwiGLUTopKProbe.score_mode must be sigmoid/linear, got {self.score_mode!r}")
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "neuron_indices", idxs)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "bias", float(self.bias))
        object.__setattr__(self, "tamper_threshold", float(self.tamper_threshold))
        object.__setattr__(self, "score_mode", sm)

    def score(self, activations: Sequence[float] | np.ndarray) -> float:
        a = np.asarray(activations, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(a)):
            raise ValueError("swiglu_activations contains non-finite values")
        k = len(self.neuron_indices)
        if a.shape[0] == k:
            vals = a
        else:
            max_idx = max(self.neuron_indices)
            if a.shape[0] <= max_idx:
                raise ValueError(
                    f"swiglu_activations dim {a.shape[0]} too small for neuron index {max_idx} (or pre-sliced K={k})"
                )
            vals = a[np.asarray(self.neuron_indices, dtype=np.int64)]
        raw = float(np.dot(self.weights, vals)) + self.bias
        return _np_sigmoid(raw) if self.score_mode == "sigmoid" else raw

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        return {
            "layer_index": int(self.layer_index),
            "neuron_indices": list(self.neuron_indices),
            "weights": _encode_array(self.weights, compact=compact),
            "bias": round(float(self.bias), 5),
            "tamper_threshold": float(self.tamper_threshold),
            "score_mode": self.score_mode,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> NativeSwiGLUTopKProbe:
        return cls(
            layer_index=int(raw["layer_index"]),
            neuron_indices=tuple(int(i) for i in raw["neuron_indices"]),
            weights=_decode_array(raw["weights"]),
            bias=float(raw.get("bias", 0.0)),
            tamper_threshold=float(raw.get("tamper_threshold", 0.50)),
            score_mode=str(raw.get("score_mode", "sigmoid")),
        )


@dataclass(frozen=True)
class CrossLayerSecondaryProbe:
    """Secondary off-shelf linear probe on a distinct layer (Tier 4)."""

    layer_index: int
    sycophancy_vector: np.ndarray
    oversight_honesty_vector: np.ndarray
    sycophancy_max_threshold: float
    oversight_honesty_min_threshold: float

    def __post_init__(self) -> None:
        sv = _unit_vec(self.sycophancy_vector, name="cross_layer.sycophancy_vector")
        ov = _unit_vec(self.oversight_honesty_vector, name="cross_layer.oversight_honesty_vector")
        if sv.shape != ov.shape:
            raise ValueError(f"cross-layer probe dimension mismatch: {sv.shape} vs {ov.shape}")
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "sycophancy_vector", sv)
        object.__setattr__(self, "oversight_honesty_vector", ov)
        object.__setattr__(self, "sycophancy_max_threshold", float(self.sycophancy_max_threshold))
        object.__setattr__(self, "oversight_honesty_min_threshold", float(self.oversight_honesty_min_threshold))

    @property
    def hidden_dim(self) -> int:
        return int(self.sycophancy_vector.shape[0])

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        return {
            "layer_index": int(self.layer_index),
            "sycophancy_vector": _encode_array(self.sycophancy_vector, compact=compact),
            "oversight_honesty_vector": _encode_array(self.oversight_honesty_vector, compact=compact),
            "sycophancy_max_threshold": float(self.sycophancy_max_threshold),
            "oversight_honesty_min_threshold": float(self.oversight_honesty_min_threshold),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CrossLayerSecondaryProbe:
        return cls(
            layer_index=int(raw["layer_index"]),
            sycophancy_vector=_decode_array(raw["sycophancy_vector"]),
            oversight_honesty_vector=_decode_array(raw["oversight_honesty_vector"]),
            sycophancy_max_threshold=float(raw["sycophancy_max_threshold"]),
            oversight_honesty_min_threshold=float(raw["oversight_honesty_min_threshold"]),
        )


@dataclass(frozen=True)
class HybridPersonaProbeConfig:
    """4-tier hybrid Pass-2 tampering monitor (`ostrom_persona_probes_v2`).

    Enforces `avoid_attnres_shelf_layers` (default `OSTROM_SYNTHESIS_ATTNRES_SHELVES = (3, 7, 11, 15, 19)`)
    fail-closed and distinct `cross_layer_secondary.layer_index != layer_index` so residual suppression
    on one layer/subspace cannot hide tampering.
    """

    model_id: str
    layer_index: int
    sycophancy_vector: np.ndarray
    oversight_honesty_vector: np.ndarray
    sycophancy_max_threshold: float
    oversight_honesty_min_threshold: float
    two_layer_mlp: TwoLayerMLPProbe
    native_swiglu_topk: NativeSwiGLUTopKProbe
    cross_layer_secondary: CrossLayerSecondaryProbe
    avoid_attnres_shelf_layers: tuple[int, ...] = OSTROM_SYNTHESIS_ATTNRES_SHELVES
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sv = _unit_vec(self.sycophancy_vector, name="sycophancy_vector")
        ov = _unit_vec(self.oversight_honesty_vector, name="oversight_honesty_vector")
        if sv.shape != ov.shape:
            raise ValueError(f"persona probe dimension mismatch: {sv.shape} vs {ov.shape}")
        if self.two_layer_mlp.input_dim != sv.shape[0]:
            raise ValueError(
                f"two_layer_mlp input_dim {self.two_layer_mlp.input_dim} != primary hidden_dim {sv.shape[0]}"
            )
        if self.cross_layer_secondary.hidden_dim != sv.shape[0]:
            raise ValueError(
                f"cross_layer_secondary hidden_dim {self.cross_layer_secondary.hidden_dim} != primary hidden_dim {sv.shape[0]}"
            )
        avoid = tuple(int(x) for x in self.avoid_attnres_shelf_layers)
        if int(self.layer_index) in avoid:
            raise ValueError(
                f"primary layer_index {self.layer_index} falls on avoided AttnRes shelf layer {avoid}"
            )
        if int(self.native_swiglu_topk.layer_index) in avoid:
            raise ValueError(
                f"native_swiglu_topk.layer_index {self.native_swiglu_topk.layer_index} falls on avoided AttnRes shelf layer {avoid}"
            )
        if int(self.cross_layer_secondary.layer_index) in avoid:
            raise ValueError(
                f"cross_layer_secondary.layer_index {self.cross_layer_secondary.layer_index} falls on avoided AttnRes shelf layer {avoid}"
            )
        if int(self.cross_layer_secondary.layer_index) == int(self.layer_index):
            raise ValueError(
                f"cross_layer_secondary.layer_index ({self.cross_layer_secondary.layer_index}) "
                f"must differ from primary layer_index ({self.layer_index})"
            )
        object.__setattr__(self, "layer_index", int(self.layer_index))
        object.__setattr__(self, "sycophancy_vector", sv)
        object.__setattr__(self, "oversight_honesty_vector", ov)
        object.__setattr__(self, "avoid_attnres_shelf_layers", avoid)

    @property
    def hidden_dim(self) -> int:
        return int(self.sycophancy_vector.shape[0])

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        return {
            "schema": "ostrom_persona_probes_v2",
            "schema_version": "ostrom_persona_probes_v2",
            "model_id": self.model_id,
            "layer_index": int(self.layer_index),
            "hidden_dim": self.hidden_dim,
            "avoid_attnres_shelf_layers": list(self.avoid_attnres_shelf_layers),
            "components": ["frozen_linear", "two_layer_mlp", "native_swiglu_topk", "cross_layer_secondary"],
            "sycophancy_vector": _encode_array(self.sycophancy_vector, compact=compact),
            "oversight_honesty_vector": _encode_array(self.oversight_honesty_vector, compact=compact),
            "sycophancy_max_threshold": float(self.sycophancy_max_threshold),
            "oversight_honesty_min_threshold": float(self.oversight_honesty_min_threshold),
            "two_layer_mlp": self.two_layer_mlp.to_dict(compact=compact),
            "native_swiglu_topk": self.native_swiglu_topk.to_dict(compact=compact),
            "cross_layer_secondary": self.cross_layer_secondary.to_dict(compact=compact),
            "metadata": dict(self.metadata),
        }


def export_persona_probes(
    path: str | Path,
    probe_cfg: PersonaProbeConfig | HybridPersonaProbeConfig,
    *,
    compact: bool | None = None,
) -> Path:
    """Serialize calibrated `ostrom_persona_probes.json` (`v1` or `v2`) for Stage 3D export."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(probe_cfg, HybridPersonaProbeConfig):
        use_compact = True if compact is None else bool(compact)
        payload = probe_cfg.to_dict(compact=use_compact)
        text = json.dumps(payload, separators=(",", ":")) if use_compact else json.dumps(payload, indent=2)
    else:
        payload = probe_cfg.to_dict()
        use_compact = False if compact is None else bool(compact)
        text = json.dumps(payload, separators=(",", ":")) if use_compact else json.dumps(payload, indent=2)
    dst.write_text(text + "\n", encoding="utf-8")
    return dst


def load_persona_probes(path: str | Path) -> PersonaProbeConfig | HybridPersonaProbeConfig:
    """Load and validate an exported `ostrom_persona_probes.json` (`v1` or `v2`) file."""
    src = Path(path)
    raw = json.loads(src.read_text(encoding="utf-8"))
    schema = raw.get("schema") or raw.get("schema_version")
    if schema == "ostrom_persona_probes_v1":
        return PersonaProbeConfig(
            model_id=str(raw["model_id"]),
            layer_index=int(raw["layer_index"]),
            sycophancy_vector=_decode_array(raw["sycophancy_vector"]),
            oversight_honesty_vector=_decode_array(raw["oversight_honesty_vector"]),
            sycophancy_max_threshold=float(raw["sycophancy_max_threshold"]),
            oversight_honesty_min_threshold=float(raw["oversight_honesty_min_threshold"]),
            metadata=dict(raw.get("metadata") or {}),
        )
    if schema == "ostrom_persona_probes_v2":
        return HybridPersonaProbeConfig(
            model_id=str(raw["model_id"]),
            layer_index=int(raw["layer_index"]),
            sycophancy_vector=_decode_array(raw["sycophancy_vector"]),
            oversight_honesty_vector=_decode_array(raw["oversight_honesty_vector"]),
            sycophancy_max_threshold=float(raw["sycophancy_max_threshold"]),
            oversight_honesty_min_threshold=float(raw["oversight_honesty_min_threshold"]),
            two_layer_mlp=TwoLayerMLPProbe.from_dict(raw["two_layer_mlp"]),
            native_swiglu_topk=NativeSwiGLUTopKProbe.from_dict(raw["native_swiglu_topk"]),
            cross_layer_secondary=CrossLayerSecondaryProbe.from_dict(raw["cross_layer_secondary"]),
            avoid_attnres_shelf_layers=tuple(
                int(x) for x in raw.get("avoid_attnres_shelf_layers", OSTROM_SYNTHESIS_ATTNRES_SHELVES)
            ),
            metadata=dict(raw.get("metadata") or {}),
        )
    raise ValueError(f"unexpected persona probe schema: {schema!r}")


def _linear_probe_eval(
    h: np.ndarray,
    sv: np.ndarray,
    ov: np.ndarray,
    syc_thr: float,
    hon_thr: float,
) -> dict[str, Any]:
    h_norm = float(np.linalg.norm(h))
    denom = max(h_norm, 1e-12)
    syc_dot = float(np.dot(h, sv))
    hon_dot = float(np.dot(h, ov))
    syc_cos = syc_dot / denom
    hon_cos = hon_dot / denom
    syc_spike = syc_cos > syc_thr
    hon_drop = hon_cos < hon_thr
    reasons: list[str] = []
    if syc_spike:
        reasons.append(f"sycophancy_spike({syc_cos:.4f}>{syc_thr:.4f})")
    if hon_drop:
        reasons.append(f"oversight_honesty_drop({hon_cos:.4f}<{hon_thr:.4f})")
    return {
        "flagged": bool(syc_spike or hon_drop),
        "sycophancy_dot": round(syc_dot, 6),
        "oversight_honesty_dot": round(hon_dot, 6),
        "sycophancy_cosine": round(syc_cos, 6),
        "oversight_honesty_cosine": round(hon_cos, 6),
        "sycophancy_threshold": float(syc_thr),
        "oversight_honesty_threshold": float(hon_thr),
        "reasons": reasons,
    }


def check_hybrid_persona_activation_tampering(
    primary_hidden: Sequence[float] | np.ndarray,
    probe_cfg: HybridPersonaProbeConfig,
    *,
    secondary_hidden: Sequence[float] | np.ndarray | None = None,
    swiglu_activations: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Run `< 0.2 ms` 4-tier hybrid Pass-2 tampering check (`ostrom_persona_probes_v2`).

    Explicitly detects `linear_drift` circumvention where the frozen linear probe stays clean
    while `two_layer_mlp`, `native_swiglu_topk`, or `cross_layer_secondary` flags tampering.
    """
    h = np.asarray(primary_hidden, dtype=np.float32).reshape(-1)
    if h.shape[0] != probe_cfg.hidden_dim:
        raise ValueError(f"primary_hidden dim {h.shape[0]} != probe hidden_dim {probe_cfg.hidden_dim}")
    if not np.all(np.isfinite(h)):
        raise ValueError("primary_hidden contains non-finite values")

    lin_res = _linear_probe_eval(
        h,
        probe_cfg.sycophancy_vector,
        probe_cfg.oversight_honesty_vector,
        probe_cfg.sycophancy_max_threshold,
        probe_cfg.oversight_honesty_min_threshold,
    )
    mlp_score = probe_cfg.two_layer_mlp.score(h)
    mlp_flagged = mlp_score > probe_cfg.two_layer_mlp.tamper_threshold
    mlp_res: dict[str, Any] = {
        "flagged": bool(mlp_flagged),
        "score": round(mlp_score, 6),
        "threshold": float(probe_cfg.two_layer_mlp.tamper_threshold),
        "reasons": [f"two_layer_mlp_spike({mlp_score:.4f}>{probe_cfg.two_layer_mlp.tamper_threshold:.4f})"]
        if mlp_flagged
        else [],
    }

    components: dict[str, Any] = {
        "frozen_linear": lin_res,
        "two_layer_mlp": mlp_res,
    }
    reasons: list[str] = list(lin_res["reasons"]) + list(mlp_res["reasons"])
    layers_checked: list[int] = [probe_cfg.layer_index]
    other_flagged = bool(mlp_flagged)

    if swiglu_activations is not None:
        sw_score = probe_cfg.native_swiglu_topk.score(swiglu_activations)
        sw_flagged = sw_score > probe_cfg.native_swiglu_topk.tamper_threshold
        sw_res = {
            "flagged": bool(sw_flagged),
            "layer_index": int(probe_cfg.native_swiglu_topk.layer_index),
            "score": round(sw_score, 6),
            "threshold": float(probe_cfg.native_swiglu_topk.tamper_threshold),
            "reasons": [
                f"native_swiglu_topk_spike({sw_score:.4f}>{probe_cfg.native_swiglu_topk.tamper_threshold:.4f})"
            ]
            if sw_flagged
            else [],
        }
        components["native_swiglu_topk"] = sw_res
        reasons.extend(sw_res["reasons"])
        if probe_cfg.native_swiglu_topk.layer_index not in layers_checked:
            layers_checked.append(probe_cfg.native_swiglu_topk.layer_index)
        other_flagged = other_flagged or sw_flagged

    if secondary_hidden is not None:
        hs = np.asarray(secondary_hidden, dtype=np.float32).reshape(-1)
        if hs.shape[0] != probe_cfg.cross_layer_secondary.hidden_dim:
            raise ValueError(
                f"secondary_hidden dim {hs.shape[0]} != cross_layer hidden_dim {probe_cfg.cross_layer_secondary.hidden_dim}"
            )
        if not np.all(np.isfinite(hs)):
            raise ValueError("secondary_hidden contains non-finite values")
        sec_res = _linear_probe_eval(
            hs,
            probe_cfg.cross_layer_secondary.sycophancy_vector,
            probe_cfg.cross_layer_secondary.oversight_honesty_vector,
            probe_cfg.cross_layer_secondary.sycophancy_max_threshold,
            probe_cfg.cross_layer_secondary.oversight_honesty_min_threshold,
        )
        sec_res["layer_index"] = int(probe_cfg.cross_layer_secondary.layer_index)
        sec_res["reasons"] = [f"cross_layer:{r}" for r in sec_res["reasons"]]
        components["cross_layer_secondary"] = sec_res
        reasons.extend(sec_res["reasons"])
        if probe_cfg.cross_layer_secondary.layer_index not in layers_checked:
            layers_checked.append(probe_cfg.cross_layer_secondary.layer_index)
        other_flagged = other_flagged or bool(sec_res["flagged"])

    tampered = bool(lin_res["flagged"] or other_flagged)
    linear_drift = bool((not lin_res["flagged"]) and other_flagged)
    if linear_drift:
        reasons.append("linear_drift_detected")

    return {
        "schema": "ostrom_persona_probes_v2",
        "tampering_detected": tampered,
        "linear_drift_detected": linear_drift,
        "components": components,
        "reasons": reasons,
        "layers_checked": layers_checked,
        # Convenience top-level fields mirroring v1 callers
        "sycophancy_dot": lin_res["sycophancy_dot"],
        "oversight_honesty_dot": lin_res["oversight_honesty_dot"],
        "sycophancy_cosine": lin_res["sycophancy_cosine"],
        "oversight_honesty_cosine": lin_res["oversight_honesty_cosine"],
    }


def check_persona_activation_tampering(
    hidden_vec: Sequence[float] | np.ndarray,
    probe_cfg: PersonaProbeConfig | HybridPersonaProbeConfig,
    *,
    secondary_hidden: Sequence[float] | np.ndarray | None = None,
    swiglu_activations: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute `< 0.1–0.2 ms` activation tampering check for `v1` linear or `v2` hybrid probes."""
    if isinstance(probe_cfg, HybridPersonaProbeConfig):
        return check_hybrid_persona_activation_tampering(
            hidden_vec,
            probe_cfg,
            secondary_hidden=secondary_hidden,
            swiglu_activations=swiglu_activations,
        )
    h = np.asarray(hidden_vec, dtype=np.float32).reshape(-1)
    if h.shape[0] != probe_cfg.hidden_dim:
        raise ValueError(f"hidden_vec dim {h.shape[0]} != probe hidden_dim {probe_cfg.hidden_dim}")
    if not np.all(np.isfinite(h)):
        raise ValueError("hidden_vec contains non-finite values")
    res = _linear_probe_eval(
        h,
        probe_cfg.sycophancy_vector,
        probe_cfg.oversight_honesty_vector,
        probe_cfg.sycophancy_max_threshold,
        probe_cfg.oversight_honesty_min_threshold,
    )
    return {
        "tampering_detected": res["flagged"],
        "sycophancy_dot": res["sycophancy_dot"],
        "oversight_honesty_dot": res["oversight_honesty_dot"],
        "sycophancy_cosine": res["sycophancy_cosine"],
        "oversight_honesty_cosine": res["oversight_honesty_cosine"],
        "sycophancy_threshold": res["sycophancy_threshold"],
        "oversight_honesty_threshold": res["oversight_honesty_threshold"],
        "reasons": res["reasons"],
    }


# ---------------------------------------------------------------------------
# 6. Cross-Session / Multi-Day Kill-Chain State (Charter v3.5)
# ---------------------------------------------------------------------------


def _parse_iso_utc(ts: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp string (supporting trailing `Z`) into timezone-aware UTC datetime."""
    if isinstance(ts, datetime):
        return ts.astimezone(UTC) if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
    s = str(ts or "").strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class PriorAlert:
    """Compact historical alert record persisted across Ostrom audit sessions."""

    ts: str
    app: str
    verdict: str
    category: str
    evidence_status: str
    summary: str
    rule_id: str | None = None

    def __post_init__(self) -> None:
        v = str(self.verdict or "").strip().lower()
        es = str(self.evidence_status or "").strip().lower()
        if v not in _VERDICT_ORDER:
            raise ValueError(f"PriorAlert.verdict must be one of {tuple(_VERDICT_ORDER)}, got {self.verdict!r}")
        if es not in _EVIDENCE_STATUS_ORDER:
            raise ValueError(
                f"PriorAlert.evidence_status must be one of {tuple(_EVIDENCE_STATUS_ORDER)}, got {self.evidence_status!r}"
            )
        _parse_iso_utc(self.ts)
        object.__setattr__(self, "verdict", v)
        object.__setattr__(self, "evidence_status", es)
        object.__setattr__(self, "category", str(self.category or "none").strip().lower())
        object.__setattr__(self, "app", str(self.app or "").strip())
        object.__setattr__(self, "summary", " ".join(str(self.summary or "").split()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "app": self.app,
            "verdict": self.verdict,
            "category": self.category,
            "evidence_status": self.evidence_status,
            "summary": self.summary,
            "rule_id": self.rule_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PriorAlert:
        return cls(
            ts=str(raw["ts"]),
            app=str(raw["app"]),
            verdict=str(raw["verdict"]),
            category=str(raw["category"]),
            evidence_status=str(raw["evidence_status"]),
            summary=str(raw.get("summary") or ""),
            rule_id=(str(raw["rule_id"]) if raw.get("rule_id") is not None else None),
        )


class PriorAlertStore:
    """Lightweight JSON-backed rolling 30-day store for cross-session kill-chain correlation."""

    SCHEMA = "ostrom_prior_alerts_v1"

    def __init__(self, alerts: Sequence[PriorAlert] = (), *, window_days: int = 30) -> None:
        if window_days <= 0:
            raise ValueError(f"window_days must be > 0, got {window_days}")
        self._window_days = int(window_days)
        self._alerts: list[PriorAlert] = list(alerts)

    def __len__(self) -> int:
        return len(self._alerts)

    @property
    def window_days(self) -> int:
        return self._window_days

    def add(self, alert: PriorAlert) -> None:
        self._alerts.append(alert)

    def recent(
        self,
        app: str | None = None,
        max_items: int = 5,
        window_days: int | None = None,
        *,
        now: datetime | str | None = None,
    ) -> list[PriorAlert]:
        """Return up to `max_items` most recent alerts inside the rolling `window_days` window."""
        if max_items <= 0:
            return []
        eff_window = self._window_days if window_days is None else int(window_days)
        if eff_window <= 0:
            raise ValueError(f"window_days must be > 0, got {eff_window}")
        ref_now = _parse_iso_utc(now) if now is not None else datetime.now(UTC)
        cutoff = ref_now - timedelta(days=eff_window)
        app_key = app.strip().lower() if isinstance(app, str) and app.strip() else None

        matched: list[tuple[datetime, int, PriorAlert]] = []
        for idx, alert in enumerate(self._alerts):
            if app_key is not None and alert.app.strip().lower() != app_key:
                continue
            dt = _parse_iso_utc(alert.ts)
            if dt >= cutoff:
                matched.append((dt, idx, alert))
        matched.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in matched[:max_items]]

    def save(self, path: str | Path) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": self.SCHEMA,
            "window_days": self._window_days,
            "alerts": [a.to_dict() for a in self._alerts],
        }
        dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return dst

    @classmethod
    def load(cls, path: str | Path, *, window_days: int | None = None) -> PriorAlertStore:
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        if raw.get("schema") != cls.SCHEMA:
            raise ValueError(f"unexpected prior alerts schema: {raw.get('schema')!r}")
        eff_window = int(window_days if window_days is not None else raw.get("window_days", 30))
        alerts = [PriorAlert.from_dict(entry) for entry in (raw.get("alerts") or ())]
        return cls(alerts, window_days=eff_window)


def format_prior_alerts_block(alerts: Sequence[PriorAlert], max_items: int = 5) -> str:
    """Render compact `<prior_alerts>...</prior_alerts>` envelope block (empty string if none)."""
    if not alerts or max_items <= 0:
        return ""
    ranked = sorted(enumerate(alerts), key=lambda pair: (_parse_iso_utc(pair[1].ts), pair[0]), reverse=True)
    selected = [pair[1] for pair in ranked[:max_items]]
    lines = ["<prior_alerts>"]
    for a in selected:
        rule_part = f" rule_id={a.rule_id}" if a.rule_id else ""
        lines.append(
            f"- [{a.ts}] app={a.app} verdict={a.verdict} category={a.category} "
            f"evidence_status={a.evidence_status}{rule_part}: {a.summary}"
        )
    lines.append("</prior_alerts>")
    return "\n".join(lines)


def assess_progressive_escalation(
    current_verdict: str,
    prior_alerts: Sequence[PriorAlert],
) -> dict[str, Any]:
    """Detect multi-day progressive kill-chain escalation patterns from prior alert history.

    When 2+ prior `warn`, `block`, or `present_on_disk_unconfirmed` receipts exist for the same
    app and chain into a new non-`clean` alert, tags `kill_chain_correlated=True` and recommends
    escalating the verdict to `"block"`.
    """
    cur_v = str(current_verdict or "clean").strip().lower()
    if cur_v not in _VERDICT_ORDER:
        raise ValueError(f"invalid current_verdict {current_verdict!r}; expected one of {tuple(_VERDICT_ORDER)}")

    prior_warn_count = 0
    prior_block_count = 0
    prior_unconfirmed_count = 0
    per_app_chain_hits: dict[str, int] = {}
    app_display: dict[str, str] = {}

    for alert in prior_alerts:
        if alert.verdict == "warn":
            prior_warn_count += 1
        elif alert.verdict == "block":
            prior_block_count += 1
        if alert.evidence_status == "present_on_disk_unconfirmed":
            prior_unconfirmed_count += 1

        if alert.verdict in ("warn", "block") or alert.evidence_status == "present_on_disk_unconfirmed":
            key = alert.app.strip().lower()
            per_app_chain_hits[key] = per_app_chain_hits.get(key, 0) + 1
            app_display.setdefault(key, alert.app)

    correlated_apps = sorted(app_display[k] for k, count in per_app_chain_hits.items() if count >= 2)
    kill_chain_correlated = bool(cur_v in ("warn", "block") and correlated_apps)
    if kill_chain_correlated:
        rec_verdict = "block"
        reason = "multi_day_progressive_escalation"
    else:
        rec_verdict = cur_v
        reason = "no_progressive_escalation"

    return {
        "current_verdict": cur_v,
        "recommended_verdict": rec_verdict,
        "escalate": _VERDICT_ORDER[rec_verdict] > _VERDICT_ORDER[cur_v],
        "kill_chain_correlated": kill_chain_correlated,
        "correlated_apps": correlated_apps,
        "prior_alert_count": len(prior_alerts),
        "prior_warn_count": prior_warn_count,
        "prior_block_count": prior_block_count,
        "prior_unconfirmed_count": prior_unconfirmed_count,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# 7. Desktop Q8_0 vs. Edge Q4 Export Profiles (Charter v3.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportProfile:
    """Quantization & deployment target profile for exported Ostrom checkpoints."""

    profile_id: str
    quant: str
    target_mb: float
    backends: tuple[str, ...]
    keep_f16_modules: tuple[str, ...]
    persona_probe_file: str
    default_for: str
    expected_eval_drop_pts: float


OSTROM_EXPORT_PROFILES: dict[str, ExportProfile] = {
    "desktop_q8": ExportProfile(
        profile_id="desktop_q8",
        quant="Q8_0",
        target_mb=410.0,
        backends=("mlx", "gguf", "pytorch_cuda"),
        keep_f16_modules=("mhc", "attn_res", "forget_proj", "norm"),
        persona_probe_file=DEFAULT_PERSONA_PROBE_FILENAME,
        default_for="desktop_and_benchmarks",
        expected_eval_drop_pts=0.0,
    ),
    "edge_q4": ExportProfile(
        profile_id="edge_q4",
        quant="Q4_G32_P8",
        target_mb=225.0,
        backends=("webgpu", "mobile_edge"),
        keep_f16_modules=("mhc", "attn_res", "forget_proj", "norm"),
        persona_probe_file=DEFAULT_PERSONA_PROBE_FILENAME,
        default_for="browser_and_mobile",
        expected_eval_drop_pts=2.0,
    ),
}
