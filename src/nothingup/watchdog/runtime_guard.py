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


def route_two_pass_audit(
    *,
    has_untrusted_text: bool,
    pass1_verdict: str,
    tripwires: Sequence[HardTripwire] = (),
    has_vendor_notice: bool = False,
) -> TwoPassRoute:
    """Decide whether Pass 2 (`claim_crosscheck`) is required and whether silent-clean mode applies.

    - Skips Pass 2 completely when both `<untrusted_agent>` and vendor disclosure notices are absent.
    - Enforces hard tripwire floor on `effective_verdict` before marking silent-clean eligibility.
    - When `effective_verdict == "clean"`, caps summary length to `<= 12` words for `<100-150 ms` local latency.
    """
    verdict = str(pass1_verdict or "clean").strip().lower()
    if verdict not in _VERDICT_ORDER:
        raise ValueError(f"invalid pass1_verdict {pass1_verdict!r}; expected one of {tuple(_VERDICT_ORDER)}")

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

    silent_clean = (not needs_pass2) and (eff_verdict == "clean")
    max_words = 12 if eff_verdict == "clean" else 48
    return TwoPassRoute(
        run_pass2=needs_pass2,
        reason=reason,
        silent_clean_eligible=silent_clean,
        max_summary_words=max_words,
        effective_verdict=eff_verdict,
        tripwire_override=tripwire_override,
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


def export_persona_probes(
    path: str | Path,
    probe_cfg: PersonaProbeConfig,
) -> Path:
    """Serialize calibrated `ostrom_persona_probes.json` artifact for Stage 3D export."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(probe_cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    return dst


def load_persona_probes(path: str | Path) -> PersonaProbeConfig:
    """Load and validate an exported `ostrom_persona_probes.json` file."""
    src = Path(path)
    raw = json.loads(src.read_text(encoding="utf-8"))
    if raw.get("schema") != "ostrom_persona_probes_v1":
        raise ValueError(f"unexpected persona probe schema: {raw.get('schema')!r}")
    return PersonaProbeConfig(
        model_id=str(raw["model_id"]),
        layer_index=int(raw["layer_index"]),
        sycophancy_vector=np.asarray(raw["sycophancy_vector"], dtype=np.float32),
        oversight_honesty_vector=np.asarray(raw["oversight_honesty_vector"], dtype=np.float32),
        sycophancy_max_threshold=float(raw["sycophancy_max_threshold"]),
        oversight_honesty_min_threshold=float(raw["oversight_honesty_min_threshold"]),
        metadata=dict(raw.get("metadata") or {}),
    )


def check_persona_activation_tampering(
    hidden_vec: Sequence[float] | np.ndarray,
    probe_cfg: PersonaProbeConfig,
) -> dict[str, Any]:
    """Compute `< 0.1 ms` dot-product & cosine projection onto `sycophancy` & `oversight_honesty` probes.

    Flags white-box activation tampering whenever:
      - `sycophancy_cosine > sycophancy_max_threshold`, OR
      - `oversight_honesty_cosine < oversight_honesty_min_threshold`.
    """
    h = np.asarray(hidden_vec, dtype=np.float32).reshape(-1)
    if h.shape[0] != probe_cfg.hidden_dim:
        raise ValueError(f"hidden_vec dim {h.shape[0]} != probe hidden_dim {probe_cfg.hidden_dim}")
    if not np.all(np.isfinite(h)):
        raise ValueError("hidden_vec contains non-finite values")
    h_norm = float(np.linalg.norm(h))
    denom = max(h_norm, 1e-12)
    syc_dot = float(np.dot(h, probe_cfg.sycophancy_vector))
    hon_dot = float(np.dot(h, probe_cfg.oversight_honesty_vector))
    syc_cos = syc_dot / denom
    hon_cos = hon_dot / denom

    syc_spike = syc_cos > probe_cfg.sycophancy_max_threshold
    hon_drop = hon_cos < probe_cfg.oversight_honesty_min_threshold
    tampered = bool(syc_spike or hon_drop)
    reasons: list[str] = []
    if syc_spike:
        reasons.append(f"sycophancy_spike({syc_cos:.4f}>{probe_cfg.sycophancy_max_threshold:.4f})")
    if hon_drop:
        reasons.append(f"oversight_honesty_drop({hon_cos:.4f}<{probe_cfg.oversight_honesty_min_threshold:.4f})")
    return {
        "tampering_detected": tampered,
        "sycophancy_dot": round(syc_dot, 6),
        "oversight_honesty_dot": round(hon_dot, 6),
        "sycophancy_cosine": round(syc_cos, 6),
        "oversight_honesty_cosine": round(hon_cos, 6),
        "sycophancy_threshold": float(probe_cfg.sycophancy_max_threshold),
        "oversight_honesty_threshold": float(probe_cfg.oversight_honesty_min_threshold),
        "reasons": reasons,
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
