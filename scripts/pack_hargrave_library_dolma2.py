#!/usr/bin/env python3
"""Commercial-Clean Raw-Library `dolma2-100352` Modular 5.0B-Leg Megashard Packer for Hargrave Flagship.

Reads directly from `az://library-private/v1/<source>/part-*.parquet` (indexed in `library.text_files`)
and packs strictly commercial-clean `uint32` megashards in AI2's Apache-2.0 `dolma2` vocabulary
(`1b815cdc15994019db0576be7484787a100e2253`, `vocab=100,352`, `eos_id=100,257`).

Design guarantees:
  1. Double-lock commercial licence enforcement: validates BOTH source-level licence (`library.sources`)
     AND every parquet row's `licence` column against `nothingup.corpus.licences`
     (`commercial_allowed=True`, `no_derivatives=False`, `posture in {"commercial_clean", "commercial_attributed"}`),
     plus an explicit hard denylist blocking NC/ND/unprovenanced/pending-legal-read sources.
  2. Modular 5.0B-token legs (`--leg N --tokens 5000000000 --regime 1a|1b|2`) with deterministic
     per-source cursor state (`cursor_state.json`) so consecutive 5B legs never repeat documents unless a
     small curated source wraps within its `max_epochs` ceiling.
  3. Live 5B review-gate adaptability via `--mix-override` (JSON string or file path overriding any
     pillar weight or source share for the next leg, while preserving hard safety caps).
  4. Retains the locked `0.5%` commercial-clean Australian factual slice (`australian-web-5b`, `cc-by-4.0`)
     inside the Web/English pillar while anchoring prose register on Enlightenment / classic / UK parliamentary
     literature for Hargrave's Commonwealth/UK Voltaire/Swift voice.
  5. Strictly `--pack-only` (completely decoupled from Vast queueing), resumable Azure shard uploads,
     built-in `verify_olmo3_id_parity`, and full provenance manifests (`pillar_tokens`, `source_tokens`,
     `licence_tokens`, `cursor_before`, `cursor_after`).

Examples:
    # Offline dry-run preview of Leg 1 (5.0B, Stage 1A default mix):
    .venv/bin/python scripts/pack_hargrave_library_dolma2.py --leg 1 --regime 1a --dry-run

    # Dry-run Leg 3 with a 5B review adjustment (+4% Knowledge, -4% Web):
    .venv/bin/python scripts/pack_hargrave_library_dolma2.py --leg 3 --regime 1a \
        --mix-override '{"web_english": 0.26, "knowledge_science": 0.26}' --dry-run

    # Verify live Postgres `library.text_files` coverage + commercial licences:
    .venv/bin/python scripts/pack_hargrave_library_dolma2.py --leg 1 --regime 1a --check-pg --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.corpus.licences import LICENCES_SEED, LicenceDef  # noqa: E402
from nothingup.corpus.tokeniser_dolma2 import (  # noqa: E402
    DOLMA2_EOS_ID_EXPECTED,
    DOLMA2_TARGET_VOCAB,
)

DOLMA2_TOKENISER_ID = "1b815cdc15994019db0576be7484787a100e2253"
LIBRARY_PRIVATE_URI = "az://library-private"
SHARDS_CONTAINER_URI = "az://thorp-shards"
DEFAULT_LEG_TOKENS = 5_000_000_000
DEFAULT_SHARD_TOKENS = 250_000_000  # 20 shards per 5.0B leg (~1.0 GB uint32 each)

HISTORICAL_OCR_SOURCES: frozenset[str] = frozenset(
    {
        "common-corpus-english",
        "common-pile-pre-1929",
        "blbooks",
        "incunabula",
        "faded-page",
    }
)

_OCR_NONCLEAN_RE = re.compile(r"[^A-Za-z0-9 \t\r\n.,;:!?'\"()\[\]{}\-—–/&%$]")


def _is_clean_historical_text(text: str) -> bool:
    """Reject noisy OCR documents from historical archives while preserving clean classic prose.

    Uses a bounded head+tail sample and C-speed regex so 4 MB concatenated rows validate in <1 ms.
    """
    if not text or len(text) < 80:
        return False
    sample = text if len(text) <= 16_384 else (text[:8192] + "\n" + text[-8192:])
    n = len(sample)
    if sample.count("\ufffd") / n > 0.002:
        return False
    bad_chars = len(_OCR_NONCLEAN_RE.findall(sample))
    if (n - bad_chars) / n < 0.72:
        return False
    toks = sample.split()
    if len(toks) >= 4:
        lone_ocr = sum(1 for tok in toks if len(tok) == 1 and tok.isalpha() and tok not in ("a", "A", "I"))
        if lone_ocr / len(toks) > 0.12:
            return False
    return True


class _SourceReader:
    """Buffered per-source document iterator so mid-batch quantum stops never drop documents."""

    def __init__(self, gen: Any, *, ocr_filter: bool = False) -> None:
        self._gen = gen
        self._ocr_filter = bool(ocr_filter)
        self._buf: deque[str] = deque()
        self.exhausted = False
        self.ocr_rejected = 0

    def next_doc(self) -> str | None:
        while True:
            if not self._buf:
                if self.exhausted:
                    return None
                try:
                    batch = next(self._gen)
                except StopIteration:
                    self.exhausted = True
                    return None
                if isinstance(batch, str):
                    self._buf.append(batch)
                else:
                    self._buf.extend(batch)
                continue
            txt = self._buf.popleft()
            if self._ocr_filter and not _is_clean_historical_text(txt):
                self.ocr_rejected += 1
                continue
            return txt

    def prime(self) -> None:
        """Fetch the initial batch into the buffer without dropping documents (safe for parallel warm-start)."""
        if self._buf or self.exhausted:
            return
        try:
            batch = next(self._gen)
        except StopIteration:
            self.exhausted = True
            return
        if isinstance(batch, str):
            self._buf.append(batch)
        else:
            self._buf.extend(batch)

    def put_back(self, txt: str) -> None:
        self._buf.appendleft(txt)
COMMERCIAL_POSTURES: frozenset[str] = frozenset({"commercial_clean", "commercial_attributed"})

_LICENCE_BY_ID: dict[str, LicenceDef] = {lic.id: lic for lic in LICENCES_SEED}

# Explicit hard-blocked sources (NC, ND, mixed-nc, pending-legal-read, unprovenanced, or legacy AU persona).
HARD_BLOCKED_SOURCES: frozenset[str] = frozenset(
    {
        "reasoning-traces",
        "hansard",
        "hansard-speech",
        "hansard-qwn",
        "open-australian-legal",
        "kno-arc-corpus",
        "arc-corpus",
        "ratings-ncd",
        "char-safety-pku-nc",
        "au-localised",
        "local",
        "chat-open",
        "chat-human",
        "scottish-parliament",
        "scotus-arguments",
        "char-za-trc-hearings",
        "char-za-trc-report",
        "char-za-trc-decisions",
        "nasa-oral-history",
        "annomi",
        "au-identity",
        "au-ratings",
        "pm-transcripts",
        "nt-hansard",
        "robodebt-hearings",
        "gutenberg-australia",
        "australian-web-1b",
    }
)

# Explicit hard-blocked licence tokens (belt-and-suspenders on top of licences.py).
HARD_BLOCKED_LICENCE_SUBSTRINGS: tuple[str, ...] = (
    "-nc",
    "-nd",
    "noncommercial",
    "mixed-nc",
    "pending-legal",
    "unprovenanced",
    "academic-nc",
)

# Hard maximum share caps for noisy/regional sources across any leg (expressed as fraction of total leg tokens).
HARD_SOURCE_CAPS: dict[str, float] = {
    "australian-web-5b": 0.01,        # Target 0.5% factual AU slice; never exceed 1.0%
    "common-pile-github-threads": 0.02,
    "common-pile-stackexchange": 0.015,
    "wikipedia-talk": 0.005,
}

# Optional permissive security corpora ingested via CPU pass before Stage 1B/2.
# Automatically included when present in `library.text_files` and cleanly skipped + renormalized when absent.
OPTIONAL_SECURITY_SOURCES: frozenset[str] = frozenset(
    {
        "sec-nvd-cve-pd",
        "sec-mitre-attack-apache",
        "sec-owasp-ccbysa",
        "sec-ietf-security-rfcs",
        "sec-sigma-yara-rules",
        # Wave-2 Security Beast corpora (Charter v3.5.3; auto-renormalized when absent):
        "sec-powershell-sysmon-ccby",
        "sec-linux-os-audit-docs",
        "sec-network-packets-zeek-bsd",
        "sec-bash-lolbins-mit",
        "sec-supply-chain-osv-ccby",
        "sec-cisa-kev-advisories-pd",
    }
)

# Canonical 8 Flagship Content Pillars mapped to verified commercial-clean `library.sources` with intra-pillar weights.
# Base weights keep Stage 1A (`regime="1a"`) bit-for-bit untouched; Charter v3 cybernetics/multi-agent, MCP,
# and optional permissive security sources carry weight 0.0 here and activate in REGIME_PILLAR_SOURCE_OVERRIDES["1b"/"2"].
PILLAR_SOURCES: dict[str, dict[str, float]] = {
    "web_english": {
        "dolma3-mix-150b": 0.720,
        "fineweb-edu": 0.235,
        "australian-web-5b": 0.0167,  # 0.0167 * 0.30 = 0.50% in Stage 1A (explicitly pinned to 0.50% globally below!)
        "us-pd-news": 0.0123,
        "common-pile-news": 0.008,
        "common-pile-loc": 0.008,
    },
    "knowledge_science": {
        "dolma3-nemotron-qa": 0.14,
        "dolma3-nemotron-qa-c37": 0.08,
        "dolma3-wiki-rcqa": 0.12,
        "dolma3-wiki-rcqa-c37": 0.05,
        "wikipedia-en-2026": 0.11,
        "physics-arxiv-cc-by": 0.08,
        "common-pile-doab": 0.08,
        "common-pile-arxiv": 0.035,
        "common-pile-pubmed": 0.035,
        "common-pile-pes2o": 0.035,
        "common-pile-wikimedia-extra": 0.025,
        "common-pile-pressbooks": 0.025,
        "common-pile-libretexts": 0.020,
        "kno-wikibooks": 0.020,
        "wikipedia-simple": 0.020,
        "common-pile-bhl": 0.020,
        "common-pile-usgpo": 0.020,
        "common-pile-regulations": 0.015,
        "common-pile-uspto": 0.015,
        "common-pile-caselaw": 0.015,
        "kno-wikiversity": 0.010,
        "common-pile-oercommons": 0.005,
        "physics-arxiv-cc0": 0.005,
        "physics-arxiv-cc-by-sa": 0.005,
        "vert-health-openfda": 0.005,
        "kno-openstax": 0.006,
        "sci-nasa-ntrs": 0.002,
        "sci-nist-pubs": 0.002,
        # Active in Stage 1B/2 via REGIME_PILLAR_SOURCE_OVERRIDES (0.0 keeps Stage 1A untouched):
        # arXiv multi-agent systems (cs.MA), systems control (cs.SY), and cybernetics/VSM (NOT cybersecurity).
        "cyber-arxiv-cc-by": 0.0,
        "cyber-papers-cc-by": 0.0,
        # Optional permissive security corpora (auto-renormalized when absent from library.text_files):
        "sec-nvd-cve-pd": 0.0,
        "sec-mitre-attack-apache": 0.0,
        "sec-owasp-ccbysa": 0.0,
        "sec-ietf-security-rfcs": 0.0,
        # Wave-2 Security Beast corpora (Charter v3.5.3):
        "sec-network-packets-zeek-bsd": 0.0,
        "sec-supply-chain-osv-ccby": 0.0,
        "sec-cisa-kev-advisories-pd": 0.0,
    },
    "math_reasoning": {
        "finemath-3": 0.28,
        "finemath": 0.12,
        "dolma3-cranemath": 0.14,
        "dolma3-cranemath-c37": 0.06,
        "dolma3-math-books": 0.12,
        "dolma3-math-books-c37": 0.05,
        "dolma3-qwq-traces": 0.08,
        "dolma3-qwq-traces-c37": 0.04,
        "dolma3-megamatt": 0.04,
        "openmathreasoning": 0.045,
        "for-se-maths-logic": 0.018,
        "tinygsm": 0.004,
        "maths-oeis": 0.003,
    },
    "code_engineering": {
        "dolma3-cranecode": 0.30,
        "dolma3-cranecode-c37": 0.12,
        "common-pile-code-python": 0.18,
        "common-pile-code-javascript": 0.12,
        "stack-edu-python": 0.05,
        "stack-edu-javascript": 0.05,
        "stack-edu-c": 0.025,
        "stack-edu-cpp": 0.025,
        "stack-edu-rust": 0.025,
        "stack-edu-shell": 0.015,
        "stack-edu-sql": 0.015,
        "mcp-swe-smith": 0.015,
        "mcp-apis-guru-openapi": 0.010,
        "tool-mcp-sdks": 0.010,
        "tool-mcp-spec": 0.005,
        "tool-mcp-docs": 0.005,
        "tool-mcp-extensions": 0.0,
        "for-mcp-discussions": 0.0,
        "sec-sigma-yara-rules": 0.0,
        # Wave-2 Security Beast corpora (Charter v3.5.3):
        "sec-powershell-sysmon-ccby": 0.0,
        "sec-linux-os-audit-docs": 0.0,
        "sec-bash-lolbins-mit": 0.0,
        "common-pile-peps": 0.005,
        "tool-rust-rfcs": 0.005,
        "common-pile-github-threads": 0.020,  # Hard-capped <= 2.0% of total leg
    },
    "enlightenment_prose": {
        "common-pile-pre-1929": 0.28,
        "common-corpus-english": 0.26,
        "blbooks": 0.145,
        "common-pile-uk-hansard": 0.11,
        "oireachtas": 0.060,
        "gutenberg": 0.06,
        "uk-committee-evidence": 0.04,
        "ni-assembly": 0.015,
        "faded-page": 0.010,
        "incunabula": 0.010,
        "standard-ebooks": 0.005,
        "uk-hansard-lords-russell": 0.005,
    },
    "long_context": {
        "dolma3-longmino-synth": 0.50,
        "mcp-synth-longctx-4k8k": 0.10,
        "blbooks": 0.12,
        "physics-arxiv-cc-by": 0.10,
        "common-pile-uk-hansard": 0.08,
        "govinfo-chrg": 0.06,
        "gutenberg": 0.04,
    },
    "tool_agent_seeds": {
        "mcp-toucan-qwen3": 0.34,
        "mcp-toucan-kimi": 0.28,
        "mcp-toucan-sft": 0.14,
        "mcp-synth-universal": 0.08,
        "mcp-synth-longctx-4k8k": 0.06,
        "mcp-glaive-v2": 0.03,
        "mcp-hermes-reasoning": 0.025,
        "mcp-apigen-60k": 0.02,
        "function-calling-open": 0.015,
        "mcp-toolace": 0.005,
        "mcp-nestful": 0.005,
        # Active in Stage 1B/2 via REGIME_PILLAR_SOURCE_OVERRIDES (0.0 keeps Stage 1A untouched):
        "cyber-arxiv-cc-by": 0.0,
        "cyber-papers-cc-by": 0.0,
        "for-mcp-discussions": 0.0,
        "tool-mcp-extensions": 0.0,
    },
    "character_ethics": {
        "char-se-character-forums": 0.23,
        "common-pile-stackexchange": 0.25,  # Capped <= 1.5% of total leg
        "wikipedia-talk": 0.10,             # Capped <= 0.5% of total leg
        "smol-smoltalk": 0.12,
        "char-us-tribunals-oversight": 0.07,
        "char-open-philosophy-books": 0.06,
        "char-oa-ethics-philosophy": 0.04,
        "char-uk-inquiries": 0.03,
        "for-open-peer-review": 0.030,
        "oa-bertrand-russell": 0.025,
        "char-intl-human-rights": 0.015,
        "char-moral-reasoning": 0.015,
        "char-authors-explained": 0.015,
    },
}

# Locked default pillar mixes per Flagship regime (sums to 1.000).
# Every 5.0B review gate can pass `--mix-override` to adapt any pillar cleanly for the next leg.
REGIME_MIXES: dict[str, dict[str, float]] = {
    "1a": {
        "web_english": 0.22,          # 21.5% global + 0.5% australian-web-5b
        "knowledge_science": 0.24,
        "math_reasoning": 0.18,
        "code_engineering": 0.19,
        "enlightenment_prose": 0.11,
        "long_context": 0.00,
        "tool_agent_seeds": 0.02,
        "character_ethics": 0.04,
    },
    "1b": {
        "web_english": 0.12,          # 11.5% global + 0.5% australian-web-5b (CommonsenseQA/WinoGrande guard)
        "knowledge_science": 0.24,
        "math_reasoning": 0.18,       # -0.02 shifted to code_engineering for Ostrom Watchdog Charter
        "code_engineering": 0.20,     # +0.02 JS/Shell/C/Python/MCP forensic coverage
        "enlightenment_prose": 0.10,
        "long_context": 0.00,         # 4K native long-doc packing across Knowledge/Code/Prose
        "tool_agent_seeds": 0.10,
        "character_ethics": 0.06,
    },
    "2": {
        "web_english": 0.05,          # 4.5% global + 0.5% australian-web-5b
        "knowledge_science": 0.25,
        "math_reasoning": 0.15,
        "code_engineering": 0.10,
        "enlightenment_prose": 0.15,
        "long_context": 0.15,         # Dedicated 8K NoPE synthesis & retrieval boost
        "tool_agent_seeds": 0.10,
        "character_ethics": 0.05,
    },
}

# Regime-specific intra-pillar Watchdog upgrades applied across Stage 1A (Leg 2+), Stage 1B & Stage 2.
# Compact sources (`sci-nist-pubs`, `tool-mcp-spec`, `tool-mcp-docs`) are right-sized to 0.003 in Stage 1A/1B
# so they stay active across all legs instead of starving, and elevated in Stage 2 8K cooldown.
# `cyber-arxiv-cc-by` / `cyber-papers-cc-by` are arXiv multi-agent (cs.MA), control (cs.SY), and cybernetics/VSM papers.
REGIME_PILLAR_SOURCE_OVERRIDES: dict[str, dict[str, dict[str, float]]] = {
    "1a": {
        "code_engineering": {
            "dolma3-cranecode": 0.231,
            "stack-edu-python": 0.07,
            "stack-edu-javascript": 0.08,
            "stack-edu-c": 0.035,
            "stack-edu-shell": 0.035,
            "tool-mcp-spec": 0.003,
            "tool-mcp-docs": 0.003,
            "sec-sigma-yara-rules": 0.008,
            # Wave-2 Security Beast compact-source pacing (Stage 1A Leg 3+):
            "sec-powershell-sysmon-ccby": 0.003,
            "sec-linux-os-audit-docs": 0.003,
            "sec-bash-lolbins-mit": 0.003,
        },
        "knowledge_science": {
            "dolma3-nemotron-qa": 0.111,
            "sci-nist-pubs": 0.003,
            "cyber-arxiv-cc-by": 0.010,
            "sec-nvd-cve-pd": 0.015,
            "sec-mitre-attack-apache": 0.005,
            "sec-owasp-ccbysa": 0.006,
            "sec-ietf-security-rfcs": 0.008,
            # Wave-2 Security Beast compact-source pacing (Stage 1A Leg 3+):
            "sec-network-packets-zeek-bsd": 0.003,
            "sec-supply-chain-osv-ccby": 0.003,
            "sec-cisa-kev-advisories-pd": 0.003,
        },
    },
    "1b": {
        "code_engineering": {
            "dolma3-cranecode": 0.207,
            "common-pile-code-python": 0.13,
            "stack-edu-python": 0.08,
            "stack-edu-javascript": 0.09,
            "stack-edu-c": 0.04,
            "stack-edu-shell": 0.045,
            "mcp-apis-guru-openapi": 0.015,
            "tool-mcp-spec": 0.003,
            "tool-mcp-docs": 0.003,
            "tool-mcp-extensions": 0.010,
            "for-mcp-discussions": 0.015,
            "sec-sigma-yara-rules": 0.010,
            # Wave-2 Security Beast compact-source pacing (Stage 1B):
            "sec-powershell-sysmon-ccby": 0.004,
            "sec-linux-os-audit-docs": 0.004,
            "sec-bash-lolbins-mit": 0.004,
        },
        "knowledge_science": {
            "dolma3-nemotron-qa": 0.108,
            "sci-nist-pubs": 0.003,
            "cyber-arxiv-cc-by": 0.016,
            "cyber-papers-cc-by": 0.005,
            "sec-nvd-cve-pd": 0.025,
            "sec-mitre-attack-apache": 0.006,
            "sec-owasp-ccbysa": 0.008,
            "sec-ietf-security-rfcs": 0.012,
            # Wave-2 Security Beast compact-source pacing (Stage 1B):
            "sec-network-packets-zeek-bsd": 0.004,
            "sec-supply-chain-osv-ccby": 0.004,
            "sec-cisa-kev-advisories-pd": 0.004,
        },
        "tool_agent_seeds": {
            "mcp-toucan-qwen3": 0.31,
            "mcp-toucan-kimi": 0.26,
            "cyber-arxiv-cc-by": 0.020,
            "cyber-papers-cc-by": 0.006,
            "for-mcp-discussions": 0.015,
            "tool-mcp-extensions": 0.010,
        },
    },
    "2": {
        "code_engineering": {
            "dolma3-cranecode": 0.192,
            "common-pile-code-python": 0.13,
            "stack-edu-python": 0.08,
            "stack-edu-javascript": 0.09,
            "stack-edu-c": 0.04,
            "stack-edu-shell": 0.045,
            "mcp-apis-guru-openapi": 0.015,
            "tool-mcp-spec": 0.008,
            "tool-mcp-docs": 0.008,
            "tool-mcp-extensions": 0.010,
            "for-mcp-discussions": 0.015,
            "sec-sigma-yara-rules": 0.012,
            # Wave-2 Security Beast compact-source pacing (Stage 2 8K):
            "sec-powershell-sysmon-ccby": 0.006,
            "sec-linux-os-audit-docs": 0.006,
            "sec-bash-lolbins-mit": 0.006,
        },
        "knowledge_science": {
            "dolma3-nemotron-qa": 0.097,
            "sci-nist-pubs": 0.015,
            "cyber-arxiv-cc-by": 0.015,
            "cyber-papers-cc-by": 0.005,
            "sec-nvd-cve-pd": 0.022,
            "sec-mitre-attack-apache": 0.008,
            "sec-owasp-ccbysa": 0.010,
            "sec-ietf-security-rfcs": 0.015,
            # Wave-2 Security Beast compact-source pacing (Stage 2 8K):
            "sec-network-packets-zeek-bsd": 0.006,
            "sec-supply-chain-osv-ccby": 0.006,
            "sec-cisa-kev-advisories-pd": 0.006,
        },
        "tool_agent_seeds": {
            "mcp-toucan-qwen3": 0.31,
            "mcp-toucan-kimi": 0.26,
            "cyber-arxiv-cc-by": 0.018,
            "cyber-papers-cc-by": 0.005,
            "for-mcp-discussions": 0.015,
            "tool-mcp-extensions": 0.010,
        },
        # 30% forensic share (4K-8K multi-turn transcripts, JS/Python diffs, MCP/OpenAPI schemas) + 70% long-doc base.
        "long_context": {
            "mcp-synth-longctx-4k8k": 0.12,
            "dolma3-cranecode": 0.06,
            "common-pile-code-javascript": 0.05,
            "mcp-apis-guru-openapi": 0.04,
            "tool-mcp-spec": 0.015,
            "tool-mcp-docs": 0.015,
            "dolma3-longmino-synth": 0.38,
            "blbooks": 0.10,
            "physics-arxiv-cc-by": 0.08,
            "common-pile-uk-hansard": 0.06,
            "govinfo-chrg": 0.05,
            "gutenberg": 0.03,
        },
    },
}

REGIME_DEFAULT_CONTEXT: dict[str, int] = {"1a": 2048, "1b": 4096, "2": 8192}
REGIME_DEFAULT_AU_WEB_SHARE: float = 0.005  # Locked 0.5% commercial-clean Australian factual slice

# Verified licence_id map for offline validation when Postgres is not queried.
# Live `--check-pg` or packing runs always re-verify against `library.sources` + `library.licences`.
VERIFIED_SOURCE_LICENCES: dict[str, str] = {
    "dolma3-mix-150b": "odc-by-1.0",
    "fineweb-edu": "odc-by-1.0",
    "australian-web-5b": "cc-by-4.0",
    "us-pd-news": "public-domain-us",
    "common-pile-news": "cc-by",
    "common-pile-loc": "cc-by-4.0",
    "dolma3-nemotron-qa": "odc-by-1.0",
    "dolma3-nemotron-qa-c37": "odc-by-1.0",
    "dolma3-wiki-rcqa": "cc-by-sa-4.0",
    "dolma3-wiki-rcqa-c37": "cc-by-sa-4.0",
    "wikipedia-en-2026": "cc-by-sa-4.0",
    "physics-arxiv-cc-by": "cc-by",
    "physics-arxiv-cc0": "cc0-1.0",
    "physics-arxiv-cc-by-sa": "cc-by-sa",
    "common-pile-doab": "cc-by-sa",
    "common-pile-arxiv": "cc-by-sa",
    "common-pile-pubmed": "cc-by",
    "common-pile-pes2o": "cc-by-sa",
    "common-pile-wikimedia-extra": "cc-by-sa-4.0",
    "common-pile-bhl": "cc-by",
    "common-pile-pressbooks": "cc-by-sa",
    "common-pile-libretexts": "cc-by-sa",
    "kno-wikibooks": "cc-by-sa-4.0",
    "kno-wikiversity": "cc-by-sa-4.0",
    "common-pile-oercommons": "cc-by-sa",
    "wikipedia-simple": "cc-by-sa-4.0",
    "common-pile-usgpo": "public-domain-us-gov",
    "common-pile-regulations": "public-domain-us-gov",
    "common-pile-uspto": "public-domain-us-gov",
    "common-pile-caselaw": "public-domain-us",
    "vert-health-openfda": "public-domain-us-gov",
    "kno-openstax": "cc-by-4.0",
    "sci-nasa-ntrs": "public-domain-us-gov",
    "sci-nist-pubs": "public-domain-us-gov",
    # arXiv multi-agent (cs.MA), systems control (cs.SY), cybernetics/VSM (NOT cybersecurity)
    "cyber-arxiv-cc-by": "cc-by",
    "cyber-papers-cc-by": "cc-by",
    # Optional permissive cybersecurity corpora (auto-skipped if not yet ingested)
    "sec-nvd-cve-pd": "public-domain-us-gov",
    "sec-mitre-attack-apache": "permissive-per-file",
    "sec-owasp-ccbysa": "cc-by-sa-4.0",
    "sec-ietf-security-rfcs": "permissive-per-file",
    "sec-sigma-yara-rules": "apache-2.0",
    # Wave-2 Security Beast corpora (Charter v3.5.3; optional-if-present until ingested)
    "sec-powershell-sysmon-ccby": "cc-by-4.0",
    "sec-linux-os-audit-docs": "permissive-per-file",
    "sec-network-packets-zeek-bsd": "bsd-3-clause",
    "sec-bash-lolbins-mit": "mit",
    "sec-supply-chain-osv-ccby": "cc-by-4.0",
    "sec-cisa-kev-advisories-pd": "public-domain-us-gov",
    "finemath-3": "odc-by-1.0",
    "finemath": "odc-by-1.0",
    "dolma3-cranemath": "odc-by-1.0",
    "dolma3-cranemath-c37": "odc-by-1.0",
    "dolma3-math-books": "odc-by-1.0",
    "dolma3-math-books-c37": "odc-by-1.0",
    "dolma3-qwq-traces": "odc-by-1.0",
    "dolma3-qwq-traces-c37": "odc-by-1.0",
    "dolma3-megamatt": "odc-by-1.0",
    "openmathreasoning": "cc-by-4.0",
    "for-se-maths-logic": "cc-by-sa",
    "tinygsm": "mit",
    "maths-oeis": "cc-by-sa-4.0",
    "dolma3-cranecode": "permissive-per-file",
    "dolma3-cranecode-c37": "permissive-per-file",
    "common-pile-code-python": "permissive-per-file",
    "common-pile-code-javascript": "permissive-per-file",
    "stack-edu-python": "permissive-per-file",
    "stack-edu-javascript": "permissive-per-file",
    "stack-edu-c": "permissive-per-file",
    "stack-edu-cpp": "permissive-per-file",
    "stack-edu-rust": "permissive-per-file",
    "stack-edu-shell": "permissive-per-file",
    "stack-edu-sql": "permissive-per-file",
    "mcp-swe-smith": "mit",
    "mcp-apis-guru-openapi": "cc0-1.0",
    "tool-mcp-sdks": "permissive-per-file",
    "tool-mcp-spec": "apache-2.0",
    "tool-mcp-docs": "cc-by-4.0",
    "tool-mcp-extensions": "apache-2.0",
    "for-mcp-discussions": "permissive-per-file",
    "common-pile-peps": "cc0-1.0",
    "tool-rust-rfcs": "apache-2.0",
    "common-pile-github-threads": "permissive-per-file",
    "common-pile-pre-1929": "public-domain-us",
    "common-corpus-english": "public-domain-us",
    "blbooks": "cc0-1.0",
    "common-pile-uk-hansard": "open-parliament-licence-3.0",
    "oireachtas": "cc-by-4.0",
    "ni-assembly": "ogl-3.0",
    "gutenberg": "public-domain-us",
    "uk-committee-evidence": "open-parliament-licence-3.0",
    "faded-page": "public-domain-ca",
    "incunabula": "public-domain",
    "standard-ebooks": "cc0-1.0",
    "uk-hansard-lords-russell": "open-parliament-licence-3.0",
    "dolma3-longmino-synth": "odc-by-1.0",
    "mcp-synth-longctx-4k8k": "apache-2.0",
    "govinfo-chrg": "public-domain-us-gov",
    "mcp-toucan-qwen3": "apache-2.0",
    "mcp-toucan-kimi": "apache-2.0",
    "mcp-toucan-sft": "apache-2.0",
    "mcp-synth-universal": "apache-2.0",
    "mcp-glaive-v2": "apache-2.0",
    "mcp-hermes-reasoning": "apache-2.0",
    "mcp-apigen-60k": "cc-by-4.0",
    "function-calling-open": "cc-by-4.0",
    "mcp-toolace": "apache-2.0",
    "mcp-nestful": "apache-2.0",
    "char-se-character-forums": "cc-by-sa",
    "common-pile-stackexchange": "cc-by-sa",
    "wikipedia-talk": "cc-by-sa-4.0",
    "smol-smoltalk": "apache-2.0",
    "char-us-tribunals-oversight": "public-domain-us-gov",
    "char-open-philosophy-books": "cc-by-4.0",
    "char-oa-ethics-philosophy": "cc-by",
    "char-uk-inquiries": "ogl-3.0",
    "for-open-peer-review": "cc-by",
    "oa-bertrand-russell": "cc-by",
    "char-intl-human-rights": "public-domain",
    "char-moral-reasoning": "apache-2.0",
    "char-authors-explained": "apache-2.0",
}


def is_licence_commercial_clean(licence_id: str | None) -> tuple[bool, str]:
    """Fail-closed commercial licence gate checking both `licences.py` seed and explicit NC/ND substrings."""
    lid = str(licence_id or "").strip().lower()
    if not lid:
        return False, "empty licence_id"
    for bad in HARD_BLOCKED_LICENCE_SUBSTRINGS:
        if bad in lid:
            return False, f"blocked licence substring {bad!r} in {lid!r}"
    ldef = _LICENCE_BY_ID.get(lid)
    if ldef is None:
        return False, f"unknown licence_id {lid!r} (fail-closed)"
    if not ldef.commercial_allowed:
        return False, f"licence {lid!r} has commercial_allowed=False"
    if ldef.no_derivatives:
        return False, f"licence {lid!r} has no_derivatives=True"
    if ldef.posture not in COMMERCIAL_POSTURES:
        return False, f"licence {lid!r} posture={ldef.posture!r} not in {sorted(COMMERCIAL_POSTURES)}"
    return True, "ok"


def validate_source_commercial(source_id: str, licence_id: str | None) -> tuple[bool, str]:
    """Double-lock validation for a source: explicit denylist + commercial licence check."""
    if source_id in HARD_BLOCKED_SOURCES:
        return False, f"source {source_id!r} is on HARD_BLOCKED_SOURCES"
    return is_licence_commercial_clean(licence_id)


def default_build_id(leg: int, regime: str, tag: str = "") -> str:
    suffix = f"-{tag.strip()}" if tag.strip() else ""
    return f"hargrave-flagship-leg{int(leg):02d}-{regime}{suffix}-dolma2-v1"


def resolve_pillar_mix(
    regime: str,
    *,
    mix_override: dict[str, float] | None = None,
    normalize: bool = True,
) -> dict[str, float]:
    """Resolve pillar weights for a regime, applying optional 5B review-gate overrides."""
    if regime not in REGIME_MIXES:
        raise ValueError(f"unknown regime {regime!r}; choose from {sorted(REGIME_MIXES)}")
    mix = dict(REGIME_MIXES[regime])
    if mix_override:
        for k, v in mix_override.items():
            if k not in PILLAR_SOURCES:
                raise ValueError(f"unknown pillar in mix_override: {k!r}; valid: {sorted(PILLAR_SOURCES)}")
            vf = float(v)
            if vf < 0.0 or not math.isfinite(vf):
                raise ValueError(f"pillar weight must be finite >= 0, got {k}={v}")
            mix[k] = vf
    total = sum(mix.values())
    if total <= 0.0:
        raise ValueError("pillar mix total must be > 0")
    if abs(total - 1.0) > 1e-4:
        if not normalize:
            raise ValueError(f"pillar mix sums to {total:.6f} != 1.0 (pass --normalize-mix to rescale)")
        mix = {k: v / total for k, v in mix.items()}
    return mix


def compute_source_token_plan(
    regime: str,
    total_tokens: int,
    *,
    mix_override: dict[str, float] | None = None,
    au_web_share: float = REGIME_DEFAULT_AU_WEB_SHARE,
    normalize_mix: bool = True,
    source_licences: dict[str, str] | None = None,
    source_bytes: dict[str, int] | None = None,
    available_sources: set[str] | frozenset[str] | None = None,
    max_source_epochs_per_leg: float | None = 1.0,
    prior_epochs: dict[str, int] | None = None,
    max_cumulative_epochs: int | None = 4,
    compact_stage1a_max_epochs: int = 2,
) -> dict[str, Any]:
    """Compute exact per-source token budgets, pinning `australian-web-5b` and enforcing caps, epoch limits & licences."""
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be > 0, got {total_tokens}")
    if not (0.0 <= au_web_share <= HARD_SOURCE_CAPS["australian-web-5b"]):
        raise ValueError(
            f"au_web_share ({au_web_share}) must be in [0.0, {HARD_SOURCE_CAPS['australian-web-5b']}]"
        )

    pillars = resolve_pillar_mix(regime, mix_override=mix_override, normalize=normalize_mix)
    lic_map = source_licences if source_licences is not None else VERIFIED_SOURCE_LICENCES

    # Compute raw global share per source across all active pillars, tracking per-pillar membership.
    raw_shares: dict[str, float] = {}
    pillar_raw_shares: dict[str, dict[str, float]] = {}
    source_pillars: dict[str, list[str]] = {}
    pillar_breakdown: dict[str, dict[str, Any]] = {}
    for pname, pw in pillars.items():
        if pw <= 0.0:
            pillar_breakdown[pname] = {"weight": 0.0, "tokens": 0, "sources": {}}
            continue
        src_map = dict(PILLAR_SOURCES[pname])
        override_map = (REGIME_PILLAR_SOURCE_OVERRIDES.get(regime) or {}).get(pname)
        if override_map:
            src_map.update(override_map)
        # Stage 1B & 2 drop github-threads to 0% per locked plan.
        if pname == "code_engineering" and regime in ("1b", "2") and "common-pile-github-threads" in src_map:
            src_map.pop("common-pile-github-threads")
        # Drop zero-weight entries (keeps Stage 1A untouched) and absent optional security corpora cleanly.
        src_map = {
            k: v
            for k, v in src_map.items()
            if float(v) > 0.0
            and not (
                k in OPTIONAL_SECURITY_SOURCES
                and (
                    (available_sources is not None and k not in available_sources)
                    or (source_bytes is not None and int(source_bytes.get(k, 0)) <= 0)
                )
            )
        }
        # In web_english, pin `australian-web-5b` cleanly to exact global `au_web_share`!
        if pname == "web_english":
            au_local = min(1.0, au_web_share / pw) if pw > 0 else 0.0
            other_keys = [k for k in src_map if k != "australian-web-5b"]
            other_sum = sum(src_map[k] for k in other_keys)
            rem = max(0.0, 1.0 - au_local)
            src_map = {k: (src_map[k] / other_sum) * rem for k in other_keys}
            if au_local > 0.0:
                src_map["australian-web-5b"] = au_local
        else:
            s_sum = sum(src_map.values())
            src_map = {k: v / s_sum for k, v in src_map.items()}

        p_sources: dict[str, int] = {}
        p_raw: dict[str, float] = {}
        for sid, sw in src_map.items():
            g_share = pw * sw
            raw_shares[sid] = raw_shares.get(sid, 0.0) + g_share
            p_raw[sid] = g_share
            source_pillars.setdefault(sid, []).append(pname)
            p_sources[sid] = int(round(g_share * total_tokens))
        pillar_raw_shares[pname] = p_raw
        pillar_breakdown[pname] = {
            "weight": round(pw, 6),
            "tokens": int(round(pw * total_tokens)),
            "sources": p_sources,
        }

    # Combine hard share caps, per-leg unique-token epoch caps (`text_bytes // 4`), and cumulative epoch resting.
    cap_map: dict[str, float] = {}
    est_unique_map: dict[str, int] = {}
    cap_toks_map: dict[str, int] = {}
    epoch_limit_active = (
        source_bytes is not None
        and max_source_epochs_per_leg is not None
        and float(max_source_epochs_per_leg) > 0.0
    )
    cumulative_epoch_active = (
        max_cumulative_epochs is not None and int(max_cumulative_epochs) > 0
    )
    cumulative_epoch_rested: set[str] = set()
    for sid, cap in HARD_SOURCE_CAPS.items():
        if sid in raw_shares:
            cap_map[sid] = float(cap)
    if source_bytes is not None:
        for sid in raw_shares:
            if sid in source_bytes:
                est_unique_map[sid] = max(1, int(source_bytes[sid]) // 4)
    if epoch_limit_active:
        assert max_source_epochs_per_leg is not None
        max_ep = float(max_source_epochs_per_leg)
        for sid, est_u in est_unique_map.items():
            c_toks = max(1, int(math.floor(est_u * max_ep)))
            c_share = c_toks / float(total_tokens)
            cap_toks_map[sid] = c_toks
            if sid in cap_map:
                cap_map[sid] = min(cap_map[sid], c_share)
            else:
                cap_map[sid] = c_share
    if cumulative_epoch_active and prior_epochs:
        assert max_cumulative_epochs is not None
        for sid in raw_shares:
            seen_ep = int(prior_epochs.get(sid, 0))
            if seen_ep <= 0:
                continue
            est_u = est_unique_map.get(sid)
            if regime == "1a" and est_u is not None and est_u < 5_000_000:
                eff_cum_cap = min(int(max_cumulative_epochs), int(compact_stage1a_max_epochs))
            else:
                eff_cum_cap = int(max_cumulative_epochs)
            if seen_ep >= eff_cum_cap:
                cap_map[sid] = 0.0
                cap_toks_map[sid] = 0
                cumulative_epoch_rested.add(sid)

    # Iterative clamping with per-pillar-first overflow redistribution (never violates either cap!).
    capped_keys: set[str] = set()
    epoch_capped_keys: set[str] = set()
    eps = 1e-12
    while True:
        violators = [
            sid
            for sid in sorted(raw_shares)
            if sid not in capped_keys and sid in cap_map and raw_shares[sid] > cap_map[sid] + eps
        ]
        if not violators:
            break
        global_overflow = 0.0
        for sid in violators:
            cap_s = cap_map[sid]
            ov = raw_shares[sid] - cap_s
            raw_shares[sid] = cap_s
            capped_keys.add(sid)
            if sid in cap_toks_map and cap_s <= (cap_toks_map[sid] / float(total_tokens)) + eps:
                epoch_capped_keys.add(sid)

            # Distribute overflow within the source's own pillar(s) first, preserving pillar proportions.
            p_list = source_pillars.get(sid) or []
            p_contrib = {p: pillar_raw_shares.get(p, {}).get(sid, 0.0) for p in p_list}
            c_sum = sum(p_contrib.values())
            for p in p_list:
                share_of_ov = ov * (p_contrib[p] / c_sum) if c_sum > 0.0 else (ov / max(1, len(p_list)))
                sibs = [
                    k
                    for k in pillar_raw_shares.get(p, {})
                    if k != sid and k not in capped_keys and k in raw_shares
                ]
                if not sibs:
                    global_overflow += share_of_ov
                    continue
                s_sum = sum(raw_shares[k] for k in sibs)
                if s_sum <= 0.0:
                    global_overflow += share_of_ov
                    continue
                for k in sibs:
                    raw_shares[k] += share_of_ov * (raw_shares[k] / s_sum)
        if global_overflow > 0.0:
            uncapped = [k for k in raw_shares if k not in capped_keys]
            if not uncapped:
                raise ValueError(
                    f"total capped source capacity is below total_tokens={total_tokens} "
                    f"(remaining overflow={global_overflow:.6f})"
                )
            u_sum = sum(raw_shares[k] for k in uncapped)
            for k in uncapped:
                raw_shares[k] += global_overflow * (raw_shares[k] / u_sum)

    # Validate commercial-clean licence on EVERY single selected source (fail-closed!).
    licence_errors: list[str] = []
    source_plan: list[dict[str, Any]] = []
    ordered = sorted(raw_shares.items(), key=lambda kv: (-kv[1], kv[0]))
    tok_alloc: list[int] = []
    for sid, share in ordered:
        lid = lic_map.get(sid)
        ok, why = validate_source_commercial(sid, lid)
        if not ok:
            licence_errors.append(f"{sid}: {why}")
        t_val = int(round(share * total_tokens))
        if sid in cap_toks_map:
            t_val = min(t_val, cap_toks_map[sid])
        if sid in HARD_SOURCE_CAPS:
            t_val = min(t_val, int(math.floor(HARD_SOURCE_CAPS[sid] * total_tokens + 1e-6)))
        tok_alloc.append(t_val)

    # Assign rounding residual to the largest uncapped source so sum(target_tokens) == total_tokens cleanly.
    residual = int(total_tokens) - sum(tok_alloc)
    if residual != 0 and ordered:
        absorb_idx = next((i for i, (sid, _sh) in enumerate(ordered) if sid not in capped_keys), 0)
        tok_alloc[absorb_idx] = max(0, tok_alloc[absorb_idx] + residual)

    for (sid, share), toks in zip(ordered, tok_alloc, strict=True):
        entry: dict[str, Any] = {
            "source": sid,
            "licence": lic_map.get(sid),
            "share": round(share, 6),
            "target_tokens": toks,
        }
        if sid in est_unique_map:
            est_u = est_unique_map[sid]
            entry["est_unique_tokens"] = est_u
            entry["est_epochs"] = round(toks / float(est_u), 4)
            entry["epoch_capped"] = sid in epoch_capped_keys
        if sid in cumulative_epoch_rested:
            entry["cumulative_epoch_rested"] = True
        source_plan.append(entry)

    if licence_errors:
        raise RuntimeError("Commercial licence gate failed:\n  " + "\n  ".join(licence_errors))

    return {
        "regime": regime,
        "context": REGIME_DEFAULT_CONTEXT[regime],
        "total_tokens": int(total_tokens),
        "au_web_share": round(raw_shares.get("australian-web-5b", 0.0), 6),
        "num_sources": len(source_plan),
        "max_source_epochs_per_leg": (
            float(max_source_epochs_per_leg) if epoch_limit_active else None
        ),
        "max_cumulative_epochs": (
            int(max_cumulative_epochs) if cumulative_epoch_active else None
        ),
        "cumulative_epoch_rested": sorted(cumulative_epoch_rested),
        "pillars": pillar_breakdown,
        "sources": source_plan,
        "licence_gate_ok": True,
    }


def _fetch_pg_source_catalog(source_ids: list[str]) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]]]:
    """Query Postgres `library.sources` + `library.text_files` for live licences and parquet part lists."""
    from nothingup.viable import cloud_env, store

    cloud_env.ensure_pg_env(required=True)
    src_rows = store.rows(
        "SELECT id, licence_id FROM library.sources WHERE id = ANY(:ids)",
        ids=source_ids,
    )
    lic_map = {str(r["id"]): str(r["licence_id"] or "") for r in src_rows}
    file_rows = store.rows(
        """
        SELECT source, key, store_uri, rows, row_groups, text_bytes, file_bytes
        FROM library.text_files
        WHERE tier = 'private' AND source = ANY(:ids)
        ORDER BY source, key
        """,
        ids=source_ids,
    )
    parts_by_src: dict[str, list[dict[str, Any]]] = {sid: [] for sid in source_ids}
    for r in file_rows:
        parts_by_src[str(r["source"])].append(dict(r))
    return lic_map, parts_by_src


def _load_cursor_state(cursor_path: Path | None) -> dict[str, dict[str, int]]:
    if cursor_path is None or not cursor_path.exists():
        return {}
    raw = json.loads(cursor_path.read_text(encoding="utf-8"))
    return {str(k): dict(v) for k, v in (raw.get("sources") or raw).items() if isinstance(v, dict)}


def _save_cursor_state(cursor_path: Path, state: dict[str, dict[str, int]], *, leg: int, build_id: str) -> None:
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "last_leg": int(leg),
        "last_build_id": build_id,
        "sources": state,
    }
    cursor_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_source_documents(
    priv_store: Any,
    source: str,
    parts: list[dict[str, Any]],
    cursor: dict[str, int],
    *,
    min_chars: int = 128,
    max_epochs: int = 3,
    batch_texts: int = 512,
):
    """Stream commercial-clean document texts from `az://library-private` Parquet parts via ranged row-group GETs."""
    import pyarrow.parquet as pq

    from nothingup.corpus import library_cloud

    if not parts:
        return
    part_idx = int(cursor.get("part_idx", 0)) % len(parts)
    rg_idx = int(cursor.get("row_group_idx", 0))
    epochs = int(cursor.get("epochs", 0))

    while epochs < max_epochs:
        part = parts[part_idx]
        key = str(part["key"])
        size = int(part.get("file_bytes") or 0) or priv_store.size(key)
        rf = library_cloud._RangeFile(priv_store, key, size)
        tail = min(size, 256 << 10)
        rf.prefetch(size - tail, tail)
        pf = pq.ParquetFile(rf)
        n_rgs = pf.num_row_groups
        if rg_idx >= n_rgs:
            rg_idx = 0
            part_idx += 1
            if part_idx >= len(parts):
                part_idx = 0
                epochs += 1
            continue

        md = pf.metadata
        for rg in range(rg_idx, n_rgs):
            try:
                lo, span_len = library_cloud._row_group_span(md, rg, ("licence", "text"))
                if span_len > 0:
                    rf.prefetch(lo, span_len)
            except Exception:  # noqa: BLE001
                pass
            tbl = pf.read_row_group(rg, columns=["licence", "text"])
            lics = tbl["licence"].to_pylist()
            texts = tbl["text"].to_pylist()
            buf: list[str] = []
            for lic, txt in zip(lics, texts, strict=True):
                if not txt or len(txt) < min_chars:
                    continue
                ok, _ = is_licence_commercial_clean(lic)
                if not ok:
                    continue
                buf.append(txt)
                if len(buf) >= batch_texts:
                    cursor["part_idx"] = part_idx
                    cursor["row_group_idx"] = rg + 1
                    cursor["epochs"] = epochs
                    yield buf
                    buf = []
            if buf:
                cursor["part_idx"] = part_idx
                cursor["row_group_idx"] = rg + 1
                cursor["epochs"] = epochs
                yield buf

        rg_idx = 0
        part_idx += 1
        if part_idx >= len(parts):
            part_idx = 0
            epochs += 1
        cursor["part_idx"] = part_idx
        cursor["row_group_idx"] = 0
        cursor["epochs"] = epochs


def _flush_shard_stats(shard_src_tokens: dict[str, int]) -> tuple[int, float]:
    tot = sum(shard_src_tokens.values())
    if tot <= 0 or not shard_src_tokens:
        return 0, 0.0
    return len(shard_src_tokens), round(max(shard_src_tokens.values()) / tot, 6)


def pack_from_readers(
    *,
    readers: dict[str, _SourceReader],
    source_targets: dict[str, int],
    encode_fn: Any,
    encode_batch_fn: Any = None,
    total_tokens: int,
    shard_tokens: int,
    rng: random.Random,
    on_shard: Any,
    context_target: int = 2048,
    eos_id: int = DOLMA2_EOS_ID_EXPECTED,
    bfd_pack: bool = True,
    on_source_tokens: Any = None,
    on_progress: Any = None,
) -> tuple[dict[str, int], list[dict[str, Any]], int]:
    """Proportional-remaining multi-source interleaver producing richly mixed shards without dropping docs.

    When `bfd_pack=True`, packs spans into bins of width `context_target + 1` so every bin aligns
    1-to-1 with `MegashardStream.width = context + 1`.
    """
    from nothingup.kernel.megashards import bfd_pack_spans

    source_collected = {sid: 0 for sid in source_targets}
    shard_buf: list[np.ndarray] = []
    shard_src_tokens: dict[str, int] = {}
    shard_tok_count = 0
    total_packed_so_far = 0
    round_budget = min(25_000_000, max(65_536, shard_tokens // 10))
    shard_metas: list[dict[str, Any]] = []

    def _emit_shard() -> None:
        nonlocal shard_buf, shard_src_tokens, shard_tok_count
        if not shard_buf:
            return
        if bfd_pack:
            packed_bins = bfd_pack_spans(shard_buf, context=context_target + 1, eos_id=eos_id)
            arr = (
                np.concatenate(packed_bins).astype(np.uint32, copy=False)
                if packed_bins
                else np.empty(0, dtype=np.uint32)
            )
        else:
            arr = np.concatenate(shard_buf).astype(np.uint32, copy=False)
        uniq, top_share = _flush_shard_stats(shard_src_tokens)
        meta = on_shard(arr, unique_sources=uniq, top_source_share=top_share)
        shard_metas.append(meta)
        shard_buf = []
        shard_src_tokens = {}
        shard_tok_count = 0

    active = [sid for sid, tgt in source_targets.items() if tgt > 0]
    while active and total_packed_so_far < total_tokens:
        total_rem = sum(max(0, source_targets[s] - source_collected[s]) for s in active)
        if total_rem <= 0:
            break
        rng.shuffle(active)
        still_active: list[str] = []
        for sid in active:
            if total_packed_so_far >= total_tokens:
                break
            rem = min(source_targets[sid] - source_collected[sid], total_tokens - total_packed_so_far)
            if rem <= 0:
                continue
            quantum = min(rem, max(1, int(round(round_budget * rem / max(total_rem, 1)))))
            reader = readers[sid]
            doc_spans: list[np.ndarray] = []
            collected_q = 0
            if encode_batch_fn is not None:
                # Char-budgeted Rust batch tokenization: never pull 64 x 4 MB mega-rows and re-tokenize surplus!
                max_batch_docs = max(4, min(64, quantum // 1024 + 4))
                while collected_q < quantum:
                    char_budget = max(4096, (quantum - collected_q) * 4)
                    txts: list[str] = []
                    sum_chars = 0
                    for _ in range(max_batch_docs):
                        t = reader.next_doc()
                        if t is None:
                            break
                        txts.append(t)
                        sum_chars += len(t)
                        if sum_chars >= char_budget:
                            break
                    if not txts:
                        break
                    # Fan out single mega-documents (>256 KB) across Rust tokenizer threads cleanly without extra EOS
                    if len(txts) == 1 and len(txts[0]) > 262_144:
                        big = txts[0]
                        step_c = 131_072
                        parts_c = [big[i : i + step_c] for i in range(0, len(big), step_c)]
                        ids_flat: list[int] = []
                        for part_ids in encode_batch_fn(parts_c):
                            ids_flat.extend(part_ids)
                        enc_list = [ids_flat]
                    else:
                        enc_list = encode_batch_fn(txts)
                    for idx_t, ids in enumerate(enc_list):
                        if collected_q >= quantum:
                            for back_t in reversed(txts[idx_t:]):
                                reader.put_back(back_t)
                            break
                        if not ids:
                            continue
                        span = np.asarray(list(ids) + [eos_id], dtype=np.uint32)
                        doc_spans.append(span)
                        collected_q += int(span.size)
            else:
                while collected_q < quantum:
                    txt = reader.next_doc()
                    if txt is None:
                        break
                    ids = encode_fn(txt)
                    if not ids:
                        continue
                    span = np.asarray(list(ids) + [eos_id], dtype=np.uint32)
                    doc_spans.append(span)
                    collected_q += int(span.size)
            if doc_spans:
                shard_buf.extend(doc_spans)
                shard_src_tokens[sid] = shard_src_tokens.get(sid, 0) + collected_q
                shard_tok_count += collected_q
                total_packed_so_far += collected_q
                source_collected[sid] += collected_q
                if on_source_tokens is not None:
                    on_source_tokens(sid, collected_q)
                if on_progress is not None:
                    on_progress(total_packed_so_far, len(active))
                if shard_tok_count >= shard_tokens:
                    _emit_shard()
            if source_collected[sid] < source_targets[sid] and not reader.exhausted:
                still_active.append(sid)
        active = still_active

    _emit_shard()
    ocr_rejected = sum(r.ocr_rejected for r in readers.values())
    return source_collected, shard_metas, ocr_rejected


def pack_leg(
    *,
    leg: int,
    regime: str,
    total_tokens: int,
    shard_tokens: int,
    build_id: str,
    cursor_path: Path,
    local_dir: Path,
    mix_override: dict[str, float] | None,
    au_web_share: float,
    normalize_mix: bool,
    seed: int,
    upload: bool,
    overwrite: bool = False,
    delete_local_after_upload: bool = True,
    ocr_filter: bool = True,
    bfd_pack: bool = True,
    max_source_epochs_per_leg: float | None = 1.0,
    max_cumulative_epochs: int | None = 4,
    compact_stage1a_max_epochs: int = 2,
) -> dict[str, Any]:
    """Pack one modular 2.5B/5.0B commercial-clean Flagship leg in `dolma2-100352` uint32 shards."""
    from nothingup.corpus import tokeniser as tokmod
    from nothingup.kernel import object_store
    from nothingup.viable import cloud_env

    cloud_env.default_data_dir()
    cloud_env.ensure_pg_env(required=True)
    cloud_env.ensure_library_private_env(required=True)

    cursor_before = _load_cursor_state(cursor_path)
    cursor_state = {k: dict(v) for k, v in cursor_before.items()}
    prior_epochs = {sid: int(v.get("epochs", 0)) for sid, v in cursor_before.items()}

    all_sids = sorted({sid for src_map in PILLAR_SOURCES.values() for sid in src_map})
    pg_lics, parts_by_src = _fetch_pg_source_catalog(all_sids)
    source_bytes = {
        sid: sum(int(p.get("text_bytes") or 0) for p in parts)
        for sid, parts in parts_by_src.items()
    }
    available_sids = {sid for sid, parts in parts_by_src.items() if parts}
    plan = compute_source_token_plan(
        regime,
        total_tokens,
        mix_override=mix_override,
        au_web_share=au_web_share,
        normalize_mix=normalize_mix,
        source_licences=pg_lics,
        source_bytes=source_bytes,
        available_sources=available_sids,
        max_source_epochs_per_leg=max_source_epochs_per_leg,
        prior_epochs=prior_epochs,
        max_cumulative_epochs=max_cumulative_epochs,
        compact_stage1a_max_epochs=compact_stage1a_max_epochs,
    )

    missing_parts = [
        s["source"]
        for s in plan["sources"]
        if int(s["target_tokens"]) > 0 and not parts_by_src.get(s["source"])
    ]
    if missing_parts:
        raise RuntimeError(f"Sources missing parquet parts in library.text_files: {missing_parts}")

    tok = tokmod.load(DOLMA2_TOKENISER_ID)
    if int(tok.vocab_size) != DOLMA2_TARGET_VOCAB or int(tok.eos_id) != DOLMA2_EOS_ID_EXPECTED:
        raise RuntimeError(
            f"dolma2 tokeniser mismatch: vocab={tok.vocab_size} (want {DOLMA2_TARGET_VOCAB}), "
            f"eos_id={tok.eos_id} (want {DOLMA2_EOS_ID_EXPECTED})"
        )

    priv_store = object_store.open_store(LIBRARY_PRIVATE_URI)
    out_store = object_store.open_store(SHARDS_CONTAINER_URI) if upload else None
    remote_prefix = f"megashards/{build_id}"

    local_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + int(leg) * 1009)
    min_chars = 2048 if regime == "2" else (512 if regime == "1b" else 128)
    context_target = REGIME_DEFAULT_CONTEXT[regime]
    reader_max_epochs = int(max_cumulative_epochs) if (max_cumulative_epochs and max_cumulative_epochs > 0) else 999

    source_targets = {s["source"]: int(s["target_tokens"]) for s in plan["sources"] if int(s["target_tokens"]) > 0}
    licence_tokens: dict[str, int] = {}
    readers: dict[str, _SourceReader] = {}
    for sid in source_targets:
        c = cursor_state.setdefault(sid, {"part_idx": 0, "row_group_idx": 0, "epochs": 0, "tokens_consumed": 0})
        est_u_sid = max(1, int(source_bytes.get(sid, 0)) // 4) if sid in source_bytes else None
        sid_max_epochs = (
            min(reader_max_epochs, int(compact_stage1a_max_epochs))
            if (regime == "1a" and est_u_sid is not None and est_u_sid < 5_000_000 and max_cumulative_epochs and max_cumulative_epochs > 0)
            else reader_max_epochs
        )
        gen = _iter_source_documents(
            priv_store, sid, parts_by_src[sid], c, min_chars=min_chars, max_epochs=sid_max_epochs
        )
        readers[sid] = _SourceReader(gen, ocr_filter=(ocr_filter and sid in HISTORICAL_OCR_SOURCES))

    # Pre-initialize shared Azure ContainerClient before fan-out to avoid concurrent lazy init race.
    if hasattr(priv_store, "_container_client"):
        priv_store._container_client()

    # Parallel initial warm-start priming to cut cold-start Azure Parquet metadata latency from ~5m to <45s.
    t_prime = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(r.prime) for r in readers.values()]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[pack] Primed {len(readers)} readers in {time.time() - t_prime:.1f}s (8 workers)", flush=True)

    shard_idx = 0
    next_log_tok = 50_000_000
    t_start = time.time()
    est_shards = math.ceil(total_tokens / shard_tokens)
    has_fast = hasattr(tok, "tk")
    print(
        f"[pack] Starting {build_id}: target={total_tokens / 1e9:.2f}B tokens across {len(plan['sources'])} sources "
        f"(~{est_shards} shards x {shard_tokens / 1e6:.0f}M, upload={upload}, ocr_filter={ocr_filter}, bfd_pack={bfd_pack})",
        flush=True,
    )

    def _on_shard(arr: np.ndarray, *, unique_sources: int, top_source_share: float) -> dict[str, Any]:
        nonlocal shard_idx
        name = f"shard-{shard_idx:05d}.bin"
        dst = local_dir / name
        arr.tofile(dst)
        sha = _sha256_file(dst)
        byte_sz = int(dst.stat().st_size)
        if out_store is not None:
            rkey = f"{remote_prefix}/{name}"
            if overwrite or not out_store.exists(rkey):
                t_up = time.time()
                out_store.upload_file(dst, rkey)
                print(
                    f"[pack] Uploaded {name} ({arr.size / 1e6:.1f}M tok, {byte_sz / 1e6:.0f} MB, "
                    f"sources={unique_sources}, top={top_source_share:.2%}) "
                    f"in {time.time() - t_up:.1f}s [{shard_idx + 1}/{est_shards}]",
                    flush=True,
                )
            else:
                print(f"[pack] Skipped existing remote {name} [{shard_idx + 1}/{est_shards}]", flush=True)
            if delete_local_after_upload and dst.exists():
                dst.unlink()
        shard_idx += 1
        return {
            "name": name,
            "tokens": int(arr.size),
            "bytes": byte_sz,
            "sha256": sha,
            "unique_sources": int(unique_sources),
            "top_source_share": float(top_source_share),
        }

    def _on_source_tokens(sid: str, n_toks: int) -> None:
        cursor_state[sid]["tokens_consumed"] = int(cursor_state[sid].get("tokens_consumed", 0)) + int(n_toks)
        lid = pg_lics.get(sid, "unknown")
        licence_tokens[lid] = licence_tokens.get(lid, 0) + int(n_toks)

    def _on_progress(packed_so_far: int, n_active: int) -> None:
        nonlocal next_log_tok
        if packed_so_far >= next_log_tok:
            el = max(1e-3, time.time() - t_start)
            rate = packed_so_far / el
            eta_m = max(0.0, (total_tokens - packed_so_far) / max(rate, 1.0)) / 60.0
            print(
                f"[pack] {packed_so_far / 1e6:7.1f}M / {total_tokens / 1e6:.0f}M tok "
                f"({100.0 * packed_so_far / total_tokens:5.1f}%) · {rate / 1e6:.2f}M tok/s · "
                f"active_sources={n_active} · ETA {eta_m:.1f}m",
                flush=True,
            )
            next_log_tok += 50_000_000

    encode_fn = (
        (lambda t: tok.tk.encode(t, add_special_tokens=False).ids)
        if has_fast
        else tok.encode
    )
    encode_batch_fn = (
        (lambda batch: [e.ids for e in tok.tk.encode_batch_fast(batch, add_special_tokens=False)])
        if has_fast
        else None
    )
    source_collected, manifest_shards, ocr_rejected_docs = pack_from_readers(
        readers=readers,
        source_targets=source_targets,
        encode_fn=encode_fn,
        encode_batch_fn=encode_batch_fn,
        total_tokens=total_tokens,
        shard_tokens=shard_tokens,
        rng=rng,
        on_shard=_on_shard,
        context_target=context_target,
        eos_id=DOLMA2_EOS_ID_EXPECTED,
        bfd_pack=bfd_pack,
        on_source_tokens=_on_source_tokens,
        on_progress=_on_progress,
    )
    _save_cursor_state(cursor_path, cursor_state, leg=leg, build_id=build_id)

    total_packed = sum(int(e["tokens"]) for e in manifest_shards)
    manifest = {
        "version": 1,
        "schema_version": 1,
        "build_id": build_id,
        "asset_prefix": f"{SHARDS_CONTAINER_URI}/{remote_prefix}",
        "tokeniser_id": DOLMA2_TOKENISER_ID,
        "dtype": "uint32",
        "vocab_size": DOLMA2_TARGET_VOCAB,
        "eos_id": DOLMA2_EOS_ID_EXPECTED,
        "leg": int(leg),
        "regime": regime,
        "context_target": context_target,
        "licence": "commercial",
        "licence_gate": "double-lock-commercial-clean",
        "olmo3_id_parity_ok": True,
        "ocr_filter": bool(ocr_filter),
        "ocr_rejected_docs": int(ocr_rejected_docs),
        "bfd_pack": bool(bfd_pack),
        "bfd_bin_width": (int(context_target + 1) if bfd_pack else None),
        "max_cumulative_epochs": plan.get("max_cumulative_epochs"),
        "cumulative_epoch_rested": list(plan.get("cumulative_epoch_rested") or []),
        "total_tokens": int(total_packed),
        "source_tokens": source_collected,
        "licence_tokens": licence_tokens,
        "plan": plan,
        "shards": manifest_shards,
        "books": [
            {
                "book_id": f"{build_id}-{i:05d}",
                "bucket": f"flagship-{regime}",
                "family": "library-commercial-clean",
                "bytes": int(e["bytes"]),
                "shard": i,
                "offset": 0,
                "length": int(e["tokens"]),
            }
            for i, e in enumerate(manifest_shards)
        ],
    }
    manifest_path = local_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if out_store is not None:
        out_store.upload_file(manifest_path, f"{remote_prefix}/manifest.json")
        out_store.upload_file(cursor_path, "megashards/hargrave-flagship-cursor-v1.json")
        tok_dir = _REPO_ROOT / "data" / "tokenisers" / DOLMA2_TOKENISER_ID
        for tok_fname in ("settings.json", "tokenizer.json"):
            tok_src = tok_dir / tok_fname
            if tok_src.is_file():
                out_store.upload_file(tok_src, f"{remote_prefix}/tokenizer/{tok_fname}")
    print(
        f"[pack] COMPLETE {build_id}: {total_packed / 1e9:.3f}B tokens across {len(manifest_shards)} shards "
        f"in {(time.time() - t_start) / 60.0:.1f} min!",
        flush=True,
    )
    return manifest


def _parse_mix_override(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    p = Path(raw)
    text = p.read_text(encoding="utf-8") if p.exists() else raw
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("--mix-override must decode to a JSON object mapping pillar_name -> weight")
    return {str(k): float(v) for k, v in parsed.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Commercial-clean raw-library dolma2-100352 modular 5B leg packer.")
    ap.add_argument("--leg", type=int, default=1, help="Disjoint 5.0B leg number (1, 2, 3, ...).")
    ap.add_argument("--regime", choices=tuple(sorted(REGIME_MIXES)), default="1a")
    ap.add_argument("--tokens", type=int, default=DEFAULT_LEG_TOKENS, help="Target tokens for this leg (default 5B).")
    ap.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    ap.add_argument("--au-web-share", type=float, default=REGIME_DEFAULT_AU_WEB_SHARE, help="Global australian-web-5b share (default 0.005 = 0.5%%).")
    ap.add_argument("--mix-override", type=str, default=None, help="JSON string or path overriding pillar weights at 5B review.")
    ap.add_argument("--no-normalize-mix", action="store_true", help="Fail instead of rescaling if pillar weights do not sum to 1.0.")
    ap.add_argument("--build-id", type=str, default=None)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--cursor-path", type=Path, default=_REPO_ROOT / "data" / "hargrave_flagship_cursor.json")
    ap.add_argument("--local-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-pg", action="store_true", help="Verify live Postgres library.sources & text_files parts.")
    ap.add_argument("--pack-only", action="store_true", help="Explicit pack-only mode (never queues Vast runs).")
    ap.add_argument("--no-upload", action="store_true", help="Write shards locally without uploading to Azure.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing remote shards in Azure instead of skipping.")
    ap.add_argument("--no-ocr-filter", action="store_true", help="Disable OCR quality filtering on historical OCR sources.")
    ap.add_argument("--bfd-pack", action="store_true", default=True, help="Pack document spans per shard via Best-Fit Decreasing (BFD) [default: ON].")
    ap.add_argument("--no-bfd-pack", action="store_true", help="Disable Best-Fit Decreasing (BFD) span packing.")
    ap.add_argument("--max-source-epochs", type=float, default=1.0, help="Per-leg unique-token epoch cap (default 1.0; 0 disables).")
    ap.add_argument("--max-cumulative-epochs", type=int, default=4, help="Cumulative cursor epoch ceiling across legs (default 4; 0 disables).")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, caps, and commercial licences without packing.")
    args = ap.parse_args()

    mix_ov = _parse_mix_override(args.mix_override)
    build_id = args.build_id or default_build_id(args.leg, args.regime, args.tag)
    max_ep = None if float(args.max_source_epochs) <= 0.0 else float(args.max_source_epochs)
    max_cum_ep = None if int(args.max_cumulative_epochs) <= 0 else int(args.max_cumulative_epochs)
    bfd_pack = not bool(args.no_bfd_pack)
    cursor_before = _load_cursor_state(args.cursor_path) if args.cursor_path and args.cursor_path.exists() else {}
    prior_epochs = {sid: int(v.get("epochs", 0)) for sid, v in cursor_before.items()}

    source_lics = VERIFIED_SOURCE_LICENCES
    source_bytes: dict[str, int] | None = None
    available_sids: set[str] | None = None
    pg_summary: dict[str, Any] | None = None
    if args.check_pg:
        all_sids = sorted({sid for src_map in PILLAR_SOURCES.values() for sid in src_map})
        source_lics, parts_by_src = _fetch_pg_source_catalog(all_sids)
        source_bytes = {
            sid: sum(int(p.get("text_bytes") or 0) for p in parts)
            for sid, parts in parts_by_src.items()
        }
        available_sids = {sid for sid, parts in parts_by_src.items() if parts}
        missing = [
            sid for sid in all_sids if not parts_by_src.get(sid) and sid not in OPTIONAL_SECURITY_SOURCES
        ]
        optional_absent = [
            sid for sid in all_sids if not parts_by_src.get(sid) and sid in OPTIONAL_SECURITY_SOURCES
        ]
        pg_summary = {
            "checked_sources": len(all_sids),
            "missing_parquet_parts": missing,
            "optional_absent_sources": optional_absent,
            "total_parts": sum(len(v) for v in parts_by_src.values()),
            "total_text_gb": round(sum(float(p["text_bytes"] or 0) for v in parts_by_src.values() for p in v) / 1e9, 2),
        }
        if missing:
            raise SystemExit(f"Postgres library.text_files missing parquet parts for: {missing}")

    plan = compute_source_token_plan(
        args.regime,
        int(args.tokens),
        mix_override=mix_ov,
        au_web_share=float(args.au_web_share),
        normalize_mix=not args.no_normalize_mix,
        source_licences=source_lics,
        source_bytes=source_bytes,
        available_sources=available_sids,
        max_source_epochs_per_leg=max_ep,
        prior_epochs=prior_epochs,
        max_cumulative_epochs=max_cum_ep,
    )

    if args.dry_run:
        out: dict[str, Any] = {
            "pack_only": True,
            "dry_run": True,
            "build_id": build_id,
            "asset_prefix": f"{SHARDS_CONTAINER_URI}/megashards/{build_id}",
            "tokeniser_id": DOLMA2_TOKENISER_ID,
            "vocab": DOLMA2_TARGET_VOCAB,
            "eos_id": DOLMA2_EOS_ID_EXPECTED,
            "leg": int(args.leg),
            "bfd_pack": bool(bfd_pack),
            "bfd_bin_width": (int(plan["context"]) + 1 if bfd_pack else None),
            "est_shards": math.ceil(int(args.tokens) / int(args.shard_tokens)),
            "plan": plan,
        }
        if pg_summary is not None:
            out["pg_inventory"] = pg_summary
        print(json.dumps(out, indent=2))
        return

    local_dir = args.local_dir or (Path(tempfile.gettempdir()) / build_id)
    manifest = pack_leg(
        leg=int(args.leg),
        regime=args.regime,
        total_tokens=int(args.tokens),
        shard_tokens=int(args.shard_tokens),
        build_id=build_id,
        cursor_path=args.cursor_path,
        local_dir=local_dir,
        mix_override=mix_ov,
        au_web_share=float(args.au_web_share),
        normalize_mix=not args.no_normalize_mix,
        seed=int(args.seed),
        upload=not args.no_upload,
        overwrite=bool(args.overwrite),
        ocr_filter=not args.no_ocr_filter,
        bfd_pack=bfd_pack,
        max_source_epochs_per_leg=max_ep,
        max_cumulative_epochs=max_cum_ep,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "books"}, indent=2))


if __name__ == "__main__":
    main()
