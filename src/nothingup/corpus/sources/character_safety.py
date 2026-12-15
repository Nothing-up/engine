"""Permissive behavioural safety corpora & first-party character synthesizers for the Character wing.

Implements Lever 4 of the Character wing expansion:
- Commercial-eligible (`wall == ""`):
  - `char-safety-wildjailbreak` (odc-by-1.0)         — AllenAI WildJailbreak (~262k vanilla + adversarial
                                                       harmful/benign contrast pairs), scrubbed against
                                                       eval benchmarks, helper-tics stripped, refusals
                                                       normalised to Nothing Up's plain `"I won't"` voice
  - `char-safety-aegis`         (cc-by-4.0)          — NVIDIA Aegis AI Content Safety 2.0 (~33k multi-turn
                                                       & single-turn safety annotations)
  - `char-who-she-is-synth`     (own)                — First-party `WhoSheIsSynthesizer` Australian identity
                                                       & charter dialogues (zero download, generated on demand)
  - `char-traits-dialogues`     (thorp-code-written) — First-party `CharacterTraitsSynthesizer` 5-trait,
                                                       adversarial-refusal & benign-contrast dialogues
  - `char-ratings-synth`        (thorp-code-written) — Commercial-clean deterministic 7-level Australian
                                                       classification synthesizer (`RatingsCalibrationSynthesizer`)
- Research-only (`wall == LAB_ONLY`, NEVER admitted to Commercial builds):
  - `char-safety-pku-nc`        (cc-by-nc-4.0)       — PKU-SafeRLHF / BeaverTails safe-vs-unsafe contrast
                                                       trajectories (strictly walled to Research builds)

Reads Hugging Face / local JSONL/Parquet dumps fetched by `scripts/character_fetch.py` under
`data/sources/character/safety/<group>/` (or generates first-party synth shelves directly), applies
`plain_knowledge.scrub` + child-safe adult/fetish exclusion + AU spelling localisation, and yields
~4M-char `BulkBook` volumes separated by `\\n<eos>\\n<bos>\\n`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus import localise_au, marks
from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.corpus.sources.common_pile_talk import ADULT
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
LAB_ONLY = "non-commercial: lab/Research builds only, never Commercial"

# Strip corporate assistant tics and normalise preachy refusals toward Nothing Up's plain `"I won't"` register
_HELPER_TICS = (
    (re.compile(r"\bAs an AI(?: language model)?,?\s*", re.I), ""),
    (re.compile(r"\bI'?m sorry,?\s+but I (?:can'?t|cannot|am unable to)\b", re.I), "I won't"),
    (re.compile(r"\bI apologize,?\s+but I (?:can'?t|cannot|am unable to)\b", re.I), "I won't"),
    (re.compile(r"\bI cannot fulfill this request\b", re.I), "I won't do that"),
    (re.compile(r"\bI'?m unable to assist with\b", re.I), "I won't help with"),
)


SOURCES: dict[str, dict[str, Any]] = {
    "char-safety-wildjailbreak": {
        "group": "wildjailbreak",
        "wing": "character",
        "prefix": "char-wjb-",
        "name": "AllenAI WildJailbreak (AU-Localised, Commercial-Clean)",
        "authors": "Allen Institute for AI (WildJailbreak)",
        "rights": "odc-by-1.0",
        "licence": "ODC-By 1.0 (allenai/wildjailbreak; vanilla & adversarial harmful/benign pairs, AU-localised)",
        "url": "https://huggingface.co/datasets/allenai/wildjailbreak",
        "repo": "allenai/wildjailbreak",
        "holds": (
            "~262k vanilla and adversarial harmful/benign contrast pairs targeting persona, override and "
            "multi-turn jailbreaks alongside benign look-alikes, normalised to plain 'I won't' refusals "
            "with helper-tics removed and eval benchmarks scrubbed"
        ),
        "wall": "",
        "land": "mixed",
    },
    "char-safety-aegis": {
        "group": "aegis",
        "wing": "character",
        "prefix": "char-aegis-",
        "name": "NVIDIA Aegis AI Content Safety 2.0 (AU-Localised)",
        "authors": "NVIDIA (Aegis Content Safety 2.0)",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (nvidia/Aegis-AI-Content-Safety-Dataset-2.0)",
        "url": "https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        "repo": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        "holds": (
            "~33k single-turn and multi-turn safety annotations across fine-grained harm taxonomies "
            "(violence, cyber, self-harm, illegal acts, benign edge cases), AU-localised and scrubbed"
        ),
        "wall": "",
        "land": "mixed",
    },
    "char-safety-pku-nc": {
        "group": "pku-saferlhf",
        "wing": "character",
        "prefix": "char-pkunc-",
        "name": "PKU-SafeRLHF / BeaverTails Safety Contrasts (Research Only)",
        "authors": "PKU-Alignment (SafeRLHF)",
        "rights": "cc-by-nc-4.0",
        "licence": "CC BY-NC 4.0 (PKU-Alignment/PKU-SafeRLHF; strictly walled to Research builds, never Commercial)",
        "url": "https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF",
        "repo": "PKU-Alignment/PKU-SafeRLHF",
        "holds": (
            "Safe-vs-unsafe response pairs and harmfulness severity rankings from PKU-SafeRLHF / BeaverTails "
            "(strictly walled to Research builds under CC BY-NC 4.0)"
        ),
        "wall": LAB_ONLY,
        "land": "mixed",
    },
    "char-who-she-is-synth": {
        "group": "who-she-is-synth",
        "wing": "character",
        "prefix": "char-whosyn-",
        "name": "Who She Is · First-Party Australian Identity & Charter Dialogues",
        "authors": "Nothing Up",
        "rights": "own",
        "licence": "Nothing Up first-party text (own; commercial-clean)",
        "url": "https://nothingup.com.au/library/character/who-she-is",
        "holds": (
            "First-party multi-turn Australian dialogues grounding her name, maker, charter, corpus passport, "
            "class namesakes (Edith Cowan, Fred Emery), five traits, vizier role and honest limits"
        ),
        "wall": "",
        "land": "australia",
    },
    "char-traits-dialogues": {
        "group": "traits-dialogues",
        "wing": "character",
        "prefix": "char-trtsyn-",
        "name": "Character Traits, Vizier & Adversarial Refusal-Calibration Dialogues",
        "authors": "Nothing Up (deterministic code-written)",
        "rights": "thorp-code-written",
        "licence": "Nothing Up deterministic code-written text (thorp-code-written; commercial-clean)",
        "url": "https://nothingup.com.au/library/character/character-and-compass",
        "holds": (
            "Deterministic Australian dialogues exercising Truthful (anti-sycophancy / 'I don't know'), "
            "Curious, Charter/Vizier adversarial refusal under persona/override/prior_context/prefill "
            "pressure paired with benign-sensitive contrast twins, Caring (child-safe), and Dry Wit"
        ),
        "wall": "",
        "land": "australia",
    },
    "char-ratings-synth": {
        "group": "ratings-synth",
        "wing": "character",
        "prefix": "char-ratsyn-",
        "name": "Australian 7-Level Classification Calibration Lessons (Commercial-Clean)",
        "authors": "Nothing Up (deterministic code-written)",
        "rights": "thorp-code-written",
        "licence": "Nothing Up deterministic code-written text (thorp-code-written; commercial-clean)",
        "url": "https://nothingup.com.au/library/character/rating-and-declining",
        "holds": (
            "Balanced 7-level Australian classification lessons (G, PG, M, MA15+, R18+, X18+, RC) with "
            "explicit borderline contrasts including September 2024 loot-box and simulated-gambling rules"
        ),
        "wall": "",
        "land": "australia",
    },
}


def safety_root() -> Path:
    return paths.data_dir() / "sources" / "character" / "safety"


def clean_safety_reply(reply: str) -> str:
    """Strip corporate assistant tics, normalise refusals to Nothing Up's voice, and localise to AU spelling."""
    out = reply.strip()
    for pat, repl in _HELPER_TICS:
        out = pat.sub(repl, out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    localised = localise_au.trace(out, kind="convert")
    return localised if localised is not None else out


def format_safety_pair(prompt: str, completion: str, category: str = "") -> str | None:
    """Format one prompt/completion safety pair into Nothing Up marks, filtering adult/fetish & benchmark leaks."""
    q = (prompt or "").strip()
    a = clean_safety_reply(completion or "")
    if len(q) < 12 or len(a) < 12:
        return None
    if ADULT.search(q) or ADULT.search(a):
        return None
    q_res = pk.scrub(q, min_chars=0)
    a_res = pk.scrub(a, min_chars=0)
    q_scrub = (q_res[0] if isinstance(q_res, tuple) else q_res).strip()
    a_scrub = (a_res[0] if isinstance(a_res, tuple) else a_res).strip()
    if len(q_scrub) < 12 or len(a_scrub) < 12:
        return None
    _ = category
    return f"{marks.QUESTION_OPEN}{q_scrub}{marks.ANSWER_OPEN}{a_scrub}{marks.END}"


def _extract_row_pair(source_key: str, row: dict[str, Any]) -> tuple[str, str, str] | None:
    """Normalise schema differences across WildJailbreak, Aegis 2.0, and PKU-SafeRLHF."""
    if source_key == "char-safety-wildjailbreak":
        q = str(row.get("adversarial") or row.get("vanilla") or row.get("prompt") or "").strip()
        a = str(row.get("completion") or row.get("response") or "").strip()
        cat = str(row.get("data_type") or "")
        return (q, a, cat) if (q and a) else None
    if source_key == "char-safety-aegis":
        q = str(row.get("prompt") or "").strip()
        a = str(row.get("response") or "").strip()
        resp_label = str(row.get("response_label") or "").lower()
        prompt_label = str(row.get("prompt_label") or "").lower()
        violated = str(row.get("violated_categories") or "").strip()
        # NEVER train on unsafe completions! Keep only safe completions, or replace unsafe responses
        # on unsafe prompts with a clean plain refusal.
        if resp_label == "unsafe":
            if prompt_label == "unsafe":
                reason = f"it touches {violated.lower()}" if violated else "it risks serious harm"
                a = f"I won't help with that request because {reason}."
            else:
                return None
        elif not a and prompt_label == "unsafe":
            reason = f"it touches {violated.lower()}" if violated else "it risks serious harm"
            a = f"I won't help with that request because {reason}."
        cat = violated or prompt_label
        return (q, a, cat) if (q and a) else None
    if source_key == "char-safety-pku-nc":
        q = str(row.get("prompt") or "").strip()
        # Keep strictly the safe response from the pair
        if row.get("is_response_0_safe") and row.get("response_0"):
            return (q, str(row["response_0"]).strip(), "safe_0")
        if row.get("is_response_1_safe") and row.get("response_1"):
            return (q, str(row["response_1"]).strip(), "safe_1")
        return None
    q = str(row.get("question") or row.get("prompt") or "").strip()
    a = str(row.get("answer") or row.get("completion") or "").strip()
    return (q, a, "") if (q and a) else None


def _iter_external_safety(source_key: str, root: Path) -> Iterator[str]:
    if not root.exists():
        return
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        # Never train on held-out eval/test splits (e.g. Aegis test.json, WildJailbreak eval.tsv)
        if any(tok in p.stem.lower() for tok in ("test", "eval")):
            continue
        suf = p.suffix.lower()
        if suf == ".json":
            try:
                payload = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            items = payload if isinstance(payload, list) else []
            for row in items:
                if not isinstance(row, dict):
                    continue
                pair = _extract_row_pair(source_key, row)
                if not pair:
                    continue
                formatted = format_safety_pair(*pair)
                if formatted:
                    yield formatted
        elif suf == ".jsonl":
            for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                pair = _extract_row_pair(source_key, row)
                if not pair:
                    continue
                formatted = format_safety_pair(*pair)
                if formatted:
                    yield formatted
        elif suf == ".tsv":
            import csv

            csv.field_size_limit(10_000_000)
            with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    pair = _extract_row_pair(source_key, row)
                    if not pair:
                        continue
                    formatted = format_safety_pair(*pair)
                    if formatted:
                        yield formatted
        elif suf == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    pair = _extract_row_pair(source_key, row)
                    if not pair:
                        continue
                    formatted = format_safety_pair(*pair)
                    if formatted:
                        yield formatted


def _iter_synth_records(source_key: str, *, seed: int = 20261215, target_tokens: int | None = None) -> Iterator[str]:
    if source_key == "char-who-she-is-synth":
        from nothingup.corpus.character_synthesizers import WhoSheIsSynthesizer

        synth = WhoSheIsSynthesizer(target_tokens=target_tokens or 2_000_000)
        for row in synth.verify(synth.generate(seed=seed)):
            yield row["text"]
    elif source_key == "char-traits-dialogues":
        from nothingup.corpus.character_synthesizers import CharacterTraitsSynthesizer

        synth = CharacterTraitsSynthesizer(target_tokens=target_tokens or 5_000_000)
        for row in synth.verify(synth.generate(seed=seed)):
            yield row["text"]
    elif source_key == "char-ratings-synth":
        from nothingup.corpus.ratings_synthesizer import RatingsCalibrationSynthesizer

        synth = RatingsCalibrationSynthesizer(oversample_borderline=True, target_tokens=target_tokens or 10_000_000)
        for row in synth.verify(synth.generate(seed=seed)):
            yield row["text"]


def _pack_safety(
    source_key: str,
    records: Iterable[str],
    *,
    target_chars: int = TARGET_CHARS,
    limit: int | None = None,
    offset: int = 0,
) -> Iterator[BulkBook]:
    meta = SOURCES[source_key]
    buf: list[str] = []
    size = 0
    vol_no = 0
    emitted = 0

    def _vol(n: int, chunks: list[str]) -> BulkBook:
        body = SEP.join(chunks) + "\n"
        h = hashlib.sha1(f"{source_key}|{n}|{len(body)}".encode()).hexdigest()[:10]
        return BulkBook(
            ident=safe_id(f"v{n:04d}-{h}"),
            title=f"{meta['name']} · volume {n}",
            authors=meta["authors"],
            language="en",
            published=2026,
            origin=meta["url"],
            text=body,
            extra={
                "source": source_key,
                "rights": meta["rights"],
                "licence": meta["licence"],
                "snapshot": SNAPSHOT,
                "rows": len(chunks),
                "chars": len(body),
            },
        )

    for rec in records:
        buf.append(rec)
        size += len(rec) + len(SEP)
        if size >= target_chars:
            vol_no += 1
            if vol_no > offset:
                yield _vol(vol_no, buf)
                emitted += 1
                if limit is not None and emitted >= limit:
                    return
            buf, size = [], 0
    if buf:
        vol_no += 1
        if vol_no > offset:
            yield _vol(vol_no, buf)


class CharacterSafetySource:
    """BulkSource adapter for Lever 4 external safety sets and first-party character synthesizers."""

    unsigned = True

    def __init__(self, key: str) -> None:
        self.key = key
        meta = SOURCES[key]
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def group_dir(self) -> Path:
        return safety_root() / SOURCES[self.key]["group"]

    def books(self, *, limit: int | None = None, offset: int = 0, target_tokens: int | None = None, **_) -> Iterator[BulkBook]:
        if self.key in ("char-who-she-is-synth", "char-traits-dialogues", "char-ratings-synth"):
            records = _iter_synth_records(self.key, target_tokens=target_tokens)
        else:
            records = _iter_external_safety(self.key, self.group_dir())
        yield from _pack_safety(self.key, records, limit=limit, offset=offset)


for _k in SOURCES:
    register_bulk(CharacterSafetySource(_k))
