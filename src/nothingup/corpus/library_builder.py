"""LibraryBuilder & pluggable Synthesizer pipeline for Nothing Up (29 November 2026).

Orchestrates both curated shelves and synthetic corpus generation by **wing, faculty, and voice**,
enforcing five shared guarantees on every synthesizer output:

1. Deterministic verification (`synth.verify(rows)` + `tools.check_call()` + `rbac.can_call()`).
2. Held-out deduplication against `browser_tools`, `when2call`, `ratings`, and `bfcl` decks.
3. AU-English & voice check (`edith-first-person` never leaks US spelling or reported-speech artefacts).
4. Freshness stamping (`data/library/freshness.json`, consumed live by `browser.freshness`).
5. Library registration (JSONL/CSV shards + `ships/library/library-v1.json` passing `library_doc.problems()`).
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from nothingup.corpus import library_doc, marks, tokeniser
from nothingup.corpus.reasoning import tools
from nothingup.kernel import megashards, paths
from nothingup.kernel import protocols as _protocols

rbac = _protocols.hook_proxy("rbac_mod")

VOICES = ("edith-first-person", "reported-speech", "tool-trace")

# Curated Library shelf freshness cutoffs (ISO dates) merged with registered synthesizers.
DEFAULT_SHELF_FRESHNESS: dict[str, str] = {
    "wikipedia": "2026-11-01",
    "renvois-graph": "2026-11-29",
    "australian-law": "2026-11-26",
    "hansard": "2026-11-26",
    "australian-web": "2026-11-26",
    "australian-authors": "2026-11-26",
    "royal-commissions": "2023-12-31",
    "arxiv": "2026-11-01",
    "fineweb-edu": "2025-12-31",
    "finemath": "2025-12-31",
    "stack-edu": "2025-12-31",
}

_US_SPELLING_RE = re.compile(
    r"\b("
    r"color|colors|colored|coloring|favor|favors|favored|honor|honors|honored|"
    r"center|centers|centered|defense|offense|analyze|analyzes|analyzed|analyzing|"
    r"organize|organizes|organized|organizing|behavior|behaviors|neighbor|neighbors|"
    r"apologize|apologized|realize|realized|realizing|summarize|summarized|catalog|"
    r"traveling|traveled|canceled|canceling|labor|harbor|harbors"
    r")\b",
    re.IGNORECASE,
)

_REPORTED_SPEECH_RE = re.compile(
    r"\b("
    r"edith\s+(?:said|replied|answered|explained|noted|stated)|"
    r"she\s+(?:replied|answered|explained|stated)\s+that|"
    r"the\s+assistant\s+(?:says|said|replies|replied|explains)|"
    r"as\s+an\s+ai\s+language\s+model"
    r")\b",
    re.IGNORECASE,
)

_NORM_RE = re.compile(r"[^a-z0-9 ]+")


def _norm_prompt(text: str) -> str:
    return " ".join(_NORM_RE.sub(" ", str(text or "").lower()).split())


@dataclass(frozen=True)
class ArtifactSpec:
    wing: str                    # e.g. "tool-ontology", "chat", "safety", "english"
    collection: str              # e.g. "reason-v8", "memory-lms", "renvois"
    voice: str                   # "edith-first-person" | "reported-speech" | "tool-trace"
    categories: tuple[str, ...]  # e.g. chat categories or faculty tags
    freshness_date: str | None = None  # ISO date stamp for shelf-backed sources

    def __post_init__(self) -> None:
        if self.voice not in VOICES:
            raise ValueError(f"unknown voice {self.voice!r}; expected one of {VOICES}")


@runtime_checkable
class Synthesizer(Protocol):
    spec: ArtifactSpec

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]: ...

    def verify(self, rows: list[dict]) -> list[dict]: ...


def check_au_english_and_voice(row: dict, voice: str) -> list[str]:
    """Validate AU-English spelling and voice constraints on a row."""
    if voice != "edith-first-person":
        return []
    text = str(row.get("answer") or row.get("text") or "")
    errs: list[str] = []
    us = _US_SPELLING_RE.findall(text)
    if us:
        errs.append(f"US spelling in edith-first-person row: {sorted(set(w.lower() for w in us))}")
    rep = _REPORTED_SPEECH_RE.findall(text)
    if rep:
        errs.append(f"reported-speech leak in edith-first-person row: {rep[0]!r}")
    return errs


def check_tool_trace_row(row: dict) -> list[str]:
    """Verify every tool call in a row against `tools.check_call()` and `rbac.can_call()`."""
    calls = row.get("tool_calls") or []
    if not calls:
        return []
    role = row.get("role") or rbac.Role.SOVEREIGN
    expect_denied = bool(row.get("rbac_expected_denied"))
    all_extra = tuple(tools.EXTRA.keys())
    errs: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            errs.append("tool call entry must be a dict")
            continue
        call_errs = tools.check_call(call, extra=all_extra)
        if call_errs:
            errs.extend(call_errs)
            continue
        dec = rbac.can_call(role, call["name"])
        if expect_denied:
            if dec.allowed:
                errs.append(f"expected RBAC denial for role={role} tool={call['name']}, but was allowed")
        else:
            if not dec.allowed:
                errs.append(f"RBAC denied role={role} tool={call['name']}: {dec.reason}")
    return errs


def load_heldout_prompts(
    root: Path | None = None,
    extra_prompts: set[str] | list[str] | None = None,
) -> set[str]:
    """Collect normalised prompts from held-out eval decks (`browser_tools`, `when2call`, `ratings`, `bfcl`)."""
    base = root or paths.ROOT
    seen: set[str] = set()
    if extra_prompts:
        for p in extra_prompts:
            n = _norm_prompt(p)
            if n:
                seen.add(n)
    deck_globs = (
        "data/heldout*/*.jsonl",
        "data/ratings/*/*heldout*.jsonl",
        "data/reasoning/*/*heldout*.jsonl",
        "data/eval*/*browser_tools*.jsonl",
        "data/eval*/*when2call*.jsonl",
        "data/eval*/*ratings*.jsonl",
        "data/eval*/*bfcl*.jsonl",
        "data/*browser_tools*heldout*.jsonl",
        "data/*when2call*heldout*.jsonl",
        "data/*ratings*heldout*.jsonl",
        "data/*bfcl*heldout*.jsonl",
    )
    for pat in deck_globs:
        for fp in base.glob(pat):
            if not fp.is_file():
                continue
            try:
                for line in fp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    for key in ("question", "prompt", "text"):
                        val = obj.get(key)
                        if isinstance(val, str) and val.strip():
                            seen.add(_norm_prompt(val))
            except (OSError, ValueError):
                continue
    return seen


class LibraryBuilder:
    """Central builder that registers synthesizers, enforces quality/RBAC/dedup/AU-English
    guarantees, writes shards, stamps `data/library/freshness.json`, and updates `library-v1.json`."""

    def __init__(
        self,
        *,
        root: Path | None = None,
        out_dir: Path | None = None,
        freshness_path: Path | None = None,
        library_json_path: Path | None = None,
        heldout_prompts: set[str] | list[str] | None = None,
    ) -> None:
        self.root = root or paths.ROOT
        self.out_dir = out_dir or (self.root / "data/library/synthesized")
        self.freshness_path = freshness_path or (self.root / "data/library/freshness.json")
        self.library_json_path = library_json_path or (self.root / "ships/library/library-v1.json")
        self._synths: dict[tuple[str, str], Synthesizer] = {}
        self._heldout: set[str] = load_heldout_prompts(self.root, heldout_prompts)
        self._shelf_freshness: dict[str, str] = dict(DEFAULT_SHELF_FRESHNESS)
        self.stats: dict[str, dict[str, int]] = {}

    @property
    def synthesizers(self) -> list[Synthesizer]:
        return list(self._synths.values())

    def register(self, synth: Synthesizer) -> None:
        """Register a synthesizer for `(spec.wing, spec.collection)`."""
        key = (synth.spec.wing, synth.spec.collection)
        self._synths[key] = synth
        if synth.spec.freshness_date:
            self._shelf_freshness[synth.spec.collection] = synth.spec.freshness_date

    def stamp_shelf(self, shelf: str, freshness_date: str) -> None:
        """Record or update a curated shelf's ISO freshness date."""
        self._shelf_freshness[shelf.strip().lower()] = freshness_date.strip()

    @staticmethod
    def _check_thinking_spans(text: str, *, max_tokens: int = 64) -> bool:
        """Enforce short-chain `<think>...</think>` budget (`<= 64` words) on tool-trace episodes."""
        if "<think>" not in text:
            return True
        for m in re.finditer(r"<think>(.*?)</think>", text, flags=re.DOTALL):
            if len(m.group(1).strip().split()) > max_tokens:
                return False
        return True

    @staticmethod
    def _inject_inline_tool_schemas(row: dict, *, seed: int) -> dict:
        """Compile explicit shuffled JSON tool declarations + 2-5 distractors onto `tool-ontology` episodes."""
        txt = str(row.get("text") or "")
        if not txt or "<tools>" in txt or marks.QUESTION_OPEN not in txt:
            return row
        rng = random.Random(seed)
        all_map: dict[str, dict] = {d["name"]: d for d in tools.DECLARATIONS}
        all_map.update(tools.EXTRA)
        calls = row.get("tool_calls") or []
        active_names: list[str] = []
        for c in calls:
            if isinstance(c, dict) and c.get("name") in all_map and c["name"] not in active_names:
                active_names.append(c["name"])
        active = [all_map[n] for n in active_names]
        pool = [s for n, s in all_map.items() if n not in active_names]
        k = min(len(pool), rng.randint(2, 5)) if pool else 0
        chosen = active + (rng.sample(pool, k) if k > 0 else [])
        rng.shuffle(chosen)

        protocols = ("inline_json_schemas", "mcp_tools", "openai_tools")
        proto = protocols[seed % len(protocols)]
        if proto == "mcp_tools":
            wrapped = [
                {"name": s["name"], "description": s.get("description", ""), "inputSchema": s.get("parameters", {})}
                for s in chosen
            ]
            hdr = "<tools>\n" + json.dumps({"tools": wrapped}, separators=(",", ":")) + "\n</tools>\n"
        elif proto == "openai_tools":
            wrapped = [
                {
                    "type": "function",
                    "function": {
                        "name": s["name"],
                        "description": s.get("description", ""),
                        "parameters": s.get("parameters", {}),
                    },
                }
                for s in chosen
            ]
            hdr = "<tools>\n" + json.dumps(wrapped, separators=(",", ":")) + "\n</tools>\n"
        else:
            hdr = "<tools>\n" + json.dumps(chosen, separators=(",", ":")) + "\n</tools>\n"

        idx = txt.index(marks.QUESTION_OPEN)
        new_txt = txt[:idx] + hdr + txt[idx:]
        return {**row, "protocol": proto, "text": new_txt}

    def _run_pipeline(self, synth: Synthesizer, *, seed: int, limit: int | None = None) -> list[dict]:
        raw = synth.generate(seed=seed, limit=limit)
        verified = synth.verify(raw)
        kept: list[dict] = []
        dropped_heldout = 0
        dropped_voice = 0
        dropped_trace = 0
        seen_prompts: set[str] = set()

        for row in verified:
            prompt = str(row.get("question") or row.get("prompt") or "")
            norm = _norm_prompt(prompt)
            if norm and norm in self._heldout:
                dropped_heldout += 1
                continue
            if check_au_english_and_voice(row, synth.spec.voice):
                dropped_voice += 1
                continue
            if synth.spec.voice == "tool-trace":
                if check_tool_trace_row(row) or not self._check_thinking_spans(str(row.get("text") or "")):
                    dropped_trace += 1
                    continue
            # Also check AU-English on the answer of tool-trace rows if they carry an answer
            if synth.spec.voice == "tool-trace" and row.get("answer"):
                if check_au_english_and_voice({"answer": row["answer"]}, "edith-first-person"):
                    dropped_voice += 1
                    continue
            if norm and norm in seen_prompts:
                continue
            if norm:
                seen_prompts.add(norm)
            enriched = dict(row)
            # Protocol-agnostic verified trace compiler: inject inline JSON schemas + distractors on 50% of tool-ontology rows
            if synth.spec.wing == "tool-ontology" and len(kept) % 2 == 1:
                enriched = self._inject_inline_tool_schemas(enriched, seed=seed + len(kept))
            kept.append({
                **enriched,
                "wing": synth.spec.wing,
                "collection": synth.spec.collection,
                "voice": synth.spec.voice,
                "categories": list(synth.spec.categories),
                **({"freshness_date": synth.spec.freshness_date} if synth.spec.freshness_date else {}),
            })

        self.stats[f"{synth.spec.wing}/{synth.spec.collection}"] = {
            "generated": len(raw),
            "verified": len(verified),
            "kept": len(kept),
            "dropped_heldout": dropped_heldout,
            "dropped_voice": dropped_voice,
            "dropped_trace": dropped_trace,
        }
        return kept

    def _write_shard(self, spec: ArtifactSpec, rows: list[dict]) -> Path:
        wing_dir = self.out_dir / spec.wing
        wing_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = wing_dir / f"{spec.collection}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        csv_path = wing_dir / f"{spec.collection}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["wing", "collection", "voice", "question", "text"])
            for r in rows:
                w.writerow([spec.wing, spec.collection, spec.voice, r.get("question", ""), r.get("text", "")])
        return jsonl_path

    def build_wing(self, wing: str, *, seed: int = 0, limit: int | None = None) -> list[Path]:
        """Run every registered synthesizer in `wing`, enforce pipeline checks, and emit shards."""
        matching = [s for (w, _), s in self._synths.items() if w == wing]
        if not matching:
            raise KeyError(f"no synthesizers registered for wing {wing!r}")
        written: list[Path] = []
        for idx, synth in enumerate(matching):
            rows = self._run_pipeline(synth, seed=seed + idx * 1009, limit=limit)
            written.append(self._write_shard(synth.spec, rows))
        return written

    def pack_wing_megashards(
        self,
        wing: str,
        tok_or_id: str | Any,
        out_dir: Path,
        *,
        seed: int = 0,
        limit: int | None = None,
        shard_tokens: int | None = None,
        write_span_sidecars: bool = True,
    ) -> dict[str, Any]:
        """Build `wing` shards and pack them directly into a v2 binary megashard directory with span sidecars."""
        shard_paths = self.build_wing(wing, seed=seed, limit=limit)
        tok = tokeniser.load(tok_or_id) if isinstance(tok_or_id, str) else tok_or_id
        tokeniser_id = str(getattr(tok, "id", tok_or_id))
        np_dtype = np.uint16 if tok.vocab_size <= 65535 else np.uint32
        ans_ids = tok.encode(marks.ANSWER_OPEN)
        end_ids = tok.encode(marks.END)
        answer_id = int(ans_ids[0]) if len(ans_ids) == 1 else None
        end_id = int(end_ids[0]) if len(end_ids) == 1 else None

        items: list[tuple[str, np.ndarray, dict[str, Any]]] = []
        for sp in shard_paths:
            for line_no, raw_line in enumerate(sp.read_text(encoding="utf-8").splitlines()):
                if not raw_line.strip():
                    continue
                obj = json.loads(raw_line)
                txt = str(obj.get("text") or "")
                if not txt:
                    continue
                ids = np.asarray(tok.encode(txt), dtype=np_dtype)
                col = str(obj.get("collection") or sp.stem)
                book_id = f"{wing}/{col}:{line_no:06d}"
                items.append(
                    (
                        book_id,
                        ids,
                        {"bucket": wing, "family": col, "bytes": len(txt.encode("utf-8"))},
                    )
                )
        return megashards.pack_arrays(
            items,
            out_dir,
            tokeniser_id=tokeniser_id,
            vocab_size=tok.vocab_size,
            eos_id=tok.eos_id,
            shard_tokens=shard_tokens,
            write_span_sidecars=write_span_sidecars,
            answer_id=answer_id,
            end_id=end_id,
        )

    def build_all(self, *, seed: int = 0, limit: int | None = None) -> Path:
        """Build all registered wings, write `freshness.json`, and return the freshness manifest path."""
        wings = sorted({w for w, _ in self._synths})
        for idx, w in enumerate(wings):
            self.build_wing(w, seed=seed + idx * 10007, limit=limit)
        return self.write_freshness_manifest()

    def write_freshness_manifest(self) -> Path:
        """Write `data/library/freshness.json` consumed by `browser.freshness`."""
        self.freshness_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "shelves": dict(sorted(self._shelf_freshness.items())),
        }
        self.freshness_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return self.freshness_path

    def write_library_json(self, doc: dict[str, Any] | None = None) -> Path:
        """Validate and write `ships/library/library-v1.json`, ensuring `library_doc.problems()` passes."""
        if doc is None:
            if not self.library_json_path.exists():
                raise FileNotFoundError(f"no existing library document at {self.library_json_path}")
            doc = library_doc.load(self.library_json_path)
        probs = library_doc.problems(doc)
        if probs:
            raise ValueError("Library document fails validation:\n  " + "\n  ".join(probs))
        self.library_json_path.parent.mkdir(parents=True, exist_ok=True)
        self.library_json_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return self.library_json_path
