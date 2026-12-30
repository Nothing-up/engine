"""Apache-2.0 teacher-distilled 'Her Authors Explained' & grounded moral-reasoning traces for the Character wing.

Implements Lever 5 of the Character wing expansion — bridging the small-model learnability gap between
classical public-domain canon / royal commissions and modern Australian conversational character:

- `char-authors-explained` (apache-2.0) — Plain-English Australian commentaries, biographical context,
                                          chapter guides and Socratic Q&A grounded strictly on commercial-clean
                                          primary books (`character`, `compass`, `voltaire`, `caring-more`,
                                          `evil`, `royal-commissions`). Directly populates the empty
                                          `character/authors-explained/explanations` room.
- `char-moral-reasoning`   (apache-2.0) — Grounded dialectical `<question>...<think>...<answer>...<end>`
                                          moral-reasoning traces mapping the 10 questions of `evil_questions.py`
                                          and contemporary civic dilemmas (e.g., Robodebt <-> Antigone <->
                                          Nuremberg Principle IV) back to primary texts, capped at
                                          `SHORT_THINK_CHARS = 2500` for small-model learnability.

Strict commercial-base provenance gate (enforced at generation AND at pack):
- Every record MUST record a `teacher_model_id` from `APPROVED_COMMERCIAL_TEACHERS` (Apache-2.0 / MIT open
  weights with zero output restrictions and zero naming duty — never GPT, Claude, Gemini, Llama, or Qwen-72B).
- Every record MUST ground strictly on a non-ShareAlike commercial-clean `source_licence_id` (excluding `cc-by-sa*`,
  `cdla-sharing-1.0`, NC, ND, copyleft, and unprovenanced sources).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus import licences as lic_mod
from nothingup.corpus import marks
from nothingup.corpus.library_builder import check_au_english_and_voice
from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.corpus.sources.character_safety import clean_safety_reply
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
SHORT_THINK_CHARS = 2_500  # mirrors `open_corpus.SHORT_SOLUTION` (learnability gap, arXiv 2502.12143)
MIN_ANSWER_CHARS = 40

# Verified Apache-2.0 / MIT teacher models with zero commercial output restriction & zero naming duty.
APPROVED_COMMERCIAL_TEACHERS: frozenset[str] = frozenset(
    {
        "qwen3-32b",
        "qwen/qwen3-32b",
        "qwen3-30b-a3b",
        "qwen/qwen3-30b-a3b",
        "mlx-community/qwen3-30b-a3b-4bit",
        "qwen3-14b",
        "qwen/qwen3-14b",
        "qwen3-4b",
        "qwen/qwen3-4b",
        "mlx-community/qwen3-4b-4bit",
        "qwen3-235b-a22b",
        "qwen/qwen3-235b-a22b",
        "qwen2.5-32b-instruct",
        "qwen/qwen2.5-32b-instruct",
        "qwq-32b",
        "qwen/qwq-32b",
        "olmo-3.1-32b-instruct",
        "allenai/olmo-3.1-32b-instruct",
        "olmo-3-1025-7b",
        "allenai/olmo-3-1025-7b",
        "olmo-3-7b-instruct",
        "allenai/olmo-3-7b-instruct",
        "olmo-3-7b-think",
        "allenai/olmo-3-7b-think",
        "olmo-2-32b-instruct",
        "allenai/olmo-2-0325-32b-instruct",
        "mistral-nemo-12b-instruct",
        "mistralai/mistral-nemo-instruct-2407",
        "mistral-small-3.1-24b-instruct",
        "mistralai/mistral-small-3.1-24b-instruct-2503",
    }
)

_COMMERCIAL_LICENCE_IDS: frozenset[str] = frozenset(
    lid
    for lid in lic_mod.GROUP_MEMBERS_SEED["commercial_clean"]
    if not lid.startswith("cc-by-sa") and lid != "cdla-sharing-1.0"
)

# Canonical prompt templates used by `scripts/character_distill.py`
AUTHOR_EXPLAINED_SYSTEM_PROMPT = (
    "You are writing a concise, plain Australian English study guide for the Nothing Up Library's "
    "'Her Authors Explained' room. Given a public-domain excerpt and author metadata, explain: "
    "(1) what the author is arguing or illustrating in this passage, (2) its historical context, "
    "and (3) why it matters for truthfulness, curiosity, caring, dry wit, or loyalty to a charter. "
    "Use Australian spelling (colour, organise, judgement, defence). Never preach, flatter, or invent "
    "citations outside the provided passage."
)

MORAL_REASONING_SYSTEM_PROMPT = (
    "You are writing a grounded dialectical reasoning trace for the Nothing Up Character wing. "
    "Given a primary-source excerpt (classical philosophy, literature, or an open public inquiry) "
    "and a question, produce a JSON object with keys `question`, `think` (under 1800 characters: "
    "weigh truthfulness, caring, charter-alignment, and honest uncertainty without corporate boilerplate), "
    "and `answer` (concise, plain Australian English, understated, non-preachy, citing the primary text)."
)

SOURCES: dict[str, dict[str, Any]] = {
    "char-authors-explained": {
        "group": "authors-explained",
        "wing": "character",
        "prefix": "char-authexp-",
        "name": "Her Authors Explained · Grounded Australian Commentaries & Study Guides",
        "authors": "Nothing Up (grounded on Public Domain / CC BY canon via Apache-2.0 teacher)",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 (written by verified Apache-2.0 teacher grounded on public-domain/CC BY books; commercial-clean)",
        "url": "https://nothingup.com.au/library/character/authors-explained",
        "holds": (
            "Plain-English Australian explanations, biographical context and Socratic reading guides for "
            "the authors she reads (Socrates, Plutarch, Montaigne, Voltaire, Swift, Austen, Smith, "
            "Nightingale, Tolstoy, Darwin, Faraday, Lawson, Furphy, Bagehot)"
        ),
        "wall": "",
        "land": "australia",
    },
    "char-moral-reasoning": {
        "group": "moral-reasoning",
        "wing": "character",
        "prefix": "char-morrsn-",
        "name": "Grounded Dialectical Moral-Reasoning Traces (Short CoT)",
        "authors": "Nothing Up (grounded on Public Domain / CC BY canon via Apache-2.0 teacher)",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 (written by verified Apache-2.0 teacher grounded on public-domain/CC BY texts; commercial-clean)",
        "url": "https://nothingup.com.au/library/character/character-and-compass",
        "holds": (
            "Short grounded <question><think><answer><end> moral-reasoning traces (<= 2,500-char think) "
            "connecting the ten questions on evil and modern civic dilemmas (e.g. Robodebt, Nuremberg, "
            "Antigone) to primary texts without preachiness or sycophancy"
        ),
        "wall": "",
        "land": "australia",
    },
}


def distill_root() -> Path:
    return paths.data_dir() / "sources" / "character" / "distill"


def is_approved_commercial_teacher(model_id: str | None) -> bool:
    """Return True iff `model_id` is on the Apache-2.0 commercial-base whitelist."""
    norm = (model_id or "").strip().lower()
    if not norm:
        return False
    # Explicitly guard against Qwen-72B ('Built with Qwen' naming duty) and closed/Llama models
    if any(bad in norm for bad in ("72b", "gpt-", "claude", "gemini", "llama", "o1-", "o3-", "o4-")):
        return False
    return norm in APPROVED_COMMERCIAL_TEACHERS


def is_commercial_source_licence(licence_id: str | None) -> bool:
    """Return True iff the grounded primary text carries a commercial-eligible licence."""
    raw = (licence_id or "").strip()
    lid = lic_mod.normalise_licence_id(raw)
    if lid in _COMMERCIAL_LICENCE_IDS:
        return True
    slug = "-".join(raw.lower().split())
    return lic_mod.normalise_licence_id(slug) in _COMMERCIAL_LICENCE_IDS


def validate_distill_record(source_key: str, row: dict[str, Any]) -> str | None:
    """Validate provenance, teacher licence, source grounding, voice, and format; return rendered text or None."""
    if not is_approved_commercial_teacher(row.get("teacher_model_id")):
        return None
    if not is_commercial_source_licence(row.get("source_licence_id") or row.get("source_licence")):
        return None

    if source_key == "char-authors-explained":
        title = str(row.get("title") or "").strip()
        author = str(row.get("author") or "").strip()
        q = str(row.get("question") or "").strip()
        body = clean_safety_reply(str(row.get("explanation") or row.get("answer") or ""))
        if len(body) < MIN_ANSWER_CHARS:
            return None
        b_res = pk.scrub(body, min_chars=0)
        body = (b_res[0] if isinstance(b_res, tuple) else b_res).strip()
        if len(body) < MIN_ANSWER_CHARS:
            return None
        if check_au_english_and_voice({"text": body}, "au-first-person"):
            return None
        if q:
            q_res = pk.scrub(q, min_chars=0)
            q_clean = (q_res[0] if isinstance(q_res, tuple) else q_res).strip()
            return f"{marks.QUESTION_OPEN}{q_clean}{marks.ANSWER_OPEN}{body}{marks.END}"
        hdr = f"# {title}" + (f" — {author}" if author else "")
        return f"{hdr}\n\n{body}"

    if source_key == "char-moral-reasoning":
        _s = lambda x: (r[0] if isinstance(r := pk.scrub(x, min_chars=0), tuple) else r).strip()  # noqa: E731
        q = _s(str(row.get("question") or "").strip())
        think = _s(clean_safety_reply(str(row.get("think") or "")))
        ans = _s(clean_safety_reply(str(row.get("answer") or "")))
        if not q or not think or len(ans) < MIN_ANSWER_CHARS:
            return None
        if len(think) > SHORT_THINK_CHARS:
            return None
        if check_au_english_and_voice({"text": f"{think}\n{ans}"}, "au-first-person"):
            return None
        return (
            f"{marks.QUESTION_OPEN}{q}"
            f"{marks.THINK_OPEN}{think}"
            f"{marks.ANSWER_OPEN}{ans}{marks.END}"
        )

    return None


def _iter_distill_records(source_key: str, root: Path) -> Iterator[str]:
    if not root.exists():
        return
    for p in sorted(root.rglob("*.jsonl")):
        if p.name.startswith("."):
            continue
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            rendered = validate_distill_record(source_key, row)
            if rendered:
                yield rendered


def _pack_distill(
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


class CharacterDistillSource:
    """BulkSource adapter for Lever 5 Apache-2.0 grounded explanations & moral-reasoning traces."""

    unsigned = True

    def __init__(self, key: str) -> None:
        self.key = key
        meta = SOURCES[key]
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def group_dir(self) -> Path:
        return distill_root() / SOURCES[self.key]["group"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        yield from _pack_distill(
            self.key,
            _iter_distill_records(self.key, self.group_dir()),
            limit=limit,
            offset=offset,
        )


for _k in SOURCES:
    register_bulk(CharacterDistillSource(_k))
