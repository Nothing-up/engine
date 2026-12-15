"""Modern open-access philosophy, ethics, civics, literary criticism & broadened Wikisource for the Character wing.

Implements Lever 3 of the Character wing expansion — replacing pre-1929-only prose bias with modern,
commercial-permissive ethics, epistemology, literary biography, and everyday moral reasoning:

- `char-oa-ethics-philosophy` (cc-by)        — Peer-reviewed OA papers on applied ethics, moral philosophy,
                                               bioethics, epistemology, jurisprudence, child welfare & AI
                                               governance (EuropePMC, OpenAlex/DOAJ, arXiv cs.CY; strictly
                                               CC BY / CC BY-SA / CC0; NC and ND excluded per record)
- `char-open-philosophy-books` (cc-by-4.0)   — Modern open-licensed philosophy, ethics & civics textbooks and
                                               humanities monographs (Rebus Community Introduction to
                                               Philosophy 9-vol series, OpenStax Ethics/Philosophy/Civics,
                                               Open Book Publishers CC BY literary/ethics books)
- `char-wikisource-character`  (cc-by-sa-4.0)— Broadened English Wikisource beyond Portal:Australia: Ethics,
                                               Philosophy, Political Theory, Satire & Wit, Biographies
                                               (English Men of Letters), plus the exact missing public-domain
                                               OUTSIDE works from `character_wing.py`
- `char-se-character-forums`   (cc-by-sa)    — High-vote Stack Exchange Q&A on caring, constructive pushback,
                                               mentoring, parenting and ethical dilemmas (`parenting`,
                                               `interpersonal`, `workplace`, `academia` — strictly disjoint
                                               from `forums.py` and `plain_knowledge.py`)

Reads raw dumps fetched by `scripts/character_fetch.py` under `data/sources/character/humanities/<group>/`,
enforces per-record commercial licence checks, applies `plain_knowledge.scrub` benchmark decontamination,
and yields ~4M-char `BulkBook` volumes separated by `\\n<eos>\\n<bos>\\n`.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
MIN_DOC_CHARS = 250

# Strictly commercial-permissive OA licences (zero NC, zero ND)
ALLOWED_OA_LICENCES = re.compile(
    r"^(cc[- ]?by(?:[- ]?sa)?(?:[- ]?[234]\.0)?|cc0(?:[- ]?1\.0)?|public[- ]?domain|pdm)$",
    re.IGNORECASE,
)
DISALLOWED_LICENCE_MARKS = re.compile(r"\b(nc|nd|non[- ]?commercial|no[- ]?deriv|all rights reserved)\b", re.I)

# Missing public-domain OUTSIDE works from `nothingup.corpus.character_wing.OUTSIDE`
# plus core author-explanation & moral-philosophy Wikisource titles.
WIKISOURCE_CHARACTER_TITLES: tuple[tuple[str, str, int, str], ...] = (
    # Missing OUTSIDE public-domain works from character_wing.py
    ("The Ethics of Belief", "William Kingdon Clifford", 1877, "truthful"),
    ("An Answer to the Question: What is Enlightenment?", "Immanuel Kant", 1784, "charter"),
    ("The Life of Sir Thomas More", "William Roper", 1556, "charter"),
    ("Arthashastra", "Kautilya (trans. R. Shamasastry)", 1915, "vizier"),
    ("Kalilah and Dimnah", "Anonymous (trans. I. G. N. Keith-Falconer)", 1885, "vizier"),
    ("The Works of Mencius", "Mencius (trans. James Legge)", 1895, "caring"),
    # Core Wikisource categories & author biographies / essays
    ("Category:Ethics", "Wikisource", 1900, "compass"),
    ("Category:Moral philosophy", "Wikisource", 1900, "compass"),
    ("Category:Political philosophy", "Wikisource", 1900, "charter"),
    ("Category:English Men of Letters", "Wikisource", 1900, "authors-explained"),
    ("Category:Satire", "Wikisource", 1900, "wit"),
)

# Open-licensed modern philosophy & ethics textbooks/monographs (CC BY 4.0)
OPEN_PHILOSOPHY_BOOKS_MANIFEST: tuple[dict[str, str], ...] = (
    {
        "id": "openstax-intro-philosophy",
        "title": "Introduction to Philosophy (OpenStax)",
        "authors": "Nathan Smith et al. (OpenStax)",
        "licence": "CC BY 4.0",
        "url": "https://openstax.org/details/books/introduction-philosophy",
    },
    {
        "id": "openstax-business-ethics",
        "title": "Business Ethics (OpenStax)",
        "authors": "Stephen M. Byars & Kurt Stanberry (OpenStax)",
        "licence": "CC BY 4.0",
        "url": "https://openstax.org/details/books/business-ethics",
    },
    {
        "id": "rebus-philosophy-ethics",
        "title": "Introduction to Philosophy: Ethics (Rebus Community)",
        "authors": "George Matthews & Christina Hendricks (eds.)",
        "licence": "CC BY 4.0",
        "url": "https://press.rebus.community/intro-to-phil-ethics/",
    },
    {
        "id": "rebus-philosophy-logic",
        "title": "Introduction to Philosophy: Logic (Rebus Community)",
        "authors": "Benjamin Martin & Christina Hendricks (eds.)",
        "licence": "CC BY 4.0",
        "url": "https://press.rebus.community/intro-to-phil-logic/",
    },
    {
        "id": "rebus-philosophy-epistemology",
        "title": "Introduction to Philosophy: Epistemology (Rebus Community)",
        "authors": "Brian Barnett & Christina Hendricks (eds.)",
        "licence": "CC BY 4.0",
        "url": "https://press.rebus.community/intro-to-phil-epistemology/",
    },
    {
        "id": "rebus-philosophy-social-political",
        "title": "Introduction to Philosophy: Social and Political Philosophy (Rebus Community)",
        "authors": "Samir Chopra & Christina Hendricks (eds.)",
        "licence": "CC BY 4.0",
        "url": "https://press.rebus.community/intro-to-phil-social-and-political-philosophy/",
    },
)

# Non-duplicate Stack Exchange sites focused on caring, mentoring, practical ethics, defensive security,
# open-source governance/charters, and comparative scripture/moral traditions (Room 1 of `evil_wing.py`).
# Strictly disjoint from `forums.ALREADY_HELD_SE_SITES` and `forums.SE_PACK_FILES`.
SE_CHARACTER_SITES: tuple[str, ...] = (
    "parenting.stackexchange.com.7z",
    "interpersonal.stackexchange.com.7z",
    "workplace.stackexchange.com.7z",
    "academia.stackexchange.com.7z",
    "security.stackexchange.com.7z",
    "opensource.stackexchange.com.7z",
    "buddhism.stackexchange.com.7z",
    "christianity.stackexchange.com.7z",
    "judaism.stackexchange.com.7z",
    "islam.stackexchange.com.7z",
    "hinduism.stackexchange.com.7z",
)

# Open-access ethics & philosophy query seeds for EuropePMC / OpenAlex / arXiv cs.CY
OA_ETHICS_QUERIES: tuple[dict[str, str], ...] = (
    {
        "provider": "europepmc",
        "topic": "bioethics-and-child-welfare",
        "query": '(OPEN_ACCESS:Y) AND (LICENSE:"cc by" OR LICENSE:"cc0") AND ("bioethics" OR "medical ethics" OR "child protection" OR "moral philosophy" OR "research integrity")',
    },
    {
        "provider": "arxiv",
        "topic": "ai-ethics-and-governance",
        "query": "cat:cs.CY",
    },
    {
        "provider": "openalex",
        "topic": "applied-ethics-epistemology",
        "query": "applied ethics virtue ethics epistemology jurisprudence accountability",
    },
)

SOURCES: dict[str, dict[str, Any]] = {
    "char-oa-ethics-philosophy": {
        "group": "oa-ethics-philosophy",
        "wing": "character",
        "prefix": "char-oaeth-",
        "name": "Open-Access Ethics, Moral Philosophy & AI Governance Papers",
        "authors": "Open-Access Philosophy & Ethics Scholars",
        "rights": "cc-by",
        "licence": "CC BY / CC BY-SA / CC0 (verified per paper from EuropePMC, OpenAlex & arXiv cs.CY; NC/ND excluded)",
        "url": "https://europepmc.org/",
        "holds": (
            "Modern peer-reviewed open-access papers on applied ethics, virtue ethics, epistemology, "
            "bioethics, child welfare, jurisprudence and AI governance/safety (strictly CC BY / CC BY-SA / CC0)"
        ),
        "wall": "",
        "land": "mixed",
    },
    "char-open-philosophy-books": {
        "group": "open-philosophy-books",
        "wing": "character",
        "prefix": "char-phlbk-",
        "name": "Open Philosophy, Ethics & Literary Criticism Books (CC BY 4.0)",
        "authors": "OpenStax; Rebus Community; Open Book Publishers",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (OpenStax, Rebus Community Introduction to Philosophy series & CC BY humanities monographs)",
        "url": "https://press.rebus.community/",
        "holds": (
            "Modern open-licensed university textbooks and monographs on ethics, epistemology, logic, "
            "social/political philosophy, civics and literary criticism"
        ),
        "wall": "",
        "land": "mixed",
    },
    "char-wikisource-character": {
        "group": "wikisource-character",
        "wing": "character",
        "prefix": "char-ws-",
        "name": "Wikisource · Character, Ethics, Satire & Lives of Her Authors",
        "authors": "Wikisource Contributors; Public-Domain Authors",
        "rights": "cc-by-sa-4.0",
        "licence": "Public Domain underlying works; Wikisource edition CC BY-SA 4.0",
        "url": "https://en.wikisource.org/wiki/Category:Ethics",
        "holds": (
            "Broadened English Wikisource beyond Portal:Australia: missing character_wing.py public-domain "
            "classics (Clifford, Kant, Roper's More, Arthashastra, Kalila and Dimna, Mencius), Ethics, "
            "Political Philosophy, Satire/Wit and English Men of Letters biographies"
        ),
        "wall": "",
        "land": "mixed",
    },
    "char-se-character-forums": {
        "group": "se-character-forums",
        "wing": "character",
        "prefix": "char-se-",
        "name": "Stack Exchange · Caring, Mentoring & Practical Ethics Q&A",
        "authors": "Stack Exchange Contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (parenting, interpersonal, workplace, academia — strictly non-duplicate sites)",
        "url": "https://archive.org/details/stackexchange",
        "holds": (
            "High-vote human Q&A on child care and gentle parenting, honest interpersonal boundaries, "
            "ethical workplace conduct and scholarly curiosity/mentoring"
        ),
        "wall": "",
        "land": "mixed",
    },
}


def humanities_root() -> Path:
    return paths.data_dir() / "sources" / "character" / "humanities"


def is_commercial_oa_licence(raw: str | None) -> bool:
    """Return True iff `raw` is strictly a commercial-permissive OA licence (no NC, no ND)."""
    val = (raw or "").strip()
    if not val:
        return False
    if DISALLOWED_LICENCE_MARKS.search(val):
        return False
    norm = re.sub(r"https?://creativecommons\.org/licenses/", "", val, flags=re.I).strip("/")
    norm = re.sub(r"https?://creativecommons\.org/publicdomain/zero/1\.0/?", "cc0-1.0", norm, flags=re.I)
    norm = re.sub(r"\s+", "-", norm)
    if norm.lower().startswith(("by/", "by-sa/")):
        norm = "cc-" + norm.replace("/", "-")
    return bool(ALLOWED_OA_LICENCES.match(norm))


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    txt = re.sub(r"</?(p|div|li|h[1-6]|br|blockquote|pre)\b[^>]*>", "\n", txt, flags=re.I)
    txt = html.unescape(re.sub(r"<[^>]+>", " ", txt))
    lines = [" ".join(ln.split()) for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _iter_humanities_docs(source_key: str, root: Path) -> Iterator[dict[str, str]]:
    """Yield cleaned, licence-verified records from `root`."""
    if not root.exists():
        return
    if source_key == "char-se-character-forums" and any(root.glob("*.7z")):
        from nothingup.corpus.sources import forums as forums_mod

        for piece in forums_mod._se_dir_pieces(root):
            title = piece.splitlines()[0].lstrip("# ").strip() if piece else "Stack Exchange Thread"
            yield {
                "title": title,
                "authors": "Stack Exchange Contributors",
                "licence": SOURCES[source_key]["licence"],
                "url": "https://archive.org/details/stackexchange",
                "text": piece,
            }
        return
    check_oa_licence = source_key in ("char-oa-ethics-philosophy", "char-open-philosophy-books")
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        suffix = p.suffix.lower()
        if suffix == ".jsonl":
            for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if check_oa_licence and not is_commercial_oa_licence(row.get("licence") or row.get("license")):
                    continue
                text = str(row.get("text") or "").strip()
                if "<" in text and ">" in text and ("<p>" in text.lower() or "<div" in text.lower()):
                    text = _strip_html(text)
                if len(text) < MIN_DOC_CHARS:
                    continue
                yield {
                    "title": str(row.get("title") or p.stem).strip(),
                    "authors": str(row.get("authors") or row.get("author") or "").strip(),
                    "licence": str(row.get("licence") or row.get("license") or SOURCES[source_key]["licence"]),
                    "url": str(row.get("url") or "").strip(),
                    "text": text,
                }
        elif suffix in (".txt", ".md"):
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if len(text) < MIN_DOC_CHARS:
                continue
            yield {
                "title": p.stem.replace("-", " ").replace("_", " ").title(),
                "authors": "",
                "licence": SOURCES[source_key]["licence"],
                "url": "",
                "text": text,
            }


def _pack_humanities(
    source_key: str,
    docs: Iterable[dict[str, str]],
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
                "docs": len(chunks),
                "chars": len(body),
            },
        )

    for doc in docs:
        res = pk.scrub(doc["text"], min_chars=MIN_DOC_CHARS)
        scrubbed = (res[0] if isinstance(res, tuple) else res).strip()
        if len(scrubbed) < MIN_DOC_CHARS:
            continue
        hdr = [f"# {doc['title']}"]
        if doc.get("authors"):
            hdr.append(f"Author: {doc['authors']}")
        if doc.get("url"):
            hdr.append(f"Source: {doc['url']}")
        hdr.append(f"Licence: {doc['licence']}")
        formatted = "\n".join(hdr) + "\n\n" + scrubbed
        buf.append(formatted)
        size += len(formatted) + len(SEP)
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


class CharacterHumanitiesSource:
    """BulkSource adapter for Lever 3 open-access humanities, Wikisource & character SE sources."""

    unsigned = True

    def __init__(self, key: str) -> None:
        self.key = key
        meta = SOURCES[key]
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def group_dir(self) -> Path:
        return humanities_root() / SOURCES[self.key]["group"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        yield from _pack_humanities(
            self.key,
            _iter_humanities_docs(self.key, self.group_dir()),
            limit=limit,
            offset=offset,
        )


for _k in SOURCES:
    register_bulk(CharacterHumanitiesSource(_k))
