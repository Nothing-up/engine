"""Common Pile v0.1 open-licence and public-domain sources (9 December & 15 December 2026).

Initial batch (9 December): open textbooks (LibreTexts, OER Commons, Pressbooks), the Directory of Open Access Books
for the Knowledge wing, and YouTube's CC BY talks, lectures and interviews for the Conversation wing.

Expansion batch (15 December): the remaining high-signal commercial-clean Common Pile v0.1 `_filtered` subsets:
- Scientific & scholarly: `common-pile-arxiv` (all categories, instant HF download vs weeks-long `export.arxiv.org`),
  `common-pile-pubmed` (PMC OA peer-reviewed biomedical/life sciences), `common-pile-pes2o` (cross-discipline S2ORC).
- Engineering, law & government (US Gov / judicial Public Domain): `common-pile-uspto` (patents),
  `common-pile-caselaw` (Caselaw Access Project / CourtListener), `common-pile-usgpo`, `common-pile-regulations`.
- Reference, technical specs & essays: `common-pile-bhl` (Biodiversity Heritage Library), `common-pile-peps`
  (Python Enhancement Proposals, CC0/PD), `common-pile-pdr` (Public Domain Review), `common-pile-news`
  (open-licence journalism, ND hard-excluded), and `common-pile-wikimedia-extra` (Wiktionary, Wikivoyage,
  Wikiquote & Wikinews, skipping Wikipedia/Wikibooks/Wikiversity/Wikisource already held).

Common Pile admits only open licences (no NC, no ND); every record's `metadata.license` is checked again here
(`is_commercial_open_licence`) before admission, and expansion sources pass through benchmark decontamination
(`plain_knowledge.scrub`) before packing into ~4M-character volumes (`packing.py`).

    uv run thorp gather common-pile-pubmed --set modern --allow-unsigned --limit 50
    uv run thorp gather common-pile-arxiv --set modern --allow-unsigned --limit 50
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources.bulk import hf_download, hf_files, register_bulk
from nothingup.corpus.sources.common_pile_talk import ADULT
from nothingup.corpus.sources.packing import pack

OPEN = ("Creative Commons - Attribution - ", "Creative Commons - Attribution Share-Alike - ", "Public Domain",
        "Creative Commons Zero")  # fmt: skip
_WORD = re.compile(r"[a-z]+")
_EN = frozenset("the of and to in is that for are as with be by this on it from or which an not".split())

_DISALLOWED_LICENCE_RE = re.compile(
    r"non[\s-]?commercial|\bby[\s_-]*nc\b|\bnc[\s_-]*sa\b|\bnc[\s_-]*nd\b|no[\s-]?deriv|\bby[\s_-]*nd\b|"
    r"all\s+rights\s+reserved|proprietary|nonexclusive[\s-]?distrib|"
    r"\ba?gpl(?:v?\d+(?:\.\d+)?)?\b|\blgpl(?:v?\d+(?:\.\d+)?)?\b|\bsspl\b|\bgfdl\b|\bmpl(?:[\s-]?2(?:\.0)?)?\b",
    re.I,
)
_ALLOWED_LICENCE_RE = re.compile(
    r"creative\s+commons\s*-?\s*attribution|"
    r"\bcc[\s-]?by(?:[\s-]?sa)?\b|"
    r"creative\s+commons\s+zero|\bcc0\b|"
    r"public\s+domain|\bpdm\b|\bus[\s-]?gov(?:ernment)?\b|\bunlicense\b|"
    r"\bmit\b|\bapache[\s-]?2|\bbsd\b|\bpermissive\b|\bodc[\s-]?by\b",
    re.I,
)

# Wikimedia projects already held in the Library (`wikipedia-en*`, `wikipedia-simple`, `wikisource`,
# `kno-wikibooks`, `kno-wikiversity`). `common-pile-wikimedia-extra` skips these so nothing is duplicated.
HELD_WIKIMEDIA_PROJECTS: frozenset[str] = frozenset(
    {
        "wikipedia",
        "enwiki",
        "simplewiki",
        "wikibooks",
        "enwikibooks",
        "wikiversity",
        "enwikiversity",
        "wikisource",
        "enwikisource",
    }
)


def english(text: str) -> bool:
    words = _WORD.findall(text[:6000].lower())
    return len(words) >= 30 and sum(w in _EN for w in words) / len(words) > 0.10


def is_commercial_open_licence(licence: str | None, *, default_public_domain: bool = False) -> bool:
    """Verify a Common Pile record's licence string is strictly commercial-permissive (no NC, ND, or copyleft).

    When `default_public_domain=True` (statutory US Government / judicial public-domain corpora such as
    USPTO, USGPO, Regulations.gov, Caselaw Access Project, and Python PEPs), an omitted licence string is
    accepted, while any explicit NC/ND/All-Rights-Reserved string is still hard-rejected.
    """
    lic = str(licence or "").strip()
    if not lic:
        return default_public_domain
    if _DISALLOWED_LICENCE_RE.search(lic):
        return False
    if lic.startswith(OPEN):
        return True
    return bool(_ALLOWED_LICENCE_RE.search(lic))


def _is_extra_wikimedia(row: dict[str, Any]) -> bool:
    """Keep Wiktionary, Wikivoyage, Wikiquote & Wikinews; skip projects already held in the Library."""
    md = row.get("metadata") or {}
    probe = " ".join(
        str(x or "")
        for x in (
            md.get("project"),
            md.get("wiki"),
            md.get("source"),
            md.get("url"),
            row.get("source"),
            row.get("id"),
        )
    ).lower()
    if not probe.strip():
        return False
    if any(held in probe for held in HELD_WIKIMEDIA_PROJECTS):
        return False
    return any(want in probe for want in ("wiktionary", "wikivoyage", "wikiquote", "wikinews"))


def _iter_shard_lines(path: Path) -> Iterator[str]:
    name = path.name.lower()
    if name.endswith(".zst"):
        import pyarrow as pa

        with pa.input_stream(str(path), compression="zstd") as raw:
            buf = b""
            while True:
                chunk = raw.read(1 << 22)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                for line in lines:
                    if line.strip():
                        yield line.decode("utf-8", errors="replace")
            if buf.strip():
                yield buf.decode("utf-8", errors="replace")
        return
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield from f
        return
    with path.open("rt", encoding="utf-8", errors="replace") as f:
        yield from f


def _forget_cached(path: Path) -> None:
    """Remove a downloaded Hugging Face shard from the cache once consumed to keep disk usage bounded."""
    from nothingup.corpus.sources.bulk import hf_evict

    hf_evict(path)


class CommonPileOpen:
    unsigned = True  # a source of many authors and a volume of many records

    def __init__(
        self,
        key: str,
        prefix: str,
        name: str,
        repo: str,
        licence: str,
        *,
        adult_out: bool = False,
        default_public_domain: bool = False,
        decontaminate: bool = False,
        record_filter: Callable[[dict[str, Any]], bool] | None = None,
        min_chars: int = 120,
        wing: str = "knowledge",
        land: str = "mixed",
        holds: str = "",
        licence_note: str = "",
        publisher: str = "",
    ):
        self.key, self.prefix, self.name, self.repo, self.licence = key, prefix, name, repo, licence
        self.adult_out = adult_out
        self.default_public_domain = default_public_domain
        self.decontaminate = decontaminate
        self.record_filter = record_filter
        self.min_chars = min_chars
        self.wing = wing
        self.land = land
        self.holds = holds
        self.licence_note = licence_note
        self.publisher = publisher or name

    def _shard_files(self) -> list[str]:
        return [
            f
            for f in hf_files(self.repo)
            if f.endswith((".json.gz", ".jsonl.gz", ".jsonl.zst", ".json.zst"))
        ]

    def process_row(self, r: dict[str, Any]) -> tuple[str, str | None] | None:
        md = r.get("metadata") or {}
        text = (r.get("text") or "").strip()
        if not text or len(text) < self.min_chars:
            return None
        lic = md.get("license") or md.get("licence") or md.get("doc_licence") or md.get("oa_license") or r.get("license")
        if not is_commercial_open_licence(lic, default_public_domain=self.default_public_domain):
            return None
        if self.record_filter is not None and not self.record_filter(r):
            return None
        if not english(text):
            return None
        if self.adult_out and ADULT.search(text):
            return None
        title = (md.get("title") or r.get("title") or "").strip()
        full = f"{title}\n\n{text}" if title and not text.startswith(title) else text
        if self.decontaminate:
            from nothingup.corpus.sources import plain_knowledge as pk

            full, _ = pk.scrub(full, min_chars=self.min_chars)
            if not full:
                return None
        day = str(r.get("published_time") or r.get("created") or md.get("date") or md.get("year") or "")[:10] or None
        valid_day = day if day and day[:2] in ("17", "18", "19", "20") else None
        return full, valid_day

    def records(self, *, prune_cache: bool = True) -> Iterator[tuple[str, str | None]]:
        for file in self._shard_files():
            path = hf_download(self.repo, file)
            completed = False
            try:
                for line in _iter_shard_lines(path):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    got = self.process_row(r)
                    if got is not None:
                        yield got
                completed = True
            except OSError:
                continue
            finally:
                # Only evict when the shard was read to EOF (not on early generator close from `--limit`).
                if prune_cache and completed:
                    _forget_cached(path)

    def books(self, *, limit: int | None = None, offset: int = 0, prune_cache: bool = True, dry_run: bool = False, **_):
        yield from pack(
            self.records(prune_cache=prune_cache and not dry_run),
            key=self.key,
            prefix=self.prefix,
            name=self.name,
            authors="Various",
            origin=f"https://huggingface.co/datasets/{self.repo}",
            licence=self.licence,
            offset=offset,
            limit=limit,
        )


# Original 5 Common Pile open sources (9 December 2026)
LEGACY_SOURCES = [
    CommonPileOpen("common-pile-libretexts", "cplt-", "LibreTexts open textbooks (Common Pile)",
                   "common-pile/libretexts_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-oercommons", "cpoer-", "OER Commons lessons (Common Pile)",
                   "common-pile/oercommons_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-pressbooks", "cppb-", "Pressbooks open textbooks (Common Pile)",
                   "common-pile/pressbooks_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-doab", "cpdoab-", "Directory of Open Access Books (Common Pile)",
                   "common-pile/doab_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-youtube", "cpyt-", "CC BY video transcripts (Common Pile, YouTube Commons)",
                   "common-pile/youtube_filtered", "cc-by-4.0", adult_out=True, wing="conversation"),
]  # fmt: skip

# High-value Common Pile v0.1 expansion (15 December 2026): all strictly commercial-eligible
EXPANSION_SOURCES = [
    CommonPileOpen(
        "common-pile-arxiv",
        "cparx-",
        "arXiv Open Papers, All Categories (Common Pile)",
        "common-pile/arxiv_papers_filtered",
        "cc-by-sa",
        decontaminate=True,
        wing="knowledge",
        land="mixed",
        holds="Openly licensed (CC BY, CC BY-SA, CC0) arXiv full-text papers across CS, maths, physics, stats, EESS, q-bio, q-fin and econ, pre-converted from bulk S3 LaTeX via LaTeXML",
        licence_note="CC BY / CC BY-SA / CC0 per paper (verified per record; nonexclusive-distrib and ND excluded)",
        publisher="arXiv (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-pubmed",
        "cppm-",
        "PubMed Central Open Access (Common Pile)",
        "common-pile/pubmed_filtered",
        "cc-by",
        decontaminate=True,
        wing="knowledge",
        land="mixed",
        holds="Peer-reviewed biomedical, biology, chemistry, genetics, neuroscience and clinical full-text articles from PubMed Central OA commercial subset",
        licence_note="CC BY / CC0 / Public Domain per article (verified per record; NC and ND excluded)",
        publisher="PubMed Central / NCBI (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-pes2o",
        "cppes2o-",
        "peS2o Open Academic Papers (Common Pile)",
        "common-pile/peS2o_filtered",
        "cc-by-sa",
        decontaminate=True,
        wing="knowledge",
        land="mixed",
        holds="Cross-discipline open-access academic papers from Semantic Scholar S2ORC spanning engineering, chemistry, materials, economics, psychology, environmental science and humanities",
        licence_note="CC BY / CC BY-SA / CC0 per paper (verified per record; NC and ND excluded)",
        publisher="Semantic Scholar / AllenAI peS2o (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-uspto",
        "cpuspto-",
        "USPTO Patents & Technical Disclosures (Common Pile)",
        "common-pile/uspto_filtered",
        "public-domain-us-gov",
        default_public_domain=True,
        decontaminate=True,
        wing="knowledge",
        land="north-america",
        holds="United States Patent and Trademark Office patent descriptions and claims detailing mechanical, electrical, chemical, software and manufacturing systems",
        licence_note="Public domain (US federal patent disclosures, 17 U.S.C. § 105 / USPTO)",
        publisher="US Patent and Trademark Office (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-caselaw",
        "cpcase-",
        "Caselaw Access Project & CourtListener (Common Pile)",
        "common-pile/caselaw_access_project_filtered",
        "public-domain-us",
        default_public_domain=True,
        decontaminate=True,
        wing="knowledge",
        land="north-america",
        holds="US federal and state judicial opinions from Harvard Caselaw Access Project and CourtListener: structured legal reasoning, statutory interpretation and precedent analysis",
        licence_note="Public domain (US judicial opinions; government edicts doctrine)",
        publisher="Caselaw Access Project & CourtListener (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-usgpo",
        "cpusgpo-",
        "US Government Publishing Office Reports (Common Pile)",
        "common-pile/usgpo_filtered",
        "public-domain-us-gov",
        default_public_domain=True,
        decontaminate=True,
        wing="knowledge",
        land="north-america",
        holds="Official US federal publications from GovInfo: CRS policy analyses, GAO audits, federal technical reports and institutional documents",
        licence_note="Public domain (United States Government works, 17 U.S.C. § 105)",
        publisher="US Government Publishing Office (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-regulations",
        "cpreg-",
        "Regulations.gov Rulemaking & Policy Analysis (Common Pile)",
        "common-pile/regulations_filtered",
        "public-domain-us-gov",
        default_public_domain=True,
        decontaminate=True,
        wing="knowledge",
        land="north-america",
        holds="Federal agency rulemaking notices, regulatory impact analyses and public institutional dockets from Regulations.gov",
        licence_note="Public domain (US federal regulatory documents, 17 U.S.C. § 105)",
        publisher="Regulations.gov / US Federal Agencies (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-bhl",
        "cpbhl-",
        "Biodiversity Heritage Library (Common Pile)",
        "common-pile/biodiversity_heritage_library_filtered",
        "cc-by",
        decontaminate=True,
        wing="knowledge",
        land="mixed",
        holds="Digitised natural history, botany, zoology, taxonomy, ecology and earth-science monographs from the Biodiversity Heritage Library",
        licence_note="Public Domain / CC BY per volume (verified per record; NC and ND excluded)",
        publisher="Biodiversity Heritage Library (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-peps",
        "cppep-",
        "Python Enhancement Proposals · PEPs (Common Pile)",
        "common-pile/python_enhancement_proposals_filtered",
        "cc0-1.0",
        default_public_domain=True,
        decontaminate=True,
        wing="skills",
        land="mixed",
        holds="Official Python Enhancement Proposals (PEPs): language specifications, typing, packaging, concurrency and design rationales",
        licence_note="Public Domain / CC0 1.0 (each PEP placed in the public domain or CC0)",
        publisher="Python Software Foundation (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-pdr",
        "cppdr-",
        "The Public Domain Review Essays (Common Pile)",
        "common-pile/public_domain_review_filtered",
        "cc-by-sa",
        decontaminate=True,
        wing="english",
        land="britain-ireland",
        holds="Long-form historical, literary, art and history-of-science essays from The Public Domain Review",
        licence_note="CC BY-SA 3.0 / 4.0 (verified per record)",
        publisher="The Public Domain Review (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-news",
        "cpnews-",
        "Open-Licence News & Global Voices (Common Pile)",
        "common-pile/news_filtered",
        "cc-by",
        adult_out=True,
        decontaminate=True,
        wing="english",
        land="mixed",
        holds="Openly licensed international journalism and news reports (Global Voices, Wikinews and public-domain wire reports; No-Derivatives strictly excluded)",
        licence_note="CC BY / CC BY-SA / Public Domain per article (verified per record; ND excluded)",
        publisher="Open-Licence News (Common Pile v0.1)",
    ),
    CommonPileOpen(
        "common-pile-wikimedia-extra",
        "cpwmx-",
        "Wiktionary, Wikivoyage, Wikiquote & Wikinews (Common Pile)",
        "common-pile/wikimedia_filtered",
        "cc-by-sa-4.0",
        decontaminate=True,
        record_filter=_is_extra_wikimedia,
        min_chars=80,
        wing="knowledge",
        land="mixed",
        holds="English Wiktionary definitions & etymologies, Wikivoyage travel/geography guides, Wikiquote and Wikinews (Wikipedia, Wikibooks, Wikiversity and Wikisource skipped to avoid duplication)",
        licence_note="CC BY-SA 4.0 (Wikimedia Foundation)",
        publisher="Wikimedia Foundation (Common Pile v0.1)",
    ),
]

SOURCES = [*LEGACY_SOURCES, *EXPANSION_SOURCES]
EXPANSION_BY_KEY: dict[str, CommonPileOpen] = {s.key: s for s in EXPANSION_SOURCES}

for _s in SOURCES:
    register_bulk(_s)

