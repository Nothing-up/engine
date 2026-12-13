"""Common Pile's open textbooks, open-access books and CC BY video transcripts (9 December 2026)

Justin, 9 December, of the open-data projects' sets worth having ("Yes, fetch those"): the open textbooks (LibreTexts,
OER Commons, Pressbooks), the Directory of Open Access Books for the Knowledge wing, and YouTube's CC BY talks,
lectures and interviews for the Conversation wing (spoken English, people's own words; the transcripts are speech
recognition's, so the words are human and only the typing is a machine's). Common Pile admits only open licences
(no NC, no ND); each record names its own, and a record whose licence is not CC BY, CC BY-SA, CC0 or public domain
(GFDL, a few hundred LibreTexts pages) is left out, so each source's licence is the strictest it holds: CC BY-SA
for the textbooks, CC BY for DOAB and the transcripts.

Records are packed into ~4M-character volumes (packing.py): a gather pays about a second a document, and DOAB alone
is ~475k sections. A transcript touching sex, nudity or a fetish is left out (common_pile_talk.ADULT, the
child-safe record).

    cd backend && uv run python scripts/make/fetch_common_pile_talk.py libretexts_filtered ...   # the shards
    uv run thorp gather common-pile-libretexts --set modern --allow-unsigned
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterator

from nothingup.corpus.sources.bulk import hf_download, hf_files, register_bulk
from nothingup.corpus.sources.common_pile_talk import ADULT
from nothingup.corpus.sources.packing import pack

OPEN = ("Creative Commons - Attribution - ", "Creative Commons - Attribution Share-Alike - ", "Public Domain",
        "Creative Commons Zero")  # fmt: skip
_WORD = re.compile(r"[a-z]+")
_EN = frozenset("the of and to in is that for are as with be by this on it from or which an not".split())


def english(text: str) -> bool:
    words = _WORD.findall(text[:6000].lower())
    return len(words) >= 30 and sum(w in _EN for w in words) / len(words) > 0.10


class CommonPileOpen:
    unsigned = True  # a source of many authors and a volume of many records

    def __init__(self, key: str, prefix: str, name: str, repo: str, licence: str, *, adult_out: bool = False):
        self.key, self.prefix, self.name, self.repo, self.licence = key, prefix, name, repo, licence
        self.adult_out = adult_out

    def records(self) -> Iterator[tuple[str, str | None]]:
        for file in [f for f in hf_files(self.repo) if f.endswith(".json.gz")]:
            with gzip.open(hf_download(self.repo, file), "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    md = r.get("metadata") or {}
                    text = (r.get("text") or "").strip()
                    if not text or not str(md.get("license") or "").startswith(OPEN) or not english(text):
                        continue
                    if self.adult_out and ADULT.search(text):
                        continue
                    title = (md.get("title") or r.get("title") or "").strip()
                    day = str(r.get("published_time") or r.get("created") or "")[:10] or None
                    yield (f"{title}\n\n{text}" if title else text), (day if day and day[:2] in ("19", "20") else None)

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        yield from pack(self.records(), key=self.key, prefix=self.prefix, name=self.name, authors="Various",
                        origin=f"https://huggingface.co/datasets/{self.repo}", licence=self.licence,
                        offset=offset, limit=limit)  # fmt: skip


SOURCES = [
    CommonPileOpen("common-pile-libretexts", "cplt-", "LibreTexts open textbooks (Common Pile)",
                   "common-pile/libretexts_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-oercommons", "cpoer-", "OER Commons lessons (Common Pile)",
                   "common-pile/oercommons_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-pressbooks", "cppb-", "Pressbooks open textbooks (Common Pile)",
                   "common-pile/pressbooks_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-doab", "cpdoab-", "Directory of Open Access Books (Common Pile)",
                   "common-pile/doab_filtered", "cc-by-sa"),
    CommonPileOpen("common-pile-youtube", "cpyt-", "CC BY video transcripts (Common Pile, YouTube Commons)",
                   "common-pile/youtube_filtered", "cc-by-4.0", adult_out=True),
]  # fmt: skip
for _s in SOURCES:
    register_bulk(_s)
