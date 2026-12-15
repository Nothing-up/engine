"""Australian-copyright-compliant Bertrand Russell Library sources.

Bertrand Russell died on 2 February 1970, so his individually authored books and essays remain under
Australian copyright (life + 70) until 1 January 2041 without a licence from his estate/publishers.
This module ingests ONLY strictly Australian-compliant, commercial-permissive material:

- `uk-hansard-lords-russell` (`open-parliament-licence-3.0`):
  All six recorded House of Lords speeches delivered by Bertrand Russell (3rd Earl Russell, 1931-1970)
  from UK Parliament's official Hansard API (`hansard-api.parliament.uk`).
- `oa-bertrand-russell` (`cc-by` / `cc-by-sa` / `cc0`; zero NC, zero ND):
  Verified English open-access peer-reviewed papers on Bertrand Russell's philosophy, logic,
  Principia Mathematica, Russell's paradox, Theory of Descriptions, and Logical Atomism from
  EuropePMC, arXiv (OAI-PMH verified CC licence), and OpenAlex.

Reads clean JSONL files fetched by `scripts/bertrand_russell_fetch.py` under
`data/sources/bertrand-russell/`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import licence_gates as lg
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SOURCES: dict[str, dict[str, Any]] = {
    "uk-hansard-lords-russell": {
        "prefix": "ukhr-",
        "file": "lords-speeches.jsonl",
        "name": "Bertrand Russell — UK House of Lords Speeches (Hansard)",
        "holds": (
            "All six recorded House of Lords speeches delivered by Bertrand Russell (3rd Earl Russell, "
            "1937-1959) on foreign affairs, the atomic bomb, Central Europe, atomic energy control, "
            "world government, and nuclear disarmament"
        ),
        "licence": "Open Parliament Licence v3.0 (UK Parliament Hansard; commercial-permissive with attribution)",
        "licence_id": "open-parliament-licence-3.0",
        "publisher": "Parliament of the United Kingdom (Hansard)",
        "url": "https://hansard.parliament.uk/",
        "wall": "",
    },
    "oa-bertrand-russell": {
        "prefix": "oabr-",
        "file": "oa-papers.jsonl",
        "name": "Bertrand Russell — Open-Access Philosophy & Logic Scholarship",
        "holds": (
            "Verified English peer-reviewed open-access papers on Bertrand Russell's philosophy, "
            "Principia Mathematica, Russell's paradox, Theory of Descriptions, Logical Atomism, "
            "epistemology, and ethics (EuropePMC, arXiv, OpenAlex; strictly CC BY / CC BY-SA / CC0)"
        ),
        "licence": "CC BY / CC BY-SA / CC0 per paper (verified; NC, ND, and nonexclusive arXiv licences excluded)",
        "licence_id": "cc-by",
        "publisher": "Open-Access Philosophy & Logic Journals (OpenAlex / EuropePMC / arXiv)",
        "url": "https://openalex.org/",
        "wall": "",
    },
}


def source_root() -> Path:
    return paths.data_dir() / "sources" / "bertrand-russell"


class BertrandRussellSource:
    """Reads verified JSONL records from `data/sources/bertrand-russell/` as individual readable documents."""

    unsigned = False

    def __init__(self, key: str):
        meta = SOURCES[key]
        self.key = key
        self.prefix = str(meta["prefix"])
        self.name = str(meta["name"])
        self.filename = str(meta["file"])
        self.default_licence = str(meta["licence_id"])

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        src_path = source_root() / self.filename
        if not src_path.is_file():
            return
        skipped = yielded = 0
        for line in src_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(rec.get("text") or "").strip()
            if len(text) < 500:
                continue
            lic = str(rec.get("licence") or self.default_licence).strip().lower()
            if self.key == "oa-bertrand-russell" and not lg.is_commercial_licence_allowed(lic):
                continue
            if skipped < offset:
                skipped += 1
                continue
            ident = safe_id(str(rec.get("ident") or f"doc-{yielded + offset}"))
            title = str(rec.get("title") or ident).strip()
            authors = str(rec.get("authors") or "Bertrand Russell").strip()
            year = rec.get("year")
            published = int(year) if isinstance(year, int) or (isinstance(year, str) and year.isdigit()) else None
            origin = str(rec.get("url") or SOURCES[self.key]["url"])
            yield BulkBook(
                ident=ident,
                title=title,
                authors=authors,
                language="en",
                published=published,
                origin=origin,
                text=text,
                extra={
                    "licence": lic,
                    "origin_source": str(rec.get("origin_source") or self.key),
                },
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return


for _k in SOURCES:
    register_bulk(BertrandRussellSource(_k))

del _k
