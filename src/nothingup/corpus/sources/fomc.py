"""FOMC meeting transcripts: the Federal Reserve's own record of its policy meetings, 1976 on (8 December 2026).

The Committee's transcripts are released after five years by the Board of Governors (federalreserve.gov, fomc_historical),
a US government work and so public domain. They are real talk among a dozen-odd people round a table: chairs, governors
and Reserve Bank presidents arguing, questioning and joking, a meeting a book, one turn a line (`SPEAKER: words`).

Fetched and cleaned first (backend/scripts/fetch_fomc.py, which reads the PDFs with pypdf); this reads
data/fomc/volumes.json and the texts beside it.

    uv run thorp gather fomc --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "fomc"
PREFIX = "fomc-"
NAME = "FOMC meeting transcripts (Federal Reserve)"


class Fomc:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # a committee's meeting: no single author

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "fomc"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors="Federal Open Market Committee",
                           language="en", published=int(v["year"]), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "public-domain-us-gov", "url": v["url"]})  # fmt: skip


register_bulk(Fomc())
