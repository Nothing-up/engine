"""Productivity Commission public hearing transcripts: Australian questioning of industry, unions and advocates (8 December 2026).

pc.gov.au's copyright page: "The copyright work is licensed under a Creative Commons Attribution 4.0 International
licence, with the exception of the Commonwealth Coat of Arms, the Productivity Commission logo, and content supplied by
third parties." Each inquiry's public-hearings page lists a transcript per hearing day (PDF). Fetched by
backend/scripts/fetch_pc_hearings.py into data/pc-hearings/ (volumes.json, text/<id>.txt, licence.json), one turn a line.

    uv run thorp gather pc-hearings --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "pc-hearings"
PREFIX = "pch-"
NAME = "Productivity Commission public hearing transcripts"


class PcHearings:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # the Commission's hearing record: many speakers, no single author

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "pc-hearings"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors="Productivity Commission", language="en",
                           published=v.get("year"), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "cc-by-4.0", "url": v["url"], "type": v.get("type", ""),
                                  "inquiry": v.get("inquiry", ""), "commission": "Productivity Commission",
                                  "date": v.get("date", ""), "sensitive": bool(v.get("sensitive"))})  # fmt: skip


register_bulk(PcHearings())
