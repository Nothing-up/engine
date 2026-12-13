"""PM Transcripts: what Australian prime ministers said, 1940s to now (8 December 2026).

The Department of the Prime Minister and Cabinet's collection (pmtranscripts.pmc.gov.au): speeches, press conferences,
radio and TV interviews, doorstops and media releases. The site's copyright page: "This work is licensed under a
Creative Commons Attribution 4.0 International License" (Coat of Arms and photos excepted). Fetched by
backend/scripts/fetch_pm_transcripts.py into data/pm-transcripts/; the item type stays in `extra`.

    uv run thorp gather pm-transcripts --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "pm-transcripts"
PREFIX = "pmt-"
NAME = "PM Transcripts (Department of the Prime Minister and Cabinet)"


class PmTranscripts:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # the Commonwealth's record of what a Prime Minister said

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "pm-transcripts"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"] or f"PM transcript {v['id']}",
                           authors=v.get("prime_minister") or "Prime Minister of Australia", language="en",
                           published=v.get("year"), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "cc-by-4.0", "url": v["url"], "type": v.get("type", ""),
                                  "date": v.get("date", ""), "prime_minister": v.get("prime_minister", "")})  # fmt: skip


register_bulk(PmTranscripts())
