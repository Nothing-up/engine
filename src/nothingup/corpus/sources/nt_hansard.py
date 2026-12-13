"""NT Legislative Assembly Hansard: Debates of the Parliamentary Record, 1974 to now (8 December 2026).

Territory Stories (Library & Archives NT) gives each sitting day's Debates with the rights "Attribution International 4.0
(CC BY 4.0)", copyright owner the Legislative Assembly of the Northern Territory. Fetched through the site's
/api/full_record and /api/content (the PDFs and search are barred by its robots.txt) by backend/scripts/fetch_nt_hansard.py
into data/nt-hansard/ (volumes.json, text/<id>.txt): the debate turns, one "SPEAKER: words" a line.

    uv run thorp gather nt-hansard --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "nt-hansard"
PREFIX = "nth-"
NAME = "Northern Territory Legislative Assembly debates (Parliamentary Record)"


class NtHansard:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # Hansard: the Assembly's record, many speakers

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "nt-hansard"
        by_id = {}  # the fetch runs in two parts (volumes_a.json, volumes_b.json); volumes.json when merged
        for vp in sorted(root.glob("volumes*.json")):
            for v in json.loads(vp.read_text(encoding="utf-8")):
                by_id[v["id"]] = v
        vols = sorted(by_id.values(), key=lambda v: (v["date"], v["id"]))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors="Legislative Assembly of the Northern Territory",
                           language="en", published=v.get("year"), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "cc-by-4.0", "url": v["url"], "type": v.get("type", ""),
                                  "assembly": v.get("assembly", ""), "date": v.get("date", "")})  # fmt: skip


register_bulk(NtHansard())
