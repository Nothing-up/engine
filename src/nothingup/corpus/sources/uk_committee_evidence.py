"""UK select committee oral evidence, 2010-2026: real questions and answers (Open Parliament Licence v3).

Oral evidence only, from the committees API (committees-api.parliament.uk); written evidence carries third-party copyright
and is never taken. Question numbers are left out of the text.

The sittings are fetched and cleaned first (backend/scripts/fetch_uk_committee_evidence.py, one `Speaker: words` line a turn); this reads
data/uk-committee-evidence/volumes.json and the texts beside it.

    uv run thorp gather uk-committee-evidence --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "uk-committee-evidence"
PREFIX = "ukce-"
NAME = "UK select committee oral evidence"
LICENCE = "open-parliament-licence-3.0"


class UkCommitteeEvidence:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # an official record of what was said: no single author, like Hansard

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "uk-committee-evidence"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors=v.get("committee") or "UK select committee oral evidence",
                           language="en", published=int(v["year"]), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": LICENCE, "url": v["url"], "date": v["date"], "committee": v.get("committee", ""), "hc": v.get("hc", "")})  # fmt: skip


register_bulk(UkCommitteeEvidence())
