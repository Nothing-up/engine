"""Scottish Parliament Official Report, chamber and committees, 1999 on (Scottish Parliament Copyright Licence).

The licence has a "party political purposes" clause, pending a legal read: extra.licence is "pending-legal-read".

The sittings are fetched and cleaned first (backend/scripts/fetch_scottish_parliament.py, one `Speaker: words` line a turn); this reads
data/scottish-parliament/volumes.json and the texts beside it.

    uv run thorp gather scottish-parliament --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import register_bulk
from nothingup.corpus.sources.packing import pack
from nothingup.kernel import paths

KEY = "scottish-parliament"
PREFIX = "scot-"
NAME = "Scottish Parliament Official Report"
LICENCE = "pending-legal-read"


class ScottishParliament:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # an official record of what was said: no single author, like Hansard

    def records(self):
        root = paths.data_dir() / "scottish-parliament"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for v in sorted(vols, key=lambda v: (v["date"], v["id"])):
            f = root / "text" / f"{v['id']}.txt"
            if f.exists():
                yield v["title"] + "\n\n" + f.read_text(encoding="utf-8"), v["date"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        """Packed volumes in date order: 14,300 meetings a document is four hours of the intake lock."""
        yield from pack(self.records(), key=KEY, prefix=PREFIX, name=NAME, authors="Scottish Parliament",
                        origin="https://www.theyworkforyou.com/sp/", licence=LICENCE, offset=offset, limit=limit)


register_bulk(ScottishParliament())
