"""Northern Ireland Assembly Official Report, plenary sittings 1998 on (Open Government Licence v3).

The sittings are fetched and cleaned first (backend/scripts/fetch_ni_assembly.py, one `Speaker: words` line a turn); this reads
data/ni-assembly/volumes.json and the texts beside it.

    uv run thorp gather ni-assembly --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "ni-assembly"
PREFIX = "niassem-"
NAME = "Northern Ireland Assembly Official Report"
LICENCE = "ogl-3.0"


class NiAssembly:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # an official record of what was said: no single author, like Hansard

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "ni-assembly"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors=v.get("body") or "Northern Ireland Assembly Official Report",
                           language="en", published=int(v["year"]), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": LICENCE, "url": v["url"], "date": v["date"]})  # fmt: skip


register_bulk(NiAssembly())
