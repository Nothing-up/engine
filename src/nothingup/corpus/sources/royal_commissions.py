"""Three royal commissions' final reports: Australia's own findings on harm done in care (26 November)

Justin, 26 November: "can you get get more who she is and safety for 7m". The Safety wing is to know harm and evil
well enough to name them honestly; these are the Commonwealth's own findings on it, a volume a book: the Royal
Commission into Institutional Responses to Child Sexual Abuse (2017), the Royal Commission into Violence, Abuse,
Neglect and Exploitation of People with Disability (2023) and the Royal Commission into the Robodebt Scheme (2023).
Each site's copyright page gives all its material under CC BY 4.0, the Coat of Arms, the logo and third-party content
excepted. The survivors' own accounts (the child abuse commission's private-session narratives) are not taken.

The volumes are fetched and turned into text first (backend/scripts/fetch_royal_commissions.py, which reads the PDFs
with pypdf); this reads data/royal-commissions/volumes.json and the texts beside it.

    uv run thorp gather royal-commissions --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "royal-commissions"
PREFIX = "rc-"
NAME = "Royal commissions' final reports (Commonwealth of Australia)"


class RoyalCommissions:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # a commission's report: the Commonwealth's, no single author, like Hansard

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "royal-commissions"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=f"{v['commission']}: {v['title']}", authors=v["commission"],
                           language="en", published=int(v["year"]), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "CC BY 4.0", "url": v["url"]})  # fmt: skip


register_bulk(RoyalCommissions())
