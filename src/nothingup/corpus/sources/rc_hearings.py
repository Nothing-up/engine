"""Royal Commission hearing transcripts: Australian questioning as it is done (8 December 2026).

Hearing days of four commissions, each site's copyright page giving its material under CC BY 4.0 (Coat of Arms, logo
and third-party content excepted): Disability (Violence, Abuse, Neglect and Exploitation of People with Disability),
Defence and Veteran Suicide, Aged Care Quality and Safety, and the Banking, Superannuation and Financial Services
commission. Not the child abuse commission, and not Robodebt (robodebt-hearings has those). The sites are gone from the
live web; backend/scripts/fetch_rc_hearings.py reads them from the National Library's web archive into
data/rc-hearings/ (volumes.json, text/<id>.txt, licences.json with each commission's copyright-page quote). A day about
child abuse, suicide or self-harm in detail carries `sensitive: true` in `extra`.

    uv run thorp gather rc-hearings --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "rc-hearings"
PREFIX = "rch-"
NAME = "Royal Commission hearing transcripts (Commonwealth of Australia)"


class RcHearings:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # a commission's hearing record: the Commonwealth's, many speakers

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "rc-hearings"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors=v["commission"], language="en",
                           published=v.get("year"), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "cc-by-4.0", "url": v["url"], "type": v.get("type", ""),
                                  "commission": v["commission"], "date": v.get("date", ""),
                                  "sensitive": bool(v.get("sensitive"))})  # fmt: skip


register_bulk(RcHearings())
