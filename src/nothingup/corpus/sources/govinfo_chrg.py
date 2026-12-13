"""US congressional hearing transcripts (GovInfo CHRG): real question-and-answer conversation (8 December 2026)

A US federal government work, public domain (17 USC 105). The fetcher (backend/scripts/fetch_chrg.py) keeps only the
spoken record, one turn per line as "Speaker: words"; prepared statements, inserted material, appendices, rosters
and tables are cut. This reads data/govinfo-chrg/volumes.jsonl and the texts beside it. Hearings on child sexual
abuse or exploitation (marked sensitive by the fetcher) are left out. Packed into ~4M-character volumes (packing.py).

    uv run thorp gather govinfo-chrg --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import register_bulk
from nothingup.corpus.sources.packing import pack
from nothingup.kernel import paths

KEY = "govinfo-chrg"
PREFIX = "chrg-"
NAME = "US congressional hearings (GovInfo CHRG, public domain)"


def day(v: dict) -> str | None:
    d = str(v.get("date") or v.get("year") or "")
    return d if d[:2] in ("19", "20") else None  # a few records carry a year like 1001


class GovinfoChrg:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # a hearing record: many speakers, no single author

    def records(self):
        root = paths.data_dir() / "govinfo-chrg"
        rows = [json.loads(line) for line in open(root / "volumes.jsonl", encoding="utf-8") if line.strip()]
        rows.sort(key=lambda v: (day(v) or "", v["id"]))
        for v in rows:
            f = root / "text" / f"{v['id']}.txt"
            if v.get("sensitive") or not f.exists():  # child sexual abuse or exploitation hearings stay out
                continue
            committee = v.get("committee") or "Congress"
            title = f"{committee}: {v.get('hearing_title') or v.get('title')} ({v.get('year')})"
            yield title + "\n\n" + f.read_text(encoding="utf-8"), day(v)

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        """Packed volumes in year order, sensitive hearings left out: 33,000 hearings a document is nine hours."""
        yield from pack(self.records(), key=KEY, prefix=PREFIX, name=NAME, authors="United States Congress",
                        origin="https://www.govinfo.gov/app/collection/chrg", licence="public-domain-us-gov",
                        offset=offset, limit=limit)  # fmt: skip


register_bulk(GovinfoChrg())
