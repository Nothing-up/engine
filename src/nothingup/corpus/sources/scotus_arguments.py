"""US Supreme Court oral argument transcripts, from supremecourt.gov only (8 December 2026).

Every transcript the Court's own site carries, terms 1968 on: the justices and the advocates talking, one turn a line
(`SPEAKER: words`). Never from Oyez or ConvoKit, which are non-commercial. The licence is not confirmed: the transcripts are
made by the Court's reporting contractors, carry no copyright notice and are probably public domain, so each is marked
"pending-legal-read" until a legal read.

Fetched and cleaned first (backend/scripts/fetch_scotus_arguments.py, which reads the PDFs with pypdf); this reads
data/scotus-arguments/volumes.json and the texts beside it.

    uv run thorp gather scotus-arguments --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import register_bulk
from nothingup.corpus.sources.packing import pack
from nothingup.kernel import paths

MIN_ENGLISH_SHARE = 0.36  # the 1968-1975 scans OCR badly: below this share of common words a transcript is left out

KEY = "scotus-arguments"
PREFIX = "scotus-"
NAME = "US Supreme Court oral argument transcripts (supremecourt.gov)"


class ScotusArguments:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # an argument in court: the justices and counsel, no single author

    def records(self):
        root = paths.data_dir() / "scotus-arguments"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        vols = [v for v in vols if v.get("english_share", 1.0) >= MIN_ENGLISH_SHARE]
        for v in sorted(vols, key=lambda v: (int(v["year"]), v["id"])):
            f = root / "text" / f"{v['id']}.txt"
            if f.exists():
                yield v["title"] + "\n\n" + f.read_text(encoding="utf-8"), str(v["year"])

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        """Packed volumes in term order: about 5,900 arguments a document is nearly two hours of the intake lock."""
        yield from pack(self.records(), key=KEY, prefix=PREFIX, name=NAME, authors="Supreme Court of the United States",
                        origin="https://www.supremecourt.gov/oral_arguments/", licence="pending-legal-read",
                        offset=offset, limit=limit)  # fmt: skip


register_bulk(ScotusArguments())
