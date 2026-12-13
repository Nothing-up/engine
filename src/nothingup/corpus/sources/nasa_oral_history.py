"""NASA Johnson Space Center Oral History Project interviews (8 December 2026).

Interview transcripts with managers, engineers, flight controllers and astronauts, an interview a book, one turn a line
(`SPEAKER: words`; the interviewer and the interviewee). The authors are the interviewees. Rights are unconfirmed: the
NASA index page carries no copyright or release statement (only a note that the transcripts are lightly edited and the
opinions are not NASA's), so each is marked "pending-legal-read"; the note is kept in volumes.json as rights_note.

Fetched and cleaned first (backend/scripts/fetch_nasa_oral_history.py, which reads the PDFs with pypdf); this reads
data/nasa-oral-history/volumes.json and the texts beside it.

    uv run thorp gather nasa-oral-history --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "nasa-oral-history"
PREFIX = "nasa-"
NAME = "NASA JSC Oral History Project"


class NasaOralHistory:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = False  # each interview is by a named person

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        root = paths.data_dir() / "nasa-oral-history"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for i, v in enumerate(vols[offset:]):
            if limit is not None and i >= limit:
                return
            text = (root / "text" / f"{v['id']}.txt").read_text(encoding="utf-8")
            yield BulkBook(ident=safe_id(v["id"]), title=v["title"], authors=v["interviewee"], language="en",
                           published=int(v["year"]), origin=v["url"], text=text,
                           extra={"source": KEY, "licence": "pending-legal-read", "url": v["url"],
                                  "rights_note": v.get("rights_note", "")})  # fmt: skip


register_bulk(NasaOralHistory())
