"""UK Hansard from Common Pile (common-pile/uk_hansard_filtered), the spoken record only (8 December).

The dataset is ParlParse's Hansard under the Open Parliament Licence, 47,909 documents, 9.6 GB, and it mixes in what a
Conversation wing must not have. Each record's `source` field tells them apart (surveyed over all four shards):

  kept     uk-hansard-commons-debates, uk-hansard-lords-debates, uk-hansard-standing-committees,
           uk-hansard-london-mayors-questions
  dropped  uk-hansard-senedd-en                      Welsh Senedd (not commercial-safe)
           uk-hansard-*written-answers, uk-hansard-*written-ministerial-statements,
           uk-hansard-scottish-parliament-written-answers      written, not spoken
           uk-hansard-scottish-parliament            its own collection (scottish-parliament), whose licence awaits a legal read
           uk-hansard-northern-ireland-assembly      its own collection (ni-assembly)
The record ids say the same (senedd*, *wrans*, *wms*/ministerial*, answers*, spwa*, sp*, ni*), but `source` is the test.

Text is already `Speaker: words` a line, headed by the topic lines.

    uv run thorp gather common-pile-uk-hansard --set modern --allow-unsigned
"""

from __future__ import annotations

import gzip
import json
import re

from nothingup.corpus.sources.bulk import (
    BulkBook,
    CommonPile,
    _text,
    hf_download,
    hf_files,
    register_bulk,
    safe_id,
    year_of,
)
from nothingup.corpus.sources.packing import pack, registered_ids

KEEP = {
    "uk-hansard-commons-debates": "House of Commons debates",
    "uk-hansard-lords-debates": "House of Lords debates",
    "uk-hansard-standing-committees": "Commons Public Bill Committee",
    "uk-hansard-london-mayors-questions": "Mayor's Question Time (London Assembly)",
}
LICENCE = "open-parliament-licence-3.0"


class UkHansard(CommonPile):
    unsigned = True

    def __init__(self):
        super().__init__(
            "common-pile-uk-hansard",
            "Common Pile: UK Hansard (spoken)",
            "common-pile/uk_hansard_filtered",
            "uk_hansard-*.json.gz",
            "ukh-",
        )

    def book(self, row: dict) -> BulkBook | None:
        label = KEEP.get(row.get("source") or "")
        text = _text(row.get("text"))
        if label is None or not text.strip():
            return None
        md = row.get("metadata") or {}
        ident = str(row.get("id"))
        m = re.search(r"(\d{4}-\d\d-\d\d)", ident)
        year = year_of(md.get("year")) or (int(m.group(1)[:4]) if m else None)
        return BulkBook(
            ident=safe_id(ident), title=f"{label}, {m.group(1) if m else year}", authors=label, language="en",
            published=year, origin="https://hansard.parliament.uk/", text=text,
            extra={"source": row.get("source"), "licence": LICENCE},
        )  # fmt: skip


    def records(self):
        """The kept records the Library does not hold yet, as (text, day): 2,723 days went in a document each on
        9 December before this source was packed, and stay as they are."""
        held = registered_ids(self.key)
        for file in hf_files(self.repo, self.pattern):
            with gzip.open(hf_download(self.repo, file), "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        b = self.book(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                    if b is None or b.ident in held or f"{self.prefix}{b.ident}" in held:
                        continue
                    day = b.title.rsplit(", ", 1)[-1]
                    yield f"{b.title}\n\n{b.text}", (day if day[:2] in ("17", "18", "19", "20") else None)

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        """Packed ~4M-character volumes: some 45,000 days a document is the better part of a day of the intake lock."""
        yield from pack(self.records(), key=self.key, prefix=f"{self.prefix}vol-", name=self.name,
                        authors="Parliament of the United Kingdom", origin="https://hansard.parliament.uk/",
                        licence=LICENCE, offset=offset, limit=limit)  # fmt: skip


register_bulk(UkHansard())
