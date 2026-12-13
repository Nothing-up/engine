"""Houses of the Oireachtas debates: Dail, Seanad and committees, 1919 to now, English only (8 December)

The Conversation wing wants real human debate and question-and-answer; this is Ireland's parliament. Official reports
as Akoma Ntoso XML from the Oireachtas open data API, under the Oireachtas (Open Data) PSI Licence, which incorporates
the Creative Commons Attribution 4.0 International License (https://www.oireachtas.ie/en/open-data/license/); commercial
use is allowed with attribution. Irish-language paragraphs are dropped when fetched.

Fetched first (backend/scripts/fetch_oireachtas.py): data/oireachtas/volumes.json and text/<id>.txt, one sitting a file,
one speaker turn a line. This reads them.

    uv run thorp gather oireachtas --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import register_bulk
from nothingup.corpus.sources.packing import pack
from nothingup.kernel import paths

KEY = "oireachtas"
PREFIX = "oir-"
NAME = "Houses of the Oireachtas debates (Dail, Seanad, committees)"
LICENCE = "cc-by-4.0"


_EN = frozenset("the and of to that is in it for be this was have has not with on are as by we i you he they why what".split())
_GA = frozenset("agus na bhí atá tá níl ag ní seo sin acht ach chun sé sí mé leis aige dtí gur nach sa san é í ó ná mbeidh".split())


def irish(line: str) -> bool:
    """A turn in Irish the fetcher's detector let through (the 1919-1920s reports spell Irish the old way)."""
    words = [w.strip(".,;:!?\"'()").lower() for w in line.split(":", 1)[-1].split()]
    if len(words) < 6:
        return False
    en = sum(w in _EN for w in words) / len(words)
    ga = sum(w in _GA for w in words) / len(words)
    fada = sum(ch in "áéíóúÁÉÍÓÚ" for ch in line) / max(1, len(words))
    return en < 0.08 and (ga > 0.12 or fada > 0.3)


class Oireachtas:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # an official report of many speakers, like Hansard

    def records(self):
        root = paths.data_dir() / "oireachtas"
        vols = json.loads((root / "volumes.json").read_text(encoding="utf-8"))
        for v in sorted(vols, key=lambda v: (v["date"], v["id"])):
            f = root / "text" / f"{v['id']}.txt"
            if not f.exists():
                continue
            lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if not irish(ln)]
            if lines:
                yield v["title"] + "\n\n" + "\n".join(lines), v["date"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        """Packed volumes in date order: 26,600 sittings a document is seven hours of the intake lock."""
        yield from pack(self.records(), key=KEY, prefix=PREFIX, name=NAME, authors="Houses of the Oireachtas",
                        origin="https://www.oireachtas.ie/en/open-data/", licence=LICENCE,
                        offset=offset, limit=limit)  # fmt: skip


register_bulk(Oireachtas())
