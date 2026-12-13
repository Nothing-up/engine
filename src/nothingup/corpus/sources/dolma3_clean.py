"""Dolma 3's cool-down sets with the 37 industry tests' items taken out, a piece at a time (11 December 2026).

Decision 607 (Justin, 11 December: "Yes, include them"): Edith Cowan 70m Base B's cool-down, the last 16B of her
80B tokens, reads the best text we hold, Apache-written sets included, and every cool-down list passes the leak filter
against the 37 industry tests before it is sharded.

A Dolma 3 volume packs thousands of the dataset's rows, joined by `open_corpus.SEP` (an `<eos>`/`<bos>` pair), so a
volume nearly always shares a run with some test somewhere and dropping whole volumes would drop the set. This source
reads each parent volume already in the Library, drops the rows that share an 8-word run with any of the 37 tests'
items (`nothingup.eval.industry_runs`), and registers what is left as a volume of its own:

    dolma3-nemotron-qa-c37   from dolma3-nemotron-qa   ids d3nq-c37-<the parent's ident>
    dolma3-cranemath-c37     from dolma3-cranemath     ids d3cm-c37-...
    dolma3-wiki-rcqa-c37     from dolma3-wiki-rcqa     ids d3rc-c37-...
    dolma3-qwq-traces-c37    from dolma3-qwq-traces    ids d3qwq-c37-...
    dolma3-math-books-c37    from dolma3-math-books    ids d3mb-c37-...
    dolma3-cranecode-c37     from dolma3-cranecode     ids d3cc-c37-...

Each keeps its parent's licence, wing, publisher and writer. Parents are read in a fixed shuffled order (the SHA-1 of
the id), so `--limit N` takes the same N volumes every time and a second gather tops up from where the first stopped.
What each volume dropped is appended to `data/catalogue/dolma3-c37/<key>.jsonl`.

    uv run thorp gather dolma3-nemotron-qa-c37 --set modern --allow-unsigned --limit 3000
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources import dolma3
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.corpus.sources.open_corpus import SEP
from nothingup.kernel import paths

SUFFIX = "-c37"
PARENTS = (
    "dolma3-nemotron-qa",
    "dolma3-cranemath",
    "dolma3-wiki-rcqa",
    "dolma3-qwq-traces",
    "dolma3-math-books",
    "dolma3-cranecode",
)


def ledger_path(key: str) -> Path:
    return paths.data_dir() / "catalogue" / "dolma3-c37" / f"{key}.jsonl"


def _parent_ids(parent: str) -> list[str]:
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        ids = [r[0] for r in s.execute(text("select id from library.documents where source = :s"), {"s": parent})]
    return sorted(ids, key=lambda i: hashlib.sha1(i.encode("utf-8")).hexdigest())


class Dolma3Clean:
    unsigned = True

    def __init__(self, parent: dolma3.Dolma3):
        self.parent = parent
        self.key = parent.key + SUFFIX
        self.prefix = f"{parent.prefix}c37-"
        self.name = f"{parent.name}, 37 tests out"

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        """Scrubbed copies of the parent's volumes, in the fixed order. `limit` counts volumes, those already in the
        register included, so a gather with `--limit N` leaves N in all."""
        from nothingup.corpus.sources import load_text
        from nothingup.eval import industry_runs

        led = ledger_path(self.key)
        led.parent.mkdir(parents=True, exist_ok=True)
        seen = 0
        for i, pid in enumerate(_parent_ids(self.parent.key)):
            if i < offset:
                continue
            if limit is not None and seen >= limit:
                return
            ident = safe_id(pid.removeprefix(self.parent.prefix), limit=110)
            seen += 1
            if dolma3._in_register(f"{self.prefix}{ident}"):
                continue
            body = load_text(pid, "raw")
            rows = [r for r in body.rstrip("\n").split(SEP) if r.strip()]
            kept, dropped = industry_runs.scrub_rows(rows)
            with led.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"parent": pid, "rows": len(rows), "kept": len(kept), "dropped": dropped}) + "\n")
            if not kept:
                continue
            yield BulkBook(
                ident=ident,
                title=f"{self.name} · {ident}",
                authors="Allen Institute for AI (Dolma 3); the texts' own authors and writers",
                language="en",
                published=2025,
                origin=f"https://huggingface.co/datasets/{self.parent.repo}",
                text=SEP.join(kept) + "\n",
                extra={"source": self.key, "parent": pid, "rows": len(kept), "dropped": dropped},
            )


SOURCES = tuple(Dolma3Clean(p) for p in dolma3.SOURCES if p.key in PARENTS)

for _src in SOURCES:
    register_bulk(_src)
