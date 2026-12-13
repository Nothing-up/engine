"""English Wikipedia talk pages: threaded discussion, comments signed before 2023 (8 December 2026)

For the Conversation wing: real human discussion, a thread a heading, a comment a line `Username: text`. Text is CC BY-SA
4.0 (CC BY-SA 3.0 for the oldest), the editors credited by name in the text. Bots, templates, archive boxes and any comment
signed in 2023 or later (the chatbot years) are dropped; threads need two speakers and 300 characters.

The dump is streamed and cleaned first (backend/scripts/fetch_wikipedia_talk.py, JSONL shards of about 100 MB, a talk
page a line); this reads data/wikipedia-talk/*.jsonl, a page a book.

    uv run thorp gather wikipedia-talk --set modern --allow-unsigned
"""

from __future__ import annotations

import json

from nothingup.corpus.sources.bulk import register_bulk
from nothingup.corpus.sources.packing import pack
from nothingup.kernel import paths

KEY = "wikipedia-talk"
PREFIX = "wtalk-"
NAME = "English Wikipedia talk pages (comments before 2023)"
NAMESPACES = {1: "Talk", 3: "User talk", 4: "Wikipedia", 5: "Wikipedia talk"}


class WikipediaTalk:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # many comments each by its own editor: no single author, like Hansard

    def records(self):
        for shard in sorted((paths.data_dir() / "wikipedia-talk").glob("*.jsonl")):
            with shard.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    title = r["title"] if ":" in r["title"] else f"Talk:{r['title']}"
                    yield title + "\n\n" + "\n\n".join(r["threads"]), None

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        """Packed volumes, not a page a document: 1.46M pages at a second each would hold the lock for weeks."""
        yield from pack(self.records(), key=KEY, prefix=PREFIX, name=NAME, authors="Wikipedia editors",
                        origin="https://dumps.wikimedia.org/enwiki/20261201/", licence="cc-by-sa-4.0",
                        offset=offset, limit=limit)  # fmt: skip


register_bulk(WikipediaTalk())
