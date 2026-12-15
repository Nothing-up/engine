"""Pack many small records into Library volumes of about 4M characters (9 December 2026)

A gather pays about a second a document (one Postgres round trip after another), so a source of a million talk pages
or thirty thousand hearings would hold the intake lock for days. Packed into open_corpus.TARGET_CHARS volumes, records
in the order given, joined by open_corpus.SEP (the document boundary the trainer knows), the same source takes an hour.

`pack(records, ...)` takes (text, day) pairs, day an ISO date or a year as a string (or None), and yields BulkBooks
whose idents are prefix + a five-digit volume number, so offset and limit count volumes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from nothingup.corpus.sources.bulk import BulkBook, safe_id
from nothingup.corpus.sources.open_corpus import SEP, TARGET_CHARS


def pack(
    records: Iterable[tuple[str, str | None]],
    *,
    key: str,
    prefix: str,
    name: str,
    authors: str,
    origin: str,
    licence: str,
    offset: int = 0,
    limit: int | None = None,
    target: int = TARGET_CHARS,
) -> Iterator[BulkBook]:
    if limit is not None and limit <= 0:
        return
    n = seen = 0
    docs: list[str] = []
    chars = 0
    lo: str | None = None
    hi: str | None = None

    def volume() -> BulkBook:
        span = f" ({lo[:4]}–{hi[:4]})" if lo and hi else ""
        return BulkBook(
            ident=safe_id(f"{prefix}{n:05d}"),
            title=f"{name} · volume {n}{span}",
            authors=authors,
            language="en",
            published=int(hi[:4]) if hi else None,
            origin=origin,
            text=SEP.join(docs) + "\n",
            extra={"source": key, "licence": licence, "rows": len(docs), "first": lo, "last": hi},
        )

    for text, day in records:
        if not text or not text.strip():
            continue
        if day and day[:4].isdigit():  # 9 Dec: DOAB carries dates like "20-4..."; a volume's span takes real years only
            lo, hi = min(lo or day, day), max(hi or day, day)
        docs.append(text.strip())
        chars += len(text) + len(SEP)
        if chars < target:
            continue
        n += 1
        if n > offset:
            yield volume()
            seen += 1
            if limit is not None and seen >= limit:
                return
        docs, chars, lo, hi = [], 0, None, None
    if docs and (limit is None or seen < limit):
        n += 1
        if n > offset:
            yield volume()


def registered_ids(source: str) -> set[str]:
    """The document ids the Library already holds for a source (library.documents), so a source that started a
    document at a time can be packed from where it stopped without taking a record twice."""
    from sqlalchemy import text

    from nothingup.kernel import protocols as _protocols

    with _protocols.get_hook("store_mod")().session() as s:
        return {r[0] for r in s.execute(text("SELECT id FROM library.documents WHERE source = :s"), {"s": source})}
