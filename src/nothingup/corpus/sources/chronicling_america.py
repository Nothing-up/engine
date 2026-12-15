"""Chronicling America, issue by issue: the 1940–1963 newspaper shelf.

The Library of Congress's public-domain newspaper pages are the same material Common Corpus's
`PleIAs/US-PD-Newspapers` redistributes (1690–1963, CC0). This adapter reads the year-partitioned
issue-level parquet copy (`Tim-Pinecone/LOC-Chronicling-America`): every file is one issue, the path
carries its year, and the text is the OCR reading order. That makes the 1940–1963 slice a direct
selection instead of a 409 GB scan.

Issues are grouped into volumes by year, about a million characters each; each issue keeps its
newspaper title and date as a heading. The source's text is the record; cleaning happens when read.

    uv run thorp gather chronicling-america --set modern --limit 100
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "chronicling-america"
REPO = "Tim-Pinecone/LOC-Chronicling-America"
PREFIX = "chronam-"
URL = "https://www.loc.gov/collections/chronicling-america/"
FROM_YEAR, TO_YEAR = 1940, 1963
TARGET_CHARS = 1_000_000  # about 200,000 words, a few dozen issues a volume
MIN_ISSUE_CHARS = 500
_YEAR = re.compile(r"(?:^|/)newspapers/[^/]+/[^/]+/(\d{4})/[^/]+\.parquet$")
_FLAT_YEAR = re.compile(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)")


def _year_from_path(file: str) -> int:
    m = _YEAR.search(file) or _FLAT_YEAR.search(Path(file).name)
    return int(m.group(1)) if m else 0


def _files(from_year: int, to_year: int) -> list[str]:
    from nothingup.corpus.sources.bulk import hf_files

    out = []
    for f in hf_files(REPO, "*.parquet"):
        y = _year_from_path(f)
        if from_year <= y <= to_year:
            out.append(f)
    return sorted(out)


def _issue_text(table, year: int) -> list[tuple[int, str, str]]:
    """(year, date, heading) + the issue's pages joined in sequence order, one record an issue."""
    rows = table.to_pylist()
    if not rows:
        return []
    rows.sort(key=lambda r: (str(r.get("date") or ""), int(r.get("sequence") or 0) if str(r.get("sequence") or "").isdigit() else 0))
    first = rows[0]
    title = str(first.get("newspaper_title") or first.get("title") or "newspaper").strip()
    date = str(first.get("date") or "")
    pages = [str(r.get("text") or "").strip() for r in rows if (r.get("text") or "").strip()]
    text = "\n\n".join(pages).strip()
    if len(text) < MIN_ISSUE_CHARS:
        return []
    return [(year, date, f"== {title} · {date} ==\n\n{text}")]


def _volumes(
    files: list[str], *, from_year: int, to_year: int, limit: int | None = None, offset: int = 0
) -> Iterator[BulkBook]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if limit is not None and limit <= 0:
        return
    buffers: dict[int, list[str]] = {}
    sizes: dict[int, int] = {}
    counts: dict[int, int] = {}
    numbers: dict[int, int] = {}

    def take(year: int) -> BulkBook | None:
        chunks = buffers.pop(year, [])
        if not chunks:
            return None
        numbers[year] = numbers.get(year, 0) + 1
        n = numbers[year]
        return BulkBook(
            ident=safe_id(f"{year}-{n:03d}"),
            title=f"Chronicling America · {year} · volume {n}",
            authors="Chronicling America",
            language="en",
            published=year,
            origin=URL,
            text="\n\n".join(chunks),
            extra={"issues": counts.pop(year, 0), "chars": sizes.pop(year, 0)},
        )

    seen = yielded = 0
    for file in files:
        if limit is not None and yielded >= limit:
            return
        local = Path(file)
        year = _year_from_path(file)
        if not local.exists():
            if not from_year <= year <= to_year:
                continue
            try:
                local = Path(
                    hf_hub_download(REPO, file, repo_type="dataset",
                                    local_dir=str(paths.data_dir() / "newspapers" / "chronicling"))
                )
            except Exception:  # noqa: BLE001
                continue
        elif year and not from_year <= year <= to_year:
            continue
        try:
            pf = pq.ParquetFile(local)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in ("text", "title", "newspaper_title", "date", "sequence") if c in avail]
            if "text" not in cols:
                continue
            table = pf.read(columns=cols)
        except Exception:  # noqa: BLE001
            continue
        if not year and table.num_rows and "date" in table.column_names:
            d0 = str(table["date"][0].as_py() or "")
            if len(d0) >= 4 and d0[:4].isdigit():
                year = int(d0[:4])
        if not from_year <= year <= to_year:
            continue
        for _year, _date, chunk in _issue_text(table, year):
            buffers.setdefault(year, []).append(chunk)
            sizes[year] = sizes.get(year, 0) + len(chunk) + 2
            counts[year] = counts.get(year, 0) + 1
            if sizes[year] < TARGET_CHARS:
                continue
            vol = take(year)
            if vol is None:
                continue
            if seen < offset:
                seen += 1
                continue
            yield vol
            yielded += 1
            if limit is not None and yielded >= limit:
                return
    for year in sorted(buffers):
        vol = take(year)
        if vol is None:
            continue
        if seen < offset:
            seen += 1
            continue
        yield vol
        yielded += 1
        if limit is not None and yielded >= limit:
            return


class ChroniclingAmerica:
    key = KEY
    prefix = PREFIX
    name = "Chronicling America newspapers"
    # The 1940–1963 pages are public domain; the modern set's rights basis stands in for the death rule.
    unsigned = False

    def books(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        path: str = "",
        from_year: int = FROM_YEAR,
        to_year: int = TO_YEAR,
        **_,
    ):
        if path:
            p = Path(path)
            files = [str(p)] if p.is_file() else [str(x) for x in sorted(p.glob("*.parquet"))]
        else:
            files = _files(from_year, to_year)
        if not files:
            return
        yield from _volumes(files, from_year=from_year, to_year=to_year, limit=limit, offset=offset)


register_bulk(ChroniclingAmerica())
