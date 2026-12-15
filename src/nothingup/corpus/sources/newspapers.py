"""US public-domain newspapers: the Common Corpus copy of Chronicling America (1940–1963).

The source is `PleIAs/US-PD-Newspapers`, the newspaper subset of Common Corpus: 21.3 million
pages, 1690–1963, 98.7 billion words, CC0/public domain. The full set is 409 GB of parquet across
2,657 batch files; a training shelf only needs the 1940–1963 slice, so this adapter reads each
file's parquet footer (the `date` column's min/max) once, records a date index, and downloads only
the files that overlap the years asked for.

Pages are grouped into volumes by year, about a million characters each, so the library registers
a few hundred volumes rather than 21 million pages. Every page keeps its date and its OCR file
name as a heading; the source's own text is kept as the record and cleaned when read.

    uv run thorp gather us-pd-news --set modern --limit 100
"""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "us-pd-news"
REPO = "PleIAs/US-PD-Newspapers"
PREFIX = "usnews-"
URL = "https://huggingface.co/datasets/PleIAs/US-PD-Newspapers"
INDEX = "usnews-index.json"
FROM_YEAR, TO_YEAR = 1940, 1963
TARGET_CHARS = 1_000_000  # about 200,000 words, 50–60 pages a volume
MIN_WORDS = 80  # an advertisement or a masthead is not a page
_INDEX_LOCK = threading.Lock()


# ---------------------------------------------------------------- the date index


class _RangeFile(io.RawIOBase):
    """A read-only seekable view of a remote file over HTTP Range requests (a parquet footer only)."""

    def __init__(self, url: str):
        import httpx

        self.url = url
        r = httpx.get(url, headers={"Range": "bytes=0-0"}, timeout=60, follow_redirects=True)
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        self.size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", 0))
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        import httpx

        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0:
            return b""
        end = min(self.size, self.pos + n) - 1
        r = httpx.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60, follow_redirects=True)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _resolve(file: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/main/{file}"


def _meta(file: str) -> dict:
    import pyarrow.parquet as pq

    try:
        pf = pq.ParquetFile(_RangeFile(_resolve(file)))
        lo: str | None = None
        hi: str | None = None
        for i in range(pf.metadata.num_row_groups):
            rg = pf.metadata.row_group(i)
            for j in range(rg.num_columns):
                c = rg.column(j)
                if c.path_in_schema == "date" and c.statistics:
                    cmin, cmax = str(c.statistics.min), str(c.statistics.max)
                    lo = cmin if lo is None else min(lo, cmin)
                    hi = cmax if hi is None else max(hi, cmax)
        if lo is not None and hi is not None:
            return {"file": file, "rows": pf.metadata.num_rows, "min": lo, "max": hi}
    except Exception as e:  # noqa: BLE001  (one bad file must not stop the index)
        return {"file": file, "error": str(e)[:120]}
    return {"file": file, "error": "no date statistics"}


def index_path() -> Path:
    return paths.catalogue_dir() / INDEX


def ensure_index() -> list[dict]:
    """The batch files' date ranges, built once from the parquet footers (parallel range reads)."""
    p = index_path()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001  (a truncated index is rebuilt)
            pass
    with _INDEX_LOCK:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                pass
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from huggingface_hub import HfApi

        from nothingup.corpus.sources.base import atomic_write_text

        files = [
            f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")
        ]
        out: list[dict] = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_meta, f) for f in files]
            for fut in as_completed(futs):
                res = fut.result()
                # Never permanently cache transient network/429 failures in the index
                if not res.get("error"):
                    out.append(res)
        out.sort(key=lambda x: x.get("min") or "")
        atomic_write_text(p, json.dumps(out, indent=0))
        return out


def files_for(from_year: int = FROM_YEAR, to_year: int = TO_YEAR) -> list[str]:
    lo_y, hi_y = str(from_year), str(to_year)
    return [
        r["file"]
        for r in ensure_index()
        if r.get("min") and r.get("max") and str(r["min"])[:4] <= hi_y and str(r["max"])[:4] >= lo_y
    ]


# ---------------------------------------------------------------- the pages


def _year(date: str | None) -> int | None:
    d = str(date or "")
    return int(d[:4]) if len(d) >= 4 and d[:4].isdigit() else None


def _row_text(row: dict) -> str:
    title = f"{row.get('date') or 'undated'} · {row.get('file_name') or row.get('id') or ''}"
    return f"== {title} ==\n\n{(row.get('text') or '').strip()}"


def _volumes(
    files: list[str], *, from_year: int, to_year: int, limit: int | None = None, offset: int = 0
) -> Iterator[BulkBook]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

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
            title=f"US public-domain newspapers · {year} · volume {n}",
            authors="Chronicling America",
            language="en",
            published=year,
            origin=URL,
            text="\n\n".join(chunks),
            extra={"pages": counts.pop(year, 0), "chars": sizes.pop(year, 0)},
        )

    seen = yielded = 0
    for file in files:
        if limit is not None and yielded >= limit:
            return
        local = Path(file)
        if not local.exists():
            local = Path(
                hf_hub_download(REPO, file, repo_type="dataset", local_dir=str(paths.data_dir() / "newspapers"))
            )
        table = pq.read_table(
            local, columns=["id", "date", "edition", "page", "file_name", "word_count", "text"]
        )
        for row in table.to_pylist():
            year = _year(row.get("date"))
            if year is None or not from_year <= year <= to_year:
                continue
            if (row.get("word_count") or 0) < MIN_WORDS or not (row.get("text") or "").strip():
                continue
            chunk = _row_text(row)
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


class USPublicDomainNewspapers:
    key = KEY
    prefix = PREFIX
    name = "US public-domain newspapers"
    # The modern set's licence/rights basis stands in for the death rule; the pages are CC0.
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
            idx = {r["file"]: r for r in ensure_index() if r.get("min")}
            files = sorted(
                Path(path).glob("*.parquet"),
                key=lambda f: idx.get(f.name, {}).get("min") or "9999",
            )
        else:
            files = files_for(from_year, to_year)
        if not files:
            return
        yield from _volumes(
            [str(f) for f in files], from_year=from_year, to_year=to_year, limit=limit, offset=offset
        )


register_bulk(USPublicDomainNewspapers())
