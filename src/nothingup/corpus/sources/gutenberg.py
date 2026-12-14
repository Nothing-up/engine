"""Project Gutenberg: catalogue, resolution of list rows to ids, polite cached fetching, stripping."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from nothingup.corpus import manifest
from nothingup.kernel import paths

CATALOGUE_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"

# a resolution or list field can be a whole title or a cleaned passage: the default 131,072-byte cap
# stopped a voyage at prepare (9 November, the v0.1.1 arm)
csv.field_size_limit(min(sys.maxsize, 10**8))
TEXT_URLS = [
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    # the Literary Archive Foundation's own mirror, the same files (21 November: www.gutenberg.org answered 503 to
    # every request for an afternoon while gutenberg.pglaf.org served them; Gutenberg asks robots to use mirrors)
    "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt",
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
]
CONTACT = os.environ.get("NOTHINGUP_CONTACT", "contact via the thorp repository owner")
USER_AGENT = f"thorp-harness/0.1 (small-LM research on public-domain books; {CONTACT})"
REQUEST_INTERVAL_S = 2.0
SOURCE = "gutenberg"

_last_request = 0.0
_throttle_lock = threading.Lock()


# ---------------------------------------------------------------- lists


@dataclass
class ListRow:
    title: str
    author: str
    language: str
    family: str
    text: str


def read_list(path: str | Path) -> list[ListRow]:
    with open(paths.resolve(path), newline="", encoding="utf-8") as f:
        # extra columns (a list's own notes, such as `work`) are ignored; missing ones are blank
        keys = ListRow.__dataclass_fields__
        return [ListRow(**{k: (r.get(k) or "").strip() for k in keys}) for r in csv.DictReader(f)]


def set_for_list(path: str | Path) -> str:
    stem = Path(path).stem
    return "hole-card" if "hole" in stem else "truth" if "truth" in stem else "recipe"


def book_id(gutenberg_id: int) -> str:
    return f"pg{gutenberg_id}"


# ---------------------------------------------------------------- catalogue


def _get(url: str) -> httpx.Response:
    """GET with a project User-Agent, one request every two seconds, three retries on 5xx."""
    global _last_request
    for attempt in range(4):
        with _throttle_lock:
            wait = REQUEST_INTERVAL_S - (time.monotonic() - _last_request)
            if wait > 0:
                time.sleep(wait)
            _last_request = time.monotonic()
        try:
            r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)
        except httpx.TransportError:
            if attempt == 3:
                raise
            continue
        if r.status_code < 500 or attempt == 3:
            return r
    return r


def catalogue_path() -> Path:
    return paths.catalogue_dir() / "pg_catalog.csv"


def ensure_catalogue() -> Path:
    p = catalogue_path()
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        r = _get(CATALOGUE_URL)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


_catalogue_cache: list[dict] | None = None


def catalogue() -> list[dict]:
    global _catalogue_cache
    if _catalogue_cache is None:
        with open(ensure_catalogue(), newline="", encoding="utf-8") as f:
            _catalogue_cache = list(csv.DictReader(f))
    return _catalogue_cache


# ---------------------------------------------------------------- resolution

_texts_cache: list[tuple[dict, str, list[str]]] | None = None


def _texts() -> list[tuple[dict, str, list[str]]]:
    """The catalogue's Text rows with their normalised titles and languages, computed once per
    process (resolving a 1,000-book list re-normalised every title per row: minutes, now seconds)."""
    global _texts_cache
    if _texts_cache is None:
        _texts_cache = [
            (c, norm(c["Title"]), [x.strip() for x in c["Language"].split(";")])
            for c in catalogue()
            if c["Type"] == "Text"
        ]
    return _texts_cache


def norm(s: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace. CJK passes through."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s.lower())
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def surname(author: str) -> str:
    parts = norm(author).split()
    return parts[-1] if parts else ""


@dataclass
class Resolution:
    row: ListRow
    candidates: list[tuple[int, str, str]] = field(default_factory=list)  # (id, title, authors)
    chosen: int | None = None
    how: str = ""


def load_overrides() -> dict[tuple[str, str], int]:
    p = paths.resolve("lists/overrides.csv")
    if not p.exists():
        return {}
    # the first entry for a (title, author) wins: overrides are appended as lists are drawn, and a
    # later draw that meets an earlier title must never move a list that has already been trained on
    # (2026-11-07: the second pool draft re-pointed pool-400 rows at other editions this way)
    out: dict[tuple[str, str], int] = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("gutenberg_id", "").strip():
                out.setdefault(
                    (r["title"].strip(), (r.get("author") or "").strip()), int(r["gutenberg_id"])
                )
    return out


def resolve(row: ListRow, overrides: dict | None = None) -> Resolution:
    overrides = load_overrides() if overrides is None else overrides
    res = Resolution(row)
    want = norm(row.title)
    sur = surname(row.author)
    for c, title_norm, langs in _texts():
        if row.language not in langs:
            continue
        if want and want in title_norm:
            res.candidates.append((int(c["Text#"]), c["Title"].replace("\n", " "), c["Authors"]))
    res.candidates.sort()
    key = (row.title, row.author)
    if key in overrides:
        res.chosen, res.how = overrides[key], "override"
        return res
    if not res.candidates:
        res.how = "unresolved"
        return res
    by_author = [c for c in res.candidates if sur and sur in norm(c[2])]
    pick = by_author or res.candidates
    res.chosen = pick[0][0]
    res.how = "title+author" if by_author else "title only"
    return res


_RESOLVED_LISTS: dict[str, tuple[tuple[int, int], list[Resolution]]] = {}


def resolve_list(path: str | Path) -> list[Resolution]:
    """Resolve a list once per version of it: the store lists are large, and the governance audit
    resolves the same two lists over and over (10 November: /api/governance spent 3.2 s here). Cached
    on the list's and the overrides' mtimes, so editing either one re-resolves."""
    p = paths.resolve(path)
    ov = paths.resolve("lists/overrides.csv")
    key = (
        p.stat().st_mtime_ns if p.exists() else 0,
        ov.stat().st_mtime_ns if ov.exists() else 0,
    )
    hit = _RESOLVED_LISTS.get(str(p))
    if hit is not None and hit[0] == key:
        return hit[1]
    overrides = load_overrides()
    out = [resolve(r, overrides) for r in read_list(path)]
    _RESOLVED_LISTS[str(p)] = (key, out)
    return out


_RESOLUTION_FIELDS = [
    "list",
    "title",
    "author",
    "language",
    "chosen",
    "how",
    "n_candidates",
    "candidates",
]


def _kept_resolution_rows(out: Path, list_name: str) -> list[dict]:
    """Every row of `data/resolution.csv` but this list's, skipping a torn one.

    The file is read with `errors="replace"`: a build before the lock (11 November) could tear a row
    mid-write when two lanes fetched a list in the same minute, and one bad byte used to take the whole
    file — and therefore every voyage that reads a `refuse` list — down with a UnicodeDecodeError."""
    if not out.exists():
        return []
    keep = []
    with open(out, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if not r or None in r or any(r.get(k) is None for k in _RESOLUTION_FIELDS):
                continue  # a torn row: too few fields, extra fields, or fields merged across two lines
            if r["list"] == list_name:
                continue
            keep.append(r)
    return keep


def write_resolution_csv(list_path: str | Path, resolutions: list[Resolution]) -> Path:
    """data/resolution.csv holds every list fetched so far; rows for this list are replaced.

    The whole read-replace-write runs under an exclusive lock and the file is replaced atomically:
    two lanes (the Mac and a Vast seat) fetch lists at the same time, and until 11 November they could
    interleave two writers into one file, tearing rows across each other."""
    import fcntl
    import os
    import tempfile

    out = paths.data_dir() / "resolution.csv"
    list_name = str(list_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            keep = _kept_resolution_rows(out, list_name)
            rows = keep + [
                {
                    "list": list_name,
                    "title": r.row.title,
                    "author": r.row.author,
                    "language": r.row.language,
                    "chosen": r.chosen or "",
                    "how": r.how,
                    "n_candidates": len(r.candidates),
                    "candidates": " | ".join(f"{i}: {t} / {a}" for i, t, a in r.candidates[:25]),
                }
                for r in resolutions
            ]
            fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=".resolution-", suffix=".csv")
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=_RESOLUTION_FIELDS)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, out)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    unresolved = [r for r in resolutions if r.chosen is None]
    if unresolved:
        up = paths.data_dir() / "unresolved.csv"
        with open(up, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for r in unresolved:
                w.writerow([list_name, r.row.title, r.row.author, r.row.language])
    return out


# ---------------------------------------------------------------- fetch and strip


def raw_path(gid: int) -> Path:
    return paths.texts_dir(SOURCE) / f"{gid}.txt"


def fetch(gid: int) -> Path:
    """Fetch the plain text for a Gutenberg id, once. Never re-fetches a cached file."""
    p = raw_path(gid)
    if p.exists() and p.stat().st_size > 0:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for tmpl in TEXT_URLS:
        r = _get(tmpl.format(id=gid))
        if r.status_code == 200 and r.content:
            p.write_bytes(r.content)
            return p
        last = r.status_code
    raise RuntimeError(f"could not fetch Gutenberg {gid} (last status {last})")


_START = re.compile(r"^\*\*\*\s*START OF", re.IGNORECASE)
_END = re.compile(r"^\*\*\*\s*END OF", re.IGNORECASE)
_LICENCE = re.compile(
    r"^\s*(end of (the )?project gutenberg|\*\*\* ?end of|start: full license"
    r"|the full project gutenberg license)",
    re.IGNORECASE,
)


def strip(raw: str) -> str:
    """Keep the text between the START and END markers; drop a surviving licence block."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if _START.match(ln)), None)
    end = next((i for i, ln in enumerate(lines) if _END.match(ln)), None)
    if start is not None:
        lines = lines[start + 1 :]
        if end is not None:
            end -= start + 1
    if end is not None and end >= 0:
        lines = lines[:end]
    else:
        cut = next((i for i, ln in enumerate(lines) if _LICENCE.match(ln)), None)
        if cut is not None:
            lines = lines[:cut]
    return "\n".join(lines).strip("\n") + "\n"


def text(gid: int) -> str:
    raw = raw_path(gid).read_bytes().decode("utf-8", errors="replace")
    return strip(raw)


def fetch_and_register(res: Resolution, set_name: str, observe: bool = True) -> manifest.Book:
    """Fetch, strip and register one resolved row. A book new to the library is observed by acquisition's
    S1 (thorp/acquisition.py: logged with the verdict its gate would give, never refused), unless an intake,
    which has already passed it through the gate, registers it (observe=False)."""
    assert res.chosen is not None
    gid = res.chosen
    new = manifest.get(book_id(gid)) is None
    fetch(gid)
    t = text(gid)
    b = t.encode("utf-8")
    book = manifest.Book(
        id=book_id(gid),
        source=SOURCE,
        title=res.row.title,
        author=res.row.author,
        language=res.row.language,
        family=res.row.family,
        text=res.row.text,
        chars=len(t),
        bytes=len(b),
        sha1=hashlib.sha1(b).hexdigest(),
        fetched_at=datetime.fromtimestamp(raw_path(gid).stat().st_mtime, UTC).isoformat(),
        set=set_name,
    )
    manifest.upsert(book)
    if new and observe:
        try:
            from nothingup.corpus import acquisition

            acquisition.observe(book, "thorp fetch")
        except Exception:  # noqa: BLE001  (the record must never cost a fetch)
            pass
    return book


def book_text(bid: str) -> str:
    assert bid.startswith("pg"), bid
    return text(int(bid[2:]))


def fetch_list(list_path: str | Path, set_name: str | None = None):
    """Resolve, fetch, strip and register every row of a list.

    Returns [(Resolution, Book | None, error | None)] and rewrites data/resolution.csv.
    """
    set_name = set_name or set_for_list(list_path)
    resolutions = resolve_list(list_path)
    write_resolution_csv(list_path, resolutions)

    def one(r: Resolution):
        if r.chosen is None:
            return (r, None, "unresolved")
        try:
            return (r, fetch_and_register(r, set_name), None)
        except Exception as e:  # noqa: BLE001
            return (r, None, str(e))

    with ThreadPoolExecutor(max_workers=6) as ex:
        return list(ex.map(one, resolutions))


class GutenbergSource:
    """Gutenberg as a generic Source (thorp/sources/base.py): `gutenberg:<catalogue number>`. Title-
    matched lists still go through `fetch_list`; this is for lists that name a book directly."""

    key = "gutenberg"
    prefix = "pg"

    def fetch(self, ident: str):
        from nothingup.corpus.sources.base import Fetched

        gid = int(ident)
        row = next((c for c in catalogue() if c["Text#"] == str(gid)), {})
        fetch(gid)
        return Fetched(
            title=" ".join((row.get("Title") or "").split()),
            author=row.get("Authors", ""),
            language=(row.get("Language") or "en").split(";")[0].strip(),
            text=text(gid),
            published=None,  # Gutenberg records its release date, not the edition's
            origin=f"https://www.gutenberg.org/ebooks/{gid}",
        )


def _register() -> None:
    from nothingup.corpus.sources.base import register_source

    register_source(GutenbergSource())


_register()
