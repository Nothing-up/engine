"""One fetcher, many sources (2026-11-07, Justin: "the fetcher must be generalised").

A **Source** turns an identifier into clean text and the facts Nothing Up needs about it: title, author,
language, the year it was published (for cutoff tests: a book is before a cutoff when it was
printed before it), and where it came from. Sources are registered in SOURCES by key:

- `gutenberg`: Project Gutenberg, by catalogue number (`gutenberg:1228`); the original title-matched
  lists still resolve as before (thorp/sources/gutenberg.py).
- `archive`: the Internet Archive, by item identifier (`archive:Lyell1837jf09J-a`): its OCR text,
  cleaned (thorp/sources/archive.py).
- `local`: a book that exists only here, already in the manifest (`local:shuf-pg100`, the shuffled
  shelf).

A book list may name any book as `<source>:<identifier>` in its `text` column; `fetch_ref` fetches it
once (cached under data/texts/<source>/), registers it in the manifest as `<prefix><identifier>`, and
returns its manifest entry. Requests go through `http_get`: one project User-Agent and at most one
request every two seconds per host.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from nothingup.corpus import manifest
from nothingup.kernel import paths
from nothingup.kernel.errors import NotFound

REQUEST_INTERVAL_S = 2.0
_last: dict[str, float] = {}
_last_lock = threading.Lock()


def atomic_write_bytes(dest: Path, data: bytes) -> Path:
    """Write `data` to `dest` atomically via a same-directory temp file + replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_text(dest: Path, text: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(dest, text.encode(encoding))


def _retry_delay(resp: httpx.Response | None, attempt: int, interval: float) -> float:
    if resp is not None:
        ra = (resp.headers.get("Retry-After") or "").strip() if hasattr(resp, "headers") and resp.headers else ""
        if ra.isdigit():
            return min(120.0, float(int(ra)))
    if interval <= 0:
        return 0.0
    return min(60.0, max(interval, 1.0) * (2**attempt))


def http_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120,
    interval: float = REQUEST_INTERVAL_S,
    retries: int = 4,
) -> httpx.Response:
    """GET with project User-Agent, thread-safe per-host pacing, and retries on transport errors, 429, and 5xx."""
    from nothingup.corpus.sources.gutenberg import USER_AGENT

    req_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    host = urlparse(url).netloc
    r: httpx.Response | None = None
    for attempt in range(max(1, retries)):
        if interval > 0:
            with _last_lock:
                wait = interval - (time.monotonic() - _last.get(host, 0.0))
                if wait > 0:
                    time.sleep(wait)
                _last[host] = time.monotonic()
        try:
            r = httpx.get(
                url,
                params=params,
                headers=req_headers,
                timeout=timeout,
                follow_redirects=True,
            )
        except httpx.TransportError:
            if attempt == retries - 1:
                raise
            delay = _retry_delay(None, attempt, interval)
            if delay > 0:
                time.sleep(delay)
            continue
        if (r.status_code == 429 or r.status_code >= 500) and attempt < retries - 1:
            delay = _retry_delay(r, attempt, interval)
            if delay > 0:
                time.sleep(delay)
            continue
        return r
    assert r is not None
    return r


def http_stream_to_file(
    url: str,
    dest: Path,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 600,
    atomic: bool = True,
    chunk_size: int = 1 << 20,
    retries: int = 3,
) -> Path:
    """Stream a large corpus archive to `dest` with `httpx`, retries on transient errors, and atomic `.part` cleanup."""
    from nothingup.corpus.sources.gutenberg import USER_AGENT

    dest.parent.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    target = dest.with_suffix(dest.suffix + ".part") if atomic else dest
    for attempt in range(max(1, retries)):
        try:
            with httpx.stream(
                "GET", url, headers=req_headers, timeout=timeout, follow_redirects=True
            ) as r:
                if (r.status_code == 429 or r.status_code >= 500) and attempt < retries - 1:
                    delay = _retry_delay(r, attempt, 1.0)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                r.raise_for_status()
                with target.open("wb") as f:
                    for chunk in r.iter_bytes(chunk_size):
                        f.write(chunk)
            if atomic:
                target.replace(dest)
            return dest
        except Exception:
            if atomic:
                target.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            time.sleep(min(30.0, 2.0 * (2**attempt)))
    return dest


class HttpCorpusSource:
    """Shared mixin/base for HTTP-backed corpus adapters (polite User-Agent, rate-limit, httpx)."""

    user_agent: str = ""
    request_interval_s: float = REQUEST_INTERVAL_S

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        base = {"User-Agent": self.user_agent} if self.user_agent else {}
        return {**base, **(extra or {})}

    def fetch_response(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 120,
    ) -> httpx.Response:
        return http_get(
            url,
            params=params,
            headers=self._headers(headers),
            timeout=timeout,
            interval=self.request_interval_s,
        )

    def fetch_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 120,
    ) -> Any:
        r = self.fetch_response(url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def download_file(
        self,
        url: str,
        dest: Path,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 600,
        atomic: bool = True,
    ) -> Path:
        return http_stream_to_file(
            url, dest, headers=self._headers(headers), timeout=timeout, atomic=atomic
        )


@dataclass
class Fetched:
    title: str
    author: str
    language: str
    text: str  # clean text, as Nothing Up reads it
    published: int | None = None  # the year this edition was printed, when the source knows it
    origin: str = ""  # where it came from (a URL)


class Source(Protocol):
    key: str
    prefix: str  # book ids from this source start with it

    def fetch(self, ident: str) -> Fetched: ...


SOURCES: dict[str, Source] = {}


def register_source(src: Source) -> Source:
    SOURCES[src.key] = src
    return src


def _sources() -> dict[str, Source]:
    # importing the modules registers them
    from nothingup.corpus.sources import archive, gutenberg, incunabula  # noqa: F401

    return SOURCES


def is_ref(text: str) -> bool:
    key = (text or "").split(":", 1)[0]
    if ":" not in (text or "") or not key:
        return False
    if key == "local" or key in _sources():
        return True
    from nothingup.corpus.sources import bulk

    return key in bulk.bulk_sources()


def _expected_book_id(ref: str) -> tuple[str, str, str | None]:
    key, ident = ref.split(":", 1)
    if key == "local":
        return key, ident, ident
    srcs = _sources()
    if key in srcs:
        return key, ident, f"{srcs[key].prefix}{ident}"
    from nothingup.corpus.sources import bulk

    bsrc = bulk.bulk_sources().get(key)
    if bsrc is not None:
        return key, ident, f"{bsrc.prefix}{ident}"
    return key, ident, None


def fetch_refs(rows: list, set_name: str = "recipe") -> tuple[list[str], list[str]]:
    """Batch-resolve a list of `is_ref` rows using `manifest.get_many` (avoiding N+1 WAN queries on Azure PG)."""
    parsed = [(_expected_book_id(r.text), r) for r in rows]
    cand_ids = [bid for (_, _, bid), _ in parsed if bid]
    known = manifest.get_many(cand_ids)
    srcs = _sources()
    ids: list[str] = []
    missing: list[str] = []
    for (key, _ident, bid), r in parsed:
        if bid and bid in known:
            if key not in srcs or (paths.texts_dir(key) / f"{bid}.txt").exists():
                ids.append(bid)
                continue
        try:
            ids.append(fetch_ref(r.text, family=r.family, set_name=set_name).id)
        except Exception as e:  # noqa: BLE001
            missing.append(f"{r.text} ({e})")
    return ids, missing


def fetch_ref(ref: str, family: str = "", set_name: str = "recipe") -> manifest.Book:
    """`<source>:<identifier>` -> its manifest entry, fetching and registering it if new."""
    key, ident = ref.split(":", 1)
    if key == "local":
        book = manifest.get(ident)
        if book is None:
            raise LookupError(f"no local book {ident!r} in the manifest")
        return book
    if key in _sources():
        src = _sources()[key]
        book_id = f"{src.prefix}{ident}"
        known = manifest.get(book_id)
        path = paths.texts_dir(key) / f"{book_id}.txt"
        if known is not None and path.exists():
            return known
        return register_fetched(key, ident, src.fetch(ident), family, set_name)
    from nothingup.corpus.sources import bulk

    src = bulk.bulk_sources().get(key)
    if src is None:
        raise NotFound(f"no source {key!r}")
    book_id = f"{src.prefix}{ident}"
    book = manifest.get(book_id)
    if book is None:
        raise LookupError(f"no {key} book {ident!r} in the manifest; gather the source first")
    return book


def register_fetched(
    key: str,
    ident: str,
    f: Fetched,
    family: str = "",
    set_name: str = "recipe",
    observe: bool = True,
) -> manifest.Book:
    """Write a fetched book's text to its source's cache and register it in the manifest. A book new to the
    library is observed by acquisition's S1 (thorp/acquisition.py: logged with the verdict its gate would
    give, never refused) unless an intake, which has already passed it through the gate, registers it."""
    src = _sources()[key]
    return register_text(
        key,
        f"{src.prefix}{ident}",
        f,
        family=family,
        set_name=set_name,
        observe=observe,
        how="fetch_ref",
    )


def register_text(
    key: str,
    book_id: str,
    f: Fetched,
    family: str = "",
    set_name: str = "recipe",
    observe: bool = True,
    how: str = "thorp fetch",
    known_new: bool | None = None,
) -> manifest.Book:
    """The one writer of a fetched book: its text in data/texts/<source>/, its row in the manifest.
    `register_fetched` is this for an item fetcher; a bulk source (thorp/sources/bulk.py) names its own
    book id because its identifier is not a `<source>:<identifier>` ref."""
    new = known_new if known_new is not None else (manifest.get(book_id) is None)
    path = paths.texts_dir(key) / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = f.text.encode("utf-8")
    path.write_bytes(data)
    book = manifest.Book(
        id=book_id,
        source=key,
        title=f.title,
        author=f.author,
        language=f.language,
        family=family,
        text=f"published {f.published}; {f.origin}" if f.published else f.origin,
        chars=len(f.text),
        bytes=len(data),
        sha1=hashlib.sha1(data).hexdigest(),
        sha256=hashlib.sha256(data).hexdigest(),
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        set=set_name,
    )
    manifest.upsert(book)
    if new and observe:
        try:
            from nothingup.corpus import acquisition

            acquisition.observe(book, how)
        except Exception:  # noqa: BLE001  (the record must never cost a fetch)
            pass
    return book


def published(book: manifest.Book) -> int | None:
    """The year a registered book's edition was printed, when its source recorded it."""
    t = book.text or ""
    if t.startswith("published "):
        try:
            return int(t.split(";", 1)[0].split()[1])
        except (IndexError, ValueError):
            return None
    return None
