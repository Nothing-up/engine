"""State Library of New South Wales: out-of-copyright Australiana, fetched as page images and OCR'd (16 November).

SLNSW's catalogue is searched through a Funnelback API; out-of-copyright material is free to use for any
purpose with acknowledgement (sl.nsw.gov.au/copyright). The digitised form is images, so each item goes
through the OCR pass (`thorp/ocr.py`) before it reaches the intake gate — the acquisition S1 order: fetch,
OCR, judge the text, manifest.

**The search endpoint is not configured here**: Funnelback's collection name and parameters are per-site, so
the adapter reads `NOTHINGUP_SLNSW_SEARCH` (the full JSON search URL) and fails with the remedy when it is absent.
Parse defensively: Funnelback's `response.resultPacket.results[]` with `title`, `displayUrl`/`liveUrl`, and a
`metadata` object is the shape the site uses; a result without a digital object is skipped and counted.

    NOTHINGUP_SLNSW_SEARCH='https://…/s/search.json?collection=…&query=…' uv run thorp gather slnsw --limit 20

The OCR provenance (engine, version, pages) goes in `extra`, which the intake records.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from nothingup.corpus import ocr
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "slnsw"
PREFIX = "slnsw-"
NAME = "State Library of New South Wales"
SEARCH_ENV = "NOTHINGUP_SLNSW_SEARCH"


def _search_url() -> str:
    url = (os.environ.get(SEARCH_ENV) or "").strip()
    if not url:
        raise RuntimeError(
            f"{SEARCH_ENV} is not set: the SLNSW Funnelback search URL is per-collection, so the adapter needs "
            "it (e.g. https://search.sl.nsw.gov.au/s/search.json?collection=…&query=…). The OCR pass is ready; "
            "only the search shape is missing."
        )
    return url


def _items(limit: int | None, offset: int) -> list[dict]:
    """The search results, each with a digital object URL where the site gives one."""
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT

    r = httpx.get(_search_url(), headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    data = r.json() or {}
    packet = ((data.get("response") or {}).get("resultPacket") or {})
    out = []
    for row in (packet.get("results") or []):
        url = row.get("liveUrl") or row.get("displayUrl") or ""
        if not url:
            continue
        meta = row.get("metadata") or row.get("listMetadata") or {}
        out.append({"title": str(row.get("title") or ""), "url": url, "meta": meta})
    return out[offset : offset + limit if limit else None]


def _iiif_images(manifest: str) -> list[str]:
    """The image URLs in a IIIF manifest (Presentation 2 or 3), in canvas order."""
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT

    r = httpx.get(manifest, headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    data = r.json() or {}
    out: list[str] = []
    # Presentation 2: sequences[].canvases[].images[].resource['@id'] or .image.service['@id']
    for seq in data.get("sequences") or []:
        for canvas in seq.get("canvases") or []:
            for image in canvas.get("images") or []:
                res = image.get("resource") or {}
                url = res.get("@id") or (res.get("image") or {}).get("@id")
                if url:
                    out.append(str(url))
    # Presentation 3: items[].items[].items[].body.id
    for canvas in data.get("items") or []:
        for page in canvas.get("items") or []:
            for annotation in page.get("items") or []:
                body = annotation.get("body") or {}
                service = body.get("service") or []
                if isinstance(service, dict):
                    service = [service]
                url = body.get("id") or (service[0].get("id") if service else None)
                if url:
                    out.append(str(url))
    return out


def _page_images(item: dict) -> list[str]:
    """The page image URLs of one digital object. A IIIF manifest is expanded; direct images are kept."""
    meta = item.get("meta") or {}
    urls: list[str] = []
    for key in ("iiif", "manifest", "image", "images", "digitalObject", "I"):
        v = meta.get(key) if isinstance(meta, dict) else None
        if isinstance(v, str):
            urls += re.findall(r"https?://[^\s;\"']+", v)
        elif isinstance(v, list):
            urls += [str(x) for x in v]
    if not urls and isinstance(meta, dict):
        # a catalogue page often carries the IIIF manifest in the live URL or in a metadata value
        live = str(item.get("url") or "")
        if "manifest" in live.lower() or live.lower().endswith(".json"):
            urls = [live]
    out: list[str] = []
    for u in urls:
        if "manifest" in u.lower() or u.lower().endswith(".json"):
            out += _iiif_images(u)
        else:
            out.append(u)
    return list(dict.fromkeys(out))


def _download(urls: list[str]) -> tuple[tempfile.TemporaryDirectory, list[Path]]:
    """Fetch page images to a temporary directory: tesseract reads files, not URLs."""
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT

    tmp = tempfile.TemporaryDirectory(prefix="thorp-slnsw-")
    files: list[Path] = []
    for i, url in enumerate(urls):
        r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True)
        r.raise_for_status()
        p = Path(tmp.name) / f"page-{i:04d}{Path(url.split('?', 1)[0]).suffix or '.jpg'}"
        p.write_bytes(r.content)
        files.append(p)
    return tmp, files


class StateLibraryNSW:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        if not ocr.available():
            raise RuntimeError("the SLNSW adapter needs OCR: `brew install tesseract`")
        for item in _items(limit, offset):
            images = _page_images(item)
            if not images:
                continue
            tmp, files = _download(images)
            try:
                text = ocr.pages(files)
            finally:
                tmp.cleanup()
            if len(text.strip()) < 200:
                continue  # a cover or a failed page is not a book
            yield BulkBook(
                ident=safe_id(item["title"] or item["url"]),
                title=item["title"],
                authors="",  # the catalogue's author field is in the metadata; the gate reads the title
                language="en",
                published=None,
                origin=item["url"],
                text=text,
                extra={"ocr": ocr.version(), "pages": len(images), "source": KEY},
            )


register_bulk(StateLibraryNSW())
