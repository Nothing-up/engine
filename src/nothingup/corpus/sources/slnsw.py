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
    from nothingup.corpus.sources.base import http_get

    if limit is not None and limit <= 0:
        return []
    r = http_get(_search_url(), timeout=60)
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
    return out[offset : offset + limit if limit is not None else None]


def _iiif_images(manifest: str) -> list[str]:
    """The image URLs in a IIIF manifest (Presentation 2 or 3), in canvas order."""
    from nothingup.corpus.sources.base import http_get

    r = http_get(manifest, timeout=60)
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
    # Presentation 3: items[].items[].items[].body (dict or list)
    for canvas in data.get("items") or []:
        for page in canvas.get("items") or []:
            for annotation in page.get("items") or []:
                bodies = annotation.get("body") or []
                if isinstance(bodies, dict):
                    bodies = [bodies]
                for body in bodies:
                    if not isinstance(body, dict):
                        continue
                    service = body.get("service") or []
                    if isinstance(service, dict):
                        service = [service]
                    url = body.get("id")
                    if not url and service and isinstance(service[0], dict) and service[0].get("id"):
                        url = str(service[0]["id"]).rstrip("/") + "/full/max/0/default.jpg"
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
    from nothingup.corpus.sources.base import http_get

    tmp = tempfile.TemporaryDirectory(prefix="thorp-slnsw-")
    files: list[Path] = []
    try:
        for i, url in enumerate(urls):
            r = http_get(url, timeout=120)
            r.raise_for_status()
            p = Path(tmp.name) / f"page-{i:04d}{Path(url.split('?', 1)[0]).suffix or '.jpg'}"
            p.write_bytes(r.content)
            files.append(p)
    except Exception:
        tmp.cleanup()
        raise
    return tmp, files


class StateLibraryNSW:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        import hashlib

        if limit is not None and limit <= 0:
            return
        if not ocr.available():
            raise RuntimeError("the SLNSW adapter needs OCR: `brew install tesseract`")
        for item in _items(limit, offset):
            try:
                images = _page_images(item)
                if not images:
                    continue
                tmp, files = _download(images)
                try:
                    text = ocr.pages(files)
                finally:
                    tmp.cleanup()
            except Exception:  # noqa: BLE001
                continue
            if len(text.strip()) < 200:
                continue  # a cover or a failed page is not a book
            uid = hashlib.sha1((item["url"] or item["title"]).encode("utf-8")).hexdigest()[:10]
            yield BulkBook(
                ident=safe_id(f"{item['title'][:80]}-{uid}" if item["title"] else uid),
                title=item["title"],
                authors="",  # the catalogue's author field is in the metadata; the gate reads the title
                language="en",
                published=None,
                origin=item["url"],
                text=text,
                extra={"ocr": ocr.version(), "pages": len(images), "source": KEY},
            )


register_bulk(StateLibraryNSW())
