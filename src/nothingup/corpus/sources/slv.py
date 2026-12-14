"""State Library of Victoria: out-of-copyright digitised collections, through their IIIF manifests (24 November).

The library's digitised items are IIIF: a manifest at
`https://rosetta.slv.vic.gov.au/delivery/iiif/presentation/2.1/<PID>/manifest` names the pages, and the pages
are images, so each item goes through the OCR pass (`thorp/ocr.py`) before it reaches the intake gate — the
acquisition S1 order: fetch, OCR, judge the text, manifest. Works over 70 years after the creator's death and
photographs before 1 January 1955 are out of copyright (the SLV terms); the adapter refuses nothing by itself,
the intake gate's period rule judges each item.

The search is not configured here (the SLV search is Primo, per-site and keyed), so the adapter reads
`NOTHINGUP_SLV_SEARCH` (a JSON endpoint that answers with item PIDs, or a local file of one PID a line) and fails
with the remedy when it is absent. With the PIDs it fetches each manifest, orders the pages, downloads the
images and OCRs them.

    NOTHINGUP_SLV_SEARCH='https://…/search.json?query=…' uv run thorp gather slv --limit 5
    NOTHINGUP_SLV_SEARCH='lists/slv-pids.txt' uv run thorp gather slv --limit 5

The OCR provenance (engine, version, pages) goes in `extra`, which the intake records.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from nothingup.corpus import ocr
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "slv"
PREFIX = "slv-"
NAME = "State Library of Victoria"
MANIFEST = "https://rosetta.slv.vic.gov.au/delivery/iiif/presentation/2.1/{pid}/manifest"
SEARCH_ENV = "NOTHINGUP_SLV_SEARCH"
UA = "ThorpBooks/0.1 (https://github.com/Nothing-up/engine; book intake)"


def _pids(limit: int | None, offset: int) -> list[str]:
    url = (os.environ.get(SEARCH_ENV) or "").strip()
    if not url:
        raise RuntimeError(
            f"{SEARCH_ENV} is not set: the SLV search is Primo and per-site, so the adapter needs a JSON endpoint "
            "that answers with item PIDs, or a local file of one PID a line (the out-of-copyright pool)."
        )
    if Path(url).exists():  # a PID list
        pids = [ln.strip() for ln in Path(url).read_text().splitlines() if ln.strip()]
    else:
        r = httpx.get(url, headers={"User-Agent": UA}, timeout=60, follow_redirects=True)
        r.raise_for_status()
        d = r.json()
        pids = [str(x) for x in _find_pids(d)]
    return pids[offset : offset + limit] if limit else pids[offset:]


def _find_pids(d) -> list:
    """PIDs wherever a search's JSON keeps them: a list, or the common dict shapes."""
    if isinstance(d, list):
        out = []
        for x in d:
            out += _find_pids(x)
        return out
    if isinstance(d, dict):
        for k in ("pid", "identifier", "id"):
            if k in d and isinstance(d[k], str):
                return [d[k]]
        for v in d.values():
            out = _find_pids(v)
            if out:
                return out
    return []


def _pages(pid: str) -> list[tuple[int, str]]:
    """(order, image URL) of the manifest's pages, in the manifest's own sequence."""
    r = httpx.get(MANIFEST.format(pid=pid), headers={"User-Agent": UA}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    d = r.json()
    out = []
    for i, c in enumerate(d.get("sequences", [{}])[0].get("canvases", [])):
        for img in c.get("images", []):
            res = img.get("resource") or {}
            service = (res.get("service") or {})
            base = res.get("@id") or (service.get("@id") or "")
            if not base:
                continue
            # full-size IIIF image: the manifest's resource id usually is the size we want; else the info.json route
            url = base if "/full/" in base else base.rstrip("/") + "/full/full/0/default.jpg"
            out.append((i, url))
    return out


class SLV:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # items are unsigned (a maker where named, not an author): the 24 Nov unsigned admission governs

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        for pid in _pids(limit, offset):
            try:
                pages = _pages(pid)
            except Exception:  # noqa: BLE001  one bad manifest does not stop a gather
                continue
            text, done = "", 0
            for _order, url in pages:
                try:
                    img = httpx.get(url, headers={"User-Agent": UA}, timeout=120, follow_redirects=True).content
                    text += ocr.read(img) + "\n\n"
                    done += 1
                except Exception:  # noqa: BLE001  a page that will not download is skipped and counted
                    continue
            text = text.strip()
            if len(text) < 200:
                continue
            title = _title(pid) or f"SLV {pid}"
            yield BulkBook(
                ident=safe_id(pid),
                title=title,
                authors="",
                language="en",
                published=None,
                origin=MANIFEST.format(pid=pid),
                text=text,
                extra={"source": KEY, "pages": done, "ocr": ocr.VERSION},
            )


def _title(pid: str) -> str:
    try:
        r = httpx.get(MANIFEST.format(pid=pid), headers={"User-Agent": UA}, timeout=60, follow_redirects=True)
        d = r.json()
        label = (d.get("label") or "")
        return label if isinstance(label, str) else ""
    except Exception:  # noqa: BLE001
        return ""


register_bulk(SLV())
