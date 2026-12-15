"""State Library of Queensland: the open datasets and the digitised collections (24 November).

Two routes, one adapter:

- **Picture Queensland** (the keyless open route): ~40,000 out-of-copyright photographs with their metadata
  (CSV on data.qld.gov.au, CC BY 4.0). The metadata's titles and descriptions are real text; the photographs
  themselves carry little, so they are recorded with their descriptions and not OCR'd by default.
- **The digitised books** (the IIIF route): `NOTHINGUP_SLQ_SEARCH` names a JSON endpoint or a local file of IIIF
  manifest URLs (one a line); each manifest's pages are downloaded and OCR'd, as SLV's adapter does.

The intake gate's period rule judges every item; the unsigned-work admission of 24 November governs the
unsigned ones.

    uv run thorp gather slq --limit 50                                  # Picture Queensland (keyless)
    NOTHINGUP_SLQ_SEARCH='lists/slq-manifests.txt' uv run thorp gather slq --manifest --limit 5
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

from nothingup.corpus import ocr
from nothingup.corpus.sources.base import atomic_write_bytes, http_get
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.corpus.sources.packing import pack
from nothingup.kernel import paths

KEY = "slq"
PREFIX = "slq-"
NAME = "State Library of Queensland"
PICQ_CSV = "https://www.data.qld.gov.au/dataset/4295bf38-708a-4832-9665-443b6c08e4e1/resource/2e85c1e4-e9b4-4c9f-a8ec-6f0e0e3e4d4f/download/nasla_non_atsi_copyright_expired.csv"
MANIFEST_ENV = "NOTHINGUP_SLQ_SEARCH"
UA = "ThorpBooks/0.1 (https://github.com/Nothing-up/engine; book intake)"


def _picq_cache() -> Path:
    cache = paths.catalogue_dir() / "slq-picture-queensland.csv"
    if not cache.exists():
        r = http_get(PICQ_CSV, headers={"User-Agent": UA}, timeout=180)
        r.raise_for_status()
        atomic_write_bytes(cache, r.content)
    return cache


def _picq_rows(limit: int | None, offset: int) -> list[dict]:
    if limit is not None and limit <= 0:
        return []
    cache = _picq_cache()
    with cache.open(encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows[offset : offset + limit] if limit is not None else rows[offset:]


def _manifests(limit: int | None, offset: int) -> list[str]:
    if limit is not None and limit <= 0:
        return []
    url = (os.environ.get(MANIFEST_ENV) or "").strip()
    if not url:
        raise RuntimeError(
            f"{MANIFEST_ENV} is not set: name a JSON endpoint or a local file of IIIF manifest URLs (one a line)."
        )
    if Path(url).exists():
        out = [ln.strip() for ln in Path(url).read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        r = http_get(url, headers={"User-Agent": UA}, timeout=60)
        r.raise_for_status()
        d = r.json()
        out = [str(x) for x in _find_urls(d)]
    return out[offset : offset + limit] if limit is not None else out[offset:]


def _find_urls(d) -> list:
    if isinstance(d, list):
        out = []
        for x in d:
            out += _find_urls(x)
        return out
    if isinstance(d, dict):
        for v in d.values():
            out = _find_urls(v)
            if out:
                return out
    return [d] if isinstance(d, str) and d.startswith("http") else []


def _ocr_manifest(url: str) -> tuple[str, str, int]:
    r = http_get(url, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    d = r.json()
    label = d.get("label") or ""
    title = label if isinstance(label, str) else ""
    text, done = "", 0
    seqs = d.get("sequences") or []
    canvases = (seqs[0].get("canvases", []) if seqs and isinstance(seqs[0], dict) else [])
    for c in canvases:
        for img in c.get("images", []):
            res = img.get("resource") or {}
            service = res.get("service") or {}
            if isinstance(service, list):
                service = service[0] if service else {}
            base = res.get("@id") or (service.get("@id") or "")
            if not base:
                continue
            page = base if "/full/" in base else base.rstrip("/") + "/full/full/0/default.jpg"
            try:
                pr = http_get(page, headers={"User-Agent": UA}, timeout=120)
                pr.raise_for_status()
                text += ocr.read(pr.content) + "\n\n"
                done += 1
            except Exception:  # noqa: BLE001
                continue
    return title, text.strip(), done


class SLQ:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # unsigned items enter under the 24 November admission

    def books(self, *, limit: int | None = None, offset: int = 0, manifest: bool = False, packed: bool = True, **_):
        if limit is not None and limit <= 0:
            return
        if manifest:
            for url in _manifests(limit, offset):
                try:
                    title, text, done = _ocr_manifest(url)
                except Exception:  # noqa: BLE001
                    continue
                if len(text) < 200:
                    continue
                uid = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
                yield BulkBook(ident=safe_id(f"iiif-{uid}"), title=title or f"SLQ {url[:40]}", authors="", language="en",
                               published=None, origin=url, text=text,
                               extra={"source": KEY, "pages": done, "ocr": ocr.version()})
            return
        if packed:
            def _picq_records():
                with _picq_cache().open(encoding="utf-8", errors="replace") as f:
                    for row in csv.DictReader(f):
                        title = (row.get("title") or row.get("Title") or "").strip()
                        desc = (row.get("description") or row.get("Description") or "").strip()
                        sep = "\n" if title.endswith(".") else ".\n"
                        text = f"{title}{sep}{desc}".strip(" .\n")
                        if len(text) >= 40:
                            yield text, None

            yield from pack(
                _picq_records(),
                key=KEY,
                prefix="picq-",
                name=f"{NAME} (Picture Queensland)",
                authors="State Library of Queensland",
                origin="https://www.data.qld.gov.au/dataset/picture-queensland",
                licence="CC BY 4.0",
                offset=offset,
                limit=limit,
            )
            return
        for row in _picq_rows(limit, offset):
            title = (row.get("title") or row.get("Title") or "").strip()
            desc = (row.get("description") or row.get("Description") or "").strip()
            sep = "\n" if title.endswith(".") else ".\n"
            text = f"{title}{sep}{desc}".strip(" .\n")
            if len(text) < 40:
                continue
            rid = row.get("id") or row.get("Record ID") or hashlib.sha1(f"{title}\0{desc}".encode("utf-8")).hexdigest()[:16]
            yield BulkBook(ident=safe_id(f"picq-{rid}"), title=title,
                           authors="", language="en", published=None,
                           origin="https://www.data.qld.gov.au/dataset/picture-queensland", text=text,
                           extra={"source": KEY, "route": "picture-queensland"})


register_bulk(SLQ())
