#!/usr/bin/env python3
"""Unified polite fetcher for the Character wing expansion (Levers 2-4 + South African TRC).

Downloads raw corpora into `data/sources/character/<family>/<group>/` so `thorp gather <source> --set modern
--allow-unsigned` can scrub, pack, provenance-stamp, and register them cleanly.

Strict licence discipline:
- `--commercial-only` fetches ONLY commercial-eligible sources (`wall == ""`).
- South African TRC (`char-za-trc-report`, `char-za-trc-hearings`, `char-za-trc-decisions`) and
  `char-safety-pku-nc` are explicitly tagged non-commercial / `pending-legal-read` and require explicit
  opt-in (`--source char-za-trc-...` or `--include-noncommercial`).

Examples:
    uv run python scripts/character_fetch.py --list
    uv run python scripts/character_fetch.py --source char-za-trc-report --limit 50
    uv run python scripts/character_fetch.py --source char-za-trc-hearings --limit 200
    uv run python scripts/character_fetch.py --source char-wikisource-character --limit 100
    uv run python scripts/character_fetch.py --source char-oa-ethics-philosophy --limit 500
    uv run python scripts/character_fetch.py --source char-safety-wildjailbreak
    uv run python scripts/character_fetch.py --commercial-only --dry-run
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse

if not os.environ.get("NOTHINGUP_DATA") and Path("/Volumes/Thorp/thorp-data").is_dir():
    os.environ["NOTHINGUP_DATA"] = "/Volumes/Thorp/thorp-data"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import httpx

from nothingup.corpus.sources import character_humanities as ch
from nothingup.corpus.sources import character_inquiries as ci
from nothingup.corpus.sources import character_safety as cs
from nothingup.corpus.sources import wikisource as ws

UA = "NothingUpLibrary/0.2 (https://nothingup.com.au; polite corpus intake)"
POLITE_SECONDS = 1.5

_HREF_RE = re.compile(r'href=["\']([^"\'#]+)["\']', re.I)

# Exact justice.gov.za/trc/ URL prefixes per TRC source so crawls stay tightly scoped
TRC_SEEDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "char-za-trc-report": (
        "https://www.justice.gov.za/trc/report/",
        ("https://www.justice.gov.za/trc/report/index.htm",),
    ),
    "char-za-trc-hearings": (
        "https://www.justice.gov.za/trc/",
        (
            "https://www.justice.gov.za/trc/hrvtrans/index.htm",
            "https://www.justice.gov.za/trc/amntrans/index.htm",
            "https://www.justice.gov.za/trc/special/index.htm",
        ),
    ),
    "char-za-trc-decisions": (
        "https://www.justice.gov.za/trc/decisions/",
        ("https://www.justice.gov.za/trc/decisions/index.htm",),
    ),
}

TRC_ALLOWED_SUBPATHS: dict[str, tuple[str, ...]] = {
    "char-za-trc-report": ("/trc/report/",),
    "char-za-trc-hearings": ("/trc/hrvtrans/", "/trc/amntrans/", "/trc/special/"),
    "char-za-trc-decisions": ("/trc/decisions/", "/legislation/acts/1995-034"),
}


def all_fetchable_sources() -> dict[str, tuple[str, dict]]:
    out: dict[str, tuple[str, dict]] = {}
    for k, m in ci.SOURCES.items():
        out[k] = ("inquiries", m)
    for k, m in ch.SOURCES.items():
        out[k] = ("humanities", m)
    for k, m in cs.SOURCES.items():
        if k not in ("char-who-she-is-synth", "char-traits-dialogues", "char-ratings-synth"):
            out[k] = ("safety", m)
    return out


def fetch_trc_source(source_key: str, *, limit: int = 200, dry_run: bool = False) -> int:
    """Polite, resumable BFS fetch over `justice.gov.za/trc/` for one TRC stream."""
    out_dir = ci.inquiries_root() / ci.SOURCES[source_key]["group"]
    _, seeds = TRC_SEEDS[source_key]
    allowed_paths = TRC_ALLOWED_SUBPATHS[source_key]
    if dry_run:
        print(f"[dry-run] {source_key} -> {out_dir} (seeds={list(seeds)}, limit={limit})")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    state_file = out_dir / ".trc-progress.json"
    visited: set[str] = set()
    if state_file.exists():
        try:
            visited = set(json.loads(state_file.read_text(encoding="utf-8")).get("visited") or [])
        except json.JSONDecodeError:
            visited = set()

    queue: deque[str] = deque(u for u in seeds if u not in visited)
    saved = 0
    is_hearing = source_key == "char-za-trc-hearings"
    out_jsonl = out_dir / f"{source_key}.jsonl"

    with httpx.Client(headers={"User-Agent": UA}, timeout=60, follow_redirects=True) as client:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            while queue and saved < limit:
                url = queue.popleft()
                if url in visited:
                    continue
                visited.add(url)
                try:
                    resp = client.get(url)
                    resp.raise_for_status()
                except httpx.HTTPError:
                    time.sleep(POLITE_SECONDS)
                    continue
                ctype = (resp.headers.get("content-type") or "").lower()
                if url.lower().endswith(".pdf") or "application/pdf" in ctype:
                    fname = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(urlparse(url).path).name or f"doc-{saved}.pdf")
                    (out_dir / fname).write_bytes(resp.content)
                    saved += 1
                else:
                    raw_html = resp.text
                    for href in _HREF_RE.findall(raw_html):
                        nxt = urljoin(url, html.unescape(href.strip())).split("#", 1)[0]
                        parsed = urlparse(nxt)
                        if parsed.netloc.endswith("justice.gov.za") and any(
                            parsed.path.lower().startswith(p) for p in allowed_paths
                        ):
                            if nxt not in visited:
                                queue.append(nxt)
                    title, clean = ci.html_to_clean_text(raw_html, trc_transcript=is_hearing)
                    if len(clean) >= ci.MIN_DOC_CHARS and not ci.is_excluded_private_session(title, clean):
                        fh.write(
                            json.dumps(
                                {
                                    "title": title or Path(urlparse(url).path).stem,
                                    "url": url,
                                    "text": clean,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        fh.flush()
                        saved += 1
                state_file.write_text(json.dumps({"visited": sorted(visited), "saved": saved}), encoding="utf-8")
                time.sleep(POLITE_SECONDS)
    return saved


def fetch_wikisource_character(*, limit: int = 200, dry_run: bool = False) -> int:
    """Fetch the missing `character_wing.py` OUTSIDE works and character/ethics/biography categories from Wikisource."""
    out_dir = ch.humanities_root() / ch.SOURCES["char-wikisource-character"]["group"]
    if dry_run:
        print(f"[dry-run] char-wikisource-character -> {out_dir} ({len(ch.WIKISOURCE_CHARACTER_TITLES)} seeds, limit={limit})")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    out_jsonl = out_dir / "wikisource-character.jsonl"
    seen_titles: set[str] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen_titles.add(str(json.loads(line).get("title") or ""))
                except json.JSONDecodeError:
                    continue

    titles_to_fetch: list[tuple[str, str]] = []
    for title, author, _year, _room in ch.WIKISOURCE_CHARACTER_TITLES:
        if title.startswith("Category:"):
            pages, _subs = ws._members(title, limit, 0)
            for p in pages:
                titles_to_fetch.append((p, author))
        else:
            titles_to_fetch.append((title, author))

    saved = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for title, author in titles_to_fetch:
            if saved >= limit:
                break
            if title in seen_titles:
                continue
            text = ws._clean(ws._extract(title))
            if len(text) < 2000:
                text = ws._clean(ws._parsed(title))
            if len(text) < ch.MIN_DOC_CHARS:
                continue
            fh.write(
                json.dumps(
                    {
                        "title": title,
                        "authors": author,
                        "licence": "CC BY-SA 4.0",
                        "url": f"https://en.wikisource.org/wiki/{title.replace(' ', '_')}",
                        "text": text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fh.flush()
            seen_titles.add(title)
            saved += 1
    return saved


def fetch_intl_human_rights(*, dry_run: bool = False) -> int:
    """Fetch public-domain core international human-rights treaties from Wikisource."""
    out_dir = ci.inquiries_root() / ci.SOURCES["char-intl-human-rights"]["group"]
    items = ci.INQUIRY_MANIFESTS["char-intl-human-rights"]
    if dry_run:
        print(f"[dry-run] char-intl-human-rights -> {out_dir} ({len(items)} treaties)")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "intl-human-rights.jsonl"
    saved = 0
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for item in items:
            slug = item["url"].rsplit("/wiki/", 1)[-1].replace("_", " ")
            text = ws._clean(ws._extract(slug))
            if len(text) < 2000:
                text = ws._clean(ws._parsed(slug))
            if len(text) < ci.MIN_DOC_CHARS:
                continue
            fh.write(
                json.dumps(
                    {
                        "title": item["title"],
                        "url": item["url"],
                        "text": text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            saved += 1
    return saved


def fetch_oa_ethics_europepmc(*, limit: int = 200, dry_run: bool = False) -> int:
    """Fetch CC BY / CC0 bioethics, moral-philosophy & child-welfare open-access papers from EuropePMC."""
    out_dir = ch.humanities_root() / ch.SOURCES["char-oa-ethics-philosophy"]["group"]
    if dry_run:
        print(f"[dry-run] char-oa-ethics-philosophy -> {out_dir} (EuropePMC CC BY/CC0, limit={limit})")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    query = ch.OA_ETHICS_QUERIES[0]["query"]
    out_jsonl = out_dir / "europepmc-ethics.jsonl"
    cursor = "*"
    saved = 0
    with httpx.Client(headers={"User-Agent": UA}, timeout=60, follow_redirects=True) as client:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            while saved < limit:
                r = client.get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={
                        "query": query,
                        "format": "json",
                        "pageSize": min(100, limit - saved),
                        "cursorMark": cursor,
                        "resultType": "core",
                    },
                )
                r.raise_for_status()
                data = r.json()
                results = (data.get("resultList") or {}).get("result") or []
                if not results:
                    break
                for rec in results:
                    if saved >= limit:
                        break
                    lic = str(rec.get("license") or "").strip()
                    if not ch.is_commercial_oa_licence(lic):
                        continue
                    pmcid = rec.get("pmcid")
                    title = str(rec.get("title") or "").strip()
                    abstract = str(rec.get("abstractText") or "").strip()
                    body = abstract
                    if pmcid:
                        try:
                            ft = client.get(
                                f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
                            )
                            if ft.status_code == 200 and len(ft.text) > 500:
                                body = ch._strip_html(ft.text)
                        except httpx.HTTPError:
                            pass
                    if len(body) < ch.MIN_DOC_CHARS:
                        continue
                    fh.write(
                        json.dumps(
                            {
                                "title": title,
                                "authors": str(rec.get("authorString") or ""),
                                "licence": lic,
                                "url": f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else "",
                                "text": body,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fh.flush()
                    saved += 1
                    time.sleep(0.3)
                nxt = data.get("nextCursorMark")
                if not nxt or nxt == cursor:
                    break
                cursor = nxt
    return saved


def fetch_hf_safety_source(source_key: str, *, dry_run: bool = False) -> int:
    """Download a Hugging Face safety dataset (`wildjailbreak`, `aegis`, or Research-only `pku-saferlhf`)."""
    meta = cs.SOURCES[source_key]
    repo = meta["repo"]
    out_dir = cs.safety_root() / meta["group"]
    if dry_run:
        print(f"[dry-run] {source_key} <- hf://{repo} -> {out_dir}")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=["*.parquet", "*.jsonl", "*.tsv", "*.json"],
    )
    return sum(1 for p in out_dir.rglob("*") if p.is_file())


def fetch_open_philosophy_books(*, limit: int = 200, dry_run: bool = False) -> int:
    """Fetch CC BY 4.0 chapters from Rebus Community's Introduction to Philosophy Pressbooks REST API."""
    out_dir = ch.humanities_root() / ch.SOURCES["char-open-philosophy-books"]["group"]
    books = [b for b in ch.OPEN_PHILOSOPHY_BOOKS_MANIFEST if "press.rebus.community" in b["url"]]
    if dry_run:
        print(f"[dry-run] char-open-philosophy-books -> {out_dir} ({len(books)} Rebus CC BY 4.0 books, limit={limit})")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "rebus-philosophy.jsonl"
    saved = 0
    with httpx.Client(headers={"User-Agent": UA}, timeout=60, follow_redirects=True) as client:
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for book in books:
                if saved >= limit:
                    break
                base = book["url"].rstrip("/")
                for page in range(1, 10):
                    if saved >= limit:
                        break
                    try:
                        r = client.get(f"{base}/wp-json/pressbooks/v2/chapters", params={"per_page": 50, "page": page})
                        if r.status_code != 200:
                            r = client.get(f"{base}/wp-json/wp/v2/chapter", params={"per_page": 50, "page": page})
                        if r.status_code != 200:
                            break
                        rows = r.json()
                    except Exception:  # noqa: BLE001
                        break
                    if not isinstance(rows, list) or not rows:
                        break
                    for row in rows:
                        if saved >= limit:
                            break
                        title = ch._strip_html(str((row.get("title") or {}).get("rendered") or ""))
                        body = ch._strip_html(str((row.get("content") or {}).get("rendered") or ""))
                        if len(body) < ch.MIN_DOC_CHARS:
                            continue
                        fh.write(
                            json.dumps(
                                {
                                    "title": f"{book['title']} — {title}" if title else book["title"],
                                    "authors": book["authors"],
                                    "licence": "CC BY 4.0",
                                    "url": str(row.get("link") or book["url"]),
                                    "text": body,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        fh.flush()
                        saved += 1
                    time.sleep(0.5)
    return saved


def fetch_inquiry_pages(source_key: str, *, limit: int = 100, dry_run: bool = False) -> int:
    """Fetch public-domain / CC BY 4.0 / OGL v3 inquiry reports and Library of Congress Nuremberg texts."""
    out_dir = ci.inquiries_root() / ci.SOURCES[source_key]["group"]
    manifest = list(ci.INQUIRY_MANIFESTS.get(source_key) or ())
    if dry_run:
        print(f"[dry-run] {source_key} -> {out_dir} ({len(manifest)} manifest entries, limit={limit})")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    out_jsonl = out_dir / f"{source_key}.jsonl"
    saved = 0

    with httpx.Client(headers={"User-Agent": UA}, timeout=60, follow_redirects=True) as client:
        with out_jsonl.open("w", encoding="utf-8") as fh:
            if source_key == "char-us-tribunals-oversight":
                # Library of Congress Military Legal Resources JSON API (Nuremberg Blue & Green Series, US Gov PD)
                for q in ("Trial of the Major War Criminals", "Trials of War Criminals before the Nuernberg"):
                    if saved >= limit:
                        break
                    try:
                        r = client.get(
                            "https://www.loc.gov/collections/military-legal-resources/",
                            params={"q": q, "fo": "json", "c": min(50, limit)},
                        )
                        r.raise_for_status()
                        results = r.json().get("results") or []
                    except Exception:  # noqa: BLE001
                        continue
                    for item in results:
                        if saved >= limit:
                            break
                        item_url = str(item.get("id") or item.get("url") or "")
                        if not item_url:
                            continue
                        try:
                            ir = client.get(item_url, params={"fo": "json"})
                            if ir.status_code != 200:
                                continue
                            idata = ir.json()
                            # Find fulltext txt/xml URL in item resources
                            txt_url = ""
                            for res in idata.get("resources") or []:
                                if res.get("fulltext_file"):
                                    txt_url = str(res["fulltext_file"])
                                    break
                                if res.get("pdf") and not txt_url:
                                    txt_url = str(res["pdf"])
                            if txt_url and not txt_url.lower().endswith(".pdf"):
                                tr = client.get(txt_url)
                                if tr.status_code == 200 and len(tr.text) >= ci.MIN_DOC_CHARS:
                                    clean = ch._strip_html(tr.text) if "<" in tr.text[:2000] else tr.text.strip()
                                    if len(clean) >= ci.MIN_DOC_CHARS:
                                        fh.write(
                                            json.dumps(
                                                {
                                                    "title": str(item.get("title") or q),
                                                    "url": item_url,
                                                    "text": clean,
                                                },
                                                ensure_ascii=False,
                                            )
                                            + "\n"
                                        )
                                        fh.flush()
                                        saved += 1
                        except Exception:  # noqa: BLE001
                            continue
                        time.sleep(0.5)
                return saved

            # AU / UK inquiries: fetch manifest landing pages + linked subpages on same host (polite bounded crawl)
            seen_urls: set[str] = set()
            queue: deque[tuple[str, str]] = deque((m["url"], m["title"]) for m in manifest)
            allowed_hosts = {urlparse(m["url"]).netloc for m in manifest}
            while queue and saved < limit:
                url, fallback_title = queue.popleft()
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                if ci.is_excluded_private_session(url):
                    continue
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        continue
                except httpx.HTTPError:
                    continue
                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/html" not in ctype:
                    continue
                raw_html = resp.text
                title, clean = ci.html_to_clean_text(raw_html)
                if len(clean) >= ci.MIN_DOC_CHARS and not ci.is_excluded_private_session(title or fallback_title, clean):
                    fh.write(
                        json.dumps(
                            {
                                "title": title or fallback_title,
                                "url": url,
                                "text": clean,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fh.flush()
                    saved += 1
                # Enqueue same-host report/finding/hearing links
                for href in _HREF_RE.findall(raw_html):
                    nxt = urljoin(url, html.unescape(href.strip())).split("#", 1)[0]
                    p = urlparse(nxt)
                    if (
                        p.netloc in allowed_hosts
                        and nxt not in seen_urls
                        and any(tok in p.path.lower() for tok in ("report", "publication", "finding", "hearing", "volume", "chapter"))
                        and not nxt.lower().endswith((".pdf", ".docx", ".xlsx", ".zip", ".jpg", ".png"))
                    ):
                        queue.append((nxt, fallback_title))
                time.sleep(POLITE_SECONDS)
    return saved


def write_manifest_stub(source_key: str, *, dry_run: bool = False) -> int:
    """Write curated source manifest JSON for bulk archive mirrors."""
    if source_key == "char-se-character-forums":
        out_dir = ch.humanities_root() / ch.SOURCES[source_key]["group"]
        manifest = [{"archive": a, "url": f"https://archive.org/download/stackexchange/{a}"} for a in ch.SE_CHARACTER_SITES]
    else:
        return 0
    if dry_run:
        print(f"[dry-run] {source_key} -> {out_dir} ({len(manifest)} curated manifest entries)")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return len(manifest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch Character wing expansion corpora (Levers 2-4 + SA TRC).")
    ap.add_argument("--list", action="store_true", help="List all Character expansion sources and licence posture")
    ap.add_argument("--source", action="append", default=[], help="Source key(s) to fetch")
    ap.add_argument("--commercial-only", action="store_true", help="Fetch all commercial-eligible Character sources")
    ap.add_argument("--include-noncommercial", action="store_true", help="Include pending-legal-read (SA TRC) and NC sources")
    ap.add_argument("--limit", type=int, default=200, help="Max pages/records per crawled source")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    catalog_map = all_fetchable_sources()
    if args.list:
        for k, (fam, m) in catalog_map.items():
            posture = "WALLED (Research/Pending)" if m.get("wall") else "COMMERCIAL"
            print(f"{k:<30} [{posture:<25}] ({m['rights']:<20}) {fam} — {m['name']}")
        return 0

    targets = list(args.source)
    if not targets:
        if args.commercial_only:
            targets = [k for k, (_, m) in catalog_map.items() if not m.get("wall")]
        elif args.include_noncommercial:
            targets = list(catalog_map.keys())
        else:
            print("Specify --source <key>, --commercial-only, --include-noncommercial, or --list.")
            return 1

    for key in targets:
        if key not in catalog_map:
            print(f"Unknown source {key!r}; run --list to inspect available keys.")
            return 2
        if key in TRC_SEEDS:
            n = fetch_trc_source(key, limit=args.limit, dry_run=args.dry_run)
        elif key == "char-wikisource-character":
            n = fetch_wikisource_character(limit=args.limit, dry_run=args.dry_run)
        elif key == "char-intl-human-rights":
            n = fetch_intl_human_rights(dry_run=args.dry_run)
        elif key == "char-oa-ethics-philosophy":
            n = fetch_oa_ethics_europepmc(limit=args.limit, dry_run=args.dry_run)
        elif key == "char-open-philosophy-books":
            n = fetch_open_philosophy_books(limit=args.limit, dry_run=args.dry_run)
        elif key in ("char-au-inquiries", "char-us-tribunals-oversight", "char-uk-inquiries"):
            n = fetch_inquiry_pages(key, limit=args.limit, dry_run=args.dry_run)
        elif key in ("char-safety-wildjailbreak", "char-safety-aegis", "char-safety-pku-nc"):
            n = fetch_hf_safety_source(key, dry_run=args.dry_run)
        else:
            n = write_manifest_stub(key, dry_run=args.dry_run)
        print(f"Fetched {key}: {n} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
