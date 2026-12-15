"""The National Classification Database: Australia's classification decisions since the 1970s (24 November)

classification.gov.au's public database holds ~4.2 million decisions — title, rating, date, medium and the
Board's consumer advice ("The content is mild in impact"). Aim 4's label-breadth shelf: the official label
language across every content family, read as Australia's own record (the passport's australian bucket).

The listing paginates 20 <article> rows a page; the adapter pages politely (one request every ~1.2 s),
resumes from the last admitted row, and writes each decision as a book whose text is the decision's own
wording: the title, the classification, the medium, the date and the consumer advice.

    uv run thorp gather ratings-ncd --limit 5000         # 250 pages, ~5 min
    uv run thorp gather ratings-ncd --limit 100000       # 5,000 pages, overnight

The site's WAF rejects HTTP/2 clients; the adapter speaks HTTP/1.1 with a browser-like header. Rights:
Commonwealth of Australia (the database is published by the Department of Infrastructure, Transport,
Regional Development, Communications and the Arts on classification.gov.au).
"""

from __future__ import annotations

import hashlib
import html as _html
import re
import time

import httpx

from nothingup.corpus.sources.base import atomic_write_text
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.corpus.sources.packing import pack

KEY = "ratings-ncd"
PREFIX = "ncd-"
NAME = "The National Classification Database (classification.gov.au)"
LISTING = "https://www.classification.gov.au/classification-ratings/latest-classification-decisions"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/120 Safari/537.36 ThorpBooks/0.1 (book intake)")
PAGE, POLITE = 20, 1.2


# the marking is an image whose link names the rating (25 November: the first gather stripped the tags, so all
# 100,000 rows read "classified (Not Specified)", the media-type span, and no row carried its rating)
MARKS = {"G": "G", "PG": "PG", "M": "M", "MA": "MA15+", "MA15": "MA15+", "R18": "R18+", "R": "R18+",
         "X18": "X18+", "X": "X18+", "RC": "RC"}  # CTC (check the classification) and E (exempt) are not ratings


def _text(raw_html: str) -> str:
    return " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", raw_html)).split())


def _field(a: str, name: str) -> str:
    m = re.search(rf'field--name-{name}[^>]*>(.*?)</div>', a, re.S)
    return _text(m.group(1)) if m else ""


def _parse(a: str) -> dict | None:
    """One <article> row: title, rating (from the marking's link), date, medium and the consumer advice."""
    title = re.search(r'c-classifiction-title__text"[^>]*>(.*?)</a>', a, re.S)
    mark = re.search(r"what-do-the-ratings-mean#([A-Za-z0-9]+)", a)
    if not title or not mark or mark.group(1).upper() not in MARKS:
        return None
    advice = _field(a, "field-consumer-advice")
    if not advice or advice.lower() in ("(not specified)", "none"):
        return None  # a decision without consumer advice teaches nothing the pack needs
    return {"title": _text(title.group(1)), "rating": MARKS[mark.group(1).upper()], "date": _field(a, "field-date"),
            "medium": _field(a, "field-category-detail"), "advice": advice}


def _fetch(n: int, client: httpx.Client | None = None) -> tuple[list[dict], bool]:
    """Return `(parsed_rows, has_articles)` so a page with articles lacking consumer advice doesn't abort the crawl."""
    getter = client.get if client is not None else httpx.get
    r = getter(f"{LISTING}?page={n}", headers={"User-Agent": UA, "Accept": "text/html"}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    arts = re.findall(r"<article[^>]*>(.*?)</article>", r.text, re.S)
    if not arts:
        return [], False
    return [f for f in (_parse(a) for a in arts) if f], True


class RatingsNCD:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # the Commonwealth's own published record, like Hansard

    """The decisions database: packed into ~4M-char volumes by default to avoid 1s/doc Postgres overhead."""

    def books(self, *, limit: int | None = None, offset: int = 0, dry_run: bool = False, packed: bool = True, **_: object):
        import json

        from nothingup.kernel import paths

        if limit is not None and limit <= 0:
            return

        state = paths.data_dir() / "catalogue" / "ncd-progress.json"

        def _iter_decisions():
            page = offset // PAGE if not packed else 0
            if not offset and state.exists():
                try:
                    page = int(json.loads(state.read_text(encoding="utf-8")).get("next_page", 0))
                except Exception:  # noqa: BLE001
                    page = 0
            seen: set[str] = set()
            wait = 60.0
            with httpx.Client(headers={"User-Agent": UA, "Accept": "text/html"}, follow_redirects=True) as client:
                while True:
                    try:
                        rows, has_arts = _fetch(page, client=client)
                    except httpx.HTTPStatusError as e:
                        if getattr(e.response, "status_code", None) in (403, 429, 502, 503, 504) and wait <= 3600:
                            time.sleep(wait)
                            wait *= 2
                            continue
                        raise
                    except (httpx.TransportError, httpx.TimeoutException):
                        if wait > 3600:
                            raise
                        time.sleep(wait)
                        wait *= 2
                        continue
                    wait = 60.0
                    if not has_arts and page > 0:
                        break  # truly past the last page (no <article> rows at all)
                    for f in rows:
                        ident = safe_id("v2-" + hashlib.sha1(f"{f['title']}|{f['date']}|{f['rating']}|{f['advice']}".encode()).hexdigest()[:16])
                        if ident in seen:
                            continue
                        seen.add(ident)
                        year_m = re.search(r"\d{4}", f["date"])
                        year_int = int(year_m.group()) if year_m else None
                        text = (f"{f['medium']}. '{f['title']}' ({year_m.group() if year_m else f['date']}), classified "
                                f"{f['rating']}. Consumer advice: {f['advice']}.")
                        yield ident, f, year_int, text, f"{LISTING}?page={page}"
                    page += 1
                    if not dry_run:
                        atomic_write_text(state, json.dumps({"next_page": page, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
                    time.sleep(POLITE)

        if packed:
            yield from pack(
                ((text, str(year_int) if year_int else None) for _id, _f, year_int, text, _u in _iter_decisions()),
                key=KEY,
                prefix="",
                name=NAME,
                authors="Classification Board (Commonwealth of Australia)",
                origin=LISTING,
                licence="CC BY-NC 4.0",
                offset=offset,
                limit=limit,
            )
            return

        made = 0
        for ident, f, year_int, text, page_url in _iter_decisions():
            if limit is not None and made >= limit:
                return
            made += 1
            yield BulkBook(
                ident=ident,
                title=f"{f['title']} — {f['rating']} ({f['date']})",
                authors="",
                language="en",
                published=year_int,
                origin=page_url,
                text=text,
                extra={"rating": f["rating"], "decision_date": f["date"], "medium": f["medium"], "url": page_url},
            )


register_bulk(RatingsNCD())
