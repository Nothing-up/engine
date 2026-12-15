"""Trove — the National Library's digitised newspapers, through the v3 API (17 November).

Trove holds **more than 160 million newspaper articles** from close to 1,000 titles, with the OCR
text of the digitised pages. It is the only Australian source in the catalogue with the scale for a
100m corpus. It is also the most conditional:

- an **API key** is required (a Trove account and the application form; commercial use and
  full-text/AI harvesting get a higher review);
- the **API Terms of Use** extend to metadata; the rights to the digitised objects and their text
  are the content owners' — a full-text model corpus needs the Library's written agreement;
- articles are **unsigned** (a masthead, not an author), so the intake gate needs
  `--allow-unsigned` until the signed rule is adopted;
- at 160M articles the default API quota is not a bulk route: plan a harvest with the Library's
  approval (or the GLAM Workbench TroveHarvester), then feed the text here.

The adapter reads `/v3/result?category=newspaper&bulkHarvest=true&include=articletext`, follows the
`nextStart` cursor, and fetches `/v3/newspaper/<id>` only when a search record carries no text.

    NOTHINGUP_TROVE_KEY=... NOTHINGUP_TROVE_QUERY='markets date:[1830 TO 1840]' \\
        uv run thorp gather trove --limit 20 --allow-unsigned

`NOTHINGUP_TROVE_QUERY` is required: a corpus without a query is not a corpus. A title/date facet
(`l-title`, `l-decade`, `l-state`) can be added to the query or set in `NOTHINGUP_TROVE_QUERY`.
"""

from __future__ import annotations

import os
import time

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "trove"
PREFIX = "trove-"
NAME = "Trove (Australian newspapers)"
API = "https://api.trove.nla.gov.au/v3"
KEY_ENV = "NOTHINGUP_TROVE_KEY"
QUERY_ENV = "NOTHINGUP_TROVE_QUERY"
SLEEP_ENV = "NOTHINGUP_TROVE_SLEEP"
PAGE = 100  # the API's maximum per category
MIN_TEXT = 200


def _key() -> str:
    key = (os.environ.get(KEY_ENV) or "").strip()
    if not key:
        raise RuntimeError(
            f"{KEY_ENV} is not set: Trove needs an API key (a Trove account and the API application; "
            "full-text/AI harvesting needs the Library's review). https://trove.nla.gov.au/about/"
            "create-something/using-api"
        )
    return key


def _query() -> str:
    q = (os.environ.get(QUERY_ENV) or "").strip()
    if not q:
        raise RuntimeError(
            f"{QUERY_ENV} is not set: give the Trove search (e.g. 'markets date:[1830 TO 1840]' or a "
            "title/state facet); a corpus without a query is not a corpus."
        )
    return q


def _sleep() -> None:
    try:
        time.sleep(max(0.0, float(os.environ.get(SLEEP_ENV, "0.25"))))
    except ValueError:
        time.sleep(0.25)


def _get(url: str, params: dict) -> dict:
    import httpx

    from nothingup.corpus.sources.base import http_get

    # the key travels in the X-API-KEY header, which Trove's v3 API accepts as well as the `key` parameter: a
    # query string is logged by proxies and printed in exception text (18 November, audit 2.5)
    key = _key()
    params = {"encoding": "json", **params}
    try:
        interval = max(0.0, float(os.environ.get(SLEEP_ENV, "0.25")))
    except ValueError:
        interval = 0.25
    try:
        r = http_get(url, params=params, headers={"X-API-KEY": key}, timeout=120, interval=interval, retries=5)
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise httpx.HTTPError(str(e).replace(key, "***")) from None  # never the key in an exception, whichever way it got there
    return r.json() or {}


def _article_list(payload: dict) -> list[dict]:
    """The article records in a v3 search response, whatever the zone wrapper looks like."""
    response = payload.get("response") or {}
    out: list[dict] = []
    for zone in response.get("zone") or []:
        records = zone.get("records") or {}
        articles = records.get("article") or []
        if isinstance(articles, dict):
            articles = [articles]
        out += [a for a in articles if isinstance(a, dict)]
    return out


def _next_start(payload: dict) -> str | None:
    """The cursor for the next page, wherever v3 puts it."""
    response = payload.get("response") or {}
    for zone in response.get("zone") or []:
        records = zone.get("records") or {}
        if records.get("nextStart"):
            return str(records["nextStart"])
    if response.get("nextStart"):
        return str(response["nextStart"])
    return None


def _find_text(value) -> str:
    """The articleText field in a detail record (v3 nests it under article)."""
    if isinstance(value, dict):
        if isinstance(value.get("articleText"), str):
            return value["articleText"]
        for v in value.values():
            got = _find_text(v)
            if got:
                return got
    elif isinstance(value, list):
        for v in value:
            got = _find_text(v)
            if got:
                return got
    return ""


def _text(article: dict) -> str:
    from nothingup.corpus.sources.webtext import html_to_text

    text = article.get("articleText") or article.get("text") or ""
    if not (isinstance(text, str) and text.strip()):
        article_id = str(article.get("id") or "").strip()
        if not article_id:
            return ""
        detail = _get(f"{API}/newspaper/{article_id}", {"include": "articletext"})
        text = _find_text(detail)
    text = text.strip()
    if "<" in text and ">" in text:
        text = html_to_text(text)
    return text.strip()


class Trove:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # a masthead, not an author
    research_only = True  # full-text rights are the content owners'; the API terms cover metadata

    def books(self, *, limit: int | None = None, offset: int = 0, packed: bool = True, **_):
        from nothingup.corpus.sources.packing import pack

        if limit is not None and limit <= 0:
            return
        query = _query()

        def _iter_articles():
            start: str | None = "*"
            seen_cursors: set[str] = set()
            while start is not None and start not in seen_cursors:
                seen_cursors.add(start)
                payload = _get(
                    f"{API}/result",
                    {
                        "category": "newspaper",
                        "q": query,
                        "n": PAGE,
                        "s": start,
                        "bulkHarvest": "true",
                        "include": "articletext",
                    },
                )
                arts = _article_list(payload)
                if not arts:
                    break
                for article in arts:
                    status = str(article.get("status") or "").lower()
                    if status in ("coming soon", "withdrawn"):
                        continue
                    try:
                        text = _text(article)
                    except Exception:  # noqa: BLE001
                        continue
                    if len(text) < MIN_TEXT:
                        continue
                    yield article, text
                start = _next_start(payload)

        if packed:
            def _records():
                for article, text in _iter_articles():
                    title = str(article.get("heading") or article.get("title") or "Untitled article").strip()
                    date = str(article.get("date") or "")[:10] or None
                    yield f"== {title} ==\n\n{text}", date

            yield from pack(
                _records(),
                key=KEY,
                prefix="",
                name=NAME,
                authors="National Library of Australia (Trove newspapers)",
                origin="https://trove.nla.gov.au/",
                licence="Trove API Terms",
                offset=offset,
                limit=limit,
            )
            return

        seen = yielded = 0
        for article, text in _iter_articles():
            seen += 1
            if seen <= offset:
                continue
            date = str(article.get("date") or "")
            year = int(date[:4]) if date[:4].isdigit() else None
            ident = str(article.get("id") or "").strip()
            if not ident:
                continue
            title = str(article.get("heading") or article.get("title") or "Untitled article").strip()
            origin = str(article.get("troveUrl") or f"https://trove.nla.gov.au/ndp/del/article/{ident}")
            yield BulkBook(
                ident=safe_id(ident),
                title=title,
                authors="",
                language="en",
                published=year,
                origin=origin,
                text=text,
                extra={"source": KEY, "research_only": True, "licence": "Trove API Terms"},
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return


register_bulk(Trove())
