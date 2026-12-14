"""Wikisource (English) — open, Australian portal: public-domain Australian texts, no key needed (16 November).

The Wikisource API is MediaWiki's: `action=query&list=categorymembers` for the portal's pages, then
`prop=extracts&explaintext=1` for each page's plain text. The underlying works are public domain or the site's
CC BY-SA; the admission row says which. The gather runs it through the same intake gate (English, printed before
1930 where the record says so, the death rule where it can be checked, the held-out decks).

    uv run thorp gather wikisource --limit 20

The portal is `Portal:Australia`; the category walk starts at `Category:Australia` and its subcategories are
reachable by `cmtype=subcat` if wanted later. A page whose extract is short (a contents page, a licence) is
skipped and counted, never scored.
"""

from __future__ import annotations

import re

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "wikisource"
PREFIX = "ws-"
NAME = "Wikisource (English)"
API = "https://en.wikisource.org/w/api.php"
CATEGORIES = ("Category:Australia", "Category:Australian literature", "Category:Australian poetry",
              "Category:Australian short stories", "Category:Australian non-fiction books")
UA = "ThorpBooks/0.1 (https://github.com/Nothing-up/engine; book intake)"


def _get(params: dict) -> dict:
    """One API call, spaced and patient: Wikisource answers 429 to a client that asks faster than about one request
    every two seconds (21 November), so a 429 waits and asks again rather than ending the gather."""
    import time

    import httpx

    for attempt in range(6):
        time.sleep(2.0)
        r = httpx.get(API, params={**params, "format": "json"}, headers={"User-Agent": UA}, timeout=60, follow_redirects=True)
        if r.status_code != 429:
            break
        time.sleep(15 * (attempt + 1))
    r.raise_for_status()
    return r.json() or {}


def _members(category: str, limit: int | None, offset: int) -> tuple[list[str], list[str]]:
    """One category's pages and its subcategories (one level), keyless."""
    pages, subs, cont = [], [], {}
    while True:
        data = _get({"action": "query", "list": "categorymembers", "cmtitle": category, "cmlimit": 50, **cont})
        for m in ((data.get("query") or {}).get("categorymembers") or []):
            (subs if m.get("ns") == 14 else pages).append(m["title"])
        if "continue" not in data or (limit and len(pages) >= offset + limit):
            break
        cont = data["continue"]
    return pages, subs


def _category_pages(limit: int | None, offset: int) -> list[str]:
    """The pages under the portal's categories (one subcategory level), in order."""
    out: list[str] = []
    for category in CATEGORIES:
        pages, subs = _members(category, limit, offset)
        out += pages
        for sub in subs:
            subpages, _ = _members(sub, limit, offset)
            out += subpages
            if limit and len(out) >= offset + limit:
                break
        if limit and len(out) >= offset + limit:
            break
    seen, unique = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique[offset : offset + limit if limit else None]


def _extract(title: str) -> str:
    """The page's plain text (TextExtracts), or "" when the API does not return one."""
    data = _get({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title})
    pages = ((data.get("query") or {}).get("pages") or {})
    for page in pages.values():
        text = page.get("extract") or ""
        if text:
            return text
    return ""


def _parsed(title: str) -> str:
    """The page as Wikisource renders it, reduced to text (21 November): a work transcluded from its scans (the
    Universal Declaration, the Lieber Code) gives TextExtracts only its header, while the rendered page carries the
    whole text. Page numbers and the navigation header are dropped; the rest is the page's own words."""
    import html as _html

    data = _get({"action": "parse", "page": title, "prop": "text", "redirects": 1, "disablelimitreport": 1})
    h = (((data.get("parse") or {}).get("text") or {}).get("*")) or ""
    h = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", h, flags=re.S)
    h = re.sub(r'<(span|div)[^>]*class="[^"]*(pagenum|ws-noexport|wst-header|headertemplate)[^"]*"[^>]*>.*?</\1>', "",
               h, flags=re.S)
    h = re.sub(r"</(p|div|h\d|li|tr|dd|dt)>|<br\s*/?>", "\n", h)
    return _html.unescape(re.sub(r"<[^>]+>", "", h))


def _clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text or "")
    return text.strip()


class Wikisource:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, titles: str = "", **_):
        if titles:  # named pages (21 November: the Library's wings), not the Australian portal's walk
            yield from self._named(titles, limit, offset)
            return
        for title in _category_pages(limit, offset):
            text = _clean(_extract(title))
            if len(text) < 500:
                continue
            m = re.search(r"\b(1[5-9]\d{2})\b", title)
            yield BulkBook(
                ident=safe_id(title),
                title=title,
                authors="",  # the page's metadata carries it; the gate's title check still applies
                language="en",
                published=int(m.group(1)) if m else None,
                origin=f"https://en.wikisource.org/wiki/{title.replace(' ', '_')}",
                text=text,
                extra={"source": KEY, "page": title},
            )


    def _named(self, path: str, limit: int | None, offset: int):
        from nothingup.corpus.sources.bulk import read_titles

        for title, author, year in read_titles(path)[offset : offset + limit if limit else None]:
            text = _clean(_extract(title))
            if len(text) < 2000:  # a header over transcluded scans: read the rendered page instead
                text = _clean(_parsed(title))
            if len(text) < 500:
                continue
            yield BulkBook(
                ident=safe_id(title), title=title, authors=author, language="en", published=year,
                origin=f"https://en.wikisource.org/wiki/{title.replace(' ', '_')}", text=text,
                extra={"source": KEY, "page": title},
            )


register_bulk(Wikisource())
