"""The National Office for Child Safety's website: Australia's own child-safe advice (28 November)

Justin, 28 November, agreeing the Safety wing's collection "A child's education and safety" for the 300M: "and
let's get the owed material". childsafety.gov.au is the Commonwealth's National Office for Child Safety (Attorney-
General's Department): the National Principles for Child Safe Organisations, the Commonwealth Child Safe Framework,
the National Strategy, and its guides for talking with children about body safety, a stage of childhood at a time.

Its copyright page (childsafety.gov.au/copyright, read 28/11/2026): "All material presented on this website is
provided under a Creative Commons Attribution 4.0 International licence", except the Coat of Arms, the National
Office's logo and content supplied by third parties. So only the Office's own pages are read, by a list of path
prefixes (ALLOWED): the institutions' own progress reports under /resources/ (third-party content), the translated
pages (not English), any page that says its text was adapted or reproduced with permission (the
conversation guides adapted from the Raising Children Network), the news, and the pages about the abuse itself, reports and offending (/about-child-sexual-abuse,
/make-report, the offending and harmful-sexual-behaviours services) are left out: this ship is child-safe and reads
the prevention, not the harm. robots.txt disallows every PDF and Word file, so the documents are not fetched; the
National Principles are read from their own web pages. Only each page's own text is kept; one request every two
seconds.

    uv run thorp gather childsafety --set modern --allow-unsigned
"""

from __future__ import annotations

import html
import re
import time

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "childsafety"
PREFIX = "childsafety-"
NAME = "National Office for Child Safety (childsafety.gov.au)"
SITEMAP = "https://www.childsafety.gov.au/sitemap.xml"
UA = "ThorpBooks/0.1 (book intake; CC BY 4.0 pages only)"
POLITE = 2.0
# the Office's own guidance: child-safe organisations, the framework and strategy, and talking with children
ALLOWED = (
    "/what-we-do/child-safe-organisations", "/what-we-do/lead-national-principles-child-safe-organisations",
    "/what-we-do/lead-commonwealth-child-safe-framework", "/what-we-do/national-strategy",
    "/what-we-do/education-and-awareness-raising", "/what-we-do/practice-guide-workers-and-organisations",
    "/having-conversations", "/storybook", "/minimum-practice-standards",
    "/resources/resources-children-and-young-people", "/resources/resources-parents-carers-and-family-members",
    "/resources/resources-organisations", "/resources/national-principles-child-safe-organisations",
    "/resources/speak-up-make-complaint",
)
# and the partners' own works (Teeny Tiny Stevies' songs, Jayneen Sanders' storybooks): third-party content
LEFT_OUT = ("social-media-tiles", "translated-information", "/one-talk-time/ads", "/one-talk-time/share-campaign",
            "teeny-tiny-stevies", "jayneen-sanders", "/storybook")
MIN_CHARS = 400
# a page that says its text is someone else's ("Content has been adapted from raisingchildren.net.au with permission")
# is third-party content, which the licence leaves out
THIRD_PARTY = re.compile(r"\b(adapted from|reproduced from|reproduced with|used with permission|with (their|the) permission|"
                         r"with permission)\b", re.I)
_MAIN = re.compile(r"<main\b.*?</main>", re.S | re.I)
_DROP = re.compile(r"<(script|style|noscript|svg|nav|header|footer|form|figure|video|iframe|button)\b.*?</\1>", re.S | re.I)
_BLOCK = re.compile(r"</?(p|div|li|h[1-6]|tr|br|section|article|ul|ol|table|blockquote)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")
_H1 = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.S | re.I)
_UPDATED = re.compile(r"(?:Last updated|Date updated|Updated)[:\s]*(?:\d{1,2}\s+\w+\s+)?(\d{4})", re.I)
_CHROME = {"Print page", "Print", "Share", "You are here", "Home", "On this page", "Back to top", "Close", "Menu"}


def _get(url: str) -> str:
    from nothingup.corpus.sources.base import http_get

    r = http_get(url, headers={"User-Agent": UA}, timeout=60, interval=POLITE)
    r.raise_for_status()
    return r.text


def _path(u: str) -> str:
    return re.sub(r"^https?://(www\.)?childsafety\.gov\.au", "", u).rstrip("/") or "/"


def allowed(path: str) -> bool:
    """A page the licence and this ship's rule both allow: under an ALLOWED prefix and not LEFT_OUT."""
    return any(path == a or path.startswith(a + "/") for a in ALLOWED) and not any(x in path for x in LEFT_OUT)


def urls() -> list[str]:
    """The sitemap's pages under ALLOWED, in the sitemap's order."""
    out, seen = [], set()
    for u in re.findall(r"<loc>([^<]+)</loc>", _get(SITEMAP)):
        u = html.unescape(u.strip())
        p = _path(u)
        if allowed(p) and p not in seen:
            seen.add(p)
            out.append(u)
    return out


def page_text(raw: str) -> tuple[str, str, int | None]:
    """(title, text, year updated) of one page: its <main>, past the side menu, with navigation, scripts, media and
    forms taken out, a block a line. The title is the page's <h1>, else its <title>."""
    m = _MAIN.search(raw)
    main = m.group(0) if m else raw
    main = re.sub(r'<[^>]+class="[^"]*au-side-nav[^"]*".*?</nav>', " ", main, flags=re.S | re.I)
    body = _DROP.sub(" ", main)
    h1 = _H1.search(main) or re.search(r"<title>(.*?)</title>", raw, re.S | re.I)
    title = " ".join(html.unescape(_TAG.sub(" ", h1.group(1))).split()) if h1 else ""
    title = re.sub(r"\s*\|\s*National Office for Child Safety\s*$", "", title)
    text = html.unescape(_TAG.sub(" ", _BLOCK.sub("\n", body)))
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in _CHROME]
    if lines and lines[0] == title:  # the heading is the book's title, not its first line
        lines = lines[1:]
    text = "\n".join(lines)
    up = _UPDATED.search(text)
    return title, text, int(up.group(1)) if up else None


class ChildSafety:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # the Commonwealth's own office: no single author, like eSafety

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        made = 0
        for u in urls()[offset:]:
            if limit is not None and made >= limit:
                return
            try:
                raw = _get(u)
            except Exception:  # noqa: BLE001 - a page that will not load is left for the next gather
                time.sleep(POLITE)
                continue
            title, text, year = page_text(raw)
            time.sleep(POLITE)
            if len(text) < MIN_CHARS or THIRD_PARTY.search(text):
                continue
            path = _path(u).strip("/") or "home"
            made += 1
            yield BulkBook(ident=safe_id(path.replace("/", "--")), title=title or path,
                           authors="National Office for Child Safety", language="en", published=year, origin=u,
                           text=text, extra={"source": KEY, "licence": "CC BY 4.0", "url": u})  # fmt: skip


register_bulk(ChildSafety())
