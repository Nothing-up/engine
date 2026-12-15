"""The eSafety Commissioner's website: Australia's own advice on online harm (26 November)

Justin, 26 November: "The three Australian" (to fill the 70m's Safety wing toward 5%: the Classification Board's
decisions, teacher-rated Australian passages, and Australia's own safety writing). esafety.gov.au is the
Commonwealth's online safety regulator: cyberbullying, image-based abuse, adult cyber abuse, illegal and restricted
content, and advice for parents, educators, young people, seniors and First Nations communities.

Its copyright page (about-us/corporate-documents/disclaimer-copyright, last updated 27/10/2026): "Unless we tell you
otherwise, everything on this website is provided under a Creative Commons Attribution 4.0 International (CC BY 4.0)
licence", except the Coat of Arms, the eSafety logo, trademarks, third-party content, videos, images and songs,
eSafety's 'who we are' webpages, and The eSafety Guide. So the pages under /key-topics/esafety-guide/ (225) and every
/about-us/ page (57; the 'who we are' pages among them) are left out; only each page's own text is kept, not its
images or video. robots.txt allows these pages; one request every two seconds.

    uv run thorp gather esafety --set modern
"""

from __future__ import annotations

import html
import re
import time

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "esafety"
PREFIX = "esafety-"
NAME = "eSafety Commissioner (esafety.gov.au)"
SITEMAP = "https://www.esafety.gov.au/sitemap.xml"
UA = "ThorpBooks/0.1 (book intake; CC BY 4.0 pages only)"
POLITE = 2.0
# the licence's exceptions, and robots.txt's disallowed paths that a sitemap could still name
LEFT_OUT = ("/key-topics/esafety-guide", "/about-us", "/search", "/downloads", "/user", "/admin", "/node/add",
            "/form-outage", "/educators/training-for-professionals/teachers-professional-learning-program/quiz")
THIRD_PARTY = re.compile(
    r"(?:©|copyright\s+\d{4}|reproduced\s+with\s+permission|third[\s-]?party\s+copyright|all\s+rights\s+reserved)",
    re.I,
)
_NON_HTML_EXT = (".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".zip", ".mp4", ".mp3", ".png", ".jpg", ".jpeg")
MIN_CHARS = 400
_MAIN = re.compile(r"<main\b.*?</main>", re.S | re.I)
_DROP = re.compile(r"<(script|style|noscript|svg|nav|header|footer|aside|button|form|figure|video|iframe)\b.*?</\1>", re.S | re.I)
_BLOCK = re.compile(r"</?(p|div|li|h[1-6]|tr|br|section|article|ul|ol|table|blockquote)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")
_H1 = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.S | re.I)
_UPDATED = re.compile(r"Last updated:\s*(\d{1,2})/(\d{1,2})/(\d{4})")


def _get(url: str) -> str:
    from nothingup.corpus.sources.base import http_get

    r = http_get(url, headers={"User-Agent": UA}, timeout=60, interval=POLITE)
    r.raise_for_status()
    return r.text


def urls() -> list[str]:
    """The sitemap's pages, less the licence's exceptions and robots.txt's disallowed paths, in the sitemap's order."""
    got = re.findall(r"<loc>([^<]+)</loc>", _get(SITEMAP))
    out, seen = [], set()
    for u in got:
        u = html.unescape(u.strip())
        path = re.sub(r"^https?://(www\.)?esafety\.gov\.au", "", u) or "/"
        if any(path == x or path.startswith(x.rstrip("/") + "/") for x in LEFT_OUT) or path in seen:
            continue
        if path.lower().split("?", 1)[0].endswith(_NON_HTML_EXT):
            continue
        seen.add(path)
        out.append(u)
    return out


def page_text(raw: str) -> tuple[str, str, int | None]:
    """(title, text, year last updated) of one page: its <main> from the node's own content (past the sidebar of
    section links), with navigation, scripts, media and forms taken out, a block a line. The title is the page's
    <h1>, else its <title>."""
    m = _MAIN.search(raw)
    main = m.group(0) if m else raw
    at = main.find("node__content")  # the page's own text: the sidebar of section links comes before it
    if at > 0:
        main = main[main.rfind("<", 0, at):]
    body = _DROP.sub(" ", main)
    h1 = _H1.search(m.group(0) if m else raw) or re.search(r"<title>(.*?)</title>", raw, re.S | re.I)
    title = " ".join(html.unescape(_TAG.sub(" ", h1.group(1))).split()).removesuffix(" | eSafety Commissioner") if h1 else ""
    text = _BLOCK.sub("\n", body)
    text = html.unescape(_TAG.sub(" ", text))
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in ("Print or Save", "Share", "Share to Facebook", "Share to X")]
    # a page whose section menu sits inside its content opens with it: a run of four or more short lines (link
    # titles, none ending like a sentence) before the first sentence is dropped
    first = next((i for i, ln in enumerate(lines) if len(ln.split()) >= 8 and ln.rstrip()[-1:] in ".?!:"), 0)
    if first >= 4 and all(len(ln.split()) <= 14 and ln.rstrip()[-1:] not in ".?!:" for ln in lines[:first]):
        lines = lines[first:]
    text = "\n".join(lines)
    up = _UPDATED.search(text)
    return title, text, int(up.group(3)) if up else None


class ESafety:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = True  # the Commonwealth's own regulator: no single author, like Hansard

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
            if len(text) < MIN_CHARS or THIRD_PARTY.search(text):
                continue
            path = re.sub(r"^https?://(www\.)?esafety\.gov\.au/", "", u).strip("/") or "home"
            made += 1
            yield BulkBook(ident=safe_id(path.replace("/", "--")), title=title or path, authors="eSafety Commissioner",
                           language="en", published=year, origin=u, text=text,
                           extra={"source": KEY, "licence": "CC BY 4.0", "url": u})  # fmt: skip


register_bulk(ESafety())
