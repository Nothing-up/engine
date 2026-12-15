"""Land, food, water and energy: the open public works for the 300M's Knowledge wing (28 November 2026).

Justin, 28 November, of the Knowledge wing's room "Land, food, water and energy" (the environment, farming, water,
waste and energy: what a community needs to look after itself, in Australia and South Africa; it feeds the
Conversation wing's self-sufficiency talk): "start a Land, food, water and energy gather from those sources".

Two steps, so a slow site never holds the intake lock: `python -m thorp.sources.land_open fetch <family>` reads a
site politely (its robots.txt, its crawl-delay or one request every three seconds, whichever is longer) into
data/sources/land/<family>/docs.jsonl, a document a line; `thorp gather <key> --set modern --allow-unsigned` then
puts each document through the intake gate as a book. Nothing here writes the register.

    key            family  books                                           licence (each site's copyright page, read 28/11/2026)
    land-daff      daff    agriculture.gov.au's ABARES and agriculture-and-land pages, a page a book      CC BY 4.0
    land-ga        ga      Geoscience Australia's water, energy, earth-science and education pages        CC BY 4.0
    land-qld       qld     Business Queensland's farms, fishing and forestry, water and energy pages     CC BY 4.0
    land-usda      usda    USDA Farmers' Bulletins and Yearbooks of Agriculture (1895-1992), NAL's scans  public domain (US government works)
    land-fao-by    fao     FAO publications licensed CC BY (or CC0), English, one a book                  each item's own licence
    land-fao-nc    fao     FAO publications licensed CC BY-NC-SA 3.0 IGO, English, one a book             non-commercial: lab use only

How text is made, mechanically: an HTML page's <main> is reduced to its text with headings (`#`), lists and table
rows (`|`) kept (thorp/sources/tool_corpus.py's converter), and its header, footer, menus, forms, feedback boxes and
share buttons left out. A PDF is read for its text layer (pypdf; a scan with no text layer is left out), with page
numbers and the running heads and feet that repeat on most pages taken out and words broken across lines joined.
FAO's texts are the repository's own text layer of each PDF (DSpace's TEXT bundle). The Internet Archive's are its
OCR (`_djvu.txt`), cleaned as thorp/sources/archive.py cleans any scan. No sentence is written here: a book's only
words that are not its source's are its header, which names the work, where it came from and its licence, and that
it was converted (CC BY asks for a change to be indicated).

What is read, and what is not, by each site's own terms and not by choice here:
- agriculture.gov.au (DAFF, ABARES): CC BY 4.0 except the Coat of Arms, logos and third-party content; the ABARES
  library's PDFs (daff.ent.sirsidynix.net.au) are disallowed by that host's robots.txt, so only the web pages and
  any PDF on agriculture.gov.au itself are read, and a PDF only when its own text names CC BY.
- ga.gov.au: CC BY 4.0, except products with their own statements and third-party content.
- business.qld.gov.au: the Queensland Government's CC BY 4.0 (qld.gov.au/legal/copyright).
- A page that says its text is someone else's (reproduced or adapted with permission, third-party copyright, all
  rights reserved) is left out.
- FAO: only items whose own dc.rights.license is a Creative Commons licence without NoDerivatives; "NO CC LICENCE OR
  OTHER" (the meeting documents and most work before 2011) and any ND item are never read. FAO's crawl-delay is 10s.
- Left out entirely, with the reason: NSW DPI, Agriculture Victoria, Queensland DAF and PIRSA (a Cloudflare bot
  challenge; not bypassed), the Murray-Darling Basin Authority (refuses the request), the Bureau of Meteorology (its
  default terms are personal use and forbid scraping), CSIRO's site and WA DPIRD (all rights reserved), ARENA,
  DCCEEW, Your Home and energy.gov.au (robots.txt bars AI-training crawlers); South Africa's Department of
  Agriculture, Water Research Commission and ARC (all rights reserved, or no open licence) and Water and Sanitation
  (refuses the request).

    cd backend && uv run --no-sync --with pypdf python -m thorp.sources.land_open fetch daff
    uv run thorp gather land-daff --set modern --allow-unsigned
    python -m thorp.sources.land_open lists      # ships/lists/land-*-v1.csv from the register
    python -m thorp.sources.land_open count      # what each fetch holds
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.robotparser
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-11-28"
UA = "ThorpBooks/0.1 (book intake; openly licensed public works only; one request every few seconds)"
POLITE = 3.0  # seconds between requests to one host, unless its robots.txt asks for longer
MIN_CHARS = 1500  # a page shorter than this is a landing page or a menu
MAX_PDF_BYTES = 150_000_000
SPLIT_CHARS = 6_000_000  # a document longer than this is cut into parts of about 4M characters
PART_CHARS = 4_000_000
CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"


def root() -> Path:
    return paths.data_dir() / "sources" / "land"


# ------------------------------------------------------------------------------------------------ the sources

SITES: dict[str, dict] = {
    "daff": {
        "host": "www.agriculture.gov.au",
        "seeds": ["https://www.agriculture.gov.au/abares", "https://www.agriculture.gov.au/abares/products/insights",
                  "https://www.agriculture.gov.au/abares/research-topics",
                  "https://www.agriculture.gov.au/abares/forestsaustralia",
                  "https://www.agriculture.gov.au/agriculture-land"],
        "allow": ["/abares", "/agriculture-land"],
        "deny": ["/abares/careers", "/abares/conferences-events", "/abares/news", "/abares/data/weekly-commodity",
                 "/abares/products/weekly_update", "/event/", "/campaigns/", "/about/", "/search",
                 "/abares/products/release-schedule", "/abares/products/citations"],
        "max_pages": 6000,
    },
    "ga": {
        "host": "www.ga.gov.au",
        "seeds": ["https://www.ga.gov.au/scientific-topics/water", "https://www.ga.gov.au/scientific-topics/energy",
                  "https://www.ga.gov.au/scientific-topics/disciplines", "https://www.ga.gov.au/education"],
        "allow": ["/scientific-topics/water", "/scientific-topics/energy", "/scientific-topics/disciplines",
                  "/education"],
        "deny": ["/education/visit-our-education-centre", "/education/classroom-resources/education-resources"],
        "max_pages": 3000,
    },
    "qld": {
        "host": "www.business.qld.gov.au",
        "sitemap": "https://www.business.qld.gov.au/sitemap.xml",
        "seeds": [],
        "allow": ["/industries/farms-fishing-forestry", "/industries/mining-energy-water/water",
                  "/industries/mining-energy-water/energy"],
        "deny": ["/alerts", "/news", "/events", "/grants"],
        "max_pages": 4000,
    },
}

#: one gather key a source; `family` is the fetch it reads, `licences` the item licences it takes (FAO only)
SOURCES: dict[str, dict] = {
    "land-daff": {
        "family": "daff", "prefix": "land-daff-", "name": "Department of Agriculture, Fisheries and Forestry (ABARES)",
        "authors": "Department of Agriculture, Fisheries and Forestry", "rights": "cc-by-4.0",
        "publisher": "Department of Agriculture, Fisheries and Forestry (ABARES)", "licence": "CC BY 4.0",
        "licence_url": CC_BY_4, "by": "© Commonwealth of Australia (Department of Agriculture, Fisheries and Forestry).",
    },
    "land-ga": {
        "family": "ga", "prefix": "land-ga-", "name": "Geoscience Australia", "authors": "Geoscience Australia",
        "rights": "cc-by-4.0", "publisher": "Geoscience Australia", "licence": "CC BY 4.0", "licence_url": CC_BY_4,
        "by": "© Commonwealth of Australia (Geoscience Australia).",
    },
    "land-qld": {
        "family": "qld", "prefix": "land-qld-", "name": "Business Queensland (farms, fishing, forestry, water, energy)",
        "authors": "Queensland Government", "rights": "cc-by-4.0", "publisher": "Queensland Government (Business Queensland)",
        "licence": "CC BY 4.0", "licence_url": CC_BY_4, "by": "© The State of Queensland.",
    },
    "land-usda": {
        "family": "usda", "prefix": "land-usda-", "name": "USDA Farmers' Bulletins and Yearbooks of Agriculture",
        "authors": "United States Department of Agriculture", "rights": "public-domain-us-gov",
        "publisher": "United States Department of Agriculture (National Agricultural Library scans)",
        "licence": "public domain: a work of the United States Government (17 U.S.C. 105)", "licence_url": "",
        "by": "Scanned by the National Agricultural Library for the Internet Archive.",
    },
    "land-fao-by": {
        "family": "fao", "prefix": "land-fao-", "name": "FAO publications (CC BY)", "authors": "FAO",
        "rights": "cc-by", "publisher": "Food and Agriculture Organization of the United Nations (FAO)",
        "licence": "each item's own licence: CC BY 4.0 or CC BY 3.0 IGO (CC0 where so marked)", "licence_url": CC_BY_4,
        "by": "© FAO.", "licences": "by",
    },
    "land-fao-nc": {
        "family": "fao", "prefix": "land-fao-nc-", "name": "FAO publications (CC BY-NC-SA 3.0 IGO)", "authors": "FAO",
        "rights": "cc-by-nc-sa-3.0-igo", "publisher": "Food and Agriculture Organization of the United Nations (FAO)",
        "licence": "CC BY-NC-SA 3.0 IGO: non-commercial, share-alike (lab use only)",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/3.0/igo/", "by": "© FAO.", "licences": "nc",
    },
}

#: the lists the Library's Knowledge wing draws for the room (ships/lists/<name>), and the sources each holds
LISTS = {
    "lists/land-au-gov-v1.csv": ["land-daff", "land-ga", "land-qld"],
    "lists/land-usda-v1.csv": ["land-usda"],
    "lists/land-fao-by-v1.csv": ["land-fao-by"],
    "lists/land-fao-nc-v1.csv": ["land-fao-nc"],
    "lists/land-common-corpus-v1.csv": ["common-corpus-english:cce-books-land-", "common-corpus-english:cce-us-books-land-",
                                        "common-corpus-english:cce-loc-books-land-"],
}


# ------------------------------------------------------------------------------------------------ polite fetching

class Polite:
    """One session, robots.txt honoured per host, and a wait between requests to the same host."""

    def __init__(self, delay: float = POLITE, ua: str = UA):
        import httpx

        self.ua = ua
        self.s = httpx.Client(headers={"User-Agent": ua}, follow_redirects=False)
        self.delay = delay
        self.robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self.last: dict[str, float] = {}

    def _robots(self, host: str, scheme: str = "https"):
        if host not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.s.get(f"{scheme}://{host}/robots.txt", timeout=60)
                self.last[host] = time.time()
                if r.status_code >= 500 or r.status_code in (401, 403):
                    rp = None  # robots cannot be read: the host is not crawled
                elif r.status_code >= 400:
                    rp.parse([])
                else:
                    rp.parse(r.text.splitlines())
            except Exception:  # noqa: BLE001
                rp = None
            self.robots[host] = rp
        return self.robots[host]

    def allowed(self, url: str) -> bool:
        u = urlparse(url)
        rp = self._robots(u.netloc, u.scheme or "https")
        return bool(rp and rp.can_fetch(self.ua, url))

    def wait(self, host: str) -> None:
        rp = self.robots.get(host)
        cd = (rp.crawl_delay(self.ua) if rp else None) or 0
        gap = max(self.delay, float(cd))
        dt = time.time() - self.last.get(host, 0)
        if dt < gap:
            time.sleep(gap - dt)

    def close(self) -> None:
        self.s.close()

    def get(self, url: str, *, stream_max: int | None = None, retries: int = 3):
        """(status, content type, bytes, final url), or None when robots.txt disallows the url (including redirects)."""
        cur = url
        for _redir in range(6):
            if not self.allowed(cur):
                return None
            host = urlparse(cur).netloc
            resp_tuple = None
            for attempt in range(max(1, retries)):
                self.wait(host)
                try:
                    if stream_max:
                        buf = bytearray()
                        with self.s.stream("GET", cur, timeout=120) as r:
                            if r.is_redirect and r.headers.get("location"):
                                cur = urljoin(cur, r.headers["location"])
                                resp_tuple = "redirect"
                                break
                            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                                time.sleep(min(30.0, 2.0 * (2**attempt)))
                                continue
                            n = int(r.headers.get("Content-Length") or 0)
                            if n > stream_max:
                                return (413, r.headers.get("Content-Type", ""), b"", str(r.url))
                            for chunk in r.iter_bytes(1 << 16):
                                buf.extend(chunk)
                                if len(buf) > stream_max:
                                    return (413, r.headers.get("Content-Type", ""), b"", str(r.url))
                            return (r.status_code, r.headers.get("Content-Type", ""), bytes(buf), str(r.url))
                    r = self.s.get(cur, timeout=120)
                    if r.is_redirect and r.headers.get("location"):
                        cur = urljoin(cur, r.headers["location"])
                        resp_tuple = "redirect"
                        break
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                        time.sleep(min(30.0, 2.0 * (2**attempt)))
                        continue
                    return (r.status_code, r.headers.get("Content-Type", ""), r.content, str(r.url))
                except Exception as e:  # noqa: BLE001
                    if attempt < retries - 1:
                        time.sleep(min(30.0, 2.0 * (2**attempt)))
                        continue
                    return (0, str(e)[:200], b"", cur)
                finally:
                    self.last[host] = time.time()
            if resp_tuple != "redirect":
                break
        return (0, "too many redirects", b"", cur)


# ------------------------------------------------------------------------------------------------ HTML to text

#: a class or id token that marks furniture (matched a token at a time, so "layout-content sidebar-left" is kept)
_DROP_CLASS = re.compile(r"(?:^|\s)(?:[\w-]*-)?(breadcrumbs?|feedback|share|sharing|social|skip-link|skiplinks?|"
                         r"pagination|pager|visually-hidden|sr-only|print-link|back-to-top|in-page-nav|on-this-page|"
                         r"page-toc|side-?nav|cookie-banner|alert-bar|site-header|site-footer|page-rating|"
                         r"was-this-helpful)(?:-[\w-]*)?(?=\s|$)", re.I)  # fmt: skip
_DROP_ROLES = {"navigation", "banner", "contentinfo", "search", "complementary", "dialog"}
_CHROME_LINE = re.compile(r"^(print( page)?|share( this page)?|back to top|on this page|you are here:?|home|menu|"
                          r"close|skip( to)? .*|was this page helpful\??|yes|no|thanks for your feedback\.?|"
                          r"(page )?last (updated|reviewed|modified)[: ].*|content owner.*|published[: ].*|"
                          r"top of page|expand all|collapse all|download|subscribe.*)$", re.I)  # fmt: skip
_UPDATED = re.compile(r"(?:last (?:updated|reviewed|modified)|date published|published|updated)[:\s]*"
                      r"(?:\d{1,2}\s+\w+\s+|\w+\s+)?((?:19|20)\d{2})", re.I)  # fmt: skip
THIRD_PARTY = re.compile(r"\b(reproduced with (the )?permission|used with (the )?permission|adapted with permission|"
                         r"reproduced courtesy of|third[- ]party copyright|copyright (is )?(held|owned) by (?!the "
                         r"commonwealth|the state)|all rights reserved|not (licensed|available) under (a |the )?"
                         r"creative commons)\b", re.I)  # fmt: skip


def _page_parser():
    from nothingup.corpus.sources import tool_corpus, tool_corpus_markup

    class PageText(tool_corpus._HTMLText):
        """tool_corpus's converter, less a government page's furniture: header, footer, menus, forms, feedback."""

        def handle_starttag(self, tag, attrs):
            if not self.skip:
                a = dict(attrs)
                marks = f"{a.get('class') or ''} {a.get('id') or ''}"
                if (tag in ("header", "footer", "aside", "form", "nav") or a.get("role") in _DROP_ROLES
                        or a.get("aria-hidden") == "true" or _DROP_CLASS.search(marks)):  # fmt: skip
                    if tag not in tool_corpus_markup._VOID:
                        self.skip = [tag, 1]
                    return
            super().handle_starttag(tag, attrs)

    return PageText()


_MAIN = re.compile(r"<main\b.*</main>", re.S | re.I)
_H1 = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.S | re.I)
_TITLE = re.compile(r"<title>(.*?)</title>", re.S | re.I)
_TAGS = re.compile(r"<[^>]+>")


def _plain(s: str) -> str:
    import html as _html

    return " ".join(_html.unescape(_TAGS.sub(" ", s)).split())


def page_text(raw: str) -> tuple[str, str, int | None]:
    """(title, text, year updated) of a government page: its <main> (the whole body if it has none) as text."""
    m = _MAIN.search(raw)
    main = m.group(0) if m else raw
    h1 = _H1.search(main) or _TITLE.search(raw)
    title = _plain(h1.group(1)) if h1 else ""
    title = re.sub(r"\s*[|–-]\s*(Business Queensland|Geoscience Australia|Department of Agriculture.*|DAFF|"
                   r"agriculture\.gov\.au)\s*$", "", title)  # fmt: skip
    p = _page_parser()
    p.feed(main)
    p.close()
    text = re.sub("[\u200b\u200c\u200d\u00ad\ufeff]", "", p.text())
    up = _UPDATED.search(_plain(raw[-60000:])) or _UPDATED.search(text)
    lines = [ln for ln in text.splitlines() if not _CHROME_LINE.match(ln.strip().strip("#").strip())]
    if lines and lines[0].lstrip("# ").strip() == title:  # the heading is the book's title, not its first line
        lines = lines[1:]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    year = int(up.group(1)) if up else None
    return title, text, year if year and 1990 <= year <= 2027 else None


def links(raw: str, base: str) -> list[str]:
    out = []
    for h in re.findall(r"""href=["']([^"'#]+)""", raw, re.I):
        u = urljoin(base, h.strip())
        p = urlparse(u)
        if p.scheme in ("http", "https"):
            out.append(urlunparse((p.scheme, p.netloc, p.path, "", "", "")))
    return out


# ------------------------------------------------------------------------------------------------ PDF to text

_PAGE_NO = re.compile(r"^\s*(?:page\s*)?(?:\d{1,5}|[ivxlc]{1,5})(\s*(of|/)\s*\d+)?\s*$", re.I)
_CC_BY = re.compile(r"(creative commons attribution(?! ?-? ?(non ?commercial|no ?deriv))[^.]{0,40}(4\.0|3\.0|licen[cs]e)|"
                    r"creativecommons\.org/licenses/by/)", re.I)  # fmt: skip


def pdf_pages(data: bytes) -> list[str]:
    from pypdf import PdfReader

    r = PdfReader(io.BytesIO(data))
    out = []
    for pg in r.pages:
        try:
            out.append(pg.extract_text() or "")
        except Exception:  # noqa: BLE001 - one bad page does not lose the book
            out.append("")
    return out


def clean_pages(pages: list[str]) -> str:
    """The pages as one text: page numbers and the running heads and feet that repeat on a third of the pages or
    more are taken out, words broken across lines are joined, and a line that runs on into a lower-case one is
    joined to it."""
    norm = [[" ".join(ln.split()) for ln in p.splitlines()] for p in pages]
    freq = Counter(ln for p in norm for ln in set(p) if ln and len(ln) < 120)
    n = max(1, len(pages))
    repeat = {ln for ln, c in freq.items() if c >= 3 and c >= n / 3}
    out: list[str] = []
    for p in norm:
        for ln in p:
            if not ln:
                if out and out[-1] != "":
                    out.append("")
                continue
            if ln in repeat or _PAGE_NO.match(ln):
                continue
            if out and out[-1].endswith("-") and ln[:1].islower():
                out[-1] = out[-1][:-1] + ln
            elif out and out[-1] and not re.search(r"[.:;!?)\]]$", out[-1]) and ln[:1].islower():
                out[-1] += " " + ln
            else:
                out.append(ln)
        out.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def pdf_text(data: bytes) -> tuple[str, str, int]:
    """(text, the first pages' text for its licence, pages); text is '' for a scan with no text layer."""
    pages = pdf_pages(data)
    chars = sum(len(p.strip()) for p in pages)
    front = "\n".join(pages[:8]) + "\n" + "\n".join(pages[-3:])
    if not pages or chars / len(pages) < 300:
        return "", front, len(pages)
    return clean_pages(pages), front, len(pages)


# ------------------------------------------------------------------------------------------------ the cache

def _docs_path(family: str) -> Path:
    return root() / family / "docs.jsonl"


def _skips_path(family: str) -> Path:
    return root() / family / "skipped.jsonl"


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:  # a line cut short by a stop is read again next time
                continue
    return out


def ident_of(path: str) -> str:
    """A url path as a stable id, short enough for the register: a long one keeps a hash of the whole."""
    s = safe_id(path.strip("/").replace("/", "--") or "home", limit=400)
    return s if len(s) <= 100 else f"{s[:90]}-{hashlib.sha1(s.encode()).hexdigest()[:8]}"


# ------------------------------------------------------------------------------------------------ site crawls

def _in_scope(site: dict, url: str) -> bool:
    p = urlparse(url)
    if p.netloc != site["host"]:
        return False
    path = p.path.rstrip("/") or "/"
    if re.search(r"\.(jpe?g|png|gif|svg|zip|xlsx?|csv|docx?|pptx?|mp4|mp3|xml|json|kml|kmz)$", path, re.I):
        return False
    return (any(path == a or path.startswith(a + "/") for a in site["allow"])
            and not any(d in path for d in site["deny"]))  # fmt: skip


def _is_pdf_link(site: dict, url: str) -> bool:
    p = urlparse(url)
    return p.netloc == site["host"] and p.path.lower().endswith(".pdf")


def fetch_site(family: str, log=print, limit: int | None = None) -> None:
    """Read a site's pages in scope (and the PDFs they link on the same host) into its docs.jsonl. Resumable: the
    urls already read or skipped are not asked for again, and the links of the pages read rebuild the frontier."""
    site = SITES[family]
    pol = Polite()
    done = _read(_docs_path(family))
    skipped = _read(_skips_path(family))
    seen = {d["url"] for d in done} | {s["url"] for s in skipped}
    frontier: deque[str] = deque(site["seeds"])
    for d in done + skipped:
        frontier.extend(d.get("links", []))
    if site.get("sitemap"):
        st = pol.get(site["sitemap"])
        if st and st[0] == 200:
            frontier.extend(u.strip() for u in re.findall(r"<loc>([^<]+)</loc>", st[2].decode("utf-8", "replace")))
    queued: set[str] = set()
    pages = len([d for d in done if d["kind"] == "html"])
    pdfs_ok = True
    try:
        import pypdf  # noqa: F401
    except ImportError:
        pdfs_ok = False
        log("pypdf is not installed: PDFs are noted, not read (run under uv --with pypdf)")
    cap = limit if limit is not None else site["max_pages"]
    while frontier and pages < cap:
        url = frontier.popleft().strip().replace("http://", "https://", 1)
        if urlparse(url).path not in ("", "/"):
            url = url.rstrip("/")
        if url in seen or url in queued:
            continue
        queued.add(url)
        pdf = _is_pdf_link(site, url)
        if not pdf and not _in_scope(site, url):
            continue
        if pdf and not pdfs_ok:
            continue
        seen.add(url)
        got = pol.get(url, stream_max=MAX_PDF_BYTES if pdf else None)
        if got is None:
            _append(_skips_path(family), {"url": url, "why": "robots.txt disallows it"})
            continue
        status, ctype, body, final = got
        if status != 200:
            _append(_skips_path(family), {"url": url, "why": f"http {status} {ctype if not status else ''}".strip()})
            continue
        path = urlparse(url).path
        if pdf or "pdf" in ctype.lower():
            try:
                text, front, npages = pdf_text(body)
            except Exception as e:  # noqa: BLE001
                _append(_skips_path(family), {"url": url, "why": f"pdf unreadable: {str(e)[:120]}"})
                continue
            if not text:
                _append(_skips_path(family), {"url": url, "why": "no text layer (a scan)"})
                continue
            if not _CC_BY.search(front) or THIRD_PARTY.search(front):
                _append(_skips_path(family), {"url": url, "why": "the PDF does not itself name CC BY"})
                continue
            yr = re.search(r"©\s*(?:Commonwealth of Australia|State of Queensland|[A-Z][\w ]{2,60})\s*((?:19|20)\d{2})", front)
            title = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 8), Path(path).stem)[:200]
            _append(_docs_path(family), {"id": "pdf--" + ident_of(path), "url": url, "kind": "pdf", "title": title,
                                         "year": int(yr.group(1)) if yr else None, "pages": npages, "text": text})  # fmt: skip
            log(f"  pdf  {url} ({npages} pages, {len(text):,} chars)")
            continue
        if "html" not in ctype.lower():
            continue
        raw = body.decode("utf-8", "replace")
        out_links = [u for u in dict.fromkeys(links(raw, final)) if _in_scope(site, u) or _is_pdf_link(site, u)]
        frontier.extend(out_links)
        title, text, year = page_text(raw)
        pages += 1
        if len(text) < MIN_CHARS:
            _append(_skips_path(family), {"url": url, "why": f"short ({len(text)} chars)", "links": out_links})
            continue
        if THIRD_PARTY.search(text):
            _append(_skips_path(family), {"url": url, "why": "names third-party copyright", "links": out_links})
            continue
        _append(_docs_path(family), {"id": ident_of(path), "url": url, "kind": "html", "title": title or path,
                                     "year": year, "text": text, "links": out_links})  # fmt: skip
        if pages % 50 == 0:
            log(f"  {family}: {pages} pages read, {len(frontier)} in the frontier")
    log(f"{family}: done, {pages} pages read")


# ------------------------------------------------------------------------------------------------ USDA (Internet Archive)

USDA_COLLECTIONS = ("usda-yearbookofagriculture", "usda-farmersbulletin")
#: the National Agricultural Library's stamp on its scans, not the work's words
NAL_STAMP = re.compile(r"Histori[ce],?\s+archived\s+document\s+Do\s+not\s+assume\s+content\s+reflects\s+current\s+"
                       r"scientific\s+knowledge,?\s+policies,?\s+or\s+practices\.?", re.I)  # fmt: skip
_STOP = {"the", "and", "of", "to", "in", "is", "for", "that", "with", "be", "are", "on", "or", "as", "it", "by"}


def english(text: str) -> bool:
    """English by its commonest words, whatever the record's language field says (a scan's field can be wrong)."""
    words = re.findall(r"[a-zA-Z]+", text[:200_000].lower())
    return len(words) > 200 and sum(w in _STOP for w in words) / len(words) >= 0.12


def federal(creator: str, text: str) -> bool:
    """A work of the United States Government: issued by the USDA (or another federal body), not a translation
    or reprint by another publisher."""
    c = (creator or "").lower()
    head = text[:20000].lower()
    return ("united states" in c or "dept. of agriculture" in c or "department of agriculture" in c or not c) and \
        not re.search(r"translat(ed|ion) (by|into)|traducci[oó]n|copyright\s+(?:©\s*)?(19|20)\d\d\s+by", head)


def usda_items(pol: Polite) -> list[dict]:
    out = []
    for coll in USDA_COLLECTIONS:
        page = 1
        while True:
            url = ("https://archive.org/advancedsearch.php?q=collection%3A" + coll + "+AND+mediatype%3Atexts"
                   "&fl%5B%5D=identifier&fl%5B%5D=title&fl%5B%5D=year&fl%5B%5D=language&rows=500&page="
                   f"{page}&output=json&sort%5B%5D=identifier+asc")  # fmt: skip
            got = pol.get(url)
            if not got or got[0] != 200:
                break
            docs = json.loads(got[2])["response"]["docs"]
            out += [{**d, "collection": coll} for d in docs]
            if len(docs) < 500:
                break
            page += 1
    return out


def fetch_usda(log=print, limit: int | None = None) -> None:
    from nothingup.corpus.sources import archive

    pol = Polite()
    fam = "usda"
    seen = {d["ia"] for d in _read(_docs_path(fam))} | {s["ia"] for s in _read(_skips_path(fam)) if "ia" in s}
    items = usda_items(pol)
    log(f"usda: {len(items)} items in {', '.join(USDA_COLLECTIONS)}")
    n = 0
    for it in items:
        ident = it["identifier"]
        if ident in seen:
            continue
        if limit is not None and n >= limit:
            break
        n += 1
        lang = it.get("language")
        lang = (lang[0] if isinstance(lang, list) and lang else lang or "").lower()
        if lang and lang not in ("eng", "english", "en"):
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": f"in {lang}"})
            continue
        got = pol.get(f"https://archive.org/metadata/{ident}")
        if not got or got[0] != 200:
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": "no metadata"})
            continue
        md = json.loads(got[2])
        meta = md.get("metadata", {})
        files = [f for f in md.get("files", []) if f["name"].endswith("_djvu.txt")]
        if not files:
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": "no OCR text"})
            continue
        f = max(files, key=lambda x: int(x.get("size") or 0))
        if int(f.get("size") or 0) > 200_000_000:
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": "text over 200 MB"})
            continue
        got = pol.get(f"https://archive.org/download/{ident}/{f['name']}")
        if not got or got[0] != 200:
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": "text not served"})
            continue
        text = archive.clean(NAL_STAMP.sub("", got[2].decode("utf-8", "replace")))
        creator = archive._one(meta.get("creator"))
        if not english(text):
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": "not English"})
            continue
        if not federal(creator, text):
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}",
                                       "why": f"not plainly a federal work ({creator})"})  # fmt: skip
            continue
        if len(text) < 2000:
            _append(_skips_path(fam), {"ia": ident, "url": f"https://archive.org/details/{ident}", "why": "short"})
            continue
        title = archive._one(meta.get("title")) or ident
        _append(_docs_path(fam), {"id": ident, "ia": ident, "url": f"https://archive.org/details/{ident}",
                                  "kind": "ia", "title": title, "year": archive._year(meta), "series": it["collection"],
                                  "creator": creator, "text": text})  # fmt: skip
        log(f"  {ident}: {title[:70]} ({len(text):,} chars)")
    log("usda: done")


# ------------------------------------------------------------------------------------------------ FAO

FAO = "https://openknowledge.fao.org"
FAO_UA = "ThorpBooks/0.1"  # the repository renders an item's page (and its record) only for a plain agent string
FAO_PRIORITY = ("cd", "cc", "cb", "ca", "ce", "cf", "i")  # the CC-licensed years first (2019 on, then 2009-2018)


def fao_licence(value: str) -> str:
    """'by', 'nc' or '' (not read) for an item's dc.rights.license."""
    v = (value or "").upper().replace("-", " ")
    if not v.startswith("CC") or "ND" in v.split() or "NO CC" in v:
        return ""
    if "CC0" in v.replace(" ", "") or "ZERO" in v:
        return "by"
    return "nc" if "NC" in v.split() else "by"


def _fao_state(raw: str) -> dict:
    m = re.search(r'<script id="dspace-angular-state" type="application/json">(.*?)</script>', raw, re.S)
    if not m:
        return {}
    s = m.group(1)
    for a, b in (("&q;", '"'), ("&s;", "'"), ("&l;", "<"), ("&g;", ">"), ("&a;", "&")):
        s = s.replace(a, b)
    return json.loads(s)


def _walk(o) -> Iterator[dict]:
    if isinstance(o, dict):
        if o.get("type") in ("item", "bitstream"):
            yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def fao_item(raw: str, code: str) -> tuple[dict | None, list[dict]]:
    """The item a handle page is about (its metadata as {field: [values]}) and its TEXT bitstreams."""
    st = _fao_state(raw)
    item, texts = None, {}
    for o in _walk(st):
        md = o.get("metadata") or {}
        if o.get("type") == "item":
            uris = [x.get("value", "") for x in md.get("dc.identifier.uri", [])]
            if any(u.rstrip("/").endswith("/" + code) for u in uris):
                item = {k: [x.get("value") for x in v] for k, v in md.items()}
        elif o.get("bundleName") == "TEXT":
            name = o.get("_name") or o.get("name") or ""
            if name.lower().endswith(".pdf.txt") and name.lower().startswith(code.lower()):
                texts[o["uuid"]] = {"uuid": o["uuid"], "name": name, "size": o.get("sizeBytes") or 0}
    return item, sorted(texts.values(), key=lambda t: t["name"])


def fao_handles(pol: Polite) -> list[str]:
    codes = []
    got = pol.get(f"{FAO}/sitemap_index.xml")
    maps = re.findall(r"<loc>([^<]+)</loc>", got[2].decode()) if got and got[0] == 200 else []
    for sm in maps:
        g = pol.get(sm.strip())
        if g and g[0] == 200:
            codes += re.findall(r"/handle/20\.500\.14283/([A-Za-z0-9]+)</loc>", g[2].decode("utf-8", "replace"))
    en = [c for c in dict.fromkeys(codes) if c.endswith("en") and not c.startswith("n")]
    rank = {p: i for i, p in enumerate(FAO_PRIORITY)}
    return sorted(en, key=lambda c: (min((rank[p] for p in rank if c.startswith(p)), default=len(rank)), c))


def fetch_fao(log=print, limit: int | None = None) -> None:
    pol = Polite(ua=FAO_UA)
    fam = "fao"
    seen = {d["id"] for d in _read(_docs_path(fam))} | {s["id"] for s in _read(_skips_path(fam)) if "id" in s}
    hp = root() / fam / "handles.json"
    if hp.exists():
        codes = json.loads(hp.read_text())
    else:
        codes = fao_handles(pol)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps(codes))
    log(f"fao: {len(codes)} English handles to read, {len(seen)} already read")
    n = 0
    for code in codes:
        if code in seen:
            continue
        if limit is not None and n >= limit:
            break
        n += 1
        url = f"{FAO}/handle/20.500.14283/{code}"
        got = pol.get(url)
        if not got or got[0] != 200:
            _append(_skips_path(fam), {"id": code, "url": url, "why": f"page {got[0] if got else 'robots'}"})
            continue
        if b"dspace-angular-state" not in got[2]:  # the page came without its record: asked for again next run
            log(f"  {code}: the page came without its record")
            continue
        try:
            item, texts = fao_item(got[2].decode("utf-8", "replace"), code)
        except Exception as e:  # noqa: BLE001
            _append(_skips_path(fam), {"id": code, "url": url, "why": f"page unreadable: {str(e)[:100]}"})
            continue
        if not item:
            _append(_skips_path(fam), {"id": code, "url": url, "why": "no item record"})
            continue
        lic = (item.get("dc.rights.license") or [""])[0] or ""
        fam_lic = fao_licence(lic)
        lang = " ".join(item.get("dc.language.iso") or [])
        if not fam_lic:
            _append(_skips_path(fam), {"id": code, "url": url, "why": f"licence: {lic or 'none'}"})
            continue
        if "english" not in lang.lower() and "en" not in lang.lower().split():
            _append(_skips_path(fam), {"id": code, "url": url, "why": f"language: {lang}"})
            continue
        if not texts:
            _append(_skips_path(fam), {"id": code, "url": url, "why": "no text layer bitstream"})
            continue
        parts = []
        for t in texts:
            if t["size"] and t["size"] > 60_000_000:
                continue
            g = pol.get(f"{FAO}/server/api/core/bitstreams/{t['uuid']}/content")
            if g and g[0] == 200:
                parts.append(g[2].decode("utf-8", "replace"))
        text = clean_pages([p for part in parts for p in part.split("\f")]) if parts else ""
        if len(text) < 2000:
            _append(_skips_path(fam), {"id": code, "url": url, "why": "text not served or short"})
            continue
        yr = re.search(r"(19|20)\d{2}", " ".join(item.get("dc.date.issued") or []))
        _append(_docs_path(fam), {
            "id": code, "url": url, "kind": "fao", "title": (item.get("dc.title") or [code])[0],
            "year": int(yr.group(0)) if yr else None, "licence": lic, "family": fam_lic,
            "type": (item.get("dc.type") or [""])[0], "authors": "; ".join(item.get("dc.contributor.author") or []),
            "series": (item.get("dc.relation.ispartofseries") or [""])[0],
            "spatial": "; ".join(item.get("dc.coverage.spatial") or []), "text": text,
        })
        log(f"  {code} [{lic}] {(item.get('dc.title') or [''])[0][:70]} ({len(text):,} chars)")
    log("fao: done")


# ------------------------------------------------------------------------------------------------ the books

def header(key: str, title: str, url: str) -> str:
    s = SOURCES[key]
    lines = [title, f"Source: {url}", f"Publisher: {s['publisher']}",
             f"Licence: {s['licence']}" + (f" ({s['licence_url']})" if s["licence_url"] else "")]
    if s["by"]:
        lines.append(s["by"])
    lines.append("Changes: converted to plain text by Nothing Up: navigation, images and page furniture left out; "
                 "no words changed")
    return "\n".join(lines) + "\n\n"


def _parts(text: str) -> list[str]:
    if len(text) <= SPLIT_CHARS:
        return [text]
    out, cur, n = [], [], 0
    for para in text.split("\n\n"):
        if n + len(para) > PART_CHARS and cur:
            out.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(para)
        n += len(para) + 2
    if cur:
        out.append("\n\n".join(cur))
    return out


def books_of(key: str) -> Iterator[BulkBook]:
    s = SOURCES[key]
    want = s.get("licences")
    for d in sorted(_read(_docs_path(s["family"])), key=lambda d: d["id"]):
        if want and d.get("family") != want:
            continue
        authors = d.get("authors") or s["authors"]
        if key == "land-usda" and d.get("creator"):
            authors = d["creator"]
        parts = _parts(d["text"])
        for i, part in enumerate(parts, 1):
            title = d["title"] if len(parts) == 1 else f"{d['title']} · part {i} of {len(parts)}"
            ident = d["id"] if len(parts) == 1 else f"{d['id']}-part{i:02d}"
            yield BulkBook(ident=safe_id(ident), title=title, authors=authors, language="en", published=d.get("year"),
                           origin=d["url"], text=header(key, title, d["url"]) + part.strip() + "\n",
                           extra={"source": key, "licence": d.get("licence") or s["licence"], "url": d["url"],
                                  "kind": d.get("kind")})  # fmt: skip


class LandOpen:
    unsigned = True  # government and FAO works: no single author a page

    def __init__(self, key: str):
        self.key, self.prefix, self.name = key, SOURCES[key]["prefix"], SOURCES[key]["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        seen = 0
        for i, b in enumerate(books_of(self.key)):
            if i < offset:
                continue
            yield b
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in SOURCES:
    register_bulk(LandOpen(_key))
del _key


# ------------------------------------------------------------------------------------------------ the lists

def write_lists(log=print) -> dict[str, int]:
    """Each list from the register: one row a book, `local:<book id>`, in id order; written only when it has books."""
    import csv

    from nothingup.corpus import manifest

    books = manifest.all_books()
    out = {}
    for name, keys in LISTS.items():
        rows = []
        for k in keys:
            src, _, pre = k.partition(":")
            pre = pre or SOURCES[src]["prefix"]
            rows += [b for b in books if b.source == src and b.id.startswith(pre)]
        if not rows:
            continue
        path = paths.resolve(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["title", "author", "language", "family", "text"])
            for b in sorted(rows, key=lambda x: x.id):
                w.writerow([b.title, b.author, b.language or "en", "Germanic", f"local:{b.id}"])
        out[name] = len(rows)
        log(f"{name}: {len(rows)} books")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Land, food, water and energy: fetch, count, or write the lists")
    ap.add_argument("what", choices=["fetch", "count", "lists"])
    ap.add_argument("family", nargs="?", default="")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)  # noqa: E731
    if a.what == "lists":
        write_lists(log)
        return 0
    if a.what == "count":
        for key in SOURCES:
            n = chars = 0
            for b in books_of(key):
                n += 1
                chars += len(b.text)
            print(f"{key}: {n} books, {chars:,} chars, ~{int(chars * 0.25):,} tokens")
        return 0
    if a.family in SITES:
        fetch_site(a.family, log, a.limit)
    elif a.family == "usda":
        fetch_usda(log, a.limit)
    elif a.family == "fao":
        fetch_fao(log, a.limit)
    else:
        print(f"no family {a.family!r}: {', '.join([*SITES, 'usda', 'fao'])}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
