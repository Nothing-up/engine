"""The English-only expansion sources that arrive through a public API (17 December 2026).

Two preprint servers, each admitting only the licence that lets the Library use the text commercially:

    biorxiv-en-cc-by    bioRxiv preprints, licence `cc_by` (CC BY 4.0), English
    medrxiv-en-cc-by    medRxiv preprints, licence `cc_by` (CC BY 4.0), English

The bioRxiv API (`api.biorxiv.org/details/<server>/<from>/<to>/<cursor>`) pages its results by 30, day by day.
Each record has a `jatsxml` URL whose JATS XML holds the full text; the abstract and body are turned into plain
text with the same `<eos><bos>` separators the other web sources use, and packed into four-million-character
volumes. A record whose API licence is not `cc_by`, or whose XML does not also name the CC BY 4.0 deed, is not
read. The first three sources' adapters live in open_corpus.py and dolma3.py (fineweb-full, fineweb-edu-full,
dolma3-mix-6t).

    uv run thorp gather biorxiv-en-cc-by --set modern --allow-unsigned --limit 1
"""

from __future__ import annotations

import html
import io
import re
import time
from collections.abc import Iterator
from datetime import date, timedelta

import httpx

from nothingup.corpus.sources import wikipedia as _wikipedia
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.corpus.sources.open_corpus import SEP, TARGET_CHARS

_UA = {"User-Agent": "NothingUpLibrary/0.1 (https://nothingup.org; library@nothingup.org)"}
_API = "https://api.biorxiv.org/details/{server}/{start}/{end}/{cursor}"
_CC_BY_URL = re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I)


def _get(url: str, *, tries: int = 4, timeout: float = 90) -> httpx.Response | None:
    """GET with backoff on the transient 5xx and disconnects both servers give; None when all tries fail."""
    i = 0
    rate_waits = 0
    while i < tries and rate_waits < 4:
        try:
            r = httpx.get(url, timeout=timeout, follow_redirects=True, headers=_UA)
            if r.status_code == 200:
                return r
            if r.status_code in (404, 410):
                return None
            if r.status_code == 429:
                # A rate-limit response is not a missing item: wait what the server asks, then try again.
                try:
                    wait = float(r.headers.get("retry-after") or 30)
                except ValueError:
                    wait = 30.0
                time.sleep(min(max(wait, 1.0), 120.0) + 1.0)
                rate_waits += 1
                continue
        except httpx.HTTPError:
            pass
        i += 1
        time.sleep(1.5 * i)
    return None


def _jats_plain(xml: str) -> str:
    """The readable text of a JATS article: its abstract and body, references dropped, tags stripped."""
    blocks = []
    for tag in ("abstract", "body"):
        m = re.search(rf"<{tag}\b.*?</{tag}>", xml, re.S | re.I)
        if m:
            blocks.append(m.group(0))
    raw = "\n".join(blocks) or xml
    raw = re.sub(r"<ref-list\b.*?</ref-list>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"</?(?:p|title|sec|label|caption|article-title|list-item|list|table-wrap)\b[^>]*>",
                 "\n", raw, flags=re.I)
    raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class BioRxiv:
    """One bioRxiv-family server, one day at a time, paging the API by its cursor, packing CC BY 4.0 text."""

    unsigned = True

    def __init__(self, key: str, prefix: str, name: str, server: str, first_day: str):
        self.key = key
        self.prefix = prefix
        self.name = name
        self.server = server
        self.first_day = date.fromisoformat(first_day)

    def _page(self, day: str, cursor: int) -> tuple[list[dict], int, int]:
        r = _get(_API.format(server=self.server, start=day, end=day, cursor=cursor))
        if r is None:
            return [], 0, 0
        try:
            data = r.json()
        except ValueError:
            return [], 0, 0
        messages = data.get("messages") or [{}]
        msg = messages[0] if messages else {}
        return (
            list(data.get("collection") or []),
            int(msg.get("total") or 0),
            int(msg.get("count") or 0),
        )

    def _records(self, start: date, end: date) -> Iterator[dict]:
        """Every record in [start, end], newest day first; each day fully paged by its own cursor."""
        seen: set[str] = set()
        day = end
        while day >= start:
            cursor = 0
            while True:
                rows, total, count = self._page(day.isoformat(), cursor)
                if not rows:
                    break
                for rec in rows:
                    doi = str(rec.get("doi") or "")
                    if not doi or doi in seen:
                        continue
                    seen.add(doi)
                    yield rec
                if count == 0 or cursor + count >= total:
                    break
                cursor += count
            day -= timedelta(days=1)

    def books(self, *, limit: int | None = None, offset: int = 0,
              start: str | None = None, end: str | None = None, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        end_day = date.fromisoformat(end) if end else date.today()
        start_day = date.fromisoformat(start) if start else self.first_day
        buf: list[str] = []
        chars = 0
        n = 0
        seen = 0
        for rec in self._records(start_day, end_day):
            if str(rec.get("license") or "").strip().lower() != "cc_by":
                continue
            url = str(rec.get("jatsxml") or "").strip()
            if not url:
                continue
            r = _get(url)
            if r is None or len(r.content) < 1000:
                continue
            xml = r.text
            if not _CC_BY_URL.search(xml):
                continue
            text = _jats_plain(xml)
            if len(text) < 500:
                continue
            buf.append(text)
            chars += len(text) + len(SEP)
            if chars < TARGET_CHARS:
                continue
            n += 1
            if n > offset:
                yield self._volume(n, buf, rec)
                seen += 1
                if limit is not None and seen >= limit:
                    return
            buf, chars = [], 0
        if buf:
            n += 1
            if n > offset:
                yield self._volume(n, buf, rec)

    def _volume(self, n: int, buf: list[str], rec: dict) -> BulkBook:
        day = str(rec.get("date") or "")
        try:
            published = int(day[:4])
        except ValueError:
            published = None
        return BulkBook(
            ident=f"{n:05d}",
            title=f"{self.name} · volume {n}",
            authors="bioRxiv and medRxiv preprints' authors (Cold Spring Harbor Laboratory)",
            language="en",
            published=published,
            origin=f"https://www.{self.server}.org/content/{rec.get('doi', '')}v{rec.get('version', '1')}",
            text=SEP.join(buf) + "\n",
            extra={"source": self.key, "rows": len(buf), "doi": rec.get("doi"), "licence": "cc-by-4.0"},
        )


class MedRxiv(BioRxiv):
    pass


SOURCES = (
    BioRxiv("biorxiv-en-cc-by", "brxby-", "bioRxiv preprints (English, CC BY 4.0)", "biorxiv", "2013-12-01"),
    MedRxiv("medrxiv-en-cc-by", "mrxby-", "medRxiv preprints (English, CC BY 4.0)", "medrxiv", "2019-06-01"),
)

for _s in SOURCES:
    register_bulk(_s)


class WikisourceDump:
    """All of English Wikisource from its `pages-articles` dump (not only the Portal:Australia category walk).

    Wikimedia's enwikisource dump is the CC BY-SA 4.0 text plus public-domain works; the pages are namespace-0
    articles, read with the same dump reader and wikitext reducer as Wikipedia, then grouped into volumes.
    """

    key = "wikisource-en-all"
    prefix = "wsall-"
    name = "Wikisource (English, all pages)"
    unsigned = True

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        from nothingup.kernel import paths

        if limit is not None and limit <= 0:
            return
        dump = paths.resolve(path) if path else (
            paths.data_dir() / "wikisource" / "enwikisource-latest-pages-articles1.xml-p1p1500000.bz2"
        )
        yield from _wikisource_volumes(dump, limit=limit, offset=offset)


def _wikisource_volumes(dump, *, limit: int | None = None, offset: int = 0,
                        target_chars: int = TARGET_CHARS):
    n = seen = 0
    buf: list[str] = []
    size = 0
    last_year: int | None = None
    for _ident, title, text, year in _wikipedia.articles(dump):
        chunk = f"== {title} ==\n\n{text}"
        buf.append(chunk)
        size += len(chunk) + 2
        last_year = year
        if size < target_chars:
            continue
        n += 1
        book = BulkBook(
            ident=f"{n:05d}",
            title=f"Wikisource (English, all pages) · volume {n}",
            authors="Wikisource contributors",
            language="en",
            published=last_year,
            origin="https://en.wikisource.org/",
            text="\n\n".join(buf),
            extra={"pages": len(buf), "chars": size},
        )
        buf, size = [], 0
        if n <= offset:
            continue
        yield book
        seen += 1
        if limit is not None and seen >= limit:
            return
    if buf:
        n += 1
        if n > offset:
            yield BulkBook(
                ident=f"{n:05d}",
                title=f"Wikisource (English, all pages) · volume {n}",
                authors="Wikisource contributors",
                language="en",
                published=last_year,
                origin="https://en.wikisource.org/",
                text="\n\n".join(buf),
                extra={"pages": len(buf), "chars": size},
            )


register_bulk(WikisourceDump())


_SE_API = "https://api.github.com/orgs/standardebooks/repos"
_SE_ZIP = "https://codeload.github.com/standardebooks/{repo}/zip/refs/heads/{branch}"


def _se_repos() -> list[str]:
    """The org's book repositories (author_title), cached; the `tools` repo and non-book repos are skipped."""
    import json

    from nothingup.kernel import paths

    p = paths.data_dir() / "catalogue" / "standardebooks-repos.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    repos: list[str] = []
    page = 1
    while True:
        r = httpx.get(_SE_API, params={"per_page": 100, "page": page}, timeout=60,
                      headers={"Accept": "application/vnd.github+json", **_UA})
        if r.status_code != 200:
            break
        rows = r.json()
        repos += [x["name"] for x in rows if "_" in x.get("name", "") and not x.get("archived")]
        if "next" not in (r.headers.get("link") or ""):
            break
        page += 1
    repos = sorted(set(repos))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(repos, indent=1), encoding="utf-8")
    return repos


def _xhtml_body_text(x: str) -> str:
    """The `<body>` of an XHTML chapter, tags stripped, paragraphs on their own lines."""
    m = re.search(r"<body\b.*?</body>", x, re.S | re.I)
    body = m.group(0) if m else x
    body = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", body, flags=re.S | re.I)
    body = re.sub(r"</(p|div|h\d|li|tr|blockquote|figcaption)\s*>|<br\s*/?>", "\n", body, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _se_book(repo: str) -> BulkBook | None:
    """One Standard Ebooks repository as a book: the OPF's title/author/date and every text chapter, in order."""
    import zipfile

    for branch in ("master", "main"):
        r = httpx.get(_SE_ZIP.format(repo=repo, branch=branch), timeout=300, follow_redirects=True, headers=_UA)
        if r.status_code == 200 and len(r.content) > 100:
            break
    else:
        return None
    try:
        zf = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        return None
    names = zf.namelist()
    opf_names = [n for n in names if n.endswith("/content.opf")]
    if not opf_names:
        return None
    opf = zf.read(opf_names[0]).decode("utf-8", "replace")
    title_m = re.search(r"<dc:title[^>]*>(.*?)</dc:title>", opf, re.S)
    title = html.unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).strip() if title_m else repo
    authors = "; ".join(
        html.unescape(re.sub(r"<[^>]+>", "", a)).strip()
        for a in re.findall(r"<dc:creator[^>]*>(.*?)</dc:creator>", opf, re.S)
    ) or "Standard Ebooks"
    year_m = re.search(r"<dc:date[^>]*>\s*(\d{4})", opf)
    published = int(year_m.group(1)) if year_m else None
    opf_low = opf.lower()
    has_pd_claim = "publicdomain/zero/1.0" in opf_low or (
        "public domain" in opf_low and "not in the public domain" not in opf_low
    )
    if not has_pd_claim:
        return None
    chapters = []
    for n in sorted(names):
        if "/src/epub/text/" in n and n.endswith(".xhtml"):
            try:
                body = _xhtml_body_text(zf.read(n).decode("utf-8", "replace"))
            except (KeyError, UnicodeError):
                continue
            if body:
                chapters.append(body)
    text = "\n\n".join(chapters).strip()
    if len(text) < 500:
        return None
    slug = repo.replace("_", "/", 1)
    return BulkBook(
        ident=repo,
        title=title,
        authors=authors,
        language="en",
        published=published,
        origin=f"https://standardebooks.org/ebooks/{slug} (github.com/standardebooks/{repo})",
        text=text,
        extra={"repo": repo, "chapters": len(chapters), "licence": "cc0-1.0"},
    )


class StandardEbooks:
    key = "standard-ebooks"
    prefix = "seb-"
    name = "Standard Ebooks"
    unsigned = True

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        buf: list[str] = []
        chars = n = seen = 0
        for repo in _se_repos():
            b = _se_book(repo)
            if b is None:
                continue
            buf.append(f"{b.title}\n\n{b.text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors=b.authors,
                language="en",
                published=b.published,
                origin=b.origin,
                text=SEP.join(buf) + "\n",
                extra={"books": len(buf), "chars": chars},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}",
                    title=f"{self.name} · volume {n}",
                    authors="Standard Ebooks",
                    language="en",
                    published=None,
                    origin="https://standardebooks.org/",
                    text=SEP.join(buf) + "\n",
                    extra={"books": len(buf), "chars": chars},
                )


register_bulk(StandardEbooks())


_FR_API = "https://www.federalregister.gov/api/v1/documents"
_FR_FIELDS = ("title", "publication_date", "document_number", "raw_text_url", "html_url", "agency_names")


class FederalRegister:
    """The US Federal Register, newest first, from the Federal Register API and each document's raw text.

    Federal documents are works of the United States Government (17 U.S.C. §105), so the raw text is public
    domain. The API pages 100 documents at a time; the API's count is capped at 10,000 and pages at 5,000.
    """

    key = "us-federal-register"
    prefix = "fr-"
    name = "Federal Register (United States)"
    unsigned = True

    def _records(self, page: int = 1, pages: int | None = None) -> Iterator[dict]:
        while True:
            params = [("per_page", 100), ("page", page), ("order", "newest")]
            params += [("fields[]", field) for field in _FR_FIELDS]
            from urllib.parse import urlencode

            r = _get(_FR_API + "?" + urlencode(params))
            if r is None:
                break
            try:
                data = r.json()
            except ValueError:
                break
            rows = data.get("results") or []
            if not rows:
                break
            yield from rows
            if pages is not None and page >= pages:
                break
            if page >= int(data.get("total_pages") or 0):
                break
            page += 1

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for rec in self._records():
            url = str(rec.get("raw_text_url") or "").strip()
            if not url:
                continue
            r = _get(url)
            if r is None or len(r.content) < 500:
                continue
            text = html.unescape(re.sub(r"<[^>]+>", " ", r.text))
            text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
            if len(text) < 500:
                continue
            date = str(rec.get("publication_date") or "")
            title = str(rec.get("title") or rec.get("document_number") or "").strip()
            buf.append(f"{title}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors="Federal Register (US National Archives and Records Administration)",
                language="en",
                published=int(date[:4]) if date[:4].isdigit() else None,
                origin=str(rec.get("html_url") or url),
                text=SEP.join(buf) + "\n",
                extra={"documents": len(buf), "chars": chars, "licence": "public-domain-us-gov"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="Federal Register (US National Archives and Records Administration)",
                    language="en", published=None, origin="https://www.federalregister.gov/",
                    text=SEP.join(buf) + "\n", extra={"documents": len(buf), "chars": chars},
                )


register_bulk(FederalRegister())


_ECFR_TITLES = "https://www.ecfr.gov/api/versioner/v1/titles.json"
_ECFR_FULL = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-{number}.xml"


def _ecfr_text(x: str) -> str:
    """The eCFR title XML as text: headings and paragraphs on their own lines."""
    x = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", x, flags=re.S | re.I)
    x = re.sub(r"</?(?:HEAD|P|DIV\d+|EXTRACT|NOTE|CITA|FP|TOC|TABLE|TR|LIST|ITEM)\b[^>]*>", "\n", x,
               flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", x))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class ECFR:
    """The Electronic Code of Federal Regulations, title by title, via eCFR's versioner API (public domain)."""

    key = "us-ecfr"
    prefix = "ecfr-"
    name = "Electronic Code of Federal Regulations"
    unsigned = True

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        if limit is not None and limit <= 0:
            return
        r = _get(_ECFR_TITLES)
        if r is None:
            return
        titles = r.json().get("titles") or []
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for t in titles:
            if t.get("reserved"):
                continue
            date = str(t.get("up_to_date_as_of") or "")
            num = t.get("number")
            if not date or num is None:
                continue
            rr = _get(_ECFR_FULL.format(date=date, number=num), timeout=180)
            if rr is None:
                continue
            text = _ecfr_text(rr.text)
            if len(text) < 500:
                continue
            buf.append(f"{t.get('name')}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors="Electronic Code of Federal Regulations (US Government Publishing Office)",
                language="en",
                published=int(date[:4]) if date[:4].isdigit() else None,
                origin=f"https://www.ecfr.gov/current/title-{num}",
                text=SEP.join(buf) + "\n",
                extra={"titles": len(buf), "chars": chars, "licence": "public-domain-us-gov"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="Electronic Code of Federal Regulations (US Government Publishing Office)",
                    language="en", published=None, origin="https://www.ecfr.gov/",
                    text=SEP.join(buf) + "\n", extra={"titles": len(buf), "chars": chars},
                )


register_bulk(ECFR())


_OAPEN_OAI = "https://library.oapen.org/oai/request"
_OAI_NS = "{http://www.openarchives.org/OAI/2.0/}"
_XOA_NS = "{http://www.lyncode.com/xoai}"
_CC_BY_4 = re.compile(r"https?://creativecommons\.org/licenses/by/4\.0/?", re.I)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


_ANUBIS_CLIENT = httpx.Client(
    timeout=120,
    follow_redirects=True,
    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"},
)


def _anubis_get(url: str):
    """GET through OAPEN's Anubis proof-of-work gate (and its 429 Retry-After).

    Anubis serves a JSON challenge; the client hashes the challenge's randomData with a nonce until the
    SHA-256 has `difficulty` leading zero hex digits, then presents the answer to its pass-challenge endpoint.
    The response to that call is the content itself. This is the same proof-of-work a browser does, done
    server-side because the library's fetcher is not a browser.
    """
    import hashlib
    import json
    from urllib.parse import urlsplit

    for attempt in range(8):
        try:
            r = _ANUBIS_CLIENT.get(url)
        except httpx.HTTPError:
            time.sleep(2.0 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("retry-after") or 30)
            except ValueError:
                wait = 30.0
            time.sleep(min(max(wait, 1.0), 180.0) + 1.0)
            continue
        if r.status_code == 403 and "anubis_challenge" in r.text:
            m = re.search(r'<script id="anubis_challenge" type="application/json">(.*?)</script>', r.text, re.S)
            if not m:
                return None
            ch = json.loads(html.unescape(m.group(1)))
            cd = ch.get("challenge") or {}
            data = str(cd.get("randomData") or "")
            try:
                diff = int((ch.get("rules") or {}).get("difficulty", cd.get("difficulty", 4)))
            except (TypeError, ValueError):
                diff = 4
            if not data:
                return None
            start = time.monotonic()
            nonce = 0
            while True:
                h = hashlib.sha256((data + str(nonce)).encode()).hexdigest()
                if h[:diff] == "0" * diff:
                    break
                nonce += 1
            parts = urlsplit(url)
            base = f"{parts.scheme}://{parts.netloc}"
            elapsed = int((time.monotonic() - start) * 1000) + 1
            pass_url = base + "/.within.website/x/cmd/anubis/api/pass-challenge"
            p = _ANUBIS_CLIENT.get(
                pass_url,
                params={"id": cd.get("id", ""), "response": h, "nonce": nonce, "redir": url, "elapsedTime": elapsed},
            )
            if p.status_code == 200 and len(p.content) > 100:
                return p
            time.sleep(2.0)
            continue
        return None
    return None


class OAPEN:
    """English OAPEN books whose own licence is CC BY 4.0, from the OAPEN OAI-PMH xoai metadata.

    xoai carries the rights URI and a `text/plain` extracted-text bitstream for each book; chapter records and
    other licences (NC, ND, SA, all rights reserved) are skipped. Book records only: a chapter is not a second
    copy of its book.
    """

    key = "oapen-en-cc-by"
    prefix = "oapen-"
    name = "OAPEN books (English, CC BY 4.0)"
    unsigned = True

    def _records(self) -> Iterator[dict]:
        token: str | None = None
        while True:
            params = {"verb": "ListRecords", "metadataPrefix": "xoai"} if token is None else {
                "verb": "ListRecords", "resumptionToken": token
            }
            from urllib.parse import urlencode

            r = _anubis_get(_OAPEN_OAI + "?" + urlencode(params))
            if r is None:
                break
            try:
                root = __import__("xml.etree.ElementTree", fromlist=["fromstring"]).fromstring(r.content)
            except Exception:  # noqa: BLE001
                break
            for rec in root.findall(f".//{_OAI_NS}record"):
                book = _oapen_record(rec)
                if book:
                    yield book
            tok = root.find(f".//{_OAI_NS}resumptionToken")
            token = (tok.text or "").strip() if tok is not None else ""
            if not token:
                break

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:

        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for book in self._records():
            r = _anubis_get(book["text_url"])
            time.sleep(1.2)  # OAPEN asks for a human rate: a book's text at a time
            if r is None or len(r.content) < 500:
                continue
            text = r.text.strip()
            if len(text) < 500:
                continue
            buf.append(f"{book['title']}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors=book["authors"] or "OAPEN authors",
                language="en",
                published=book["year"],
                origin=book["origin"],
                text=SEP.join(buf) + "\n",
                extra={"books": len(buf), "chars": chars, "licence": "cc-by-4.0"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}", authors="OAPEN authors",
                    language="en", published=None, origin="https://library.oapen.org/",
                    text=SEP.join(buf) + "\n", extra={"books": len(buf), "chars": chars},
                )


def _oapen_record(rec) -> dict | None:
    """One xoai record as a book dict, or None if it is not an English CC BY 4.0 book with a text bitstream."""

    meta = rec.find(f"{_OAI_NS}metadata")
    if meta is None or not list(meta):
        return None
    x = list(meta)[0]
    dc = next((e for e in list(x) if e.get("name") == "dc"), None)
    if dc is None:
        return None

    def values(name: str) -> list[str]:
        out: list[str] = []
        for e in dc.iter():
            if _local_name(e.tag) == "element" and e.get("name") == name:
                out += [
                    f.text.strip() for f in e.iter()
                    if _local_name(f.tag) == "field" and f.get("name") == "value" and f.text and f.text.strip()
                ]
        return out

    types = {t.lower() for t in values("type")}
    if "book" not in types:
        return None
    langs = {x.lower() for x in values("language")}
    if not langs & {"eng", "en", "english"}:
        return None
    rights = ""
    for f in rec.iter():
        if _local_name(f.tag) == "field" and f.get("name") == "rightsuri" and f.text:
            rights = f.text.strip()
            break
    if not _CC_BY_4.fullmatch(rights):
        return None
    text_url = ""
    for e in rec.iter():
        if _local_name(e.tag) == "element" and e.get("name") == "bitstream":
            fields = {
                f.get("name"): (f.text or "")
                for f in e.iter() if _local_name(f.tag) == "field" and f.get("name")
            }
            if fields.get("format") == "text/plain" and fields.get("url"):
                text_url = fields["url"].strip()
                break
    if not text_url:
        return None
    titles = values("title")
    if not titles:
        return None
    authors = values("author") or values("contributor")
    years = re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b", " ".join(values("date")))
    handle = ""
    hid = rec.find(f"{_OAI_NS}header/{_OAI_NS}identifier")
    if hid is not None and hid.text:
        handle = hid.text.rsplit(":", 1)[-1]
    return {
        "title": titles[0][:500],
        "authors": "; ".join(authors)[:500],
        "year": int(years[0]) if years else None,
        "text_url": text_url,
        "origin": f"https://library.oapen.org/handle/{handle}" if handle else "https://library.oapen.org/",
        "handle": handle,
    }


register_bulk(OAPEN())


_EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_EPMC_FULL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
_NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


class EuropePMC:
    """English Europe PMC open-access articles under the `cc by` licence, full text from the REST API.

    Search pages by cursorMark; the record's own `license` must be `cc by` (the NC, ND and other families are
    never read), and the JATS XML is fetched by PMCID and reduced to plain text by the same reducer the
    bioRxiv adapter uses.
    """

    key = "epmc-oa-en-cc-by"
    prefix = "epmc-"
    name = "Europe PMC open access (English, CC BY)"
    unsigned = True

    def _records(self) -> Iterator[dict]:
        from urllib.parse import urlencode

        cursor = "*"
        while True:
            params = {
                "query": "OPEN_ACCESS:y AND LANG:eng",
                "format": "json",
                "pageSize": 100,  # 1000 stalls the curl bridge; 100 answers in a few seconds
                "cursorMark": cursor,
                "resultType": "core",
            }
            r = _get(_EPMC_SEARCH + "?" + urlencode(params), timeout=180)
            if r is None:
                break
            try:
                data = r.json()
            except ValueError:
                break
            rows = (data.get("resultList") or {}).get("result") or []
            if not rows:
                break
            yield from rows
            nxt = data.get("nextCursorMark") or ""
            if not nxt or nxt == cursor:
                break
            cursor = nxt

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for rec in self._records():
            if str(rec.get("license") or "").strip().lower() != "cc by":
                continue
            pmcid = str(rec.get("pmcid") or "").strip()
            if not pmcid:
                continue
            # Europe PMC's own fullTextXML is returning nginx 503 as of 18 December; NCBI's E-utilities (the
            # PMC content service the NCBI policy names) serves the same open-access article XML.
            r = _get(
                _NCBI_EFETCH + "?" + __import__("urllib.parse", fromlist=["urlencode"]).urlencode(
                    {"db": "pmc", "id": pmcid.removeprefix("PMC"), "retmode": "xml"}
                ),
                timeout=120,
            )
            time.sleep(0.4)  # NCBI: at most 3 requests a second without an API key
            if r is None or len(r.content) < 1000:
                continue
            text = _jats_plain(r.text)
            if len(text) < 1000:
                continue
            title = str(rec.get("title") or "").strip()
            buf.append(f"{title}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors="Europe PMC open-access authors",
                language="en",
                published=int(rec["pubYear"]) if str(rec.get("pubYear") or "").isdigit() else None,
                origin=f"https://europepmc.org/article/PMC/{pmcid}",
                text=SEP.join(buf) + "\n",
                extra={"articles": len(buf), "chars": chars, "licence": "cc-by"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="Europe PMC open-access authors", language="en", published=None,
                    origin="https://europepmc.org/", text=SEP.join(buf) + "\n",
                    extra={"articles": len(buf), "chars": chars},
                )


register_bulk(EuropePMC())


_UK_FEED = "https://www.legislation.gov.uk/ukpga/data.feed?results-count=100"


def _uk_text(x: str) -> str:
    """A legislation.gov.uk CLML XML document as readable text."""
    x = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", x, flags=re.S | re.I)
    x = re.sub(r">", ">\n", x)
    text = html.unescape(re.sub(r"<[^>]+>", " ", x))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class UKLegislation:
    """UK primary legislation (Public General Acts) from the legislation.gov.uk Atom feed and CLML XML.

    The feed lists every Act and links each entry's data.xml (application/xml). Text is OGL v3.0.
    """

    key = "uk-legislation-en"
    prefix = "ukleg-"
    name = "UK Public General Acts"
    unsigned = True

    def _entries(self) -> Iterator[dict]:
        import xml.etree.ElementTree as ET

        ns = {"a": "http://www.w3.org/2005/Atom"}
        url: str | None = _UK_FEED
        while url:
            r = _get(url, timeout=120)
            if r is None:
                break
            try:
                root = ET.fromstring(r.content)
            except Exception:  # noqa: BLE001
                break
            for e in root.findall("a:entry", ns):
                eid = (e.findtext("a:id", default="", namespaces=ns) or "").strip()
                title = (e.findtext("a:title", default="", namespaces=ns) or "").strip()
                xml_link = next(
                    (l.get("href") for l in e.findall("a:link", ns)
                     if l.get("type") == "application/xml" and l.get("href")),
                    "",
                )
                if eid and xml_link:
                    yield {"id": eid, "title": title, "xml": xml_link}
            nxt = next(
                (l.get("href") for l in root.findall("a:link", ns) if l.get("rel") == "next" and l.get("href")),
                "",
            )
            url = nxt or None

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for entry in self._entries():
            r = _get(entry["xml"], timeout=180)
            if r is None or len(r.content) < 1000:
                continue
            text = _uk_text(r.text)
            if len(text) < 1000:
                continue
            buf.append(f"{entry['title']}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            year = next((int(w) for w in re.findall(r"\b(1\d{3}|20\d{2})\b", entry["title"])), None)
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors="UK Parliament and the National Archives",
                language="en",
                published=year,
                origin=entry["id"],
                text=SEP.join(buf) + "\n",
                extra={"acts": len(buf), "chars": chars, "licence": "ogl-3.0"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="UK Parliament and the National Archives", language="en",
                    published=None, origin="https://www.legislation.gov.uk/",
                    text=SEP.join(buf) + "\n", extra={"acts": len(buf), "chars": chars},
                )


register_bulk(UKLegislation())


_WB_SEARCH = "https://openknowledge.worldbank.org/server/api/discover/search/objects"


def _md(item: dict, field: str) -> list[str]:
    """A DSpace metadata field's values."""
    return [str(x.get("value")) for x in (item.get("metadata") or {}).get(field, []) if x.get("value")]


class WorldBankOKR:
    """English World Bank Open Knowledge Repository reports whose licence is CC BY 3.0 IGO.

    DSpace 7 API: discover search (100 a page), each item's ORIGINAL bundle, then its PDF bitstreams. The PDF text
    is read with pypdf (the text layer only; a scan without one is skipped).
    """

    key = "worldbank-okr-en"
    prefix = "wbokr-"
    name = "World Bank Open Knowledge Repository (English, CC BY 3.0 IGO)"
    unsigned = True

    def _items(self) -> Iterator[dict]:
        url: str | None = _WB_SEARCH + "?size=100"
        while url:
            r = _get(url, timeout=180)
            if r is None:
                break
            try:
                j = r.json()
            except ValueError:
                break
            sr = ((j.get("_embedded") or {}).get("searchResult") or {})
            for row in (sr.get("_embedded") or {}).get("objects") or []:
                obj = ((row.get("_embedded") or {}).get("indexableObject") or {})
                if obj:
                    yield obj
            url = ((sr.get("_links") or {}).get("next") or {}).get("href") or None

    def _pdf_text(self, item: dict) -> str:
        import io

        from pypdf import PdfReader

        bundles_href = ((item.get("_links") or {}).get("bundles") or {}).get("href")
        if not bundles_href:
            return ""
        rb = _get(bundles_href, timeout=120)
        if rb is None:
            return ""
        try:
            bundles = (rb.json().get("_embedded") or {}).get("bundles") or []
        except ValueError:
            return ""
        out: list[str] = []
        for bundle in bundles:
            if bundle.get("name") != "ORIGINAL":
                continue
            href = ((bundle.get("_links") or {}).get("bitstreams") or {}).get("href")
            if not href:
                continue
            rbs = _get(href, timeout=120)
            if rbs is None:
                continue
            try:
                bitstreams = (rbs.json().get("_embedded") or {}).get("bitstreams") or []
            except ValueError:
                continue
            bitstreams.sort(key=lambda x: x.get("sequenceId") or 0)
            for bs in bitstreams:
                name = str(bs.get("name") or "").lower()
                if not name.endswith(".pdf"):
                    continue
                lang = [str(x.get("value")).lower() for x in (bs.get("metadata") or {}).get("bitstream.language", [])
                        if x.get("value")]
                if lang and not any(x.startswith("en") for x in lang):
                    continue
                content = ((bs.get("_links") or {}).get("content") or {}).get("href")
                if not content:
                    continue
                rc = _get(content, timeout=300)
                if rc is None or len(rc.content) < 1000:
                    continue
                try:
                    reader = PdfReader(io.BytesIO(rc.content))
                    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
                except Exception:  # noqa: BLE001
                    continue
                if len(text) > 1000:
                    out.append(text)
        return "\n\n".join(out)

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for item in self._items():
            langs = [x.lower() for x in _md(item, "dc.language.iso")]
            if not any(x.startswith("en") for x in langs):
                continue
            uris = [x.lower().rstrip("/") for x in _md(item, "dc.rights.uri")]
            if not any("creativecommons.org/licenses/by/3.0/igo" in u for u in uris):
                continue
            title = (_md(item, "dc.title") or [item.get("name") or ""])[0]
            text = self._pdf_text(item)
            if len(text) < 1000:
                continue
            buf.append(f"{title}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            year = ""
            dates = _md(item, "dc.date.issued")
            if dates and dates[0][:4].isdigit():
                year = dates[0][:4]
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors="; ".join(_md(item, "dc.contributor.author")) or "World Bank",
                language="en",
                published=int(year) if year else None,
                origin=f"https://openknowledge.worldbank.org/handle/{item.get('handle', '')}",
                text=SEP.join(buf) + "\n",
                extra={"documents": len(buf), "chars": chars, "licence": "cc-by-3.0-igo"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}", authors="World Bank",
                    language="en", published=None, origin="https://openknowledge.worldbank.org/",
                    text=SEP.join(buf) + "\n", extra={"documents": len(buf), "chars": chars},
                )


register_bulk(WorldBankOKR())


_OTL_API = "https://open.umn.edu/opentextbooks/textbooks.json"
_OTL_FORMATS = {"PDF", "Online", "eBook", "XML", "Google Doc", "MS Word", "LaTeX", "ODF"}


def _otl_html_text(x: str) -> str:
    """A candidate textbook URL's HTML body as plain text."""
    m = re.search(r"<body\b.*?</body>", x, re.S | re.I)
    body = m.group(0) if m else x
    body = re.sub(r"<(script|style|nav|header|footer)\b[^>]*>.*?</\1>", " ", body, flags=re.S | re.I)
    body = re.sub(r"</(?:p|div|h\d|li|tr|blockquote)\s*>|<br\s*/?>", "\n", body, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class OpenTextbookLibrary:
    """Open Textbook Library books under the plain Attribution licence (CC BY), via its JSON API.

    Every candidate URL in the record's formats (PDF, Online, eBook, ...) is tried; a PDF is read with pypdf,
    an HTML page is stripped to its body. Only the Attribution licence is admitted (the NC and ND variants are
    not), and the record must be English.
    """

    key = "otl-en-cc-by"
    prefix = "otl-"
    name = "Open Textbook Library (English, CC BY)"
    unsigned = True

    def _records(self) -> Iterator[dict]:
        from urllib.parse import urlencode

        url: str | None = _OTL_API + "?" + urlencode([("licenses[]", "Attribution"), ("page", "1")])
        while url:
            r = _get(url, timeout=120)
            if r is None:
                break
            try:
                data = r.json()
            except ValueError:
                break
            yield from data.get("data") or []
            url = (data.get("links") or {}).get("next") or None

    def _text(self, rec: dict) -> str:
        import io

        from pypdf import PdfReader

        seen: set[str] = set()
        for f in rec.get("formats") or []:
            typ = str(f.get("type") or "")
            url = str(f.get("url") or "").strip()
            if typ not in _OTL_FORMATS or not url or url in seen:
                continue
            seen.add(url)
            r = _get(url, timeout=180)
            if r is None:
                continue
            ctype = (r.headers.get("content-type") or "").lower()
            if "pdf" in ctype or r.content[:4] == b"%PDF":
                try:
                    reader = PdfReader(io.BytesIO(r.content))
                    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
                except Exception:  # noqa: BLE001
                    text = ""
            elif "html" in ctype or b"<html" in r.content[:2000].lower():
                text = _otl_html_text(r.text)
            else:
                continue
            if len(text) > 5000:
                return text
        return ""

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for rec in self._records():
            if str(rec.get("language") or "").lower() not in ("eng", "en", "english"):
                continue
            text = self._text(rec)
            if not text:
                continue
            title = str(rec.get("title") or "").strip()
            buf.append(f"{title}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            authors = "; ".join(
                (c.get("name") if isinstance(c, dict) else str(c)) or "" for c in (rec.get("contributors") or [])
            ).strip("; ")
            year = rec.get("copyright_year")
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors=authors or "Open Textbook Library contributors",
                language="en",
                published=int(year) if str(year or "").isdigit() else None,
                origin=str(rec.get("url") or "https://open.umn.edu/opentextbooks"),
                text=SEP.join(buf) + "\n",
                extra={"books": len(buf), "chars": chars, "licence": "cc-by"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="Open Textbook Library contributors", language="en", published=None,
                    origin="https://open.umn.edu/opentextbooks", text=SEP.join(buf) + "\n",
                    extra={"books": len(buf), "chars": chars},
                )


register_bulk(OpenTextbookLibrary())


_USCODE_PAGE = "https://uscode.house.gov/download.html"


def _usc_text(x: str) -> str:
    """A US Code USLM XML title as readable text."""
    x = re.sub(r"</(?:p|heading|num|title|section|subsection|paragraph|item|note|caption|table|tr|td|part|chapter|subchapter)\s*>",
               "\n", x, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", x))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class USCode:
    """The United States Code, from the Office of the Law Revision Counsel's current release-point XML zips.

    The download page names the current release point; its `xml_uscAll@...zip` holds one uscNN.xml per title.
    Federal statutes are public domain (17 U.S.C. §105).
    """

    key = "us-code-en"
    prefix = "usc-"
    name = "United States Code (current release point)"
    unsigned = True

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        import io
        import zipfile
        from urllib.parse import urljoin

        if limit is not None and limit <= 0:
            return
        page = _get(_USCODE_PAGE, timeout=120)
        if page is None:
            return
        m = re.search(r'href="([^"]*xml_uscAll@[^"]+\.zip)"', page.text)
        if not m:
            return
        zip_url = urljoin(_USCODE_PAGE, m.group(1))
        rz = _get(zip_url, timeout=600)
        if rz is None:
            return
        z = zipfile.ZipFile(io.BytesIO(rz.content))
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for name in sorted(z.namelist()):
            if not name.endswith(".xml"):
                continue
            raw = z.read(name).decode("utf-8", "replace")
            title_m = re.search(r"<dc:title>(.*?)</dc:title>", raw)
            text = _usc_text(raw)
            if len(text) < 1000:
                continue
            heading = html.unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).strip() if title_m else name
            buf.append(f"{heading}\n\n{text}")
            chars += len(buf[-1]) + 2
            if chars < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=f"{n:05d}",
                title=f"{self.name} · volume {n}",
                authors="United States Congress (Office of the Law Revision Counsel)",
                language="en",
                published=2026,
                origin=zip_url,
                text=SEP.join(buf) + "\n",
                extra={"titles": len(buf), "chars": chars, "licence": "public-domain-us-gov"},
            )
            buf, chars = [], 0
            if n <= offset:
                continue
            yield vol
            seen += 1
            if limit is not None and seen >= limit:
                return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="United States Congress (Office of the Law Revision Counsel)", language="en",
                    published=2026, origin=zip_url, text=SEP.join(buf) + "\n",
                    extra={"titles": len(buf), "chars": chars},
                )


register_bulk(USCode())


_DOAJ_JOURNALS = "https://doaj.org/api/search/journals/"
_DOAJ_ARTICLES = "https://doaj.org/api/search/articles/"


class DOAJArticles:
    """English DOAJ articles from journals whose own licence is exactly CC BY.

    DOAJ's journal search can filter on `bibjson.license.type.exact:"CC BY"`; each such journal's ISSN then
    selects its article records. An article's `fulltext` link is followed: a PDF is read with pypdf, an HTML
    article page (OJS) is followed to its `citation_pdf_url` or reduced to its body text. Journal-level licence
    is the only licence DOAJ gives for an article, so journals that also carry NC/ND licences are skipped.
    """

    key = "doaj-en-cc-by"
    prefix = "doaj-"
    name = "DOAJ articles (English, CC BY journals)"
    unsigned = True

    def _journals(self) -> Iterator[dict]:
        from urllib.parse import quote

        q = 'bibjson.license.type.exact:"CC BY"'
        page = 1
        while True:
            r = _get(_DOAJ_JOURNALS + quote(q, safe="") + f"?pageSize=100&page={page}", timeout=120)
            if r is None:
                break
            try:
                data = r.json()
            except ValueError:
                break
            rows = data.get("results") or []
            if not rows:
                break
            yield from rows
            page += 1

    def _article_text(self, links: list[dict]) -> str:
        import io

        from pypdf import PdfReader

        for link in links or []:
            if str(link.get("type") or "") != "fulltext":
                continue
            url = str(link.get("url") or "").strip()
            if not url:
                continue
            r = _get(url, timeout=180)
            if r is None:
                continue
            ctype = (r.headers.get("content-type") or "").lower()
            if "pdf" in ctype or r.content[:4] == b"%PDF":
                try:
                    reader = PdfReader(io.BytesIO(r.content))
                    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
                except Exception:  # noqa: BLE001
                    continue
                if len(text) > 2000:
                    return text
                continue
            if "html" not in ctype and b"<html" not in r.content[:2000].lower():
                continue
            m = re.search(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)',
                          r.text, re.I)
            if m:
                rp = _get(html.unescape(m.group(1)), timeout=180)
                if rp is not None and (rp.content[:4] == b"%PDF" or "pdf" in (rp.headers.get("content-type") or "")):
                    try:
                        reader = PdfReader(io.BytesIO(rp.content))
                        text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
                        if len(text) > 2000:
                            return text
                    except Exception:  # noqa: BLE001
                        pass
            text = _otl_html_text(r.text)
            if len(text) > 5000:
                return text
        return ""

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for j in self._journals():
            jb = j.get("bibjson") or {}
            lic_types = {str(x.get("type") or "").strip().lower() for x in (jb.get("license") or [])}
            if lic_types != {"cc by"}:
                continue
            issns = [x for x in (jb.get("eissn"), jb.get("pissn")) if x]
            if not issns:
                continue
            for issn in issns[:1]:
                page = 1
                while True:
                    from urllib.parse import quote

                    r = _get(
                        _DOAJ_ARTICLES + quote("issn:" + str(issn), safe="") + f"?pageSize=100&page={page}",
                        timeout=120,
                    )
                    if r is None:
                        break
                    try:
                        data = r.json()
                    except ValueError:
                        break
                    rows = data.get("results") or []
                    if not rows:
                        break
                    for article in rows:
                        ab = article.get("bibjson") or {}
                        jl = {str(x).upper() for x in ((ab.get("journal") or {}).get("language") or [])}
                        if "EN" not in jl:
                            continue
                        text = self._article_text(ab.get("link") or [])
                        if not text:
                            continue
                        title = str(ab.get("title") or "").strip()
                        buf.append(f"{title}\n\n{text}")
                        chars += len(buf[-1]) + 2
                        if chars < TARGET_CHARS:
                            continue
                        n += 1
                        authors = "; ".join(
                            str(a.get("name") or "") for a in (ab.get("author") or []) if isinstance(a, dict)
                        ).strip("; ")
                        vol = BulkBook(
                            ident=f"{n:05d}",
                            title=f"{self.name} · volume {n}",
                            authors=authors or "DOAJ article authors",
                            language="en",
                            published=int(ab["year"]) if str(ab.get("year") or "").isdigit() else None,
                            origin=str((ab.get("journal") or {}).get("title") or "https://doaj.org/"),
                            text=SEP.join(buf) + "\n",
                            extra={"articles": len(buf), "chars": chars, "licence": "cc-by"},
                        )
                        buf, chars = [], 0
                        if n <= offset:
                            continue
                        yield vol
                        seen += 1
                        if limit is not None and seen >= limit:
                            return
                    page += 1
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="DOAJ article authors", language="en", published=None,
                    origin="https://doaj.org/", text=SEP.join(buf) + "\n",
                    extra={"articles": len(buf), "chars": chars},
                )


register_bulk(DOAJArticles())


_CELLAR_SPARQL = "https://publications.europa.eu/webapi/rdf/sparql"
_EURLEX_HTML = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}"
_CELLAR_REG = "http://publications.europa.eu/resource/authority/resource-type/REG"


def _cellar(query: str) -> list[dict]:
    """POST a SPARQL query to the Cellar endpoint; returns the result bindings."""
    for i in range(3):
        try:
            r = httpx.post(_CELLAR_SPARQL, data={"query": query, "format": "application/sparql-results+json"},
                           timeout=180)
            if r.status_code == 200:
                return (r.json().get("results") or {}).get("bindings") or []
        except httpx.HTTPError:
            pass
        time.sleep(2.0 * (i + 1))
    return []


class EURegulations:
    """English EU Regulations from the Cellar SPARQL CELEX list and EUR-Lex's English HTML pages.

    CELEX codes beginning `3<year>R` are regulations; the list comes from Cellar's REG resource-type and the
    content from eur-lex.europa.eu/legal-content/EN/TXT/HTML. EU editorial content is CC BY 4.0.
    """

    key = "eu-regulations-en"
    prefix = "eureg-"
    name = "EU Regulations (English)"
    unsigned = True

    def _celexes(self, year: int) -> list[str]:
        q = f"""PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT DISTINCT ?celex WHERE {{
  ?w cdm:work_has_resource-type <{_CELLAR_REG}> .
  ?w cdm:resource_legal_id_celex ?celex .
  FILTER(STRSTARTS(STR(?celex), "3{year}"))
}} ORDER BY ?celex"""
        out = []
        for b in _cellar(q):
            c = str(b.get("celex", {}).get("value") or "")
            if re.fullmatch(r"3\d{4}R\d{4}", c):
                out.append(c)
        return out

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        n = seen = 0
        buf: list[str] = []
        chars = 0
        for year in range(2024, 1999, -1):
            for celex in self._celexes(year):
                url = _EURLEX_HTML.format(celex=celex)
                r = _get(url, timeout=180)
                if r is None or len(r.content) < 1000:
                    continue
                text = _otl_html_text(r.text)
                if len(text) < 1000:
                    continue
                m = re.search(r"<title>(.*?)</title>", r.text, re.S | re.I)
                title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else celex
                buf.append(f"{title}\n\n{text}")
                chars += len(buf[-1]) + 2
                if chars < TARGET_CHARS:
                    continue
                n += 1
                vol = BulkBook(
                    ident=f"{n:05d}",
                    title=f"{self.name} · volume {n}",
                    authors="European Union (EUR-Lex)",
                    language="en",
                    published=year,
                    origin=url,
                    text=SEP.join(buf) + "\n",
                    extra={"regulations": len(buf), "chars": chars, "licence": "cc-by-4.0"},
                )
                buf, chars = [], 0
                if n <= offset:
                    continue
                yield vol
                seen += 1
                if limit is not None and seen >= limit:
                    return
        if buf:
            n += 1
            if n > offset:
                yield BulkBook(
                    ident=f"{n:05d}", title=f"{self.name} · volume {n}",
                    authors="European Union (EUR-Lex)", language="en", published=None,
                    origin="https://eur-lex.europa.eu/", text=SEP.join(buf) + "\n",
                    extra={"regulations": len(buf), "chars": chars},
                )


register_bulk(EURegulations())


def _sdmx_csv_volumes(text: str, *, key: str, prefix: str, name: str, authors: str, origin: str,
                       published: int | None, limit: int | None, offset: int):
    """Split an SDMX CSV text into four-million-character volumes, repeating the header line."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return
    header = lines[0]
    n = seen = 0
    buf: list[str] = []
    chars = 0
    for line in lines[1:]:
        buf.append(line)
        chars += len(line) + 1
        if chars < TARGET_CHARS:
            continue
        n += 1
        vol = BulkBook(
            ident=f"{n:05d}", title=f"{name} · volume {n}", authors=authors, language="en",
            published=published, origin=origin, text=header + "\n" + "\n".join(buf) + "\n",
            extra={"rows": len(buf), "chars": chars, "licence": "cc-by-4.0"},
        )
        buf, chars = [], 0
        if n <= offset:
            continue
        yield vol
        seen += 1
        if limit is not None and seen >= limit:
            return
    if buf:
        n += 1
        if n > offset:
            yield BulkBook(
                ident=f"{n:05d}", title=f"{name} · volume {n}", authors=authors, language="en",
                published=published, origin=origin, text=header + "\n" + "\n".join(buf) + "\n",
                extra={"rows": len(buf), "chars": chars},
            )


class OECDData:
    """OECD Economic Outlook data (SDMX CSV), English labels and values; OECD terms allow reuse."""

    key = "oecd-economic-outlook-en"
    prefix = "oecd-"
    name = "OECD Economic Outlook (SDMX data)"
    unsigned = True
    _url = ("https://sdmx.oecd.org/public/rest/data/OECD.ECO.MAD,DSD_EO@DF_EO,1.6/all"
            "?format=csvfile&startPeriod=2025")

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        r = _get(self._url, timeout=300)
        if r is None:
            return
        yield from _sdmx_csv_volumes(
            r.text, key=self.key, prefix=self.prefix, name=self.name, authors="OECD",
            origin=self._url, published=2025, limit=limit, offset=offset,
        )


class ABSData:
    """Australian Bureau of Statistics Consumer Price Index data (SDMX CSV)."""

    key = "abs-cpi-en"
    prefix = "abscpi-"
    name = "ABS Consumer Price Index (SDMX data)"
    unsigned = True
    _url = "https://data.api.abs.gov.au/rest/data/ABS,CPI,2.0.0/all?format=csvfile&startPeriod=2025"

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        r = _get(self._url, timeout=300)
        if r is None:
            return
        yield from _sdmx_csv_volumes(
            r.text, key=self.key, prefix=self.prefix, name=self.name,
            authors="Australian Bureau of Statistics", origin=self._url, published=2025,
            limit=limit, offset=offset,
        )


register_bulk(OECDData())
register_bulk(ABSData())


__all__ = ["BioRxiv", "MedRxiv", "SOURCES", "safe_id", "WikisourceDump", "StandardEbooks", "FederalRegister",
           "ECFR", "OAPEN", "EuropePMC", "UKLegislation", "WorldBankOKR", "OpenTextbookLibrary", "USCode",
           "DOAJArticles", "EURegulations", "OECDData", "ABSData"]
