"""Legislation.gov.au — the Federal Register of Legislation (16 November): the Commonwealth statute book.

The register's **OData v1 API** is open (`https://api.prod.legislation.gov.au/v1/titles`): one row a title with
its register id, name, making date, collection and in-force status. The text is the register's HTML document
(`https://www.legislation.gov.au/{id}/latest/text`), stripped to plain text. Crown copyright, generally CC BY
4.0 — the clean government source.

    uv run thorp gather legislation --limit 5
    uv run thorp gather legislation --titles ships/lists/legislation-safety-ids.txt   # named titles, by register id

The intake gate still judges each title (English, the period rule unless the source is admitted as a public
record). One `BulkBook` a title; its `published` is the making year.
"""

from __future__ import annotations

import re

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id

KEY = "legislation"
PREFIX = "leg-"
NAME = "Legislation.gov.au (Federal Register)"
API = "https://api.prod.legislation.gov.au/v1/titles"
DOC = "https://www.legislation.gov.au/{id}/latest/text"
UA = "ThorpBooks/0.1 (https://github.com/Nothing-up/engine; book intake)"
_TAG = re.compile(r"<[^>]+>")


def _titles(limit: int | None, offset: int) -> list[dict]:
    import httpx

    out: list[dict] = []
    skip = offset
    while True:
        want = 50 if limit is None else min(50, offset + limit - len(out))
        if want <= 0:
            break
        r = httpx.get(API, params={"$format": "json", "$top": want, "$skip": skip,
                                      "$orderby": "id"}, headers={"User-Agent": UA}, timeout=60, follow_redirects=True)  # fmt: skip
        r.raise_for_status()
        rows = (r.json() or {}).get("value") or []
        out += rows
        if len(rows) < want or (limit and len(out) >= limit):
            break
        skip += len(rows)
    return out[:limit] if limit else out


def _named(path: str) -> list[dict]:
    """Named titles (26 November: the classification and online safety instruments for the Safety wing): a file of
    register ids, one a line (`# ...` a comment), each looked up in the API for its name and making date."""
    import httpx

    from nothingup.kernel import paths

    out = []
    for line in paths.resolve(path).read_text(encoding="utf-8").splitlines():
        ident = line.split("#", 1)[0].strip()
        if not ident:
            continue
        r = httpx.get(API, params={"$format": "json", "$filter": f"id eq '{ident}'"}, headers={"User-Agent": UA},
                         timeout=60, follow_redirects=True)  # fmt: skip
        r.raise_for_status()
        out += (r.json() or {}).get("value") or [{"id": ident, "name": ident}]
    return out


def _text(ident: str) -> str:
    import httpx

    r = httpx.get(DOC.format(id=ident), headers={"User-Agent": UA}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    txt = _TAG.sub(" ", r.text or "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


class Legislation:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, titles: str = "", **_):
        rows = _named(titles) if titles else _titles(limit, offset)
        for row in rows:
            ident = str(row.get("id") or "")
            if not ident:
                continue
            text = _text(ident)
            if len(text) < 500:
                continue
            year = None
            m = re.search(r"(\d{4})", str(row.get("makingDate") or ""))
            if m:
                year = int(m.group(1))
            yield BulkBook(
                ident=safe_id(ident),
                title=str(row.get("name") or ident),
                authors="",  # the Crown is the author; the gate reads the title
                language="en",
                published=year,
                origin=DOC.format(id=ident),
                text=text,
                extra={"source": KEY, "collection": row.get("collection"), "in_force": row.get("isInForce")},
            )


register_bulk(Legislation())


# ---------------------------------------------------------------- the text itself (26 November)
#
# DOC (/{id}/latest/text) is a single-page app: what it serves is the site's shell (its CSS, fonts and the page's JSON
# state), not the law. Every `legislation` book gathered from it holds that shell (found 26 November reading the Online
# Safety Act, 62k characters where the Act runs to 48k words). The register's API serves each title's documents
# (Word, EPUB, PDF); `legislation-text` reads the latest Primary Word document of a title, its paragraphs as lines.
# A source of its own (legt-<id>), so the `legislation` books stay what the voyages that read them read.

TEXT_KEY = "legislation-text"
DOCS = "https://api.prod.legislation.gov.au/v1/Documents"
DOC_ONE = "https://api.prod.legislation.gov.au/v1/documents({key})"
_PARA = re.compile(r"<w:p[ >].*?</w:p>", re.S)
_RUN = re.compile(r"<w:t(?: [^>]*)?>([^<]*)</w:t>")


def _latest_word(ident: str) -> dict | None:
    import httpx

    r = httpx.get(DOCS, params={"$format": "json", "$filter": f"titleId eq '{ident}' and format eq 'Word' and type eq 'Primary'"},
                     headers={"User-Agent": UA}, timeout=60, follow_redirects=True)  # fmt: skip
    r.raise_for_status()
    rows = (r.json() or {}).get("value") or []
    if not rows:
        return None
    return max(rows, key=lambda d: (d["start"], d["retrospectiveStart"], d["rectificationVersionNumber"],
                                    d.get("uniqueTypeNumber") or 0, d.get("volumeNumber") or 0))  # fmt: skip


def word_text(data: bytes) -> str:
    """A .docx's text, a paragraph a line (the runs of each <w:p> joined), entities unescaped."""
    import html as _html
    import io
    import zipfile

    xml = zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml").decode("utf-8", "replace")
    lines = []
    for para in _PARA.findall(xml):
        line = _html.unescape("".join(_RUN.findall(para))).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _doc_text(ident: str) -> tuple[str, dict | None]:
    import httpx

    d = _latest_word(ident)
    if d is None:
        return "", None
    key = (f"titleid='{d['titleId']}',start={d['start']},retrospectivestart={d['retrospectiveStart']},"
           f"rectificationversionnumber={d['rectificationVersionNumber']},type='{d['type']}',"
           f"uniqueTypeNumber={d['uniqueTypeNumber']},volumeNumber={d['volumeNumber']},format='{d['format']}'")  # fmt: skip
    r = httpx.get(DOC_ONE.format(key=key), headers={"User-Agent": UA}, timeout=300, follow_redirects=True)
    r.raise_for_status()
    return (word_text(r.content) if r.content[:2] == b"PK" else ""), d


class LegislationText:
    key = TEXT_KEY
    prefix = "legt-"
    name = "Legislation.gov.au (the law's own text)"
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, titles: str = "", **_):
        import time

        rows = _named(titles) if titles else _titles(limit, offset)
        for row in rows:
            ident = str(row.get("id") or "")
            if not ident:
                continue
            text, d = _doc_text(ident)
            time.sleep(0.5)  # politely: two titles a second at most
            if len(text) < 200:
                continue
            year = None
            m = re.search(r"(\d{4})", str(row.get("makingDate") or ""))
            if m:
                year = int(m.group(1))
            yield BulkBook(
                ident=safe_id(ident),
                title=str(row.get("name") or ident),
                authors="",
                language="en",
                published=year,
                origin=DOC.format(id=d["registerId"] if d else ident),
                text=text,
                extra={"source": TEXT_KEY, "collection": row.get("collection"), "in_force": row.get("isInForce"),
                       "compilation": d.get("compilationNumber") if d else None,
                       "register_id": d.get("registerId") if d else None},
            )


register_bulk(LegislationText())
