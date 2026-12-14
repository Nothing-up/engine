"""Faded Page: the Canadian public-domain library (Project Gutenberg Canada's successor).

Project Gutenberg Canada dissolved in October 2026; Faded Page (`fadedpage.com`) is the active
Canadian public-domain collection, over 9,000 proofread eBooks under Canadian copyright. Its
`allbooks.php` table lists author, title, id and the book's year, and each book has a plain-text
`.txt` download.

Licence: public domain in Canada; Faded Page says readers may do what they like with the books, but
other jurisdictions' copyright still applies.

    uv run thorp gather faded-page --set modern --limit 300
"""

from __future__ import annotations

import html
import re

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "faded-page"
PREFIX = "fp-"
NAME = "Faded Page (Canada)"
BASE = "https://www.fadedpage.com"
TOTAL = 9217
PAGE = 250
_ROW = re.compile(
    r"<tr><td><a href=\"/csearch\.php\?author=[^\"]*\">(.*?)</a></td>"
    r"<td><a href=\"/showbook\.php\?pid=([^\"]+)\">(.*?)</a></td><td>(\d{4})?</td></tr>",
    re.S,
)


def _rows() -> list[dict]:
    """Every book in the all-books table (author, title, pid, year)."""
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT

    cache = paths.catalogue_dir() / "fadedpage-allbooks.html"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        out = []
        for start in range(0, TOTAL, PAGE):
            r = httpx.get(
                f"{BASE}/allbooks.php?range={start}&n={TOTAL}",
                headers={"User-Agent": USER_AGENT},
                timeout=120,
            )
            r.raise_for_status()
            out.append(r.text)
        cache.write_text("\n".join(out), encoding="utf-8")
    body = cache.read_text(encoding="utf-8", errors="replace")
    rows = []
    for author, pid, title, year in _ROW.findall(body):
        rows.append(
            {
                "author": html.unescape(re.sub(r"<[^>]+>", "", author)).strip(),
                "pid": pid.strip(),
                "title": html.unescape(re.sub(r"<[^>]+>", "", title)).strip(),
                "year": int(year) if year else None,
            }
        )
    return rows


def _text(pid: str) -> str:
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT
    from nothingup.corpus.sources.webtext import html_to_text

    for ext in (".txt", ".html"):
        r = httpx.get(f"{BASE}/books/{pid}/{pid}{ext}", headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True)
        if r.status_code != 200:
            continue
        ctype = r.headers.get("Content-Type", "")
        text = r.text if ctype.startswith("text/plain") and "<html" not in r.text[:500].lower() else html_to_text(r.text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            return text
    raise LookupError(f"Faded Page has no text file for {pid}")


class FadedPage:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        if path:
            return
        seen = yielded = 0
        for row in _rows():
            if seen < offset:
                seen += 1
                continue
            try:
                text = _text(row["pid"])
            except Exception:  # noqa: BLE001  (one dead link must not stop the shelf)
                continue
            if len(text) < 2000:
                continue
            yield BulkBook(
                ident=safe_id(row["pid"]),
                title=row["title"],
                authors=row["author"] or "Anonymous",
                language="en",
                published=row["year"],
                origin=f"{BASE}/showbook.php?pid={row['pid']}",
                text=text,
                extra={"fadedpage_id": row["pid"]},
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return


register_bulk(FadedPage())
