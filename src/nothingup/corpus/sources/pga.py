"""Project Gutenberg Australia: public-domain-in-Australia books.

PGA's own `gutindex_aus.txt` lists every title with a direct `.txt` URL (and often an HTML
edition). The site holds over 5,000 books that are public domain in Australia, including 20th-century
authors who died by 1955 (Orwell, Fitzgerald, Woolf, Miles Franklin). That makes it the free book
source for the 1940–1955 part of the gap, and the Australian counterpart of Gutenberg.

Licence: public domain in Australia under PGA's terms; the site permits reuse as-is, with
restrictions on modified/commercial redistribution and the Project Gutenberg trademark.

    uv run thorp gather gutenberg-australia --set modern --limit 300
"""

from __future__ import annotations

import re

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "gutenberg-australia"
PREFIX = "pga-"
NAME = "Project Gutenberg Australia"
INDEX_URL = "https://gutenberg.net.au/gutindex_aus.txt"
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
_META = re.compile(rf"^({MONTHS})\s+(\d{{4}})\s+(.*?)\s+\[[^\]]+\]\s+\w+\s*$")
_YEAR = re.compile(r"\((\d{4})\)")
_HTML = re.compile(r"<[^>]+>")
_HEAD = re.compile(r"^.{0,400}?\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
_TAIL = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*$", re.I | re.S)


def _entries() -> list[dict]:
    """Every indexed book: title, author, the .txt URL (or .html), and the posted year."""
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT

    cache = paths.catalogue_dir() / "pga-index.txt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        r = httpx.get(INDEX_URL, headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True)
        r.raise_for_status()
        cache.write_bytes(r.content)
    lines = cache.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict] = []
    pending: dict | None = None
    urls: list[str] = []
    for line in lines:
        m = _META.match(line.strip())
        if m:
            if pending and urls:
                pending["urls"] = urls
                out.append(pending)
            body = m.group(3)
            title, _, author = body.rpartition(", ")
            if not title:
                title, author = body, ""
            author = re.sub(r"^by\s+", "", author.strip(), flags=re.I)
            y = _YEAR.search(title)
            pending = {"title": title.strip(), "author": author, "year": int(y.group(1)) if y else None}
            urls = []
            continue
        if pending and line.strip().startswith("http"):
            urls.append(line.strip())
    if pending and urls:
        pending["urls"] = urls
        out.append(pending)
    return [e for e in out if e.get("urls")]


def _text(url: str) -> str:
    import httpx

    from nothingup.corpus.sources.gutenberg import USER_AGENT

    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True)
    r.raise_for_status()
    t = r.text
    if url.endswith((".html", ".htm")) or "<html" in t[:500].lower():
        from nothingup.corpus.sources.webtext import html_to_text

        t = html_to_text(t)
    t = _HEAD.sub("", t)
    t = _TAIL.sub("", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


class ProjectGutenbergAustralia:
    key = KEY
    prefix = PREFIX
    name = NAME
    # PGA books are public domain in Australia; the modern set's rights basis admits them.
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        if path:
            return
        entries = _entries()
        seen = yielded = 0
        for e in entries:
            urls = e["urls"]
            txt = next((u for u in urls if u.endswith(".txt")), urls[0])
            if seen < offset:
                seen += 1
                continue
            try:
                text = _text(txt)
            except Exception:  # noqa: BLE001  (one dead link must not stop the shelf)
                continue
            if len(text) < 2000:
                continue
            ident = safe_id(txt.rsplit("/", 1)[-1].split(".")[0])
            yield BulkBook(
                ident=ident,
                title=e["title"],
                authors=e["author"] or "Anonymous",
                language="en",
                published=e["year"],
                origin=txt,
                text=text,
                extra={"pga_id": ident},
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return


register_bulk(ProjectGutenbergAustralia())
