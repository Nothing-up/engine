"""Wikipedia: the modern shelf's encyclopedia (Simple English, then English).

Two Wikimedia `pages-articles` dumps, both CC BY-SA 4.0 and both **modern** sources: the licence,
not an author's death year, is what admits them.

- `wikipedia-simple`: simple.wikipedia.org, about 360 MB bz2, 286,738 articles, 71.5M words.
- `wikipedia-en`: en.wikipedia.org, about 25.9 GB bz2, 7.26M articles, 5.3B words. This is the
  larger source for the 50m, and its last-revision years run from 2001, so it carries the 2000+
  range the Simple English dump does not.

One article is not a book, and millions of manifest rows would swamp the library and the dashboard.
The adapter therefore groups articles into **volumes** by the year of the last revision: about a
million characters for Simple English (309 volumes), ten million for English (a few hundred
volumes for a training shelf, not 26,000). Each article keeps its heading; a volume is the unit the
library registers (title, year, origin), and the article titles and year are in its text.

The wikitext is reduced to plain text here (templates, refs, tables, files and links removed). It is
not a perfect parser; it is deliberately simple and deterministic, like the rest of acquisition, and
the intake gate still checks that every volume cleans.

    uv run thorp gather wikipedia-simple --set modern
    uv run thorp gather wikipedia-en --set modern --limit 100
    uv run thorp gather wikipedia-en --set modern --path data/wikipedia/enwiki-latest-pages-articles.xml.bz2
"""

from __future__ import annotations

import bz2
import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, read_titles, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "wikipedia-simple"
DUMP_URL = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"
CACHE = "simplewiki-latest-pages-articles.xml.bz2"
TARGET_CHARS = 1_000_000  # one volume: about 200,000 words, a few hundred thousand tokens
MIN_ARTICLE_CHARS = 300  # a stub teaches the encyclopaedia's form, not its content
VOLUME_TITLE = "Simple English Wikipedia"

EN_KEY = "wikipedia-en"
EN_REPO = "wikimedia/wikipedia"
EN_CONFIG = "20231101.en"
EN_SNAPSHOT_YEAR = 2023  # the Wikimedia plain-text snapshot; every article is current to 2023
EN_TARGET_CHARS = 10_000_000  # ten million characters a volume: a few hundred volumes for a shelf
EN_VOLUME_TITLE = "English Wikipedia"

# Wikimedia's own dump of 1 November 2026 (26 November, Justin: "we only have wikipedia for 2023 can't we get the latest
# version", then "Official Nov 2026"): the multistream pages-articles file, 27.0 GB, SHA-1 checked against Wikimedia's
# sha1sums, read with the same reducer and volumes as the Simple English dump. Its volumes are a source of their own
# (enwiki2026-<year>-<n>), beside the 2023 snapshot's, so no voyage that read those changes.
EN2026_KEY = "wikipedia-en-2026"
EN2026_DUMP = "enwiki-20261101-pages-articles-multistream.xml.bz2"
EN2026_URL = f"https://dumps.wikimedia.org/enwiki/20261101/{EN2026_DUMP}"
EN2026_VOLUME_TITLE = "English Wikipedia (1 November 2026)"


# ---------------------------------------------------------------- the dump


def dump_path(path: str | Path = "", url: str = DUMP_URL, cache: str = CACHE) -> Path:
    """The XML dump: the path given (a test or a copy), else the cached download, downloaded once."""
    if path:
        return paths.resolve(path)
    p = paths.data_dir() / "wikipedia" / cache
    if p.exists() and p.stat().st_size > 0:
        return p
    from nothingup.corpus.sources.base import http_stream_to_file

    return http_stream_to_file(url, p, timeout=600)


# ---------------------------------------------------------------- wikitext to plain text

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REF = re.compile(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_BLOCK = re.compile(r"<(gallery|math|code|syntaxhighlight|timeline|score)\b[^>]*>.*?</\1>", re.S | re.I)
_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}", re.S)
_MEDIA = re.compile(
    r"\[\[(?:file|image|media|category|special|help|wikipedia|template|portal|draft|module)"
    r"\s*:[^\]]*\]\]",
    re.I,
)
_LINK = re.compile(r"\[\[([^\]|]+)\|([^\]]+)\]\]")
_LINK_BARE = re.compile(r"\[\[([^\]]+)\]\]")
_EXTLINK = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
_URL = re.compile(r"https?://\S+")
_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
_LIST = re.compile(r"^[*#:;]+\s*", re.M)
_TAG = re.compile(r"<[^>]+>")
_MAGIC = re.compile(r"__\w+__")


def plain(wikitext: str) -> str:
    """The article's readable text: no templates, refs, tables, files, categories or link markup."""
    t = _COMMENT.sub("", wikitext or "")
    t = _REF.sub("", t)
    t = _BLOCK.sub("", t)
    t = _TABLE.sub("", t)
    # templates nest; strip the innermost until none are left (bounded: a malformed page must not spin)
    for _ in range(12):
        nxt = _TEMPLATE.sub("", t)
        if nxt == t:
            break
        t = nxt
    # Strip nested [[File:...[[Link]]...]] blocks before normal wikilinks
    for _ in range(4):
        nxt = re.sub(
            r"\[\[(?:file|image|media|category|special|help|wikipedia|template|portal|draft|module)\s*:"
            r"(?:[^\[\]]|\[\[[^\[\]]*\]\])*\]\]",
            "",
            t,
            flags=re.I,
        )
        if nxt == t:
            break
        t = nxt
    t = _MEDIA.sub("", t)
    t = _LINK.sub(r"\2", t)
    t = _LINK_BARE.sub(r"\1", t)
    t = _EXTLINK.sub(r"\1", t)
    t = _URL.sub("", t)
    t = t.replace("'''", "").replace("''", "")
    t = _HEADING.sub(r"\1", t)
    t = _LIST.sub("", t)
    t = html.unescape(t)
    t = _TAG.sub("", t)
    t = _MAGIC.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n[ \t]+", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ---------------------------------------------------------------- the XML


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(el: ET.Element, name: str) -> ET.Element | None:
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _descendant(el: ET.Element, name: str) -> ET.Element | None:
    for c in el.iter():
        if _local(c.tag) == name:
            return c
    return None


def _page(elem: ET.Element) -> tuple[int, str, str, int] | None:
    """(page id, title, plain text, revision year) for a namespace-0 article, or None."""
    ns = _child(elem, "ns")
    if ns is None or (ns.text or "").strip() != "0":
        return None
    if _child(elem, "redirect") is not None:
        return None
    title = (_child(elem, "title").text or "").strip() if _child(elem, "title") is not None else ""
    ident = (_child(elem, "id").text or "").strip() if _child(elem, "id") is not None else ""
    rev = _child(elem, "revision")
    if not title or not ident or rev is None:
        return None
    text_el = _descendant(rev, "text")
    ts_el = _descendant(rev, "timestamp")
    if text_el is None or not text_el.text or ts_el is None or not ts_el.text:
        return None
    year_text = ts_el.text[:4]
    if not year_text.isdigit():
        return None
    text = plain(text_el.text)
    if len(text) < MIN_ARTICLE_CHARS:
        return None
    return int(ident), title, text, int(year_text)


def articles(dump: Path) -> Iterator[tuple[int, str, str, int]]:
    """Every article in the dump, one at a time (the XML is read streaming, page by page)."""
    with bz2.open(dump, "rb") as f:
        root = None
        for event, elem in ET.iterparse(f, events=("start", "end")):
            if event == "start":
                if root is None:
                    root = elem
                continue
            if _local(elem.tag) != "page":
                continue
            rec = _page(elem)
            elem.clear()
            if root is not None:
                root.clear()
            if rec is not None:
                yield rec


def _volumes(
    dump: Path,
    *,
    limit: int | None = None,
    offset: int = 0,
    target_chars: int = TARGET_CHARS,
    volume_title: str = VOLUME_TITLE,
    origin: str = DUMP_URL,
    records: Iterator[tuple[int, str, str, int]] | None = None,
) -> Iterator[BulkBook]:
    """Group articles into volumes by revision year and size; yield them as they fill, then the tail. `records` are
    the articles already read (a parallel pre-read, scripts/wikipedia_parallel.py), in dump order; else the dump is
    read here, one article at a time."""
    buffers: dict[int, list[str]] = {}
    sizes: dict[int, int] = {}
    counts: dict[int, int] = {}
    numbers: dict[int, int] = {}

    def take(year: int) -> BulkBook | None:
        chunks = buffers.pop(year, [])
        size = sizes.pop(year, 0)
        if not chunks:
            return None
        numbers[year] = numbers.get(year, 0) + 1
        n = numbers[year]
        body = "\n\n".join(chunks)
        ident = safe_id(f"{year}-{n:03d}")
        return BulkBook(
            ident=ident,
            title=f"{volume_title} · {year} · volume {n}",
            authors="Wikipedia contributors",
            language="en",
            published=year,
            origin=origin,
            text=body,
            extra={"articles": counts.pop(year, 0), "chars": size},
        )

    seen = yielded = 0
    for _ident, title, text, year in (records if records is not None else articles(dump)):
        chunk = f"== {title} ==\n\n{text}"
        buffers.setdefault(year, []).append(chunk)
        sizes[year] = sizes.get(year, 0) + len(chunk) + 2
        counts[year] = counts.get(year, 0) + 1
        if sizes[year] < target_chars:
            continue
        vol = take(year)
        if vol is None:
            continue
        if seen < offset:
            seen += 1
            continue
        yield vol
        yielded += 1
        if limit is not None and yielded >= limit:
            return
    for year in sorted(buffers):
        vol = take(year)
        if vol is None:
            continue
        if seen < offset:
            seen += 1
            continue
        yield vol
        yielded += 1
        if limit is not None and yielded >= limit:
            return


class SimpleWikipedia:
    key = KEY
    prefix = "simplewiki-"
    name = "Simple English Wikipedia"
    # The unsigned rule is the death rule's; a licensed modern source is exempt (set "modern"), and
    # every volume credits "Wikipedia contributors" in its author field.
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        yield from _volumes(
            dump_path(path),
            limit=limit,
            offset=offset,
            target_chars=TARGET_CHARS,
            volume_title=VOLUME_TITLE,
            origin=DUMP_URL,
        )


class EnglishWikipedia:
    """English Wikipedia from the Wikimedia plain-text parquet snapshot (20231101.en)."""

    key = EN_KEY
    prefix = "enwiki-"
    name = "English Wikipedia"
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", titles: str = "", **_):
        if titles:  # named articles (21 November: the Library's wings), one book an article
            yield from _named_articles(titles, limit, offset)
            return
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download

        if path:
            files = [Path(p) for p in sorted(Path(path).glob("*.parquet"))]
        else:
            prefix = f"{EN_CONFIG}/"
            files = [
                f for f in HfApi().list_repo_files(EN_REPO, repo_type="dataset")
                if f.startswith(prefix) and f.endswith(".parquet")
            ]
        buffers: list[str] = []
        size = 0
        n = 0
        seen = yielded = 0
        for file in files:
            if limit is not None and yielded >= limit:
                return
            local = (
                Path(file)
                if isinstance(file, Path)
                else Path(hf_hub_download(EN_REPO, file, repo_type="dataset",
                                          local_dir=str(paths.data_dir() / "wikipedia" / EN_CONFIG)))
            )
            table = pq.read_table(local, columns=["id", "url", "title", "text"])
            for row in table.to_pylist():
                title = (row.get("title") or "").strip()
                text = (row.get("text") or "").strip()
                if not title or len(text) < MIN_ARTICLE_CHARS:
                    continue
                chunk = f"== {title} ==\n\n{text}"
                buffers.append(chunk)
                size += len(chunk) + 2
                if size < EN_TARGET_CHARS:
                    continue
                n += 1
                vol = BulkBook(
                    ident=safe_id(f"{EN_SNAPSHOT_YEAR}-{n:03d}"),
                    title=f"{EN_VOLUME_TITLE} · {EN_SNAPSHOT_YEAR} · volume {n}",
                    authors="Wikipedia contributors",
                    language="en",
                    published=EN_SNAPSHOT_YEAR,
                    origin=f"https://en.wikipedia.org/ ({EN_CONFIG})",
                    text="\n\n".join(buffers),
                    extra={"articles": len(buffers), "chars": size},
                )
                buffers, size = [], 0
                if seen < offset:
                    seen += 1
                    continue
                yield vol
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
        if buffers:
            n += 1
            vol = BulkBook(
                ident=safe_id(f"{EN_SNAPSHOT_YEAR}-{n:03d}"),
                title=f"{EN_VOLUME_TITLE} · {EN_SNAPSHOT_YEAR} · volume {n}",
                authors="Wikipedia contributors",
                language="en",
                published=EN_SNAPSHOT_YEAR,
                origin=f"https://en.wikipedia.org/ ({EN_CONFIG})",
                text="\n\n".join(buffers),
                extra={"articles": len(buffers), "chars": size},
            )
            if seen >= offset and (limit is None or yielded < limit):
                yield vol


EN_API = "https://en.wikipedia.org/w/api.php"
EN_UA = "ThorpBooks/0.1 (https://github.com/Nothing-up/engine; book intake)"


def _article(title: str) -> tuple[str, str]:
    """One article's plain text and its canonical title, from the MediaWiki API (TextExtracts), or ("", title)."""
    from nothingup.corpus.sources.base import http_get

    r = http_get(
        EN_API,
        params={"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title, "format": "json"},
        headers={"User-Agent": EN_UA},
        timeout=60,
        interval=1.0,
    )
    r.raise_for_status()
    for page in (((r.json() or {}).get("query") or {}).get("pages") or {}).values():
        if page.get("extract"):
            return page["extract"], page.get("title") or title
    return "", title


def _named_articles(path: str, limit: int | None, offset: int):
    """The articles a titles file names, one book each (the dump's volumes group thousands; a wing wants each
    article on its own shelf). The same source and licence as the dump, CC BY-SA 4.0, read through the API."""
    import time
    from urllib.parse import quote

    if limit is not None and limit <= 0:
        return
    for title, _author, _year in read_titles(path)[offset : offset + limit if limit is not None else None]:
        try:
            text, canonical = _article(title)
        except Exception:  # noqa: BLE001
            continue
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < MIN_ARTICLE_CHARS:
            continue
        yield BulkBook(
            ident=safe_id(f"article-{canonical}"), title=canonical, authors="Wikipedia contributors", language="en",
            published=time.gmtime().tm_year,
            origin=f"https://en.wikipedia.org/wiki/{quote(canonical.replace(' ', '_'), safe=':/()')}",
            text=f"== {canonical} ==\n\n{text}", extra={"article": canonical},
        )


register_bulk(SimpleWikipedia())
register_bulk(EnglishWikipedia())


class EnglishWikipedia2026:
    """English Wikipedia from Wikimedia's official dump of 1 November 2026 (the multistream pages-articles file):
    every namespace-0 article that is not a redirect, reduced to plain text, in ten-million-character volumes by the
    year of its last revision. The dump is a download Justin approved, kept outside the repo; `--path` names it."""

    key = EN2026_KEY
    prefix = "enwiki2026-"
    name = "English Wikipedia (1 November 2026)"
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        if not path:
            raise RuntimeError(f"{EN2026_KEY}: --path the dump ({EN2026_DUMP}, from {EN2026_URL})")
        yield from _volumes(
            Path(path),
            limit=limit,
            offset=offset,
            target_chars=EN_TARGET_CHARS,
            volume_title=EN2026_VOLUME_TITLE,
            origin=EN2026_URL,
            records=pre_read(Path(path)),
        )


def pre_read(dump: Path) -> Iterator[tuple[int, str, str, int]] | None:
    """The articles scripts/wikipedia_parallel.py read on every core (<dump folder>/articles/block-*.jsonl), in dump
    order, when every block it planned is finished; else None (the gather reads the dump itself)."""
    import json

    out = dump.parent / "articles"
    plan = out / "plan.json"
    if not plan.exists():
        return None
    n = int(json.loads(plan.read_text())["blocks"])
    blocks = [out / f"block-{i:05d}.jsonl" for i in range(n)]
    if not all(Path(str(b) + ".done").exists() for b in blocks):
        return None

    def gen():
        for b in blocks:
            with b.open(encoding="utf-8") as f:
                for line in f:
                    ident, title, text, year = json.loads(line)
                    yield ident, title, text, year

    return gen()


register_bulk(EnglishWikipedia2026())
