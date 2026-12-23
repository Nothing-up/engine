"""A collection's books, for the Library's wing pages (26 November, Justin: "I'm able to click books and a modal opens
with all the books and if possible allows us to read the book or send it to a kindle if the license allows").

`books(list_path)` reads a list's rows and returns each book with what the register knows of it, and two answers from
its rights: may it be READ here (the reader, thorp/../lib/reader.ts, shows the stripped text on this non-commercial
site), and may a copy be GIVEN for a Kindle (an EPUB anyone may have). `epub(book_id)` makes that copy, written with
`corpus/kindle.py`.

Reading needs only rights the register records: a book with none (`unprovenanced`) is not shown. A Kindle copy is
narrower, because the EPUB says "public domain" and is handed on: public domain in the US, CC0, and the text we wrote
ourselves. Public domain in Australia alone is not enough: a book published after 1929 may be in copyright in the
United States; never a Gutenberg Australia book (kindle.py holds the source back: its United States copyright is unchecked),
and never CC BY-NC-ND (Hansard's terms among them) or a licence that asks for terms a copy would have to carry.
"""

from __future__ import annotations

import csv
import hashlib
import re
import time

from nothingup.corpus import licences as _licences
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

# rights key -> (what a reader sees, may it be read here, may a Kindle copy be given), derived from library.licences
RIGHTS: dict[str, tuple[str, bool, bool]] = _licences.reader_rights_map()
LIMIT_MAX = 500


def rights_of(key: str | None, source: str | None = None) -> dict:
    if not key and source:
        from nothingup.corpus import corpus_digest

        key = corpus_digest.RIGHTS_BY_SOURCE.get(source) or _licences.SOURCE_DEFAULT_LICENCE.get(source) or key
    lic = _licences.get_licence(key, source)
    if lic is not None and (key or source):
        return {
            "rights": key or lic.id,
            "licence_id": lic.id,
            "rights_label": lic.reader_label,
            "read": lic.readable_on_site,
            "kindle": lic.kindle_redistributable,
        }
    label, read, kindle = RIGHTS.get(key or "", (key or "No rights recorded", False, False))
    return {"rights": key, "rights_label": label, "read": read, "kindle": kindle}


def _ids(list_path: str) -> list[str]:
    """A list's book ids in its own order, read from its rows without fetching (refs only: `local:<id>` or
    `<source>:<ident>`); a title-matched row, which names no book, is left out. Accepts comma-separated list paths
    so a multi-list collection can be viewed as a single combined table."""
    from nothingup.corpus.sources import base, bulk

    # a bulk source (gutenberg-australia, the web volumes ...) names its books by prefix + ident too; without it a
    # list's bulk rows were dropped (27 November: the 70m's Australian authors listed 304 of its 607 books)
    sources = {**bulk.bulk_sources(), **base._sources()}
    out = []
    for lp in (x.strip() for x in list_path.split(",") if x.strip()):
        p = paths.sized_list(paths.ROOT / "ships" / lp)
        if not lp.startswith("lists/") or ".." in lp or not p.exists():
            raise LookupError(f"no list {lp}")
        with p.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ref = r.get("text") or ""
                if ":" not in ref:
                    continue
                key, ident = ref.split(":", 1)
                bid = ident if key == "local" else sources[key].prefix + ident if key in sources else None
                if bid:
                    out.append(bid)
    return out


_SITTING = re.compile(r"(?:^|[-_])((?:18|19|20)\d{2})(0[1-9]|1[0-2])([0-2]\d|3[01])_")
SORTS = ("title", "author", "published", "source")
_HARVEST = re.compile(r"harvest:\s*[^/\s]+/((?:1[4-9]|20)\d{2})/")


# volumes of web pages whose page index (thorp/sources/open_corpus.py `page_index`) gives each page's crawl date: the
# dataset's own year ("published 2026") is not the pages', so the listing shows when they were crawled instead
WEB_PAGES = ("australian-web-1b", "australian-web-5b")

# a source whose books the register keeps no author for, but whose author is the institution itself
SOURCE_AUTHOR = {
    "hansard": "Parliament of Australia", "hansard-speech": "Parliament of Australia",
    "hansard-qwn": "Parliament of Australia", "legislation": "Commonwealth of Australia",
}


def _plausible(year: int) -> bool:
    return 1400 <= year <= time.localtime().tm_year


def _published(book_id: str, year: int | None, record: str | None) -> tuple[int | None, int | None, int | None, str | None]:
    """When a book was published, as (year, month, day, where it was read), as far as the register can say it without
    guessing: a Hansard sitting's date in its id (year, month and day: 26 November, Justin: "for things like
    parliamentary hearings ... a column for month and year"), else the metadata's year, else the year its harvest
    path is filed under, else the year its source's record gives ("published 1924", from the statute book, the
    British Library ...). A Gutenberg book records its author's life dates, not its publication, so it has none here
    rather than a year read off its pages."""
    m = _SITTING.search(book_id)
    if m and _plausible(int(m.group(1))):
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), "the sitting's date"
    if year:
        return int(year), None, None, "the catalogue"
    # a harvested record's path names the year it was filed under; some Hansard records give an issue number as their
    # year ("published 2084" for hofreps/2002/2084-3.xml), so the path is the better witness where it is there
    h = _HARVEST.search(record or "")
    if h and _plausible(int(h.group(1))):
        return int(h.group(1)), None, None, "the harvest path"
    m = re.match(r"published\s+(\d{4})", (record or "").strip())
    if m and _plausible(int(m.group(1))):
        return int(m.group(1)), None, None, "the source's record"
    return None, None, None, None


def books(
    list_path: str,
    offset: int = 0,
    limit: int = 200,
    q: str = "",
    sort: str = "",
    order: str = "asc",
    ctx: str = "",
    mode: str = "eligible",
    packing: str = "chunkable",
    tokeniser: str = "",
) -> dict:
    """A page of a list's books, each with the register's title, author, published year, source, size and rights, and
    whether it may be read here and given for a Kindle. `q` keeps the books whose title or author holds it; `sort`
    (title, author, published, source) orders the whole list before the page is cut, a missing value last.
    When `ctx` is set (e.g. `2k`, `4k`, `8k`), keeps only books/volumes with at least one matching `<eos>` span."""
    from sqlalchemy import text

    from nothingup.corpus import context_spans as cs
    from nothingup.corpus import kindle

    store = _protocols.get_hook("store_mod")()

    ctx_clean = (ctx or "").strip().lower()
    use_ctx = bool(ctx_clean and ctx_clean != "all")
    mode_val: cs.FilterMode = "strict" if (mode or "").strip().lower() == "strict" else "eligible"
    pack_val: cs.PackingKind = "atomic" if (packing or "").strip().lower() == "atomic" else "chunkable"
    tok_id = (tokeniser or "").strip() or None
    span_cache = cs.SpanBinCache(tok_id) if use_ctx and tok_id else None
    sep_ids = cs._sep_ids_for(tok_id) if use_ctx and tok_id else None

    ids = _ids(list_path)
    with store.session() as s:
        got = s.execute(text(
            "select b.id, b.title, b.author, b.source, b.nation, b.rights, b.licence_id, b.chars, b.text, m.published_year "
            "from library.documents b left join library.document_metadata m on m.document_id = b.id where b.id = any(:ids)"),
            {"ids": ids}).mappings().all()  # fmt: skip
    rows = {r["id"]: r for r in got}
    out = []
    for b in dict.fromkeys(ids):
        r = rows.get(b)
        if r is None:
            continue
        span_fields: dict = {}
        if use_ctx:
            b_bins, _est = cs.book_span_bins(
                b,
                tok_id,
                source=r["source"],
                chars=r["chars"],
                sep_ids=sep_ids,
                cache=span_cache,
            )
            filt = cs.filter_bins_summary(b_bins, ctx_clean, mode=mode_val, packing=pack_val)
            if filt["spans"] <= 0:
                continue
            span_fields = {
                "spans": sum(v["spans"] for v in b_bins.values()),
                "tokens": sum(v["tokens"] for v in b_bins.values()),
                "matching_spans": filt["spans"],
                "matching_tokens": filt["tokens"],
            }
        year, month, day, how = _published(b, r["published_year"], r["text"])
        crawl = None
        if r["source"] in WEB_PAGES:  # a volume of web pages: when they were crawled, not the dataset's year
            from nothingup.corpus.sources import open_corpus

            summ = open_corpus.pages_summary(r["source"], b)
            year = month = day = how = None
            if summ and summ["crawled"]:
                crawl = {"pages": summ["count"], "first": summ["crawled"][0][:10], "last": summ["crawled"][1][:10]}
        rt = rights_of(r["rights"] or (r["licence_id"] if r["licence_id"] != "unprovenanced" else None), r["source"])
        if rt["kindle"] and (why := kindle.held_back(r["source"])):
            rt = {**rt, "kindle": False, "held_back": why}
        author = (r["author"] or "").strip()
        author_from = "the register" if author else None
        if not author and r["source"] in SOURCE_AUTHOR:
            author, author_from = SOURCE_AUTHOR[r["source"]], "its source"
        out.append({"id": b, "title": r["title"] or b, "author": author, "author_from": author_from, "source": r["source"],
                    "nation": r["nation"], "chars": r["chars"], "published": year, "published_month": month, "published_day": day,
                    "published_from": how, "crawled": crawl, **rt, **span_fields})
    if span_cache is not None:
        span_cache.save()
    if q.strip():
        needle = q.strip().lower()
        out = [x for x in out if needle in x["title"].lower() or needle in x["author"].lower()]
    if sort in SORTS:
        have = [x for x in out if x[sort] not in (None, "")]
        missing = [x for x in out if x[sort] in (None, "")]
        def key(x):  # a date sorts by year, then month, then day, where they are known
            if sort == "published":
                return (x["published"], x["published_month"] or 0, x["published_day"] or 0)
            return x[sort].lower() if isinstance(x[sort], str) else x[sort]

        have.sort(key=key, reverse=order == "desc")
        out = have + missing
    offset, limit = max(0, int(offset)), max(1, min(int(limit), LIMIT_MAX))
    return {"list": list_path, "total": len(out), "listed": len(ids), "offset": offset, "sort": sort or None,
            "order": order if sort in SORTS else None, "ctx": ctx_clean if use_ctx else None,
            "mode": mode_val if use_ctx else None, "books": out[offset:offset + limit],
            "can_read": sum(1 for x in out if x["read"]),
            "dated": sum(1 for x in out if x["published"]),
            "monthly": sum(1 for x in out if x["published_month"])}


def epub(book_id: str) -> tuple[bytes, dict]:
    """One book as an EPUB for a Kindle, if its rights let a copy be given; ValueError otherwise."""
    from nothingup.corpus import kindle, manifest

    book = manifest.get(book_id)
    if book is None:
        raise LookupError(f"no book {book_id}")
    passport = _protocols.get_hook("passport_mod")()

    # the source's usual licence is not good enough for a copy: a register that did not answer for this book refuses it
    row = next(iter(passport._books([book_id])), None)
    if row is None:
        raise ValueError(f"{book.title or book_id}: its rights could not be read, so no copy is given")
    rt = rights_of(row.get("rights"), book.source)
    if not rt["kindle"]:
        raise ValueError(f"{book.title}: its rights ({rt['rights_label']}) do not let a copy be given")
    if why := kindle.held_back(book.source):
        raise ValueError(f"{book.title}: held back ({why})")
    try:
        text = kindle.body_text(book.source, book_id)
    except FileNotFoundError as exc:
        raise LookupError(f"the text of {book_id} is not to hand") from exc
    stamp = time.strftime("%Y-%m-%d")
    title, author = book.title or book_id, book.author or ""
    lang = book.language or "en"
    lic = _licences.get_licence(rt.get("rights"), book.source)  # some open licences ask that a copy name and link them
    terms = f'<br/><a href="{kindle._esc(lic.url)}">{kindle._esc(lic.name)}</a>' if lic is not None and lic.url else ""
    front = (f"<h1>{kindle._esc(title)}</h1>\n" + (f"<p class=\"by\">{kindle._esc(author)}</p>\n" if author else "")
             + f"<p class=\"small\">From the Library of Nothing Up, {stamp}. {kindle._esc(rt['rights_label'])}.{terms}</p>")
    pages = [("front.xhtml", title, kindle._page(title, front, lang))]
    # a chapter a page, named in the contents, where the text shows its chapters (27 November, thorp/chapters.py);
    # otherwise numbered parts when it is long, or the whole text as one page
    from nothingup.corpus import chapters

    found = chapters.find(text)
    cuts = ([{"title": "Opening", "at": 0}] if found and found[0]["at"] > 0 and text[:found[0]["at"]].strip() else []) + found
    if not cuts and len(text) > 2 * chapters.AUTO_PART:  # a long text in one page is slow to open and has no contents
        cuts = [{"title": p["title"], "at": p["start"]} for p in chapters.parts(text)]
    cuts = cuts or [{"title": "The text", "at": 0}]
    toc = []
    for n, c in enumerate(cuts):
        end = cuts[n + 1]["at"] if n + 1 < len(cuts) else len(text)
        f = f"text{n + 1:03d}.xhtml"
        pages.append((f, c["title"], kindle._page(c["title"], kindle._paras(text[c["at"]:end]), lang)))
        toc.append((f, c["title"]))
    nav = [("front.xhtml", title, toc)]
    uid = "urn:nothing-up:book:" + book_id + ":" + hashlib.sha1(text.encode()).hexdigest()[:16]
    data = kindle._zip(f"{title} (Nothing Up)", uid, stamp, pages, nav, author=author, lang=lang, rights=rt["rights_label"])
    return data, {"book": book_id, "title": title, "bytes": len(data), "words": len(text.split())}
