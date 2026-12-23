"""EPUBs for a Kindle: a book's own text, the pages made from it, and the file (23 December 2026).

`library_books.epub` decides whether a copy may be given and what goes in it; this module only knows how. It stands in the
corpus layer and is imported directly: until this date the callers asked `protocols.get_hook("kindle_mod")` for it, nothing
in the engine registered one, and every Kindle download on the live site answered 501.

`held_back` is the last word on a copy, after the licence. The house once kept a list of the Project Gutenberg Australia
books still in copyright in the United States; that list did not come over to this repository. Public domain in Australia
does not settle the United States, so until each book has been checked again no copy from that source is given at all,
whatever a row of the register says.
"""

from __future__ import annotations

import html
import io
import re
import zipfile

#: the wings that have an EPUB of their own to download; none has been made in this repository
READY: frozenset[str] = frozenset()

#: source -> why no copy of any of its books is given
HELD_BACK_SOURCES: dict[str, str] = {
    "gutenberg-australia": "public domain in Australia; its United States copyright has not been checked",
}

_START = re.compile(r"^\*\*\*[ \t]*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I | re.M)
_END = re.compile(r"^\*\*\*[ \t]*END OF (?:THE|THIS) PROJECT GUTENBERG", re.I | re.M)
_PIECE = re.compile(r"\s*<eos>\s*<bos>\s*|\s*<(?:eos|bos)>\s*")
#: what XML 1.0 does not allow in a file at all, escaped or not; one such character and a Kindle refuses the book
_NOT_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_SHORT = 60  # wrapped prose runs to about 70 characters a line; lines all shorter than this are verse or a list

CSS = """body { margin: 0 5%; line-height: 1.45; }
h1 { margin: 25% 0 0.6em; font-size: 1.7em; line-height: 1.2; text-align: center; }
p { margin: 0; text-indent: 1.3em; }
p.first, p.verse, p.by, p.small { text-indent: 0; }
p.verse { margin: 0.8em 0 0.8em 1.3em; }
p.by { font-size: 1.1em; text-align: center; }
p.small { margin-top: 1.5em; font-size: 0.85em; text-align: center; }
hr { width: 30%; margin: 1.6em auto; }
"""


def held_back(source: str | None) -> str | None:
    """Why no copy of a book from this source may be given, or None when its licence alone decides."""
    return HELD_BACK_SOURCES.get(source or "")


# ------------------------------------------------------------------------------------------------ a book's own text


def body_span(source: str, book_id: str, text: str) -> tuple[int, int]:
    """[start, end) of the book itself: a Project Gutenberg text without the banner, licence and closing lines a file may
    still carry. Any other text is all body."""
    if source not in ("gutenberg", "gutenberg-australia"):
        return 0, len(text)
    head = _START.search(text)
    start = head.end() if head else 0
    tail = _END.search(text, start)
    return start, tail.start() if tail else len(text)


def body_text(source: str, book_id: str) -> str:
    """A book's text without its banners. FileNotFoundError when neither the drive nor the cloud copy has it."""
    from nothingup.corpus.sources import load_text

    text = load_text(book_id)
    start, end = body_span(source, book_id, text)
    return text[start:end].strip("\n")


# ------------------------------------------------------------------------------------------------------------ pages


def _esc(text: str) -> str:
    return html.escape(_NOT_XML.sub("", text), quote=True)


def _paras(text: str) -> str:
    """Plain text as XHTML: a paragraph to each run of lines, its wrapped lines joined. Verse, and any other run whose
    lines are all short, keeps its line breaks. The seams of a packed volume become a rule."""
    out: list[str] = []
    for n, piece in enumerate(_PIECE.split(text.replace("\r\n", "\n").replace("\r", "\n"))):
        if n and out:
            out.append("<hr/>")
        first = True
        for block in re.split(r"\n[ \t]*\n", piece):
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if not lines:
                continue
            if len(lines) > 1 and max(map(len, lines)) < _SHORT:
                out.append('<p class="verse">' + "<br/>\n".join(map(_esc, lines)) + "</p>")
            else:
                out.append(f"<p{' class="first"' if first else ''}>" + _esc(" ".join(lines)) + "</p>")
            first = False
    return "\n".join(out)


def _page(title: str, body: str, lang: str = "en") -> str:
    """One XHTML page. `body` is markup already; `title` is not."""
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{_esc(lang)}" xml:lang="{_esc(lang)}">\n'
        f'<head><title>{_esc(title) or "Untitled"}</title><link rel="stylesheet" type="text/css" href="book.css"/></head>\n'
        f"<body>\n{body or '<p></p>'}\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------------------------------------- the file

Nav = list[tuple[str, str, list[tuple[str, str]]]]


def _nav_page(title: str, nav: Nav, lang: str) -> str:
    items = []
    for f, name, kids in nav:
        sub = "".join(f'<li><a href="{f2}">{_esc(t2)}</a></li>\n' for f2, t2 in kids)
        items.append(f'<li><a href="{f}">{_esc(name)}</a>' + (f"\n<ol>\n{sub}</ol>" if sub else "") + "</li>")
    return _page(title, '<nav epub:type="toc" id="toc">\n<h1>Contents</h1>\n<ol>\n' + "\n".join(items) + "\n</ol>\n</nav>", lang)


def _ncx(title: str, uid: str, nav: Nav) -> str:
    """The EPUB 2 contents, which older Kindle conversions still read."""
    n = 0

    def point(f: str, name: str, inner: str = "") -> tuple[int, str]:
        nonlocal n
        n += 1
        return n, f'<navPoint id="n{n}" playOrder="{n}"><navLabel><text>{_esc(name)}</text></navLabel><content src="{f}"/>'

    out = []
    for f, name, kids in nav:
        out.append(point(f, name)[1] + "".join(point(f2, t2)[1] + "</navPoint>\n" for f2, t2 in kids) + "</navPoint>")
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        f'<head><meta name="dtb:uid" content="{_esc(uid)}"/><meta name="dtb:depth" content="{2 if any(k for _, _, k in nav) else 1}"/></head>\n'
        f"<docTitle><text>{_esc(title)}</text></docTitle>\n<navMap>\n" + "\n".join(out) + "\n</navMap>\n</ncx>\n"
    )


def _zip(title: str, uid: str, stamp: str, pages: list[tuple[str, str, str]], nav: Nav, *, author: str = "",
         lang: str = "en", rights: str = "") -> bytes:  # fmt: skip
    """An EPUB 3 with an EPUB 2 contents beside it. `pages` is (file, title, xhtml) in reading order; `nav` is
    (file, title, [(file, title)]); `stamp` is the day it was made. The same arguments give the same bytes."""
    items = "\n".join(f'<item id="p{i}" href="{f}" media-type="application/xhtml+xml"/>' for i, (f, _, _) in enumerate(pages))
    spine = "\n".join(f'<itemref idref="p{i}"/>' for i in range(len(pages)))
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" xml:lang="{_esc(lang)}">\n'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'<dc:identifier id="uid">{_esc(uid)}</dc:identifier>\n<dc:title>{_esc(title)}</dc:title>\n<dc:language>{_esc(lang)}</dc:language>\n'
        + (f"<dc:creator>{_esc(author)}</dc:creator>\n" if author else "")
        + (f"<dc:rights>{_esc(rights)}</dc:rights>\n" if rights else "")
        + f'<dc:publisher>Nothing Up</dc:publisher>\n<meta property="dcterms:modified">{_esc(stamp)}T00:00:00Z</meta>\n</metadata>\n'
        '<manifest>\n<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>\n<item id="css" href="book.css" media-type="text/css"/>\n'
        f'{items}\n</manifest>\n<spine toc="ncx">\n{spine}\n</spine>\n</package>\n'
    )
    container = (
        '<?xml version="1.0" encoding="utf-8"?>\n<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>\n'
    )
    files = [("META-INF/container.xml", container), ("OEBPS/content.opf", opf), ("OEBPS/nav.xhtml", _nav_page(title, nav, lang)),
             ("OEBPS/toc.ncx", _ncx(title, uid, nav)), ("OEBPS/book.css", CSS), *((f"OEBPS/{f}", x) for f, _, x in pages)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        # the media type comes first and uncompressed: it is how a reader knows the file for an EPUB
        for name, body, how in [("mimetype", "application/epub+zip", zipfile.ZIP_STORED), *((n, b, zipfile.ZIP_DEFLATED) for n, b in files)]:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = how
            info.external_attr = 0o644 << 16
            z.writestr(info, body.encode("utf-8"))
    return buf.getvalue()
