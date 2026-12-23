"""A book's Kindle copy: that one is made without the app registering anything, that the file is a sound EPUB, and that a
copy is refused where the rights do not settle it (23 December 2026: every download on the live site answered 501)."""

from __future__ import annotations

import io
import posixpath
import xml.etree.ElementTree as ET
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nothingup.corpus import kindle, library_books, manifest
from nothingup.corpus import sources as corpus_sources
from nothingup.factory.library_routes import (
    build_library_router,  # loads the app's own hooks before a test stands in for one
)
from nothingup.kernel import protocols

X = "{http://www.w3.org/1999/xhtml}"
OPF = "{http://www.idpf.org/2007/opf}"
NCX = "{http://www.daisy.org/z3986/2005/ncx/}"

STORY = "".join(
    f"\n\nCHAPTER {n}\n\n" + ("It was a long road and the horses were tired & wet, and nobody <said> so for many a mile\n"
    "until the inn came into view, its lamp swinging in the rain beside the ford.\n\n") * 30
    for n in ("I", "II", "III", "IV")
)  # fmt: skip


class Row:
    def __init__(self, source: str, title: str = "The Ford & the Inn", author: str = "A. Writer", language: str = "en") -> None:
        self.source, self.title, self.author, self.language = source, title, author, language


class Passport:
    rights: str | None = "public-domain-us"
    known = True

    def _books(self, ids: list[str]) -> list[dict]:
        return [{"id": ids[0], "rights": self.rights}] if self.known else []


@pytest.fixture
def shelf(monkeypatch: pytest.MonkeyPatch):
    """One book on the shelf, and the register's answer about it; both can be changed by the test."""
    passport = Passport()
    state = {"book": Row("gutenberg"), "text": STORY, "passport": passport}
    monkeypatch.setitem(protocols._HOOKS, "passport_mod", lambda: passport)
    monkeypatch.delitem(protocols._HOOKS, "kindle_mod", raising=False)
    monkeypatch.setattr(manifest, "get", lambda _id: state["book"])

    def load(_id: str, clean: str = "raw") -> str:
        if state["text"] is None:
            raise FileNotFoundError(_id)
        return state["text"]

    monkeypatch.setattr(corpus_sources, "load_text", load)
    return state


def check_epub(data: bytes) -> dict[str, str]:
    """What an EPUB reader needs before it opens a file: returns the pages in reading order, as their text."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        first = z.infolist()[0]
        assert (first.filename, first.compress_type) == ("mimetype", zipfile.ZIP_STORED)
        assert z.read("mimetype") == b"application/epub+zip"
        names = set(z.namelist())
        assert len(names) == len(z.namelist())
        docs = {n: ET.fromstring(z.read(n)) for n in names if n.endswith((".xml", ".opf", ".ncx", ".xhtml"))}
    root = docs["META-INF/container.xml"].find(".//{*}rootfile").get("full-path")
    base, opf = posixpath.dirname(root), docs[root]
    items = {i.get("id"): i for i in opf.iter(OPF + "item")}
    listed = {posixpath.join(base, i.get("href")) for i in items.values()}
    assert listed | {"mimetype", "META-INF/container.xml", root} == names
    for need in ("identifier", "title", "language"):
        assert opf.find(".//{http://purl.org/dc/elements/1.1/}" + need).text
    assert [i.get("href") for i in items.values() if i.get("properties") == "nav"] == ["nav.xhtml"]
    links = [a.get("href") for a in docs[f"{base}/nav.xhtml"].iter(X + "a")]
    assert links == [c.get("src") for c in docs[f"{base}/toc.ncx"].iter(NCX + "content")]
    assert {posixpath.join(base, h) for h in links} <= names
    spine = [posixpath.join(base, items[r.get("idref")].get("href")) for r in opf.iter(OPF + "itemref")]
    assert spine and len(set(spine)) == len(spine)
    return {p: "".join(docs[p].find(X + "body").itertext()) for p in spine}


def test_a_copy_is_made_with_a_page_a_chapter(shelf) -> None:
    data, meta = library_books.epub("pg1")
    pages = check_epub(data)
    assert list(pages) == ["OEBPS/front.xhtml", *(f"OEBPS/text{n:03d}.xhtml" for n in range(1, 5))]
    front = pages["OEBPS/front.xhtml"]
    assert "The Ford & the Inn" in front and "A. Writer" in front and "Public domain in the United States" in front
    # every word of the book is there, in order, its marks intact
    assert " ".join(" ".join(t for p, t in pages.items() if "text" in p).split()) == " ".join(STORY.split())
    assert meta["bytes"] == len(data) and meta["words"] == len(STORY.split())
    assert library_books.epub("pg1")[0] == data


def test_a_long_book_with_no_chapters_comes_in_parts(shelf) -> None:
    shelf["text"] = "\n\n".join(f"Paragraph {n} says a little more about the weather and the state of the road." for n in range(3000))
    pages = check_epub(library_books.epub("pg1")[0])
    assert len(pages) > 3
    assert " ".join(" ".join(t for p, t in pages.items() if "text" in p).split()) == " ".join(shelf["text"].split())


def test_text_a_kindle_would_refuse_is_cleaned(shelf) -> None:
    shelf["text"] = "One\x00 two\x0b three \ufffe four.\n\nRoses are red,\nViolets are blue.\n<eos>\n<bos>\nThe next paper begins."
    shelf["book"] = Row("gutenberg", title="A <b>bold</b> title\x07", author="", language="ga")
    data, _ = library_books.epub("pg1")
    pages = check_epub(data)
    assert "One two three  four." in pages["OEBPS/text001.xhtml"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        body = z.read("OEBPS/text001.xhtml").decode()
        assert "Roses are red,<br/>\nViolets are blue." in body and "<hr/>" in body and 'lang="ga"' in body
        assert "<dc:language>ga</dc:language>" in z.read("OEBPS/content.opf").decode()


@pytest.mark.parametrize("rights", ["cc-by-nc-nd-4.0", "public-domain-au", "unprovenanced", "no such licence"])
def test_no_copy_where_the_licence_does_not_let_one_be_given(shelf, rights: str) -> None:
    shelf["passport"].rights = rights
    with pytest.raises(ValueError, match="do not let a copy be given"):
        library_books.epub("pg1")


def test_no_copy_when_the_register_does_not_answer(shelf) -> None:
    # the source's usual licence would have allowed it
    assert library_books.rights_of(None, "gutenberg")["kindle"]
    shelf["passport"].known = False
    with pytest.raises(ValueError, match="could not be read"):
        library_books.epub("pg1")


def test_gutenberg_australia_is_held_back_whatever_its_row_says(shelf) -> None:
    shelf["book"] = Row("gutenberg-australia")
    with pytest.raises(ValueError, match="United States copyright has not been checked"):
        library_books.epub("pga-0100011")


def test_the_route_sends_a_file_and_says_no_plainly(shelf) -> None:
    app = FastAPI()
    app.include_router(build_library_router())
    client = TestClient(app)
    ok = client.get("/api/book/epub", params={"id": "pg1"})
    assert ok.status_code == 200 and ok.headers["content-type"] == "application/epub+zip"
    assert 'filename="The-Ford-the-Inn.epub"' in ok.headers["content-disposition"]
    check_epub(ok.content)
    shelf["text"] = None
    assert client.get("/api/book/epub", params={"id": "pg1"}).status_code == 404
    shelf["passport"].rights = "cc-by-nc-nd-4.0"
    assert client.get("/api/book/epub", params={"id": "pg1"}).status_code == 403


def test_a_gutenberg_banner_is_not_part_of_the_book() -> None:
    text = "A banner\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nThe book.\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nLicence"
    start, end = kindle.body_span("gutenberg", "pg1", text)
    assert text[start:end] == "The book.\n"
    assert kindle.body_span("common-pile-pre-1929", "cp29-x", text) == (0, len(text))
