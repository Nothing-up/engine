"""Global contract & regression tests for all Nothing Up library corpus adapters.

Covers:
1. Catalog <-> bulk registry <-> licences <-> corpus_digest integrity across all 250+ sources.
2. Commercial vs NC/ND/copyleft allowlist walls & SPDX precedence parsing.
3. High-impact parser & adapter bug regressions (MCP spec/, Hansard, OpenStax, Classics, FHIR, Land, etc.).
4. Volume packing, `limit=0`, no double-prefixing, and `VolumeDirSource` sensitive-hearing filtering.
5. HTTP 429 retry, atomic `.part` cleanup, and collision-safe Dolma 3 shard tags.
"""

from __future__ import annotations

import io
import json
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from nothingup.corpus import corpus_digest, licences, ocr
from nothingup.corpus.sources import (
    archive,
    arxiv_maths,
    arxiv_physics,
    authority,
    base,
    bulk,
    catalog,
    character_inquiries,
    classics,
    common_pile_code,
    common_pile_open,
    cuneiform,
    cybernetics,
    dolma3,
    forums,
    hansard,
    land_open,
    licence_gates,
    mcp_corpus,
    open_knowledge_expansion,
    open_maths,
    packing,
    tool_corpus,
    tool_corpus_markup,
    verticals,
    webtext,
    wikipedia,
)


# ---------------------------------------------------------------- 1. Catalog & Registry Contracts


def test_catalog_and_bulk_registry_integrity():
    srcs = bulk.bulk_sources()
    item_srcs = base._sources()
    cat_keys = [s["key"] for s in catalog.SOURCES]
    assert len(cat_keys) == len(set(cat_keys)), f"Duplicate catalog keys: {[k for k, v in Counter(cat_keys).items() if v > 1]}"

    cat_by_key = {s["key"]: s for s in catalog.SOURCES}

    # Every registered BulkSource must appear in catalog, licences, and corpus_digest
    for key, src in srcs.items():
        assert key in cat_by_key, f"Registered BulkSource {key!r} missing from catalog.SOURCES"
        assert key in licences.SOURCE_DEFAULT_LICENCE, f"Registered BulkSource {key!r} missing from licences.SOURCE_DEFAULT_LICENCE"
        assert key in corpus_digest.RIGHTS_BY_SOURCE, f"Registered BulkSource {key!r} missing from corpus_digest.RIGHTS_BY_SOURCE"

        cat_unsigned = bool(cat_by_key[key].get("unsigned", False))
        src_unsigned = bool(getattr(src, "unsigned", False))
        assert cat_unsigned == src_unsigned, f"unsigned mismatch for {key}: catalog={cat_unsigned} vs adapter={src_unsigned}"

    # Zero prefix collisions among registered BulkSources (prevents commercial/NC manifest ID collisions)
    prefixes: dict[str, list[str]] = {}
    for key, src in srcs.items():
        prefixes.setdefault(src.prefix, []).append(key)
    collisions = {p: ks for p, ks in prefixes.items() if len(ks) > 1}
    assert collisions == {}, f"BulkSource prefix collisions: {collisions}"

    # Valid catalog status values and no bogus `"adapter": "slq"` leaks on unrelated entries
    valid_statuses = {"admitted", "gated", "walled", "set aside", "awaits S5 (unsigned work)"}
    for entry in catalog.SOURCES:
        assert entry["status"] in valid_statuses, f"Malformed status for {entry['key']}: {entry['status']!r}"
        if entry["key"] != "slq":
            assert entry.get("adapter") != "slq", f"Unrelated catalog entry {entry['key']} still points at adapter 'slq'"
            assert "gather slq" not in (entry.get("how") or ""), f"Unrelated entry {entry['key']} has copy-pasted slq 'how'"
        # ratings-ncd must use hyphenated adapter key
        if entry["key"] == "ratings-ncd":
            assert entry["adapter"] == "ratings-ncd"
            assert entry["adapter"] in srcs
        # Known item source (gutenberg) is valid
        if entry["key"] == "gutenberg":
            assert entry["adapter"] in item_srcs


# ---------------------------------------------------------------- 2. Commercial Licence Walls & SPDX


def test_spdx_man_permissive_parentheses_and_precedence():
    assert tool_corpus_markup.man_permissive("MIT") is True
    assert tool_corpus_markup.man_permissive("MIT AND BSD-3-Clause") is True
    assert tool_corpus_markup.man_permissive("GPL-2.0-or-later OR MIT") is True
    # Regression: previously split OR before AND ignoring parens, wrongly returning True!
    assert tool_corpus_markup.man_permissive("GPL-2.0-or-later AND (MIT OR BSD-3-Clause)") is False
    assert tool_corpus_markup.man_permissive("(GPL-2.0-only OR LGPL-2.1-only) AND MIT") is False
    assert tool_corpus_markup.man_permissive("Linux-man-pages-copyleft") is False
    assert tool_corpus_markup.man_permissive("") is False
    assert tool_corpus_markup.man_licence("/* SPDX-License-Identifier: MIT */") == "MIT"


def test_arxiv_robotics_strict_licence_allowlist(tmp_path: Path):
    # Create a tiny valid TeX tarball
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        body = (
            "\\documentclass{article}\n\\begin{document}\n"
            + ("Robot kinematics and control theory. " * 120)
            + "\n\\end{document}\n"
        ).encode("utf-8")
        ti = tarfile.TarInfo("main.tex")
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
    (tmp_path / "p.tar.gz").write_bytes(tar_buf.getvalue())

    rows = [
        {"id": "2501.00001", "title": "CCBY", "authors": "A", "license": "http://creativecommons.org/licenses/by/4.0/", "tar": "p.tar.gz"},
        {"id": "2501.00002", "title": "NONEXCL", "authors": "A", "license": "http://arxiv.org/licenses/nonexclusive-distrib/1.0/", "tar": "p.tar.gz"},
        {"id": "2501.00003", "title": "BYND", "authors": "A", "license": "http://creativecommons.org/licenses/by-nd/4.0/", "tar": "p.tar.gz"},
        {"id": "2501.00004", "title": "BYNCND", "authors": "A", "license": "http://creativecommons.org/licenses/by-nc-nd/4.0/", "tar": "p.tar.gz"},
        {"id": "2501.00005", "title": "EMPTY", "authors": "A", "license": "", "tar": "p.tar.gz"},
        {"id": "2501.00006", "title": "BYNCSA", "authors": "A", "license": "http://creativecommons.org/licenses/by-nc-sa/4.0/", "tar": "p.tar.gz"},
        {"id": "2501.00007", "title": "CC0", "authors": "A", "license": "http://creativecommons.org/publicdomain/zero/1.0/", "tar": "p.tar.gz"},
    ]
    (tmp_path / "papers.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    comm = list(verticals._arxiv_robotics_pieces(tmp_path, nc_only=False))
    nc = list(verticals._arxiv_robotics_pieces(tmp_path, nc_only=True))

    assert len(comm) == 2
    assert all(any(tag in p for tag in ("2501.00001", "2501.00007")) for p in comm)
    assert len(nc) == 1
    assert "2501.00006" in nc[0]


def test_licence_walls_across_expansion_forums_mcp_common_pile_cybernetics():
    # NASA NTRS must reject GOVT_USE (contractor Government Purpose Rights)
    assert open_knowledge_expansion.is_nasa_ntrs_public_domain({"copyright_type": "GOVT_USE"}) is False
    assert open_knowledge_expansion.is_nasa_ntrs_public_domain({"copyright_type": "PUBLIC_DOMAIN"}) is True

    # AU CC BY must reject CC BY-SA
    assert open_knowledge_expansion.is_au_cc_by_record({"licence": "CC BY 4.0"}) is True
    assert open_knowledge_expansion.is_au_cc_by_record({"licence": "CC BY-SA 4.0"}) is False

    # Forums open peer review must reject CC BY-SA and self-closing NC license tags
    assert forums.classify_open_peer_review_licence(
        '<article><permissions><license xlink:href="https://creativecommons.org/licenses/by-sa/4.0/"/></permissions></article>'
    ) is None
    assert forums.classify_open_peer_review_licence(
        '<article><license xlink:href="https://creativecommons.org/licenses/by-nc/4.0/"/></article>'
    ) is None
    assert forums.classify_open_peer_review_licence(
        '<article><permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions></article>'
    ) == "cc-by"

    # Common Pile Open must reject space-separated NC/ND and versioned GPLv3
    assert common_pile_open.is_commercial_open_licence("CC BY NC 4.0") is False
    assert common_pile_open.is_commercial_open_licence("CC BY ND 4.0") is False
    assert common_pile_open.is_commercial_open_licence("GPLv3") is False
    assert common_pile_open.is_commercial_open_licence("AGPLv3") is False
    assert common_pile_open.is_commercial_open_licence("CC BY 4.0") is True

    # Cybernetics settle_licence must not approve generic "public domain" prose as cc-by
    fam, _ = cybernetics.settle_licence("cc-by", "These data are in the public domain for analysis.")
    assert fam is None
    fam_ok, _ = cybernetics.settle_licence("cc-by", "Licensed under Creative Commons Attribution 4.0 (CC BY 4.0).")
    assert fam_ok == "cc-by"

    # Archive _year must parse 2000-2099
    assert archive._year({"year": "2024"}) == 2024
    assert archive._year({"date": "2019-05-01"}) == 2019

    # Authority surname & non-human/lifespan guards
    assert authority.surname("") == ""
    assert authority._NON_HUMAN_DESC.search("European war (1914-1918)") is not None

    # Central licence_gates allowlist
    assert licence_gates.is_commercial_licence_allowed("All rights reserved") is False
    assert licence_gates.is_commercial_licence_allowed("") is False
    assert licence_gates.is_commercial_licence_allowed("CC BY-SA 4.0", allow_sa=False) is False
    assert licence_gates.is_commercial_licence_allowed("CC BY 4.0", allow_sa=False) is True


def test_mcp_discussions_allowlist_rejects_proprietary_and_unlicensed(tmp_path: Path):
    disc = tmp_path / "threads.jsonl"
    body_long = "Detailed protocol design discussion about MCP transports and JSON-RPC framing across stdio and HTTP. " * 10
    rows = [
        {"repo": "a/ok", "kind": "discussion", "number": 1, "title": "SEP-1: Spec proposal", "author": "alice", "repo_license": "apache-2.0", "body": body_long, "comments": []},
        {"repo": "a/prop", "kind": "discussion", "number": 2, "title": "SEP-2: Spec proposal", "author": "alice", "repo_license": "proprietary", "body": body_long, "comments": []},
        {"repo": "a/noassert", "kind": "discussion", "number": 3, "title": "SEP-3: Spec proposal", "author": "alice", "repo_license": "NOASSERTION", "body": body_long, "comments": []},
        {"repo": "a/sa", "kind": "discussion", "number": 4, "title": "SEP-4: Spec proposal", "author": "alice", "repo_license": "CC BY-SA 4.0", "body": body_long, "comments": []},
    ]
    disc.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pieces = list(mcp_corpus._iter_discussion_pieces(tmp_path))
    assert len(pieces) == 1
    assert "a/ok" in pieces[0]


# ---------------------------------------------------------------- 3. Dead Adapters & Parser Regressions


def test_mcp_should_not_skip_spec_directories():
    assert mcp_corpus._should_skip_rel(Path("spec/2026-01-26/apps.mdx"), skip_tests=True) is False
    assert mcp_corpus._should_skip_rel(Path("tests/test_app.py"), skip_tests=True) is True


def test_hansard_disambiguates_chambers_and_unescapes_xml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    xml = (
        "<hansard><session.header><date>2020-02-04</date></session.header>"
        "<speech><talk.start><name.id>123</name.id><electorate>Sydney</electorate><in.gov>1</in.gov></talk.start>"
        "<para>Mr Speaker, this Bill &amp; its amendments protect Australians. " + ("Debate text. " * 50) + "</para>"
        "</speech></hansard>"
    )
    for chamber in ("hofreps", "senate"):
        p = tmp_path / chamber / "2020" / "2020-02-04.xml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(xml, encoding="utf-8")
    monkeypatch.setenv(hansard.ENV, str(tmp_path))
    books = list(hansard.Hansard().books())
    assert len(books) == 2
    assert len({b.ident for b in books}) == 2
    assert "Bill & its amendments" in books[0].text
    assert "<name.id>" not in books[0].text
    assert list(hansard.Hansard().books(limit=0)) == []


def test_openstax_cnxml_preserves_repeated_solution_blocks():
    xml = (
        '<document xmlns="http://cnx.rice.edu/cnxml">'
        "<content>"
        "<para>Example 1</para><para>Solution</para><para>x = 2</para>"
        "<para>Example 2</para><para>Solution</para><para>x = 5</para>"
        "</content></document>"
    )
    txt = open_maths.cnxml_text(xml)
    assert txt.count("Solution") == 2
    assert txt.index("Example 1") < txt.index("x = 2") < txt.index("Example 2") < txt.index("x = 5")


def test_classics_body_text_preserves_order_and_skips_notes():
    tei = (
        '<body xmlns="http://www.tei-c.org/ns/1.0">'
        "<p>Arma <q>virumque <hi>cano</hi> Troiae</q> qui primus"
        "<note>Modern English footnote</note> ab oris.</p>"
        "</body>"
    )
    txt = classics._body_text(ET.fromstring(tei))
    assert txt == "Arma virumque cano Troiae qui primus ab oris."


def test_fhir_valueset_extraction(tmp_path: Path):
    zpath = tmp_path / "definitions.json.zip"
    bundle = {
        "entry": [
            {
                "resource": {
                    "resourceType": "ValueSet",
                    "name": "AllergySeverity",
                    "description": "Clinical severity levels.",
                    "compose": {
                        "include": [
                            {
                                "concept": [
                                    {"code": "mild", "display": "Mild"},
                                    {"code": "moderate", "display": "Moderate"},
                                    {"code": "severe", "display": "Severe"},
                                ]
                            }
                        ]
                    },
                }
            }
        ]
    }
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("valuesets.json", json.dumps(bundle))
    pieces = list(verticals._fhir_pieces(zpath))
    assert len(pieces) == 1
    assert "AllergySeverity" in pieces[0]
    assert "`severe`" in pieces[0]


def test_misc_parser_regressions():
    # land_open._page_parser must not raise AttributeError on <nav>/<header>
    parser = land_open._page_parser()
    parser.feed("<header>Nav</header><main><p>Soil moisture content and irrigation.</p></main>")
    assert "Soil moisture" in parser.text()
    assert "Nav" not in parser.text()

    # cuneiform._strip_navigation must keep valid Sumerian prose containing "home"/"search"
    kept = cuneiform._strip_navigation(["Home", "He returned to his homeland after the long search."])
    assert kept == ["He returned to his homeland after the long search."]

    # forums.clean_email_body must not truncate at ASCII --- dividers
    body = "Section A\n----------------\nSection B details here."
    cleaned = forums.clean_email_body(body)
    assert "Section B details here." in cleaned

    # webtext must recover from unclosed <head> before <body>
    assert webtext.html_to_text("<html><head><title>T<body><p>Hello &amp; world</p></body></html>") == "Hello & world"

    # wikipedia.plain must strip nested [[File:...|[[Link]]]] without leaking thumb|
    w = "Alpha [[File:Pic.jpg|thumb|250px|Caption with [[Link]]]] beta."
    assert "thumb" not in wikipedia.plain(w)
    assert "Alpha" in wikipedia.plain(w) and "beta" in wikipedia.plain(w)

    # common_pile_code.readable must reject native JSON boolean True
    assert common_pile_code.readable({"language": "Python", "license_type": "permissive", "is_generated": True, "length_bytes": 500}, "Python") is False
    assert common_pile_code.readable({"language": "Python", "license_type": "permissive", "is_generated": False, "is_vendor": False, "length_bytes": 500}, "Python") is True

    # arxiv_maths.paper_tex must resolve ./-prefixed tar members
    tex = arxiv_maths.paper_tex({"./main.tex": "\\documentclass{article}\n\\begin{document}\n\\input{sec1}\n\\end{document}", "./sec1.tex": "Theorem 1."})
    assert tex is not None and "Theorem 1." in tex

    # arxiv_physics must strip .ps.gz before .gz
    assert arxiv_physics.arxiv_id_from_bulk_member("2301/2301.01234.ps.gz") == "2301.01234"

    # tool_corpus.gh_condition must not crash with TypeError on function-like tokens
    assert tool_corpus.gh_condition("foo(bar)") is False

    # character_inquiries CSA guard must scan beyond first 50,000 chars
    assert character_inquiries.is_excluded_private_session("doc.txt", ("a" * 60_000) + " csam ") is True

    # ocr.read must exist as a callable helper
    assert callable(ocr.read)


# ---------------------------------------------------------------- 4. Packing, VolumeDirSource & limit=0


def test_packing_limit_zero_and_volume_dir_sensitive_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # packing.pack(limit=0) must yield 0 volumes
    assert list(packing.pack([("hello world", "2020-01-01")], key="k", prefix="k-", name="N", authors="A", origin="U", licence="MIT", limit=0)) == []

    # VolumeDirSource must filter sensitive=True AND support pack=True
    monkeypatch.setattr("nothingup.kernel.paths.data_dir", lambda: tmp_path)
    src_dir = tmp_path / "demo-hearings"
    (src_dir / "text").mkdir(parents=True)
    (src_dir / "text" / "ok1.txt").write_text("Public hearing testimony on infrastructure.", encoding="utf-8")
    (src_dir / "text" / "sens1.txt").write_text("Restricted private session.", encoding="utf-8")
    (src_dir / "volumes.json").write_text(
        json.dumps([
            {"id": "ok1", "title": "Day 1", "year": "2021-03-04", "url": "https://example.test/1", "sensitive": False},
            {"id": "sens1", "title": "Day 2", "year": "2021-03-05", "url": "https://example.test/2", "sensitive": True},
            {"id": "missing", "title": "Day 3", "year": 2022, "url": "https://example.test/3"},
        ]),
        encoding="utf-8",
    )
    vsrc = bulk.VolumeDirSource(
        key="demo-hearings", prefix="dh-", name="Demo Hearings", licence="cc-by-4.0", default_author="Commission",
        bool_fields=("sensitive",), skip_sensitive=True, pack=True,
    )
    assert list(vsrc.books(limit=0)) == []
    packed = list(vsrc.books())
    assert len(packed) == 1
    assert "Public hearing testimony" in packed[0].text
    assert "Restricted private session" not in packed[0].text
    unpacked = list(vsrc.books(packed=False))
    assert len(unpacked) == 1 and unpacked[0].ident == "ok1" and unpacked[0].published == 2021


# ---------------------------------------------------------------- 5. HTTP Retries, `.part` Cleanup & Dolma3 Tags


def test_http_get_retries_429_and_stream_cleans_part(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls = 0

    class _Resp:
        def __init__(self, code: int):
            self.status_code = code
            self.headers = {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=httpx.Request("GET", "https://example.test"), response=httpx.Response(self.status_code))

        def iter_bytes(self, _n: int = 1024):
            yield b"partial"
            raise httpx.ReadError("boom")

    def fake_get(*_a, **_kw):
        nonlocal calls
        calls += 1
        return _Resp(429 if calls < 3 else 200)

    monkeypatch.setattr(httpx, "get", fake_get)
    r = base.http_get("https://example.test/x", interval=0.0, retries=4)
    assert r.status_code == 200 and calls == 3

    @contextmanager
    def failing_stream(*_a, **_kw):
        yield _Resp(200)

    monkeypatch.setattr(httpx, "stream", failing_stream)
    dest = tmp_path / "bad.bin"
    with pytest.raises(httpx.ReadError):
        base.http_stream_to_file("https://example.test/bad.bin", dest, retries=1)
    assert not dest.exists()
    assert not dest.with_suffix(".bin.part").exists()


def test_dolma3_shard_tag_no_collision_on_long_names():
    a = "data/dolmino-math/dolmino_math_mathcoder2-synthmath_m-a-p_Matrix_filtered-math_book_00001_extra_long_suffix_a.jsonl.zst"
    b = "data/dolmino-math/dolmino_math_mathcoder2-synthmath_m-a-p_Matrix_filtered-math_book_00001_extra_long_suffix_b.jsonl.zst"
    assert dolma3.shard_tag(a) != dolma3.shard_tag(b)
    assert len(dolma3.shard_tag(a)) <= 100
