"""Offline tests for S5 policy taxonomy, prechecks, and `tool_corpus_markup` pure extractors."""

from __future__ import annotations

from types import SimpleNamespace

from nothingup.corpus.sources import tool_corpus_markup as markup
from nothingup.viable.s5_policy import prechecks, taxonomy


def test_shapes_taxonomy_fine_and_coarse_mapping():
    assert set(taxonomy.FINE) == set(taxonomy.ABOUT.keys())
    assert set(taxonomy.FINE) == set(taxonomy.TIER.keys())
    assert set(taxonomy.TIER.values()) == set(taxonomy.COARSE)

    assert taxonomy.fine("NOUN") == "NOUN"
    assert taxonomy.fine("SYM") == "OTHER"
    assert taxonomy.fine("X") == "OTHER"
    assert taxonomy.fine("SPACE", "   ") is None
    assert taxonomy.fine("SPACE", "\n") == "BREAK"
    assert taxonomy.fine("UNKNOWN_TAG") == "OTHER"

    assert taxonomy.coarse("NOUN") == "THING"
    assert taxonomy.coarse("ADJ") == "QUALITY"
    assert taxonomy.coarse("VERB") == "OPERATION"
    assert taxonomy.coarse("BREAK") == "MARK"
    assert taxonomy.coarse("NONEXISTENT") == "MARK"


def test_s5_prechecks_count_detectors_and_shapes_policy():
    by_key = {item.key: item for item in prechecks.ITEMS}
    assert {"clean.version", "clean.hard_wraps", "clean.quotes", "clean.dashes", "clean.italics", "clean.spaces", "shapes.recorded"} <= set(by_key)

    dirty_ctx = SimpleNamespace(
        sample=["book-a"],
        cleaned=lambda _b: "“Hello” -- _world_  double",
        specs=[{"eval": {"evaluators": ["shapes"], "light": {"evaluators": ["shapes"]}}}],
    )
    assert by_key["clean.quotes"].run(dirty_ctx)[0] == 2.0
    assert by_key["clean.dashes"].run(dirty_ctx)[0] == 1.0
    assert by_key["clean.italics"].run(dirty_ctx)[0] == 1.0
    assert by_key["clean.spaces"].run(dirty_ctx)[0] == 1.0
    assert by_key["shapes.recorded"].run(dirty_ctx)[0] == 1.0

    clean_ctx = SimpleNamespace(
        sample=["book-a"],
        cleaned=lambda _b: '"Hello" — *world* single',
        specs=[{"eval": {"evaluators": ["loss"], "light": {"evaluators": ["loss"]}}}],
    )
    assert by_key["clean.quotes"].run(clean_ctx)[0] == 0.0
    assert by_key["clean.dashes"].run(clean_ctx)[0] == 0.0
    assert by_key["clean.italics"].run(clean_ctx)[0] == 0.0
    assert by_key["clean.spaces"].run(clean_ctx)[0] == 0.0
    assert by_key["shapes.recorded"].run(clean_ctx)[0] == 0.0


def test_tool_corpus_markup_extractors():
    html_out = markup.html_text("<h1>Title</h1><script>bad()</script><p>Hello <b>world</b>.</p>")
    assert "Title" in html_out
    assert "Hello world." in html_out
    assert "bad()" not in html_out

    md_title, md_body = markup.md_text("---\ntitle: Demo\n---\n\n# Heading\n\nSome prose with `code`.\n")
    assert md_title == "Demo"
    assert "# Heading" in md_body
    assert "Some prose with `code`." in md_body

    rst_out = markup.rst_text("Section\n=======\n\nUse :func:`foo` here.\n")
    assert "Section" in rst_out
    assert "`foo`" in rst_out

    packed = markup.pack(["a" * 100, "b" * 100, "c" * 100], target=150)
    assert len(packed) == 3
    hdr = markup.header("My Doc", licence="MIT", licence_url="https://example.com", source="https://src", by="Author", changes="trimmed")
    assert "Licence: MIT (https://example.com)" in hdr
