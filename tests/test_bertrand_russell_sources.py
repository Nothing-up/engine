"""Unit tests for the Australian-copyright-compliant Bertrand Russell Library sources."""

from __future__ import annotations

import json
from pathlib import Path

from nothingup.corpus import corpus_digest, library_rooms, library_sources, library_tree, licences
from nothingup.corpus.sources import bertrand_russell, bulk, catalog


def test_bertrand_russell_sources_registered_and_compliant():
    srcs = bulk.bulk_sources()
    cat_by_key = {s["key"]: s for s in catalog.SOURCES}

    for key, expected_lic in (
        ("uk-hansard-lords-russell", "open-parliament-licence-3.0"),
        ("oa-bertrand-russell", "cc-by"),
    ):
        assert key in srcs
        assert key in cat_by_key
        assert cat_by_key[key]["status"] == "admitted"
        assert cat_by_key[key]["unsigned"] is False
        assert licences.SOURCE_DEFAULT_LICENCE[key] == expected_lic
        assert corpus_digest.RIGHTS_BY_SOURCE[key] == expected_lic
        assert key in library_sources.PUBLISHERS
        assert key in library_rooms.SOURCE_LAND
        assert key in library_tree.SOURCE_RULES


def test_oa_bertrand_russell_blocks_nc_and_nd_licences(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path))
    d = tmp_path / "sources" / "bertrand-russell"
    d.mkdir(parents=True)
    body = "Bertrand Russell and Principia Mathematica. " * 40
    rows = [
        {"ident": "ok-ccby", "title": "Allowed Paper", "authors": "A. Author", "year": 2024, "licence": "cc-by-4.0", "url": "https://example.org/1", "text": body},
        {"ident": "bad-nc", "title": "NC Paper", "authors": "B. Author", "year": 2024, "licence": "cc-by-nc-4.0", "url": "https://example.org/2", "text": body},
        {"ident": "bad-nd", "title": "ND Paper", "authors": "C. Author", "year": 2024, "licence": "cc-by-nd-4.0", "url": "https://example.org/3", "text": body},
        {"ident": "ok-cc0", "title": "CC0 Paper", "authors": "D. Author", "year": 2023, "licence": "cc0-1.0", "url": "https://example.org/4", "text": body},
    ]
    (d / "oa-papers.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    books = list(bertrand_russell.BertrandRussellSource("oa-bertrand-russell").books())
    assert [b.ident for b in books] == ["ok-ccby", "ok-cc0"]
    assert books[0].published == 2024
    assert books[0].extra["licence"] == "cc-by-4.0"
    assert books[1].extra["licence"] == "cc0-1.0"
