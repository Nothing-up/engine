"""The search across every wing: its patterns and answers, the route, and (on a scratch Postgres) the query itself."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from nothingup.app.dash.auth import PUBLIC_GET
from nothingup.corpus import library_rooms
from nothingup.factory.server import create_app
from nothingup.viable import store

ROOT = Path(__file__).resolve().parents[1]


def _migration():
    path = ROOT / "migrations" / "versions" / "i9e0f1a2b3c4_library_search_trigram_index.py"
    spec = importlib.util.spec_from_file_location("library_search_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_query_reads_the_expressions_the_indexes_hold():
    pytest.importorskip("alembic")
    assert library_rooms.SEARCH_TEXT.replace("v.", "") == _migration().EXPRESSION
    assert library_rooms.SEARCH_TITLE.replace("v.", "") == _migration().TITLE_EXPRESSION


@pytest.mark.parametrize(
    ("q", "patterns"),
    [
        ("Dickens", ["%dickens%"]),
        ("  great   Dickens great ", ["%great%", "%dickens%"]),
        ("ox", ["% ox%"]),  # too short for a trigram: found where a word begins
        ("c++ primer", ["% c++%", "%primer%"]),
        ("100% a_b \\x", ["%100\\%%", "% a\\_b%", "% \\\\x%"]),
        ("tom & jerry", ["%tom%", "%jerry%"]),
        ("%% -- _", []),
    ],
)
def test_search_patterns(q, patterns):
    assert library_rooms._search_patterns(q) == patterns


@pytest.mark.parametrize("q", ["", "   ", "%", "x" * 201, "a b c d e f g h i"])
def test_a_search_with_nothing_to_look_up_or_too_much_is_refused(q):
    with pytest.raises(ValueError, match="^q: "):
        library_rooms.search(q)


def test_route_is_public_and_answers_in_local_mode():
    assert "/api/library/search" in PUBLIC_GET
    client = TestClient(create_app(local_mode=True, api_token=""))
    r = client.get("/api/library/search", params={"q": " great  expectations ", "limit": 5})
    assert r.status_code == 200
    assert r.json() == {
        "q": "great expectations",
        "total": 0,
        "total_capped": False,
        "offset": 0,
        "limit": 5,
        "books": [],
    }


def test_route_passes_the_page_on_and_maps_errors():
    client = TestClient(create_app(local_mode=False, api_token=""))
    target = "nothingup.corpus.library_rooms.search"
    with patch(target, return_value={"books": []}) as m:
        assert client.get("/api/library/search", params={"q": "emma", "limit": 10, "offset": 20}).status_code == 200
        m.assert_called_once_with("emma", 10, 20)
    with patch(target, side_effect=ValueError("q: no")):
        assert client.get("/api/library/search", params={"q": "%"}).status_code == 400
    with patch(target, side_effect=library_rooms.SearchTimeout("too long")):
        assert client.get("/api/library/search", params={"q": "emma"}).status_code == 503
    for bad in ({}, {"q": ""}, {"q": "emma", "limit": 101}, {"q": "emma", "limit": 0}, {"q": "emma", "offset": -1}):
        assert client.get("/api/library/search", params=bad).status_code == 422


# ---- the query, on a scratch Postgres (NOTHINGUP_TEST_PG) ----

BOOKS = [
    # id, title, author, posture, readable, [(bookcase, is_primary)]
    ("b1", "Great Expectations", "Charles Dickens", "commercial_clean", True, [("english/lit/novels", True), ("character/her/exemplars", False)]),
    ("b2", "Dickens", "G. K. Chesterton", "commercial_attributed", True, [("english/lit/lives", True)]),
    ("b3", "Dickens and his world", None, "non_commercial", False, [("knowledge/history/people", True), ("knowledge/history/general-shelf", False)]),
    ("b4", "A life of Charles Dickens", "John Forster", "commercial_clean", True, [("english/lit/lives", True)]),
    ("b5", "The Ox", "Nobody", "commercial_clean", True, [("knowledge/history/people", True)]),
    ("b6", "Foxes", "Nobody", "commercial_clean", True, [("knowledge/history/people", True)]),
    ("b7", "100% wool", "Nobody", "commercial_clean", True, [("knowledge/history/people", True)]),
]


@pytest.fixture
def library(pg_url, monkeypatch):
    if not pg_url:
        pytest.skip("NOTHINGUP_TEST_PG names no scratch Postgres")
    from sqlalchemy import create_engine, text

    engine = create_engine(pg_url.replace("postgresql://", "postgresql+psycopg://", 1))
    with engine.begin() as c:
        c.execute(text("create schema if not exists library"))
        if c.execute(text("select to_regclass('library.documents') is not null")).scalar():
            pytest.skip("this database holds a real library")
        c.execute(text("create extension if not exists pg_trgm with schema public"))
        for ddl in (
            "create table library.wings (key text, name text)",
            "create table library.rooms (key text, name text)",
            "create table library.sources (id text, name text)",
            "create table library.bookcase_books (id text, bookcase_key text, room_key text, wing_key text, "
            "is_primary boolean, title text, author text, source text, posture text, reader_label text, "
            "readable_on_site boolean)",
            f"create index bookcase_books_search on library.bookcase_books using gin (({_migration().EXPRESSION}) "
            "public.gin_trgm_ops) where is_primary",
            f"create index bookcase_books_title on library.bookcase_books (({_migration().TITLE_EXPRESSION})) "
            "where is_primary",
            "insert into library.sources values ('gutenberg', 'Project Gutenberg')",
            "insert into library.wings values ('english', 'English'), ('knowledge', 'Knowledge'), ('character', 'Character')",
            "insert into library.rooms values ('english/lit', 'Literature'), ('knowledge/history', 'History'), "
            "('character/her', 'Her')",
        ):
            c.execute(text(ddl))
        for id_, title, author, posture, read, shelves in BOOKS:
            for case, primary in shelves:
                wing, room, _ = case.split("/")
                c.execute(
                    text(
                        "insert into library.bookcase_books values "
                        "(:i, :b, :r, :w, :p, :t, :a, 'gutenberg', :pos, 'A label', :read)"
                    ),
                    {"i": id_, "b": case, "r": f"{wing}/{room}", "w": wing, "p": primary, "t": title, "a": author,
                     "pos": posture, "read": read},
                )  # fmt: skip
    monkeypatch.setenv("NOTHINGUP_PG", pg_url)
    store.reset_engine()
    yield engine
    store.reset_engine()
    with engine.begin() as c:
        for name in ("bookcase_books", "sources", "rooms", "wings"):
            c.execute(text(f"drop table library.{name}"))
    engine.dispose()


def _ids(q, **page):
    return [b["id"] for b in library_rooms.search(q, **page)["books"]]


def test_pg_exact_title_first_then_beginnings_then_the_rest(library):
    assert _ids("dickens") == ["b2", "b3", "b4", "b1"]


def test_pg_a_book_on_two_shelves_appears_once_at_its_primary_room(library):
    found = library_rooms.search("expectations DICKENS")
    assert found["total"] == 1 and found["total_capped"] is False
    assert found["books"] == [
        {
            "id": "b1",
            "title": "Great Expectations",
            "author": "Charles Dickens",
            "source": "gutenberg",
            "source_name": "Project Gutenberg",
            "licence": "A label",
            "licence_group": "free",
            "read": True,
            "wing": {"key": "english", "name": "English"},
            "room": {"key": "lit", "name": "Literature"},
        }
    ]
    b3 = library_rooms.search("his world")["books"][0]
    assert (b3["author"], b3["licence_group"], b3["read"]) == ("", "noncommercial", False)


def test_pg_short_words_and_like_signs(library):
    assert _ids("ox") == ["b5"]
    assert _ids("100%") == ["b7"]
    assert _ids("1%0") == []


def test_pg_pages_join_up_and_a_page_past_the_end_keeps_the_total(library):
    assert _ids("dickens", limit=3) + _ids("dickens", limit=3, offset=3) == ["b2", "b3", "b4", "b1"]
    past = library_rooms.search("dickens", offset=50)
    assert past["total"] == 4 and past["books"] == []


def test_pg_a_search_past_the_cap_says_so(library, monkeypatch):
    monkeypatch.setattr(library_rooms, "SEARCH_CAP", 2)
    assert library_rooms.search("dickens")["total_capped"] is True
    monkeypatch.setattr(library_rooms, "SEARCH_CAP", 4)
    assert library_rooms.search("dickens")["total_capped"] is False


def test_pg_the_exact_title_is_found_however_common_the_word(library, monkeypatch):
    monkeypatch.setattr(library_rooms, "SEARCH_CAP", 0)
    monkeypatch.setattr(library_rooms, "SEARCH_TITLE_CAP", 1)
    assert _ids("DICKENS")[0] == "b2"


def test_pg_a_slow_search_is_stopped(library, monkeypatch):
    monkeypatch.setattr(library_rooms, "SEARCH_TIMEOUT_MS", 1)
    monkeypatch.setattr(library_rooms, "SEARCH_TEXT", library_rooms.SEARCH_TEXT + " || pg_sleep(0.2)::text")
    with pytest.raises(library_rooms.SearchTimeout):
        library_rooms.search("dickens")
