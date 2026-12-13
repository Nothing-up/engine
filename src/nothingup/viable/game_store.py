"""The Reach's game data in Postgres (schema `s4`), read for the dashboard.

17 November (Justin: "all the data should be in postgres", then "they should be stored in postgres" of the model
catalogue). The Masaq' Reach pages were built on JSON files in frontend/src/data; the groupings, the forum trade,
the country facets, the country notes, the registry, the leanings, the Hub's categories and the model market are
rows in `s4` now, made and seeded by Alembic (migrations/). This module reads them back in the shapes the islands
expect, so the JSON files stay as the migrations' seed and nothing else.

The rows are cached per process, like the lab store; `reload()` after a change.
"""

from __future__ import annotations

import functools
import json

from sqlalchemy import text

from nothingup.viable.s3_control.fitout_store import session


def _rows(sql: str) -> list[dict]:
    with session() as s:
        return [dict(r) for r in s.execute(text(sql)).mappings().all()]


def _jsonb(value):
    """psycopg returns jsonb as a Python object; a string (from a test fixture) is parsed."""
    if isinstance(value, str):
        return json.loads(value)
    return value


@functools.cache
def groupings() -> dict:
    """The forums and their members, in the shape groupings.json had: alliances by ordinal, unaligned last."""
    rows = _rows("select key, name, full_name, about, members, is_unaligned, kind from metasystem.s4_groupings order by ordinal")
    # each grouping's kind (21 November): forum, union (and regional bloc), trade (agreement) or alliance
    alliances = [
        {"key": r["key"], "name": r["name"], "full": r["full_name"], "members": _jsonb(r["members"]), "about": r["about"],
         "kind": r.get("kind") or "forum"}
        for r in rows if not r["is_unaligned"]
    ]
    unaligned = next((r for r in rows if r["is_unaligned"]), None)
    return {
        "alliances": alliances,
        "unaligned": {
            "name": unaligned["name"] if unaligned else "The Ungrouped",
            "full": (unaligned["full_name"] if unaligned else "") or "",
            "about": unaligned["about"] if unaligned else "",
        },
    }


@functools.cache
def forum_trade() -> dict:
    """The trade within each forum, in the shape forum-trade.json had."""
    rows = _rows("select forum, overview, dominant, chips, models, datacentres, energy, rules, tariffs from metasystem.s4_forum_trade")
    return {
        "forums": {
            r["forum"]: {
                "overview": r["overview"], "dominant": _jsonb(r["dominant"]), "chips": _jsonb(r["chips"]),
                "models": _jsonb(r["models"]), "datacentres": _jsonb(r["datacentres"]), "energy": _jsonb(r["energy"]),
                "rules": _jsonb(r["rules"]), "tariffs": _jsonb(r["tariffs"]),
            }
            for r in rows
        }
    }


@functools.cache
def country_ai() -> dict:
    """The country facets, in the shape country-ai.json had."""
    subs = _rows("select kind, name from metasystem.s4_country_ai_subs order by kind, ordinal")
    rows = _rows("select country, chips, models, dc_gw, energy from metasystem.s4_country_ai")
    return {
        "chips_subs": [r["name"] for r in subs if r["kind"] == "chips"],
        "models_subs": [r["name"] for r in subs if r["kind"] == "models"],
        "countries": {
            r["country"]: {"chips": r["chips"], "models": r["models"], "dc_gw": r["dc_gw"], "energy": _jsonb(r["energy"])}
            for r in rows
        },
    }


@functools.cache
def country_notes() -> dict:
    """The country notes, in the shape country-notes.json had (paragraphs and Contact's reading)."""
    rows = _rows("select country, paragraphs, sources, contact from metasystem.s4_country_notes")
    return {
        r["country"]: {
            "paragraphs": _jsonb(r["paragraphs"]),
            "sources": _jsonb(r["sources"]) or [],
            "contact": _jsonb(r["contact"]),
        }
        for r in rows
    }


@functools.cache
def faction_registry() -> dict:
    """The registry houses, in the shape faction-registry.json had."""
    rows = _rows("select country, name, house from metasystem.s4_faction_registry order by ordinal")
    return {"factions": [{"country": r["country"], "name": r["name"], "house": _jsonb(r["house"])} for r in rows]}


@functools.cache
def faction_leanings() -> dict:
    """Openness, state, market and provenance, in the shape faction-leanings.json had."""
    rows = _rows("select country, openness, state, market, provenance, note from metasystem.s4_faction_leanings")
    return {
        r["country"]: {"openness": r["openness"], "state": r["state"], "market": r["market"], "provenance": r["provenance"], "note": r["note"]}
        for r in rows
    }


@functools.cache
def hub_categories() -> dict:
    """The Hub's categories, in the shape hub-categories.json had."""
    rows = _rows("select key, label, about, houses from metasystem.s4_hub_categories order by ordinal")
    return {"categories": [{"key": r["key"], "label": r["label"], "about": r["about"], "houses": _jsonb(r["houses"])} for r in rows]}


@functools.cache
def model_market() -> dict:
    """The model catalogue (17 November): the facets and every model, in the shape model-market.json had."""
    facets = _rows("select kind, key, label from metasystem.s4_model_facets order by kind, ordinal")
    models = _rows(
        "select key, name, lab, country, openness, who_pays, verticals, functions, note "
        "from metasystem.s4_model_market order by ordinal"
    )
    out = {}
    for kind in ("verticals", "functions", "who_pays"):
        out[kind] = [{"key": f["key"], "label": f["label"]} for f in facets if f["kind"] == kind]
    out["models"] = []
    for m in models:
        row = {"key": m["key"], "name": m["name"], "lab": m["lab"], "country": m["country"], "openness": m["openness"], "note": m["note"]}
        if m["openness"] == "open":
            row["who_pays"] = m["who_pays"] or ""
        else:
            row["verticals"] = _jsonb(m["verticals"]) or []
            row["functions"] = _jsonb(m["functions"]) or []
        out["models"].append(row)
    return out


@functools.cache
def continents() -> dict:
    """The picker's continents (17 November): each one's countries, in the shape continents.json had."""
    rows = _rows("select key, label, countries from metasystem.s4_continents order by ordinal")
    return {"continents": [{"key": r["key"], "label": r["label"], "countries": _jsonb(r["countries"])} for r in rows]}


@functools.cache
def document(key: str) -> dict:
    """A page's data document (17 November): the benchmarks, the makeup, the software matrix, the Sankeys,
    the legal pyramid, the Information Network's desks, the museum, the tricks, the book and the manifests."""
    with session() as s:
        row = s.execute(text("select data from metasystem.s4_documents where key = :k"), {"k": key}).mappings().first()
    return _jsonb(row["data"]) if row else {}


@functools.cache
def documents() -> dict:
    """Every page document at once (17 November): the one request the site makes for its build-time data."""
    rows = _rows("select key, data from metasystem.s4_documents order by ordinal")
    return {r["key"]: _jsonb(r["data"]) for r in rows}


@functools.cache
def document_keys() -> list:
    return [r["key"] for r in _rows("select key from metasystem.s4_documents order by ordinal")]


@functools.cache
def faction_market() -> dict:
    """The houses' disclosed money (17 November): the funding map and the extra houses, in the shape faction-market.json had."""
    rows = _rows("select key, house, funding from metasystem.s4_faction_market order by ordinal")
    return {
        "funding": {r["key"]: _jsonb(r["funding"]) for r in rows if _jsonb(r["funding"])},
        "houses": [{**_jsonb(r["house"])} for r in rows if _jsonb(r["house"])],
    }


@functools.cache
def overlays() -> dict:
    """The bodies that are not forums (17 November): NATO, the OECD, the G20 and the rest, by member."""
    rows = _rows("select key, label, kind, about, members from metasystem.s4_overlays order by ordinal")
    return {"overlays": [{"key": r["key"], "label": r["label"], "kind": r["kind"], "about": r["about"], "members": _jsonb(r["members"])} for r in rows]}


def reload() -> None:
    for fn in (groupings, forum_trade, country_ai, country_notes, faction_registry, faction_leanings, hub_categories, model_market, continents, overlays, faction_market, document, documents, document_keys):
        fn.cache_clear()
