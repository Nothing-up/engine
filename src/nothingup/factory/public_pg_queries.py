"""Postgres read query builders for Nothing Up's public site API (`public_routes`)."""

from __future__ import annotations

import json
from typing import Any


def _j(val: Any, default: Any = None) -> Any:
    if val is None:
        return default
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        try:
            return json.loads(s)
        except ValueError:
            return default
    return val


def _session():
    from nothingup.viable import store

    return store.session()


# --------------------------------------------------------------------------------------------------- Museum


_MUSEUM_THRESHOLD = 1930


def _museum_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        wing_rows = [
            dict(r)
            for r in s.execute(
                text(
                    "select key, ordinal, kind, name, blurb, description, year_from, year_to, sealed, country "
                    "from museum.wings order by ordinal"
                )
            ).mappings()
        ]
        exhibit_rows = [
            dict(r)
            for r in s.execute(
                text(
                    "select key, ordinal, title, register, inscribed, year_from, year_to, dates, medium, "
                    "languages, countries, lenders, themes, label, significance, conservation, access, note, sources "
                    "from museum.exhibits order by ordinal"
                )
            ).mappings()
        ]
        lender_rows = [
            dict(r)
            for r in s.execute(
                text(
                    "select key, ordinal, name, city, country, country_name, kind, site, about "
                    "from museum.lenders order by ordinal"
                )
            ).mappings()
        ]

    era_wings = [w for w in wing_rows if w["kind"] == "era"]
    country_wing_by_cc = {w["country"]: w["key"] for w in wing_rows if w["kind"] == "country" and w.get("country")}
    wing_exhibits: dict[str, list[str]] = {w["key"]: [] for w in wing_rows}
    lender_exhibits: dict[str, list[str]] = {x["key"]: [] for x in lender_rows}

    def _era_for(year_from: int | None) -> tuple[str | None, bool]:
        if year_from is None:
            return None, False
        if year_from >= _MUSEUM_THRESHOLD:
            return "sealed", True
        for ew in era_wings:
            if ew["sealed"]:
                continue
            lo = ew["year_from"]
            hi = ew["year_to"]
            if (lo is None or year_from >= lo) and (hi is None or year_from <= hi):
                return ew["key"], False
        return None, False

    exhibits: list[dict[str, Any]] = []
    for ex in exhibit_rows:
        langs = _j(ex["languages"], [])
        countries = _j(ex["countries"], [])
        lenders = _j(ex["lenders"], [])
        themes = _j(ex["themes"], [])
        sources = _j(ex["sources"], [])
        era, sealed = _era_for(ex["year_from"])
        ex_wings: list[str] = []
        if era and era in wing_exhibits:
            ex_wings.append(era)
        for cc in countries:
            wk = country_wing_by_cc.get(cc)
            if wk and wk not in ex_wings:
                ex_wings.append(wk)
        for th in themes:
            if th in wing_exhibits and th not in ex_wings:
                ex_wings.append(th)
        for wk in ex_wings:
            wing_exhibits[wk].append(ex["key"])
        for lk in lenders:
            if lk in lender_exhibits:
                lender_exhibits[lk].append(ex["key"])
        exhibits.append(
            {
                "key": ex["key"],
                "ordinal": ex["ordinal"],
                "title": ex["title"],
                "register": ex["register"],
                "inscribed": ex["inscribed"],
                "year_from": ex["year_from"],
                "year_to": ex["year_to"],
                "dates": ex["dates"] or "",
                "medium": ex["medium"] or "",
                "languages": langs,
                "countries": countries,
                "lenders": lenders,
                "themes": themes,
                "label": ex["label"] or "",
                "significance": ex["significance"] or "",
                "conservation": ex["conservation"] or "",
                "access": ex["access"] or "",
                "note": ex["note"] or "",
                "sources": sources,
                "reading": None,
                "wings": ex_wings,
                "era": era,
                "sealed": sealed,
            }
        )

    wings = [
        {
            "key": w["key"],
            "ordinal": w["ordinal"],
            "kind": w["kind"],
            "name": w["name"],
            "blurb": w["blurb"] or "",
            "description": w["description"] or "",
            "year_from": w["year_from"],
            "year_to": w["year_to"],
            "sealed": bool(w["sealed"]),
            "country": w["country"] or "",
            "exhibits": wing_exhibits[w["key"]],
        }
        for w in wing_rows
    ]
    lenders_out = [
        {
            "key": x["key"],
            "ordinal": x["ordinal"],
            "name": x["name"],
            "city": x["city"] or "",
            "country": x["country"] or "",
            "country_name": x["country_name"] or "",
            "kind": x["kind"] or "",
            "site": x["site"] or "",
            "about": x["about"] or "",
            "exhibits": lender_exhibits[x["key"]],
        }
        for x in lender_rows
    ]
    return {
        "name": "Sleeper Service",
        "source": "UNESCO Memory of the World",
        "threshold": _MUSEUM_THRESHOLD,
        "wings": wings,
        "exhibits": exhibits,
        "lenders": lenders_out,
        "counts": {
            "wings": len(wings),
            "exhibits": len(exhibits),
            "lenders": len(lenders_out),
            "sealed": sum(1 for e in exhibits if e["sealed"]),
        },
    }


# --------------------------------------------------------------------------------------------------- Fleet Leaderboard


#: The board's own tests from the 7m's day, taken off it on 18 December 2026: the two-tool and five-tool frames were
#: built for a retired model, and all but two readings of the ontology deck are the same 7 of 34.
RETIRED_BENCHMARKS = frozenset({"tools-legacy", "browser-tools", "ontology-v2"})

#: What a test is called where the registry's row gives its publisher's name to a score we take ourselves.
BENCHMARK_LABELS: dict[str, dict[str, str]] = {
    "bfcl": {
        "name": "BFCL single-turn (our version)",
        "description": "Single-turn tool calls on UC Berkeley's BFCL questions, scored with our own checker. Not an"
        " official BFCL score. A model that never calls a tool gets 16.7%.",
    },
    "bfcl-v4": {
        "name": "BFCL v4 (our version)",
        "description": "Single-turn, multi-turn, web-search and memory questions from UC Berkeley's BFCL v4, scored"
        " with our own checker on a sample of the questions. Not an official BFCL score.",
    },
}


def _flagship_model(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Ned Kelly 100M's row while the registry has none: named, sized and unread."""
    from nothingup.viable.s4_intelligence import record_book

    return {
        "model_key": record_book.FLAGSHIP_KEY,
        "kind": "ship",
        "name": record_book.FLAGSHIP_NAME,
        "org": "Nothing Up",
        "params_m": round(record_book.FLAGSHIP_PARAMS / 1e6, 1),
        "variants": variants,
        "benchmarks_scored": 0,
        "industry_scored": 0,
    }


def _standard_readings(s, shown: set[str]) -> list[dict[str, Any]]:
    """Every shown model's readings on the MCP standard's four checks, latest first per variant."""
    from sqlalchemy import text

    from nothingup.eval.flagship_100m_gate import MCP_STANDARD

    out: list[dict[str, Any]] = []
    for c in MCP_STANDARD:
        rows = s.execute(
            text(
                "select distinct on (variant_key) model_key, variant_key, value, se, n, read_at "
                "from fleet.scores where benchmark_key = :b and metric = :m "
                "order by variant_key, step desc, read_at desc"
            ),
            {"b": c.benchmark_key, "m": c.metric},
        ).mappings()
        for r in rows:
            if r["model_key"] not in shown:
                continue
            at = r["read_at"]
            out.append(
                {
                    "check": c.key,
                    "model_key": r["model_key"],
                    "variant_key": r["variant_key"],
                    "value": float(r["value"]),
                    "se": r["se"],
                    "n": r["n"],
                    "read_at": at.isoformat() if hasattr(at, "isoformat") else (str(at) if at else None),
                }
            )
    return out


def _board_rows(
    benches: list[dict[str, Any]], models: list[dict[str, Any]], variants: list[dict[str, Any]], scores: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """What the leaderboard shows (18 December 2026): the outside models and Ned Kelly 100M.

    Ned Kelly 400k and 7m, Edith Cowan and Fred Emery come off it, with the tests that were built for them. Their rows
    stay in the registry. Ranks are worked out again over what is left, so no gap shows where a model was."""
    from nothingup.viable.s4_intelligence import record_book

    benches = [{**b, **BENCHMARK_LABELS.get(b["key"], {})} for b in benches if b["key"] not in RETIRED_BENCHMARKS]
    models = [m for m in models if m["kind"] != "ship" or m["model_key"] == record_book.FLAGSHIP_KEY]
    shown = {m["model_key"] for m in models}
    tests = {b["key"]: b for b in benches}
    by_test: dict[str, list[dict[str, Any]]] = {}
    for r in scores:
        if r["model_key"] in shown and r["benchmark_key"] in tests:
            by_test.setdefault(r["benchmark_key"], []).append(r)
    kept: list[dict[str, Any]] = []
    for key, rows in by_test.items():
        rows.sort(key=lambda r: float(r["value"]), reverse=tests[key]["better"] != "lower")
        rank = 0
        for i, r in enumerate(rows, 1):
            if i == 1 or float(r["value"]) != float(rows[i - 2]["value"]):
                rank = i
            kept.append({**r, "rank": rank})
    return benches, models, [v for v in variants if v["model_key"] in shown or v["model_key"] == record_book.FLAGSHIP_KEY], kept


def _fleet_leaderboard_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    from nothingup.eval.flagship_100m_gate import mcp_standard
    from nothingup.viable.s4_intelligence import record_book

    with _session() as s:
        benches = [
            dict(r)
            for r in s.execute(
                text(
                    "select b.key, b.name, "
                    "  coalesce(("
                    "    select string_agg(p.name, ' / ' order by bp.ordinal) "
                    "    from fleet.benchmark_publishers bp "
                    "    join fleet.publishers p on p.publisher_key = bp.publisher_key "
                    "    where bp.benchmark_key = b.key"
                    "  ), '') as publisher, "
                    "  b.category::text as category, b.primary_metric, "
                    "  b.better::text as better, b.version, b.description "
                    "from fleet.benchmarks b order by b.category::text, b.name"
                )
            ).mappings()
        ]
        models = [
            dict(r)
            for r in s.execute(
                text("select model_key, kind, name, org, params_m from fleet.models order by kind, params_m nulls last, name")
            ).mappings()
        ]
        variants = [
            dict(r)
            for r in s.execute(
                text(
                    "select variant_key, model_key, base, tuning, params_m, run_id, hf_repo "
                    "from fleet.model_variants order by model_key, variant_key"
                )
            ).mappings()
        ]
        scores = [
            dict(r)
            for r in s.execute(
                text(
                    "select benchmark_key, rank, model_key, variant_key, kind, model_name, org, params_m, "
                    "base, tuning, hf_repo, step, value, se, n, clean, read_at "
                    "from fleet.leaderboard order by benchmark_key, rank, model_name"
                )
            ).mappings()
        ]
        benches, models, variants, scores = _board_rows(benches, models, variants, scores)
        standard_readings = _standard_readings(s, {m["model_key"] for m in models} | {record_book.FLAGSHIP_KEY})

    is_industry = {b["key"]: (b.get("publisher") or "").strip().lower() not in ("nothing up", "thorp", "") for b in benches}

    by_bench_models: dict[str, set[str]] = {}
    bench_leader: dict[str, dict[str, Any]] = {}
    model_benches: dict[str, set[str]] = {}
    model_ind_benches: dict[str, set[str]] = {}
    latest_read: str | None = None

    scores_out: list[dict[str, Any]] = []
    for r in scores:
        bk = r["benchmark_key"]
        mk = r["model_key"]
        by_bench_models.setdefault(bk, set()).add(mk)
        model_benches.setdefault(mk, set()).add(bk)
        if is_industry.get(bk):
            model_ind_benches.setdefault(mk, set()).add(bk)
        if int(r["rank"]) == 1 and bk not in bench_leader:
            bench_leader[bk] = r
        rat = r["read_at"].isoformat() if hasattr(r["read_at"], "isoformat") else (str(r["read_at"]) if r["read_at"] else None)
        if rat and (latest_read is None or rat > latest_read):
            latest_read = rat
        scores_out.append(
            {
                "benchmark_key": bk,
                "rank": int(r["rank"]),
                "model_key": mk,
                "variant_key": r["variant_key"],
                "kind": r["kind"],
                "model_name": r["model_name"],
                "org": r["org"] or "",
                "params_m": r["params_m"],
                "base": r["base"] or "",
                "tuning": r["tuning"] or "",
                "hf_repo": r["hf_repo"],
                "step": r["step"],
                "value": float(r["value"]),
                "se": r["se"],
                "n": r["n"],
                "clean": r["clean"] or "",
                "read_at": rat,
            }
        )

    variants_by_model: dict[str, list[dict[str, Any]]] = {}
    for v in variants:
        variants_by_model.setdefault(v["model_key"], []).append(
            {
                "variant_key": v["variant_key"],
                "base": v["base"] or "",
                "tuning": v["tuning"] or "base",
                "params_m": v["params_m"],
                "run_id": v["run_id"],
                "hf_repo": v["hf_repo"],
            }
        )

    benches_out = []
    for b in benches:
        bk = b["key"]
        ldr = bench_leader.get(bk)
        benches_out.append(
            {
                "key": bk,
                "name": b["name"],
                "publisher": b["publisher"] or "",
                "category": b["category"],
                "primary_metric": b["primary_metric"],
                "better": b["better"],
                "version": b["version"] or "",
                "description": b["description"] or "",
                "is_industry_standard": is_industry[bk],
                "scored_models": len(by_bench_models.get(bk, ())),
                "leader_model": ldr["model_name"] if ldr else None,
                "leader_org": ldr["org"] if ldr else None,
                "leader_kind": ldr["kind"] if ldr else None,
                "leader_value": float(ldr["value"]) if ldr else None,
            }
        )

    models_out = []
    for m in models:
        mk = m["model_key"]
        models_out.append(
            {
                "model_key": mk,
                "kind": m["kind"],
                "name": m["name"],
                "org": m["org"] or "",
                "params_m": m["params_m"],
                "variants": variants_by_model.get(mk, []),
                "benchmarks_scored": len(model_benches.get(mk, ())),
                "industry_scored": len(model_ind_benches.get(mk, ())),
            }
        )

    if not any(m["model_key"] == record_book.FLAGSHIP_KEY for m in models_out):
        models_out.insert(0, _flagship_model(variants_by_model.get(record_book.FLAGSHIP_KEY, [])))

    ind_count = sum(1 for b in benches_out if b["is_industry_standard"])
    ship_count = sum(1 for m in models_out if m["kind"] == "ship")
    sub_300m = sum(1 for m in models_out if m["params_m"] is not None and float(m["params_m"]) <= 300.0)
    return {
        "summary": {
            "total_benchmarks": len(benches_out),
            "industry_benchmarks": ind_count,
            "house_benchmarks": len(benches_out) - ind_count,
            "total_models": len(models_out),
            "ship_models": ship_count,
            "outside_models": len(models_out) - ship_count,
            "sub_300m_models": sub_300m,
            "total_scores": len(scores_out),
            "updated_at": latest_read,
        },
        "benchmarks": benches_out,
        "models": models_out,
        "scores": scores_out,
        "standard": mcp_standard(),
        "standard_readings": standard_readings,
    }


def _empty_fleet_leaderboard() -> dict[str, Any]:
    return {
        "summary": {
            "total_benchmarks": 0,
            "industry_benchmarks": 0,
            "house_benchmarks": 0,
            "total_models": 0,
            "ship_models": 0,
            "outside_models": 0,
            "sub_300m_models": 0,
            "total_scores": 0,
            "updated_at": None,
        },
        "benchmarks": [],
        "models": [],
        "scores": [],
        "standard": [],
        "standard_readings": [],
    }


def _ladder_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    from nothingup.kernel.models.registry import LADDER

    try:
        rungs = [dict(r) for r in LADDER]
    except Exception:  # noqa: BLE001
        rungs = []
    runs: list[dict[str, Any]] = []
    queue: list[dict[str, Any]] = []
    harbours: list[dict[str, Any]] = []
    labs: list[dict[str, Any]] = []
    with _session() as s:
        try:
            runs = [
                dict(r)
                for r in s.execute(
                    text("select run_id, name, status, started, finished, tokens_seen from fleet.runs order by started desc limit 200")
                ).mappings()
            ]
        except Exception:  # noqa: BLE001
            runs = []
        try:
            queue = [
                dict(r)
                for r in s.execute(
                    text("select name, status from metasystem.s2_queue_lines order by ordinal limit 200")
                ).mappings()
            ]
        except Exception:  # noqa: BLE001
            queue = []
        try:
            harbours = [
                dict(r)
                for r in s.execute(
                    text("select key, ordinal, name, lane, where_text as where from fleet.harbours order by ordinal")
                ).mappings()
            ]
        except Exception:  # noqa: BLE001
            harbours = []
        try:
            labs = [
                {"key": r["key"], "name": r["name"], "flag": r["country"]}
                for r in s.execute(
                    text("select key, name, country from metasystem.s4_labs where listed order by ordinal")
                ).mappings()
            ]
        except Exception:  # noqa: BLE001
            labs = []
    return {
        "rungs": rungs,
        "runs": runs,
        "queue": queue,
        "external": [],
        "harbours": harbours,
        "foreign": [],
        "labs": labs,
    }


# --------------------------------------------------------------------------------------------------- Countries / Reach / Labs


def _groupings_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = [
            dict(r)
            for r in s.execute(
                text(
                    "select key, name, full_name, about, members, ordinal, is_unaligned, kind "
                    "from metasystem.s4_groupings order by ordinal"
                )
            ).mappings()
        ]
    alliances = []
    unaligned: dict[str, Any] = {"name": "Unaligned", "full": "Unaligned", "about": ""}
    for r in rows:
        item = {
            "key": r["key"],
            "name": r["name"],
            "full": r["full_name"] or r["name"],
            "about": r["about"] or "",
            "members": _j(r["members"], []),
            "kind": r["kind"] or "forum",
        }
        if r["is_unaligned"]:
            unaligned = {"name": item["name"], "full": item["full"], "about": item["about"]}
        else:
            alliances.append(item)
    return {"alliances": alliances, "unaligned": unaligned}


def _forum_trade_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text(
                "select forum, overview, dominant, chips, models, datacentres, energy, rules, tariffs "
                "from metasystem.s4_forum_trade"
            )
        ).mappings()
        forums = {
            r["forum"]: {
                "overview": r["overview"] or "",
                "dominant": _j(r["dominant"], {}),
                "chips": _j(r["chips"], []),
                "models": _j(r["models"], []),
                "datacentres": _j(r["datacentres"], []),
                "energy": _j(r["energy"], []),
                "rules": _j(r["rules"], []),
                "tariffs": _j(r["tariffs"], []),
            }
            for r in rows
        }
    return {"forums": forums}


def _country_ai_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        subs = list(
            s.execute(
                text("select kind, name from metasystem.s4_country_ai_subs order by kind, ordinal")
            ).mappings()
        )
        rows = list(
            s.execute(
                text("select country, chips, models, dc_gw, energy from metasystem.s4_country_ai")
            ).mappings()
        )
    chips_subs = [r["name"] for r in subs if r["kind"] == "chips"]
    models_subs = [r["name"] for r in subs if r["kind"] == "models"]
    countries = {
        r["country"]: {
            "chips": r["chips"] or "",
            "models": r["models"] or "",
            "dc_gw": float(r["dc_gw"] or 0),
            "energy": _j(r["energy"], {}),
        }
        for r in rows
    }
    return {"chips_subs": chips_subs, "models_subs": models_subs, "countries": countries}


def _country_notes_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select country, paragraphs, contact, sources from metasystem.s4_country_notes")
        ).mappings()
        return {
            r["country"]: {
                "paragraphs": _j(r["paragraphs"], []),
                "sources": _j(r["sources"], []),
                **({"contact": _j(r["contact"])} if r["contact"] else {}),
            }
            for r in rows
        }


def _faction_registry_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select country, name, house from metasystem.s4_faction_registry order by ordinal")
        ).mappings()
        return {
            "factions": [
                {"country": r["country"], "name": r["name"], "house": _j(r["house"], {})}
                for r in rows
            ]
        }


def _faction_leanings_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select country, openness, state, market, provenance, note from metasystem.s4_faction_leanings")
        ).mappings()
        return {
            r["country"]: {
                "openness": r["openness"] or "",
                "state": r["state"] or "",
                "market": r["market"] or "",
                "provenance": r["provenance"] or "",
                "note": r["note"] or "",
            }
            for r in rows
        }


def _faction_market_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = list(
            s.execute(
                text("select key, house, funding from metasystem.s4_faction_market order by ordinal")
            ).mappings()
        )
    funding = {r["key"]: _j(r["funding"], {}) for r in rows if r["funding"]}
    houses = []
    for r in rows:
        h = _j(r["house"], {})
        if isinstance(h, dict) and h:
            houses.append({**h, "key": h.get("key") or r["key"], "funding": _j(r["funding"], h.get("funding"))})
    return {"funding": funding, "houses": houses}


def _hub_categories_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select key, label, about, houses from metasystem.s4_hub_categories order by ordinal")
        ).mappings()
        return {
            "categories": [
                {
                    "key": r["key"],
                    "label": r["label"],
                    "about": r["about"] or "",
                    "houses": _j(r["houses"], []),
                }
                for r in rows
            ]
        }


def _continents_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select key, label, countries from metasystem.s4_continents order by ordinal")
        ).mappings()
        return {
            "continents": [
                {"key": r["key"], "label": r["label"], "countries": _j(r["countries"], [])}
                for r in rows
            ]
        }


def _overlays_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select key, label, kind, about, members from metasystem.s4_overlays order by ordinal")
        ).mappings()
        return {
            "overlays": [
                {
                    "key": r["key"],
                    "label": r["label"],
                    "kind": r["kind"] or "",
                    "about": r["about"] or "",
                    "members": _j(r["members"], []),
                }
                for r in rows
            ]
        }


def _lab_row_to_house(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": r["key"],
        "name": r["name"],
        "short": r["short"] or r["name"],
        "rank": r["ordinal"],
        "url": r["url"] or "",
        "site": r["site"] or r["url"] or "",
        "country": r["country"] or "",
        "country_name": r["country_name"] or "",
        "hq": r["hq"] or "",
        "founded": r["founded"] or "",
        "blurb": r["blurb"] or "",
        "open": bool(r["open_weights"]),
        "category": r["category"] or "",
        "kind": r["kind"] or "",
        "focus": r["focus"] or "",
        "funding": _j(r["funding"], {}),
        "gov": _j(r["gov"], None),
        "description": r["description"] or "",
        "purpose": r["purpose"] or "",
        "flagship": _j(r["flagship"], []),
        "art": f"lab-{r['key']}",
        "families": _j(r["families"], []),
        "readings": 0,
        "models_read": 0,
        "read": False,
    }


def _labs_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = [
            dict(r)
            for r in s.execute(
                text(
                    "select key, ordinal, listed, name, short, families, orgs, url, site, country, country_name, "
                    "hq, founded, blurb, description, purpose, flagship, focus, open_weights, funding, gov, category, kind "
                    "from metasystem.s4_labs where listed order by ordinal"
                )
            ).mappings()
        ]
    houses = [_lab_row_to_house(r) for r in rows]
    return {"as_of": "", "as_of_label": "", "houses": houses, "next": []}


def _lab_detail_from_pg(key: str) -> dict[str, Any] | None:
    from sqlalchemy import text

    from nothingup.corpus import library_sources

    with _session() as s:
        row = (
            s.execute(
                text(
                    "select key, ordinal, listed, name, short, families, orgs, url, site, country, country_name, "
                    "hq, founded, blurb, description, purpose, flagship, focus, open_weights, funding, gov, category, kind "
                    "from metasystem.s4_labs where key = :k"
                ),
                {"k": key},
            )
            .mappings()
            .first()
        )
        if row is None:
            return None
        all_labs = [
            {"key": r["key"], "name": r["name"]}
            for r in s.execute(
                text("select key, name from metasystem.s4_labs where listed order by ordinal")
            ).mappings()
        ]
    house = _lab_row_to_house(dict(row))
    house["fleet"] = []
    house["labs"] = all_labs
    house["library"] = library_sources.for_house(key)
    return house


def _reach_index_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        labs = [
            {
                "key": r["key"],
                "name": r["name"],
                "short": r["short"] or r["name"],
                "country": r["country"] or "",
                "country_name": r["country_name"] or "",
                "hq": r["hq"] or "",
                "category": r["category"] or "",
                "kind": r["kind"] or "",
                "flagship": _j(r["flagship"], []),
                "families": _j(r["families"], []),
            }
            for r in s.execute(
                text(
                    "select key, name, short, country, country_name, hq, category, kind, flagship, families "
                    "from metasystem.s4_labs where listed order by ordinal"
                )
            ).mappings()
        ]
        models = [
            dict(r)
            for r in s.execute(
                text("select id, lab_key, name, params, url from metasystem.s4_models order by lab_key, name")
            ).mappings()
        ]
    return {"labs": labs, "models": models}


def _model_approaches_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = list(
            s.execute(
                text(
                    "select model_id, model_name, lab_key, country, params, url, role, note, "
                    "goal_id, goal_text, goal_status, expedition_key, expedition_name "
                    "from metasystem.s4_model_approaches"
                )
            ).mappings()
        )
    grouped: dict[str, dict[str, Any]] = {}
    for r in rows:
        mid = str(r["model_id"])
        entry = grouped.setdefault(
            mid,
            {
                "model_id": r["model_id"],
                "name": r["model_name"],
                "lab_key": r["lab_key"],
                "country": r["country"] or "",
                "params": r["params"],
                "url": r["url"] or "",
                "approaches": [],
            },
        )
        entry["approaches"].append(
            {
                "role": r["role"],
                "note": r["note"],
                "goal_id": r["goal_id"],
                "goal_text": r["goal_text"],
                "goal_status": r["goal_status"],
                "expedition_key": r["expedition_key"],
                "expedition_name": r["expedition_name"],
            }
        )
    return {"models": list(grouped.values())}


def _model_market_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        facets = list(
            s.execute(
                text("select kind, key, label from metasystem.s4_model_facets order by kind, ordinal")
            ).mappings()
        )
        models = [
            {
                "key": r["key"],
                "name": r["name"],
                "lab": r["lab"],
                "country": r["country"],
                "openness": r["openness"],
                "who_pays": r["who_pays"],
                "verticals": _j(r["verticals"], []),
                "functions": _j(r["functions"], []),
                "note": r["note"] or "",
            }
            for r in s.execute(
                text(
                    "select key, name, lab, country, openness, who_pays, verticals, functions, note "
                    "from metasystem.s4_model_market order by ordinal"
                )
            ).mappings()
        ]
    return {
        "verticals": [{"key": f["key"], "label": f["label"]} for f in facets if f["kind"] == "vertical"],
        "functions": [{"key": f["key"], "label": f["label"]} for f in facets if f["kind"] == "function"],
        "who_pays": [{"key": f["key"], "label": f["label"]} for f in facets if f["kind"] == "who_pays"],
        "models": models,
    }


_VENDOR_LAYERS: list[tuple[str, str, str]] = [
    ("pretrain", "Model makers", "Train foundation models from scratch"),
    ("vertical", "Vertical & fine-tuned", "Adapt models to a domain"),
    ("agent", "Agents & workflows", "Orchestrate external models for tasks"),
    ("application", "Applications", "Products built on top of model APIs"),
]


def _vendors_from_pg(country: str) -> dict[str, Any]:
    from sqlalchemy import text

    cc = country.strip().lower()
    with _session() as s:
        rows = [
            dict(r)
            for r in s.execute(
                text(
                    "select key, country, country_name, name, short, city, founded, kind, layer, makes_models, "
                    "builds_on, offer, buyer, stage, team_size, url, evidence, sources "
                    "from metasystem.s4_vendors where listed and (:cc = '' or lower(country) = :cc) order by ordinal"
                ),
                {"cc": cc},
            ).mappings()
        ]
        lab_names = {
            r["key"]: r["name"]
            for r in s.execute(text("select key, name from metasystem.s4_labs")).mappings()
        }

    layer_labels = {k: label for k, label, _ in _VENDOR_LAYERS}
    layer_counts: dict[str, int] = {}
    stand_counts: dict[str, int] = {}
    vendors_out = []
    for r in rows:
        builds = _j(r["builds_on"], [])
        layer = r["layer"] or "application"
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        for b in builds:
            stand_counts[b] = stand_counts.get(b, 0) + 1
        vendors_out.append(
            {
                "key": r["key"],
                "name": r["name"],
                "short": r["short"] or r["name"],
                "city": r["city"] or "",
                "founded": r["founded"] or "",
                "kind": r["kind"] or "",
                "layer": layer,
                "layer_label": layer_labels.get(layer, layer),
                "makes_models": bool(r["makes_models"]),
                "builds_on": builds,
                "offer": r["offer"] or "",
                "buyer": r["buyer"] or "",
                "stage": r["stage"] or "",
                "team_size": int(r["team_size"] or 0),
                "url": r["url"] or "",
                "evidence": r["evidence"] or "",
                "sources": _j(r["sources"], []),
            }
        )
    stands_on = [
        {
            "key": k,
            "name": lab_names.get(k, k),
            "lab_name": lab_names.get(k, k),
            "href": f"/labs/{k}" if k in lab_names else "",
            "count": n,
        }
        for k, n in sorted(stand_counts.items(), key=lambda x: (-x[1], x[0]))
    ]
    makers = sum(1 for v in vendors_out if v["makes_models"])
    return {
        "as_of": "",
        "country": cc,
        "country_name": rows[0]["country_name"] if rows else cc.upper(),
        "layers": [
            {"key": k, "label": lbl, "blurb": blurb, "count": layer_counts.get(k, 0)}
            for k, lbl, blurb in _VENDOR_LAYERS
        ],
        "makers": makers,
        "sellers": len(vendors_out) - makers,
        "stands_on": stands_on,
        "vendors": vendors_out,
    }


def _startups_from_pg(country: str) -> dict[str, Any]:
    from sqlalchemy import text

    cc = country.strip().lower()
    with _session() as s:
        rows = [
            {
                **dict(r),
                "flagship": _j(r["flagship"], []),
                "sources": _j(r["sources"], []),
            }
            for r in s.execute(
                text(
                    "select key, ordinal, name, short, country, country_name, city, founded, stage, team_size, "
                    "focus, blurb, description, url, open_source, flagship, sources "
                    "from metasystem.s4_startups where listed and (:cc = '' or lower(country) = :cc) order by ordinal"
                ),
                {"cc": cc},
            ).mappings()
        ]
    return {"startups": rows}


def _docs_from_pg() -> dict[str, Any]:
    from sqlalchemy import text

    with _session() as s:
        rows = s.execute(
            text("select key, data from metasystem.s4_documents order by ordinal")
        ).mappings()
        return {r["key"]: _j(r["data"], r["data"]) for r in rows}


def _decisions_page_from_pg(q: str, limit: int, offset: int) -> dict[str, Any]:
    from sqlalchemy import text

    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    needle = q.strip()
    with _session() as s:
        book_row = s.execute(
            text("select title, intro, updated_at from metasystem.s5_decision_book limit 1")
        ).mappings().first()
        book = (
            {
                "title": book_row["title"],
                "intro": book_row["intro"],
                "updated_at": (
                    book_row["updated_at"].isoformat()
                    if hasattr(book_row["updated_at"], "isoformat")
                    else str(book_row["updated_at"])
                )
                if book_row["updated_at"]
                else None,
            }
            if book_row
            else {"title": "Decisions", "intro": "", "updated_at": None}
        )
        if needle:
            where = "where search @@ plainto_tsquery('english', :q) or title ilike :like or body ilike :like"
            params: dict[str, Any] = {"q": needle, "like": f"%{needle}%"}
        else:
            where = ""
            params = {}
        count = int(s.execute(text(f"select count(*) from metasystem.s5_decisions {where}"), params).scalar() or 0)
        entries = [
            dict(r)
            for r in s.execute(
                text(
                    f"select ordinal, slug, title, body, policy_key from metasystem.s5_decisions {where} "
                    "order by ordinal desc limit :limit offset :offset"
                ),
                {**params, "limit": limit, "offset": offset},
            ).mappings()
        ]
    return {"book": book, "count": count, "entries": entries}


def _decision_one_from_pg(slug: str) -> dict[str, Any] | None:
    from sqlalchemy import text

    with _session() as s:
        row = s.execute(
            text("select ordinal, slug, title, body, policy_key from metasystem.s5_decisions where slug = :s"),
            {"s": slug},
        ).mappings().first()
    return dict(row) if row else None

