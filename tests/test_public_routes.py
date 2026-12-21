"""Tests for public site read routes (Museum, Held-out, Countries/Reach, Labs, Market, Decisions, Leaderboard, Records)."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from nothingup.factory import public_routes
from nothingup.factory.server import create_app


def test_public_routes_smoke_local_mode():
    from nothingup.app.dash import auth

    assert "/api/flagship/claims" in auth.PUBLIC_GET
    assert "/api/flagship/checkpoints" in auth.PUBLIC_GET
    public_routes.clear_cache()
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    expected_ok = [
        "/api/museum",
        "/api/heldout",
        "/api/records",
        "/api/fleet/leaderboard",
        "/api/leaderboard",
        "/api/ladder",
        "/api/smoking_qwen",
        "/api/passports",
        "/api/groupings",
        "/api/forum-trade",
        "/api/country-ai",
        "/api/country-notes",
        "/api/faction-registry",
        "/api/faction-leanings",
        "/api/faction-market",
        "/api/hub-categories",
        "/api/continents",
        "/api/overlays",
        "/api/labs",
        "/api/reach_index",
        "/api/model-approaches",
        "/api/model-market",
        "/api/vendors?country=au",
        "/api/startups?country=au",
        "/api/docs",
        "/api/icons",
        "/api/decisions",
        "/api/flagship/checkpoints",
    ]
    for url in expected_ok:
        r = client.get(url)
        assert r.status_code == 200, f"{url} returned {r.status_code}: {r.text}"

    assert client.get("/api/museum").json()["threshold"] == 1930
    assert len(client.get("/api/heldout").json()["sets"]) > 0
    assert "summary" in client.get("/api/fleet/leaderboard").json()
    assert "rungs" in client.get("/api/ladder").json()
    assert client.get("/api/lab", params={"lab": "missing"}).status_code == 404
    assert client.get("/api/decisions/no-such-slug").status_code == 404


def test_public_routes_cloud_mode_delegation():
    public_routes.clear_cache()
    app = create_app(local_mode=False, api_token="")
    client = TestClient(app)

    sample_museum = {
        "name": "Sleeper Service",
        "source": "UNESCO Memory of the World",
        "threshold": 1930,
        "wings": [{"key": "australia", "name": "The Australian Wing", "exhibits": ["endeavour-journal"]}],
        "exhibits": [{"key": "endeavour-journal", "title": "The Endeavour Journal of James Cook"}],
        "lenders": [{"key": "nla", "name": "National Library of Australia", "exhibits": ["endeavour-journal"]}],
        "counts": {"wings": 1, "exhibits": 1, "lenders": 1, "sealed": 0},
    }
    sample_lb = {
        "summary": {
            "total_benchmarks": 1,
            "industry_benchmarks": 1,
            "house_benchmarks": 0,
            "total_models": 1,
            "ship_models": 1,
            "outside_models": 0,
            "sub_300m_models": 1,
            "total_scores": 1,
            "updated_at": None,
        },
        "benchmarks": [{"key": "hellaswag", "name": "HellaSwag"}],
        "models": [{"model_key": "nothing-up/ned-kelly-100m", "name": "Ned Kelly 100M"}],
        "scores": [{"benchmark_key": "hellaswag", "rank": 1, "model_name": "Ned Kelly 100M", "value": 0.42}],
    }
    sample_records = {"records": [{"id": "smallest-tool-caller", "status": "held"}], "class": {"name": "Ned Kelly"}}
    sample_labs = {"as_of": "2026-12-14", "as_of_label": "14 December 2026", "houses": [{"key": "nothing-up", "name": "Nothing Up"}], "next": []}
    sample_groupings = {"alliances": [{"key": "apec", "name": "APEC", "members": ["au"]}], "unaligned": {"name": "Unaligned", "about": ""}}

    with (
        patch("nothingup.factory.public_routes._museum_from_pg", return_value=sample_museum) as m_mus,
        patch("nothingup.factory.public_routes._fleet_leaderboard_from_pg", return_value=sample_lb) as m_lb,
        patch("nothingup.viable.s4_intelligence.record_book.payload", return_value=sample_records) as m_rec,
        patch("nothingup.factory.public_routes._labs_from_pg", return_value=sample_labs) as m_labs,
        patch("nothingup.factory.public_routes._groupings_from_pg", return_value=sample_groupings) as m_grp,
    ):
        assert client.get("/api/museum").json()["counts"]["exhibits"] == 1
        assert client.get("/api/museum").status_code == 200
        assert m_mus.call_count == 1  # cached

        assert client.get("/api/fleet/leaderboard").json()["summary"]["total_benchmarks"] == 1
        assert client.get("/api/leaderboard").json()["summary"]["total_scores"] == 1
        assert m_lb.call_count == 1  # shared cache

        assert client.get("/api/records").json()["records"][0]["id"] == "smallest-tool-caller"
        m_rec.assert_called_once()

        assert client.get("/api/labs").json()["houses"][0]["key"] == "nothing-up"
        m_labs.assert_called_once()

        assert client.get("/api/groupings").json()["alliances"][0]["key"] == "apec"
        m_grp.assert_called_once()
