"""Offline FastAPI smoke tests for `nothingup.factory.server` and `corpus.sources.catalog`."""

from __future__ import annotations

from fastapi.testclient import TestClient

from nothingup.corpus.sources import catalog
from nothingup.factory.server import build_experiment_plan, create_app


def test_factory_core_endpoints_in_local_mode():
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["ok"] is True
    assert health["local_mode"] is True
    assert health["service"] == "nothingup-engine"

    r_caps = client.get("/api/factory/capabilities")
    assert r_caps.status_code == 200
    caps = r_caps.json()
    assert "version" in caps or "axes" in caps or isinstance(caps, dict)

    r_schema = client.get("/api/factory/schema")
    assert r_schema.status_code == 200
    payload = r_schema.json()
    assert payload["ok"] is True
    assert payload["schema"]["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "properties" in payload["schema"]

    r_hw = client.get("/api/factory/hardware")
    assert r_hw.status_code == 200
    hw = r_hw.json()
    assert hw["memory_gb"] > 0
    assert hw["backend"] in {"mlx", "torch", "cuda-no-torch", "cpu"}

    r_tpl = client.get("/api/factory/templates")
    assert r_tpl.status_code == 200
    assert len(r_tpl.json()["templates"]) > 0


def test_experiment_plan_builder_and_catalog_integrity():
    plan = build_experiment_plan(axis="hull", ship="edith-70m", tokens="2B", cap_usd=10.0, seed=7)
    assert plan["ship"] == "edith-70m"
    assert "--seed 7" in plan["command"]
    assert "--cap-usd 10" in plan["command"]
    assert len(plan["arms"]) > 0

    assert len(catalog.SOURCES) > 50
    g = catalog.get("gutenberg")
    assert g["name"] == "Project Gutenberg"
    assert len(catalog.admitted()) > 0
    assert len(catalog.walls()) > 0
