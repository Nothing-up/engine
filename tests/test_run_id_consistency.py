"""Regression tests ensuring RunSpec, train_common, and train_mlx share a single run_id and schema."""

from __future__ import annotations

from fastapi.testclient import TestClient

from nothingup.factory.server import create_app
from nothingup.kernel import run_schema, spec, train_common


def test_run_id_identical_with_residency_and_provider() -> None:
    base = {
        "model": {"d_model": 128, "n_layers": 4, "n_heads": 4},
        "optim": {"lr": 1e-3, "steps": 100},
        "data": {"tokens": 100000},
    }
    with_routing = {**base, "residency": "au-only", "provider": "vast"}

    assert "residency" in spec.NOT_HASHED
    assert "provider" in spec.NOT_HASHED
    assert train_common.NOT_HASHED is spec.NOT_HASHED
    assert spec.run_id(base) == spec.run_id(with_routing)
    assert train_common.run_id(base) == spec.run_id(base)
    assert train_common.run_id(with_routing) == spec.run_id(with_routing)


def test_schema_served_dynamically_from_pydantic_model() -> None:
    s = run_schema.schema()
    assert s["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "properties" in s
    assert "model" in s["properties"]

    client = TestClient(create_app(local_mode=True))
    resp = client.get("/api/factory/schema")
    assert resp.status_code == 200
    assert resp.json()["schema"]["properties"]["model"] == s["properties"]["model"]


def test_canonical_capabilities_and_openshell_policy() -> None:
    client = TestClient(create_app(local_mode=True))
    caps = client.get("/api/factory/capabilities").json()
    ship_ids = {s["id"] for s in caps["ship_classes"]}
    assert {"ned-7m", "edith-70m", "emery-500m"}.issubset(ship_ids)
    assert "post-train" in caps["experiment_axes"]

    pol = client.post("/api/factory/openshell-policy", json={"model": "edith-70m", "posture": "airgapped"})
    assert pol.status_code == 200
    yaml_text = pol.json()["yaml"]
    assert "apiVersion: openshell.nvidia.com/v1alpha1" in yaml_text
    assert "kind: SandboxPolicy" in yaml_text
    assert "mode: deny_all" in yaml_text
