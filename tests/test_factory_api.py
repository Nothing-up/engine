"""Contract and integration tests for the unified Nothing Up Factory API in standalone SQLite mode."""

from __future__ import annotations

from pathlib import Path

import pytest

from nothingup.factory.capabilities import FACTORY_SURFACES
from nothingup.factory.client import FactoryClient

SAMPLE_PIPELINE_YAML = """name: ci-robotics-pack
region: GLOBAL
vertical: robotics
wing: skills
licence_posture: commercial_clean
visibility: private
destination: managed

sources:
  - uses: nothingup/uploads@v1
    name: local-notes
    with:
      rights: own-private

steps:
  - uses: nothingup/decontaminate-8gram@v1
  - uses: nothingup/shard@v1
    with:
      tokenisers: [auto]
"""


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FactoryClient:
    monkeypatch.setenv("NOTHINGUP_LOCAL", "1")
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_DESKTOP_DB", str(tmp_path / "factory.sqlite"))
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)
    c = FactoryClient(local_mode=True)
    yield c
    c.close()


def test_health_and_local_login(client: FactoryClient) -> None:
    health = client.health()
    assert health["ok"] is True
    assert health["service"] == "nothingup-engine"
    assert health["local_mode"] is True

    login = client.get("/api/login")
    assert login["logged_in"] is True
    assert login["username"] == "local"


def test_capabilities_manifest_covers_all_surfaces(client: FactoryClient) -> None:
    caps = client.capabilities()
    assert caps["schema"] == "nothingup-factory-capabilities-v1"
    assert caps["org"] == "Nothing-up"
    expected = {s["id"] for s in FACTORY_SURFACES}
    assert set(caps["surface_ids"]) == expected
    assert {"local", "experiments", "scratch", "finetune", "inference", "pipelines", "runs"}.issubset(expected)
    assert "hull" in caps["experiment_axes"]


def test_hardware_probe_is_cross_platform(client: FactoryClient) -> None:
    hw = client.hardware()
    assert hw["cpus"] >= 1
    assert hw["memory_gb"] > 0
    assert len(hw["class_fits"]) >= 4
    assert hw["db_path"].endswith("factory.sqlite")


def test_templates_ship_classes_modes_and_schema(client: FactoryClient) -> None:
    templates = client.templates()
    assert isinstance(templates, dict)
    assert len(templates.get("templates", [])) >= 1

    classes = client.ship_classes()
    assert isinstance(classes, dict)

    modes = client.modes()
    assert isinstance(modes, dict)

    schema = client.schema()
    assert schema["ok"] is True
    assert isinstance(schema["schema"], dict)
    assert schema["schema_version"] >= 1


def test_inspect_pretraining_spec(client: FactoryClient) -> None:
    templates = client.templates()["templates"]
    spec = templates[0]["spec"]
    inspected = client.inspect_spec(spec)
    assert inspected.get("ok") is True or "run_id" in inspected or "params" in inspected


def test_experiment_plan_and_persistence(client: FactoryClient) -> None:
    res = client.plan_experiment(axis="hull", ship="edith-70m", tokens="2B", cap_usd=5.0, save=True)
    assert res["ok"] is True
    assert res["plan"]["axis"] == "hull"
    assert "nothingup experiment" in res["plan"]["command"]
    assert res["job"]["kind"] == "experiment-plan"

    runs = client.list_runs()
    assert len(runs) == 1
    assert runs[0]["job_id"] == res["job"]["job_id"]


def test_pipeline_yaml_lint_save_and_list(client: FactoryClient) -> None:
    saved = client.save_pipeline_yaml(SAMPLE_PIPELINE_YAML)
    assert saved["ok"] is True
    assert saved["pipeline"]["name"] == "ci-robotics-pack"
    assert len(saved["canonical"]["sha256"]) == 64

    pipes = client.list_pipelines()
    assert len(pipes) == 1
    assert pipes[0]["name"] == "ci-robotics-pack"


def test_local_hf_finetune_prepare_dry_run(client: FactoryClient) -> None:
    res = client.local_hf_finetune(
        repo_id="Qwen/Qwen2.5-0.5B",
        license_tag="apache-2.0",
        posture="commercial",
        method="lora",
        corpus_text="First domain paragraph.\n\nSecond domain paragraph.",
        execute=False,
    )
    assert res["ok"] is True
    assert res["job"]["kind"] == "hf-finetune"
    assert res["job"]["status"] == "prepared"
    assert res["passport"]["base"]["repo_id"] == "Qwen/Qwen2.5-0.5B"


def test_token_protection_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_LOCAL", "1")
    monkeypatch.setenv("NOTHINGUP_DESKTOP_DB", str(tmp_path / "factory.sqlite"))

    with FactoryClient(local_mode=True, token="secret-test-token") as authed:
        assert authed.health()["ok"] is True
        assert authed.capabilities()["org"] == "Nothing-up"

    from nothingup.factory.client import _call_asgi
    from nothingup.factory.server import create_app

    app = create_app(local_mode=True, api_token="secret-test-token")
    status_health, _ = _call_asgi(app, "GET", "/api/health")
    assert status_health == 200
    status_unauth, _ = _call_asgi(app, "GET", "/api/factory/capabilities")
    assert status_unauth == 401
    status_ok, _ = _call_asgi(
        app,
        "GET",
        "/api/factory/capabilities",
        headers={"X-NothingUp-Token": "secret-test-token"},
    )
    assert status_ok == 200

    # CORS preflight from Tauri WKWebView (macOS) / WebView2 (Windows) never sends auth headers
    from fastapi.testclient import TestClient

    with TestClient(app) as http:
        for origin in ("tauri://localhost", "http://tauri.localhost"):
            preflight = http.options(
                "/api/factory/hardware",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "x-nothingup-token",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == origin
