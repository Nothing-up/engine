"""Unit tests for Phase 3B (retired expeditions removal, cloud_env, batch_gather) and Phase 4B (FastAPI Depends & typed OpenAPI schemas)."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from nothingup.app.dash import auth
from nothingup.corpus import batch_gather, gather, library_cloud, library_sources
from nothingup.factory import deps
from nothingup.factory.server import create_app
from nothingup.viable import cloud_env, fleet, investigate, launch, liberty_audit, run_state
from nothingup.viable.s2_coordination import queue_plan
from nothingup.viable.s3_control import purser

# ---------------------------------------------------------------------------
# Part 1: Retired expeditions / voyages modules removed
# ---------------------------------------------------------------------------


def test_retired_expedition_modules_removed() -> None:
    viable_dir = Path(__file__).resolve().parents[1] / "src" / "nothingup" / "viable"
    for name in ("expeditions", "fleet_expeditions", "voyages"):
        assert not (viable_dir / f"{name}.py").exists(), f"{name}.py should be deleted"
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"nothingup.viable.{name}")


def test_viable_modules_operate_without_retired_expeditions() -> None:
    assert not hasattr(fleet, "EXPEDITIONS")
    assert not hasattr(fleet, "recorded_expeditions")
    assert fleet.expedition_of_label("loop-12", "Loop 12") == "book_value"
    assert fleet.expedition_of_run({"run_id": "r1", "name": "loop-12", "ship": "Loop 12"}) == "book_value"
    assert fleet.unknown_expedition({"expedition": "anything"}) is None
    assert fleet.unknown_expedition({"expedition": "   "}) is not None
    assert fleet.fleet_of("Loop 12") == "First Fleet"

    assert liberty_audit._compute_expedition_states() == {}
    assert liberty_audit.refresh_expedition_states() == {}
    assert liberty_audit.expedition_states() == {}

    assert run_state.state_of("finished") == ("finished", "finished")
    assert run_state.expedition_and_source({"expedition": "my_exp"}) == ("my_exp", "spec")

    assert investigate.check({"kind": "investigation", "name": "inv1", "expedition": "any_exp", "run": ["echo"], "question": "why?"}) == []
    assert investigate.check({"kind": "investigation", "name": "inv1", "expedition": "", "run": ["echo"], "question": "why?"})

    # purser and queue_plan modules remain importable and expose expected callables
    assert callable(purser.eligibility)
    assert callable(queue_plan.plan)
    assert callable(launch.payload)


# ---------------------------------------------------------------------------
# Part 2: Shared cloud_env bootstrap & batch_gather harness
# ---------------------------------------------------------------------------


def test_cloud_env_default_data_dir_and_logger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "custom-data"))
    assert cloud_env.default_data_dir() == tmp_path / "custom-data"

    monkeypatch.delenv("NOTHINGUP_DATA", raising=False)
    fake_vol = tmp_path / "fake-thorp-data"
    fake_vol.mkdir()
    monkeypatch.setattr(cloud_env, "DEFAULT_DATA_DIR", fake_vol)
    assert cloud_env.default_data_dir() == fake_vol
    assert cloud_env.os.environ["NOTHINGUP_DATA"] == str(fake_vol)

    log_file = tmp_path / "logs" / "test.log"
    log = cloud_env.make_script_logger("unit", log_file)
    log("hello world")
    assert "[unit] hello world" in capsys.readouterr().out
    assert "[unit] hello world" in log_file.read_text(encoding="utf-8")


def test_cloud_env_azure_secret_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)
    monkeypatch.delenv("THORP_PG", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_URL", raising=False)
    monkeypatch.delenv("NOTHINGUP_AZURE_RUNS_SAS", raising=False)

    monkeypatch.setenv("NOTHINGUP_AZURE_APP", "custom-app")
    monkeypatch.setenv("NOTHINGUP_AZURE_RG", "custom-rg")

    calls: list[list[str]] = []

    def fake_check_output(argv: list[str], **_kw: Any) -> bytes:
        calls.append(list(argv))
        if "show-connection-string" in argv:
            return json.dumps({"connectionString": "DefaultEndpointsProtocol=https;AccountName=test;"}).encode()
        if "azure-runs-sas" in argv:
            return json.dumps({"value": "sv=2024&sig=runs"}).encode()
        return json.dumps({"value": "postgresql://user:pass@host/db"}).encode()

    monkeypatch.setattr(cloud_env.shutil, "which", lambda _name: "/usr/bin/az")
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)

    pg = cloud_env.ensure_pg_env()
    assert pg == "postgresql://user:pass@host/db"
    assert calls[0][calls[0].index("-n") + 1] == "custom-app"
    assert calls[0][calls[0].index("-g") + 1] == "custom-rg"
    assert calls[0][calls[0].index("--secret-name") + 1] == "thorp-pg"

    conn = cloud_env.ensure_library_private_env(store_uri="az://test-private")
    assert conn.startswith("DefaultEndpointsProtocol=https;")
    assert cloud_env.os.environ["NOTHINGUP_LIBRARY_PRIVATE"] == "az://test-private"

    sas = cloud_env.ensure_azure_runs_sas()
    assert sas == "sv=2024&sig=runs"

    # Subsequent calls hit cached env vars without shelling out to `az`
    before = len(calls)
    assert cloud_env.ensure_pg_env() == pg
    assert cloud_env.ensure_library_private_env() == conn
    assert cloud_env.ensure_azure_runs_sas() == sas
    assert len(calls) == before

    # Missing `az` raises when required=True
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)
    monkeypatch.setattr(cloud_env.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="NOTHINGUP_PG"):
        cloud_env.ensure_pg_env(required=True)


def test_batch_gather_runner_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_GATHER_UNLOCKED", "alpha")
    merged = batch_gather.unlock_gather_keys(("beta", "gamma"))
    assert merged == "alpha beta gamma"

    events: list[str] = []

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def execute(self, _sql: Any, params: dict[str, Any]) -> None:
            events.append(f"seed:{params['id']}")

        def commit(self) -> None:
            events.append("commit")

    from nothingup.viable import store as pg_store

    monkeypatch.setattr(pg_store, "session", lambda: _FakeSession())
    monkeypatch.setattr(library_sources, "seed_rows", lambda: [{"id": "beta"}, {"id": "other"}])
    monkeypatch.setattr(
        gather,
        "run",
        lambda key, **_kw: (events.append(f"gather:{key}") or {"counts": {"written": 3}}),
    )

    fake_ex = SimpleNamespace(index=[{"id": "d1"}, {"id": "d2"}], parts=["p1.parquet"], missing=[], sha1_mismatch=[])
    monkeypatch.setattr(library_cloud, "tier_store", lambda tier: f"store:{tier}")
    monkeypatch.setattr(library_cloud, "export_source", lambda key, *_a, **_kw: (events.append(f"export:{key}") or fake_ex))
    monkeypatch.setattr(library_cloud, "upload", lambda *_a, **_kw: (events.append("upload") or {"bytes": 2048}))
    monkeypatch.setattr(library_cloud, "record", lambda *_a, **_kw: events.append("record"))
    monkeypatch.setattr(library_cloud, "prune", lambda *_a, **_kw: events.append("prune"))

    res = batch_gather.gather_and_export(
        ("beta",),
        limit=5,
        out_root=tmp_path / "parquet",
        store_uri="az://library-private",
        workers=1,
    )
    assert res["seeded"] == 1
    assert res["gathered"] == [{"source": "beta", "counts": {"written": 3}}]
    assert res["exported"][0]["docs"] == 2
    assert res["exported"][0]["uploaded_bytes"] == 2048
    assert events == ["seed:beta", "commit", "gather:beta", "export:beta", "upload", "record", "prune"]


# ---------------------------------------------------------------------------
# Part 3: FastAPI Depends helpers & typed OpenAPI schemas
# ---------------------------------------------------------------------------


def test_deps_factories_work_with_fastapi_depends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "request_user", lambda cookie: "alice" if cookie == "s=ok" else None)
    monkeypatch.setattr(auth, "is_operator", lambda user: user == "alice")

    app = FastAPI()

    @app.get("/caller")
    def _caller(who: str | None = Depends(deps.resolve_caller_dep(local_mode=False))):
        return {"who": who}

    @app.get("/auth")
    def _auth(who: str = Depends(deps.require_auth_dep(local_mode=False))):
        return {"who": who}

    @app.get("/op")
    def _op(who: str = Depends(deps.require_operator_dep(local_mode=False))):
        return {"who": who}

    client = TestClient(app)
    assert client.get("/caller").json() == {"who": None}
    assert client.get("/auth").status_code == 401
    assert client.get("/auth", headers={"Cookie": "s=ok"}).json() == {"who": "alice"}
    assert client.get("/op", headers={"Cookie": "s=ok"}).json() == {"who": "alice"}

    monkeypatch.setattr(auth, "request_user", lambda _cookie: "bob")
    assert client.get("/op", headers={"Cookie": "s=ok"}).status_code == 403


def test_openapi_contains_typed_schemas_for_factory_routes() -> None:
    app = create_app(local_mode=False, api_token="")
    spec = app.openapi()
    paths = spec["paths"]
    schemas = spec["components"]["schemas"]

    # Response schemas present in components/schemas
    for model_name in (
        "SlurmConfigPreviewResponse",
        "SlurmClusterResponse",
        "SlurmClusterListResponse",
        "SlurmProbeResponse",
        "SlurmLeaseResponse",
        "SlurmLeaseListResponse",
        "SlurmBridgeLeaseResponse",
        "SlurmBridgeReportResponse",
        "MarketplaceOfferResponse",
        "MarketplaceOfferListResponse",
        "MarketplaceOfferStatusResponse",
        "ApiKeyCreateResponse",
        "ApiKeyRevokeResponse",
        "PasskeyDeleteResponse",
        "PasskeyRegisterVerifyResponse",
        "PasskeyChallengeResponse",
        "TrainingQuotaReport",
        "BillingProfile",
        "LoginStatus",
    ):
        assert model_name in schemas, f"Missing OpenAPI schema {model_name}"

    # Typed request bodies exposed across slurm, marketplace, settings, and login routes
    for path, method, required_field in (
        ("/api/factory/slurm/clusters", "post", "cluster_id"),
        ("/api/factory/slurm/enqueue", "post", "spec"),
        ("/api/factory/slurm/bridge/heartbeat", "post", "cluster_id"),
        ("/api/factory/slurm/bridge/lease", "post", "cluster_id"),
        ("/api/factory/slurm/bridge/report", "post", "lease_id"),
        ("/api/marketplace/offer", "post", "hardware"),
        ("/api/marketplace/offers/status", "post", "status"),
        ("/api/settings/api-keys/revoke", "post", "id"),
        ("/api/settings/billing-profile", "post", "country"),
        ("/api/login/email/request", "post", "email"),
        ("/api/login/email/verify", "post", "code"),
        ("/api/login/passkey/delete", "post", "id"),
        ("/api/login/passkey/register/verify", "post", "credential"),
    ):
        op = paths[path][method]
        rb = op["requestBody"]["content"]["application/json"]["schema"]
        assert required_field in rb.get("properties", {}), f"{method.upper()} {path} missing {required_field!r} in schema"
