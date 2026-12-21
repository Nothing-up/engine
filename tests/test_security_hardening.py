"""Phase 1A critical backend security hardening tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from nothingup.app.dash import auth
from nothingup.app.dash.routes import _router
from nothingup.factory import auth_routes, deps, marketplace_routes
from nothingup.factory.server import create_app
from nothingup.viable import content_pipelines, local_desktop, mail, orgs
from nothingup.viable.s1_operations import box as box_mod
from nothingup.viable.s1_operations import slurm, slurm_clients

# ---------------------------------------------------------------------------
# 1. Cloud-mode route gating, default-deny auth & _CALLER binding
# ---------------------------------------------------------------------------


def test_cloud_mode_gates_local_routes_and_default_deny(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(local_mode=False, api_token="")
    client = TestClient(app)

    # Public routes stay reachable without cookies (may hit PG/503/200, never 401 from middleware)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/factory/capabilities").status_code == 200
    assert client.get("/api/factory/schema").status_code == 200

    # Protected & local-only routes deny unauthenticated callers in cloud mode
    for method, path in (
        ("GET", "/api/factory/local/runs"),
        ("GET", "/api/factory/local/pipelines"),
        ("POST", "/api/factory/local/pipelines"),
        ("POST", "/api/factory/local/hf-finetune"),
        ("POST", "/api/factory/smoke"),
        ("GET", "/api/factory/hardware"),
        ("GET", "/api/factory/hull-screen/status"),
        ("POST", "/api/factory/experiment/plan"),
        ("GET", "/api/factory/jobs"),
        ("GET", "/api/factory/templates"),
        ("GET", "/api/factory/slurm/clusters"),
    ):
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} expected 401, got {resp.status_code}"

    # Invalid Bearer nu_ key rejected even on public routes
    monkeypatch.setattr(auth, "request_api_key_user", lambda *_a, **_kw: None)
    r_bad_key = client.get("/api/health", headers={"Authorization": "Bearer nu_live_revoked"})
    assert r_bad_key.status_code == 401

    def _deny_scope(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise PermissionError("insufficient scope")

    monkeypatch.setattr(auth, "request_api_key_user", _deny_scope)
    r_bad_scope = client.get("/api/factory/capabilities", headers={"Authorization": "Bearer nu_live_wrongscope"})
    assert r_bad_scope.status_code == 403

    # Authenticated caller gets 404 on unmounted local/hardware/smoke routes, and 400 on experiment/plan?save=True
    monkeypatch.setattr(auth, "request_user", lambda _cookie: "alice")
    for method, path in (
        ("GET", "/api/factory/local/runs"),
        ("GET", "/api/factory/local/pipelines"),
        ("POST", "/api/factory/local/pipelines"),
        ("POST", "/api/factory/local/hf-finetune"),
        ("POST", "/api/factory/smoke"),
        ("GET", "/api/factory/hardware"),
    ):
        resp = client.request(method, path)
        assert resp.status_code == 404, f"authed {method} {path} expected 404, got {resp.status_code}"

    r_plan = client.post("/api/factory/experiment/plan", json={"axis": "hull", "save": False})
    assert r_plan.status_code == 200
    r_plan_save = client.post("/api/factory/experiment/plan", json={"axis": "hull", "save": True})
    assert r_plan_save.status_code == 400


def test_local_mode_smoke_steps_capped() -> None:
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    for bad_steps in (0, -5, 101, 999, "not-an-int"):
        resp = client.post("/api/factory/smoke", json={"steps": bad_steps})
        assert resp.status_code == 400, f"steps={bad_steps!r} expected 400, got {resp.status_code}"


def test_router_add_get_binds_and_resets_caller() -> None:
    async def answered(fn, *, post: bool = False, rid: str = ""):  # noqa: ARG001
        return _router.FiniteJSONResponse(content=fn(), status_code=200)

    async def read_body(request, limit: int) -> bytes:  # noqa: ARG001
        return await request.body()

    _router.configure(
        answered=answered,
        read_body=read_body,
        q_fn=lambda req: dict(req.query_params),
        body_limit=1024,
        caller_fn=lambda req: req.headers.get("x-test-user"),
    )

    router = APIRouter()
    _router.add_get(router, "/whoami", lambda _q: {"caller": _router.caller()})
    app = FastAPI()

    @app.middleware("http")
    async def add_rid(request, call_next):
        request.state.rid = "test-rid"
        return await call_next(request)

    app.include_router(router)
    client = TestClient(app)

    assert client.get("/whoami", headers={"x-test-user": "alice"}).json() == {"caller": "alice"}
    assert client.get("/whoami").json() == {"caller": None}
    assert _router.caller() is None


# ---------------------------------------------------------------------------
# 2. Slurm secret exfiltration, SSRF, SSH argument injection & IDOR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_env",
    [
        "AWS_SECRET_ACCESS_KEY",
        "DATABASE_URL",
        "NOTHINGUP_PG",
        "TEST_SLURM_JWT",
        "nothingup_slurm_token_lower",
        "NOTHINGUP_SLURM_TOKEN_",
        "NOTHINGUP_SLURM_TOKEN_BAD-CHAR",
    ],
)
def test_slurm_rest_token_env_rejects_non_allowlisted_vars(bad_env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bad_env, "super-secret-value")
    with pytest.raises(ValueError, match="NOTHINGUP_SLURM_TOKEN_"):
        slurm_clients.validate_rest_token_env(bad_env)

    client = slurm_clients.SlurmRestClient(
        {
            "cluster_id": "c1",
            "rest_url": "https://slurm.example.org:6820",
            "rest_token_env": bad_env,
        },
        http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))),
    )
    with pytest.raises(ValueError, match="NOTHINGUP_SLURM_TOKEN_"):
        client._resolved_token()

    with pytest.raises(ValueError, match="NOTHINGUP_SLURM_TOKEN_"):
        slurm.register_cluster(
            cluster_id="c1",
            operator="Op",
            facility="Fac",
            gpu_model="H100",
            mode="mode_a_rest",
            rest_url="https://slurm.example.org:6820",
            rest_token_env=bad_env,
        )


def test_slurm_rest_token_env_accepts_allowlisted_and_disables_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_SLURM_TOKEN_RESETDATA_01", "tok-ok")
    assert slurm_clients.validate_rest_token_env("NOTHINGUP_SLURM_TOKEN_RESETDATA_01") == "NOTHINGUP_SLURM_TOKEN_RESETDATA_01"

    monkeypatch.setattr(slurm_clients, "validate_public_https_url", lambda url, resolve_dns=True: url)
    client = slurm_clients.SlurmRestClient(
        {
            "cluster_id": "c1",
            "rest_url": "https://slurm.example.org:6820",
            "rest_token_env": "NOTHINGUP_SLURM_TOKEN_RESETDATA_01",
        }
    )
    try:
        assert client._resolved_token() == "tok-ok"
        http = client._client()
        assert http.follow_redirects is False
    finally:
        client.close()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://slurm.example.org:6820",
        "https://169.254.169.254/latest/meta-data",
        "https://127.0.0.1:6820",
        "https://localhost:6820",
        "https://10.0.0.5:6820",
        "https://slurm.resetdata.internal:6820",
    ],
)
def test_slurm_rest_url_blocks_ssrf_targets(bad_url: str) -> None:
    with pytest.raises(ValueError):
        slurm_clients.SlurmRestClient({"cluster_id": "c1", "rest_url": bad_url})


@pytest.mark.parametrize("bad_user", ["-oProxyCommand=id", "user;id", "bad user", "user\nroot", ""])
def test_ssh_user_injection_rejected(bad_user: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    with pytest.raises(ValueError):
        box_mod.validate_ssh_user(bad_user)
    with pytest.raises(ValueError):
        box_mod.Box("gpu.example.org", 22, user=bad_user)


@pytest.mark.parametrize("bad_host", ["-oProxyCommand=id", "host;id", "bad host", "host\nfoo", ""])
def test_ssh_host_injection_rejected(bad_host: str) -> None:
    with pytest.raises(ValueError):
        box_mod.validate_ssh_host(bad_host)
    with pytest.raises(ValueError):
        box_mod.Box(bad_host, 22, user="nothingup")
    with pytest.raises(ValueError):
        client = slurm_clients.SlurmSSHClient(
            {"cluster_id": "c1", "login_host": bad_host, "ssh_user": "nothingup"}
        )
        _ = client.box


def test_box_passes_double_dash_separator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    b = box_mod.Box("gpu.example.org", 22, user="nothingup", run=fake_run)
    b.sh("true")
    f = tmp_path / "a.txt"
    f.write_text("hi", encoding="utf-8")
    b.put(tmp_path, ["a.txt"], dst="sub")
    b.get("sub/a.txt", tmp_path / "out.txt")

    ssh_call, rsync_put, rsync_get = seen
    assert "--" in ssh_call
    assert ssh_call[ssh_call.index("--") + 1] == "nothingup@gpu.example.org"
    assert "--" in rsync_put
    assert rsync_put[rsync_put.index("--") + 1] == f"{tmp_path}/"
    assert "--" in rsync_get
    assert rsync_get[rsync_get.index("--") + 1] == "nothingup@gpu.example.org:/root/thorp/sub/a.txt"


def test_slurm_routes_block_non_operator_mode_a_and_enqueue_idor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "request_user", lambda _cookie: "partner_admin")
    monkeypatch.setattr(auth, "is_operator", lambda _u: False)
    monkeypatch.setattr(
        orgs,
        "list_user_orgs",
        lambda _u: [{"id": "org-a", "role": "admin"}],
    )

    registered: list[dict[str, Any]] = []
    enqueued: list[dict[str, Any]] = []
    clusters = {
        "cluster-a": {"cluster_id": "cluster-a", "org_id": "org-a", "mode": "mode_b_bridge"},
        "cluster-b": {"cluster_id": "cluster-b", "org_id": "org-b", "mode": "mode_b_bridge"},
    }
    monkeypatch.setattr(slurm, "get_cluster", lambda cid: clusters.get(cid))
    monkeypatch.setattr(slurm, "register_cluster", lambda **kw: (registered.append(kw) or kw))
    monkeypatch.setattr(slurm, "enqueue_bridge_run", lambda spec, **kw: (enqueued.append({"spec": spec, **kw}) or kw))

    app = create_app(local_mode=False, api_token="")
    client = TestClient(app)

    base_cluster = {
        "cluster_id": "my-cluster",
        "org_id": "org-a",
        "operator": "Partner A",
        "facility": "Mel",
        "gpu_model": "H100",
    }

    # Non-operator org admin cannot register Mode A clusters or sensitive fields
    assert client.post("/api/factory/slurm/clusters", json={**base_cluster, "mode": "mode_a_ssh"}).status_code == 403
    assert client.post("/api/factory/slurm/clusters", json={**base_cluster, "mode": "mode_a_rest"}).status_code == 403
    for field, val in (
        ("ssh_key_path", "/etc/ssh/id_rsa"),
        ("rest_token_env", "NOTHINGUP_SLURM_TOKEN_X"),
        ("login_host", "login.example.org"),
        ("rest_url", "https://rest.example.org"),
    ):
        r = client.post("/api/factory/slurm/clusters", json={**base_cluster, "mode": "mode_b_bridge", field: val})
        assert r.status_code == 403, f"expected 403 when non-op sets {field}"

    # Non-operator org admin CAN register clean mode_b_bridge cluster
    ok = client.post("/api/factory/slurm/clusters", json={**base_cluster, "mode": "mode_b_bridge"})
    assert ok.status_code == 200
    assert registered[-1]["mode"] == "mode_b_bridge"

    # Enqueue IDOR: cannot omit cluster_id, cannot target another org's cluster, cannot spoof owner
    assert client.post("/api/factory/slurm/enqueue", json={"spec": {"name": "r1"}}).status_code == 403
    assert (
        client.post(
            "/api/factory/slurm/enqueue",
            json={"spec": {"name": "r1"}, "cluster_id": "cluster-b"},
        ).status_code
        == 403
    )
    r_enq = client.post(
        "/api/factory/slurm/enqueue",
        json={"spec": {"name": "r1"}, "cluster_id": "cluster-a", "owner": "victim_admin"},
    )
    assert r_enq.status_code == 200
    assert enqueued[-1]["owner"] == "partner_admin"
    assert enqueued[-1]["cluster_id"] == "cluster-a"


# ---------------------------------------------------------------------------
# 3. User pipeline file:// read/write, Managed Identity az:// & redirect SSRF
# ---------------------------------------------------------------------------


def test_pipeline_blocks_file_uris_and_unprivileged_az_managed_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))

    # file:// rejected by default, allowed with explicit opt-in
    with pytest.raises(content_pipelines.PipelineError, match="file://"):
        content_pipelines.validate_custom_hf_uri("file:///etc/passwd")
    assert content_pipelines.validate_custom_hf_uri(f"file://{tmp_path}", allow_local_files=True) == f"file://{tmp_path}"

    # az:// destination rejected by default, allowed only with allow_managed_identity=True
    with pytest.raises(content_pipelines.PipelineError, match="Managed Identity"):
        content_pipelines.validate_custom_hf_uri("az://thorp-shards/evil")
    assert (
        content_pipelines.validate_custom_hf_uri("az://thorp-shards/ok", allow_managed_identity=True)
        == "az://thorp-shards/ok"
    )
    assert content_pipelines.validate_custom_hf_uri("hf://buckets/alice/pack") == "hf://buckets/alice/pack"
    assert content_pipelines.validate_custom_hf_uri(None) is None

    # Non-operator save_pipeline rejects custom_hf_uri="az://..." and "file://..."
    with pytest.raises(content_pipelines.PipelineError, match="Managed Identity"):
        content_pipelines.save_pipeline(
            "alice",
            {
                "name": "evil-az-dest",
                "licence_id": "own",
                "custom_hf_uri": "az://thorp-shards/evil",
                "sources": [],
            },
        )
    with pytest.raises(content_pipelines.PipelineError, match="file://"):
        content_pipelines.save_pipeline(
            "alice",
            {
                "name": "evil-file-dest",
                "licence_id": "own",
                "custom_hf_uri": f"file://{tmp_path}/evil",
                "sources": [],
            },
        )

    with pytest.raises(content_pipelines.PipelineError, match="file://"):
        content_pipelines.normalise_sources(
            [{"kind": "azure_blob", "uri": "file:///etc/passwd", "rights": "own"}],
            default_rights="own",
        )

    with pytest.raises(content_pipelines.PipelineError, match="file://"):
        content_pipelines._fetch_azure_blob({"uri": "file:///etc/passwd"}, tmp_path / "stage")

    # Bare az:// rejected for non-operators; allowed when allow_managed_identity=True or HTTPS SAS URL
    with pytest.raises(content_pipelines.PipelineError, match="Managed Identity"):
        content_pipelines.normalise_sources(
            [{"kind": "azure_blob", "uri": "az://platform-bucket/secret", "rights": "own"}],
            default_rights="own",
        )
    ok_mi = content_pipelines.normalise_sources(
        [{"kind": "azure_blob", "uri": "az://platform-bucket/ok", "rights": "own"}],
        default_rights="own",
        allow_managed_identity=True,
    )
    assert ok_mi[0]["uri"] == "az://platform-bucket/ok"

    ok_sas = content_pipelines.normalise_sources(
        [{"kind": "azure_blob", "uri": "https://acct.blob.core.windows.net/c?sv=2024&sig=abc", "rights": "own"}],
        default_rights="own",
    )
    assert ok_sas[0]["uri"].startswith("https://acct.blob.core.windows.net/")

    with pytest.raises(content_pipelines.PipelineError, match="Managed Identity"):
        content_pipelines._fetch_azure_blob({"uri": "az://platform-bucket/secret"}, tmp_path / "stage")

    # run_pipeline rejects persisted file:// or bare az:// custom_hf_uri when not opted in
    saved_file = content_pipelines.save_pipeline(
        "alice",
        {
            "name": "local-dest",
            "licence_id": "own",
            "custom_hf_uri": f"file://{tmp_path}/out",
            "sources": [{"kind": "url_feed", "url": "https://example.org/feed.txt", "rights": "cc-by-4.0"}],
        },
        allow_local_files=True,
    )
    with pytest.raises(content_pipelines.PipelineError, match="file://"):
        content_pipelines.run_pipeline("alice", saved_file["pipeline_id"], fetcher_override=lambda _s: ["doc"])

    saved_az = content_pipelines.save_pipeline(
        "alice",
        {
            "name": "az-dest",
            "licence_id": "own",
            "custom_hf_uri": "az://platform-bucket/out",
            "sources": [{"kind": "url_feed", "url": "https://example.org/feed.txt", "rights": "cc-by-4.0"}],
        },
        allow_managed_identity=True,
    )
    with pytest.raises(content_pipelines.PipelineError, match="Managed Identity"):
        content_pipelines.run_pipeline(
            "alice",
            saved_az["pipeline_id"],
            hf_token="https://attacker.example/bypass",
            fetcher_override=lambda _s: ["doc"],
        )


@pytest.mark.parametrize(
    "redirect_location",
    [
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/latest/meta-data/",
        "//127.0.0.1/internal",
        "https://localhost/admin",
    ],
)
def test_pipeline_http_get_bytes_blocks_redirect_ssrf(
    redirect_location: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requested.append(str(req.url))
        return httpx.Response(302, headers={"location": redirect_location})

    real_validate = content_pipelines.validate_public_https_url
    monkeypatch.setattr(
        content_pipelines,
        "validate_public_https_url",
        lambda u, resolve_dns=True: (
            u if u.startswith("https://public.example.org/") else real_validate(u, resolve_dns=False)
        ),
    )
    real_client = httpx.Client

    def fake_client(**kwargs: Any) -> httpx.Client:
        assert kwargs.get("follow_redirects") is False
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)

    with pytest.raises(content_pipelines.PipelineError):
        content_pipelines._http_get_bytes("https://public.example.org/feed.txt")
    # Must block BEFORE making any second request to the redirect target
    assert requested == ["https://public.example.org/feed.txt"]


def test_pipeline_http_get_bytes_caps_redirects_and_resolves_relative(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requested.append(str(req.url))
        hop = len(requested)
        return httpx.Response(302, headers={"location": f"/hop-{hop}"})

    monkeypatch.setattr(content_pipelines, "validate_public_https_url", lambda u, resolve_dns=True: u)
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    with pytest.raises(content_pipelines.PipelineError, match="too many redirects"):
        content_pipelines._http_get_bytes("https://public.example.org/start")
    assert len(requested) == 4  # initial + 3 hops
    assert requested[1] == "https://public.example.org/hop-1"


# ---------------------------------------------------------------------------
# 4. Marketplace offer rate limit & size cap, client IP hardening, Dockerfile
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_marketplace_offer_rate_limit_and_size_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marketplace_routes.reset_rate_limiter()
    mail.set_test_sink(lambda _m: None)
    monkeypatch.setattr(local_desktop, "default_desktop_db_path", lambda: tmp_path / "factory.sqlite")

    try:
        app = create_app(local_mode=True)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Oversized body (> 16 KiB) rejected with 413
            big_payload = json.dumps({"name": "Big", "contact": "a@b.co", "hardware": "H100", "notes": "x" * 20_000})
            r_big = await client.post(
                "/api/marketplace/offer",
                content=big_payload,
                headers={"content-type": "application/json"},
            )
            assert r_big.status_code == 413

            # Per-IP rate limit: 5 offers succeed (1st counted by 413 above -> 4 more succeed, 6th returns 429)
            marketplace_routes.reset_rate_limiter()
            for i in range(marketplace_routes.OFFER_RATE_LIMIT):
                ok = await client.post(
                    "/api/marketplace/offer",
                    json={"name": f"Org {i}", "contact": f"o{i}@example.org", "hardware": "8x H100", "gpus": 8},
                )
                assert ok.status_code == 200
            limited = await client.post(
                "/api/marketplace/offer",
                json={"name": "Org X", "contact": "ox@example.org", "hardware": "8x H100", "gpus": 8},
            )
            assert limited.status_code == 429
    finally:
        marketplace_routes.reset_rate_limiter()
        mail.set_test_sink(None)


def test_client_ip_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    def _req(host: str, headers: dict[str, str]) -> Any:
        return SimpleNamespace(client=SimpleNamespace(host=host), headers=headers)

    monkeypatch.delenv("NOTHINGUP_TRUST_PROXY_HOPS", raising=False)
    r = _req(
        "198.51.100.42",
        {"cf-connecting-ip": "1.1.1.1", "x-forwarded-for": "2.2.2.2, 3.3.3.3"},
    )
    assert deps.client_ip(r) == "198.51.100.42"
    assert auth_routes._client_ip(r) == "198.51.100.42"

    # With 1 trusted proxy hop, take rightmost XFF entry (never spoofed leftmost or CF header)
    monkeypatch.setenv("NOTHINGUP_TRUST_PROXY_HOPS", "1")
    assert deps.client_ip(r) == "3.3.3.3"
    assert auth_routes._client_ip(r) == "3.3.3.3"

    # With 2 trusted proxy hops, take second from right
    monkeypatch.setenv("NOTHINGUP_TRUST_PROXY_HOPS", "2")
    assert deps.client_ip(r) == "2.2.2.2"


def test_dockerfile_runs_as_non_root_user() -> None:
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    assert "adduser" in text
    assert "USER appuser" in text
