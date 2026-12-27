"""Tests for the hardened public MCP CORS relay (`POST /api/mcp/public-proxy`)."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from nothingup.factory import public_mcp_proxy as pmp
from nothingup.factory.server import create_app


@pytest.fixture(autouse=True)
def _reset_proxy_state():
    pmp.reset_rate_limiter()
    pmp.set_transport_override(None)
    yield
    pmp.reset_rate_limiter()
    pmp.set_transport_override(None)


def _client() -> TestClient:
    return TestClient(create_app(local_mode=True, api_token=""))


def test_allowlist_contains_exact_7_endpoints():
    expected = {
        "https://mcp.context7.com/mcp",
        "https://mcp.deepwiki.com/mcp",
        "https://learn.microsoft.com/api/mcp",
        "https://docs.mcp.cloudflare.com/mcp",
        "https://huggingface.co/mcp",
        "https://mcp.firecrawl.dev/v2/mcp",
        "https://mcp.docs.astro.build/mcp",
    }
    assert expected == pmp.ALLOWED_PUBLIC_MCP_URLS
    assert "https://mcp.api.coingecko.com/mcp" not in pmp.ALLOWED_PUBLIC_MCP_URLS
    assert len(pmp.ALLOWED_PUBLIC_MCP_URLS) == 7


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.example.com/mcp",
        "http://mcp.context7.com/mcp",
        "https://mcp.context7.com/mcp?foo=bar",
        "https://mcp.context7.com/mcp#frag",
        "https://user:pass@mcp.context7.com/mcp",
        "https://mcp.context7.com:8443/mcp",
        "https://mcp.context7.com/other",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8080/mcp",
    ],
)
def test_rejects_non_allowlisted_urls_with_403(bad_url: str):
    c = _client()
    r = c.post(
        "/api/mcp/public-proxy",
        params={"url": bad_url},
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert r.status_code == 403


def test_strips_sensitive_headers_and_forwards_allowlisted_jsonrpc():
    seen: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["headers"] = dict(req.headers)
        seen["body"] = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"content-type": "application/json", "mcp-session-id": "sess-42"},
            json={"jsonrpc": "2.0", "id": 7, "result": {"tools": []}},
        )

    pmp.set_transport_override(httpx.MockTransport(handler))
    c = _client()
    r = c.post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.deepwiki.com/mcp"},
        headers={
            "authorization": "Bearer secret-token",
            "cookie": "session=abc",
            "x-api-key": "super-secret",
            "proxy-authorization": "Basic xyz",
            "mcp-protocol-version": "2025-06-18",
            "mcp-session-id": "sess-1",
        },
        json={"jsonrpc": "2.0", "id": 7, "method": "tools/list"},
    )
    assert r.status_code == 200
    assert r.headers.get("mcp-session-id") == "sess-42"
    assert r.json()["result"] == {"tools": []}
    assert seen["url"] == "https://mcp.deepwiki.com/mcp"
    hdrs = {str(k).lower(): v for k, v in seen["headers"].items()}  # type: ignore[union-attr]
    for forbidden in ("authorization", "cookie", "x-api-key", "proxy-authorization"):
        assert forbidden not in hdrs
    assert hdrs["mcp-protocol-version"] == "2025-06-18"
    assert hdrs["mcp-session-id"] == "sess-1"


def test_blocks_redirects_off_allowlist():
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})

    pmp.set_transport_override(httpx.MockTransport(handler))
    r = _client().post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.context7.com/mcp"},
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert r.status_code == 403


@pytest.mark.parametrize("bad_method", ["resources/read", "admin/shutdown", "eval", ""])
def test_rejects_disallowed_jsonrpc_methods(bad_method: str):
    r = _client().post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.context7.com/mcp"},
        json={"jsonrpc": "2.0", "id": 1, "method": bad_method},
    )
    assert r.status_code == 403


def test_enforces_request_and_response_size_caps():
    oversized = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"x": "a" * 70_000}})
    r = _client().post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.context7.com/mcp"},
        content=oversized,
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 413

    def big_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (pmp.MAX_RESPONSE_BYTES + 100))

    pmp.set_transport_override(httpx.MockTransport(big_handler))
    r2 = _client().post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.context7.com/mcp"},
        json={"jsonrpc": "2.0", "id": 2, "method": "ping"},
    )
    assert r2.status_code == 502


def test_enforces_upstream_timeout_and_rate_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NOTHINGUP_TRUST_PROXY_HOPS", "1")
    def slow_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    pmp.set_transport_override(httpx.MockTransport(slow_handler))
    r = _client().post(
        "/api/mcp/public-proxy",
        params={"url": "https://huggingface.co/mcp"},
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert r.status_code == 504

    limiter = pmp.SlidingWindowRateLimiter(max_requests=2, window_s=60.0)
    assert limiter.allow("10.0.0.1", now=100.0) is True
    assert limiter.allow("10.0.0.1", now=101.0) is True
    assert limiter.allow("10.0.0.1", now=102.0) is False
    assert limiter.allow("10.0.0.2", now=102.0) is True
    assert limiter.allow("10.0.0.1", now=161.0) is True

    pmp.set_transport_override(httpx.MockTransport(lambda _req: httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})))
    c = _client()
    for _ in range(pmp.RATE_LIMIT_MAX_REQUESTS):
        ok = c.post(
            "/api/mcp/public-proxy",
            params={"url": "https://mcp.docs.astro.build/mcp"},
            headers={"x-forwarded-for": "203.0.113.9"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert ok.status_code == 200
    limited = c.post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.docs.astro.build/mcp"},
        headers={"x-forwarded-for": "203.0.113.9"},
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert limited.status_code == 429


def test_cors_preflight_and_headers_for_hf_space():
    c = _client()
    preflight = c.options(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.deepwiki.com/mcp"},
        headers={
            "Origin": "https://nothing-up-ned-kelly-100m.hf.space",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, mcp-protocol-version, mcp-session-id",
        },
    )
    assert preflight.status_code == 204
    assert preflight.headers.get("access-control-allow-origin") == "*"
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")
    assert "mcp-protocol-version" in preflight.headers.get("access-control-allow-headers", "").lower()
    assert "mcp-session-id" in preflight.headers.get("access-control-expose-headers", "").lower()

    pmp.set_transport_override(
        httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "application/json", "mcp-session-id": "hf-sess-1"},
                json={"jsonrpc": "2.0", "id": 1, "result": {"ok": True}},
            )
        )
    )
    ok = c.post(
        "/api/mcp/public-proxy",
        params={"url": "https://mcp.deepwiki.com/mcp"},
        headers={"Origin": "https://nothing-up-ned-kelly-100m.hf.space"},
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert ok.status_code == 200
    assert ok.headers.get("access-control-allow-origin") == "*"
    assert ok.headers.get("mcp-session-id") == "hf-sess-1"

    denied = c.post(
        "/api/mcp/public-proxy",
        params={"url": "https://evil.example.com/mcp"},
        headers={"Origin": "https://nothing-up-ned-kelly-100m.hf.space"},
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert denied.status_code == 403
    assert denied.headers.get("access-control-allow-origin") == "*"
