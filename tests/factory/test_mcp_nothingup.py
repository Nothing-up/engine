"""Unit tests for the first-party zero-auth `nothingup` MCP server (`/api/mcp/nothingup`)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from nothingup.app.dash import auth
from nothingup.factory import mcp_nothingup as mn
from nothingup.factory import mcp_server_base as base
from nothingup.factory.server import create_app


@pytest.fixture(autouse=True)
def _reset_state():
    mn.NOTHINGUP_MCP_SERVER.reset_rate_limiter()
    yield
    mn.NOTHINGUP_MCP_SERVER.reset_rate_limiter()


def _client(*, local_mode: bool = True) -> TestClient:
    return TestClient(create_app(local_mode=local_mode, api_token=""))


def _rpc(client: TestClient, method: str, params: dict | None = None, *, req_id: int = 1, headers: dict | None = None):
    payload: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    return client.post("/api/mcp/nothingup", json=payload, headers=headers or {})


def test_public_auth_allowlist_and_cors_preflight():
    assert "/api/mcp/nothingup" in auth.PUBLIC_POST
    assert auth.needs_login("POST", "/api/mcp/nothingup") is False

    c = _client(local_mode=True)
    r = c.options(
        "/api/mcp/nothingup",
        headers={
            "Origin": "https://nothing-up-ned-kelly-100m.hf.space",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, mcp-protocol-version",
        },
    )
    assert r.status_code == 204
    assert r.headers.get("access-control-allow-origin") == "*"
    assert "POST" in r.headers.get("access-control-allow-methods", "")
    assert "mcp-protocol-version" in r.headers.get("access-control-allow-headers", "").lower()
    assert "mcp-session-id" in r.headers.get("access-control-expose-headers", "").lower()


def test_initialize_ping_and_notification():
    c = _client()
    r = _rpc(c, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test"}})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"
    assert r.headers.get("mcp-protocol-version") == "2025-06-18"
    res = r.json()["result"]
    assert res["protocolVersion"] == "2025-06-18"
    assert res["serverInfo"]["name"] == "nothingup"

    rp = _rpc(c, "ping")
    assert rp.status_code == 200
    assert rp.json()["result"] == {}

    rn = c.post("/api/mcp/nothingup", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert rn.status_code == 202
    assert rn.headers.get("access-control-allow-origin") == "*"


def test_tools_list_compact_schema_budget():
    c = _client()
    r = _rpc(c, "tools/list")
    assert r.status_code == 200
    tools = r.json()["result"]["tools"]
    assert [t["name"] for t in tools] == ["search_models", "compare_models", "flagship_info"]
    by_name = {t["name"]: t for t in tools}
    assert by_name["search_models"]["inputSchema"] == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    assert by_name["flagship_info"]["inputSchema"]["required"] == ["topic"]
    assert by_name["flagship_info"]["inputSchema"]["properties"]["topic"]["enum"] == [
        "specs",
        "benchmarks",
        "bouts",
        "cost",
        "architecture",
    ]
    for t in tools:
        assert t["annotations"]["readOnlyHint"] is True
        assert t["annotations"]["destructiveHint"] is False

    # Measure the LLM-facing <tools> block (name + description + inputSchema; annotations stay client-side)
    llm_tools = [{"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]} for t in tools]
    schema_json = json.dumps(llm_tools, separators=(",", ":"))
    approx_tokens = len(schema_json) / 4.0
    assert approx_tokens <= 170, f"tools/list schema too large: {len(schema_json)} chars (~{approx_tokens:.1f} tok)"


def test_search_models_filters_and_caps_response():
    c = _client()
    r = _rpc(c, "tools/call", {"name": "search_models", "arguments": {"query": "ned", "limit": 5}})
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["isError"] is False
    text = res["content"][0]["text"]
    assert len(text) <= 1800
    data = json.loads(text)
    assert data["models"][0]["name"] == "Ned Kelly 100M"
    assert data["models"][0]["params_m"] == 103.1
    assert "livemcpbench" in data["models"][0]["scores"]

    # max_params_m filters out heavier models
    r_small = _rpc(
        c,
        "tools/call",
        {"name": "search_models", "arguments": {"query": "falcon", "max_params_m": 120, "limit": 5}},
    )
    small_models = json.loads(r_small.json()["result"]["content"][0]["text"])["models"]
    assert any("Falcon-H1-Tiny-90M" in m["name"] for m in small_models)
    assert all((m["params_m"] or 0) <= 120 for m in small_models)

    r_none = _rpc(
        c,
        "tools/call",
        {"name": "search_models", "arguments": {"query": "granite", "max_params_m": 150}},
    )
    assert json.loads(r_none.json()["result"]["content"][0]["text"])["models"] == []


@pytest.mark.parametrize(
    ("query", "expected_cap"),
    [
        ("small models under 400M parameters", 400.0),
        ("top compact llms < 200m", 200.0),
        ("models below 500M", 500.0),
        ("sub-400M leaderboard", 400.0),
        ("best tiny models <= 1B", 1000.0),
        ("list models <= 350m", 350.0),
        ("best reasoning models under 400M", 400.0),
    ],
)
def test_search_models_natural_language_size_filters(query: str, expected_cap: float):
    c = _client()
    r = _rpc(c, "tools/call", {"name": "search_models", "arguments": {"query": query}})
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["isError"] is False
    text = res["content"][0]["text"]
    assert len(text) <= 1800
    models = json.loads(text)["models"]
    assert len(models) >= 1
    assert len(models) <= 5
    assert all((m["params_m"] or 0) <= expected_cap for m in models)
    assert models[0]["name"] == "Ned Kelly 100M"
    # Verify descending LiveMCPBench tie-broken by When2Call ordering
    ranks = [
        (float(m["scores"].get("livemcpbench") or 0.0), float(m["scores"].get("when2call") or 0.0))
        for m in models
    ]
    assert ranks == sorted(ranks, reverse=True)


def test_search_models_filler_only_and_multi_token_scoring():
    c = _client()
    r_all = _rpc(c, "tools/call", {"name": "search_models", "arguments": {"query": "top small models leaderboard"}})
    all_models = json.loads(r_all.json()["result"]["content"][0]["text"])["models"]
    assert len(all_models) == 5
    assert all_models[0]["name"] == "Ned Kelly 100M"

    r_pair = _rpc(c, "tools/call", {"name": "search_models", "arguments": {"query": "IBM Granite Liquid LFM2"}})
    pair_models = json.loads(r_pair.json()["result"]["content"][0]["text"])["models"]
    names = [m["name"] for m in pair_models[:2]]
    assert "IBM Granite-4.0-350M" in names
    assert "Liquid AI LFM2.5-350M" in names


@pytest.mark.parametrize(
    ("alias", "expected_name"),
    [
        ("IBM Granite", "IBM Granite-4.0-350M"),
        ("Granite", "IBM Granite-4.0-350M"),
        ("Liquid LFM2", "Liquid AI LFM2.5-350M"),
        ("LFM2.5", "Liquid AI LFM2.5-350M"),
        ("MobileLLM", "Meta MobileLLM-R1-360M"),
        ("SmolLM2", "Hugging Face SmolLM2-135M"),
        ("Gemma", "Google FunctionGemma-270M"),
        ("Ned Kelly", "Ned Kelly 100M"),
    ],
)
def test_resolve_model_natural_aliases(alias: str, expected_name: str):
    models = mn._load_models()
    resolved = mn._resolve_model(models, alias)
    assert resolved is not None
    assert resolved["name"] == expected_name


def test_resolve_model_punctuation_and_qwen3_aliases():
    catalog = [
        {"key": "qwen/qwen3-0.6b", "name": "Qwen3-0.6B", "lab": "Qwen", "params_m": 600.0, "aliases": ["qwen3", "qwen3-0.6b"], "scores": {"livemcpbench": 0.2}},
        {"key": "aa/qwen35-4b", "name": "Qwen3.5 4B", "lab": "Alibaba", "params_m": 4660.0, "aliases": ["qwen35-4b"], "scores": {"bfcl_v4": 0.62}},
    ]
    assert mn._resolve_model(catalog, "Qwen3")["name"] == "Qwen3-0.6B"
    assert mn._resolve_model(catalog, "qwen 3 0.6b")["name"] == "Qwen3-0.6B"
    assert mn._resolve_model(catalog, "QWEN3_0.6B")["name"] == "Qwen3-0.6B"
    assert mn._resolve_model(catalog, "Qwen3-0.6B")["name"] == "Qwen3-0.6B"


def test_compare_models_with_harbour_bout_scorecard():
    c = _client()
    r = _rpc(
        c,
        "tools/call",
        {"name": "compare_models", "arguments": {"model_a": "Ned Kelly 100M", "model_b": "LFM2.5-350M"}},
    )
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["isError"] is False
    text = res["content"][0]["text"]
    assert len(text) <= 1800
    data = json.loads(text)
    assert data["bout"]["scorecard"] == "3W-0T-2L"
    assert data["bout"]["result"] == "WIN"
    benches = {row["bench"]: row for row in data["benchmarks"]}
    assert benches["LiveMCPBench"]["a"] == 36.8
    assert benches["LiveMCPBench"]["b"] == 20.0
    assert benches["BFCL"]["delta_pp"] < 0  # honest concession to LFM2.5-350M

    # Missing model returns clean MCP tool error
    r_err = _rpc(
        c,
        "tools/call",
        {"name": "compare_models", "arguments": {"model_a": "Ned Kelly 100M", "model_b": "NoSuchModel999"}},
    )
    assert r_err.json()["result"]["isError"] is True


@pytest.mark.parametrize("topic", ["specs", "benchmarks", "bouts", "cost", "architecture"])
def test_flagship_info_all_topics(topic: str):
    c = _client()
    r = _rpc(c, "tools/call", {"name": "flagship_info", "arguments": {"topic": topic}})
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["isError"] is False
    text = res["content"][0]["text"]
    assert len(text) <= 1800
    data = json.loads(text)
    if topic == "specs":
        assert data["params"] == 103093157
    elif topic == "bouts":
        assert len(data["bouts"]) == 9
    elif topic == "benchmarks":
        assert data["lanterns"] == {"passed": 5, "total": 10}
    elif topic == "cost":
        assert data["direct_gpu_usd"] == 131.68
    elif topic == "architecture":
        assert data["layers"] == 25


def test_flagship_info_invalid_topic_and_rpc_validation():
    c = _client()
    r_bad_topic = _rpc(c, "tools/call", {"name": "flagship_info", "arguments": {"topic": "secret"}})
    assert r_bad_topic.json()["result"]["isError"] is True

    r_bad_method = _rpc(c, "resources/read")
    assert r_bad_method.status_code == 200
    assert r_bad_method.json()["error"]["code"] == -32601

    r_bad_tool = _rpc(c, "tools/call", {"name": "drop_tables", "arguments": {}})
    assert r_bad_tool.json()["error"]["code"] == -32602

    r_bad_ver = c.post("/api/mcp/nothingup", json={"jsonrpc": "1.0", "id": 1, "method": "ping"})
    assert r_bad_ver.status_code == 400

    oversized = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "pad": "x" * (base.MAX_REQUEST_BYTES + 10)})
    r_big = c.post("/api/mcp/nothingup", content=oversized, headers={"content-type": "application/json"})
    assert r_big.status_code == 413


def test_cloud_mode_merges_live_pg_loader_and_enforces_rate_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NOTHINGUP_PG", "postgresql://unused-mocked")
    monkeypatch.setenv("NOTHINGUP_TRUST_PROXY_HOPS", "1")
    fake_lb = {
        "models": [{"model_key": "acme/mini-50m", "name": "Acme Mini 50M", "org": "Acme", "params_m": 50.0}],
        "scores": [
            {"model_key": "acme/mini-50m", "benchmark_key": "livemcpbench", "value": 0.41, "n": 95},
        ],
    }
    with patch("nothingup.factory.public_routes._cached", return_value=fake_lb):
        c = _client(local_mode=False)
        r = _rpc(c, "tools/call", {"name": "search_models", "arguments": {"query": "acme"}})
        assert r.status_code == 200
        models = json.loads(r.json()["result"]["content"][0]["text"])["models"]
        assert models[0]["name"] == "Acme Mini 50M"
        assert models[0]["scores"]["livemcpbench"] == 0.41

    # Rate limit: 120 req/60s per IP
    mn.NOTHINGUP_MCP_SERVER.reset_rate_limiter()
    c_lim = _client(local_mode=True)
    for _ in range(base.DEFAULT_RATE_LIMIT_REQUESTS):
        ok = _rpc(c_lim, "ping", headers={"x-forwarded-for": "198.51.100.7"})
        assert ok.status_code == 200
    blocked = _rpc(c_lim, "ping", headers={"x-forwarded-for": "198.51.100.7"})
    assert blocked.status_code == 429
    assert blocked.headers.get("access-control-allow-origin") == "*"
