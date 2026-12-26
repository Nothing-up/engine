"""Unit tests for the first-party zero-auth cached `arxiv` MCP server (`/api/mcp/arxiv`)."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from nothingup.app.dash import auth
from nothingup.factory import mcp_arxiv as ma
from nothingup.factory import mcp_server_base as base
from nothingup.factory.server import create_app

_SAMPLE_SEARCH_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2412.06464v1</id>
    <updated>2024-12-10T00:00:00Z</updated>
    <published>2024-12-09T00:00:00Z</published>
    <title>Gated Delta Networks: Improving Mamba2 with Delta Rule</title>
    <summary>We propose Gated DeltaNet, combining gating with the delta update rule for fast linear attention with strong recall. """ + (b"Extra detail. " * 40) + b"""</summary>
    <author><name>Songlin Yang</name></author>
    <author><name>Jan Kautz</name></author>
    <author><name>Ali Hatamizadeh</name></author>
    <author><name>Fourth Author</name></author>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
    <category term="cs.AI"/>
    <category term="stat.ML"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2402.03300v3</id>
    <updated>2024-04-27T00:00:00Z</updated>
    <published>2024-02-05T00:00:00Z</published>
    <title>DeepSeekMath: Pushing the Limits of Mathematical Reasoning</title>
    <summary>Introduces Group Relative Policy Optimization (GRPO), a PPO variant without a critic model.</summary>
    <author><name>Zhihong Shao</name></author>
    <author><name>Peiyi Wang</name></author>
    <category term="cs.CL"/>
  </entry>
</feed>
"""

_SAMPLE_PAPER_FEED = (
    b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2412.06464v1</id>
    <updated>2024-12-10T12:00:00Z</updated>
    <published>2024-12-09T12:00:00Z</published>
    <title>Gated Delta Networks: Improving Mamba2 with Delta Rule</title>
    <summary>"""
    + (b"Linear attention with gated delta updates achieves strong associative recall. " * 40)
    + b"""</summary>
    <author><name>Songlin Yang</name></author>
    <author><name>Jan Kautz</name></author>
    <author><name>Ali Hatamizadeh</name></author>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
  </entry>
</feed>
"""
)


@pytest.fixture(autouse=True)
def _reset_arxiv_state():
    ma.clear_cache()
    ma.set_transport_override(None)
    ma.set_min_upstream_interval(0.0)
    ma.ARXIV_MCP_SERVER.reset_rate_limiter()
    yield
    ma.clear_cache()
    ma.set_transport_override(None)
    ma.set_min_upstream_interval(ma.DEFAULT_MIN_UPSTREAM_INTERVAL_S)
    ma.ARXIV_MCP_SERVER.reset_rate_limiter()


def _client() -> TestClient:
    return TestClient(create_app(local_mode=True, api_token=""))


def _rpc(client: TestClient, method: str, params: dict | None = None, *, req_id: int = 1, headers: dict | None = None):
    payload: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    return client.post("/api/mcp/arxiv", json=payload, headers=headers or {})


def test_public_auth_allowlist_and_cors_preflight():
    assert "/api/mcp/arxiv" in auth.PUBLIC_POST
    assert auth.needs_login("POST", "/api/mcp/arxiv") is False

    c = _client()
    r = c.options(
        "/api/mcp/arxiv",
        headers={
            "Origin": "https://huggingface.co",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, mcp-protocol-version",
        },
    )
    assert r.status_code == 204
    assert r.headers.get("access-control-allow-origin") == "*"
    assert "POST" in r.headers.get("access-control-allow-methods", "")


def test_initialize_and_tools_list_schema_budget():
    c = _client()
    r_init = _rpc(c, "initialize", {"protocolVersion": "2025-06-18"})
    assert r_init.status_code == 200
    assert r_init.json()["result"]["serverInfo"]["name"] == "arxiv"
    assert r_init.json()["result"]["protocolVersion"] == "2025-06-18"

    r_list = _rpc(c, "tools/list")
    assert r_list.status_code == 200
    tools = r_list.json()["result"]["tools"]
    assert [t["name"] for t in tools] == ["search_papers", "get_paper"]
    assert tools[0]["inputSchema"] == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    for t in tools:
        assert t["annotations"]["readOnlyHint"] is True
        assert t["annotations"]["destructiveHint"] is False
    llm_tools = [{"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]} for t in tools]
    schema_json = json.dumps(llm_tools, separators=(",", ":"))
    approx_tokens = len(schema_json) / 4.0
    assert approx_tokens <= 120, f"tools/list schema too large: {len(schema_json)} chars (~{approx_tokens:.1f} tok)"


def test_search_papers_parses_atom_and_caches_results():
    calls = 0
    seen_params: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_params.append(dict(req.url.params))
        return httpx.Response(200, content=_SAMPLE_SEARCH_FEED, headers={"content-type": "application/atom+xml"})

    ma.set_transport_override(httpx.MockTransport(handler))
    c = _client()

    r1 = _rpc(c, "tools/call", {"name": "search_papers", "arguments": {"query": "Gated DeltaNet", "category": "cs.CL", "limit": 5}})
    assert r1.status_code == 200
    res1 = r1.json()["result"]
    assert res1["isError"] is False
    text1 = res1["content"][0]["text"]
    assert len(text1) <= 1800
    data1 = json.loads(text1)
    assert len(data1["papers"]) == 2
    first = data1["papers"][0]
    assert first["id"] == "2412.06464v1"
    assert first["authors"] == "Songlin Yang, Jan Kautz, Ali Hatamizadeh et al."
    assert first["published"] == "2024-12-09"
    assert len(first["categories"]) == 3
    assert len(first["summary"]) <= 280
    assert first["url"] == "https://arxiv.org/abs/2412.06464v1"
    assert first["pdf_url"] == "https://arxiv.org/pdf/2412.06464v1"
    assert first["ar5iv_url"] == "https://ar5iv.labs.arxiv.org/html/2412.06464v1"
    assert "cat:cs.CL" in seen_params[0]["search_query"]

    # Second identical query hits the 15-min TTL cache (no second upstream call).
    r2 = _rpc(c, "tools/call", {"name": "search_papers", "arguments": {"query": "Gated DeltaNet", "category": "cs.CL", "limit": 5}})
    assert r2.status_code == 200
    assert calls == 1


def test_get_paper_validates_id_caps_abstract_and_caches():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert req.url.params.get("id_list") == "2412.06464"
        return httpx.Response(200, content=_SAMPLE_PAPER_FEED, headers={"content-type": "application/atom+xml"})

    ma.set_transport_override(httpx.MockTransport(handler))
    c = _client()

    # Invalid IDs rejected before calling upstream
    for bad in ("not-an-id", "../../etc/passwd", "2412.12", ""):
        rb = _rpc(c, "tools/call", {"name": "get_paper", "arguments": {"arxiv_id": bad}})
        assert rb.json()["result"]["isError"] is True
    assert calls == 0

    # Valid modern ID (with optional arXiv: prefix)
    r1 = _rpc(c, "tools/call", {"name": "get_paper", "arguments": {"arxiv_id": "arXiv:2412.06464"}})
    assert r1.status_code == 200
    res1 = r1.json()["result"]
    assert res1["isError"] is False
    text1 = res1["content"][0]["text"]
    assert len(text1) <= 1800
    data1 = json.loads(text1)
    assert data1["id"] == "2412.06464v1"
    assert len(data1["abstract"]) <= 1400
    assert data1["pdf_url"] == "https://arxiv.org/pdf/2412.06464v1"
    assert data1["ar5iv_url"] == "https://ar5iv.labs.arxiv.org/html/2412.06464v1"
    assert calls == 1

    # Cache hit
    r2 = _rpc(c, "tools/call", {"name": "get_paper", "arguments": {"arxiv_id": "2412.06464"}})
    assert r2.status_code == 200
    assert calls == 1


def test_normalize_legacy_arxiv_id():
    assert ma.normalize_arxiv_id("cs/0601001") == "cs/0601001"
    assert ma.normalize_arxiv_id("hep-th/9901001v2") == "hep-th/9901001v2"
    assert ma.normalize_arxiv_id("2503.07536v1") == "2503.07536v1"


def test_handles_unsafe_xml_and_upstream_timeout():
    def xxe_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'<!DOCTYPE foo [<!ENTITY xxe "boom">]><feed/>')

    ma.set_transport_override(httpx.MockTransport(xxe_handler))
    c = _client()
    r_xxe = _rpc(c, "tools/call", {"name": "search_papers", "arguments": {"query": "xxe"}})
    assert r_xxe.json()["result"]["isError"] is True
    assert "unsafe XML" in r_xxe.json()["result"]["content"][0]["text"]

    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    ma.set_transport_override(httpx.MockTransport(timeout_handler))
    r_to = _rpc(c, "tools/call", {"name": "search_papers", "arguments": {"query": "timeout test"}})
    assert r_to.json()["result"]["isError"] is True
    assert "timed out" in r_to.json()["result"]["content"][0]["text"]


def test_enforces_request_cap_and_caps_multi_paper_output():
    oversized = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "pad": "a" * (base.MAX_REQUEST_BYTES + 5)})
    c = _client()
    r = c.post("/api/mcp/arxiv", content=oversized, headers={"content-type": "application/json"})
    assert r.status_code == 413

    many_entries = "".join(
        f"""
        <entry>
          <id>http://arxiv.org/abs/2501.{i:05d}v1</id>
          <published>2025-01-01T00:00:00Z</published>
          <title>Paper Number {i}: A Very Long Title About Scaling Laws and Tool Calling Models</title>
          <summary>{'Detailed abstract text about transformer and linear attention architectures. ' * 8}</summary>
          <author><name>Author One</name></author>
          <author><name>Author Two</name></author>
          <category term="cs.LG"/>
        </entry>"""
        for i in range(8)
    )
    feed = f'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">{many_entries}</feed>'.encode()
    ma.set_transport_override(httpx.MockTransport(lambda _req: httpx.Response(200, content=feed)))

    r2 = _rpc(c, "tools/call", {"name": "search_papers", "arguments": {"query": "scaling", "limit": 8}})
    assert r2.status_code == 200
    text = r2.json()["result"]["content"][0]["text"]
    assert len(text) <= 1800
    parsed = json.loads(text)
    assert 1 <= len(parsed["papers"]) <= 5
    for p in parsed["papers"]:
        assert p["url"].startswith("https://arxiv.org/abs/")
        assert p["pdf_url"].startswith("https://arxiv.org/pdf/")
        assert p["ar5iv_url"].startswith("https://ar5iv.labs.arxiv.org/html/")

    # Default limit when omitted is 3, strictly <= 1800 chars with pdf_url + ar5iv_url
    seen_max_results: list[str] = []

    def tracking_handler(req: httpx.Request) -> httpx.Response:
        seen_max_results.append(req.url.params.get("max_results", ""))
        return httpx.Response(200, content=feed)

    ma.clear_cache()
    ma.set_transport_override(httpx.MockTransport(tracking_handler))
    r3 = _rpc(c, "tools/call", {"name": "search_papers", "arguments": {"query": "gated deltanet"}})
    assert r3.status_code == 200
    assert seen_max_results == ["3"]
    text3 = r3.json()["result"]["content"][0]["text"]
    assert len(text3) <= 1800
    parsed3 = json.loads(text3)
    assert len(parsed3["papers"]) == 3
    for p in parsed3["papers"]:
        assert p["pdf_url"].startswith("https://arxiv.org/pdf/")
        assert p["ar5iv_url"].startswith("https://ar5iv.labs.arxiv.org/html/")
