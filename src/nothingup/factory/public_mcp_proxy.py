"""Hardened public MCP CORS relay for the 7 verified open, no-login public MCP endpoints.

Strict security invariants:
- Exact allowlist matching scheme (`https`), host (no userinfo, no custom port), and exact path.
- Rejects any non-allowlisted URL or upstream redirect with HTTP 403 (zero SSRF).
- Strips sensitive inbound headers (`authorization`, `cookie`, `x-api-key`, `proxy-authorization`).
- Accepts only valid JSON-RPC 2.0 payloads whose `method` is in the read/session allowlist.
- Enforces 64 KiB request cap, 512 KiB response cap, 15s upstream timeout, and 60 req/60s per-IP rate limit.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

ALLOWED_PUBLIC_MCP_URLS: frozenset[str] = frozenset(
    {
        "https://mcp.context7.com/mcp",
        "https://mcp.deepwiki.com/mcp",
        "https://learn.microsoft.com/api/mcp",
        "https://docs.mcp.cloudflare.com/mcp",
        "https://huggingface.co/mcp",
        "https://mcp.firecrawl.dev/v2/mcp",
        "https://mcp.docs.astro.build/mcp",
    }
)

ALLOWED_JSONRPC_METHODS: frozenset[str] = frozenset(
    {
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
        "ping",
    }
)

STRIPPED_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "cookie",
        "x-api-key",
        "proxy-authorization",
    }
)

FORWARDED_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "accept",
        "content-type",
        "mcp-protocol-version",
        "mcp-session-id",
    }
)

FORWARDED_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "content-type",
        "mcp-session-id",
        "mcp-protocol-version",
    }
)

MAX_REQUEST_BYTES = 64 * 1024  # 64 KiB
MAX_RESPONSE_BYTES = 512 * 1024  # 512 KiB
UPSTREAM_TIMEOUT_S = 15.0
RATE_LIMIT_MAX_REQUESTS = 60
RATE_LIMIT_WINDOW_S = 60.0


class ProxyError(Exception):
    """Structured error mapped directly to an HTTP response."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class RelayResponse:
    status_code: int
    body: bytes
    headers: dict[str, str]


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter with bounded key capacity."""

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_MAX_REQUESTS,
        window_s: float = RATE_LIMIT_WINDOW_S,
        max_keys: int = 4096,
    ):
        self.max_requests = int(max_requests)
        self.window_s = float(window_s)
        self.max_keys = int(max_keys)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, *, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_s
        with self._lock:
            if key not in self._hits and len(self._hits) >= self.max_keys:
                expired = [k for k, d in self._hits.items() if not d or d[-1] <= cutoff]
                for k in expired:
                    self._hits.pop(k, None)
                if len(self._hits) >= self.max_keys:
                    for k in list(self._hits.keys())[: max(1, self.max_keys // 4)]:
                        self._hits.pop(k, None)
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(ts)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_DEFAULT_LIMITER = SlidingWindowRateLimiter()
_TRANSPORT_OVERRIDE: httpx.BaseTransport | None = None


def set_transport_override(transport: httpx.BaseTransport | None) -> None:
    """Inject an offline `httpx.BaseTransport` for deterministic tests."""
    global _TRANSPORT_OVERRIDE
    _TRANSPORT_OVERRIDE = transport


def reset_rate_limiter() -> None:
    """Reset the default per-IP rate limiter (used by tests)."""
    _DEFAULT_LIMITER.reset()


def validate_public_mcp_url(raw_url: str) -> str:
    """Return canonical URL only if it matches the exact 7-endpoint allowlist."""
    url = str(raw_url or "").strip()
    if not url:
        raise ProxyError(403, "target URL is required and must be on the public MCP allowlist")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.query != ""
        or parsed.fragment != ""
    ):
        raise ProxyError(403, f"URL is not permitted by the public MCP allowlist: {url}")
    canonical = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    if canonical not in ALLOWED_PUBLIC_MCP_URLS:
        raise ProxyError(403, f"URL is not on the public MCP allowlist: {canonical}")
    return canonical


def sanitize_outbound_headers(inbound_headers: dict[str, str] | Any) -> dict[str, str]:
    """Drop all sensitive auth/cookie headers and forward only safe MCP wire headers."""
    out: dict[str, str] = {}
    for k, v in dict(inbound_headers or {}).items():
        lk = str(k).strip().lower()
        if lk in STRIPPED_HEADERS:
            continue
        if lk in FORWARDED_REQUEST_HEADERS:
            out[lk] = str(v)
    out.setdefault("content-type", "application/json")
    out.setdefault("accept", "application/json, text/event-stream")
    return out


def validate_jsonrpc_body(raw_body: bytes) -> bytes:
    """Verify request size <= 64 KiB and valid JSON-RPC 2.0 payload with an allowlisted method."""
    if len(raw_body) > MAX_REQUEST_BYTES:
        raise ProxyError(413, f"request body exceeds {MAX_REQUEST_BYTES} bytes limit")
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProxyError(400, f"request body must be valid UTF-8 JSON-RPC 2.0: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProxyError(400, "JSON-RPC payload must be a single JSON object")
    if parsed.get("jsonrpc") != "2.0":
        raise ProxyError(400, "JSON-RPC payload must specify jsonrpc: '2.0'")
    method = parsed.get("method")
    if not isinstance(method, str) or method not in ALLOWED_JSONRPC_METHODS:
        raise ProxyError(403, f"JSON-RPC method is not permitted: {method!r}")
    return raw_body


def _read_capped_response(resp: httpx.Response, max_bytes: int = MAX_RESPONSE_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise ProxyError(502, f"upstream response exceeds {max_bytes} bytes limit")
        chunks.append(chunk)
    return b"".join(chunks)


def relay_public_mcp(
    *,
    target_url: str,
    raw_body: bytes,
    inbound_headers: dict[str, str],
    client_ip: str = "unknown",
    limiter: SlidingWindowRateLimiter | None = None,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = UPSTREAM_TIMEOUT_S,
) -> RelayResponse:
    """Validate and forward a single JSON-RPC 2.0 MCP call to an allowlisted public endpoint."""
    canonical = validate_public_mcp_url(target_url)
    active_limiter = limiter or _DEFAULT_LIMITER
    if not active_limiter.allow(client_ip):
        raise ProxyError(429, "rate limit exceeded (60 requests per 60 seconds)")

    body = validate_jsonrpc_body(raw_body)
    headers = sanitize_outbound_headers(inbound_headers)
    active_transport = transport if transport is not None else _TRANSPORT_OVERRIDE

    try:
        with httpx.Client(
            transport=active_transport,
            timeout=timeout_s,
            follow_redirects=False,
        ) as client:
            with client.stream("POST", canonical, content=body, headers=headers) as resp:
                if 300 <= resp.status_code < 400:
                    raise ProxyError(403, "upstream redirect refused by public MCP allowlist policy")
                data = _read_capped_response(resp, MAX_RESPONSE_BYTES)
                out_headers = {
                    k.lower(): v
                    for k, v in resp.headers.items()
                    if k.lower() in FORWARDED_RESPONSE_HEADERS
                }
                return RelayResponse(status_code=resp.status_code, body=data, headers=out_headers)
    except ProxyError:
        raise
    except httpx.TimeoutException as exc:
        raise ProxyError(504, f"upstream MCP endpoint timed out after {timeout_s:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise ProxyError(502, f"upstream MCP endpoint error: {exc}") from exc
