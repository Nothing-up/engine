"""Shared lightweight Streamable HTTP JSON-RPC 2.0 MCP server helper.

Used by Nothing Up's first-party zero-auth public MCP endpoints:
- `/api/mcp/nothingup` (leaderboard, Harbour Bouts, flagship specs)
- `/api/mcp/arxiv` (cached, 4K-context-safe arXiv Atom API wrapper)

Enforces:
- Protocol version `2025-06-18`
- 32 KiB inbound request cap (HTTP 413)
- Per-IP sliding-window rate limit (120 req / 60 s -> HTTP 429)
- Strict JSON-RPC 2.0 validation
- Hard character cap on tool responses (default 1,800 chars) for small-context models
- Open CORS headers so Hugging Face Spaces and browsers can call directly
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi.responses import Response

from nothingup.factory.public_mcp_proxy import SlidingWindowRateLimiter

PROTOCOL_VERSION = "2025-06-18"
MAX_REQUEST_BYTES = 32 * 1024  # 32 KiB
DEFAULT_RATE_LIMIT_REQUESTS = 120
DEFAULT_RATE_LIMIT_WINDOW_S = 60.0
DEFAULT_MAX_RESPONSE_CHARS = 1800

PUBLIC_MCP_SERVER_PATHS: frozenset[str] = frozenset(
    {
        "/api/mcp/nothingup",
        "/api/mcp/arxiv",
        "/api/mcp/public-proxy",
    }
)

CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "content-type, accept, mcp-protocol-version, mcp-session-id",
    "Access-Control-Expose-Headers": "mcp-session-id, mcp-protocol-version",
}

SUPPORTED_METHODS: frozenset[str] = frozenset(
    {
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
        "ping",
    }
)


@dataclass(frozen=True)
class McpToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]

    def to_schema_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
        }


class McpToolError(Exception):
    """Raised by a tool handler to return a structured MCP `isError: true` result."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _response_headers() -> dict[str, str]:
    return {
        **CORS_HEADERS,
        "mcp-protocol-version": PROTOCOL_VERSION,
    }


def _json_response(status_code: int, payload: dict[str, Any]) -> Response:
    return Response(
        content=json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        status_code=status_code,
        media_type="application/json",
        headers=_response_headers(),
    )


def _rpc_error(req_id: Any, code: int, message: str, *, status_code: int = 200) -> Response:
    return _json_response(
        status_code,
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        },
    )


def cap_tool_output(value: Any, max_chars: int = DEFAULT_MAX_RESPONSE_CHARS) -> str:
    """Serialize a tool result compactly and guarantee length <= `max_chars`."""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text

    # If the payload is a JSON list, drop trailing items cleanly until it fits.
    if isinstance(value, list) and len(value) > 1:
        trimmed = list(value)
        while len(trimmed) > 1:
            trimmed.pop()
            candidate = json.dumps(trimmed, separators=(",", ":"), ensure_ascii=False, default=str)
            if len(candidate) <= max_chars:
                return candidate

    # If the payload is a JSON dict containing a list field (e.g. `papers`, `models`), trim it.
    if isinstance(value, dict):
        for list_key in ("papers", "models", "results", "bouts", "benchmarks", "items"):
            items = value.get(list_key)
            if isinstance(items, list) and len(items) > 1:
                trimmed_dict = dict(value)
                trimmed_list = list(items)
                while len(trimmed_list) > 0:
                    trimmed_list.pop()
                    trimmed_dict[list_key] = trimmed_list
                    trimmed_dict["truncated"] = True
                    candidate = json.dumps(trimmed_dict, separators=(",", ":"), ensure_ascii=False, default=str)
                    if len(candidate) <= max_chars:
                        return candidate

    suffix = "..."
    cut = max(0, max_chars - len(suffix))
    return text[:cut] + suffix


class McpServer:
    """Stateless Streamable HTTP MCP JSON-RPC 2.0 dispatcher."""

    def __init__(
        self,
        *,
        name: str,
        version: str,
        tools: list[McpToolSpec],
        max_response_chars: int = DEFAULT_MAX_RESPONSE_CHARS,
        rate_limit_requests: int = DEFAULT_RATE_LIMIT_REQUESTS,
        rate_limit_window_s: float = DEFAULT_RATE_LIMIT_WINDOW_S,
    ):
        self.name = name
        self.version = version
        self.tools = list(tools)
        self._tool_map: dict[str, McpToolSpec] = {t.name: t for t in self.tools}
        self.max_response_chars = max_response_chars
        self.limiter = SlidingWindowRateLimiter(
            max_requests=rate_limit_requests,
            window_s=rate_limit_window_s,
        )

    def reset_rate_limiter(self) -> None:
        self.limiter.reset()

    def tools_list_payload(self) -> list[dict[str, Any]]:
        return [t.to_schema_dict() for t in self.tools]

    def handle_options(self) -> Response:
        return Response(status_code=204, headers=_response_headers())

    def handle_post(self, raw_body: bytes, *, client_ip: str = "unknown") -> Response:
        if len(raw_body) > MAX_REQUEST_BYTES:
            return _rpc_error(
                None,
                -32600,
                f"request body exceeds {MAX_REQUEST_BYTES} bytes limit",
                status_code=413,
            )
        if not self.limiter.allow(client_ip):
            return _rpc_error(
                None,
                -32000,
                f"rate limit exceeded ({self.limiter.max_requests} requests per {int(self.limiter.window_s)}s)",
                status_code=429,
            )

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _rpc_error(None, -32700, f"invalid JSON: {exc}", status_code=400)

        if not isinstance(payload, dict):
            return _rpc_error(None, -32600, "JSON-RPC payload must be a single object", status_code=400)
        if payload.get("jsonrpc") != "2.0":
            return _rpc_error(payload.get("id"), -32600, "jsonrpc must be '2.0'", status_code=400)

        method = payload.get("method")
        if not isinstance(method, str) or not method:
            return _rpc_error(payload.get("id"), -32600, "method must be a non-empty string", status_code=400)

        req_id = payload.get("id")
        is_notification = "id" not in payload
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "params must be an object", status_code=400)

        if method == "notifications/initialized":
            return Response(status_code=202, headers=_response_headers())

        if method not in SUPPORTED_METHODS:
            if is_notification:
                return Response(status_code=202, headers=_response_headers())
            return _rpc_error(req_id, -32601, f"method not found: {method}", status_code=200)

        if method == "ping":
            return _json_response(200, {"jsonrpc": "2.0", "id": req_id, "result": {}})

        if method == "initialize":
            return _json_response(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": self.name,
                            "version": self.version,
                        },
                    },
                },
            )

        if method == "tools/list":
            return _json_response(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.tools_list_payload()},
                },
            )

        # method == "tools/call"
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _rpc_error(req_id, -32602, "tools/call requires string params.name", status_code=200)
        tool = self._tool_map.get(tool_name)
        if tool is None:
            return _rpc_error(req_id, -32602, f"unknown tool: {tool_name}", status_code=200)
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _rpc_error(req_id, -32602, "tools/call params.arguments must be an object", status_code=200)

        try:
            raw_result = tool.handler(arguments)
            text = cap_tool_output(raw_result, self.max_response_chars)
            return _json_response(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text}],
                        "isError": False,
                    },
                },
            )
        except McpToolError as exc:
            text = cap_tool_output({"error": exc.message}, self.max_response_chars)
            return _json_response(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text}],
                        "isError": True,
                    },
                },
            )
        except Exception as exc:  # noqa: BLE001
            text = cap_tool_output({"error": f"tool execution failed: {exc}"}, self.max_response_chars)
            return _json_response(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text}],
                        "isError": True,
                    },
                },
            )
