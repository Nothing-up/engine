"""Shared FastAPI authentication and authorization dependencies for `nothingup.factory` routers.

Single source of truth for resolving cookie sessions or `Bearer nu_...` API keys, replacing
5 duplicated `_caller` / `_is_operator` / `_require_auth` implementations across factory routers.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse


def json_response(
    status_code: int,
    payload: Any,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Return a JSON response that replaces NaN/Inf floats with safe JSON values."""
    from nothingup.app.dash.routes._router import FiniteJSONResponse

    return FiniteJSONResponse(content=payload, status_code=status_code, headers=headers)


async def parse_json_obj(
    request: Request,
    *,
    max_bytes: int = 65_536,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Stream and parse a bounded JSON object body, returning `(obj, None)` or `(None, error_response)`."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            return None, json_response(413, {"error": f"request body exceeds {max_bytes} bytes"})
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        got = json.loads(raw or b"{}")
    except ValueError as exc:
        return None, json_response(400, {"error": str(exc)})
    if not isinstance(got, dict):
        return None, json_response(400, {"error": "the body must be a JSON object"})
    return got, None


def openapi_request_body(model: type[Any], *, required: bool = True) -> dict[str, Any]:
    """Build FastAPI `openapi_extra` metadata exposing a Pydantic request model without auto-422 parsing."""
    return {
        "requestBody": {
            "required": required,
            "content": {
                "application/json": {
                    "schema": model.model_json_schema(),
                }
            },
        }
    }


def client_ip(request: Request) -> str:
    """Resolve client IP without trusting spoofable leftmost `X-Forwarded-For` or `CF-Connecting-IP` headers.

    When behind trusted reverse proxies, set `NOTHINGUP_TRUST_PROXY_HOPS` to the number of proxy hops appended
    to `X-Forwarded-For` (selecting the rightmost untrusted hop). Defaults to `request.client.host` directly.
    """
    raw_hops = os.environ.get("NOTHINGUP_TRUST_PROXY_HOPS", "0").strip()
    try:
        hops = max(0, int(raw_hops or "0"))
    except ValueError:
        hops = 0
    if hops > 0:
        xff = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            return parts[-hops] if len(parts) >= hops else parts[0]
    return request.client.host if request.client and request.client.host else ""


def resolve_caller(request: Request, *, local_mode: bool) -> str | None:
    """Resolve authenticated username from session cookie or `Bearer nu_...` API key."""
    if local_mode:
        return "local"
    from nothingup.app.dash import auth
    from nothingup.viable import api_keys

    who = auth.request_user(request.headers.get("cookie"))
    if who:
        return who
    authorization = request.headers.get("authorization")
    if api_keys.extract_bearer_api_key(authorization):
        try:
            info = auth.request_api_key_user(authorization, request.method, request.url.path)
            return info["username"] if info else None
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
    return None


def is_operator(caller: str | None, *, local_mode: bool) -> bool:
    """Return True if `caller` has operator privileges (always True in local standalone mode)."""
    if local_mode:
        return True
    if not caller:
        return False
    from nothingup.app.dash import auth

    return bool(auth.is_operator(caller))


def require_auth(
    request: Request,
    *,
    local_mode: bool,
    detail: str = "Authentication required (cookie or nu_live_ bearer API key).",
) -> str:
    """Require an authenticated caller or raise HTTP 401."""
    who = resolve_caller(request, local_mode=local_mode)
    if not who:
        raise HTTPException(status_code=401, detail=detail)
    return who


def require_operator(request: Request, *, local_mode: bool) -> str:
    """Require an authenticated operator caller or raise HTTP 401/403."""
    who = require_auth(request, local_mode=local_mode, detail="Authentication required.")
    if not is_operator(who, local_mode=local_mode):
        raise HTTPException(status_code=403, detail="Operator access required.")
    return who


def resolve_caller_dep(*, local_mode: bool) -> Callable[[Request], str | None]:
    """FastAPI dependency factory resolving the authenticated caller (or `None`)."""

    def _dep(request: Request) -> str | None:
        return resolve_caller(request, local_mode=local_mode)

    return _dep


def require_auth_dep(
    *,
    local_mode: bool,
    detail: str = "Authentication required (cookie or nu_live_ bearer API key).",
) -> Callable[[Request], str]:
    """FastAPI dependency factory requiring an authenticated caller (HTTP 401/403)."""

    def _dep(request: Request) -> str:
        return require_auth(request, local_mode=local_mode, detail=detail)

    return _dep


def require_operator_dep(*, local_mode: bool) -> Callable[[Request], str]:
    """FastAPI dependency factory requiring an authenticated operator caller (HTTP 401/403)."""

    def _dep(request: Request) -> str:
        return require_operator(request, local_mode=local_mode)

    return _dep
