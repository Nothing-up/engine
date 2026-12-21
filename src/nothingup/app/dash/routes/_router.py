"""Shared native FastAPI `APIRouter` factory for Factory routes."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse


def _finite(obj: Any) -> Any:
    """Turn NaN and infinity into null so JSON payloads remain valid in browsers."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


class FiniteJSONResponse(JSONResponse):
    """JSON response turning NaN/Inf into null and stringifying non-JSON scalars."""

    def render(self, content: Any) -> bytes:
        return json.dumps(_finite(content), default=str).encode()


def operation_id(method: str, path: str) -> str:
    """Deterministic, collision-free OpenAPI operationId (encodes `/` as `__` to preserve `_` vs `/`)."""
    slug = re.sub(r"[^A-Za-z0-9_]", "_", path.lstrip("/").replace("/", "__"))
    return f"{slug}_{method.lower()}"


# Wired once by `factory/server.py` before mounting domain routers.
_RUNTIME: dict[str, Any] = {}

# Verified caller username propagated from session cookie/token into route handlers.
_CALLER: ContextVar[str | None] = ContextVar("dash_caller", default=None)


def caller() -> str | None:
    """The username the login cookie/token proved for this request, or None."""
    return _CALLER.get()


def is_local_mode() -> bool:
    """True when the router was configured for standalone local desktop mode."""
    return bool(_RUNTIME.get("local_mode", False))


def configure(
    *,
    answered,
    read_body,
    q_fn,
    body_limit: int,
    caller_fn: Callable[[Any], str | None] | None = None,
    local_mode: bool = False,
) -> None:
    _RUNTIME["answered"] = answered
    _RUNTIME["read_body"] = read_body
    _RUNTIME["q_fn"] = q_fn
    _RUNTIME["body_limit"] = body_limit
    _RUNTIME["caller_fn"] = caller_fn or (lambda _request: None)
    _RUNTIME["local_mode"] = bool(local_mode)


def _json(status: int, payload: Any) -> FiniteJSONResponse:
    return FiniteJSONResponse(content=payload, status_code=status)


def add_get(
    router: APIRouter,
    path: str,
    handler: Callable[[dict[str, Any]], Any],
    *,
    response_model: Any = None,
) -> None:
    async def endpoint(request: Request):
        q = _RUNTIME["q_fn"](request)
        token = _CALLER.set(_RUNTIME["caller_fn"](request))
        try:
            return await _RUNTIME["answered"](lambda: handler(q), post=False, rid=request.state.rid)
        finally:
            _CALLER.reset(token)

    router.get(
        path,
        name=path,
        operation_id=operation_id("get", path),
        response_model=response_model,
    )(endpoint)


def add_post(
    router: APIRouter,
    path: str,
    handler: Callable[[Any], Any],
    *,
    response_model: Any = None,
) -> None:
    async def endpoint(request: Request):
        raw = await _RUNTIME["read_body"](request, _RUNTIME["body_limit"])
        try:
            body = json.loads(raw or b"{}")
        except ValueError as e:
            return _json(400, {"error": str(e)})
        token = _CALLER.set(_RUNTIME["caller_fn"](request))
        try:
            return await _RUNTIME["answered"](lambda: handler(body), post=True, rid=request.state.rid)
        finally:
            _CALLER.reset(token)

    router.post(
        path,
        name=path,
        operation_id=operation_id("post", path),
        response_model=response_model,
    )(endpoint)


def build_router(
    tag: str,
    *,
    get_routes: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
    post_routes: dict[str, Callable[[Any], Any]] | None = None,
) -> APIRouter:
    """Create a native FastAPI `APIRouter` for one domain area."""
    router = APIRouter(tags=[tag], default_response_class=FiniteJSONResponse)
    for path, handler in (get_routes or {}).items():
        add_get(router, path, handler)
    for path, handler in (post_routes or {}).items():
        add_post(router, path, handler)
    return router
