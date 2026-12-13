"""Shared native FastAPI `APIRouter` factory for `thorp/app/dash/routes/*`.

Each domain module under `thorp/app/dash/routes/` builds its own `APIRouter(tags=[...],
default_response_class=FiniteJSONResponse)` with explicit collision-free `operation_id`s,
validated query parameter schemas (`params.openapi_parameters`), and typed Pydantic
`response_model`s, then `asgi.py` mounts every domain router via `app.include_router(...)`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nothingup.app.dash import params
from nothingup.app.dash.common import _finite
from nothingup.app.dash.schemas import (
    ChatModels,
    DecisionEntry,
    DecisionPage,
    EvalRow,
    FleetLeaderboardResponse,
    LadderResponse,
    LoginStatus,
    PasskeyList,
    RunDetail,
    RunSummary,
    SettingsResponse,
    StoreStatus,
)


class FiniteJSONResponse(JSONResponse):
    """JSON response turning NaN/Inf into null and stringifying non-JSON scalars."""

    def render(self, content: Any) -> bytes:
        return json.dumps(_finite(content), default=str).encode()


def operation_id(method: str, path: str) -> str:
    """Deterministic, collision-free OpenAPI operationId (encodes `/` as `__` to preserve `_` vs `/`)."""
    slug = re.sub(r"[^A-Za-z0-9_]", "_", path.lstrip("/").replace("/", "__"))
    return f"{slug}_{method.lower()}"


RESPONSE_MODELS: dict[str, Any] = {
    "/api/ladder": LadderResponse,
    "/api/fleet/leaderboard": FleetLeaderboardResponse,
    "/api/chat/models": ChatModels,
    "/api/settings": SettingsResponse,
    "/api/run": RunDetail,
    "/api/metrics": dict[str, list[list[float]]],
    "/api/evals": list[EvalRow],
    "/api/runs": list[RunSummary],
    "/api/decisions": DecisionPage,
    "/api/decisions/{slug}": DecisionEntry,
    "/api/store": StoreStatus,
    "/api/login": LoginStatus,
    "/api/login/passkeys": PasskeyList,
}

# Wired once by `asgi.py` before mounting domain routers.
_RUNTIME: dict[str, Any] = {}

# Who is asking, for a handler that is handed only a body (2 December). The perimeter decides *whether* a request
# may be answered; the role a handler enforces must come from the session, never from the payload. `asgi._gate`
# proves the cookie; this carries the name it proved into the thread that runs the handler.
_CALLER: ContextVar[str | None] = ContextVar("dash_caller", default=None)


def caller() -> str | None:
    """The username the login cookie proved for this request, or None when it proved none."""
    return _CALLER.get()


def configure(*, answered, read_body, q_fn, body_limit: int, caller_fn: Callable[[Any], str | None] | None = None) -> None:
    _RUNTIME["answered"] = answered
    _RUNTIME["read_body"] = read_body
    _RUNTIME["q_fn"] = q_fn
    _RUNTIME["body_limit"] = body_limit
    _RUNTIME["caller_fn"] = caller_fn or (lambda _request: None)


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
        try:
            q = params.validate(path, _RUNTIME["q_fn"](request))
        except params.Invalid as e:
            return _json(422, {"detail": e.errors})
        return await _RUNTIME["answered"](lambda: handler(q), post=False, rid=request.state.rid)

    extra = {"parameters": params.openapi_parameters(path)} if params.PARAMS.get(path) else None
    router.get(
        path,
        name=path,
        operation_id=operation_id("get", path),
        response_model=response_model if response_model is not None else RESPONSE_MODELS.get(path),
        openapi_extra=extra,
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
        response_model=response_model if response_model is not None else RESPONSE_MODELS.get(path),
    )(endpoint)


def build_router(
    tag: str,
    *,
    get_routes: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
    post_routes: dict[str, Callable[[Any], Any]] | None = None,
) -> APIRouter:
    """Create a native FastAPI `APIRouter` for one dashboard domain area."""
    router = APIRouter(tags=[tag], default_response_class=FiniteJSONResponse)
    for path, handler in (get_routes or {}).items():
        add_get(router, path, handler)
    for path, handler in (post_routes or {}).items():
        add_post(router, path, handler)
    return router
