"""Shared FastAPI authentication and authorization dependencies for `nothingup.factory` routers.

Single source of truth for resolving cookie sessions or `Bearer nu_...` API keys, replacing
5 duplicated `_caller` / `_is_operator` / `_require_auth` implementations across factory routers.
"""

from __future__ import annotations

from fastapi import HTTPException, Request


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
