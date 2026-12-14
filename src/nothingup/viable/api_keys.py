"""Scoped, revocable bearer API keys (`public.api_keys`) for inference, training, SDK, and `thorp login`.

Secrets are minted with `nu_live_` + 32 CSPRNG bytes (base64url), returned **once** on creation, and stored
only as a SHA-256 hex digest alongside a short display prefix (`nu_live_xxxx`).
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Literal

from sqlalchemy import text

from nothingup.viable import store

KEY_PREFIX = "nu_live_"
VALID_SCOPES: frozenset[str] = frozenset({"full", "inference", "training"})
ScopeKind = Literal["full", "inference", "training"]


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _format_row(r: dict) -> dict:
    return {
        "id": str(r["id"]),
        "label": str(r["label"]),
        "prefix": str(r["prefix"]),
        "scope": str(r["scope"]),
        "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
        "last_used_at": r["last_used_at"].isoformat() if r.get("last_used_at") else None,
    }


def scope_allows(key_scope: str, required_scope: str | None) -> bool:
    """True when `key_scope` satisfies `required_scope` (`full` satisfies all scopes)."""
    if not required_scope:
        return True
    ks = str(key_scope or "").strip().lower()
    req = str(required_scope).strip().lower()
    if ks == "full":
        return True
    return ks == req


def list_api_keys(username: str) -> list[dict]:
    """Return active (non-revoked) API keys owned by `username`, newest first."""
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select id, label, prefix, scope, created_at, last_used_at "
                    "from public.api_keys "
                    "where username = :u and revoked_at is null "
                    "order by created_at desc"
                ),
                {"u": username},
            )
            .mappings()
            .all()
        )
    return [_format_row(dict(r)) for r in rows]


def create_api_key(username: str, label: str, scope: str = "full") -> dict:
    """Mint a new scoped API key for `username`. Returns `{key, info}` with the full secret shown once."""
    clean_label = str(label or "").strip()[:80]
    if not clean_label:
        raise ValueError("API key needs a label")
    clean_scope = str(scope or "full").strip().lower()
    if clean_scope not in VALID_SCOPES:
        raise ValueError(f"invalid scope {scope!r}; choose from full, inference, training")

    raw_secret = KEY_PREFIX + secrets.token_urlsafe(32)
    prefix = raw_secret[:12]  # e.g. nu_live_ab12
    key_hash = _hash_key(raw_secret)

    with store.session() as s:
        row = (
            s.execute(
                text(
                    "insert into public.api_keys (username, label, prefix, key_hash, scope) "
                    "values (:u, :label, :prefix, :hash, :scope) "
                    "returning id, label, prefix, scope, created_at, last_used_at"
                ),
                {
                    "u": username,
                    "label": clean_label,
                    "prefix": prefix,
                    "hash": key_hash,
                    "scope": clean_scope,
                },
            )
            .mappings()
            .one()
        )
        s.commit()

    return {"key": raw_secret, "info": _format_row(dict(row))}


def revoke_api_key(username: str, key_id: str) -> bool:
    """Revoke an active API key owned by `username`. Returns False if not found or already revoked."""
    clean_id = str(key_id or "").strip()
    if not clean_id:
        raise ValueError("API key id is required")
    with store.session() as s:
        res = s.execute(
            text(
                "update public.api_keys set revoked_at = now() "
                "where id::text = :id and username = :u and revoked_at is null"
            ),
            {"id": clean_id, "u": username},
        )
        s.commit()
    return bool(res.rowcount)


def verify_api_key(raw_key: str, *, required_scope: str | None = None) -> dict | None:
    """Validate a `nu_...` bearer key, update `last_used_at`, and check scope.

    Returns `{id, username, label, prefix, scope}` when valid, `None` when unknown or revoked,
    or raises `PermissionError` if the key is valid but its scope does not permit `required_scope`.
    """
    tok = str(raw_key or "").strip()
    if not tok.startswith("nu_"):
        return None
    key_hash = _hash_key(tok)
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select id, username, label, prefix, scope "
                    "from public.api_keys "
                    "where key_hash = :h and revoked_at is null"
                ),
                {"h": key_hash},
            )
            .mappings()
            .first()
        )
        if not row:
            return None
        scope = str(row["scope"])
        if not scope_allows(scope, required_scope):
            raise PermissionError(f"API key scope {scope!r} does not permit {required_scope!r} access")
        s.execute(
            text("update public.api_keys set last_used_at = now() where id = :id"),
            {"id": row["id"]},
        )
        s.commit()
    return {
        "id": str(row["id"]),
        "username": str(row["username"]),
        "label": str(row["label"]),
        "prefix": str(row["prefix"]),
        "scope": scope,
    }


def extract_bearer_api_key(authorization: str | None) -> str | None:
    """Extract a `nu_...` token from an `Authorization: Bearer ...` header, or None."""
    raw = str(authorization or "").strip()
    if not raw.lower().startswith("bearer "):
        return None
    tok = raw[7:].strip()
    return tok if tok.startswith("nu_") else None
