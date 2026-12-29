"""Internet identity: a key shown once, and the session tokens that follow (25 November).

The internet-facing site has no password and no Microsoft or Google login. A member is minted a high-entropy key,
shown once and never again; only a slow hash of it is kept, so losing the key is unrecoverable by design — proving
identity to us by hand is the only backstop, and that is a Terms-of-Service term. The key is exchanged once for a
short session token, so the master key is not carried on every request.

Scopes are the RBAC the internet API hangs on (`docs/specs/internet-local-architecture-2026-11-25.md` §4):

- ``anonymous`` — read the shared, committed content;
- ``member``    — their own chat, memory and Muse/VSM session, and proposed corrections;
- ``operator``  — the local Liberty Engine: training, VAST, charters, settings, merges.

``public.accounts`` and ``public.sessions`` are made idempotently, as ``memory.py`` does; a migration may follow. The hash is
scrypt (stdlib, memory-hard), and the algorithm is recorded on the row so Argon2id can be adopted later without a
schema change.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from nothingup.viable import store

SCOPES = ("anonymous", "member", "operator")
RANK = {"anonymous": 0, "member": 1, "operator": 2}
KEY_PREFIX = "nb_"
SESSION_PREFIX = "sess_"
ID_LEN = 16
SESSION_TTL_HOURS = 24 * 30
ALGO = "scrypt-2^14-8-1"
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}
_HANDLE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_TAX_ID = re.compile(r"[A-Za-z0-9 .-]{2,32}")  # an ABN, an EU VAT number: letters, digits, spaces, dots, dashes


def _hash(secret: str, salt: bytes) -> str:
    """The one-way hash of a key or token: scrypt, memory-hard, with the parameters named on the row (ALGO)."""
    return hashlib.scrypt(
        secret.encode("utf-8"), salt=salt,
        n=_SCRYPT["n"], r=_SCRYPT["r"], p=_SCRYPT["p"], dklen=_SCRYPT["dklen"],
    ).hex()


def _matches(secret: str, salt_hex: str, want: str) -> bool:
    return hmac.compare_digest(_hash(secret, bytes.fromhex(salt_hex)), want)


def _table() -> None:
    """No-op: `public.accounts` and `public.sessions` are managed by Alembic (g2a3b4c5d6e7)."""
    return None


def mint_key(handle: str, scope: str = "member", *, country: str | None = None, tax_id: str | None = None) -> dict:
    """Mint one account and return its key **once**. Each call makes a new key; re-minting is a separate account.

    ``country`` (ISO 3166-1 alpha-2) and the optional business ``tax_id`` decide the tax on what the member buys
    (pricing.py); the register route requires a country, the operator's CLI does not."""
    from nothingup.viable import pricing

    h = str(handle or "").strip()
    if not _HANDLE.fullmatch(h):
        return {"error": "mint_key needs a handle of letters, digits, dot, dash or underscore"}
    if scope not in SCOPES:
        return {"error": f"unknown scope {scope!r}; the scopes are {', '.join(SCOPES)}"}
    cc = pricing.country_code(country) if country else None
    if country and not cc:
        return {"error": "country must be a two-letter ISO code, such as AU, NZ or DE"}
    tid = str(tax_id or "").strip() or None
    if tid and not _TAX_ID.fullmatch(tid):
        return {"error": "the tax number is 2 to 32 letters, digits, spaces, dots or dashes"}
    _table()
    raw = secrets.token_urlsafe(32)
    key = KEY_PREFIX + raw
    key_id = raw[:ID_LEN]
    salt = secrets.token_bytes(16)
    with store.session() as s:
        # Prevent cross-table handle hijacking of existing `public.dash_logins` accounts.
        collision = s.execute(
            text("select exists (select 1 from public.dash_logins where lower(username) = lower(:h))"),
            {"h": h},
        ).scalar()
        if collision:
            return {"error": f"handle {h!r} is already reserved"}
        row = s.execute(
            text("insert into public.accounts (handle, scope, key_id, key_salt, key_hash, country, tax_id) "
                 "values (:h, :sc, :kid, :salt, :hash, :cc, :tid) returning id, created_at"),
            {"h": h, "sc": scope, "kid": key_id, "salt": salt.hex(), "hash": _hash(key, salt), "cc": cc, "tid": tid},
        ).one()
        s.commit()
    return {
        "id": row.id, "handle": h, "scope": scope, "key": key, "key_id": key_id, "country": cc, "tax_id": tid,
        "created_at": row.created_at.isoformat(timespec="seconds"),
        "shown_once": True,
        "note": "shown once; it cannot be recovered. Losing it means proving identity to us by hand.",
    }


def verify_key(key: str) -> dict | None:
    """The account a key names, or None. Looks the key up by its id, then compares the slow hash in constant time."""
    k = str(key or "").strip()
    if not k.startswith(KEY_PREFIX):
        return None
    key_id = k[len(KEY_PREFIX):][:ID_LEN]
    _table()
    with store.session() as s:
        r = s.execute(text("select * from public.accounts where key_id = :kid"), {"kid": key_id}).mappings().first()
        if not r or not _matches(k, r["key_salt"], r["key_hash"]):
            return None
        s.execute(text("update public.accounts set last_seen = now() where id = :i"), {"i": r["id"]})
        s.commit()
    return {"id": r["id"], "handle": r["handle"], "scope": r["scope"]}


def mint_session(handle: str, scope: str | None = None, ttl_hours: float = SESSION_TTL_HOURS) -> dict:
    """A short opaque token for an account, valid for ``ttl_hours`` (negative expires it at once, for a test)."""
    h = str(handle or "").strip()
    if not h:
        return {"error": "mint_session needs a handle"}
    sc = scope or "member"
    if sc not in SCOPES:
        return {"error": f"unknown scope {sc!r}; the scopes are {', '.join(SCOPES)}"}
    _table()
    raw = secrets.token_urlsafe(32)
    token = SESSION_PREFIX + raw
    token_id = raw[:ID_LEN]
    salt = secrets.token_bytes(16)
    expires = datetime.now(UTC) + timedelta(hours=float(ttl_hours))
    with store.session() as s:
        s.execute(
            text("insert into public.sessions (handle, scope, token_id, token_salt, token_hash, expires_at) "
                 "values (:h, :sc, :tid, :salt, :hash, :exp)"),
            {"h": h, "sc": sc, "tid": token_id, "salt": salt.hex(), "hash": _hash(token, salt), "exp": expires},
        )
        s.commit()
    return {"handle": h, "scope": sc, "token": token, "expires_at": expires.isoformat(timespec="seconds")}


def verify_session(token: str) -> dict | None:
    """The account a session token names while it is live, or None once it has expired."""
    t = str(token or "").strip()
    if not t.startswith(SESSION_PREFIX):
        return None
    token_id = t[len(SESSION_PREFIX):][:ID_LEN]
    _table()
    with store.session() as s:
        r = s.execute(
            text("select * from public.sessions where token_id = :tid and expires_at > now()"), {"tid": token_id},
        ).mappings().first()
        if not r or not _matches(t, r["token_salt"], r["token_hash"]):
            return None
    return {"handle": r["handle"], "scope": r["scope"], "expires_at": r["expires_at"].isoformat(timespec="seconds")}


def exchange(key: str, ttl_hours: float = SESSION_TTL_HOURS) -> dict:
    """The key's once-only trade for a session token — the path a browser takes, so the key is not sent on every call."""
    account = verify_key(key)
    if account is None:
        return {"error": "that key is not one of ours, or it has been revoked"}
    return mint_session(account["handle"], account["scope"], ttl_hours)


def can(scope: str, needed: str) -> bool:
    """True when a principal at ``scope`` may do something that requires ``needed`` (the scope hierarchy)."""
    return RANK.get(str(scope), -1) >= RANK.get(str(needed), len(SCOPES))


def revoke_sessions(handle: str) -> int:
    """Drop every live session for an account (the account keeps its key). Returns the number dropped."""
    _table()
    with store.session() as s:
        n = s.execute(text("delete from public.sessions where handle = :h"), {"h": str(handle).strip()}).rowcount
        s.commit()
    return int(n or 0)


def _consent_table() -> None:
    """No-op: `public.member_consent` is managed by Alembic (g2a3b4c5d6e7)."""
    return None


def ensure_member_record(handle: str) -> None:
    """Auto-provision a default consent record (post_training=false) for an authenticated user on first access."""
    h = str(handle or "").strip()
    if not h:
        return
    with store.session() as s:
        s.execute(
            text(
                "insert into public.member_consent (handle, post_training, terms) "
                "values (:h, false, '') on conflict (handle) do nothing"
            ),
            {"h": h},
        )
        s.commit()


def consent(handle: str, post_training: bool | None = None, terms: str = "") -> dict:
    """Read (``post_training`` None) or set a member's post-training consent, recording when and under which terms.
    The default is **no**: a member is not post-trained on until they say so, and the row is the receipt. Deleting
    memory later cannot un-train; the consent is what makes the training lawful in the first place."""
    h = str(handle or "").strip()
    if not h:
        return {"error": "consent needs a handle"}
    _consent_table()
    with store.session() as s:
        if post_training is None:
            r = s.execute(text("select * from public.member_consent where handle = :h"), {"h": h}).mappings().first()
            if not r:
                return {"handle": h, "post_training": False, "terms": "", "updated_at": None}
            return {"handle": h, "post_training": bool(r["post_training"]), "terms": r["terms"] or "",
                    "updated_at": r["updated_at"].isoformat(timespec="seconds")}
        r = s.execute(
            text("insert into public.member_consent (handle, post_training, terms) values (:h, :p, :t) "
                 "on conflict (handle) do update set post_training = excluded.post_training, "
                 "terms = excluded.terms, updated_at = now() returning *"),
            {"h": h, "p": bool(post_training), "t": terms or ""},
        ).mappings().one()
        s.commit()
    return {"handle": h, "post_training": bool(r["post_training"]), "terms": r["terms"] or "",
            "updated_at": r["updated_at"].isoformat(timespec="seconds")}


class Forbidden(RuntimeError):
    """A principal asked for something above its scope."""


def principal(authorization: str | None) -> dict:
    """Who is asking, from an ``Authorization: Bearer <token>`` header. No token — or a bad, expired or revoked one —
    is ``anonymous``; the internet site serves its committed content to that principal by design."""
    raw = str(authorization or "").strip()
    if raw.lower().startswith("bearer "):
        live = verify_session(raw[7:].strip())
        if live:
            return {"scope": live["scope"], "handle": live["handle"], "authenticated": True}
    return {"scope": "anonymous", "handle": None, "authenticated": False}


def require(authorization: str | None, needed: str) -> dict:
    """The principal, if its scope reaches ``needed``; otherwise ``Forbidden``. The API's one guard: a route takes the
    header, calls this, and never reads the token itself."""
    who = principal(authorization)
    if not can(who["scope"], needed):
        raise Forbidden(f"{needed} needs a {needed} principal; this one is {who['scope']}")
    return who
