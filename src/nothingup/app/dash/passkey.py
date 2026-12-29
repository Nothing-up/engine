"""Dashboard passkeys (WebAuthn / FIDO2) backed by `public.dash_passkeys` and `public.dash_passkey_challenges`.

Standard discoverable passkeys:
- Registration requires an existing logged-in dashboard session (`thorp_login` cookie) and stores the
  COSE public key in `public.dash_passkeys`.
- Authentication is public: the server issues a single-use random challenge persisted in
  `public.dash_passkey_challenges` (consumed atomically via `DELETE ... RETURNING` so multi-worker /
  Container Apps deployments share state safely), verifies the signed WebAuthn assertion under a
  `SELECT ... FOR UPDATE` row lock on `public.dash_passkeys`, and the route handler issues the same
  signed `thorp_login` HttpOnly cookie.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import webauthn
from sqlalchemy import text
from webauthn.helpers import base64url_to_bytes, bytes_to_base64url
from webauthn.helpers.exceptions import WebAuthnException
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    CredentialDeviceType,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

from nothingup.viable import store

RP_NAME = "Thorp"
CHALLENGE_TTL = 120.0
_SIGNUP_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Public frontend domains that reverse-proxy `/api/*` to Azure Container Apps (`frontend/public/_redirects`),
# where Azure's ingress overwrites Host / X-Forwarded-Host with its internal FQDN.
_DEFAULT_TRUSTED_HOSTS = frozenset({"nothingup.org", "www.nothingup.org"})


def _trusted_hosts() -> frozenset[str]:
    extra = os.environ.get("THORP_PASSKEY_HOSTS", "")
    parsed = {h.strip().lower() for h in extra.split(",") if h.strip()}
    return _DEFAULT_TRUSTED_HOSTS | parsed


@dataclass
class _Challenge:
    kind: str  # "register" | "login"
    challenge: bytes
    username: str | None
    rp_id: str
    origin: str


def _store_challenge(kind: str, challenge: bytes, username: str | None, rp_id: str, origin: str) -> None:
    key = bytes_to_base64url(challenge)
    expires_at = datetime.now(UTC) + timedelta(seconds=CHALLENGE_TTL)
    with store.session() as s:
        s.execute(text("delete from public.dash_passkey_challenges where expires_at <= now()"))
        s.execute(
            text(
                "insert into public.dash_passkey_challenges (challenge, kind, username, rp_id, origin, expires_at) "
                "values (:c, :k, :u, :rp, :o, :exp)"
            ),
            {"c": key, "k": kind, "u": username, "rp": rp_id, "o": origin, "exp": expires_at},
        )


def _pop_challenge(credential: dict, expected_kind: str) -> _Challenge:
    resp = credential.get("response")
    if not isinstance(resp, dict) or not resp.get("clientDataJSON"):
        raise ValueError("missing clientDataJSON")
    try:
        client_data = json.loads(base64url_to_bytes(str(resp["clientDataJSON"])).decode("utf-8"))
        challenge_b64 = str(client_data["challenge"])
    except Exception as e:
        raise ValueError("invalid clientDataJSON") from e

    with store.session() as s:
        row = (
            s.execute(
                text(
                    "delete from public.dash_passkey_challenges "
                    "where challenge = :c and kind = :k and expires_at > now() "
                    "returning kind, username, rp_id, origin"
                ),
                {"c": challenge_b64, "k": expected_kind},
            )
            .mappings()
            .first()
        )
    if row is None:
        raise ValueError("passkey challenge expired or invalid")
    return _Challenge(
        kind=str(row["kind"]),
        challenge=base64url_to_bytes(challenge_b64),
        username=str(row["username"]) if row["username"] is not None else None,
        rp_id=str(row["rp_id"]),
        origin=str(row["origin"]),
    )


def _require_uv() -> bool:
    raw = os.environ.get("THORP_PASSKEY_REQUIRE_UV", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _bootstrap_token_matches(provided: str | None) -> bool:
    expected = (os.environ.get("NOTHINGUP_BOOTSTRAP_TOKEN") or os.environ.get("THORP_BOOTSTRAP_TOKEN") or "").strip()
    candidate = (provided or "").strip()
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate, expected)


def _has_existing_logins() -> bool:
    with store.session() as s:
        return bool(s.execute(text("select exists (select 1 from public.dash_logins)")).scalar())


def rp_context(
    *,
    origin_header: str | None,
    host_header: str | None,
    forwarded_host: str | None,
    forwarded_proto: str | None,
    url_scheme: str,
    url_netloc: str,
) -> tuple[str, str]:
    """Derive `(rp_id, expected_origin)` safely from configured allowlists, never blindly trusting X-Forwarded-Host.

    Supports configured `NOTHINGUP_RP_ID`/`THORP_PASSKEY_HOSTS` domains, direct `Host` matches, and localhost dev.
    """
    trusted = _trusted_hosts()
    configured_rp = (os.environ.get("NOTHINGUP_RP_ID") or "").strip().lower()
    if configured_rp:
        trusted = trusted | {configured_rp}
    raw_host = (host_header or url_netloc or "localhost").split(",")[0].strip()
    eff_proto = (forwarded_proto or url_scheme or "http").split(",")[0].strip().lower()
    if eff_proto not in ("http", "https"):
        eff_proto = "https"
    host_only = (urlparse(f"{eff_proto}://{raw_host}").hostname or "localhost").lower()

    # Only honour forwarded_host when it explicitly matches the configured allowlist or localhost.
    if forwarded_host:
        cand_fw = forwarded_host.split(",")[0].strip()
        fw_host = (urlparse(f"{eff_proto}://{cand_fw}").hostname or "").lower()
        if fw_host in trusted or fw_host in _LOCAL_HOSTS:
            raw_host = cand_fw
            host_only = fw_host

    if origin_header:
        parsed = urlparse(origin_header.strip())
        origin_host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or not origin_host:
            raise ValueError("invalid Origin header")
        if parsed.scheme == "http" and origin_host not in _LOCAL_HOSTS:
            raise ValueError("passkeys require HTTPS outside localhost")
        same_host = (
            (origin_host == host_only and (origin_host in trusted or origin_host in _LOCAL_HOSTS))
            or (origin_host in _LOCAL_HOSTS and host_only in _LOCAL_HOSTS)
            or (parsed.scheme == "https" and origin_host in trusted)
        )
        if not same_host:
            raise ValueError("Origin does not match trusted RP host")
        origin = f"{parsed.scheme}://{parsed.netloc}"
        return origin_host, origin

    if host_only not in trusted and host_only not in _LOCAL_HOSTS:
        raise ValueError("request host is not in trusted passkey RP allowlist")
    return host_only, f"{eff_proto}://{raw_host}"


def has_passkeys(username: str | None = None) -> bool:
    """True when at least one passkey is registered (optionally for a specific user)."""
    with store.session() as s:
        if username:
            return bool(
                s.execute(
                    text("select exists (select 1 from public.dash_passkeys where username = :u)"),
                    {"u": username},
                ).scalar()
            )
        return bool(s.execute(text("select exists (select 1 from public.dash_passkeys)")).scalar())


def _format_row(r: dict) -> dict:
    return {
        "id": bytes_to_base64url(bytes(r["credential_id"])),
        "label": r["label"] or "",
        "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        "last_used_at": r["last_used_at"].isoformat() if r["last_used_at"] else None,
        "backup_eligible": bool(r["backup_eligible"]),
        "backup_state": bool(r["backup_state"]),
        "transports": list(r["transports"] or []),
    }


def list_passkeys(username: str) -> list[dict]:
    with store.session() as s:
        rows = s.execute(
            text(
                "select credential_id, label, created_at, last_used_at, backup_eligible, backup_state, transports "
                "from public.dash_passkeys where username = :u order by created_at desc"
            ),
            {"u": username},
        ).mappings().all()
    return [_format_row(dict(r)) for r in rows]


def delete_passkey(username: str, credential_id_b64: str) -> bool:
    try:
        cred_id = base64url_to_bytes(credential_id_b64)
    except Exception as e:
        raise ValueError("invalid passkey id") from e
    with store.session() as s:
        return bool(
            s.execute(
                text("delete from public.dash_passkeys where username = :u and credential_id = :cid"),
                {"u": username, "cid": cred_id},
            ).rowcount
        )


def begin_registration(username: str, rp_id: str, origin: str) -> dict:
    with store.session() as s:
        existing = s.execute(
            text("select credential_id from public.dash_passkeys where username = :u"),
            {"u": username},
        ).scalars().all()
    exclude = [PublicKeyCredentialDescriptor(id=bytes(cid)) for cid in existing]
    opts = webauthn.generate_registration_options(
        rp_id=rp_id,
        rp_name=RP_NAME,
        user_name=username,
        user_id=username.encode("utf-8"),
        user_display_name=username,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.PREFERRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
        exclude_credentials=exclude or None,
    )
    _store_challenge("register", opts.challenge, username, rp_id, origin)
    return json.loads(webauthn.options_to_json(opts))


def _verify_registration(username: str, credential: dict, label: str, rp_id: str, origin: str) -> dict:
    ch = _pop_challenge(credential, "register")
    if ch.username != username or ch.rp_id != rp_id or ch.origin != origin:
        raise ValueError("passkey registration context mismatch")
    try:
        verified = webauthn.verify_registration_response(
            credential=credential,
            expected_challenge=ch.challenge,
            expected_rp_id=rp_id,
            expected_origin=origin,
            require_user_verification=_require_uv(),
        )
    except WebAuthnException as e:
        raise ValueError(str(e)) from e

    raw_transports = (credential.get("response") or {}).get("transports") or []
    return {
        "cid": verified.credential_id,
        "u": username,
        "pk": verified.credential_public_key,
        "sc": int(verified.sign_count),
        "label": label.strip()[:80],
        "transports": [str(t) for t in raw_transports if isinstance(t, str)][:8],
        "be": verified.credential_device_type == CredentialDeviceType.MULTI_DEVICE,
        "bs": bool(verified.credential_backed_up),
    }


_INSERT_PASSKEY_SQL = text(
    "insert into public.dash_passkeys "
    "(credential_id, username, public_key, sign_count, label, transports, backup_eligible, backup_state) "
    "values (:cid, :u, :pk, :sc, :label, :transports, :be, :bs) "
    "returning credential_id, label, created_at, last_used_at, backup_eligible, backup_state, transports"
)


def finish_registration(username: str, credential: dict, label: str, rp_id: str, origin: str) -> dict:
    params = _verify_registration(username, credential, label, rp_id, origin)
    with store.session() as s:
        row = s.execute(_INSERT_PASSKEY_SQL, params).mappings().one()
    return _format_row(dict(row))


def begin_authentication(rp_id: str, origin: str, username: str | None = None) -> dict:
    allow: list[PublicKeyCredentialDescriptor] | None = None
    clean_user = (username or "").strip() or None
    if clean_user:
        with store.session() as s:
            cids = s.execute(
                text("select credential_id from public.dash_passkeys where username = :u"),
                {"u": clean_user},
            ).scalars().all()
        if cids:
            allow = [PublicKeyCredentialDescriptor(id=bytes(cid)) for cid in cids]
    opts = webauthn.generate_authentication_options(
        rp_id=rp_id,
        allow_credentials=allow,
        user_verification=UserVerificationRequirement.PREFERRED,
    )
    _store_challenge("login", opts.challenge, clean_user, rp_id, origin)
    return json.loads(webauthn.options_to_json(opts))


def finish_authentication(credential: dict, rp_id: str, origin: str) -> str:
    ch = _pop_challenge(credential, "login")
    if ch.rp_id != rp_id or ch.origin != origin:
        raise ValueError("passkey login context mismatch")

    raw_id = credential.get("rawId") or credential.get("id")
    if not raw_id or not isinstance(raw_id, str):
        raise ValueError("missing credential id")
    try:
        cred_id = base64url_to_bytes(raw_id)
    except Exception as e:
        raise ValueError("invalid credential id") from e

    # Lock the credential row across verification + sign_count update so concurrent assertions
    # cannot race past sign_count replay/clone detection.
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select credential_id, username, public_key, sign_count "
                    "from public.dash_passkeys where credential_id = :cid for update"
                ),
                {"cid": cred_id},
            )
            .mappings()
            .first()
        )
        if not row:
            raise ValueError("passkey not recognised")
        try:
            verified = webauthn.verify_authentication_response(
                credential=credential,
                expected_challenge=ch.challenge,
                expected_rp_id=rp_id,
                expected_origin=origin,
                credential_public_key=bytes(row["public_key"]),
                credential_current_sign_count=int(row["sign_count"]),
                require_user_verification=_require_uv(),
            )
        except WebAuthnException as e:
            raise ValueError(str(e)) from e

        s.execute(
            text(
                "update public.dash_passkeys "
                "set sign_count = :sc, backup_state = :bs, last_used_at = now() "
                "where credential_id = :cid"
            ),
            {
                "sc": int(verified.new_sign_count),
                "bs": bool(verified.credential_backed_up),
                "cid": cred_id,
            },
        )
        return str(row["username"])


def begin_first_setup(username: str, rp_id: str, origin: str, *, bootstrap_token: str | None = None) -> dict:
    """Allow registering the very first passkey ONLY when no passkeys AND no logins exist (or valid bootstrap token)."""
    if has_passkeys():
        raise PermissionError("a passkey is already registered; log in to add another")
    if _has_existing_logins() and not _bootstrap_token_matches(bootstrap_token):
        raise PermissionError("first-setup passkey enrollment is disabled once accounts exist")
    clean_user = username.strip() or "justin"
    # Never create public.dash_logins rows before WebAuthn attestation succeeds!
    options = begin_registration(clean_user, rp_id, origin)
    return {"username": clean_user, "options": options}


def finish_first_setup(
    username: str,
    credential: dict,
    label: str,
    rp_id: str,
    origin: str,
    *,
    bootstrap_token: str | None = None,
) -> tuple[str, dict]:
    from nothingup.app.dash import auth

    clean_user = username.strip() or "justin"
    params = _verify_registration(clean_user, credential, label, rp_id, origin)
    with store.session() as s:
        s.execute(text("select pg_advisory_xact_lock(hashtext('s5.dash_passkey_first_setup'))"))
        if s.execute(text("select exists (select 1 from public.dash_passkeys)")).scalar():
            raise PermissionError("a passkey is already registered; log in to add another")
        has_logins = bool(s.execute(text("select exists (select 1 from public.dash_logins)")).scalar())
        if has_logins and not _bootstrap_token_matches(bootstrap_token):
            raise PermissionError("first-setup passkey enrollment is disabled once accounts exist")
        s.execute(
            text(
                "insert into public.dash_logins (username, salt, hash, iterations, secret) "
                "values (:u, :salt, :hash, :it, :secret) "
                "on conflict (username) do nothing"
            ),
            {
                "u": clean_user,
                "salt": secrets.token_bytes(16),
                "hash": secrets.token_bytes(32),
                "it": auth.ITERATIONS,
                "secret": secrets.token_bytes(32),
            },
        )
        row = s.execute(_INSERT_PASSKEY_SQL, params).mappings().one()
    return clean_user, _format_row(dict(row))


def _clean_signup_username(username: str) -> str:
    clean = (username or "").strip().lower()
    if not _SIGNUP_USERNAME_RE.match(clean):
        raise ValueError("username must be 2–32 characters: lowercase letters, numbers, hyphens, or underscores")
    return clean


def username_exists(username: str) -> bool:
    """True when `username` already exists in `public.dash_logins` (case-insensitive)."""
    with store.session() as s:
        return bool(
            s.execute(
                text("select exists (select 1 from public.dash_logins where lower(username) = lower(:u))"),
                {"u": username},
            ).scalar()
        )


def begin_signup(username: str, rp_id: str, origin: str) -> dict:
    """Start self-service account registration with a new discoverable passkey.

    Refuses existing usernames so nobody can attach a passkey to an existing account without being
    signed in or holding a single-use enrollment token.
    """
    clean_user = _clean_signup_username(username)
    if username_exists(clean_user):
        raise FileExistsError(
            f"username '{clean_user}' is already registered; log in with an existing passkey "
            "or use a one-time enrollment link to add a passkey on a new domain or device"
        )
    opts = webauthn.generate_registration_options(
        rp_id=rp_id,
        rp_name=RP_NAME,
        user_name=clean_user,
        user_id=clean_user.encode("utf-8"),
        user_display_name=clean_user,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.REQUIRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
    )
    _store_challenge("register", opts.challenge, clean_user, rp_id, origin)
    return {"username": clean_user, "options": json.loads(webauthn.options_to_json(opts))}


def finish_signup(username: str, credential: dict, label: str, rp_id: str, origin: str) -> tuple[str, dict]:
    """Verify the WebAuthn attestation and atomically create a new `learner` account + passkey."""
    from nothingup.app.dash import auth

    clean_user = _clean_signup_username(username)
    params = _verify_registration(clean_user, credential, label, rp_id, origin)
    with store.session() as s:
        s.execute(text("select pg_advisory_xact_lock(hashtext(:k))"), {"k": f"s5.dash_signup:{clean_user}"})
        if s.execute(
            text("select exists (select 1 from public.dash_logins where lower(username) = lower(:u))"),
            {"u": clean_user},
        ).scalar():
            raise FileExistsError(
                f"username '{clean_user}' is already registered; log in with an existing passkey "
                "or use a one-time enrollment link to add a passkey on a new domain or device"
            )
        s.execute(
            text(
                "insert into public.dash_logins "
                "(username, salt, hash, iterations, secret, role, monthly_credit_usd) "
                "values (:u, :salt, :hash, :it, :secret, 'learner', 0.0)"
            ),
            {
                "u": clean_user,
                "salt": secrets.token_bytes(16),
                "hash": secrets.token_bytes(32),
                "it": auth.ITERATIONS,
                "secret": secrets.token_bytes(32),
            },
        )
        row = s.execute(_INSERT_PASSKEY_SQL, params).mappings().one()
    return clean_user, _format_row(dict(row))


def _token_hash(token: str) -> bytes:
    return hashlib.sha256(token.strip().encode("utf-8")).digest()


def create_enrollment_token(username: str, ttl_seconds: int = 900) -> str:
    """Mint a single-use enrollment token (stored hashed in `public.dash_passkey_invites`) so a user can
    register a passkey from the browser without needing a password."""
    raw = secrets.token_urlsafe(32)
    expires_at = datetime.now(UTC) + timedelta(seconds=max(60, int(ttl_seconds)))
    with store.session() as s:
        s.execute(
            text(
                "insert into public.dash_passkey_invites (token_hash, username, expires_at) "
                "values (:h, :u, :exp)"
            ),
            {"h": _token_hash(raw), "u": username, "exp": expires_at},
        )
    return raw


def _validate_enrollment_token(token: str) -> str:
    clean = token.strip()
    if not clean:
        raise ValueError("enrollment link is invalid or expired")
    with store.session() as s:
        username = s.execute(
            text(
                "select username from public.dash_passkey_invites "
                "where token_hash = :h and used_at is null and expires_at > now()"
            ),
            {"h": _token_hash(clean)},
        ).scalar()
    if not username:
        raise ValueError("enrollment link is invalid or expired")
    return str(username)


def begin_enrollment(token: str, rp_id: str, origin: str) -> dict:
    username = _validate_enrollment_token(token)
    options = begin_registration(username, rp_id, origin)
    return {"username": username, "options": options}


def finish_enrollment(token: str, credential: dict, label: str, rp_id: str, origin: str) -> tuple[str, dict]:
    username = _validate_enrollment_token(token)
    params = _verify_registration(username, credential, label, rp_id, origin)
    with store.session() as s:
        consumed = s.execute(
            text(
                "update public.dash_passkey_invites set used_at = now() "
                "where token_hash = :h and used_at is null and expires_at > now() "
                "returning username"
            ),
            {"h": _token_hash(token)},
        ).scalar()
        if not consumed or str(consumed) != username:
            raise ValueError("enrollment link is invalid or expired")
        row = s.execute(_INSERT_PASSKEY_SQL, params).mappings().one()
    return username, _format_row(dict(row))
