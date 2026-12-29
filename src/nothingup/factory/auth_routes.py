"""Unified Auth, Settings, API Keys, Compute Partner Portal, `/api/v1/*`, and Governance Ballot routes
for Nothing Up Engine (`nothingup.factory.server`, cloud / Postgres mode).

Matches `site/src/lib/login.ts` and `site/src/components/islands/ProviderChamber.tsx` 1:1.
"""

from __future__ import annotations

import asyncio
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from nothingup.app.dash import auth, cost
from nothingup.app.dash.schemas import (
    ApiKeyCreateRequest,
    ApiKeyCreateResponse,
    ApiKeyList,
    ApiKeyRevokeRequest,
    ApiKeyRevokeResponse,
    BillingProfile,
    BillingProfileUpdateRequest,
    EmailCodeRequest,
    EmailCodeRequestResponse,
    EmailCodeVerifyRequest,
    InvitePreview,
    LoginResult,
    LoginStatus,
    OrgInviteCreateRequest,
    OrgInviteResponse,
    OrgMemberList,
    OrgMemberRemoveRequest,
    OrgMemberRoleRequest,
    PartnerOverview,
    PasskeyChallengeResponse,
    PasskeyDeleteRequest,
    PasskeyDeleteResponse,
    PasskeyEnrollOptionsRequest,
    PasskeyEnrollVerifyRequest,
    PasskeyList,
    PasskeyOptionsRequest,
    PasskeyRegisterVerifyRequest,
    PasskeyRegisterVerifyResponse,
    PasskeySetupOptionsRequest,
    PasskeySetupVerifyRequest,
    PasskeySignupOptionsRequest,
    PasskeySignupVerifyRequest,
    PasskeyVerifyRequest,
    TrainingQuotaReport,
)
from nothingup.factory.deps import (
    client_ip as _client_ip,
)
from nothingup.factory.deps import (
    json_response as _json,
)
from nothingup.factory.deps import (
    openapi_request_body,
    resolve_caller,
    resolve_caller_dep,
)
from nothingup.factory.deps import (
    parse_json_obj as _parse_json_obj,
)
from nothingup.viable import api_keys, identity, memory, orgs

VSM_SYSTEMS = [
    {
        "key": "S1",
        "name": "operations",
        "about": "the conversations you have with the Muse: education, the reading you bring, the questions you ask.",
    },
    {
        "key": "S2",
        "name": "coordination",
        "about": "what keeps them apart and in order: your session, your memory, your record.",
    },
    {
        "key": "S3",
        "name": "control",
        "about": "the rules: what the Muse will not do, and what it hands to a human.",
    },
    {
        "key": "S4",
        "name": "intelligence",
        "about": "the world after the machine: truth, provenance, and hallucinatory warfare.",
    },
    {
        "key": "S5",
        "name": "policy",
        "about": "the charter: why Nothing Up exists, in five articles.",
    },
]


def _is_secure_request(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or forwarded == "https"


def _has_passkeys(username: str | None = None) -> bool:
    try:
        from nothingup.app.dash import passkey
    except ImportError:
        return False
    return passkey.has_passkeys(username)


def _passkey_rp(request: Request) -> tuple[str, str]:
    from nothingup.app.dash import passkey

    return passkey.rp_context(
        origin_header=request.headers.get("origin"),
        host_header=request.headers.get("host"),
        forwarded_host=request.headers.get("x-forwarded-host"),
        forwarded_proto=request.headers.get("x-forwarded-proto"),
        url_scheme=request.url.scheme,
        url_netloc=request.url.netloc,
    )


def resolve_session_user(request: Request) -> str | None:
    """Resolve authenticated username from HttpOnly session cookie or scoped `Bearer nu_...` key."""
    return resolve_caller(request, local_mode=False)


def login_status_payload(who: str | None, *, created_passkey: dict | None = None) -> dict[str, Any]:
    prof = auth.user_profile(who) if who else {}
    has_pk = _has_passkeys(who) if who else _has_passkeys()
    body: dict[str, Any] = {
        "logged_in": bool(who),
        "username": who,
        "email": prof.get("email") if who else None,
        "configured": auth.configured(),
        "has_passkey": has_pk,
        "role": prof.get("role") if who else None,
        "role_label": prof.get("role_label") if who else None,
        "monthly_credit_usd": float(prof.get("monthly_credit_usd") or 0.0) if who else 0.0,
        "orgs": list(prof.get("orgs") or []) if who else [],
        "active_org_id": prof.get("active_org_id") if who else None,
        "needs_passkey_prompt": bool(who) and not has_pk,
    }
    if created_passkey is not None:
        body["passkey"] = created_passkey
    return body


def _require_org_access(who: str, org_id: str, *, require_admin: bool = False) -> dict[str, Any]:
    is_op = auth.is_operator(who)
    org = orgs.get_org(org_id)
    if not org:
        raise LookupError("organisation not found")
    if is_op:
        return org
    mem = orgs.get_membership(org["id"], who)
    if not mem:
        raise PermissionError("you do not belong to this organisation")
    if mem["kind"] != "datacentre":
        raise PermissionError("organisation is not a Data Centre partner workspace")
    if require_admin and mem["role"] != "admin":
        raise PermissionError("organisation admin role required")
    return org


def _v1_principal(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    who = auth.request_user(request.headers.get("cookie"))
    if who:
        identity.ensure_member_record(who)
        scope = "operator" if auth.is_operator(who) else "member"
        return {"handle": who, "scope": scope, "authenticated": True}, None

    authorization = request.headers.get("authorization")
    if api_keys.extract_bearer_api_key(authorization):
        try:
            key_info = auth.request_api_key_user(authorization, request.method, request.url.path)
        except PermissionError as exc:
            return None, _json(403, {"error": str(exc)})
        if key_info:
            identity.ensure_member_record(key_info["username"])
            scope = "operator" if auth.is_operator(key_info["username"]) else "member"
            return {"handle": key_info["username"], "scope": scope, "authenticated": True}, None
        return None, _json(401, {"error": "API key is invalid or revoked", "scope": "anonymous"})

    try:
        return identity.require(authorization, "member"), None
    except identity.Forbidden:
        return None, _json(401, {"error": "a member token is required", "scope": "anonymous"})


def build_auth_router() -> APIRouter:
    router = APIRouter(tags=["auth"])
    session_user_dep = resolve_caller_dep(local_mode=False)

    # ---- Unified Session & Email OTP ----

    @router.get("/api/login", response_model=LoginStatus)
    async def api_login_status(request: Request):
        def read():
            who = auth.request_user(request.headers.get("cookie"))
            return _json(200, login_status_payload(who))

        return await asyncio.to_thread(read)

    @router.post("/api/login", response_model=LoginResult)
    async def api_login_disabled(request: Request):
        _, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        return _json(410, {"error": "password login is disabled; use email code or passkey", "logged_in": False})

    @router.post("/api/logout", response_model=LoginResult)
    async def api_logout(request: Request):
        secure = _is_secure_request(request)
        return _json(200, {"logged_in": False}, headers={"Set-Cookie": auth.clear_cookie(secure=secure)})

    @router.get("/api/login/invite", response_model=InvitePreview)
    async def api_login_invite(token: str = ""):
        def read():
            try:
                inv = orgs.lookup_invite(token)
            except LookupError as exc:
                return _json(404, {"error": str(exc)})
            except orgs.InviteGone as exc:
                return _json(410, {"error": str(exc)})
            return _json(
                200,
                {
                    "valid": True,
                    "email": inv["email"],
                    "org_name": inv["org_name"],
                    "org_id": inv["org_id"],
                    "role": inv["role"],
                },
            )

        return await asyncio.to_thread(read)

    @router.post(
        "/api/login/email/request",
        response_model=EmailCodeRequestResponse,
        openapi_extra=openapi_request_body(EmailCodeRequest),
    )
    async def api_login_email_request(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        email = str(got.get("email") or "")
        invite_token = str(got.get("invite_token") or "").strip() or None
        ip = _client_ip(request)

        def run():
            try:
                return _json(200, auth.request_email_code(email, invite_token=invite_token, client_ip=ip))
            except auth.RateLimitError as exc:
                return _json(429, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})
            except orgs.InviteGone as exc:
                return _json(410, {"error": str(exc)})
            except ValueError as exc:
                return _json(400, {"error": str(exc)})
            except RuntimeError as exc:
                return _json(503, {"error": str(exc)})
            except Exception:  # noqa: BLE001
                return _json(500, {"error": "email verification unavailable"})

        return await asyncio.to_thread(run)

    @router.post(
        "/api/login/email/verify",
        response_model=LoginStatus,
        openapi_extra=openapi_request_body(EmailCodeVerifyRequest),
    )
    async def api_login_email_verify(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        email = str(got.get("email") or "")
        code = str(got.get("code") or "")
        username = str(got.get("username") or "").strip() or None
        invite_token = str(got.get("invite_token") or "").strip() or None
        secure = _is_secure_request(request)

        def run():
            try:
                resolved = auth.verify_email_code(email, code, username=username, invite_token=invite_token)
            except LookupError as exc:
                return _json(404, {"error": str(exc), "logged_in": False})
            except orgs.InviteGone as exc:
                return _json(410, {"error": str(exc), "logged_in": False})
            except PermissionError as exc:
                return _json(401, {"error": str(exc), "logged_in": False})
            except ValueError as exc:
                return _json(400, {"error": str(exc), "logged_in": False})
            return _json(
                200,
                login_status_payload(resolved),
                headers={"Set-Cookie": auth.set_cookie(auth.token(resolved), secure=secure)},
            )

        return await asyncio.to_thread(run)

    # ---- WebAuthn Passkeys ----

    @router.get("/api/login/passkeys", response_model=PasskeyList)
    async def api_passkeys_list(who: str | None = Depends(session_user_dep)):
        def read():
            from nothingup.app.dash import passkey

            if not who:
                return _json(401, {"error": "log in first", "login": True})
            return _json(200, {"passkeys": passkey.list_passkeys(who)})

        return await asyncio.to_thread(read)

    @router.post("/api/login/passkey/register/options", response_model=PasskeyChallengeResponse)
    async def api_passkey_register_options(request: Request):
        _, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})

        def start():
            from nothingup.app.dash import passkey

            who = auth.request_user(request.headers.get("cookie"))
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            return _json(200, passkey.begin_registration(who, rp_id, origin))

        return await asyncio.to_thread(start)

    @router.post(
        "/api/login/passkey/register/verify",
        response_model=PasskeyRegisterVerifyResponse,
        openapi_extra=openapi_request_body(PasskeyRegisterVerifyRequest),
    )
    async def api_passkey_register_verify(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=65_536)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("credential"), dict):
            return _json(400, {"error": "body must contain a credential object"})
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        label = str(got.get("label") or "")

        def finish():
            from nothingup.app.dash import passkey

            who = auth.request_user(request.headers.get("cookie"))
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                created = passkey.finish_registration(who, got["credential"], label, rp_id, origin)
            except ValueError as exc:
                return _json(400, {"error": str(exc)})
            return _json(200, {"passkey": created})

        return await asyncio.to_thread(finish)

    @router.post(
        "/api/login/passkey/delete",
        response_model=PasskeyDeleteResponse,
        openapi_extra=openapi_request_body(PasskeyDeleteRequest),
    )
    async def api_passkey_delete(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("id"), str) or not got["id"].strip():
            return _json(400, {"error": "body must contain a passkey id"})

        def remove():
            from nothingup.app.dash import passkey

            who = auth.request_user(request.headers.get("cookie"))
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                removed = passkey.delete_passkey(who, got["id"].strip())
            except ValueError as exc:
                return _json(400, {"error": str(exc)})
            if not removed:
                return _json(404, {"error": "passkey not found"})
            return _json(200, {"deleted": True})

        return await asyncio.to_thread(remove)

    @router.post(
        "/api/login/passkey/options",
        response_model=PasskeyChallengeResponse,
        openapi_extra=openapi_request_body(PasskeyOptionsRequest, required=False),
    )
    async def api_passkey_login_options(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        username = str(got.get("username") or "").strip() or None

        def start():
            from nothingup.app.dash import passkey

            return _json(200, passkey.begin_authentication(rp_id, origin, username))

        return await asyncio.to_thread(start)

    @router.post(
        "/api/login/passkey/verify",
        response_model=LoginResult,
        openapi_extra=openapi_request_body(PasskeyVerifyRequest),
    )
    async def api_passkey_login_verify(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=65_536)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("credential"), dict):
            return _json(400, {"error": "body must contain a credential object"})
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        secure = _is_secure_request(request)

        def finish():
            from nothingup.app.dash import passkey

            try:
                username = passkey.finish_authentication(got["credential"], rp_id, origin)
            except ValueError as exc:
                return _json(401, {"error": str(exc), "logged_in": False})
            return _json(
                200,
                login_status_payload(username),
                headers={"Set-Cookie": auth.set_cookie(auth.token(username), secure=secure)},
            )

        return await asyncio.to_thread(finish)

    @router.post(
        "/api/login/passkey/setup/options",
        response_model=PasskeyChallengeResponse,
        openapi_extra=openapi_request_body(PasskeySetupOptionsRequest, required=False),
    )
    async def api_passkey_setup_options(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        username = str(got.get("username") or "").strip() or "justin"
        bootstrap_token = str(got.get("bootstrap_token") or request.headers.get("x-bootstrap-token") or "").strip() or None

        def start():
            from nothingup.app.dash import passkey

            try:
                return _json(200, passkey.begin_first_setup(username, rp_id, origin, bootstrap_token=bootstrap_token))
            except PermissionError as exc:
                return _json(403, {"error": str(exc)})

        return await asyncio.to_thread(start)

    @router.post(
        "/api/login/passkey/setup/verify",
        response_model=LoginResult,
        openapi_extra=openapi_request_body(PasskeySetupVerifyRequest),
    )
    async def api_passkey_setup_verify(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=65_536)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("credential"), dict):
            return _json(400, {"error": "body must contain a credential object"})
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        username = str(got.get("username") or "").strip() or "justin"
        label = str(got.get("label") or "")
        bootstrap_token = str(got.get("bootstrap_token") or request.headers.get("x-bootstrap-token") or "").strip() or None
        secure = _is_secure_request(request)

        def finish():
            from nothingup.app.dash import passkey

            try:
                user, created = passkey.finish_first_setup(
                    username, got["credential"], label, rp_id, origin, bootstrap_token=bootstrap_token
                )
            except PermissionError as exc:
                return _json(403, {"error": str(exc), "logged_in": False})
            except ValueError as exc:
                return _json(400, {"error": str(exc), "logged_in": False})
            return _json(
                200,
                login_status_payload(user, created_passkey=created),
                headers={"Set-Cookie": auth.set_cookie(auth.token(user), secure=secure)},
            )

        return await asyncio.to_thread(finish)

    @router.post(
        "/api/login/passkey/signup/options",
        response_model=PasskeyChallengeResponse,
        openapi_extra=openapi_request_body(PasskeySignupOptionsRequest),
    )
    async def api_passkey_signup_options(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        username = str(got.get("username") or "").strip()

        def start():
            from nothingup.app.dash import passkey

            try:
                return _json(200, passkey.begin_signup(username, rp_id, origin))
            except FileExistsError as exc:
                return _json(409, {"error": str(exc)})
            except ValueError as exc:
                return _json(400, {"error": str(exc)})

        return await asyncio.to_thread(start)

    @router.post(
        "/api/login/passkey/signup/verify",
        response_model=LoginResult,
        openapi_extra=openapi_request_body(PasskeySignupVerifyRequest),
    )
    async def api_passkey_signup_verify(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=65_536)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("credential"), dict):
            return _json(400, {"error": "body must contain a credential object"})
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        username = str(got.get("username") or "").strip()
        label = str(got.get("label") or "")
        secure = _is_secure_request(request)

        def finish():
            from nothingup.app.dash import passkey

            try:
                user, created = passkey.finish_signup(username, got["credential"], label, rp_id, origin)
            except FileExistsError as exc:
                return _json(409, {"error": str(exc), "logged_in": False})
            except ValueError as exc:
                return _json(400, {"error": str(exc), "logged_in": False})
            return _json(
                200,
                login_status_payload(user, created_passkey=created),
                headers={"Set-Cookie": auth.set_cookie(auth.token(user), secure=secure)},
            )

        return await asyncio.to_thread(finish)

    @router.post(
        "/api/login/passkey/enroll/options",
        response_model=PasskeyChallengeResponse,
        openapi_extra=openapi_request_body(PasskeyEnrollOptionsRequest),
    )
    async def api_passkey_enroll_options(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("token"), str) or not got["token"].strip():
            return _json(400, {"error": "body must contain an enrollment token"})
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        tok = got["token"].strip()

        def start():
            from nothingup.app.dash import passkey

            try:
                return _json(200, passkey.begin_enrollment(tok, rp_id, origin))
            except ValueError as exc:
                return _json(401, {"error": str(exc)})

        return await asyncio.to_thread(start)

    @router.post(
        "/api/login/passkey/enroll/verify",
        response_model=LoginResult,
        openapi_extra=openapi_request_body(PasskeyEnrollVerifyRequest),
    )
    async def api_passkey_enroll_verify(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=65_536)
        if err is not None:
            return err
        assert got is not None
        if not isinstance(got.get("token"), str) or not got["token"].strip() or not isinstance(got.get("credential"), dict):
            return _json(400, {"error": "body must contain a token and credential object"})
        try:
            rp_id, origin = _passkey_rp(request)
        except ValueError as exc:
            return _json(400, {"error": str(exc)})
        tok = got["token"].strip()
        label = str(got.get("label") or "")
        secure = _is_secure_request(request)

        def finish():
            from nothingup.app.dash import passkey

            try:
                username, created = passkey.finish_enrollment(tok, got["credential"], label, rp_id, origin)
            except ValueError as exc:
                return _json(401, {"error": str(exc), "logged_in": False})
            return _json(
                200,
                login_status_payload(username, created_passkey=created),
                headers={"Set-Cookie": auth.set_cookie(auth.token(username), secure=secure)},
            )

        return await asyncio.to_thread(finish)

    # ---- Scoped API Keys, Training Quota & Deferred Billing Profile ----

    @router.get("/api/settings/training_quota", response_model=TrainingQuotaReport)
    async def api_settings_training_quota(
        month: str = "",
        who: str | None = Depends(session_user_dep),
    ):
        def read():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            return _json(200, cost.training_quota_payload(who, month=month or None))

        return await asyncio.to_thread(read)

    @router.get("/api/settings/api-keys", response_model=ApiKeyList)
    async def api_settings_api_keys_list(who: str | None = Depends(session_user_dep)):
        def read():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            return _json(200, {"keys": api_keys.list_api_keys(who)})

        return await asyncio.to_thread(read)

    @router.post(
        "/api/settings/api-keys",
        response_model=ApiKeyCreateResponse,
        openapi_extra=openapi_request_body(ApiKeyCreateRequest, required=False),
    )
    async def api_settings_api_keys_create(
        request: Request,
        who: str | None = Depends(session_user_dep),
    ):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        label = str(got.get("label") or "")
        scope = str(got.get("scope") or "full")

        def create():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                return _json(200, api_keys.create_api_key(who, label, scope))
            except ValueError as exc:
                return _json(400, {"error": str(exc)})

        return await asyncio.to_thread(create)

    @router.post(
        "/api/settings/api-keys/revoke",
        response_model=ApiKeyRevokeResponse,
        openapi_extra=openapi_request_body(ApiKeyRevokeRequest),
    )
    async def api_settings_api_keys_revoke(
        request: Request,
        who: str | None = Depends(session_user_dep),
    ):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        key_id = str(got.get("id") or "").strip()
        if not key_id:
            return _json(400, {"error": "body must contain an API key id"})

        def revoke():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                ok = api_keys.revoke_api_key(who, key_id)
            except ValueError as exc:
                return _json(400, {"error": str(exc)})
            if not ok:
                return _json(404, {"error": "API key not found"})
            return _json(200, {"ok": True})

        return await asyncio.to_thread(revoke)

    @router.get("/api/settings/billing-profile", response_model=BillingProfile)
    async def api_settings_billing_profile_get(who: str | None = Depends(session_user_dep)):
        def read():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            return _json(200, auth.get_billing_profile(who))

        return await asyncio.to_thread(read)

    @router.post(
        "/api/settings/billing-profile",
        response_model=BillingProfile,
        openapi_extra=openapi_request_body(BillingProfileUpdateRequest),
    )
    async def api_settings_billing_profile_set(
        request: Request,
        who: str | None = Depends(session_user_dep),
    ):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        country = str(got.get("country") or "")
        tax_id = str(got.get("tax_id") or "")

        def save():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                return _json(200, auth.set_billing_profile(who, country, tax_id))
            except ValueError as exc:
                return _json(400, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})

        return await asyncio.to_thread(save)

    # ---- Compute Partner Portal (/api/partner/*) ----

    @router.get("/api/partner/overview", response_model=PartnerOverview)
    async def api_partner_overview(
        org_id: str = "",
        who: str | None = Depends(session_user_dep),
    ):
        def read():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                data = orgs.partner_overview(who, org_id=org_id.strip() or None, is_operator=auth.is_operator(who))
            except PermissionError as exc:
                return _json(403, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})
            return _json(200, data)

        return await asyncio.to_thread(read)

    @router.get("/api/partner/orgs/{org_id}/members", response_model=OrgMemberList)
    async def api_partner_org_members(
        org_id: str,
        who: str | None = Depends(session_user_dep),
    ):
        def read():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                org = _require_org_access(who, org_id, require_admin=False)
                return _json(200, {"members": orgs.list_org_members(org["id"])})
            except PermissionError as exc:
                return _json(403, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})

        return await asyncio.to_thread(read)

    @router.post(
        "/api/partner/orgs/{org_id}/invites",
        response_model=OrgInviteResponse,
        openapi_extra=openapi_request_body(OrgInviteCreateRequest),
    )
    async def api_partner_org_invites(
        request: Request,
        org_id: str,
        who: str | None = Depends(session_user_dep),
    ):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        email = str(got.get("email") or "")
        role = str(got.get("role") or "ops")

        def invite():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                org = _require_org_access(who, org_id, require_admin=True)
                created = orgs.create_invite(org["id"], email, role, invited_by=who)
                return _json(200, {"member": created["member"]})
            except PermissionError as exc:
                return _json(403, {"error": str(exc)})
            except FileExistsError as exc:
                return _json(409, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})
            except ValueError as exc:
                return _json(400, {"error": str(exc)})

        return await asyncio.to_thread(invite)

    @router.post(
        "/api/partner/orgs/{org_id}/members/role",
        openapi_extra=openapi_request_body(OrgMemberRoleRequest),
    )
    async def api_partner_org_member_role(
        request: Request,
        org_id: str,
        who: str | None = Depends(session_user_dep),
    ):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        member_id = str(got.get("member_id") or "")
        role = str(got.get("role") or "")

        def change():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                org = _require_org_access(who, org_id, require_admin=True)
                return _json(200, orgs.update_member_role(org["id"], member_id, role))
            except PermissionError as exc:
                return _json(403, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})
            except ValueError as exc:
                return _json(400, {"error": str(exc)})

        return await asyncio.to_thread(change)

    @router.post(
        "/api/partner/orgs/{org_id}/members/remove",
        openapi_extra=openapi_request_body(OrgMemberRemoveRequest),
    )
    async def api_partner_org_member_remove(
        request: Request,
        org_id: str,
        who: str | None = Depends(session_user_dep),
    ):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        member_id = str(got.get("member_id") or "")

        def remove():
            if not who:
                return _json(401, {"error": "log in first", "login": True})
            try:
                org = _require_org_access(who, org_id, require_admin=True)
                return _json(200, orgs.remove_member(org["id"], member_id))
            except PermissionError as exc:
                return _json(403, {"error": str(exc)})
            except LookupError as exc:
                return _json(404, {"error": str(exc)})
            except ValueError as exc:
                return _json(400, {"error": str(exc)})

        return await asyncio.to_thread(remove)

    # ---- Unified `/api/v1/*` (Session cookie first, then API key, then legacy bearer token) ----

    # Rate limit /api/v1/register per IP before expensive scrypt key derivation.
    from nothingup.factory.public_mcp_proxy import SlidingWindowRateLimiter

    register_limiter = SlidingWindowRateLimiter(max_requests=5, window_s=600.0)

    @router.post("/api/v1/register", include_in_schema=False)
    async def api_v1_register(request: Request):
        ip = _client_ip(request) or "unknown"
        if not register_limiter.allow(ip):
            return _json(429, {"error": "too many registration requests; please wait a few minutes"})
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        if got.get("accept") is not True:
            return _json(400, {"error": "registration requires accepting the conditions"})
        if not got.get("country"):
            return _json(400, {"error": "registration needs your country, as a two-letter code such as AU"})
        handle = str(got.get("handle") or "").strip() or f"m-{secrets.token_hex(4)}"

        def mint():
            out = identity.mint_key(handle, country=got.get("country"), tax_id=got.get("tax_id"))
            status = 409 if "already reserved" in str(out.get("error") or "") else (400 if "error" in out else 200)
            return _json(status, out)

        return await asyncio.to_thread(mint)

    @router.post("/api/v1/token", include_in_schema=False)
    async def api_v1_token(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        key = str(got.get("key") or "").strip()

        def trade():
            out = identity.exchange(key)
            return _json(401 if "error" in out else 200, out)

        return await asyncio.to_thread(trade)

    @router.get("/api/v1/me", include_in_schema=False)
    async def api_v1_me(request: Request):
        def read():
            who, deny = _v1_principal(request)
            if deny is not None:
                return deny
            return _json(200, who)

        return await asyncio.to_thread(read)

    @router.get("/api/v1/vsm", include_in_schema=False)
    async def api_v1_vsm(request: Request):
        def read():
            who, deny = _v1_principal(request)
            if deny is not None:
                return deny
            assert who is not None
            return _json(
                200,
                {
                    "handle": who["handle"],
                    "scope": who["scope"],
                    "consent": identity.consent(who["handle"]),
                    "memory_count": len(memory.all_for(who["handle"])),
                    "systems": VSM_SYSTEMS,
                },
            )

        return await asyncio.to_thread(read)

    @router.get("/api/v1/consent", include_in_schema=False)
    async def api_v1_consent_get(request: Request):
        def read():
            who, deny = _v1_principal(request)
            if deny is not None:
                return deny
            assert who is not None
            return _json(200, identity.consent(who["handle"]))

        return await asyncio.to_thread(read)

    @router.post("/api/v1/consent", include_in_schema=False)
    async def api_v1_consent_set(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        if "post_training" not in got:
            return _json(400, {"error": "the body must carry post_training: true or false"})
        terms = str(got.get("terms") or "")

        def save():
            who, deny = _v1_principal(request)
            if deny is not None:
                return deny
            assert who is not None
            return _json(200, identity.consent(who["handle"], post_training=bool(got["post_training"]), terms=terms))

        return await asyncio.to_thread(save)

    @router.get("/api/v1/memory", include_in_schema=False)
    async def api_v1_memory(request: Request):
        def read():
            who, deny = _v1_principal(request)
            if deny is not None:
                return deny
            assert who is not None
            return _json(200, {"handle": who["handle"], "memories": memory.all_for(who["handle"])})

        return await asyncio.to_thread(read)

    @router.post("/api/v1/memory/forget", include_in_schema=False)
    async def api_v1_memory_forget(request: Request):
        got, err = await _parse_json_obj(request, max_bytes=10_000)
        if err is not None:
            return err
        assert got is not None
        mem_id = got.get("id")
        what = str(got.get("what") or "").strip() or None

        def drop():
            who, deny = _v1_principal(request)
            if deny is not None:
                return deny
            assert who is not None
            out = memory.forget(what, id=int(mem_id) if mem_id is not None else None, member=who["handle"])
            return _json(400 if "error" in out else 200, out)

        return await asyncio.to_thread(drop)

    # ---- Retired Governance Voting Routes (410 Gone) ----

    _RETIRED_GOVERNANCE = {"error": "Provider Chamber quadratic voting has been retired."}

    @router.get("/api/governance/{path:path}", operation_id="get_api_governance_retired")
    async def api_governance_retired_get(path: str):
        return _json(410, _RETIRED_GOVERNANCE)

    @router.post("/api/governance/{path:path}", operation_id="post_api_governance_retired")
    async def api_governance_retired_post(path: str):
        return _json(410, _RETIRED_GOVERNANCE)

    return router
