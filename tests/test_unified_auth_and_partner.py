"""Unit & Postgres integration tests for unified auth (Email OTP), scoped API keys, billing profile,
Compute Partner Portal (orgs/invites/RBAC/telemetry), unified `/api/v1/*` cookie auth,
session-authenticated governance ballots, and CLI commands (`nothingup partner create`, `nothingup login`).
"""

from __future__ import annotations

import json
import os
import socket
import stat
import time
from pathlib import Path

import httpx
import pytest
from sqlalchemy import text

from nothingup import cli
from nothingup.app.dash import auth
from nothingup.viable import api_keys, mail, memory, orgs, store
from nothingup.viable.s5_policy import provider_chamber

# ---- Pure unit tests (run in every CI environment without Postgres) ----


def test_mail_templates_and_local_stdout_fallback(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THORP_MODE", "local")
    for k in ("RESEND_API_KEY", "POSTMARK_SERVER_TOKEN", "ACS_EMAIL_ENDPOINT", "ACS_EMAIL_ACCESS_KEY", "THORP_MAIL_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    mail.set_test_sink(None)

    transport = mail.send_login_code("dev@example.com", "482910", expires_minutes=10)
    assert transport == "stdout"
    out = capsys.readouterr().out
    assert "482910" in out
    assert "http://" not in out and "https://" not in out

    transport2, url = mail.send_partner_invite(
        "ops@resetdata.com.au",
        org_name="ResetData",
        role="admin",
        token="tok_abc123",
        base_url="https://nothingup.org",
    )
    assert transport2 == "stdout"
    assert url == "https://nothingup.org/login?invite=tok_abc123"


def test_api_key_scope_rules_and_cookie_attributes() -> None:
    assert api_keys.scope_allows("full", "inference")
    assert api_keys.scope_allows("full", "training")
    assert api_keys.scope_allows("full", "full")
    assert api_keys.scope_allows("inference", "inference")
    assert not api_keys.scope_allows("inference", "training")
    assert not api_keys.scope_allows("training", "inference")

    assert auth.required_api_key_scope("POST", "/v1/chat/completions") == "inference"
    assert auth.required_api_key_scope("GET", "/api/settings/training_quota") == "training"
    assert auth.required_api_key_scope("GET", "/api/settings/api-keys") == "full"

    c_http = auth.set_cookie("u.1.mac", secure=False)
    assert "HttpOnly" in c_http and "SameSite=Lax" in c_http and "Secure" not in c_http
    c_https = auth.set_cookie("u.1.mac", secure=True)
    assert c_https.endswith("; Secure")


def test_cli_parser_includes_login_and_partner_create() -> None:
    parser = cli.build_parser()
    ns = parser.parse_args(
        [
            "partner",
            "create",
            "--name",
            "ResetData",
            "--slug",
            "resetdata",
            "--provider-id",
            "resetdata-mel",
            "--admin-email",
            "ops@resetdata.com.au",
        ]
    )
    assert ns.command == "partner"
    assert ns.partner_cmd == "create"
    assert ns.slug == "resetdata"

    ns_login = parser.parse_args(["login", "list"])
    assert ns_login.command == "login"
    assert ns_login.rest == ["list"]


# ---- Full Postgres integration tests (auto-skipped when Postgres/psycopg is absent in CI) ----


def _pg_available() -> str | None:
    try:
        import psycopg  # noqa: F401
    except ImportError:
        return None
    url = (os.environ.get("NOTHINGUP_PG_TEST") or "postgresql://thorp@localhost:5434/thorp_test").strip()
    try:
        with socket.create_connection(("127.0.0.1", 5434), timeout=0.4):
            return url
    except OSError:
        return None


@pytest.fixture()
def pg_app(monkeypatch: pytest.MonkeyPatch):
    url = _pg_available()
    if not url:
        pytest.skip("Postgres test cluster on localhost:5434 not available")

    from nothingup.factory.server import create_app
    from nothingup.viable.s3_control import fitout_store

    monkeypatch.setenv("NOTHINGUP_PG", url)
    monkeypatch.setenv("THORP_PG", url)
    monkeypatch.setenv("NOTHINGUP_LOCAL", "0")
    monkeypatch.setenv("THORP_MODE", "internet")
    fitout_store.reset_engine()

    # Ensure database exists and is migrated to head
    import psycopg

    base_url = url.rsplit("/", 1)[0] + "/postgres"
    db_name = url.rsplit("/", 1)[1]
    with psycopg.connect(base_url, autocommit=True) as conn:
        exists = conn.execute("select 1 from pg_database where datname = %s", (db_name,)).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{db_name}"')
    fitout_store.migrate()

    inbox: list[mail.MailMessage] = []
    mail.set_test_sink(inbox.append)
    auth.clear_otp_rate_limits()
    auth.invalidate_cache()

    app = create_app(local_mode=False)
    try:
        yield app, inbox
    finally:
        mail.set_test_sink(None)
        auth.clear_otp_rate_limits()
        with store.session() as s:
            s.execute(text("delete from fleet.au_dc_nodes where node_id like 'test-%'"))
            s.execute(text("delete from public.org_invites where email like '%@test.invalid'"))
            s.execute(text("delete from public.orgs where slug like 'test-%'"))
            s.execute(text("delete from public.email_otp_codes where email like '%@test.invalid'"))
            s.execute(text("delete from public.dash_logins where email like '%@test.invalid' or username like 'test-%'"))
            s.commit()
        auth.invalidate_cache()


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_email_otp_lockout_signup_and_no_replay_pg(pg_app) -> None:
    app, inbox = pg_app
    email = f"builder-{time.time_ns()}@test.invalid"

    async def scenario():
        async with _client(app) as c:
            r = await c.post("/api/login/email/request", json={"email": email})
            assert r.status_code == 200
            body = r.json()
            assert body["sent"] is True and body["expires_in"] == 600 and body["is_new"] is True
            first_code = inbox[-1].meta["code"]
            assert "<a " not in inbox[-1].html

            wrong = "000000" if first_code != "000000" else "999999"
            for _ in range(5):
                bad = await c.post("/api/login/email/verify", json={"email": email, "code": wrong})
                assert bad.status_code == 401
            # Locked after 5 wrong attempts
            assert (await c.post("/api/login/email/verify", json={"email": email, "code": first_code})).status_code == 401

            # Fresh code succeeds, creates builder, sets cookie, cannot be replayed
            assert (await c.post("/api/login/email/request", json={"email": email})).status_code == 200
            fresh = inbox[-1].meta["code"]
            ok = await c.post(
                "/api/login/email/verify",
                json={"email": email, "code": fresh, "username": "test-eng-builder"},
            )
            assert ok.status_code == 200
            data = ok.json()
            assert data["logged_in"] is True
            assert data["username"] == "test-eng-builder"
            assert data["email"] == email
            assert data["role"] == "builder"
            assert "HttpOnly" in ok.headers.get("set-cookie", "")
            assert "SameSite=Lax" in ok.headers.get("set-cookie", "")

            assert (await c.post("/api/login/email/verify", json={"email": email, "code": fresh})).status_code == 401

            me = await c.get("/api/login")
            assert me.status_code == 200 and me.json()["email"] == email

    _run(scenario())


def test_partner_portal_rbac_api_keys_v1_and_governance_pg(pg_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, inbox = pg_app
    slug = f"test-dc-{time.time_ns()}"
    admin_email = f"admin-{time.time_ns()}@test.invalid"
    viewer_email = f"viewer-{time.time_ns()}@test.invalid"

    # Provision DC partner org via CLI
    rc = cli.main(
        [
            "partner",
            "create",
            "--name",
            "ResetData Engine",
            "--slug",
            slug,
            "--provider-id",
            slug,
            "--admin-email",
            admin_email,
        ]
    )
    assert rc == 0
    org = orgs.get_org(slug)
    assert org is not None
    org_id = org["id"]
    admin_token = inbox[-1].meta["invite_url"].split("invite=", 1)[1]

    # Seed node + governance epoch/proposal
    with store.session() as s:
        s.execute(
            text(
                "insert into fleet.au_dc_nodes "
                "(node_id, org_id, provider_id, operator, facility, host, gpu_model, gpu_count, gpus_active, "
                " status, pue, leased_by_run, gpu_hours_month, training_jobs_active, inference_jobs_active) "
                "values (:nid, cast(:oid as uuid), :pid, 'ResetData', 'Sydney', '10.0.0.10', 'H100 SXM', 8, 4, "
                " 'leased', 1.1, '70m@c29', 90.0, 1, 2)"
            ),
            {"nid": f"test-syd-h100-{time.time_ns()}", "oid": org_id, "pid": slug},
        )
        s.commit()

    provider_chamber.add_provider(slug, "ResetData Engine", f"%{slug}%")
    legacy_ballot_key = provider_chamber.issue_token(slug)
    if not provider_chamber.current_epoch():
        epoch = provider_chamber.open_epoch("Justin", days=7, budget=1000, work_days=30)
    else:
        epoch = provider_chamber.current_epoch()
    assert epoch is not None
    prop = provider_chamber.add_proposal("Justin", "Engine Proposal", "Expand AU compute")
    with store.session() as s:
        s.execute(
            text(
                "insert into metasystem.s5_provider_voice (epoch_id, provider_id, verified_units, credits) "
                "values (:e, :p, 500000, 100) "
                "on conflict (epoch_id, provider_id) do update set verified_units = 500000, credits = 100"
            ),
            {"e": epoch["epoch_id"], "p": slug},
        )
        s.commit()

    async def scenario():
        async with _client(app) as admin_c, _client(app) as viewer_c, _client(app) as anon_c:
            # Invite lookup + admin accept
            inv = await anon_c.get(f"/api/login/invite?token={admin_token}")
            assert inv.status_code == 200 and inv.json()["org_id"] == org_id

            assert (await admin_c.post("/api/login/email/request", json={"email": admin_email, "invite_token": admin_token})).status_code == 200
            v = await admin_c.post(
                "/api/login/email/verify",
                json={"email": admin_email, "code": inbox[-1].meta["code"], "invite_token": admin_token},
            )
            assert v.status_code == 200
            admin_handle = v.json()["username"]
            assert v.json()["role"] == "partner" and v.json()["active_org_id"] == org_id

            # Accepted invite returns 410
            assert (await anon_c.get(f"/api/login/invite?token={admin_token}")).status_code == 410

            # Partner overview
            ov = await admin_c.get(f"/api/partner/overview?org_id={org_id}")
            assert ov.status_code == 200
            ov_data = ov.json()
            assert ov_data["org"]["id"] == org_id
            assert ov_data["utilisation_pct"] == 50.0
            assert ov_data["credits_earned"] == 100
            assert len(ov_data["nodes"]) == 1

            # Invite viewer + test RBAC
            inv_r = await admin_c.post(f"/api/partner/orgs/{org_id}/invites", json={"email": viewer_email, "role": "viewer"})
            assert inv_r.status_code == 200
            viewer_token = inbox[-1].meta["invite_url"].split("invite=", 1)[1]
            await viewer_c.post("/api/login/email/request", json={"email": viewer_email, "invite_token": viewer_token})
            assert (
                await viewer_c.post(
                    "/api/login/email/verify",
                    json={"email": viewer_email, "code": inbox[-1].meta["code"], "invite_token": viewer_token},
                )
            ).status_code == 200

            assert (await viewer_c.post(f"/api/partner/orgs/{org_id}/invites", json={"email": "x@test.invalid", "role": "viewer"})).status_code == 403
            members = (await admin_c.get(f"/api/partner/orgs/{org_id}/members")).json()["members"]
            by_email = {m["email"]: m for m in members}
            # Cannot demote or remove last admin
            assert (await admin_c.post(f"/api/partner/orgs/{org_id}/members/role", json={"member_id": by_email[admin_email]["id"], "role": "ops"})).status_code == 400
            assert (await admin_c.post(f"/api/partner/orgs/{org_id}/members/remove", json={"member_id": by_email[admin_email]["id"]})).status_code == 400

            # Scoped API keys + billing profile
            k_inf = (await admin_c.post("/api/settings/api-keys", json={"label": "inf", "scope": "inference"})).json()
            k_tr = (await admin_c.post("/api/settings/api-keys", json={"label": "tr", "scope": "training"})).json()
            assert (await anon_c.get("/api/settings/training_quota", headers={"Authorization": f"Bearer {k_inf['key']}"})).status_code == 403
            assert (await anon_c.get("/api/settings/training_quota", headers={"Authorization": f"Bearer {k_tr['key']}"})).status_code == 200
            assert (await admin_c.post("/api/settings/api-keys/revoke", json={"id": k_tr["info"]["id"]})).status_code == 200
            assert (await anon_c.get("/api/settings/training_quota", headers={"Authorization": f"Bearer {k_tr['key']}"})).status_code == 401

            bp = await admin_c.post("/api/settings/billing-profile", json={"country": "AU", "tax_id": "12 345 678 901"})
            assert bp.status_code == 200 and bp.json() == {"country": "AU", "tax_id": "12 345 678 901"}

            # Unified /api/v1/* cookie auth + auto-provisioned consent
            vsm = await admin_c.get("/api/v1/vsm")
            assert vsm.status_code == 200 and vsm.json()["handle"] == admin_handle
            assert (await admin_c.post("/api/v1/consent", json={"post_training": True, "terms": "v1"})).status_code == 200
            stored = memory.remember("au sovereign gpu", member=admin_handle)["stored"]
            assert len((await admin_c.get("/api/v1/memory")).json()["memories"]) == 1
            assert (await admin_c.post("/api/v1/memory/forget", json={"id": stored["id"]})).status_code == 200

            # Governance ballot via cookie (admin ok, viewer 403) + legacy token fallback
            b = await admin_c.post("/api/governance/ballot", json={"provider": slug})
            assert b.status_code == 200 and b.json()["credits"] == 100
            voted = await admin_c.post("/api/governance/vote", json={"provider": slug, "proposal": prop["id"], "votes": 4})
            assert voted.status_code == 200 and voted.json()["spent"] == 16
            assert (await viewer_c.post("/api/governance/ballot", json={"provider": slug})).status_code == 403
            assert (await anon_c.post("/api/governance/ballot", json={"provider": slug, "token": legacy_ballot_key})).status_code == 200

    _run(scenario())

    # Credentials file helper writes 0600
    creds = tmp_path / "creds.json"
    monkeypatch.setenv("NOTHINGUP_CREDENTIALS_PATH", str(creds))
    saved_path = auth.save_cli_credentials(api_url="https://nothingup.org", api_key="nu_live_test", scope="full", username="alice")
    assert Path(saved_path) == creds
    assert stat.S_IMODE(os.stat(creds).st_mode) == 0o600
    assert json.loads(creds.read_text(encoding="utf-8"))["api_key"] == "nu_live_test"
