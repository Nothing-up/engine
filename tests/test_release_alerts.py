"""Unit tests for Postgres/SQLite release-alert signups (`/api/public/release-alerts*`) and nothingup.org ACS email."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from nothingup.factory import release_alert_routes
from nothingup.factory.server import create_app
from nothingup.viable import local_desktop, mail


class _FakeResponse:
    status = 202

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_release_alert_confirmation_sends_from_nothingup_org_via_acs(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=15):  # noqa: ARG001
        captured.append(
            {
                "url": req.full_url,
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeResponse()

    fake_key = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    monkeypatch.setenv("THORP_MODE", "internet")
    monkeypatch.setenv("THORP_MAIL_PROVIDER", "")
    monkeypatch.setenv(
        "ACS_EMAIL_CONNECTION_STRING",
        f"endpoint=https://acs-nothingup-ause.australia.communication.azure.com/;accesskey={fake_key}",
    )
    monkeypatch.setenv("ACS_EMAIL_SENDER", "DoNotReply@nothingup.org")
    monkeypatch.setenv("NOTHINGUP_ALERTS_EMAIL_SENDER", "alerts@nothingup.org")
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("POSTMARK_SERVER_TOKEN", raising=False)
    monkeypatch.setattr(mail.urllib.request, "urlopen", fake_urlopen)
    mail.set_test_sink(None)

    transport = mail.send_release_alert_confirmation(
        email="reader@example.org",
        unsubscribe_token="tok_abc123",
    )

    assert transport == "acs"
    assert len(captured) == 1
    body = captured[0]["body"]
    assert body["senderAddress"] == "alerts@nothingup.org"
    assert body["recipients"]["to"] == [{"address": "reader@example.org"}]
    assert body["replyTo"] == [{"address": "justin@nothingup.org"}]
    assert "unsubscribe?token=tok_abc123" in body["content"]["plainText"]


@pytest.mark.anyio
async def test_release_alert_routes_subscribe_dedupe_unsubscribe_and_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[mail.MailMessage] = []
    mail.set_test_sink(sent.append)
    release_alert_routes.reset_rate_limiter()
    monkeypatch.setattr(local_desktop, "default_desktop_db_path", lambda: tmp_path / "factory.sqlite")

    try:
        app = create_app(local_mode=True)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Invalid email rejected
            bad = await client.post("/api/public/release-alerts", json={"email": "not-an-email", "source": "home"})
            assert bad.status_code == 400
            assert bad.json()["ok"] is False

            # 2. Honeypot bot silently accepted without storing or emailing
            bot = await client.post(
                "/api/public/release-alerts",
                json={"email": "bot@spam.example", "source": "home", "bot_field": "filled"},
            )
            assert bot.status_code == 200
            assert len(sent) == 0

            # 3. Valid signup persists & sends 1 confirmation email
            r1 = await client.post(
                "/api/public/release-alerts",
                json={"email": "Builder@Example.ORG", "source": "bout-liquid-ai"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["ok"] is True
            assert d1["already_subscribed"] is False
            assert d1["confirm_sent"] is True
            assert len(sent) == 1
            assert sent[0].kind == "release_alert_confirm"
            assert sent[0].to == "Builder@Example.ORG"

            # 4. Duplicate case-insensitive signup deduplicates without sending a second email
            r2 = await client.post(
                "/api/public/release-alerts",
                json={"email": "builder@example.org", "source": "try"},
            )
            assert r2.status_code == 200
            assert r2.json()["already_subscribed"] is True
            assert len(sent) == 1

            # 5. Operator list + stats shows 1 subscriber attributed to bout-liquid-ai
            r_list = await client.get("/api/release-alerts")
            assert r_list.status_code == 200
            payload = r_list.json()
            assert payload["stats"] == {
                "subscribed": 1,
                "unsubscribed": 0,
                "by_source": {"bout-liquid-ai": 1},
            }
            assert len(payload["subscribers"]) == 1

            # 6. 1-click unsubscribe works cleanly
            unsub_url = sent[0].meta["unsubscribe_url"]
            token = unsub_url.split("token=")[-1]
            r_unsub = await client.get(f"/api/public/release-alerts/unsubscribe?token={token}")
            assert r_unsub.status_code == 200
            assert "Unsubscribed" in r_unsub.text

            r_list2 = await client.get("/api/release-alerts")
            assert r_list2.json()["stats"]["subscribed"] == 0
            assert r_list2.json()["stats"]["unsubscribed"] == 1

            # 7. Re-subscribing flips status back to subscribed and issues a fresh confirmation
            r3 = await client.post(
                "/api/public/release-alerts",
                json={"email": "builder@example.org", "source": "try"},
            )
            assert r3.status_code == 200
            assert r3.json()["already_subscribed"] is False
            assert len(sent) == 2
    finally:
        mail.set_test_sink(None)
        release_alert_routes.reset_rate_limiter()
