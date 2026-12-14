"""Unit tests for Compute Partner intake (`/api/marketplace/offer*`) and Azure ACS email notifications."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from nothingup.factory.server import create_app
from nothingup.viable import local_desktop, mail


class _FakeResponse:
    status = 202

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_partner_inquiry_sends_via_azure_acs_to_justin(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=15):  # noqa: ARG001
        captured.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeResponse()

    fake_key = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    monkeypatch.setenv("THORP_MODE", "internet")
    monkeypatch.setenv("THORP_MAIL_PROVIDER", "")
    monkeypatch.setenv(
        "ACS_EMAIL_CONNECTION_STRING",
        f"endpoint=https://demiton-acs.australia.communication.azure.com/;accesskey={fake_key}",
    )
    monkeypatch.setenv("ACS_EMAIL_SENDER", "DoNotReply@nothingup.org")
    monkeypatch.delenv("PARTNER_NOTIFY_EMAIL", raising=False)
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("POSTMARK_SERVER_TOKEN", raising=False)
    monkeypatch.setattr(mail.urllib.request, "urlopen", fake_urlopen)
    mail.set_test_sink(None)

    transport = mail.send_compute_partner_inquiry(
        offer_id=42,
        name="ResetData",
        contact="ops@resetdata.com.au",
        availability="Slurm Mode B (Outbound Bridge)",
        location="AI-F1 Melbourne · VIC",
        hardware="16x NVIDIA H100 SXM",
        gpus=16,
        notes="Off-peak solar window",
    )

    assert transport == "acs"
    assert len(captured) == 1
    req = captured[0]
    assert req["url"] == "https://demiton-acs.australia.communication.azure.com/emails:send?api-version=2023-03-31"
    assert req["headers"]["authorization"].startswith("HMAC-SHA256 SignedHeaders=x-ms-date;host;x-ms-content-sha256&Signature=")
    body = req["body"]
    assert body["senderAddress"] == "DoNotReply@nothingup.org"
    assert body["recipients"]["to"] == [{"address": "justin@nothingup.org"}]
    assert body["replyTo"] == [{"address": "ops@resetdata.com.au"}]
    assert "[Compute Partner #42] ResetData" in body["content"]["subject"]
    assert "16x NVIDIA H100 SXM" in body["content"]["plainText"]
    assert "Off-peak solar window" in body["content"]["plainText"]


@pytest.mark.anyio
async def test_marketplace_offer_routes_persist_and_email_justin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[mail.MailMessage] = []
    mail.set_test_sink(sent.append)
    monkeypatch.delenv("PARTNER_NOTIFY_EMAIL", raising=False)
    monkeypatch.setattr(local_desktop, "default_desktop_db_path", lambda: tmp_path / "factory.sqlite")

    try:
        app = create_app(local_mode=True)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Idle GPU Harvesting proposal
            r1 = await client.post(
                "/api/marketplace/offer",
                json={
                    "name": "Firmus",
                    "contact": "infra@firmus.co",
                    "availability": "Slurm Mode B (Outbound Bridge)",
                    "location": "Launceston · TAS",
                    "hardware": "8x NVIDIA H200",
                    "gpus": 8,
                    "notes": "Hydro overnight window",
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["ok"] is True
            assert d1["id"] >= 1
            assert d1["notified"] is True
            assert d1["receipt_sent"] is True

            # Verify inquiry went to justin@nothingup.org and receipt went to submitter
            inquiries = [m for m in sent if m.kind == "partner_inquiry"]
            receipts = [m for m in sent if m.kind == "partner_receipt"]
            assert len(inquiries) == 1
            assert inquiries[0].to == "justin@nothingup.org"
            assert inquiries[0].reply_to == "infra@firmus.co"
            assert "8x NVIDIA H200" in inquiries[0].text
            assert len(receipts) == 1
            assert receipts[0].to == "infra@firmus.co"

            # 2. Cohort 1 Credit Grant proposal (no hardware/location fields required)
            r2 = await client.post(
                "/api/marketplace/offer",
                json={
                    "name": "NEXTDC",
                    "contact": "partnerships@nextdc.com",
                    "availability": "Cohort 1 Credit Grant (A$100k)",
                    "hardware": "",
                    "location": "",
                    "notes": "Interested in sponsoring 5 university teams",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["ok"] is True
            assert d2["notified"] is True

            # 3. List offers & triage status
            r_list = await client.get("/api/marketplace/offers")
            assert r_list.status_code == 200
            offers = r_list.json()["offers"]
            assert len(offers) == 2

            r_status = await client.post(
                "/api/marketplace/offers/status",
                json={"id": d1["id"], "status": "contacted"},
            )
            assert r_status.status_code == 200
            assert r_status.json()["offer"]["status"] == "contacted"
    finally:
        mail.set_test_sink(None)
