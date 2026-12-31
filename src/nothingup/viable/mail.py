"""Transactional email delivery for unified auth (6-digit login codes & Data Centre Partner invites).

Provider selection via environment variables:
- `RESEND_API_KEY`: sends via Resend (`https://api.resend.com/emails`)
- `POSTMARK_SERVER_TOKEN`: sends via Postmark (`https://api.postmarkapp.com/email`)
- `ACS_EMAIL_ENDPOINT` + `ACS_EMAIL_ACCESS_KEY`: sends via Azure Communication Services Email REST API
- Local dev fallback: when no mail provider is configured and `THORP_MODE` is not `internet`,
  prints the 6-digit code or invite URL to stdout and logs it so local testing works offline.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import format_datetime
from urllib.parse import quote, urlparse

log = logging.getLogger("nothingup.viable.mail")

DEFAULT_SITE_URL = "https://nothingup.org"
DEFAULT_MAIL_FROM = "Nothing Up <auth@nothingup.org>"
DEFAULT_ACS_EMAIL_SENDER = "DoNotReply@nothingup.org"


@dataclass(frozen=True, slots=True)
class MailMessage:
    to: str
    subject: str
    text: str
    html: str
    kind: str  # "otp" | "partner_invite" | "partner_inquiry" | "partner_receipt" | "release_alert_confirm"
    meta: dict[str, str]
    reply_to: str | None = None
    sender_override: str | None = None


DEFAULT_PARTNER_NOTIFY_EMAIL = "justin@nothingup.org"


def partner_notify_email() -> str:
    return (os.environ.get("PARTNER_NOTIFY_EMAIL") or DEFAULT_PARTNER_NOTIFY_EMAIL).strip()


# Optional sink hook for unit/integration tests (when set, captures every outgoing MailMessage).
_TEST_SINK: Callable[[MailMessage], None] | None = None


def set_test_sink(sink: Callable[[MailMessage], None] | None) -> None:
    """Install (or clear with `None`) a test callback that intercepts all outgoing emails."""
    global _TEST_SINK
    _TEST_SINK = sink


def site_url() -> str:
    return (os.environ.get("SITE_URL") or DEFAULT_SITE_URL).strip().rstrip("/")


def mail_from() -> str:
    return (os.environ.get("THORP_MAIL_FROM") or os.environ.get("MAIL_FROM") or DEFAULT_MAIL_FROM).strip()


def _is_internet_mode() -> bool:
    return (os.environ.get("THORP_MODE") or "local").strip().lower() == "internet"


def _send_resend(msg: MailMessage, api_key: str) -> None:
    body: dict[str, object] = {
        "from": mail_from(),
        "to": [msg.to],
        "subject": msg.subject,
        "text": msg.text,
        "html": msg.html,
    }
    if msg.reply_to:
        body["reply_to"] = msg.reply_to
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.resend.com/emails",
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "thorp-dash/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status >= 300:
            raise RuntimeError(f"Resend returned HTTP {resp.status}")


def _send_postmark(msg: MailMessage, server_token: str) -> None:
    body: dict[str, object] = {
        "From": mail_from(),
        "To": msg.to,
        "Subject": msg.subject,
        "TextBody": msg.text,
        "HtmlBody": msg.html,
        "MessageStream": os.environ.get("POSTMARK_STREAM") or "outbound",
    }
    if msg.reply_to:
        body["ReplyTo"] = msg.reply_to
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.postmarkapp.com/email",
        data=payload,
        method="POST",
        headers={
            "X-Postmark-Server-Token": server_token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status >= 300:
            raise RuntimeError(f"Postmark returned HTTP {resp.status}")


def acs_sender_address(msg: MailMessage | None = None) -> str:
    """Resolve the verified Azure Communication Services sender address for Nothing Up emails.

    Defaults to `DoNotReply@nothingup.org` (never a Demiton domain). Logs a warning if an
    environment override points outside `nothingup.org` in internet mode.
    """
    raw = (
        (msg.sender_override if msg and msg.sender_override else "")
        or os.environ.get("ACS_EMAIL_SENDER")
        or mail_from()
        or DEFAULT_ACS_EMAIL_SENDER
    ).strip()
    if "<" in raw and ">" in raw:
        raw = raw.split("<", 1)[1].split(">", 1)[0].strip()
    sender = raw or DEFAULT_ACS_EMAIL_SENDER
    domain = sender.rsplit("@", 1)[-1].lower() if "@" in sender else ""
    if _is_internet_mode() and domain and domain != "nothingup.org":
        log.warning(
            "ACS_EMAIL_SENDER=%s is not on nothingup.org — Nothing Up emails should use a verified @nothingup.org sender",
            sender,
            extra={"event": "mail.non_nothingup_sender", "sender": sender},
        )
    return sender


def _send_acs(msg: MailMessage, endpoint: str, access_key: str) -> None:
    """Send via Azure Communication Services Email REST API (HMAC-SHA256 signed request)."""
    base = endpoint.strip().rstrip("/")
    path_and_query = "/emails:send?api-version=2023-03-31"
    url = f"{base}{path_and_query}"
    sender = acs_sender_address(msg)
    acs_payload: dict[str, object] = {
        "senderAddress": sender,
        "content": {
            "subject": msg.subject,
            "plainText": msg.text,
            "html": msg.html,
        },
        "recipients": {"to": [{"address": msg.to}]},
    }
    if msg.reply_to:
        acs_payload["replyTo"] = [{"address": msg.reply_to}]
    body_bytes = json.dumps(acs_payload).encode("utf-8")
    date_hdr = format_datetime(datetime.now(UTC), usegmt=True)
    content_hash = base64.b64encode(hashlib.sha256(body_bytes).digest()).decode("ascii")
    host = urlparse(base).netloc
    string_to_sign = f"POST\n{path_and_query}\n{date_hdr};{host};{content_hash}"
    sig = base64.b64encode(
        hmac.new(base64.b64decode(access_key), string_to_sign.encode("utf-8"), hashlib.sha256).digest()
    ).decode("ascii")
    req = urllib.request.Request(
        url,
        data=body_bytes,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-ms-date": date_hdr,
            "x-ms-content-sha256": content_hash,
            "Authorization": f"HMAC-SHA256 SignedHeaders=x-ms-date;host;x-ms-content-sha256&Signature={sig}",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status >= 300:
            raise RuntimeError(f"Azure Communication Services returned HTTP {resp.status}")


def _parse_acs_connection_string(conn_str: str) -> tuple[str, str]:
    endpoint = ""
    access_key = ""
    for part in conn_str.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        kl = k.strip().lower()
        if kl == "endpoint":
            endpoint = v.strip()
        elif kl == "accesskey":
            access_key = v.strip()
    return endpoint, access_key


def send(msg: MailMessage) -> str:
    """Deliver `msg` via the configured provider (or stdout in local mode). Returns the transport name."""
    if _TEST_SINK is not None:
        _TEST_SINK(msg)
        return "test-sink"

    provider = (os.environ.get("THORP_MAIL_PROVIDER") or "").strip().lower()
    resend_key = (os.environ.get("RESEND_API_KEY") or "").strip()
    postmark_token = (os.environ.get("POSTMARK_SERVER_TOKEN") or "").strip()
    acs_endpoint = (os.environ.get("ACS_EMAIL_ENDPOINT") or "").strip()
    acs_key = (os.environ.get("ACS_EMAIL_ACCESS_KEY") or "").strip()
    if not (acs_endpoint and acs_key):
        acs_conn = (os.environ.get("ACS_EMAIL_CONNECTION_STRING") or "").strip()
        if acs_conn:
            parsed_ep, parsed_key = _parse_acs_connection_string(acs_conn)
            acs_endpoint = acs_endpoint or parsed_ep
            acs_key = acs_key or parsed_key

    if (provider in ("", "acs")) and acs_endpoint and acs_key:
        _send_acs(msg, acs_endpoint, acs_key)
        return "acs"
    if (provider in ("", "resend")) and resend_key:
        _send_resend(msg, resend_key)
        return "resend"
    if (provider in ("", "postmark")) and postmark_token:
        _send_postmark(msg, postmark_token)
        return "postmark"

    if not _is_internet_mode() or provider == "stdout":
        log.info(
            "mail [local stdout] kind=%s to=%s subject=%r meta=%s",
            msg.kind,
            msg.to,
            msg.subject,
            msg.meta,
            extra={"event": "mail.local_fallback", "kind": msg.kind, "to": msg.to},
        )
        print(f"\n[thorp mail] To: {msg.to}\n[thorp mail] Subject: {msg.subject}\n{msg.text}\n", flush=True)
        return "stdout"

    raise RuntimeError(
        "no transactional mail provider is configured (set RESEND_API_KEY, POSTMARK_SERVER_TOKEN, "
        "or ACS_EMAIL_ENDPOINT + ACS_EMAIL_ACCESS_KEY)"
    )


def send_login_code(email: str, code: str, *, expires_minutes: int = 10) -> str:
    """Send a 6-digit verification code email with NO clickable login link (immune to email link scanners)."""
    clean_code = str(code).strip()
    subject = f"{clean_code} is your Nothing Up sign-in code"
    text_body = (
        f"Your Nothing Up sign-in code is:\n\n"
        f"    {clean_code}\n\n"
        f"Enter this 6-digit code in the sign-in form. It expires in {expires_minutes} minutes "
        f"and can only be used once.\n\n"
        f"If you did not request this code, you can safely ignore this email."
    )
    html_body = (
        "<!doctype html><html><body style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "color:#1c1917;background:#fafaf9;padding:24px;\">"
        "<div style=\"max-width:460px;margin:0 auto;background:#ffffff;border:1px solid #e7e5e4;border-radius:10px;padding:28px;\">"
        "<h2 style=\"margin:0 0 12px;font-size:20px;\">Your Nothing Up sign-in code</h2>"
        "<p style=\"margin:0 0 18px;color:#57534e;font-size:15px;line-height:1.5;\">"
        "Enter this 6-digit code in your browser to finish signing in:"
        "</p>"
        f"<div style=\"font-size:32px;font-weight:700;letter-spacing:0.28em;text-align:center;"
        f"padding:14px 16px;background:#f5f5f4;border-radius:8px;color:#0c0a09;margin:0 0 18px;\">"
        f"{html.escape(clean_code)}</div>"
        f"<p style=\"margin:0;color:#78716c;font-size:13px;line-height:1.5;\">"
        f"This code expires in {int(expires_minutes)} minutes and works once. "
        f"If you didn&rsquo;t request it, you can ignore this message."
        "</p></div></body></html>"
    )
    return send(
        MailMessage(
            to=email,
            subject=subject,
            text=text_body,
            html=html_body,
            kind="otp",
            meta={"code": clean_code},
        )
    )


def send_partner_invite(
    email: str,
    *,
    org_name: str,
    role: str,
    token: str,
    base_url: str | None = None,
) -> tuple[str, str]:
    """Send a Data Centre Partner invite email. Returns `(transport, invite_url)`."""
    role_label = {"admin": "Admin", "ops": "Ops", "viewer": "Viewer"}.get(role.lower(), role.title())
    base = (base_url or site_url()).rstrip("/")
    invite_url = f"{base}/login?invite={quote(token, safe='')}"
    subject = f"You're invited to {org_name} on Nothing Up"
    text_body = (
        f"You've been invited to join {org_name} as {role_label} on the Nothing Up Compute Partner Portal.\n\n"
        f"Open your invite link to sign in with a 6-digit email verification code (no password or SSO setup needed):\n\n"
        f"  {invite_url}\n\n"
        f"This invite expires in 7 days."
    )
    html_body = (
        "<!doctype html><html><body style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "color:#1c1917;background:#fafaf9;padding:24px;\">"
        "<div style=\"max-width:480px;margin:0 auto;background:#ffffff;border:1px solid #e7e5e4;border-radius:10px;padding:28px;\">"
        f"<h2 style=\"margin:0 0 12px;font-size:20px;\">Join {html.escape(org_name)} on Nothing Up</h2>"
        f"<p style=\"margin:0 0 18px;color:#57534e;font-size:15px;line-height:1.5;\">"
        f"You&rsquo;ve been invited as <strong>{html.escape(role_label)}</strong> to the Compute Partner Portal "
        f"for <strong>{html.escape(org_name)}</strong>."
        "</p>"
        f"<p style=\"margin:0 0 20px;\"><a href=\"{html.escape(invite_url)}\" "
        "style=\"display:inline-block;background:#0c0a09;color:#ffffff;text-decoration:none;"
        "padding:10px 18px;border-radius:6px;font-weight:600;font-size:14px;\">"
        "Accept invite &amp; sign in &rarr;</a></p>"
        f"<p style=\"margin:0 0 8px;color:#78716c;font-size:13px;word-break:break-all;\">{html.escape(invite_url)}</p>"
        "<p style=\"margin:0;color:#78716c;font-size:13px;line-height:1.5;\">"
        "You&rsquo;ll verify with a 6-digit code sent to your work email — no corporate SSO integration needed. "
        "This link expires in 7 days."
        "</p></div></body></html>"
    )
    transport = send(
        MailMessage(
            to=email,
            subject=subject,
            text=text_body,
            html=html_body,
            kind="partner_invite",
            meta={"org_name": org_name, "role": role, "invite_url": invite_url},
        )
    )
    return transport, invite_url


def send_compute_partner_inquiry(
    *,
    offer_id: int | str,
    name: str,
    contact: str,
    availability: str = "",
    location: str = "",
    hardware: str = "",
    gpus: int | None = None,
    notes: str = "",
    to_email: str | None = None,
    base_url: str | None = None,
) -> str:
    """Email a new `/partners/compute` inquiry to `PARTNER_NOTIFY_EMAIL` (default `justin@nothingup.org`)."""
    recipient = (to_email or partner_notify_email()).strip()
    base = (base_url or site_url()).rstrip("/")
    triage_url = f"{base}/partner"
    path_label = availability.strip() or "Compute Partnership"
    subject = f"[Compute Partner #{offer_id}] {name.strip()} — {path_label}"

    rows = [
        ("Proposal ID", f"#{offer_id}"),
        ("Organisation", name.strip()),
        ("Work Email", contact.strip()),
        ("Partnership Path", path_label),
    ]
    if location.strip():
        rows.append(("Facility & State", location.strip()))
    if hardware.strip():
        rows.append(("GPU / Cluster Spec", hardware.strip()))
    if gpus is not None and gpus > 0 and hardware.strip():
        rows.append(("Total GPUs", str(gpus)))
    if notes.strip():
        rows.append(("Notes", notes.strip()))

    text_lines = [
        f"New Australian Sovereign Compute Partner inquiry (#{offer_id})",
        "",
        *[f"{k}: {v}" for k, v in rows],
        "",
        f"Reply directly to this email to respond to {contact.strip()}.",
        f"Partner portal: {triage_url}",
    ]
    text_body = "\n".join(text_lines)

    html_rows = "".join(
        f"<tr><td style=\"padding:6px 12px 6px 0;color:#78716c;font-size:13px;vertical-align:top;white-space:nowrap;\">"
        f"{html.escape(k)}</td>"
        f"<td style=\"padding:6px 0;color:#0c0a09;font-size:14px;\">{html.escape(v)}</td></tr>"
        for k, v in rows
    )
    html_body = (
        "<!doctype html><html><body style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "color:#1c1917;background:#fafaf9;padding:24px;\">"
        "<div style=\"max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #e7e5e4;border-radius:10px;padding:28px;\">"
        f"<h2 style=\"margin:0 0 14px;font-size:19px;\">New Compute Partner Inquiry #{html.escape(str(offer_id))}</h2>"
        f"<table style=\"width:100%;border-collapse:collapse;margin:0 0 18px;\">{html_rows}</table>"
        f"<p style=\"margin:0 0 10px;color:#57534e;font-size:13px;line-height:1.5;\">"
        f"Hit <strong>Reply</strong> to email <strong>{html.escape(contact.strip())}</strong> directly.</p>"
        f"<p style=\"margin:0;font-size:13px;\"><a href=\"{html.escape(triage_url)}\" "
        "style=\"color:#0c0a09;font-weight:600;\">Open Compute Partner Portal &rarr;</a></p>"
        "</div></body></html>"
    )
    reply_addr = contact.strip() if "@" in contact else None
    return send(
        MailMessage(
            to=recipient,
            subject=subject,
            text=text_body,
            html=html_body,
            kind="partner_inquiry",
            meta={
                "offer_id": str(offer_id),
                "name": name.strip(),
                "contact": contact.strip(),
                "availability": path_label,
            },
            reply_to=reply_addr,
        )
    )


def send_compute_partner_receipt(
    *,
    offer_id: int | str,
    name: str,
    contact: str,
    availability: str = "",
    base_url: str | None = None,
) -> str:
    """Send a short acknowledgement email to the compute partner who submitted the form."""
    recipient = contact.strip()
    base = (base_url or site_url()).rstrip("/")
    path_label = availability.strip() or "Compute Partnership"
    notify_addr = partner_notify_email()
    subject = f"Received: Nothing Up compute partnership proposal #{offer_id}"
    text_body = (
        f"Hi {name.strip()},\n\n"
        f"We've received your compute partnership proposal (#{offer_id}) for {path_label}.\n\n"
        f"Our infrastructure team will follow up within 48 hours to coordinate next steps. "
        f"You can reply directly to this email if you'd like to share additional details.\n\n"
        f"— Nothing Up\n{base}/partners/compute"
    )
    html_body = (
        "<!doctype html><html><body style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "color:#1c1917;background:#fafaf9;padding:24px;\">"
        "<div style=\"max-width:520px;margin:0 auto;background:#ffffff;border:1px solid #e7e5e4;border-radius:10px;padding:28px;\">"
        f"<h2 style=\"margin:0 0 12px;font-size:19px;\">Proposal #{html.escape(str(offer_id))} received</h2>"
        f"<p style=\"margin:0 0 14px;color:#57534e;font-size:15px;line-height:1.5;\">"
        f"Thanks, <strong>{html.escape(name.strip())}</strong> &mdash; we&rsquo;ve recorded your proposal for "
        f"<strong>{html.escape(path_label)}</strong>."
        "</p>"
        "<p style=\"margin:0 0 16px;color:#57534e;font-size:14px;line-height:1.5;\">"
        "Our infrastructure team will follow up within 48 hours to schedule preflight or Cohort 1 setup. "
        "Reply directly to this email anytime with extra notes."
        "</p>"
        f"<p style=\"margin:0;color:#78716c;font-size:13px;\">&mdash; Nothing Up &middot; "
        f"<a href=\"{html.escape(base + '/partners/compute')}\" style=\"color:#57534e;\">Compute Partners</a></p>"
        "</div></body></html>"
    )
    return send(
        MailMessage(
            to=recipient,
            subject=subject,
            text=text_body,
            html=html_body,
            kind="partner_receipt",
            meta={"offer_id": str(offer_id), "name": name.strip()},
            reply_to=notify_addr,
        )
    )


def send_release_alert_confirmation(
    *,
    email: str,
    unsubscribe_token: str,
    base_url: str | None = None,
) -> str:
    """Send a crisp confirmation email from `@nothingup.org` with a 1-click unsubscribe link."""
    recipient = email.strip()
    base = (base_url or site_url()).rstrip("/")
    unsub_url = f"{base}/api/public/release-alerts/unsubscribe?token={quote(unsubscribe_token, safe='')}"
    alerts_sender = (os.environ.get("NOTHINGUP_ALERTS_EMAIL_SENDER") or "").strip() or None
    subject = "You’re on the Nothing Up release list"
    text_body = (
        "You’re subscribed to Nothing Up release alerts.\n\n"
        "We only send plain-text notes when a new signed model (starting with Ostrom), "
        "a new Harbour Bout, or a major Factory release ships. No newsletters, no trackers.\n\n"
        f"Try Ned Kelly live in your browser: {base}/try\n"
        f"Inspect the 9–0 Fight Card & receipts: {base}/models/ned-kelly/leaderboard\n"
        f"Follow Ostrom’s live Phase B trials: {base}/models/ostrom\n\n"
        f"Unsubscribe in one click anytime: {unsub_url}\n"
        "— Nothing Up (nothingup.org)\n"
    )
    html_body = (
        "<!doctype html><html><body style=\"font-family:Georgia,'Times New Roman',serif;"
        "color:#1c1917;background:#fafaf9;padding:24px;\">"
        "<div style=\"max-width:520px;margin:0 auto;background:#ffffff;border:1px solid #d6c5a3;"
        "border-radius:10px;padding:28px;\">"
        "<p style=\"margin:0 0 6px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "font-size:11px;letter-spacing:0.08em;text-transform:uppercase;color:#9e6f22;\">"
        "Nothing Up &middot; Release Alerts</p>"
        "<h2 style=\"margin:0 0 12px;font-size:21px;color:#0c0a09;\">You&rsquo;re on the list</h2>"
        "<p style=\"margin:0 0 14px;color:#44403c;font-size:15px;line-height:1.55;\">"
        "We only email when a new signed model (starting with <strong>Ostrom</strong>), "
        "a new Harbour Bout, or a major Apache-2.0 Factory release ships. Zero trackers."
        "</p>"
        f"<p style=\"margin:0 0 18px;\">"
        f"<a href=\"{html.escape(base + '/try')}\" "
        "style=\"display:inline-block;background:#0c0a09;color:#ffffff;text-decoration:none;"
        "padding:10px 16px;border-radius:6px;font-family:-apple-system,sans-serif;font-weight:600;font-size:14px;\">"
        "Try Ned Kelly Live &rarr;</a></p>"
        f"<p style=\"margin:0 0 12px;font-family:-apple-system,sans-serif;font-size:13px;\">"
        f"<a href=\"{html.escape(base + '/models/ned-kelly/leaderboard')}\" style=\"color:#9e6f22;\">9&ndash;0 Fight Card &amp; receipts</a>"
        f" &middot; "
        f"<a href=\"{html.escape(base + '/models/ostrom')}\" style=\"color:#9e6f22;\">Follow Ostrom training live</a></p>"
        f"<p style=\"margin:0;color:#78716c;font-family:-apple-system,sans-serif;font-size:12px;line-height:1.5;\">"
        f"Sent from nothingup.org &middot; "
        f"<a href=\"{html.escape(unsub_url)}\" style=\"color:#57534e;\">Unsubscribe in one click</a>"
        "</p></div></body></html>"
    )
    return send(
        MailMessage(
            to=recipient,
            subject=subject,
            text=text_body,
            html=html_body,
            kind="release_alert_confirm",
            meta={"unsubscribe_url": unsub_url},
            reply_to=partner_notify_email(),
            sender_override=alerts_sender,
        )
    )
