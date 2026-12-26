"""FastAPI router for public Postgres-backed release-alert signups (`/api/public/release-alerts*`).

Mounted by `nothingup.factory.server.create_app`:
  - `POST /api/public/release-alerts`             — public signup (rate-limited, honeypot-guarded,
                                                    deduplicated in Postgres `metasystem.s4_release_alerts`
                                                    or SQLite in local mode; sends welcome email from nothingup.org).
  - `GET  /api/public/release-alerts/unsubscribe` — public 1-click unsubscribe page via cryptographic token.
  - `GET  /api/release-alerts`                    — operator-only summary + subscriber list for release dispatches.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import secrets
import threading
import time
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from nothingup.factory.deps import client_ip, require_operator_dep
from nothingup.viable import local_desktop, mail
from nothingup.viable.s5_policy import release_alerts

log = logging.getLogger("nothingup.factory.release_alert_routes")

MAX_BODY_BYTES = 4_096
RATE_LIMIT_MAX = 10
RATE_LIMIT_WINDOW_S = 900.0
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, list[float]] = {}


def reset_rate_limiter() -> None:
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()


def _check_rate_limit(ip: str, *, now: float | None = None) -> bool:
    key = ip or "unknown"
    ts = time.monotonic() if now is None else now
    with _RATE_LOCK:
        recent = [t for t in _RATE_BUCKETS.get(key, []) if ts - t < RATE_LIMIT_WINDOW_S]
        if len(recent) >= RATE_LIMIT_MAX:
            _RATE_BUCKETS[key] = recent
            return False
        recent.append(ts)
        _RATE_BUCKETS[key] = recent
        if len(_RATE_BUCKETS) > 4096:
            stale = [k for k, v in _RATE_BUCKETS.items() if not v or ts - v[-1] >= RATE_LIMIT_WINDOW_S]
            for k in stale[:1024]:
                _RATE_BUCKETS.pop(k, None)
        return True


def _local_subscribe(*, email: str, source: str) -> dict[str, Any]:
    display_email, email_lower = release_alerts.normalize_email(email)
    clean_source = release_alerts.normalize_source(source)
    now = datetime.now(UTC).isoformat()
    token = secrets.token_urlsafe(24)

    with local_desktop._connect() as conn:
        existing = conn.execute(
            "SELECT * FROM release_alert_subscribers WHERE email_lower = ?",
            (email_lower,),
        ).fetchone()
        if existing is not None:
            rec = dict(existing)
            if rec["status"] == "subscribed":
                return {**rec, "already_subscribed": True}
            conn.execute(
                """
                UPDATE release_alert_subscribers
                SET email = ?, source = ?, status = 'subscribed',
                    subscribed_at = ?, unsubscribed_at = NULL, unsubscribe_token = ?
                WHERE email_lower = ?
                """,
                (display_email, clean_source, now, token, email_lower),
            )
            got = conn.execute(
                "SELECT * FROM release_alert_subscribers WHERE email_lower = ?",
                (email_lower,),
            ).fetchone()
            return {**dict(got), "already_subscribed": False}

        cur = conn.execute(
            """
            INSERT INTO release_alert_subscribers
                (email, email_lower, source, unsubscribe_token, status, subscribed_at, confirm_sent)
            VALUES (?, ?, ?, ?, 'subscribed', ?, 0)
            """,
            (display_email, email_lower, clean_source, token, now),
        )
        sub_id = int(cur.lastrowid or 1)
        got = conn.execute(
            "SELECT * FROM release_alert_subscribers WHERE id = ?",
            (sub_id,),
        ).fetchone()
    return {**dict(got), "already_subscribed": False}


def _local_mark_confirm_sent(sub_id: int) -> None:
    with local_desktop._connect() as conn:
        conn.execute("UPDATE release_alert_subscribers SET confirm_sent = 1 WHERE id = ?", (int(sub_id),))


def _local_unsubscribe(token: str) -> dict[str, Any] | None:
    clean = (token or "").strip()
    if not clean:
        return None
    now = datetime.now(UTC).isoformat()
    with local_desktop._connect() as conn:
        cur = conn.execute(
            "UPDATE release_alert_subscribers SET status = 'unsubscribed', unsubscribed_at = ? "
            "WHERE unsubscribe_token = ?",
            (now, clean),
        )
        if cur.rowcount == 0:
            return None
        got = conn.execute(
            "SELECT * FROM release_alert_subscribers WHERE unsubscribe_token = ?",
            (clean,),
        ).fetchone()
    return dict(got) if got is not None else None


def _local_list(status: str | None = "subscribed", limit: int = 5000) -> list[dict[str, Any]]:
    if status is not None and status not in release_alerts.STATUSES:
        raise ValueError(f"unknown status {status!r}")
    lim = max(1, min(int(limit), 20_000))
    with local_desktop._connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT id, email, source, status, subscribed_at, unsubscribed_at, confirm_sent "
                "FROM release_alert_subscribers WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, email, source, status, subscribed_at, unsubscribed_at, confirm_sent "
                "FROM release_alert_subscribers ORDER BY id DESC LIMIT ?",
                (lim,),
            ).fetchall()
    return [dict(r) for r in rows]


def _local_stats() -> dict[str, Any]:
    with local_desktop._connect() as conn:
        sc = conn.execute(
            "SELECT status, COUNT(*) AS n FROM release_alert_subscribers GROUP BY status"
        ).fetchall()
        src = conn.execute(
            "SELECT source, COUNT(*) AS n FROM release_alert_subscribers "
            "WHERE status = 'subscribed' GROUP BY source ORDER BY n DESC, source ASC"
        ).fetchall()
    by_status = {r["status"]: int(r["n"]) for r in sc}
    return {
        "subscribed": by_status.get("subscribed", 0),
        "unsubscribed": by_status.get("unsubscribed", 0),
        "by_source": {r["source"]: int(r["n"]) for r in src},
    }


def _persist_and_confirm(payload: dict[str, Any], *, local_mode: bool) -> dict[str, Any]:
    email = str(payload.get("email") or "")
    source = str(payload.get("source") or "site")
    if local_mode:
        rec = _local_subscribe(email=email, source=source)
    else:
        rec = release_alerts.subscribe(email=email, source=source)

    confirm_sent = False
    confirm_error = ""
    if not rec.get("already_subscribed"):
        try:
            mail.send_release_alert_confirmation(
                email=rec["email"],
                unsubscribe_token=rec["unsubscribe_token"],
            )
            confirm_sent = True
            if local_mode:
                _local_mark_confirm_sent(int(rec["id"]))
            else:
                release_alerts.mark_confirm_sent(int(rec["id"]))
        except Exception as exc:  # noqa: BLE001
            confirm_error = str(exc)
            log.warning(
                "release alert saved (id=%s) but confirmation email failed: %s",
                rec.get("id"),
                exc,
                extra={"event": "release_alerts.confirm_failed", "id": rec.get("id")},
            )

    return {
        "ok": True,
        "id": int(rec["id"]),
        "already_subscribed": bool(rec.get("already_subscribed")),
        "confirm_sent": confirm_sent,
        **({"confirm_note": confirm_error} if confirm_error else {}),
    }


def build_release_alert_router(*, local_mode: bool = False) -> APIRouter:
    router = APIRouter(tags=["release-alerts"])
    operator_guard = require_operator_dep(local_mode=local_mode)

    @router.post("/api/public/release-alerts")
    async def api_subscribe_release_alerts(request: Request) -> JSONResponse:
        ip = client_ip(request)
        if not _check_rate_limit(ip):
            return JSONResponse(
                {"ok": False, "error": "Too many requests from this address. Please try again in a few minutes."},
                status_code=429,
            )
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return JSONResponse({"ok": False, "error": "Request body too large."}, status_code=413)
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
        if not isinstance(data, dict):
            return JSONResponse({"ok": False, "error": "JSON object expected."}, status_code=400)

        # Silent honeypot trap for automated form bots
        if str(data.get("bot_field") or data.get("bot-field") or "").strip():
            return JSONResponse({"ok": True, "already_subscribed": False, "confirm_sent": False}, status_code=200)

        try:
            result = await asyncio.to_thread(_persist_and_confirm, data, local_mode=local_mode)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001
            log.exception("failed to persist release alert subscription")
            return JSONResponse({"ok": False, "error": f"Could not save subscription: {exc}"}, status_code=500)
        return JSONResponse(result, status_code=200)

    @router.get("/api/public/release-alerts/unsubscribe", response_class=HTMLResponse)
    async def api_unsubscribe_release_alerts(token: str = Query(default="")) -> HTMLResponse:
        rec = await asyncio.to_thread(
            _local_unsubscribe if local_mode else release_alerts.unsubscribe,
            token,
        )
        site = mail.site_url()
        if rec is None:
            return HTMLResponse(
                f"<!doctype html><html><body style='font-family:Georgia,serif;background:#0e1116;color:#eee6d8;padding:48px 20px;'>"
                f"<div style='max-width:480px;margin:0 auto;border:1px solid #c9933b;padding:28px;border-radius:8px;'>"
                f"<h1 style='margin-top:0;font-size:22px;color:#eab557;'>Link not found</h1>"
                f"<p>This unsubscribe link is invalid or has already been replaced.</p>"
                f"<p><a href='{html.escape(site)}' style='color:#eab557;'>Return to Nothing Up &rarr;</a></p>"
                f"</div></body></html>",
                status_code=404,
            )
        return HTMLResponse(
            f"<!doctype html><html><body style='font-family:Georgia,serif;background:#0e1116;color:#eee6d8;padding:48px 20px;'>"
            f"<div style='max-width:480px;margin:0 auto;border:1px solid #c9933b;padding:28px;border-radius:8px;'>"
            f"<h1 style='margin-top:0;font-size:22px;color:#eab557;'>Unsubscribed</h1>"
            f"<p><strong>{html.escape(rec['email'])}</strong> has been removed from Nothing Up release alerts. "
            f"You won&rsquo;t receive any further release notices.</p>"
            f"<p><a href='{html.escape(site)}' style='color:#eab557;'>Return to Nothing Up &rarr;</a></p>"
            f"</div></body></html>",
            status_code=200,
        )

    @router.get("/api/release-alerts")
    async def api_list_release_alerts(
        status: str | None = Query(default="subscribed"),
        limit: int = Query(default=5000, ge=1, le=20_000),
        _operator: str = Depends(operator_guard),
    ) -> JSONResponse:
        clean_status = status if status in release_alerts.STATUSES else None
        if local_mode:
            rows = await asyncio.to_thread(_local_list, clean_status, limit)
            summary = await asyncio.to_thread(_local_stats)
        else:
            rows = await asyncio.to_thread(release_alerts.list_subscribers, clean_status, limit)
            summary = await asyncio.to_thread(release_alerts.stats)
        return JSONResponse({"ok": True, "stats": summary, "subscribers": rows}, status_code=200)

    return router
