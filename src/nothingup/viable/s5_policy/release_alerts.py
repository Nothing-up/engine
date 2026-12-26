"""Postgres persistence for public release-alert subscribers (`metasystem.s4_release_alerts`).

Minimal, zero-tracking schema: stores only the email address, canonical lowercased key,
originating page source tag (e.g. `home`, `try`, `bout-liquid-ai`), subscription status,
timestamps, and a cryptographic 1-click unsubscribe token. No IP addresses, user agents,
or behavioural tracking fields are persisted.
"""

from __future__ import annotations

import re
import secrets
from typing import Any

from sqlalchemy import text

from nothingup.viable import store

EMAIL_RE = re.compile(r"^[^\s@<>()\"',;:\\/\[\]]+@[^\s@<>()\"',;:\\/\[\]]+\.[^\s@<>()\"',;:\\/\[\]]{2,}$")
MAX_EMAIL_LEN = 254
MAX_SOURCE_LEN = 64
STATUSES = ("subscribed", "unsubscribed")


def normalize_email(raw: str) -> tuple[str, str]:
    """Validate and normalize an email address, returning `(display_email, email_lower)`."""
    cleaned = (raw or "").strip()
    if not cleaned or len(cleaned) > MAX_EMAIL_LEN or not EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address.")
    return cleaned, cleaned.lower()


def normalize_source(raw: str | None) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._:-]+", "-", (raw or "site").strip())[:MAX_SOURCE_LEN].strip("-")
    return cleaned or "site"


def _row_to_dict(row: Any) -> dict[str, Any]:
    m = dict(row._mapping)
    for k in ("subscribed_at", "unsubscribed_at"):
        if m.get(k) is not None and hasattr(m[k], "isoformat"):
            m[k] = m[k].isoformat()
    return m


def subscribe(*, email: str, source: str = "site") -> dict[str, Any]:
    """Idempotently subscribe (or re-subscribe) an email in `metasystem.s4_release_alerts`."""
    display_email, email_lower = normalize_email(email)
    clean_source = normalize_source(source)
    token = secrets.token_urlsafe(24)

    with store.session() as s:
        existing = s.execute(
            text("SELECT * FROM metasystem.s4_release_alerts WHERE email_lower = :el"),
            {"el": email_lower},
        ).first()
        if existing is not None:
            rec = _row_to_dict(existing)
            if rec["status"] == "subscribed":
                return {**rec, "already_subscribed": True}
            updated = s.execute(
                text(
                    "UPDATE metasystem.s4_release_alerts "
                    "SET email = :email, source = :source, status = 'subscribed', "
                    "subscribed_at = now(), unsubscribed_at = NULL, unsubscribe_token = :tok "
                    "WHERE email_lower = :el RETURNING *"
                ),
                {"email": display_email, "source": clean_source, "tok": token, "el": email_lower},
            ).one()
            return {**_row_to_dict(updated), "already_subscribed": False}

        inserted = s.execute(
            text(
                "INSERT INTO metasystem.s4_release_alerts (email, email_lower, source, unsubscribe_token, status) "
                "VALUES (:email, :el, :source, :tok, 'subscribed') RETURNING *"
            ),
            {"email": display_email, "el": email_lower, "source": clean_source, "tok": token},
        ).one()
        return {**_row_to_dict(inserted), "already_subscribed": False}


def mark_confirm_sent(subscriber_id: int) -> None:
    with store.session() as s:
        s.execute(
            text("UPDATE metasystem.s4_release_alerts SET confirm_sent = TRUE WHERE id = :id"),
            {"id": int(subscriber_id)},
        )


def unsubscribe(token: str) -> dict[str, Any] | None:
    clean_token = (token or "").strip()
    if not clean_token:
        return None
    with store.session() as s:
        got = s.execute(
            text(
                "UPDATE metasystem.s4_release_alerts "
                "SET status = 'unsubscribed', unsubscribed_at = now() "
                "WHERE unsubscribe_token = :tok RETURNING *"
            ),
            {"tok": clean_token},
        ).first()
    return _row_to_dict(got) if got is not None else None


def list_subscribers(status: str | None = "subscribed", limit: int = 5000) -> list[dict[str, Any]]:
    if status is not None and status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    lim = max(1, min(int(limit), 20_000))
    where = "WHERE status = :status" if status else ""
    with store.session() as s:
        rows = s.execute(
            text(
                f"SELECT id, email, source, status, subscribed_at, unsubscribed_at, confirm_sent "
                f"FROM metasystem.s4_release_alerts {where} ORDER BY subscribed_at DESC, id DESC LIMIT :lim"
            ),
            {"status": status, "lim": lim},
        ).all()
    return [_row_to_dict(r) for r in rows]


def stats() -> dict[str, Any]:
    with store.session() as s:
        counts = s.execute(
            text(
                "SELECT status, count(*)::int AS n FROM metasystem.s4_release_alerts GROUP BY status"
            )
        ).all()
        by_source = s.execute(
            text(
                "SELECT source, count(*)::int AS n FROM metasystem.s4_release_alerts "
                "WHERE status = 'subscribed' GROUP BY source ORDER BY n DESC, source ASC"
            )
        ).all()
    by_status = {r.status: int(r.n) for r in counts}
    return {
        "subscribed": by_status.get("subscribed", 0),
        "unsubscribed": by_status.get("unsubscribed", 0),
        "by_source": {r.source: int(r.n) for r in by_source},
    }
