"""FastAPI router for Compute Partner / Marketplace intake offers (`/api/marketplace/offer*`).

Mounted by `nothingup.factory.server.create_app`:
  - `POST /api/marketplace/offer`         — public compute partnership / idle GPU proposal intake;
                                            persists to Postgres `metasystem.s4_compute_supply`
                                            (or local SQLite in standalone mode) and emails
                                            `PARTNER_NOTIFY_EMAIL` (default `justin@nothingup.org`)
                                            using `nothingup.viable.mail` (Azure Communication Services / Resend / Postmark).
  - `GET  /api/marketplace/offers`        — operator-only list of recorded offers for Provider Chamber triage.
  - `POST /api/marketplace/offers/status` — operator-only status transition (`new|contacted|onboarded|declined`).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nothingup.factory.deps import require_operator, resolve_caller
from nothingup.viable import local_desktop, mail
from nothingup.viable.s5_policy import compute_supply

log = logging.getLogger("nothingup.factory.marketplace_routes")


def _caller(request: Request, *, local_mode: bool) -> str | None:
    return resolve_caller(request, local_mode=local_mode)


def _require_operator(request: Request, *, local_mode: bool) -> str:
    return require_operator(request, local_mode=local_mode)


def _local_conn():
    return local_desktop._connect()


def _local_add(
    *,
    name: str,
    contact: str,
    hardware: str,
    gpus: int,
    availability: str,
    location: str,
    notes: str,
) -> dict[str, Any]:
    row = compute_supply.check(name=name, contact=contact, hardware=hardware, gpus=gpus)
    created_at = datetime.now(UTC).isoformat()
    with _local_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO compute_supply_offers (name, contact, hardware, gpus, availability, location, notes, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'new', ?)
            """,
            (
                row["name"],
                row["contact"],
                row["hardware"],
                row["gpus"],
                availability.strip(),
                location.strip(),
                notes.strip(),
                created_at,
            ),
        )
        offer_id = int(cur.lastrowid or 1)
        got = conn.execute("SELECT * FROM compute_supply_offers WHERE id = ?", (offer_id,)).fetchone()
    return dict(got) if got is not None else {
        "id": offer_id,
        **row,
        "availability": availability.strip(),
        "location": location.strip(),
        "notes": notes.strip(),
        "status": "new",
        "created_at": created_at,
    }


def _local_rows(status: str | None = None) -> list[dict[str, Any]]:
    if status is not None and status not in compute_supply.STATUSES:
        raise ValueError(f"no such status {status!r}")
    with _local_conn() as conn:
        if status:
            got = conn.execute(
                "SELECT * FROM compute_supply_offers WHERE status = ? ORDER BY id DESC LIMIT 500",
                (status,),
            ).fetchall()
        else:
            got = conn.execute(
                "SELECT * FROM compute_supply_offers ORDER BY id DESC LIMIT 500",
            ).fetchall()
    return [dict(r) for r in got]


def _local_set_status(offer_id: int, status: str) -> dict[str, Any]:
    if status not in compute_supply.STATUSES:
        raise ValueError(f"no such status {status!r}: {', '.join(compute_supply.STATUSES)}")
    with _local_conn() as conn:
        cur = conn.execute(
            "UPDATE compute_supply_offers SET status = ? WHERE id = ?",
            (status, int(offer_id)),
        )
        if cur.rowcount == 0:
            raise ValueError(f"no offer {offer_id}")
        got = conn.execute("SELECT * FROM compute_supply_offers WHERE id = ?", (int(offer_id),)).fetchone()
    return dict(got) if got is not None else {"id": int(offer_id), "status": status}


def _persist_and_notify(body: dict[str, Any], *, local_mode: bool) -> dict[str, Any]:
    name = str(body.get("name") or "").strip()
    contact = str(body.get("contact") or "").strip()
    availability = str(body.get("availability") or "").strip()
    location = str(body.get("location") or "").strip()
    notes = str(body.get("notes") or "").strip()
    raw_hardware = str(body.get("hardware") or "").strip()
    is_credit_only = "credit" in availability.lower() and "hybrid" not in availability.lower()
    hardware = raw_hardware or (availability if is_credit_only else "") or ("Cohort 1 Credit Grant" if is_credit_only else "")
    raw_gpus = body.get("gpus")
    try:
        gpus = max(1, int(raw_gpus)) if raw_gpus not in (None, "") else 1
    except (TypeError, ValueError):
        gpus = 1

    if not name:
        raise ValueError("Organisation / operator name is required.")
    if not contact:
        raise ValueError("Work email is required.")
    if not hardware:
        raise ValueError("GPU model / cluster spec is required.")

    if local_mode:
        offer = _local_add(
            name=name,
            contact=contact,
            hardware=hardware,
            gpus=gpus,
            availability=availability,
            location=location,
            notes=notes,
        )
    else:
        offer = compute_supply.add(
            name=name,
            contact=contact,
            hardware=hardware,
            gpus=gpus,
            availability=availability,
            location=location,
            notes=notes,
        )

    offer_id = offer.get("id", 1)
    notified = False
    notify_transport: str | None = None
    try:
        notify_transport = mail.send_compute_partner_inquiry(
            offer_id=offer_id,
            name=name,
            contact=contact,
            availability=availability,
            location=location,
            hardware=raw_hardware,
            gpus=gpus if raw_hardware else None,
            notes=notes,
        )
        notified = True
    except Exception:  # noqa: BLE001
        log.exception("Failed to send compute partner notification email for offer #%s", offer_id)

    receipt_sent = False
    if "@" in contact:
        try:
            mail.send_compute_partner_receipt(
                offer_id=offer_id,
                name=name,
                contact=contact,
                availability=availability,
            )
            receipt_sent = True
        except Exception:  # noqa: BLE001
            log.warning("Could not send partner receipt email for offer #%s", offer_id, exc_info=True)

    return {
        "ok": True,
        "id": offer_id,
        "offer": offer,
        "notified": notified,
        "notify_transport": notify_transport,
        "receipt_sent": receipt_sent,
    }


def build_marketplace_router(*, local_mode: bool) -> APIRouter:
    router = APIRouter(prefix="/api/marketplace", tags=["marketplace"])

    @router.post("/offer")
    async def api_marketplace_offer(request: Request) -> JSONResponse:
        try:
            body = await request.json() if await request.body() else {}
        except ValueError:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid JSON body."})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"ok": False, "error": "JSON object expected."})
        try:
            res = await asyncio.to_thread(_persist_and_notify, body, local_mode=local_mode)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content=res)

    @router.get("/offers")
    async def api_marketplace_offers(request: Request, status: str | None = None) -> JSONResponse:
        _require_operator(request, local_mode=local_mode)
        clean_status = status.strip() if status else None
        try:
            items = await asyncio.to_thread(
                _local_rows if local_mode else compute_supply.rows,
                clean_status,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, "offers": items})

    @router.post("/offers/status")
    async def api_marketplace_offers_status(request: Request) -> JSONResponse:
        _require_operator(request, local_mode=local_mode)
        try:
            body = await request.json() if await request.body() else {}
        except ValueError:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid JSON body."})
        offer_id = body.get("id")
        status = str(body.get("status") or "").strip()
        if offer_id is None or not status:
            return JSONResponse(status_code=400, content={"ok": False, "error": "id and status are required."})
        try:
            updated = await asyncio.to_thread(
                _local_set_status if local_mode else compute_supply.set_status,
                int(offer_id),
                status,
            )
        except (TypeError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, "offer": updated})

    return router
