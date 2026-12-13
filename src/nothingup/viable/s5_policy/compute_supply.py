"""Idle compute offered to the factory, from the market page.

An offer is a lead, not a provider: the market page collects a name, contact, hardware, GPU count, availability
and notes; Justin reads them on S5 and decides which become `metasystem.s5_providers`. The table is `metasystem.s4_compute_supply`
(migration b7d1e4f8a2c6). Nothing here promises money: the offer is compute for voice, and the page says so.
"""

from __future__ import annotations

from sqlalchemy import text

from nothingup.viable import store

STATUSES = ("new", "contacted", "onboarded", "declined")


def check(*, name: str, contact: str, hardware: str, gpus: int = 1) -> dict:
    out = {
        "name": (name or "").strip(),
        "contact": (contact or "").strip(),
        "hardware": (hardware or "").strip(),
        "gpus": max(1, int(gpus or 1)),
    }
    for k in ("name", "contact", "hardware"):
        if not out[k]:
            raise ValueError(f"an offer needs {k}")
    return out


def add(*, name: str, contact: str, hardware: str, gpus: int = 1, availability: str = "", location: str = "", notes: str = "") -> dict:
    row = check(name=name, contact=contact, hardware=hardware, gpus=gpus)
    with store.session() as s:
        got = s.execute(
            text(
                "insert into metasystem.s4_compute_supply (name, contact, hardware, gpus, availability, location, notes) "
                "values (:name, :contact, :hardware, :gpus, :availability, :location, :notes) returning *"
            ),
            {**row, "availability": (availability or "").strip(), "location": (location or "").strip(), "notes": (notes or "").strip()},
        ).one()
    return {**dict(got._mapping), "created_at": got.created_at.isoformat() if got.created_at else None}


def rows(status: str | None = "new") -> list[dict]:
    if status is not None and status not in STATUSES:
        raise ValueError(f"no such status {status!r}")
    where = "where status = :status" if status else ""
    with store.session() as s:
        got = s.execute(
            text(f"select * from metasystem.s4_compute_supply {where} order by created_at desc, id desc limit 500"),
            {"status": status},
        ).all()
    return [{**dict(r._mapping), "created_at": r.created_at.isoformat() if r.created_at else None} for r in got]


def set_status(offer_id: int, status: str) -> dict:
    if status not in STATUSES:
        raise ValueError(f"no such status {status!r}: {', '.join(STATUSES)}")
    with store.session() as s:
        got = s.execute(
            text("update metasystem.s4_compute_supply set status = :s where id = :id returning *"),
            {"s": status, "id": int(offer_id)},
        ).first()
    if got is None:
        raise ValueError(f"no offer {offer_id}")
    return {**dict(got._mapping), "created_at": got.created_at.isoformat() if got.created_at else None}
