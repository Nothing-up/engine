"""S5 Australian Data-Centre Sponsor Credit Pools (`metasystem.s5_sponsor_pools`).

Tracks Cohort 1 (and subsequent) Australian sovereign compute partner credit grants — e.g. an A$100,000 AUD
pooled credit grant or off-peak GPU allocation funding ten university Founder teams at A$500/month — and
resolves the active sponsor badge shown on `/settings/training`.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from nothingup.viable import store

DEFAULT_COHORT_1_POOL: dict[str, Any] = {
    "pool_id": "cohort-1-au-founding",
    "partner_name": "Founding Australian Compute Partner",
    "operator": "Australian-Owned Sovereign Metal",
    "facility": "Cohort 1 Sovereign AI Pool",
    "city": "Melbourne / Sydney",
    "state": "AU",
    "country": "AU",
    "cooling": "direct_liquid",
    "pue": 1.15,
    "cohort_label": "Nothing Up Founders · Cohort 1",
    "badge_tagline": "Majority Australian-owned sovereign GPU pool · A$500/mo per team · 0% equity",
    "website_url": "/partners/compute",
    "pool_aud": 100000.0,
    "per_founder_monthly_aud": 500.0,
    "active": True,
    "is_default_founder_pool": True,
}

_COLS = (
    "pool_id, partner_name, operator, facility, city, state, country, cooling, pue, "
    "cohort_label, badge_tagline, website_url, pool_aud, per_founder_monthly_aud, active, is_default_founder_pool"
)


def _format_pool(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "pool_id": str(row["pool_id"]),
        "partner_name": str(row["partner_name"]),
        "operator": str(row["operator"]),
        "facility": str(row["facility"]),
        "city": str(row.get("city") or "Melbourne"),
        "state": str(row.get("state") or "VIC"),
        "country": str(row.get("country") or "AU"),
        "cooling": str(row.get("cooling") or "direct_liquid"),
        "pue": float(row["pue"]) if row.get("pue") is not None else None,
        "cohort_label": str(row.get("cohort_label") or "Nothing Up Founders · Cohort 1"),
        "badge_tagline": str(row.get("badge_tagline") or ""),
        "website_url": str(row.get("website_url") or "/partners/compute"),
        "pool_aud": round(float(row.get("pool_aud") or 100000.0), 2),
        "per_founder_monthly_aud": round(float(row.get("per_founder_monthly_aud") or 500.0), 2),
        "active": bool(row.get("active", True)),
        "is_default_founder_pool": bool(row.get("is_default_founder_pool", False)),
    }


def list_pools(*, active_only: bool = True) -> list[dict[str, Any]]:
    where = "WHERE active IS TRUE" if active_only else ""
    try:
        with store.session() as s:
            rows = (
                s.execute(
                    text(f"SELECT {_COLS} FROM metasystem.s5_sponsor_pools {where} ORDER BY is_default_founder_pool DESC, pool_id")
                )
                .mappings()
                .all()
            )
        return [_format_pool(dict(r)) for r in rows]
    except Exception:  # noqa: BLE001
        return [dict(DEFAULT_COHORT_1_POOL)]


def get_pool(pool_id: str) -> dict[str, Any] | None:
    if not pool_id:
        return None
    try:
        with store.session() as s:
            r = (
                s.execute(
                    text(f"SELECT {_COLS} FROM metasystem.s5_sponsor_pools WHERE pool_id = :p"),
                    {"p": pool_id},
                )
                .mappings()
                .first()
            )
        return _format_pool(dict(r)) if r else None
    except Exception:  # noqa: BLE001
        if pool_id == DEFAULT_COHORT_1_POOL["pool_id"]:
            return dict(DEFAULT_COHORT_1_POOL)
        return None


def upsert_pool(
    *,
    pool_id: str,
    partner_name: str,
    operator: str,
    facility: str,
    city: str = "Melbourne",
    state: str = "VIC",
    country: str = "AU",
    cooling: str = "direct_liquid",
    pue: float | None = None,
    cohort_label: str = "Nothing Up Founders · Cohort 1",
    badge_tagline: str = "Majority Australian-owned sovereign GPU pool · A$500/mo per team · 0% equity",
    website_url: str = "/partners/compute",
    pool_aud: float = 100000.0,
    per_founder_monthly_aud: float = 500.0,
    active: bool = True,
    is_default_founder_pool: bool = False,
) -> dict[str, Any]:
    pid = str(pool_id or "").strip().lower()
    if not pid:
        raise ValueError("pool_id is required")
    if not partner_name.strip() or not operator.strip() or not facility.strip():
        raise ValueError("partner_name, operator, and facility are required")
    with store.session() as s:
        if is_default_founder_pool:
            s.execute(
                text("UPDATE metasystem.s5_sponsor_pools SET is_default_founder_pool = false WHERE pool_id <> :p"),
                {"p": pid},
            )
        r = (
            s.execute(
                text(
                    """
                    INSERT INTO metasystem.s5_sponsor_pools (
                        pool_id, partner_name, operator, facility, city, state, country, cooling, pue,
                        cohort_label, badge_tagline, website_url, pool_aud, per_founder_monthly_aud,
                        active, is_default_founder_pool
                    ) VALUES (
                        :pool_id, :partner_name, :operator, :facility, :city, :state, :country, :cooling, :pue,
                        :cohort_label, :badge_tagline, :website_url, :pool_aud, :per_founder_monthly_aud,
                        :active, :is_default_founder_pool
                    )
                    ON CONFLICT (pool_id) DO UPDATE SET
                        partner_name = EXCLUDED.partner_name,
                        operator = EXCLUDED.operator,
                        facility = EXCLUDED.facility,
                        city = EXCLUDED.city,
                        state = EXCLUDED.state,
                        country = EXCLUDED.country,
                        cooling = EXCLUDED.cooling,
                        pue = EXCLUDED.pue,
                        cohort_label = EXCLUDED.cohort_label,
                        badge_tagline = EXCLUDED.badge_tagline,
                        website_url = EXCLUDED.website_url,
                        pool_aud = EXCLUDED.pool_aud,
                        per_founder_monthly_aud = EXCLUDED.per_founder_monthly_aud,
                        active = EXCLUDED.active,
                        is_default_founder_pool = EXCLUDED.is_default_founder_pool
                    RETURNING *
                    """
                ),
                {
                    "pool_id": pid,
                    "partner_name": partner_name.strip(),
                    "operator": operator.strip(),
                    "facility": facility.strip(),
                    "city": city.strip() or "Melbourne",
                    "state": state.strip() or "VIC",
                    "country": (country.strip() or "AU").upper(),
                    "cooling": cooling.strip() or "direct_liquid",
                    "pue": float(pue) if pue is not None else None,
                    "cohort_label": cohort_label.strip(),
                    "badge_tagline": badge_tagline.strip(),
                    "website_url": website_url.strip() or "/partners/compute",
                    "pool_aud": float(pool_aud),
                    "per_founder_monthly_aud": float(per_founder_monthly_aud),
                    "active": bool(active),
                    "is_default_founder_pool": bool(is_default_founder_pool),
                },
            )
            .mappings()
            .one()
        )
    return _format_pool(dict(r))


def assign_user_pool(username: str, pool_id: str | None) -> None:
    from nothingup.app.dash import auth

    with store.session() as s:
        res = s.execute(
            text("UPDATE public.dash_logins SET sponsor_pool_id = :p WHERE username = :u"),
            {"p": pool_id, "u": username},
        )
        if not res.rowcount:
            raise LookupError(f"no login called {username}")
    auth._LOGIN_ROW_CACHE.pop(username, None)


def pool_for_profile(profile: dict[str, object]) -> dict[str, Any] | None:
    """Resolve the active Australian DC sponsor pool badge for a user profile."""
    explicit_id = str(profile.get("sponsor_pool_id") or "").strip()
    if explicit_id:
        found = get_pool(explicit_id)
        if found and found.get("active", True):
            return found

    role = str(profile.get("role") or "").strip().lower()
    if role not in ("founder", "sovereign"):
        return None

    try:
        with store.session() as s:
            r = (
                s.execute(
                    text(
                        f"SELECT {_COLS} FROM metasystem.s5_sponsor_pools "
                        "WHERE active IS TRUE ORDER BY is_default_founder_pool DESC, created_at ASC LIMIT 1"
                    )
                )
                .mappings()
                .first()
            )
        if r:
            return _format_pool(dict(r))
    except Exception:  # noqa: BLE001
        pass
    return dict(DEFAULT_COHORT_1_POOL)
