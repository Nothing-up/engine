"""S4 Australian University Intakes (`metasystem.s4_university_intakes`).

Captures inbound requests from `/universities` across three Australian university doors:
  - `founder_team`: Cohort 1 student / researcher startup teams applying for A$500/mo AU GPU credit (0% equity)
  - `startup_hub`: University startup accelerators & incubators nominating teams (MAP, Cicada, Remarkable, UNSW Founders, etc.)
  - `workshop`: 45-minute zero-install CS/AI course lab workshops (WebGPU 7M / CPU 300k + Mac lab Tauri app)
  - `research_corpus`: Academic research, NCI Gadi / Pawsey Setonix & sovereign corpus (Trove / LDaCA / First Nations) collaborations
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from nothingup.viable import store

KINDS: tuple[str, ...] = ("workshop", "founder_team", "startup_hub", "research_corpus")
STATUSES: tuple[str, ...] = ("new", "contacted", "approved", "declined")

_COLS = (
    "id, kind, institution, hub_or_faculty, state, contact_name, contact_email, "
    "course_or_project, cohort_size, notes, status, created_at"
)


def _format_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "kind": str(row["kind"]),
        "institution": str(row["institution"]),
        "hub_or_faculty": str(row.get("hub_or_faculty") or ""),
        "state": str(row.get("state") or ""),
        "contact_name": str(row["contact_name"]),
        "contact_email": str(row["contact_email"]),
        "course_or_project": str(row.get("course_or_project") or ""),
        "cohort_size": int(row["cohort_size"]) if row.get("cohort_size") is not None else None,
        "notes": str(row.get("notes") or ""),
        "status": str(row.get("status") or "new"),
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
    }


def add_intake(
    *,
    kind: str,
    institution: str,
    contact_name: str,
    contact_email: str,
    hub_or_faculty: str = "",
    state: str = "",
    course_or_project: str = "",
    cohort_size: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    clean_kind = str(kind or "").strip().lower()
    if clean_kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    inst = str(institution or "").strip()
    if not inst:
        raise ValueError("institution is required")
    name = str(contact_name or "").strip()
    if not name:
        raise ValueError("contact_name is required")
    email = str(contact_email or "").strip()
    if not email or "@" not in email:
        raise ValueError("a valid contact_email is required")
    size_val: int | None = None
    if cohort_size is not None and str(cohort_size).strip() != "":
        parsed = int(cohort_size)
        if parsed < 1 or parsed > 10_000:
            raise ValueError("cohort_size must be between 1 and 10000")
        size_val = parsed

    with store.session() as s:
        row = (
            s.execute(
                text(
                    f"""
                    INSERT INTO metasystem.s4_university_intakes (
                        kind, institution, hub_or_faculty, state, contact_name, contact_email,
                        course_or_project, cohort_size, notes, status
                    ) VALUES (
                        :kind, :institution, :hub_or_faculty, :state, :contact_name, :contact_email,
                        :course_or_project, :cohort_size, :notes, 'new'
                    )
                    RETURNING {_COLS}
                    """
                ),
                {
                    "kind": clean_kind,
                    "institution": inst[:200],
                    "hub_or_faculty": str(hub_or_faculty or "").strip()[:200],
                    "state": str(state or "").strip()[:40],
                    "contact_name": name[:160],
                    "contact_email": email[:200],
                    "course_or_project": str(course_or_project or "").strip()[:240],
                    "cohort_size": size_val,
                    "notes": str(notes or "").strip()[:4000],
                },
            )
            .mappings()
            .one()
        )
    return _format_row(dict(row))


def list_intakes(*, status: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if status:
        st = status.strip().lower()
        if st not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        clauses.append("status = :status")
        params["status"] = st
    if kind:
        kd = kind.strip().lower()
        if kd not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        clauses.append("kind = :kind")
        params["kind"] = kd
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with store.session() as s:
        rows = (
            s.execute(
                text(f"SELECT {_COLS} FROM metasystem.s4_university_intakes {where} ORDER BY created_at DESC, id DESC"),
                params,
            )
            .mappings()
            .all()
        )
    return [_format_row(dict(r)) for r in rows]


def set_intake_status(intake_id: int, status: str) -> dict[str, Any]:
    st = str(status or "").strip().lower()
    if st not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    with store.session() as s:
        row = (
            s.execute(
                text(f"UPDATE metasystem.s4_university_intakes SET status = :st WHERE id = :id RETURNING {_COLS}"),
                {"st": st, "id": int(intake_id)},
            )
            .mappings()
            .first()
        )
    if row is None:
        raise LookupError(f"no university intake {intake_id}")
    return _format_row(dict(row))
