"""Canonical fleet lifecycle helpers over the ship classes in `fleet.models` and `fleet.ship_bases`.

Consolidates the retired Nov 18 Gen-2 `fleet.bases*` register onto the canonical ship registry:
  `fleet.models` (1:1 `model_key`)
    <- the ship-class fields on `fleet.models` (4 Nothing Up classes)
    <- `fleet.ship_bases` (frozen bases with `licence_track` in `('research', 'commercial')`)
    <- `fleet.runs` & `fleet.model_variants` (inheriting monotonic `min(base, run)` `licence_track`)
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from sqlalchemy import text

from nothingup.viable import ship_registry, store

FAMILY = "ned-kelly"

SIZE_TO_CLASS_ID: dict[str, str] = {
    "300k": "ned-kelly-400k",
    "400k": "ned-kelly-400k",
    "ned-kelly-400k": "ned-kelly-400k",
    "7m": "ned-kelly-7m",
    "9m": "ned-kelly-7m",
    "ned-kelly": "ned-kelly-7m",
    "ned-kelly-7m": "ned-kelly-7m",
    "50m": "edith-cowan",
    "70m": "edith-cowan",
    "edith-70m": "edith-cowan",
    "edith-cowan": "edith-cowan",
    "300m": "fred-emery",
    "500m": "fred-emery",
    "emery-300m": "fred-emery",
    "emery-500m": "fred-emery",
    "fred-emery": "fred-emery",
}

_BASE = re.compile(r"charter,\s*version\s*(\d+)\s*,\s*the base", re.I)
_CHARTER_VERSION = re.compile(r"charter,\s*version\s*(\d+)", re.I)


def classify(name: str) -> tuple[str, int | None]:
    """Classify a historical `fleet.ships.name` into `('base' | 'arm', charter_version | None)`."""
    m = _CHARTER_VERSION.search(name or "")
    if m and _BASE.search(name or ""):
        return "base", int(m.group(1))
    if m:
        return "arm", int(m.group(1))
    return "arm", None


def policy_value(policy: str) -> dict | None:
    """Read `metasystem.s5_policies.value` for `policy` (`corpus`, `tokeniser`, `options`, `passes`)."""
    with store.session() as s:
        return s.execute(
            text("select value from metasystem.s5_policies where key = :k"),
            {"k": policy},
        ).scalar_one_or_none()


def locked_options() -> dict:
    """The options locked for every voyage, from policy `options`'s value: `{spec path: value}`."""
    return (policy_value("options") or {}).get("locked") or {}


def resolve_class_id(class_or_size: str | None) -> str | None:
    if not class_or_size:
        return None
    key = str(class_or_size).strip().lower()
    return SIZE_TO_CLASS_ID.get(key, key)


def _base_row_dict(cls: ship_registry.ShipClass, b: ship_registry.ShipBase) -> dict[str, Any]:
    return {
        "id": b.id,
        "key": b.id,
        "class_id": cls.id,
        "class_title": cls.title,
        "model_key": cls.model_key,
        "size": cls.size,
        "code": b.code,
        "label": b.label,
        "title": b.label,
        "licence_track": b.licence_track,
        "status": b.status,
        "active": b.status == "active",
        "tokeniser_id": b.tokeniser_id,
        "tokeniser_preset": b.tokeniser_preset,
        "run_spec_id": b.run_spec_id,
        "run_id": b.run_id,
        "supersedes": b.supersedes,
        "model": dict(b.model or {}),
        "measured": dict(b.measured or {}),
    }


def bases(
    class_or_size: str | None = None,
    licence_track: str | None = None,
) -> list[dict[str, Any]]:
    """List canonical `fleet.ship_bases` rows, optionally filtered by class/size and `licence_track`."""
    want_cid = resolve_class_id(class_or_size)
    out: list[dict[str, Any]] = []
    for cls in ship_registry.classes():
        if want_cid and cls.id != want_cid and cls.slug != want_cid and cls.size != class_or_size:
            continue
        for b in cls.bases:
            if licence_track and b.licence_track != licence_track:
                continue
            out.append(_base_row_dict(cls, b))
    return out


def current(
    class_or_size: str,
    licence_track: str | None = None,
) -> dict[str, Any] | None:
    """Return the active/recommended `fleet.ship_bases` entry for `class_or_size` (and optional `licence_track`)."""
    cid = resolve_class_id(class_or_size)
    if not cid:
        return None
    cls = ship_registry.class_by_id(cid)
    if cls is None:
        return None
    picked = cls.recommended(licence_track=licence_track)
    return _base_row_dict(cls, picked) if picked is not None else None


def render(base_id: str) -> dict[str, Any]:
    """Return a deep copy of a canonical `ShipBase`'s `RunSpec` (`fleet.run_specs.spec`)."""
    b = ship_registry.base_by_id(base_id)
    if b is None:
        raise LookupError(f"unknown ship base {base_id!r}")
    return copy.deepcopy(b.spec)


def post_training_view(size: str = "edith-cowan", family: str = "") -> dict[str, Any]:
    """Inspect curriculum & post-training stages for a ship class's canonical bases (`GET /api/post_training`)."""
    from nothingup.kernel import paths as _paths

    cid = resolve_class_id(size) or "edith-cowan"
    cls = ship_registry.class_by_id(cid)
    if cls is None:
        return {"size": size, "class_id": cid, "family": family or cid, "bases": []}

    out: list[dict[str, Any]] = []
    with store.session() as s:
        for b in cls.bases:
            if b.status == "retired":
                continue
            stages: list[dict[str, Any]] = []
            spec_data = dict((b.spec or {}).get("data") or {})

            # 1. Pretrain / curriculum stages declared in the base's canonical RunSpec
            phases = list((b.spec or {}).get("phases") or [])
            if phases:
                for ph in phases:
                    ph_name = str(ph.get("name") or "stage")
                    ctx = ph.get("context")
                    stages.append(
                        {
                            "stage": f"pretrain:{ph_name}",
                            "corpus": f"{b.licence_track} · {ctx or '?'} ctx",
                            "enabled": True,
                            "books": 0,
                            "language": {},
                            "nation": {},
                            "shelves": [],
                        }
                    )
            elif spec_data.get("stages") or spec_data.get("recipe") or spec_data.get("books"):
                rels: list[str] = []
                for st in spec_data.get("stages") or []:
                    if isinstance(st, dict) and st.get("recipe"):
                        rels.append(str(st["recipe"]))
                for single_key in ("recipe", "books"):
                    val = spec_data.get(single_key)
                    if isinstance(val, str) and val.endswith(".csv"):
                        rels.append(val)
                shelves = []
                total_rows = 0
                for rel in dict.fromkeys(rels):
                    n = int(
                        s.scalar(text("select count(*) from library.list_rows where list = :l"), {"l": rel}) or 0
                    )
                    sample = [
                        r[0]
                        for r in s.execute(
                            text(
                                "select coalesce(title, book) from library.list_rows "
                                "where list = :l order by ordinal limit 5"
                            ),
                            {"l": rel},
                        ).all()
                    ]
                    total_rows += n
                    shelves.append({"list": rel, "rows": n, "sample": sample})
                stages.append(
                    {
                        "stage": "pretrain",
                        "corpus": b.licence_track,
                        "enabled": True,
                        "books": total_rows,
                        "language": {},
                        "nation": {},
                        "shelves": shelves,
                    }
                )

            # 2. Downstream post-training runs attached via `fleet.runs.ship_base_id`
            fitout_runs = s.execute(
                text(
                    """
                    select r.run_id,
                           r.name,
                           r.licence_track,
                           count(rd.document_id) as doc_count
                      from fleet.runs r
                      left join fleet.run_documents rd on rd.run_id = r.run_id
                     where r.ship_base_id = :bid
                       and (cast(:base_rid as text) is null or r.run_id <> cast(:base_rid as text))
                     group by r.run_id, r.name, r.licence_track, r.started
                     order by r.started desc nulls last
                     limit 10
                    """
                ),
                {"bid": b.id, "base_rid": b.run_id},
            ).mappings().all()
            for fr in fitout_runs:
                stages.append(
                    {
                        "stage": f"fitout:{fr['name'] or fr['run_id'][:10]}",
                        "corpus": str(fr["licence_track"] or b.licence_track),
                        "enabled": True,
                        "books": int(fr["doc_count"] or 0),
                        "language": {},
                        "nation": {},
                        "shelves": [],
                    }
                )

            heldout = (((b.spec or {}).get("eval") or {}).get("options") or {}).get("tools", {}).get("heldout")
            items = None
            if isinstance(heldout, str) and heldout:
                p = _paths.resolve(heldout)
                if p.exists():
                    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    calls = sum(1 for ln in lines if json.loads(ln).get("call"))
                    items = {"file": heldout, "items": len(lines), "calls": calls, "declines": len(lines) - calls}

            out.append(
                {
                    "base": b.id,
                    "title": b.label,
                    "licence_track": b.licence_track,
                    "status": b.status,
                    "stages": stages,
                    "tools_heldout": items,
                }
            )

    return {"size": cls.size, "class_id": cls.id, "family": cls.title, "bases": out}


def backfill() -> dict[str, Any]:
    """Ensure `fleet.ships.role` is populated from historical ship names and return canonical fleet summary."""
    with store.session() as s:
        ships = s.execute(text("select key, name, role from fleet.ships")).all()
        updated = 0
        for key, name, cur_role in ships:
            role, _ = classify(name or "")
            if cur_role != role:
                s.execute(text("update fleet.ships set role = :r where key = :k"), {"r": role, "k": key})
                updated += 1
    out = summary()
    out["ships_role_updated"] = updated
    return out


def summary() -> dict[str, Any]:
    """Return a ground-truth summary of the ship classes in `fleet.models`, `fleet.ship_bases`, `fleet.ships`, and linked variants."""
    classes = ship_registry.classes()
    by_class = []
    total_bases = 0
    for cls in classes:
        total_bases += len(cls.bases)
        by_class.append(
            {
                "class_id": cls.id,
                "model_key": cls.model_key,
                "size": cls.size,
                "bases": len(cls.bases),
                "active_research": sum(1 for b in cls.bases if b.status == "active" and b.licence_track == "research"),
                "active_commercial": sum(
                    1 for b in cls.bases if b.status == "active" and b.licence_track == "commercial"
                ),
            }
        )
    with store.session() as s:
        ship_roles = dict(s.execute(text("select coalesce(role, 'arm'), count(*) from fleet.ships group by 1")).all())
        linked_variants = int(
            s.scalar(text("select count(*) from fleet.model_variants where ship_base_id is not null")) or 0
        )
    return {
        "classes": len(classes),
        "bases": total_bases,
        "bases_by_class": by_class,
        "ships": ship_roles,
        "variants_linked": linked_variants,
    }
