"""Canonical `RunSpec` JSONB persistence in Postgres (`fleet.run_specs`, Option A).

Eliminates the dual-source-of-truth where charter inputs lived in Postgres (`s1.charter_*`, `metasystem.s3_fitouts`)
while rendered `RunSpec` documents piled up as 500+ `.json` files in git (`ships/specs/voyages/`).
Air-gapped Vast.ai boxes continue reading their staged `/root/thorp/data/charter/<rid>.{json,yaml}` via
`RunSpec.from_file()` without ever needing inbound access to Postgres.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from sqlalchemy import select

from nothingup.kernel import paths, run_schema
from nothingup.kernel import spec as train
from nothingup.viable import store
from nothingup.viable.records import RunSpecRow

_CACHE_MAX = 512
_BY_NAME: OrderedDict[str, dict[str, Any]] = OrderedDict()
_BY_RID: OrderedDict[str, dict[str, Any]] = OrderedDict()


class ImmutableSpecError(ValueError):
    """Raised when attempting to overwrite an existing `fleet.run_specs` row with different canonical settings."""


def clear_cache() -> None:
    """Clear the in-process `RunSpec` LRU cache (called on writes and test SAVEPOINT rollbacks)."""
    _BY_NAME.clear()
    _BY_RID.clear()


def _cache_put(rid: str, name: str, spec_dict: dict[str, Any]) -> None:
    snap = copy.deepcopy(spec_dict)
    _BY_RID[rid] = snap
    _BY_RID.move_to_end(rid)
    while len(_BY_RID) > _CACHE_MAX:
        _BY_RID.popitem(last=False)
    if name:
        _BY_NAME[name] = snap
        _BY_NAME.move_to_end(name)
        while len(_BY_NAME) > _CACHE_MAX:
            _BY_NAME.popitem(last=False)


def normalize_name(ref: str) -> str:
    """Extract the canonical spec stem from refs like `voyages/50m@c22`, `ships/specs/voyages/50m@c22.json`, or `50m@c22`."""
    s = (ref or "").strip()
    if not s:
        return ""
    name = Path(s).name
    for ext in (".json", ".yaml", ".yml"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name


def _is_sha1(s: str) -> bool:
    return len(s) == 40 and all(c in "0123456789abcdef" for c in s.lower())


def canonical_sha1(spec_dict: dict[str, Any]) -> str:
    return hashlib.sha1(train.canonical(spec_dict).encode("utf-8")).hexdigest()


def put_spec(spec_dict: dict[str, Any], *, created_by: str | None = None) -> tuple[str, bool]:
    """Validate and persist a `RunSpec` in `fleet.run_specs`.

    Returns `(run_id, created)`. Idempotent when `canonical_sha1` matches; raises `ImmutableSpecError`
    if an existing row for `run_id` or `name` has different hashed settings.
    """
    doc = copy.deepcopy(spec_dict)
    run_schema.ensure(doc)
    name = str(doc.get("name") or "").strip()
    if not name:
        raise ValueError("RunSpec stored in fleet.run_specs requires a non-empty 'name'")
    rid = train.run_id(doc)
    c_sha1 = canonical_sha1(doc)
    ch = doc.get("chartered") or {}
    size = str(ch["size"]) if ch.get("size") is not None else str((doc.get("model") or {}).get("preset") or "") or None
    c_ver = int(ch["version"]) if ch.get("version") is not None else None
    arm = str(ch["arm"]) if ch.get("arm") is not None else None
    seed_v = int(ch["seed"]) if ch.get("seed") is not None else (int(doc["seed"]) if doc.get("seed") is not None else None)

    with store.session() as s:
        by_id = s.get(RunSpecRow, rid)
        by_nm = s.scalar(select(RunSpecRow).where(RunSpecRow.name == name))
        existing = by_id or by_nm
        if existing is not None:
            if existing.canonical_sha1 != c_sha1 or existing.run_id != rid or existing.name != name:
                raise ImmutableSpecError(
                    f"RunSpec {name!r} ({rid[:12]}) is immutable in fleet.run_specs "
                    f"(existing name={existing.name!r} rid={existing.run_id[:12]} sha1={existing.canonical_sha1[:12]}, "
                    f"got sha1={c_sha1[:12]}); roll a new charter version or arm instead of mutating in place"
                )
            _cache_put(rid, name, existing.spec)
            return rid, False

        row = RunSpecRow(
            run_id=rid,
            name=name,
            schema_version=int(doc.get("schema_version") or 1),
            size=size,
            charter_version=c_ver,
            arm=arm,
            seed=seed_v,
            spec=doc,
            canonical_sha1=c_sha1,
            created_by=created_by,
        )
        s.add(row)
    _cache_put(rid, name, doc)
    return rid, True


def set_machine_settings(name: str, machine: dict[str, Any]) -> None:
    """What to hire (`gpu`, `cards`) on a stored spec. They are not hashed, so the run and its recipe are the
    same; once the run is on record its hardware is history and is left alone."""
    from sqlalchemy import text as sa_text

    if extra := set(machine) - {"gpu", "cards"}:
        raise ValueError(f"not hardware settings: {', '.join(sorted(extra))}")
    with store.session() as s:
        row = s.scalar(select(RunSpecRow).where(RunSpecRow.name == name))
        if row is None:
            raise KeyError(f"no stored spec {name!r}")
        if s.execute(sa_text("select 1 from fleet.runs where run_id = :r"), {"r": row.run_id}).first():
            raise ValueError(f"{name} has already run: its hardware settings are kept as they were")
        row.spec = {**row.spec, **machine}
        s.commit()
        _cache_put(row.run_id, name, row.spec)


def get_spec(ref: str) -> dict[str, Any] | None:
    """Look up a `RunSpec` dict by `run_id`, `name`, or queue payload (`voyages/50m@c22`). Returns a fresh copy or None."""
    if store.aboard():
        return None
    raw = (ref or "").strip()
    if not raw:
        return None
    if _is_sha1(raw) and raw in _BY_RID:
        _BY_RID.move_to_end(raw)
        return copy.deepcopy(_BY_RID[raw])
    stem = normalize_name(raw)
    if stem in _BY_NAME:
        _BY_NAME.move_to_end(stem)
        return copy.deepcopy(_BY_NAME[stem])
    try:
        from sqlalchemy import text as sa_text

        parts = Path(raw).parts
        scoped_name = f"{parts[-2]}-{stem}" if len(parts) >= 2 and stem else ""
        with store.session() as s:
            row = None
            if _is_sha1(raw):
                row = s.get(RunSpecRow, raw.lower())
            if row is None and stem:
                row = s.scalar(select(RunSpecRow).where(RunSpecRow.name == stem))
            if row is None and scoped_name:
                row = s.scalar(select(RunSpecRow).where(RunSpecRow.name == scoped_name))
            if row is None and raw != stem:
                row = s.scalar(select(RunSpecRow).where(RunSpecRow.name == raw))
            if row is None:
                linked_id = s.execute(
                    sa_text("select spec_id from metasystem.s2_queue_lines where payload = :p and spec_id is not null limit 1"),
                    {"p": raw},
                ).scalar()
                if linked_id:
                    row = s.get(RunSpecRow, str(linked_id).lower())
            if row is None:
                return None
            doc = dict(row.spec)
            _cache_put(row.run_id, row.name, doc)
            return copy.deepcopy(doc)
    except Exception:  # noqa: BLE001
        return None


def has_spec(ref: str) -> bool:
    """Whether `ref` exists in `fleet.run_specs`."""
    return get_spec(ref) is not None


def export_spec(ref: str, dest: Path) -> Path:
    """Export a stored `RunSpec` from `fleet.run_specs` to `dest` as canonical JSON."""
    doc = get_spec(ref)
    if doc is None:
        raise KeyError(f"RunSpec {ref!r} not found in fleet.run_specs")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    run_schema.ensure(doc)
    dest.write_text(run_schema.json_bytes(doc), encoding="utf-8")
    return dest


def import_specs(
    specs_root: Path | None = None,
    *,
    prune_files: bool = False,
    created_by: str = "import-specs",
) -> dict[str, Any]:
    """Import on-disk `.json` and `.yaml` specs under `ships/specs/` into `fleet.run_specs`.

    Active `.json` voyages/fitouts take precedence over older `.yaml` or `archive-fitouts` duplicates.
    When `prune_files=True`, deletes imported `ships/specs/voyages/*.json` files after verifying
    every imported row round-trips identically from `fleet.run_specs`.
    """
    import yaml

    root = Path(specs_root) if specs_root is not None else paths.resolve("specs")
    if not root.exists():
        return {"imported": 0, "existing": 0, "skipped_duplicates": 0, "pruned": 0}

    def _priority(p: Path) -> tuple[int, int, str]:
        rel = p.relative_to(root).as_posix()
        is_archive = 1 if "archive" in rel else 0
        ext_rank = 0 if p.suffix.lower() == ".json" else 1
        return (is_archive, ext_rank, rel)

    candidates = sorted(
        [p for p in (*root.rglob("*.json"), *root.rglob("*.yaml")) if p.is_file()],
        key=_priority,
    )
    imported = 0
    existing = 0
    skipped = 0
    voyage_jsons_verified: list[Path] = []

    for f in candidates:
        if f.suffix.lower() == ".json":
            doc = json.loads(f.read_text(encoding="utf-8"))
        else:
            doc = yaml.safe_load(f.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or "model" not in doc or "optim" not in doc:
            continue
        if not doc.get("name"):
            doc["name"] = f.stem
        try:
            rid, created = put_spec(doc, created_by=created_by)
        except ImmutableSpecError:
            skipped += 1
            continue
        if created:
            imported += 1
        else:
            existing += 1
        rel = f.relative_to(root).as_posix()
        if prune_files and rel.startswith("voyages/") and f.suffix.lower() == ".json":
            loaded = get_spec(rid)
            if loaded is not None and train.canonical(loaded) == train.canonical(doc):
                voyage_jsons_verified.append(f)

    pruned = 0
    if prune_files:
        for f in voyage_jsons_verified:
            f.unlink()
            pruned += 1

    return {
        "imported": imported,
        "existing": existing,
        "skipped_duplicates": skipped,
        "pruned": pruned,
    }
