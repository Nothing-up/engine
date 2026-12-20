"""A size's charter versions, their values and their arms, as rows (14 November 2026, ships/plans/charter-as-base.md §3.2).

The tables are Alembic's (migration b8d1f3a5c7e9); this module reads and writes the rows, and nothing here makes a table.
A version's values are `fleet.charter_values`: signed (Justin's words and date), open (the current best, with the arm and the
runs that earned it) or default (never examined). A JSON null value means the key is not written to a spec.
A version that is not a draft cannot have a value changed (a trigger): change a value in a new version.

NOTE (legacy compatibility layer): `fleet.charter_values` is retained strictly for historical versions and
parameter-diff compatibility. New stage-scoped hardware profiles (`gpu`, `cards`, `max_usd_per_hr`,
`spend_cap_usd`) and corpus SHA-256 integrity checks are routed through `nothingup.viable.charter_stages`
(`fleet.charter_stages` / `library.corpus_builds` / `fleet.charter_stage_summary`).
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import text

from nothingup.kernel.errors import NotFound
from nothingup.viable import store


def _j(v: Any) -> Any:
    """jsonb arrives decoded (a string value is a Python str, not JSON text): nothing to parse."""
    return v


# ---------------------------------------------------------------- versions


def key_of(size: str) -> str:
    """The charter's key for a size (the charter is one a size; its key is the size's). A size may be named by the
    name it is shown by: "7m" (or "6m") finds the 9m's charter (21 November, thorp/models/sizes.py)."""
    from nothingup.kernel.models import sizes

    r = store.one("select key from fleet.charters where size = :s order by ordinal limit 1", s=sizes.key(size))
    if not r:
        raise NotFound(f"no charter for size {size!r}")
    return r["key"]


def versions(size: str) -> list[dict]:
    return store.rows("select * from fleet.charter_versions where charter = :c order by version", c=key_of(size))


def current_version(size: str) -> int | None:
    r = store.one("select version from fleet.charter_current where charter = :c", c=key_of(size))
    return r["version"] if r else None


def latest_version(size: str) -> int | None:
    r = store.one("select max(version) as v from fleet.charter_versions where charter = :c", c=key_of(size))
    return r["v"] if r else None


def version_row(size: str, version: int) -> dict:
    r = store.one("select * from fleet.charter_versions where charter = :c and version = :v", c=key_of(size), v=version)
    if not r:
        raise NotFound(f"the {size} charter has no version {version}")
    return r


def resolve_version(size: str, version: int | None) -> int:
    """`version`, else the current one, else the newest."""
    if version is not None:
        version_row(size, int(version))
        return int(version)
    v = current_version(size) or latest_version(size)
    if v is None:
        raise NotFound(f"the {size} charter has no versions yet (thorp charter import)")
    return v


def value_rows(size: str, version: int) -> list[dict]:
    rows = store.rows(
        "select v.*, p.ordinal from fleet.charter_values v join fleet.params p on p.key = v.param "
        "where v.charter = :c and v.version = :v order by p.ordinal",
        c=key_of(size), v=version,
    )
    for r in rows:
        r["value"] = _j(r["value"])
    return rows


def values(size: str, version: int) -> dict[str, Any]:
    """param -> value (null: not written)."""
    return {r["param"]: r["value"] for r in value_rows(size, version)}


def next_version(s, c: str) -> int:
    """The number a new version of charter `c` takes: one past every number the size has used across its charter
    versions and the preserved `version_floor` recorded on `fleet.charters` when Gen-2 `fleet.bases` was retired."""
    return int(s.execute(
        text("select greatest((select coalesce(max(version), 0) from fleet.charter_versions where charter = :c), "
             "coalesce((select version_floor from fleet.charters where key = :c), 0)) + 1"),
        {"c": c},
    ).scalar_one())


def make_version(size: str, *, rows: list[dict], parent: int | None, note: str = "", made_by: str = "", status: str = "draft",
                 label: str | None = None) -> int:
    """A new version with these value rows ({param, value, state, evidence_arm, evidence_runs, signed_by, signed_words,
    signed_at, note}) and its name (`label`). Returns its number. A `current` one retires the one before."""
    c = key_of(size)
    with store.session() as s:
        n = next_version(s, c)
        s.execute(
            text("insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label) values (:c, :v, :p, 'draft', :n, :b, :label)"),
            {"c": c, "v": n, "p": parent, "n": note, "b": made_by, "label": label},
        )
        for r in rows:
            s.execute(
                text(
                    "insert into fleet.charter_values (charter, version, param, value, state, evidence_arm, evidence_runs, "
                    "signed_by, signed_words, signed_at, note) values (:c, :v, :param, cast(:value as jsonb), :state, :arm, "
                    ":runs, :by, :words, :at, :note)"
                ),
                {"c": c, "v": n, "param": r["param"], "value": json.dumps(r["value"]), "state": r.get("state") or "default",
                 "arm": r.get("evidence_arm"), "runs": list(r.get("evidence_runs") or []), "by": r.get("signed_by"),
                 "words": r.get("signed_words"), "at": r.get("signed_at"), "note": r.get("note") or ""},
            )
        if status == "current":
            _make_current(s, c, n)
        elif status != "draft":
            s.execute(text("update fleet.charter_versions set status = :st where charter = :c and version = :v"),
                      {"st": status, "c": c, "v": n})
    return n


def _make_current(s, c: str, n: int) -> None:
    s.execute(text("update fleet.charter_versions set status = 'retired' where charter = :c and status = 'current'"), {"c": c})
    s.execute(text("update fleet.charter_versions set status = 'current' where charter = :c and version = :v"), {"c": c, "v": n})


def make_current(size: str, version: int) -> None:
    c = key_of(size)
    version_row(size, version)
    with store.session() as s:
        _make_current(s, c, version)


def sign(size: str, version: int, param: str, *, by: str, words: str, value: Any = None, at=None) -> None:
    """Sign one value of a version (the value itself is never changed here: a non-draft version's cannot be). `value`, when
    given, must equal the stored one."""
    if not (words or "").strip():
        raise ValueError("a signature needs the signer's words")
    c = key_of(size)
    have = values(size, version)
    if param not in have:
        raise NotFound(f"the {size} charter version {version} has no value for {param!r}")
    if value is not None and have[param] != value:
        raise ValueError(f"{param} is {have[param]!r} in version {version}, not {value!r}: change a value in a new version")
    with store.session() as s:
        s.execute(
            text("update fleet.charter_values set state = 'signed', signed_by = :by, signed_words = :w, "
                 "signed_at = coalesce(cast(:at as timestamptz), now()) where charter = :c and version = :v and param = :p"),
            {"by": by, "w": words, "at": at, "c": c, "v": version, "p": param},
        )


def set_value(size: str, version: int, param: str, value: Any, *, state: str = "open", evidence_arm: str | None = None,
              evidence_runs: list[str] | None = None, note: str = "") -> None:
    """Change a value in a *draft* version (the database refuses it in any other)."""
    c = key_of(size)
    with store.session() as s:
        s.execute(
            text("insert into fleet.charter_values (charter, version, param, value, state, evidence_arm, evidence_runs, note) "
                 "values (:c, :v, :p, cast(:val as jsonb), :st, :arm, :runs, :n) "
                 "on conflict (charter, version, param) do update set value = excluded.value, state = excluded.state, "
                 "evidence_arm = excluded.evidence_arm, evidence_runs = excluded.evidence_runs, note = excluded.note, "
                 "signed_by = null, signed_words = null, signed_at = null"),
            {"c": c, "v": version, "p": param, "val": json.dumps(value), "st": state, "arm": evidence_arm,
             "runs": list(evidence_runs or []), "n": note},
        )


def aims(size: str, version: int | None = None) -> dict:
    """The size's aim, bar, metric and better for a version (16 November). The aim is a value now, so a version's own
    words win; `fleet.charters` is the fallback for a version drafted before that (and for a size with no charter)."""
    v = resolve_version(size, version)
    vals = values(size, v) if v is not None else {}
    row = store.one("select aim, bar, metric, better from fleet.charters where size = :s order by ordinal limit 1", s=size) or {}
    out = {}
    for k in ("aim", "bar", "metric", "better"):
        own = vals.get(f"charter.{k}")
        out[k] = own if own is not None else row.get(k)
    return out


def clear_signatures(size: str, version: int) -> int:
    """Take every signature off a draft (the values stay); for signing a base off from scratch."""
    c = key_of(size)
    row = version_row(size, version)
    if row["status"] != "draft":
        raise ValueError(f"version {version} is {row['status']}: only a draft's signatures can be cleared")
    with store.session() as s:
        r = s.execute(
            text("update fleet.charter_values set state = 'open', signed_by = null, signed_words = null, signed_at = null "
                 "where charter = :c and version = :v"),
            {"c": c, "v": version},
        )
        return int(r.rowcount or 0)


# ---------------------------------------------------------------- arms


def arms(size: str, version: int | None = None) -> list[dict]:
    q = ("select v.* from fleet.charter_experiments v where v.charter = :c "
         + ("and v.version = :ver " if version is not None else "") + "order by v.ordinal")
    rows = store.rows(q, c=key_of(size), ver=version)
    for r in rows:
        r["delta"] = _j(r["delta"]) or {}
    return rows


def arm(size: str, key: str) -> dict:
    r = store.one("select * from fleet.charter_experiments where charter = :c and key = :k", c=key_of(size), k=key)
    if not r:
        raise NotFound(f"the {size} charter has no arm called {key!r}")
    r["delta"] = _j(r["delta"]) or {}
    return r


def set_arm_version(size: str, key: str, version: int | None, delta: dict, seeds: list[int] | None = None) -> None:
    with store.session() as s:
        s.execute(
            text("update fleet.charter_experiments set version = :v, delta = cast(:d as jsonb), seeds = coalesce(:seeds, seeds) "
                 "where charter = :c and key = :k"),
            {"v": version, "d": json.dumps(delta), "seeds": seeds, "c": key_of(size), "k": key},
        )


def voyages_on(size: str, version: int) -> int:
    """How many voyages the ledger holds that were rendered from this version (spec `chartered`): a version with any is
    never rewritten."""
    r = store.one(
        "select count(*) as n from fleet.runs where spec_chartered_size = :s "
        "and spec_chartered_version = :v",
        s=_size_key(size), v=str(version),
    )
    return int(r["n"]) if r else 0


def _size_key(size: str) -> str:
    from nothingup.kernel.models import sizes

    return sizes.key(size)


def arm_on(size: str, key: str, version: int) -> dict | None:
    """The arm of this key on this charter version: its own row, or the rebased one (`<key>@c<version>`); None for the base
    and for a key that is not there."""
    if key in (None, "", "base"):
        return None
    c = key_of(size)
    for k in (key, f"{key}@c{version}"):
        r = store.one("select * from fleet.charter_experiments where charter = :c and key = :k and version = :v", c=c, k=k, v=version)
        if r:
            r["delta"] = _j(r["delta"]) or {}
            return r
    raise NotFound(f"the {size} charter's version {version} has no arm called {key!r}")


def unsign(size: str, version: int, param: str) -> bool:
    """Take a signature off one value (the value stays; its state goes back to open, or default where it was never written)."""
    with store.session() as s:
        r = s.execute(
            text("update fleet.charter_values set state = case when value = 'null'::jsonb then 'default' else 'open' end, "
                 "signed_by = null, signed_words = null, signed_at = null "
                 "where charter = :c and version = :v and param = :p and state = 'signed'"),
            {"c": key_of(size), "v": version, "p": param},
        )
        return bool(r.rowcount)
