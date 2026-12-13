"""The expeditions' priority, by goal (11 November, Justin: on an expedition's goal, choose the priority
across all expeditions, so the coordinator can schedule accordingly; then, the same day, "the queue has
to be more flexible. So it has to be ordered by goals within an expedition. So I could run an ARC-AGI
audit as a goal under arc de triomphe and then next a knockout expedition goal").

**Priority ordering is retired (16 November, Justin: "Priority ordering changes too often, retire it").** The
queue is insertion order now: `add` puts a line at the end and `top=True` (or `queue move`) is the only override;
nothing re-sorts pending lines by an expedition's rank. What is left here is the recorded order, read by the
goals page and by the dangling-goal lint; it no longer writes to the queue. The reads-after guarantee the old
sort repaired does *not* hold under insertion order: a line added above a voyage it reads can sail first,
because the coordinator only waits on what is queued above it. Insert with `top=True` deliberately.

A key is an expedition (`arc_de_triomphe`), or one of its goals (`arc_de_triomphe:3`, the goal's 1-based
row in the store's `fleet.expedition_goals`). An expedition that states goals is ranked one row a goal, so a
goal of one expedition can sit between two goals of another; an expedition that states none is one row.

The order lives in `metasystem.s3_expedition_priority` (one row a rank: `position`, `key`), and is Justin's:
nothing here invents a priority, it only records one. An expedition missing from the table sits after the
ranked ones, in fleet.py's own order. (It was `data/expedition-priority.json` until 11 November: "it shouldn't
be saved in json it should be saved in postgres". The file is imported once, on the first read of an empty
table, and then left alone.)"""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import text

from nothingup.kernel import paths
from nothingup.viable import fleet, store


def _path() -> Path:
    """The legacy file: read once, when the table is empty, and never written again."""
    return paths.data_dir() / "expedition-priority.json"


def _write(keys: list[str]) -> None:
    """Replace the stored order with `keys`, highest priority at position 0."""
    with store.session() as s:
        s.execute(text("delete from metasystem.s3_expedition_priority"))
        for i, k in enumerate(keys):
            s.execute(
                text(
                    "insert into metasystem.s3_expedition_priority (position, key, updated_at) "
                    "values (:p, :k, now())"
                ),
                {"p": i, "k": k},
            )


def _import_legacy() -> list[str]:
    """The order written before the table existed, imported once and then deleted."""
    try:
        raw = json.loads(_path().read_text(encoding="utf-8")).get("order") or []
    except (OSError, ValueError):
        return []
    keys = [str(x) for x in raw]
    if keys:
        _write(keys)
        _path().unlink(missing_ok=True)
    return keys


def stored() -> list[str]:
    """The ranked keys as the store holds them, highest first."""
    with store.session() as s:
        rows = [r[0] for r in s.execute(text("select key from metasystem.s3_expedition_priority order by position"))]
    return rows


def _stated(key: str, all_: dict | None = None) -> list[dict]:
    """An expedition's numbered goals, from the store (the goals are rows now, not fleet.py's words)."""
    from nothingup.viable import expedition_goals

    got = all_ if all_ is not None else expedition_goals.numbered(key)
    return [g for g in got.get(key, []) if g.get("text")]


def keys_for(key: str, all_: dict | None = None) -> list[str]:
    """The priority rows an expedition owns: one a goal where it states goals, else the expedition.

    A goal's own `position` is its number, so removing an earlier goal does not renumber the ones after it
    (11 November: the knockout kept `knockout:3`)."""
    goals = _stated(key, all_) if key in fleet.EXPEDITIONS else []
    if not goals:
        return [key]
    return [f"{key}:{int(g['position'])}" for g in goals]


def goal_text(key: str, position: int | None) -> str:
    """A goal's text by the position it is ranked at ("" when the expedition states no goals)."""
    e = fleet.EXPEDITIONS.get(key)
    if not e:
        return ""
    goals = _stated(key)
    if not goals:
        return e.goal
    for g in goals:
        if int(g["position"]) == position:
            return str(g.get("text"))
    return ""


def known() -> list[str]:
    """Every key that can stand in the order, in fleet.py's own order."""
    from nothingup.viable import expedition_goals

    every = expedition_goals.numbered()
    out: list[str] = []
    for k in fleet.EXPEDITIONS:
        out.extend(keys_for(k, every))
    return out


def closed(key: str) -> bool:
    """An expedition that is over: nothing may be planned under it (11 November, Justin: "you shouldn't
    be able to plan an expedition that is closed"). `done` is the fleet's own word for it."""
    e = fleet.EXPEDITIONS.get(key.split(":", 1)[0])
    return bool(e) and e.status == "done"


def order() -> list[str]:
    """Every rankable key, ranked first, in fleet.py's order after the ranked ones.

    A bare expedition key saved before goals were ranked expands to its goals in place, so an order
    written under the old shape keeps its meaning."""
    raw = stored() or _import_legacy()
    every = known()
    out: list[str] = []
    for k in (str(x) for x in raw):
        for want in (keys_for(k) if k in fleet.EXPEDITIONS else [k]):
            if want in every and want not in out:
                out.append(want)
    out += [k for k in every if k not in out]
    return out
