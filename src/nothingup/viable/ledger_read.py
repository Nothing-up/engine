"""The ledger's readers that the dashboard's handlers share (moved out of thorp/dash/server.py, phase 1; named without their underscores, phase 5 of
docs/reports/server-py-refactor-plan.md, 19 November 2026).

These are the small readers a handler and the queue plan both call: the connection (`connection`), whether the ledger
answers from Postgres (`ledger_pg`), a plain query (`rows`), every run (`runs_rows`), one run by name
(`run_row_by_name`), a metric's latest value, step and bpb (`latest*`: a store that is down is an error, as it is everywhere
else, since phase 4b; they answered None on any exception before), a reading's peak and final value, the deck's marks and
classes, a voyage's schedule and the version of the content it reads.

Callers use them through the module (`ledger_read.rows(...)`). `thorp.ledger_store` already holds the store's own readers; this is not a third copy of it.
"""

from __future__ import annotations

import json
import math
import sqlite3

from nothingup.kernel import paths
from nothingup.viable.ledger import connect


def connection() -> sqlite3.Connection:
    return connect(paths.ledger_path(), readonly=True)


def ledger_pg() -> bool:
    """Whether the core ledger readers answer from Postgres (NOTHINGUP_LEDGER_PG). During the cut-over this
    flips on after the backfill; until then the readers stay on SQLite. The JSON-extracting endpoints
    still read SQLite until they are migrated in turn."""
    from nothingup.viable.ledger import _use_pg

    return _use_pg()


def rows(sql: str, params=()) -> list[dict]:
    if ledger_pg():
        from nothingup.viable.ledger import reader

        return reader().query(sql, params)
    from collections.abc import Mapping

    con = connection()
    try:
        p = dict(params) if isinstance(params, Mapping) else list(params)
        return [dict(r) for r in con.execute(sql, p)]
    finally:
        con.close()


def runs_rows() -> list[dict]:
    """Every run, oldest first (as `select * from runs order by started`), from either store."""
    if ledger_pg():
        from nothingup.viable import ledger_store

        return list(reversed(ledger_store.all_runs()))
    return rows("select * from runs order by started")


def run_row_by_name(name: str) -> dict | None:
    """The latest run with this name (the SQLite `select * from runs where name=? order by started desc limit 1`)."""
    if ledger_pg():  # one query, not every run read (11 November, audit item 7)
        from nothingup.viable import ledger_store

        return ledger_store.get_run_by_name(name)
    for r in reversed(runs_rows()):
        if r.get("name") == name:
            return r
    return None


def card_metric(card: str) -> str:
    """The reading a card's mark is measured on (thorp/viable/s5_policy/deck.py's look)."""
    if card == "induction":
        return "nevermore/natural_max_score"
    if card == "sink":
        return "stars/attention_sink/max_score"
    return f"stars/{card}/max_score"


def card_marks() -> dict[str, float]:
    from nothingup.viable.s5_policy import deck

    return {c.key: float(c.look[1]) for c in deck.CARDS if c.look}


def peak_final(run_id: str, name: str, values: dict | None = None, peaks: dict | None = None):
    """A reading's peak and its latest value: peak is what the pull achieved, final what survived it. `values`/`peaks`
    (a `latest_many` row and a `peaks_many` map) skip the two reads the at-sea page used to make a card."""
    if values is not None and peaks is not None:
        return peaks.get((run_id, name)), values.get(name)
    try:
        row = rows(
            "select max(value) as peak, "
            "(select value from metrics where run_id=:run_id and name=:name order by step desc limit 1) as final "
            "from metrics where run_id=:run_id and name=:name",
            {"run_id": run_id, "name": name},
        )
        return (None if not row else row[0]["peak"]), (None if not row else row[0]["final"])
    except Exception:  # noqa: BLE001
        return None, None


def deck_classes() -> dict[str, dict]:
    from nothingup.viable.s5_policy import deck

    return {c.key: {"stage": c.stage, "suit": c.constellation} for c in deck.CARDS}


def content_version(recipe: str | None) -> dict:
    """Which stamped version a voyage reads: the manifest beside its list, or the list itself (books only)."""
    import json
    from pathlib import Path

    from nothingup.kernel import paths

    if not recipe:
        return {}
    stem = Path(recipe).stem
    m = paths.sized_list(paths.resolve("ships") / "lists" / f"{stem}.manifest.json")
    if m.exists():
        d = json.loads(m.read_text())
        return {"version": d.get("version"), "transform": d.get("transform"), "books": d.get("books"),
                "marked": d.get("marked"), "about": d.get("about"), "stamped": True}
    try:
        import csv

        with open(paths.resolve(recipe), encoding="utf-8", newline="") as f:
            n = sum(1 for _ in csv.DictReader(f))
    except Exception:  # noqa: BLE001
        n = None
    return {"version": stem, "books": n, "stamped": False}


def schedule(spec: dict, run_id: str, values: dict | None = None, step: int | None = None) -> dict:
    """The scaffold's schedule and where the voyage is in it, from its own spec and the weight it logged.

    `values` (a `latest_many` row for this run) and `step` skip the two per-voyage reads: the at-sea page reads them
    for every arm in one query (24 November, audit #3)."""
    def _read(name: str):
        return values.get(name) if values is not None else latest(run_id, name)

    sc = ((spec.get("optim") or {}).get("scaffold") or {})
    total = int((spec.get("optim") or {}).get("steps") or 0) or (lambda v: int(v) if v else None)(
        _read("plan/total_steps"))
    hold, fade = sc.get("hold"), sc.get("fade")
    release = sc.get("release")
    weight = _read("scaffold/weight")
    step = step if step is not None else (latest_step(run_id) or 0)
    stage = "–"
    if total:
        if release is not None and step >= float(release) * total:
            stage = "content — released"
        elif hold is not None and step < float(hold) * total:
            stage = "hold"
        elif fade is not None and step < float(fade) * total:
            stage = "fade"
        else:
            stage = "content"

    # The top-level schedule is the scaffold's, and a voyage can give each head its own (10 November: the three
    # decayers fade while the other eight are released). Group the cards by the schedule they actually run, so
    # the page does not show one bar for a voyage that has two.
    def _f(obj: dict, key: str, fallback):
        v = obj.get(key, fallback)
        return None if v is None else float(v)

    groups: dict[tuple, dict] = {}

    def _add(card: str, hold_: float | None, fade_: float | None, rel_: float | None) -> None:
        kind = "release" if rel_ is not None else "fade"
        share = rel_ if rel_ is not None else (fade_ if fade_ is not None else 1.0)
        key = (kind, share, hold_, fade_)
        g = groups.setdefault(
            key, {"kind": kind, "share": share, "hold": hold_, "fade": fade_, "cards": [], "pins": 0}
        )
        g["cards"].append(card)
        g["pins"] += 1

    for h in sc.get("heads") or []:
        _add(h.get("card"), _f(h, "hold", hold), _f(h, "fade", fade), _f(h, "release", release))
    for card in sc.get("riddles") or {}:  # a riddle has no schedule of its own: it runs the scaffold's
        _add(card, _f({}, "hold", hold), _f({}, "fade", fade), _f({}, "release", release))

    out = []
    for g in groups.values():
        g["cards"] = sorted(set(g["cards"]))  # a card pinned twice is one card, two pins
        out.append(g)
    return {"hold": hold, "fade": fade, "release": release, "weight": weight, "stage": stage,
            "step": step, "total": total, "groups": out}


def latest_bpb(run_id: str):
    """bpb lives in the evals table, not in metrics (9 November: the arm cards read 0)."""
    row = rows(
        "select avg(bpb) as bpb from evals where run_id=:run_id and step=(select max(step) from evals where run_id=:run_id)",
        {"run_id": run_id},
    )
    return None if not row or row[0]["bpb"] is None else float(row[0]["bpb"])


def latest_many(run_ids: list[str]) -> dict[str, dict[str, float]]:
    """Every run's newest value of every metric name, in one query on Postgres (`fleet.metric_latest`) and one a run on
    SQLite (24 November, audit #3: the at-sea page asked seven times a ship for one, so a page of arms was 150+ round
    trips). {run_id: {name: value}}."""
    ids = [r for r in run_ids if r]
    out: dict[str, dict[str, float]] = {r: {} for r in ids}
    if not ids:
        return out
    if ledger_pg():
        from nothingup.viable import ledger_store

        for x in ledger_store.latest_rows(ids):
            out.setdefault(x["run_id"], {})[x["name"]] = x["value"]
        return out
    for rid in ids:
        for r in rows(
            "select name, value from (select name, value, row_number() over"
            " (partition by name order by step desc, rowid desc) as rn from metrics where run_id=?) where rn=1",
            [rid],
        ):
            out[rid][r["name"]] = r["value"]
    return out


def peaks_many(run_ids: list[str], prefixes: tuple[str, ...] | str = (), names: tuple[str, ...] = ()) -> dict[tuple[str, str], float]:
    """{(run_id, name): the highest value it ever read} for the metrics named (exact `names`, or starting with one of
    `prefixes`), in one query for all the runs (24 November, audit #3: the at-sea page's peak per card was one query
    each)."""
    ids = [r for r in run_ids if r]
    if not ids or not (prefixes or names):
        return {}
    if isinstance(prefixes, str):
        prefixes = (prefixes,)
    params: dict[str, object] = {}
    id_marks = []
    for i, rid in enumerate(ids):
        k = f"id_{i}"
        params[k] = rid
        id_marks.append(f":{k}")
    clauses = []
    if names:
        n_marks = []
        for i, n in enumerate(names):
            k = f"n_{i}"
            params[k] = n
            n_marks.append(f":{k}")
        clauses.append("name in (" + ",".join(n_marks) + ")")
    if prefixes:
        p_marks = []
        for i, p in enumerate(prefixes):
            k = f"p_{i}"
            params[k] = p + "%"
            p_marks.append(f"name like :{k}")
        clauses.append("(" + " or ".join(p_marks) + ")")
    return {
        (r["run_id"], r["name"]): r["peak"]
        for r in rows(
            f"select run_id, name, max(value) as peak from metrics where run_id in ({','.join(id_marks)})"
            f" and ({' or '.join(clauses)}) group by run_id, name",
            params,
        )
    }


def last_ts_many(run_ids: list[str]) -> dict[str, float]:
    """Every run's newest metric timestamp, in one query: the at-sea page's "did this voyage write anything lately"
    check was one query a run (24 November, audit #3)."""
    ids = [r for r in run_ids if r]
    if not ids:
        return {}
    params = {f"id_{i}": rid for i, rid in enumerate(ids)}
    marks = ",".join(f":id_{i}" for i in range(len(ids)))
    return {
        r["run_id"]: float(r["ts"])
        for r in rows(f"select run_id, max(ts) as ts from metrics where run_id in ({marks}) group by run_id", params)
        if r["ts"] is not None
    }


def last_step_many(run_ids: list[str]) -> dict[str, int]:
    """Every run's newest step, in one query (`latest_step` reads one a run)."""
    ids = [r for r in run_ids if r]
    if not ids:
        return {}
    params = {f"id_{i}": rid for i, rid in enumerate(ids)}
    marks = ",".join(f":id_{i}" for i in range(len(ids)))
    return {
        r["run_id"]: int(r["step"])
        for r in rows(f"select run_id, max(step) as step from metrics where run_id in ({marks}) group by run_id", params)
        if r["step"] is not None
    }


def bpb_many(run_ids: list[str]) -> dict[str, float]:
    """Every run's mean bpb at its newest eval step, in one query (the evals table, not metrics)."""
    ids = [r for r in run_ids if r]
    if not ids:
        return {}
    params = {f"id_{i}": rid for i, rid in enumerate(ids)}
    marks = ",".join(f":id_{i}" for i in range(len(ids)))
    return {
        r["run_id"]: float(r["bpb"])
        for r in rows(
            f"select e.run_id, avg(e.bpb) as bpb from evals e"
            f" join (select run_id, max(step) as step from evals where run_id in ({marks}) group by run_id) m"
            " on m.run_id = e.run_id and m.step = e.step group by e.run_id",
            params,
        )
        if r["bpb"] is not None
    }


def history_many(run_ids: list[str], prefixes: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> list[dict]:
    """[{run_id, name, step, value}] for every row of the metrics named, ordered by run, step, id. One query on
    Postgres (`history_rows`); one a run a prefix on SQLite. The callers build their series from it. `names` is for an
    exact set (a handful of card readings), `prefixes` for a family (`tricks/`)."""
    ids = [r for r in run_ids if r]
    if not ids or not (prefixes or names):
        return []
    if ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.history_rows(ids, prefixes=prefixes, names=names)
    out: list[dict] = []
    for rid in ids:
        for prefix in prefixes:
            out.extend(_metric_name_rows(rid, prefix))
    return out


def _metric_name_rows(run_id: str, prefix: str) -> list[dict]:
    if ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.metrics_matching(run_id, prefix)
    return rows(
        "select name, step, value from metrics where run_id=? and name like ? order by step, rowid",
        [run_id, prefix + "%"],
    )


def runs_meta() -> list[dict]:
    """Every run's identity and the few spec fields the dashboard sorts and filters by, without the whole `spec_json`
    text (24 November, audit #3: 21 endpoints read every run and its full spec to learn a preset). `spec_json` is
    still present for the callers that need it in full."""
    if ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.runs_meta()
    out = []
    for r in runs_rows():
        spec = json.loads(r.get("spec_json") or "{}")
        out.append({
            **r,
            "preset": (spec.get("model") or {}).get("preset"),
            "seed": spec.get("seed"),
            "sop": spec.get("sop"),
            "fitout": spec.get("fitout"),
            "batch_tokens": (spec.get("optim") or {}).get("batch_tokens"),
            "first_set": (((spec.get("eval") or {}).get("sets") or [None])[0]),
        })
    return out


def latest(run_id: str, name: str):
    if ledger_pg():
        row = rows(
            "select value from fleet.metric_latest where run_id=:run_id and name=:name",
            {"run_id": run_id, "name": name},
        )
        if row:
            return float(row[0]["value"])
        return None
    row = rows("select value from metrics where run_id=? and name=? order by step desc limit 1", [run_id, name])
    return None if not row else float(row[0]["value"])


def latest_step(run_id: str):
    if ledger_pg():
        row = rows("select max(step) as step from fleet.metric_latest where run_id=:run_id", {"run_id": run_id})
        return None if not row or row[0]["step"] is None else int(row[0]["step"])
    row = rows("select max(step) as step from metrics where run_id=?", [run_id])
    return None if not row or row[0]["step"] is None else int(row[0]["step"])


def chaining(run_id: str, values: dict | None = None):
    lifts = []
    for t in ("breeders_test", "mill_test", "between_test", "pigeonhole_test"):
        v = (values.get(f"tricks/{t}/lift") if values is not None else latest(run_id, f"tricks/{t}/lift"))
        if v is not None:
            lifts.append(v)
    return sum(lifts) / len(lifts) if lifts else None


# ---------------------------------------------------------------- /api/metrics?names=&points=


def wanted(names: str, have) -> list[str]:
    """The metric names a `names=` asks for, among `have`: a comma list, where an entry ending in `*` is a prefix."""
    exact, prefixes = set(), []
    for n in (x.strip() for x in names.split(",")):
        if not n:
            continue
        if n.endswith("*"):
            prefixes.append(n[:-1])
        else:
            exact.add(n)
    return [h for h in have if h in exact or any(h.startswith(p) for p in prefixes)]


def downsample(steps: list, values: list, points: int) -> list[list]:
    """[steps, values] cut to about `points` points: evenly spaced over the series, always keeping the first, the
    last, the lowest and the highest (finite) value, so a chart's ends and extremes survive the cap. A series of
    `points` or fewer comes back as it is; with points < 4 the four kept points can exceed the cap."""
    n = len(steps)
    if points <= 0 or n <= points:
        return [steps, values]
    finite = [i for i, v in enumerate(values) if isinstance(v, (int, float)) and math.isfinite(v)]
    keep = {0, n - 1}
    if finite:
        keep.add(min(finite, key=lambda i: values[i]))
        keep.add(max(finite, key=lambda i: values[i]))
    budget = points - len(keep)
    if budget > 0:
        # `budget` interior points, evenly spaced between the ends
        for k in range(1, budget + 1):
            keep.add(round(k * (n - 1) / (budget + 1)))
    idx = sorted(keep)
    return [[steps[i] for i in idx], [values[i] for i in idx]]


def cap_of(points: str | int) -> int:
    """`points=` as a cap: a positive whole number, else no cap (0)."""
    try:
        return max(int(points or 0), 0)
    except (TypeError, ValueError):
        return 0


def metrics(run: str, names: str = "", points: str | int = "") -> dict:
    """server.api_metrics on Postgres with its optional bounds: `names` (a comma list, `prefix*` allowed) reads only
    those series, by their names in fleet.metric_latest; `points` caps each series (downsample). Moved from
    thorp/dash/batched.py (24 November, audit #5): a domain read, so `thorp.passport` may call it."""
    from nothingup.viable import ledger_store

    if names:
        out = ledger_store.metrics_series_named(run, wanted(names, ledger_store.metric_names(run)))
    else:
        out = ledger_store.metrics_series(run)
    cap = cap_of(points)
    if cap > 0:
        out = {k: downsample(s[0], s[1], cap) for k, s in out.items()}
    return out
