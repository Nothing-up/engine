"""Postgres ledger read/query helpers extracted from `nothingup.viable.ledger_store`."""

from __future__ import annotations

import json
import time

from sqlalchemy import func, select, text

from nothingup.viable.ledger_store import (
    BOOK_LOSS_PREFIX,
    Artifact,
    BookLoss,
    BookLossKey,
    Eval,
    Metric,
    Run,
    RunKey,
    _book_loss_rows,
    _book_prefix_of,
    _book_run_pk,
    _split_loss_names,
    _table,
)

# ---------------------------------------------------------------- read helpers (the cut-over's readers)

_RUN_COLUMNS = ("run_id", "name", "ship", "spec_json", "commit", "hardware", "started", "finished", "status", "tokens_seen", "wall_minutes", "yard_id", "spec_sha", "artifact_root", "corpus_sha", "corpus_version")


def get_run(run_id: str) -> dict | None:
    """One run's row, as the SQLite `Ledger.get_run` returns it (the `spec_json` stays a string)."""
    from nothingup.viable import store

    with store.session() as s:
        r = s.get(Run, run_id)
        return {c: getattr(r, c) for c in _RUN_COLUMNS} if r else None


def get_run_by_name(name: str, finished: bool | None = None) -> dict | None:
    """The newest run named `name` (optionally only finished ones), as `get_run` returns it."""
    from nothingup.viable import store

    q = select(Run).where(Run.name == name)
    if finished:
        q = q.where(Run.status == "finished")
    q = q.order_by(Run.started.desc().nullslast()).limit(1)
    with store.session() as s:
        r = s.scalar(q)
    return {c: getattr(r, c) for c in _RUN_COLUMNS} if r else None


def find_run(arg: str) -> dict | None:
    """A run by name, or by a unique prefix of its run_id (newest started first), as `get_run` returns it."""
    r = get_run_by_name(arg)
    if r:
        return r
    from nothingup.viable import store

    with store.session() as s:
        row = s.scalar(select(Run).where(Run.run_id.like(arg + "%")).order_by(Run.started.desc().nullslast()).limit(1))
    return {c: getattr(row, c) for c in _RUN_COLUMNS} if row else None


def latest_artifact_text(run_id: str, kind: str) -> str | None:
    """The latest artifact of `kind`'s text, or None (SQLite's `order by step desc, rowid desc limit 1`)."""
    from nothingup.viable import store

    q = (
        select(Artifact.text)
        .where(Artifact.run_id == run_id, Artifact.kind == kind)
        .order_by(Artifact.step.desc(), Artifact.id.desc())
        .limit(1)
    )
    with store.session() as s:
        return s.scalar(q)


def all_runs() -> list[dict]:
    """Every run, newest first, as `server.api_runs` reads them (without the per-run derived fields)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(select(Run).order_by(Run.started.desc().nullslast()))
        return [{c: getattr(r, c) for c in _RUN_COLUMNS} for r in rows]


def runs_meta() -> list[dict]:
    """Every run's identity plus the few spec fields the dashboard filters by (preset, seed, sop, fitout,
    batch_tokens, first eval set), extracted in SQL: 21 endpoints used to read every run and its whole `spec_json` text
    to learn one of these (24 November, audit #3). `spec_json` is carried too, for a caller that needs it in full."""

    from nothingup.viable import store

    with store.session() as s:
        got = s.execute(
            text(
                "select run_id, name, ship, status, started, finished, tokens_seen, wall_minutes, \"commit\", hardware,"
                " yard_id, spec_json, corpus_sha, corpus_version,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'model' ->> 'preset' as preset,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'seed' as seed,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end ->> 'sop' as sop,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end ->> 'fitout' as fitout,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'optim' ->> 'batch_tokens' as batch_tokens,"
                " case when spec_json ~ '^\\s*\\{' then spec_json::jsonb else '{}'::jsonb end -> 'eval' -> 'sets' ->> 0 as first_set"
                " from fleet.runs order by started"
            )
        ).mappings()
        out = []
        for r in got:
            d = dict(r)
            if isinstance(d.get("seed"), str):  # jsonb decodes itself; a text-cast seed is parsed
                d["seed"] = json.loads(d["seed"])
            d["batch_tokens"] = int(d["batch_tokens"]) if d.get("batch_tokens") not in (None, "") else None
            out.append(d)
        return out


def runs_by_ship(ship: str) -> list[dict]:
    """A ship's finished voyages, newest first (its sailings)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(
            select(Run).where(Run.ship == ship, Run.status == "finished").order_by(Run.started.desc().nullslast())
        )
        return [{c: getattr(r, c) for c in _RUN_COLUMNS} for r in rows]


def metrics_series(run_id: str) -> dict[str, list]:
    """A run's metrics as `server.api_metrics` returns them: {name: [[steps], [values]]}, the later row at one
    step standing (SQLite's `order by step, rowid`). Per-book losses come from the compact `fleet.book_losses`."""
    from nothingup.viable import store

    out: dict[str, list] = {}
    with store.session() as s:
        rows = s.execute(
            select(Metric.step, Metric.name, Metric.value)
            .where(Metric.run_id == run_id)
            .order_by(Metric.step, Metric.id)
        ).all()
        run_pk = _book_run_pk(s, run_id)
        if run_pk is not None:
            for bid, step, loss in _book_loss_rows(s, run_pk):
                series = out.setdefault(BOOK_LOSS_PREFIX + bid, [[], []])
                series[0].append(step)
                series[1].append(loss)
    for step, name, value in rows:
        if name.startswith(BOOK_LOSS_PREFIX):
            continue  # the compact table is the one source, even while an old metrics table is still around
        series = out.setdefault(name, [[], []])
        if series[0] and series[0][-1] == step:
            series[1][-1] = value
        else:
            series[0].append(step)
            series[1].append(value)
    return out


def metric_at(run_id: str, name: str, which: str = "last") -> float | None:
    """The first or last value of one metric (SQLite's `_metric`)."""
    from nothingup.viable import store

    if name.startswith(BOOK_LOSS_PREFIX):
        book_id = name[len(BOOK_LOSS_PREFIX) :]
        with store.session() as s:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is None:
                return None
            q = (
                select(BookLoss.loss)
                .join(BookLossKey, BookLossKey.book_pk == BookLoss.book_pk)
                .where(BookLoss.run_pk == run_pk, BookLossKey.book_id == book_id)
                .order_by(BookLoss.step.desc() if which == "last" else BookLoss.step.asc())
                .limit(1)
            )
            return s.scalar(q)
    q = select(Metric.value).where(Metric.run_id == run_id, Metric.name == name).order_by(
        Metric.step.desc() if which == "last" else Metric.step.asc(), Metric.id.desc() if which == "last" else Metric.id.asc()
    ).limit(1)
    with store.session() as s:
        return s.scalar(q)


def evals(run_id: str) -> list[dict]:
    """A run's evals, as `server.api_evals` returns them (the column stays `set`)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(select(Eval).where(Eval.run_id == run_id).order_by(Eval.step, Eval.book_id, Eval.id))
        return [
            {"run_id": r.run_id, "step": r.step, "set": r.eval_set, "book_id": r.book_id,
             "ce_nats": r.ce_nats, "bpb": r.bpb, "tokens": r.tokens, "bytes": r.bytes}
            for r in rows
        ]


def latest_evals(run_id: str, eval_set: str) -> list[dict]:
    """A run's eval rows at its latest step for one set, as `{book_id, bpb}` (the SQLite `step=(select max(step) ...)`)."""
    from nothingup.viable import store

    with store.session() as s:
        max_step = s.scalar(
            select(func.max(Eval.step)).where(Eval.run_id == run_id, Eval.eval_set == eval_set)
        )
        if max_step is None:
            return []
        rows = s.scalars(
            select(Eval).where(
                Eval.run_id == run_id, Eval.eval_set == eval_set, Eval.step == max_step
            ).order_by(Eval.book_id, Eval.id)
        ).all()
    return [{"book_id": r.book_id, "bpb": r.bpb} for r in rows]


def artifact(run_id: str, kind: str, latest: bool = True) -> dict | None:
    """The latest (or first) artifact of a kind, as `server._artifact` returns it."""
    from nothingup.viable import store

    q = select(Artifact.step, Artifact.path, Artifact.sha1, Artifact.text).where(
        Artifact.run_id == run_id, Artifact.kind == kind
    ).order_by(Artifact.step.desc() if latest else Artifact.step.asc(), Artifact.id.desc() if latest else Artifact.id.asc()).limit(1)
    with store.session() as s:
        row = s.execute(q).first()
    return {"step": row[0], "path": row[1], "sha1": row[2], "text": row[3]} if row else None


def metric_series(run_id: str, name: str) -> list[list]:
    """[steps, values] for one named metric, ordered by step then id (the later row at one step stands)."""
    from nothingup.viable import store

    if name.startswith(BOOK_LOSS_PREFIX):
        book_id = name[len(BOOK_LOSS_PREFIX) :]
        with store.session() as s:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is None:
                return [[], []]
            rows = s.execute(
                select(BookLoss.step, BookLoss.loss)
                .join(BookLossKey, BookLossKey.book_pk == BookLoss.book_pk)
                .where(BookLoss.run_pk == run_pk, BookLossKey.book_id == book_id)
                .order_by(BookLoss.step)
            ).all()
        return [[st for st, _ in rows], [float(v) for _, v in rows]]
    with store.session() as s:
        rows = s.execute(
            select(Metric.step, Metric.value)
            .where(Metric.run_id == run_id, Metric.name == name)
            .order_by(Metric.step, Metric.id)
        ).all()
    steps, values = [], []
    for step, value in rows:
        if steps and steps[-1] == step:
            values[-1] = value
        else:
            steps.append(step)
            values.append(value)
    return [steps, values]


def metrics_matching(run_id: str, prefix: str) -> list[dict]:
    """Rows [{name, step, value}] for metrics whose name starts with `prefix`, ordered by step then name.

    Non-loss names resolve through `fleet.metric_latest`'s `text_pattern_ops` prefix index and then probe
    `fleet.metrics` by exact `(run_id, name)`; `loss/book/*` reads the compact `fleet.book_losses` (24 November
    compaction), so a `/api/metrics?names=loss/book/*` read never touches the 37 GB history table."""

    from nothingup.viable import store

    out: list[dict] = []
    with store.session() as s:
        touches_loss = prefix.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(prefix)
        if touches_loss:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is not None:
                for bid, step, loss in _book_loss_rows(s, run_pk, book_prefix=_book_prefix_of(prefix)):
                    out.append({"name": BOOK_LOSS_PREFIX + bid, "step": step, "value": loss})
        if not prefix.startswith(BOOK_LOSS_PREFIX):
            rows = s.execute(
                text(
                    "select m.name, m.step, m.value"
                    " from fleet.metric_latest l"
                    " join fleet.metrics m on m.run_id = l.run_id and m.name = l.name"
                    " where l.run_id = :r and l.name like :p and l.name not like 'loss/book/%'"
                    " order by m.step, m.id"
                ),
                {"r": run_id, "p": prefix + "%"},
            ).all()
            out.extend({"name": n, "step": st, "value": v} for n, st, v in rows)
    out.sort(key=lambda r: (r["step"], r["name"]))
    return out


def metrics_max(run_id: str, names: list[str]) -> dict[str, float]:
    """{name: max value} over all rows for the given names (as SQLite's `select name, max(value) ... group by name`)."""
    from nothingup.viable import store

    if not names:
        return {}
    books, other = _split_loss_names(names)
    out: dict[str, float] = {}
    with store.session() as s:
        run_pk = _book_run_pk(s, run_id) if books else None
        if run_pk is not None and books:
            rows = s.execute(
                select(BookLossKey.book_id, func.max(BookLoss.loss))
                .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                .where(BookLoss.run_pk == run_pk, BookLossKey.book_id.in_(books))
                .group_by(BookLossKey.book_id)
            ).all()
            out.update({BOOK_LOSS_PREFIX + b: float(x) for b, x in rows if x is not None})
        if other:
            rows = s.execute(
                select(Metric.name, func.max(Metric.value))
                .where(Metric.run_id == run_id, Metric.name.in_(other))
                .group_by(Metric.name)
            ).all()
            out.update({n: x for n, x in rows if x is not None})
    return out


def metrics_named(run_id: str, names: set[str]) -> list[dict]:
    """Rows [{name, step, value}] for the exact names, value not null, ordered by step then id (then name)."""
    from nothingup.viable import store

    if not names:
        return []
    books, other = _split_loss_names(names)
    out: list[dict] = []
    with store.session() as s:
        run_pk = _book_run_pk(s, run_id) if books else None
        if run_pk is not None and books:
            for bid, step, loss in _book_loss_rows(s, run_pk, book_ids=books):
                out.append({"name": BOOK_LOSS_PREFIX + bid, "step": step, "value": loss})
        if other:
            rows = s.execute(
                select(Metric.name, Metric.step, Metric.value)
                .where(Metric.run_id == run_id, Metric.name.in_(other), Metric.value.isnot(None))
                .order_by(Metric.step, Metric.id)
            ).all()
            out.extend({"name": n, "step": st, "value": v} for n, st, v in rows)
    out.sort(key=lambda r: (r["step"], r["name"]))
    return out


def metric_max_ts(run_id: str, name: str) -> float | None:
    """The latest write timestamp of one metric (as SQLite's `select max(ts) ...`). The compact per-book table
    does not carry a write time, so a `loss/book/*` name has none (None), as a missing row would."""
    from nothingup.viable import store

    if name.startswith(BOOK_LOSS_PREFIX):
        return None
    with store.session() as s:
        return s.scalar(select(func.max(Metric.ts)).where(Metric.run_id == run_id, Metric.name == name))


def artifacts_of_kind(run_id: str, kind: str) -> list[dict]:
    """Every artifact of a kind, ordered by step then id (as `select ... from run_artifacts where kind=? order by step, rowid`)."""
    from nothingup.viable import store

    with store.session() as s:
        rows = s.scalars(
            select(Artifact).where(Artifact.run_id == run_id, Artifact.kind == kind).order_by(Artifact.step, Artifact.id)
        ).all()
    return [{"step": r.step, "path": r.path, "sha1": r.sha1, "text": r.text} for r in rows]


# ---------------------------------------------------------------- the newest value of every metric (11 November)
#
# `fleet.metric_latest` (migration z7u0v3w6x9y2) holds, per (run_id, name), the metrics row that is newest by (step, id):
# its step, value, ts and id (`metric_id`). Statement-level triggers on fleet.metrics keep it; `backfill_latest` fills
# it from the history (`thorp store latest`). The dashboard's "last value of each matching metric for every run"
# reads it (one table of ~200 x ~1,500 rows) instead of each run's whole history, and its name list narrows a
# history read to exact (run_id, name) index ranges (the architecture audit, item 7).

_FILL_RUN = """
insert into fleet.metric_latest as l (run_id, name, step, value, ts, metric_id)
select distinct on (name) run_id, name, step, value, ts, id
from fleet.metrics where run_id = :run
order by name desc, step desc, id desc
on conflict (run_id, name) do update
    set step = excluded.step, value = excluded.value, ts = excluded.ts, metric_id = excluded.metric_id
    where (excluded.step, excluded.metric_id) > (l.step, l.metric_id)
       or not exists (select 1 from fleet.metrics m where m.id = l.metric_id)
"""
_PRUNE_RUN = """
delete from fleet.metric_latest l
where l.run_id = :run and not exists (select 1 from fleet.metrics m where m.id = l.metric_id)
"""
# every run_id in fleet.metrics, by skipping along the (run_id, ...) index (a loose index scan: one probe a run, not a
# read of 16M index entries)
_METRIC_RUNS = """
with recursive r(run_id) as (
    (select run_id from fleet.metrics order by run_id limit 1)
    union all
    select (select m.run_id from fleet.metrics m where m.run_id > r.run_id order by m.run_id limit 1)
    from r where r.run_id is not null
)
select run_id from r where run_id is not null
"""


def backfill_latest(only: list[str] | None = None, log=print) -> dict:
    """Fill fleet.metric_latest from fleet.metrics, run by run, each in its own short transaction, so a trainer's insert
    (whose trigger upserts the same rows) never waits more than one run's fill. Idempotent: a stored row is replaced
    only by a newer one, or when the row it names is gone; a pair with no rows left is dropped. Returns the counts and
    the seconds taken."""

    from nothingup.viable import store

    t0 = time.time()
    with store.session() as s:
        runs = only or sorted(
            {r for (r,) in s.execute(text(_METRIC_RUNS))}
            | {r for (r,) in s.execute(text("select distinct run_id from fleet.metric_latest"))}
        )
    upserted = pruned = 0
    for i, rid in enumerate(runs, 1):
        with store.session() as s:  # one transaction, committed on leaving
            upserted += s.execute(text(_FILL_RUN), {"run": rid}).rowcount
            pruned += s.execute(text(_PRUNE_RUN), {"run": rid}).rowcount
        if log and i % 25 == 0:
            log(f"metric_latest: {i}/{len(runs)} runs, {time.time() - t0:.1f}s")
    return {"runs": len(runs), "upserted": upserted, "pruned": pruned, "seconds": round(time.time() - t0, 1)}


def latest_mismatches(run_ids: list[str]) -> list[dict]:
    """Where fleet.metric_latest differs from the newest metrics row per name, for these runs ([] when it agrees):
    the check behind `thorp store latest`, and the triggers' test."""

    from nothingup.viable import store

    with store.session() as s:
        rows = s.execute(
            text(
                "with truth as (select distinct on (run_id, name) run_id, name, step, value, ts, id from fleet.metrics"
                " where run_id = any(:runs) order by run_id, name, step desc, id desc)"
                " select coalesce(t.run_id, l.run_id) as run_id, coalesce(t.name, l.name) as name,"
                " t.step as want_step, t.value as want_value, t.id as want_id,"
                " l.step as got_step, l.value as got_value, l.metric_id as got_id"
                " from truth t full join (select * from fleet.metric_latest where run_id = any(:runs)) l"
                " on l.run_id = t.run_id and l.name = t.name"
                " where t.id is distinct from l.metric_id or t.step is distinct from l.step"
                " or t.value is distinct from l.value or t.ts is distinct from l.ts"
            ),
            {"runs": list(run_ids)},
        ).mappings()
        return [dict(r) for r in rows]


def _name_predicate(col: str, prefixes: tuple[str, ...], names: tuple[str, ...], params: dict) -> str:
    """Build an index-friendly predicate for exact `names` and/or prefix `LIKE` clauses.

    Expanding prefixes into `col LIKE :p0 OR col LIKE :p1` lets Postgres use the `text_pattern_ops`
    B-tree index via Index/BitmapOr scans instead of falling back to a Parallel Seq Scan on `LIKE ANY(...)`."""
    clauses: list[str] = []
    if names:
        params["names"] = list(names)
        clauses.append(f"{col} = any(:names)")
    for i, p in enumerate(prefixes):
        key = f"pfx_{i}"
        params[key] = p + "%"
        clauses.append(f"{col} like :{key}")
    return "(" + " or ".join(clauses) + ")"


def latest_rows(run_ids: list[str], prefixes: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> list[dict]:
    """[{run_id, name, step, value, metric_id}] from fleet.metric_latest (and, for `loss/book/*`, the compact
    fleet.book_losses): each run's newest row of every metric named in `names` or starting with one of `prefixes`,
    ordered by run, then (step, id) as the history is."""
    from sqlalchemy import or_
    from sqlalchemy.dialects.postgresql import distinct_on

    from nothingup.viable import store

    if not run_ids or not (prefixes or names):
        return []
    loss_names = [n for n in names if n.startswith(BOOK_LOSS_PREFIX)]
    loss_prefixes = tuple(p for p in prefixes if p.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(p))
    metric_prefixes = tuple(p for p in prefixes if p not in loss_prefixes)
    metric_names = tuple(n for n in names if not n.startswith(BOOK_LOSS_PREFIX))
    out: list[dict] = []
    with store.session() as s:
        if metric_prefixes or metric_names:
            params: dict = {"runs": list(run_ids)}
            pred = _name_predicate("name", metric_prefixes, metric_names, params)
            rows = s.execute(
                text(
                    f"select run_id, name, step, value, metric_id from fleet.metric_latest"
                    f" where run_id = any(:runs) and {pred}"
                    f" order by run_id, step, metric_id"
                ),
                params,
            ).mappings()
            out.extend(dict(r) for r in rows)
        if loss_names or loss_prefixes:
            q = (
                select(RunKey.run_id, BookLossKey.book_id, BookLoss.step, BookLoss.loss)
                .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                .join(RunKey, RunKey.run_pk == BookLoss.run_pk)
                .where(RunKey.run_id.in_(list(run_ids)))
            )
            clauses = []
            if loss_names:
                clauses.append(BookLossKey.book_id.in_([n[len(BOOK_LOSS_PREFIX) :] for n in loss_names]))
            clauses.extend(BookLossKey.book_id.like(_book_prefix_of(p) + "%") for p in loss_prefixes)
            if clauses:
                q = q.where(or_(*clauses))
            q = q.ext(distinct_on(RunKey.run_id, BookLossKey.book_id)).order_by(
                RunKey.run_id, BookLossKey.book_id, BookLoss.step.desc()
            )
            out.extend(
                {"run_id": r, "name": BOOK_LOSS_PREFIX + b, "step": st, "value": float(v), "metric_id": 0}
                for r, b, st, v in s.execute(q).all()
            )
    out.sort(key=lambda r: (r["run_id"], r["step"], r["metric_id"] or 0))
    return out


def history_rows(
    run_ids: list[str], prefixes: tuple[str, ...] = (), names: tuple[str, ...] = (), flat_after: str = ""
) -> list[dict]:
    """[{run_id, name, step, value}] for every row of the matching metrics of these runs, ordered by run, then step,
    then id (as `metrics_matching` and `metric_series` read one run). The names come from fleet.metric_latest, so the
    read is exact (run_id, name) index ranges, not a filter over each run's whole history; `loss/book/*` comes
    from the compact fleet.book_losses. `flat_after` drops a name with a further "/" after that prefix (the readers'
    `count("/") > 1` for grad_norm/layer_<i>)."""
    from sqlalchemy import or_

    from nothingup.viable import store

    if not run_ids or not (prefixes or names):
        return []
    loss_prefixes = tuple(p for p in prefixes if p.startswith(BOOK_LOSS_PREFIX) or BOOK_LOSS_PREFIX.startswith(p))
    metric_prefixes = tuple(p for p in prefixes if p not in loss_prefixes)
    loss_names = [n for n in names if n.startswith(BOOK_LOSS_PREFIX)]
    metric_names = tuple(n for n in names if not n.startswith(BOOK_LOSS_PREFIX))
    out: list[dict] = []
    with store.session() as s:
        if metric_prefixes or metric_names:
            params: dict = {"runs": list(run_ids)}
            pred = _name_predicate("l.name", metric_prefixes, metric_names, params)
            flat = ""
            if flat_after:
                params["deeper"] = flat_after + "%/%"
                flat = " and l.name not like :deeper"
            rows = s.execute(
                text(
                    f"select m.run_id, m.name, m.step, m.value from fleet.metric_latest l"
                    f" join fleet.metrics m on m.run_id = l.run_id and m.name = l.name"
                    f" where l.run_id = any(:runs) and {pred}{flat}"
                    f" order by m.run_id, m.step, m.id"
                ),
                params,
            ).all()
            out.extend({"run_id": r, "name": n, "step": st, "value": v} for r, n, st, v in rows)
        if loss_names or loss_prefixes:
            q = (
                select(RunKey.run_id, BookLossKey.book_id, BookLoss.step, BookLoss.loss)
                .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                .join(RunKey, RunKey.run_pk == BookLoss.run_pk)
                .where(RunKey.run_id.in_(list(run_ids)))
            )
            clauses = []
            if loss_names:
                clauses.append(BookLossKey.book_id.in_([n[len(BOOK_LOSS_PREFIX) :] for n in loss_names]))
            clauses.extend(BookLossKey.book_id.like(_book_prefix_of(p) + "%") for p in loss_prefixes)
            if clauses:
                q = q.where(or_(*clauses))
            q = q.order_by(RunKey.run_id, BookLossKey.book_id, BookLoss.step)
            for r, b, st, v in s.execute(q).all():
                name = BOOK_LOSS_PREFIX + b
                if flat_after and name.startswith(flat_after) and "/" in name[len(flat_after) :]:
                    continue
                out.append({"run_id": r, "name": name, "step": st, "value": float(v)})
    out.sort(key=lambda r: (r["run_id"], r["step"], r["name"]))
    return out


def metric_names(run_id: str) -> list[str]:
    """A run's metric names, from fleet.metric_latest and the compact fleet.book_losses (sorted)."""

    from nothingup.viable import store

    with store.session() as s:
        names = {n for (n,) in s.execute(text("select name from fleet.metric_latest where run_id = :r"), {"r": run_id})}
        run_pk = _book_run_pk(s, run_id)
        if run_pk is not None:
            names |= {
                BOOK_LOSS_PREFIX + b
                for (b,) in s.execute(
                    select(BookLossKey.book_id)
                    .join(BookLoss, BookLoss.book_pk == BookLossKey.book_pk)
                    .where(BookLoss.run_pk == run_pk)
                    .distinct()
                )
            }
    return sorted(names)


def metrics_series_named(run_id: str, names: list[str]) -> dict[str, list]:
    """`metrics_series` for the named metrics only: {name: [[steps], [values]]}, the later row at one step standing."""
    from nothingup.viable import store

    out: dict[str, list] = {}
    if not names:
        return out
    books, other = _split_loss_names(names)
    with store.session() as s:
        if other:
            rows = s.execute(
                select(Metric.step, Metric.name, Metric.value)
                .where(Metric.run_id == run_id, Metric.name.in_(list(other)))
                .order_by(Metric.step, Metric.id)
            ).all()
            for step, name, value in rows:
                series = out.setdefault(name, [[], []])
                if series[0] and series[0][-1] == step:
                    series[1][-1] = value
                else:
                    series[0].append(step)
                    series[1].append(value)
        if books:
            run_pk = _book_run_pk(s, run_id)
            if run_pk is not None:
                for bid, step, loss in _book_loss_rows(s, run_pk, book_ids=books):
                    series = out.setdefault(BOOK_LOSS_PREFIX + bid, [[], []])
                    series[0].append(step)
                    series[1].append(loss)
    return out


def runs_rows(run_ids: list[str] | None = None) -> list[dict]:
    """Rows of fleet.runs as `all_runs` gives them, newest first, optionally only these ids (one query)."""
    from nothingup.viable import store

    q = select(Run).order_by(Run.started.desc().nullslast())
    if run_ids is not None:
        q = q.where(Run.run_id.in_(list(run_ids)))
    with store.session() as s:
        return [{c: getattr(r, c) for c in _RUN_COLUMNS} for r in s.scalars(q)]


def first_artifacts(run_ids: list[str], kind: str) -> dict[str, dict]:
    """{run_id: {step, path, sha1, text}}: each run's first artifact of a kind (`artifact(..., latest=False)`), in one query."""

    from nothingup.viable import store

    if not run_ids:
        return {}
    with store.session() as s:
        rows = s.execute(
            text(
                "select distinct on (run_id) run_id, step, path, sha1, text from fleet.run_artifacts"
                " where run_id = any(:runs) and kind = :kind order by run_id, step, id"
            ),
            {"runs": list(run_ids), "kind": kind},
        ).mappings()
        return {r["run_id"]: {"step": r["step"], "path": r["path"], "sha1": r["sha1"], "text": r["text"]} for r in rows}


def recipe_book_counts(run_ids: list[str]) -> dict[str, int]:
    """{run_id: n_books} computed in SQL from each run's first `recipe` artifact (without shipping the JSON
    payload over the wire), falling back to `fleet.run_documents` for runs with no recipe artifact."""

    from nothingup.viable import store

    if not run_ids:
        return {}
    ids = list(run_ids)
    out: dict[str, int] = {}
    with store.session() as s:
        rows = s.execute(
            text(
                "select distinct on (run_id) run_id,"
                " case"
                "   when text like '{%' then coalesce((text::jsonb ->> 'n_books')::int,"
                "     jsonb_array_length(coalesce(text::jsonb -> 'books', '[]'::jsonb)))"
                "   when text like '[%' then jsonb_array_length(text::jsonb)"
                "   else null"
                " end as n_books"
                " from fleet.run_artifacts"
                " where run_id = any(:runs) and kind = 'recipe' and text <> ''"
                " order by run_id, step, id"
            ),
            {"runs": ids},
        ).mappings()
        for r in rows:
            if r["n_books"] is not None:
                out[r["run_id"]] = int(r["n_books"])
        missing = [rid for rid in ids if rid not in out]
        if missing and _table(s, "fleet.run_documents"):
            rd_rows = s.execute(
                text(
                    "select run_id, count(distinct document_id)::int as n_books"
                    " from fleet.run_documents"
                    " where run_id = any(:runs)"
                    " group by run_id"
                ),
                {"runs": missing},
            ).mappings()
            for r in rd_rows:
                if r["n_books"]:
                    out[r["run_id"]] = int(r["n_books"])
    return out


def artifacts_of_kind_many(run_ids: list[str], kind: str) -> dict[str, list[dict]]:
    """{run_id: [{step, text}]}: `artifacts_of_kind` for many runs in one query (step, then id, order)."""

    from nothingup.viable import store

    out: dict[str, list[dict]] = {}
    if not run_ids:
        return out
    with store.session() as s:
        for r in s.execute(
            text("select run_id, step, text from fleet.run_artifacts where run_id = any(:runs) and kind = :kind order by run_id, step, id"),
            {"runs": list(run_ids), "kind": kind},
        ).mappings():
            out.setdefault(r["run_id"], []).append({"step": r["step"], "text": r["text"]})
    return out


def history_of_pairs(pairs: list[tuple[str, str]]) -> list[dict]:
    """[{run_id, name, step, value}] for every row of these exact (run_id, name) pairs, ordered by run, then step,
    then id: one index range a pair, in one query."""

    from nothingup.viable import store

    if not pairs:
        return []
    with store.session() as s:
        rows = s.execute(
            text(
                "select m.run_id, m.name, m.step, m.value from unnest(cast(:runs as text[]), cast(:names as text[])) as p(run_id, name)"
                " join fleet.metrics m on m.run_id = p.run_id and m.name = p.name order by m.run_id, m.step, m.id"
            ),
            {"runs": [p[0] for p in pairs], "names": [p[1] for p in pairs]},
        ).all()
    return [{"run_id": r, "name": n, "step": st, "value": v} for r, n, st, v in rows]
