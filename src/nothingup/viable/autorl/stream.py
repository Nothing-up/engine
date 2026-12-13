"""The observation stream: what a supervisor can see of a voyage, in the order the voyage wrote it down.

A run's record is already a time series, so the stream is a thin, honest reading of it: the per-step metrics the
trainer writes (`loss`, `lr`, `step_ms`, `tokens_per_s`, `tokens_seen` every step; `grad_norm`, `param_norm`,
`mem_gb` every 50), the aggregated evaluators (`eval/<set>/bpb_mean` every `eval.every_steps`), and the run's own
row (status, wall clock, tokens). No new instrumentation: if a Perceptor needs a number the voyage does not write,
that is a finding about the Perceptor, not a reason to fetch it elsewhere.

The rows come from `fleet.metrics`, the same store the dashboard reads, through `ledger.reader()` so a hired box's own
log reads the same way. `from_ledger` is the only function here that touches the store; everything else is pure,
which is what lets the fault suite run without one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

# the series a stream always tries to carry; a run missing one is read with what it has
SERIES = (
    "loss",
    "lr",
    "step_ms",
    "tokens_per_s",
    "tokens_seen",
    "grad_norm",
    "param_norm",
    "mem_gb",
)

EVAL_SUFFIX = "/bpb_mean"


@dataclass(frozen=True)
class Point:
    """One step's readings. `values` holds only the series that wrote at that step."""

    step: int
    values: dict[str, float]

    def get(self, name: str) -> float | None:
        return self.values.get(name)


@dataclass
class RunStream:
    """A voyage as it can be observed: its steps, its evals, and the row that says how it ended."""

    run_id: str
    name: str
    status: str
    points: list[Point] = field(default_factory=list)
    evals: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    wall_minutes: float | None = None
    tokens_seen: int | None = None
    spec: dict = field(default_factory=dict)

    # -- the readings -------------------------------------------------------

    @property
    def last_step(self) -> int:
        return self.points[-1].step if self.points else 0

    @property
    def size(self) -> str | None:
        return ((self.spec or {}).get("chartered") or {}).get("size")

    @property
    def version(self) -> int | None:
        return ((self.spec or {}).get("chartered") or {}).get("version")

    def series(self, name: str) -> list[tuple[int, float]]:
        """A metric's (step, value) pairs, in step order. A non-finite value is kept: an inf is evidence."""
        return [(p.step, p.values[name]) for p in self.points if name in p.values]

    def values(self, name: str) -> list[float]:
        return [v for _, v in self.series(name)]

    def between(self, name: str, lo: int, hi: int) -> list[tuple[int, float]]:
        return [(s, v) for s, v in self.series(name) if lo <= s <= hi]

    def at_or_before(self, step: int) -> Point | None:
        best = None
        for p in self.points:
            if p.step <= step:
                best = p
            else:
                break
        return best

    def window(self, step: int, steps: int) -> list[Point]:
        """The points in the `steps` before `step`, inclusive."""
        return [p for p in self.points if step - steps < p.step <= step]

    def spec_value(self, path: str, default=None):
        """A dotted value from the rendered spec (`optim.grad_clip`), else `default`."""
        cur = self.spec or {}
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def copy(self) -> RunStream:
        """A deep copy, so an injected fault never touches the real reading."""
        return RunStream(
            run_id=self.run_id,
            name=self.name,
            status=self.status,
            points=[Point(p.step, dict(p.values)) for p in self.points],
            evals={k: list(v) for k, v in self.evals.items()},
            wall_minutes=self.wall_minutes,
            tokens_seen=self.tokens_seen,
            spec=json.loads(json.dumps(self.spec or {})),
        )


# ---------------------------------------------------------------- the store


def from_rows(run: dict, metric_rows: list[dict], eval_rows: list[dict] | None = None) -> RunStream:
    """A stream from the three row sets, so a caller (or a test) can build one without the store."""
    by_step: dict[int, dict[str, float]] = {}
    for r in metric_rows:
        by_step.setdefault(int(r["step"]), {})[str(r["name"])] = float(r["value"])
    evals: dict[str, list[tuple[int, float]]] = {}
    for step, values in by_step.items():
        for name, value in values.items():
            if name.startswith("eval/") and name.endswith(EVAL_SUFFIX):
                evals.setdefault(name[len("eval/") : -len(EVAL_SUFFIX)], []).append((step, value))
    for rows in evals.values():
        rows.sort()
    if eval_rows:
        for r in eval_rows:
            evals.setdefault(str(r["set"]), []).append((int(r["step"]), float(r["bpb"])))
        for rows in evals.values():
            rows.sort()
    spec = {}
    if run.get("spec_json"):
        try:
            spec = json.loads(run["spec_json"])
        except (TypeError, ValueError):
            spec = {}
    return RunStream(
        run_id=str(run["run_id"]),
        name=str(run.get("name") or ""),
        status=str(run.get("status") or ""),
        points=[Point(step, by_step[step]) for step in sorted(by_step)],
        evals=evals,
        wall_minutes=_float(run.get("wall_minutes")),
        tokens_seen=int(run["tokens_seen"]) if run.get("tokens_seen") is not None else None,
        spec=spec,
    )


def _float(v) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def from_ledger(run_id: str, reader=None) -> RunStream:
    """Read one run's record: its row, every metric it wrote, and its evaluators."""
    from nothingup.viable import ledger

    r = reader or ledger.reader()
    run = r.get_run(run_id) or r.find_run(run_id)  # a prefix is how the CLI hands a run over
    if run is None:
        raise LookupError(f"no run {run_id!r} in the ledger")
    run_id = str(run["run_id"])
    if type(r).__name__ == "PgLedger":
        from nothingup.viable import ledger_store

        metric_rows = ledger_store.history_rows([run_id], prefixes=("eval/",), names=tuple(SERIES))
    else:
        marks = ",".join("?" for _ in SERIES)
        metric_rows = r.query(
            f"select step, name, value from metrics where run_id=? and (name in ({marks}) or name like 'eval/%') "
            "order by step, rowid",
            [run_id, *SERIES],
        )
    return from_rows(run, metric_rows)


def finished_runs(size: str = "300k", limit: int = 12, least_steps: int = 5000, reader=None) -> list[str]:
    """The size's finished voyages with enough steps to have a curve, newest first.

    These are T0's healthy controls: a perceptor that fires on one of them is making a false alarm, and the run
    was sailed by someone else, so nothing here depends on this session's taste.
    """
    from nothingup.viable import ledger, ledger_store

    r = reader or ledger.reader()
    tbl = "metric_latest" if isinstance(r, ledger_store.PgLedger) else "metrics"
    rows = r.query(
        f"select r.run_id, max(m.step) as steps from runs r join {tbl} m on m.run_id = r.run_id "
        "where r.status = 'finished' and r.name like :pat group by r.run_id, r.started "
        "having max(m.step) >= :least order by r.started desc limit :lim",
        {"pat": f"{size}%", "least": least_steps, "lim": limit},
    )
    return [row["run_id"] for row in rows]


def failed_runs(size: str | None = None, limit: int = 8, reader=None) -> list[str]:
    """The fleet's voyages whose status line names a failure, one of each kind, newest first.

    These are not healthy controls: they are the real failures, and they are mostly missing the curve a perceptor
    reads, which is the point of reading them separately. One per kind, because a testbed of eleven `ValueError`s
    would say nothing about OOMs, overruns or a small model that missed its guard at step 400.
    """
    from nothingup.viable import ledger
    from nothingup.viable.autorl.faults import STATUS_TRUTH

    r = reader or ledger.reader()
    where = (
        "select run_id, status from runs where status <> 'finished' and status not like 'stopped%' "
        "and status not like 'running%'"
    )
    params: dict[str, object] = {"lim": max(limit * 6, 40)}
    if size:
        where += " and name like :pat"
        params["pat"] = f"{size}%"
    rows = r.query(where + " order by started desc limit :lim", params)
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        low = (row["status"] or "").lower()
        kind = next((k for needle, k in STATUS_TRUTH.items() if needle in low), low)
        if kind in seen:
            continue
        seen.add(kind)
        out.append(row["run_id"])
        if len(out) >= limit:
            break
    return out
