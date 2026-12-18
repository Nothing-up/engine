"""A size's charter, its findings and its benchmarks, as the size page's Charters tab reads them (14 November 2026).

Justin, 14 November: "we have a base charter which has certain fields locked, then we have a rigged version which
maximises test scores no matter what and then we have an experiment, which proves things that are locked on the base";
"Those are the three every ship size gets". So a size has one charter, tried as a base (the control), experiment arms
(each naming the master charter rows it proves, `proves`) and rigged arms (read on their own test and bar). The base's
locked fields are the master charter's signatures for the class (dash/server.py `_base_fields`).

The rows are the store's (`fleet.charters`, `fleet.charter_experiments`, `metasystem.s4_size_findings`, `metasystem.s4_size_benchmarks`, migration
f6b8d0e2a4c7). What this module adds is only what is read live, and it is read in Postgres:

- a variant's **state**, from its spec: `home` when a voyage of that name (or its other seeds, `-s2` ...) finished,
  `at sea`, `queued` when a queue line sails it, `laid` when the fitout is written, `designed` when none of these;
- a variant's **readings**: each of its voyages on the variant's reading (a rigged variant's own, else the charter's);
- a finding's **readings**: each voyage it names, on the finding's reading;
- a benchmark's **best**: the best reading by any finished voyage of the size or of its variant shapes (`300k-l3`),
  and how many were read.

    uv run python -m thorp.charters 300k
"""

from __future__ import annotations

import json
import sys

from nothingup.kernel import paths
from nothingup.viable import store

# one voyage a name: its newest finished sailing, else its newest of any kind
_RUN = """
select distinct on (r.name) r.name, r.run_id, r.status, ml.value
from fleet.runs r left join fleet.metric_latest ml on ml.run_id = r.run_id and ml.name = :metric
where r.name = any(:names)
order by r.name, (r.status = 'finished') desc, r.started desc nulls last
"""

# a spec's voyages: the spec's own name and its other seeds
_SEEDS = """
select distinct on (r.name) r.name, r.run_id, r.status, ml.value
from fleet.runs r left join fleet.metric_latest ml on ml.run_id = r.run_id and ml.name = :metric
where r.name = :spec or (starts_with(r.name, :spec || '-s') and substr(r.name, length(:spec) + 3) ~ '^[0-9]+$')
order by r.name, (r.status = 'finished') desc, r.started desc nulls last
"""

# every voyage the page needs, in one query: the names it reads a finding on, and every seed of every variant's spec
_VOYAGES = """
select r.name, r.run_id, r.status, r.started, ml.name as metric, ml.value
from fleet.runs r
left join fleet.metric_latest ml on ml.run_id = r.run_id and ml.name = any(cast(:metrics as text[]))
where r.name = any(cast(:names as text[]))
   or exists (
     select 1 from unnest(cast(:specs as text[])) sp
     where r.name = sp
        or (starts_with(r.name, sp || '-s') and substr(r.name, length(sp) + 3) ~ '^[0-9]+$')
   )
"""

# the best reading of each benchmark by a finished voyage of the size
_BEST = """
with mine as (
  select r.run_id, r.name from fleet.runs r
  where r.status = 'finished' and r.spec_preset is not null
    and (r.spec_preset = :size or r.spec_preset like :size || '-%')
)
select b.key, count(ml.value) as n,
  (array_agg(ml.value order by case when b.better = 'lower' then ml.value else -ml.value end) filter (where ml.value is not null))[1] as best,
  (array_agg(m.name order by case when b.better = 'lower' then ml.value else -ml.value end) filter (where ml.value is not null))[1] as best_run
from metasystem.s4_size_benchmarks b
left join mine m on true
left join fleet.metric_latest ml on ml.run_id = m.run_id and ml.name = b.metric
where b.size = :size
group by b.key
"""


def _queued() -> set[str]:
    """The fitout names the queue sails, by their spec name."""
    names = set()
    for r in store.rows("select payload from metasystem.s2_queue_lines where kind = 'spec'"):
        names.add(str(r["payload"]).split("/")[-1].removesuffix(".yaml"))
    return names


def _archived() -> set[str]:
    """The specs written and since archived: specs/archive_specs.jsonl.gz (31f17cfb, 30 November) holds the fitouts that
    were on disk, so a spec there was laid as surely as one still in a folder."""
    from nothingup.viable.s2_coordination.specs import _archive_index

    return set(_archive_index()[1])


def _laid_all() -> set[str]:
    """Every fitout written on disk, by spec name, in one walk (it was a walk per variant: 56 of them on the 300k)."""
    return {q.stem for q in paths.resolve("specs").rglob("*.yaml")} | _archived()


def _laid(spec: str) -> bool:
    return any(paths.resolve("specs").rglob(f"{spec}.yaml")) or spec in _archived()


def _voyage(r: dict) -> dict:
    status = {"finished": "home", "running": "at sea"}.get(r["status"], str(r["status"] or "").split(":")[0])
    return {"name": r["name"], "run_id": r["run_id"], "status": status, "value": r["value"]}


def _state(spec: str | None, voyages: list[dict], queued: set[str], laid: set[str] | None = None) -> str:
    if not spec:
        return "designed"
    if any(v["status"] == "home" for v in voyages):
        return "home"
    if any(v["status"] == "at sea" for v in voyages):
        return "at sea"
    if spec in queued:
        return "queued"
    return "laid" if (spec in laid if laid is not None else _laid(spec)) else "designed"


def _rank(r: dict) -> tuple[int, str]:
    """A sail's standing for `distinct on`: finished first, then the latest it started.

    `fleet.runs.started` is **text** (ISO-8601), not a timestamp, so it is compared as text -- which sorts the same way,
    and is what `order by r.started desc nulls last` does. Ranking it as a number tied every row together and picked
    the oldest sailing instead of the newest (the 300k's `al-last-c3` read 2.087 where the page had 1.994).
    """
    st = r.get("started")
    return (1 if r["status"] == "finished" else 0, "" if st is None else str(st))


def _index(specs: list[str], names: list[str], metrics: set[str]) -> dict[str, dict]:
    """Every voyage the page needs, one row a name (its newest finished sailing, else its newest of any kind), with the
    value of each reading that was asked for. One query, where the page used to run one a variant."""
    rows = store.rows(_VOYAGES, specs=specs, names=names, metrics=sorted(metrics))
    out: dict[str, dict] = {}
    for r in rows:
        cur = out.get(r["name"])
        better = cur is None or _rank(r) > _rank(cur)
        if better:
            out[r["name"]] = {"name": r["name"], "run_id": r["run_id"], "status": r["status"],
                              "started": r["started"], "values": {}}
        if r["metric"] is not None:
            out[r["name"]]["values"].setdefault(r["metric"], r["value"])
    return out


def _spec_names(spec: str, index: dict[str, dict]) -> list[str]:
    """The names that sail a spec: the spec itself and its other seeds, in name order (as _SEEDS ordered them)."""
    return sorted(n for n in index if n == spec or (n.startswith(spec + "-s") and n[len(spec) + 2:].isdigit()))


def read(size: str) -> dict:
    """The size's charters (each with its variants), findings and benchmarks, with their live readings.

    Everything the page needs is read in five queries: the charters, the variants, the findings, the queue, and one
    index of every voyage the variants and findings name. It used to run one query a variant -- 125 of them on the 300k,
    which is why the Charters tab took about half a second on an idle machine and seconds on a busy one.
    """
    queued = _queued()
    laid = _laid_all()
    charters = store.rows("select * from fleet.charters where size = :size order by ordinal", size=size)
    variants = store.rows(
        "select v.* from fleet.charter_experiments v join fleet.charters c on c.key = v.charter where c.size = :size "
        "order by c.ordinal, v.ordinal",
        size=size,
    )
    findings = store.rows("select * from metasystem.s4_size_findings where size = :size order by ordinal", size=size)
    metrics = {v["metric"] for v in variants if v.get("metric")}
    metrics |= {f["metric"] for f in findings if f.get("metric")}
    index = _index(
        [v["spec"] for v in variants if v.get("spec")],
        [n for f in findings for n in (f.get("runs") or [])],
        metrics,
    )

    def voyage_of(name: str, metric: str | None) -> dict | None:
        hit = index.get(name)
        if hit is None:
            return None
        return _voyage({**hit, "value": hit["values"].get(metric) if metric else None})

    for c in charters:
        c["drawn_at"] = c["drawn_at"].isoformat() if c.get("drawn_at") else None
        c["variants"] = []
        for v in (x for x in variants if x["charter"] == c["key"]):
            # a rigged variant is read on its own test, never on the base's reading
            v["metric"], v["better"] = v.get("metric") or c["metric"], v.get("better") or c["better"]
            voyages = [voyage_of(n, v["metric"]) for n in _spec_names(v["spec"], index)] if v["spec"] else []
            v["voyages"] = [x for x in voyages if x is not None]
            v["state"] = _state(v["spec"], v["voyages"], queued, laid)
            v["settings"] = v["settings"] if isinstance(v["settings"], list) else json.loads(v["settings"] or "[]")
            c["variants"].append(v)

    for f in findings:
        names = list(f.get("runs") or [])
        got = {n: voyage_of(n, f["metric"]) for n in names} if names else {}
        f["readings"] = [got.get(n) or {"name": n, "run_id": None, "status": "not on the ledger", "value": None} for n in names]
        if not f["metric"]:
            for x in f["readings"]:
                x["value"] = None

    benchmarks = store.rows("select * from metasystem.s4_size_benchmarks where size = :size order by ordinal", size=size)
    best = {r["key"]: r for r in store.rows(_BEST, size=size)}
    for b in benchmarks:
        got = best.get(b["key"]) or {}
        b["best"], b["best_run"], b["read_by"] = got.get("best"), got.get("best_run"), int(got.get("n") or 0)
    return {"size": size, "charters": charters, "findings": findings, "benchmarks": benchmarks}


def main(argv: list[str]) -> int:
    size = argv[0] if argv else "300k"
    d = read(size)
    for b in d["benchmarks"]:
        print(f"{b['name']}: best {b['best']} ({b['best_run']}, {b['read_by']} read) · bar {b['bar_model']} {b['bar_value']}")
    for f in d["findings"]:
        vals = ", ".join(f"{x['name']} {x['value'] if x['value'] is None else round(x['value'], 3)}" for x in f["readings"])
        print(f"[{f['status']}] {f['topic']}: {vals}")
    for c in d["charters"]:
        print(f"\n{c['name']}: {c['aim']}")
        for v in c["variants"]:
            print(f"  {v['name']}{' RIGGED' if v['rigged'] else ''} [{v['state']}] {[(x['name'], x['value']) for x in v['voyages']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
