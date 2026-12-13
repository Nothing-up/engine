"""Reading a charter's arms against its base (ships/plans/charter-as-base.md §3.5).

For each arm on a charter version: the readings of its voyages (each seed's) on the charter's metric and on the size's
scorecard (`metasystem.s4_size_benchmarks`, with BLiMP), against the base arm on the same version, and a verdict:

- **wins**: beats the base by more than the larger of the two arms' seed spreads (an arm with one seed uses the base's);
- **loses**: the mirror;
- **within noise**: neither;
- **not home**: no finished voyage of the arm yet.

A spread is the range of an arm's seeds (largest minus smallest); with one seed each there is none to read against, and the
reading says so (`lone`). A rigged arm is read on its own metric and bar only (`rigged`), never against the base.
Proposed findings come from parameters whose every proving arm is home: nothing is signed or rolled by this module.
"""

from __future__ import annotations

from typing import Any

from nothingup.kernel.errors import NotFound
from nothingup.viable import charter_store as S
from nothingup.viable import store

BLIMP = ("blimp", "BLiMP", "blimp/accuracy", "higher")
# BLiMP is part of the scorecard this module reads (`_metrics`) but it is not a metasystem.s4_size_benchmarks row: the
# scorecard table was seeded without it. Its bar is the one the 300k's BLiMP rigged arm states, kept here so the
# Scoring tab can show it beside the other tests (15 November).
BLIMP_BENCH = {
    "key": BLIMP[0], "name": BLIMP[1], "metric": BLIMP[2], "better": BLIMP[3], "unit": "pairs right",
    "about": "Grammatical against ungrammatical minimal pairs; chance is 50%.",
    "bar_model": "Pythia-70M", "bar_value": 0.738,
    "bar_basis": "Pythia-70M reads 73.8%; chance is 50% (the bar stated on the BLiMP rigged arm).",
}


def _spread(xs: list[float]) -> float:
    return (max(xs) - min(xs)) if len(xs) > 1 else 0.0


def verdict(base: list[float], arm: list[float], better: str) -> dict:
    """The verdict of an arm's seed readings against the base's on one metric."""
    if not arm:
        return {"verdict": "not home", "diff": None, "noise": None, "lone": False}
    if not base:
        return {"verdict": "no base reading", "diff": None, "noise": None, "lone": False}
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    imp = (mean(base) - mean(arm)) if better == "lower" else (mean(arm) - mean(base))
    noise = max(_spread(base), _spread(arm)) if len(arm) > 1 else _spread(base)
    lone = noise == 0.0 and len(base) == 1 and len(arm) == 1
    v = "wins" if imp > noise else "loses" if imp < -noise else "within noise"
    return {"verdict": v, "diff": imp, "noise": noise, "lone": lone}


_Q = """
select distinct on (r.name, ml.name) r.name, r.run_id, ml.name as metric, ml.value
from fleet.runs r join fleet.metric_latest ml on ml.run_id = r.run_id
where r.status = 'finished' and ml.name = any(:metrics)
  and (r.name = any(:specs) or (regexp_replace(r.name, '-s[0-9]+$', '') = any(:specs)))
order by r.name, ml.name, r.started desc nulls last
"""


def _metrics(size: str, charter_metric: str) -> list[tuple[str, str, str, str]]:
    """(key, name, metric, better): the charter's reading first, then the scorecard, then BLiMP."""
    rows = store.rows("select key, name, metric, better from metasystem.s4_size_benchmarks where size = :s order by ordinal", s=size)
    out = [("charter", "the charter's reading", charter_metric, "lower")]
    seen = {charter_metric}
    for r in rows:
        if r["metric"] not in seen:
            out.append((r["key"], r["name"], r["metric"], r["better"]))
            seen.add(r["metric"])
    if BLIMP[2] not in seen:
        out.append(BLIMP)
    return out


def read(size: str, version: int | None = None, against: str | None = None) -> dict:
    """{version, metrics, arms: [{key, kind, spec, seeds, readings: {metric: {values, ...verdict}}, verdict, runs}], findings}.
    `against` reads every arm against another arm of the version instead of the base (the 300k's juice arms were designed
    against its wide shape, the arm `wide`, not against version 1's base, until that shape is rolled in)."""
    v = S.resolve_version(size, version)
    ch = store.one("select metric, better from fleet.charters where key = :c", c=S.key_of(size))
    metrics = _metrics(size, ch["metric"])
    arms = S.arms(size, v)
    base = next((a for a in arms if a["kind"] == "base"), None)
    if against:
        base = next((a for a in arms if a["key"] == against), None)
        if base is None:
            raise NotFound(f"the {size} charter's version {v} has no arm called {against!r} to read against")
    specs = sorted({x["spec"] for x in arms if x["spec"]})
    own_metrics = {a["metric"] for a in arms if a["rigged"] and a["metric"]}  # a rigged arm is read on its own test
    rows = store.rows(_Q, metrics=sorted({m[2] for m in metrics} | own_metrics), specs=specs) if specs else []

    def values(spec: str | None, metric: str) -> tuple[list[float], list[str]]:
        vs, runs = [], []
        for r in rows:
            if r["metric"] == metric and spec and r["value"] is not None and (r["name"] == spec or r["name"].startswith(spec + "-s")
                                                                               and r["name"][len(spec) + 2:].isdigit()):
                vs.append(float(r["value"]))
                runs.append(r["run_id"])
        return vs, runs

    out_arms = []
    for a in arms:
        entry: dict[str, Any] = {"key": a["key"], "kind": a["kind"], "spec": a["spec"], "seeds": a["seeds"], "delta": a["delta"],
                                 "proves": a["proves"], "rigged": a["rigged"], "name": a["name"], "readings": {}, "runs": []}
        own = (a["metric"], a["better"]) if a["rigged"] else None
        for key, name, metric, better in metrics:
            vs, runs = values(a["spec"], metric)
            bs, _ = values(base["spec"] if base else None, metric)
            if a["kind"] == "base" or (base is not None and a["key"] == base["key"]):
                entry["readings"][metric] = {"key": key, "name": name, "values": vs, "better": better, "verdict": "the base"}
                entry["runs"] = sorted(set(entry["runs"]) | set(runs))
                continue
            if own is not None:
                entry["readings"][metric] = {"key": key, "name": name, "values": vs, "better": better, "verdict": "rigged"}
            else:
                entry["readings"][metric] = {"key": key, "name": name, "values": vs, "better": better, **verdict(bs, vs, better)}
            entry["runs"] = sorted(set(entry["runs"]) | set(runs))
        main = entry["readings"][metrics[0][2]]
        if a["kind"] == "base" or (base is not None and a["key"] == base["key"]):
            entry["verdict"] = "the base" if main["values"] else "not home"
        elif a["rigged"]:
            vs, _ = values(a["spec"], a["metric"] or "")
            entry["own"] = {"metric": a["metric"], "better": a["better"], "bar": a["bar"], "values": vs}
            entry["verdict"] = "rigged" if vs else "not home"
        else:
            entry["verdict"] = main["verdict"]
        out_arms.append(entry)
    return {"size": size, "version": v, "against": base["key"] if base else None, "metrics": [{"key": k, "name": n, "metric": m, "better": b} for k, n, m, b in metrics],
            "arms": out_arms, "findings": proposed_findings(out_arms)}


def proposed_findings(arms: list[dict]) -> list[dict]:
    """A finding for each parameter that every experiment arm proving it has a verdict on (every one home)."""
    by_param: dict[str, list[dict]] = {}
    for a in arms:
        if a["kind"] != "experiment":
            continue
        for p in a["proves"]:
            by_param.setdefault(p, []).append(a)
    out = []
    for p, xs in sorted(by_param.items()):
        if all(x["verdict"] in ("wins", "loses", "within noise") for x in xs):
            vs = {x["key"]: x["verdict"] for x in xs}
            status = "measured" if any(v != "within noise" for v in vs.values()) else "open"
            out.append({"param": p, "status": status, "arms": vs,
                        "finding": "; ".join(f"{k}: {v}" for k, v in vs.items()), "runs": sorted({r for x in xs for r in x["runs"]})})
    return out


def print_read(size: str, version: int | None = None, against: str | None = None) -> int:
    d = read(size, version, against)
    print(f"The {size} charter, version {d['version']}: {len(d['arms'])} arms, read against {d['against']}")
    main = d["metrics"][0]["metric"]
    for a in d["arms"]:
        r = a["readings"].get(main) or {}
        vals = ", ".join(f"{x:.3f}" for x in r.get("values") or []) or "-"
        extra = ""
        if r.get("noise") is not None:
            extra = f" (diff {r['diff']:+.3f}, noise {r['noise']:.3f}{', one seed each' if r.get('lone') else ''})"
        if a.get("own"):
            o = a["own"]
            extra = f" on its own {o['metric']}: " + (", ".join(f"{x:.3f}" for x in o["values"]) or "-")
        print(f"  {a['kind']:10} {a['key']:22} {a['verdict']:13} {vals}{extra}")
    for f in d["findings"]:
        print(f"  proposed finding [{f['status']}] {f['param']}: {f['finding']}")
    return 0
