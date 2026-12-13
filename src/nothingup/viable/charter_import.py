"""Make each size's charter version 1 from what governs it today, and prove nothing moves (ships/plans/charter-as-base.md §3.7).

For a size, the importer:

1. reads the base arm's spec (`fleet.charter_variants`, kind `base`) and writes every parameter's value from it: a parameter the
   spec names is `open`, one it does not is `default` with a null value (not written: the preset's or the old hull's);
2. carries the master charter's signatures for the size (`metasystem.s5_charter_signoffs`, charter `0.1`) as `signed` values, with
   Justin's words, where the row still reads what was signed (a drifted row stays open and is reported) and every master row a
   parameter belongs to is signed;
3. computes each existing arm's **delta** by diffing its spec against the base's values, then **verifies the round trip**:
   rendering the version with the arm's delta must give a spec whose `train.canonical` equals the arm's file's, so no queued, at-sea
   or finished voyage's run id moves. An arm that does not round-trip is listed and left a hand-written spec (version null);
   no spec file is ever rewritten;
4. makes the version current and names it as the one the expedition 0.1 sails at that size.

    uv run python -m thorp.charter_import 300k           # a dry run: the report only
    uv run python -m thorp.charter_import 300k --write
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from nothingup.kernel import paths
from nothingup.viable import charter_catalogue as seedcat
from nothingup.viable import charter_render as R
from nothingup.viable import charter_store as S
from nothingup.viable import store

# `sop` records which version of the retired standard an old spec sailed under (the SOP was retired on
# 14 November). It is a label, not a value the charter catalogue reads. Without it here, every base spec
# in `ships/specs/voyages` fails the import with "the base spec holds keys no parameter reads", so a
# fresh store cannot bootstrap a charter.
LABELS = {
    "name",
    "ship",
    "experiment",
    "question",
    "fitout",
    "charter",
    "gpu",
    "expedition",
    "chartered",
    "sop",
}
EXPEDITION = "0.1"


def load_spec(name: str) -> dict | None:
    import yaml

    p = paths.resolve(f"specs/voyages/{name}.yaml")
    if not p.is_file():
        p = paths.resolve(f"specs/fitouts/{name}.yaml")  # the retired home, read until the last legacy spec is gone
    if not p.exists():
        # the retired specs went to specs/archive-fitouts/ (24 November) and then into specs/archive_specs.jsonl.gz
        # (31f17cfb, 30 November): the charters' base arms (300k@v0.0.6-candidate) name specs that live only there
        from nothingup.viable.s2_coordination.specs import find_spec_dict

        return find_spec_dict(name)
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def extract(cat: R.Catalogue, spec: dict) -> tuple[dict, list[str]]:
    """The spec's value for each parameter it names (null for one it does not), and the dotted paths it holds that no
    parameter reads (a key the catalogue lacks: the spec is not importable until it has a parameter)."""
    values: dict[str, Any] = {}
    rest = copy.deepcopy(spec)
    for p in cat.ordered():
        if not p["spec_path"]:
            continue
        v = R.get_path(spec, p["spec_path"], R.MISSING)
        if v is R.MISSING:
            values[p["key"]] = None
            continue
        values[p["key"]] = copy.deepcopy(v)
        R.unset_path(rest, p["spec_path"])
    for k in LABELS:
        rest.pop(k, None)
    R._prune(rest)
    return values, _paths(rest)


def _paths(d: dict, prefix: str = "") -> list[str]:
    out = []
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out += _paths(v, p + ".")
        else:
            out.append(p)
    return out


def delta_of(base: dict, arm: dict) -> dict:
    """The parameters on which an arm's values differ from the base's: its value, or null where the arm leaves out a key the
    base writes."""
    return {k: arm[k] for k in arm if arm[k] != base.get(k)}


@dataclass
class ArmReport:
    key: str
    spec: str | None
    ok: bool = False
    why: str = ""
    delta: dict = field(default_factory=dict)
    seeds: list[int] = field(default_factory=lambda: [1])
    pinned_departures: bool = False


@dataclass
class Report:
    size: str
    base_spec: str | None = None
    problems: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    signed: list[str] = field(default_factory=list)
    drifted: list[str] = field(default_factory=list)
    arms: list[ArmReport] = field(default_factory=list)
    version: int | None = None
    values: dict = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)

    @property
    def round_tripped(self) -> list[ArmReport]:
        return [a for a in self.arms if a.ok]

    @property
    def failed(self) -> list[ArmReport]:
        return [a for a in self.arms if not a.ok]

    def lines(self) -> list[str]:
        ok = len(self.round_tripped)
        out = [f"{self.size}: base {self.base_spec}: {len(self.signed)} values signed, {len(self.drifted)} signed rows drifted, "
               f"{ok} of {len(self.arms)} arms round-trip" + (f"; written as version {self.version}" if self.version else "")]
        out += [f"  PROBLEM {p}" for p in self.problems]
        out += [f"  base spec has no parameter for: {u}" for u in self.unknown]
        out += [f"  drifted: {d}" for d in self.drifted]
        for a in self.arms:
            out.append(f"  {'ok  ' if a.ok else 'LEFT'} {a.key:22} {a.spec or '-':38} {a.why if not a.ok else ', '.join(sorted(a.delta)) or '(no change)'}")
        return out


# ---------------------------------------------------------------- signatures


def _words_by_row(spec: dict) -> dict[str, str | None]:
    """The master charter's words for each row, read from a base spec (the dashboard's reading, so the page and this agree)."""
    from nothingup.viable import launch
    from nothingup.viable.spec_detail import spec_detail

    d = spec_detail(spec)
    out: dict = {}
    for p in launch.PARAMS.values():
        if p.leg:
            continue
        try:
            v = p.read(d)
        except (TypeError, ValueError, KeyError):
            v = None
        out[p.key] = None if v is None or v == "" else str(v)
    return out


def signed_values(size: str, base_spec: dict, cat: R.Catalogue) -> tuple[dict[str, dict], list[str]]:
    """param -> signature, for the parameters whose every master row is signed for this size and still reads what was
    signed; and a line for each signed row that has drifted."""
    from nothingup.viable import launch

    try:
        signoffs = launch.signoffs()
    except Exception:  # noqa: BLE001  no store: nothing is signed here, and the report says nothing was carried
        return {}, ["the master charter's signatures could not be read"]
    now = _words_by_row(base_spec)
    good: dict[str, dict] = {}
    drifted: list[str] = []
    for row, sg in signoffs.items():
        held = (sg.get("values") or {}).get(size)
        if row not in seedcat.MASTER_ROWS or held is None:
            continue
        if now.get(row) != held:
            drifted.append(f"{row}: signed as {held!r}, the base spec reads {now.get(row)!r}")
            continue
        good[row] = sg
    out: dict[str, dict] = {}
    for p in cat.ordered():
        rows = [r for r, ps in seedcat.MASTER_ROWS.items() if p["key"] in ps]
        if rows and all(r in good for r in rows) and cat.applies(p["key"], size):
            sgs = [good[r] for r in rows]
            sg = sgs[0]
            at = sg.get("at")
            out[p["key"]] = {"by": sg.get("by") or "Justin", "words": (sg.get("note") or f"signed as the master charter's {rows[0]} row").strip(),
                             "at": datetime.fromisoformat(at) if isinstance(at, str) else at,
                             "rows": rows}
    return out, drifted


# ---------------------------------------------------------------- the import


def _seeds(spec_name: str, spec: dict) -> list[int]:
    """The seeds a spec has sailing files for: its own, and each `-sN` file that is this spec with only the seed changed."""
    from nothingup.kernel import train_mlx as train

    seeds = [int(spec.get("seed", 1))]
    for n in range(2, 10):
        other = load_spec(f"{spec_name}-s{n}")
        if other is None:
            continue
        probe = copy.deepcopy(spec)
        probe["seed"] = n
        if train.canonical(probe) == train.canonical(other):
            seeds.append(n)
    return sorted(set(seeds))


def build(size: str, *, cat: R.Catalogue | None = None) -> Report:
    """Everything the import would do for a size, without writing it."""

    cat = cat or R.Catalogue.load()
    rep = Report(size)
    key = S.key_of(size)
    variants = store.rows("select * from fleet.charter_variants where charter = :c order by ordinal", c=key)
    base_row = next((v for v in variants if v["kind"] == "base"), None)
    base_spec = load_spec(base_row["spec"]) if base_row and base_row["spec"] else None
    rep.base_spec = base_row["spec"] if base_row else None
    if base_spec is None:
        rep.problems.append(f"the {size} charter's base arm has no spec file to import from")
        return rep
    base_vals, unknown = extract(cat, base_spec)
    rep.unknown = unknown
    if unknown:
        rep.problems.append("the base spec holds keys no parameter reads; the import is not safe")
        return rep
    # the values of the version: a row for each parameter the size has
    signed, rep.drifted = signed_values(size, base_spec, cat)
    rows = []
    for p in cat.ordered():
        k = p["key"]
        if not cat.applies(k, size):
            continue
        v = base_vals.get(k)
        named = R.get_path(base_spec, p["spec_path"], R.MISSING) is not R.MISSING if p["spec_path"] else False
        row = {"param": k, "value": v, "state": "open" if named else "default", "evidence_arm": None, "evidence_runs": [], "note": ""}
        if k in signed:
            sg = signed[k]
            row.update(state="signed", signed_by=sg["by"], signed_words=sg["words"], signed_at=sg["at"],
                       note=f"signed as the master charter's {', '.join(sg['rows'])} row")
            rep.signed.append(k)
        elif named:
            row["note"] = f"read from {rep.base_spec}"
        rows.append(row)
    try:  # the carry-at-birth is done: the SOP register is deleted (17 November), and nothing is left to carry
        sv, carried, _std = sop_values(size, base_spec)
        for r in rows:
            if r["param"] in carried and carried[r["param"]] is not None:
                r.update(value=carried[r["param"]], state="open", note=f"carried from SOP v{sv} (retired into the charters, 14 November)")
    except ValueError:
        pass
    rep.rows = rows
    rep.values = {r["param"]: r["value"] for r in rows}
    bad = R.validate(cat, size, rep.values)
    rep.problems += [f"the base: {b}" for b in bad]
    # the base itself must render to its own spec
    base_out = R.render(size, 1, None, cat=cat, values=rep.values, delta={}, arm_row={"key": "base"})
    if not _round_trips(base_out, base_spec):
        rep.problems.append("the base does not round-trip: " + _diff(base_spec, base_out))
    # each arm
    for v in variants:
        if v["kind"] == "base":
            ar = ArmReport(v["key"], v["spec"], ok=not rep.problems)
            ar.seeds = _seeds(v["spec"], base_spec)
            rep.arms.append(ar)
            continue
        ar = ArmReport(v["key"], v["spec"])
        rep.arms.append(ar)
        spec = load_spec(v["spec"]) if v["spec"] else None
        if spec is None:
            ar.why = "no spec file: the arm is designed, not laid"
            continue
        vals, unk = extract(cat, spec)
        if unk:
            ar.why = "keys no parameter reads: " + ", ".join(unk)
            continue
        delta = delta_of({**rep.values}, {k: vals[k] for k in vals if cat.applies(k, size) or vals[k] is not None})
        ar.delta = delta
        ar.seeds = _seeds(v["spec"], spec)
        arm_row = {"key": v["key"], "name": None, "why": v.get("why"), "expect": None, "delta": delta}
        try:
            out = R.render(size, 1, v["key"], cat=cat, values=rep.values, delta=delta, arm_row=arm_row)
            if not _round_trips(out, spec):
                # the departures are hashed: an imported arm keeps its own, word for word, when they would otherwise be rendered
                delta["run.departures"] = vals.get("run.departures")
                ar.pinned_departures = True
                out = R.render(size, 1, v["key"], cat=cat, values=rep.values, delta=delta, arm_row=arm_row)
            if _round_trips(out, spec):
                ar.ok = True
            else:
                ar.why = "does not round-trip: " + _diff(spec, out)
                ar.pinned_departures = False
        except ValueError as e:
            ar.why = f"the arm's values are refused: {e}"
        ar.delta = delta
    return rep


def _diff(a: dict, b: dict) -> str:
    from nothingup.kernel import train_mlx as train

    ca, cb = json.loads(train.canonical(a)), json.loads(train.canonical(b))
    bad = [k for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)]
    return "differs in " + ", ".join(bad)


def _round_trips(a: dict, b: dict) -> bool:
    """The base/arm round trip, with the retired SOP fields ignored: new specs no longer write `sop`/`departures`, while
    the imported spec keeps them as history. Everything else must match."""
    from nothingup.kernel import train_mlx as train

    ca, cb = json.loads(train.canonical(a)), json.loads(train.canonical(b))
    for k in ("sop", "departures"):
        ca.pop(k, None)
        cb.pop(k, None)
    return ca == cb


def write(rep: Report, *, made_by: str = "charter_import") -> int:
    """Make version 1 current with the report's values, set each round-tripping arm's version and delta, and name it for
    the expedition. Refuses a size that already has versions or whose base does not round-trip."""
    from sqlalchemy import text

    from nothingup.viable import store

    if rep.problems:
        raise ValueError("; ".join(rep.problems))
    if S.latest_version(rep.size) is not None:
        raise ValueError(f"the {rep.size} charter already has versions: nothing was imported")
    n = S.make_version(rep.size, rows=rep.rows, parent=None, status="current", made_by=made_by,
                       note=f"imported from {rep.base_spec} and the master charter {EXPEDITION}'s signatures for the {rep.size}")
    for a in rep.arms:
        if a.ok:
            S.set_arm_version(rep.size, a.key, n, a.delta, a.seeds)
    with store.session() as s:
        s.execute(text("insert into fleet.launch_charters (expedition_version, size, charter_version) values (:e, :s, :v) "
                       "on conflict (expedition_version, size) do update set charter_version = excluded.charter_version"),
                  {"e": EXPEDITION, "s": rep.size, "v": n})
    rep.version = n
    return n


def adopt(size: str, *, write: bool = True, cat: R.Catalogue | None = None) -> list[ArmReport]:
    """Put the arms that were added by hand since the import (a spec file, no version) on the charter's current version, when they round-trip:
    the delta is computed against that version's values and checked as the import checks, and nothing is written for an arm that fails."""
    cat = cat or R.Catalogue.load()
    ver = S.current_version(size)
    if ver is None:
        raise ValueError(f"the {size} charter has no current version: import it first")
    values = S.values(size, ver)
    out = []
    for v in S.arms(size):
        if v["version"] is not None or not v["spec"] or v["kind"] == "base":
            continue
        ar = ArmReport(v["key"], v["spec"])
        out.append(ar)
        spec = load_spec(v["spec"])
        if spec is None:
            ar.why = "no spec file"
            continue
        vals, unk = extract(cat, spec)
        if unk:
            ar.why = "keys no parameter reads: " + ", ".join(unk)
            continue
        ar.delta = delta_of(values, {k: vals[k] for k in vals if cat.applies(k, size) or vals[k] is not None})
        ar.seeds = _seeds(v["spec"], spec)
        row = {"key": v["key"], "why": v.get("why"), "delta": ar.delta}
        try:
            got = R.render(size, ver, v["key"], cat=cat, values=values, delta=ar.delta, arm_row=row)
            if not _round_trips(got, spec):
                ar.delta["run.departures"] = vals.get("run.departures")
                ar.pinned_departures = True
                got = R.render(size, ver, v["key"], cat=cat, values=values, delta=ar.delta, arm_row=row)
            if _round_trips(got, spec):
                ar.ok = True
            else:
                ar.why = "does not round-trip: " + _diff(spec, got)
        except ValueError as e:
            ar.why = f"the arm's values are refused: {e}"
        if ar.ok and write:
            S.set_arm_version(size, v["key"], ver, ar.delta, ar.seeds)
    return out


# Where each field of an SOP standard went (Justin, 14 November: "reitre the SOP"; plan 3.9). A field is a charter parameter
# (carried), already a value a spec writes (kept where it was), or history (read from sop.py, which is kept read-only).
SOP_FIELDS: dict[str, str] = {
    "cards": "standard.cards", "chart": "standard.chart", "depth": "standard.depth", "phases": "standard.phases",
    "control": "standard.control", "readings": "standard.readings", "embeddings": "standard.embeddings", "control_tokens": "standard.embeddings",
    "goals": "standard.goals", "post": "standard.post", "pinning": "standard.pinning",
    "content": "data.* and tokeniser.* (spec values; the rest in standard.rules)", "sizes": "optim.lr and optim.warmup_steps (spec values)",
    "parameters": "model.context, model.positions, optim.* (spec values)",
    "about": "history (sop.py)", "art": "history (sop.py)", "supersedes": "history (sop.py)", "adopted": "standard.from",
    "doc": "history (ships/plans/sop-v*.md)", "expedition": "history (sop.py)",
}


def sop_values(size: str, spec: dict) -> tuple[str, dict, dict]:
    """(the SOP version a base spec names, the `standard.*` values it carries for this size, the standard itself).

    17 November: the SOP register is deleted, so nothing can be carried any more. What it held was carried into the
    charters on 14 November; the builder's try/except treats this as "nothing to carry at birth"."""
    raise ValueError(
        f"the {size} base spec names an SOP version, and the SOP register is deleted (17 November): what it held "
        "was carried into the charters on 14 November"
    )


def carry_sop(size: str, *, write: bool = True) -> dict:
    """Carry what the SOP held into the size's current charter version: retired. What it held was carried into the
    charters on 14 November, and the register is deleted (17 November); there is nothing left to carry."""
    raise ValueError(
        "the SOP register is deleted (17 November): what it held was carried into the charters on 14 November, "
        "and there is nothing left to carry"
    )


def verify(size: str, *, cat: R.Catalogue | None = None) -> list[str]:
    """The round trip again, through the database as a voyage would be rendered: every arm that has a version, rendered with
    `charter_render.render(size, version, arm)` (values and delta as stored), must give its spec file's canonical form
    (the retired `sop` and `departures` labels excluded: the register is deleted and the renderer no longer writes
    `run.sop`) and the same run id once the ladder has added its evaluators (as the trainer loads it). Returns the arms
    that do not."""
    from nothingup.kernel import train_mlx as train
    from nothingup.viable import ladder

    cat = cat or R.Catalogue.load()
    bad = []
    for a in S.arms(size):
        if a["version"] is None or not a["spec"]:
            continue
        spec = load_spec(a["spec"])
        try:
            out = R.render(size, a["version"], None if a["kind"] == "base" else a["key"], cat=cat)
        except ValueError as e:
            bad.append(f"{a['key']}: {e}")
            continue
        if not _round_trips(out, spec):
            bad.append(f"{a['key']}: " + _diff(spec, out))
            continue
        x, y = copy.deepcopy(spec), copy.deepcopy(out)
        ladder.ensure(x)
        ladder.ensure(y)
        if not _round_trips(x, y):
            bad.append(f"{a['key']}: the spec moves once the ladder has read it")
        elif bool(x.get("chartered")) == bool(y.get("chartered")) and train.run_id(x) != train.run_id(y):
            # ids of different kinds are not compared: a legacy fixture's id hashes its values, a chartered
            # render's id is its voyage (16 November). The specs' equality above is the claim.
            bad.append(f"{a['key']}: the run id moves once the ladder has read it")
    return bad


def main(argv: list[str]) -> int:
    from nothingup.viable import charter_catalogue

    if argv and argv[0] == "carry-sop":
        for size in [a for a in argv[1:] if not a.startswith("--")] or list(seedcat.SIZES):
            r = carry_sop(size, write="--write" in argv)
            print(f"{size} v{r['version']}: SOP v{r['sop']}: {len(r['wrote'])} written, unplaced: {r['unplaced'] or 'none'}")
            if "--fields" in argv:
                for f, w in r["placed"].items():
                    print(f"    {f:12} -> {w}")
        return 0
    if argv and argv[0] == "adopt":
        for size in [a for a in argv[1:] if not a.startswith("--")] or list(seedcat.SIZES):
            for a in adopt(size, write="--write" in argv):
                print(f"{size} {a.key}: {'round-trips' if a.ok else 'LEFT: ' + a.why}")
        return 0
    do_write = "--write" in argv
    sizes = [a for a in argv if not a.startswith("--")] or list(seedcat.SIZES)
    charter_catalogue.seed()
    cat = R.Catalogue.load()
    rc = 0
    for size in sizes:
        rep = build(size, cat=cat)
        if do_write and not rep.problems:
            write(rep)
        print("\n".join(rep.lines()))
        rc |= bool(rep.problems)
        if do_write and rep.version:
            for b in verify(size, cat=cat):
                print(f"  VERIFY FAILED {b}")
                rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
