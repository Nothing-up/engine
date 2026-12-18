"""Arms on a charter version, and rolling a winner into the base (ships/plans/charter-as-base.md §3.4, §3.6).

An **arm** is a charter version plus a delta; the base arm's delta is empty; an experiment names the parameters it proves
(`proves`, checked against its delta); a rigged arm may change anything, carries its RIGGED label, proves nothing and
never feeds a roll. Adding an arm validates the delta, writes the `fleet.charter_variants` row, and renders the specs. It
queues nothing unless Justin's words are given (`--queue --said`, S5 policy `queue`).

A **roll** makes the next version from the current one with some arms' deltas applied: a draft, each changed value open
with the arm and runs that earned it, or signed when Justin's words are given. A signed value can be changed only by a new
version with a new signature, so a roll that changes one needs `--sign --said`. `current` makes the draft current (his words
again); `rebase` re-renders the previous version's experiment arms on the new one as new specs under new keys
(`<key>@c<N>`), and queues nothing.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from nothingup.viable import charter_catalogue as seedcat
from nothingup.viable import charter_render as R
from nothingup.viable import charter_store as S
from nothingup.viable import store

RIGGED_WORDS = "RIGGED: built to score as high as it can by any means, the tests' own items in its training. Quoted only as rigged, never ranked as an honest reading."


# ---------------------------------------------------------------- parsing


def parse_set(items: list[str]) -> dict[str, Any]:
    """`PARAM=VALUE` pairs: a value is JSON when it parses (3, 0.5, true, null, {"experts": 8}), else a word."""
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set wants PARAM=VALUE, not {it!r}")
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def base_key(key: str) -> str:
    """An arm's key without the `@c<N>` a rebase adds."""
    return re.sub(r"@c\d+$", "", key)


def proves_params(proves: list[str]) -> set[str]:
    """The parameters a `proves` list names: a parameter's own key, a master-charter row's (`ship.layers`)
    expanded, or a json parameter's sub-path (optim.muon.lr under the optim.muon key)."""
    out: set[str] = set()
    for p in proves:
        if p in seedcat.BY_KEY or (p.count(".") >= 2 and p.rsplit(".", 1)[0] in seedcat.BY_KEY):
            out.add(p)
        else:
            out |= set(seedcat.MASTER_ROWS.get(p, []))
    return out


def _words(v: Any) -> str:
    return "not written" if v is None else (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))


def settings_of(cat: R.Catalogue, delta: dict) -> list[dict]:
    return [{"name": cat.params[k]["label"] if k in cat.params else k, "value": _words(v)[:200]}
            for k, v in sorted(delta.items()) if not k.startswith("run.")]


# ---------------------------------------------------------------- estimating a pass


def estimate_pass_tokens(list_path: str | None) -> int | None:
    """Roughly the tokens in one pass of a list (the books' characters in the manifest, three to a piece): an estimate
    for the guard against a recipe that trains no step, None when the list or the manifest cannot be read."""
    import csv

    from nothingup.corpus import manifest
    from nothingup.kernel import paths

    if not list_path:
        return None
    try:
        p = paths.resolve(list_path)
        ids = []
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t = (row.get("text") or "").strip()
                if t:
                    ids.append(t)
        books = manifest.get_many([i.split(":", 1)[-1] for i in ids])
        chars = sum(b.chars for b in books.values())
        return int(chars / 3) if chars else None
    except Exception:  # noqa: BLE001  an estimate that cannot be made is no refusal
        return None


# ---------------------------------------------------------------- adding an arm


def add_arm(size: str, key: str, *, sets: dict[str, Any], proves: list[str] | None = None, kind: str = "experiment",
            seeds: list[int] | None = None, why: str = "", expect: str = "", version: int | None = None, name: str | None = None,
            label: str | None = None, metric: str | None = None, better: str | None = None, bar: str | None = None,
            tokens_per_pass: int | None = None, write: bool = True, model: str | None = None, base: str | None = None,
            token_cap: int | None = None, spend_cap: float | None = None) -> dict:
    """Validate, record and render an arm. Returns {arm, specs: [(name, path, written)], problems}; raises ValueError when
    anything is refused (nothing is then recorded)."""
    from sqlalchemy import text

    from nothingup.viable import store

    cat = R.Catalogue.load()
    v = S.resolve_version(size, version)
    if kind not in ("experiment", "hull_experiment", "rigged"):
        raise ValueError("an arm is an experiment, hull_experiment, or rigged (the base is the charter's own)")
    if kind in ("experiment", "hull_experiment", "rigged") and (token_cap is None or spend_cap is None):
        raise ValueError("an experimental variant must set both token_cap and spend_cap")
    if token_cap is not None and int(token_cap) <= 0:
        raise ValueError("token_cap must be positive")
    if spend_cap is not None and float(spend_cap) <= 0:
        raise ValueError("spend_cap must be positive")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", key):
        raise ValueError(f"an arm's key is lower-case words and hyphens, not {key!r}")
    if not sets:
        raise ValueError("an arm changes something: give at least one --set PARAM=VALUE")
    stage = _first_stage(size, v)
    values = {} if stage else S.values(size, v)
    proves = list(proves or [])
    if kind in ("experiment", "hull_experiment"):
        if not proves:
            raise ValueError("an experiment proves something: name the parameters it proves (--proves)")
        stray = [p for p in proves if not (proves_params([p]) & set(sets))]
        if stray:
            raise ValueError(f"an experiment may prove only what it changes: {', '.join(stray)} is not among its --set parameters "
                             f"({', '.join(sorted(sets))})")
    else:
        if proves:
            raise ValueError("a rigged arm proves nothing (it never feeds a roll)")
        label = label or RIGGED_WORDS
        if "RIGGED" not in label:
            raise ValueError("a rigged arm carries the RIGGED label")
        if not metric or better not in ("lower", "higher"):
            raise ValueError("a rigged arm is read on its own test: give --metric and --better lower|higher")
    problems = _delta_problems(cat, sets) if stage else R.validate(cat, size, values, sets)
    if problems:
        raise ValueError("; ".join(problems))
    existing = {a["key"] for a in S.arms(size)}
    if key in existing:
        raise ValueError(f"the {size} charter already has an arm called {key!r}")
    seeds = sorted(set(seeds or [1]))
    # render first: a delta that renders to a spec the gate or the trainer refuses is refused here
    row = {"key": key, "name": name or key.replace("-", " "), "why": why, "expect": expect, "delta": sets, "kind": kind, "model": model, "base": base}
    specs = []
    for sd in seeds:
        if stage:  # a staged version is launched from launch rows; this is what the first stage's row will hold
            specs.append(_staged_spec(cat, size, v, stage, key, sd, sets))
            continue
        spec = R.render(size, v, key, sd, cat=cat, values=values, delta=sets, arm_row=row)
        # a recipe that would train no step (14 November: 19,031 tokens a pass under a 32,768-token step trained none)
        if "data.recipe" in sets or "data.stages" in sets:
            est = tokens_per_pass or estimate_pass_tokens(R.get_path(spec, "data.recipe", None))
            if (bad := R.tokens_per_pass_problem(spec, est)):
                raise ValueError(bad + " (give --tokens-per-pass if the estimate is wrong)")
        specs.append(spec)
    gate = _gate(specs[0])
    if stage:  # it has no launch row yet, so the charter's own checks come at launch
        gate = [x for x in gate if not x.startswith(("policy 'chartered'", "policy 'charter_required'"))]
    if gate:
        raise ValueError("the gate refuses the spec: " + "; ".join(gate))
    cap_cols, cap_vals, cap_params = _caps(token_cap, spend_cap)
    with store.session() as s:
        ordinal = (s.execute(text("select coalesce(max(ordinal), 0) + 1 from fleet.charter_variants where charter = :c"), {"c": S.key_of(size)}).scalar())
        s.execute(
            text(
                "insert into fleet.charter_variants (charter, key, ordinal, role, name, settings, spec, why, expect, rigged, label, metric, "
                f"better, bar, kind, proves, version, delta, seeds, model, base{cap_cols}) values (:c, :k, :o, 'arm', :name, "
                "cast(:settings as jsonb), :spec, :why, :expect, :rigged, :label, :metric, :better, :bar, :kind, :proves, :v, "
                f"cast(:delta as jsonb), :seeds, :model, :base{cap_vals})"
            ),
            {"c": S.key_of(size), "k": key, "o": ordinal, "name": row["name"], "settings": json.dumps(settings_of(cat, sets)),
             "spec": specs[0]["name"], "why": why, "expect": expect, "rigged": kind == "rigged", "label": label if kind == "rigged" else None,
             "metric": metric if kind == "rigged" else None, "better": better if kind == "rigged" else None,
             "bar": bar if kind == "rigged" else None, "kind": kind, "proves": proves, "v": v, "delta": json.dumps(sets), "seeds": seeds,
             "model": model, "base": base, **cap_params},
        )
    write = write and not stage  # a staged variant's specs are written by `charter launch`, from its launch row
    written = [(sp["name"], *R.write(sp)) for sp in specs] if write else [(sp["name"], None, False) for sp in specs]
    return {"arm": S.arm(size, key), "specs": written}


def _first_stage(size: str, version: int) -> dict | None:
    """Stage 1 of a version that has stages (the launch-row kind), else None."""
    from nothingup.viable import charter_stages

    if not charter_stages.database_has_launch_rows():
        return None
    try:
        return charter_stages.stage(size, version, 1)
    except KeyError:
        return None


def _delta_problems(cat, sets: dict) -> list[str]:
    out = []
    for key, value in sets.items():
        param = cat.params.get(key)
        if param is None or not param.get("spec_path"):
            out.append(f"the delta names {key!r}, which is not a parameter a spec can carry")
        elif value is not None and (why := R.check_value(param, value)):
            out.append(why)
    return out


def _staged_spec(cat, size: str, version: int, stage: dict, arm: str, seed: int, sets: dict) -> dict:
    """The stage with the delta applied, as `fleet.create_launch_row` composes it (less its launch id)."""
    blocks = ("model", "tokeniser", "optim", "phases", "data", "eval", "checkpoint", "rl")
    spec = {k: copy.deepcopy(stage[k]) for k in blocks if stage.get(k) is not None}
    for key, value in sets.items():
        path = cat.params[key]["spec_path"]
        if value is None:
            R.unset_path(spec, path)
        else:
            R.set_path(spec, path, value)
    spec["seed"] = seed
    spec["name"] = f"{size}@c{version}-s1-{arm}-s{seed}"
    spec["chartered"] = {"size": size, "version": version, "stage": 1, "arm": arm, "variant": arm, "seed": seed}
    return spec


def _caps(token_cap, spend_cap) -> tuple[str, str, dict]:
    """The caps' columns, values and parameters. They exist from migration c1h4r7e8n9f0; before it a variant
    cannot store a cap, and nothing enforces one, which is said."""
    from nothingup.viable import charter_stages

    if not charter_stages.database_has_launch_rows():
        if token_cap is not None or spend_cap is not None:
            print(f"WARNING: this database has not had the charter migration: caps (tokens {token_cap}, ${spend_cap}) "
                  "are NOT stored or enforced")  # fmt: skip
        return "", "", {}
    return ", token_cap, spend_cap", ", :token_cap, :spend_cap", {"token_cap": token_cap, "spend_cap": spend_cap}


def _gate(spec: dict) -> list[str]:
    """What the S3 gate would refuse a rendered spec for (liberty_machine.gate_refusals: read-only, nothing is logged); a store
    that cannot be read is no refusal. A new arm is not in the store until after this check, so the chartered policy's
    "no arm called <key>" is the one refusal that is expected here: the render above already held it to its version."""
    try:
        from nothingup.viable import liberty_machine

        out = list(liberty_machine.gate_refusals(spec))
        return [x for x in out if not (x.startswith("policy 'chartered'") and "no arm called" in x)]
    except Exception:  # noqa: BLE001
        return []


def seed_arm(size: str, key: str, seed: int, *, write: bool = True) -> list[tuple]:
    """Add a seed to an arm and render its spec."""
    a = S.arm(size, key)
    if a["version"] is None:
        raise ValueError(f"{key} is a hand-written spec, not on a charter version: its seeds are written by hand")
    seeds = sorted(set(a["seeds"]) | {int(seed)})
    S.set_arm_version(size, key, a["version"], a["delta"], seeds)
    cat = R.Catalogue.load()
    spec = R.render(size, a["version"], None if a["kind"] == "base" else base_key(key), int(seed), cat=cat, arm_row=a)
    return [(spec["name"], *R.write(spec))] if write else [(spec["name"], None, False)]


def drop_arm(size: str, key: str) -> None:
    """Take an arm out of the charter while no voyage of it exists."""
    from sqlalchemy import text

    from nothingup.viable import store

    a = S.arm(size, key)
    if a["kind"] == "base":
        raise ValueError("the base arm is the charter's own: it is not dropped")
    n = store.one("select count(*) as n from fleet.runs where name = :s or name like :s || '-s%'", s=a["spec"] or "")
    if a["spec"] and n and n["n"]:
        raise ValueError(f"{key} has {n['n']} voyage(s) on the ledger: an arm with a voyage is not dropped")
    with store.session() as s:
        s.execute(text("delete from fleet.charter_variants where charter = :c and key = :k"), {"c": S.key_of(size), "k": key})


def queue_lines(size: str, key: str, said: str, goal: str | None = None) -> list[str]:
    """Add the arm's specs to the queue, on Justin's words (S5 policy `queue`): refused without them."""
    from nothingup.viable.s2_coordination import queue_store

    if not (said or "").strip():
        raise PermissionError("the queue is edited only on Justin's explicit instruction: --queue needs --said \"<his words>\"")
    a = S.arm(size, key)
    names = [a["spec"]] + [f"{a['spec']}-s{n}" for n in a["seeds"] if n != 1]
    out = []
    for n in names:
        line = f"voyages/{n}"  # the arm's specs render under ships/specs/voyages/ (one word for a run: voyage)
        queue_store.add(line, goal_id=goal, by=f"justin: {said}")
        out.append(line)
    return out


# ---------------------------------------------------------------- rolling


def roll(size: str, *, from_arms: list[str], sets: dict[str, Any] | None = None, sign: bool = False, said: str = "",
         note: str = "", made_by: str = "charter roll") -> dict:
    """Draft the next version from the current one with these arms' deltas (and `sets`) applied."""
    cat = R.Catalogue.load()
    cur = S.current_version(size)
    if cur is None:
        raise ValueError(f"the {size} charter has no current version to roll from")
    if sign and not (said or "").strip():
        raise PermissionError("--sign needs --said \"<Justin's words>\": a signature is his")
    rows = {r["param"]: r for r in S.value_rows(size, cur)}
    changes: dict[str, Any] = {}
    source: dict[str, str | None] = {}
    for k in from_arms:
        a = S.arm(size, k)
        if a["kind"] == "rigged" or a["rigged"]:
            raise ValueError(f"{k} is a rigged arm: a rigged arm never feeds a roll")
        if a["kind"] == "base" or a["version"] is None:
            raise ValueError(f"{k} is not an arm on a charter version")
        if a["version"] != cur:
            raise ValueError(f"{k} is on version {a['version']}, not the current {cur}: rebase it first")
        for p, v in a["delta"].items():
            if p.startswith("run."):
                continue  # bookkeeping of the arm, not a value of the base
            if p in changes and changes[p] != v:
                raise ValueError(f"{p} is set to {changes[p]!r} by {source[p]} and {v!r} by {k}: a roll takes one value for a parameter")
            changes[p], source[p] = v, k
    for p, v in (sets or {}).items():
        changes[p], source[p] = v, None
    changes = {p: v for p, v in changes.items() if p in rows and v != rows[p]["value"]}
    if not changes:
        raise ValueError("nothing to roll: the arms change nothing the current version does not already say")
    locked = [p for p in changes if rows[p]["state"] == "signed"]
    if locked and not sign:
        raise PermissionError(f"{', '.join(locked)} is signed: a signed value is changed only by a new version with a new signature "
                              "(--sign --said \"<Justin's words>\")")
    new_values = {p: r["value"] for p, r in rows.items()}
    new_values.update(changes)
    problems = R.validate(cat, size, new_values)
    if problems:
        raise ValueError("; ".join(problems))
    out_rows = []
    for p, r in rows.items():
        row = {"param": p, "value": r["value"], "state": r["state"], "evidence_arm": r["evidence_arm"],
               "evidence_runs": list(r["evidence_runs"] or []), "signed_by": r["signed_by"], "signed_words": r["signed_words"],
               "signed_at": r["signed_at"], "note": r["note"]}
        if p in changes:
            arm = source[p]
            runs = _home_runs(size, arm) if arm else []
            row.update(value=changes[p], evidence_arm=arm, evidence_runs=runs, note=f"rolled from {arm or 'a direct change'} into version",
                       state="open", signed_by=None, signed_words=None, signed_at=None)
            if sign:
                from datetime import datetime

                row.update(state="signed", signed_by="Justin", signed_words=said, signed_at=datetime.now().astimezone())
        out_rows.append(row)
    n = S.make_version(size, rows=out_rows, parent=cur, made_by=made_by,
                       note=note or f"rolled from {', '.join(from_arms) or 'direct changes'}: {', '.join(sorted(changes))}")
    return {"version": n, "changed": sorted(changes), "signed": sign}


def _home_runs(size: str, arm: str) -> list[str]:
    a = S.arm(size, arm)
    rows = store.rows(
        "select distinct on (name) run_id from fleet.runs where status = 'finished' and (name = :s or "
        "(starts_with(name, :s || '-s') and substr(name, length(:s) + 3) ~ '^[0-9]+$')) order by name, started desc",
        s=a["spec"] or "",
    )
    return [r["run_id"] for r in rows]


def draft_copy(size: str, note: str = "", made_by: str = "Justin", *, unsigned: bool = False) -> int:
    """A draft copy of the current version, to sign off value by value (15 November, Justin: "I want to sign off the
    values one by one in the page ... v0.1 is status draft so I want to be able to select it"). Nothing changes until
    it is made current: a draft is a copy of today's values, its signatures carried over, and the open ones are his to
    sign. A copy, not a roll: no arm feeds it and no value moves. `unsigned` starts every value open, for a base that is
    being signed off from scratch rather than inheriting the current version's signatures."""
    cur = S.current_version(size)
    if cur is None:
        raise ValueError(f"the {size} charter has no current version to copy")
    rows = []
    for r in S.value_rows(size, cur):
        row = {k: (list(r[k]) if k == "evidence_runs" else r[k])
               for k in ("param", "value", "state", "evidence_arm", "evidence_runs", "signed_by", "signed_words", "signed_at", "note")}
        if unsigned:
            row.update(state="open", signed_by=None, signed_words=None, signed_at=None)
        rows.append(row)
    label = (S.version_row(size, cur) or {}).get("label")
    return S.make_version(size, rows=rows, parent=cur, made_by=made_by,
                          note=note or (f"an unsigned draft copy of v{cur}, to sign off value by value" if unsigned
                                        else f"a draft copy of v{cur}, to sign off value by value"), label=label)


def make_current(size: str, version: int, said: str) -> None:
    if not (said or "").strip():
        raise PermissionError("making a version current is Justin's call: --said \"<his words>\"")
    S.make_current(size, version)


def rebase(size: str, to: int, *, write: bool = True) -> list[dict]:
    """Re-render the previous version's experiment arms on version `to` as new arms (`<key>@c<to>`) with new specs; queues
    nothing. An arm whose delta the new version already holds is the new base and is reported, not re-rendered."""
    from sqlalchemy import text

    from nothingup.viable import store

    cat = R.Catalogue.load()
    vr = S.version_row(size, to)
    parent = vr["parent"]
    if parent is None:
        raise ValueError(f"version {to} has no parent to rebase from")
    new_values = S.values(size, to)
    out = []
    # the new version's own base arm, so its arms are read against it and nothing else (3.6: a verdict compares an arm only with its own version's base)
    old_base = next((a for a in S.arms(size, parent) if a["kind"] == "base"), None)
    if old_base and not store.one("select 1 as x from fleet.charter_variants where charter = :c and version = :v and kind = 'base'", c=S.key_of(size), v=to):
        bkey = f"{base_key(old_base['key'])}@c{to}"
        with store.session() as s:
            ordinal = s.execute(text("select coalesce(max(ordinal), 0) + 1 from fleet.charter_variants where charter = :c"), {"c": S.key_of(size)}).scalar()
            s.execute(
                text("insert into fleet.charter_variants (charter, key, ordinal, role, name, settings, spec, why, expect, rigged, kind, proves, version, delta, seeds) "
                     "values (:c, :k, :o, 'control', :n, '[]'::jsonb, :spec, :why, '', false, 'base', '{}', :v, '{}'::jsonb, :seeds)"),
                {"c": S.key_of(size), "k": bkey, "o": ordinal, "n": f"{old_base['name']} (version {to})", "spec": R.spec_name(size, to),
                 "why": f"the base of charter version {to}", "v": to, "seeds": old_base["seeds"] or [1]},
            )
        out.append({"arm": old_base["key"], "to": bkey, "specs": [(R.spec_name(size, to), None, False)], "base": True})
    for a in S.arms(size, parent):
        if a["kind"] != "experiment":
            continue
        key = f"{base_key(a['key'])}@c{to}"
        delta = {p: v for p, v in a["delta"].items() if new_values.get(p) != v or p.startswith("run.")}
        real = {p for p in delta if not p.startswith("run.")}
        rep: dict[str, Any] = {"arm": a["key"], "to": key}
        if not real:
            rep["skipped"] = "the new version already holds everything the arm changed"
            out.append(rep)
            continue
        if store.one("select 1 as x from fleet.charter_variants where charter = :c and key = :k", c=S.key_of(size), k=key):
            rep["skipped"] = "already rebased"
            out.append(rep)
            continue
        # departures follow the delta again: the parent's pinned ones belonged to the parent's base
        delta.pop("run.departures", None)
        row = {"key": key, "name": a["name"], "why": a["why"], "expect": a["expect"], "delta": delta}
        specs = [R.render(size, to, key, sd, cat=cat, values=new_values, delta=delta, arm_row=row) for sd in a["seeds"]]
        cap_cols, cap_vals, cap_params = _caps(a.get("token_cap"), a.get("spend_cap"))
        with store.session() as s:
            ordinal = s.execute(text("select coalesce(max(ordinal), 0) + 1 from fleet.charter_variants where charter = :c"), {"c": S.key_of(size)}).scalar()
            s.execute(
                text(
                    "insert into fleet.charter_variants (charter, key, ordinal, role, name, settings, spec, why, expect, rigged, label, metric, "
                    f"better, bar, kind, proves, version, delta, seeds{cap_cols}) values (:c, :k, :o, 'arm', :name, "
                    "cast(:settings as jsonb), :spec, :why, :expect, false, null, null, null, null, 'experiment', :proves, :v, "
                    f"cast(:delta as jsonb), :seeds{cap_vals})"
                ),
                {"c": S.key_of(size), "k": key, "o": ordinal, "name": a["name"], "settings": json.dumps(settings_of(cat, delta)),
                 "spec": specs[0]["name"], "why": a["why"], "expect": a["expect"], "proves": a["proves"], "v": to,
                 "delta": json.dumps(delta), "seeds": a["seeds"], **cap_params},
            )
        rep["specs"] = [(sp["name"], *R.write(sp)) if write else (sp["name"], None, False) for sp in specs]
        # an arm whose delta now changes a parameter it no longer proves is listed for Justin, not dropped silently
        gone = [p for p in a["proves"] if not (proves_params([p]) & set(real))]
        if gone:
            rep["no_longer_proves"] = gone
        out.append(rep)
    return out


def snapshot(size: str, *, label: str, note: str = "", made_by: str = "charter snapshot") -> int:
    """A new draft version with the current version's values unchanged, and a name (`label`). The standardisation release:
    every size gets a current charter without a shape change; a version whose values change is rolled from arms instead."""
    cur = S.current_version(size)
    if cur is None:
        raise ValueError(f"the {size} charter has no current version to snapshot")
    if not (label or "").strip():
        raise ValueError("a snapshot needs a label (e.g. 'v0.1')")
    rows = S.value_rows(size, cur)
    return S.make_version(size, rows=rows, parent=cur, note=note or f"a snapshot of version {cur}, values unchanged",
                          made_by=made_by, status="draft", label=label)


def set_sails(size: str, version: int, said: str, expedition: str | None = None) -> None:
    """Name the charter version an expedition sails at a size (`fleet.launch_charters`): the master charter's column for that size is
    read from it. Justin's call, so his words are required."""
    from sqlalchemy import text

    from nothingup.viable import launch, store

    if not (said or "").strip():
        raise PermissionError("which version the expedition sails is Justin's call: --said \"<his words>\"")
    S.version_row(size, version)
    with store.session() as s:
        s.execute(text("insert into fleet.launch_charters (expedition_version, size, charter_version) values (:e, :s, :v) "
                       "on conflict (expedition_version, size) do update set charter_version = excluded.charter_version"),
                  {"e": expedition or launch.VERSION, "s": size, "v": version})


def sign_value(size: str, version: int, param: str, said: str) -> None:
    if not (said or "").strip():
        raise PermissionError("a signature is Justin's: --said \"<his words>\"")
    S.sign(size, version, param, by="Justin", words=said)


# ---------------------------------------------------------------- the command line


def add_parsers(sub) -> None:
    import argparse

    def size(s):
        s.add_argument("size", choices=seedcat.SIZES)

    a = sub.add_parser("arm", help="add, show, drop or give a seed to an arm")
    asub = a.add_subparsers(dest="what", required=True)
    s = asub.add_parser("add")
    size(s)
    s.add_argument("key")
    s.add_argument("--set", dest="sets", action="append", default=[], metavar="PARAM=VALUE")
    s.add_argument("--proves", default="", help="parameters it proves, comma-separated (an experiment's)")
    s.add_argument("--kind", choices=["experiment", "rigged"], default="experiment")
    s.add_argument("--seeds", default="1")
    s.add_argument("--why", default="")
    s.add_argument("--expect", default="")
    s.add_argument("--version", type=int, default=None)
    s.add_argument("--name", default=None)
    s.add_argument("--label", default=None)
    s.add_argument("--metric", default=None)
    s.add_argument("--better", default=None)
    s.add_argument("--bar", default=None)
    s.add_argument("--token-cap", type=int, default=None, help="the experimental variant's token cap")
    s.add_argument("--spend-cap", type=float, default=None, help="the experimental variant's spend cap (USD)")
    s.add_argument("--tokens-per-pass", type=int, default=None)
    s.add_argument("--no-write", action="store_true", help="record the arm but do not write its spec files")
    s.add_argument("--queue", action="store_true", help="also queue its specs (needs --said)")
    s.add_argument("--said", default=None, help="Justin's words asking for the queue edit")
    s.add_argument("--goal", default=None)
    s.set_defaults(fn=_cmd_add)
    for w in ("show", "drop"):
        s = asub.add_parser(w)
        size(s)
        s.add_argument("key")
        s.set_defaults(fn=_cmd_show if w == "show" else _cmd_drop)
    s = asub.add_parser("seed")
    size(s)
    s.add_argument("key")
    s.add_argument("seed", type=int)
    s.set_defaults(fn=_cmd_seed)

    s = sub.add_parser("read", help="each arm's readings against the base, with a verdict")
    size(s)
    s.add_argument("--version", type=int, default=None)
    s.add_argument("--against", default=None, help="read every arm against this arm instead of the base")
    s.set_defaults(fn=_cmd_read)
    s = sub.add_parser("roll", help="draft the next version from winning arms")
    size(s)
    s.add_argument("--from-arm", dest="from_arms", action="append", default=[])
    s.add_argument("--set", dest="sets", action="append", default=[], metavar="PARAM=VALUE")
    s.add_argument("--sign", action="store_true")
    s.add_argument("--said", default="")
    s.add_argument("--note", default="")
    s.set_defaults(fn=_cmd_roll)
    s = sub.add_parser("current", help="make a version current (Justin's call)")
    size(s)
    s.add_argument("version", type=int)
    s.add_argument("--said", default="")
    s.set_defaults(fn=lambda a: (make_current(a.size, a.version, a.said), print(f"the {a.size} charter's current version is {a.version}"))[0])
    s = sub.add_parser("rebase", help="re-render the previous version's experiment arms on a new version (queues nothing)")
    size(s)
    s.add_argument("--to", type=int, required=True)
    s.set_defaults(fn=_cmd_rebase)
    s = sub.add_parser("sails", help="name the charter version the expedition sails at a size (Justin's call)")
    size(s)
    s.add_argument("version", type=int)
    s.add_argument("--said", default="")
    s.add_argument("--expedition", default=None)
    s.set_defaults(fn=lambda a: (set_sails(a.size, a.version, a.said, a.expedition), print(f"the expedition sails the {a.size} charter's version {a.version}"))[0])
    s = sub.add_parser("sign", help="sign one value of a version")
    size(s)
    s.add_argument("param")
    s.add_argument("--version", type=int, default=None)
    s.add_argument("--said", default="")
    s.set_defaults(fn=lambda a: (sign_value(a.size, S.resolve_version(a.size, a.version), a.param, a.said), print(f"signed {a.param}"))[0])
    _ = argparse


def _cmd_add(a) -> int:
    r = add_arm(a.size, a.key, sets=parse_set(a.sets), proves=[x for x in a.proves.split(",") if x], kind=a.kind,
                seeds=[int(x) for x in a.seeds.split(",") if x], why=a.why, expect=a.expect, version=a.version, name=a.name,
                label=a.label, metric=a.metric, better=a.better, bar=a.bar, tokens_per_pass=a.tokens_per_pass, write=not a.no_write,
                token_cap=a.token_cap, spend_cap=a.spend_cap)
    for name, path, written in r["specs"]:
        print(f"{'wrote' if written else 'rendered'} {path or name}")
    if a.queue:
        for line in queue_lines(a.size, a.key, a.said or "", a.goal):
            print(f"queued {line}")
    else:
        print("nothing queued (--queue --said \"<Justin's words>\" to queue it)")
    return 0


def _cmd_show(a) -> int:
    x = S.arm(a.size, a.key)
    print(f"{x['key']} ({x['kind']}) on version {x['version']}: {x['name']}  seeds {x['seeds']}  spec {x['spec']}")
    for k, v in sorted(x["delta"].items()):
        print(f"  {k} = {_words(v)[:100]}")
    print(f"  proves: {', '.join(x['proves']) or '-'}")
    print(f"  why: {x['why']}")
    return 0


def _cmd_drop(a) -> int:
    drop_arm(a.size, a.key)
    print(f"dropped {a.key}")
    return 0


def _cmd_seed(a) -> int:
    for _name, path, written in seed_arm(a.size, a.key, a.seed):
        print(f"{'wrote' if written else 'already written'} {path}")
    return 0


def _cmd_read(a) -> int:
    from nothingup.viable import charter_read

    return charter_read.print_read(a.size, a.version, a.against)


def _cmd_roll(a) -> int:
    r = roll(a.size, from_arms=a.from_arms, sets=parse_set(a.sets), sign=a.sign, said=a.said, note=a.note)
    print(f"version {r['version']} drafted ({'signed' if r['signed'] else 'open'}): {', '.join(r['changed'])}; "
          f"`thorp charter current {a.size} {r['version']} --said ...` makes it current")
    return 0


def _cmd_rebase(a) -> int:
    for r in rebase(a.size, a.to):
        print(f"{r['arm']} -> {r['to']}: " + (r.get("skipped") or ", ".join(str(s[1] or s[0]) for s in r["specs"]))
              + (f"  [no longer proves {', '.join(r['no_longer_proves'])}: Justin's to look at]" if r.get("no_longer_proves") else ""))
    print("queued nothing")
    return 0
