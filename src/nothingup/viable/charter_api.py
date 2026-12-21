"""What the Charters tab and the /components page read, and the writes they make (14 November 2026, ships/plans/charter-as-base.md §3.8).

The dashboard (thorp/dash/server.py) only routes to these functions; the reading is thorp/charter_store.py (the rows),
thorp/charter_read.py (the verdicts) and thorp/charters.py (a variant's state and voyages).

- `class_charters(size)`: the existing Charters payload (`charters.read`) with the charter's versions, the viewed version's values
  (grouped, each with its state, evidence and the component it turns on), and each arm's delta, seeds, state and verdict.
- `components()`: every parameter with its values, each component's status, backends, cost and evidence, and which charters
  use it at which version.
- `post_arm`, `post_roll`, `post_current`, `post_sign`: writes, each refused without what it needs. An arm is added and
  rendered, never queued; a roll is a draft; `current` and `sign` need Justin's words.
"""

from __future__ import annotations

import json
from typing import Any

from nothingup.viable import charter_arms as A
from nothingup.viable import charter_catalogue as seedcat
from nothingup.viable import charter_policy as CP
from nothingup.viable import charter_read, store
from nothingup.viable import charter_render as R
from nothingup.viable import charter_store as S


def _iso(v: Any) -> Any:
    return v.isoformat() if hasattr(v, "isoformat") else v


def _words(v: Any, limit: int = 160) -> str:
    t = "not written" if v is None else v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return t if len(t) <= limit else t[: limit - 1] + "…"


def version_payload(size: str, version: int, cat: R.Catalogue) -> dict:
    rows = {r["param"]: r for r in S.value_rows(size, version)}
    groups = []
    for g, name in seedcat.GROUPS:
        items = []
        for p in (x for x in cat.ordered() if x["grp"] == g and x["key"] in rows):
            if p["key"] in seedcat.PAGE_HIDDEN:
                continue  # the page's identity, not a choice; still in the record and the renderer
            r = rows[p["key"]]
            c = cat.component(p["key"], r["value"])
            default = seedcat.HULL_DEFAULTS.get(p["key"])
            items.append({
                "param": p["key"], "label": p["label"], "gloss": p["gloss"], "kind": p["kind"], "master_row": p["master_row"],
                "allowed": p.get("allowed"), "sizes": p.get("sizes"),
                "value": r["value"], "words": _words(r["value"]), "written": r["value"] is not None,
                "hull_default": None if r["value"] is not None or default is None else str(default),
                "state": r["state"], "evidence_arm": r["evidence_arm"], "evidence_runs": list(r["evidence_runs"] or []),
                "signed_by": r["signed_by"], "signed_words": r["signed_words"], "signed_at": _iso(r["signed_at"]), "note": r["note"],
                "component": {"name": c["name"], "status": c["status"], "backends": c["backends"]} if c else None,
            })
        if items:
            groups.append({"key": g, "name": name, "family": seedcat.GROUP_FAMILY.get(g), "archived": g in seedcat.ARCHIVED,
                           "params": items})
    # the five families above the groups (15 November): each carries its groups and their value count, so the
    # Charters tab draws five tiles and opens the old headings inside them
    families = []
    for fkey, fname, fgloss in seedcat.FAMILIES:
        in_family = [x for x in groups if x["family"] == fkey]
        if in_family:
            families.append({"key": fkey, "name": fname, "gloss": fgloss,
                             "groups": [x["key"] for x in in_family],
                             "params": sum(len(x["params"]) for x in in_family)})
    tally: dict[str, int] = {}
    for r in rows.values():
        if r["param"] in seedcat.PAGE_HIDDEN:
            continue
        if cat.params.get(r["param"], {}).get("grp") in seedcat.ARCHIVED:
            continue  # retired rows are history, not part of the active charter's tally
        tally[r["state"]] = tally.get(r["state"], 0) + 1
    # the shape the version builds: its own layers, width and heads, else the preset's (the arm designer's grid starts here)
    from nothingup.kernel.models import registry

    preset = registry.PRESETS.get(size) or {}
    shape = {k: (rows[f"model.{k}"]["value"] if f"model.{k}" in rows and rows[f"model.{k}"]["value"] is not None else preset.get(k))
             for k in ("layers", "width", "heads")}
    shape.update({
        "kv_heads": (rows["model.kv_heads"]["value"] if "model.kv_heads" in rows and rows["model.kv_heads"]["value"] is not None else 0),
        "head_dim": (rows["model.head_dim"]["value"] if "model.head_dim" in rows else None),
        "context": (rows["model.context"]["value"] if "model.context" in rows and rows["model.context"]["value"] is not None else preset.get("context")),
        "stretch": (rows["model.stretch"]["value"] if "model.stretch" in rows else None),
        "backend": (rows["model.backend"]["value"] if "model.backend" in rows and rows["model.backend"]["value"] is not None else "mlx"),
        "layout": (rows["model.layout"]["value"] if "model.layout" in rows else None),
        "ffn_layout": (rows["model.ffn_layout"]["value"] if "model.ffn_layout" in rows else None),
        "mixer": (rows["model.mixer"]["value"] if "model.mixer" in rows and rows["model.mixer"]["value"] is not None else "attention"),
        "feed_forward": (rows["model.feed_forward"]["value"] if "model.feed_forward" in rows and rows["model.feed_forward"]["value"] is not None else "gelu"),
    })
    # the version as a pipeline (thorp/charter_pipeline.py, plan 3.10): its jobs in order, what each needs and the parameters it takes
    from nothingup.viable import charter_pipeline as P

    written = [k for k in rows if rows[k]["value"] is not None and k not in seedcat.PAGE_HIDDEN]
    by = P.jobs_of(written)
    jobs = [{"job": name, "needs": [n for n in needs if by.get(n) or n in ("vocabulary", "corpus")],
             "fixed": name == "corpus", "building": name == "vocabulary",
             "params": [{"param": k, "label": cat.params[k]["label"], "words": _words(rows[k]["value"], 80), "state": rows[k]["state"]} for k in by[name]]}
            for name, needs, _own in P.JOBS if by[name] or name in ("vocabulary", "corpus")]
    return {"version": version, "groups": groups, "families": families, "tally": tally, "shape": shape, "jobs": jobs}


def live_status(size: str = "100m") -> dict[str, Any]:
    """Read-only live status + claims payload for the current charter version of `size`."""
    from nothingup.viable import flagship_claims

    try:
        payload = flagship_claims.claims_for_current_charter(size)
        return {"available": True, **payload}
    except store.StoreDown as exc:
        return {
            "available": False,
            "reason": f"store unavailable: {exc}",
            "charter": size,
            "version": None,
            "launch_id": None,
            "stage": None,
            "state": "unavailable",
            "claims": [],
            "stages": [],
            "scores": {},
        }
    except Exception as exc:  # noqa: BLE001 - never crash the read-only live status endpoint
        return {
            "available": False,
            "reason": str(exc),
            "charter": size,
            "version": None,
            "launch_id": None,
            "stage": None,
            "state": "unavailable",
            "claims": [],
            "stages": [],
            "scores": {},
        }


def flagship_checkpoints(size: str = "100m") -> dict[str, Any]:
    """Read-only checkpoint journey & HF revision status payload for `size`."""
    from nothingup.viable import checkpoint_publish

    return checkpoint_publish.checkpoints_payload(size)


def class_charters(size: str, version: int | None = None) -> dict:
    """The Charters tab's payload for a size: `charters.read` plus the base-as-charter, at `version` (default: the current)."""
    from nothingup.viable import charters

    d = charters.read(size)
    try:
        cur = S.current_version(size)
        versions = S.versions(size)
    except KeyError:
        d["charter_versions"] = None
        return d
    if not versions:
        d["charter_versions"] = {"current": None, "versions": [], "values": None}
        return d
    cat = R.Catalogue.load()
    view = int(version) if version else (cur or versions[-1]["version"])
    S.version_row(size, view)
    reading = charter_read.read(size, view)
    by_key = {a["key"]: a for a in reading["arms"]}
    for c in d["charters"]:
        for v in c["variants"]:
            v["delta"] = v.get("delta") or {}
            v["delta_rows"] = [
                {"param": k, "label": cat.params[k]["label"] if k in cat.params else k, "words": _words(val), "removed": val is None}
                for k, val in sorted(v["delta"].items()) if not k.startswith("run.")
            ]
            rd = by_key.get(v["key"])
            v["verdict"] = rd["verdict"] if rd else None
            main = (rd or {}).get("readings", {}).get(reading["metrics"][0]["metric"]) if rd else None
            v["reading"] = {"values": main["values"], "diff": main.get("diff"), "noise": main.get("noise"), "lone": main.get("lone")} if main else None
            v["own"] = (rd or {}).get("own")
            v["on_version"] = v.get("version")
    # the release frame (15 November): the public tests, the best honest and rigged reading on each, and the bar
    from nothingup.viable import release as REL

    d["release"] = REL.table(size)
    # what the expedition's master charter names for this size (15 November: "I want to see what the current charter
    # says" — the 0.1 in the select is the expedition's version, not a 300k charter version)
    sails = store.rows(
        "select charter_version from fleet.runs where charter_key = :s and charter_version is not null "
        "order by started desc nulls last, run_id desc limit 1",
        s=size,
    )
    d["charter_versions"] = {
        "sails": [{"expedition": "latest", "version": r["charter_version"]} for r in sails],
        "current": cur, "viewing": view, "against": reading["against"],
        "versions": [{**{k: _iso(x[k]) for k in ("version", "parent", "status", "note", "label", "made_by", "made_at")},
                      "voyages": S.voyages_on(size, x["version"]), "arms": len(S.arms(size, x["version"]))} for x in versions],
        "values": version_payload(size, view, cat),
        "findings": reading["findings"],
        "metrics": reading["metrics"],
    }
    return d


# The opponents, before they moved into `metasystem.s4_reference_models` (16 November, migration a7c2e914b8d1). Kept as the
# fallback for a store that has not had it applied. The lookups that used to key a size off its IFEval bar are gone: a
# family has more than one member and a size may be read against several. Only the published IFEval reading is held for
# Falcon; every other reading says not read until we take it ourselves.
REFERENCE_MODELS = {
    "Falcon-H1-Tiny-90M": {
        "model": "tiiuae/Falcon-H1-Tiny-90M-Instruct", "name": "Falcon-H1-Tiny 90M Instruct",
        "params": 91_131_072, "lab": "TII", "url": "https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct",
        "readings": {
            "ifeval/prompt_strict": {
                "value": 0.6608, "source": "published",
                "basis": "TII's launch blog, 15 January 2026; variant unstated, not re-scored by us.",
            },
        },
    },
}
# The 300k's default explicitly (15 November, Justin: "For the 300k that is the 90m TII Falcon"). Fallback only now.
REFERENCE_BY_SIZE = {"300k": "Falcon-H1-Tiny-90M"}


def class_charter_read(size: str, version: int | None = None, against: str | None = None) -> dict:
    """The Scoring tab's charter scoreboard (15 November, Justin: "looks at each charter and then the relevant tests
    to the ships size ... how does our current charter do on those tests, vs our experiment arms ... vs our
    rigged/juiced arm"): `charter_read.read` with every arm's readings on the charter's reading, the size's
    benchmarks and BLiMP, plus each test's bar and the charter's own words. The bars are the scorecard's rows; BLiMP's
    is `charter_read.BLIMP_BENCH` because it is not a size_benchmarks row. The default model the size is scored against
    is the model its bars name (16 November: `metasystem.s4_reference_models`, a family with members), with its readings where the
    bars hold one. `references` carries them all; `reference` is the one the charter's words name."""
    from nothingup.viable import charter_read as CR

    bars = {b["metric"]: b for b in store.rows(
        "select key, name, metric, better, unit, about, bar_model, bar_value, bar_basis from metasystem.s4_size_benchmarks "
        "where size = :s order by ordinal",
        s=size,
    )}
    if CR.BLIMP[2] not in bars:
        bars[CR.BLIMP[2]] = dict(CR.BLIMP_BENCH)
    # The default model the size is scored against: the model its IFEval bar names (Falcon on every size seeded today), or
    # the 300k's explicit default. Its readings are the bar values that name it, so IFEval is held (published, not re-scored)
    # and the rest say not read.
    # 16 November: the reference is every model the size is read against, not just the one the IFEval bar names. A
    # family has several members — Falcon-H1-Tiny ships an Instruct and a Tool-Calling fine-tune — and a size may be
    # read against more than one of them, a test apiece. `metasystem.s4_reference_models` holds them; the bars name them; the
    # charter's own words say which one the size is *for*.
    try:
        models = {r["name"]: r for r in store.rows(
            "select name, family, model_id, params, lab, url, readings, note from metasystem.s4_reference_models order by name")}
    except Exception:  # before the migration
        models = {}
    if not models:  # the two dicts this used to be, kept as the fallback
        models = {k: {"name": k, "family": k, **v} for k, v in REFERENCE_MODELS.items()}
    named: list[str] = []
    for b in bars.values():
        n = b.get("bar_model")
        if n in models and n not in named:
            named.append(n)
    try:
        aims = S.aims(size, version)
    except KeyError:  # a size with no charter, or one whose charter has no versions yet
        aims = {}
    words = f"{aims.get('aim') or ''} {aims.get('bar') or ''}"
    for n in models:  # a model the charter's words name is an opponent even before its bar is set
        if n not in named and n in words:
            named.append(n)
    references = []
    for n in named:
        r = dict(models[n])
        r.setdefault("model", r.get("model_id"))  # the table says model_id; the page has always said model
        readings = dict(r.get("readings") or {})
        for metric, b in bars.items():
            if b.get("bar_model") == n and b.get("bar_value") is not None:
                readings[metric] = {"value": float(b["bar_value"]), "source": "published", "basis": b.get("bar_basis")}
        references.append({**r, "readings": readings,
                           "metrics": [m for m, b in bars.items() if b.get("bar_model") == n],
                           "named_by_aim": n in words})
    headline = aims.get("metric")
    reference = (next((r for r in references if r.get("named_by_aim")), None)
                 or next((r for r in references if headline in (r.get("metrics") or [])), None)
                 or (references[0] if references else None))
    try:
        d = CR.read(size, version, against)
    except KeyError:  # a size without a charter (350m, 100m): an empty board, not a server error
        return {"size": size, "version": None, "current": None, "versions": [], "against": None, "metrics": [], "arms": [], "benchmarks": list(bars.values()), "charters": [], "reference": reference}
    for m in d["metrics"]:
        b = bars.get(m["metric"])
        if b:
            m["unit"], m["about"] = b.get("unit"), b.get("about")
            m["bar"] = {"model": b.get("bar_model"), "value": b.get("bar_value"), "basis": b.get("bar_basis")}
    d["benchmarks"] = list(bars.values())
    d["charters"] = store.rows(
        "select key, name, aim, bar, metric, better, words from fleet.charters where size = :s order by ordinal", s=size
    )
    # 16 November: the aim is a signed value on the version; the charter row is the fallback for a version without one
    try:
        _aims = S.aims(size, version)
    except KeyError:
        _aims = {}
    for _c in d["charters"]:
        for _k in ("aim", "bar", "metric", "better"):
            if _aims.get(_k) is not None:
                _c[_k] = _aims[_k]
    try:
        d["versions"] = [{"version": v["version"], "status": v["status"], "label": v.get("label"), "note": v.get("note")} for v in S.versions(size)]
        d["current"] = S.current_version(size)
    except KeyError:
        d["versions"], d["current"] = [], None
    d["reference"] = reference
    d["references"] = references  # every opponent this size is read against, one a test; `reference` is the primary
    return d


def components() -> dict:
    """The component catalogue, with the charters that use each component."""
    cat = R.Catalogue.load()
    used: dict[str, list[dict]] = {}
    for r in store.rows(
        "select v.charter, v.version, v.param, v.value, c.status from fleet.charter_values v "
        "join fleet.charter_versions c on c.charter = v.charter and c.version = v.version "
        "where v.value <> 'null'::jsonb and c.status in ('current', 'draft')"
    ):
        used.setdefault(r["param"], []).append({"charter": r["charter"], "version": r["version"], "value": r["value"], "status": r["status"]})
    arms: dict[str, list[dict]] = {}
    for a in store.rows("select charter, key, version, delta, kind from fleet.charter_experiments where version is not null"):
        for k, v in (a["delta"] or {}).items():
            if v is not None:
                arms.setdefault(k, []).append({"charter": a["charter"], "arm": a["key"], "version": a["version"], "value": v, "kind": a["kind"]})
    groups = []
    for g, name in seedcat.GROUPS:
        ps = []
        for p in (x for x in cat.ordered() if x["grp"] == g):
            comps = []
            for (pk, val), c in sorted(cat.components.items()):
                if pk != p["key"]:
                    continue
                users = [u for u in used.get(pk, []) if val == seedcat.ON or str(u["value"]).lower() == val or u["value"] is True and val == "true"]
                try_arms = [a for a in arms.get(pk, []) if val == seedcat.ON or str(a["value"]).lower() == val or a["value"] is True and val == "true"]
                comps.append({"value": val, "name": c["name"], "gloss": c["gloss"], "status": c["status"], "backends": c["backends"],
                              "subparams": c["subparams"], "cost": c["cost"], "evidence": c["evidence"], "notes": c["notes"],
                              "added": _iso(c.get("added")),
                              "used_by": [{"charter": u["charter"], "version": u["version"], "status": u["status"]} for u in users],
                              "arms": [{"charter": a["charter"], "arm": a["arm"], "version": a["version"], "kind": a["kind"]} for a in try_arms]})
            ps.append({"key": p["key"], "label": p["label"], "gloss": p["gloss"], "kind": p["kind"], "allowed": p["allowed"],
                       "spec_path": p["spec_path"], "sizes": p["sizes"], "master_row": p["master_row"], "components": comps})
        if ps:
            groups.append({"key": g, "name": name, "family": seedcat.GROUP_FAMILY.get(g), "params": ps})
    n = [c for c in cat.components.values()]
    return {"groups": groups,
            "tally": {s: sum(1 for c in n if c["status"] == s) for s in ("built", "planned", "refused")},
            "backends": {b: sum(1 for c in n if c["status"] == "built" and b in c["backends"]) for b in ("mlx", "torch")}}


# ---------------------------------------------------------------- writes


def _guard(fn):
    """A refusal for want of Justin's words reaches the page as a 400 with its reason, not a server error."""
    import functools

    @functools.wraps(fn)
    def run(body: dict) -> dict:
        try:
            return fn(body)
        except PermissionError as e:
            raise ValueError(str(e)) from e

    return run


def _need(body: dict, key: str, what: str) -> str:
    v = str(body.get(key) or "").strip()
    if not v:
        raise ValueError(what)
    return v


@_guard
def post_arm(body: dict) -> dict:
    """Add an arm and render its specs. Nothing is queued from the page."""
    size = _need(body, "size", "name the size")
    r = A.add_arm(
        size, _need(body, "key", "name the arm"), sets=body.get("sets") or {}, proves=list(body.get("proves") or []),
        kind=str(body.get("kind") or "experiment"), seeds=[int(x) for x in body.get("seeds") or [1]], why=str(body.get("why") or ""),
        expect=str(body.get("expect") or ""), version=body.get("version"), name=body.get("name"), label=body.get("label"),
        metric=body.get("metric"), better=body.get("better"), bar=body.get("bar"),
        token_cap=body.get("token_cap"), spend_cap=body.get("spend_cap"),
    )
    return {"arm": r["arm"]["key"], "specs": [{"name": n, "written": w} for n, _p, w in r["specs"]], "queued": False}


@_guard
def post_roll(body: dict) -> dict:
    """Draft the next version from winning arms: open values, or signed when Justin's words are given with `sign`."""
    size = _need(body, "size", "name the size")
    sign = bool(body.get("sign"))
    r = A.roll(size, from_arms=list(body.get("from_arms") or []), sets=body.get("sets") or {}, sign=sign,
               said=str(body.get("said") or ""), note=str(body.get("note") or ""), made_by="the page")
    return {**r, "current": False}


@_guard
def post_current(body: dict) -> dict:
    size = _need(body, "size", "name the size")
    A.make_current(size, int(body["version"]), str(body.get("said") or ""))
    return {"size": size, "current": int(body["version"])}


@_guard
def post_draft(body: dict) -> dict:
    """A draft copy of the current version, to sign off value by value (nothing changes until it is current)."""
    size = _need(body, "size", "name the size")
    n = A.draft_copy(size, str(body.get("note") or ""), unsigned=bool(body.get("unsigned")))
    return {"size": size, "version": n}


@_guard
def post_value(body: dict) -> dict:
    """Change one value in a draft, after the same validation a render would run. A changed value loses its signature;
    signing it is a separate act, with Justin's words."""
    size = _need(body, "size", "name the size")
    version = int(body["version"])
    param = _need(body, "param", "name the parameter")
    row = S.version_row(size, version)
    if row["status"] != "draft":
        raise ValueError(f"version {version} is {row['status']}: only a draft can be configured")
    if "value" not in body:
        raise ValueError("give the value")
    cat = R.Catalogue.load()
    if param not in cat.params:
        raise ValueError(f"no parameter {param!r}")
    problems = CP.check_values(size, version, {param: body["value"]})
    if problems:
        raise ValueError("; ".join(problems))
    S.set_value(size, version, param, body["value"])
    return {"size": size, "version": version, "param": param, "value": body["value"], "state": "open"}


@_guard
def post_values(body: dict) -> dict:
    """Change several values in a draft at once, after the same validation a render would run. Every changed value loses
    its signature; signing is a separate act, with Justin's words."""
    size = _need(body, "size", "name the size")
    version = int(body["version"])
    row = S.version_row(size, version)
    if row["status"] != "draft":
        raise ValueError(f"version {version} is {row['status']}: only a draft can be configured")
    updates = body.get("values")
    if not isinstance(updates, dict) or not updates:
        raise ValueError("give the values to change")
    cat = R.Catalogue.load()
    unknown = [k for k in updates if k not in cat.params]
    if unknown:
        raise ValueError(f"unknown parameter(s): {', '.join(unknown)}")
    problems = CP.check_values(size, version, updates)
    if problems:
        raise ValueError("; ".join(problems))
    for param, value in updates.items():
        S.set_value(size, version, param, value)
    return {"size": size, "version": version, "changed": sorted(updates), "state": "open"}


@_guard
def post_validate(body: dict) -> dict:
    """The page's dry run: would this version, with this delta, render? Also says the lane the backend implies."""
    size = _need(body, "size", "name the size")
    version = S.resolve_version(size, body.get("version"))
    raw = body.get("delta", body.get("sets"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("delta must be an object of parameter: value")
    problems = CP.check_values(size, version, raw)
    eff = {**S.values(size, version), **raw}
    return {"ok": not problems, "problems": problems, "version": version,
            "backend": "torch" if eff.get("model.backend") == "torch" else "mlx", "lane": CP.lane_of(eff)}


@_guard
def post_approve_part(body: dict) -> dict:
    """Approve one part of a draft: sign every visible value in it with Justin's words. A later edit clears the
    affected signature, so the part falls back to unapproved."""
    size = _need(body, "size", "name the size")
    version = int(body["version"])
    part = _need(body, "part", "name the part")
    said = str(body.get("said") or "")
    if not said.strip():
        raise PermissionError(f"approving the {part} is Justin's: give his words")
    row = S.version_row(size, version)
    if row["status"] != "draft":
        raise ValueError(f"version {version} is {row['status']}: only a draft can be approved")
    cat = R.Catalogue.load()
    groups = next((set(g) for k, _n, g in seedcat.HULL_PARTS if k == part), None)
    if groups is None:
        if part not in {g for g, _n in seedcat.GROUPS}:
            raise ValueError(f"no part {part!r}")
        groups = {part}
    if groups & seedcat.ARCHIVED:
        raise ValueError(f"{part} is retired history and cannot be signed")
    problems = CP.check_values(size, version)
    if problems:
        raise ValueError("; ".join(problems))
    params = [r["param"] for r in S.value_rows(size, version)
              if r["param"] in cat.params and cat.params[r["param"]]["grp"] in groups
              and r["param"] not in seedcat.PAGE_HIDDEN]
    for param in params:
        S.sign(size, version, param, by="Justin", words=said)
    return {"size": size, "version": version, "part": part, "approved": len(params)}


@_guard
def post_sign_off(body: dict) -> dict:
    """Sign the whole charter off: every visible value must be signed, then the draft is made current in Justin's
    words. Approval of each part is how the values get signed; this is the final gate."""
    size = _need(body, "size", "name the size")
    version = int(body["version"])
    said = str(body.get("said") or "")
    row = S.version_row(size, version)
    if row["status"] != "draft":
        raise ValueError(f"version {version} is {row['status']}: only a draft can be signed off")
    problems = CP.check_values(size, version)
    if problems:
        raise ValueError("; ".join(problems))
    cat = R.Catalogue.load()
    open_rows = [r for r in S.value_rows(size, version)
                 if r["param"] not in seedcat.PAGE_HIDDEN
                 and cat.params.get(r["param"], {}).get("grp") not in seedcat.ARCHIVED
                 and r["state"] != "signed"]
    if open_rows:
        names = ", ".join(r["param"] for r in open_rows[:8])
        more = "" if len(open_rows) <= 8 else f" and {len(open_rows) - 8} more"
        raise ValueError(f"{len(open_rows)} value(s) are not signed yet: {names}{more}; approve their parts first")
    A.make_current(size, version, said)
    return {"size": size, "version": version, "current": True, "signed": len(S.value_rows(size, version))}


@_guard
def post_clear_signatures(body: dict) -> dict:
    """Take every signature off a draft, so a base can be signed off from scratch."""
    size = _need(body, "size", "name the size")
    version = int(body["version"])
    n = S.clear_signatures(size, version)
    return {"size": size, "version": version, "cleared": n}


@_guard
def post_sign(body: dict) -> dict:
    """Sign one value of a version with Justin's words (the words are required)."""
    size = _need(body, "size", "name the size")
    ver = S.resolve_version(size, body.get("version"))
    if body.get("sign") is False:
        return {"unsigned": S.unsign(size, ver, _need(body, "param", "name the parameter"))}
    A.sign_value(size, ver, _need(body, "param", "name the parameter"), str(body.get("said") or ""))
    return {"signed": body["param"], "version": ver}
