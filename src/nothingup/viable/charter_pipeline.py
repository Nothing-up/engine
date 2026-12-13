"""A charter version as a pipeline of jobs (14 November 2026, plan 3.10; Justin: "I see the charter as defining like a github action pipeline where
everything is configurable"): the export to YAML, and applying a YAML back as a new draft version.

The rows in `fleet.charter_values` stay the source of truth; the YAML is how a version is shown, edited and handed round. A **job** gathers the
parameters of one step (vocabulary, corpus, tokeniser, curriculum, model, train, return_leg, read), `needs:` the jobs before it, and takes its
settings under `with:`. A parameter is named in a job by its key (`data.recipe`). Every existing spec imports with a `fixed` corpus job: the
list it reads, as it is (`with: {fixed: {list: ...}}`), so it renders to its exact spec and no run id moves.

Built here: the export, the apply (validated against the catalogue exactly as an arm's delta is, then written as a draft), and the jobs' map.
Not built yet (plan 3.10, the build order's 3 to 5): the `vocabulary` and `corpus` jobs that *make* a list from the library by coverage and
makeup, the `curriculum` job's mixed-share phases, the artifact cache, and `thorp charter run`.
"""

from __future__ import annotations

from typing import Any

from nothingup.viable import charter_render as R
from nothingup.viable import charter_store as S

# job -> (what it needs, the parameters of its own); a parameter belongs to the first job that names it. The jobs are the groups of plan 4.
JOBS: list[tuple[str, list[str], list[str]]] = [
    ("vocabulary", [], []),  # the words the language has: a building job, not built yet (the corpus is `fixed`)
    ("corpus", ["vocabulary"], ["data.recipe", "data.refuse", "data.clean", "data.opt_in", "data.first", "data.first_repeats"]),
    ("tokeniser", ["corpus"], ["tokeniser.kind", "tokeniser.vocab", "tokeniser.byte_fallback", "tokeniser.train_on", "tokeniser.symbols"]),
    ("curriculum", ["corpus", "tokeniser"], ["data.passes", "data.order", "data.stages", "data.turns", "data.mix"]),
    ("model", [], []),  # model.* and seeded_from, transplant
    ("train", ["curriculum", "model"], []),  # optim.*
    ("return_leg", ["train"], ["post"]),
    ("read", ["train", "return_leg"], []),  # eval.*, checkpoint.*
    ("standard", [], []),  # standard.*, carried from the retired SOP
    ("run", [], []),  # run.*: the spec's bookkeeping
]
_PREFIX = {"model.": "model", "seeded_from": "model", "transplant": "model", "optim.": "train", "eval.": "read", "checkpoint.": "read",
           "standard.": "standard", "run.": "run"}


def job_of(param: str) -> str:
    for name, _needs, own in JOBS:
        if param in own:
            return name
    for prefix, name in _PREFIX.items():
        if param.startswith(prefix) or param == prefix:
            return name
    return "model"


def jobs_of(keys: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {name: [] for name, _n, _o in JOBS}
    for k in keys:
        out[job_of(k)].append(k)
    return out


def export(size: str, version: int | None = None) -> dict:
    """The version as a pipeline document. A value that is null (not written) is left out; the corpus job carries `fixed` for the list the
    version reads, so a version imported from specs says which list it reads, as it reads it."""
    v = S.resolve_version(size, version)
    vals = S.values(size, v)
    cat = R.Catalogue.load()
    keys = [p["key"] for p in cat.ordered() if p["key"] in vals and vals[p["key"]] is not None]
    by = jobs_of(keys)
    jobs: dict[str, Any] = {}
    for name, needs, _own in JOBS:
        if not by[name] and name not in ("vocabulary", "corpus"):
            continue
        job: dict[str, Any] = {}
        if needs:
            job["needs"] = [n for n in needs if by.get(n) or n in ("vocabulary", "corpus")]
        job["with"] = {k: vals[k] for k in by[name]}
        if name == "corpus":
            job["with"]["fixed"] = {"list": vals.get("data.recipe")}
        if name == "vocabulary":
            job = {"with": {"fixed": True}, "note": "not built yet: the corpus below is a fixed list"}
        jobs[name] = job
    return {"charter": size, "version": v, "jobs": jobs}


def to_yaml(doc: dict) -> str:
    import yaml

    return yaml.safe_dump(doc, sort_keys=False, width=120, allow_unicode=True)


def apply(size: str, doc: dict, *, made_by: str = "charter apply", note: str = "") -> dict:
    """Validate a pipeline document against the catalogue and write it as a new **draft** version from the version it names (or the current
    one): every `with:` key must be a parameter of its job, every value allowed, every component built for its backend. Nothing is signed and
    nothing is made current. Returns {version, changed}."""
    cat = R.Catalogue.load()
    if doc.get("charter") != size:
        raise ValueError(f"this document is for the {doc.get('charter')!r} charter, not the {size}")
    parent = int(doc["version"]) if doc.get("version") else S.resolve_version(size, None)
    S.version_row(size, parent)
    rows = {r["param"]: r for r in S.value_rows(size, parent)}
    new: dict[str, Any] = {}
    names = {n for n, _a, _b in JOBS}
    for jname, job in (doc.get("jobs") or {}).items():
        if jname not in names:
            raise ValueError(f"no job called {jname!r} (the jobs are {', '.join(sorted(names))})")
        for k, v in (job.get("with") or {}).items():
            if k == "fixed":
                # a charter that reads its corpus through `data.stages` carries no `data.recipe` at all (the 21m's
                # Australian version), so the row is read only where it exists (18 November)
                if jname == "corpus" and isinstance(v, dict):
                    current = (rows.get("data.recipe") or {}).get("value")
                    if v.get("list") not in (None, current) and "data.recipe" not in (job.get("with") or {}):
                        new["data.recipe"] = v["list"]
                continue
            if k not in cat.params:
                raise ValueError(f"job {jname}: {k!r} is not a parameter")
            if job_of(k) != jname:
                raise ValueError(f"job {jname}: {k} belongs to the {job_of(k)} job")
            new[k] = v
    changed = {k: v for k, v in new.items() if (k in rows and rows[k]["value"] != v) or (k not in rows and cat.applies(k, size))}
    unknown = [k for k in new if k not in rows and not cat.applies(k, size)]
    if unknown:
        raise ValueError(f"the {size} charter has no value to change for {', '.join(unknown)} (the parameter does not apply to the size)")
    values = {p: r["value"] for p, r in rows.items()}
    values.update(changed)
    problems = R.validate(cat, size, values)
    if problems:
        raise ValueError("; ".join(problems))
    out_rows = []
    for p, r in rows.items():
        row = {"param": p, "value": r["value"], "state": r["state"], "evidence_arm": r["evidence_arm"], "evidence_runs": list(r["evidence_runs"] or []),
               "signed_by": r["signed_by"], "signed_words": r["signed_words"], "signed_at": r["signed_at"], "note": r["note"]}
        if p in changed:
            row.update(value=changed[p], state="open", evidence_arm=None, evidence_runs=[], signed_by=None, signed_words=None, signed_at=None,
                       note="applied from a pipeline document")
        out_rows.append(row)
    for p in sorted(k for k in changed if k not in rows):
        out_rows.append({"param": p, "value": changed[p], "state": "open", "evidence_arm": None, "evidence_runs": [],
                         "signed_by": None, "signed_words": None, "signed_at": None, "note": "applied from a pipeline document"})
    if not changed:
        raise ValueError("nothing to apply: the document says what the version already says")
    n = S.make_version(size, rows=out_rows, parent=parent, made_by=made_by,
                       note=note or f"applied from a pipeline document: {', '.join(sorted(changed))}")
    return {"version": n, "changed": sorted(changed), "signed_values_changed": sorted(k for k in changed if k in rows and rows[k]["state"] == "signed")}
