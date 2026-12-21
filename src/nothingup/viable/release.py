"""The release view of a size (15 November; Justin: when we release models to Hugging Face "they're going to be
compared to the tests and intelligence indexes, so should this page reflect that").

The release table is the public frame, not the recipe frame: for the tests we can read it gives the best **honest**
reading and the best **rigged** reading (which is a lab demonstration and not publishable), the bar and where it comes
from, and how many voyages were read. The tests we cannot read are the frontend's catalogue (`lib/testCatalog.ts`)
with "not run" said plainly.

The recipe metrics — the Forgotten Tomes, the cards — are here too, marked internal: they choose the base, they are not
a claim about the field.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from nothingup.viable import store

# the public tests this harness can read, with the metric each is read on
PUBLIC = [
    dict(key="tomes", name="The Forgotten Tomes", group="knowledge", metric="eval/hole-cards-unseen/bpb_mean",
         better="lower", unit="bits a byte", internal=True,
         about="the held-out books the recipe is chosen on; not a public test"),
    dict(key="arc_easy", name="AI2 ARC-Easy", group="knowledge", metric="arc_easy/accuracy",
         better="higher", unit="questions right", internal=False, about="grade-school science, four choices"),
    dict(key="arc_challenge", name="AI2 ARC-Challenge", group="reasoning", metric="arc_challenge/accuracy",
         better="higher", unit="questions right", internal=False, about="the hard half of ARC"),
    dict(key="blimp", name="BLiMP", group="language", metric="blimp/accuracy",
         better="higher", unit="pairs right", internal=False, about="grammatical against ungrammatical pairs"),
    dict(key="ifeval", name="IFEval", group="instruction", metric="ifeval/prompt_strict",
         better="higher", unit="prompts right", internal=False, about="541 verifiable instructions, prompt-level strict"),
    dict(key="chaining", name="Chaining two facts", group="logic", metric="tricks/logic_test/gain",
         better="higher", unit="nats", internal=False, about="our logic deck's chaining gain; no public counterpart"),
]


def _arm_of(name: str, arms: list[dict]) -> dict | None:
    """The arm a run belongs to: its spec, or the spec and its seed."""
    for a in arms:
        spec = a.get("spec")
        if not spec:
            continue
        if name == spec:
            return a
        if name.startswith(spec + "-s") and name[len(spec) + 2:].isdigit():
            return a
    return None


def _spec_file(name: str) -> dict:
    """The voyage's own spec file, which keeps the `chartered` block a hired box's stored spec may have lost."""
    import yaml

    root = Path(__file__).resolve().parents[3]
    for ext in (".yaml", ".json"):
        p = root / "ships" / "specs" / "voyages" / f"{name}{ext}"
        if p.exists():
            try:
                return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001 - an unreadable spec falls back to the stored one
                return {}
    return {}


def _hull_cards(size: str, flagship: str | None) -> list[dict]:
    """The flagship's hull and its seed twin, as cards: shape, text, training (pre and post) and marks.

    25 November, Justin: "for /ships/400k/charters we need cards for each hull, text, training and marks ... the training
    tab can be folded into the charters tab." Only the flagship and its seed get a card (the chosen scope), and every
    figure is read from the voyage's own spec, its passport and its latest metric rows."""
    if not flagship:
        return []
    root = Path(__file__).resolve().parents[3]
    names = [flagship, f"{flagship}-s2"]
    mark_metrics = (
        ("books", "eval/hole-cards-unseen/bpb_mean"),
        ("tools", "eval/task-bpb/tools"),
        ("reasoning", "eval/task-bpb/reasoning"),
        ("mean", "eval/task-bpb/mean"),
    )
    run_rows = store.rows(
        "select distinct on (name) name, run_id from fleet.runs "
        "where name = any(:names) and status = 'finished' "
        "order by name, finished desc nulls last",
        names=names,
    )
    rid_by_name = {r["name"]: r["run_id"] for r in run_rows}
    rids = [rid_by_name[n] for n in names if n in rid_by_name]
    marks_by_rid: dict[str, dict[str, float]] = {}
    if rids:
        metric_names = [m for _, m in mark_metrics]
        for row in store.rows(
            "select run_id, name, value from fleet.metric_latest "
            "where run_id = any(:rids) and name = any(:mnames)",
            rids=rids,
            mnames=metric_names,
        ):
            marks_by_rid.setdefault(row["run_id"], {})[row["name"]] = row["value"]
    cards: list[dict] = []
    for name in names:
        rid = rid_by_name.get(name)
        if not rid:
            continue
        spec = _spec_file(name)
        if not spec:
            continue
        try:
            pas = json.loads((root / "data" / "passports" / f"{rid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pas = {}
        model = spec.get("model") or {}
        data = spec.get("data") or {}
        stages = data.get("stages") or []
        optim = spec.get("optim") or {}
        tr = pas.get("training") or {}
        plan = tr.get("plan") or {}
        pstages = tr.get("stages") or []
        raw_marks = marks_by_rid.get(rid) or {}
        marks = {label: raw_marks[metric] for label, metric in mark_metrics if metric in raw_marks}
        cards.append({
            "name": name,
            "run_id": rid,
            "seed": spec.get("seed"),
            "hull": {
                "layers": model.get("layers"), "width": model.get("width"), "heads": model.get("heads"),
                "head_dim": model.get("head_dim"), "context": model.get("context"), "mixer": model.get("mixer"),
                "feed_forward": model.get("feed_forward"), "norm": model.get("norm"),
                "positions": model.get("positions"), "params": (tr.get("params") or {}).get("total"),
            },
            "text": {
                "recipe": stages[0].get("recipe") if stages else None,
                "passes": stages[0].get("passes") if stages else None,
                "books": pstages[0].get("books") if pstages else None,
                "tokens": tr.get("tokens_seen"), "unique_tokens": plan.get("unique_tokens"),
                "corpus": (pas.get("corpus") or {}).get("version"), "opt_in": data.get("opt_in"),
            },
            "training": {
                "name": optim.get("name"), "lr": optim.get("lr"), "betas": optim.get("betas"),
                "weight_decay": optim.get("weight_decay"), "grad_clip": optim.get("grad_clip"),
                "precision": optim.get("precision"), "batch_tokens": optim.get("batch_tokens"),
                "warmup_steps": optim.get("warmup_steps"), "schedule": optim.get("schedule"),
                "min_lr_ratio": optim.get("min_lr_ratio"),
                "steps": plan.get("steps"), "tokens_total": plan.get("tokens_total"),
                "post": spec.get("post") or {},
            },
            "marks": marks,
        })
    return cards


def flagship_of(size: str) -> str | None:
    """The base name of the size's latest finished flagship run (`<size>@flagship-...`), or None.

    25 November, Justin: "make this tab only reflect the flagship 400k". The release is the flagship's claim, not the
    best of every arm ever sailed at the size: a retired arm's reading is not the ship we would publish."""
    rows = store.rows(
        "select name from fleet.runs where status = 'finished' and spec_preset = :s "
        "and name like :s || '@flagship-%' order by finished desc nulls last limit 1",
        s=size,
    )
    return re.sub(r"-s\d+$", "", rows[0]["name"]) if rows else None


def table(size: str) -> dict:
    """The size's best honest and rigged reading on each public test, with the bar and where it comes from.

    Where the size has a flagship, every reading is scoped to that flagship's run and its seeds: the tab reflects the
    ship that would be released, not the best number any arm ever produced (25 November)."""
    flagship = flagship_of(size)
    # the flagship's own version and recipe, so the tab's card describes the ship the table reads (25 November)
    fl = None
    if flagship:
        try:
            row = store.rows(
                "select run_id, spec_json, spec_chartered_version from fleet.runs "
                "where name = :n and status = 'finished' order by finished desc nulls last limit 1",
                n=flagship,
            )[0]
            spec = _spec_file(flagship) or json.loads(row.get("spec_json") or "{}")
            stages = (spec.get("data") or {}).get("stages") or []
            tok = spec.get("tokeniser") or {}
            fl = {
                "name": flagship,
                "run_id": row.get("run_id"),
                "version": row.get("spec_chartered_version") or (spec.get("chartered") or {}).get("version"),
                "tokeniser": " · ".join(str(x) for x in (tok.get("kind"), tok.get("vocab")) if x),
                "recipe": (stages[0].get("recipe") if stages else "") or "",
                "passes": (stages[0].get("passes") if stages else None),
                "opt_in": (spec.get("data") or {}).get("opt_in") or "",
            }
        except Exception:  # noqa: BLE001 - a flagship spec that will not parse leaves the card on the version's values
            fl = None
    arms = store.rows(
        "select v.key, v.name, v.spec, v.rigged, v.kind, v.version from fleet.charter_experiments v "
        "join fleet.charters c on c.key = v.charter where c.size = :s",
        s=size,
    )
    if fl is not None and fl.get("version") is None:  # the run did not record it: its arm's charter version is the answer
        a = _arm_of(fl["name"], arms)
        fl["version"] = a.get("version") if a else None
    bars = {r["metric"]: r for r in store.rows(
        "select metric, bar_model, bar_value, bar_basis from metasystem.s4_size_benchmarks where size = :s", s=size
    )}
    try:
        from nothingup.viable.charter_read import BLIMP_BENCH

        bars.setdefault(BLIMP_BENCH["metric"], dict(BLIMP_BENCH))
    except Exception:  # a size without the scorecard still gets its readings
        pass
    test_metric_names = [t["metric"] for t in PUBLIC]
    test_sql = (
        "select m.name as metric, m.value, r.name as run, r.run_id, r.status from fleet.metric_latest m "
        "join fleet.runs r on r.run_id = m.run_id "
        "where r.status = 'finished' and r.name not like '%-smoke' and r.name not like 'smoke-%' "
        "and r.spec_preset is not null "
        "and (r.spec_preset = :s or r.spec_preset like :s || '-%') and m.name = any(:names)"
    )
    test_params: dict = {"s": size, "names": test_metric_names}
    if flagship:
        test_sql += " and (r.name = :flag or r.name like :flag || '-s%')"
        test_params["flag"] = flagship
    rows_by_metric: dict[str, list[dict]] = {}
    for row in store.rows(test_sql, **test_params):
        m_name = row.get("metric")
        clean_row = {k: v for k, v in row.items() if k != "metric"}
        rows_by_metric.setdefault(m_name, []).append(clean_row)
    tests = []
    for t in PUBLIC:
        rows = rows_by_metric.get(t["metric"], [])
        honest, rigged = [], []
        for r in rows:
            a = _arm_of(r["run"], arms)
            # a rigged arm was fed the test's own items: its reading is a demonstration, never a release claim. The
            # books are internal, and a rigged arm that never read a book has no reading on them at all.
            (rigged if (a and a.get("rigged")) else honest).append(r)
        pick = min if t["better"] == "lower" else max
        best_h = pick(honest, key=lambda r: r["value"]) if honest else None
        best_r = pick(rigged, key=lambda r: r["value"]) if (rigged and not t.get("internal")) else None
        bar = bars.get(t["metric"]) or {}
        tests.append({
            **t,
            "honest": best_h,
            "rigged": best_r,
            "read_by": len(rows),
            "honest_by": len(honest),
            "bar_model": bar.get("bar_model"),
            "bar_value": bar.get("bar_value"),
            "bar_basis": bar.get("bar_basis") or "",
        })
    # the tool suite (25 November, Justin: "all we care about is tool calling ability ... our 21 tools and then the
    # industry standard tool tests"): the latest 21-tool arm's browser-tool deck, the only tool-call reading we have
    tools = {}
    arm = store.rows(
        "select run_id, name from fleet.runs where spec_preset = :s and name like '%21tools%' and status = 'finished' "
        "order by finished desc nulls last limit 1", s=size,
    )
    if arm:
        arm = arm[0]
        vals = {m["name"]: m["value"] for m in store.rows(
            "select name, value from fleet.metric_latest where run_id = :r "
            "and (name like 'browser_tools/%' or name = 'eval/task-bpb/tools')", r=arm["run_id"])}
        by_tool = {}
        for k, v in vals.items():
            if k.startswith("browser_tools/tool/") and k.endswith("/first_move"):
                by_tool[k[len("browser_tools/tool/"):-len("/first_move")]] = v
        tools = {
            "run": arm["name"], "items": vals.get("browser_tools/n"),
            "right": vals.get("browser_tools/right"), "first_move": vals.get("browser_tools/first_move"),
            "calls": vals.get("browser_tools/calls"), "calls_valid": vals.get("browser_tools/calls_valid"),
            "tools_bpb": vals.get("eval/task-bpb/tools"), "by_tool": by_tool,
        }

    # the safety reading (25 November, Justin: "the safety ratings also have to be in this tab"): the best 9m ratings
    # run, its seven levels and the ordinal error, beside the tool tests
    rating = None
    cand = store.rows(
        "select r.run_id, r.name, m.step, m.value from fleet.metric_latest m join fleet.runs r on r.run_id = m.run_id "
        "where r.spec_preset = :s and m.name = 'ratings/right' order by m.value desc limit 1", s=size,
    )
    if cand:
        c = cand[0]
        vals = {m["name"]: m["value"] for m in store.rows(
            "select name, value from fleet.metric_latest where run_id = :r and name like 'ratings/%'", r=c["run_id"])}
        rating = {
            "run": c["name"], "step": c["step"], "right": c["value"],
            "within_one": vals.get("ratings/within_one"), "ordinal_error": vals.get("ratings/ordinal_error"),
            "described": vals.get("ratings/described/right"), "passages": vals.get("ratings/passages/right"),
            "n": vals.get("ratings/n"),
            "levels": {lv: vals.get(f"ratings/level/{lv}/right") for lv in ("G", "PG", "M", "MA15+", "R18+", "X18+", "RC")},
        }

    # the size's live voyages (25 November): the latest two running or finished runs, with their newest bpb rows, so a
    # scoring page can show how a voyage at sea is doing before its passport exists
    bpb_metrics = (
        ("books", "eval/hole-cards-unseen/bpb_mean"),
        ("tools", "eval/task-bpb/tools"),
        ("reasoning", "eval/task-bpb/reasoning"),
        ("mean", "eval/task-bpb/mean"),
    )
    bpb_metric_names = [m for _, m in bpb_metrics]
    live_runs = store.rows(
        "select run_id, name, status, started from fleet.runs where spec_preset = :s "
        "and status in ('running', 'finished') order by (status = 'running') desc, started desc limit 2", s=size,
    )
    batch_rids = list(dict.fromkeys(
        [r["run_id"] for r in live_runs] + ([fl["run_id"]] if fl and fl.get("run_id") else [])
    ))
    latest_bpb: dict[str, dict[str, dict]] = {}
    if batch_rids:
        for row in store.rows(
            "select run_id, name, step, value from fleet.metric_latest "
            "where run_id = any(:rids) and name = any(:names)",
            rids=batch_rids,
            names=bpb_metric_names,
        ):
            latest_bpb.setdefault(row["run_id"], {})[row["name"]] = row
    live = []
    for r in live_runs:
        marks, step = {}, None
        rm = latest_bpb.get(r["run_id"]) or {}
        for label, metric in bpb_metrics:
            got = rm.get(metric)
            if got:
                marks[label] = got["value"]
                step = max(step or 0, int(got["step"]))
        live.append({"name": r["name"], "status": r["status"], "step": step, "marks": marks})

    # the bpb family (25 November): the only figure this size is scored on is the tools bpb; the books and the
    # reasoning bpb are recorded beside it for context, and the task mean is the sum of the three task groups
    bpb = {}
    if fl and fl.get("run_id"):
        fm = latest_bpb.get(fl["run_id"]) or {}
        for label, metric in bpb_metrics:
            got = fm.get(metric)
            if got:
                bpb[label] = got["value"]
    return {
        "size": size,
        "flagship": fl,
        "bpb": bpb or None,
        "live": live,
        "tools": tools or None,
        "ratings": rating,
        "hulls": _hull_cards(size, flagship),
        "tests": tests,
        "charters": store.rows("select key, name, metric, better from fleet.charters where size = :s order by ordinal", s=size),
    }
