"""The queue as a table: S2's plan of every voyage and step, each with its goal, its class and about when it sails
(moved out of thorp/dash/server.py, phase 3b of docs/reports/server-py-refactor-plan.md, 19 November 2026).

`plan()` reads the standing queue (`metasystem.s2_queue_lines`), what is at sea (the helm's seats, the coordinator's at-sea rows,
a lane's command, the spend log's hires) and the finished voyages' wall times, and answers what the queue page shows:
the voyage at sea, then every pending line in order, with a start time from a seat schedule of each lane. The dashboard
caches it (`api_queue`, ten seconds); the chat's queue tool asks it fresh.

Its reads are not swallowed (phase 4b): a read that fails raises, and a store that is down reaches the page as itself.
Inside it the queue's lines are read from the store directly, and the command log's times come from `thorp.run_times`.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from nothingup.kernel import paths
from nothingup.kernel.errors import NotFound
from nothingup.viable import ledger_read
from nothingup.viable.spec_detail import spec_detail

MAINTENANCE_RE = re.compile(r"restart_coordinator\.sh")

# The fleet's models by the charter's size key (frontend/src/data/ship-models.json's `sizes`): a voyage's hull is a
# ship of one model. A spec that names its model (`chartered.model`, the hull experiments do) is taken at its word.
MODEL_OF_SIZE = {
    "50m": "edith-cowan", "70m": "edith-cowan", "500m": "edith-cowan", "0.5b": "edith-cowan",
    "300k": "ned-kelly", "400k": "ned-kelly", "9m": "ned-kelly", "7m": "ned-kelly",
}
MODEL_NAMES = {"edith-cowan": "Edith Cowan", "ned-kelly": "Ned Kelly", "fred-emery": "Fred Emery"}

_PURSER_WORLD: dict = {}


def _model_of(spec: dict) -> str:
    """The model (ship class) a voyage belongs to: its charter's `model`, else the model that builds its size."""
    chartered = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
    key = str(chartered.get("model") or "").strip().lower()
    if key:
        return key
    size = str(chartered.get("size") or (spec.get("model") or {}).get("preset") or "").strip().lower()
    return MODEL_OF_SIZE.get(size, "")


def _base_of(spec: dict) -> str:
    """Which base a voyage continues: its charter's `base` ("base-a"/"base-b"), else A (the built base)."""
    chartered = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
    return "B" if str(chartered.get("base") or "").strip().lower().endswith("b") else "A"


def _is_experiment(spec: dict) -> bool:
    """Whether the line is an experiment on a hull (a screen or sweep) rather than a voyage of the charter itself."""
    chartered = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
    kind = str(chartered.get("kind") or "").strip().lower()
    return kind.endswith("experiment") or str(chartered.get("arm") or "").strip().lower().startswith("hull-exp")


def _stage_of(spec: dict, state: str, readings: dict | None = None, phase: str | None = None) -> dict:
    """What stage a voyage is on, for its row and its card: in port (queued), hiring, fitting out or training (at
    sea), docked; and, where the spec sets a curriculum (`phases`), which phase (its name and context) the training
    step falls in — the 2k -> 4k -> 8k three-stage template's `pretrain`, `midtrain_aims` and `long_context`."""
    phases = spec.get("phases") if isinstance(spec.get("phases"), list) else []
    rd = readings or {}
    opt = spec.get("optim") if isinstance(spec.get("optim"), dict) else {}
    step = rd.get("step")
    total = opt.get("steps") or (spec.get("schedule") or {}).get("total") or rd.get("total")
    frac = None
    try:
        if step is not None and total:
            frac = float(step) / float(total)
    except (TypeError, ValueError, ZeroDivisionError):
        frac = None
    cur = None
    for p in phases:
        if not isinstance(p, dict):
            continue
        until = p.get("until_frac")
        if until is None or frac is None or frac <= float(until):
            cur = p
            break
    phase_name = (str(cur.get("name") or "") or None) if cur else None
    ctx = cur.get("context") if cur else None
    if state in ("at sea", "running"):
        key = "fitting_out" if str(phase or "") == "fitting out" else "hiring" if str(phase or "") == "hiring" else "training"
        label = {"fitting_out": "fitting out", "hiring": "hiring"}.get(key, "training")
    elif state in ("finished", "docked"):
        key, label = "docked", "docked"
    elif state == "queued":
        key, label = "queued", "in port"
    else:
        key, label = "status", str(state or "")
    out: dict = {
        "key": key,
        "label": label,
        "phase": phase_name,
        "context": int(ctx) if isinstance(ctx, (int, float)) else None,
        "step": int(step) if isinstance(step, (int, float)) else None,
        "total": int(total) if isinstance(total, (int, float)) else None,
        "pct": round(100 * frac, 1) if frac is not None else None,
    }
    if phases:
        out["phases"] = [{"name": p.get("name"), "context": p.get("context"), "until_frac": p.get("until_frac")}
                         for p in phases if isinstance(p, dict)]  # fmt: skip
    return out


def _purser_world_cache():
    """The purser's world (the measured speed-ups, the prices), read at most every five minutes: the queue page
    asks it only to time a line that sails abroad."""
    import time as _t

    from nothingup.viable.s3_control import purser as _purser

    if not _PURSER_WORLD or _t.monotonic() - _PURSER_WORLD["at"] > 300:
        _PURSER_WORLD.update(world=_purser.world()[0], at=_t.monotonic())
    return _PURSER_WORLD["world"]


def plan() -> dict:
    """The queue as a table (Justin, 17:05: "view the queue so each voyage with its goal"): the voyage at
    sea, then every line pending in metasystem.s2_queue_lines in order, each voyage with its goal (its spec's question),
    its expedition, class and seed, and about when it sails (each queued voyage before it at its class's
    mean wall time over finished voyages); a `cmd:` line is a step between voyages, except S4's scheduled
    intelligence audit, which is its own item type (`kind: "intelligence"`, 12 November)."""
    import yaml

    from nothingup.viable import expedition_goals, fleet

    root = paths.ROUTER
    all_runs = ledger_read.runs_rows()
    status = {r["name"]: r["status"] for r in all_runs}
    from nothingup.viable.run_times import RunTimes

    times = RunTimes(all_runs)
    # "at sea" means the voyage holds a helm seat now: a run killed with a signal never writes a finish, so
    # the ledger can say running for a voyage that stopped hours ago (9 November, the queue page showing
    # killed 9m arms as at sea). The seats are the authority, the ledger the record. Read every helm slot,
    # not the lane's seat count: the manual survivors can sit in slot 3 while a two-seat lane reads 1-2,
    # and the release then disappeared from this page (10 November).
    from nothingup.viable import liberty_machine

    seats = {h.get("name") for h in liberty_machine.helms(8)}
    # One row a voyage, not one a run: a name that was launched, failed and relaunched has several ledger
    # rows still marked running (10 November: the fulldeck showed twice on the queue page), and the seat is
    # keyed by name, so every stale row on a live name passed the filter.
    def _fresh(r: dict) -> bool:
        """A running row with no helm but a live run log: a manually started voyage (or one the
        coordinator adopted before a restart) is still at sea, and the page should show it."""
        p = paths.data_dir() / "runs" / f"{r['run_id']}.log"
        try:
            return p.exists() and time.time() - p.stat().st_mtime < 900
        except OSError:
            return False

    # a voyage on a hired GPU holds no seat on this Mac's helm, and its ledger row says whatever its last sailing
    # said until the box's first rows come home (12 November: the bridge training on a 4090 was missing from this
    # page, its row still "failed: UnicodeDecodeError" from the attempt before). The coordinator's at-sea record
    # is the authority for a charter lane.
    from nothingup.viable.s2_coordination import queue_store as _qs0

    charter_sea = {x["name"]: x for x in _qs0.at_sea() if x.get("name") and (x.get("lane") or "mac") != "mac"}
    # A voyage under `thorp charter attach` is outside the coordinator's at-sea rows (it was launched by a charter
    # that died, or by an earlier attach). The spend log knows its hire; without it the page showed the bridge as
    # its old failed attempt while it was training on a 4090 (12 November). Add those live hires here.
    from nothingup.viable.s3_control import charter as _s3live

    for h in _s3live.out_now():
        nm = h.get("name")
        if not nm or nm in charter_sea:
            continue
        try:
            started = datetime.fromtimestamp(float(h.get("started")), UTC).isoformat()
        except (TypeError, ValueError):
            started = None
        charter_sea[nm] = {"name": nm, "run_id": h.get("run_id"), "started": started,
                           "lane": "vast", "instance": h.get("instance")}  # fmt: skip
    newest: dict[str, dict] = {}
    for r in all_runs:
        if r["name"] in charter_sea:
            cur = newest.get(r["name"])
            if cur is None or str(r.get("started") or "") > str(cur.get("started") or ""):
                newest[r["name"]] = r
            continue
        # an empty helm means nothing is at sea, not every stale `running` row: when the queue is down the
        # seat set is empty, and `(seats and ...)` used to be False, so the killed 9m arms came back
        # (10 November). A helm that cannot be read is no longer a reason to show the ledger's `running` rows:
        # the plan is never computed on a box, so the store being down is said (phase 4b). A live run log
        # rescues a manual voyage the coordinator did not launch (11 November: the release-pins).
        if r["status"] != "running":
            continue
        if r["name"] not in seats and not _fresh(r):
            continue
        cur = newest.get(r["name"])
        if cur is None or str(r.get("started") or "") > str(cur.get("started") or ""):
            newest[r["name"]] = r
    for name, x in charter_sea.items():  # a first sailing abroad: nothing in the ledger yet
        if name not in newest:
            newest[name] = {"name": name, "ship": "", "started": x.get("started"), "run_id": x.get("run_id"),
                            "spec_json": None, "status": "running"}  # fmt: skip
    sea = list(newest.values())
    # what each hire abroad is doing: its hire's start and quote, and whether it has reached the sea yet
    hire_of: dict[str, dict] = {}
    if charter_sea:
        from nothingup.viable.s3_control import charter as _s3

        log_ = _s3.log()
        for h in _s3.out_now(log_):
            nm = h.get("name")
            if nm in charter_sea:
                sailed = any(e["event"] == "at sea" and e.get("instance") == h["instance"] for e in log_)
                hire_of[nm] = {**h, "phase": "training" if sailed else "fitting out"}

    fitout_names: dict[str, str | None] = {}

    def fitout_of_voyage(name: str, spec: dict) -> dict | None:
        """The named fitout a voyage is a variation of (its spec's `fitout`, S5 policy 'fitout'), with its
        stage: from a fitout run's name (`-pre-`, `-post<i>-`), else post-training when it is seeded from
        another voyage. `named: false` when the spec names none (the gate will refuse it)."""
        f = spec.get("fitout") if isinstance(spec.get("fitout"), dict) else None
        if not f or not f.get("key"):
            return {"key": None, "name": None, "variation": None, "stage": None, "named": False}
        key = f["key"]
        if key not in fitout_names:
            fitout_names[key] = fleet.named_fitout(key)
        stage = re.search(r"-(pre|post\d+)-s\d+$", name)
        st = stage.group(1) if stage else None
        return {
            "key": key,
            "name": fitout_names[key] or key,
            "variation": f.get("variation"),
            "stage": "pretraining"
            if st == "pre"
            else f"post-training {st[4:]}"
            if st
            else "post-training"
            if spec.get("seeded_from") or spec.get("transplant")
            else "pretraining",
            "named": fitout_names[key] is not None,
        }

    def one_sentence(text) -> str:
        """What the voyage is doing, in one sentence: the experiment's first sentence, else the question's,
        else the ship's own description (a base charter has no experiment)."""
        t = " ".join(str(text or "").split())
        if not t:
            return ""
        m = re.match(r"(.+?[.!?])(?:\s|$)", t)
        out = m.group(1) if m else t[:180] + ("…" if len(t) > 180 else "")
        if out:
            out = out[0].upper() + out[1:]
            if not re.search(r"[.!?…]$", out):
                out += "."
        return out

    charter_labels: dict[tuple[str, int], str] = {}

    def charter_label(size, version) -> str:
        """The charter version's own name (the label on its row), or '' when it has none."""
        if not size or version is None:
            return ""
        key = (str(size), int(version))
        if key not in charter_labels:
            from nothingup.viable import charter_store

            try:
                charter_labels[key] = str(charter_store.version_row(str(size), int(version)).get("label") or "")
            except NotFound:  # a spec names a version the store does not hold: the version still shows, with no name
                charter_labels[key] = ""
        return charter_labels[key]

    def row(name, ship, spec, state, n):
        m = spec.get("model") or {}
        ex = fleet.expedition_of_label(name, ship)
        fit = fitout_of_voyage(name, spec)
        chartered = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
        doing = one_sentence(spec.get("experiment") or spec.get("question"))
        if not doing or doing.lower() in ("not known.", "not known"):
            doing = one_sentence(spec.get("ship"))
        return {
            "n": n,
            "kind": "voyage",
            "name": name,
            "ship": ship or "",
            "goal": spec.get("question") or spec.get("experiment") or "",
            "experiment": spec.get("experiment") or "",
            "doing": doing,
            "fitout": fit,
            "charter": {
                "size": chartered.get("size"),
                "version": chartered.get("version"),
                "version_name": charter_label(chartered.get("size"), chartered.get("version")),
                "arm": chartered.get("arm"),
                "seed": chartered.get("seed"),
            },
            "arm": {
                "key": chartered.get("arm"),
                "name": (fit or {}).get("variation") or chartered.get("arm"),
                "stage": (fit or {}).get("stage"),
                "fitout": (fit or {}).get("name"),
            },
            "sop": spec.get("sop"),  # the standard the voyage is built to (9 November: the fitout is retired)
            "model": _model_of(spec) or None,
            "model_name": MODEL_NAMES.get(_model_of(spec)) or None,
            "base": _base_of(spec),
            "is_experiment": _is_experiment(spec),
            "expedition": ex,
            "expedition_name": fleet.EXPEDITIONS[ex].name if ex in fleet.EXPEDITIONS else None,
            "preset": m.get("preset"),
            "seed": spec.get("seed"),
            "status": state,
        }

    import time as _time

    from nothingup.viable.s2_coordination import lanes as lane_mod

    now = _time.time()

    two = set(lane_mod.TWO_AT_ONCE)
    # A lane's seat state: {end, kind}. On the Mac two 300k lines may share the GPU; a 1m or 9m takes
    # the whole lane, which is the coordinator's capacity rule. This is a schedule, not a sum of means.
    seat = {lane: [{"end": now, "kind": None} for _ in range(lane_mod.slots_of(lane))] for lane in lane_mod.LANES}

    def _started_min(started: str | None) -> float | None:
        """Minutes since a voyage started, from its ISO time. A naive time is the coordinator's own writing,
        so it reads in this machine's zone (24 November, the audit: it was read as UTC, and in Brisbane every
        elapsed was understated by ten hours - `left_min` overstated by up to 600 minutes and every line behind
        the voyage shown starting ~10 h late). An aware time (the ledger's, the spend log's) reads as itself."""
        if not started:
            return None
        try:
            d = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
        except ValueError:
            return None
        if d.tzinfo is None:
            d = d.replace(tzinfo=datetime.now().astimezone().tzinfo)
        return max(0.0, (datetime.now(UTC) - d).total_seconds() / 60)

    # the goal of each line at sea, carried from its queued row (metasystem.s2_at_sea.goal_id, 12 November). A line that
    # sails leaves metasystem.s2_queue_lines, so the queued lines alone gave every row at sea no goal.
    from nothingup.viable.s2_coordination import queue_store as _qs

    _sea_rows = _qs.at_sea()
    sea_goal_by_name = {r["name"]: r.get("goal_id") for r in _sea_rows if r.get("name") and r.get("goal_id")}
    sea_goal_by_text = {r["text"]: r.get("goal_id") for r in _sea_rows if r.get("goal_id")}
    sea_lane_by_name = {r["name"]: r.get("lane") or "mac" for r in _sea_rows if r.get("name")}
    sea_lane_by_name.update({k: v.get("lane") or "vast" for k, v in charter_sea.items() if v.get("name")})

    rows = []
    for run in sea:
        name, ship, started = run["name"], run["ship"], run["started"]
        try:
            spec = json.loads(run["spec_json"] or "{}")
        except ValueError:
            spec = {}
        from nothingup.viable.s2_coordination import specs as spec_io

        f = spec_io.find_spec_by_name(name, root / "specs")
        if not spec.get("question"):  # the ledger's copy may not keep it; fleet.run_specs or the spec file does
            spec = {**spec, **(spec_io.find_spec_dict(name, root / "specs") or {})}
        spec_path = None
        if f:
            try:
                spec_path = f.relative_to(root / "specs").with_suffix("").as_posix()
            except ValueError:
                spec_path = None
        r = {**row(name, ship, spec, "at sea", None), "started": started, "run_id": run["run_id"],
             "spec": spec_path, "detail": spec_detail(spec, run)}
        r["goal_id"] = sea_goal_by_name.get(name)
        r["lane"] = sea_lane_by_name.get(name) or ("vast" if (spec.get("model") or {}).get("backend") == "torch" else "mac")
        if not r["goal_id"] and spec_path:  # a voyage sailed outside the queue: its spec's own `goal:`
            with contextlib.suppress(yaml.YAMLError):  # a spec file that does not parse names no goal
                r["goal_id"] = expedition_goals.goal_of_spec(spec_path)
        est, source = times.estimate(name, spec)
        h = hire_of.get(name)
        if name in charter_sea:
            # abroad: timed from the hire, against its quote, not this Mac's time for the voyage
            started = (datetime.fromtimestamp(float(h["started"]), UTC).isoformat() if h and h.get("started")
                       else charter_sea[name].get("started"))  # fmt: skip
            r["started"] = started
            quote_min = None
            if h and h.get("quote_hours"):
                est, source = float(h["quote_hours"]) * 60, f"the hire's quote, on an {h.get('gpu')}"
                quote_min = est
            paced = False
            # once the ship has trained a while, its own pace beats the quote (13 November: the 50m's quote was
            # 5 h on an RTX 5090 and its pace was 19 h; the lane said "clear 11:10" at 7%)
            rd = (r["detail"] or {}).get("readings") or {}
            total = ((r["detail"] or {}).get("schedule") or {}).get("total")
            trained = _started_min(rd.get("started"))
            if rd.get("step") and total and trained and trained >= 10 and rd["step"] >= 50:
                lead = max(0.0, (_started_min(started) or 0.0) - trained)  # hire to first step: provisioning
                est = lead + trained * float(total) / float(rd["step"])
                source = f"its pace so far: step {int(rd['step']):,} of {int(total):,} in {trained:.0f} min"
                paced = True
            # what the hire costs (13 November, Justin: the queue page should say what a ship abroad costs): the
            # hire's dollars an hour, what it has run up since the hire, and what it will have at its finish
            dph = (h or {}).get("dph")
            hired_min = _started_min(started)
            spent = round(float(dph) * hired_min / 60, 2) if dph and hired_min is not None else None
            projected = round(float(dph) * est / 60, 2) if dph and est is not None else None
            r["abroad"] = {"gpu": (h or {}).get("gpu"), "phase": (h or {}).get("phase") or "hiring",
                           "dph": dph, "instance": (h or {}).get("instance"), "quote_min": quote_min, "paced": paced,
                           "spent": spent, "projected": projected,
                           "quote_cost": (h or {}).get("quote")}  # fmt: skip
        # what stage the voyage is on (1 December, Justin: the queue should say the stage): hiring, fitting out or
        # training on a hired box, and which phase of the spec's curriculum the step falls in (2k -> 4k -> 8k)
        r["stage"] = _stage_of(spec, "at sea", (r.get("detail") or {}).get("readings") or {},
                               (r.get("abroad") or {}).get("phase"))  # fmt: skip
        r["est_min"], r["est_source"] = est, source
        rows.append(r)
        if est is not None:
            gone = _started_min(started)
            left = max(0.0, est - (gone or 0.0))
            preset = r.get("preset")
            r["left_min"] = round(left)
            lane_seats = seat.get(r["lane"]) or seat["mac"]
            if preset in two and r["lane"] == "mac":
                s = min(lane_seats, key=lambda x: x["end"])
                s["end"], s["kind"] = now + left, preset
            else:
                for s in lane_seats:
                    s["end"], s["kind"] = now + left, "other"
    lines = _qs.pending_texts()
    # the goal a line serves, so the page can say what each row is for (metasystem.s2_queue_lines.goal_id, and for a
    # command at sea, metasystem.s2_at_sea.goal_id)
    line_goals = {**sea_goal_by_text, **{r["text"]: r.get("goal_id") for r in _qs.lines()}}

    run_names = {r["run_id"]: r["name"] for r in all_runs}

    def _bare(cmd: str) -> str:
        """The command as it runs: no `[timeout=..]` prefix, no `# estimate ..` comment."""
        cmd = re.sub(r"^\[timeout=[^\]]*\]\s*", "", cmd.strip())
        return cmd.split(" #", 1)[0].strip()

    def _run_of(prefix: str) -> str | None:
        hits = [n for rid, n in run_names.items() if str(rid).startswith(prefix)]
        return hits[0] if hits else None

    def _cmd_label(cmd: str) -> tuple[str, str]:
        """A step's words, not its command line: an investigation says which investigation, and any other
        step says which script or module it runs (11 November: rows 3 and 4 read `PYTHONPATH=backend`); an
        evaluation names the ship and what reads it, a scorer the model it scores (12 November: four IFEval
        readings were each called `thorp`). S4's scheduled intelligence audit is its own item type, named as
        itself (12 November)."""
        cmd = _bare(cmd)
        if lane_mod.is_intelligence(cmd):
            return "the intelligence audit", "intelligence"
        if MAINTENANCE_RE.search(cmd):
            return "restart the coordinator", "upkeep"
        m = re.search(r"-m\s+thorp\s+eval\s+(\S+)(?:.*--evaluators\s+(\S+))?", cmd)
        if m:
            ship = _run_of(m.group(1)) or m.group(1)
            what = (m.group(2) or "its evaluators").replace("ifeval", "IFEval")
            return f"{what}: {ship}", "reading"
        m = re.search(r"scripts/(score_\w+)\.py\s+(\S+)", cmd)
        if m:
            test = {"score_ifeval": "IFEval", "score_arc": "ARC-AGI-2", "score_arc_ai2": "AI2 ARC"}.get(m.group(1), m.group(1))
            return f"{test}: {m.group(2).split('/')[-1]}", "reading"
        m = re.search(r"-m\s+thorp\.(?:app\.)?investigate\s+run\s+(\S+)", cmd)  # app.: since 5ff05899
        if m:
            name = m.group(1)
            f = root / "specs" / "investigations" / f"{name}.yaml"
            try:
                spec = yaml.safe_load(f.read_text()) or {}
            except (OSError, ValueError):
                spec = {}
            return (spec.get("ship") or spec.get("name") or name), "investigation"
        m = re.search(r"-m\s+([\w.]+)(?:\s+([a-z][\w.-]*))?", cmd)
        if m:
            # the module, and the subcommand it runs when one follows (`thorp ifeval`, `thorp eval`), so a step
            # is not one word of Python (15 November, the queue audit: two rows read "thorp")
            sub = m.group(2) if m.group(2) and not m.group(2).endswith((".py", ".sh")) else ""
            return " ".join(x for x in (m.group(1), sub) if x), "step"
        words = cmd.split()
        scripts = [w for w in words if w.endswith((".py", ".sh"))]
        if scripts:
            return Path(scripts[0]).name, "step"
        return (words[-1] if words else cmd), "step"

    # A step's length (12 November, Justin: "when scheduling tasks like investigations they should also have an
    # estimated length so the queue is accurate"). An investigation: its last finished run, else its spec's
    # `estimate:`, else its deadline as an upper bound (thorp.investigate.estimate). Any other command: how
    # long it took the last time the queue ran it (data/runs/queue.out). Until then a step took no time at
    # all here, so every line behind the 8-hour Qwen reading was shown starting at once.
    from nothingup.viable import investigate as _inv
    from nothingup.viable.run_times import _step_minutes

    try:
        last_steps = _step_minutes()
    except OSError:  # no queue log: no command has a time of its own yet
        last_steps = {}

    def _cmd_estimate(line: str) -> tuple[float | None, str, bool]:
        """Every step has a time (12 November, Justin: "I'd like to have every item in the queue have an
        estimated time"): an investigation's own (its last run, its spec's estimate, its deadline); else how
        long the line took the last time it ran; else the estimate the line carries (`# estimate 30m`); else
        its deadline (`cmd:[timeout=2h]`) as an upper bound; the coordinator's restart takes a couple of minutes."""
        spec_ = _inv.of_line(line)
        if spec_ is not None:
            try:
                return _inv.estimate(spec_)
            except ValueError:
                return None, "no time", False
        last = last_steps.get(line.strip())
        if last is not None:
            return float(last), "its last run", False
        m = re.search(r"#\s*estimate\s+(\d+\s*[smh]?)\s*$", line)
        if m:
            return _inv.seconds(m.group(1)) / 60, "its line's estimate", False
        if MAINTENANCE_RE.search(line):
            return 2.0, "a restart", False
        m = re.search(r"^cmd:\s*\[timeout=(\d+[smh]?)\]", line.strip())
        if m:
            return _inv.seconds(m.group(1)) / 60, "its deadline (an upper bound)", True
        return None, "no time", False

    def _deadline(line: str, spec_: dict | None) -> str | None:
        m = re.search(r"^cmd:\s*\[timeout=(\d+[smh]?)\]", line.strip())
        return m.group(1) if m else (str(spec_.get("timeout")) if spec_ and spec_.get("timeout") else None)

    def _step_detail(line: str) -> dict:
        """What a step is, for its card (12 November, Justin: "investigations need to have a modal similar to
        voyages and same thing for these items"): an investigation's spec, an evaluation's ship, a scorer's model."""
        cmd = _bare(line[4:])
        inv = _inv.of_line(line)
        out: dict = {"command": cmd, "deadline": _deadline(line, inv)}
        if lane_mod.is_intelligence(line):
            every = lane_mod.audit_every()
            out["intelligence"] = {
                "system": "S4",
                "title": "the queue's intelligence audit",
                "every": every,
                "what": "A turn of the queue's planning cycle with the judge: S3*'s audit, S4's measurements, "
                        "S5's envelope, S3's plan, and the judge's reading of every fit-out that died and has not "
                        "been read. S2 queues it at the top of the queue; it takes the Mac to itself.",
            }
        if inv is not None:
            stand = _inv.standing(str(inv.get("name")))
            out["investigation"] = {
                "name": inv.get("name"), "ship": inv.get("ship"), "question": inv.get("question"),
                "subject": inv.get("subject"), "expedition": inv.get("expedition"),
                "run": " ".join(str(x) for x in inv.get("run") or []), "readings": list(inv.get("readings") or []),
                "estimate": inv.get("estimate"), "timeout": inv.get("timeout"),
                "last": {k: stand.get(k) for k in ("status", "wall_minutes", "finished", "started") if stand.get(k) is not None},
            }
        m = re.search(r"-m\s+thorp\s+eval\s+(\S+)(?:.*--evaluators\s+(\S+))?", cmd)
        if m:
            env = dict(re.findall(r"(NOTHINGUP_\w+)=(\S+)", cmd))
            out["reading"] = {"of": "our ship", "run_id": m.group(1), "ship": _run_of(m.group(1)),
                              "evaluators": m.group(2), "settings": env}
        m = re.search(r"scripts/(score_\w+)\.py\s+(\S+)(.*)$", cmd)
        if m:
            out["reading"] = {"of": "an outside model", "script": f"backend/scripts/{m.group(1)}.py",
                              "model": m.group(2), "options": m.group(3).strip()}
        return out

    def _since_min(since) -> float | None:
        """Minutes since a lane's `since` (this Mac's local time, as metasystem.s2_lanes writes it)."""
        try:
            return max(0.0, (now - datetime.fromisoformat(str(since)).timestamp()) / 60)
        except (TypeError, ValueError):
            return None

    # a command at sea holds the lane's seat too: the ledger has no run for it, so it is read from the lane's
    # own row (metasystem.s2_lanes), and what it has left is its estimate less the time it has been out
    lane_now = lane_mod.state()
    for lane, out_ in (lane_now or {}).items():
        line = str((out_ or {}).get("line") or "")
        if not line.startswith("cmd:") or lane not in seat:
            continue
        est, source, is_max = _cmd_estimate(line)
        label, what = _cmd_label(line[4:].strip())
        kind = "intelligence" if lane_mod.is_intelligence(line) else "step"
        gone = _since_min(out_.get("since"))
        left = max(0.0, est - (gone or 0.0)) if est is not None else None
        rows.insert(0, {"n": None, "kind": kind, "name": label, "what": what, "cmd": _bare(line[4:]),
                        "detail": _step_detail(line), "line": line,
                        "goal_id": line_goals.get(line), "status": "at sea", "lane": lane,
                        "started": out_.get("since"), "est_min": est, "est_source": source, "est_is_max": is_max,
                        "elapsed_min": round(gone) if gone is not None else None,
                        "left_min": round(left) if left is not None else None})
        for s in seat[lane]:
            s["end"], s["kind"] = now + (left or 0.0), "other"

    from nothingup.viable.s3_control import purser as _purser

    purser_mode = _purser.mode()
    kept = _purser.latest()
    unknown = {lane: False for lane in lane_mod.LANES}  # a voyage ahead with no time yet
    for lane, out_ in (lane_now or {}).items():  # a command at sea with no time of its own: all behind it is ≥
        if str((out_ or {}).get("line") or "").startswith("cmd:") and lane in unknown:
            unknown[lane] = unknown[lane] or _cmd_estimate(str(out_["line"]))[0] is None
    without_a_time = 0
    for i, ln in enumerate(lines, 1):
        if ln.startswith("cmd:"):
            cmd = ln[4:].strip()
            label, what = _cmd_label(cmd)
            est, source, is_max = _cmd_estimate(ln)
            kind = "intelligence" if lane_mod.is_intelligence(ln) else "step"
            r = {"n": i, "kind": kind, "name": label, "what": what, "cmd": _bare(cmd), "line": ln,
                 "detail": _step_detail(ln), "goal_id": line_goals.get(ln), "status": "queued", "lane": "mac",
                 "est_min": est, "est_source": source, "est_is_max": is_max}
            if est is None:
                # a step with no time: it still holds the lane, so every line behind it starts no sooner
                without_a_time += 1
                r["starts_in_min"] = None
                r["at_least"] = unknown["mac"]
                unknown["mac"] = True
            else:
                seats = seat["mac"]  # a command takes the whole lane, as the coordinator gives it
                start = max(now, max(s["end"] for s in seats))
                for s in seats:
                    s["end"], s["kind"] = start + est, "other"
                r["starts_in_min"] = round(start - now)
                r["at_least"] = unknown["mac"]
            rows.append(r)
            continue
        from nothingup.viable.s2_coordination import specs as spec_io

        body = ln.strip()[len(lane_mod.FILL) :].strip() if ln.strip().startswith(lane_mod.FILL) else ln  # `fill: <line>`
        lane, payload = lane_mod.split_lane(body)
        spec = spec_io.load_spec(payload, root / "specs") or {}
        name = spec.get("name") or Path(payload).name
        if lane == "mac" and not lane_mod.pinned(ln) and (spec.get("model") or {}).get("backend") == "torch":
            lane = "vast"  # a voyage written for CUDA sails on a hired GPU (lanes.parse)
        call = kept.get(ln) or {}
        routed = purser_mode == "routing" and call.get("waters") == "foreign" and call.get("applied") and lane == "mac"
        if routed:
            lane = "vast"
        r = row(name, spec.get("ship"), spec, status.get(name) or "queued", i)
        if r["status"] == "running":
            r["status"] = "at sea"
        r["spec"] = ln
        r["lane"] = lane
        r["goal_id"] = line_goals.get(ln)
        r["missing"] = not spec
        r["detail"] = spec_detail(spec)
        r["stage"] = _stage_of(spec, r["status"] or "queued", (r.get("detail") or {}).get("readings") or {}, None)
        est, source = times.estimate(name, spec)
        if routed and call.get("foreign_min"):
            est, source = float(call["foreign_min"]), "the purser's estimate abroad"
        elif lane == "vast" and est is not None:
            # abroad: its time here over the class's measured lead
            w_ = _purser_world_cache()
            sp = max((v for (g, pr), v in w_.speedups.items() if pr == r.get("preset")), default=None)
            if sp:
                est, source = est / sp + 60 * _purser._setup_hours(), f"abroad at {sp:.1f}x this Mac"
        r["est_min"], r["est_source"] = est, source
        if est is None:
            without_a_time += 1
            r["starts_in_min"] = None
            r["at_least"] = unknown[lane]
            unknown[lane] = True
            rows.append(r)
            continue
        seats = seat.get(lane) or seat["mac"]
        if r["preset"] in two and lane == "mac":
            # only 300k shares a lane with another 300k; a 1m/9m or an unknown line ahead holds it
            if any(s["kind"] not in (None, *two) for s in seats):
                start = max(now, max(s["end"] for s in seats))
                for s in seats:
                    s["end"], s["kind"] = start, None
            s = min(seats, key=lambda x: x["end"])
            start = max(now, s["end"])
            s["end"], s["kind"] = start + est, r["preset"]
        else:
            start = max(now, max(s["end"] for s in seats))
            for s in seats:
                s["end"], s["kind"] = start + est, "other"
        r["starts_in_min"] = round(start - now)
        r["at_least"] = unknown[lane]
        rows.append(r)
    # each line's goal in words, for its card (12 November): what it serves and in which expedition
    from nothingup.viable import expedition_goals as _eg

    words = {g["goal_id"]: {"id": g["goal_id"], "text": g["text"], "status": g["status"], "expedition": g["expedition_key"],
                            "expedition_name": g["name"]} for g in _eg.read()}
    for r in rows:
        if r.get("goal_id") in words:
            r["serves"] = words[r["goal_id"]]
    # the purser's latest call on each queued line, as the coordinator kept it (metasystem.s3_allocations, 12 November):
    # its waters, the class abroad, both homecomings, the cost and the reason in words
    for r in rows:
        k = kept.get(r.get("line") or (r.get("spec") if r.get("kind") == "voyage" else None) or "")
        if k and r.get("status") == "queued":
            r["purser"] = {key: k.get(key) for key in ("waters", "gpu", "local_home_min", "foreign_home_min",
                                                       "foreign_min", "cost", "reason", "mode", "applied")}  # fmt: skip
            r["purser"]["at"] = k["at"].isoformat() if k.get("at") else None
    end = max((s["end"] for v in seat.values() for s in v), default=now)
    # the lanes, for the queue's swimlanes (12 November, Justin: "in the queue I'd be expecting to see the lane")
    lanes_out = []
    defs = lane_mod.lane_defs()
    key_ok = lane_mod.has_key()
    for k, d in defs.items():
        lanes_out.append({"lane": k, "kind": d.kind, "seats": lane_mod.slots_of(k), "enabled": bool(d.enabled),
                          "note": d.note, "can_hire": bool(d.kind != "charter" or key_ok)})  # fmt: skip
    # the queued lines the purser calls foreign now, not every line it ever called foreign (12 November: the page
    # said 28 where 2 were queued abroad)
    foreign = [r for r in rows if (r.get("purser") or {}).get("waters") == "foreign"]
    from nothingup.viable.s5_policy import charter as _s5

    abroad = list(_s5.terms().get("foreign_expeditions") or [])
    return {"rows": rows, "hours_left": round((end - now) / 60, 1), "without_a_time": without_a_time,
            "purser": {"mode": purser_mode, "foreign_expeditions": abroad, "called_foreign": len(foreign)},
            "lanes": lanes_out}

