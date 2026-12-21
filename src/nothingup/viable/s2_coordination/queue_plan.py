"""The queue as a table: S2's plan of every voyage and step, each with its goal, its class and about when it sails
(moved out of thorp/dash/server.py, phase 3b of docs/reports/server-py-refactor-plan.md, 19 November 2026;
factored into explicit pipeline stages in Phase 6A).

Pipeline stages:
  1. `collect_at_sea_voyages`: gather voyages & commands currently at sea (helm seats, coordinator rows, live hires).
  2. `resolve_queued_lines`: resolve pending queue lines into structured voyage/step/intelligence item dicts.
  3. `estimate_sailing_schedule`: assign remaining/start minutes against each lane's seat calendar.
  4. `format_queue_table`: attach purser calls & lane metadata and return the dashboard/API payload.

`plan()` orchestrates those four stages with identical return payload and error propagation (phase 4b).
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nothingup.kernel import paths
from nothingup.kernel.errors import NotFound
from nothingup.viable import ledger_read
from nothingup.viable.spec_detail import spec_detail

MAINTENANCE_RE = re.compile(r"restart_coordinator\.sh")

# The fleet's models by the charter's size key (frontend/src/data/ship-models.json's `sizes`): a voyage's hull is a
# ship of one model. A spec that names its model (`chartered.model`, the hull experiments do) is taken at its word.
MODEL_OF_SIZE = {
    "100m": "ned-kelly", "300k": "ned-kelly", "400k": "ned-kelly", "9m": "ned-kelly", "7m": "ned-kelly",
    "500m": "fred-emery", "0.5b": "fred-emery",
}
MODEL_NAMES = {"ned-kelly": "Ned Kelly", "fred-emery": "Fred Emery"}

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
    from nothingup.viable.s3_control import purser as _purser

    if not _PURSER_WORLD or time.monotonic() - _PURSER_WORLD["at"] > 300:
        _PURSER_WORLD.update(world=_purser.world()[0], at=time.monotonic())
    return _PURSER_WORLD["world"]


def _started_min(started: str | None) -> float | None:
    """Minutes since a voyage started, from its ISO time. Naive times read in this machine's zone."""
    if not started:
        return None
    try:
        d = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return max(0.0, (datetime.now(UTC) - d).total_seconds() / 60)


def _since_min(since: Any, now: float) -> float | None:
    """Minutes since a lane's `since` (this Mac's local time, as metasystem.s2_lanes writes it)."""
    try:
        return max(0.0, (now - datetime.fromisoformat(str(since)).timestamp()) / 60)
    except (TypeError, ValueError):
        return None


def _one_sentence(text: Any) -> str:
    """What the voyage is doing, in one sentence."""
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


def _bare_cmd(cmd: str) -> str:
    """The command as it runs: no `[timeout=..]` prefix, no `# estimate ..` comment."""
    cmd = re.sub(r"^\[timeout=[^\]]*\]\s*", "", cmd.strip())
    return cmd.split(" #", 1)[0].strip()


def _deadline_of(line: str, spec_: dict | None) -> str | None:
    m = re.search(r"^cmd:\s*\[timeout=(\d+[smh]?)\]", line.strip())
    return m.group(1) if m else (str(spec_.get("timeout")) if spec_ and spec_.get("timeout") else None)


def _make_row_builder(fleet_mod: Any) -> Any:
    """Create a voyage row builder with per-plan caches for fitout names and charter labels."""
    fitout_names: dict[str, str | None] = {}
    charter_labels: dict[tuple[str, int], str] = {}

    def fitout_of_voyage(name: str, spec: dict) -> dict | None:
        f = spec.get("fitout") if isinstance(spec.get("fitout"), dict) else None
        if not f or not f.get("key"):
            return {"key": None, "name": None, "variation": None, "stage": None, "named": False}
        key = f["key"]
        if key not in fitout_names:
            fitout_names[key] = fleet_mod.named_fitout(key)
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

    def charter_label(size: Any, version: Any) -> str:
        if not size or version is None:
            return ""
        key = (str(size), int(version))
        if key not in charter_labels:
            from nothingup.viable import charter_store

            try:
                charter_labels[key] = str(charter_store.version_row(str(size), int(version)).get("label") or "")
            except NotFound:
                charter_labels[key] = ""
        return charter_labels[key]

    def build(name: str, ship: Any, spec: dict, state: str, n: int | None) -> dict:
        m = spec.get("model") or {}
        ex = fleet_mod.expedition_of_label(name, ship)
        fit = fitout_of_voyage(name, spec)
        chartered = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
        doing = _one_sentence(spec.get("experiment") or spec.get("question"))
        if not doing or doing.lower() in ("not known.", "not known"):
            doing = _one_sentence(spec.get("ship"))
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
            "sop": spec.get("sop"),
            "model": _model_of(spec) or None,
            "model_name": MODEL_NAMES.get(_model_of(spec)) or None,
            "base": _base_of(spec),
            "is_experiment": _is_experiment(spec),
            "expedition": ex,
            "expedition_name": None,
            "preset": m.get("preset"),
            "seed": spec.get("seed"),
            "status": state,
        }

    return build


def _make_cmd_helpers(
    *,
    root: Path,
    run_names: dict[str, str],
    last_steps: dict[str, float],
    lane_mod: Any,
    inv_mod: Any,
    yaml_mod: Any,
) -> tuple[Any, Any, Any]:
    def _run_of(prefix: str) -> str | None:
        hits = [n for rid, n in run_names.items() if str(rid).startswith(prefix)]
        return hits[0] if hits else None

    def cmd_label(cmd: str) -> tuple[str, str]:
        cmd = _bare_cmd(cmd)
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
        m = re.search(r"-m\s+thorp\.(?:app\.)?investigate\s+run\s+(\S+)", cmd)
        if m:
            name = m.group(1)
            f = root / "specs" / "investigations" / f"{name}.yaml"
            try:
                spec = yaml_mod.safe_load(f.read_text()) or {}
            except (OSError, ValueError):
                spec = {}
            return (spec.get("ship") or spec.get("name") or name), "investigation"
        m = re.search(r"-m\s+([\w.]+)(?:\s+([a-z][\w.-]*))?", cmd)
        if m:
            sub = m.group(2) if m.group(2) and not m.group(2).endswith((".py", ".sh")) else ""
            return " ".join(x for x in (m.group(1), sub) if x), "step"
        words = cmd.split()
        scripts = [w for w in words if w.endswith((".py", ".sh"))]
        if scripts:
            return Path(scripts[0]).name, "step"
        return (words[-1] if words else cmd), "step"

    def cmd_estimate(line: str) -> tuple[float | None, str, bool]:
        spec_ = inv_mod.of_line(line)
        if spec_ is not None:
            try:
                return inv_mod.estimate(spec_)
            except ValueError:
                return None, "no time", False
        last = last_steps.get(line.strip())
        if last is not None:
            return float(last), "its last run", False
        m = re.search(r"#\s*estimate\s+(\d+\s*[smh]?)\s*$", line)
        if m:
            return inv_mod.seconds(m.group(1)) / 60, "its line's estimate", False
        if MAINTENANCE_RE.search(line):
            return 2.0, "a restart", False
        m = re.search(r"^cmd:\s*\[timeout=(\d+[smh]?)\]", line.strip())
        if m:
            return inv_mod.seconds(m.group(1)) / 60, "its deadline (an upper bound)", True
        return None, "no time", False

    def step_detail(line: str) -> dict:
        cmd = _bare_cmd(line[4:])
        inv = inv_mod.of_line(line)
        out: dict = {"command": cmd, "deadline": _deadline_of(line, inv)}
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
            stand = inv_mod.standing(str(inv.get("name")))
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

    return cmd_label, cmd_estimate, step_detail


def collect_at_sea_voyages(
    all_runs: list[dict],
    *,
    root: Path,
    times: Any,
    now: float,
    row_builder: Any,
    cmd_label: Any,
    cmd_estimate: Any,
    step_detail: Any,
    lane_mod: Any,
    queue_store: Any,
    spec_io: Any,
    liberty_mod: Any,
    charter_s3: Any,
) -> dict[str, Any]:
    """Stage 1: collect voyages and commands currently at sea across helm seats, coordinator rows, and live hires."""
    seats = {h.get("name") for h in liberty_mod.helms(8)}

    def _fresh(r: dict) -> bool:
        p = paths.data_dir() / "runs" / f"{r['run_id']}.log"
        try:
            return p.exists() and time.time() - p.stat().st_mtime < 900
        except OSError:
            return False

    sea_rows = queue_store.at_sea()
    charter_sea = {x["name"]: x for x in sea_rows if x.get("name") and (x.get("lane") or "mac") != "mac"}
    for h in charter_s3.out_now():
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
        if r["status"] != "running":
            continue
        if r["name"] not in seats and not _fresh(r):
            continue
        cur = newest.get(r["name"])
        if cur is None or str(r.get("started") or "") > str(cur.get("started") or ""):
            newest[r["name"]] = r
    for name, x in charter_sea.items():
        if name not in newest:
            newest[name] = {"name": name, "ship": "", "started": x.get("started"), "run_id": x.get("run_id"),
                            "spec_json": None, "status": "running"}  # fmt: skip

    hire_of: dict[str, dict] = {}
    if charter_sea:
        log_ = charter_s3.log()
        for h in charter_s3.out_now(log_):
            nm = h.get("name")
            if nm in charter_sea:
                sailed = any(e["event"] == "at sea" and e.get("instance") == h["instance"] for e in log_)
                hire_of[nm] = {**h, "phase": "training" if sailed else "fitting out"}

    sea_goal_by_name = {r["name"]: r.get("goal_id") for r in sea_rows if r.get("name") and r.get("goal_id")}
    sea_goal_by_text = {r["text"]: r.get("goal_id") for r in sea_rows if r.get("goal_id")}
    sea_lane_by_name = {r["name"]: r.get("lane") or "mac" for r in sea_rows if r.get("name")}
    sea_lane_by_name.update({k: v.get("lane") or "vast" for k, v in charter_sea.items() if v.get("name")})

    voyage_rows: list[dict] = []
    for run in newest.values():
        name, ship, started = run["name"], run["ship"], run["started"]
        try:
            spec = json.loads(run["spec_json"] or "{}")
        except ValueError:
            spec = {}
        f = spec_io.find_spec_by_name(name, root / "specs")
        if not spec.get("question"):
            spec = {**spec, **(spec_io.find_spec_dict(name, root / "specs") or {})}
        spec_path = None
        if f:
            try:
                spec_path = f.relative_to(root / "specs").with_suffix("").as_posix()
            except ValueError:
                spec_path = None
        r = {**row_builder(name, ship, spec, "at sea", None), "started": started, "run_id": run["run_id"],
             "spec": spec_path, "detail": spec_detail(spec, run)}
        r["goal_id"] = sea_goal_by_name.get(name)
        r["lane"] = sea_lane_by_name.get(name) or ("vast" if (spec.get("model") or {}).get("backend") == "torch" else "mac")
        est, source = times.estimate(name, spec)
        h = hire_of.get(name)
        if name in charter_sea:
            started = (datetime.fromtimestamp(float(h["started"]), UTC).isoformat() if h and h.get("started")
                       else charter_sea[name].get("started"))  # fmt: skip
            r["started"] = started
            quote_min = None
            if h and h.get("quote_hours"):
                est, source = float(h["quote_hours"]) * 60, f"the hire's quote, on an {h.get('gpu')}"
                quote_min = est
            paced = False
            rd = (r["detail"] or {}).get("readings") or {}
            total = ((r["detail"] or {}).get("schedule") or {}).get("total")
            trained = _started_min(rd.get("started"))
            if rd.get("step") and total and trained and trained >= 10 and rd["step"] >= 50:
                lead = max(0.0, (_started_min(started) or 0.0) - trained)
                est = lead + trained * float(total) / float(rd["step"])
                source = f"its pace so far: step {int(rd['step']):,} of {int(total):,} in {trained:.0f} min"
                paced = True
            dph = (h or {}).get("dph")
            hired_min = _started_min(started)
            spent = round(float(dph) * hired_min / 60, 2) if dph and hired_min is not None else None
            projected = round(float(dph) * est / 60, 2) if dph and est is not None else None
            r["abroad"] = {"gpu": (h or {}).get("gpu"), "phase": (h or {}).get("phase") or "hiring",
                           "dph": dph, "instance": (h or {}).get("instance"), "quote_min": quote_min, "paced": paced,
                           "spent": spent, "projected": projected,
                           "quote_cost": (h or {}).get("quote")}  # fmt: skip
        r["stage"] = _stage_of(spec, "at sea", (r.get("detail") or {}).get("readings") or {},
                               (r.get("abroad") or {}).get("phase"))  # fmt: skip
        r["est_min"], r["est_source"] = est, source
        voyage_rows.append(r)

    lane_now = lane_mod.state()
    cmd_rows: list[dict] = []
    line_goals = {**sea_goal_by_text, **{r["text"]: r.get("goal_id") for r in queue_store.lines()}}
    for lane, out_ in (lane_now or {}).items():
        line = str((out_ or {}).get("line") or "")
        if not line.startswith("cmd:") or lane not in lane_mod.LANES:
            continue
        est, source, is_max = cmd_estimate(line)
        label, what = cmd_label(line[4:].strip())
        kind = "intelligence" if lane_mod.is_intelligence(line) else "step"
        gone = _since_min(out_.get("since"), now)
        left = max(0.0, est - (gone or 0.0)) if est is not None else None
        cmd_rows.append({
            "n": None, "kind": kind, "name": label, "what": what, "cmd": _bare_cmd(line[4:]),
            "detail": step_detail(line), "line": line,
            "goal_id": line_goals.get(line), "status": "at sea", "lane": lane,
            "started": out_.get("since"), "est_min": est, "est_source": source, "est_is_max": is_max,
            "elapsed_min": round(gone) if gone is not None else None,
            "left_min": round(left) if left is not None else None,
        })

    return {
        "voyage_rows": voyage_rows,
        "cmd_rows": cmd_rows,
        "lane_now": lane_now,
        "line_goals": line_goals,
    }


def resolve_queued_lines(
    lines: list[str],
    *,
    root: Path,
    status: dict[str, str],
    line_goals: dict[str, Any],
    kept: dict[str, dict],
    purser_mode: str,
    times: Any,
    lane_mod: Any,
    spec_io: Any,
    purser_mod: Any,
    row_builder: Any,
    cmd_label: Any,
    cmd_estimate: Any,
    step_detail: Any,
    purser_world_fn: Any = _purser_world_cache,
) -> list[dict]:
    """Stage 2: resolve pending queue lines into structured voyage/step/intelligence rows."""
    out: list[dict] = []
    for i, ln in enumerate(lines, 1):
        if ln.startswith("cmd:"):
            cmd = ln[4:].strip()
            label, what = cmd_label(cmd)
            est, source, is_max = cmd_estimate(ln)
            kind = "intelligence" if lane_mod.is_intelligence(ln) else "step"
            out.append({
                "n": i, "kind": kind, "name": label, "what": what, "cmd": _bare_cmd(cmd), "line": ln,
                "detail": step_detail(ln), "goal_id": line_goals.get(ln), "status": "queued", "lane": "mac",
                "est_min": est, "est_source": source, "est_is_max": is_max,
            })
            continue
        body = ln.strip()[len(lane_mod.FILL) :].strip() if ln.strip().startswith(lane_mod.FILL) else ln
        lane, payload = lane_mod.split_lane(body)
        spec = spec_io.load_spec(payload, root / "specs") or {}
        name = spec.get("name") or Path(payload).name
        if lane == "mac" and not lane_mod.pinned(ln) and (spec.get("model") or {}).get("backend") == "torch":
            lane = "vast"
        call = kept.get(ln) or {}
        routed = purser_mode == "routing" and call.get("waters") == "foreign" and call.get("applied") and lane == "mac"
        if routed:
            lane = "vast"
        r = row_builder(name, spec.get("ship"), spec, status.get(name) or "queued", i)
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
            w_ = purser_world_fn()
            sp = max((v for (_g, pr), v in w_.speedups.items() if pr == r.get("preset")), default=None)
            if sp:
                est, source = est / sp + 60 * purser_mod._setup_hours(), f"abroad at {sp:.1f}x this Mac"
        r["est_min"], r["est_source"] = est, source
        out.append(r)
    return out


def estimate_sailing_schedule(
    at_sea_voyages: list[dict],
    at_sea_cmds: list[dict],
    queued_rows: list[dict],
    *,
    now: float,
    lane_now: dict | None,
    lane_mod: Any,
    cmd_estimate: Any,
) -> tuple[list[dict], float, int]:
    """Stage 3: simulate each lane's seat calendar and populate `left_min`, `starts_in_min`, and `at_least`."""
    two = set(lane_mod.TWO_AT_ONCE)
    seat = {lane: [{"end": now, "kind": None} for _ in range(lane_mod.slots_of(lane))] for lane in lane_mod.LANES}
    rows: list[dict] = []

    for r in at_sea_voyages:
        est = r.get("est_min")
        if est is not None:
            gone = _started_min(r.get("started"))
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
        rows.append(r)

    for cmd_row in at_sea_cmds:
        lane = cmd_row["lane"]
        left = cmd_row.get("left_min")
        rows.insert(0, cmd_row)
        if lane in seat:
            for s in seat[lane]:
                s["end"], s["kind"] = now + (left or 0.0), "other"

    unknown = {lane: False for lane in lane_mod.LANES}
    for lane, out_ in (lane_now or {}).items():
        if str((out_ or {}).get("line") or "").startswith("cmd:") and lane in unknown:
            unknown[lane] = unknown[lane] or cmd_estimate(str(out_["line"]))[0] is None

    without_a_time = 0
    for r in queued_rows:
        est = r.get("est_min")
        lane = r.get("lane") or "mac"
        if est is None:
            without_a_time += 1
            r["starts_in_min"] = None
            r["at_least"] = unknown.get(lane, False)
            if lane in unknown:
                unknown[lane] = True
            rows.append(r)
            continue
        seats = seat.get(lane) or seat["mac"]
        if r.get("kind") != "voyage":
            start = max(now, max(s["end"] for s in seats))
            for s in seats:
                s["end"], s["kind"] = start + est, "other"
        elif r.get("preset") in two and lane == "mac":
            if any(s["kind"] not in (None, *two) for s in seats):
                start = max(now, max(s["end"] for s in seats))
                for s in seats:
                    s["end"], s["kind"] = start, None
            s = min(seats, key=lambda x: x["end"])
            start = max(now, s["end"])
            s["end"], s["kind"] = start + est, r.get("preset")
        else:
            start = max(now, max(s["end"] for s in seats))
            for s in seats:
                s["end"], s["kind"] = start + est, "other"
        r["starts_in_min"] = round(start - now)
        r["at_least"] = unknown.get(lane, False)
        rows.append(r)

    end = max((s["end"] for v in seat.values() for s in v), default=now)
    return rows, end, without_a_time


def format_queue_table(
    rows: list[dict],
    *,
    now: float,
    end: float,
    without_a_time: int,
    purser_mode: str,
    kept: dict[str, dict],
    lane_mod: Any,
    s5_charter: Any,
) -> dict:
    """Stage 4: attach purser metadata, swimlane descriptors, and return the queue table payload."""
    for r in rows:
        k = kept.get(r.get("line") or (r.get("spec") if r.get("kind") == "voyage" else None) or "")
        if k and r.get("status") == "queued":
            r["purser"] = {key: k.get(key) for key in ("waters", "gpu", "local_home_min", "foreign_home_min",
                                                       "foreign_min", "cost", "reason", "mode", "applied")}  # fmt: skip
            r["purser"]["at"] = k["at"].isoformat() if k.get("at") else None

    lanes_out = []
    defs = lane_mod.lane_defs()
    key_ok = lane_mod.has_key()
    for k, d in defs.items():
        lanes_out.append({"lane": k, "kind": d.kind, "seats": lane_mod.slots_of(k), "enabled": bool(d.enabled),
                          "note": d.note, "can_hire": bool(d.kind != "charter" or key_ok)})  # fmt: skip

    foreign = [r for r in rows if (r.get("purser") or {}).get("waters") == "foreign"]
    abroad = list(s5_charter.terms().get("foreign_expeditions") or [])
    return {
        "rows": rows,
        "hours_left": round((end - now) / 60, 1),
        "without_a_time": without_a_time,
        "purser": {"mode": purser_mode, "foreign_expeditions": abroad, "called_foreign": len(foreign)},
        "lanes": lanes_out,
    }


def plan() -> dict:
    """The queue as a table: the voyage at sea, then every line pending in metasystem.s2_queue_lines in order."""
    import yaml

    from nothingup.viable import fleet, liberty_machine
    from nothingup.viable import investigate as _inv
    from nothingup.viable.run_times import RunTimes, _step_minutes
    from nothingup.viable.s2_coordination import lanes as lane_mod
    from nothingup.viable.s2_coordination import queue_store as _qs
    from nothingup.viable.s2_coordination import specs as spec_io
    from nothingup.viable.s3_control import charter as _s3
    from nothingup.viable.s3_control import purser as _purser
    from nothingup.viable.s5_policy import charter as _s5

    root = paths.ROUTER
    all_runs = ledger_read.runs_rows()
    status = {r["name"]: r["status"] for r in all_runs}
    run_names = {r["run_id"]: r["name"] for r in all_runs}
    times = RunTimes(all_runs)
    now = time.time()
    try:
        last_steps = _step_minutes()
    except OSError:
        last_steps = {}

    row_builder = _make_row_builder(fleet)
    cmd_label, cmd_estimate, step_detail = _make_cmd_helpers(
        root=root, run_names=run_names, last_steps=last_steps, lane_mod=lane_mod, inv_mod=_inv, yaml_mod=yaml
    )

    at_sea = collect_at_sea_voyages(
        all_runs,
        root=root,
        times=times,
        now=now,
        row_builder=row_builder,
        cmd_label=cmd_label,
        cmd_estimate=cmd_estimate,
        step_detail=step_detail,
        lane_mod=lane_mod,
        queue_store=_qs,
        spec_io=spec_io,
        liberty_mod=liberty_machine,
        charter_s3=_s3,
    )

    purser_mode = _purser.mode()
    kept = _purser.latest()
    queued_rows = resolve_queued_lines(
        _qs.pending_texts(),
        root=root,
        status=status,
        line_goals=at_sea["line_goals"],
        kept=kept,
        purser_mode=purser_mode,
        times=times,
        lane_mod=lane_mod,
        spec_io=spec_io,
        purser_mod=_purser,
        row_builder=row_builder,
        cmd_label=cmd_label,
        cmd_estimate=cmd_estimate,
        step_detail=step_detail,
    )

    rows, end, without_a_time = estimate_sailing_schedule(
        at_sea["voyage_rows"],
        at_sea["cmd_rows"],
        queued_rows,
        now=now,
        lane_now=at_sea["lane_now"],
        lane_mod=lane_mod,
        cmd_estimate=cmd_estimate,
    )

    return format_queue_table(
        rows,
        now=now,
        end=end,
        without_a_time=without_a_time,
        purser_mode=purser_mode,
        kept=kept,
        lane_mod=lane_mod,
        s5_charter=_s5,
    )
