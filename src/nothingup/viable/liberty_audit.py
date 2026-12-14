"""S2 helm tracking, queue linting, and S3* audit reporting for the Liberty Machine.

Extracted from `nothingup.viable.liberty_machine` (which re-exports every symbol here).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import time

from nothingup.kernel import paths
from nothingup.viable.liberty_policy_checks import _named_fitout


def _lm():
    from nothingup.viable import liberty_machine

    return liberty_machine


def helm_slots() -> int:
    """How many seats the helm has (9 November, Justin: "run the first 3 concurrently"). One unless the
    lane sets NOTHINGUP_HELM_SLOTS; every seat is its own lock, its own record, its own metasystem.s2_helm row."""
    try:
        return max(1, int(os.environ.get("NOTHINGUP_HELM_SLOTS", "1")))
    except ValueError:
        return 1


def _helm_paths(slot: int = 0):
    d = paths.data_dir()
    if slot:
        return d / f"helm-{slot}.lock", d / f"helm-{slot}.json"
    return (
        d / "helm.lock",
        d / "helm.json",
    )  # helm.json only on a hired box (its papers); at home, metasystem.s2_helm


def _helm_write(rec: dict | None, pid: int, who, slot: int = 0) -> None:
    """Who holds the helm, recorded (metasystem.s2_helm at home; beside the lock on a box); `rec` None releases our record."""
    from nothingup.viable import store

    if store.papers():
        if rec is not None:
            who.write_text(json.dumps(rec))
        else:
            with contextlib.suppress(Exception):
                if json.loads(who.read_text()).get("pid") == pid:
                    who.unlink()
        return
    from datetime import datetime

    from sqlalchemy import delete

    from nothingup.viable.records import Helm

    key = "mac" if slot == 0 else f"mac:{slot}"
    with store.session() as s:
        if rec is None:
            s.execute(delete(Helm).where(Helm.helm == key, Helm.pid == pid))
        else:
            s.merge(Helm(helm=key, name=rec["name"], kind=rec["kind"], pid=rec["pid"],
                         since=datetime.strptime(rec["since"], _lm().GATE_TIME).astimezone()))  # fmt: skip


def _helm_read(who, slot: int = 0) -> dict | None:
    from nothingup.viable import store

    if store.papers():
        return json.loads(who.read_text())
    from nothingup.viable.records import Helm

    with store.session() as s:
        r = s.get(Helm, "mac" if slot == 0 else f"mac:{slot}")
        return (
            {
                "name": r.name,
                "kind": r.kind,
                "pid": r.pid,
                "since": r.since.astimezone().strftime(_lm().GATE_TIME),
            }
            if r
            else None
        )


@contextlib.contextmanager
def at_sea(name: str, kind: str = "voyage", log=print):
    """Take the helm for `name` (blocking until it is free), hold it while the body runs."""
    import fcntl

    slot = int(os.environ.get("NOTHINGUP_HELM_SLOT", "0") or 0)
    lock, who = _helm_paths(slot)
    lock.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock, "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = helm() or {}
            log(
                f"S2: in port, waiting for the helm ({holder.get('name')} is at sea since {holder.get('since')})"
            )
            fcntl.flock(f, fcntl.LOCK_EX)
        _helm_write(
            {"name": name, "kind": kind, "pid": os.getpid(), "since": time.strftime(_lm().GATE_TIME)},
            os.getpid(),
            who,
            slot,
        )
        yield
    finally:
        try:
            _helm_write(None, os.getpid(), who, slot)
        finally:
            f.close()  # releases the lock, even if the record could not be cleared


def helms(seats: int | None = None) -> list[dict]:
    """Every seat at sea now, in slot order. `seats` overrides the environment: the dashboard reads the
    lane's count from Postgres, which the coordinator wrote (9 November)."""
    import fcntl

    out = []
    for slot in range(seats or helm_slots()):
        lock, who = _helm_paths(slot)
        if not lock.exists():
            continue
        with open(lock, "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                from nothingup.viable import store

                try:
                    rec = _helm_read(who, slot)
                except store.StoreDown:
                    raise
                except Exception:  # noqa: BLE001  (a box's helm.json half-written)
                    rec = None
                rec = {**(rec or {"name": "(unknown)", "kind": "?", "since": None}), "slot": slot}
                # a seat whose process is gone is stale: a killed run leaves its lock behind, and the
                # dashboard was listing dead voyages as at sea (9 November)
                pid = rec.get("pid")
                alive = False
                if pid:
                    try:
                        os.kill(int(pid), 0)
                        alive = True
                    except Exception:  # noqa: BLE001
                        alive = False
                if alive or not pid:
                    out.append(rec)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)
    return out


def helm() -> dict | None:
    """Who is at sea now: the first seat holding the helm, or None when every seat is free."""
    seats = helms()
    return seats[0] if seats else None


def _compute_expedition_states() -> dict[str, str]:
    """The six-state value from the helm and the queue (not the declared status): 'at sea' (its voyage
    holds the helm: at most one), 'under way' (voyages queued), and otherwise its declared state:
    'home' (done), 'in port' (planned), 'paused', or 'awaiting orders' (declared running with nothing at
    sea and nothing queued: stalled, or finished and not yet closed). The coordinator writes this into
    fleet.expedition_status; the pages read that column."""

    from nothingup.viable import fleet

    h = helm()
    sea = None
    if h and h.get("kind") == "voyage":
        sea = fleet.expedition_of_label(h["name"], _label_of(h["name"]))
    elif h is None:  # a voyage launched before the helm existed
        from nothingup.viable.ledger import reader

        for r in reader().query("select run_id, name, ship from runs where status='running'"):
            if _sailing_without_helm(r["name"]):
                sea = fleet.expedition_of_run(r)
    from nothingup.viable.s2_coordination import queue_read
    from nothingup.viable.s2_coordination import specs as spec_io

    under = set()
    for ln in queue_read.pending():  # the store's queue (11 November), not the specs/queue.txt export
        _lane, body, _fill = spec_io.strip_queue_prefixes(ln)
        if body.startswith("cmd:"):
            # an investigation queued beside the voyages names its expedition outright (thorp/viable/investigate.py)
            from nothingup.viable import investigate

            inv = investigate.of_line(body)
            if inv:
                under.add(inv["expedition"])
            continue
        if body and not body.startswith(("#", "wait:", "hold:")):
            spec = spec_io.load_spec(body)
            if spec:
                under.add(fleet.expedition_of_spec(spec))
    out = {}
    for k, e in fleet.EXPEDITIONS.items():
        out[k] = (
            "at sea"
            if k == sea
            else "under way"
            if k in under
            else {"done": "home", "planned": "in port", "paused": "paused"}.get(
                e.status, "awaiting orders"
            )
        )
    return out


def refresh_expedition_states() -> dict[str, str]:
    """Compute the states and write them to fleet.expedition_status: the coordinator's one write."""
    from nothingup.viable import expedition_goals, expedition_status

    states = _compute_expedition_states()
    expedition_status.write(states)
    # the goals are rows too (11 November): the words come from fleet.py on every refresh, the
    # verdicts in the store are kept
    with contextlib.suppress(Exception):  # a fresh store before the migration still shows states
        expedition_goals.sync()
    return states


def expedition_states() -> dict[str, str]:
    """The stored column, one row per expedition; a fresh or partial table is filled once."""
    from nothingup.viable import expedition_status, fleet

    stored = expedition_status.read()
    if set(stored) != set(fleet.EXPEDITIONS):
        return refresh_expedition_states()
    return stored


def _sailing_without_helm(name: str) -> bool:
    """A voyage launched before the helm existed (16:35) is at sea without holding it: its process is
    alive. Not lost, and S2 lets it come home."""
    import subprocess

    out = subprocess.run(["pgrep", "-f", f"thorp run .*{name}"], capture_output=True, text=True)
    if out.stdout.strip():
        return True
    with contextlib.suppress(
        Exception
    ):  # at sea on a hired GPU (the charter): it never takes this Mac's helm
        from nothingup.viable.s3_control import charter as s3

        return any(h.get("name") == name for h in s3.out_now())
    return False


def _label_of(name: str) -> str | None:
    from nothingup.viable.ledger import reader

    r = reader().query("select ship from runs where name=:name order by started desc limit 1", {"name": name})
    return r[0]["ship"] if r else None


def _clean_of(name: str, queued: dict) -> str | None:
    """The cleaning version a voyage read (or will read): from the queue, else the ledger's spec."""
    from nothingup.corpus import cleaning
    from nothingup.viable.ledger import reader

    if name in queued:
        return cleaning.version_of(queued[name])
    r = reader().query(
        "select spec_json from runs where name=:name order by started desc limit 1", {"name": name}
    )
    if not r:
        return None
    return cleaning.version_of(json.loads(r[0]["spec_json"] or "{}"))


def clean_audit(per_library: int = 6) -> dict:
    """S3*: does the current cleaning still do its job on the canonical libraries? For a few books of
    each store, the line breaks before and after (words per break, the share inside a paragraph), and
    whether cleaning is deterministic. Independent of the gate: it reads the books, not the specs."""
    from nothingup.corpus import cleaning
    from nothingup.corpus.sources import load_text
    from nothingup.corpus.sources.gutenberg import resolve_list

    out = {"version": cleaning.CURRENT, "libraries": {}}
    for lib in ("lists/stores/prose.csv", "lists/stores/trigram.csv"):
        ids = [f"pg{r.chosen}" for r in resolve_list(lib) if r.chosen][:per_library]
        raw_w = raw_b = cl_b = raw_in = cl_in = 0
        stable = True
        for b in ids:
            try:
                r = load_text(b)
            except Exception:  # noqa: BLE001  (a missing text is the sources' finding, not this one)
                continue
            c = cleaning.clean(r, cleaning.CURRENT)
            stable &= cleaning.clean(r, cleaning.CURRENT) == c
            a, k = cleaning.breaks(r), cleaning.breaks(c)
            raw_w += a["words"]
            raw_b += a["breaks"]
            cl_b += k["breaks"]
            raw_in += a["breaks"] * a["inside_share"]
            cl_in += k["breaks"] * k["inside_share"]
        out["libraries"][lib] = {
            "books": len(ids),
            "words_per_break": [round(raw_w / max(1, raw_b), 1), round(raw_w / max(1, cl_b), 1)],
            "inside_paragraph_share": [
                round(raw_in / max(1, raw_b), 3),
                round(cl_in / max(1, cl_b), 3),
            ],
            "deterministic": stable,
        }
    return out


def _policy_counts(days: int = 7) -> dict[str, dict[str, int]]:
    """What the gate decided per policy in the last `days`: how it refused, what it let through on a bargain or an
    exception. One query, read by the S3 band and the S5 table."""
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision, GatePolicyDecision

    since = datetime.now(UTC) - timedelta(days=max(1, min(int(days), 90)))
    out: dict[str, dict[str, int]] = {}
    with store.session() as s:
        rows = s.execute(
            select(GatePolicyDecision.policy, GatePolicyDecision.how)
            .join(GateDecision, GateDecision.id == GatePolicyDecision.decision_id)
            .where(GateDecision.at >= since)
        ).all()
    for policy, how in rows:
        d = out.setdefault(policy, {})
        d[how] = d.get(how, 0) + 1
    return out


def lint_queue() -> list[str]:
    """S2: what would collide or fail in the standing queue before it costs a run."""
    import copy

    from nothingup.kernel import train_mlx as train
    from nothingup.viable import ladder

    # the store's queue and its history (11 November), not the specs/queue.txt export or queue-done.txt
    from nothingup.viable.s2_coordination import lanes as lane_mod
    from nothingup.viable.s2_coordination import queue_read
    from nothingup.viable.s2_coordination import specs as spec_io

    lines = [ln.strip() for ln in queue_read.pending() if ln.strip()]
    from nothingup.viable.ledger import reader

    found, seen, order = [], {}, {}
    specs_by_name = {}
    sailing = {
        r["name"]
        for r in reader().query("select name from runs where status in ('running','finished')")
    }
    # queue-done.txt's shape, `<started> <line> <status>`, so the seed check below reads it as before
    done = "\n".join(f"{h['started']} {h['text']} {h['status']}" for h in queue_read.history())
    known_lanes = lane_mod.lane_names()
    for i, raw in enumerate(lines):
        _lane, ln, _fill = spec_io.strip_queue_prefixes(raw, known_lanes)
        if ln.startswith(("cmd:", "wait:", "hold:")):  # a hold names a decision, not a spec
            continue
        p = spec_io.resolve_spec(ln)
        spec = spec_io.load_spec_path(p) if p is not None else spec_io.load_spec(ln)
        if spec is None:
            found.append(f"{ln}: no spec file" if p is None else f"{ln}: spec file is unreadable")
            continue
        folder = paths.data_dir() / "runs" / os.path.dirname(ln)
        if not folder.exists():
            found.append(f"{ln}: its log folder {folder} does not exist")
        specs_by_name[spec.get("name")] = spec
        for why in _named_fitout(
            spec
        ):  # S5 'fitout': the gate would refuse it when it reached the helm
            found.append(f"{ln}: {why}; the S3 gate will refuse it")
        try:
            sailed = copy.deepcopy(spec)
            ladder.ensure(sailed)
            rid = train.run_id(sailed)
        except Exception:  # noqa: BLE001
            rid = train.run_id(spec)
        if rid in seen:
            found.append(f"{ln}: the same run as {seen[rid]} (one run id)")
        seen[rid] = ln
        order[spec.get("name")] = i
        src = (spec.get("seeded_from") or {}).get("run")
        # S5 'clean': a model carries its tokeniser. A leg that cleans its text another way than its seed was a
        # finding here until 11 November, and only a finding: nothing stopped it, and the return leg would have
        # trained a second tokeniser with four ids changed hands. Now train.prepare gives such a leg its seed's
        # pieces under its own cleaning (tokeniser.graft) and seeded_master refuses a table that differs, so a
        # different cleaning is no longer a hazard to report.
        if src and src in order:
            continue
        if (
            src
            and f"/{src} 0" not in done
            and not any(src == n for n in order)
            and src not in sailing
        ):
            found.append(f"{ln}: seeded from {src}, which is neither finished nor queued before it")
    h = helm()
    for r in reader().query("select name, started from runs where status='running'"):
        if (not h or h.get("name") != r["name"]) and not _sailing_without_helm(r["name"]):
            found.append(
                f"{r['name']}: the ledger has it at sea since {r['started']}, but it does not hold the helm (lost at sea?)"
            )
    return found


# ---------------------------------------------------------------- S2's own page (15 November)


def _line_label(text: str) -> str:
    """A queue line as a reader names it ("command thorp score 300k@c3", "S4 intelligence audit", the fitout's
    name): console_tools already names lines that way, and S2's page reads the same names the chat does."""
    return text.strip()


def _queued_line(text: str):
    """One queue line as the coordinator reads it, or as near as a reader can: a line whose spec will not parse is
    still a line of the queue, and naming it is the point."""
    from nothingup.viable.s2_coordination import lanes

    try:
        return lanes.parse(text)
    except Exception:  # noqa: BLE001  a broken spec is a finding, not a reason to hide the line
        lane, body = lanes.split_lane(text)
        return lanes.Line(text=text.strip(), lane=lane, kind="spec", payload=body)


def s2_report() -> dict:
    """S2's own page (15 November, Justin: "fully understand S2 from the UI"): the coordinator and its lock, the
    helm's seats, each lane with what it has out and why its next line is not sailing, and the queue read in the
    order S2 reads it. Every fact is the store's or the lock's; nothing here decides anything.

    Fast on purpose. The gate's log, the cleaning audit and acquisition are other systems' pages: /api/governance
    built all five systems for every tab and took fourteen seconds, so S2's page sat on "reading the audit…" and
    taught nothing."""
    from nothingup.viable.s2_coordination import lanes, queue_store

    queued = queue_store.lines()
    parsed = [(r, _queued_line(r["text"])) for r in queued]
    lines = [ln for _, ln in parsed]
    at_sea = queue_store.at_sea()
    sea_lines = [_queued_line(r["text"]) for r in at_sea]
    key = lanes.has_key()
    out = lanes.state()
    lane_rows, free = [], {}
    for lane, d in lanes.lane_defs().items():
        seats = lanes.slots_of(lane)
        rows = [r for r in at_sea if r.get("lane") == lane]
        mine = [(i, r, ln) for i, (r, ln) in enumerate(parsed) if ln.lane == lane]
        nxt, why = lanes.next_for(lane, lines, sea_lines, key)
        free[lane] = max(0, seats - len(rows))
        if nxt is not None and not free[lane]:
            # next_for reads the line, not the lane's capacity: the next line is known, its seat is not free
            why = f"every seat is out: {len(rows)} of {seats} on the {lane} lane"
        sample = []
        for i, _r, ln in mine:
            sample.append(
                {
                    "text": ln.text,
                    "kind": ln.kind,
                    "name": ln.name,
                    "why": lanes.blocked(ln, lines[:i], sea_lines),
                }
            )
            if len(sample) >= 8:
                break
        lane_rows.append(
            {
                "lane": lane,
                "kind": d.kind,
                "enabled": d.enabled,
                "seats": seats,
                "note": d.note,
                "resource": d.resource_id,
                "out": out.get(lane),
                "at_sea": [
                    {
                        "text": r["text"],
                        "label": _line_label(r["text"]),
                        "seat": r.get("seat"),
                        "name": r.get("name"),
                        "run_id": r.get("run_id"),
                        "started": r.get("started"),
                        "pid": r.get("pid"),
                    }
                    for r in rows
                ],
                "queued": len(mine),
                "next": ({"text": nxt.text, "label": _line_label(nxt.text), "name": nxt.name, "kind": nxt.kind} if nxt else None),
                "why": why,
                "sample": sample,
            }
        )
    kinds: dict[str, int] = {}
    for ln in lines:
        kinds[ln.kind] = kinds.get(ln.kind, 0) + 1
    order = []
    for i, ln in enumerate(lines[:12]):
        why = lanes.blocked(ln, lines[:i], sea_lines)
        if not why and not free.get(ln.lane, 1):
            why = f"no free seat on {ln.lane} ({sum(1 for r in at_sea if r.get('lane') == ln.lane)} of {lanes.slots_of(ln.lane)} out)"
        order.append(
            {
                "position": i + 1,
                "text": ln.text,
                "label": _line_label(ln.text),
                "kind": ln.kind,
                "lane": ln.lane,
                "name": ln.name,
                "why": why,
            }
        )
    try:
        edits = queue_store.edits(200)
    except Exception:  # noqa: BLE001  no log yet: the page says so rather than failing
        edits = []
    pol = _lm().POLICIES["queue"]
    return {
        "at": time.strftime(_lm().GATE_TIME),
        "coordinator": lanes.coordinator(),
        "helm": {"total": max(1, lanes.helm_slots_total()), "out": helms(seats=lanes.helm_slots_total())},
        "lanes": lane_rows,
        "at_sea": [
            {k: r.get(k) for k in ("text", "lane", "seat", "name", "run_id", "started", "pid", "goal_id")}
            for r in at_sea
        ],
        "queue": {
            "lines": len(lines),
            "kinds": kinds,
            "waiting": sum(1 for i, ln in enumerate(lines) if lanes.blocked(ln, lines[:i], sea_lines)),
            "free": free,
            "order": order,
        },
        "lints": lint_queue(),
        "edits": edits,
        "policy": {
            "statement": pol.statement,
            "adopted": pol.adopted,
            "enforced": _lm().enforced("queue"),
            "where": pol.where,
        },
        "system": dataclasses.asdict(_lm().SYSTEMS["S2"]),
    }


# ---------------------------------------------------------------- what the S5 page reads (15 November, the S5 audit)


def budget() -> dict:
    """This week's spend against the charter's ceiling: what the page says first when the wall is reached.

    The week starts on Monday (UTC), as thorp/viable/s3_control/charter.week_start does; the spend is that module's
    week_spent (Vast's bill where it can be read, else the log). A failed read is said, never guessed at."""
    from datetime import timedelta

    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import charter as s5c

    t = s5c.terms()
    ceiling = float(t.get("weekly_budget") or 0)
    try:
        spent = float(s3.week_spent())
        why = None
    except Exception as e:  # noqa: BLE001  no bill and no log: the page says so rather than showing a false zero
        spent, why = 0.0, f"the spend could not be read: {e.__class__.__name__}"
    start = s3.week_start()
    resets = start + timedelta(days=7)
    return {
        "spent": round(spent, 2),
        "ceiling": ceiling,
        "voyage_ceiling": float(t["voyage_budget"]) if t.get("voyage_budget") else None,  # None: the week only
        "remaining": round(max(0.0, ceiling - spent), 2),
        "over": bool(ceiling and spent > ceiling),
        "week_start": start.isoformat(),
        "resets": resets.isoformat(),
        "why": why,
    }


def exceptions_register(queued_names: list[str] | tuple[str, ...] = ()) -> list[dict]:
    """Every exception in force, with whether it still governs anything: one whose matches include no queued run is
    stale (the runs it was written for are home), and one whose expiry has passed governs nothing at all."""
    import fnmatch

    names = set(queued_names)
    out = []
    for key, e in _lm()._exceptions().items():
        runs = list(e.get("runs") or [])
        pats = list(e.get("patterns") or [])
        live = [n for n in names if n in set(runs) or any(fnmatch.fnmatch(n, p) for p in pats)]
        out.append(
            {
                "policy": key,
                "reason": e.get("reason") or "",
                "adopted": e.get("adopted") or "",
                "runs": len(runs),
                "patterns": pats,
                "expires_at": e.get("expires_at"),
                "expired": _lm()._expired(e.get("expires_at")),
                "queued_matches": sorted(live),
                "stale": not live,
            }
        )
    return sorted(out, key=lambda x: (not x["expired"], not x["stale"], x["policy"]))


def refusals(days: int = 7, limit: int = 12) -> dict:
    """The gate's refusals, grouped by policy and reason: the worklist rather than the wall.

    Each group: the policy, the reason as the gate said it, how many voyages it refused, the first few names and the
    last time; and the command that clears it where one is known (a charter refusal is the week's ceiling; a chartered
    refusal is an arm rendered from another version)."""
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision, GatePolicyDecision

    since = datetime.now(UTC) - timedelta(days=max(1, min(int(days), 90)))
    groups: dict[tuple[str, str], dict] = {}
    with store.session() as s:
        rows = s.execute(
            select(GateDecision.name, GateDecision.at, GatePolicyDecision.policy, GatePolicyDecision.why)
            .join(GatePolicyDecision, GatePolicyDecision.decision_id == GateDecision.id)
            .where(GatePolicyDecision.how == "refused", GateDecision.at >= since)
            .order_by(GateDecision.at.desc())
        ).all()
    for name, at, policy, why in rows:
        key = (policy, _refusal_key(why))
        g = groups.setdefault(key, {"policy": policy, "why": _refusal_key(why), "why_raw": why or "", "count": 0, "names": [], "last_at": None})
        g["count"] += 1
        if len(g["names"]) < 6 and name not in g["names"]:
            g["names"].append(name)
        g["last_at"] = g["last_at"] or at.isoformat()
    out = sorted(groups.values(), key=lambda g: -g["count"])[: max(1, min(int(limit), 40))]
    for g in out:
        g["command"] = _refusal_command(g)
    return {"days": days, "total": sum(g["count"] for g in groups.values()), "groups": out}


def _refusal_key(why: str | None) -> str:
    """A refusal's reason with the numbers taken out, so the same wall read at two quotes is one group."""

    v = re.sub(r"\$?\d+(?:\.\d+)?", "N", why or "")
    return re.sub(r"\s+", " ", v).strip()[:140]


def _refusal_command(g: dict) -> str:
    """The one line that clears a refusal group, where the reason names what to do; empty when it does not."""
    why = g.get("why_raw") or g.get("why") or ""
    if g.get("policy") == "charter" and "week's budget" in why:
        return 'thorp charter term weekly_budget <new ceiling> --words "Justin, <date>: …"'
    if g.get("policy") in ("chartered", "charter_required"):
        import re

        m = re.search(r"the ([0-9a-z]+) charter's version (\d+), arm ([A-Za-z0-9_.-]+)", why)
        if m:
            return f"thorp charter render {m.group(1)} --version {m.group(2)} --arm {m.group(3)} --write"
    return ""


def audit() -> dict:
    """S3*: the whole system's state, S1 to S5, independent of the gate."""

    try:  # the decisions behind each policy (18 November); no store, no links, the audit still reads
        from nothingup.viable import decisions as _decisions

        _backing_decisions = _decisions.links_by_policy()
    except Exception:  # noqa: BLE001
        _backing_decisions = {}

    from nothingup.viable import fleet
    from nothingup.viable.ledger import reader

    rec = reader()
    from nothingup.viable.s2_coordination import lanes as lane_mod
    from nothingup.viable.s2_coordination import queue_read
    from nothingup.viable.s2_coordination import specs as spec_io

    known_lanes = lane_mod.lane_names()
    queued_pairs = []
    for raw in queue_read.pending():  # the store's queue (11 November), not the specs/queue.txt export
        _lane, body, _fill = spec_io.strip_queue_prefixes(raw, known_lanes)
        if body and not body.startswith(("cmd:", "wait:", "hold:")):
            queued_pairs.append((raw.strip(), body))
    queued = [raw for raw, _ in queued_pairs]
    violations: dict[str, list[str]] = {}
    excused: dict[str, list[str]] = {}
    bargains: dict[str, list[dict]] = {}  # the voyages that opted out of a policy in words, and why
    counts = _policy_counts()  # the gate's own record: refusals, bargains and exceptions per policy, 7 days
    for ln, body in queued_pairs:
        spec = spec_io.load_spec(body)
        if not spec:
            continue
        opt_in = (spec.get("data", {}).get("opt_in") or "").strip()
        for key, pol in _lm().POLICIES.items():
            if (
                key == "period"
            ):  # the slow check runs on the gate, per run, not over the whole queue
                continue
            v = pol.check(spec)
            if v and _lm().excepted(key, spec):
                excused.setdefault(key, []).append(ln)
            elif v and pol.opt_in and opt_in:
                bargains.setdefault(key, []).append({"voyage": ln, "why": opt_in})
            elif v:
                violations.setdefault(key, []).append(ln)
    failed = rec.query("select count(*) n from runs where status not in ('finished','running')")[0][
        "n"
    ]
    log = _lm().gate_log(400)
    try:  # who edited the queue lately (S5 'queue', 13 November: only the coordinator or Justin's words)
        from nothingup.viable.s2_coordination import queue_store

        queue_edits = queue_store.edits(200)
    except Exception:  # noqa: BLE001
        queue_edits = []
    try:  # acquisition, the books the voyages read: a viable system one level down (thorp/acquisition.py)
        from nothingup.corpus import acquisition

        acq = acquisition.summary()
    except Exception as e:  # noqa: BLE001
        acq = {"error": str(e)}
    return {
        "S1": {"expeditions": expedition_states(), "queued": len(queued), "acquisition": acq},
        "S2": {"helm": helm(), "queue_lints": lint_queue(), "queue_edits": queue_edits[:40]},
        "S3": {
            "policies": {
                k: {
                    "enforced": _lm().enforced(k),
                    "where": _lm().POLICIES[k].where,
                    "gate_refusals": counts.get(k, {}).get("refused", 0),
                    "gate_bargains": counts.get(k, {}).get("bargain", 0),
                    "gate_excepted": counts.get(k, {}).get("excepted", 0),
                    "opt_in": _lm().POLICIES[k].opt_in,
                    "queued_runs_breaking_it": len(violations.get(k, [])),
                    "queued_runs_excepted": len(excused.get(k, [])),
                    "queued_runs_bargained": len(bargains.get(k, [])),
                    "exception": (_lm()._exceptions().get(k) or {}).get("reason", ""),
                    "refused_lately": sum(1 for e in queue_edits if not e.get("allowed")) if k == "queue" else sum(
                        1
                        for g in log
                        for d in g.get("decisions", [])
                        if d.get("policy") == k and d.get("how") == "refused"
                    ),
                }
                for k in _lm().POLICIES
            },
            "runs_not_finished": failed,
            "gate_log": log[:60],
            "bargains": {k: v[:40] for k, v in bargains.items()},
            "exceptions": {
                k: {
                    "reason": e.get("reason", ""),
                    "adopted": e.get("adopted", ""),
                    "runs": len(e.get("runs") or []),
                    "patterns": e.get("patterns") or [],
                }
                for k, e in _lm()._exceptions().items()
                if isinstance(e, dict)
            },
        },
        "S3*": {"cleaning": clean_audit()},
        "S4": {
            "competitors": list(fleet.COMPETITORS),
            "reference_ladder": list(fleet.REFERENCE_LADDER),
        },
        "S5": {
            k: {
                "statement": p.statement,
                "adopted": p.adopted,
                "enforced": _lm().enforced(k),
                "opt_in": p.opt_in,
                "category": p.category,
                "where": p.where,
                # the decisions behind the statement (18 November): the book is metasystem.s5_decisions, one row a
                # decision, and a decision may name the policy it backs
                "decisions": _backing_decisions.get(k, []),
            }
            for k, p in _lm().POLICIES.items()
        },
        "policy_categories": _lm().policy_categories(),
        "budget": budget(),
        "exceptions_register": exceptions_register(queued),
        "refusals": refusals(),
        "breaking": {k: v[:20] for k, v in violations.items()},
        "language": site_language(),
    }


def site_language() -> dict:
    """The language the site speaks (S5, policy 'language'): the choice, who made it, and what translates what the
    shipped files do not hold (PLaMo, in the visitor's browser, when the reader asks)."""
    return {}

