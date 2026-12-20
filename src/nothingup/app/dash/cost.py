"""The Cost tab (/settings/cost; 12 November, Justin: "can you add a cost tab here /settings"; "by hour, by day,
by week, by month").

The money Thorp spends is the GPUs it hires from Vast.ai: S3's spend log (metasystem.s3_spend_events) holds a `hired` line
and a `released` line for every one, with the dollars an hour and what it cost. This module turns the log into
spend over time:

- **A hire's cost is spread over the time it was hired**, at its own rate, so a hire that ran from 23:40 to
  01:10 is charged to both days in proportion. A ship still out is charged up to now, at its rate. A hire
  released by hand (9 November) left only its words: its end is the release's time.
- **Each hire is one of three kinds**: a voyage that trained (it reached the sea and trained for more than ten
  minutes), one that never trained (a box that died fitting out, a voyage that sank in its first minutes, a
  hire recalled), and a smoke test (the GPU checks, `smoke-*`).
- **The buckets** are hours, days and months of this Mac's own clock, and weeks of the budget's own clock
  (Monday 00:00 UTC to Sunday, as S5's `weekly_budget` and S3's `week_spent` count them), so a week's bar is
  the same number the budget is held to.

This Mac's own electricity is not measured and not here; nor is anything paid outside the spend log.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

BYS = {
    # by: (how many buckets back, what a bucket is)
    "hour": (48, "the last 48 hours, this Mac's clock"),
    "day": (30, "the last 30 days, this Mac's clock"),
    "week": (12, "the last 12 weeks, Monday to Sunday UTC as the budget counts them"),
    "month": (12, "the last 12 months, this Mac's clock"),
}
KINDS = ("trained", "never_trained", "smoke")
TRAINED_S = 600.0  # a voyage that trained less than this after reaching the sea never really trained


def _ts(at) -> float | None:
    try:
        return datetime.fromisoformat(str(at)).timestamp()
    except (TypeError, ValueError):
        return None


def hires(log: list[dict], now: float) -> list[dict]:
    """One row a hire: {instance, name, gpu, kind, start, end, dph, cost, out}. The cost is the spend log's
    where it has one, else the hire's rate over its time."""
    hired = {r["instance"]: r for r in log if r.get("event") == "hired" and r.get("instance") is not None}
    released = {r["instance"]: r for r in log if r.get("event") == "released" and r.get("instance") is not None}
    seas = {r["instance"]: r for r in log if r.get("event") == "at sea" and r.get("instance") is not None}
    out = []
    for inst in dict.fromkeys(list(hired) + list(released)):
        h, r = hired.get(inst) or {}, released.get(inst)
        start = h.get("started") or (r or {}).get("started")
        if not start:
            continue
        start = float(start)
        if r is None:
            end, still = now, True
        else:
            end, still = float(r.get("ended") or _ts(r.get("at")) or start), False
        end = max(start, end)
        dph = float(h.get("dph") or (r or {}).get("dph") or 0.0)
        cost = float(r["cost"]) if r is not None and r.get("cost") is not None else (end - start) / 3600 * dph
        rid = str(h.get("run_id") or (r or {}).get("run_id") or "")
        if rid.startswith("smoke"):
            kind = "smoke"
        else:
            train = (r or {}).get("train_s")
            sea = _ts(seas[inst].get("at")) if inst in seas else None
            if train is not None:
                trained = float(train) >= TRAINED_S
            elif sea is not None:
                trained = end - sea >= TRAINED_S
            else:  # before the charter wrote `at sea` (8-9 November): a voyage home with a rate trained
                trained = bool((r or {}).get("tokens_per_s")) or str((r or {}).get("status") or "") in ("home", "overran")
            kind = "trained" if (trained or still and sea is not None) else "never_trained"
        out.append({"instance": inst, "name": h.get("name") or (r or {}).get("name") or rid[:12] or f"instance {inst}",
                    "preset": h.get("preset") or (r or {}).get("preset") or "",
                    "run_id": rid,
                    "owner": h.get("owner") or (r or {}).get("owner"),
                    "provider": h.get("provider") or (r or {}).get("provider") or "vast",
                    "cost_aud": float((r or {}).get("cost_aud")) if (r or {}).get("cost_aud") is not None else None,
                    "gpu": h.get("gpu") or (r or {}).get("gpu") or "–", "kind": kind, "start": start, "end": end,
                    "dph": dph, "cost": cost, "out": still, "no_cost": r is not None and r.get("cost") is None,
                    "status": "out now" if still else str((r or {}).get("status") or (r or {}).get("why") or "released")})  # fmt: skip
    return sorted(out, key=lambda x: x["start"])


def _floor(t: float, by: str) -> datetime:
    """The start of the bucket `t` falls in."""
    if by == "week":
        d = datetime.fromtimestamp(t, UTC)
        d = datetime(d.year, d.month, d.day, tzinfo=UTC)
        return d - timedelta(days=d.weekday())
    d = datetime.fromtimestamp(t).astimezone()
    if by == "hour":
        return d.replace(minute=0, second=0, microsecond=0)
    if by == "day":
        return d.replace(hour=0, minute=0, second=0, microsecond=0)
    return d.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _next(d: datetime, by: str) -> datetime:
    if by == "hour":
        return d + timedelta(hours=1)
    if by == "day":
        return (d + timedelta(days=1, hours=2)).replace(hour=0)  # across a change of the clocks
    if by == "week":
        return d + timedelta(days=7)
    return (d.replace(day=28) + timedelta(days=4)).replace(day=1)


def _label(d: datetime, by: str) -> str:
    if by == "hour":
        return d.strftime("%d %b %H:00")
    if by == "day":
        return d.strftime("%a %d %b")
    if by == "week":
        return "week of " + d.strftime("%d %b")
    return d.strftime("%B %Y")


def buckets(rows: list[dict], by: str, now: float) -> list[dict]:
    """The spend in each bucket, back from now (`BYS`), each hire's cost spread over its hired time. Starts at the
    first bucket anything was spent in, so a short history is not a long row of empty bars."""
    n, _ = BYS[by]
    last = _floor(now, by)
    first = last
    for _ in range(n - 1):
        first = _floor(first.timestamp() - 1, by)
    if rows:
        first = max(first, _floor(min(r["start"] for r in rows), by))
    edges = [first]
    while edges[-1] <= last:
        edges.append(_next(edges[-1], by))
    out = []
    for a, b in zip(edges, edges[1:], strict=False):
        lo, hi = a.timestamp(), b.timestamp()
        row = {"start": a.isoformat(timespec="minutes"), "label": _label(a, by), "now": lo <= now < hi,
               **{k: 0.0 for k in KINDS}, "hours": 0.0, "hires": 0}  # fmt: skip
        for r in rows:
            span = r["end"] - r["start"]
            got = max(0.0, min(hi, r["end"]) - max(lo, r["start"]))
            if span <= 0:  # a hire released in the same second: all of it where it began
                got, share = (1.0, 1.0) if lo <= r["start"] < hi else (0.0, 0.0)
            else:
                share = got / span
            if share > 0:
                row[r["kind"]] += r["cost"] * share
                row["hours"] += got / 3600 if span > 0 else 0.0
            if lo <= r["start"] < hi:
                row["hires"] += 1
        row["total"] = sum(row[k] for k in KINDS)
        out.append(row)
    return out


def payload(by: str = "day", now: float | None = None) -> dict:
    """The Cost tab: the spend in buckets of `by`, the headline figures, the budget and the costliest hires."""
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s3_control import purser
    from nothingup.viable.s5_policy import charter as s5

    by = by if by in BYS else "day"
    now = time.time() if now is None else now
    log = s3.log()
    rows = hires(log, now)
    terms = s5.terms()

    def spent(since: float) -> float:
        total = 0.0
        for r in rows:
            span = r["end"] - r["start"]
            got = max(0.0, r["end"] - max(since, r["start"]))
            total += r["cost"] * (got / span if span > 0 else (1.0 if r["start"] >= since else 0.0))
        return total

    hour, day, month = (_floor(now, k).timestamp() for k in ("hour", "day", "month"))
    week = s3.week_start(datetime.fromtimestamp(now, UTC)).timestamp()
    cycle = purser.cycle_start(now, terms)
    by_kind = {k: sum(r["cost"] for r in rows if r["kind"] == k) for k in KINDS}
    by_gpu: dict[str, dict] = {}
    for r in rows:
        g = by_gpu.setdefault(r["gpu"], {"gpu": r["gpu"], "cost": 0.0, "hires": 0, "hours": 0.0, "never_trained": 0.0})
        g["cost"] += r["cost"]
        g["hires"] += 1
        g["hours"] += (r["end"] - r["start"]) / 3600
        if r["kind"] == "never_trained":
            g["never_trained"] += r["cost"]
    weekly = float(terms.get("weekly_budget", 0.0))
    week_spent = spent(week)
    try:
        counted = float(s3.week_spent(datetime.fromtimestamp(now, UTC)))
    except Exception:  # noqa: BLE001 - the budget's own figure cannot be read: say nothing of it
        counted = None
    return {
        "at": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
        "by": by, "about": BYS[by][1],
        "buckets": buckets(rows, by, now),
        "now": {"hour": spent(hour), "day": spent(day), "week": week_spent, "month": spent(month),
                "cycle": spent(cycle), "all": sum(r["cost"] for r in rows)},
        "budget": {"weekly": weekly, "week_left": max(0.0, weekly - week_spent), "voyage": float(terms["voyage_budget"]) if terms.get("voyage_budget") else None,
                   # what S3 holds the budget to: released hires' logged costs and the ships out. A ship released
                   # by hand (9 November) logged no cost, so it is in the spend above and not in this
                   "counted": counted, "uncounted": [{"name": r["name"], "gpu": r["gpu"], "cost": r["cost"], "status": r["status"]}
                                                     for r in rows if r["start"] >= week and r.get("no_cost")],
                   "cycle_hours": float(terms.get("cycle_hours", 24.0)), "week_starts": datetime.fromtimestamp(week).astimezone().isoformat(timespec="minutes")},
        "by_kind": by_kind,
        "by_gpu": sorted(by_gpu.values(), key=lambda g: -g["cost"]),
        "out": [{"name": r["name"], "gpu": r["gpu"], "dph": r["dph"], "cost": r["cost"], "since": datetime.fromtimestamp(r["start"]).astimezone().isoformat(timespec="minutes")} for r in rows if r["out"]],
        "top": [{"name": r["name"], "gpu": r["gpu"], "kind": r["kind"], "cost": r["cost"], "hours": (r["end"] - r["start"]) / 3600,
                 "start": datetime.fromtimestamp(r["start"]).astimezone().isoformat(timespec="minutes"), "status": r["status"]}
                for r in sorted(rows, key=lambda r: -r["cost"])[:10]],
        "hires": len(rows),
    }  # fmt: skip


TRAINING_CATEGORIES = ("experiments", "pretraining", "posttraining")
SIZE_BUCKETS: tuple[tuple[str, str], ...] = (
    ("7m", "7M · Ned Kelly"),
    ("100m", "100M · Ned Kelly"),
    ("500m", "500M · Fred Emery"),
    ("other", "Micro / Other"),
)

_EXPERIMENT_TOKENS = (
    "screen",
    "probe",
    "ablat",
    "smoke",
    "speed",
    "lr1e",
    "lr3e",
    "control",
    "knockout",
    "test",
    "trial",
    "hull-screen",
)
_POSTTRAIN_TOKENS = (
    "decay",
    "soup",
    "rlvr",
    "grpo",
    "sft",
    "instruct",
    "reason",
    "chat",
    "midtrain",
    "topup",
    "fitout",
    "think",
    "tools",
    "game",
    "rl-",
    "-rl",
)


def classify_size_key(preset: str | None, name: str | None) -> str:
    """Bucket a hire into canonical Thorp ship size (`7m`, `100m`, `500m`, or `other`); the retired 300m's hires count as Fred Emery's."""
    p = str(preset or "").strip().lower()
    n = str(name or "").strip().lower()
    if p in ("100m",) or n.startswith(("100m", "ned-100m", "ned-kelly-100m")):
        return "100m"
    if p in ("7m", "9m") or n.startswith(("7m", "9m", "ned")):
        return "7m"
    if p in ("250m", "300m", "500m", "0.5b") or n.startswith(("500m", "300m", "250m", "fred", "emery", "stafford")):
        return "500m"
    return "other"


def classify_training_category(name: str | None, kind: str | None, preset: str | None) -> str:
    """Classify a hire into `experiments`, `pretraining`, or `posttraining`."""
    n = str(name or "").strip().lower()
    p = str(preset or "").strip().lower()
    k = str(kind or "").strip().lower()
    if k == "smoke" or p in ("300k", "1m") or any(tok in n for tok in _EXPERIMENT_TOKENS):
        return "experiments"
    if any(tok in n for tok in _POSTTRAIN_TOKENS):
        return "posttraining"
    if k == "never_trained":
        return "experiments"
    return "pretraining"


def _month_bounds(month_str: str | None, now: float) -> tuple[str, str, float, float]:
    """Return `(YYYY-MM, 'Month YYYY', start_ts, end_ts)` in local timezone."""
    local_now = datetime.fromtimestamp(now).astimezone()
    target = local_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if month_str:
        try:
            parts = month_str.strip().split("-")
            if len(parts) == 2:
                target = target.replace(year=int(parts[0]), month=int(parts[1]), day=1)
        except ValueError:
            pass
    nxt = _next(target, "month")
    return target.strftime("%Y-%m"), target.strftime("%B %Y"), target.timestamp(), nxt.timestamp()


def _owned_run_ids_and_teaching_events(username: str) -> tuple[set[str], list[dict]]:
    """Return `(owned_run_ids, synthetic_teaching_spend_events)` strictly owned by `username` in Postgres."""
    from sqlalchemy import text

    from nothingup.viable import store

    owned_ids: set[str] = set()
    teach_events: list[dict] = []
    if not username:
        return owned_ids, teach_events
    try:
        with store.session() as s:
            spec_rows = s.execute(
                text("SELECT run_id FROM fleet.run_specs WHERE created_by = :u"),
                {"u": username},
            ).scalars().all()
            owned_ids.update(str(x) for x in spec_rows if x)

            q_rows = s.execute(
                text("SELECT spec_id FROM metasystem.s2_queue_lines WHERE owner_username = :u AND spec_id IS NOT NULL"),
                {"u": username},
            ).scalars().all()
            owned_ids.update(str(x) for x in q_rows if x)

            t_rows = (
                s.execute(
                    text(
                        "SELECT job_id, student_class_id, teacher_id, provider, status, spent_usd, "
                        "created_at, dispatched_at, finished_at "
                        "FROM fleet.teaching_jobs "
                        "WHERE owner_username = :u AND COALESCE(spent_usd, 0) > 0"
                    ),
                    {"u": username},
                )
                .mappings()
                .all()
            )
            for idx, tr in enumerate(t_rows, start=1):
                jid = str(tr["job_id"])
                owned_ids.add(f"errand-teach-{jid.lower()}")
                st_dt = tr.get("dispatched_at") or tr.get("created_at")
                en_dt = tr.get("finished_at") or st_dt
                if st_dt is None:
                    continue
                st_ts = float(st_dt.timestamp())
                en_ts = max(st_ts + 1.0, float(en_dt.timestamp()) if en_dt is not None else st_ts + 60.0)
                inst_id = -100_000 - idx
                cls = str(tr.get("student_class_id") or "70m")
                spent_u = float(tr.get("spent_usd") or 0.0)
                prov = str(tr.get("provider") or "vast")
                name = f"teach-{cls}-{jid[:8].lower()}"
                teach_events.append(
                    {
                        "event": "hired",
                        "instance": inst_id,
                        "run_id": f"teach-{jid}",
                        "name": name,
                        "preset": cls,
                        "gpu": "H100",
                        "dph": 0.0,
                        "started": st_ts,
                        "owner": username,
                        "provider": prov,
                    }
                )
                teach_events.append(
                    {
                        "event": "released",
                        "instance": inst_id,
                        "run_id": f"teach-{jid}",
                        "name": name,
                        "preset": cls,
                        "gpu": "H100",
                        "dph": 0.0,
                        "started": st_ts,
                        "ended": en_ts,
                        "cost": spent_u,
                        "train_s": max(600.0, en_ts - st_ts),
                        "status": str(tr.get("status") or "completed"),
                        "owner": username,
                        "provider": prov,
                    }
                )
    except Exception:  # noqa: BLE001
        pass
    return owned_ids, teach_events


def _filter_spend_log_for_user(raw_log: list[dict], username: str | None, *, is_operator: bool, owned_ids: set[str], explicit_log: bool) -> list[dict]:
    """Isolate multi-tenant spend events so Founders & Learners never see other tenants' or fleet-wide Vast.ai runs."""
    if not username:
        return [] if not explicit_log else list(raw_log)
    # First map instance -> resolved owner across hired/released pairs
    inst_owner: dict[object, str] = {}
    inst_run_id: dict[object, str] = {}
    for ev in raw_log:
        inst = ev.get("instance")
        if inst is None:
            continue
        if ev.get("owner"):
            inst_owner[inst] = str(ev["owner"])
        if ev.get("run_id"):
            inst_run_id[inst] = str(ev["run_id"])

    kept: list[dict] = []
    for ev in raw_log:
        inst = ev.get("instance")
        ev_owner = str(ev.get("owner") or (inst_owner.get(inst) if inst is not None else "") or "").strip()
        rid = str(ev.get("run_id") or (inst_run_id.get(inst) if inst is not None else "") or "").strip()
        if explicit_log:
            # Explicit unit-test logs: include unowned synthetic rows or rows owned by `username`, exclude other users.
            if not ev_owner or ev_owner == username:
                kept.append(ev)
        elif is_operator:
            # Fleet operators see unowned house fleet runs + their own runs, never another named tenant's private runs.
            if not ev_owner or ev_owner == username or (rid and rid in owned_ids):
                kept.append(ev)
        else:
            # Founders & Learners strictly see ONLY runs they explicitly own.
            if ev_owner == username or (rid and rid in owned_ids):
                kept.append(ev)
    return kept


def training_quota_payload(
    username: str | None,
    month: str | None = None,
    now: float | None = None,
    log: list[dict] | None = None,
    profile: dict[str, object] | None = None,
) -> dict:
    """Monthly training credit quota & breakdown (AUD + USD, isolated per tenant, with Australian DC sponsor badge)."""
    from nothingup.app.dash import auth
    from nothingup.viable import pricing
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import sponsor_pools

    now = time.time() if now is None else now
    prof = profile if profile is not None else auth.user_profile(username)
    role = str(prof.get("role") or "learner").strip().lower()
    is_op = auth.is_operator_role(role)
    fx = pricing.usd_to_aud_rate()
    sponsor = sponsor_pools.pool_for_profile(prof)

    quota_usd = float(prof.get("monthly_credit_usd") or 0.0)
    if sponsor is not None and role in ("founder", "sovereign"):
        quota_aud = float(sponsor.get("per_founder_monthly_aud") or 500.0)
    else:
        quota_aud = round(quota_usd * fx, 2)

    if log is not None:
        raw_log = _filter_spend_log_for_user(log, username, is_operator=is_op, owned_ids=set(), explicit_log=True)
    elif username:
        owned_ids, teach_events = _owned_run_ids_and_teaching_events(username)
        base_events = _filter_spend_log_for_user(s3.log(), username, is_operator=is_op, owned_ids=owned_ids, explicit_log=False)
        existing_rids = {str(e.get("run_id") or "") for e in base_events}
        extra_teach = [e for e in teach_events if str(e.get("run_id") or "") not in existing_rids]
        raw_log = base_events + extra_teach
    else:
        raw_log = []
    rows = hires(raw_log, now)

    # Collect all months that have spend plus the current month.
    cur_month_key = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m")
    month_set = {cur_month_key}
    for r in rows:
        month_set.add(datetime.fromtimestamp(r["start"]).astimezone().strftime("%Y-%m"))
    available_months = sorted(month_set, reverse=True)

    month_key, month_label, lo, hi = _month_bounds(month, now)

    by_category: dict[str, dict[str, float | int]] = {
        c: {"spent_usd": 0.0, "spent_aud": 0.0, "hires": 0, "hours": 0.0} for c in TRAINING_CATEGORIES
    }
    by_size_map: dict[str, dict[str, object]] = {
        k: {
            "size_key": k,
            "label": label,
            "experiments_usd": 0.0,
            "pretraining_usd": 0.0,
            "posttraining_usd": 0.0,
            "total_usd": 0.0,
            "experiments_aud": 0.0,
            "pretraining_aud": 0.0,
            "posttraining_aud": 0.0,
            "total_aud": 0.0,
            "hires": 0,
            "hours": 0.0,
        }
        for k, label in SIZE_BUCKETS
    }
    month_runs: list[dict[str, object]] = []
    spent_total = 0.0
    spent_aud_total = 0.0

    for r in rows:
        span = r["end"] - r["start"]
        got = max(0.0, min(hi, r["end"]) - max(lo, r["start"]))
        if span <= 0:
            share = 1.0 if lo <= r["start"] < hi else 0.0
        else:
            share = got / span
        if share <= 0.0:
            continue

        cost_share = float(r["cost"]) * share
        native_aud = r.get("cost_aud")
        aud_share = (float(native_aud) * share) if native_aud is not None else (cost_share * fx)
        hours_share = (got / 3600.0) if span > 0 else 0.0
        size_key = classify_size_key(r.get("preset"), r.get("name"))
        category = classify_training_category(r.get("name"), r.get("kind"), r.get("preset"))

        spent_total += cost_share
        spent_aud_total += aud_share
        cat_row = by_category[category]
        cat_row["spent_usd"] = float(cat_row["spent_usd"]) + cost_share
        cat_row["spent_aud"] = float(cat_row["spent_aud"]) + aud_share
        cat_row["hires"] = int(cat_row["hires"]) + 1
        cat_row["hours"] = float(cat_row["hours"]) + hours_share

        sz = by_size_map[size_key]
        col = f"{category}_usd"
        col_aud = f"{category}_aud"
        sz[col] = float(sz[col]) + cost_share
        sz["total_usd"] = float(sz["total_usd"]) + cost_share
        sz[col_aud] = float(sz[col_aud]) + aud_share
        sz["total_aud"] = float(sz["total_aud"]) + aud_share
        sz["hires"] = int(sz["hires"]) + 1
        sz["hours"] = float(sz["hours"]) + hours_share

        month_runs.append(
            {
                "name": str(r["name"]),
                "instance": int(r["instance"]),
                "gpu": str(r["gpu"]),
                "provider": str(r.get("provider") or "vast"),
                "size_key": size_key,
                "category": category,
                "cost_usd": round(cost_share, 4),
                "cost_aud": round(aud_share, 4),
                "hours": round(hours_share, 3),
                "status": str(r["status"]),
                "started": datetime.fromtimestamp(r["start"]).astimezone().isoformat(timespec="minutes"),
            }
        )

    # Round totals cleanly for presentation
    for c in TRAINING_CATEGORIES:
        by_category[c]["spent_usd"] = round(float(by_category[c]["spent_usd"]), 4)
        by_category[c]["spent_aud"] = round(float(by_category[c]["spent_aud"]), 4)
        by_category[c]["hours"] = round(float(by_category[c]["hours"]), 3)

    by_size_list: list[dict[str, object]] = []
    for k, _ in SIZE_BUCKETS:
        sz = by_size_map[k]
        if k == "other" and int(sz["hires"]) == 0:
            continue
        sz["experiments_usd"] = round(float(sz["experiments_usd"]), 4)
        sz["pretraining_usd"] = round(float(sz["pretraining_usd"]), 4)
        sz["posttraining_usd"] = round(float(sz["posttraining_usd"]), 4)
        sz["total_usd"] = round(float(sz["total_usd"]), 4)
        sz["experiments_aud"] = round(float(sz["experiments_aud"]), 4)
        sz["pretraining_aud"] = round(float(sz["pretraining_aud"]), 4)
        sz["posttraining_aud"] = round(float(sz["posttraining_aud"]), 4)
        sz["total_aud"] = round(float(sz["total_aud"]), 4)
        sz["hours"] = round(float(sz["hours"]), 3)
        by_size_list.append(sz)

    month_runs.sort(key=lambda x: str(x["started"]), reverse=True)
    spent_rounded = round(spent_total, 4)
    remaining_usd = round(max(0.0, quota_usd - spent_total), 4)
    utilization_pct = round((spent_total / quota_usd * 100.0), 1) if quota_usd > 0 else 0.0

    spent_aud_rounded = round(spent_aud_total, 4)
    remaining_aud = round(max(0.0, quota_aud - spent_aud_total), 4)
    utilization_aud_pct = round((spent_aud_total / quota_aud * 100.0), 1) if quota_aud > 0 else 0.0

    return {
        "username": prof.get("username"),
        "role": prof.get("role") or "learner",
        "role_label": prof.get("role_label") or "Learner",
        "month": month_key,
        "month_label": month_label,
        "available_months": available_months,
        "currency": "AUD",
        "usd_to_aud": fx,
        "quota_usd": round(quota_usd, 2),
        "spent_usd": spent_rounded,
        "remaining_usd": remaining_usd,
        "utilization_pct": utilization_pct,
        "quota_aud": round(quota_aud, 2),
        "spent_aud": spent_aud_rounded,
        "remaining_aud": remaining_aud,
        "utilization_aud_pct": utilization_aud_pct,
        "sponsor": sponsor,
        "by_category": by_category,
        "by_size": by_size_list,
        "runs": month_runs,
    }
