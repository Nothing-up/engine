"""S3: the purser, who decides which waters each queued voyage sails in: this Mac (local) or a GPU hired from
Vast.ai (foreign). The aim is to clear the backlog soonest within S5's money (DECISIONS.md, "The purser",
8 November, Justin: "Accept all five"; built 12 November, Justin: "We need to build the router").

S2 (lanes.py) keeps the lanes from colliding and chooses nothing. The purser is the resource bargain above it.

**What it decides:** for each queued voyage whose expedition may sail abroad (S5's `foreign_expeditions`),
local or foreign, and on which GPU class. **What it never touches:** the order (the queue's order is Justin's
priority, and a line never sails before one written above it in the same waters); a `cmd:`, `wait:` or
`hold:` line; a line pinned with `mac:` or `vast:`; a spec whose `model.backend` already says where it sails.
Nothing behind a `hold:` is routed either: the hold is a sign-off, and sending its lines abroad would be going
around it.

**How** (greedy list scheduling, explainable line by line): walk the queue in order, keeping when each Mac seat
and each hired ship comes free. For each eligible voyage, estimate:

- *local:* when a Mac seat is free (and what it reads from is home), plus its time here (the queue page's own
  clock, dash/timing.RunTimes: the median of like voyages);
- *foreign:* when a ship is free, plus its time here divided by the class's **measured** speed-up for that
  size, plus the class's **measured** overhead (set-up and home: s4 hires.setup, the median of its last hires
  that sailed; S5's constant only where nothing has been measured), priced at the market's last price.

It sails abroad when it comes home sooner by the margin (`margin_hours` and `margin_fraction` of its wait), its
cost keeps one voyage's budget, and the spend planned so far stays within the **cycle's allowance** (what is left
of the week's budget spread over the planning cycles left in it: S5's `cycle_hours`, twelve, so Monday cannot spend
Sunday's money; twenty-four gives the day's allowance this began with). A hire is counted against the allowance at
its quote times S5's `overrun` (12 November: "it charges every hire at one and a half times its quote"), so the
ceiling holds even if every ship is brought home at its deadline. Otherwise it stays local.

**Since 19 November the lead is step against step** where both step rates are measured, the readings charged at
this Mac's pace (`speedups`, `step_lead`): a box's wall clock had counted its readings and set-up as its speed.

**The speed-up is measured, or carried from a measured size** (12 November, Justin: "the purser rule is wrong":
until then a size no class had sailed stayed on the Mac). See `speedups`; the rest of this paragraph is the measured
case. A class's measured rate on a size (s4 market.throughput, from the
spend log) over this Mac's *best* rate on that size (any finished MLX voyage). Taking the Mac's best errs slow:
on 12 November the 4090's 9m rate was measured on the old 9m shape, and the v0.0.6 9m runs a third as fast here
per token, so the GPU's true lead on it is larger than the purser counts. A size the class has not sailed takes
its lead at the nearest size it has (the call's reason says "estimated"); a class that has sailed nothing has no
speed-up, and nothing goes to it. The quote at the hire stays cautious (s4 market.price: an unmeasured size is
priced no faster than this Mac), so a first voyage at a new size is given the Mac's own time before its deadline.

**Modes** (S5's `purser` term): `off`; `advisory`, which writes its call beside each line (metasystem.s3_allocations, the
queue page) and routes nothing; `routing`, which sends the lines it calls foreign to the Vast lane. Advisory came
first, as decided. The account's credit is not the purser's to check: the charter's own gate refuses a hire the
credit cannot cover, and a line the purser sent abroad that fails there comes back to the Mac (lanes.py).
"""

from __future__ import annotations

import contextlib
import math
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

PLAN_EVERY_S = 300.0  # the coordinator re-plans at most this often while nothing changes
DEFAULT_CMD_MIN = 30.0  # a command with no time of its own (the queue page shows it as "no time")


@dataclass
class Call:
    """The purser's call on one queued line."""

    line: str
    name: str | None
    run_id: str | None
    expedition: str | None
    waters: str  # local or foreign
    reason: str
    gpu: str | None = None
    local_min: float | None = None
    local_home_min: float | None = None  # minutes from now until home, sailing here
    foreign_min: float | None = None
    foreign_home_min: float | None = None
    cost: float | None = None
    allowance: float | None = None
    eligible: bool = False  # a voyage the purser may move (whatever it called)

    def key(self) -> tuple:
        """What makes a call a different call (for the record: a row only when this changes)."""
        return (self.waters, self.gpu)


@dataclass
class World:
    """What the plan is made against, read once (so the plan itself is a pure function, and testable)."""

    now: float  # seconds since the epoch
    terms: dict  # S5's charter terms in force
    week_spent: float
    speedups: dict[tuple[str, str], float]  # (gpu, preset): the class's measured lead over this Mac
    prices: dict[str, float]  # gpu: dollars an hour, the market's last read (else the terms' ceiling)
    mac_free: list[float]  # when each Mac seat is free (seconds since the epoch)
    ship_free: list[float]  # when each ship the terms allow is free
    home_at: dict[str, float] = field(default_factory=dict)  # voyages at sea: when each is home, by name
    foreign_ok: bool = True  # the Vast lane is enabled and has a key
    setup_min: dict[str, float] = field(default_factory=dict)  # gpu: its measured overhead (set-up and home), minutes
    reserve: float = 1.0  # a hire counts against the allowance at its cost times this (S5's overrun)
    cycle_spent: float = 0.0  # dollars the hires of the cycle now running have cost so far (inside week_spent)
    cycle_held: float = 0.0  # and what is still held for the ships out: their quotes times the reserve, less that
    two_at_once: frozenset = frozenset({"300k"})  # presets that may share the Mac with a second of their size
    estimated: dict = field(default_factory=dict)  # (gpu, preset): the measured size its speed-up was carried from


def weekly_only(terms: dict) -> bool:
    """S5's `budget_release` is `week`: the week's budget is the one ceiling, released whole, not a cycle at a time
    (12 November, Justin: "the daily limit on vast is overkill, i prefer just the weekly limit"). A world whose
    terms name no release keeps the cycle's allowance, as it was built."""
    return str(terms.get("budget_release") or "cycle") == "week"


def _monday(now: float) -> float:
    """Monday 00:00 Brisbane, the spend log's week (23 November: was Monday 00:00 UTC, ten hours behind Justin's
    clock). The purser's grid must count the same week the money does, or the two grids disagree by ten hours
    every week: on a Sunday evening the old UTC grid was in its last cycle while `week_spent` had reset, and the
    whole week's budget could be committed again (24 November, the audit)."""
    from nothingup.viable.s3_control import charter as s3

    return s3.week_start(datetime.fromtimestamp(now, s3.BRISBANE)).timestamp()


def ceiling_words(terms: dict) -> str:
    """What the allowance is called in a call's reason (the cycle's turn counts the calls it held by these words)."""
    return "the week's budget" if weekly_only(terms) else "the cycle's allowance"


def allowance_at(t: float, w: World) -> float:
    """The money the purser may have committed by a voyage sailing at `t`: this week's remaining budget spread
    evenly over its planning cycles left (the one now running counted), so each cycle releases its share and what
    one does not spend the next may; a voyage planned into next week draws on next week's budget in the same way.
    A cycle is S5's `cycle_hours` (24 where the terms name none: the day's allowance). Under `budget_release:
    week` the whole of what is left of the week is released at once, and next week's whole budget from Monday."""
    weekly = float(w.terms.get("weekly_budget", 0.0))
    # what this cycle has already spent and holds comes off its own share: without that every re-plan after a
    # ship came home found a whole new share waiting (12 November: three 9m voyages called foreign in one cycle
    # whose share carried two), and the cycle's ceiling was only a ceiling on what was planned at once
    spent, held = max(0.0, float(w.cycle_spent)), max(0.0, float(w.cycle_held))
    remaining = max(0.0, weekly - float(w.week_spent) + spent)  # what was left of the week when this cycle began
    cycle = max(1.0, float(w.terms.get("cycle_hours", 24.0))) * 3600
    monday = _monday(w.now)  # the spend log's week: Monday 00:00 Brisbane (23 November)
    per_week = max(1, round(7 * 86400 / cycle))
    this = int((w.now - monday) // cycle)  # the cycle now running, counted from Monday 00:00 Brisbane
    left = max(1, per_week - this)
    k = max(0, int((t - monday) // cycle) - this)  # cycles from now until the voyage sails
    if weekly_only(w.terms):
        return max(0.0, remaining - spent - held) + (weekly if k >= left else 0.0)
    if k < left:
        return max(0.0, remaining * min(1.0, (k + 1) / left) - spent - held)
    return max(0.0, remaining - spent - held) + weekly * min(1.0, (k - left + 1) / per_week)


def cycle_start(now: float, terms: dict) -> float:
    """When the cycle now running began (cycles are counted from Monday 00:00 Brisbane, the spend log's week;
    24 November, the audit: the purser counted from Monday UTC, ten hours behind the money). Under
    `budget_release: week` the money's cycle is the week, so a ship hired last cycle and still out is held too."""
    cycle = max(1.0, float(terms.get("cycle_hours", 24.0))) * 3600
    monday = _monday(now)
    if weekly_only(terms):
        return monday
    return monday + int((now - monday) // cycle) * cycle


def cycle_money(log: list[dict], now: float, terms: dict) -> tuple[float, float]:
    """(spent, held) for the cycle now running, from S3's spend log: what its hires have cost so far (a ship still
    out at what it has run up), and what is still held for the ships out (each quote times S5's overrun, less
    what it has run up). A ship still out holds its quote whatever cycle hired it (24 November, the audit: one
    hired before Monday held nothing on Monday, and the whole week's allowance looked free beside it); its
    run-up counts in `spent` only from the cycle's start, where the log's own `week_spent` takes the rest."""
    start, reserve = cycle_start(now, terms), max(1.0, float(terms.get("overrun", 1.0)))
    gone = {r["instance"]: r for r in log if r["event"] == "released" and r.get("instance") is not None}
    spent = held = 0.0
    for h in log:
        if h["event"] != "hired" or h.get("instance") is None:
            continue
        began = float(h.get("started") or 0.0)
        r = gone.get(h["instance"])
        if r is not None:
            if began < start:
                continue  # released, and hired before this cycle: its cost is the earlier cycle's (in week_spent)
            cost = r.get("cost")
            if cost is None and r.get("at") and h.get("dph"):  # released by hand: its words only
                with contextlib.suppress(Exception):
                    cost = (datetime.fromisoformat(str(r["at"])).timestamp() - began) / 3600 * float(h["dph"])
            spent += float(cost or 0.0)
        else:
            rate = float(h.get("dph") or 0.0) + float(h.get("storage_dph") or 0.0)
            run_up = max(0.0, (now - began) / 3600) * rate
            run_up_here = max(0.0, (now - max(start, began)) / 3600) * rate
            spent += run_up_here
            held += max(0.0, float(h.get("quote") or 0.0) * reserve - run_up)
    return spent, held


def cycles_left(w: World) -> int:
    """The planning cycles left in this week, the one now running counted."""
    cycle = max(1.0, float(w.terms.get("cycle_hours", 24.0))) * 3600
    monday = _monday(w.now)  # the spend log's week: Monday 00:00 Brisbane (24 November, the audit)
    return max(1, max(1, round(7 * 86400 / cycle)) - int((w.now - monday) // cycle))


def _lead_words(w: World, gpu: str, preset: str | None, sp: float) -> str:
    """How a call's speed-up was known: measured on the size, or carried from the class's nearest measured size."""
    src = w.estimated.get((gpu, preset or ""))
    return f"estimated {sp:.1f}x, the lead measured on its {src}" if src else f"measured {sp:.1f}x"


def _fmt_h(minutes: float) -> str:
    return f"{minutes / 60:.1f} h"


def plan(lines: list, w: World, estimate, cmd_estimate, eligible) -> list[Call]:
    """The calls, one per queued line, in the queue's order.

    `lines` are lanes.Line objects (or anything with text, lane, kind, payload, spec, name, run_id, reads);
    `estimate(line) -> (minutes | None, source)` is the line's time on this Mac; `cmd_estimate(line) -> minutes`
    a command's; `eligible(line) -> (expedition, None) | (expedition, why not)` says whether the purser may move
    a voyage (the expedition allowed abroad, the line not pinned)."""
    from nothingup.viable.s4_intelligence import market

    t = w.terms
    mac = sorted(w.mac_free) or [w.now]
    ships = sorted(w.ship_free) or [w.now]
    home = dict(w.home_at)
    committed = 0.0
    held = False  # past a hold: nothing behind it is routed
    margin_h = float(t.get("margin_hours", 1.0))
    margin_f = float(t.get("margin_fraction", 0.25))
    from nothingup.viable.s5_policy.charter import voyage_cap

    voyage_budget = voyage_cap(t)  # None since 20 November: the week's allowance below is the only ceiling
    const_min = 60.0 * _setup_hours()  # S5's constant, for a class with no measurement in the world
    overhead = lambda gpu: float(w.setup_min.get(gpu, const_min))  # noqa: E731
    reserve = max(1.0, float(w.reserve or 1.0))
    out: list[Call] = []

    def ready(ln) -> float:
        return max([w.now] + [home[r] for r in (getattr(ln, "reads", None) or []) if r in home])

    def sail_here(dur: float, after: float, preset: str | None) -> float:
        """Take a Mac seat (the coordinator's capacity rule: a 300k may share, anything else takes the lane)."""
        if preset in w.two_at_once and len(mac) > 1:
            i = min(range(len(mac)), key=lambda k: mac[k])
            start = max(mac[i], after)
            mac[i] = start + dur * 60
            return mac[i]
        start = max(max(mac), after)
        for k in range(len(mac)):
            mac[k] = start + dur * 60
        return start + dur * 60

    for ln in lines:
        kind = getattr(ln, "kind", "spec")
        text = ln.text
        if kind == "hold":
            if getattr(ln, "lane", "mac") == "mac":
                # 24 November (VSM audit #4): `held = True` already blocks routing everything behind a hold;
                # keep `mac` seat times finite so local ETAs and `mac_done_h` stay readable instead of 0.0 h.
                held = True
            out.append(Call(text, None, None, None, "local", "a hold: nothing behind it is moved"))
            continue
        if kind == "wait":
            until = home.get(ln.payload, w.now)
            mac[:] = [max(m, until) for m in mac]
            out.append(Call(text, None, None, None, "local", f"waits for {ln.payload}"))
            continue
        if kind in ("cmd", "intelligence"):
            dur = float(cmd_estimate(ln) or DEFAULT_CMD_MIN)
            end = sail_here(dur, w.now, None)
            out.append(Call(text, None, None, None, "local", "a command runs here", local_min=dur,
                            local_home_min=_mins(end, w.now)))  # fmt: skip
            continue
        preset = str(((getattr(ln, "spec", None) or {}).get("model") or {}).get("preset") or "") or None
        local_min, _src = estimate(ln)
        exp, why_not = eligible(ln)
        if getattr(ln, "lane", "mac") != "mac":  # pinned abroad (`vast:` or a torch spec): it takes a ship
            dur, gpu, est_cost = _foreign_pinned(local_min, preset, w, const_min)
            i = min(range(len(ships)), key=lambda k: ships[k])
            start = max(ships[i], ready(ln))
            ships[i] = start + (dur or 0) * 60
            if est_cost is not None:
                # 24 November (VSM audit #4): pinned foreign spend counts against the remaining allowance
                committed += est_cost * reserve
            if ln.name:
                home[ln.name] = ships[i]
            out.append(Call(text, ln.name, ln.run_id, exp, "foreign", "pinned to the Vast lane",
                            gpu=gpu, foreign_min=dur, foreign_home_min=_mins(ships[i], w.now), cost=est_cost))  # fmt: skip
            continue
        if local_min is None:
            end = sail_here(0.0, ready(ln), preset)
            out.append(Call(text, ln.name, ln.run_id, exp, "local", "no time to plan it by (it stays here)"))
            continue
        local_start = max(max(mac) if preset not in w.two_at_once or len(mac) == 1 else min(mac), ready(ln))
        local_home = local_start + local_min * 60
        reason = None
        if held:
            reason = "behind a hold"
        elif why_not:
            reason = why_not
        elif not w.foreign_ok:
            reason = "the Vast lane cannot hire (disabled, or no key)"
        best = None
        if reason is None:
            for gpu, price in w.prices.items():
                sp = w.speedups.get((gpu, preset or ""))
                if not sp or sp <= 1.0:
                    continue
                dur = local_min / sp + overhead(gpu)
                i = min(range(len(ships)), key=lambda k: ships[k])
                start = max(ships[i], ready(ln))
                # the GPU's hours, and the disk and the line that Vast.ai bills apart from them (12 November)
                extra = market.extras(market.TYPICAL, dur / 60, float(w.terms.get("disk_gb") or 0.0))["extra_cost"]
                cand = {"gpu": gpu, "dur": dur, "home": start + dur * 60, "start": start, "seat": i,
                        "cost": dur / 60 * price + extra, "speedup": sp}  # fmt: skip
                if best is None or (cand["home"], cand["cost"]) < (best["home"], best["cost"]):
                    best = cand
            if best is None:
                # measured and slower is not the same as never measured (12 November: the 4090 ran a 300k at
                # 0.46 of this Mac's speed, and the reason still said no speed-up had been measured)
                slow = sorted(((w.speedups[(g, preset or "")], g) for g in w.prices if (g, preset or "") in w.speedups), reverse=True)
                if slow:
                    sp, g = slow[0]
                    reason = f"no GPU class is faster than this Mac at {preset}: the best, the {g}, runs at {sp:.2f}x"
                else:
                    reason = f"no GPU class has a measured speed-up at {preset} yet"
        call = Call(text, ln.name, ln.run_id, exp, "local", "", local_min=local_min,
                    local_home_min=_mins(local_home, w.now), eligible=reason is None)  # fmt: skip
        if best is not None:
            gain = (local_home - best["home"]) / 60
            wait = (local_home - w.now) / 60
            allow = allowance_at(best["start"], w) - committed
            call.gpu, call.foreign_min = best["gpu"], best["dur"]
            call.foreign_home_min, call.cost, call.allowance = _mins(best["home"], w.now), best["cost"], allow
            if voyage_budget is not None and best["cost"] > voyage_budget:
                reason = f"abroad it would cost ${best['cost']:.2f}, over one voyage's ${voyage_budget:.2f}"
            elif best["cost"] * reserve > allow:
                held = f" (counted at ${best['cost'] * reserve:.2f}, the quote times the overrun)" if reserve > 1 else ""
                reason = f"abroad it would cost ${best['cost']:.2f}{held}, over the ${allow:.2f} left in {ceiling_words(w.terms)}"
            elif gain < margin_h * 60 or gain < margin_f * wait:
                reason = (f"abroad it is home only {_fmt_h(max(gain, 0))} sooner (the margin is {margin_h:g} h "
                          f"and {margin_f:.0%} of its {_fmt_h(wait)} wait)")  # fmt: skip
            else:
                call.waters = "foreign"
                call.reason = (f"foreign: home {_fmt_h(gain)} sooner on an {best['gpu']} for ${best['cost']:.2f}, "
                               f"inside the ${allow:.2f} {ceiling_words(w.terms)} has left ("
                               f"{_lead_words(w, best['gpu'], preset, best['speedup'])})")  # fmt: skip
                committed += best["cost"] * reserve
                ships[best["seat"]] = best["home"]
                if ln.name:
                    home[ln.name] = best["home"]
        if call.waters == "local":
            call.reason = f"local: {reason}" if reason else "local"
            end = sail_here(local_min, ready(ln), preset)
            call.local_home_min = _mins(end, w.now)
            if ln.name:
                home[ln.name] = end
        out.append(call)
    return out


def _mins(t: float, now: float) -> float | None:
    return None if math.isinf(t) else max(0.0, (t - now) / 60)


def _foreign_minutes(local_min, preset, w: World, const_min: float) -> float | None:
    """A pinned voyage's time abroad, for the ships' schedule: at the best measured class (with that class's
    measured overhead), else as here."""
    dur, _gpu, _cost = _foreign_pinned(local_min, preset, w, const_min)
    return dur


def _foreign_pinned(local_min, preset, w: World, const_min: float) -> tuple[float | None, str | None, float | None]:
    """(minutes, gpu, estimated_cost) for a pinned foreign voyage so its spend is reserved in `committed`."""
    from nothingup.viable.s4_intelligence import market

    if local_min is None:
        return None, None, None
    sps = [(sp, g) for (g, p), sp in w.speedups.items() if p == (preset or "") and g in w.prices and sp > 0]
    if sps:
        sp, g = max(sps)
        dur = local_min / sp + float(w.setup_min.get(g, const_min))
        price = float(w.prices[g])
        extra = market.extras(market.TYPICAL, dur / 60, float(w.terms.get("disk_gb") or 0.0))["extra_cost"]
        return dur, g, dur / 60 * price + extra
    dur = local_min + const_min
    if w.prices:
        g = min(w.prices, key=lambda k: w.prices[k])
        extra = market.extras(market.TYPICAL, dur / 60, float(w.terms.get("disk_gb") or 0.0))["extra_cost"]
        return dur, None, dur / 60 * float(w.prices[g]) + extra
    return dur, None, None


def _setup_hours() -> float:
    from nothingup.viable.s5_policy import charter as s5

    return float(s5.SETUP_HOURS)


# ---------------------------------------------------------------- reading the world (the store, the ledger)


def mode(terms: dict | None = None) -> str:
    from nothingup.viable.s5_policy import charter as s5

    m = str((terms or s5.terms()).get("purser") or "off")
    return m if m in s5.PURSER_MODES else "off"


def step_lead(step_ratio: float, share: float) -> float:
    """A voyage's whole lead abroad when only its training steps run faster there: its steps (`share` of its time
    here) at `step_ratio`, its readings and the rest at this Mac's pace (a box's readings measured no faster than
    the Mac's, and the slow ones are now left to the Mac: train.writers_deferred)."""
    share = min(1.0, max(0.0, share))
    return 1.0 / (share / step_ratio + (1.0 - share))


def speedups(terms: dict, mac_best: dict[str, float], estimated: dict | None = None,
             leads: dict[tuple[str, str], float] | None = None) -> dict[tuple[str, str], float]:  # fmt: skip
    """(gpu, preset): the class's measured lead on the size over this Mac. A size the class has not
    sailed takes the class's measured lead at its nearest measured size (12 November, Justin: "the purser rule is
    wrong", when every 300k and 1m line stayed on the Mac because only the 9m had sailed abroad). The lead is
    carried, not the rate: a rate scaled down by FLOPs from a bigger size overstates a GPU that a small model leaves
    mostly idle. A class that has sailed nothing gets nothing (no datasheet guesses). `estimated`, when given, is
    filled with {(gpu, preset): the measured size it was carried from}.

    The lead is step against step where it is measured (19 November, the training ROI analysis): `leads` is
    `step_leads`, each class's steps over this Mac's at the same shape, the readings at this Mac's pace. Until then a
    box's rate was the slower of its steps and its wall clock, readings and set-up included, against this Mac's best
    wall clock at any shape of the size: the 4090 measured 1.07x at the 9m, where its steps ran 16.7x this Mac's
    (85 ms against 1,423 at the same shape). A size with no step lead keeps the old wall-clock lead."""
    from nothingup.kernel.models import registry
    from nothingup.viable.s4_intelligence import market

    order = list(registry.PRESETS)
    out = {}
    for gpu in terms.get("gpus") or {}:
        measured = {}
        for preset, mac in mac_best.items():
            with contextlib.suppress(Exception):
                if (lead := (leads or {}).get((gpu, preset))) is not None:
                    measured[preset] = lead
                    continue
                tps = market.throughput(gpu, preset)
                if tps and mac:
                    measured[preset] = tps / mac
        out.update({(gpu, p): sp for p, sp in measured.items()})
        known = [p for p in measured if p in order]
        if not known:
            continue
        for preset in mac_best:
            if preset in measured or preset not in order:
                continue
            near = min(known, key=lambda p: (abs(order.index(p) - order.index(preset)), order.index(p)))
            out[(gpu, preset)] = measured[near]
            if estimated is not None:
                estimated[(gpu, preset)] = near
    return out


def mac_best_rates(rows: list[dict]) -> dict[str, float]:
    """This Mac's best wall-clock rate (tokens a second, readings and all) per preset, over finished MLX voyages
    of a real length (ten minutes or more, so a smoke test's warm-up cannot pass for a rate)."""
    import json

    best: dict[str, float] = {}
    for r in rows:
        if r.get("status") != "finished" or not r.get("tokens_seen") or not (r.get("wall_minutes") or 0) >= 10:
            continue
        try:
            m = (json.loads(r.get("spec_json") or "{}").get("model") or {})
        except ValueError:
            continue
        if (m.get("backend") or "mlx") != "mlx" or not m.get("preset"):
            continue
        rate = float(r["tokens_seen"]) / (float(r["wall_minutes"]) * 60)
        best[m["preset"]] = max(best.get(m["preset"], 0.0), rate)
    return best


MAC_STEPS_TTL_S = 3600.0  # the step rates move with the voyages that finish: read again at most hourly
MAC_STEPS_DAYS = 21  # the Mac's voyages they are read from: the last three weeks', this Mac as it is now
_MAC_STEPS: dict = {"at": float("-inf"), "leads": {}}


def step_shape(spec: dict) -> tuple | None:
    """What a step's time depends on (m6-training-throughput: the attention maps, layers x heads, and the pinned
    heads; the window and the batch): (layers, width, heads, kv_heads, context, batch tokens, pins, vocab), the
    preset's own shape filled in where the spec overrides nothing; None when it cannot be read."""
    try:
        from nothingup.kernel.models import registry

        m, o = spec.get("model") or {}, spec.get("optim") or {}
        cfg = registry.config(m["preset"], int((spec.get("tokeniser") or {}).get("vocab") or 2048), int(m["context"]),
                              layers=m.get("layers"), width=m.get("width"), heads=m.get("heads"))  # fmt: skip
        pins = len(((o.get("scaffold") or {}).get("heads")) or [])
        return (cfg.layers, cfg.width, cfg.heads, int(m.get("kv_heads") or 0), int(m["context"]),
                int(o["batch_tokens"]), pins, int((spec.get("tokeniser") or {}).get("vocab") or 0))  # fmt: skip
    except Exception:  # noqa: BLE001
        return None


def law_step_ms(shape: tuple) -> float | None:
    """This Mac's step time by the measured law (11 November, 32 windows of 1,024 in bf16, a voyage alone on the GPU):
    12.5 ms a (layer x head), 22 ms a pinned head, 20 ms besides. Only for the shape it was measured at."""
    layers, _w, heads, _kv, context, batch, pins, _v = shape
    if context != 1024 or batch != 32 * 1024:
        return None
    return 12.5 * layers * heads + 22.0 * pins + 20.0


def step_leads(now: float | None = None) -> dict[tuple[str, str], float]:
    """{(gpu, preset): the class's lead over this Mac, step against step} from the last three voyages of that size
    each class brought home: each one's step rate (the release's `tokens_per_s`) over this Mac's step rate at the same
    shape (`step_shape`: the median of its finished MLX voyages of that shape in the last MAC_STEPS_DAYS), else at
    the law's (`law_step_ms`); the readings then charged at this Mac's pace by `step_lead`, with this Mac's median
    share of wall time spent stepping at that size. A voyage with neither is left out. Read at most every
    MAC_STEPS_TTL_S; {} when the ledger cannot be read (the old wall-clock lead then stands)."""
    now = time.time() if now is None else now
    if now - _MAC_STEPS["at"] < MAC_STEPS_TTL_S:
        return _MAC_STEPS["leads"]
    leads: dict[tuple[str, str], float] = {}
    with contextlib.suppress(Exception):
        import json

        from sqlalchemy import text

        from nothingup.viable import store
        from nothingup.viable.s3_control import charter as s3

        since = datetime.fromtimestamp(now - MAC_STEPS_DAYS * 86400, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        with store.session() as s:
            has_cache = bool(s.scalar(text("select to_regclass('fleet.run_step_stats') is not null")))
            if has_cache:
                # Populate immutable finished runs once into fleet.run_step_stats instead of rescanning 24 GB of fleet.metrics
                s.execute(text(
                    "with missing as ("
                    "  select r.run_id from fleet.runs r "
                    "  left join fleet.run_step_stats st on st.run_id = r.run_id "
                    "  where r.status = 'finished' and r.wall_minutes >= 10 and r.started >= :since "
                    "    and coalesce(r.hardware, '') not like '%torch%' "
                    "    and coalesce(r.spec_backend, 'mlx') = 'mlx' and st.run_id is null"
                    ") "
                    "insert into fleet.run_step_stats (run_id, median_tps, total_step_ms) "
                    "select m.run_id, "
                    "  percentile_cont(0.5) within group (order by m.value) filter (where m.name = 'tokens_per_s'), "
                    "  sum(m.value) filter (where m.name = 'step_ms') "
                    "from missing r join fleet.metrics m on m.run_id = r.run_id and m.name in ('tokens_per_s', 'step_ms') "
                    "group by m.run_id "
                    "on conflict (run_id) do nothing"), {"since": since})  # fmt: skip
                mac = s.execute(text(
                    "select r.spec_json, r.wall_minutes, st.median_tps, st.total_step_ms "
                    "from fleet.runs r join fleet.run_step_stats st on st.run_id = r.run_id "
                    "where r.status = 'finished' and r.wall_minutes >= 10 and r.started >= :since "
                    "and coalesce(r.hardware, '') not like '%torch%' "
                    "and coalesce(r.spec_backend, 'mlx') = 'mlx'"), {"since": since}).fetchall()  # fmt: skip
            else:
                mac = s.execute(text(
                    "with r as (select run_id, spec_json, wall_minutes from fleet.runs where status = 'finished' "
                    "and wall_minutes >= 10 and started >= :since and coalesce(hardware, '') not like '%torch%' "
                    "and coalesce(spec_backend, 'mlx') = 'mlx') "
                    "select r.spec_json, r.wall_minutes, "
                    "percentile_cont(0.5) within group (order by m.value) filter (where m.name = 'tokens_per_s') as tps, "
                    "sum(m.value) filter (where m.name = 'step_ms') as step_ms "
                    "from r join fleet.metrics m on m.run_id = r.run_id and m.name in ('tokens_per_s', 'step_ms') "
                    "group by r.run_id, r.spec_json, r.wall_minutes"), {"since": since}).fetchall()  # fmt: skip
            released = [r for r in s3.log() if r["event"] == "released" and r.get("tokens_per_s") and r.get("run_id")]
            ids = sorted({r["run_id"] for r in released})
            specs = dict(s.execute(text("select run_id, spec_json from fleet.runs where run_id = any(:ids)"),
                                   {"ids": ids}).fetchall()) if ids else {}  # fmt: skip
        by_shape: dict[tuple, list[float]] = {}
        shares: dict[str, list[float]] = {}
        for spec_json, wall, tps, step_ms in mac:
            with contextlib.suppress(Exception):
                sp = json.loads(spec_json)
                if tps and (shape := step_shape(sp)):
                    by_shape.setdefault(shape, []).append(float(tps))
                if step_ms and wall:
                    shares.setdefault(sp["model"]["preset"], []).append(min(1.0, float(step_ms) / 60000 / float(wall)))
        ratios: dict[tuple[str, str], list[float]] = {}
        for r in released:
            with contextlib.suppress(Exception):
                shape = step_shape(json.loads(specs[r["run_id"]]))
                here = sorted(by_shape.get(shape) or [])
                rate = here[len(here) // 2] if here else None
                if rate is None and (ms := law_step_ms(shape)):
                    rate = shape[5] / (ms / 1000)
                if rate:
                    ratios.setdefault((r["gpu"], r["preset"]), []).append(float(r["tokens_per_s"]) / rate)
        for (gpu, preset), xs in ratios.items():
            sh = sorted(shares.get(preset) or [0.8])  # a size this Mac has not finished: four fifths, the 1m's and 21m's
            leads[(gpu, preset)] = step_lead(sum(xs[-3:]) / len(xs[-3:]), sh[len(sh) // 2])
    _MAC_STEPS.update(at=now, leads=leads)
    return leads


def overheads(terms: dict) -> dict[str, float]:
    """Each class's measured overhead in minutes, set-up and home (s4 hires.setup); a class that cannot be read is
    left out, and the plan charges it S5's constant."""
    out: dict[str, float] = {}
    with contextlib.suppress(Exception):
        from nothingup.viable.s4_intelligence import hires

        rows = hires.timings()
        for gpu in terms.get("gpus") or {}:
            with contextlib.suppress(Exception):
                out[gpu] = float(hires.setup(gpu, rows=rows)["total_min"])
    return out


def prices(terms: dict) -> dict[str, float]:
    """Each class's last price on the market (metasystem.s4_market_reads), else the terms' ceiling for it."""
    from nothingup.viable.s4_intelligence import market

    out = {g: float(c) for g, c in (terms.get("gpus") or {}).items()}
    with contextlib.suppress(Exception):
        latest: dict[str, tuple[str, float]] = {}
        for r in market.reads(500):
            g, at = r.get("gpu"), str(r.get("at") or "")
            if g in out and r.get("dph") and (g not in latest or at > latest[g][0]):
                latest[g] = (at, float(r["dph"]))
        for g, (_, dph) in latest.items():
            out[g] = min(dph, out[g])
    return out


def cmd_minutes(ln) -> float | None:
    """A command's time, as the queue page reads it: an investigation's estimate, the line's own `# estimate`,
    two minutes for the coordinator's restart, else its deadline as an upper bound."""
    from nothingup.viable import investigate

    with contextlib.suppress(Exception):
        spec = investigate.of_line(ln.text)
        if spec is not None:
            return investigate.estimate(spec)[0]
    m = re.search(r"#\s*estimate\s+(\d+\s*[smh]?)\s*$", ln.text)
    if m:
        return investigate.seconds(m.group(1)) / 60
    if "restart_coordinator.sh" in ln.text:
        return 2.0
    m = re.search(r"\[timeout=(\d+[smh]?)\]", ln.text)
    if m:
        return investigate.seconds(m.group(1)) / 60
    return None


def eligibility(terms: dict):
    """The purser's rule for which voyages it may move: not pinned, of an expedition allowed abroad, and no smaller
    than S5's `foreign_min_preset` (12 November, Justin: "only send 9m and up to vast")."""
    from nothingup.kernel.models import registry
    from nothingup.viable import fleet
    from nothingup.viable.s2_coordination import lanes

    allowed = set(terms.get("foreign_expeditions") or [])
    order = list(registry.PRESETS)
    floor = str(terms.get("foreign_min_preset") or "")

    def eligible(ln) -> tuple[str | None, str | None]:
        exp = None
        with contextlib.suppress(Exception):
            exp = fleet.expedition_of_spec(ln.spec or {})
        if lanes.pinned(ln.text):
            return exp, "pinned to its lane"
        if getattr(ln, "fill", False):
            return exp, "a fill: line, for this Mac's spare hours"
        if ((ln.spec or {}).get("model") or {}).get("backend") == "torch":
            return exp, "written for CUDA"
        if not ln.spec:
            return exp, "its spec cannot be read"
        if exp not in allowed:
            return exp, f"its expedition ({exp or 'none'}) is local (S5's foreign_expeditions: {', '.join(sorted(allowed)) or 'none'})"
        if floor in order:
            preset = str(((ln.spec or {}).get("model") or {}).get("preset") or "")
            if preset not in order:
                return exp, f"its size ({preset or 'none'}) is not a preset, so it cannot be held to S5's foreign_min_preset ({floor})"
            # a size is ranked by its key: a "7m" spec is the 9m, a "400k" the 300k (21 November, thorp/models/sizes.py)
            from nothingup.kernel.models import sizes

            if order.index(sizes.key(preset)) < order.index(sizes.key(floor)):
                return exp, f"a {preset} is smaller than S5's foreign_min_preset ({floor}): it sails here"
        return exp, None

    return eligible


def _sea_ends(sea: list[dict], now: float, times, mac_seats: int, ships: int) -> tuple[list[float], list[float], dict]:
    """When each Mac seat and each ship is free, and when each named voyage is home, from the rows at sea.
    The Mac seats follow the coordinator's capacity rule (24 November, the audit: until then every row freed one
    seat, so a 1m or a 9m at sea left a phantom free seat beside it and every plan behind it was ~4 h early):
    a 300k may share and takes one seat; anything else takes the whole lane."""
    from nothingup.viable.s2_coordination import lanes

    mac_free, ship_free, home = [now] * mac_seats, [now] * ships, {}
    mi = si = 0
    for r in sea:
        ln = lanes.parse(r["text"])
        gone = (now - float(r.get("started_ts") or now)) / 60
        if ln.kind in ("cmd", "intelligence"):
            est = cmd_minutes(ln) or DEFAULT_CMD_MIN
        else:
            est = times.estimate(ln.name or "", ln.spec or {})[0] or 0.0
        end = now + max(0.0, est - gone) * 60
        if r.get("lane") == "mac":
            if lanes.preset_of(ln) in lanes.TWO_AT_ONCE:
                if mi < len(mac_free):
                    mac_free[mi] = end  # a 300k may share: it takes one seat
                    mi += 1
                # else it sails beside a voyage that took the whole lane: its earlier end frees nothing
            else:  # anything else takes the whole lane, as the coordinator gives it
                for k in range(len(mac_free)):
                    mac_free[k] = end
                mi = len(mac_free)  # nothing later can claim a free seat beside it
        elif r.get("lane") != "mac" and si < len(ship_free):
            ship_free[si] = end
            si += 1
        if ln.name:
            home[ln.name] = end
    return mac_free, ship_free, home


def world(lines_at_sea: list[dict] | None = None, now: float | None = None) -> tuple[World, object]:
    """Read everything the plan needs once: the terms, the week's spend, the market, the measured rates, the
    seats and what is at sea. Returns the world and the RunTimes it was read with (the line estimates)."""
    from nothingup.viable.ledger import reader
    from nothingup.viable.run_times import RunTimes
    from nothingup.viable.s2_coordination import lanes, queue_store
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import charter as s5

    now = time.time() if now is None else now
    terms = s5.terms()
    rows = reader().query("select name, status, wall_minutes, tokens_seen, spec_json from fleet.runs")
    times = RunTimes(rows)
    defs = lanes.lane_defs()
    mac_seats = max(1, lanes.slots_of("mac"))
    ships = max(1, int(terms.get("max_instances", 1)))
    sea = queue_store.at_sea() if lines_at_sea is None else lines_at_sea
    mac_free, ship_free, home = _sea_ends(sea, now, times, mac_seats, ships)
    spent, held = 0.0, 0.0
    with contextlib.suppress(Exception):
        spent, held = cycle_money(s3.log(), now, terms)
    carried: dict = {}  # filled by speedups: the sizes estimated from another
    w = World(
        now=now,
        terms=terms,
        cycle_spent=spent,
        cycle_held=held,
        week_spent=s3.week_spent(),
        speedups=speedups(terms, mac_best_rates(rows), carried, step_leads(now)),
        estimated=carried,
        prices=prices(terms),
        mac_free=mac_free,
        ship_free=ship_free,
        home_at=home,
        foreign_ok=bool("vast" in defs and defs["vast"].enabled and lanes.has_key()),
        two_at_once=frozenset(lanes.TWO_AT_ONCE),
        setup_min=overheads(terms),
        reserve=float(terms.get("overrun", 1.0)),
    )
    return w, times


def calls_for(lines: list, now: float | None = None) -> list[Call]:
    """The purser's calls on these queued lines (lanes.Line objects), read against the world now."""
    w, times = world(now=now)

    def estimate(ln):
        return times.estimate(ln.name or "", ln.spec or {})

    return plan(lines, w, estimate, cmd_minutes, eligibility(w.terms))


# ---------------------------------------------------------------- the record (metasystem.s3_allocations)


def latest() -> dict[str, dict]:
    """The latest call kept for each line, by its text."""
    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import Allocation

    out: dict[str, dict] = {}
    with store.session() as s:
        for r in s.scalars(select(Allocation).order_by(Allocation.id)):
            out[r.line] = {c.name: getattr(r, c.name) for c in Allocation.__table__.columns}
    return out


def record(calls: list[Call], mode_: str, applied: bool, last: dict[str, tuple] | None = None) -> dict[str, tuple]:
    """Write the calls whose waters or class changed since the line's last kept call (every call of a voyage the
    purser may move; the rest are not its decisions), and any call that brings home a line last kept as foreign,
    whatever the reason: 12 November, the 300k and 1m lines were last kept as foreign before the 4090 was measured
    slower than this Mac, their local calls were not the purser's to keep, and the queue page drew them on the
    Vast lane for an hour after the purser had stopped sending them. Returns the keys now kept, for the next round."""
    from nothingup.viable import store
    from nothingup.viable.records import Allocation

    if last is None:
        last = {k: (v["waters"], v["gpu"]) for k, v in latest().items()}
    new = [c for c in calls
           if (c.eligible or c.waters == "foreign" or (last.get(c.line) or ("",))[0] == "foreign") and last.get(c.line) != c.key()]  # fmt: skip
    if new:
        with store.session() as s:
            for c in new:
                s.add(Allocation(line=c.line, name=c.name, run_id=c.run_id, expedition=c.expedition, waters=c.waters,
                                 gpu=c.gpu, local_min=c.local_min, local_home_min=c.local_home_min,
                                 foreign_min=c.foreign_min, foreign_home_min=c.foreign_home_min, cost=c.cost,
                                 allowance=c.allowance, mode=mode_, applied=applied and c.waters == "foreign" and c.eligible,
                                 reason=c.reason))  # fmt: skip
    return {**last, **{c.line: c.key() for c in new}}


class Steward:
    """The purser at the coordinator's side: re-plans when the queue or what is at sea changes (and at least every
    PLAN_EVERY_S), keeps its calls, and in `routing` mode sends the lines it calls foreign to the Vast lane. It
    never raises: a purser that cannot read the world leaves every line in the lane it was written for."""

    def __init__(self, say=print):
        self.say = say
        self.calls: dict[str, Call] = {}
        self.sig: tuple | None = None
        self.at = float("-inf")
        self.kept: dict[str, tuple] | None = None
        self.told: str | None = None

    def steer(self, lines: list, at_sea_texts: list[str]) -> list:
        try:
            m = mode()
        except Exception as e:  # noqa: BLE001
            self._tell(f"S3 purser: cannot read its terms ({e}); nothing is routed")
            return lines
        if m == "off":
            return lines
        import json

        from nothingup.viable.s2_coordination import lanes as lane_mod
        from nothingup.viable.s5_policy import charter as s5

        terms_sig = ""
        with contextlib.suppress(Exception):
            terms_sig = json.dumps(s5.terms(), sort_keys=True, default=str)
        lanes_sig = ()
        with contextlib.suppress(Exception):
            lanes_sig = tuple(
                (k, bool(d.enabled), d.seats) for k, d in sorted(lane_mod.lane_defs().items())
            )
        sig = (tuple(x.text for x in lines), tuple(sorted(at_sea_texts)), m, terms_sig, lanes_sig)
        if sig != self.sig or time.monotonic() - self.at > PLAN_EVERY_S:
            try:
                calls = calls_for(lines)
            except Exception as e:  # noqa: BLE001 - the queue sails on without the purser
                self._tell(f"S3 purser: could not plan ({e}); lines sail where they are written")
                return lines
            self.calls = {c.line: c for c in calls}
            self.sig, self.at = sig, time.monotonic()
            try:
                self.kept = record(calls, m, m == "routing", self.kept)
            except Exception as e:  # noqa: BLE001 - a record must never stop the queue
                self._tell(f"S3 purser: could not keep its calls ({e})")
            foreign = [c for c in calls if c.waters == "foreign" and c.eligible]
            self._tell(f"S3 purser ({m}): {len(foreign)} line(s) called foreign"
                       + (": " + ", ".join(c.name or c.line for c in foreign[:6]) if foreign else ""))  # fmt: skip
        if m != "routing":
            return lines
        for ln in lines:
            c = self.calls.get(ln.text)
            if c is not None and c.waters == "foreign" and c.eligible and ln.lane == "mac":
                ln.lane, ln.routed = "vast", True
        return lines

    def _tell(self, msg: str) -> None:
        if msg != self.told:
            self.say(msg)
            self.told = msg


def main(argv: list[str] | None = None) -> int:
    """`python -m nothingup.viable.s3_control.purser`: the purser's calls on the queue now, line by line (writes
    nothing; `--keep` also keeps the changed calls in metasystem.s3_allocations, as the coordinator does)."""
    import argparse

    from nothingup.viable.s2_coordination import lanes

    ap = argparse.ArgumentParser(prog="purser", description=main.__doc__)
    ap.add_argument("--keep", action="store_true", help="keep the changed calls in metasystem.s3_allocations")
    ap.add_argument("--all", action="store_true", help="every line, not only the voyages it may move")
    a = ap.parse_args(argv)
    from nothingup.viable.s2_coordination import queue_read

    lines = [lanes.parse(t) for t in queue_read.pending()]
    calls = calls_for(lines)
    m = mode()
    print(f"purser: {m}")
    for i, c in enumerate(calls, 1):
        if not (a.all or c.eligible or c.waters == "foreign"):
            continue
        here = f"{c.local_home_min / 60:5.1f} h" if c.local_home_min is not None else "    -  "
        print(f"{i:3} {c.waters:7} {(c.name or c.line)[:40]:40} home here {here}  {c.reason}")
    foreign = [c for c in calls if c.waters == "foreign" and c.eligible]
    cost = sum(c.cost or 0 for c in foreign)
    local_end = max((c.local_home_min or 0) for c in calls if c.waters == "local") if calls else 0
    ships_end = max((c.foreign_home_min or 0) for c in foreign) if foreign else 0
    print(f"\n{len(foreign)} abroad for ${cost:.2f}; the Mac's last line home in {local_end / 60:.1f} h, "
          f"the last ship's in {ships_end / 60:.1f} h")
    if a.keep:
        record(calls, m, m == "routing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
