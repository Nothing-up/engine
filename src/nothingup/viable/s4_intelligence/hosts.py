"""S4: which machines have proved themselves, and what a quote costs once risk is counted (16 December audit, finding 6).

The market read picked the cheapest sticker price of a class. 36% of hires died before training, and a machine that had
fitted out and trained cleanly three times was no more likely to be hired again than one nobody had seen, because host
memory was negative only: a failed machine was set aside for a week (`avoided_now`), a good one forgotten.

Three pieces, all arithmetic over the spend log's own records:

- **a record per machine** (`records`): its hires, how many sailed, died before training, or were taken back by the
  market, and how long its fit-outs took;
- **a shrunk failure rate** (`failure_rate`): a machine's own failures and hires, pulled toward its class's rate, which is
  pulled toward a global prior. Two failures in two hires cannot send a cost to infinity, and two clean hires count for
  something but not everything. Capped at `RATE_CAP`;
- **an expected cost** (`expected_cost`): what the quote costs on average, counting the setups that fail and, for an
  interruptible hire, the work a preemption loses. Quotes are ranked by it; the sticker price stays what the budget gate
  reads, because it is what the voyage costs when all goes well.

```latex
E[\\text{cost}] = (h_{\\text{setup}} + h_{\\text{train}})\\,p + \\frac{\\hat f}{1-\\hat f}\\,c_{\\text{failed}}
                + \\lambda\\, h_{\\text{train}} \\left(h_{\\text{setup}} + \\tfrac12 \\Delta_{\\text{ckpt}}\\right) p
```"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from statistics import median

PRIOR = (1.0, 3.0)  # a Beta(1, 3) prior on a fit-out failing: a 25% rate worth four hires
STRENGTH = 4.0  # a class's rate counts for this many hires when a machine's own are mixed with it
RATE_CAP = 0.85  # the failure rate never goes above this, so the cost of a certain failure stays finite
MIN_PROVEN = 2  # hires that sailed before a machine's own setup time is trusted over its class's
WINDOW_DAYS = 30.0  # "the last 30 days or the last 20 hires, whichever covers more"
WINDOW_HIRES = 20
FAILED_SETUP_H = 0.25  # what a failed setup costs in hours of the offer's rate when none has been measured
PREEMPT_PER_H = 0.08  # prior: an interruptible box is taken back about once in twelve hours ...
PREEMPT_PRIOR_H = 20.0  # ... and the prior counts for this many hours of experience
CKPT_H = 12.0 / 60.0  # hours between checkpoints on an interruptible hire (charter.BID_CHECKPOINT_MIN)


@dataclass
class HostRecord:
    machine_id: int
    hires: int = 0
    sailed: int = 0
    failed: int = 0
    preempted: int = 0
    setup_s: float | None = None  # the median fit-out of the hires that sailed
    last_at: float | None = None


def _is_preempted(r: dict) -> bool:
    return "preempt" in f"{r.get('status') or ''} {r.get('why') or ''}".lower()


def _not_the_hosts_fault(r: dict) -> bool:
    """A hire that did not sail for a reason that is not the machine's: stopped by us (a recall, a reconcile at a deploy, a
    hand release), the loser of a hedge, a slow line (this side's uplink), or Vast's API not answering."""
    said = f"{r.get('status') or ''} {r.get('why') or ''}".lower()
    return (str(r.get("status") or "").startswith(("recalled", "reconciled", "hedged", "released by hand"))
            or "slow line" in said or "vast api unreachable" in said or _is_preempted(r))  # fmt: skip


def fitout_failed(r: dict) -> bool:
    """A voyage hire that died before training and was the host's doing, however soon: a host that cannot pull its image or
    whose card is busy fails in seconds. Until 16 December a failure needed five minutes of hire to count, so every fail-fast
    failure was a hire that could never have failed: a machine that failed four times in a minute each had a LOWER rate than
    one nobody had hired."""
    return r.get("kind") == "voyage" and not r.get("sailed") and not _not_the_hosts_fault(r)


def counts_as_hire(r: dict) -> bool:
    """A voyage hire a failure rate is read over: one that sailed, or one the host failed."""
    return r.get("kind") == "voyage" and (bool(r.get("sailed")) or fitout_failed(r))


def windowed(rows: list[dict], now: float, days: float = WINDOW_DAYS, last: int = WINDOW_HIRES) -> list[dict]:
    """The rows to read rates from: those that ended in the last `days` days, or the last `last` rows if that is more.
    A class that failed often before a fix no longer carries that record for ever (it kept a class above the hedge
    rate, and every voyage on it hired two boxes)."""
    rows = sorted(rows, key=lambda r: float(r.get("ended") or 0.0))
    recent = [r for r in rows if float(r.get("ended") or 0.0) >= now - days * 86400.0]
    return recent if len(recent) >= last else rows[-last:]


def records(rows: list[dict]) -> dict[int, HostRecord]:
    """A record for each machine the timing rows name (`hires.timings()`; voyages only: a smoke test or a hedge's second
    box is neither a fit-out that failed nor one that was proved)."""
    out: dict[int, HostRecord] = {}
    for r in rows:
        mid = r.get("machine_id")
        if mid is None or r.get("kind") != "voyage":
            continue
        h = out.setdefault(int(mid), HostRecord(int(mid)))
        sailed = bool(r.get("sailed"))
        h.preempted += _is_preempted(r)
        h.last_at = max(h.last_at or 0.0, float(r.get("ended") or 0.0))
        if not counts_as_hire(r):
            continue  # a hand stop, a hedge's loser or an API fault says nothing of the machine
        h.hires += 1
        h.sailed += sailed
        h.failed += not sailed
    for mid, h in out.items():
        setups = [float(r["setup_s"]) for r in rows if r.get("machine_id") == mid and r.get("sailed") and r.get("setup_s") is not None]
        h.setup_s = median(setups) if setups else None
    return out


def shrunk(failed: float, hires: float, prior_rate: float, strength: float = STRENGTH, cap: float = RATE_CAP) -> float:
    """A rate from `failed` of `hires`, pulled toward `prior_rate` as if the prior were `strength` hires: with no hires
    it is the prior; with many it is the data. Capped."""
    return min(cap, (failed + strength * prior_rate) / (hires + strength))


def class_rate(rows: list[dict], gpu: str | None) -> float:
    """A class's fit-out failure rate, shrunk toward the global prior, over the window."""
    a0, b0 = PRIOR
    mine = [r for r in rows if (gpu is None or r.get("gpu") == gpu) and counts_as_hire(r)]
    failed = sum(1 for r in mine if not r.get("sailed"))
    return min(RATE_CAP, (failed + a0) / (len(mine) + a0 + b0))


def failure_rate(host: HostRecord | None, f_class: float) -> float:
    """A machine's failure rate: its own record shrunk toward its class's. Unknown, it is the class's."""
    if host is None or host.hires == 0:
        return min(RATE_CAP, f_class)
    return shrunk(host.failed, host.hires, f_class)


def preempt_rate(rows: list[dict]) -> float:
    """Preemptions an hour on an interruptible hire: the prior, updated by what has been measured. Hires of a bid kind
    are read where the record says so (`offer_type`), else none is counted: the prior stands."""
    bids = [r for r in rows if r.get("kind") == "voyage" and r.get("offer_type") == "bid"]
    hours = sum(float(r.get("total_s") or 0.0) for r in bids) / 3600.0
    n = sum(1 for r in bids if _is_preempted(r))
    return (n + PREEMPT_PER_H * PREEMPT_PRIOR_H) / (hours + PREEMPT_PRIOR_H)


def failed_setup_cost(rows: list[dict], gpu: str | None, dph: float) -> float:
    """What a fit-out that fails costs: the class's median, where any has failed; else a quarter hour of this offer."""
    costs = [float(r["cost"]) for r in rows if (gpu is None or r.get("gpu") == gpu) and fitout_failed(r) and r.get("cost") is not None]
    return median(costs) if costs else FAILED_SETUP_H * float(dph)


def expected_cost(q: dict, *, host: HostRecord | None, f_class: float, c_failed: float, lam: float = 0.0, ckpt_h: float = 0.2) -> dict:
    """The quote's expected cost and its parts. `q` is a priced offer (`market.price`): `hours` and `setup_hours` (the
    class's), `dph`, `cost` (the sticker). A machine that has fitted out cleanly at least `MIN_PROVEN` times is planned on
    its own setup time, so a host that pulls fast is worth more than one that is merely cheap."""
    p = float(q["dph"])
    h_setup = float(q.get("setup_hours") or 0.0)
    h_train = max(0.0, float(q["hours"]) - h_setup)
    if host is not None and host.sailed >= MIN_PROVEN and host.setup_s:
        h_setup = host.setup_s / 3600.0
    f = failure_rate(host, f_class)
    extra = float(q.get("extra_cost") or 0.0)
    base = (h_setup + h_train) * p + extra
    failing = f / (1.0 - f) * float(c_failed)
    preempting = float(lam) * h_train * (h_setup + 0.5 * float(ckpt_h)) * p
    return {
        "expected_cost": base + failing + preempting,
        "risk": {"failure_rate": f, "host_hires": host.hires if host else 0, "host_sailed": host.sailed if host else 0,
                 "failing": failing, "preempting": preempting, "setup_h": h_setup},
    }  # fmt: skip


def annotate(priced: list[dict], rows: list[dict] | None, *, now: float, bid: bool = False, ckpt_h: float = 0.2) -> list[dict]:
    """Add `expected_cost` and `risk` to each priced offer, in place, and return them. With no history readable the
    expected cost is the sticker's (`risk` None): nothing changes without a record."""
    if rows is None:
        for q in priced:
            q.setdefault("expected_cost", float(q["cost"]))
            q.setdefault("risk", None)
        return priced
    win = windowed(rows, now)
    recs = records(win)
    lam = preempt_rate(win)  # applied below to a bid quote (the term's, or the quote's own: `auto` mixes the two kinds)
    cache: dict[str | None, float] = {}
    for q in priced:
        gpu = q.get("gpu")
        if gpu not in cache:
            cache[gpu] = class_rate(win, gpu)
        c_failed = failed_setup_cost(win, gpu, float(q["dph"]))
        mid = q.get("machine_id")
        q.update(expected_cost(q, host=recs.get(int(mid)) if mid is not None else None, f_class=cache[gpu], c_failed=c_failed,
                               lam=lam if (bid or q.get("offer_type") == "bid") else 0.0, ckpt_h=ckpt_h))  # fmt: skip
    return priced


def read_rows() -> list[dict] | None:
    """The timing rows from the spend log, or None where it cannot be read (no store)."""
    with contextlib.suppress(Exception):
        from nothingup.viable.s4_intelligence import hires

        return hires.timings()
    return None
