"""S4: the charter market, what each GPU class the terms allow costs today and what it would cost to sail this
voyage on it, so the cheapest ship for the voyage (not the cheapest hour) is hired.

A class's speed is S4's guess (s5_policy.charter.EFFECTIVE_TFLOPS) until a voyage of that class and preset has
sailed; from then on the measured rate (tokens a second, from the spend log's 'released' lines) is used. Every
reading of the market is kept (metasystem.s4_market_reads in Postgres), so the prices can be watched over the week.
"""

from __future__ import annotations

import contextlib
import json
import time
from datetime import UTC, datetime

from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s5_policy import charter as s5

_CACHE_TTL_S = 30.0
_THROUGHPUT_CACHE: dict[tuple[str, str], tuple[float, float | None]] = {}
_SETUP_CACHE: dict[str, tuple[float, float]] = {}

# (26 November) a run that saw fewer tokens is a speed test, and its rate at sea is set aside (its steps' rate stands).
# The H100's one 100m hire was 147 steps: its box stepped at 230,380 tokens/s, but compiling and the last readings
# filled 13 of its minutes, so it read 6,165 at sea and quoted every 50m probe at 69 h / $163 on an H100 (37x slow).
SPEED_TEST_TOKENS = 25_000_000

# Path B RL / preference / smoke run name markers excluded from pretrain throughput quotes.
_NON_PRETRAIN_NAME_MARKERS = ("rlvr", "simpo", "drgrpo", "grpo", "dpo", "rft", "smoke")
# Released rows whose error/status indicates the box never trained or was rejected as slow.
_NON_TRAINING_ERROR_PREFIXES = ("slow host", "never boarded", "never booted", "fit-out", "sea trial", "box trial")
_NON_TRAINING_STATUS_PREFIXES = ("hedged", "refused hire", "hedge record failed") + _NON_TRAINING_ERROR_PREFIXES
MIN_RELEASE_COST = 0.05  # exclude tiny-cost hedge losers that never trained (when cost is recorded)
MIN_RELEASE_DURATION_S = 120.0  # exclude sub-2-minute hires that never trained (when started/ended are recorded)
MIN_RELEASE_TRAIN_S = 60.0  # matches hires.train_seconds floor (when train_s is explicitly recorded)
_UNSET = object()


def _is_non_training_release(r: dict) -> bool:
    """True for released rows that must not enter throughput quotes: rejected slow hosts,
    boxes that never boarded/booted/finished fit-out, hedge losers, or rows explicitly marked
    unsailed / tiny-cost / sub-2-minute. Missing optional fields are treated permissively so
    minimal synthetic records continue to work."""
    status = str(r.get("status") or "").strip().lower()
    if status.startswith(_NON_TRAINING_STATUS_PREFIXES):
        return True
    err = str(r.get("error") or "").strip().lower()
    if err.startswith(_NON_TRAINING_ERROR_PREFIXES):
        return True
    if r.get("sailed") is False:
        return True
    train_s = r.get("train_s")
    if train_s is not None:
        with contextlib.suppress(TypeError, ValueError):
            if float(train_s) < MIN_RELEASE_TRAIN_S:
                return True
    cost = r.get("cost")
    if cost is not None:
        with contextlib.suppress(TypeError, ValueError):
            if float(cost) < MIN_RELEASE_COST:
                return True
    started, ended = r.get("started"), r.get("ended")
    if started is not None and ended is not None:
        with contextlib.suppress(TypeError, ValueError):
            if float(ended) - float(started) < MIN_RELEASE_DURATION_S:
                return True
    return False


def _name_is_non_pretrain(name: object) -> bool:
    low = str(name or "").lower()
    return any(marker in low for marker in _NON_PRETRAIN_NAME_MARKERS)


def _load_run(r: dict) -> dict | None:
    """Read the ledger row for a spend-log entry, or None when offline or missing."""
    run_id = r.get("run_id")
    if not run_id:
        return None
    with contextlib.suppress(Exception):
        from nothingup.viable.ledger import reader

        return reader().get_run(run_id)
    return None


def _spec_of_run(run: dict) -> dict:
    raw = run.get("spec_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        with contextlib.suppress(Exception):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
    return {}


def _is_non_pretrain_rate(r: dict, run: dict | None | object = _UNSET) -> bool:
    """True for released rows whose rate must not be used for pretrain quotes: Path B RL/preference
    or smoke runs (by name or `spec.rl`), or short runs with fewer than `SPEED_TEST_TOKENS` seen.
    Falls back to name matching alone when the ledger cannot be read."""
    if _name_is_non_pretrain(r.get("name")):
        return True
    if run is _UNSET:
        run = _load_run(r)
    if not isinstance(run, dict) or not run:
        return False
    if _name_is_non_pretrain(run.get("name")):
        return True
    if _spec_of_run(run).get("rl"):
        return True
    return (run.get("tokens_seen") or 0) < SPEED_TEST_TOKENS


def _wall_rate(r: dict, run: dict | None | object = _UNSET) -> float | None:
    """A released voyage's rate at sea (tokens a second): the run's tokens over its time hired, less the set-up
    allowance, so the readings between steps count (8 November: P1's steps ran at 648k tokens a second, but its
    readings brought the voyage to about 126k; a quote at the steps' rate gives a deadline it cannot meet).

    Only valid when this hire finished the run cleanly: on a recalled/failed/interrupted hire (or a run still
    marked `sailing` / non-`finished`), `run["tokens_seen"]` reflects an older checkpoint snapshot rather than
    the tokens trained during `train_s`, which produced 13x-too-slow bogus wall rates (e.g. 2,955 tok/s on a
    38k tok/s SIGTERM-recalled 333m run). Missing status fields stay permissive for minimal synthetic records."""
    with contextlib.suppress(Exception):
        from nothingup.viable.s4_intelligence import hires

        rel_status = str(r.get("status") or "").strip().lower()
        if rel_status and rel_status != "home":
            return None
        if run is _UNSET:
            run = _load_run(r)
        if not isinstance(run, dict) or not run:
            return None
        run_status = str(run.get("status") or "").strip().lower()
        if run_status and run_status != "finished":
            return None
        if (run.get("tokens_seen") or 0) < SPEED_TEST_TOKENS:
            return None  # a speed test: its time at sea is its compile and its last readings, not a rate
        # the seconds it really trained, where the hire's steps were timed (12 November: the constant charged a
        # 42-minute set-up as 21, and the 50m's 5090 read a quarter slower than it was); else the old allowance
        secs = hires.train_seconds(r) or (float(r["ended"]) - float(r["started"]) - s5.SETUP_HOURS * 3600)
        if run.get("tokens_seen") and secs > 60:
            return float(run["tokens_seen"]) / secs
    return None


def setup_hours(gpu: str) -> float:
    """The hours a hire of this class spends not training, out and home: measured (s4 hires.setup), else S5's
    constant. A measurement that cannot be read costs the constant, never the quote."""
    now = time.monotonic()
    hit = _SETUP_CACHE.get(gpu)
    if hit is not None and (now - hit[0]) < _CACHE_TTL_S:
        return hit[1]
    val = float(s5.SETUP_HOURS)
    with contextlib.suppress(Exception):
        from nothingup.viable.s4_intelligence import hires

        val = float(hires.setup(gpu)["total_min"]) / 60
    _SETUP_CACHE[gpu] = (now, val)
    return val


def throughput(gpu: str, preset: str) -> float | None:
    """The measured rate (tokens a second) of the last voyages of this preset on this class, or None: the slower
    of the training steps' rate and the rate at sea, readings included."""
    key = (gpu, preset)
    now = time.monotonic()
    hit = _THROUGHPUT_CACHE.get(key)
    if hit is not None and (now - hit[0]) < _CACHE_TTL_S:
        return hit[1]
    rates = []
    for r in s3.log():
        if r["event"] == "released" and r.get("gpu") == gpu and r.get("preset") == preset and r.get("tokens_per_s"):
            if _is_non_training_release(r):
                continue  # skip slow hosts, never-boarded boxes, hedge losers, and tiny/short releases
            if _name_is_non_pretrain(r.get("name")):
                continue  # skip RL/preference/smoke rows without hitting the ledger
            run = _load_run(r)
            if _is_non_pretrain_rate(r, run=run):
                continue
            wall = _wall_rate(r, run=run)
            rates.append(min(float(r["tokens_per_s"]), wall) if wall else float(r["tokens_per_s"]))
    # the slowest of the last three, not their mean (21 November: one class's hosts ran the same 300k at 13 and at 92
    # ms a step; the mean of 2.16M, 226k and 186k tokens/s quoted a base at 0.5 h, a deadline the slow hosts miss)
    ans = min(rates[-3:]) if rates else None
    _THROUGHPUT_CACHE[key] = (now, ans)
    return ans


def scaled(gpu: str, cfg, preset: str) -> tuple[float, str] | None:
    """For a preset this class has not sailed: its measured rate on another preset, scaled by the FLOP ratio
    a token (the smaller the preset measured, the more its rate overstates the GPU's room, so this errs slow:
    a 9m on a 4090 left 41% of the GPU idle). (rate, the preset it came from) or None."""
    from nothingup.kernel.models import registry

    target = s3.train_flops(cfg, 1)
    measured = []
    for other in registry.PRESETS:
        if other == preset:
            continue
        tps = throughput(gpu, other)
        if not tps:
            continue
        with contextlib.suppress(Exception):
            ocfg = registry.config(other, cfg.vocab, cfg.context, getattr(cfg, "positions", "rope"))
            flops = s3.train_flops(ocfg, 1)
            measured.append((flops, tps, other))
    if not measured:
        return None
    # Use the **largest measured preset below the target**, not the smallest: a 1m's rate overstates a 100m's
    # room by far more than a 50m's does, and the old minimum picked the most pessimistic (1m) anchor, quoting
    # the 100m at ~3k tokens/s. If nothing below has sailed, use the smallest above and still scale by FLOPs.
    below = [m for m in measured if m[0] < target]
    pool = below or measured
    flops, tps, other = max(pool, key=lambda m: m[0]) if below else min(pool, key=lambda m: m[0])
    return (tps * flops / target, other)


def peer_rate(gpu: str, preset: str) -> tuple[float, str] | None:
    """This preset's measured rate on another class, scaled by the two classes' effective TFLOP/s: the slowest such
    reading, as (rate, class), or None. The FLOP scaling of `scaled` breaks for a small preset with nothing smaller
    measured (21 November: a 300k on an RTX 5090 was quoted at 4,067,310 tokens/s, scaled *up* from its 21m, so 0.18 h
    a base and a deadline of 16 minutes, when the 300k's measured RTX 4090 rate is 202,727): a small model is bound by
    overheads, not FLOPs, so the class's own speed is the honest ratio."""
    mine = s5.EFFECTIVE_TFLOPS.get(gpu)
    if not mine:
        return None
    best = None
    for other, tf in s5.EFFECTIVE_TFLOPS.items():
        if other == gpu or not tf:
            continue
        tps = throughput(other, preset)
        if tps:
            r = tps * mine / tf
            if best is None or r < best[0]:
                best = (r, other)
    return best


def mac_rate(preset: str) -> float | None:
    """This Mac's wall-clock rate (tokens a second, evals and all) on its finished voyages of this preset, the
    slowest of the last three, or None. The quote's floor until a GPU class has sailed the preset (2026-11-08, the
    parity run: the FLOP guess leaves out the evaluators and the scaffold's passes, and a 9m at width 192 is far
    from a GPU's peak, so a quote on it alone would bring a ship home before it docked)."""
    try:
        from nothingup.viable.ledger import reader

        rows = reader().query(
            "select tokens_seen, wall_minutes from runs where status='finished' and wall_minutes > 0 and tokens_seen > 0"
            " and (spec_json::jsonb #>> '{model,preset}') = :preset"
            " and coalesce(spec_json::jsonb #>> '{model,backend}', 'mlx') = 'mlx'"
            " order by finished desc limit 3",
            {"preset": preset},
        )
    except Exception:  # noqa: BLE001  (no ledger: the FLOP guess alone)
        return None
    rates = [float(r["tokens_seen"]) / (float(r["wall_minutes"]) * 60) for r in rows]
    return min(rates) if rates else None


# What a hire moves over its line, besides its hours (12 November, Vast.ai's charges for the week): the box takes
# in its environment (torch and its CUDA wheels, 5 to 12 GB while the box image is not published) and the library,
# and sends home the checkpoints. A hire that sailed took in 4 to 8.5 GB; these err high, as a quote should.
DOWN_GB = 8.0
UP_GB = 1.0
HOURS_A_MONTH = 730.0  # Vast.ai prices the disk a GB a month


def extras(o: dict, hours: float, disk_gb: float) -> dict:
    """What a hire costs besides the GPU's hours, at the offer's own rates: the disk for every hour it is hired,
    and the gigabytes it moves. Until 12 November no quote and no release counted them (a third of the bill)."""
    storage_dph = float(disk_gb) * float(o.get("storage_cost") or 0.0) / HOURS_A_MONTH
    transfer = DOWN_GB * float(o.get("inet_down_cost") or 0.0) + UP_GB * float(o.get("inet_up_cost") or 0.0)
    return {"storage_dph": storage_dph, "transfer": transfer, "extra_cost": storage_dph * hours + transfer}


# The rates a plan uses when it has no offer in hand (the purser), from Vast.ai's bill of 12 November: the disk at
# $0.0185-0.0222 an hour for 80 GB ($0.17-0.20 a GB a month), the line at $0.007-0.013 a GB. Rounded up.
TYPICAL = {"storage_cost": 0.25, "inet_down_cost": 0.02, "inet_up_cost": 0.02}


def price(cfg, preset: str, tokens: int, o: dict, disk_gb: float = 0.0) -> dict:
    """What this voyage would cost on this offer: at the class's measured rate once it has sailed the preset;
    before that, at the FLOP guess or this Mac's own rate, whichever is slower (a GPU is not assumed faster than
    the Mac until it has shown it)."""
    tps = throughput(o["gpu"], preset)
    setup_h = setup_hours(o["gpu"])
    if tps:
        hours = tokens / tps / 3600 + setup_h
        how = f"measured {tps:,.0f} tokens/s"
    else:
        tf = s5.EFFECTIVE_TFLOPS.get(o["gpu"], 40.0)
        hours = s3.estimate(cfg, tokens, tf, o["dph"], setup_h)["hours"]
        how = f"guessed {tf:.0f} effective TFLOP/s"
        sc = scaled(o["gpu"], cfg, preset)
        if sc:
            # A class that has sailed a smaller size has shown its room. Use that scaled reading, not the Mac's
            # rate: the Mac floor is for a class with no measurement at all, and on 17 November it held the
            # 100m quote at 6,100 tokens/s / $28 while the measured 50m implied ~100k.
            hours = tokens / sc[0] / 3600 + setup_h
            how = f"unmeasured at this size: scaled by FLOPs from its {sc[1]}'s {sc[0]:,.0f} tokens/s here (the guess was {tf:.0f} TFLOP/s)"
        else:
            mac = mac_rate(preset)
            if mac and tokens / mac / 3600 + setup_h > hours:
                hours = tokens / mac / 3600 + setup_h
                how = f"unmeasured: at this Mac's {mac:,.0f} tokens/s, evals included (the guess was {tf:.0f} TFLOP/s)"
        peer = peer_rate(o["gpu"], preset)
        if peer and tokens / peer[0] / 3600 + setup_h > hours:  # never faster than this preset has run elsewhere, by class
            hours = tokens / peer[0] / 3600 + setup_h
            how = (f"unmeasured here: this size's measured rate on the {peer[1]}, scaled by the classes' speed, "
                   f"{peer[0]:,.0f} tokens/s")  # fmt: skip
    ex = extras(o, hours, disk_gb)
    return {**o, **ex, "hours": hours, "gpu_cost": hours * o["dph"], "cost": hours * o["dph"] + ex["extra_cost"],
            "speed": how, "setup_hours": setup_h}  # fmt: skip


MARKET_SEARCH_LIMIT = 25


def quotes(vast, cfg, preset: str, tokens: int, terms: dict, gpus: list[str] | None = None,
           avoid: frozenset | set = frozenset(), cards: int = 1) -> list[dict]:  # fmt: skip
    """The cheapest all-in offer of each class (or of `gpus`), priced for this voyage (GPU + storage + transfer),
    cheapest voyage first; never an offer or machine `avoid` names (s1 charter.avoided_now: a box there never
    answered). With `cards` (26 November), boxes of that many cards of the class; the charter re-times them
    (s1 sea_trial.reprice)."""
    out = []
    many = {"num_gpus": cards} if cards > 1 else {}
    disk = float(terms.get("disk_gb") or 0.0)
    max_sc = terms.get("max_storage_cost")
    for gpu in gpus or list(terms["gpus"]):
        if gpu not in terms["gpus"]:
            continue
        offers = (
            vast.search(gpu, terms, limit=MARKET_SEARCH_LIMIT, avoid=avoid, **many)
            if avoid or many
            else vast.search(gpu, terms, limit=MARKET_SEARCH_LIMIT)
        )
        if offers:
            priced = [price(cfg, preset, tokens, o, disk) for o in offers]
            if max_sc not in (None, "", 0, 0.0):
                under = [q for q in priced if float(q.get("storage_cost") or 0.0) <= float(max_sc)]
                if under:
                    priced = under
            # 16 December (audit finding 6): within a class, the offer with the lowest EXPECTED cost, which counts how often
            # its machine's fit-outs fail and, on a bid, what a preemption loses; the sticker price breaks ties
            from nothingup.viable.s4_intelligence import hosts

            hosts.annotate(priced, hosts.read_rows(), now=time.time(), bid=str(terms.get("offer_type") or "").lower() == "bid",
                           ckpt_h=hosts.CKPT_H)  # fmt: skip
            priced.sort(key=lambda q: (float(q["expected_cost"]), float(q["cost"]), float(q["dph"])))
            out.append(priced[0])
    out.sort(key=lambda q: float(q.get("expected_cost", q["cost"])))
    _keep(out)
    return out


def _keep(qs: list[dict]) -> None:
    """Each price read, kept (metasystem.s4_market_reads)."""
    keep([{"at": datetime.now(UTC).isoformat(timespec="seconds"),
           **{k: q[k] for k in ("gpu", "offer_id", "dph", "reliability", "hours", "cost")}} for q in qs])  # fmt: skip


def keep(rows: list[dict]) -> None:
    from nothingup.viable import store
    from nothingup.viable.records import MarketRead

    with store.session() as s:
        s.add_all(MarketRead(at=datetime.fromisoformat(r["at"]), gpu=r["gpu"], offer_id=r.get("offer_id"), dph=float(r["dph"]),
                             reliability=r.get("reliability"), hours=r.get("hours"), cost=r.get("cost")) for r in rows)  # fmt: skip


def reads(limit: int = 500) -> list[dict]:
    """The latest price reads, oldest first, as they were kept."""
    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import MarketRead

    with store.session() as s:
        rows = s.scalars(select(MarketRead).order_by(MarketRead.at.desc(), MarketRead.id.desc()).limit(limit)).all()
        return [{"at": r.at.astimezone(UTC).isoformat(timespec="seconds"), "gpu": r.gpu, "offer_id": r.offer_id,
                 "dph": r.dph, "reliability": r.reliability, "hours": r.hours, "cost": r.cost} for r in rows[::-1]]  # fmt: skip
