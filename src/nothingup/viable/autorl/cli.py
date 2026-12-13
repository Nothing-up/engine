"""`thorp autorl ...`: read a voyage the way the paper's Perceptors do, and act only as far as a grant allows.

    thorp autorl replay [--size 300k] [--limit 8] [--no-inject] [--json]   T0: score the Perceptors
    thorp autorl show RUN                                    one voyage's signals, read from the ledger
    thorp autorl propose RUN [--kind K] [--json]             the arm a signal would add (no writes)
    thorp autorl grant --said "..." [--run ID] ...           Justin's bounded standing words
    thorp autorl grants                                      the grants in force
    thorp autorl act RUN --kind K [--live] [--stop] [--no-queue]   apply one intervention (dry run by default)
    thorp autorl lineage SIZE                                the interventions this supervisor has made

`act` is a dry run unless `--live` is given, and `--live` is refused unless a grant covers it. Nothing here sails a
voyage: it adds an arm, and queues it on the grant's words.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict

from nothingup.viable.autorl import sim, supervisor
from nothingup.viable.autorl.perceptors import perceive
from nothingup.viable.autorl.replay import replay
from nothingup.viable.autorl.stream import from_ledger


def cmd_replay(a) -> int:
    report = replay(size=a.size, limit=a.limit, run_ids=a.run or None, inject_all=not a.no_inject)
    if a.json:
        print(
            json.dumps(
                {
                    "size": report.size,
                    "voyages": len(report.streams),
                    "injections": len(report.injections),
                    "recall_curve": round(report.recall("curve"), 4),
                    "precision_curve": round(report.precision("curve"), 4),
                    "recall_status": round(report.recall("status"), 4),
                    "precision_status": round(report.precision("status"), 4),
                    "lag": round(report.lag(), 1),
                    "missed": [{"kind": t.kind, "run": t.run_id, "step": t.step} for t in report.missed],
                    "extra": [{"kind": s.kind, "run": s.run_id, "step": s.step} for s in report.extra],
                },
                indent=1,
            )
        )
        return 0
    print(report.summary())
    return 0


def cmd_show(a) -> int:
    stream = from_ledger(a.run)
    signals = perceive(stream)
    print(f"{stream.name or stream.run_id} · {stream.run_id[:8]} · {stream.status} · {stream.last_step} steps")
    if not signals:
        print("  no signal: the four Perceptors read this voyage as healthy")
        return 0
    for s in signals:
        print("  " + s.line())
        print(f"           ask: {s.question}")
        print(f"           rows: {', '.join(s.rows)}")
    return 0


def cmd_propose(a) -> int:
    stream = from_ledger(a.run)
    signals = [s for s in perceive(stream) if a.kind in (None, s.kind)]
    if not signals:
        print(f"no signal on {stream.run_id[:8]}" + (f" of kind {a.kind}" if a.kind else ""), file=sys.stderr)
        return 1
    proposal, problems = supervisor.propose(stream, signals[0])
    if proposal is None:
        print("no arm: " + "; ".join(problems), file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps({"arm": proposal.arm, "size": proposal.size, "version": proposal.version,
                          "sets": proposal.sets, "proves": list(proposal.proves), "why": proposal.why,
                          "expect": proposal.expect, "signal": proposal.signal.kind}, indent=1))
        return 0
    print(proposal.plan())
    _print_advice(stream, signals[0], proposal.size)
    return 0


def cmd_grant(a) -> int:
    from datetime import date, timedelta

    grant = supervisor.Grant(
        words=a.said,
        runs=tuple(a.run or ()),
        kinds=tuple(a.kind or ()),
        params=tuple(a.param or ()),
        most=a.most,
        until=a.until or (date.today() + timedelta(days=1)).isoformat(),
    ).save()
    print(f"grant signed: {grant.most} intervention(s), runs {', '.join(grant.runs) or 'any'}, "
          f"kinds {', '.join(grant.kinds) or 'any'}, until {grant.until}")
    print(f"  in whose words: {grant.words}")
    return 0


def cmd_grants(a) -> int:
    rows = supervisor.load()
    if not rows:
        print("no grant: the supervisor may read and propose, and nothing else")
        return 0
    for g in rows:
        print(f"{g.signed} · {g.most} intervention(s) · until {g.until}")
        print(f"  runs {', '.join(g.runs) or 'any'}; kinds {', '.join(g.kinds) or 'any'}; "
              f"params {', '.join(g.params) or 'any'}")
        print(f"  words: {g.words}")
    return 0


def cmd_act(a) -> int:
    stream = from_ledger(a.run)
    signals = [s for s in perceive(stream) if s.kind == a.kind]
    if not signals:
        print(f"no {a.kind} signal on {stream.run_id[:8]}", file=sys.stderr)
        return 1
    proposal, problems = supervisor.propose(stream, signals[0])
    if proposal is None:
        print("no arm: " + "; ".join(problems), file=sys.stderr)
        return 1
    running = (stream.status or "").lower().startswith("running")
    if a.live and running and not a.stop:
        print("the voyage is still running: pass --stop to end it at a step boundary, or wait for it to dock",
              file=sys.stderr)
        return 1
    step = a.step or _latest_checkpoint(stream.run_id) or stream.last_step
    try:
        out = supervisor.act(
            proposal,
            run_id=stream.run_id,
            stop=supervisor.stop_run if (a.live and a.stop) else None,
            queue=not a.no_queue,
            dry_run=not a.live,
            resume_step=step,
        )
    except PermissionError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    if not a.live:
        print("DRY RUN (nothing written, nothing stopped)")
        print(out["plan"])
        print(f"  resume from step {step}")
        return 0
    if a.stop:
        waited = _wait_stopped(stream.run_id, a.wait)
        print(f"stopped; the ledger says {waited}")
    print(f"arm {out['arm']} added on the {proposal.size} charter v{proposal.version}: "
          + ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(out["sets"].items())))
    if out.get("spec"):
        print(f"  spec fitouts/{out['spec']}")
    if out.get("queued"):
        print(f"  queued: {out['line']} (on the grant's words)")
    if not a.no_queue:
        print("  remember it: `thorp autorl sim --backfill --size " + proposal.size + "` folds its result into SIM")
    return 0


def _latest_checkpoint(run_id: str) -> int | None:
    """The newest step a checkpoint was written at, else None (the caller falls back to the last metric)."""
    try:
        from nothingup.kernel import train_mlx as train

        steps = train.checkpoint_steps(run_id)
    except Exception:  # noqa: BLE001  a box without the run's checkpoints is not an error here
        return None
    return max(steps) if steps else None


def _wait_stopped(run_id: str, seconds: int = 300) -> str:
    """Wait for the ledger to show the voyage stopped: an arm grown before the checkpoint exists seeds the wrong step."""
    from nothingup.viable import ledger

    end = time.time() + seconds
    while time.time() < end:
        row = ledger.reader().get_run(run_id)
        status = (row or {}).get("status") or ""
        if not status.lower().startswith("running"):
            return status or "no status"
        time.sleep(5)
    return "still running after the wait: the checkpoint may not be written"


def _print_advice(stream, signal, size: str) -> None:
    """The proposer's memory, before it proposes: has this problem been edited for before, and how did it go?"""
    lines = sim.advise(signal, size=size, context=sim.context_of(stream.spec))
    for line in lines:
        print("  " + line)


def cmd_lineage(a) -> int:
    rows = supervisor.interventions(a.size)
    if not rows:
        print(f"no AutoRL intervention on the {a.size} charter")
        return 0
    for r in rows:
        seeded = (r["delta"] or {}).get("seeded_from") or {}
        print(f"{r['key']:24} v{r['version']} · from {str(seeded.get('run'))[:8]} step {seeded.get('step')}")
        print(f"  {', '.join(f'{k}={json.dumps(v)}' for k, v in sorted((r['delta'] or {}).items()))}")
        if r.get("why"):
            print(f"  why: {r['why'][:120]}")
    return 0


def cmd_sim(a) -> int:
    """Read the memory, and (with --backfill) reconstruct and observe it from the store and the ledger."""
    if a.backfill:
        report = sim.backfill(a.size)
        print(f"SIM rebuilt for the {a.size} charter: {report['entries']} edit(s), {report['added']} added")
    entries = sim.recall(size=a.size)
    if a.json:
        print(json.dumps([asdict(e) for e in entries], indent=1))
        return 0
    print(sim.summary(entries))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="thorp autorl", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)

    s = sub.add_parser("replay", help="T0: score the Perceptors against known faults on the fleet's own voyages")
    s.add_argument("--size", default="300k")
    s.add_argument("--limit", type=int, default=8)
    s.add_argument("--run", action="append", help="replay this run (repeatable) instead of the newest")
    s.add_argument("--no-inject", action="store_true", help="read the curves as they are, inject nothing")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_replay)

    s = sub.add_parser("show", help="one voyage's signals, read from the ledger")
    s.add_argument("run")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("propose", help="the arm a signal would add (writes nothing)")
    s.add_argument("run")
    s.add_argument("--kind")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_propose)

    s = sub.add_parser("grant", help="record Justin's bounded standing words for interventions")
    s.add_argument("--said", required=True, help="his words, and when")
    s.add_argument("--run", action="append", help="the run id or prefix the grant covers (repeatable; default any)")
    s.add_argument("--kind", action="append", help="the fault kind it covers (repeatable)")
    s.add_argument("--param", action="append", help="the charter parameter it may change (repeatable)")
    s.add_argument("--most", type=int, default=1, help="how many interventions it allows")
    s.add_argument("--until", help="the last day it holds, YYYY-MM-DD")
    s.set_defaults(fn=cmd_grant)

    s = sub.add_parser("grants", help="the grants in force")
    s.set_defaults(fn=cmd_grants)

    s = sub.add_parser("act", help="apply one intervention (a dry run unless --live)")
    s.add_argument("run")
    s.add_argument("--kind", required=True)
    s.add_argument("--live", action="store_true", help="write the arm and queue it; needs a grant")
    s.add_argument("--stop", action="store_true", help="SIGTERM the voyage first and wait for its checkpoint")
    s.add_argument("--no-queue", action="store_true", help="add the arm but leave the sailing to a person")
    s.add_argument("--step", type=int, help="the checkpoint step to seed from (default the newest)")
    s.add_argument("--wait", type=int, default=300, help="seconds to wait for the stop")
    s.set_defaults(fn=cmd_act)

    s = sub.add_parser("lineage", help="the interventions this supervisor has made")
    s.add_argument("size", nargs="?", default="300k")
    s.set_defaults(fn=cmd_lineage)

    s = sub.add_parser("sim", help="the self-improvement memory: why each edit was made, and how it went")
    s.add_argument("--size", default="300k")
    s.add_argument("--backfill", action="store_true", help="reconstruct and observe the memory from the store and ledger")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_sim)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
