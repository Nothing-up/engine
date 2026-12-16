"""S3*: independent operational sweep, runnable out-of-band from the S2 coordinator (24 November 2026, VSM audit #5).

In Beer's VSM, S3* must operate sporadically and independently of S2/S1 reporting so it still catches failures
when S2 itself stalls or crashes. This module can be run on a schedule (`io.thorp.schedule`) or by hand:

    uv run thorp s3star sweep

What one sweep checks, independently of `lanes.py`:
1. Coordinator liveness (`lanes.coordinator()`): alerts (`kind="coordinator_down"`, `severity="critical"`)
   when no coordinator holds `data/lanes.lock` while lines are pending in `metasystem.s2_queue_lines`.
2. Vast.ai charter audit (`s3star_audit.charter.audit` + warm-box reap): detects orphans and ghosts even if
   the coordinator loop is dead, honouring S5's `auto_release_orphans` term.
3. Run-state heartbeat sweep & legacy stale-run closure (`run_state.sweep` + `run_state.reap_legacy_runs`).
4. Queue lints (`liberty_machine.lint_queue`): raises `metasystem.s5_alerts` (`kind="lint"`) for broken/duplicate lines.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time


def run_sweep(log=print, make_vast=None, now: float | None = None) -> dict:
    """Run one independent S3* audit sweep across S2, S1 run states, and Vast.ai hires."""
    from nothingup.viable import liberty_machine, run_state
    from nothingup.viable.s2_coordination import lanes, queue_store

    now = time.time() if now is None else now
    out: dict = {
        "coordinator": None,
        "pending": 0,
        "orphans": [],
        "released": [],
        "ghosts": [],
        "swept_lost": [],
        "reaped_legacy": 0,
        "lints": [],
        "errors": [],
    }

    # 1. Coordinator liveness check
    try:
        coord = lanes.coordinator()
        # a sweep that runs as a job of its own cannot see the coordinator's lock file: with a store, the cluster-wide
        # leader lock is the answer (16 December, audit finding 1)
        from nothingup.viable.s2_coordination import leases, supervisor

        up = supervisor.coordinator_up() if leases.available() else None
        if up is not None:
            coord = {**coord, "running": up, "via": "postgres leader lock"}
        pending = queue_store.pending_texts()
        out["coordinator"] = coord
        out["pending"] = len(pending)
        if not coord.get("running") and pending:
            msg = f"S3*: no coordinator is holding the leader lock while {len(pending)} line(s) are pending in metasystem.s2_queue_lines"
            log(msg)
            lanes.alert(msg, kind="coordinator_down", severity="critical")
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"coordinator check: {e}")

    # 2. Vast.ai orphan / ghost audit (independent of S2's loop)
    try:
        if lanes.has_key():
            from nothingup.viable.s1_operations import charter as s1
            from nothingup.viable.s3_control import charter as s3
            from nothingup.viable.s3star_audit import charter as s3star

            vast = (make_vast or s1.Vast)()
            warm = [w for w in s3.warm_now() if float(w.get("warm_until") or 0) <= now]
            if warm:
                s1.reap_warm(vast, log=log, now=now)
            release = lanes.auto_release_orphans()
            res = s3star.audit(vast, release_orphans=release, log=log)
            out["orphans"] = list(res.get("orphans") or [])
            out["released"] = list(res.get("released") or [])
            out["ghosts"] = list(res.get("ghosts") or [])
            for oid in out["orphans"]:
                verb = "released" if oid in out["released"] else "NOT released (S5 auto_release_orphans is off)"
                lanes.alert(
                    f"S3*: orphan Vast instance {oid} found with no berth held ({verb})",
                    kind="orphan",
                    severity="error",
                    lane="vast",
                )
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"charter audit: {e}")

    # 3. Heartbeat sweep and legacy stale-run closure (S1 ownership via run_state)
    try:
        if queue_store.enabled():
            live, held = lanes._covered()
            out["swept_lost"] = run_state.sweep(held, live, say=log)
            out["reaped_legacy"] = run_state.reap_legacy_runs(held, live, say=log)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"run_state sweep: {e}")

    # 4. Queue lints
    try:
        lints = liberty_machine.lint_queue()
        out["lints"] = lints
        if lints:
            lanes.alert(
                f"S3*: queue lint found {len(lints)} issue(s): {'; '.join(lints[:3])}",
                kind="lint",
                severity="warn",
            )
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"lint_queue: {e}")

    with contextlib.suppress(Exception):
        from nothingup.viable.ledger import close_reader

        close_reader()

    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="thorp s3star", description="S3* independent operational audit sweep")
    ap.add_argument("what", nargs="?", default="sweep", choices=["sweep"])
    ap.parse_args(argv)
    res = run_sweep()
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
