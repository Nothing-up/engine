"""S2 coordinator daemon poll loop.

Extracted from `nothingup.viable.s2_coordination.lanes` so the lane scheduling/state helpers
and the long-running daemon loop can be read and evolved independently.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

from nothingup.kernel import paths
from nothingup.viable import coordinated, store
from nothingup.viable.s2_coordination.admission import local_gpu_busy
from nothingup.viable.s2_coordination.notifier import alert

if TYPE_CHECKING:
    from nothingup.viable.s2_coordination.lanes import Line


def _run_loop(done: Path | None = None, root: Path | None = None,
        poll_s: float = 30.0, key=None, outside=None, launch=None, log=None, until_empty: bool = True,
        hired=None, steward=None, orphans=None, gate_check=None, local_busy=None) -> None:  # fmt: skip
    from nothingup.viable.s2_coordination import lanes as _L
    if key is None:
        key = _L.has_key
    if outside is None:
        outside = _L.outside_voyage
    if hired is None:
        hired = _L.ship_out
    done = done or paths.resolve("specs/queue-done.txt")
    root = root or paths.ROOT
    specs = paths.resolve("specs")

    def say(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        (log or (lambda m: print(m, flush=True)))(line)

    custom = launch is not None
    # Acquire cluster-wide Postgres session advisory lock BEFORE adopting s2_at_sea or hiring GPUs so
    # rolling Container App deploys hand off cleanly without duplicate hires or false "lost" sweeps.
    leader_cm = (
        _L.coordinator_leader_lock(log=say)
        if (not custom and not store.aboard())
        else contextlib.nullcontext()
    )
    with leader_cm:
        _run_loop_body(
            done=done,
            root=root,
            specs=specs,
            poll_s=poll_s,
            key=key,
            outside=outside,
            launch=launch,
            say=say,
            until_empty=until_empty,
            hired=hired,
            steward=steward,
            orphans=orphans,
            gate_check=gate_check,
            local_busy=local_busy,
        )


def _run_loop_body(
    *,
    done: Path,
    root: Path,
    specs: Path,
    poll_s: float,
    key,
    outside,
    launch,
    say,
    until_empty: bool,
    hired,
    steward,
    orphans,
    gate_check,
    local_busy,
) -> None:
    from nothingup.viable.s2_coordination import lanes as _L

    def default_launch(ln: Line, slot: int = 0):
        out = None
        if ln.kind == "spec":
            out_path = root / "data" / "runs" / f"{ln.payload}.out"
            out_path.parent.mkdir(
                parents=True, exist_ok=True
            )  # a voyage's log folder is made here, never forgotten
            # "a", not "w" (18 November, the audit): a retry of a line that could not start opened the same log and
            # erased what the first try had said, the only evidence of why it failed
            out = open(out_path, "a")  # noqa: SIM115
        elif ln.kind in ("cmd", "intelligence"):
            # a queued audit or probe gets its own log, not the coordinator's: `cmd:` output interleaved
            # into queue.out is unreadable exactly when the audit is the thing you are watching for
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", ln.payload).strip("-")[:70] or "cmd"
            out_path = root / "data" / "runs" / f"cmd-{slug}.out"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out = open(out_path, "a")  # noqa: SIM115 - appended, as the voyage's log is (18 November)
        cmd = _L.command(ln)
        # a local lane's seats sit after the earlier local lanes' in the helm (the Mac's are 0.., as before)
        helm_slot = slot + (_L.helm_offset(ln.lane) if _L.kind_of(ln.lane) == "local" else 0)
        # 24 November (VSM audit #3): NOTHINGUP_COORDINATOR=1 is set ONLY on `spec` launches; `cmd:` / `intelligence`
        # shells have NOTHINGUP_COORDINATOR and NOTHINGUP_QUEUE_BY stripped so a shell line cannot spawn uncoordinated
        # voyages or inherit queue-edit authority.
        env = {
            **os.environ,
            "NOTHINGUP_HELM_SLOT": str(helm_slot),
            "NOTHINGUP_HELM_SLOTS": str(_L.helm_slots_total()),
            "PYTHONUNBUFFERED": "1",  # a line's log streams as it happens (1 December: fit-out/pull progress was invisible)
            coordinated.LINE: ln.text,
            coordinated.LANE: ln.lane,
            coordinated.SEAT: str(slot),
        }
        if ln.kind == "spec":
            env[coordinated.MARKER] = "1"
        else:
            env.pop(coordinated.MARKER, None)
            env.pop("NOTHINGUP_QUEUE_BY", None)
        # its own session (11 November): a signal to the coordinator's process group, which is what launchd
        # sends when the job ends, must not reach a voyage. What stops a line signals the line's own group.
        p = subprocess.Popen(
            cmd,
            cwd=root,
            shell=isinstance(cmd, str),
            stdout=out or None,
            stderr=subprocess.STDOUT if out else None,
            env=env,
            start_new_session=True,
        )  # noqa: S602
        if out:
            out.close()
        return p

    custom = launch is not None
    # S3's purser beside the lanes (12 November): it calls each voyage's waters, and in S5's `routing` mode sends
    # the ones it calls foreign to the Vast lane. Not in a test's custom launch, unless the test hands one in.
    if steward is None and not custom:
        from nothingup.viable.s3_control.purser import Steward

        steward = Steward(say)
    if orphans is None and not custom:  # a test's custom launch never reaches for Vast.ai unless it hands one in
        orphans = _L.report_orphans
    if gate_check is None and not custom:  # VSM audit #1: pre-launch read-only S3 gate in production
        gate_check = lambda ln: _L._s3_gate_check(ln, specs)  # noqa: E731
    if local_busy is None:
        local_busy = (lambda _ln=None: None) if custom else local_gpu_busy
    orphans_told: set[int] = set()
    orphans_at = float("-inf")
    launch = launch or default_launch
    running: dict[str, list[dict]] = {lane: [] for lane in _L.lane_names()}  # metasystem.s2_lane_defs (item 11)
    told: dict[str, str | None] = {lane: None for lane in _L.lane_names()}
    held_told: str | None = None  # the lines waiting on a closed lane, as last said (one message per state)
    swept = float("-inf")  # when the heartbeats were last swept (the first sweep is in the first loop)
    attempts: dict[str, int] = {}
    box_failures: dict[str, int] = {}  # fit-outs failed in a row, a charter lane (persisted in metasystem.s2_lane_defs)
    mac_failures: dict[str, int] = {}  # fast failures in a row, a local lane (persisted in metasystem.s2_lane_defs)
    for _lane in _L.lane_names():
        _bs = _L._load_breaker_state(_lane)
        if _bs.get("box_failures"):
            box_failures[_lane] = int(_bs["box_failures"])
        if _bs.get("slow_failures"):
            box_failures[f"{_lane}:slow"] = int(_bs["slow_failures"])
        if _bs.get("mac_failures"):
            mac_failures[_lane] = int(_bs["mac_failures"])
        if _bs.get("pinned_retried"):
            _L._PINNED_RETRIED.update(str(x) for x in _bs["pinned_retried"])
    scores_tried: set[str] = set()  # runs whose deferred readings this coordinator has queued (queue_deferred_scores)
    deferred_at = float("-inf")
    dry_since: dict[str, float] = {}  # a local lane with nothing queued for it and nothing at sea: since when
    dry_told: set[str] = set()
    last_exp_sig: tuple | None = None
    last_exp_at = float("-inf")
    EXP_REFRESH_MAX_S = 300.0
    # adopt what the last coordinator left at sea: every at-sea row, then the old pid file
    pending_reattach: list = []  # charters whose ships wait for another container's lease to lapse (audit finding 1)
    try:
        _L._adopt(running, specs, done, root, say, deferred=pending_reattach, reattach=not custom)
    except Exception as e:  # noqa: BLE001 - a start that cannot adopt still runs the queue
        say(f"S2: what was at sea could not be adopted: {e}")
    try:
        _L._reap_runs(say)
    except Exception as e:  # noqa: BLE001 - a cleanup must never stop the queue
        say(f"S2: could not close stale runs: {e}")
    while True:
        if pending_reattach:
            try:
                _L.retry_reattach(pending_reattach, running, done, root, say)
            except Exception as e:  # noqa: BLE001 - a look at Vast.ai must never stop the queue
                say(f"S2: waiting charters could not be looked at: {e}")
        for row in list(_L._unsunk):  # rows whose history is written but which the store would not delete
            _L._leave_sea(row)
        # the seats that ended (a lane may hold several now)
        for lane, seats in running.items():
            for seat in list(seats):
                code = seat["proc"].poll()
                # a voyage that is alive but has stopped writing its log is stuck, and nobody may be watching
                # (17 November): said once per seat, never stopped on (see `_stalled`)
                if (
                    code is None
                    and seat["line"].kind == "spec"
                    and not seat.get("stalled")
                    and _L._stalled(seat, root)
                ):
                    seat["stalled"] = True
                    hint = (
                        " - its box may be out of contact (see data/runs/charter.log)"
                        if _L.kind_of(lane) == "charter"
                        else ""
                    )
                    say(f"[{lane}] {seat['line'].text}: its log has not moved for {int(_L.STALL_S // 60)} min{hint}")
                    alert(
                        f"[{lane}] {seat['line'].text}: its log has not moved for {int(_L.STALL_S // 60)} min - "
                        f"it is alive but not progressing; look at the log{hint}",
                        kind="stall",
                        severity="error",
                        lane=lane,
                        line=seat["line"].text,
                    )
                timeout = seat["line"].timeout
                if (
                    code is None
                    and timeout
                    and time.time() - float(seat.get("since_ts") or time.time()) > timeout
                ):
                    label = f"{timeout // 60} min" if timeout >= 60 else f"{timeout} s"
                    say(f"[{lane}] {seat['line'].text} timed out after {label}")
                    # a voyage stops on SIGTERM by finishing its step and saving a checkpoint (11 November):
                    # give it the time to; a cmd: keeps the short grace it always had
                    code = _L._stop(seat["proc"], grace=180.0 if seat["line"].kind == "spec" else 2.0)
                if code is not None:
                    say(f"[{lane}] {seat['line'].text} exited {code}")
                    if (
                        isinstance(code, int)
                        and code not in (0, 143, -15)  # 143/-15 are a SIGTERM pause: resumable, not a failure
                        # a voyage and a queued `cmd:` alike: the 21m's reading is a cmd line, and a lost reading
                        # must not be something a person finds out about in the morning (17 November)
                        and seat["line"].kind in ("spec", "cmd")
                        and _L.kind_of(lane) != "charter"  # a box that dies abroad is the breaker's to report, not this
                    ):
                        alert(
                            f"[{lane}] {seat['line'].text} ended {code} - a failure, not a pause; see its log",
                            kind="failure",
                            severity="error",
                            lane=lane,
                            line=seat["line"].text,
                        )
                    _L._record(
                        done,
                        seat["line"].text,
                        seat.get("started")
                        or seat.get("since")
                        or time.strftime("%Y-%m-%dT%H:%M:%S"),
                        code,
                        row=seat.get("row"),
                    )
                    _L._children.discard(seat["proc"].pid)
                    attempts.pop(seat["line"].text, None)
                    seats.remove(seat)
                    if _L.kind_of(lane) == "charter" and seat["line"].kind == "spec":
                        _L._charter_ended(lane, seat, code, box_failures, say)
                    elif code != 0 and seat["line"].routed:
                        _L._come_home(seat["line"], say)
                    elif _L.kind_of(lane) != "charter" and seat["line"].kind == "spec":
                        _L._mac_fast_fail(lane, seat, code, mac_failures, say)
                    if not custom:  # every few lines, S4's audit (not in a test's custom launch)
                        _L.queue_audit(say)
        # a run whose heartbeat stopped with nothing at sea covering it is lost (11 November, item 11)
        if time.monotonic() - swept > _L.SWEEP_EVERY_S:
            swept = time.monotonic()
            try:
                _L._sweep_lost(running, say)
            except Exception as e:  # noqa: BLE001 - a record must never stop the queue
                say(f"S2: could not sweep the heartbeats: {e}")
        try:
            raw = _L.pending()
        except store.StoreDown as e:  # the store is the queue: wait for it, do not die on it
            say(f"S2: the queue could not be read: {e}")
            time.sleep(poll_s)
            continue
        # 24 November (VSM audit #5): event-driven expedition state refresh (only when queue or at-sea state
        # changes, or every EXP_REFRESH_MAX_S backstop, rather than re-parsing every spec on every 30s tick).
        exp_sig = (
            tuple(raw),
            tuple((k, tuple(s["line"].text for s in v)) for k, v in sorted(running.items())),
        )
        if exp_sig != last_exp_sig or time.monotonic() - last_exp_at > EXP_REFRESH_MAX_S:
            last_exp_sig, last_exp_at = exp_sig, time.monotonic()
            try:
                from nothingup.viable import liberty_machine

                liberty_machine.refresh_expedition_states()
            except Exception as e:  # noqa: BLE001 - a status write must never stop the queue
                say(f"S2: could not write the expedition states: {e}")
            finally:
                with contextlib.suppress(Exception):
                    from nothingup.viable.ledger import close_reader

                    close_reader()
        lines = []
        for t in raw:
            try:
                lines.append(_L.parse(t, specs))
            except Exception as e:  # noqa: BLE001 - one unreadable line must not stop the lane
                say(f"S2: cannot read the queue line {t!r}: {e}")
        if steward is not None:
            lines = steward.steer(lines, [seat["line"].text for seats in running.values() for seat in seats])
        have_key = key()
        if orphans is not None and have_key and time.monotonic() - orphans_at > _L.ORPHAN_EVERY_S:
            orphans_at = time.monotonic()
            orphans(say, orphans_told)
        if not custom and time.monotonic() - deferred_at > _L.DEFERRED_EVERY_S:
            deferred_at = time.monotonic()
            out_now = [seat["line"] for seats in running.values() for seat in seats]
            _L.queue_deferred_scores(say, scores_tried, {x.run_id for x in out_now if x.run_id}, raw + [x.text for x in out_now])
        _L.lane_defs(fresh=True)  # a lane added, disabled or re-seated in metasystem.s2_lane_defs since the last loop
        for lane in _L.enabled_lanes():
            running.setdefault(lane, [])
            told.setdefault(lane, None)
            if _L.kind_of(lane) not in _L.KINDS:  # a row of a kind with no launcher yet: it takes nothing
                why = f"lane {lane} is of kind {_L.kind_of(lane)!r}, which has no launcher"
                if why != told[lane]:
                    say(f"[{lane}] in port: {why}")
                told[lane] = why
                continue
            while True:
                # the cap is read again after every take (24 November, the audit): it is decided by the line at
                # the head and what is running, both of which a take changes; read once before the loop, a 300k
                # followed by a 9m filled both seats of a two-seat Mac in one pass, the two voyages on one GPU
                capacity = _L.capacity_for(lane, lines, running)
                if len(running[lane]) >= capacity:
                    break
                at_sea = [seat["line"] for seats in running.values() for seat in seats]
                ln, why = _L.next_for(lane, lines, at_sea, have_key, gate_check=gate_check)
                if ln is None:
                    if why and why != told[lane]:
                        say(f"[{lane}] in port: {why}")
                        if "its spec is missing" in why:  # next_for's words since specs moved to the store
                            # nobody may be watching (24 November: the lane sailed fifteen missing-spec lines,
                            # alerting one by one, instead of saying once what the whole batch needed)
                            alert(
                                f"[{lane}] {why}: it waits until its spec is written (or drop it and requeue by hand)",
                                kind="missing_spec",
                                severity="warn",
                                lane=lane,
                            )
                        elif "S3 gate refused:" in why:
                            alert(
                                f"[{lane}] {why}: held in port by S3 gate (fix spec or opt in)",
                                kind="gate_refused",
                                severity="warn",
                                lane=lane,
                            )
                    told[lane] = why
                    if why is None and not running[lane] and _L.kind_of(lane) == "local":
                        dry_since.setdefault(lane, time.monotonic())  # nothing queued for it: the lane is dry
                    break
                dry_since.pop(lane, None)
                dry_told.discard(lane)
                # 24 November (VSM audit #3): S2 itself retires a spec whose run is already finished in the ledger
                # (e.g., brought home by `thorp charter attach`), so S1 never impersonates S2 to edit the queue.
                if not custom and ln.kind == "spec" and ln.run_id and _L._ledger_status(ln.run_id) == "finished":
                    if not _L.take(ln.text):
                        break
                    now = time.strftime("%Y-%m-%dT%H:%M:%S")
                    say(f"[{lane}] {ln.text}: run {ln.run_id[:12]} is already finished in the ledger; retired")
                    _L._record(done, ln.text, now, "already-finished")
                    lines = [x for x in lines if x is not ln]
                    continue
                if _L.kind_of(lane) == "local" and ln.kind != "wait" and outside():
                    if told[lane] != "outside":
                        say(f"[{lane}] in port: a voyage started outside the queue is at sea")
                    told[lane] = "outside"
                    break
                if _L.kind_of(lane) == "local" and ln.kind != "wait" and (why := local_busy(ln)):
                    if why != told[lane]:
                        say(f"[{lane}] in port: {why}")
                    told[lane] = why
                    break
                if _L.kind_of(lane) == "charter" and ln.kind == "spec" and (why := hired()):
                    if why != told[lane]:
                        say(f"[{lane}] in port: {why}")
                    told[lane] = why
                    break
                now = time.strftime("%Y-%m-%dT%H:%M:%S")
                if ln.kind == "wait":
                    if not _L.take(ln.text):
                        break  # edited away meanwhile: read the queue again next time
                    told[lane] = None
                    say(f"[{lane}] {ln.text}: docked, going on")
                    _L._record(done, ln.text, now, 0)
                    lines = [x for x in lines if x is not ln]
                    continue
                # the lowest free seat, not the count of seats taken: with seat 1 still out and seat 0 home,
                # the count is 1 again and the new voyage would wait on the helm its neighbour holds
                used = {int(seat.get("slot") or 0) for seat in running[lane]}
                seat_no = next(i for i in range(len(used) + 1) if i not in used)
                # the line leaves the queue and its at-sea row is written in one step (11 November)
                try:
                    taken, row = _L._to_sea(ln, lane, seat_no, now, say)
                except store.StoreDown as e:  # the store went between the read and the take: next loop
                    say(f"S2: the queue could not be written: {e}")
                    break
                if not taken:
                    break  # edited away meanwhile: read the queue again next time
                told[lane] = None
                say(f"[{lane}] starting {ln.text}")
                try:
                    p = launch(ln) if custom else launch(ln, seat_no)
                except Exception as e:  # noqa: BLE001 - one broken line must not take the queue down
                    # the line was taken; retry it twice (requeued at the end, so it cannot wedge the head),
                    # then record the failure and let the queue go on. Either way its at-sea row goes: it
                    # never sailed. Requeued before the row is deleted, so a death between the two leaves
                    # the line queued (and a row a restart records as lost), never in neither place.
                    n = attempts.get(ln.text, 0) + 1
                    attempts[ln.text] = n
                    if n < 3:
                        say(f"[{lane}] {ln.text} could not start (attempt {n}/3): {e}")
                        try:
                            _L.append(ln.text)
                        except Exception as e2:  # noqa: BLE001
                            if not (isinstance(e2, ValueError) and "already queued" in str(e2)):
                                # 18 November (the audit): the requeue failed and the line was dropped without a word, in
                                # neither place. Its at-sea row stays (the line is visible, and a restart records it as
                                # lost) and a person is told. (A line already queued again by hand is not lost: go on.)
                                say(f"[{lane}] {ln.text} could not be requeued ({e2}); it stays at sea in the store, not dropped")
                                alert(
                                    f"[{lane}] {ln.text}: could not start and could not be put back in the queue ({e2}); "
                                    "its at-sea row is kept: requeue it by hand",
                                    kind="requeue_failed",
                                    severity="error",
                                    lane=lane,
                                    line=ln.text,
                                )
                                lines = [x for x in lines if x is not ln]
                                continue
                        _L._leave_sea(row)
                    else:
                        say(f"[{lane}] {ln.text} could not start after 3 attempts: {e}")
                        _L._record(done, ln.text, now, 1, row=row)
                        attempts.pop(ln.text, None)
                    lines = [x for x in lines if x is not ln]
                    continue
                _L._children.add(p.pid)
                _L._seat_pid(row, p.pid, say)
                running[lane].append(
                    {
                        "line": ln,
                        "proc": p,
                        "since": now,
                        "started": now,
                        "since_ts": time.time(),
                        "slot": seat_no,
                        "row": row,
                    }
                )
                lines = [x for x in lines if x is not ln]
        for lane, since in list(dry_since.items()):
            if running.get(lane):  # something sails there now (a line started outside this loop's take)
                dry_since.pop(lane, None)
            elif time.monotonic() - since > _L.IDLE_ALERT_S and lane not in dry_told:
                dry_told.add(lane)
                suggestion = ""
                auto_queued = False
                with contextlib.suppress(Exception):
                    from nothingup.viable.s4_intelligence import backlog
                    from nothingup.viable.s5_policy import charter as s5

                    pick_item = backlog.pick()
                    if pick_item is not None:
                        if bool(s5.terms().get("auto_backlog", False)):
                            fill_line = f"{_L.FILL} {pick_item.line}"
                            _L.append(fill_line)
                            say(f"[{lane}] idle: S5 auto_backlog is on; queued S4 backlog item {fill_line!r}")
                            auto_queued = True
                        else:
                            suggestion = f"; S4 backlog top pick: {pick_item.line} (feeds: {pick_item.decision})"
                if not auto_queued:
                    alert(
                        f"[{lane}] nothing queued for this lane for {int(_L.IDLE_ALERT_S // 60)} min: it is idle "
                        f"(queue a line, or a `fill:` line for its spare hours{suggestion})",
                        kind="idle",
                        severity="info",
                        lane=lane,
                    )
        try:
            _L._write_state(running)
        except Exception as e:  # noqa: BLE001 - what is out is a record, not the work: the lanes sail on
            say(f"S2: what is out could not be recorded: {e}")
        with contextlib.suppress(Exception):
            _L._write_procs(running, root)
        idle = all(len(seats) == 0 for seats in running.values())
        # what is still to sail: a line of a lane that can take it (enabled, of a kind with a launcher; a charter
        # lane's only with a key), so a disabled lane's lines wait in the queue as a keyless Vast lane's do
        sails = {k for k in _L.enabled_lanes() if _L.kind_of(k) in _L.KINDS and (_L.kind_of(k) == "local" or have_key)}
        left: list[_L.Line] = []
        held: dict[str, int] = {}
        try:
            still = _L.pending()
        except store.StoreDown as e:  # the store is the queue: wait for it, do not die on it
            say(f"S2: the queue could not be read: {e}")
            time.sleep(poll_s)
            continue
        for t in still:
            try:
                x = _L.parse(t, specs)
            except Exception:  # noqa: BLE001 - one unreadable line must not stop the lane
                continue
            # a spec line whose file is missing or refused by S3 gate cannot sail (24 November, VSM audit #1)
            missing_or_refused = x.kind == "spec" and (
                not _L.spec_exists(x, specs) or (gate_check is not None and bool(gate_check(x)))
            )
            if x.lane in sails and not missing_or_refused:
                left.append(x)
            else:
                held[x.lane] = held.get(x.lane, 0) + 1
        # A line no open lane can take is not an empty queue (17 November: the 21m waited two hours behind a paused
        # Vast lane while the coordinator said "queue empty"). Say what is waiting, once for each state it is in, so a
        # closed lane can never hold the queue in silence; and tell a person, since no one may be watching.
        waiting = ", ".join(f"{n} line(s) on the {lane} lane" for lane, n in sorted(held.items()))
        if held:
            sig = ", ".join(f"{lane}:{n}" for lane, n in sorted(held.items()))
            if sig != held_told:
                open_now = set(_L.enabled_lanes())
                detail = "; ".join(
                    f"{n} line(s) for the {lane} lane, "
                    + ("which is closed" if lane not in open_now else "which cannot take them yet")
                    for lane, n in sorted(held.items())
                )
                say(f"in port: {detail} (`thorp lane {sorted(held)[0]} open` when it should sail)")
                alert(
                    f"{waiting}: the queue is waiting, not empty",
                    kind="held",
                    severity="warn",
                    lane=sorted(held)[0],
                )
            held_told = sig
        else:
            held_told = None
        if until_empty and idle and not left:
            with contextlib.suppress(Exception):
                _L._write_procs({}, root)
            if held:  # a manual run ends as it always did, but never calls a waiting queue empty
                say(f"nothing this coordinator can sail: {waiting}")
            else:
                say(
                    "queue empty"
                    + ("" if have_key or not still else " (the Vast lane's lines wait for a key)")
                )
            return
        time.sleep(poll_s)
