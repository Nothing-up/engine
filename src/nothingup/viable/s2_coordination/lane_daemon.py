"""S2 coordinator daemon poll loop.

Extracted from `nothingup.viable.s2_coordination.lanes` so the lane scheduling/state helpers
and the long-running daemon loop can be read and evolved independently.
Factored in Phase 6A with explicit `LaunchConfig`, `LaneState`, and deterministic `tick_lanes()`.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nothingup.kernel import paths
from nothingup.viable import coordinated, store
from nothingup.viable.s2_coordination.admission import local_gpu_busy
from nothingup.viable.s2_coordination.notifier import alert

if TYPE_CHECKING:
    from nothingup.viable.s2_coordination.lanes import Line

EXP_REFRESH_MAX_S = 300.0


@dataclass
class LaunchConfig:
    """Immutable dependency and configuration bundle for the coordinator poll loop."""

    done: Path
    root: Path
    specs: Path
    poll_s: float
    key: Callable[[], bool]
    outside: Callable[[], bool]
    launch: Callable[..., Any]
    say: Callable[[str], None]
    until_empty: bool
    hired: Callable[[], str | None]
    steward: Any = None
    orphans: Callable[..., Any] | None = None
    gate_check: Callable[[Any], Any] | None = None
    local_busy: Callable[..., Any] = field(default=lambda _ln=None: None)
    custom: bool = False


@dataclass
class LaneState:
    """Mutable coordinator runtime state across `tick_lanes()` iterations."""

    running: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    told: dict[str, str | None] = field(default_factory=dict)
    held_told: str | None = None
    swept: float = float("-inf")
    attempts: dict[str, int] = field(default_factory=dict)
    box_failures: dict[str, int] = field(default_factory=dict)
    mac_failures: dict[str, int] = field(default_factory=dict)
    scores_tried: set[str] = field(default_factory=set)
    deferred_at: float = float("-inf")
    dry_since: dict[str, float] = field(default_factory=dict)
    dry_told: set[str] = field(default_factory=set)
    last_exp_sig: tuple | None = None
    last_exp_at: float = float("-inf")
    orphans_told: set[int] = field(default_factory=set)
    orphans_at: float = float("-inf")
    pending_reattach: list[Any] = field(default_factory=list)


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


def _make_default_launch(root: Path, lane_mod: Any) -> Callable[..., Any]:
    def default_launch(ln: Line, slot: int = 0):
        out = None
        if ln.kind == "spec":
            out_path = root / "data" / "runs" / f"{ln.payload}.out"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out = open(out_path, "a")  # noqa: SIM115
        elif ln.kind in ("cmd", "intelligence"):
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", ln.payload).strip("-")[:70] or "cmd"
            out_path = root / "data" / "runs" / f"cmd-{slug}.out"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out = open(out_path, "a")  # noqa: SIM115
        cmd = lane_mod.command(ln)
        if not isinstance(cmd, (list, tuple)) or not cmd:
            raise ValueError(f"refusing non-argv command for queue line {ln.text!r}: {type(cmd).__name__}")
        cmd_argv = [str(part) for part in cmd]
        # Strip leading simple KEY=VAL assignments (e.g. PYTHONPATH=src) into env instead of invoking a shell,
        # while blocking loader/shell-injection environment variables.
        _blocked_env = frozenset({
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "DYLD_LIBRARY_PATH",
            "DYLD_FRAMEWORK_PATH",
            "PYTHONSTARTUP",
            "BASH_ENV",
            "ENV",
            "NODE_OPTIONS",
            "IFS",
            "PATH",
        })
        extra_env: dict[str, str] = {}
        while cmd_argv and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", cmd_argv[0]):
            k, v = cmd_argv.pop(0).split("=", 1)
            if k.upper() in _blocked_env or k.upper().startswith(("LD_", "DYLD_")):
                raise ValueError(f"refusing disallowed env override {k!r} in queue line {ln.text!r}")
            extra_env[k] = v
        if not cmd_argv:
            raise ValueError(f"refusing empty executable for queue line {ln.text!r}")
        helm_slot = slot + (lane_mod.helm_offset(ln.lane) if lane_mod.kind_of(ln.lane) == "local" else 0)
        env = {
            **os.environ,
            **extra_env,
            "NOTHINGUP_HELM_SLOT": str(helm_slot),
            "NOTHINGUP_HELM_SLOTS": str(lane_mod.helm_slots_total()),
            "PYTHONUNBUFFERED": "1",
            coordinated.LINE: ln.text,
            coordinated.LANE: ln.lane,
            coordinated.SEAT: str(slot),
        }
        if ln.kind == "spec":
            env[coordinated.MARKER] = "1"
        else:
            env.pop(coordinated.MARKER, None)
            env.pop("NOTHINGUP_QUEUE_BY", None)
        p = subprocess.Popen(
            cmd_argv,
            cwd=root,
            shell=False,
            stdout=out or None,
            stderr=subprocess.STDOUT if out else None,
            env=env,
            start_new_session=True,
        )
        if out:
            out.close()
        return p

    return default_launch


def tick_lanes(
    cfg: LaunchConfig,
    state: LaneState,
    *,
    lane_mod: Any = None,
    now_mono: float | None = None,
    now_wall: float | None = None,
    now_iso: str | None = None,
) -> str | None:
    """Execute one deterministic coordinator poll tick.

    Returns:
      - `"store_down"` if Postgres could not be read (caller should sleep and retry),
      - `"queue_empty"` or `"held"` if `cfg.until_empty` is set and all lanes are idle with nothing runnable,
      - `None` to continue looping.
    """
    if lane_mod is None:
        from nothingup.viable.s2_coordination import lanes as lane_mod

    _L = lane_mod
    mono = time.monotonic() if now_mono is None else float(now_mono)
    wall = time.time() if now_wall is None else float(now_wall)
    ts_iso = now_iso if now_iso is not None else time.strftime("%Y-%m-%dT%H:%M:%S")
    say = cfg.say

    if state.pending_reattach:
        try:
            _L.retry_reattach(state.pending_reattach, state.running, cfg.done, cfg.root, say)
        except Exception as e:  # noqa: BLE001
            say(f"S2: waiting charters could not be looked at: {e}")

    for row in list(_L._unsunk):
        _L._leave_sea(row)

    # 1. Reap exited seats, detect stalls and timeouts.
    for lane, seats in state.running.items():
        for seat in list(seats):
            code = seat["proc"].poll()
            if (
                code is None
                and seat["line"].kind == "spec"
                and not seat.get("stalled")
                and _L._stalled(seat, cfg.root)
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
                and wall - float(seat.get("since_ts") or wall) > timeout
            ):
                label = f"{timeout // 60} min" if timeout >= 60 else f"{timeout} s"
                say(f"[{lane}] {seat['line'].text} timed out after {label}")
                code = _L._stop(seat["proc"], grace=180.0 if seat["line"].kind == "spec" else 2.0)
            if code is not None:
                say(f"[{lane}] {seat['line'].text} exited {code}")
                if (
                    isinstance(code, int)
                    and code not in (0, 143, -15)
                    and seat["line"].kind in ("spec", "cmd")
                    and _L.kind_of(lane) != "charter"
                ):
                    alert(
                        f"[{lane}] {seat['line'].text} ended {code} - a failure, not a pause; see its log",
                        kind="failure",
                        severity="error",
                        lane=lane,
                        line=seat["line"].text,
                    )
                _L._record(
                    cfg.done,
                    seat["line"].text,
                    seat.get("started") or seat.get("since") or ts_iso,
                    code,
                    row=seat.get("row"),
                )
                _L._children.discard(seat["proc"].pid)
                state.attempts.pop(seat["line"].text, None)
                seats.remove(seat)
                if _L.kind_of(lane) == "charter" and seat["line"].kind == "spec":
                    _L._charter_ended(lane, seat, code, state.box_failures, say)
                elif code != 0 and seat["line"].routed:
                    _L._come_home(seat["line"], say)
                elif _L.kind_of(lane) != "charter" and seat["line"].kind == "spec":
                    _L._mac_fast_fail(lane, seat, code, state.mac_failures, say)
                if not cfg.custom:
                    _L.queue_audit(say)

    # 2. Periodic heartbeat sweep.
    if mono - state.swept > _L.SWEEP_EVERY_S:
        state.swept = mono
        try:
            _L._sweep_lost(state.running, say)
        except Exception as e:  # noqa: BLE001
            say(f"S2: could not sweep the heartbeats: {e}")

    # 3. Read pending queue lines.
    try:
        raw = _L.pending()
    except store.StoreDown as e:
        say(f"S2: the queue could not be read: {e}")
        return "store_down"

    # 4. Event-driven expedition state refresh.
    exp_sig = (
        tuple(raw),
        tuple((k, tuple(s["line"].text for s in v)) for k, v in sorted(state.running.items())),
    )
    if exp_sig != state.last_exp_sig or mono - state.last_exp_at > EXP_REFRESH_MAX_S:
        state.last_exp_sig, state.last_exp_at = exp_sig, mono
        try:
            from nothingup.viable import liberty_machine

            liberty_machine.refresh_expedition_states()
        except Exception as e:  # noqa: BLE001
            say(f"S2: could not write the expedition states: {e}")
        finally:
            with contextlib.suppress(Exception):
                from nothingup.viable.ledger import close_reader

                close_reader()

    lines = []
    for t in raw:
        try:
            allow_cmd = True
            if "cmd:" in t:
                checker = getattr(_L, "cmd_authorised", None)
                allow_cmd = bool(checker(t)) if callable(checker) else False
            if allow_cmd:
                lines.append(_L.parse(t, cfg.specs))
            else:
                lines.append(_L.parse(t, cfg.specs, allow_cmd=False))
        except Exception as e:  # noqa: BLE001
            say(f"S2: cannot read the queue line {t!r}: {e}")
    if cfg.steward is not None:
        lines = cfg.steward.steer(lines, [seat["line"].text for seats in state.running.values() for seat in seats])

    have_key = cfg.key()
    if cfg.orphans is not None and have_key and mono - state.orphans_at > _L.ORPHAN_EVERY_S:
        state.orphans_at = mono
        cfg.orphans(say, state.orphans_told)
    if not cfg.custom and mono - state.deferred_at > _L.DEFERRED_EVERY_S:
        state.deferred_at = mono
        out_now = [seat["line"] for seats in state.running.values() for seat in seats]
        _L.queue_deferred_scores(say, state.scores_tried, {x.run_id for x in out_now if x.run_id}, raw + [x.text for x in out_now])

    # 5. Dispatch runnable lines across enabled lanes.
    _L.lane_defs(fresh=True)
    for lane in _L.enabled_lanes():
        state.running.setdefault(lane, [])
        state.told.setdefault(lane, None)
        if _L.kind_of(lane) not in _L.KINDS:
            why = f"lane {lane} is of kind {_L.kind_of(lane)!r}, which has no launcher"
            if why != state.told[lane]:
                say(f"[{lane}] in port: {why}")
            state.told[lane] = why
            continue
        while True:
            capacity = _L.capacity_for(lane, lines, state.running)
            if len(state.running[lane]) >= capacity:
                break
            at_sea = [seat["line"] for seats in state.running.values() for seat in seats]
            ln, why = _L.next_for(lane, lines, at_sea, have_key, gate_check=cfg.gate_check)
            if ln is None:
                if why and why != state.told[lane]:
                    say(f"[{lane}] in port: {why}")
                    if "its spec is missing" in why:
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
                state.told[lane] = why
                if why is None and not state.running[lane] and _L.kind_of(lane) == "local":
                    state.dry_since.setdefault(lane, mono)
                break
            state.dry_since.pop(lane, None)
            state.dry_told.discard(lane)
            if not cfg.custom and ln.kind == "spec" and ln.run_id and _L._ledger_status(ln.run_id) == "finished":
                if not _L.take(ln.text):
                    break
                say(f"[{lane}] {ln.text}: run {ln.run_id[:12]} is already finished in the ledger; retired")
                _L._record(cfg.done, ln.text, ts_iso, "already-finished")
                lines = [x for x in lines if x is not ln]
                continue
            if _L.kind_of(lane) == "local" and ln.kind != "wait" and cfg.outside():
                if state.told[lane] != "outside":
                    say(f"[{lane}] in port: a voyage started outside the queue is at sea")
                state.told[lane] = "outside"
                break
            if _L.kind_of(lane) == "local" and ln.kind != "wait" and (why := cfg.local_busy(ln)):
                if why != state.told[lane]:
                    say(f"[{lane}] in port: {why}")
                state.told[lane] = why
                break
            if _L.kind_of(lane) == "charter" and ln.kind == "spec" and (why := cfg.hired()):
                if why != state.told[lane]:
                    say(f"[{lane}] in port: {why}")
                state.told[lane] = why
                break
            if ln.kind == "wait":
                if not _L.take(ln.text):
                    break
                state.told[lane] = None
                say(f"[{lane}] {ln.text}: docked, going on")
                _L._record(cfg.done, ln.text, ts_iso, 0)
                lines = [x for x in lines if x is not ln]
                continue
            used = {int(seat.get("slot") or 0) for seat in state.running[lane]}
            seat_no = next(i for i in range(len(used) + 1) if i not in used)
            try:
                taken, row = _L._to_sea(ln, lane, seat_no, ts_iso, say)
            except store.StoreDown as e:
                say(f"S2: the queue could not be written: {e}")
                break
            if not taken:
                break
            state.told[lane] = None
            say(f"[{lane}] starting {ln.text}")
            try:
                p = cfg.launch(ln) if cfg.custom else cfg.launch(ln, seat_no)
            except Exception as e:  # noqa: BLE001
                n = state.attempts.get(ln.text, 0) + 1
                state.attempts[ln.text] = n
                if n < 3:
                    say(f"[{lane}] {ln.text} could not start (attempt {n}/3): {e}")
                    try:
                        _L.append(ln.text)
                    except Exception as e2:  # noqa: BLE001
                        if not (isinstance(e2, ValueError) and "already queued" in str(e2)):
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
                    _L._record(cfg.done, ln.text, ts_iso, 1, row=row)
                    state.attempts.pop(ln.text, None)
                lines = [x for x in lines if x is not ln]
                continue
            _L._children.add(p.pid)
            _L._seat_pid(row, p.pid, say)
            state.running[lane].append(
                {
                    "line": ln,
                    "proc": p,
                    "since": ts_iso,
                    "started": ts_iso,
                    "since_ts": wall,
                    "slot": seat_no,
                    "row": row,
                }
            )
            lines = [x for x in lines if x is not ln]

    # 6. Idle alerts and optional S4 auto-backlog fill.
    for lane, since in list(state.dry_since.items()):
        if state.running.get(lane):
            state.dry_since.pop(lane, None)
        elif mono - since > _L.IDLE_ALERT_S and lane not in state.dry_told:
            state.dry_told.add(lane)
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

    # 7. Persist live state & check drain condition.
    try:
        _L._write_state(state.running)
    except Exception as e:  # noqa: BLE001
        say(f"S2: what is out could not be recorded: {e}")
    with contextlib.suppress(Exception):
        _L._write_procs(state.running, cfg.root)

    idle = all(len(seats) == 0 for seats in state.running.values())
    sails = {k for k in _L.enabled_lanes() if _L.kind_of(k) in _L.KINDS and (_L.kind_of(k) == "local" or have_key)}
    left: list[Line] = []
    held: dict[str, int] = {}
    try:
        still = _L.pending()
    except store.StoreDown as e:
        say(f"S2: the queue could not be read: {e}")
        return "store_down"
    for t in still:
        try:
            x = _L.parse(t, cfg.specs)
        except Exception:  # noqa: BLE001
            continue
        missing_or_refused = x.kind == "spec" and (
            not _L.spec_exists(x, cfg.specs) or (cfg.gate_check is not None and bool(cfg.gate_check(x)))
        )
        if x.lane in sails and not missing_or_refused:
            left.append(x)
        else:
            held[x.lane] = held.get(x.lane, 0) + 1

    waiting = ", ".join(f"{n} line(s) on the {lane} lane" for lane, n in sorted(held.items()))
    if held:
        sig = ", ".join(f"{lane}:{n}" for lane, n in sorted(held.items()))
        if sig != state.held_told:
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
        state.held_told = sig
    else:
        state.held_told = None

    if cfg.until_empty and idle and not left:
        with contextlib.suppress(Exception):
            _L._write_procs({}, cfg.root)
        if held:
            say(f"nothing this coordinator can sail: {waiting}")
            return "held"
        say(
            "queue empty"
            + ("" if have_key or not still else " (the Vast lane's lines wait for a key)")
        )
        return "queue_empty"
    return None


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

    custom = launch is not None
    if steward is None and not custom:
        from nothingup.viable.s3_control.purser import Steward

        steward = Steward(say)
    if orphans is None and not custom:
        orphans = _L.report_orphans
    if gate_check is None and not custom:
        gate_check = lambda ln: _L._s3_gate_check(ln, specs)  # noqa: E731
    if local_busy is None:
        local_busy = (lambda _ln=None: None) if custom else local_gpu_busy

    cfg = LaunchConfig(
        done=done,
        root=root,
        specs=specs,
        poll_s=poll_s,
        key=key,
        outside=outside,
        launch=launch or _make_default_launch(root, _L),
        say=say,
        until_empty=until_empty,
        hired=hired,
        steward=steward,
        orphans=orphans,
        gate_check=gate_check,
        local_busy=local_busy,
        custom=custom,
    )
    state = LaneState(
        running={lane: [] for lane in _L.lane_names()},
        told={lane: None for lane in _L.lane_names()},
    )
    for _lane in _L.lane_names():
        _bs = _L._load_breaker_state(_lane)
        if _bs.get("box_failures"):
            state.box_failures[_lane] = int(_bs["box_failures"])
        if _bs.get("slow_failures"):
            state.box_failures[f"{_lane}:slow"] = int(_bs["slow_failures"])
        if _bs.get("mac_failures"):
            state.mac_failures[_lane] = int(_bs["mac_failures"])
        if _bs.get("pinned_retried"):
            _L._PINNED_RETRIED.update(str(x) for x in _bs["pinned_retried"])

    try:
        _L._adopt(state.running, specs, done, root, say, deferred=state.pending_reattach, reattach=not custom)
    except Exception as e:  # noqa: BLE001
        say(f"S2: what was at sea could not be adopted: {e}")
    try:
        _L._reap_runs(say)
    except Exception as e:  # noqa: BLE001
        say(f"S2: could not close stale runs: {e}")

    while True:
        outcome = tick_lanes(cfg, state, lane_mod=_L)
        if outcome in ("queue_empty", "held"):
            return
        time.sleep(poll_s)
