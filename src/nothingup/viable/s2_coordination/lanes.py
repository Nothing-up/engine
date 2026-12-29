"""S2: the coordinator. One standing queue, two lanes: this Mac and a GPU hired from Vast.ai (2026-11-08, Justin:
"we'll need to build the Liberty Machine coordinator that then coordinates between vast and then running on this mac").

The standing queue is a table, `metasystem.s2_queue_lines` (16 November, Justin: "the queue coordinator must never read a text
file. The queue is Postgres, always"). A line is taken from the top of its lane and removed when it starts, in the
same transaction that writes its `metasystem.s2_at_sea` row, and written to `metasystem.s2_queue_history` with its exit status when it
ends. `specs/queue.txt` is `thorp queue`'s export for a human to read: the coordinator never reads it, and a stale or
hand-edited copy has no effect on what sails. What the coordinator adds:

- **Two lanes.** `vast: <spec>` lines, and any spec whose `model.backend` is torch, sail on the **Vast lane**
  (`thorp charter sail`, within S5's terms: one ship out, $10 a voyage, $30 a week). Every other line (a spec, a
  `cmd:`, a `wait:`) sails on the **Mac lane**, as queue.sh always did. Each lane takes its own lines in order, so
  the Mac keeps sailing while a hired ship is out, where a charter written as a `cmd:` line held it in port.
- **What a line waits for.** A voyage waits while a run it reads from (its seed, its teacher, its heads' donor:
  s2_coordination.charter.related_runs) is still queued above it or at sea, in either lane. The same run never
  sails on both lanes at once. `wait: <name>` holds the Mac lane until that voyage is neither queued nor at sea
  (to score on the Mac what a hired ship brought home, say). A lane waits at its first line: nothing jumps it.
- **No key, no loss.** Without a Vast.ai key the Vast lane's lines stay in the queue, untouched, and the Mac lane
  goes on.
- **The Mac lane** waits, as queue.sh did, while a `thorp run` or `thorp eval` started outside the queue is at
  sea (the helm, liberty_machine.at_sea, is still taken by the voyage itself).
- **What is out:** metasystem.s2_lanes (Postgres) names each lane's line, its process and since when (the dashboard and the
  S2 lint read it).
- **What is at sea is a row** (11 November, the architecture audit's item 2). A line that starts moves from
  `metasystem.s2_queue_lines` to `metasystem.s2_at_sea` in one transaction, its pid is written the moment its process exists, and the
  row is deleted in the transaction that writes its `metasystem.s2_queue_history`. A coordinator that starts adopts every
  row: a live process that is plausibly that line keeps its seat and is watched to its end (a voyage's outcome
  then read from the ledger, since only a parent can collect an exit status); a dead one is recorded as `lost`
  and its seat freed. Nothing is requeued without a person: a lost voyage may have a checkpoint, or a box.
- **Spare hours** (19 November). `fill: <line>` sails only when its lane has nothing else queued and nothing at sea:
  work for the hours the queue would otherwise leave the Mac idle. A local lane with nothing queued for 20 minutes is
  said once (an alert). Docked runs with deferred readings (a hired box leaves its writing evaluators to this Mac,
  and `eval.offline` defers others) get `thorp score` queued at the top, once a run (`queue_deferred_scores`).
- **A coordinator's death is not its children's.** Each line is launched in its own session, so a signal to the
  coordinator's process group (launchd ending the job) does not reach it; whatever stops a line signals the
  line's own group.

Run it in place of queue.sh (which now execs it): `uv run --project backend python -m
nothingup.viable.s2_coordination.lanes`. Log: data/runs/queue.out, as before.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable import coordinated, store
from nothingup.viable.s2_coordination import proc_table
from nothingup.viable.s2_coordination.admission import (  # noqa: F401
    MAC_MIN_FREE_GB_LARGE,
    MAC_MIN_FREE_GB_SMALL,
    OLLAMA_PS_URL,
    TWO_AT_ONCE,
    local_gpu_busy,
    mac_available_gb,
    mac_min_free_gb,
    ollama_loaded,
)
from nothingup.viable.s2_coordination.notifier import (  # noqa: F401
    ALERTS,
    alert,
)
from nothingup.viable.s2_coordination.supervisor import (  # noqa: F401
    COORDINATOR_LOCK,
    AlreadyRunning,
    _Adopted,
    _alive,
    _find_live,
    _group_of,
    _is_that_job,
    _matches_cmd,
    _procs_path,
    _read_procs,
    _signal,
    _stop,
    _write_procs,
    coordinator,
    coordinator_leader_lock,
    one_coordinator,
)

LANES = ("mac", "vast")  # today's two lanes: the fallback when metasystem.s2_lane_defs cannot be read (a box, a test, no store)

# ---------------------------------------------------------------- the lanes are rows (11 November, item 11)
#
# `metasystem.s2_lane_defs` holds one row a lane: its kind (`local`: launched on this Mac; `charter`: `thorp charter sail` on
# a hired GPU), its seats, the presets that may share its seats, its resource, whether it is enabled. A third lane
# is a row; a new *kind* is a launcher in `command` as well (until then it takes nothing, and says why). For the two
# lanes of 11 November the rows say what the constants said, so the coordinator behaves exactly as before.

KINDS = ("local", "charter")  # the kinds this coordinator can launch
RESERVED = ("cmd", "wait", "hold", "fill")  # line prefixes that are kinds of line, never lane names
FILL = "fill:"  # a line that sails only when its lane has nothing else to do (19 November, `next_for`)
LANE_DEFS_TTL_S = 20.0


@dataclass(frozen=True)
class LaneDef:
    lane: str
    kind: str  # "local" or "charter"; another kind takes nothing until it has a launcher
    seats: int | None = None  # a local lane's seats when metasystem.s2_lanes holds none (the dashboard's control wins)
    shared_presets: frozenset = frozenset()  # presets that may share seats; empty: any line may take any seat
    resource_id: str | None = None
    enabled: bool = True
    note: str = ""


def _default_defs() -> dict[str, LaneDef]:
    """What the constants said before the rows: the Mac (local, 300k may share) and Vast (charter, one seat)."""
    return {
        "mac": LaneDef("mac", "local", None, frozenset(TWO_AT_ONCE)),
        "vast": LaneDef("vast", "charter", 1, frozenset()),
    }


_DEFS: dict = {"at": float("-inf"), "defs": None}


def _read_defs() -> dict[str, LaneDef] | None:
    """The rows of metasystem.s2_lane_defs, local lanes first; None when the table cannot be read or is empty."""
    from sqlalchemy import text

    with store.session() as s:
        rows = s.execute(
            text(
                "select lane, kind, seats, shared_presets, resource_id, enabled, note from metasystem.s2_lane_defs "
                "order by case kind when 'local' then 0 when 'charter' then 1 else 2 end, lane"
            )
        ).fetchall()
    out = {
        r[0]: LaneDef(r[0], r[1], r[2], frozenset(r[3] or ()), r[4], bool(r[5]), r[6] or "")
        for r in rows
        if r[0] not in RESERVED
    }
    return out or None


def lane_defs(fresh: bool = False) -> dict[str, LaneDef]:
    """Every lane, enabled or not, in order (read at most every LANE_DEFS_TTL_S); today's two when the table
    cannot be read or holds nothing, so a box, a unit test or a store not yet migrated sails as before."""
    if fresh or _DEFS["defs"] is None or time.monotonic() - _DEFS["at"] > LANE_DEFS_TTL_S:
        try:
            defs = _read_defs()
        except Exception:  # noqa: BLE001 - no store, no table: the constants
            # 18 November (the audit): a read that failed (the store down for a moment) overwrote the lanes with the
            # two defaults, so a lane Justin had paused or re-seated sailed as it was before until the next good read.
            # The last good rows stay; the constants are only for a coordinator that has never read any.
            _DEFS.update(at=time.monotonic(), defs=_DEFS["defs"] or _default_defs())
            return _DEFS["defs"]
        _DEFS.update(at=time.monotonic(), defs=defs or _default_defs())
    return _DEFS["defs"]


def lane_names() -> tuple[str, ...]:
    """Every defined lane (a disabled one still has what it had out watched home)."""
    return tuple(lane_defs())


def enabled_lanes() -> tuple[str, ...]:
    return tuple(k for k, d in lane_defs().items() if d.enabled)


def kind_of(lane: str) -> str:
    d = lane_defs().get(lane)
    return d.kind if d else ("charter" if lane == "vast" else "local")


def _charter_lane() -> str:
    """Where a voyage written for CUDA sails: the Vast lane, else the first charter lane defined."""
    defs = lane_defs()
    if "vast" in defs or not any(d.kind == "charter" for d in defs.values()):
        return "vast"
    return next(k for k, d in defs.items() if d.kind == "charter")


def split_lane(s: str) -> tuple[str, str]:
    """A queue line's lane prefix (`vast: <spec>`, or `<lane>: <spec>` for any lane defined) and the rest; the Mac
    when it names none. `cmd:`, `wait:` and `hold:` are kinds of line, never lanes."""
    s = s.strip()
    m = re.match(r"([A-Za-z][A-Za-z0-9_-]*):", s)
    if m and m.group(1) == "mac":
        # `mac: <spec>` pins a line here, so the purser leaves it alone (12 November: a line the purser sent
        # abroad comes back pinned if its charter fails). Before this the prefix was kept as part of the spec's
        # path, so a `mac:` line could never be read.
        return "mac", s[m.end() :].strip()
    if m and m.group(1) not in RESERVED and m.group(1) in lane_defs():
        return m.group(1), s[m.end() :].strip()
    return "mac", s


def pinned(text: str) -> bool:
    """A line that names its lane (`mac:` or `vast:`, or any lane metasystem.s2_lane_defs names): the purser never moves it."""
    m = re.match(r"\s*([A-Za-z][A-Za-z0-9_-]*):", text)
    return bool(m) and m.group(1) not in RESERVED and (m.group(1) == "mac" or m.group(1) in lane_defs())


def helm_offset(lane: str) -> int:
    """The first helm slot a local lane's seats use: the seats of the local lanes before it, so two local lanes
    never share a helm slot (0 for the Mac, whose slots are as they were)."""
    off = 0
    for k, d in lane_defs().items():
        if k == lane:
            return off
        if d.kind == "local" and d.enabled:
            off += slots_of(k)
    return off


def helm_slots_total() -> int:
    """Every helm slot the local lanes use (the Mac's seats alone, while it is the only local lane)."""
    return max(1, sum(slots_of(k) for k, d in lane_defs().items() if d.kind == "local" and d.enabled))


def slots_of(lane: str) -> int:
    """How many lines this lane may have at sea at once. A local lane: S5's `mac_seats` term (for the Mac,
    24 November, VSM audit #3), else `metasystem.s2_lanes.seats` (the dashboard's control), else `metasystem.s2_lane_defs.seats`,
    else `NOTHINGUP_<LANE>_SLOTS` (fallback when the store holds none), else one. A charter lane: its row's seats."""
    d = lane_defs().get(lane)
    if d is None:
        return 1
    if d.kind != "local":
        return max(1, int(d.seats or 1))
    if lane == "mac":
        with contextlib.suppress(Exception):
            from nothingup.viable.s5_policy import charter as s5

            s5_seats = s5.terms().get("mac_seats")
            if s5_seats is not None and int(s5_seats) >= 1:
                return max(1, min(8, int(s5_seats)))
    try:
        from nothingup.viable import store
        from nothingup.viable.records import Lane

        with store.session() as s:
            r = s.get(Lane, lane)
            if r is not None and r.seats:
                return max(1, min(8, int(r.seats)))
    except Exception:  # noqa: BLE001 - no store on a box: fall through
        pass
    if d.seats:
        return max(1, min(8, int(d.seats)))
    env = os.environ.get(f"NOTHINGUP_{lane.upper().replace('-', '_')}_SLOTS")
    if env:
        try:
            return max(1, min(8, int(env)))
        except ValueError:
            pass
    return 1


# S4's scheduled intelligence audit is written as a `cmd:` line (AUDIT_LINE below), so every reader that knows a
# line by its text still sees a command; its *kind* is its own, so the queue page can draw it apart from a step.
INTELLIGENCE_MARK = "nothingup.viable.s3_control.cycle run --judge"


def is_intelligence(text: str) -> bool:
    """Whether a queue line is S4's scheduled intelligence audit (the queue's own item, not a general step)."""
    return INTELLIGENCE_MARK in text


@dataclass
class Line:
    text: str  # the line as written in the queue
    lane: str  # "mac" or "vast"
    kind: str  # "spec", "cmd", "intelligence", "wait" or "hold"
    payload: (
        str  # the spec's path under specs/ (no .yaml), the shell command, or the voyage waited for
    )
    spec: dict | None = None
    run_id: str | None = None
    name: str | None = None
    reads: list[str] = field(
        default_factory=list
    )  # the runs it reads from (seed, teacher, donor), by name
    timeout: int | None = None  # seconds a cmd: line may run; None is no limit
    routed: bool = False  # the purser sent it abroad (S5's `purser` term `routing`): a failure abroad comes home
    fill: bool = False  # `fill: <line>`: it sails only when its lane has nothing else queued and nothing at sea


def _load_spec(rel: str, specs: Path) -> dict | None:
    from nothingup.viable.s2_coordination import specs as spec_io

    return spec_io.load_spec(rel, specs)


def cmd_authorised(text: str) -> bool:
    """Return True only when a `cmd:` queue line originates from the coordinator or an operator."""
    s = str(text or "").strip()
    if s.startswith(FILL):
        s = s[len(FILL) :].strip()
    _, body = split_lane(s)
    if not body.startswith("cmd:"):
        return True
    if is_intelligence(body):
        return True
    try:
        from sqlalchemy import text as _sql_text

        from nothingup.app.dash import auth
        from nothingup.viable import store

        with store.session() as sess:
            row = (
                sess.execute(
                    _sql_text(
                        "select added_by, owner_username from metasystem.s2_queue_lines where text = :t limit 1"
                    ),
                    {"t": text.strip()},
                )
                .mappings()
                .first()
            )
        if row is None:
            return False
        owner = str(row.get("owner_username") or "").strip()
        added_by = str(row.get("added_by") or "").strip()
        if owner:
            return bool(auth.is_operator(owner))
        low_by = added_by.lower()
        return low_by == "coordinator" or low_by.startswith("justin:")
    except Exception:  # noqa: BLE001 - fail closed when authority cannot be verified
        return False


def parse(text: str, specs: Path | None = None, *, allow_cmd: bool = True) -> Line:
    """One queue line, read: its lane, its kind and (for a voyage) its spec, run id and the runs it reads from."""
    specs = specs or paths.resolve("specs")
    if text.strip().startswith(FILL):
        # `fill: <any line>` (19 November, the training ROI analysis: the Mac sat idle 15-16 and 16-17 November because
        # the queue ran dry overnight). The line inside is read as it would be alone; its text stays the queue's.
        ln = parse(text.strip()[len(FILL) :].strip(), specs, allow_cmd=allow_cmd)
        ln.text, ln.fill = text.strip(), True
        return ln
    lane, s = split_lane(text)  # `vast: <spec>`, or any lane metasystem.s2_lane_defs names (11 November, item 11)
    if s.startswith("cmd:"):
        if not allow_cmd:
            raise PermissionError(f"cmd: queue line refused for non-operator source: {text!r}")
        body = s[len("cmd:") :].strip()
        kind = "intelligence" if is_intelligence(s) else "cmd"
        # cmd:[timeout=90m] <command>: a queued audit gets a deadline; a bare cmd: keeps running until it
        # ends (the old behaviour). Seconds, minutes (the default) or hours.
        m = re.match(r"\[timeout=(\d+)([smh]?)\]\s*(.+)$", body)
        if m:
            seconds = int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[m.group(2) or "m"]
            return Line(text.strip(), lane, kind, m.group(3).strip(), timeout=seconds)
        ln = Line(text.strip(), lane, kind, body)
        with contextlib.suppress(Exception):
            from nothingup.viable import investigate

            inv = investigate.of_line(text)  # an investigation queued beside the voyages (11 November)
            if inv:
                ln.name = inv["name"]
        return ln
    if s.startswith("wait:"):
        return Line(text.strip(), lane, "wait", s[len("wait:") :].strip())
    if s.startswith("hold:"):
        # hold: <what is being signed> (11 November, Justin: "can we encode hold in the queue primitive?"). The
        # lane waits here, as it does at any first line, until the line is released (`thorp queue release`):
        # a sign-off is a line of the queue, with its rule written on it, not a file beside it.
        return Line(text.strip(), lane, "hold", s[len("hold:") :].strip())
    ln = Line(text.strip(), lane, "spec", s)
    spec = _load_spec(s, specs)
    if spec:
        from nothingup.kernel import train_mlx as train
        from nothingup.viable.s2_coordination.charter import related_runs

        ln.spec, ln.name, ln.reads = spec, spec.get("name"), related_runs(spec)
        with contextlib.suppress(Exception):
            ln.run_id = train.run_id(spec)
        with contextlib.suppress(Exception):
            # the id the voyage will really sail under: train.load_spec adds the ladder's evaluators before
            # the id is computed, so the raw YAML's id is another run's (11 November: the 9m@v0.0.6 at-sea
            # row said 4e4b5225, the trainer 136246a7). A copy: the spec read here stays as written.
            import copy

            from nothingup.viable import ladder

            sailed = copy.deepcopy(spec)
            ladder.ensure(sailed)
            ln.run_id = train.run_id(sailed)
        if (spec.get("model") or {}).get("backend") == "torch" and kind_of(ln.lane) != "charter":
            ln.lane = (
                _charter_lane()  # a voyage written for CUDA sails on a hired GPU, never on this Mac's CPU
            )
        elif kind_of(ln.lane) != "charter" and above_the_mac(preset_of(ln)) and not re.match(r"\s*mac:", text):
            # S5's mac_max_preset (13 November, Justin: "anything 21m and up goes to vast"): too big for this Mac's lane,
            # so it is a Vast voyage, the purser's call or not. `mac:` is a person's pin and the one way to sail it here.
            ln.lane = _charter_lane()
    return ln


_CEILING: dict = {"at": float("-inf"), "preset": ""}


def mac_ceiling() -> str:
    """S5's mac_max_preset: the biggest preset the Mac lane runs ("" for none). Read at most every LANE_DEFS_TTL_S; none
    when the terms cannot be read, so a box, a test or a store not yet migrated sails as before."""
    if time.monotonic() - _CEILING["at"] > LANE_DEFS_TTL_S:
        try:
            from nothingup.viable.s5_policy import charter

            _CEILING.update(at=time.monotonic(), preset=str(charter.terms().get("mac_max_preset") or ""))
        except Exception:  # noqa: BLE001
            # 18 November (the audit): a failed read blanked the ceiling, so for twenty seconds a 21m line parsed onto the
            # Mac lane that S5 had said was too small for it. The last good value stays ("" only before any read).
            _CEILING.update(at=time.monotonic())
    return str(_CEILING["preset"])


def above_the_mac(preset: str | None) -> bool:
    """Whether a preset is bigger than the Mac lane's ceiling (a size the registry does not know is not held to it)."""
    from nothingup.kernel.models import registry

    ceiling = mac_ceiling()
    order = list(registry.PRESETS)
    top = ceiling.split("-")[0]
    size = str(preset or "").split("-")[0]
    return bool(ceiling) and top in order and size in order and order.index(size) > order.index(top)


def preset_of(ln: Line) -> str | None:
    """The model preset a spec line builds, when it names one."""
    return str(((ln.spec or {}).get("model") or {}).get("preset") or "") or None


def capacity_for(lane: str, lines: list[Line], running: dict[str, list]) -> int:
    """A lane's seats, capped on the Mac so a second seat is used only for 300k-scale lines: two 1m or 9m
    voyages on one GPU do not fit, and the stored seat count is per lane, not per class. The cap is the lane
    row's `shared_presets` ({300k} on the Mac; a lane with none uses every seat for any line); a disabled lane,
    or one of a kind with no launcher, takes nothing."""
    d = lane_defs().get(lane)
    if d is not None and (not d.enabled or d.kind not in KINDS):
        return 0
    cap = slots_of(lane)
    shared = d.shared_presets if d is not None else (frozenset(TWO_AT_ONCE) if lane == "mac" else frozenset())
    if not shared or cap <= 1:
        return cap
    nxt = next((ln for ln in lines if ln.lane == lane), None)
    if nxt is None or preset_of(nxt) not in shared:
        return 1
    if any(preset_of(s["line"]) not in shared for s in running.get(lane, [])):
        return 1
    return cap


def pending() -> list[str]:
    """The pending lines, in order, as the coordinator reads them: `metasystem.s2_queue_lines`, always (16 November,
    Justin's decision: "the queue coordinator must never read a text file. The queue is Postgres, always").
    Before it, this read `specs/queue.txt` and the queue had drifted twelve lines behind the store."""
    from nothingup.viable.s2_coordination import queue_store

    return queue_store.pending_texts()


def take(text: str) -> bool:
    """Remove the first copy of this line from the store (it has started); False when it is no longer queued.

    Since 16 November there is one queue: a line is never taken from the store and separately removed from a
    file, nor the reverse."""
    from nothingup.viable.s2_coordination import queue_store

    return queue_store.take(text)


def append(text: str, top: bool = False) -> None:
    """Put a line at the end of the store's queue, where a lane finds it last: the place for work caught up
    while a decision waits (DECISIONS.md, "The catch-up rule"); at the top when `top`. Refuses a line already queued.

    Until 16 November this appended to `specs/queue.txt` under a lock and wrote a `note` above the line as its
    comment; the store keeps no comments, and the line's spec says where it came from."""
    from nothingup.viable.s2_coordination import queue_store

    queue_store.add(text, top=top, by=queue_store.COORDINATOR, charter=False)  # a line the coordinator already held, put back


def append_many(batch: list[str]) -> int:
    """Put several lines at the end of the store's queue, in the order given. A line already queued is skipped.
    Returns how many were added, so a caller can say what it did. (The file queue wrote them in one pass under
    its lock; the store reads and writes each line as the edit it is, keeping who added it and when.)"""
    from nothingup.viable.s2_coordination import queue_store

    added = 0
    for x in batch:
        try:
            queue_store.add(x, by=queue_store.COORDINATOR, charter=False)
            added += 1
        except ValueError:
            pass
    return added


def has_key() -> bool:
    try:
        from nothingup.viable.s1_operations import vast

        vast.api_key()
        return True
    except Exception:  # noqa: BLE001  (NoKey, or the charter not importable here)
        return False


def ship_out() -> str | None:
    """Why the Vast lane must not hire now (None when it may): S3's spend log already has as many ships out
    as the terms allow, and no seat of this lane is sailing them (the lane asks only when it has a seat
    free). That is a charter that died with its ship still hired, or one sailed by hand. The gate would
    refuse each line in turn for "already hired" and the lane would write its whole queue to the history
    as failures; it waits instead, and says what will free it (11 November).
    Also, since 16 December: the object store the boxes write checkpoints to refuses the box's credentials
    (`store_preflight`), so a hire would be paid for and fail."""
    try:
        from nothingup.viable.s3_control import charter as s3
        from nothingup.viable.s5_policy import charter as s5

        out = s3.out_now()
        if out and len(out) >= int(s5.terms().get("max_instances", 1)):
            h = out[0]
            return (
                f"instance {h.get('instance')} ({h.get('name')}) is still hired and no line here is sailing it: "
                f"thorp charter attach {h.get('run_id')}, or thorp charter audit"
            )
    except Exception:  # noqa: BLE001 - no store, no terms: the gate still stands behind the lane
        pass
    try:  # 16 December (audit finding 12): no box is hired while the store it will write to refuses its credentials
        from nothingup.viable.s1_operations import store_preflight

        why = store_preflight.blocked()
        if why:
            return f"the object store is not ready, so no box is hired: {why}"
    except Exception:  # noqa: BLE001 - a check that cannot run never closes the lane; `sail` asks again before a hire
        return None
    return None


# 18 November (the audit): a charter that died with its ship still hired (a power cut, a SIGKILL) left it billing until
# someone ran `thorp charter audit` by hand; the coordinator never looked. It now looks, and says, but it does NOT release
# what it finds unless Justin has switched that on (NOTHINGUP_AUTO_RELEASE_ORPHANS=1 in the coordinator's environment, read
# each time; off by default: an instance released by a wrong guess loses what was not brought home).
AUTO_RELEASE_ENV = "NOTHINGUP_AUTO_RELEASE_ORPHANS"
ORPHAN_GRACE_S = 15 * 60  # a charter brings its ship home at the deadline; this much longer before a hire is called forgotten
ORPHAN_HARD_TTL_S = 6 * 3600  # hard fallback TTL: release orphans even if S5 cannot be read once this far past deadline
ORPHAN_EVERY_S = 5 * 60  # how often the spend log is read for forgotten hires


def auto_release_orphans() -> bool:
    """Whether S3*'s audit destroys orphaned Vast instances past their deadline.

    Defaults to True (safe cost bound) unless explicitly disabled in S5's `auto_release_orphans` charter term.
    """
    try:
        from nothingup.viable.s5_policy import charter as s5

        return bool(s5.terms().get("auto_release_orphans", True))
    except Exception:  # noqa: BLE001 - safe default when S5 cannot be read
        return True


def report_orphans(say, told: set, make_vast=None, now: float | None = None) -> list[int]:
    """Say, once for each hire, that a ship is past its deadline with no charter sailing it. Reads S3's spend log for
    hires still out whose deadline (S1's `_deadline`: the one the charter recorded, else the quote's hours times the
    overrun) passed more than ORPHAN_GRACE_S ago and whose run's berth is not held by a live process, then asks S3*'s
    audit what Vast.ai lists. The audit runs in report-only mode (`release_orphans=False`) unless
    `auto_release_orphans()`; an orphan it finds is alerted (alerts.log and a notification). `told` holds the
    instances already said, so a loop says each once. Returns the instances newly said. Never raises."""
    try:
        from nothingup.viable.s1_operations import charter as s1
        from nothingup.viable.s3_control import charter as s3
        from nothingup.viable.s3star_audit import charter as s3star
        from nothingup.viable.s5_policy import charter as s5

        now = time.time() if now is None else now
        # a box kept warm past its time and not taken up (19 November): released here, with its cost, whoever is about
        warm = [w for w in s3.warm_now() if float(w.get("warm_until") or 0) <= now]
        if warm:
            s1.reap_warm((make_vast or s1.Vast)(), log=say, now=now)
        out = s3.vast_ships()
        if not out:
            return []
        terms, sailing, late = s5.terms(), s3star.held_berths(), []
        for h in out:
            if int(h["instance"]) in told or h.get("run_id") in sailing:
                continue
            try:
                deadline = s1._deadline(h, terms)
            except Exception:  # noqa: BLE001 - a hire with no quote has no deadline here: the stuck-hire line covers it
                continue
            if now > deadline + ORPHAN_GRACE_S:
                late.append((h, deadline))
        if not late:
            return []
        release = auto_release_orphans() or any(now > dl + ORPHAN_HARD_TTL_S for _h, dl in late)
        result = s3star.audit((make_vast or s1.Vast)(), release_orphans=release, log=say)
        said = []
        for h, deadline in late:
            told.add(int(h["instance"]))
            if int(h["instance"]) in result["orphans"]:
                verb = "released by the audit" if int(h["instance"]) in result["released"] else (
                    "NOT released (S5 term `auto_release_orphans` is off: `thorp charter term auto_release_orphans true --words ...`, "
                    "or `thorp charter audit --release-orphans`)")
                alert(
                    f"[vast] instance {h['instance']} ({h.get('name')}) is {(now - deadline) / 3600:.1f} h past its deadline "
                    f"and no charter is sailing it: {verb}",
                    kind="orphan",
                    severity="error",
                    lane="vast",
                    dedupe=f"orphan-{h['instance']}",
                    action=f"thorp charter attach {h.get('run_id')}  (takes the voyage up again), or "
                           f"thorp charter audit --release-orphans  (releases instance {h['instance']})",
                )  # fmt: skip
                said.append(int(h["instance"]))
        return said
    except Exception as e:  # noqa: BLE001 - a look at the market must never stop the queue
        say(f"S2: the orphan check could not run: {e}")
        return []


# 19 November (the training ROI analysis): a hired box leaves its writing evaluators to this Mac (train.writers_deferred),
# and a spec's own eval.offline defers others. Nothing scored them unless a person queued `thorp score`. The coordinator
# now looks every DEFERRED_EVERY_S for docked runs with deferred steps waiting and queues their score at the top of the
# queue, once a run while it lives: a short command, run between voyages, so the marks come home with the voyage.
DEFERRED_EVERY_S = 5 * 60
SCORE_MARK = "# deferred readings"
IDLE_ALERT_S = 20 * 60  # a local lane with nothing queued for it this long is said, once, so the queue can be topped up


def score_line(rid: str) -> str:
    """The queue line that scores a run's deferred steps on this Mac (the venv's python, as the queue's other scores)."""
    return (f"cmd: [timeout=60m] NOTHINGUP_LEDGER_PG=1 PYTHONPATH=backend backend/.venv/bin/python -m thorp score {rid} "
            f"--steps pending  {SCORE_MARK}")  # fmt: skip


def queue_deferred_scores(say, tried: set, at_sea_ids: set[str], queued: list[str], look=None, add=None) -> list[str]:
    """Queue `thorp score <run> --steps pending` at the top for each docked run with deferred steps waiting, unless a
    line already names it or this coordinator queued it once (a score that fails is not queued again until a restart).
    Returns the runs queued. Never raises."""
    try:
        from nothingup.kernel import train_mlx as train
        from nothingup.viable.ledger import reader
        from nothingup.viable.s2_coordination import queue_store

        waiting = train.pending_offline(look or reader(), at_sea=set(at_sea_ids))
        text = "\n".join(queued)
        out = []
        for rid, n in waiting.items():
            if rid in tried or rid in text:
                continue
            tried.add(rid)
            try:
                (add or (lambda t: queue_store.add(t, top=True, by=queue_store.COORDINATOR, charter=False)))(score_line(rid))
            except ValueError:
                continue
            say(f"S2: {rid[:12]} is home with {n} step(s) of deferred readings: their score is queued at the top")
            out.append(rid)
        return out
    except Exception as e:  # noqa: BLE001 - a look at the ledger must never stop the queue
        say(f"S2: the deferred readings could not be looked for: {e}")
        return []


_OUTSIDE_VOYAGE_ALERTED = False


def outside_voyage() -> bool:
    """A `thorp run`, `thorp eval` or `thorp.train` at sea that this coordinator did not start
    (queue.sh's old wait). The direct `python -m thorp.train` form is caught too: the four manual
    voyages were started that way, so the coordinator did not see them and launched two more over
    them, putting four ships at sea on a two-seat lane (10 November)."""
    global _OUTSIDE_VOYAGE_ALERTED
    try:
        table = proc_table.read_table()
    except proc_table.ProcTableUnavailable:
        # Cannot look: hold the lane rather than start a second voyage, and say
        # so once, not on every poll.
        if not _OUTSIDE_VOYAGE_ALERTED:
            _OUTSIDE_VOYAGE_ALERTED = True
            alert("S2: could not list processes to check for a voyage started outside the queue; holding the Mac lane")
        return True
    _OUTSIDE_VOYAGE_ALERTED = False
    excluded = proc_table.self_and_ancestors(table, os.getpid())
    for proc in table.values():
        if proc.pid in excluded or proc.pid in _children or _is_child_of_mine(proc.pid, table):
            continue
        if not _local(proc):
            continue
        if any(re.search(pat, proc.command) for pat in ("thorp run ", "thorp eval ", "thorp.train ", "thorp train ")):
            return True
    return False


def _local(proc: proc_table.Proc) -> bool:
    """A voyage on this Mac, not the line a charter sends to a hired box over ssh (8 November, 14:22: the parity
    voyage's `ssh ... thorp run ...` held the Mac lane in port for an hour), nor a shell that only names it."""
    first = proc.command.split(" ", 1)[0].rsplit("/", 1)[-1] if proc.command else ""
    return bool(proc.command) and first not in ("ssh", "rsync", "scp", "sh", "zsh", "bash")


_children: set[int] = set()


def _is_child_of_mine(pid: int, table: dict[int, proc_table.Proc]) -> bool:
    """True when the process descends from one this coordinator started (uv runs thorp as a child)."""
    return bool(proc_table.self_and_ancestors(table, pid) & _children)


_GATE_CACHE: dict[tuple, str | None] = {}


def _bucket_manifest_mtime(ln: Line) -> int:
    """Mtime of the local HF shard-bucket manifest for a vast line (0 if unpushed), so pushing invalidates the gate cache."""
    if ln.lane != "vast" or not ln.run_id:
        return 0
    try:
        from nothingup.kernel import paths

        p = paths.data_dir() / "charter" / "bucket" / f"{ln.run_id}.json"
        return p.stat().st_mtime_ns
    except OSError:
        return 0


def _s3_gate_check(ln: Line, specs: Path | None = None) -> str | None:
    """Read-only S3 gate pre-check before launching a spec line (24 November, VSM audit #1).

    Returns a refusal message if any enforced S5 policy refuses `ln.spec`, else None. Cached on the spec
    file's mtime (and shard-bucket manifest mtime for vast lines) so repeated polls cost nothing; never
    writes gate-log rows and never raises on missing store.
    """
    if ln.kind != "spec" or not ln.spec:
        return None
    p = spec_file(ln, specs)
    bm = _bucket_manifest_mtime(ln)
    cache_key = None
    if p is not None:
        with contextlib.suppress(OSError):
            cache_key = (str(p), p.stat().st_mtime_ns, ln.lane, bm)
            if cache_key in _GATE_CACHE:
                return _GATE_CACHE[cache_key]
    elif ln.run_id:
        cache_key = ("db", ln.run_id, ln.lane, bm)
        if cache_key in _GATE_CACHE:
            return _GATE_CACHE[cache_key]
    try:
        from nothingup.viable import liberty_machine

        refusals = liberty_machine.gate_refusals(ln.spec, lane=ln.lane)
    except Exception:  # noqa: BLE001 - a store blink leaves the final gate at train.prepare
        return None
    why = f"{ln.text}: S3 gate refused: {'; '.join(refusals)}" if refusals else None
    if cache_key is not None:
        if len(_GATE_CACHE) > 256:
            _GATE_CACHE.clear()
        _GATE_CACHE[cache_key] = why
    return why


def blocked(ln: Line, above: list[Line], at_sea: list[Line], below: list[Line] = ()) -> str | None:
    """Why this line cannot start yet (None when it can): a run it reads from queued above it, at sea, or
    queued *below* it (dependency inversion, 24 November, VSM audit #4), the same run at sea in the other
    lane, or (for `wait:`) the voyage waited for still queued or at sea."""
    sailing = list(at_sea)
    if ln.kind == "hold":
        return f"held: {ln.payload}"  # until it is released: nothing behind it starts, on either seat
    if ln.kind == "wait":
        name = ln.payload
        if any(x.name == name or x.payload == name for x in above + sailing):
            return f"waiting for {name} to dock"
        # a voyage launched outside the queue holds the helm but no lane, so `sailing` is empty and
        # the wait would call it docked (9 November: the 21m, started by hand, was declared docked
        # while it was still training). The helm is the authority.
        with contextlib.suppress(Exception):
            from nothingup.viable import liberty_machine

            if (liberty_machine.helm() or {}).get("name") == name:
                return f"waiting for {name} to dock"
        return None
    if ln.kind != "spec":
        return None
    for r in ln.reads:
        if any(x.name == r for x in above):
            return f"reads from {r}, still queued above it"
        if any(x.name == r for x in sailing):
            return f"reads from {r}, still at sea"
        if below and any(x.name == r for x in below):
            # 24 November (VSM audit #4): a child moved above its unrun parent would launch and crash
            if _ledger_status(None, name=r) != "finished":
                return f"reads from {r}, which is queued below it (order inversion)"
    if ln.run_id and any(x.run_id == ln.run_id for x in sailing):
        return "the same run is at sea in the other lane"
    return None


def next_for(
    lane: str, lines: list[Line], at_sea: list[Line], key: bool, gate_check=None
) -> tuple[Line | None, str | None]:
    """The line this lane would start now, or (None, why not). A lane waits at its first non-fill line:
    no other non-fill line jumps it.

    A `fill:` line is passed over while a ready non-fill line is queued, and waits while the lane has
    anything at sea. When the lane is idle and its head non-fill line is blocked (a `wait:`, `hold:`,
    missing spec, S3 gate refusal, or cross-lane dependency), a ready `fill:` line may sail so the lane
    does not sit idle overnight (24 November, VSM audit #4).

    A spec line whose file does not exist (or that fails S3's read-only `gate_check`, VSM audit #1) is not
    launched; it waits at the head with its reason said."""
    if kind_of(lane) == "charter" and not key:
        return None, "no Vast.ai key: the Vast lane's lines wait in the queue"

    def _check_ready(i: int, ln: Line) -> str | None:
        why = blocked(ln, lines[:i], at_sea, lines[i + 1 :])
        if why is None and ln.kind == "spec" and not spec_exists(ln):
            why = f"{ln.text}: its spec is missing from fleet.run_specs and ships/specs/{ln.payload}(.yaml|.json)"
        if why is None and gate_check is not None:
            why = gate_check(ln)
        return why

    head_why: str | None = None
    for i, ln in enumerate(lines):
        if ln.lane != lane or ln.fill:
            continue
        why = _check_ready(i, ln)
        if why is None:
            return ln, None
        head_why = why
        break
    if any(x.lane == lane for x in at_sea):
        return None, head_why
    for i, ln in enumerate(lines):
        if ln.lane == lane and ln.fill:
            why = _check_ready(i, ln)
            if why is None:
                return ln, None
            if head_why is None:
                return None, why
    return None, head_why


_SAFE_CMD_BINS = frozenset({
    "python",
    "python3",
    "nothingup",
    "thorp",
    "uv",
    "echo",
    "true",
})
_SHELL_META_RE = re.compile(r"[;&|`$\n\r<>]")


def _parse_safe_cmd_argv(payload: str) -> list[str]:
    """Parse an operator `cmd:` payload into an explicit argv list with no shell metacharacters."""
    import shlex

    text = str(payload or "").strip()
    if not text:
        raise ValueError("empty cmd: payload")
    if _SHELL_META_RE.search(text):
        raise ValueError(f"shell metacharacters are forbidden in cmd: payload {text!r}")
    argv = shlex.split(text)
    if not argv:
        raise ValueError("empty cmd: argv")
    # Permit leading simple KEY=VAL env assignments (e.g. PYTHONPATH=src) only for known safe keys
    idx = 0
    while idx < len(argv) and re.fullmatch(r"(PYTHONPATH|PYTHONUNBUFFERED|NOTHINGUP_[A-Z0-9_]+)=[A-Za-z0-9_./:-]*", argv[idx]):
        idx += 1
    if idx >= len(argv):
        raise ValueError(f"cmd: payload has no executable: {text!r}")
    exe = argv[idx]
    exe_name = Path(exe).name
    if exe != sys.executable and exe_name not in _SAFE_CMD_BINS and not exe.endswith("/.venv/bin/python"):
        raise ValueError(f"cmd: executable {exe!r} is not in the coordinator allowlist")
    return argv


def command(ln: Line) -> list[str]:
    """What a lane runs for a line: always an explicit argv list (never a shell string)."""
    if ln.kind in ("cmd", "intelligence"):
        return _parse_safe_cmd_argv(ln.payload)
    spec = f"ships/specs/{ln.payload}.json"
    if not (paths.resolve("specs") / f"{ln.payload}.json").exists():
        if (paths.resolve("specs") / f"{ln.payload}.yaml").exists():
            spec = f"ships/specs/{ln.payload}.yaml"  # the legacy envelope still sails
        else:
            spec = ln.payload  # resolved directly from fleet.run_specs by train.load_spec / charter.quote
    kind = kind_of(ln.lane)
    if kind not in KINDS:  # a lane row of a kind this coordinator has no launcher for (11 November, item 11)
        raise NotImplementedError(
            f"lane {ln.lane!r} is of kind {kind!r}, which has no launcher (have: {', '.join(KINDS)}): "
            "teach lanes.command to launch it"
        )
    if kind == "charter" and ln.lane == "au-dc":
        return [sys.executable, "-m", "nothingup.viable.s1_operations.au_dc", "sail", spec]
    if kind == "charter":
        return [sys.executable, "-m", "nothingup.cli", "charter", "sail", spec]
    return [sys.executable, "-m", "nothingup.kernel.train_mlx", spec]


def _write_state(running: dict) -> None:
    """What each lane has out, recorded in metasystem.s2_lanes (the dashboard and the S2 lint read it from there)."""
    from datetime import UTC, datetime

    from nothingup.viable import store
    from nothingup.viable.records import Lane

    slots = {lane: slots_of(lane) for lane in running}  # before the write session: never nest sessions
    now = datetime.now(UTC)
    with store.session() as s:
        for lane, seats in running.items():
            first = seats[0] if seats else None
            line = " + ".join(x["line"].text for x in seats) if seats else None
            s.merge(Lane(lane=lane, line=line, pid=first["proc"].pid if first else None,
                         since=first["since"] if first else None, seats=slots[lane], updated_at=now))  # fmt: skip


def state() -> dict:
    """What each lane has out now (metasystem.s2_lanes), only the lanes whose process is alive."""
    from nothingup.viable import store
    from nothingup.viable.records import Lane

    with store.session() as s:
        d = {
            r.lane: {"line": r.line, "pid": r.pid, "since": r.since}
            for r in s.query(Lane)
            if r.line
        }
    out = {}
    for lane in lane_names():
        r = d.get(lane)
        alive = False
        if r:
            with contextlib.suppress(Exception):
                os.kill(int(r["pid"]), 0)
                alive = True
        out[lane] = r if alive else None
    return out


def spec_file(ln: Line, specs: Path | None = None) -> Path | None:
    """The spec file a spec line will sail, when one exists on disk (`.json` then `.yaml`)."""
    if ln.kind != "spec":
        return None
    from nothingup.viable.s2_coordination import specs as spec_io

    return spec_io.resolve_spec(ln.payload, specs)


def spec_exists(ln: Line, specs: Path | None = None) -> bool:
    """Whether a spec line resolves in `fleet.run_specs` or on disk."""
    if ln.kind != "spec":
        return False
    from nothingup.viable.s2_coordination import specs as spec_io

    return spec_io.spec_exists(ln.payload, specs)


def _ledger_status(run_id: str | None, name: str | None = None, since: str | None = None) -> str | None:
    """A run's status on the ledger, or None when it has no row (or the ledger cannot be asked). With no
    row under the id, the newest run of that `name` started no earlier than `since` (the line's launch, the
    coordinator's local ISO time) answers: an at-sea row written before 11 November's id fix carries the
    raw YAML's id, not the one the voyage sailed under, and an older voyage of the same name never does."""
    if not run_id and not name:
        return None
    with contextlib.suppress(Exception):
        from datetime import datetime

        from nothingup.viable.ledger import close_reader, reader

        try:
            r = reader().get_run(run_id) if run_id else None
            if r is None and name:
                r = reader().get_run_by_name(name)
                if r is not None and since:
                    began = datetime.fromisoformat(str(r.get("started")))
                    launched = datetime.fromisoformat(str(since))
                    began = began if began.tzinfo else began.astimezone()
                    launched = launched if launched.tzinfo else launched.astimezone()
                    if (began - launched).total_seconds() < -120:  # a voyage before this line's launch
                        r = None
            return (r or {}).get("status")
        finally:
            close_reader()
    return None


def _outcome(ln: Line, gone: bool = False, since: str | None = None) -> str:
    """What to record for a line whose exit this coordinator could not collect, because it was not the
    process's parent. A voyage's outcome is its status on the ledger (`adopted:finished`; a row still
    'running' with its process gone is `adopted:unfinished`). `gone` is a process found dead at start-up:
    unless the ledger says the voyage finished, it is `lost`. One word, so the file queue's history line
    (`<started> <line> <status>`) still parses."""
    status = _ledger_status(ln.run_id, ln.name, since) if ln.kind == "spec" else None
    if status == "finished" or (status and not gone):
        return "adopted:" + ("unfinished" if status == "running" else "-".join(str(status).split()))
    return "lost" if gone else "adopted:exit-unknown"


def _covered(running: dict | None = None) -> tuple[set, set]:
    """What is at sea now, as (run names, run ids): a live helm, a live at-sea row, a box still hired, and the
    seats this coordinator is watching. A run so covered is never a ghost though it holds no helm here (11
    November: a chartered voyage's row comes home 'running' with each pull and never takes this Mac's helm, so a
    coordinator restarted mid-charter would have closed it)."""
    from nothingup.viable import liberty_machine

    live = {h.get("name") for h in liberty_machine.helms(8)}
    held: set = set()
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import queue_store

        held |= {r["run_id"] for r in queue_store.at_sea() if r["pid"] and _alive(r["pid"])}
    with contextlib.suppress(Exception):
        from nothingup.viable.s3_control import charter as s3

        held |= {h.get("run_id") for h in s3.out_now()}
    for seats in (running or {}).values():
        for seat in seats:
            ln = seat.get("line")
            if ln is not None:
                held.add(ln.run_id)
                live.add(ln.name)
    held.discard(None)
    live.discard(None)
    return live, held


SWEEP_EVERY_S = 300.0  # how often the coordinator looks for runs whose heartbeat has stopped


def _sweep_lost(running: dict, say) -> list[str]:
    """Mark lost every `running` state row with no heartbeat for run_state.LOST_AFTER_S that nothing at sea covers
    (11 November, item 11): what the start-up reaper guessed once from an hour's age, judged every few minutes from
    the heartbeat. Only where the store is the home one (a box's ledger is its own SQLite)."""
    from nothingup.viable.s2_coordination import queue_store

    if not queue_store.enabled():
        return []
    from nothingup.viable import run_state

    live, held = _covered(running)
    return run_state.sweep(held, live, say=say)


def _reap_runs(say) -> int:
    """Close legacy ledger rows still marked running that hold no helm and started over an hour ago.

    24 November (VSM audit #5): delegates to S1's `run_state.reap_legacy_runs` so S2 no longer mutates
    `fleet.runs` directly.
    """
    from nothingup.viable.s2_coordination import queue_store

    if not queue_store.enabled():
        return 0  # a box's ledger is its own SQLite; nothing to reap from the home store here
    from nothingup.viable import run_state

    live, held = _covered()
    return run_state.reap_legacy_runs(held, live, say=say)


_unsunk: set[int] = set()  # at-sea rows whose line is in the history but which could not be deleted yet


def _leave_sea(row: int | None) -> None:
    """Delete an at-sea row outside the history's own transaction (a failed launch, or a history the store could
    not take and the file kept). A row that cannot be deleted now is kept in `_unsunk` and tried again each loop:
    left in the table it would be adopted as a lost voyage at the next start."""
    if row is None:
        return
    try:
        from nothingup.viable.s2_coordination import queue_store

        queue_store.from_sea(row)
        _unsunk.discard(row)
    except Exception:  # noqa: BLE001 - the store is away: try again next loop
        _unsunk.add(row)


def _to_sea(ln: Line, lane: str, seat: int, now: str, say) -> tuple[bool, int | None]:
    """Take a line from the store and write its at-sea row, in one transaction (queue_store.take_to_sea): the
    line is queued or at sea, never both and never neither.

    Before 16 November two queues could be written here — the store's take, with a file take as the fallback when
    the row could not be written. That inversion is gone: if the store cannot take the line there is no queue to
    take it from, so the line stays queued and the loop tries again next poll (a record must never hold the
    queue in port, and it must never be recorded out of a file the coordinator no longer reads)."""
    from nothingup.viable.s2_coordination import queue_store

    fields = {
        "lane": lane, "seat": seat, "kind": ln.kind, "name": ln.name, "run_id": ln.run_id,
        "started": now, "started_ts": time.time(), "coordinator": os.getpid(),
    }  # fmt: skip
    try:
        row = queue_store.take_to_sea(ln.text, **fields)
    except store.StoreDown:
        raise
    except Exception as e:  # noqa: BLE001 - the line stays queued; the next loop tries it again
        say(f"S2: {ln.text} could not be taken to sea ({e}); it stays in the queue")
        return False, None
    return row is not None, row


def _seat_pid(row: int | None, pid: int, say) -> None:
    """The launched process's pid, onto its at-sea row."""
    if row is None:
        return
    try:
        from nothingup.viable.s2_coordination import queue_store

        queue_store.set_pid(row, pid)
    except Exception as e:  # noqa: BLE001 - the line is at sea either way
        say(f"S2: pid {pid} could not be written to its at-sea row: {e}")


ADOPT_GRACE_S = 15 * 60.0  # a row with no pid is held this long before it is recorded lost (24 November, the audit)


def _adopt(running: dict, specs: Path, done: Path, root: Path, say, deferred: list | None = None, reattach: bool = True) -> None:
    """Take up what the last coordinator left at sea (11 November). Every `metasystem.s2_at_sea` row: a live process
    that is plausibly that line keeps its seat and is watched to its end; a dead one (or a row that never
    got a pid) is written to the history as lost, or as finished when the ledger says the voyage docked
    while no coordinator was watching, and its seat is free. Nothing is requeued here.

    A row with no pid and a recent launch (the last coordinator died between the take and `_seat_pid`,
    24 November, the audit) is not recorded lost at once: the line's process may be sailing unwatched.
    Its pid is looked for in the whole process list by the line's command, and a row that cannot be matched
    is held, still at sea, until the grace ends; the next restart records it lost then, as it always did.

    Then the old pid file (data/queue-procs.json), for what a coordinator from before the rows left: the
    same rule, and a live process is given a row, so the next restart finds it there.

    A charter's process cannot be adopted across containers (its pid is in the old container, which is gone), but its
    ship is still hired and its voyage still training. 16 December (audit finding 1): such a row is taken up again by a
    `charter attach` of its own (`reattach_decision`), where the hire is out and its instance is up; if another
    container's charter still holds the run's lease (the old container is draining), the row waits in `deferred` and
    `retry_reattach` looks again each poll. Only a ship that is gone is recorded lost."""
    from nothingup.viable.s2_coordination import queue_store

    now = time.strftime("%Y-%m-%dT%H:%M:%S")

    def line_of(text: str, name=None, run_id=None) -> Line:
        try:
            ln = parse(text, specs)
        except Exception:  # noqa: BLE001 - a spec gone since the launch still has a line to record
            ln = Line(text.strip(), "mac", "cmd", text.strip())
        ln.name, ln.run_id = name or ln.name, run_id or ln.run_id  # as launched, not as the spec reads now
        return ln

    def seat(lane: str, ln: Line, pid: int, started, ts, slot, row) -> None:
        running.setdefault(lane, []).append(
            {
                "line": ln,
                "proc": _Adopted(pid, outcome=lambda: _outcome(ln, since=started), is_job=_is_that_job, line=ln),
                "since": started or now,
                "started": started or now,
                "since_ts": float(ts or time.time()),
                "slot": int(slot or 0),
                "row": row,
            }
        )
        _children.add(int(pid))  # ours: not a voyage started outside the queue (outside_voyage)
        say(f"[{lane}] adopted {ln.text} (pid {pid})")

    def lost(lane: str, ln: Line, pid, started, row, started_ts=None, seat_no=None) -> None:
        if reattach and kind_of(lane) == "charter" and ln.run_id and ln.kind == "spec":
            what = _try_reattach(lane, ln, row, started, started_ts, seat_no, running, say, root, deferred)
            if what in ("attached", "deferred"):
                return
        status = _outcome(ln, gone=True, since=started)
        why = f"its process (pid {pid}) is gone" if pid else "it was never given a pid"
        hint = ""
        if lane == "vast" and status == "lost":
            hint = f"; if its box is still hired: thorp charter attach {ln.run_id or ln.name or '<run id>'}"
        msg = (
            f"[{lane}] {ln.text} was at sea when the last coordinator stopped and {why}: "
            f"recorded as {status}, not requeued{hint}"
        )
        say(msg)
        if status == "lost":
            alert(msg, kind="lost", severity="error", lane=lane, line=ln.text)
        _record(done, ln.text, started or now, status, row=row)

    try:
        rows = queue_store.at_sea()
    except Exception as e:  # noqa: BLE001 - no table yet, or no store: the pid file is what there is
        say(f"S2: the at-sea rows could not be read ({e})")
        rows = []
    seen = set()
    for r in rows:
        seen.add((r["text"], r["pid"]))
        ln = line_of(r["text"], r["name"], r["run_id"])
        lane = r["lane"] if r["lane"] in lane_names() else ln.lane
        if kind_of(lane) == "charter" and ln.lane != lane and ln.kind == "spec":
            # sailing abroad though its text does not send it there: the purser routed it (12 November). Kept, so
            # a failure abroad after a restart is retried abroad or comes home, as it would have before the restart,
            # rather than recorded and dropped from the queue.
            ln.lane, ln.routed = lane, True
        if r["pid"] and _alive(r["pid"]) and _is_that_job(r["pid"], ln, root):  # the leases beside the procs file
            seat(lane, ln, r["pid"], r["started"], r["started_ts"], r["seat"], r["id"])
        elif not r["pid"] and r.get("started_ts") and time.time() - float(r["started_ts"]) < ADOPT_GRACE_S:
            # no pid yet, and launched moments ago: the last coordinator died between the take and the pid
            # write (24 November, the audit). Its process may be sailing: look for it by its command line.
            pid = _find_live(ln, root)
            if pid:
                with contextlib.suppress(Exception):
                    queue_store.set_pid(r["id"], pid)  # kept, so the next restart finds the pid on the row
                say(f"[{lane}] {ln.text} was at sea with no pid: found its process (pid {pid}) and adopted it")
                seat(lane, ln, pid, r["started"], r["started_ts"], r["seat"], r["id"])
            else:
                say(f"[{lane}] {ln.text} was at sea with no pid and is younger than {int(ADOPT_GRACE_S // 60)} min: "
                    "held, not recorded lost (its process may be sailing)")  # fmt: skip
        else:
            lost(lane, ln, r["pid"], r["started"], r["id"], r.get("started_ts"), r.get("seat"))
    for e in _read_procs(root):
        text, pid = str(e.get("text") or "").strip(), int(e.get("pid") or 0)
        if not text or not pid or (text, pid) in seen or pid in _children:
            continue
        ln = line_of(text)
        if ln.kind not in ("cmd", "intelligence", "spec"):
            continue
        lane = e.get("lane") if e.get("lane") in lane_names() else ln.lane
        started = e.get("started") or e.get("since")
        if _alive(pid) and _is_that_job(pid, ln, root):
            row = None
            with contextlib.suppress(Exception):
                row = queue_store.to_sea(
                    text, lane=lane, seat=int(e.get("slot") or 0), kind=ln.kind, name=ln.name,
                    run_id=ln.run_id, pid=pid, started=started, started_ts=e.get("since_ts"),
                )  # fmt: skip
            seat(lane, ln, pid, started, e.get("since_ts"), e.get("slot"), row)
        else:
            lost(lane, ln, pid, started, None)



# ------------------------------------------------------- a charter that lost its process keeps its ship (audit finding 1)


def reattach_command(run_id: str) -> list[str]:
    return [sys.executable, "-m", "nothingup.cli", "charter", "attach", run_id]


def reattach_decision(run_id: str, out_now=None, lease_of=None, show=None) -> tuple[str, str, dict | None]:
    """What to do with a charter line whose process is gone: `("attach", why, hire)` when its ship is out and up at
    Vast.ai and no live charter holds its lease; `("wait", why, hire)` when another container's charter still holds the
    lease, or Vast.ai could not be asked; `("none", why, hire)` when no ship is out for it or the instance is gone.
    Never raises: a store that cannot be read is `none`, the old rule (recorded lost)."""
    try:
        from nothingup.viable.s2_coordination import leases

        if out_now is None:
            from nothingup.viable.s3_control import charter as s3

            out_now = s3.out_now
        hire = next((h for h in out_now() if h.get("run_id") == run_id), None)
        if hire is None:
            return "none", "no ship is out for it", None
        if (hire.get("provider") or "vast") != "vast" or hire.get("instance") is None:
            return "none", f"its ship is on {hire.get('provider')}: `charter attach` is Vast's", hire
        lease = lease_of(run_id) if lease_of else (leases.holder_of(run_id) if leases.available() else None)
        if lease:
            return "wait", f"another charter ({lease['holder']}) still holds its lease", hire
        if show is None:
            from nothingup.viable.s1_operations.vast import Vast, api_key, http_transport

            show = Vast(http_transport(api_key())).show
        from nothingup.viable.s1_operations.vast import VastError, http_status

        try:
            inst = show(int(hire["instance"]))
        except VastError as e:
            if http_status(e) == 404:
                return "none", "Vast.ai no longer has the instance", hire
            return "wait", f"Vast.ai could not be asked ({e})", hire
        if inst.get("actual_status") == "running" and inst.get("ssh_host") and inst.get("ssh_port"):
            return "attach", f"instance {hire['instance']} is up", hire
        return "none", f"instance {hire['instance']} is {inst.get('actual_status')!r}", hire
    except Exception as e:  # noqa: BLE001
        return "none", f"it could not be decided ({e.__class__.__name__}: {e})", None


def _seat_attached(running: dict, lane: str, ln: Line, p, started, started_ts, slot, row, say) -> None:
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    running.setdefault(lane, []).append(
        {
            "line": ln, "proc": p, "since": started or now, "started": started or now,
            "since_ts": float(started_ts or time.time()), "slot": int(slot or 0), "row": row,
        }
    )  # fmt: skip
    _children.add(int(p.pid))
    if row is not None:
        with contextlib.suppress(Exception):
            from nothingup.viable.s2_coordination import queue_store

            queue_store.set_pid(row, int(p.pid))  # kept, so a restart of this process finds it on the row
    say(f"[{lane}] {ln.text}: its charter is gone and its ship is still out: `charter attach` (pid {p.pid}) took it up")


def attach_out_path(root: Path, run_id) -> Path:
    """Where `charter attach` for a run writes its chatter: the one place `_spawn_attach` writes and `_stalled` reads."""
    return root / "data" / "runs" / f"attach-{str(run_id)[:12]}.out"


def _spawn_attach(ln: Line, lane: str, slot, root: Path, spawn=None):
    out_path = attach_out_path(root, ln.run_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", coordinated.LINE: ln.text, coordinated.LANE: lane, coordinated.SEAT: str(slot or 0)}
    with out_path.open("a") as out:
        return (spawn or subprocess.Popen)(
            reattach_command(str(ln.run_id)), cwd=root, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )


def _try_reattach(lane, ln, row, started, started_ts, slot, running, say, root, deferred, decide=None, spawn=None) -> str:
    """Take a charter's ship up again, or leave it waiting. Returns `attached`, `deferred` or `none`."""
    what, why, _hire = (decide or reattach_decision)(str(ln.run_id))
    if what == "attach":
        try:
            p = _spawn_attach(ln, lane, slot, root, spawn)
        except Exception as e:  # noqa: BLE001
            say(f"[{lane}] {ln.text}: `charter attach` could not be started ({e}); recorded as it was before")
            return "none"
        _seat_attached(running, lane, ln, p, started, started_ts, slot, row, say)
        return "attached"
    if what == "wait" and deferred is not None:
        deferred.append({"lane": lane, "ln": ln, "row": row, "started": started, "started_ts": started_ts, "slot": slot, "first": time.time()})
        say(f"[{lane}] {ln.text}: its charter is gone but its ship is out; waiting to take it up ({why})")
        return "deferred"
    say(f"[{lane}] {ln.text}: not taken up again ({why})")
    return "none"


def retry_reattach(deferred: list, running: dict, done: Path, root: Path, say, decide=None, spawn=None, now: float | None = None) -> None:
    """Look again at the charters whose ships waited for a lease to lapse: take each up when it is free, or record it
    lost as before when its ship is gone. Gives up waiting on a lease that stays live for `REATTACH_WAIT_S`."""
    t = time.time() if now is None else now
    for item in list(deferred):
        lane, ln = item["lane"], item["ln"]
        what, why, _hire = (decide or reattach_decision)(str(ln.run_id))
        if what == "attach":
            try:
                p = _spawn_attach(ln, lane, item["slot"], root, spawn)
            except Exception as e:  # noqa: BLE001
                say(f"[{lane}] {ln.text}: `charter attach` could not be started ({e}); will try again")
                continue
            deferred.remove(item)
            _seat_attached(running, lane, ln, p, item["started"], item["started_ts"], item["slot"], item["row"], say)
        elif what == "wait" and t - item["first"] < REATTACH_WAIT_S:
            continue
        else:
            deferred.remove(item)
            status = _outcome(ln, gone=True, since=item["started"])
            hint = f"; if its box is still hired: thorp charter attach {ln.run_id}" if status == "lost" else ""
            msg = f"[{lane}] {ln.text} was at sea when the last coordinator stopped and could not be taken up ({why}): recorded as {status}{hint}"
            say(msg)
            if status == "lost":
                alert(msg, kind="lost", severity="error", lane=lane, line=ln.text)
            _record(done, ln.text, item["started"] or time.strftime("%Y-%m-%dT%H:%M:%S"), status, row=item["row"])


REATTACH_WAIT_S = 20 * 60  # a lease that is still live this long after takeover is no dying charter: record the line lost


PAUSED = " | paused "  # what a pause adds to a lane's note, and an opening takes off again
SANK_S = 600.0  # a chartered voyage released within ten minutes of reaching the sea never trained
API_FAULT_LIMIT = 3  # charters in a row that ended on Vast.ai's API not answering, before the breaker counts them
SLOW_LINE_LIMIT = 12  # slow-line rejections in a row a lane tolerates before the breaker counts them (22 November)
FAST_FAIL_S = 300.0  # a line that failed this soon after launching never really sailed (24 November, the audit)


def mac_failure_limit() -> int:
    """S5's `mac_failures_before_pause`: fast failures in a row a local lane tolerates before it is paused
    (24 November, the audit: fifteen 400k lines failed in thirty seconds each, all FileNotFoundError, and the
    lane sailed them all, alerting one by one)."""
    try:
        from nothingup.viable.s5_policy import charter as s5

        return max(1, int(s5.terms().get("mac_failures_before_pause", 5)))
    except Exception:  # noqa: BLE001 - no terms to read: five
        return 5


def _load_breaker_state(lane: str) -> dict:
    """Read persisted breaker/retry counters from `metasystem.s2_lane_defs.breaker_state` (24 November, VSM audit #2)."""
    try:
        from sqlalchemy import text

        with store.session() as s:
            val = s.execute(
                text("select breaker_state from metasystem.s2_lane_defs where lane = :lane"), {"lane": lane}
            ).scalar_one_or_none()
            return dict(val) if isinstance(val, dict) else {}
    except Exception:  # noqa: BLE001 - table/column not migrated or store down
        return {}


def _save_breaker_state(lane: str, patch: dict) -> None:
    """Merge and persist breaker/retry counters onto `metasystem.s2_lane_defs.breaker_state`. Never raises."""
    try:
        from sqlalchemy import text

        with store.session() as s:
            cur = s.execute(
                text("select breaker_state from metasystem.s2_lane_defs where lane = :lane"), {"lane": lane}
            ).scalar_one_or_none()
            merged = {**(dict(cur) if isinstance(cur, dict) else {}), **patch}
            s.execute(
                text("update metasystem.s2_lane_defs set breaker_state = cast(:val as jsonb) where lane = :lane"),
                {"val": json.dumps(merged), "lane": lane},
            )
    except Exception:  # noqa: BLE001
        pass


def _mac_fast_fail(lane: str, seat: dict, code, failures: dict[str, int], say) -> None:
    """Count a local spec line that failed within `FAST_FAIL_S` of launching; pause the lane at
    `mac_failure_limit()` in a row, as the Vast breaker pauses a charter lane (24 November, the audit). A line
    that failed that soon never really sailed, and the next of its batch will end the same way. A success, a
    SIGTERM pause (143/-15), an adopted outcome string or a failure after the line sailed a while clears the
    count: the box was sound and the voyage itself failed, which is not this breaker's business. Never raises:
    a counter must never stop the queue."""
    from nothingup.viable.s2_coordination import queue_store

    ln = seat["line"]
    try:
        if code == 0 or code == "adopted:finished":
            failures[lane] = 0
            _save_breaker_state(lane, {"mac_failures": 0})
            return
        if not isinstance(code, int) or code in (143, -15):
            return  # an adopted outcome, or a SIGTERM pause: neither is a fast failure to count
        if time.time() - float(seat.get("since_ts") or time.time()) >= FAST_FAIL_S:
            failures[lane] = 0  # it sailed a while: the machine was sound, the voyage was not
            _save_breaker_state(lane, {"mac_failures": 0})
            return
        failures[lane] = failures.get(lane, 0) + 1
        _save_breaker_state(lane, {"mac_failures": failures[lane]})
        limit = mac_failure_limit()
        if failures[lane] < limit:
            say(f"[{lane}] {ln.text}: failed within {int(FAST_FAIL_S // 60)} min of launching "
                f"(failure {failures[lane]} of {limit} in a row)")
            return
        why = (f"{limit} lines failed within {int(FAST_FAIL_S // 60)} min of launching in a row "
               f"(the last: {ln.name or ln.text})")
        try:
            set_lane(lane, False, why, by=queue_store.COORDINATOR)
            say(f"[{lane}] PAUSED: {why}. Its lines wait; open it again with `thorp lane {lane} open --said ...`")
            alert(
                f"[{lane}] PAUSED: {why}. Every line for this lane waits until `thorp lane {lane} open --said ...`",
                kind="breaker",
                severity="error",
                lane=lane,
                line=ln.text,
            )
        except Exception as e:  # noqa: BLE001
            say(f"[{lane}] {why}, and the lane could not be paused: {e}")
        failures[lane] = 0
        _save_breaker_state(lane, {"mac_failures": 0})
    except Exception:  # noqa: BLE001
        pass


def set_lane(lane: str, enabled: bool, why: str = "", *, by: str | None = None) -> bool:
    """Open or pause a lane in metasystem.s2_lane_defs (the coordinator reads it again on its next loop). A pause keeps its
    reason on the lane's note (`... | paused 14:02: two fit-outs failed in a row`); an opening takes it off.
    False when there is no such lane.

    24 November (VSM audit #3): gated by `queue_store.authorise` (S5 policy 'queue') so opening a paused
    lane (overriding S2's breaker) or pausing one requires verified coordinator identity or Justin's words.
    """
    from sqlalchemy import text

    from nothingup.viable.s2_coordination import queue_store

    action = "open" if enabled else "pause"
    what = f"lane {lane} {action}" + (f": {why}" if why else "")
    who = queue_store.check_authorise(by, what)
    with store.session() as s:
        row = s.execute(text("select note from metasystem.s2_lane_defs where lane = :lane"), {"lane": lane}).first()
        if row is None:
            return False
        note = (row[0] or "").split(PAUSED)[0]
        if not enabled:
            note += f"{PAUSED}{time.strftime('%d %b %H:%M')}: {why or 'by hand'}"
        s.execute(text("update metasystem.s2_lane_defs set enabled = :on, note = :note where lane = :lane"),
                  {"on": enabled, "note": note, "lane": lane})  # fmt: skip
        queue_store._log_edit(who, what, True, session=s)
    _DEFS.update(at=float("-inf"))
    return True


def how_it_ended(ln: Line, since_ts: float, log: list[dict] | None = None) -> str:
    """How a chartered line that exited non-zero ended, from S3's spend log since it started:

    - `sank-at-once`: its hire reached the sea and was released within `SANK_S` of it: the voyage never trained
      (12 November: a list the box was not sent, then a driver too old for the box's torch; both died in the
      first minutes and would have died the same way with every voyage behind them);
    - `voyage-failed`: its hire reached the sea (an `at sea` line) and sailed a while, so the voyage itself failed;
    - `fitout-failed`: a ship was hired and never sailed (a dead box, a refused ssh, a stalled copy, the fit-out's
      deadline): the voyage never got a GPU;
    - `slow-line`: every box it hired was released for a slow line (thorp/viable/s1_operations/charter.py
      `Box.line_check`, 8 MB timed before any cargo): a rejection that costs seconds and a banned host, not a dead
      box, so it is retried abroad without counting toward the breaker (22 November: three 5090s in a row failed the
      check and paused the Vast lane for two hours);
    - `api-fault`: every box it hired was released because Vast.ai's API never answered while it came up (16 December,
      audit finding 3): no host was seen to fail, so it is retried abroad and not counted by the breaker, until a
      run of them (`API_FAULT_LIMIT`) says the API is down;
    - `box-lost`: its last ship was taken back by the market, or failed, while `charter attach` was watching it (18
      December: after a deploy the charter that hires again is gone, and attach hires nothing). `sail` writes its own
      lost boxes as `lost` and hires again itself, so only an attached voyage ends this way;
    - `not-hired`: nothing was hired (no offer inside the terms, the charter's gate, no credit)."""
    from datetime import datetime

    from nothingup.viable.s1_operations.preemption import box_lost
    from nothingup.viable.s1_operations.vast import API_FAULT
    from nothingup.viable.s3_control import charter as s3

    def at(r) -> float:
        try:
            return datetime.fromisoformat(str(r.get("at"))).timestamp()
        except ValueError:
            return 0.0

    mine = [r for r in (s3.log() if log is None else log) if r.get("run_id") == ln.run_id and at(r) >= since_ts - 5]
    gone = [r for r in mine if r["event"] == "released"]
    # a voyage someone stopped is stopped, whatever became of its earlier boxes: the last release says so, a hedge's
    # second box aside (20 December: one lost hedge among the releases made a pause a failure, and it was hired again)
    own = [r for r in gone if not str(r.get("status") or "").startswith("hedged")]
    if own and str(max(own, key=at).get("status") or "").startswith(("recalled (", "reconciled:")):
        return "recalled"
    if gone and box_lost(max(gone, key=at).get("status")):
        return "box-lost"
    seas = [r for r in mine if r["event"] == "at sea"]
    if seas:
        ends = [float(r.get("ended") or at(r)) for r in gone]
        if ends and max(ends) - at(seas[-1]) < SANK_S:
            return "sank-at-once"
        return "voyage-failed"
    if gone and all("slow line" in str(r.get("error") or "") for r in gone):
        return "slow-line"  # every box it hired was turned away by the line check, in seconds, for nothing
    if gone and all(API_FAULT in str(r.get("error") or r.get("why") or "") for r in gone):
        return "api-fault"  # Vast.ai's API never answered while its boxes came up: no host was seen to fail
    return "fitout-failed" if any(r["event"] == "hired" for r in mine) else "not-hired"


def _ship_of(ln: Line) -> str | None:
    """The ship a line builds, from the spec the coordinator already parsed (its `chartered.size`, else its
    `model.preset`), and from the line itself where there is no spec (16 November). Passed to `queue_store.add`
    so a line requeued while its spec file is missing keeps its attribution."""
    from nothingup.viable.s2_coordination import queue_store

    spec = ln.spec or {}
    ch = spec.get("chartered")
    if isinstance(ch, dict) and str(ch.get("size") or "").strip():
        return str(ch["size"]).strip()
    preset = str(((spec.get("model") or {}).get("preset")) or "").strip()
    return preset or queue_store.ship_of_line(ln.text)


def _retry_abroad(ln: Line, say, why: str = "it never trained") -> None:
    """A routed voyage whose box failed before it sailed (or that sank at once) goes back to the top as written,
    unpinned: the voyage never got a GPU, so it is the box that is retried, not this Mac that pays (12 November:
    the 9m candidate and the bridge were both pinned to the Mac by a dead box). A line pinned abroad (`vast:`)
    goes back the same way (`_pinned_ended`). It goes back into the store (16 November: the file queue's append
    is gone)."""
    from nothingup.viable.s2_coordination import queue_store

    try:
        queue_store.add(ln.text, top=True, ship=_ship_of(ln), by=queue_store.COORDINATOR, charter=False)
        say(f"[vast] {ln.text}: {why}; requeued at the top to sail abroad again")
    except Exception as e:  # noqa: BLE001 - the history keeps the failure; a person can requeue it
        say(f"[vast] {ln.text}: {why}, and it could not be requeued: {e}")


# The lines pinned abroad (`vast: <spec>`) already sent back once without coming home: a second end the same way
# leaves the line out of the queue, so a voyage that cannot be hired (the week's budget spent, no offer in the
# terms) or that fails at sea every time is not tried over and over. Kept for this coordinator's life.
_PINNED_RETRIED: set[str] = set()


def _pinned_ended(ln: Line, how: str, say) -> None:
    """A line pinned abroad that did not come home and was not a dead box (those are retried as a routed line's
    are): never hired, or it sailed and failed. Until 12 November it was recorded and dropped from the queue,
    which lost 1m-control at 21:13 (its hire refused because another renter took the offer first). It goes back
    to the top once; the second time it is left out, and said so. A pinned line is never sent to this Mac: it
    was pinned abroad for a reason (the torch arm of a comparison)."""
    what = "it was never hired" if how == "not-hired" else "its voyage failed at sea"
    if ln.text in _PINNED_RETRIED:
        _PINNED_RETRIED.discard(ln.text)
        _save_breaker_state(ln.lane, {"pinned_retried": sorted(_PINNED_RETRIED)})
        say(f"[vast] {ln.text}: {what}, the second time running: left out of the queue (requeue it by hand: "
            f"thorp queue add {shlex.quote(ln.text)} --top)")  # fmt: skip
        alert(
            f"[vast] {ln.text}: {what}, the second time running - left out of the queue",
            kind="failure",
            severity="error",
            lane=ln.lane,
            line=ln.text,
        )
        return
    _PINNED_RETRIED.add(ln.text)
    _save_breaker_state(ln.lane, {"pinned_retried": sorted(_PINNED_RETRIED)})
    _retry_abroad(ln, say, why=what)


def box_failure_limit() -> int:
    """S5's `box_failures_before_pause`: fit-outs that may fail in a row on a lane before it is paused."""
    try:
        from nothingup.viable.s5_policy import charter as s5

        return max(1, int(s5.terms().get("box_failures_before_pause", 2)))
    except Exception:  # noqa: BLE001 - no terms to read: two
        return 2


def _charter_ended(lane: str, seat: dict, code: int, failures: dict[str, int], say) -> None:
    """A chartered line has ended. A box that failed before the voyage sailed is retried abroad (if the purser
    sent it) and counted; `box_failure_limit()` of them in a row pauses the lane, so a bad hour is not repeated
    down the queue (12 November: the bridge was started the minute the candidate's box died). A voyage that
    sailed and failed, or was never hired, comes home pinned to this Mac as before."""
    from nothingup.viable.s2_coordination import queue_store

    ln = seat["line"]
    code_s = str(code or "")
    if code in (143, -15) or code_s == "recalled (SIGTERM)" or code_s.startswith(("recalled (", "reconciled:")):
        say(f"[{lane}] {ln.text}: neutral recall/reconcile ({code}); breaker count unchanged")
        return
    if code == 0 or code == "adopted:finished":  # a charter adopted across a restart has no exit code: its run's
        failures[lane] = 0  # status on the ledger says it came home (it was counted a failure before 12 November)
        failures.pop(f"{lane}:slow", None)
        failures.pop(f"{lane}:api", None)
        _PINNED_RETRIED.discard(ln.text)
        _save_breaker_state(lane, {"box_failures": 0, "slow_failures": 0, "pinned_retried": sorted(_PINNED_RETRIED)})
        return
    try:
        how = how_it_ended(ln, float(seat.get("since_ts") or 0.0))
    except Exception as e:  # noqa: BLE001 - the spend log cannot be read: the old rule
        say(f"[{lane}] {ln.text}: how it ended could not be read ({e}); it comes home")
        how = "voyage-failed"
    if how == "recalled":
        say(f"[{lane}] {ln.text}: recalled/reconciled during operator action or deploy; breaker count unchanged")
        return
    if how == "box-lost":
        # not the voyage's failure, nor a fit-out's: it does not spend the pinned line's one retry, send a routed line to
        # this Mac or count toward the breaker. The new charter hires again by itself, so this comes round again only
        # after another restart has put the voyage back under `charter attach`.
        _retry_abroad(ln, say, why="its box was lost while `charter attach` watched it; it sails on from its last checkpoint")
        return
    if how == "slow-line":
        slow = failures.get(f"{lane}:slow", 0) + 1
        failures[f"{lane}:slow"] = slow
        _save_breaker_state(lane, {"slow_failures": slow})
        if slow < SLOW_LINE_LIMIT:
            say(f"[{lane}] {ln.text}: the boxes it hired had a slow line (turned away at once, {slow} of {SLOW_LINE_LIMIT} "
                "in a row; not counted by the breaker): retried abroad")
            _retry_abroad(ln, say)
            return
        how = "fitout-failed"  # a whole queue's worth of slow hosts is a bad hour after all: the breaker counts it
        failures.pop(f"{lane}:slow", None)
        _save_breaker_state(lane, {"slow_failures": 0})
    elif how == "api-fault":
        api = failures.get(f"{lane}:api", 0) + 1
        failures[f"{lane}:api"] = api
        if api < API_FAULT_LIMIT:
            say(f"[{lane}] {ln.text}: Vast.ai's API did not answer while its boxes came up ({api} of {API_FAULT_LIMIT} in a "
                "row; no host was seen to fail, so the breaker does not count it): retried abroad")
            _retry_abroad(ln, say)
            return
        how = "fitout-failed"  # a run of them is an outage: the breaker counts it
        failures.pop(f"{lane}:api", None)
    else:
        failures.pop(f"{lane}:slow", None)
        _save_breaker_state(lane, {"slow_failures": 0})
    if how != "api-fault":
        failures.pop(f"{lane}:api", None)
    if how not in ("fitout-failed", "sank-at-once"):
        if how == "voyage-failed":
            failures[lane] = 0  # the box was sound
            _save_breaker_state(lane, {"box_failures": 0})
        if ln.routed:
            _come_home(ln, say)
        else:
            _pinned_ended(ln, how, say)
        return
    failures[lane] = failures.get(lane, 0) + 1
    _save_breaker_state(lane, {"box_failures": failures[lane]})
    limit = box_failure_limit()
    what = "the box failed before the voyage sailed" if how == "fitout-failed" else "the voyage sank within minutes of sailing"
    say(f"[{lane}] {ln.text}: {what} (failure abroad {failures[lane]} of {limit} in a row)")
    _retry_abroad(ln, say)  # routed or pinned abroad: it is the box that is retried (the breaker bounds it)
    if failures[lane] >= limit:
        why = f"{failures[lane]} hires failed in a row before training (the last: {ln.name or ln.text}, {how})"
        try:
            set_lane(lane, False, why, by=queue_store.COORDINATOR)
            say(f"[{lane}] PAUSED: {why}. Its lines wait; open it again with `thorp lane {lane} open --said ...`")
            alert(
                f"[{lane}] PAUSED: {why}. Every line for this lane waits until `thorp lane {lane} open --said ...`",
                kind="breaker",
                severity="error",
                lane=lane,
                line=ln.text,
            )
        except Exception as e:  # noqa: BLE001
            say(f"[{lane}] {why}, and the lane could not be paused: {e}")
            alert(
                f"[{lane}] {why}, and the lane could not be paused: {e}",
                kind="breaker",
                severity="critical",
                lane=lane,
                line=ln.text,
            )
        failures[lane] = 0
        _save_breaker_state(lane, {"box_failures": 0})


# S4's intelligence audit as a line of the queue (12 November, Justin: "in the queue we need to schedule the qwen
# 27B intelligence audit in the queue as it needs resources to run. So perhaps after every 5 voyages/runs/
# investigations?"). The judge is a 15 GB model on a 32 GB Mac: as a `cmd:` line on the Mac lane it has the machine
# to itself, as any step does, and never trains beside a voyage. It takes a turn of the queue's cycle with the
# judge (s3_control/cycle.py): S3*'s audit, S4's measurements, the plan, and the judge's reading of every fit-out
# that died and has not been read. It keeps the `cmd:` prefix, so every reader that knows a line by its text still
# sees a command; `parse` gives it the kind `intelligence`, its own item type, for the queue page (12 November).
AUDIT_LINE = ("cmd: [timeout=45m] PYTHONPATH=backend backend/.venv/bin/python -m nothingup.viable.s3_control.cycle run "
              "--judge --queued  # estimate 20m")  # fmt: skip


def audit_every() -> int:
    """S5's `intelligence_audit_every`: lines that end between two audits (0 never queues one)."""
    try:
        from nothingup.viable.s5_policy import charter as s5

        return max(0, int(s5.terms().get("intelligence_audit_every", 5)))
    except Exception:  # noqa: BLE001 - no terms to read: five
        return 5


def lines_since_audit(history: list[dict]) -> int:
    """The lines that have ended since the last audit (any lane, any kind; a coordinator's own restart and a
    `wait:` do not count). Read from the history, so a coordinator restarted between two audits counts on."""
    n = 0
    for h in reversed(history):
        text = str(h.get("text") or "")
        if INTELLIGENCE_MARK in text:
            break
        if "restart_coordinator.sh" in text or text.startswith("wait:"):
            continue
        n += 1
    return n


def queue_audit(say, history: list[dict] | None = None, pending_now: list[str] | None = None,
                every: int | None = None) -> bool:  # fmt: skip
    """Put the audit at the top of the store's queue when `every` lines have ended since the last one and none is
    queued or at sea. It goes on the Mac lane, so it sails when the Mac is next free. True when it was queued."""
    every = audit_every() if every is None else every
    if every <= 0:
        return False
    try:
        if history is None:
            from nothingup.viable.s2_coordination import queue_read

            history = queue_read.history()
        n = lines_since_audit(history)
        if n < every:
            return False
        if pending_now is None:
            pending_now = pending()
        sea = []
        with contextlib.suppress(Exception):
            from nothingup.viable.s2_coordination import queue_store

            sea = [r["text"] for r in queue_store.at_sea()]
        if any(INTELLIGENCE_MARK in t for t in list(pending_now) + sea):
            return False
        append(AUDIT_LINE, top=True)  # at the top, as this function says (it went to the end until 18 November)
        say(f"[mac] {n} lines have ended since the last intelligence audit: the audit is queued at the top (S4's judge, on the Mac alone)")
        return True
    except Exception as e:  # noqa: BLE001 - an audit that cannot be queued must never stop the queue
        say(f"S2: the intelligence audit could not be queued: {e}")
        return False


def _come_home(ln: Line, say) -> None:
    """A voyage the purser sent abroad that did not come home (no offer within the terms, a box that would not
    provision, the charter's gate): it goes back to the top of the store's queue pinned to this Mac
    (`mac: <spec>`), so a failed hire costs a retry here, never the voyage, and the purser does not send it
    abroad again."""
    from nothingup.viable.s2_coordination import queue_store

    home = f"mac: {ln.payload}"
    try:
        queue_store.add(home, top=True, ship=_ship_of(ln), by=queue_store.COORDINATOR, charter=False)
        say(f"[vast] {ln.text} did not come home from abroad: requeued at the top as {home!r}")
    except Exception as e:  # noqa: BLE001 - the history keeps the failure; a person can requeue it
        say(f"[vast] {ln.text} failed abroad and could not be requeued here: {e}")


STALL_S = 90 * 60.0  # a voyage's log quiet this long is stuck, not slow (see `_stalled`)


def _stalled(seat: dict, root: Path) -> bool:
    """Whether a voyage's own logs have not been written for `STALL_S`. A seat's process can be alive and going
    nowhere: a dead lock, a hung box, a fitting-out that never returns. Only the logs tell the two apart. The
    freshest of them answers: a chartered voyage's line log (`data/runs/<spec>.out`) is the charter's own
    chatter, which keeps refreshing itself while it retries a dead box, so the run's log (`data/runs/<run_id>.log`,
    where the box's rows come home) is watched beside it (24 November: 50m@c15's box refused ssh for 75 minutes
    and no stall was ever said, because the chatter never stopped). Nothing is stopped on this: a long fit-out,
    a 32k tokeniser's sharding or a wide evaluation is not a stall, and a SIGTERM would waste the run."""
    logs = [root / "data" / "runs" / f"{seat['line'].payload}.out"]
    if seat["line"].run_id:
        logs.append(root / "data" / "runs" / f"{seat['line'].run_id}.log")
        # a voyage taken up again after a restart is run by `charter attach`, whose chatter is in its own file: the line's own
        # `.out` is the dead charter's, and was the only log watched, so every re-attached voyage was called stalled after 90 min
        logs.append(attach_out_path(root, seat["line"].run_id))
    fresh: float | None = None
    for p in logs:
        try:
            age = time.time() - p.stat().st_mtime
        except OSError:  # no log to read (a `cmd:` of its own, a file not yet made): not a stall
            continue
        fresh = age if fresh is None else min(fresh, age)
    return fresh is not None and fresh > STALL_S


def _record(done: Path, text: str, started: str, status, row: int | None = None) -> None:
    """Write a line that ended to `metasystem.s2_queue_history` (the coordinator's only history since 16 November). If the
    store refuses it, keep it in queue-done.txt and carry on: a record must never kill the coordinator (10
    November: a stale id sequence took the queue down on the exit of a finished voyage). That file is a fallback
    for a record the store could not take, never a second queue and never read back into one. `row` is the line's
    at-sea row: deleted with the history in one transaction, or straight after a history kept in the file."""
    from nothingup.viable.s2_coordination import queue_store

    try:
        queue_store.record(text, started, status, at_sea=row)
        return
    except Exception as e:  # noqa: BLE001 - the file keeps what the store could not
        print(
            f"[{time.strftime('%H:%M:%S')}] queue_history could not record {text}: {e}"
            f"; kept in {done}",
            flush=True,
        )
    with done.open("a", encoding="utf-8") as f:
        f.write(f"{started} {text} {status}\n")
    _leave_sea(row)


def run(done: Path | None = None, root: Path | None = None,
        poll_s: float = 30.0, key=has_key, outside=outside_voyage, launch=None, log=None, until_empty: bool = True,
        hired=ship_out, steward=None, orphans=None, gate_check=None, local_busy=None) -> None:  # fmt: skip
    """The coordinator's loop: start each idle lane's next line, record each line that ends, until the queue is
    empty and both lanes are in port.

    The queue is read from `metasystem.s2_queue_lines` and edited only there (16 November, Justin: "the queue coordinator must
    never read a text file. The queue is Postgres, always"). The old `queue` path parameter is gone: the specs a
    line names are still found under the ships folder (`paths.resolve("specs")`, which NOTHINGUP_SHIPS moves in a test),
    and `done` remains only the fallback file for a history record the store could not take (see `_record`)."""
    with coordinated.as_coordinator():
        _run_loop(
            done=done, root=root, poll_s=poll_s, key=key, outside=outside, launch=launch, log=log,
            until_empty=until_empty, hired=hired, steward=steward, orphans=orphans, gate_check=gate_check,
            local_busy=local_busy,
        )


from nothingup.viable.s2_coordination.lane_daemon import _run_loop  # noqa: E402, F401

if __name__ == "__main__":
    os.chdir(paths.ROOT)
    # `--keep`: stay up when there is nothing to sail (17 November). Without it the loop returns as soon as it has
    # nothing it can sail - the manual run's way of ending - and with launchd told to leave a clean exit down, a line
    # added later waited for a person to start the coordinator again (the 21m sat two hours behind a paused lane).
    # With it the coordinator lives until something stops it, so a line added while the queue is empty sails on the
    # next poll; `queue.sh` passes it, and that is how the three voyages were left to run unwatched.
    keep = "--keep" in sys.argv[1:]
    # the queue is Postgres, always (16 November): there is no file queue to fall back to, so a store that is not
    # answering stops the coordinator here with one sentence rather than sailing nothing
    why = store.ping()
    if why:
        print(f"[{time.strftime('%H:%M:%S')}] the queue is the store, and the store is not answering: {why}", flush=True)
        print("  fix Postgres: the coordinator has no queue to read until it answers", flush=True)
        sys.exit(1)
    try:
        with one_coordinator():
            alert(f"coordinator up (pid {os.getpid()}{', --keep' if keep else ''})", notify=False)
            run(until_empty=not keep)
    except AlreadyRunning as e:
        print(f"[{time.strftime('%H:%M:%S')}] {e}", flush=True)
        sys.exit(1)
    sys.exit(0)
