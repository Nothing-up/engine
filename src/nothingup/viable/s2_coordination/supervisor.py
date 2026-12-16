"""S2 child-process supervision, adoption & coordinator singleton lock (extracted from `s2_coordination/lanes.py`)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable import coordinated

COORDINATOR_LOCK = "lanes.lock"  # in data/: the one coordinator's lock, and (since 15 November) its record
COORDINATOR_PG_LOCK_KEY = "nothingup.s2.coordinator"
COORDINATOR_PG_LOCK_RETRY_S = 3.0
COORDINATOR_PG_LOCK_TIMEOUT_S = 120.0
_PG_LEADER_LOCK_HELD = False


class AlreadyRunning(RuntimeError):
    pass


def _alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _group_of(pid: int) -> int | None:
    """The process group this pid leads, when it leads one of its own. Every line is launched in its own
    session (11 November), so stopping one must signal its whole group or what it started is orphaned. None
    when the process shares this coordinator's group (a launcher that started no session): that group holds
    the coordinator itself and is never signalled."""
    try:
        g = os.getpgid(int(pid))
    except (ProcessLookupError, PermissionError, OSError):
        return None
    return g if g == int(pid) and g != os.getpgrp() else None


def _signal(pid: int, sig: int, group: int | None = None) -> None:
    """Signal a seat's process: its whole group when it leads one, else the process alone."""
    group = group if group is not None else _group_of(pid)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if group:
            os.killpg(group, sig)
        else:
            os.kill(int(pid), sig)


class _Adopted:
    """A line a coordinator started before a restart: still alive, but not our child, so there is no exit
    code to collect. When the pid is gone poll() reports what `outcome` says (a voyage's status on the
    ledger), or -1 when no outcome was given.

    The pid's command line is re-checked on every poll (24 November, the audit): a check made once at
    adoption lets a reused pid hold a seat for ever, and lets an unrelated process's exit be recorded as the
    line's outcome. A pid that is alive but is no longer that job is finished with what `outcome` says (the
    line's own process died unwatched), never with the stranger's exit code; `_stop` then signals nothing."""

    def __init__(self, pid: int, outcome=None, is_job=None, line=None):
        self.pid = int(pid)
        self.returncode: int | str | None = None
        self._outcome = outcome
        self._is_job = is_job
        self._line = line

    def poll(self) -> int | str | None:
        if not _alive(self.pid):
            if self.returncode is None:
                self.returncode = self._outcome() if self._outcome else -1
            return self.returncode
        if self._is_job is not None and not self._is_job(self.pid, self._line):
            if self.returncode is None:
                self.returncode = self._outcome() if self._outcome else "adopted:pid-reused"
            return self.returncode
        return None

    def terminate(self) -> None:
        _signal(self.pid, signal.SIGTERM)

    def kill(self) -> None:
        _signal(self.pid, signal.SIGKILL)


def _stop(proc, grace: float = 2.0) -> int:
    """End a seat's process (a timed-out cmd:) and everything it started, gently then hard; returns the
    code it left. The group is read before the first signal: once its leader has gone it cannot be asked."""
    if proc.poll() is not None:
        return proc.returncode
    group = _group_of(proc.pid)
    _signal(proc.pid, signal.SIGTERM, group)
    for _ in range(max(1, int(grace / 0.2))):
        time.sleep(0.2)
        if proc.poll() is not None:
            break
    else:
        _signal(proc.pid, signal.SIGKILL, group)
        for _ in range(10):
            time.sleep(0.2)
            if proc.poll() is not None:
                break
    if group:  # what the leader left behind in its group (a child that ignored the first signal)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)
    return proc.returncode if proc.poll() is not None else -9


def _matches_cmd(cmd: str, ln) -> bool:
    """Whether a command line is plausibly the process launched for this line. A voyage's command names its
    spec file; a `cmd:` is the shell running the command, or the command itself where the shell exec'd it.
    An empty line (a process hidden from `ps`) is a yes: hold the seat and stay safe."""
    cmd = " ".join(cmd.split())
    if not cmd:
        return True
    if ln.kind == "spec":
        return f"{ln.payload}.json" in cmd or f"{ln.payload}.yaml" in cmd

    def squash(x: str) -> str:
        return " ".join(x.replace('"', "").replace("'", "").split())

    words = ln.payload.split()
    while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
        words.pop(0)
    payload = " ".join(words)
    if squash(payload) and squash(payload) in squash(cmd):
        return True
    first = (payload.split() or [""])[0].rsplit("/", 1)[-1]
    return bool(first) and any(w.rsplit("/", 1)[-1] == first for w in cmd.split())


def leases_dir(root: Path | None = None) -> Path:
    return (root or paths.ROOT) / "data" / "runs" / "leases"


def write_lease(
    pid: int,
    *,
    text: str,
    kind: str,
    payload: str = "",
    lane: str = "",
    slot: int = 0,
    since: str | None = None,
    root: Path | None = None,
) -> Path:
    """Atomically write a structured JSON PID/heartbeat lease under `data/runs/leases/<pid>.json`."""
    d = leases_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{int(pid)}.json"
    rec = {
        "pid": int(pid),
        "text": text,
        "kind": kind,
        "payload": payload,
        "lane": lane,
        "slot": int(slot),
        "since": since or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "heartbeat": time.time(),
    }
    tmp = d / f".{int(pid)}.json.tmp"
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


def read_lease(pid: int, root: Path | None = None) -> dict | None:
    p = leases_dir(root) / f"{int(pid)}.json"
    if not p.exists():
        return None
    with contextlib.suppress(OSError, ValueError, TypeError):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(rec, dict) and int(rec.get("pid", -1)) == int(pid):
            return rec
    return None


def remove_lease(pid: int, root: Path | None = None) -> None:
    with contextlib.suppress(OSError):
        (leases_dir(root) / f"{int(pid)}.json").unlink(missing_ok=True)


def list_leases(root: Path | None = None) -> list[dict]:
    d = leases_dir(root)
    if not d.exists():
        return []
    out: list[dict] = []
    for p in sorted(d.glob("*.json")):
        with contextlib.suppress(OSError, ValueError, TypeError):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(rec, dict) and "pid" in rec:
                out.append(rec)
    return out


def _lease_matches_line(rec: dict, ln) -> bool:
    if rec.get("text") and getattr(ln, "text", None) and rec["text"] == ln.text:
        return True
    if rec.get("kind") == getattr(ln, "kind", None) and rec.get("payload") == getattr(ln, "payload", None):
        return True
    return _matches_cmd(str(rec.get("payload") or rec.get("text") or ""), ln)


def _is_that_job(pid: int, ln, root: Path | None = None) -> bool:
    """Verify a live PID belongs to `ln` via its structured JSON lease in `data/runs/leases/<pid>.json` (no `ps` scraping)."""
    if not _alive(pid):
        return False
    rec = read_lease(pid, root=root)
    if rec is not None:
        return _lease_matches_line(rec, ln)
    # Fallback to queue-procs.json if the lease file wasn't created yet
    for entry in _read_procs(root):
        if int(entry.get("pid", -1)) == int(pid):
            return _lease_matches_line(entry, ln)
    return True


def _find_live(ln, root: Path | None = None) -> int | None:
    """Find a live PID matching `ln` from structured JSON leases in `data/runs/leases/` (no `ps`/`pgrep` scraping)."""
    found: list[int] = []
    for rec in list_leases(root):
        pid = int(rec.get("pid", -1))
        if pid > 0 and _alive(pid) and _lease_matches_line(rec, ln):
            found.append(pid)
    return found[0] if len(found) == 1 else None


def _procs_path(root: Path | None = None) -> Path:
    return (root or paths.ROOT) / "data" / "queue-procs.json"


def _write_procs(running: dict, root: Path | None = None) -> None:
    """Keep the pids of what is out in both `queue-procs.json` and structured `data/runs/leases/<pid>.json` files."""
    entries = []
    active_pids: set[int] = set()
    for lane, seats in running.items():
        for seat in seats:
            pid = int(seat["proc"].pid)
            active_pids.add(pid)
            ln = seat["line"]
            entries.append(
                {
                    "lane": lane,
                    "text": ln.text,
                    "kind": ln.kind,
                    "payload": getattr(ln, "payload", ""),
                    "pid": pid,
                    "since": seat.get("since"),
                    "started": seat.get("started") or seat.get("since"),
                    "since_ts": seat.get("since_ts"),
                    "slot": seat.get("slot", 0),
                }
            )
            write_lease(
                pid,
                text=ln.text,
                kind=ln.kind,
                payload=str(getattr(ln, "payload", "")),
                lane=str(lane),
                slot=int(seat.get("slot", 0)),
                since=seat.get("since"),
                root=root,
            )
    # Prune dead leases
    for rec in list_leases(root):
        pid = int(rec.get("pid", -1))
        if pid > 0 and pid not in active_pids and not _alive(pid):
            remove_lease(pid, root=root)
    p = _procs_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries), encoding="utf-8")
    tmp.replace(p)


def _read_procs(root: Path | None = None) -> list[dict]:
    p = _procs_path(root)
    if not p.exists():
        return []
    with contextlib.suppress(Exception):
        return json.loads(p.read_text(encoding="utf-8")) or []
    return []


def coordinator(lock_path: Path | None = None) -> dict:
    """Whether a coordinator holds the queue's lock now, and the pid and time it wrote there when it took it."""
    import fcntl

    p = lock_path or paths.data_dir() / COORDINATOR_LOCK
    out: dict = {"running": False, "pid": None, "since": None}
    if not p.exists():
        return out
    with open(p, "a+") as f:  # noqa: SIM115
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:  # someone holds it: the coordinator
            out["running"] = True
            f.seek(0)
            with contextlib.suppress(ValueError, TypeError):
                rec = json.loads(f.read() or "{}")
                if isinstance(rec, dict):
                    out["pid"], out["since"] = rec.get("pid"), rec.get("since")
        else:  # free: no coordinator at sea, and the look must not keep the lock
            fcntl.flock(f, fcntl.LOCK_UN)
    return out


@contextlib.contextmanager
def one_coordinator(lock_path: Path | None = None):
    """Only one coordinator at a time (two would mean two Mac lanes, two voyages on one GPU): hold its lock for
    the length of the run, refuse at once when another holds it."""
    import fcntl

    p = lock_path or paths.data_dir() / COORDINATOR_LOCK
    p.parent.mkdir(parents=True, exist_ok=True)
    f = open(p, "a+")  # noqa: SIM115
    held = False
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise AlreadyRunning(
                f"another coordinator holds {p}: the queue is already running"
            ) from e
        held = True
        import secrets

        tok = secrets.token_hex(16)
        with contextlib.suppress(OSError):
            os.chmod(p, 0o600)
        f.seek(0)
        f.truncate()
        f.write(
            json.dumps(
                {"pid": os.getpid(), "since": time.strftime("%Y-%m-%dT%H:%M:%S"), "token": tok},
                ensure_ascii=False,
            )
        )
        f.flush()
        with coordinated.as_coordinator(tok):
            yield
    finally:
        if held:  # never clear another coordinator's record: the lock was not ours to leave
            with contextlib.suppress(OSError):
                f.seek(0)
                f.truncate()
                f.flush()
        f.close()


def _open_leader_connection():
    """Open a dedicated AUTOCOMMIT Postgres connection with TCP keepalives for the session-level leader lock."""
    import psycopg

    from nothingup.viable import store

    return psycopg.connect(
        store.url(),
        autocommit=True,
        application_name="nothingup-coordinator-leader",
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=5,
    )


def coordinator_up(conn_factory=None) -> bool | None:
    """Whether a coordinator, in any container, holds the cluster-wide leader lock now; None when Postgres cannot say.
    `coordinator()` reads a lock file, which only the coordinator's own container can see: a sweep that runs as a job
    of its own asks this instead. The look takes the lock when it is free and gives it back at once (a starting
    coordinator retries every few seconds, so it never notices)."""
    try:
        conn = (conn_factory or _open_leader_connection)()
    except Exception:  # noqa: BLE001
        return None
    try:
        row = conn.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (COORDINATOR_PG_LOCK_KEY,)).fetchone()
        if row and bool(row[0]):
            conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (COORDINATOR_PG_LOCK_KEY,))
            return False
        return True
    except Exception:  # noqa: BLE001
        return None
    finally:
        with contextlib.suppress(Exception):
            conn.close()


@contextlib.contextmanager
def coordinator_leader_lock(
    *,
    retry_s: float = COORDINATOR_PG_LOCK_RETRY_S,
    timeout_s: float = COORDINATOR_PG_LOCK_TIMEOUT_S,
    log=None,
    sleep=time.sleep,
    clock=time.monotonic,
    conn_factory=None,
):
    """Acquire a cluster-wide Postgres session-level advisory lock (`nothingup.s2.coordinator`) so two Container App
    revisions during a rolling deploy never adopt `s2_at_sea` or hire GPUs concurrently.

    If held by a draining previous revision, waits and retries every `retry_s` seconds (up to `timeout_s`) before
    raising `AlreadyRunning`. Releases cleanly on exit/SIGTERM.
    """
    global _PG_LEADER_LOCK_HELD
    if _PG_LEADER_LOCK_HELD:
        yield
        return

    say = log or (lambda m: print(m, flush=True))
    open_conn = conn_factory or _open_leader_connection
    conn = open_conn()
    acquired = False
    waited_logged = False
    deadline = clock() + max(0.0, float(timeout_s))
    try:
        while True:
            cur = conn.execute(
                "SELECT pg_try_advisory_lock(hashtext(%s))",
                (COORDINATOR_PG_LOCK_KEY,),
            )
            row = cur.fetchone()
            if row and bool(row[0]):
                acquired = True
                break
            if not waited_logged:
                say("[coordinator] waiting for previous coordinator revision to release leader lock...")
                waited_logged = True
            if clock() >= deadline:
                raise AlreadyRunning(
                    f"previous coordinator revision still holds Postgres leader lock "
                    f"{COORDINATOR_PG_LOCK_KEY!r} after {timeout_s:.0f}s"
                )
            sleep(retry_s)
        _PG_LEADER_LOCK_HELD = True
        if waited_logged:
            say("[coordinator] acquired Postgres leader lock; proceeding with startup")
        yield
    finally:
        if acquired:
            _PG_LEADER_LOCK_HELD = False
            with contextlib.suppress(Exception):
                conn.execute(
                    "SELECT pg_advisory_unlock(hashtext(%s))",
                    (COORDINATOR_PG_LOCK_KEY,),
                )
        with contextlib.suppress(Exception):
            conn.close()
