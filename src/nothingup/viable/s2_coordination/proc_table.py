"""A process table without `pgrep` (and without `ps` where `/proc` is there).

`pgrep` is not in `python:3.12-slim`, so the cloud coordinator died looking for
voyages started by hand. This module lists processes from `/proc` when that is
available, and falls back to `ps` elsewhere (macOS). It never returns an empty
table: if the processes cannot be listed, `ProcTableUnavailable` is raised, so
callers can tell "nobody is there" from "nobody could be looked for".
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

_PS_TIMEOUT_S = 5


class ProcTableUnavailable(RuntimeError):
    """The process list could not be obtained (no `/proc`, no `ps`, `ps` failed, ...)."""


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    command: str  # the full command line, arguments separated by single spaces


def self_and_ancestors(table: dict[int, Proc], pid: int) -> set[int]:
    """`pid` and every ancestor reachable through `ppid`, stopping at a missing
    parent, at pid 0, or when the parent chain loops back on itself."""
    seen = {pid}
    proc = table.get(pid)
    while proc is not None and proc.ppid and proc.ppid not in seen and proc.ppid in table:
        seen.add(proc.ppid)
        proc = table[proc.ppid]
    return seen


def read_table(*, proc_root: Path = Path("/proc"), run=subprocess.run) -> dict[int, Proc]:
    """Every process that can be seen, keyed by pid.

    Reads `<pid>/stat` and `<pid>/cmdline` under `proc_root` when it holds
    process folders, and runs no command. Otherwise calls `ps` through `run`
    (which stands in for `subprocess.run`). Raises `ProcTableUnavailable`
    when the processes cannot be listed; never returns an empty table.
    """
    root = Path(proc_root)
    if _holds_process_folders(root):
        table = _read_proc_table(root)
        if table:
            return table
        raise ProcTableUnavailable(f"no processes could be read from {root}")
    return _read_ps_table(run)


def _holds_process_folders(root: Path) -> bool:
    try:
        if not root.is_dir():
            return False
        return any(entry.name.isdigit() and entry.is_dir() for entry in root.iterdir())
    except OSError:
        return False


def _read_proc_table(root: Path) -> dict[int, Proc]:
    table: dict[int, Proc] = {}
    try:
        entries = list(root.iterdir())
    except OSError:
        return table
    for entry in entries:
        if not entry.name.isdigit() or not entry.is_dir():
            continue
        proc = _read_one_proc(entry)
        if proc is not None:
            table[proc.pid] = proc
    return table


def _read_one_proc(directory: Path) -> Proc | None:
    """One process from `<pid>/stat` and `<pid>/cmdline`, or None when it has
    ended (or its files cannot be read) while being read."""
    try:
        pid = int(directory.name)
        stat = (directory / "stat").read_bytes()
        cmdline = (directory / "cmdline").read_bytes()
    except OSError:
        return None
    ppid = _parse_stat_ppid(stat)
    if ppid is None:
        return None
    return Proc(pid=pid, ppid=ppid, command=_parse_cmdline(cmdline))


def _parse_stat_ppid(stat: bytes) -> int | None:
    """The ppid from a `/proc/<pid>/stat` line.

    The process name in parentheses may contain spaces and `)` characters
    (e.g. `tmux: server`, `a) S 99 (b`), so the fields after the *last* `)`
    are the state and then the ppid -- never a split on spaces from the front.
    """
    text = stat.decode("utf-8", "replace")
    close = text.rfind(")")
    if close < 0:
        return None
    fields = text[close + 1 :].split()
    if len(fields) < 2:
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def _parse_cmdline(cmdline: bytes) -> str:
    parts = cmdline.split(b"\0")
    if parts and parts[-1] == b"":
        parts.pop()  # the trailing NUL after the last argument
    return " ".join(part.decode("utf-8", "replace") for part in parts if part)


def _read_ps_table(run) -> dict[int, Proc]:
    try:
        result = run(
            ["ps", "-eo", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            timeout=_PS_TIMEOUT_S,
        )
    except Exception as e:  # noqa: BLE001 - ps missing, refused, or too slow: cannot look
        raise ProcTableUnavailable(f"could not list processes with ps: {e}") from e
    if result is None or getattr(result, "returncode", 1) != 0:
        raise ProcTableUnavailable("ps failed to list processes")
    stdout = getattr(result, "stdout", None)
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", "replace")
    if not stdout or not stdout.strip():
        raise ProcTableUnavailable("ps returned no processes")
    table: dict[int, Proc] = {}
    for line in stdout.splitlines():
        proc = _parse_ps_line(line)
        if proc is not None:
            table[proc.pid] = proc
    if not table:
        raise ProcTableUnavailable("ps returned no processes")
    return table


def _parse_ps_line(line: str) -> Proc | None:
    fields = line.split(None, 2)
    if len(fields) < 3:
        return None
    try:
        pid, ppid = int(fields[0]), int(fields[1])
    except ValueError:
        return None
    return Proc(pid=pid, ppid=ppid, command=fields[2].strip())
