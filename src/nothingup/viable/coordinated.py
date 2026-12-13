"""The coordinator's mark: a voyage is scheduled by S2's queue, never by a shell (16 November, Justin:
"a voyage should never be scheduled outside the coordinator. Please enforce that").

One mark, one guard. The coordinator (`viable/s2_coordination/lanes.py`, `default_launch`) puts
`NOTHINGUP_COORDINATOR=1` (and the line, lane and seat it is launching) into the environment of every line it
starts. Nothing else sets it. The two entries that can begin a voyage read it and refuse before anything is
hired or trained: `viable/s1_operations/charter.sail` (a Vast.ai hire) and `train.run` (this Mac's loop, and
the `thorp run` executed on a hired box). There is no override flag: a person who wants a voyage sails it by
queueing the line (`thorp queue add <spec> --said "..."`) and letting the coordinator take it.

**Tests that must train set the mark themselves** (`monkeypatch.setenv(coordinated.MARKER, "1")` for as long
as the voyage runs). That is the documented way, and it is deliberately the only one: nothing here looks for
pytest, and the production paths have no special case, so a test proves the same code a coordinator runs.

The mark crosses ssh: a charter launches the voyage on the box with `NOTHINGUP_COORDINATOR=1` as well, because
that `thorp run` is the one the coordinator scheduled (s1_operations/charter.Box.launch).
"""

from __future__ import annotations

import contextlib
import os
import secrets
import threading

MARKER = "NOTHINGUP_COORDINATOR"
LINE = "NOTHINGUP_COORDINATOR_LINE"  # the queue line the coordinator launched, for a message that names it
LANE = "NOTHINGUP_COORDINATOR_LANE"  # the lane it was launched on
SEAT = "NOTHINGUP_COORDINATOR_SEAT"  # the lane seat it took

# In-process coordinator credential (24 November, VSM audit #3): set only by `lanes.one_coordinator()` /
# `lanes.run()` (and tests via `as_coordinator()`). `queue_store.authorise(by="coordinator")` requires this
# to be active, closing the bare-string self-claim loophole so scripts, S1, and sessions cannot impersonate S2.
_COORD_LOCK = threading.Lock()
_COORD_DEPTH = 0
_COORD_TOKEN: str | None = None


@contextlib.contextmanager
def as_coordinator(token: str | None = None):
    """Hold the in-process coordinator credential for the duration of the block (re-entrant)."""
    global _COORD_DEPTH, _COORD_TOKEN
    tok = token or secrets.token_hex(16)
    with _COORD_LOCK:
        prev_token = _COORD_TOKEN
        if _COORD_DEPTH == 0 or token is not None:
            _COORD_TOKEN = tok
        _COORD_DEPTH += 1
    try:
        yield _COORD_TOKEN
    finally:
        with _COORD_LOCK:
            _COORD_DEPTH = max(0, _COORD_DEPTH - 1)
            if _COORD_DEPTH == 0:
                _COORD_TOKEN = None
            elif token is not None:
                _COORD_TOKEN = prev_token


def coordinator_active() -> bool:
    """Whether this process currently holds the verified coordinator credential."""
    with _COORD_LOCK:
        return _COORD_DEPTH > 0 and bool(_COORD_TOKEN)


def coordinator_token() -> str | None:
    """The active coordinator's secret token, or None when this process is not the coordinator."""
    with _COORD_LOCK:
        return _COORD_TOKEN if _COORD_DEPTH > 0 else None


class NotScheduled(RuntimeError):
    """A voyage was asked to start outside the coordinator: refused before anything is hired or trained."""


def scheduled() -> bool:
    """Whether this process is a line the coordinator launched (the one thing that sets the mark)."""
    return os.environ.get(MARKER) == "1"


def queue_line(spec_path: str | os.PathLike) -> str:
    """The queue line a spec sails as: `ships/specs/voyages/21m@c3.yaml` -> `voyages/21m@c3`."""
    s = str(spec_path).replace("\\", "/").strip()
    if "/specs/" in s:
        s = s.rsplit("/specs/", 1)[1]
    elif s.startswith("specs/"):
        s = s[len("specs/") :]
    return s[:-5] if s.endswith(".yaml") else (s or "<spec>")


def refusal(spec_path: str | os.PathLike) -> str:
    """What to say to a human who tried to start a voyage themselves: the exact route to use instead."""
    return (
        "a voyage is scheduled by the coordinator only: "
        f'thorp queue add {queue_line(spec_path)} --said "..." '
        "(--goal is optional now: goal attribution is free text since 16 November)"
    )


def require(spec_path: str | os.PathLike) -> None:
    """Refuse unless the coordinator launched this voyage. Call it before the first thing a voyage does."""
    if not scheduled():
        raise NotScheduled(refusal(spec_path))
