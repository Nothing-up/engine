"""The `js` tool's sandbox from Python: one Node process held open, a script a line (19 November 2026).

The browser runs a model's script in a Web Worker with no network; the corpus builder runs the same script here, in a
fresh V8 realm with no Node API, under Node's permission model (`sandbox.mjs` says what the realm holds). Every
result written into the reasoning corpus comes out of this, so a trace's `<tool_response>` is what the code really
printed, never what a teacher guessed it would print.

    with Sandbox() as box:
        box.run("37 * 41")                       # '1517'
        box.run("new Date().getFullYear()", now=dt.datetime(1901, 1, 1, tzinfo=dt.UTC))   # '1901'

A process that dies (a script that ran it out of memory) is restarted for the next script and the dead one's script
is answered `Error: the sandbox stopped`.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "sandbox.mjs"
UNITS = HERE / "units.mjs"  # imported by sandbox.mjs: the units primitive (26 November)
TIME_MS = 200
OUT_CHARS = 1000
HEAP_MB = 256


@dataclass(frozen=True)
class Result:
    ok: bool
    text: str
    page: dict | None = None  # the page's final state when the job carried one: {order, hidden, highlight, changed}


def node() -> str:
    exe = shutil.which("node")
    if not exe:
        raise RuntimeError("the js sandbox needs Node (brew install node); none is on PATH")
    return exe


class Sandbox:
    """A held-open Node process that runs one script a call."""

    def __init__(self, time_ms: int = TIME_MS, out_chars: int = OUT_CHARS):
        self.time_ms, self.out_chars = time_ms, out_chars
        self._p: subprocess.Popen | None = None
        self._n = 0

    def _start(self) -> subprocess.Popen:
        cmd = [node(), "--permission", f"--allow-fs-read={SCRIPT}", f"--allow-fs-read={UNITS}",
               f"--max-old-space-size={HEAP_MB}", str(SCRIPT)]  # fmt: skip
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "NO_COLOR": "1"},
                                text=True, encoding="utf-8", bufsize=1)  # fmt: skip

    def run(self, code: str, now: dt.datetime | None = None, seed: int = 1, page: dict | None = None) -> Result:
        """Run one script; the result text is what the model reads back. `page` ({cards: [{id, title}], hidden})
        gives the script the page's actions (sandbox.mjs) and the result the page's final state."""
        if self._p is None or self._p.poll() is not None:
            self._p = self._start()
        self._n += 1
        job = {"id": self._n, "code": code, "seed": int(seed), "time_ms": self.time_ms, "out_chars": self.out_chars,
               "now": int(now.timestamp() * 1000) if now else None, "page": page}  # fmt: skip
        try:
            assert self._p.stdin and self._p.stdout
            self._p.stdin.write(json.dumps(job) + "\n")
            self._p.stdin.flush()
            line = self._p.stdout.readline()
        except (BrokenPipeError, OSError):
            line = ""
        if not line:
            self.close()
            return Result(False, "Error: the sandbox stopped")
        got = json.loads(line)
        return Result(bool(got["ok"]), str(got["text"]), got.get("page"))

    def close(self) -> None:
        if self._p is not None:
            try:
                self._p.kill()
                self._p.wait(timeout=5)
            except Exception:  # noqa: BLE001  (closing a dead process)
                pass
            self._p = None

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *_) -> None:
        self.close()
