"""S2 algedonic alerting & OS notification helpers (extracted from `s2_coordination/lanes.py`)."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import time

from nothingup.kernel import paths

ALERTS = "alerts.log"  # in data/runs: what needed a person, written as the queue says it


def alert(
    msg: str,
    notify: bool = True,
    *,
    kind: str = "general",
    severity: str = "warn",
    lane: str | None = None,
    line: str | None = None,
) -> None:
    """S2's algedonic alarm: written to Postgres (`metasystem.s5_alerts`, read by S5's feedback inbox — 24 November,
    VSM audit #2), mirrored to `data/runs/alerts.log`, and shown as a Mac notification when available.
    Never raises: an alert must not be the thing that stops the queue."""
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import queue_store

        queue_store.record_alert(msg, kind=kind, severity=severity, lane=lane, line=line)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        p = paths.data_dir() / "runs" / ALERTS
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{stamp} {msg}\n")
    except Exception:  # noqa: BLE001 - no file, no alert: the queue is what matters
        pass
    if not notify or sys.platform != "darwin":
        return
    try:
        # the message goes in as an argument, so no quoting of a voyage's name can break the notifier
        subprocess.run(  # noqa: S603
            [
                "osascript",
                "-e",
                "on run argv",
                "-e",
                'display notification (item 1 of argv) with title "Thorp queue"',
                "-e",
                "end run",
                msg,
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception:  # noqa: BLE001 - no notifier, no queue stopped
        pass
