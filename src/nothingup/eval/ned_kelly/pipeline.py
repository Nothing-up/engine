"""The pipeline: one tool call, one answer.

``answer(question, now, tz)`` is the whole Ned Kelly turn: classify the move (a checkpoint by
likelihood when ``run`` is given, else the keyword heuristic), decline off the grid, else compute
the UTC window, fetch, admit by the Australia-approved rule, summarise into the three sections
and return the MCP App payload. The terminal calls this through the ``ned_kelly`` tool
(``thorp.console_tools``); the eval (``thorp.ned_kelly.eval``) calls only the classifier.

No multi-turn, no prose from the model: everything the user reads is this pipeline's words.
"""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

from nothingup.eval.ned_kelly import au, payload, summarise
from nothingup.eval.ned_kelly.classify import classify, explain
from nothingup.eval.ned_kelly.intervals import HOURS, aware_now, window
from nothingup.kernel import protocols as _protocols

DEFAULT_TZ = "Australia/Brisbane"


def answer(question: str, now: datetime | None = None, tz: str | None = None, *,
           run: str | None = None, step: int | None = None) -> dict:
    """One Ned Kelly answer. ``now`` defaults to the current instant in ``tz`` (Brisbane by
    default — the terminal may pass its own zone)."""
    started = time.perf_counter()
    tz = tz or DEFAULT_TZ
    now = aware_now(now or datetime.now(ZoneInfo(tz)), tz)
    move, classifier = classify(question, now, tz, run=run, step=step)
    meta: dict = {
        "classifier": classifier,
        "move": explain(move),
        "tz": tz,
        "now_local": now.strftime("%Y-%m-%d %H:%M %Z"),
        "seconds": round(time.perf_counter() - started, 2),
        "stub": False,
        "admission": None,
    }
    if move not in HOURS:
        out = payload.mcp_app(question, move, now, tz, {}, meta)
        out["summary"] = "declined: outside the 1/4/8/16/24 grid"
        return out
    start, end = window(now, move)
    drones = _protocols.get_hook("drones_mod")()

    flight = drones.news_task(question, start.isoformat(), end.isoformat())
    meta["drone"] = flight["id"]
    if flight.get("error") or flight.get("state") == "error":
        meta["fetch_error"] = str(flight.get("error") or flight.get("state"))
        out = payload.mcp_app(question, move, now, tz, {}, meta)
        out["summary"] = f"fetch failed: {meta['fetch_error']}"
        return out
    items = [row for rows in (flight.get("items") or {}).values() for row in rows]
    kept, denied = au.admitted(items)
    sections = summarise.summarise(kept)
    meta.update({"stub": bool(flight.get("stub")), "admission": au.report(kept, denied)})
    out = payload.mcp_app(question, move, now, tz, sections, meta)
    out["summary"] = (f"the last {move} hours, {out['mcp_app']['window']['start_utc']} → "
                      f"{out['mcp_app']['window']['end_utc']} (global · local · sports)")
    return out
