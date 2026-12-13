"""Every trace thinks first: a plan, written from what the trace already knows (21 November 2026)

Justin, 21 November: "my thinking is that the reasoning control tokens at least attempts to reason before providing an
answer would be considered reasoning, even if reasoning is just determining how to deal with the answer in a
structured manner", "couldn't we get the 9m to do 1. as a kind of model?", then "Yes, build it". A reasoning model in
the industry's first sense is one trained to think before it answers; the bar for ours has two parts (decision kept in
the plan, ships/plans/21m-reasoner-arms-2026-11-20.md §5): **structure** (with thinking on it opens a thought, plans, and
then calls or answers) and **benefit** (the same held-out questions score better with thinking on than off).

`plan(t)` writes the thought a trace opens with, from its own question and moves, so the plan always matches the work:

- a program (js): the ask restated as the program's steps, one line a step, then "so I'll run it";
- a lookup: what is looked for and why it is not guessed;
- the page: what is read, or which cards are moved and how;
- the clock, the news window, or no tool at all: said plainly.

`think_on(t)` puts the plan first (a trace's later thoughts, after a result, stay); `think_off(t)` takes every thought
out, so the same trace teaches answering straight away. A leg reads both, so a ship can be asked either way and the
two can be compared.
"""

from __future__ import annotations

import copy
import json
import random
import re

from nothingup.corpus import tool_names as T

_LET = re.compile(r"^\s*(?:let|const|var)\s+([A-Za-z_]\w*)\s*=\s*(.+?);?\s*$")


def _first_call(t: dict) -> dict | None:
    return next((s["call"] for s in t.get("steps", []) if "call" in s), None)


def _program_steps(code: str, limit: int = 6) -> list[str]:
    """`let crayonsLeft = ((crayonsTotal - crayonsGiven) - crayonsLost);` as "crayonsLeft = (crayonsTotal -
    crayonsGiven) - crayonsLost": the program's named steps, in order."""
    out = []
    for line in code.splitlines():
        m = _LET.match(line)
        if m and m.group(1) != "result":
            expr = m.group(2).strip()
            if expr.startswith("(") and expr.endswith(")") and expr.count("(") == 1:
                expr = expr[1:-1]
            out.append(f"{m.group(1)} = {expr}")
    return out[:limit]


def plan(t: dict, rng: random.Random | None = None) -> str:
    """The thought a trace opens with."""
    rng = rng or random.Random(0)
    call = _first_call(t)
    kind = t.get("kind", "")
    if call is None:
        if kind == "page-arrange":
            return "The page can't do that; say what it can do instead."
        return rng.choice(("No tool is needed for this; I can answer directly.", "This needs no tool. Answer it.",
                           "Nothing to look up or work out here; just answer."))  # fmt: skip
    name, args = call["name"], call.get("arguments") or {}
    if name == T.BROWSER_JS:
        code = str(args.get("code", ""))
        if kind == "page-arrange" or "page." in code:
            what = code.replace("\n", " ")
            return f"This is about the cards on the page. I'll use the page's actions: {what[:160]}"
        steps = _program_steps(code)
        if len(steps) >= 2:
            lines = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
            return f"This needs working out. The steps:\n{lines}\nI'll run them as a short program."
        return rng.choice(("This is arithmetic, so I'll work it out with a short program.",
                           "Work it out exactly: write it as a program.",
                           "I shouldn't guess the number; a short program will get it right."))  # fmt: skip
    if name == T.BROWSER_LOOKUP:
        q = args.get("query", "")
        return rng.choice((f"That's a fact I shouldn't guess. Look up \"{q}\".", f"I'll look up \"{q}\" in the library.",
                           f"Check the library for \"{q}\" first."))  # fmt: skip
    if name == T.BROWSER_READ_PAGE:
        f = args.get("find")
        return (f"The answer is on the page. Read the parts that mention \"{f}\"." if f
                else "The answer is on the page the person is on. Read it.")  # fmt: skip
    if name == T.BROWSER_TIME:
        return "I need the date and time first. Ask the clock."
    if name == T.INTERNET_NEWS:
        h = args.get("hours")
        return f"They want the news. The window is the last {h} hours." if h else "They want the news."
    return f"Use {name} for this."


def think_on(t: dict, rng: random.Random | None = None) -> dict:
    """The trace with its plan first: an opening thought replaced by the plan, later thoughts kept."""
    t = copy.deepcopy(t)
    steps = t.get("steps", [])
    if steps and "think" in steps[0]:
        steps = steps[1:]
    t["steps"] = [{"think": plan(t, rng)}] + steps
    t["thinking"] = "on"
    return t


def think_off(t: dict) -> dict:
    """The same trace with no thought at all: it calls or answers straight away."""
    t = copy.deepcopy(t)
    t["steps"] = [s for s in t.get("steps", []) if "think" not in s]
    t["thinking"] = "off"
    return t


def both_ways(rows: list[dict], on_share: float = 0.75, seed: int = 21) -> list[dict]:
    """Each trace once, thinking on (on_share of them) or off."""
    rng = random.Random(seed)
    return [think_on(t, rng) if rng.random() < on_share else think_off(t) for t in rows]


def load(path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


# ------------------------------------------------------------------------------------------------ news, asked plainly

# 21 November: in the console the 9m read "what happened overnight?" as a lookup and wrote "who-who-who..." -- every news
# lesson it had read came in the interval frame ("time: ... place: ... hour: ... ask: ..."), which the console only
# supplies for the one-call news ship. Asked plainly, a ship has no clock, so the lesson is two moves: read the clock,
# then name the window. The hours are the record's own (thorp/ned_kelly/dataset.py), worked from the item's clock.

def plain_news(item: dict, rng: random.Random, on: bool = True) -> dict | None:
    """A news ask without the frame: current_time, then news(hours). None for an ask the record declines."""
    import datetime as dt

    from nothingup.corpus.reasoning import tools, traces

    h = int(item["hours"])
    if h <= 0:
        return None
    now = dt.datetime.fromisoformat(item["now"])
    clock = tools.render_time(now, item["tz"])
    steps = []
    if on:
        steps.append(traces.think(rng.choice(("They want the news. I need the time first, to set the window.",
                                               "A news ask: read the clock, then pick the hours.",
                                               "News, but how far back depends on the time. Check the clock."))))  # fmt: skip
    steps.append({"call": traces._call(T.BROWSER_TIME), "result": clock})
    if on:
        steps.append(traces.think(f"It's {now:%H:%M}, so the window is the last {h} hours."))
    steps.append({"call": traces._call(T.INTERNET_NEWS, hours=h), "result": None})
    t = traces.trace("news-plain", item["utterance"], steps, "", source=f"{tools.VERSION}:news-plain")
    t["thinking"] = "on" if on else "off"
    return t
