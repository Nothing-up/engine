"""The eight tools a Nothing Up ship calls, as it was taught to call them (13 November, kipling:14; Justin, of
the set: "Yes, those eight"; of the console: "Yes, do both").

A ship writes a call in Python's form between marks, `<call>calculate(37*41)<result>`, and reads its result after
`<result>` in the words its lessons used (backend/scripts/make_tool_corpus.py): a number for `calculate`, `17727 days`
for `days_between`, a definition for `define`, and the console's own summary sentence for the four live tools. This
module parses such a call, runs it (the live tools through thorp/console_tools.py, the console's), and writes its result in
that form, so what a ship reads in the console is what it read in its lessons.

A call that cannot be read, a tool not in the set, or a tool's failure comes back as a short sentence the ship reads,
never an exception: it is the ship's to answer from.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from functools import cache

from nothingup.corpus import tool_names as T
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

SET = (T.BROWSER_TIME, T.SYSTEM_INTELLIGENCE_BOARD, T.SYSTEM_COORDINATION_READ, T.SYSTEM_LIBERTY,
       T.SYSTEM_OPERATIONS_EXPEDITION, T.INTERNET_NEWS,
       T.MEMORY_WRITE, T.MEMORY_READ, T.MEMORY_FORGET,
       T.COMMS_CALL, T.COMMS_SAY, T.COMMS_HANGUP,
       T.BROWSER_BROWSE, T.BROWSER_STATUS,
       T.SYSTEM_OPERATIONS_READ, T.SYSTEM_CONTROL_READ, T.SYSTEM_AUDIT_READ,
       T.SYSTEM_INTELLIGENCE_READ, T.SYSTEM_POLICY_READ)  # fmt: skip
TEACHING = "lists/tool-teaching-v1.json"  # the definitions `define` reads, the teacher's for Ogden's 850 words
# the ninth tool (13 November; Justin agreed item 5 of the 9m chatbot list: "a look-up tool so facts live outside the
# weights"): one plain fact a topic, the teacher's, written by backend/scripts/make_chat_corpus.py. A ship whose
# spec's `tools.set` leaves it out never reaches it.
FACTS = "lists/look-up-v1.json"
_CALL = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\((.*)\)\s*$", re.S)


def parse(call: str) -> tuple[str, list[str]] | None:
    """`name(a, b)` as (name, ["a", "b"]); a dotted name keeps its dot. None when it is not a call."""
    m = _CALL.match(call or "")
    if not m:
        return None
    name, inside = m.group(1), m.group(2).strip()
    return name, [a.strip().strip("'\"") for a in inside.split(",")] if inside else []


@cache
def _definitions() -> dict[str, str]:
    p = paths.resolve(TEACHING)
    return json.loads(p.read_text(encoding="utf-8")).get("definitions") or {} if p.exists() else {}


@cache
def _facts() -> dict[str, str]:
    p = paths.resolve(FACTS)
    return {k.lower(): v for k, v in (json.loads(p.read_text(encoding="utf-8")).get("facts") or {}).items()} if p.exists() else {}


def look_up(topic: str) -> str:
    """The fact written for a topic: the topic as written (any case), else its singular or plural, else the one topic
    that holds it or that it holds."""
    t = re.sub(r"\s+", " ", (topic or "").strip().strip("'\"")).lower()
    facts = _facts()
    if not t:
        return "look_up needs a topic"
    for k in (t, t.removesuffix("s"), t + "s", t.removeprefix("the ")):
        if k in facts:
            return facts[k]
    near = [k for k in facts if len(t) > 2 and (t in k.split() or k in t.split())]
    return facts[near[0]] if len(near) == 1 else f"nothing is written about {topic.strip()}"


def _number(v) -> str:
    f = float(v)
    return str(int(f)) if f == int(f) else f"{f:.4g}"


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s.strip())


def run(call: str, now: dt.datetime | None = None) -> str:
    """The result of one call, in the words the lessons used."""
    p = parse(call)
    if p is None:
        return f"that is not a call: {call.strip()[:60]}"
    name, args = p
    if name not in SET:
        return f"there is no tool called {name}; the tools are {', '.join(SET)}"
    console_tools = _protocols.get_hook("console_tools_mod")()

    try:
        if name == T.BROWSER_TIME:
            when = now or dt.datetime.now()
            return f"{when:%Y-%m-%d %H:%M} AEST, {when:%A}"
        if name == T.SYSTEM_INTELLIGENCE_BOARD:
            r = console_tools.board_score(args[0] if args else "")
            if r.get("error"):
                return r["error"]
            pct = lambda s: re.match(r"[\d.]+", str(s)).group(0) if s and re.match(r"[\d.]+", str(s)) else "no reading"  # noqa: E731
            return f"ARC-Easy {pct(r.get('arc_easy'))}% of 2,376 questions; ARC-Challenge {pct(r.get('arc_challenge'))}% of 1,172 questions"
        if name == T.SYSTEM_COORDINATION_READ:
            if args and args[0]:
                r = console_tools.queue_status(find=args[0])
                found = r.get("where") or r.get("found") or {}
                return str(found.get("answer") or r.get("summary") or "the queue could not be read")
            return str(console_tools.queue_status().get("summary") or "the queue could not be read")
        if name == T.SYSTEM_LIBERTY:
            return str(console_tools.liberty_machine_status().get("summary") or "the Liberty Machine could not be read")
        if name == T.SYSTEM_OPERATIONS_EXPEDITION:
            return str(console_tools.expedition_status(args[0] if args else "").get("summary") or "no such expedition")
        if name == T.INTERNET_NEWS:
            # Ned Kelly's one tool (16 November): the window's news, flown by the D4 news drone and admitted by
            # the Australia-approved rule; the hours come from the call (`internet.news(8)`), the harness does the rest
            from nothingup.eval.ned_kelly.pipeline import answer

            hours = (args[0] if args else "").strip()
            out = answer(f"the last {hours} hours", run=None)
            if out.get("mcp_app", {}).get("declined"):
                return "declined: that is not a window this ship offers"
            return str(out.get("summary") or "the window's news could not be read")
        # ---- memory (24 November): the harness's record of the user ----
        if name == T.MEMORY_WRITE:
            r = console_tools.memory_write(args[0] if args else "")
            return f"stored #{r['stored']['id']} · {r['stored']['text']}" if "stored" in r else str(r.get("error") or "kept")
        if name == T.MEMORY_READ:
            r = console_tools.memory_read(args[0] if args else None)
            m = r.get("matches") or []
            return m[0]["text"] if m else "nothing remembered"
        if name == T.MEMORY_FORGET:
            r = console_tools.memory_forget(args[0] if args else None)
            return "retired" if "forgot" in r else str(r.get("error") or "nothing to forget")
        # ---- comms (24 November): the local test phone ----
        if name == T.COMMS_CALL:
            r = console_tools._drone_action("call")(goal=args[0] if args else "")
            return f"call opened, id {r['id']}" if "id" in r else str(r.get("error") or "calling")
        if name == T.COMMS_SAY:
            r = console_tools._drone_action("say")(id=args[0] if args else "", text=args[1] if len(args) > 1 else "")
            return str(r.get("person") or r.get("error") or "said")
        if name == T.COMMS_HANGUP:
            r = console_tools._drone_action("hangup")(id=args[0] if args else "")
            return "call ended" if "error" not in r else str(r["error"])
        # ---- browser (24 November): the drone ----
        if name == T.BROWSER_BROWSE:
            r = console_tools._drone_action("browse")(goal=args[0] if args else "")
            return f"the browser drone is flying, id {r['id']}" if "id" in r else str(r.get("error") or "browsing")
        if name == T.BROWSER_STATUS:
            r = console_tools._drone_action("status")(id=args[0] if args else "")
            return str(r.get("summary") or r.get("error") or "no such run")
        # ---- the five system reads (24 November): one Liberty Machine system each ----
        if name == T.SYSTEM_OPERATIONS_READ:
            return str(console_tools._system_read("S1")().get("summary") or "S1 operations")
        if name == T.SYSTEM_CONTROL_READ:
            return str(console_tools._system_read("S3")().get("summary") or "S3 control")
        if name == T.SYSTEM_AUDIT_READ:
            return str(console_tools._system_read("S3*")().get("summary") or "S3* audit")
        if name == T.SYSTEM_INTELLIGENCE_READ:
            return str(console_tools._system_read("S4")().get("summary") or "S4 intelligence")
        if name == T.SYSTEM_POLICY_READ:
            return str(console_tools._system_read("S5")().get("summary") or "S5 policy")
    except (IndexError, ValueError) as e:
        return f"bad arguments for {name}: {e}"
    except Exception as e:  # noqa: BLE001  a tool's failure is the ship's to read
        return f"{name} failed: {e.__class__.__name__}"
    return f"there is no tool called {name}"
