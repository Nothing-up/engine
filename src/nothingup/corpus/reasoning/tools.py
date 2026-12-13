"""The 200m's five tools, named under the five-namespace ontology (24 November, decision: the tool ontology).

Justin, 19 November: "The 200m should also have all our tool calling, so it should have the news(hours) tool call,
but then 4 that target javascript in the browser". The five, named as the ontology says, and what runs them in the
browser:

    internet.news(hours)      what happened in the last N hours     the site's own news file (same origin)
    browser.js(code)          run a short JavaScript program         a Web Worker with no network, no DOM, 200 ms
    browser.lookup(query)     search the library shipped with page   a local index in the page's storage
    browser.time()            this device's date, time and zone      Date and Intl
    browser.read_page(find?)  the page the person is looking at      the page's own text, read with their leave

These five names are the trained surface: the tool-leg corpus, its held-out deck and the BFCL/task_bpb readings
retarget them (docs/specs/tool-ontology.md).

Calls and results are Qwen 3's dialect (thorp/marks.py, S5 policy `tool_marks`): `<tool_call>{"name", "arguments"}
</tool_call>` then `<tool_response>text</tool_response>`, so BFCL stays measurable and the field's parsers read us.
A result is plain text, short, in a fixed shape a small model can copy from (`render_*` below); the browser must give
back the same text byte for byte, which is what the parity test in the plan checks.

The declarations are compact JSON Schema (the field's function objects), about 190 pieces for all five, so their KV
can be computed once a session and kept.
"""

from __future__ import annotations

import datetime as dt
import json
from zoneinfo import ZoneInfo

from nothingup.corpus import tool_names as T

VERSION = "tools-v3"

DECLARATIONS: list[dict] = [
    {"name": T.INTERNET_NEWS, "description": "What happened in the last N hours.",
     "parameters": {"type": "object", "properties": {"hours": {"type": "integer", "description": "how many hours back"}},
                    "required": ["hours"]}},
    {"name": T.BROWSER_JS, "description": "Run a short JavaScript program in this browser; returns what it prints and its last"
                                  " value. Use it for sums, dates/timezones (Date, Intl.DateTimeFormat), counting and text.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "the program"}},
                    "required": ["code"]}},
    {"name": T.BROWSER_LOOKUP, "description": "Search the library kept in this browser; returns up to three short passages.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "what to look for"}},
                    "required": ["query"]}},
    {"name": T.BROWSER_FRESHNESS, "description": "Return the freshness/cutoff date stamp for Library shelves (e.g. wikipedia, australian-law, hansard).",
     "parameters": {"type": "object", "properties": {"source": {"type": "string", "description": "optional shelf/source key"}},
                    "required": []}},
    {"name": T.BROWSER_READ_PAGE, "description": "The text of the page the person is looking at, or the parts that mention"
                                         " a word.",
     "parameters": {"type": "object", "properties": {"find": {"type": "string", "description": "a word to find"}},
                    "required": []}},
]  # fmt: skip

NAMES = tuple(d["name"] for d in DECLARATIONS)

# Tools beyond the core five browser/internet declarations (Ontology v2, 29 November).
# Includes the promoted `game.*` namespace, transparent `memory.*`, live `internet.search`, `browser.dom.*`,
# VSM `system.*`, `comms.*`, and legacy compatibility aliases (`browser.game`, `browser.time`).
EXTRA: dict[str, dict] = {
    T.BROWSER_RENVOIS: {"name": T.BROWSER_RENVOIS, "description": "Look up an entity card and typed cross-references (renvois) in the local browser graph, or find shortest path and shared links between two entities.",
                        "parameters": {"type": "object", "properties": {
                            "entity": {"type": "string", "description": "primary entity or concept to look up"},
                            "connect_to": {"type": "string", "description": "optional second entity to find shared links and shortest path"},
                            "hops": {"type": "integer", "description": "graph hop depth (1 or 2, default 1)"}},
                            "required": ["entity"]}},
    T.GAME_RTS: {"name": T.GAME_RTS, "description": "Open a game of Drake's World beside the chat: a Sea Dogs"
                                                    " campaign mission, or a skirmish.",
                 "parameters": {"type": "object", "properties": {
                     "mission": {"type": "string", "description": "sea-dogs/01 to sea-dogs/12"},
                     "difficulty": {"type": "string", "description": "easy, normal or hard"},
                     "stage_type": {"type": "string", "description": "skirmish, raid_defense or treasure_hunt"}},
                     "required": []}},
    T.GAME_ROCK_GIANT: {"name": T.GAME_ROCK_GIANT, "description": "Open Rumble the Rock Giant beside the chat.",
                        "parameters": {"type": "object", "properties": {
                            "level": {"type": "string", "description": "level or arena name"},
                            "difficulty": {"type": "string", "description": "easy, normal or hard"}},
                            "required": []}},
    T.GAME_INKY: {"name": T.GAME_INKY, "description": "Open Inky / Harbour beside the chat.",
                  "parameters": {"type": "object", "properties": {
                      "harbour": {"type": "string", "description": "harbour or chapter name"},
                      "mode": {"type": "string", "description": "story, sandbox or puzzle"}},
                      "required": []}},
    # Legacy compatibility aliases (earlier 7m/50m specs & evals)
    T.BROWSER_GAME: {"name": T.BROWSER_GAME, "description": "Open a game of Drake's World beside the chat: a Sea Dogs"
                                                            " campaign mission, or a skirmish.",
                     "parameters": {"type": "object", "properties": {
                         "mission": {"type": "string", "description": "sea-dogs/01 to sea-dogs/12"},
                         "difficulty": {"type": "string", "description": "easy, normal or hard"},
                         "stage_type": {"type": "string", "description": "skirmish, raid_defense or treasure_hunt"}},
                         "required": []}},
    T.BROWSER_TIME: {"name": T.BROWSER_TIME, "description": "Legacy clock alias (retired into browser.js).",
                     "parameters": {"type": "object", "properties": {}, "required": []}},
    # Full Ontology v2 faculty declarations for `check_call()` validation
    T.INTERNET_SEARCH: {"name": T.INTERNET_SEARCH, "description": "Search the live web for recent items on one query.",
                        "parameters": {"type": "object", "properties": {
                            "query": {"type": "string", "description": "what to search for"},
                            "num_results": {"type": "integer", "description": "how many hits (default 6)"}},
                            "required": ["query"]}},
    T.BROWSER_DOM_READ: {"name": T.BROWSER_DOM_READ, "description": "List the movable cards and DOM elements on the current page.",
                         "parameters": {"type": "object", "properties": {}, "required": []}},
    T.BROWSER_DOM_WRITE: {"name": T.BROWSER_DOM_WRITE, "description": "Rearrange, hide, show, highlight, or reset cards on the current page.",
                          "parameters": {"type": "object", "properties": {
                              "highlight": {"type": "string", "description": "card id to highlight"},
                              "reset": {"type": "boolean", "description": "restore original card order"}},
                              "required": []}},
    T.BROWSER_DOM_PANEL: {"name": T.BROWSER_DOM_PANEL, "description": "Show a supplement panel beside the page.",
                          "parameters": {"type": "object", "properties": {
                              "title": {"type": "string", "description": "short heading"},
                              "body": {"type": "string", "description": "the summary"}},
                              "required": ["body"]}},
    T.MEMORY_READ: {"name": T.MEMORY_READ, "description": "Read active memories or LMS slots for the caller.",
                    "parameters": {"type": "object", "properties": {
                        "what": {"type": "string", "description": "query words"},
                        "slot": {"type": "string", "description": "optional transparent slot name"},
                        "kind": {"type": "string", "description": "optional category"}},
                        "required": []}},
    T.MEMORY_WRITE: {"name": T.MEMORY_WRITE, "description": "Store a transparent memory or LMS slot entry.",
                     "parameters": {"type": "object", "properties": {
                         "what": {"type": "string", "description": "fact, preference, project or LMS note"},
                         "slot": {"type": "string", "description": "transparent slot name"},
                         "kind": {"type": "string", "description": "category"},
                         "about": {"type": "string", "description": "topic tag"}},
                         "required": ["what"]}},
    T.MEMORY_FORGET: {"name": T.MEMORY_FORGET, "description": "Retire an active memory entry.",
                      "parameters": {"type": "object", "properties": {
                          "what": {"type": "string", "description": "memory words to retire"},
                          "id": {"type": "integer", "description": "memory row id"}},
                          "required": []}},
    T.SYSTEM_LIBERTY: {"name": T.SYSTEM_LIBERTY, "description": "Read the whole Liberty Machine summary (S1-S5).",
                       "parameters": {"type": "object", "properties": {}, "required": []}},
    T.SYSTEM_OPERATIONS_READ: {"name": T.SYSTEM_OPERATIONS_READ, "description": "Read S1 operations status.",
                               "parameters": {"type": "object", "properties": {}, "required": []}},
    T.SYSTEM_COORDINATION_READ: {"name": T.SYSTEM_COORDINATION_READ, "description": "Read S2 coordination queue and lanes.",
                                 "parameters": {"type": "object", "properties": {}, "required": []}},
    T.SYSTEM_CONTROL_READ: {"name": T.SYSTEM_CONTROL_READ, "description": "Read S3 control gate and budget.",
                            "parameters": {"type": "object", "properties": {}, "required": []}},
    T.SYSTEM_AUDIT_READ: {"name": T.SYSTEM_AUDIT_READ, "description": "Read S3* independent audit.",
                          "parameters": {"type": "object", "properties": {}, "required": []}},
    T.SYSTEM_INTELLIGENCE_READ: {"name": T.SYSTEM_INTELLIGENCE_READ, "description": "Read S4 intelligence and outside readings.",
                                 "parameters": {"type": "object", "properties": {}, "required": []}},
    T.SYSTEM_INTELLIGENCE_BOARD: {"name": T.SYSTEM_INTELLIGENCE_BOARD, "description": "Read S4 leaderboard scores.",
                                  "parameters": {"type": "object", "properties": {"model": {"type": "string"}}, "required": []}},
    T.SYSTEM_POLICY_READ: {"name": T.SYSTEM_POLICY_READ, "description": "Read S5 policy and charter terms.",
                           "parameters": {"type": "object", "properties": {}, "required": []}},
    T.COMMS_CALL: {"name": T.COMMS_CALL, "description": "Place a phone call on the local test line.",
                   "parameters": {"type": "object", "properties": {"goal": {"type": "string"}}, "required": ["goal"]}},
    T.COMMS_SAY: {"name": T.COMMS_SAY, "description": "Speak on an active call.",
                  "parameters": {"type": "object", "properties": {"id": {"type": "string"}, "text": {"type": "string"}}, "required": ["id", "text"]}},
    T.COMMS_HANGUP: {"name": T.COMMS_HANGUP, "description": "End an active call.",
                     "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
}  # fmt: skip


def declarations_for(extra: tuple[str, ...] | list[str] = ()) -> list[dict]:
    """The five, then each of `extra` that is known, in the order given."""
    return DECLARATIONS + [EXTRA[n] for n in extra if n in EXTRA]

# the budgets the runtime enforces (the plan's "Budgets"); the corpus never writes a trace that breaks one
MAX_CALLS = 4  # calls in one turn; at the fifth the runtime closes the turn and asks for the answer
LOOKUP_K = 3  # passages a lookup returns
PASSAGE_CHARS = 280  # each passage, cut at a word
PAGE_CHARS = 1200  # what read_page returns


def tools_block(extra: tuple[str, ...] | list[str] = ()) -> str:
    """`<tools>[…]</tools>`: the declarations as the prompt carries them (thorp.marks.tools_block), with `extra`."""
    from nothingup.corpus import marks

    return marks.tools_block(declarations_for(extra))


def check_call(call: dict, extra: tuple[str, ...] | list[str] = ()) -> list[str]:
    """What is wrong with a call against the declarations (empty when it is well formed)."""
    name, args = call.get("name"), call.get("arguments")
    decl = next((d for d in declarations_for(extra) if d["name"] == name), None)
    if decl is None:
        return [f"no tool named {name!r}"]
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    props, req = decl["parameters"]["properties"], decl["parameters"]["required"]
    errs = [f"missing {r}" for r in req if r not in args]
    errs += [f"unknown argument {k}" for k in args if k not in props]
    for k, v in args.items():
        want = props.get(k, {}).get("type")
        if want == "integer" and not (isinstance(v, int) and not isinstance(v, bool)):
            errs.append(f"{k} must be an integer")
        if want == "string" and not isinstance(v, str):
            errs.append(f"{k} must be a string")
    return errs


def cut(text: str, n: int) -> str:
    """At most n characters, ended at a word, with an ellipsis when cut."""
    t = " ".join(text.split())
    if len(t) <= n:
        return t
    return t[: t.rfind(" ", 0, n)].rstrip(",;:") + " …"


def render_lookup(hits: list[tuple[str, str]], query: str) -> str:
    """Passages as the model reads them: `[1] Title: text`, a line each; a plain line when nothing matched."""
    if not hits:
        return f'no passage found for "{query}"'
    return "\n".join(f"[{i}] {t}: {cut(p, PASSAGE_CHARS)}" for i, (t, p) in enumerate(hits[:LOOKUP_K], 1))


def render_time(now: dt.datetime, zone: str) -> str:
    """`Wednesday 19 November 2026, 14:05, Australia/Sydney (UTC+11:00)`: what the browser's Intl gives, fixed."""
    t = now.astimezone(ZoneInfo(zone))
    off = t.strftime("%z")
    return f"{t.strftime('%A')} {t.day} {t.strftime('%B %Y, %H:%M')}, {zone} (UTC{off[:3]}:{off[3:]})"


def render_freshness(shelves: dict[str, str], source: str | None = None) -> str:
    """`wikipedia: 2026-11-01`: freshness cutoff stamp for one shelf or all Library shelves."""
    if source:
        key = source.strip().lower()
        if key in shelves:
            return f"{key}: {shelves[key]}"
        return f'no freshness record for "{source}"'
    if not shelves:
        return "no freshness manifest loaded"
    return "\n".join(f"{k}: {v}" for k, v in sorted(shelves.items()))


def render_game(summary: str) -> str:
    """`opened beside the chat: Sea Dogs campaign · mission 3 of 12 (hard)`: what a browser.game call hands back."""
    return f"opened beside the chat: {summary}"


def render_page(title: str, text: str, find: str | None = None) -> str:
    """The page, or the paragraphs that mention `find`, cut to PAGE_CHARS; a plain line when nothing mentions it."""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    if find:
        paras = [p for p in paras if find.lower() in p.lower()]
        if not paras:
            return f'the page "{title}" does not mention "{find}"'
    return f"{title}\n" + cut(" ".join(paras), PAGE_CHARS - len(title) - 1)


def call_json(name: str, arguments: dict) -> str:
    """The call's body exactly as `marks.tool_call` writes it (kept here so a trace's JSON is one form)."""
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(", ", ": "))
