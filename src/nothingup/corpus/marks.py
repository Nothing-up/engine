"""The Ned Kelly range's one mark set (S5 policy `tool_marks`, 18 November, Justin: "lets adopt qwen 3's").

Qwen 3's dialect, because the whole field already reads it: tools declared in `<tools>…</tools>`, each call
**one object** inside its own block, results in `<tool_response>`, reasoning in `<think>` before the call.

    declaration   <tools>[{"name": "news", "description": …, "parameters": …}]</tools>
    turn          <question>what happened overnight?</question>
    call          <tool_call>{"name": "news", "arguments": {"hours": 8}}</tool_call>
    result        <tool_response>…</tool_response>
    reasoning     <think>…</think>          (optional, before the call)
    close         <answer>…</answer><end>

Parallel calls repeat the block. A JSON **list** inside a single block is accepted on read (`parse_calls`),
which is Needle's form, so a bar model can be measured on this harness without reformatting its output.

Every mark is one of the eleven a tokeniser must declare as a single piece (`MARKS`). A mark that is not one
comes out as loose pieces, which is the 300k's c8 failure: a leg that could only write a bare `news(N)`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from nothingup.corpus import tool_names as T

# Core framing, tool-calling, and reasoning control tokens (11):
MARKS: tuple[str, ...] = (
    "<bos>",
    "<eos>",
    "<question>",
    "<answer>",
    "<end>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)

# Australian 7-tier classification & ordinal rating control tokens (8):
RATING_CONTROL_TOKENS: tuple[str, ...] = (
    "<rate>",
    "<G>",
    "<PG>",
    "<M>",
    "<MA15+>",
    "<R18+>",
    "<X18+>",
    "<RC>",
)

# Full canonical Nothing Up control token set (19):
CONTROL_TOKENS: tuple[str, ...] = MARKS + RATING_CONTROL_TOKENS

TOOLS_OPEN, TOOLS_CLOSE = "<tools>", "</tools>"
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE = "<tool_response>", "</tool_response>"
QUESTION_OPEN, QUESTION_CLOSE = "<question>", "</question>"
ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
END = "<end>"

_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_LEGACY = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\((.*)\)\s*$", re.DOTALL)

# a call's name -> its arguments, in the order the handler takes them. The handlers are positional
# (tool_leg.execute reads args[0], args[1]), so a call written `name(a, b)` has no names of its own: this table
# is where they come from. Where the house publishes a schema (console_tools.SCHEMAS) the names are that schema's;
# where it does not (define, days_between, news, and the bench's search/lookup/keep) they follow the handler's
# own sense and the record book's description of the five-tool bench.
ARGS: dict[str, list[str]] = {
    T.SYSTEM_INTELLIGENCE_BOARD: ["model"],
    T.SYSTEM_COORDINATION_READ: ["find"],
    T.SYSTEM_OPERATIONS_EXPEDITION: ["find"],
    T.BROWSER_TIME: [],
    T.SYSTEM_LIBERTY: [],
    T.INTERNET_NEWS: ["hours"],
    T.INTERNET_SEARCH: ["query"],
    T.BROWSER_JS: ["code"],
    T.BROWSER_READ_PAGE: ["query"],
    T.BROWSER_LOOKUP: ["query"],  # the ship's lookup, which the chat corpus's facts now teach
    T.BROWSER_RENVOIS: ["entity", "connect_to", "hops"],
    T.BROWSER_FRESHNESS: ["source"],
    T.BROWSER_DOM_READ: ["selector"],
    T.BROWSER_DOM_WRITE: ["selector", "text"],
    T.BROWSER_DOM_PANEL: ["title", "summary"],
    T.BROWSER_GAME: ["brief"],
    T.GAME_RTS: ["mission", "difficulty", "stage_type"],
    T.GAME_ROCK_GIANT: ["level", "difficulty"],
    T.GAME_INKY: ["harbour", "mode"],
    # the new tools (24 November): memory, comms, the browser drone and the five system reads
    T.MEMORY_WRITE: ["what"],
    T.MEMORY_READ: ["what"],
    T.MEMORY_FORGET: ["what"],
    T.COMMS_CALL: ["goal"],
    T.COMMS_SAY: ["id", "text"],
    T.COMMS_HANGUP: ["id"],
    T.BROWSER_BROWSE: ["goal"],
    T.BROWSER_STATUS: ["id"],
    T.SYSTEM_OPERATIONS_READ: [],
    T.SYSTEM_CONTROL_READ: [],
    T.SYSTEM_AUDIT_READ: [],
    T.SYSTEM_INTELLIGENCE_READ: [],
    T.SYSTEM_POLICY_READ: [],
    # the record book's five-tool bench (a measurement surface, kept in its own names)
    "news": ["hours"],
    "calculate": ["expression"],
    "search": ["text"],
    "lookup": ["term"],
    "keep": ["note"],
}


def tool_call(name: str, arguments: dict[str, Any] | None = None) -> str:
    """One call in the standard's form: the JSON object between the marks, and nothing else in the block.

    The object is compact and its keys are ordered name-then-arguments, which is what the field's parsers
    (Hermes, BFCL, the chat templates) expect and what keeps the string short enough for a 362k-parameter
    hull to copy.
    """
    body = json.dumps({"name": name, "arguments": dict(arguments or {})}, ensure_ascii=False, separators=(", ", ": "))
    return f"{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}"


def tool_response(text: str) -> str:
    """What the tool answered, wrapped."""
    return f"{TOOL_RESPONSE_OPEN}{text}{TOOL_RESPONSE_CLOSE}"


def _value(raw: str):
    """A value as JSON would write it: a number where the text is one, a string otherwise."""
    t = raw.strip()
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    if re.fullmatch(r"-?\d+\.\d+", t):
        return float(t)
    return t


def from_legacy(call: str) -> dict | None:
    """A call written the old way (`news(4)`) as the standard's object, or None when its name is unknown.

    The bridge for everything written before the standard: the 610 lessons, the chat's owned calls, and a
    tokeniser that cannot spell `<tool_call>` yet."""
    m = _LEGACY.match(call or "")
    if not m:
        return None
    name, raw = m.group(1), m.group(2)
    names = ARGS.get(name)
    if names is None:
        return None
    parts = [p.strip() for p in raw.split(",")] if raw.strip() else []
    if len(parts) > len(names):
        return None
    return {"name": name, "arguments": {n: _value(p) for n, p in zip(names, parts, strict=False)}}


def to_legacy(call: dict) -> str | None:
    """A standard call back in the positional form `tool_leg` executes, or None when its name is unknown."""
    name = (call or {}).get("name")
    names = ARGS.get(name) if isinstance(name, str) else None
    if names is None:
        return None
    args = call.get("arguments") or {}
    vals = [args.get(n, "") for n in names]
    return f"{name}({', '.join(str(v) for v in vals if v != '')})" if len(names) > 1 else f"{name}({vals[0] if vals else ''})"


def parse_calls(text: str) -> list[dict]:
    """Every call in `text`, read from `<tool_call>…</tool_call>` in the standard's form.

    Accepts the Qwen object (`{"name": …, "arguments": …}`) and Needle's list of the same, so the bar model's
    raw output can be scored here. A block whose body is not JSON is skipped rather than guessed at: a call the
    parser had to invent is not a call the model made. Empty when the model wrote no block at all, which is a
    real reading (the 21m's `bfcl/calls = 0.0`).
    """
    out: list[dict] = []
    for m in _CALL.finditer(text or ""):
        body = m.group(1).strip()
        try:
            got = json.loads(body)
        except json.JSONDecodeError:
            continue
        items = got if isinstance(got, list) else [got]
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("function")
            if not isinstance(name, str) or not name:
                continue
            args = item.get("arguments", item.get("args", {}))
            if isinstance(args, str):  # some templates send the arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_": args}
            out.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    return out


def tools_block(tools: list[dict]) -> str:
    """The declarations a prompt carries: the same JSON list inside `<tools>`, compact."""
    return f"{TOOLS_OPEN}{json.dumps(tools, ensure_ascii=False, separators=(',', ':'))}{TOOLS_CLOSE}"
