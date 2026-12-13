"""A general reader for the tool-call shapes small models write (25 November).

One place for the formats the comparison models and the console meet: a bare JSON object
`{"name": ..., "arguments": ...}`, the OpenAI `tool_calls[].function.name`, Hermes/Falcon
`<tool_call>{...}</tool_call>`, Llama's `parameters`, a function call `browser.js({"x": 1})`, and a
plain `tool: name` line. Old un-namespaced names are mapped to the 21 namespaced names. Returns
{"name", "arguments", "format"} or None; the caller decides how to judge the arguments.
"""

from __future__ import annotations

import json
import re

ALIASES = {
    "calculate": "browser.js", "js": "browser.js", "current_time": "browser.time", "time": "browser.time",
    "news": "internet.news", "read_page": "browser.read_page", "read-page": "browser.read_page",
    "lookup": "browser.lookup", "browse": "browser.browse", "status": "browser.status",
    "browser_task": "browser.browse", "browser_task_status": "browser.status",
    "memory_read": "memory.read", "memory_write": "memory.write", "memory_forget": "memory.forget",
    "liberty_machine_status": "system.liberty", "queue_status": "system.coordination.read",
    "expedition_status": "system.operations.expedition", "board_score": "system.intelligence.board",
    "system_status": "system.control.read", "define": "browser.lookup", "days_between": "browser.time",
    "phone_call": "comms.call", "phone_say": "comms.say", "phone_end": "comms.hangup",
}
# names that are also ordinary English words: only read them in a call or a key-value, never from a
# bare word in prose
AMBIGUOUS = re.compile(r"^(time|status|browse|lookup|news|js|define|calculate)$")


def canon(name: str) -> str:
    n = name.strip().strip('"\'').strip()
    return ALIASES.get(n.lower(), n) if n else n


def _objects(text: str) -> list[str]:
    out, depth, start, instr, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start : i + 1])
    return out


def _find(obj, depth=0):
    if depth > 4:
        return None
    if isinstance(obj, list):
        for x in obj:
            r = _find(x, depth + 1)
            if r:
                return r
        return None
    if not isinstance(obj, dict):
        return None
    for k in ("name", "tool", "function_name", "tool_name"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v, obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}, "json"
    for k in ("function", "tool_calls", "tool_call", "calls"):
        if k in obj:
            r = _find(obj[k], depth + 1)
            if r:
                return r
    return None


def parse(text: str) -> dict | None:
    if not text:
        return None
    for blob in _objects(text):
        try:
            obj = json.loads(blob)
        except (ValueError, TypeError):
            continue
        r = _find(obj)
        if r:
            name, args, fmt = r
            return {"name": canon(name), "arguments": args, "format": fmt}
    m = re.search(r"([A-Za-z][\w]*(?:\.[\w]+)+)\s*\(", text)
    if m:
        return {"name": canon(m.group(1)), "arguments": {}, "format": "call"}
    m = re.search(r"\b(calculate|current_time|queue_status|liberty_machine_status|expedition_status|board_score|"
                  r"days_between|define|browser_task|browser_task_status|phone_call|phone_say|phone_end|"
                  r"read_page|news|lookup|browse|js|time)\s*\(", text, re.I)
    if m:
        return {"name": canon(m.group(1)), "arguments": {}, "format": "call-old"}
    m = re.search(r"(?:tool|name|function|call)\s*[:=]\s*[\"']?([A-Za-z][\w.]*)", text, re.I)
    if m and not AMBIGUOUS.match(m.group(1).lower()):
        return {"name": canon(m.group(1)), "arguments": {}, "format": "key"}
    return None
