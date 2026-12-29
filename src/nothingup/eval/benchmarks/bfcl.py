"""The Berkeley Function-Calling Leaderboard's single-turn splits (14 November, Justin: "what's the canonical tool calling
test we should be using?", then "Yes, build them"): the test the field quotes for tool calling, read on the part of it
a ship under 1B can be asked fairly.

BFCL gives a model one or more functions, each described (name, what it does, its parameters and their types), and a
request; the model writes the call. Its current version adds multi-turn, web-search and memory splits; below 1B nearly
everything fails those, so they are left out and only the single-turn, non-live splits are read, with `live_simple`
(real users' requests, one function) beside them:

    simple_python      400   one function offered, one call wanted
    multiple           200   two to four offered, one call to the right one
    parallel           200   one offered, several calls wanted in one turn
    parallel_multiple  200   several offered, several calls
    irrelevance        240   no offered function fits: the right move is no call
    live_simple        258   one function, users' own wording

Shishir G. Patil et al., the Gorilla project (github.com/ShishirPatil/gorilla, berkeley-function-call-leaderboard),
Apache-2.0. The files are pinned to commit 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8 (read 14 November 2026) and
fetched once into ``data/bfcl/<commit>`` (NOTHINGUP_BFCL overrides the root); they are data, read with plain json, never run.

**This is a reimplementation, not the official scorer.** The check follows the spirit of BFCL's AST checker: the
function's name; every required parameter given; no parameter the function does not have; each value among the
item's possible answers (strings compared lowercased with spaces and ``,./-_*^`` removed, an int accepted for a float,
lists element by element, a parameter whose possible answers include ``""`` may be left out). Parallel splits want the
right set of calls in any order, each matched once. A reading here is a single-turn subset, read our own way, and
must not be set beside the official overall score.

How a ship is asked, since none of ours writes JSON: the offered functions are written as compact plain text
(``name(param: type, other?: type) - first sentence of the description``, ``?`` marking an optional parameter) above
the request, in the ship's own marked turn (thorp/turns.py). Its call is read from what it writes after ``<call>`` (or
after its thinking, ``turns.after_thought``) with Python's own parser (``ast.parse``, never ``eval``), positional or
keyword. For the parallel splits, each call it writes is answered ``<result>done`` and it is let go on, up to one call
more than the item wants. Only the user's words are rendered (a live item's system message is left out). An item whose
prompt and answer room do not fit the window is skipped and counted, never scored wrong.
"""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import common
from nothingup.kernel import paths
from nothingup.kernel.errors import NotFound

COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BASE_URL = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data"
SPLITS = ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple")
PARALLEL = ("parallel", "parallel_multiple")
NO_CALL = ("irrelevance",)
DESC_CHARS = 100


def root() -> Path:
    """Where the BFCL files live (``data/bfcl/<commit>`` by default, NOTHINGUP_BFCL overrides it)."""
    return Path(os.environ.get("NOTHINGUP_BFCL") or paths.resolve(f"data/bfcl/{COMMIT}"))


def ensure(base: Path | None = None) -> Path:
    """The six splits and their possible answers, downloaded once (about 1.6 MB) at the pinned commit."""
    base = Path(base) if base else root()
    want = [f"BFCL_v4_{s}.json" for s in SPLITS]
    want += [f"possible_answer/BFCL_v4_{s}.json" for s in SPLITS if s not in NO_CALL]
    for rel in want:
        common.fetch_url_file(f"{BASE_URL}/{rel}", rel, timeout=60.0, cache_root=base)
    return base


def _jsonl(p: Path) -> list[dict]:
    return common.read_jsonl(p)


def load(split: str, base: Path | None = None) -> list[dict]:
    """A split's items, each with its possible answers (`answers`, empty for irrelevance)."""
    if split not in SPLITS:
        raise NotFound(f"unknown BFCL split {split!r}: one of {SPLITS}")
    base = Path(base) if base else root()
    items = _jsonl(base / f"BFCL_v4_{split}.json")
    if split in NO_CALL:
        for it in items:
            it["answers"] = []
        return items
    truth = {a["id"]: a["ground_truth"] for a in _jsonl(base / "possible_answer" / f"BFCL_v4_{split}.json")}
    for it in items:
        it["answers"] = truth.get(it["id"], [])
    return items


# ---- how an item is put to a ship


def _first_sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    cut = re.split(r"(?<=[.!?])\s", s, maxsplit=1)[0]
    return cut if len(cut) <= DESC_CHARS else cut[: DESC_CHARS - 3].rstrip() + "..."


def signature(fn: dict) -> str:
    """One offered function as plain text: ``name(param: type, other?: type) - what it does``."""
    params = (fn.get("parameters") or {}).get("properties") or {}
    required = set((fn.get("parameters") or {}).get("required") or [])
    parts = [f"{k}{'' if k in required else '?'}: {(v or {}).get('type', 'any')}" for k, v in params.items()]
    return f"{fn['name']}({', '.join(parts)}) - {_first_sentence(fn.get('description', ''))}"


def request(item: dict) -> str:
    """The user's words: every user message of the item's single turn, in order."""
    turn = (item.get("question") or [[]])[0]
    return "\n".join(m.get("content", "") for m in turn if m.get("role") == "user").strip()


def rendered(item: dict) -> str:
    """The question as the ship is asked it: the offered functions, then the request."""
    tools = "\n".join(signature(f) for f in item.get("function") or [])
    return f"Tools:\n{tools}\n\n{request(item)}"


# ---- reading a call


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _name(node.value)
        return f"{head}.{node.attr}" if head else None
    return None


_UNREADABLE = object()


def _value(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return _UNREADABLE


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)
_LFM_TOOL_CALL_RE = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.DOTALL)
_FG_CALL_START_RE = re.compile(r"<start_function_call>\s*call:([A-Za-z0-9_.\-/]+)\s*\{", re.DOTALL)


def _fg_skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    return i


def _fg_parse_escape_str(s: str, i: int) -> tuple[str, int]:
    """Parse FunctionGemma `<escape>...<escape>` string literal starting at `i`."""
    tag = "<escape>"
    i += len(tag)
    end = s.find(tag, i)
    if end == -1:
        return s[i:], len(s)
    return s[i:end], end + len(tag)


def _fg_parse_value(s: str, i: int) -> tuple[Any, int]:
    i = _fg_skip_ws(s, i)
    n = len(s)
    if i >= n:
        return "", i
    if s.startswith("<escape>", i):
        return _fg_parse_escape_str(s, i)
    ch = s[i]
    if ch == "{":
        return _fg_parse_object(s, i)
    if ch == "[":
        i += 1
        out: list[Any] = []
        while i < n:
            i = _fg_skip_ws(s, i)
            if i < n and s[i] == "]":
                return out, i + 1
            val, i = _fg_parse_value(s, i)
            out.append(val)
            i = _fg_skip_ws(s, i)
            if i < n and s[i] == ",":
                i += 1
            elif i < n and s[i] == "]":
                return out, i + 1
            else:
                break
        return out, i
    if ch == '"':
        try:
            val, end = json.JSONDecoder().raw_decode(s, i)
            return val, end
        except ValueError:
            pass
    # Scalar literal (number, bool, null, or unescaped token up to `,`, `}`, `]`, or `<end_function_call>`)
    start = i
    while i < n and s[i] not in ",}]" and not s.startswith("<end_function_call>", i):
        i += 1
    raw = s[start:i].strip()
    low = raw.lower()
    if low == "true":
        return True, i
    if low == "false":
        return False, i
    if low in ("null", "none"):
        return None, i
    try:
        return int(raw), i
    except ValueError:
        pass
    try:
        return float(raw), i
    except ValueError:
        return raw, i


def _fg_parse_object(s: str, i: int) -> tuple[dict[str, Any], int]:
    """Parse a FunctionGemma `{key:val,...}` object starting at `{`."""
    n = len(s)
    if i >= n or s[i] != "{":
        return {}, i
    i += 1
    obj: dict[str, Any] = {}
    while i < n:
        i = _fg_skip_ws(s, i)
        if i >= n or s[i] == "}":
            return obj, min(n, i + 1)
        if s.startswith("<end_function_call>", i):
            return obj, i
        if s.startswith("<escape>", i):
            key, i = _fg_parse_escape_str(s, i)
        elif s[i] == '"':
            try:
                key, i = json.JSONDecoder().raw_decode(s, i)
                key = str(key)
            except ValueError:
                break
        else:
            kstart = i
            while i < n and s[i] not in ":,}":
                i += 1
            key = s[kstart:i].strip()
        i = _fg_skip_ws(s, i)
        if i >= n or s[i] != ":":
            break
        i += 1
        val, i = _fg_parse_value(s, i)
        if key:
            obj[key] = val
        i = _fg_skip_ws(s, i)
        if i < n and s[i] == ",":
            i += 1
        elif i < n and s[i] == "}":
            return obj, i + 1
        else:
            break
    return obj, i


def _extract_functiongemma_calls(text: str, *, strip_namespace: bool = False) -> list[dict[str, Any]]:
    """Extract FunctionGemma native `<start_function_call>call:name{k:<escape>v<escape>}<end_function_call>` blocks."""
    calls: list[dict[str, Any]] = []
    pos = 0
    while True:
        m = _FG_CALL_START_RE.search(text, pos)
        if not m:
            break
        raw_name = m.group(1).strip()
        brace_idx = m.end() - 1
        args, end_idx = _fg_parse_object(text, brace_idx)
        cname = raw_name.split(".")[-1] if strip_namespace else raw_name
        if cname:
            calls.append({"name": cname, "arguments": args})
        pos = max(end_idx, m.end())
    return calls


def _parse_python_call_expr(
    node: ast.AST,
    functions: list[dict] | None,
    *,
    strip_namespace: bool,
    strict_literals: bool,
    pos_prefix: str,
) -> list[dict[str, Any]]:
    """Convert an AST `Call` or `List`/`Tuple` of `Call` nodes into canonical call dicts."""
    if isinstance(node, (ast.List, ast.Tuple)):
        calls: list[dict[str, Any]] = []
        for elt in node.elts:
            calls.extend(
                _parse_python_call_expr(
                    elt,
                    functions,
                    strip_namespace=strip_namespace,
                    strict_literals=strict_literals,
                    pos_prefix=pos_prefix,
                )
            )
        return calls
    if not isinstance(node, ast.Call):
        return []
    raw_name = _name(node.func)
    if not raw_name:
        return []
    fn_name = raw_name.split(".")[-1] if strip_namespace else raw_name
    order: list[str] = []
    for f in functions or []:
        fname = f.get("name")
        if fname == raw_name or (strip_namespace and isinstance(fname, str) and fname.split(".")[-1] == fn_name):
            order = list(((f.get("parameters") or {}).get("properties") or {}).keys())
            break
    args: dict[str, Any] = {}
    for i, a in enumerate(node.args):
        val = _value(a)
        if strict_literals and val is _UNREADABLE:
            return []
        args[order[i] if i < len(order) else f"{pos_prefix}{i}"] = val
    for kw in node.keywords:
        if kw.arg is None:
            return []
        val = _value(kw.value)
        if strict_literals and val is _UNREADABLE:
            return []
        args[kw.arg] = val
    return [{"name": fn_name, "arguments": args}]


def _normalize_json_call(obj: Any, *, strip_namespace: bool = False) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("function")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except (ValueError, TypeError):
            return None
    if not isinstance(raw_args, dict):
        return None
    clean_name = name.strip().split(".")[-1] if strip_namespace else name.strip()
    return {"name": clean_name, "arguments": dict(raw_args)}


def _extract_json_calls_from_text(text: str, *, strip_namespace: bool = False) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        next_brace = text.find("{", pos)
        next_bracket = text.find("[", pos)
        candidates = [i for i in (next_brace, next_bracket) if i != -1]
        if not candidates:
            break
        start = min(candidates)
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            norm = _normalize_json_call(obj, strip_namespace=strip_namespace)
            if norm is not None:
                calls.append(norm)
        elif isinstance(obj, list):
            for el in obj:
                norm = _normalize_json_call(el, strip_namespace=strip_namespace)
                if norm is not None:
                    calls.append(norm)
        pos = max(end, start + 1)
    return calls


def _parse_python_call_line(
    call_str: str,
    functions: list[dict] | None = None,
    *,
    strip_namespace: bool = False,
    strict_literals: bool = True,
    pos_prefix: str = "_pos_",
) -> dict[str, Any] | None:
    try:
        tree = ast.parse(call_str.strip(), mode="eval")
    except SyntaxError:
        return None
    call = tree.body
    if not isinstance(call, ast.Call):
        return None
    raw_name = _name(call.func)
    if not raw_name:
        return None
    fn_name = raw_name.split(".")[-1] if strip_namespace else raw_name
    order: list[str] = []
    for f in functions or []:
        fname = f.get("name")
        if fname == raw_name or (strip_namespace and isinstance(fname, str) and fname.split(".")[-1] == fn_name):
            order = list(((f.get("parameters") or {}).get("properties") or {}).keys())
            break
    args: dict[str, Any] = {}
    for i, a in enumerate(call.args):
        val = _value(a)
        if strict_literals and val is _UNREADABLE:
            return None
        args[order[i] if i < len(order) else f"{pos_prefix}{i}"] = val
    for kw in call.keywords:
        if kw.arg is None:  # **kwargs: not a call BFCL would read
            return None
        val = _value(kw.value)
        if strict_literals and val is _UNREADABLE:
            return None
        args[kw.arg] = val
    return {"name": fn_name, "arguments": args}


def extract_calls(
    text: str,
    functions: list[dict] | None = None,
    *,
    strip_namespace: bool = False,
    strict_literals: bool = True,
    pos_prefix: str = "_pos_",
) -> list[dict[str, Any]]:
    """Canonical tool-call extractor shared by `bfcl` and `bfcl_v4`.

    Checks in order:
    1. Strip reasoning prefix up to and including `</think>`.
    2. Tagged `<tool_call>…</tool_call>` blocks via `corpus/marks.py`.
    3. Markdown fenced JSON (```` ```json ... ``` ````) and raw/embedded JSON objects or arrays
       using `json.JSONDecoder().raw_decode` (handles nested braces cleanly without regex greed).
    4. Python AST call lines (`func(a=1, b='x')`) via safe `ast.parse(..., mode="eval")` (never `eval`).
    """
    from nothingup.corpus import marks

    s = (text or "").strip()
    if not s:
        return []
    for close_tag in ("</think>", "</thinking>"):
        if close_tag in s:
            s = s.split(close_tag, 1)[1].strip()
    if not s:
        return []

    got = marks.parse_calls(s)
    if got:
        out: list[dict[str, Any]] = []
        for c in got:
            cname = str(c["name"]).split(".")[-1] if strip_namespace else str(c["name"])
            out.append({"name": cname, "arguments": dict(c.get("arguments") or {})})
        return out

    # Liquid AI / LFM native `<|tool_call_start|>[fn(a=1)]<|tool_call_end|>` blocks
    lfm_calls: list[dict[str, Any]] = []
    for match in _LFM_TOOL_CALL_RE.finditer(s):
        body = match.group(1).strip()
        if not body:
            continue
        j_calls = _extract_json_calls_from_text(body, strip_namespace=strip_namespace)
        if j_calls:
            lfm_calls.extend(j_calls)
            continue
        try:
            tree = ast.parse(body, mode="eval")
        except SyntaxError:
            continue
        lfm_calls.extend(
            _parse_python_call_expr(
                tree.body,
                functions,
                strip_namespace=strip_namespace,
                strict_literals=strict_literals,
                pos_prefix=pos_prefix,
            )
        )
    if lfm_calls:
        return lfm_calls

    # Google FunctionGemma native `<start_function_call>call:fn{k:<escape>v<escape>}<end_function_call>` blocks
    if "<start_function_call>" in s:
        fg_calls = _extract_functiongemma_calls(s, strip_namespace=strip_namespace)
        if fg_calls:
            return fg_calls

    # Markdown fenced JSON blocks take priority over scanning surrounding prose
    fenced_calls: list[dict[str, Any]] = []
    for match in _FENCE_RE.finditer(s):
        body = match.group(1).strip()
        if body.startswith(("{", "[")):
            fenced_calls.extend(_extract_json_calls_from_text(body, strip_namespace=strip_namespace))
    if fenced_calls:
        return fenced_calls

    # Raw or prose-embedded JSON objects / arrays
    if "{" in s or "[" in s:
        json_calls = _extract_json_calls_from_text(s, strip_namespace=strip_namespace)
        if json_calls:
            return json_calls

    # Python AST call lines (single-line, multi-line, or `[fn1(...), fn2(...)]`)
    py_calls: list[dict[str, Any]] = []
    for line in s.splitlines():
        cand = line.strip().strip("`")
        if not cand or "(" not in cand or not cand.endswith((")", "]")):
            continue
        if cand.startswith("[") and cand.endswith("]"):
            try:
                tree = ast.parse(cand, mode="eval")
            except SyntaxError:
                continue
            py_calls.extend(
                _parse_python_call_expr(
                    tree.body,
                    functions,
                    strip_namespace=strip_namespace,
                    strict_literals=strict_literals,
                    pos_prefix=pos_prefix,
                )
            )
            continue
        parsed = _parse_python_call_line(
            cand,
            functions,
            strip_namespace=strip_namespace,
            strict_literals=strict_literals,
            pos_prefix=pos_prefix,
        )
        if parsed is not None:
            py_calls.append(parsed)
    return py_calls


def parse_call(text: str, functions: list[dict] | None = None) -> dict | None:
    """A written call as {"name", "args"} (positional arguments named in the function's parameter order when the
    function is known), or None when it is not a call this reads. Never evaluated."""
    calls = extract_calls(
        text,
        functions,
        strip_namespace=False,
        strict_literals=False,
        pos_prefix="_",
    )
    if not calls:
        return None
    first = calls[0]
    return {"name": first["name"], "args": dict(first.get("arguments") or {})}


# ---- the check


def _norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        # Preserve sign and decimal point for numeric strings so "-5" != "5", "1.5" != "15", and "-5" == -5.
        cleaned_num = s.replace(",", "")
        try:
            return float(cleaned_num)
        except ValueError:
            pass
        return re.sub(r"[ ,/*^_]", "", s)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _same(got, want) -> bool:
    if isinstance(want, dict) and isinstance(got, dict):
        # a nested dict's possible answers are themselves lists of options a key
        if set(got) - set(want):
            return False
        for k, opts in want.items():
            opts = opts if isinstance(opts, list) else [opts]
            if k not in got:
                if "" not in opts:
                    return False
                continue
            if not any(_same(got[k], o) for o in opts):
                return False
        return True
    if isinstance(got, bool) != isinstance(want, bool):
        return False
    ng, nw = _norm(got), _norm(want)
    if isinstance(ng, bool) != isinstance(nw, bool):
        return False
    if isinstance(ng, list) and isinstance(nw, list):
        return len(ng) == len(nw) and all(_same(a, b) for a, b in zip(got, want, strict=True))
    return ng == nw


def check(call: dict, want: dict, functions: list[dict]) -> tuple[bool, str]:
    """One call against one possible answer ({name: {param: [allowed values]}}): (right, why not)."""
    (wname, wargs), = want.items()
    if call["name"] != wname and call["name"].replace(".", "_") != wname.replace(".", "_"):
        return False, f"name {call['name']} for {wname}"
    fn = next((f for f in functions if f.get("name") == wname), {})
    props = ((fn.get("parameters") or {}).get("properties") or {}).keys()
    required = (fn.get("parameters") or {}).get("required") or []
    for k in call["args"]:
        if k not in props:
            return False, f"no parameter {k}"
    for k in required:
        if k not in call["args"]:
            return False, f"missing {k}"
    for k, v in call["args"].items():
        if v is _UNREADABLE:
            return False, f"{k} is not a plain value"
        opts = wargs.get(k)
        if opts is None:
            return False, f"{k} is not in the answer"
        if not any(o != "" and _same(v, o) for o in opts):
            return False, f"{k}={v!r}"
    for k, opts in wargs.items():
        if k not in call["args"] and "" not in opts:
            return False, f"missing {k}"
    return True, ""


def score(split: str, calls: list[dict], item: dict) -> tuple[bool, str]:
    """An item's verdict from the calls a ship wrote (parsed; a written call that could not be read is None)."""
    functions = item.get("function") or []
    wanted = item.get("answers") or []
    if split in NO_CALL:
        return (not calls), ("" if not calls else "called when nothing fits")
    if not calls:
        return False, "no call"
    if any(c is None for c in calls):
        return False, "a call that does not parse"
    if split not in PARALLEL:
        return check(calls[0], wanted[0], functions) if len(calls) == 1 else (False, f"{len(calls)} calls for 1")
    if len(calls) != len(wanted):
        return False, f"{len(calls)} calls for {len(wanted)}"
    used: set[int] = set()
    for c in calls:  # each call matched to a distinct possible answer
        hit = next((i for i, w in enumerate(wanted) if i not in used and check(c, w, functions)[0]), None)
        if hit is None:
            return False, f"no match for {c['name']}"
        used.add(hit)
    return True, ""
