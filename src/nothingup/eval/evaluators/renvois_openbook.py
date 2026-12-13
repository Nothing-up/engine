"""Open-book Renvois evaluator for ARC & MMLU (paired closed-book vs. tool-augmented).

Measures the exact lift (`renvois_lift = open_book_acc - closed_book_acc`) a small model gains when
given access to `browser.lookup` (local Wikipedia / Library passages with Diderot *renvois*
cross-references) and `browser.js` (V8 deterministic computation) for up to `max_hops` tool calls.

Supports both AI2 ARC (Easy / Challenge) and MMLU items through a single `OpenBookItem` schema.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from nothingup.corpus import tool_names as T


@dataclass(frozen=True, slots=True)
class OpenBookItem:
    """One multiple-choice ARC or MMLU question."""

    id: str
    benchmark: str  # "arc_easy" | "arc_challenge" | "mmlu"
    subject: str
    question: str
    choices: tuple[str, ...]
    gold_idx: int


@dataclass(frozen=True, slots=True)
class Passage:
    """One retrieved passage with optional Diderot *renvois* (cross-reference titles)."""

    title: str
    text: str
    renvois: tuple[str, ...] = ()


class RenvoisIndex(Protocol):
    """Pluggable local Wikipedia / Library retrieval index with cross-references."""

    def lookup(self, query: str, k: int = 3) -> list[Passage]: ...


class InMemoryRenvoisIndex:
    """Simple keyword-overlap index with *renvois* links for tests and lightweight local shelves."""

    def __init__(self, passages: list[Passage]):
        self._passages = list(passages)

    def lookup(self, query: str, k: int = 3) -> list[Passage]:
        terms = {w.lower() for w in re.findall(r"[a-zA-Z0-9]+", query) if len(w) > 2}
        if not terms:
            return self._passages[:k]
        scored: list[tuple[int, Passage]] = []
        for p in self._passages:
            hay = f"{p.title} {p.text} {' '.join(p.renvois)}".lower()
            score = sum(1 for t in terms if t in hay)
            if score > 0:
                scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:k]]


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_LETTER_RE = re.compile(r"\b([A-D])\b")


def format_mc_prompt(item: OpenBookItem, *, open_book: bool) -> str:
    """Render a multiple-choice item for closed-book or open-book *renvois* evaluation."""
    letters = "ABCD"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item.choices[:4]))
    if not open_book:
        return f"Question: {item.question}\n{opts}\nAnswer with the letter (A, B, C, or D):"
    return (
        f"You may use `{T.BROWSER_LOOKUP}` (local encyclopaedia with renvois cross-references) "
        f"or `{T.BROWSER_JS}` (JavaScript) before answering.\n"
        f"Question: {item.question}\n{opts}\n"
        f"Answer with the letter (A, B, C, or D):"
    )


def format_passages(passages: list[Passage]) -> str:
    """Render retrieved passages and their *renvois* links into a compact `<tool_response>` body."""
    if not passages:
        return "No matching passages found."
    blocks: list[str] = []
    for p in passages:
        line = f"[{p.title}] {p.text}"
        if p.renvois:
            line += f" (See also / renvois: {', '.join(p.renvois)})"
        blocks.append(line)
    return "\n".join(blocks)


def parse_tool_call(text: str) -> dict | None:
    """Extract the first `<tool_call>{...}</tool_call>` JSON object from model output, if any."""
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def extract_choice(text: str, choices: tuple[str, ...]) -> int | None:
    """Parse a model's final answer into a 0-based choice index."""
    cleaned = _TOOL_CALL_RE.sub("", text or "").strip()
    if not cleaned:
        return None
    m = _LETTER_RE.search(cleaned)
    if m:
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < len(choices):
            return idx
    low = cleaned.lower()
    for i, c in enumerate(choices):
        if c.lower() in low:
            return i
    return None


@dataclass
class _EvalCounters:
    n: int = 0
    closed_right: int = 0
    open_right: int = 0
    tool_calls: int = 0
    lookup_calls: int = 0
    js_calls: int = 0
    invalid_calls: int = 0
    receipts: list[dict] = field(default_factory=list)


def evaluate_openbook(
    items: list[OpenBookItem],
    generate_fn: Callable[[str], str],
    *,
    index: RenvoisIndex,
    js_runner: Callable[[str], str] | None = None,
    max_hops: int = 2,
) -> dict:
    """Run paired closed-book vs. open-book *renvois* evaluation over `items`.

    `generate_fn(prompt) -> str` is called once per item for closed-book, and up to `max_hops + 1`
    times for open-book (appending `<tool_response>...</tool_response>` after each tool call).
    """
    c = _EvalCounters()
    for item in items:
        c.n += 1

        # 1. Closed-book baseline
        cb_prompt = format_mc_prompt(item, open_book=False)
        cb_out = generate_fn(cb_prompt)
        cb_pred = extract_choice(cb_out, item.choices)
        cb_ok = cb_pred == item.gold_idx
        if cb_ok:
            c.closed_right += 1

        # 2. Open-book with renvois + browser.js
        ob_prompt = format_mc_prompt(item, open_book=True)
        hops_used: list[dict] = []
        ob_out = ""
        for _ in range(max_hops + 1):
            ob_out = generate_fn(ob_prompt)
            call = parse_tool_call(ob_out)
            if call is None or len(hops_used) >= max_hops:
                break
            name = call.get("name")
            args = call.get("arguments") or {}
            c.tool_calls += 1
            if name == T.BROWSER_LOOKUP and isinstance(args.get("query"), str):
                c.lookup_calls += 1
                resp = format_passages(index.lookup(args["query"]))
            elif name == T.BROWSER_JS and isinstance(args.get("code"), str) and js_runner is not None:
                c.js_calls += 1
                resp = js_runner(args["code"])
            else:
                c.invalid_calls += 1
                resp = f"Error: unsupported or malformed tool call {name!r}"
            hops_used.append({"name": name, "arguments": args, "response": resp})
            ob_prompt = f"{ob_prompt}\n{ob_out}\n<tool_response>{resp}</tool_response>\n"

        ob_pred = extract_choice(ob_out, item.choices)
        ob_ok = ob_pred == item.gold_idx
        if ob_ok:
            c.open_right += 1

        c.receipts.append(
            {
                "id": item.id,
                "benchmark": item.benchmark,
                "subject": item.subject,
                "gold_idx": item.gold_idx,
                "closed_pred": cb_pred,
                "closed_ok": cb_ok,
                "open_pred": ob_pred,
                "open_ok": ob_ok,
                "hops": hops_used,
            }
        )

    n = max(1, c.n)
    cb_acc = c.closed_right / n
    ob_acc = c.open_right / n
    return {
        "n": c.n,
        "closed_book_acc": round(cb_acc, 4),
        "open_book_acc": round(ob_acc, 4),
        "renvois_lift": round(ob_acc - cb_acc, 4),
        "tool_calls_mean": round(c.tool_calls / n, 4),
        "lookup_calls": c.lookup_calls,
        "js_calls": c.js_calls,
        "invalid_calls": c.invalid_calls,
        "receipts": c.receipts,
    }
