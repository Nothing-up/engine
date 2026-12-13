"""The five browser tools, read end to end (19 November 2026).

Justin: "the tool calling is not only on news(hours) but the 4 javascript tools we discussed too", then "Yes, do
both". The tools are the reasoning corpus's contract (`thorp/reasoning/tools.py`): `news`, `js`, `lookup`,
`current_time` and `read_page`. `ned_kelly` reads only the first `news()` move and `tools_generalisation` only the
name and argument picked among five unseen tools; this one runs the whole turn, as the browser will.

Each held-out trace (the pilot's `heldout.jsonl`, chosen by a hash of the question so a rebuild holds out the same
ones) is asked in the corpus's own frame, the declarations then `<question>Q`. The ship writes until it closes a
call or its turn. A call is run, its result handed back as `<tool_response>…</tool_response>`, and the ship writes
on, for at most `tools.MAX_CALLS` calls, as the runtime allows.

How each call is answered here:
- `js`: the real sandbox (`thorp/reasoning/sandbox.py`), with the item's clock, so a wrong program reads a wrong
  result, as it would in the browser.
- `current_time`: the item's own clock and zone (the gold call's result), or a fixed one when the item has none.
- `lookup`, `read_page`: the gold result when the ship asks what the trace asked; otherwise the library index for
  a lookup (when it is built; the book's for an item whose source is the book) and the item's page for a
  read_page, searched for the ship's word.
- `news`: the record's lessons end on their call, so the call is the reading and the turn stops there.
- `think: both` (21 November) asks every item twice more, thinking on and thinking off (`think_readings`): the
  two-part reasoning bar, structure and benefit.
- a page-arrange item (20 November) carries its page: the ship's js runs with the page's actions (sandbox.mjs `page`)
  on the cards as its earlier calls left them, and the item is right when the final page is the one asked for
  (`page_right`).

Readings (each a share of the items read):
- `browser_tools/first_move`: the first move is the trace's, the same tool, or no call where the trace makes none.
- `browser_tools/calls_valid`: of every call written, the share that parses and fits its declaration.
- `browser_tools/answer`: the final answer is right. Where the gold answer holds numbers, every one of them must be
  in the ship's answer; otherwise the words must overlap the gold's by `F1_BAR`. A `news` item is right when the
  call names the gold hours, or makes no call where the gold declines. A `no-call` item is right when the ship
  calls nothing and answers.
- `browser_tools/right`: first move and answer both right.
- `browser_tools/tool/<name>/…` and `browser_tools/kind/<kind>/answer`: the same, by the trace's first tool and by
  its kind.

    eval:
      evaluators: [ce_bpb, browser_tools]
      options:
        browser_tools: {limit: 0, max_new: 96}   # declarations: false asks without the tools block

A ship that writes the format without the content reads a high `calls_valid` and no `answer`. The artifact is the
receipt: one row an item, with what the ship wrote.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable

from nothingup.corpus import marks
from nothingup.corpus import tool_names as T
from nothingup.kernel import paths
from nothingup.kernel.protocols import hook_proxy

_agent_loop = hook_proxy("agent_loop_mod")


def run_turn(*a, **k):
    return _agent_loop.run_turn(*a, **k)
from nothingup.corpus.reasoning import tools  # noqa: E402
from nothingup.eval.evaluators import EvalContext, EvalResult  # noqa: E402
from nothingup.eval.evaluators.ned_kelly import spread  # noqa: E402

# the definition's version (27 November): bump on any change to what is read or how it is scored
VERSION = 1

HELD = "reasoning/pilot-v1/heldout.jsonl"  # under the data folder
MAX_NEW = 96  # pieces a move: a js program of a few lines, or an answer
F1_BAR = 0.6
FIXED_CLOCK = dt.datetime(2026, 11, 19, 14, 5, tzinfo=dt.timezone(dt.timedelta(hours=11)))
FIXED_ZONE = "Australia/Sydney"
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


# ------------------------------------------------------------------------------------------------ the item's world


def gold_calls(item: dict) -> list[dict]:
    return [s for s in item.get("steps") or [] if "call" in s]


def first_tool(item: dict) -> str | None:
    calls = gold_calls(item)
    return calls[0]["call"]["name"] if calls else None


def clock_of(item: dict) -> dt.datetime:
    c = item.get("clock")
    return dt.datetime.fromisoformat(c) if c else FIXED_CLOCK


def _page_of(item: dict) -> tuple[str, str] | None:
    """(title, text) of the page a read_page item is about, from the gold result's own lines."""
    for s in gold_calls(item):
        if s["call"]["name"] == T.BROWSER_READ_PAGE and s.get("result") and "does not mention" not in s["result"]:
            title, _, text = s["result"].partition("\n")
            return title, text
    return None


class World:
    """What answers the ship's calls for one item."""

    def __init__(self, item: dict, js: Callable[[str, dt.datetime], str], lookup: Callable[[str], str] | None,
                 page_js: Callable | None = None):
        self.item, self._js, self._lookup, self._page_js = item, js, lookup, page_js
        # an item with a page (a page-arrange trace, 20 November): its cards as the ship's programs leave them, carried
        # from one call to the next; `page_final` is what the reading holds to the item's `want`
        page = item.get("page")
        self.page_final = None if not page else {"order": [c["id"] for c in page["cards"]],
                                                 "hidden": list(page.get("hidden") or []), "highlight": None}

    def page_now(self) -> dict | None:
        page = self.item.get("page")
        if not page or self.page_final is None:
            return None
        by = {c["id"]: c for c in page["cards"]}
        return {"cards": [by[i] for i in self.page_final["order"]], "hidden": self.page_final["hidden"]}

    def gold_result(self, call: dict) -> str | None:
        for s in gold_calls(self.item):
            if s["call"]["name"] == call["name"] and s["call"].get("arguments") == call.get("arguments"):
                return s.get("result")
        return None

    def run(self, call: dict) -> str:
        name, args = call.get("name"), call.get("arguments") or {}
        if tools.check_call(call, extra=(T.BROWSER_TIME,)):
            return "Error: " + "; ".join(tools.check_call(call, extra=(T.BROWSER_TIME,)))
        if name == T.BROWSER_JS:
            if self._page_js is not None and self.item.get("page"):
                r = self._page_js(args["code"], clock_of(self.item), self.page_now())
                if r.page and r.page.get("changed"):
                    self.page_final = {"order": r.page["order"], "hidden": r.page["hidden"],
                                       "highlight": r.page["highlight"] or self.page_final["highlight"]}
                return r.text
            return self._js(args["code"], clock_of(self.item))
        if name == T.BROWSER_TIME:
            got = next((s.get("result") for s in gold_calls(self.item) if s["call"]["name"] == T.BROWSER_TIME), None)
            return got or tools.render_time(FIXED_CLOCK, FIXED_ZONE)
        gold = self.gold_result(call)
        if gold is not None:
            return gold
        if name == T.BROWSER_LOOKUP:
            return self._lookup(args["query"]) if self._lookup else f'no passage found for "{args["query"]}"'
        if name == T.BROWSER_READ_PAGE:
            page = _page_of(self.item)
            if page is None:
                return "there is no page open"
            return tools.render_page(page[0], page[1], find=args.get("find"))
        return "Error: there is no news file in this test"  # news: the turn stops at the call before this


# ------------------------------------------------------------------------------------------------ the turn


def play(item: dict, write: Callable[[str], tuple[str, bool]], world: World, declarations: bool = True,
         think: str | None = None) -> dict:
    """Ask one item and run the turn, via the shared loop (agent_loop.run_turn) with the browser tools' frame.
    `declarations=False` asks without the tools block, as a ship trained on the bare traces reads (20 November)."""
    return run_turn(
        item, write, world,
        tools_block=tools.tools_block() if declarations else "",
        max_calls=tools.MAX_CALLS,
        check_call=lambda c: tools.check_call(c, extra=(T.BROWSER_TIME,)),
        news_name=T.INTERNET_NEWS,
        think=think,
    )


# ------------------------------------------------------------------------------------------------ the reading


def _norm_nums(s: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUM.findall(s.replace(",", ""))}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def f1(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    common = sum(min(wa.count(w), wb.count(w)) for w in set(wa))
    if not common:
        return 0.0
    p, r = common / len(wa), common / len(wb)
    return 2 * p * r / (p + r)


def page_right(want: dict, start: dict, final: dict | None, calls: list) -> bool:
    """A page-arrange item is right when the page the ship's programs left is the one asked for: the shown order, or
    (a shuffle) every card still there in a new order, or the hidden set, or the highlighted card; for an ask the page
    cannot do, no call at all."""
    if want.get("none"):
        return not calls
    if final is None:
        return False
    shown = [i for i in final["order"] if i not in final["hidden"]]
    if "order" in want:
        return shown == want["order"]
    if want.get("shuffle"):
        was = [c["id"] for c in start["cards"]]
        return sorted(final["order"]) == sorted(was) and final["order"] != was and not final["hidden"]
    if "hidden" in want:
        return sorted(final["hidden"]) == sorted(want["hidden"])
    if "highlight" in want:
        return final["highlight"] == want["highlight"]
    return False


def answer_right(item: dict, got: dict) -> bool:
    kind, gold = item.get("kind"), (item.get("answer") or "").strip()
    if kind == "page-arrange":
        return page_right(item.get("want") or {}, item.get("page") or {"cards": []}, got.get("page"), got["calls"])
    if kind == "news":
        want = first_tool(item)
        if want is None:
            return not got["calls"]
        c = got["calls"][0] if got["calls"] else {}
        return c.get("name") == T.INTERNET_NEWS and c.get("arguments") == gold_calls(item)[0]["call"]["arguments"]
    if got["answer"] is None:
        return False
    if kind and kind.startswith("logic-"):  # the logic engine's asks (22 November): the verdict or the names
        from nothingup.corpus.reasoning import logic_asks

        return logic_asks.right(item, got["answer"])
    if kind == "no-call":
        return not got["calls"]
    nums = _norm_nums(gold)
    if nums:
        return nums <= _norm_nums(got["answer"])
    return f1(got["answer"], gold) >= F1_BAR


def first_right(item: dict, got: dict) -> bool:
    """The trace's tool first; where the trace makes no call, an answer, or for a declined `news` lesson (which ends
    on `<end>` with nothing said) no call at all."""
    want = first_tool(item)
    if want:
        return got["first"] == want
    if item.get("kind") == "news":
        return not got["calls"]
    return got["first"] == "answer"


def read(items: list[dict], plays: list[dict]) -> tuple[dict[str, float], list[dict]]:
    m: dict[str, float] = {}
    rows, by_tool, by_kind = [], {}, {}
    n_calls = n_valid = 0
    tot = {"first_move": 0, "answer": 0, "right": 0}
    for it, got in zip(items, plays, strict=True):
        fr, ar = first_right(it, got), answer_right(it, got)
        tot["first_move"] += fr
        tot["answer"] += ar
        tot["right"] += fr and ar
        n_calls += len(got["calls"])
        n_valid += sum(c["valid"] for c in got["calls"])
        tool = first_tool(it) or "none"
        by_tool.setdefault(tool, []).append((fr, ar))
        by_kind.setdefault(it.get("kind") or "?", []).append(ar)
        rows.append({"id": it.get("id"), "kind": it.get("kind"), "want": tool, "first": got["first"],
                     "calls": [c.get("name") for c in got["calls"]], "answer": got["answer"],
                     "gold": it.get("answer"), "first_right": int(fr), "answer_right": int(ar),
                     "wrote": got["wrote"]})  # fmt: skip
    n = len(items)
    if not n:
        return m, rows
    for k, v in tot.items():
        m[f"browser_tools/{k}"] = v / n
    m["browser_tools/calls_valid"] = n_valid / n_calls if n_calls else 0.0
    m["browser_tools/calls"] = n_calls / n
    m["browser_tools/n"] = float(n)
    for tool, vals in by_tool.items():
        m[f"browser_tools/tool/{tool}/first_move"] = sum(v[0] for v in vals) / len(vals)
        m[f"browser_tools/tool/{tool}/answer"] = sum(v[1] for v in vals) / len(vals)
    for kind, vals in by_kind.items():
        m[f"browser_tools/kind/{kind}/answer"] = sum(vals) / len(vals)
    return m, rows


# ------------------------------------------------------------------------------------------------ the evaluator


def _writer(
    ctx: EvalContext,
    max_new: int,
    no_think: bool = False,
    *,
    constrained: bool = False,
    speculative: bool = False,
) -> Callable[[str], tuple[str, bool]]:
    from nothingup.eval.evaluators.samples import greedy
    from nothingup.kernel.models import ops

    tok, model = ctx.tokeniser, ctx.model
    stops = [i for mk in (marks.TOOL_CALL_CLOSE, marks.END, marks.TOOL_RESPONSE_OPEN)
             if len(ids := tok.encode(mk)) == 1 for i in ids]  # fmt: skip
    ban = [i for i in tok.encode(marks.THINK_OPEN)] if no_think and len(tok.encode(marks.THINK_OPEN)) == 1 else []
    tool_proc = None
    if constrained and ops.is_torch(model):
        from nothingup.eval.constrained import ToolCallGrammarProcessor

        base_proc = ToolCallGrammarProcessor(
            tok,
            tool_names=(T.BROWSER_JS, T.BROWSER_LOOKUP, T.BROWSER_TIME, T.BROWSER_READ_PAGE, T.INTERNET_NEWS),
        )

        def _proc(step_idx, generated, logits):
            lg = base_proc(step_idx, generated, logits)
            if ban:
                lg = lg.clone()
                for b_id in ban:
                    lg[:, b_id] = float("-inf")
            return lg

        tool_proc = _proc

    def write(text: str) -> tuple[str, bool]:
        ids = [tok.eos_id] + tok.encode(text)
        room = ctx.context - len(ids)
        if room <= 0:
            return "", False
        cap = min(max_new, room)
        if tool_proc is not None:
            outs, fins = ops.batched_generate_torch(
                model,
                [ids],
                cap,
                ctx.context,
                stop_ids=stops,
                temperature=0.0,
                pad_id=tok.eos_id,
                logit_processor=tool_proc,
            )
            out, stopped = outs[0], fins[0]
        elif speculative and not ban and ops.is_torch(model) and int(getattr(model, "mtp", 0) or 0) > 0:
            out, stopped, _ = ops.speculative_generate_torch(
                model, ids, cap, ctx.context, stop_ids=stops, pad_id=tok.eos_id
            )
        else:
            out, stopped = greedy(model, tok, ids, cap, ctx.context, stops, ban_ids=ban)
        return closed(tok.decode(out), stopped), stopped

    return write


def closed(wrote: str, stopped: bool) -> str:
    """greedy keeps everything but the mark it stopped on; put that mark back so the turn can read the move. An open
    call with no close stopped on `</tool_call>` (or on the `<tool_response>` a ship writes for itself); anything else
    that stopped itself ended its turn."""
    if not stopped:
        return wrote
    if wrote.rfind(marks.TOOL_CALL_OPEN) > wrote.rfind(marks.TOOL_CALL_CLOSE):
        return wrote + marks.TOOL_CALL_CLOSE
    return wrote + marks.END


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("browser_tools") or {}) if isinstance(ctx.options, dict) else {}
    held = str(opts.get("heldout") or HELD)
    # `data/...` is resolved as every other name a spec gives (paths.resolve), so a hired box is sent the file
    # (20 November: `reasoning/...` under the data folder was not found by the charter's rehearsal, which carries
    # only what resolves from the repository, and the 21m reasoner was refused before its hire)
    path = paths.resolve(held) if held.startswith("data/") else paths.data_dir() / held
    if not path.exists():
        return EvalResult()
    items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if opts.get("limit"):
        items = spread(items, int(opts["limit"]))
    write = _writer(
        ctx,
        int(opts.get("max_new") or MAX_NEW),
        constrained=bool(opts.get("constrained", False)),
        speculative=bool(opts.get("speculative", False)),
    )
    lookup = _lookup()
    book = _book_lookup() if any(str(it.get("source", "")).endswith(":book") for it in items) else None
    from nothingup.corpus.reasoning.sandbox import Sandbox

    plays = []
    with Sandbox() as box:
        js = lambda code, now: box.run(code, now=now).text  # noqa: E731
        page_js = lambda code, now, page: box.run(code, now=now, page=page)  # noqa: E731
        for it in items:
            library = book if str(it.get("source", "")).endswith(":book") else lookup  # the book's items search the book
            world = World(it, js, library, page_js)
            plays.append({**play(it, write, world, declarations=bool(opts.get("declarations", True))),
                          "page": world.page_final})
        m, rows = read(items, plays)
        bon = int(opts.get("best_of_n") or 0)
        if bon > 1:
            from nothingup.eval.constrained import best_of_n_js
            from nothingup.kernel.models import ops

            if ops.is_torch(ctx.model):
                js_items = [it for it in items if first_tool(it) == T.BROWSER_JS and it.get("answer")]
                if js_items:
                    bon_hits = 0
                    for idx_b, it in enumerate(js_items):
                        q_text = f"{marks.QUESTION_OPEN}{it.get('question') or ''}"
                        res = best_of_n_js(
                            ctx.model,
                            ctx.tokeniser,
                            q_text,
                            n=bon,
                            max_new=int(opts.get("max_new") or MAX_NEW),
                            sandbox=box,
                            seed=idx_b,
                        )
                        if answer_right(it, {"calls": [], "answer": res.get("answer") or ""}):
                            bon_hits += 1
                    bon_acc = bon_hits / len(js_items)
                    m["browser_tools/best_of_n/js_answer"] = bon_acc
                    m["browser_tools/best_of_n/js_gain"] = bon_acc - m.get("browser_tools/tool/js/answer", 0.0)
        if opts.get("think") == "both":  # the two-part reasoning bar (21 November): structure, and benefit
            m.update(think_readings(items, ctx, opts, box, lookup, book))
    text = json.dumps({"items": len(rows), **{k: v for k, v in m.items() if k.count("/") == 1}, "rows": rows},
                      ensure_ascii=False)  # fmt: skip
    return EvalResult(metrics=m, artifacts=[{"kind": "browser_tools", "path": "", "sha1": "", "text": text}])


def think_readings(items: list[dict], ctx: EvalContext, opts: dict, box, lookup, book) -> dict[str, float]:
    """The two-part reasoning bar (21 November, Justin: "the reasoning control tokens at least attempts to reason before
    providing an answer would be considered reasoning"): every item asked twice, once with the turn opened at a thought
    (`<think>`) and once with `<think>` forbidden. Readings:

    - `browser_tools/think/structure`: of the thinking-on turns, the share that planned and then made a move (a call
      that parses, or an answer), rather than running out or breaking the format;
    - `browser_tools/think/on_right`, `browser_tools/think/off_right`: right (first move and answer) each way;
    - `browser_tools/think/gain`: on less off, the benefit; `.../kind/<kind>/gain` by kind of item."""
    js = lambda code, now: box.run(code, now=now).text  # noqa: E731
    page_js = lambda code, now, page: box.run(code, now=now, page=page)  # noqa: E731
    out: dict[str, float] = {}
    got: dict[str, list[dict]] = {}
    max_new = int(opts.get("think_max_new") or 192)  # a plan before the move: more room than a bare move
    for mode, write in (("on", _writer(ctx, max_new)), ("off", _writer(ctx, max_new, no_think=True))):
        plays = []
        for it in items:
            library = book if str(it.get("source", "")).endswith(":book") else lookup
            world = World(it, js, library, page_js)
            plays.append({**play(it, write, world, declarations=bool(opts.get("declarations", True)), think=mode),
                          "page": world.page_final})
        got[mode] = plays
        m, _ = read(items, plays)
        out[f"browser_tools/think/{mode}_right"] = m.get("browser_tools/right", 0.0)
        out[f"browser_tools/think/{mode}_first_move"] = m.get("browser_tools/first_move", 0.0)
    out["browser_tools/think/gain"] = out["browser_tools/think/on_right"] - out["browser_tools/think/off_right"]
    out["browser_tools/think/structure"] = sum(p["first"] not in (None, "nothing", "bad call") for p in got["on"]) / max(1, len(items))
    by: dict[str, list[float]] = {}
    for it, on, off in zip(items, got["on"], got["off"], strict=True):
        r_on = first_right(it, on) and answer_right(it, on)
        r_off = first_right(it, off) and answer_right(it, off)
        by.setdefault(it.get("kind") or "?", []).append(float(r_on) - float(r_off))
    for kind, v in by.items():
        out[f"browser_tools/think/kind/{kind}/gain"] = sum(v) / len(v)
    return out


def _book_lookup() -> Callable[[str], str]:
    """The book's search (20 November: the 300k's library is Nothing Up, thorp/reasoning/book.py)."""
    from nothingup.corpus.reasoning import book

    ix = book.load()
    return lambda q: tools.render_lookup(ix.search(q, tools.LOOKUP_K), q)


def _lookup() -> Callable[[str], str] | None:
    """The library index's search, when it is built; None leaves a lookup the gold trace never made unanswered."""
    from nothingup.corpus.reasoning import index

    if not index.cache_path().exists():
        return None
    ix = index.load()
    return lambda q: tools.render_lookup(ix.search(q, tools.LOOKUP_K), q)
