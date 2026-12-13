"""Answer-only bits per byte on the turns the voyage was taught (version 2, 27 November 2026).

Each item is a lesson as the corpus writers write it (thorp/turns.py, thorp/ratings_box.py), cleaned as the voyage
read its books, and split in two: the prompt the ship is given, which is not scored, and the part it was taught to
write, which is. Bits per byte is the target's summed loss over its bytes, pooled over a family's items.

| Family     | Lesson writer                      | Scored                                            |
|------------|------------------------------------|---------------------------------------------------|
| tools      | `turns.called` (call wanted)       | `<tool_call>{…}</tool_call>`, the first call      |
|            | `turns.called` (no call wanted)    | the answer and `<end>`                            |
| bfcl       | the `bfcl` evaluator's asked turn  | `<tool_call>{…}</tool_call>`                      |
| reasoning  | `turns.thought`                    | `<think>steps<answer>A<end>`                      |
| ratings    | `ratings_box.lesson`               | `<LEVEL> elements. advice.<end>`                  |

The tools family is the 26 house asks (one per active terminal tool) and then held-out items taken evenly through
`tools-heldout-v2`, less any whose tool is retired. The ratings family is balanced over the levels.

Version 1 (27 November, earlier the same day) asked `<question>Q</question>` and scored `</answer>`: neither closing
mark is in any lesson, so the reading scored a format no ship was taught. It also read the first rows of each file,
which in the ratings file are mostly G and in the tools file hold none of the no-call questions, and its reasoning
family never found the steps (the held-out rows name them `thinking`). Its `au_modern` family is gone: the modern
Australian reading is `ce_bpb` on `lists/hole-cards-au.csv`.

Metrics: `eval/task-bpb/<family>` (pooled), `/se` (bootstrap over items), `/n`, and `eval/task-bpb/mean` (the mean
of the families read). Rows go to the evals table as set `task-<family>`, so `thorp compare` can pair them.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from nothingup.corpus import cleaning, marks, tool_names, turns
from nothingup.eval import eval_stats, heldout, ratings_box
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.ratings import balanced as balanced_ratings
from nothingup.eval.evaluators.ratings import key_of as rating_key
from nothingup.eval.evaluators.ratings import load as load_ratings
from nothingup.eval.evaluators.tools import spread
from nothingup.kernel import paths
from nothingup.kernel.models import ops

VERSION = 2

RATINGS_CLEAN = "data/ratings/au-ratings-v1/heldout-clean.jsonl"
TOOLS_HELD = "lists/tools-heldout-v2.jsonl"
SENT = "ZQXJ"  # where the prompt ends and the scored part begins; survives every cleaning version

# Held-out (ask, tool, arguments) probes, one or more per active terminal tool, never in a lesson.
TERMINAL_TOOL_PROBES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("What Australian news headlines came in over the last 6 hours?", "internet.news", {"hours": 6}),
    ("Search the live web for recent Australian Bureau of Statistics CPI updates.", "internet.search", {"query": "Australian Bureau of Statistics CPI"}),
    ("What is the current date and time in Brisbane?", "browser.time", {}),
    ("Use JavaScript to calculate compound interest on 12000 at 5 percent for 4 years.", "browser.js", {"code": "12000 * Math.pow(1.05, 4)"}),
    ("Look up the Liberty Machine viable system architecture in the local library.", "browser.lookup", {"query": "Liberty Machine viable system"}),
    ("Read the page I am currently viewing and extract the main table.", "browser.read_page", {"query": "main table"}),
    ("Browse https://www.bom.gov.au and fetch the Brisbane forecast summary.", "browser.browse", {"goal": "Fetch Brisbane forecast summary from bom.gov.au"}),
    ("Check the status of browser drone run drone-482.", "browser.status", {"id": "drone-482"}),
    ("Inspect the card elements currently rendered on this page.", "browser.dom.read", {"selector": ".card"}),
    ("Highlight the lead heading on this page with an amber border.", "browser.dom.write", {"selector": "h1", "text": "highlight"}),
    ("Pin a brief live-check note beside this page summarising the 2026 release.", "browser.dom.panel", {"title": "Live Check", "summary": "Verified 2026 release notes."}),
    ("Launch a Drake's World strategy mission defending the shipyard from an Armada wave.", "browser.game", {"brief": "Defend shipyard from Armada raid wave"}),
    ("Remember that I prefer concise Australian English with metric units.", "memory.write", {"what": "Prefers concise Australian English with metric units"}),
    ("What preferences have I stored about formatting and units?", "memory.read", {"what": "formatting and units"}),
    ("Retire the old memory saying we only deploy on Fridays.", "memory.forget", {"what": "we only deploy on Fridays"}),
    ("Give me a full Liberty Machine health reading across S1 through S5.", "system.liberty", {}),
    ("What voyages and GPUs are currently active in S1 Operations?", "system.operations.read", {}),
    ("What jobs are currently queued in S2 Coordination?", "system.coordination.read", {"find": "70m"}),
    ("Show the S3 Control weekly budget status and gate verdicts.", "system.control.read", {}),
    ("Summarise the latest S3* audit findings and tool health.", "system.audit.read", {}),
    ("How have our recent Vast GPU hires performed in S4 Intelligence?", "system.intelligence.read", {}),
    ("What are Qwen3.5-0.8B's latest scores on the leaderboard?", "system.intelligence.board", {"model": "Qwen3.5-0.8B"}),
    ("List the active S5 policies and current compute charter terms.", "system.policy.read", {}),
    ("Place a quick local test voice call to check audio routing.", "comms.call", {"goal": "Check local voice routing"}),
    ("Say 'Testing audio clarity on channel one' on active call call-12.", "comms.say", {"id": "call-12", "text": "Testing audio clarity on channel one"}),
    ("End active test phone call call-12.", "comms.hangup", {"id": "call-12"}),
)


def split(lesson: str, clean: str) -> tuple[str, str] | None:
    """A lesson holding SENT once, cleaned as the voyage read it: (prompt, scored part)."""
    text = cleaning.clean(lesson, clean)
    if text.count(SENT) != 1:
        return None
    head, tail = text.split(SENT)
    tail = tail.rstrip()  # the cleaning's closing newline is the book's, not the turn's
    return (head, tail) if tail else None


def _first_call(tail: str) -> str:
    """The scored part of a call lesson: up to and including the first call's closing mark."""
    cut = tail.find(turns.CALL_CLOSE)
    return tail[: cut + len(turns.CALL_CLOSE)] if cut >= 0 else tail


def call_lesson(question: str, call: str, clean: str) -> tuple[str, str] | None:
    """The tool lesson `turns.called` writes, split at the call; only the first call is scored."""
    full = turns.called(question, [(call, "")], "")
    at = full.find(turns.CALL)
    got = split(full[:at] + SENT + full[at:], clean)
    return (got[0], _first_call(got[1])) if got else None


def answer_lesson(question: str, answer: str, clean: str) -> tuple[str, str] | None:
    """A plain marked turn (`turns.called` with no call), split after `<answer>`."""
    full = turns.called(question, [], answer)
    at = full.find(marks.ANSWER_OPEN) + len(marks.ANSWER_OPEN)
    return split(full[:at] + SENT + full[at:], clean)


def thought_lesson(question: str, steps: str, answer: str, clean: str) -> tuple[str, str] | None:
    """The reasoning lesson `turns.thought` writes, split before `<think>`."""
    full = turns.thought(question, steps, answer)
    at = full.find(turns.THINK)
    return split(full[:at] + SENT + full[at:], clean)


def rating_lesson(row: dict, clean: str) -> tuple[str, str] | None:
    """The rating lesson `ratings_box.lesson` writes, split after `<rate>`."""
    elements = row.get("elements")
    if not isinstance(elements, dict) or any(e not in elements for e in ratings_box.ELEMENTS):
        return None
    full = ratings_box.lesson(str(row["text"]), str(row["rating"]), elements, str(row.get("advice") or ""))
    at = full.find("<rate>") + len("<rate>")
    return split(full[:at] + SENT + full[at:], clean)


def _jsonl(rel: str) -> list[dict]:
    p = paths.resolve(rel)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def tools_items(limit: int, clean: str) -> list[tuple[str, str, str]]:
    """(key, prompt, scored) for the 26 house asks, then held-out items evenly through tools-heldout-v2."""
    active = set(tool_names.TERMINAL_TOOLS)
    out: list[tuple[str, str, str]] = []
    for i, (q, name, args) in enumerate(TERMINAL_TOOL_PROBES):
        got = call_lesson(q, marks.tool_call(name, args), clean)
        if got:
            out.append((f"terminal-{i + 1}:{name}", *got))
    pool = []
    for it in _jsonl(TOOLS_HELD):  # the raw rows: heldout.items writes a missing call as "no tool: answer at once"
        call = str(it.get("call") or "").strip()
        if call:
            got = marks.from_legacy(call)
            if not got or got["name"] not in active:
                continue  # a retired tool (system.operations.expedition) is no longer taught
        pool.append(it)
    for it in spread(pool, max(0, limit - len(out))):
        q = str(it.get("prompt") or "").strip()
        call, answer = str(it.get("call") or "").strip(), str(it.get("answer") or "").strip()
        got = call_lesson(q, call, clean) if call else answer_lesson(q, answer, clean) if answer else None
        if q and got:
            out.append((str(it.get("key")), *got))
    return out


def bfcl_items(limit: int, clean: str) -> list[tuple[str, str, str]]:
    """BFCL single-turn items asked as the `bfcl` evaluator asks them; the expected first call is scored."""
    from nothingup.eval import bfcl as bfcl_mod
    from nothingup.eval.evaluators.tools import asked

    base = bfcl_mod.root()
    if not base.exists():
        return []
    splits = ("simple_python", "multiple", "live_simple")
    per = max(1, limit // len(splits))
    out: list[tuple[str, str, str]] = []
    for sp in splits:
        try:
            items = bfcl_mod.load(sp, base)
        except Exception:  # noqa: BLE001  (a split not fetched is not read)
            continue
        for it in spread(items, per):
            answers = it.get("answers") or []
            if not answers or not isinstance(answers[0], dict):
                continue
            fn, arg_opts = next(iter(answers[0].items()))
            if not isinstance(arg_opts, dict):
                continue
            args = {k: (v[0] if isinstance(v, list) and v else v) for k, v in arg_opts.items()
                    if not (isinstance(v, list) and v == [""])}  # fmt: skip
            prompt = asked(bfcl_mod.rendered(it), clean)
            out.append((str(it.get("id")), prompt, marks.tool_call(str(fn), args)))
    return out


def reasoning_items(limit: int, clean: str) -> list[tuple[str, str, str]]:
    """Held-out chains evenly through reasoning-heldout-v1, as `turns.thought` writes them."""
    pool = heldout.items("reasoning-heldout-v1", limit=100_000).get("items", [])
    out: list[tuple[str, str, str]] = []
    for it in spread(pool, limit):
        expect = dict(it.get("expect") or [])
        q = str(it.get("question") or "").strip()
        steps = str(expect.get("thinking") or expect.get("steps") or "").strip()
        ans = str(expect.get("answer") or "").strip()
        got = thought_lesson(q, steps, ans, clean) if q and ans else None
        if got:
            out.append((str(it.get("key")), *got))
    return out


def ratings_items(limit: int, clean: str, held=RATINGS_CLEAN) -> list[tuple[str, str, str]]:
    """Held-out rating lessons balanced over the levels (only rows that carry the elements and the advice)."""
    rows = [r for r in load_ratings(held) if isinstance(r.get("elements"), dict)]
    levels = {r["rating"] for r in rows}
    out: list[tuple[str, str, str]] = []
    for i, r in enumerate(balanced_ratings(rows, max(1, limit // max(1, len(levels))))):
        got = rating_lesson(r, clean)
        if got:
            out.append((rating_key(r, i), *got))
    return out


def scored(ctx: EvalContext, prompt: str, target: str) -> tuple[float, int, int] | None:
    """(bits, tokens, bytes) of `target` given `prompt`, at the pair's exact length."""
    p_ids = ctx.tokeniser.encode(prompt)
    t_ids = ctx.tokeniser.encode(target)
    nbytes = len(target.encode("utf-8"))
    if not t_ids or not nbytes or len(t_ids) >= ctx.context:
        return None
    room = ctx.context - len(t_ids) - 1
    p_ids = p_ids[-room:] if room > 0 else []
    seq = np.asarray([ctx.tokeniser.eos_id, *p_ids, *t_ids], dtype=np.int32)
    ce = np.asarray(ops.token_ce(ctx.model, seq[:-1][None, :], seq[1:][None, :]), dtype=np.float64).reshape(-1)
    t_ce = ce[len(p_ids):]
    if t_ce.size != len(t_ids):
        return None
    return float(t_ce.sum()) / math.log(2), len(t_ids), nbytes


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("task_bpb") or {}) if isinstance(ctx.options, dict) else {}
    limit = int(opts.get("limit") or 150)
    clean = str(opts.get("clean") or cleaning.CURRENT)
    families = {
        "tools": tools_items(limit, clean),
        "bfcl": bfcl_items(min(limit, 120), clean),
        "reasoning": reasoning_items(limit, clean),
        "ratings": ratings_items(limit, clean, opts.get("ratings_heldout") or RATINGS_CLEAN),
    }
    out = EvalResult()
    means = []
    for fam, items in families.items():
        bits, nbytes = [], []
        for key, prompt, target in items:
            got = scored(ctx, prompt, target)
            if got is None:
                continue
            b, ntok, nb = got
            bits.append(b)
            nbytes.append(nb)
            out.evals.append({"run_id": ctx.run_id, "step": ctx.step, "set": f"task-{fam}", "book_id": key,
                              "ce_nats": b * math.log(2) / ntok, "bpb": round(b / nb, 4), "tokens": ntok,
                              "bytes": nb})  # fmt: skip
        if not bits:
            continue
        bpb, se = eval_stats.ratio_se(bits, nbytes)
        out.metrics[f"eval/task-bpb/{fam}"] = bpb
        out.metrics[f"eval/task-bpb/{fam}/se"] = se
        out.metrics[f"eval/task-bpb/{fam}/n"] = float(len(bits))
        means.append((bpb, se))
    if means:
        out.metrics["eval/task-bpb/mean"] = float(np.mean([m for m, _ in means]))
        out.metrics["eval/task-bpb/mean/se"] = float(np.sqrt(sum(s * s for _, s in means)) / len(means))
    return out
