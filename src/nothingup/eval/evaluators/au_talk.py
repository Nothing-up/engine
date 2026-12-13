"""The judged chat reading (26 November, aim 1 of the 50m: "a decent conversation about Australia").

The deck (`lists/au-talk-deck-v1.jsonl`, backend/scripts/make_au_talk_deck.py): ten Australian topics, ten
conversations of three turns on each, 300 turns. The ship is asked each conversation turn by turn in the marks
format (turns.conversation), its own replies kept as the history, greedy and capped, and every reply is judged by
code on the rubric the aims report set (Part 2):

- **stopped**: she closed her own turn (`<end>` or `<eos>`) before the cap: the stop instinct (the 7m read 0.000);
- **no_tool**: no `<tool_call>` in the reply: no turn of the deck wants a tool, so any call is unasked;
- **grounded**: the reply names something Australian, one of the topic's own words or of the general list below,
  that the ask itself did not (an echo of the question is not grounding);
- **fluent**: 3 to 150 words, no four words repeated three times over, at least 60% of its word pairs distinct, no
  turn mark spilt into the text, and nearly all of it letters, digits and plain punctuation.

A turn passes when all four hold. Read: `au_talk/pass` (the bar: 0.9), each mark's share, and `au_talk/n`. The
artifact holds every reply, so a judge model (or Justin) can re-read the same 300 later; code is the judge here so
two readings of one checkpoint agree.

eval.options.au_talk: `deck` (default the v1 deck), `limit` (conversations read; all 100 by default), `max_new`
(the cap on a reply, 192 pieces), `clean` (the voyage's cleaning).
"""

from __future__ import annotations

import json
import re

from nothingup.corpus import turns
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel.paths import resolve

# the definition's version (27 November): bump on any change to what is read or how it is scored
VERSION = 1

DECK = "lists/au-talk-deck-v1.jsonl"
MAX_NEW = 192
BAR = 0.9
# words that ground a reply in Australia whatever the topic (the topic's own words are read beside these)
GENERAL = ("australia", "australian", "aussie", "new south wales", "victoria", "queensland", "tasmania",
           "south australia", "western australia", "northern territory", "act", "sydney", "melbourne", "brisbane",
           "perth", "adelaide", "hobart", "darwin", "canberra", "outback", "bush", "mate", "arvo", "g'day", "ute",
           "servo", "anzac", "aboriginal", "torres strait", "first nations", "kangaroo", "koala", "gum tree",
           "eucalyptus", "murray", "barrier reef", "uluru", "nsw", "qld", "wa", "nt", "tas", "vic")  # fmt: skip
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’-]*")
_MARKS = ("<question>", "<answer>", "<bos>", "<think>", "</think>", "<tool_response>", "<rate>")
_PLAIN = re.compile(r"[A-Za-z0-9\s.,;:!?'\"’‘“”()\-–—/%$&]")


def _has_term(text: str, terms) -> bool:
    low = " " + re.sub(r"[^a-z0-9,' -]+", " ", text.lower()) + " "
    return any(re.search(r"(?<![a-z])" + re.escape(t.lower()) + r"(?![a-z])", low) for t in terms)


def fluent(text: str) -> bool:
    words = [w.lower() for w in _WORD.findall(text)]
    if not 3 <= len(words) <= 150 or any(m in text for m in _MARKS):
        return False
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    if grams and max(grams.count(g) for g in set(grams)) >= 3:
        return False
    pairs = list(zip(words, words[1:], strict=False))
    if pairs and len(set(pairs)) / len(pairs) < 0.6:
        return False
    return sum(1 for c in text if _PLAIN.match(c)) / max(1, len(text)) >= 0.95


def judge(reply: str, raw: str, ended: bool, terms, ask: str = "") -> dict:
    own = [t for t in (*terms, *GENERAL) if not _has_term(ask, [t])]  # a word the person just used is not hers
    return {"stopped": bool(ended), "no_tool": "<tool_call>" not in raw, "grounded": _has_term(reply, own),
            "fluent": fluent(reply)}  # fmt: skip


def deck(path: str = DECK, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in resolve(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if limit and limit < len(rows):  # an even spread over the topics, never the first few of one
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    return rows


def evaluate(ctx: EvalContext) -> EvalResult:
    from nothingup.eval.evaluators.samples import greedy

    opts = ((ctx.options or {}).get("au_talk") or {}) if isinstance(ctx.options, dict) else {}
    clean = str(opts.get("clean") or "raw")
    max_new = int(opts.get("max_new") or MAX_NEW)
    tok, model = ctx.tokeniser, ctx.model
    end = tok.encode("<end>")
    stop_ids = end if len(end) == 1 else ()
    rows, marks = [], {"stopped": 0, "no_tool": 0, "grounded": 0, "fluent": 0, "pass": 0}
    for conv in deck(str(opts.get("deck") or DECK), opts.get("limit")):
        history: list[tuple[str, str]] = []
        for i, ask in enumerate(conv["turns"]):
            ids = [tok.eos_id] + tok.encode(turns.conversation("marks", history, ask, clean))
            ids = ids[-max(8, ctx.context - max_new):]
            out, ended = greedy(model, tok, ids, max_new, ctx.context, stop_ids)
            raw = tok.decode(out)
            reply = turns.cut("marks", raw.split("<tool_call>")[0])
            j = judge(reply, raw, ended, conv.get("terms") or (), ask)
            j["pass"] = all(j.values())
            for k, v in j.items():
                marks[k] += int(v)
            rows.append({"key": conv["key"], "turn": i + 1, "topic": conv["topic"], "ask": ask, "reply": reply, **j})
            history.append((ask, reply))
    n = len(rows) or 1
    metrics = {f"au_talk/{k}": v / n for k, v in marks.items()}
    metrics["au_talk/n"] = float(len(rows))
    by_topic: dict[str, list[bool]] = {}
    for r in rows:
        by_topic.setdefault(r["topic"], []).append(r["pass"])
    return EvalResult(
        metrics=metrics,
        artifacts=[{"kind": "au_talk", "path": "", "sha1": "", "text": json.dumps(
            {"step": ctx.step, "bar": BAR, "n": len(rows), "by_topic": {t: sum(v) / len(v) for t, v in by_topic.items()},
             "turns": rows}, ensure_ascii=False)}],  # fmt: skip
    )
