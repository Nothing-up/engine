"""The Goal Ladder, read from s5 Postgres.

The JSON/CSV under ships/evals and ships/lists are seed input only. The page and the API read metasystem.s5_goal_ladder;
the seed is idempotent and keeps the version explicit."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from sqlalchemy import text

from nothingup.kernel import protocols as _protocols

store = _protocols.hook_proxy("store_mod")

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "ships" / "evals" / "goal-ladder"
SIZES = ("300k", "1m", "9m", "21m", "50m")
SIZE = "50m"
VERSION = "v0.1"

MARKS = [
    {"key": "knowledge", "name": "The world", "kicker": "general knowledge", "target": "Open-book: beat Falcon. Closed-book: win the narrow 300-question suite.", "note": "The terminal can retrieve; the weights must still hold the narrow facts."},
    {"key": "tools", "name": "The tools", "kicker": "tool calling", "target": "Beat Falcon on exact calls; keep 95% plain answers.", "note": "Previous 50m tool leg: 86% right tool / 65% exact / 95% plain. Not the Bodkin charter yet."},
    {"key": "industry", "name": "The tests", "kicker": "industry, honest and rigged", "target": "Honest IFEval ≥ 66.08; ARC and BLiMP at the size bar.", "note": "Rigged is a ceiling, never a publishable claim."},
    {"key": "prose", "name": "The prose", "kicker": "how it feels to read", "target": "Blind win or tie against Falcon; 60%+ is “far superior”.", "note": "Bill Bryson is the rubric, not the training text."},
    {"key": "terminal", "name": "The terminal", "kicker": "multi-turn, tools, latency", "target": "Better task success and latency than Falcon on 20 scripts.", "note": "The 50m is the first ship meant to be used here."},
]
OPPONENTS = [
    {"stage": "First target", "name": "Falcon-H1-Tiny-90M", "params": "91.1M", "reported": "lab-reported IFEval 66.08", "note": "Re-score on our harness before it is compared as measured."},
    {"stage": "Next target", "name": "SmolLM2-360M", "params": "360M", "reported": "not measured", "note": "The second arrow, after Falcon is met on the five marks."},
]


MARKS_300 = [
    {"key": "language", "name": "The language", "kicker": "balanced held-out bpb", "target": "No per-type regression against the old control; report narrative, children, expository, dialogue and reference separately, baseline-relative.", "note": "A single bpb mean is a diagnostic, not the decision; the probe is fixed and balanced."},
    {"key": "grammar", "name": "The grammar", "kicker": "BLiMP, full 67k", "target": "Match or beat the old control on BLiMP, with the difference larger than seed noise.", "note": "Content-independent and fixed; the strongest language criterion at this size."},
    {"key": "efficiency", "name": "The sample efficiency", "kicker": "matched-token curve", "target": "Win at 640, 1,280 and 1,920 tokens-per-step points, not only at one final checkpoint.", "note": "A lower final loss after more tokens is not a content win."},
    {"key": "variance", "name": "The seed variance", "kicker": "two seeds", "target": "The effect must be larger than the range between seeds; one seed is not a decision.", "note": "Two seeds per content arm; one old seed is a warning, not evidence."},
    {"key": "prose", "name": "The prose", "kicker": "blind judge", "target": "No regression on the five prompts; two paragraphs, 120–180 words each, judged blind.", "note": "Secondary at 300k; format alone is not prose quality."},
    {"key": "sanity", "name": "The sanity checks", "kicker": "IFEval and ARC", "target": "No collapse on IFEval/ARC; these are guards, not the reason to choose content.", "note": "General knowledge, tools and terminal are not 300k sign-off criteria."},
]
OPPONENTS_300 = [
    {"stage": "Control", "name": "v2 double Ogden", "params": "3 × 64", "reported": "the old content baseline", "note": "Matched at step 1920 / ~63M tokens; two seeds."},
    {"stage": "Next", "name": "1m transfer", "params": "", "reported": "not measured", "note": "The 300k choice is provisional until the gain carries into the 1m."},
]


# Reasoning as search (15 November, Justin: "I love reasoning as search for the 1m and to include it in the charter while we
# work on 0.1 and it should be one of the 1m and 9m goals"). The tasks are generated and verifiable, not read, so the period
# corpus ceiling does not bind this goal: it is the only reasoning mark on the ladder that no fetch can unblock.
SEARCH = {
    "key": "search", "name": "The search", "kicker": "reasoning as search",
    "target": "Beat a same-size, same-token transformer on held-out ARC-Easy, 4x4 Sudoku and small mazes — generated, verifiable — by more than seed noise.",
    "note": "Reasoning as search, not reasoning as prose: the tasks are generated, so the corpus ceiling does not bind it. The first real reasoning goal on the ladder, and it carries up to the 21m and 50m.",
}
OPPONENTS_SEARCH = [
    {"stage": "Control", "name": "the same hull, untaught", "params": "same size and tokens", "reported": "not measured",
     "note": "The search shelf against the base on the same budget: a win must beat seed noise and the untaught twin."},
]

MARKS_1M = [
    {"key":"transfer","name":"The transfer","kicker":"300k language base","target":"The 1m grown from the chosen 300k must beat the 1m from scratch on held-out language and BLiMP.", "note":"The 300k is only as good as the base it gives the 1m."},
    {"key":"tools","name":"The tools","kicker":"held-out tool calls","target":"Right tool, exact arguments and no-call refusal on held-out wordings; eight fixed tools.", "note":"Single-turn tool selection at 1m; not multi-step."},
    {"key":"general","name":"The general","kicker":"closed seed and open retrieval","target":"Closed: the 300-question seed. Open: retrieval, reported separately.", "note":"1m cannot hold a broad world model; retrieval is the honest path."},
    {"key":"retention","name":"The retention","kicker":"language after SFT","target":"Tool/general training must not lose the 1m language base: held-out bpb and BLiMP.", "note":"Catastrophic forgetting is the failure mode."},
    {"key":"variance","name":"The variance","kicker":"two seeds","target":"Every 1m claim is larger than seed noise.", "note":"One seed is not a decision."},
    {"key":"sanity","name":"The sanity","kicker":"prose and industry","target":"No collapse on prose, IFEval or ARC; guards, not the reason to choose the recipe.", "note":"Terminal is a 9m goal."},
    SEARCH,
]
# The 9m reads Edith Cowan's five marks for the first time, plus the search goal it inherits from the 1m.
MARKS_9M = [*MARKS, SEARCH]
OPPONENTS_1M = [
    {"stage":"Base","name":"the chosen 300k","params":"3 × 64", "reported":"language base", "note":"Grown into the 1m; the transfer is the test."},
    {"stage":"Next", "name":"9m","params":"18 × 120", "reported":"not measured", "note":"The first full five-mark reading."},
]


def _five_body(size: str) -> dict:
    if size == "300k":
        return {"title": "The 300k decision", "subtitle": "content foundation, not Edith Cowan’s 50m marks",
                "intro": "This page decides what the 300k learns from, not whether it can already call tools. The decision is language, grammar, sample efficiency, seed variance, prose and sanity — in that order.",
                "marks": MARKS_300, "opponents": OPPONENTS_300}
    if size == "1m":
        return {"title": "The 1m decision", "subtitle": "the first tool and general-knowledge laboratory",
                "intro": "The 1m inherits the chosen 300k language base, then tests tools and general knowledge without losing that base. Terminal is a 9m goal.",
                "marks": MARKS_1M, "opponents": OPPONENTS_1M}
    if size == "9m":
        return {"title": "The 9m decision", "subtitle": "the first full five-mark reading, and the first search",
                "intro": "The 9m is the pilot: the five Bodkin marks read in full for the first time, plus the search goal it inherits from the 1m. The search win is read against its own untaught twin and seed noise, never against prose.",
                "marks": MARKS_9M, "opponents": OPPONENTS}
    return {"marks": MARKS, "opponents": OPPONENTS}


def _json(name: str) -> dict[str, Any]:
    return json.loads((BASE / name).read_text())


def _shelf() -> list[dict[str, str]]:
    with (ROOT / "ships" / "lists" / "general-retrieval-v0.1.csv").open() as f:
        return list(csv.DictReader(f))


def payload(size: str = "50m") -> dict[str, dict[str, Any]]:
    """The six sets, exactly as they are seeded."""
    prose = _json("prose.json")
    return {
        "five-marks": {"kind": "goals", "held_out": True, "body": _five_body(size)},
        "prose": {"kind": "eval", "held_out": True, "body": prose},
        "terminal": {"kind": "eval", "held_out": True, "body": _json("terminal.json")},
        "tools": {"kind": "eval", "held_out": True, "body": _json("tools.json")},
        "general-knowledge": {"kind": "eval", "held_out": True, "body": _json("general-knowledge.json")},
        "retrieval-shelf": {"kind": "shelf", "held_out": True, "body": {"sources": _shelf(), "license": "per source; link and short quote only for news"}},
    }


def seed() -> int:
    """Insert or replace the six v0.1 sets at every ladder size. Idempotent; returns the number of rows."""
    n = 0
    with store.session() as s:
        for size in SIZES:
            sets = payload(size)
            for key, row in sets.items():
                s.execute(
                    text(
                        "insert into metasystem.s5_goal_ladder (size, key, version, kind, held_out, body) "
                        "values (:size, :key, :version, :kind, :held_out, cast(:body as jsonb)) "
                        "on conflict (size, key, version) do update set kind=excluded.kind, "
                        "held_out=excluded.held_out, body=excluded.body, updated_at=now()"
                    ),
                    {"size": size, "key": key, "version": VERSION, "kind": row["kind"], "held_out": row["held_out"],
                     "body": json.dumps(row["body"])},
                )
                n += 1
    return n


def read(size: str = SIZE) -> dict[str, Any]:
    with store.session() as s:
        rows = s.execute(
            text("select key, version, kind, held_out, body from metasystem.s5_goal_ladder where size=:size order by id"),
            {"size": size},
        ).mappings().all()
    return {"size": size, "version": rows[0]["version"] if rows else None,
            "sets": {r["key"]: {"version": r["version"], "kind": r["kind"], "held_out": r["held_out"], "body": r["body"]} for r in rows}}
