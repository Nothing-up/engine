"""The Nothing Up record book: one record, MCP tool calling, attempted by Ned Kelly 100M.

18 December 2026, Justin: "The only record we care about is tool calling and specifically MCP tool calling", and the
leaderboard drops retired ship classes. Before that the book held five records (16 November to
18 December): smallest tool caller, speaks Australian, smallest reasoner, child safe and transparent on evil. They are
in this file's history; the models that attempted them keep their own pages.

The old tool-calling record asked only who was smallest. This one asks who is the smallest to **pass**: four checks
set before our model is read, the same for our models and everyone else's. They are the tool-calling checks of the
100M's release gate (`eval/flagship_100m_gate.py`), read from there so the book and the gate cannot disagree.

A record is **held** only when a signed reading passes every check, and **attempt** until then. The book never claims a
record it cannot show a receipt for. The site keeps a copy of `payload()` for when this API is unreachable
(`nothingup-site/src/data/record-book.json`); rebuild it with `python -m nothingup.viable.s4_intelligence.record_book`.
"""

from __future__ import annotations

import copy
import json

from nothingup.eval.flagship_100m_gate import mcp_standard

RECORD_ID = "mcp-tool-caller"
FLAGSHIP_KEY = "nothing-up/ned-kelly-100m"
FLAGSHIP_NAME = "Ned Kelly 100M"
FLAGSHIP_PARAMS = 103_093_157
FLAGSHIP_STATUS = "shipped (Charter v20 op70-soup)"

CLASS = {
    "name": "Nothing Up",
    "title": "The MCP Tool-Calling Record",
    "tagline": "One record: the smallest model that passes our MCP tool-calling standard."
    f" {FLAGSHIP_NAME}, our flagship, is {FLAGSHIP_STATUS} and openly posts its partial results.",
    "about": f"{FLAGSHIP_NAME} has {FLAGSHIP_PARAMS:,} parameters and is built to call MCP tools. She is"
    f" {FLAGSHIP_STATUS} (65.1B tokens, US$131.68 direct / US$229.84 all-in RTX 5090), going 9–0 on our"
    " Queensberry MCP bouts while remaining short of the full 4-check Record Book standard (full-set multi-turn"
    " reading still outstanding; nobody holds the record yet).",
    "sizes": [
        {
            "size": "100m",
            "ship": "Ned Kelly",
            "status": "sailing",
            "params": FLAGSHIP_PARAMS,
            "role": f"{FLAGSHIP_NAME}: shipped flagship built for offline MCP tool calling and strict JSON."
            " Pilot BFCL v4 readings: Live 15.0%, Multi-Turn 0.0%, Irrelevance 85.0%; 20-Tool Schema Needle 80.0%."
            " Record remains open ('attempt').",
        },
    ],
}

RECORDS = [
    {
        "n": 1,
        "id": RECORD_ID,
        "tab": "MCP tool calling",
        "title": "The world's smallest model that passes the MCP tool-calling standard",
        "one_line": "It picks the right tool from a long list, fills in the arguments exactly, keeps going over several"
        " turns, and makes no call when no tool fits.",
        "holder": f"Open. {FLAGSHIP_NAME} (103.1M parameters) is {FLAGSHIP_STATUS}; pilot readings clear Irrelevance"
        " (85.0%) but fall short on Schema Needle (80.0%), Live (15.0%), and Multi-Turn (0.0%).",
        "status": "attempt",
        "status_note": f"{FLAGSHIP_NAME} is {FLAGSHIP_STATUS} and posts 9–0 on Queensberry MCP bouts, but full-set"
        " two-seed certification has not cleared all four Record Book checks (BFCL v4 pilot: Live 15.0%, Multi-Turn"
        " 0.0%, Irrelevance 85.0%; Schema Needle 80.0%). Smaller models in the field have not passed all four either,"
        " so nobody holds this record yet.",
        "why": "Small models that call tools already exist, from 26 million parameters up. Calling one tool is not the"
        " same as working an MCP server, which offers many tools at once and expects exact arguments, several turns and"
        " some restraint. This record is for the smallest model that does all of it.",
        "bar": {
            "model": "The MCP tool-calling standard",
            "lab": "Nothing Up",
            "params": None,
            "source": "",
            "why": "Four checks, set before our model is read. A model has to pass all four; size only decides"
            " between models that pass.",
        },
        "standard": mcp_standard(),
        "methodology": [
            "**One test for everyone.** Our model and every other model get the same questions, the same tool"
            " descriptions and the same scorer.",
            "**Every question counts.** A record reading uses each test's full question set. A reading on a sample is a"
            " pilot and cannot pass a check.",
            "**Smaller models go first.** Every smaller model in the field is read before the record is claimed. If one"
            " passes, the record is theirs.",
            "**Two training runs.** The reading has to hold on two runs with different seeds, each with its receipt.",
            "**Our version of a public test.** Three of the checks use questions from UC Berkeley's Function-Calling"
            " Leaderboard (BFCL) with our own scorer, so they are not official BFCL scores and should not be compared"
            " with them.",
        ],
        "competitors": [
            {"name": "Needle (Cactus)", "lab": "Cactus Compute", "lab_key": "cactus", "params": 26_000_000,
             "note": "built only to call tools; in our earlier test it handled one tool and lost its place when a second"
             " was offered",
             "source": "https://huggingface.co/Cactus-Compute/needle"},
            {"name": "Needle 2", "lab": "Cactus Compute", "lab_key": "cactus", "params": 45_000_000,
             "note": "Needle's bigger successor", "source": "https://huggingface.co/Cactus-Compute/needle2"},
            {"name": "Falcon-H1-Tiny-Tool-Calling-90M", "lab": "TII", "lab_key": "tii", "params": 90_000_000,
             "note": "the closest to our size, and smaller; it both chats and calls tools",
             "source": "https://huggingface.co/tiiuae/Falcon-H1-Tiny-Tool-Calling-90M"},
            {"name": "FunctionGemma 270M", "lab": "Google", "lab_key": "google", "params": 270_000_000,
             "note": "Google's small tool caller for phones",
             "source": "https://huggingface.co/google/functiongemma-270m-it"},
            {"name": "Granite 4.0 350M", "lab": "IBM", "params": 350_000_000,
             "note": "the smallest model on our board above 70% on single-turn tool calls (18 December 2026)",
             "source": "https://huggingface.co/ibm-granite/granite-4.0-350m"},
        ],
    },
]

BOOK = {
    "rule": "The record is held only when a signed reading passes every check, with the ledger receipt and two seeds."
    " Until then it is an attempt, and the book says so.",
    "field": "The field is the small models published to call tools, linked to their own pages. Their makers' numbers"
    " are not on our tests until we read them.",
}


def payload() -> dict:
    """The book as the page reads it. It is the same with or without the ledger: a reading changes the record only
    when it is written here with its receipt."""
    return {
        "class": copy.deepcopy(CLASS),
        "records": copy.deepcopy(RECORDS),
        "book": dict(BOOK),
        "holder": {
            "ship": "Ned Kelly",
            "size": "100M",
            "run": FLAGSHIP_STATUS,
            "params": FLAGSHIP_PARAMS,
            "embedding": None,
        },
    }


if __name__ == "__main__":
    print(json.dumps(payload(), indent=2, ensure_ascii=False))
