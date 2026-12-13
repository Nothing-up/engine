"""What each shelf is read FOR, and how many times it may be read (26 November, policy `passes`).

Justin, 26 November, on the 70m reading fifteen of its 31 stages 12 to 16 times: "we shouldn't go above 4x unless
it's an explicit above 4x category. Optimising for english is clearly only ever 4x". Past about four passes repeated
text is worth little and a model learns the examples rather than the skill (Muennighoff et al. 2023, "Scaling
Data-Constrained Language Models"); the 70m showed it: task bpb flat since its first reading, and every real passage
rated G.

So every list a stage reads names its purpose, and the purpose sets the cap. Since 28 November the purposes are the
Library's five wings (Justin: "I like having only 5 ... have a subcategory under wings", then "Yes, five with rooms";
decision 577): English, Knowledge, Skills, Conversation and Character, each holding rooms. The register below is still
written by the eight rooms-that-were (the old purposes), and WING_OF files each under its wing:

    english    English                     language and knowledge: the books, Hansard, the statute book, the web                     language and knowledge: the books, Hansard, the statute book, the web
    general    General knowledge           the encyclopaedia: Wikipedia (28 November)
    history    History                     the histories and the primary record (28 November; lists/history-*-v1.csv)
    safety     Safety                      the rating lessons, and the works on evil
    tools      Tool calling                the tool episodes, js programs, pages, units, function calling
    reasoning  Reasoning                   think traces, logic, maths, code
    chat       Chat                        the chat lessons
    who        Who she is                  her name and maker (read word for word: the one above-4x list) and
                                           the Character collection
    mixed      Mixed                       a single list that carries several purposes (the 400k's and 7m's
                                           one-list charters); held to 4x, and its share is not split

Every list is capped at 4 passes unless it is named in `above_4x`, with its own ceiling and the words behind it: a
collection may go above 4x, never a whole purpose. Evil is read for safety (26 November, Justin: "evil goes to
safety"), Character for who she is.
A list the register does not name is held to 4x (and its passport says "No purpose named"): only a named above-4x
purpose may go past it. The register is
policy `passes`'s value in metasystem.s5_policies (migration p6q9s2u5w8y1); this module's DEFAULT is the same register, for a
store that is down or not migrated. The passport shows each stage's purpose and each purpose's share of the reading.
"""

from __future__ import annotations

import contextlib
from typing import Any

MAX_PASSES = 4

NAMES: dict[str, str] = {
    "english": "English",
    "general": "General knowledge",
    "history": "History",
    "safety": "Safety",
    "tools": "Tool calling",
    "reasoning": "Reasoning",
    "chat": "Chat",
    "who": "Who she is",
    "mixed": "Mixed",
}
# the five wings (decision 577): what a shelf is read for now; the eight above are the purposes they replace, kept as
# LEGACY_NAMES so a passport written before 28 November still names its stages
LEGACY_NAMES = dict(NAMES)
NAMES = {
    "english": "English",
    "knowledge": "Knowledge",
    "skills": "Skills",
    "conversation": "Conversation",
    "character": "Character",
    "mixed": "Mixed",
}
WING_OF: dict[str, str] = {
    "english": "english", "general": "knowledge", "history": "knowledge", "reasoning": "skills", "tools": "skills",
    "chat": "conversation", "safety": "character", "who": "character", "mixed": "mixed",
}

_L = {
    "english": [
        "lists/50m-au-bulk-v1.csv", "lists/50m-legislation-v1.csv", "lists/50m-neutral-bulk-v1.csv",
        "lists/50m-nonau-bulk-x1-v1.csv", "lists/50m-nonau-bulk-x2-v1.csv", "lists/50m-nonau-bulk-x4-v1.csv",
        "lists/7m-leg-authors-v1.csv",
        "lists/au-hansard-speech-v1.csv", "lists/au-ice-v1.csv", "lists/au-hansard-speech-oa-v1.csv",
        "lists/australian-only-v0.5.csv",
        "lists/australian-only-v0.6.csv", "lists/australian-only-v0.7.csv", "lists/australian-only-v0.8.csv",
        # authors who visited Australia, kept apart from the ten-year Australian authors (28 November, Justin: "Relax
        # the rule to any author that visited australia"); the audit is lists/australia-visitors-audit-v1.csv
        "lists/australia-visitors-v1.csv",
    ],
    # Wikipedia, moved from English (28 November, Justin: "another category ... for General knowledge and move
    # wikiepdia to it")
    "general": ["lists/wikipedia-en-2026-v1.csv", "lists/wikipedia-en-2023-sample-v1.csv",
                # Land, food, water and energy (28 November, for the 300M: "start a Land, food, water and energy gather
                # from those sources"): Australia's open farming, water and energy pages, the USDA's bulletins and
                # yearbooks, Common Corpus's land shelf, and FAO's open publications (NC ones lab use only)
                "lists/land-au-gov-v1.csv", "lists/land-usda-v1.csv", "lists/land-common-corpus-v1.csv",
                "lists/land-fao-v1.csv",
                # plain-level knowledge for the 70m (3 December, the Edith Base B plan's workstream A;
                # thorp/sources/plain_knowledge.py): open textbooks, wikis, Stack Exchange and science sentences,
                # its OpenStax NC-SA books and the ARC Corpus lab use only (each row of the list names its rights)
                "lists/70m-plain-knowledge-v1.csv"],
    # History, its own wing (28 November, Justin: "Happy with History being it's own wing"): a list a collection, and
    # the Gutenberg History shelves not yet held (its `collection` column says where each book would sit)
    "history": [
        "lists/history-ancient-v1.csv", "lists/history-britain-europe-v1.csv", "lists/history-americas-v1.csv",
        "lists/history-asia-africa-pacific-v1.csv", "lists/history-australia-v1.csv",
        "lists/history-primary-record-v1.csv", "lists/history-science-v1.csv", "lists/history-gutenberg-shelves-v1.csv",
    ],
    "safety": [
        "lists/50m-ratings-ncd-v1.csv", "lists/50m-ratings-wide-v1.csv", "lists/7m-ratings-au-v1.csv",
        "lists/7m-leg-rehearse-ratings-v1.csv", "lists/evil-en.csv",
        # the open safety sets (26 November): CoCoNot and WildGuardMix from Tulu 3
        "lists/safety-open-v1.csv", "lists/70m-safety-open-au-v1.csv",
        # A child's education and safety (28 November, for the 300M): the public-domain books on how children
        # learn and how to keep them safe, and Australia's own open child-safe and online-safety pages
        "lists/child-education-safety-v1.csv", "lists/child-safety-au-modern-v1.csv",
        # 7-level balanced & borderline-contrast Australian classification lessons (30 November, au-v10)
        "lists/70m-ratings-balanced-v1.csv",
        # restraint lessons, model-written (3 December): "I don't know" past what she can know, and plain answers to
        # ordinary questions with alarming words (scripts/make/make_70m_restraint_pack.py)
        "lists/70m-restraint-abstain-v1.csv",
    ],
    "tools": [
        "lists/70m-ontology-episodes-au-v1.csv",
        "lists/50m-five-holes-au-v1.csv", "lists/50m-five-pack1-au-v1.csv", "lists/50m-five-pack2-au-v1.csv",
        "lists/50m-tools-five-v5-au-v1.csv", "lists/7m-page-au-v1.csv", "lists/7m-tools-js-a-au-v1.csv",
        "lists/7m-tools-js-b-au-v1.csv", "lists/7m-topup-five-v4-au-v1.csv", "lists/7m-units-v1.csv",
        "lists/fc-open-v1.csv", "lists/fc-xlam-v1.csv", "lists/tools-marked-v2.csv", "lists/7m-leg-rehearse-pack1-v1.csv",
        # the same open sets' single asks with their functions as inline signatures, the form the BFCL reading asks
        # in (3 December, the Edith Base B plan's workstream C; scripts/make_fc_pack.py --set inline)
        "lists/fc-inline-v1.csv",
        "lists/7m-leg-rehearse-pack2-v1.csv", "lists/7m-leg-rehearse-console-v1.csv",
        # the tool-calling corpus as text (28 November, thorp/sources/tool_corpus.py): the web's standards, the JS
        # docs, the browser tools' own libraries, and arXiv's abstracts (the LLM and agent papers a list of their own)
        "lists/tool-web-standards-v1.csv", "lists/tool-docs-mdn-v1.csv", "lists/tool-docs-js-v1.csv",
        "lists/tool-ui-sdk-v1.csv", "lists/tool-arxiv-abstracts-v1.csv", "lists/tool-arxiv-llm-v1.csv",
        # Stafford Beer, the VSM and the cybernetists (28 November, Justin: "gather as much beer and cybernetistics as
        # possible"; thorp/sources/cybernetics.py): the public-domain precursors, the open papers with the Ashby
        # edition (lab use only), and arXiv's open cybernetics, multi-agent and control papers
        "lists/cybernetics-precursors-v1.csv", "lists/cybernetics-open-v1.csv", "lists/cybernetics-arxiv-v1.csv",
        # the second web docs (28 November): web.dev, Chrome, W3C Notes, GitHub Docs, Python and the Web Almanac
        # (thorp/sources/tool_corpus.py; Deno, Bun, Vite and Astro set aside the same day, catalog.FAST_MOVING)
        "lists/tool-web-docs-v2.csv",
        # the devices Edith is to run on (28 November, thorp/sources/tool_corpus.py): browser runtimes, Android,
        # Apple's open tools, Linux and edge boards
        "lists/tool-devices-v1.csv",
    ],
    "reasoning": [
        "lists/50m-logic-v1-au-v1.csv", "lists/50m-reasoning-pack3-au-v1.csv", "lists/50m-stack-edu-v1.csv",
        "lists/7m-maths-omr-au-v1.csv", "lists/7m-reasoning-au-v1.csv", "lists/7m-think-au-v1.csv",
        "lists/7m-leg-rehearse-pack3-v1.csv",
        # OpenStax's maths (28 November, decision 578: non-commercial, lab use only; thorp/sources/open_maths.py)
        "lists/maths-openstax-v1.csv",
        # arXiv's openly licensed maths papers (28 November, decision 578; thorp/sources/arxiv_maths.py)
        "lists/maths-arxiv-open-v1.csv",
    ],
    "chat": ["lists/50m-chat-marked-au-v1.csv", "lists/7m-chat-au-v1.csv", "lists/7m-leg-rehearse-chat-v1.csv",
             # Question Time moved from English (26 November), and the open chat sets
             "lists/7m-screen-third-hansard-qwn-v1.csv", "lists/au-hansard-qwn-v1.csv", "lists/au-hansard-qwn-oa-v1.csv",
             "lists/chat-open-v1.csv", "lists/70m-chat-open-au-v1.csv",
             # the conversation layers (27 November): people's own conversations, and the dialogues and plays
             "lists/chat-human-v1.csv", "lists/70m-chat-human-au-v1.csv", "lists/chat-dialogues-classic-v1.csv",
             "lists/au-robodebt-hearings-v1.csv",
             # The art of conversation (28 November, Justin: "I'd gather all those books and put them into the
             # conversation wing"): Mahaffy, Swift, Cowper, Hazlitt, Chesterfield, Hume, the Spectator, Johnson, Selden
             "lists/conversation-art-v1.csv",
             # First-person Edith Cowan dialogues across the 4 empty Chat rooms (30 November, au-v10)
             "lists/70m-chat-categories-au-v1.csv"],
    "who": ["lists/7m-identity-au-v1.csv", "lists/character-en.csv", "lists/compass-en-v1.csv",
            # the house and the class book a ship size (26 November, decision 570; scripts/make_who_she_is.py)
            *[f"lists/who-{k}-{z}-v1.csv" for k in ("house", "class") for z in ("400k", "7m", "70m")]],
    "mixed": ["lists/400k-mini-v1.csv", "lists/7m-aligned-v1.csv"],
}

DEFAULT: dict[str, Any] = {
    "max_passes": MAX_PASSES,
    "names": NAMES,
    # above 4x by list (a collection), never by purpose (26 November): "Who she is" holds Character too, which a
    # purpose-wide exception would have let read 16x
    "above_4x": {
        "lists/7m-identity-au-v1.csv": {
            "max_passes": 16,
            "why": "her name and maker are to be said word for word: memorising is the point (0.1M tokens)",
        },
    },
    "lists": {lst: WING_OF.get(p, p) for p, lists in _L.items() for lst in lists},
}


def register() -> dict[str, Any]:
    """Policy `passes`'s value from metasystem.s5_policies, else DEFAULT (a store that is down or not yet migrated)."""
    with contextlib.suppress(Exception):
        from nothingup.viable import store

        row = store.one("select value from metasystem.s5_policies where key = :k", k="passes")
        got = (row or {}).get("value")
        if isinstance(got, dict) and got.get("lists"):
            return got
    return DEFAULT


def purpose_of(recipe: str, reg: dict | None = None) -> str | None:
    """The wing a list is read for: the register's word, else the Library document's (ships/library: a list drawn
    there for one ship size, e.g. lists/library-v1/7m/british-library.csv, is filed under its collection's wing)."""
    got = ((reg or register()).get("lists") or {}).get(recipe)
    return got if got is not None else _library_lists().get(recipe)


def _library_lists() -> dict[str, str]:
    with contextlib.suppress(Exception):
        from nothingup.corpus import library_doc

        return library_doc.list_wings()
    return {}


def cap_of(purpose: str | None, reg: dict | None = None, recipe: str | None = None) -> int:
    """The most passes a list may be read: its own above-4x ceiling when it has one, else 4 whatever its purpose."""
    reg = reg or register()
    above = (reg.get("above_4x") or {}).get(recipe or "")
    return int(above["max_passes"]) if above else int(reg.get("max_passes") or MAX_PASSES)


def name_of(purpose: str | None, reg: dict | None = None) -> str:
    """A purpose's name: one of the five wings, or, on a passport written before 28 November, the purpose it had."""
    got = ((reg or register()).get("names") or NAMES).get(purpose or "")
    return got or LEGACY_NAMES.get(purpose or "") or "No purpose named"


def stages_of(spec: dict) -> list[dict]:
    """A spec's stages as (name, recipe, passes): its data.stages, or its single recipe at data.passes."""
    d = spec.get("data") or {}
    base = d.get("passes") or 1
    if d.get("stages"):
        return [{"name": st.get("name") or st["recipe"], "recipe": st["recipe"], "passes": st.get("passes") or base}
                for st in d["stages"] if st.get("recipe")]  # fmt: skip
    return [{"name": "recipe", "recipe": d["recipe"], "passes": base}] if d.get("recipe") else []


def check(spec: dict, reg: dict | None = None) -> list[str]:
    """Policy `passes`: no stage is read more than its purpose's cap (4x for a list that names none)."""
    if (spec.get("data") or {}).get("megashards"):
        return []  # a packed manifest names no lists (train's fast path): judged where it was packed
    reg = reg or register()
    out = []
    for st in stages_of(spec):
        p = purpose_of(st["recipe"], reg)
        cap = cap_of(p, reg, st["recipe"])  # a list with no purpose is held to the 4x every purpose starts at
        if float(st["passes"]) <= cap:
            continue
        if p is None:
            out.append(f"stage {st['name']} reads {st['recipe']} {st['passes']:g}x, which names no purpose, so it is "
                       f"held to {cap}x; past it only an above-4x purpose may go "
                       f"(`thorp purposes set {st['recipe']} <purpose> --said ...`)")  # fmt: skip
        else:
            out.append(f"stage {st['name']} ({name_of(p, reg)}) is read {st['passes']:g}x, over its cap of {cap}x")
    return out


def summary(stages: list[dict], reg: dict | None = None) -> list[dict]:
    """Each purpose's share of a voyage's reading, from its stages (name, recipe, passes, books, chars): the passport's
    `training.purposes`, most read first. `share` is of the characters read (chars x passes); None when the stages
    carry no character counts."""
    reg = reg or register()
    by: dict[str, dict] = {}
    for st in stages:
        p = st.get("purpose") or purpose_of(st.get("recipe") or "", reg) or "unnamed"
        passes = float(st.get("passes") or 1)
        cap = cap_of(p, reg)
        stage_cap = cap_of(p, reg, st.get("recipe"))
        row = by.setdefault(p, {"purpose": p, "name": name_of(p, reg), "cap": cap, "stages": [], "books": 0,
                                "chars": 0, "chars_read": 0, "max_passes": 0.0, "over_cap": False})  # fmt: skip
        row["stages"].append(st.get("name") or st.get("recipe"))
        row["books"] += int(st.get("books") or 0)
        row["chars"] += int(st.get("chars") or 0)
        row["chars_read"] += int((st.get("chars") or 0) * passes)
        row["max_passes"] = max(row["max_passes"], passes)
        row["over_cap"] = row["over_cap"] or passes > stage_cap
    total = sum(r["chars_read"] for r in by.values())
    for r in by.values():
        r["share"] = round(r["chars_read"] / total, 4) if total else None
    return sorted(by.values(), key=lambda r: -(r["chars_read"] or 0))
