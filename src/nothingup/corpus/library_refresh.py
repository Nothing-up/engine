"""Two passes over the Library document (ships/library/library-v1.json) after it is drawn, kept apart from the drawing
so they can be applied to the document as it stands without re-drawing it (and rewriting the lists a sailing voyage
reads):

* `split_general`: the General knowledge wing (28 November, Justin: "I'd like to have another category ... for General
  knowledge and move wikiepdia to it"). English's "Gutenberg Australia and Wikipedia" held two bodies of text in one
  list; Wikipedia moves to a wing of its own, Gutenberg Australia stays in English, each size's list split book by book.
* `charter_reading`: each size's figures as its latest charter reads them (28 November, Justin: "make sure that the
  makeup of the figures for the 400k, 7m and the current 70m training reflect their latest charters"). A selection the
  Library has drawn is not always what the charter reads: the 400k's and 7m's charters were rendered before the royal
  commissions, the conversation layers, caring and Voltaire were drawn. So each selection carries what its size's
  latest charter reads of it, matched book by book (a split list is still the same books), and the page counts that.

    PYTHONPATH=backend backend/.venv/bin/python -m thorp.library_refresh
"""

from __future__ import annotations

import collections
import csv
import json
import os
import sys
from pathlib import Path

from nothingup.corpus import library_doc
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

SPLIT_DIR = "lists/library-v1"
OLD = "gutenberg-australia-and-wikipedia"
GENERAL_SAID = ('Justin, 28 November: "I\'d like to have another category http://localhost:4321/library/wings for '
                'General knowledge and move wikiepdia to it"')
WIKI_SOURCES = {"wikipedia-en", "wikipedia-en-2026"}
GUTENBERG_AU = {
    "key": "gutenberg-australia", "name": "Gutenberg Australia",
    "about": "Gutenberg Australia's books: public domain in Australia and mostly not written by Australians (an author "
             "who passes the decade rule is read in Australian authors). Wikipedia, which shared its list, moved to "
             "General knowledge on 28 November.",
    "origin": "mixed", "language": "en"}
GENERAL = {
    "key": "general", "name": "General knowledge",
    "aim": "Know the world's facts: what things are, who people were and when things happened, as an encyclopaedia "
           "sets them down, each read at most four times.",
    "language": "en", "cap": 4}
WIKIPEDIA = {
    "key": "wikipedia", "name": "Wikipedia",
    "about": "English Wikipedia. The 70m reads a slice of Wikimedia's own dump of 1 November 2026, spread over its "
             "revision years, in place of the 2023 snapshot; the 400k and 7m read pages from both. Moved from the "
             "English wing on 28 November.",
    "origin": "mixed", "language": "en"}
# the list each small size's charter read before the Library drew it: what a split selection filled or gave back
BEFORE = {"400k": "lists/400k-mini-v1.csv", "7m": "lists/7m-aligned-v1.csv"}
# the share of reading each size aims General knowledge at, taken from English's 50% (28 November: an aim to confirm)
GENERAL_SHARE = 0.05


def _resolve(rel: str) -> list[str]:
    from nothingup.kernel import train_mlx as train

    ids, missing = train.gutenberg_resolver(rel)
    if missing:
        raise SystemExit(f"{rel}: {len(missing)} rows do not resolve")
    return ids


def _rows_ids(rel: str) -> list[tuple[dict, str]]:
    rows = list(csv.DictReader(paths.sized_list(paths.ROOT / "ships" / rel).open(encoding="utf-8")))
    ids = _resolve(rel)
    if len(ids) != len(rows):
        raise SystemExit(f"{rel}: {len(rows)} rows resolve to {len(ids)} books")
    return list(zip(rows, ids, strict=True))


def _write(rel: str, rows: list[dict]) -> None:
    p = paths.sized_list(paths.ROOT / "ships" / rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _books(ids: list[str]) -> dict[str, dict]:
    passport = _protocols.hook_proxy("passport_mod")

    out: dict[str, dict] = {}
    ids = list(dict.fromkeys(ids))
    for i in range(0, len(ids), 5000):
        out.update({r["id"]: r for r in passport._books(ids[i:i + 5000])})
    return out


def _weights(ids: list[str], tokeniser: str | None, meta: dict[str, dict]) -> dict[str, float]:
    """Each book's tokens in the selection's tokeniser: its shard where there is one, else its characters at the rate
    of the books that have one (0.25 a character when none has)."""
    from nothingup.corpus import shards

    got: dict[str, float] = {}
    short = []
    for b in ids:
        p = shards.shard_path(tokeniser, b) if tokeniser else None
        if p is not None and p.exists():
            got[b] = (os.path.getsize(p) - 128) / 2
        else:
            short.append(b)
    have_chars = sum(int(meta.get(b, {}).get("chars") or 0) for b in got)
    rate = sum(got.values()) / have_chars if have_chars else 0.25
    for b in short:
        got[b] = int(meta.get(b, {}).get("chars") or 0) * rate
    return got


def _share(whole: int, raw: dict[str, int]) -> dict[str, int]:
    """`whole` shared in proportion to `raw` (largest remainder), all to the larger side when `raw` is empty."""
    if not whole:
        return {k: 0 for k in raw}
    total = sum(raw.values())
    if not total:
        raw, total = {k: (1 if k == max(raw, key=raw.get) else 0) for k in raw}, 1
    exact = {k: whole * v / total for k, v in raw.items()}
    got = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - got[k], reverse=True)[: whole - sum(got.values())]:
        got[k] += 1
    return got


def split_general(doc: dict) -> dict:
    """Move Wikipedia out of English's "Gutenberg Australia and Wikipedia" into the General knowledge wing. A list
    whose books are all of one side stays as it is; a mixed list is split book by book into
    lists/library-v1/<size>/{gutenberg-australia,wikipedia}.csv. Each side's tokens are its share of the selection's,
    by book. Does nothing to a document already split."""
    english = next(w for w in doc["wings"] if w["key"] == "english")
    at = next((i for i, c in enumerate(english["collections"]) if c["key"] == OLD), None)
    if at is None:
        return doc
    old = english["collections"][at]
    ed = old["editions"][-1]
    sides: dict[str, dict] = {"gutenberg-australia": {}, "wikipedia": {}}
    every: dict[str, set[str]] = {"gutenberg-australia": set(), "wikipedia": set()}
    for size, sel in ed["selections"].items():
        parts = {"gutenberg-australia": ([], [], []), "wikipedia": ([], [], [])}  # (lists, rows to write, ids)
        for rel in sel["lists"]:
            pairs = _rows_ids(rel)
            meta = _books([b for _, b in pairs])
            side_of = {b: "wikipedia" if (meta.get(b, {}).get("source") in WIKI_SOURCES) else "gutenberg-australia"
                       for _, b in pairs}
            got = {side_of[b] for _, b in pairs}
            if len(got) == 1 and not rel.startswith(f"{SPLIT_DIR}/"):
                side = got.pop()
                parts[side][0].append(rel)
                parts[side][2].extend(b for _, b in pairs)
                continue
            for r, b in pairs:
                parts[side_of[b]][1].append(r)
                parts[side_of[b]][2].append(b)
        all_ids = [b for p in parts.values() for b in p[2]]
        meta = _books(all_ids)
        w = _weights(all_ids, sel.get("tokeniser"), meta)
        total_w = sum(w.values()) or 1
        before = set(_resolve(BEFORE[size])) if size in BEFORE else None
        before_src = _books(sorted(before)) if before else {}
        for side, (lists, rows, ids) in parts.items():
            if rows:
                rel = f"{SPLIT_DIR}/{size}/{side}.csv"
                _write(rel, rows)
                lists = [*lists, rel]
            if not ids:
                continue
            every[side].update(ids)
            new = {k: v for k, v in sel.items() if k not in ("lists", "books", "tokens", "filled_books", "given_back")}
            new.update(lists=lists, books=len(ids),
                       tokens=int(round((sel.get("tokens") or 0) * sum(w[b] for b in ids) / total_w)))
            if before is not None:  # what the size's earlier charter read of this side, against what it reads now
                mine = (lambda b, _bs=before_src: _bs.get(b, {}).get("source") in WIKI_SOURCES) if side == "wikipedia" else (
                    lambda b, _bs=before_src: _bs.get(b, {}).get("source") == "gutenberg-australia")
                if filled := sum(1 for b in ids if b not in before):
                    new["filled_books"] = filled
                if back := sum(1 for b in before if mine(b) and b not in set(ids)):
                    new["given_back"] = back
            sides[side][size] = new
        for k in ("filled_books", "given_back"):  # the drawing's own count, shared between the sides as recounted here
            whole = int(sel.get(k) or 0)
            raw = {sd: int(sides[sd].get(size, {}).get(k) or 0) for sd in sides}
            for sd, n in _share(whole, raw).items():
                if size in sides[sd]:
                    sides[sd][size].pop(k, None)
                    if n:
                        sides[sd][size][k] = n
    out_cols = []
    for side, base in (("gutenberg-australia", GUTENBERG_AU), ("wikipedia", WIKIPEDIA)):
        meta = _books(sorted(every[side]))
        src: collections.Counter = collections.Counter()
        for r in meta.values():
            src[r.get("source") or "unknown"] += int(r.get("chars") or 0)
        total = sum(src.values())
        out_cols.append({**base,
                         "sources": {k: round(v / total, 4) for k, v in src.most_common() if total and v / total >= 0.0005},
                         "chars": total,
                         "editions": [{"edition": ed["edition"], "made": ed["made"],
                                       "note": (ed.get("note") or "") + "; split from Gutenberg Australia and "
                                               "Wikipedia on 28 November, book by book", "selections": sides[side]}]})
    english["collections"][at] = out_cols[0]
    general = {**GENERAL, "collections": [out_cols[1]]}
    doc["wings"].insert(doc["wings"].index(english) + 1, general)
    for t in (doc.get("targets") or {}).values():
        if "general" not in t["shares"]:
            rest = {k: v for k, v in t["shares"].items() if k != "english"}
            t["shares"] = {"english": round(t["shares"]["english"] - GENERAL_SHARE, 4), "general": GENERAL_SHARE, **rest}
    return doc


# The History wing (28 November, Justin: "Happy with History being it's own wing, please update the UI accrodingly";
# decision 574): planned, not drawn. When a size draws it, its history books move out of the British Library and the
# American public domain (never copied); Hansard and Question Time stay where they are.
HISTORY_SAID = ('Justin, 28 November: "I alos like having more history included in the corpus and wings", then '
                '"Happy with History being it\'s own wing, please update the UI accrodingly"')
HISTORY = {
    "key": "history", "name": "History",
    "aim": "Know when and why things happened and how the past differs from now, from the histories and from those "
           "who were there, each read at most four times.",
    "language": "en", "cap": 4}
_PLANNED = "planned for the 300m (28 November): nothing drawn yet"
HISTORY_COLLECTIONS = [
    ("ancient-and-classical", "Ancient and classical", "Herodotus, Thucydides, Xenophon, Polybius, Livy, Tacitus, "
     "Suetonius, Josephus, Procopius, Ammianus and Plutarch's Lives, in clean public-domain English.", "elsewhere"),
    ("britain-and-europe", "Britain and Europe", "Gibbon, Hume, Macaulay, Green, Carlyle's French Revolution, Motley, "
     "Guizot, Michelet, Ranke, Mommsen, Bryce and Bede: the medieval world to Napoleon and after.", "britain-ireland"),
    ("the-americas", "The Americas", "Prescott, Parkman and the American histories, read once so the Americas do not "
     "outweigh the rest.", "north-america"),
    ("asia-africa-pacific", "Asia, Africa and the Pacific", "India, China, Japan, Africa and the Pacific, with South "
     "Africa (Theal, Plaatje's Native Life in South Africa) read beside Australia.", "mixed"),
    ("australias-past", "Australia's past", "The First Fleet's accounts (Collins, Tench, Phillip, Hunter, White), the "
     "explorers' journals (Flinders, Sturt, Mitchell, Eyre), Ernest Scott's Short History of Australia, Bonwick and "
     "Rusden, and a Trove slice. The nineteenth-century books on Aboriginal people carry a period-views note.",
     "australia"),
    ("the-primary-record", "The primary record", "Letters, journals, speeches and treaties from those who were there. "
     "Hansard and Question Time stay in Australia's own record and Chat.", "mixed"),
    ("history-of-science", "The history of science", "Whewell, Williams's History of Science and the histories of "
     "mathematics, medicine and invention.", "mixed"),
]
# Fred Emery, the 500m (decisions 562 and 605): her aims are the ones signed for the 300m on 28 November (decisions 573,
# 574, 576 and 579), carried to the 500m when the 300m retired on 10 December, until Justin signs the 500m's own
SIZE_500M = {"key": "500m", "params": 500_000_000,
             "note": "Fred Emery, the 500m: ~500B tokens read at 1,000 a parameter (decision 562), the Unified 32k "
                     "tokeniser (decision 573); the 300m's aims carried to her (decision 605); nothing drawn yet"}
TARGET_500M = {
    "said": ('Justin, 28 November, for the 300m: "nah it should be 1000 tokens per parameter", "yeah let\'s lock in '
             '32k for the 300m" and "Happy with History being it\'s own wing"; the shares are the ones put to him that '
             'day, History\'s 5% taken from English; then, of FineWeb-Edu, "wouldn\'t most of this move to general '
             'knowledge and history?" (decision 576): English 27, General knowledge 16, History 7'),
    "shares": {"english": 0.25, "general": 0.175, "history": 0.075, "safety": 0.05, "tools": 0.10, "reasoning": 0.18,
               "chat": 0.12, "who": 0.05}}
TARGET_500M["said"] += ('; then "so wouldn\'t legal corpus move out of english into knowlegde wing?" and "do it" '
                        '(decision 579): English 25, Knowledge 25, Knowledge by room History 30, Science 20, Society, '
                        'law and government 12, Health 10, Technology 10, Land, food, water and energy 10, Culture 8; '
                        'then, 10 December, "Yes, retire 300m" (decision 605): these aims carried to the 500m')
# a wing's rooms aimed within it (28 November, decision 579): the share of the wing's reading each room is aimed at
# 11 December (Justin: "Add four rooms"): Science and health split into Science and Health at decision 579's own
# figures (Science 20, Health 10); Robotics, Agriculture and Mining aimed at nothing until Justin sets their shares
ROOM_SHARES_500M = {"knowledge": {"history": 0.30, "science": 0.20, "health": 0.10, "society-law-culture": 0.20,
                                  "technology": 0.10, "robotics": 0.0, "land-food-water-energy": 0.10,
                                  "agriculture": 0.0, "mining": 0.0}}


def history_and_500m(doc: dict) -> dict:
    """Add the History wing (planned collections, no selections) after General knowledge, and the 500m's figures and
    aims on the `0.5B` size (the 300m's until 10 December, decision 605: a `300m` size is taken out); every other size
    aims History at 0 (its history is still read inside English). Idempotent."""
    five = any(w["key"] == "knowledge" for w in doc["wings"])  # the five wings (decision 577) hold History as a room
    if not five and not any(w["key"] == "history" for w in doc["wings"]):
        cols = [{"key": k, "name": n, "about": a, "origin": o, "language": "en",
                 "note": "Planned for the 300m (28 November): nothing drawn yet.",
                 "editions": [{"edition": 1, "made": "2026-11-28", "note": _PLANNED, "selections": {}}]}
                for k, n, a, o in HISTORY_COLLECTIONS]
        at = next((i for i, w in enumerate(doc["wings"]) if w["key"] == "general"), 0) + 1
        doc["wings"].insert(at, {**HISTORY, "collections": cols})
    sizes = {k: v for k, v in doc["sizes"].items() if k != "300m"}  # the 300m retired (decision 605)
    sizes["0.5B"] = {**sizes.get("0.5B", {}), **SIZE_500M}
    doc["sizes"] = sizes
    targets = doc.setdefault("targets", {})
    targets.pop("300m", None)
    targets["0.5B"] = {**TARGET_500M, "shares": dict(TARGET_500M["shares"])}  # by the eight: five_wings adds them up
    for w in doc["wings"]:  # a selection made for the 300m (the cybernetics, 29 November) is the 500m's now
        for c in w["collections"]:
            for ed in c.get("editions") or []:
                sel = ed.get("selections") or {}
                if "300m" in sel:
                    sel.setdefault("0.5B", sel.pop("300m"))
    if not five:
        for t in targets.values():
            t["shares"].setdefault("history", 0.0)
        order = [w["key"] for w in doc["wings"]]
        for t in targets.values():
            t["shares"] = {k: t["shares"][k] for k in order if k in t["shares"]}
    return doc


# The five wings, with rooms beneath them (28 November, Justin: "we also have 8 wings, I like having only 5 ... have a
# subcategory under wings", then "Yes, five with rooms"; decision 577). Wing -> (name, aim, language, rooms); a room is
# (key, name, about). The Conversation wing's rooms are its six kinds of talk (library_doc.CHAT_CATEGORIES).
FIVE_SAID = ('Justin, 28 November: "we also have 8 wings, I like having only 5, would we be able to consolidate wings '
             'and then have a subcategory under wings", then "Yes, five with rooms"')
FIVE: list[tuple[str, str, str, str, list[tuple[str, str, str]]]] = [
    # five rooms a wing (28 November, Justin: "for each wing, can you give me the 5 subcategories within each of them",
    # then "i love it, do it"; decision 580)
    ("english", "English", "Read and write Australian English: the country's own words, its press and its writers, and "
     "the world's books in English, each read at most four times.", "en-AU", [
        ("au-web", "The Australian web", "JoeyLLM's Australian pages, 2013 on: Australians writing for one another."),
        ("spoken-record", "Australia's spoken record", "Hansard's speeches and ICE-Australia's recorded speech: the "
         "country speaking."),
        ("press", "The Australian and New Zealand press", "Trove's newspapers and New Zealand's papers."),
        ("australian-literature", "Australian literature", "The Australian authors by the decade rule, and Gutenberg "
         "Australia."),
        ("worlds-books", "The world's books", "The British Library and the American public domain by category, and "
         "Common Corpus's English books."),
    ]),
    ("knowledge", "Knowledge", "Know what is true and what happened: the world's facts and its history, each read at "
     "most four times.", "en", [
        ("history", "History", "When and why things happened and how the past differs from now, from the histories and "
         "from those who were there."),
        # Science and health split in two, and Robotics, Agriculture and Mining added (11 December, Justin: "wouldn't
        # in here http://localhost:4321/library/wings we have a wing for robotics, agriculture, health and mining",
        # then "Add four rooms"): nine rooms, the one wing past decision 580's five
        ("science", "Science", "Life, the earth, physics, chemistry and space."),
        ("health", "Health", "The body, illness, medicines and care: MedlinePlus, the FDA's drug labels, the FHIR "
         "health-record standard, open medical papers and health questions."),
        ("society-law-culture", "Society, law and culture", "Law and the courts, government and economics, and beliefs, "
         "arts and ideas; Australia's own legal corpus."),
        ("technology", "Technology, computing and AI", "Machines, computing and language models: how the tools work and "
         "how to use them safely; engineers' and programmers' questions."),
        ("robotics", "Robotics", "Robots, drones and the software that runs them: ROS 2, PX4, ArduPilot, MAVLink, "
         "Gazebo and MuJoCo, robotics papers and builders' questions."),
        ("land-food-water-energy", "Land, food, water and energy", "The environment, water, waste and energy: what a "
         "community needs to look after itself, in Australia and South Africa."),
        ("agriculture", "Agriculture", "Farming, soils, crops, livestock and pests: the USDA's handbooks, open farm "
         "science and growers' questions."),
        ("mining", "Mining", "Minerals, mines and keeping miners safe: Geoscience Australia and the USGS, the Bureau of "
         "Mines and NIOSH, open mining papers and earth-science questions."),
    ]),
    ("skills", "Skills", "Think it through and get it done: the maths, the logic and the code right, the web understood, "
     "and the five browser tools called well.", "en-AU", [
        ("mathematics", "Mathematics", "From arithmetic to proof: the web's maths, the competition problems, the "
         "mathematicians, mathlib, ProofWiki and the open textbooks."),
        ("logic-and-reasoning", "Logic and reasoning", "Reasoning written out before the answer: the think traces, the "
         "logic engine and the worked lessons."),
        ("code", "Code", "Python and JavaScript: Stack-Edu and the programs the sandbox runs."),
        ("web-workings", "The web's workings", "What the tools act on: WHATWG, W3C, ECMA-262, MDN, the framework docs, "
         "the UI SDK and shadcn."),
        ("tool-calling", "Tool calling", "Calling the five browser tools and functions well: the episodes, the pages and "
         "the function-calling sets."),
    ]),
    ("conversation", "Conversation", "Hold a conversation in Australian English about what matters: the five kinds of "
     "talk she is for.", "en-AU", []),  # rooms: library_doc.CHAT_CATEGORIES, the five aimed at (CONVERSATION_ROOMS)
    ("character", "Character", "Know who she is, her name, her maker and her character, and keep people safe: rate "
     "content for an Australian audience and name harm and evil honestly.", "en-AU", [
        ("who-she-is", "Who she is", "Her name and maker: the house and class books."),
        ("character-compass", "Her character and compass", "The books behind her five traits, the compass, caring and "
         "Voltaire's wit."),
        ("authors-explained", "Her authors explained", "Lives and studies of the authors she reads: Boswell, Forster, "
         "Gaskell, Lewes, Tallentyre, Stephen and the English Men of Letters."),
        ("rating-declining", "Rating and declining", "Rating content for an Australian audience, and when to decline and "
         "when not to."),
        ("harm-children", "Harm, evil and keeping children safe", "On evil, the royal commissions, and a child's "
         "education and safety."),
    ]),
]
# the Conversation wing's rooms: the five kinds of talk aimed at; General talk, the floor, folds into Working together
CONVERSATION_NAMES = {"working-together": "Working together, and everyday talk"}
# a collection not yet sorted into a room (Wikipedia and FineWeb-Edu until they are labelled by subject) sits on the
# wing's holding shelf, outside its five rooms
UNSORTED = "unsorted"


def conversation_rooms() -> list[tuple[str, str, str]]:
    from nothingup.corpus import library_doc

    return [(k, CONVERSATION_NAMES.get(k, c["name"]), c["about"]) for k, c in library_doc.CHAT_CATEGORIES.items()
            if c.get("target", True)]


# the purpose (wing) each of the eight became, and the room each of their collections sits in where it is not the
# wing's one room
WING_OF = {"english": "english", "general": "knowledge", "history": "knowledge", "reasoning": "skills",
           "tools": "skills", "chat": "conversation", "safety": "character", "who": "character"}
ROOM_OF_WING = {"general": UNSORTED, "history": "history", "safety": "harm-children", "who": "character-compass"}
# a collection read for a wing other than its old wing's (28 November: the legal corpus, decision 579, and FineWeb-Edu,
# read for what it knows as decision 576 has it for the 300m, decision 580)
WING_OF_COLLECTION = {"australian-law": "knowledge", "open-education-web": "knowledge"}
ROOM_OF = {
    "australian-web": "au-web", "australias-record": "spoken-record", "australian-authors": "australian-literature",
    "gutenberg-australia": "australian-literature", "british-library": "worlds-books",
    "american-public-domain": "worlds-books", "australian-law": "society-law-culture", "wikipedia": UNSORTED,
    "open-education-web": UNSORTED,
    "maths": "mathematics", "maths-web": "mathematics", "think": "logic-and-reasoning", "logic": "logic-and-reasoning",
    "reasoning-lessons": "logic-and-reasoning", "reasoning-traces": "logic-and-reasoning", "code": "code",
    "js-programs": "code", "five-tool-episodes": "tool-calling", "ontology-episodes": "tool-calling", "pages": "tool-calling", "xlam": "tool-calling",
    "open-function-calling": "tool-calling", "function-calling": "tool-calling", "tool-traces": "tool-calling",
    "question-time": "governing", "hearings": "governing", "open-chat": "working-together",
    "people-talking": "working-together", "dialogues": "working-together", "chat": "working-together",
    "chat-marked": "working-together", "smoltalk": "working-together",
    "identity": "who-she-is", "character": "character-compass", "compass": "character-compass",
    "caring-more": "character-compass", "voltaire": "character-compass", "ratings": "rating-declining",
    "classification-decisions": "rating-declining", "open-safety": "rating-declining", "evil": "harm-children",
    "royal-commissions": "harm-children",
}

# the vertical packs on the shelves (11 December, Justin: "Add four rooms"): gathered 6 December
# (thorp/corpus/sources/verticals.py) and in the cloud copy, shelved in their rooms with nothing drawn yet. A room's
# non-commercial papers (cc-by-nc, lab use only) are a collection of their own, so a commercial draw can leave them.
# (wing, key, name, about, origin, language, sources)
VERTICAL_SAID = ('Justin, 11 December: "wouldn\'t in here http://localhost:4321/library/wings we have a wing for '
                 'robotics, agriculture, health and mining", then "Add four rooms"')
VERTICAL_COLLECTIONS: list[tuple[str, str, str, str, str, str, list[str]]] = [
    ("knowledge", "health-open", "Health, open to all", "MedlinePlus, the FDA's drug labels, the HL7 FHIR standard, "
     "openly licensed medical papers from Europe PMC, and the Health and Bioinformatics Stack Exchanges.", "mixed", "en",
     ["vert-health-openfda", "vert-health-medlineplus", "vert-health-fhir", "vert-health-epmc-cc-by",
      "vert-health-stackexchange"]),
    ("knowledge", "health-research-only", "Health papers, research only", "Europe PMC's non-commercial medical papers: "
     "lab use only, never the commercial arm's models.", "mixed", "en", ["vert-health-epmc-nc"]),
    ("knowledge", "engineering-questions", "Engineers' and programmers' questions", "The Engineering, Electronics, "
     "Computer Science, Cross Validated, GIS, Scientific Computing and Signal Processing Stack Exchanges.", "mixed", "en",
     ["kno-stackexchange-tech"]),
    ("knowledge", "robotics-open", "Robotics, open to all", "ROS 2, Nav2 and MoveIt 2, PX4 and ArduPilot, MAVLink, "
     "Gazebo, MuJoCo, Zephyr and MicroPython docs, openly licensed arXiv robotics papers, and the Robotics, Raspberry "
     "Pi and Arduino Stack Exchanges.", "mixed", "en",
     ["vert-robotics-ros2-docs", "vert-robotics-ros2-interfaces", "vert-robotics-px4-docs", "vert-robotics-mavlink",
      "vert-robotics-ardupilot-wiki", "vert-robotics-sim-rtos", "vert-robotics-stackexchange",
      "vert-robotics-arxiv-cc-by"]),
    ("knowledge", "robotics-research-only", "Robotics papers, research only", "arXiv's non-commercial robotics papers: "
     "lab use only, never the commercial arm's models.", "mixed", "en", ["vert-robotics-arxiv-nc"]),
    ("knowledge", "agriculture-open", "Agriculture, open to all", "The USDA's handbooks, openly licensed farm science "
     "from Europe PMC, and the Gardening Stack Exchange; the APVMA's register when it is gathered.", "mixed", "en",
     ["vert-ag-usda-handbooks", "vert-ag-epmc-cc-by", "vert-ag-stackexchange", "vert-ag-apvma"]),
    ("knowledge", "agriculture-research-only", "Agriculture papers, research only", "Europe PMC's non-commercial farm "
     "science: lab use only, never the commercial arm's models.", "mixed", "en", ["vert-ag-epmc-nc"]),
    ("knowledge", "mining-open", "Mining, open to all", "The USGS minerals volumes, the Bureau of Mines and NIOSH, "
     "Geoscience Australia's minerals pages, openly licensed mining papers, and the Earth Science Stack Exchange.",
     "mixed", "en",
     ["vert-mining-usgs", "vert-mining-usbm-niosh", "vert-mining-ga-au", "vert-mining-epmc-oa",
      "vert-mining-stackexchange", "vert-mining-omf"]),
    ("knowledge", "mining-research-only", "Mining papers, research only", "Europe PMC's non-commercial mining papers: "
     "lab use only, never the commercial arm's models.", "mixed", "en", ["vert-mining-epmc-nc"]),
    ("skills", "systems-code", "Systems code", "Stack-Edu's C, C++, Rust and shell: the code machines and robots run "
     "on.", "unknown", "code", ["stack-edu-c", "stack-edu-cpp", "stack-edu-rust", "stack-edu-shell"]),
]
VERTICAL_ROOM = {
    "health-open": "health", "health-research-only": "health", "engineering-questions": "technology",
    "robotics-open": "robotics", "robotics-research-only": "robotics", "agriculture-open": "agriculture",
    "agriculture-research-only": "agriculture", "mining-open": "mining", "mining-research-only": "mining",
    "systems-code": "code",
}
ROOM_OF.update(VERTICAL_ROOM)
_SHELVED = "shelved 11 December: gathered and in the cloud copy, nothing drawn yet"


def _source_chars(keys: list[str]) -> dict[str, int]:
    """Each source's characters in the register (0 for a source with nothing gathered)."""
    from sqlalchemy import text as sql

    with _protocols.get_hook("store_mod")().session() as s:
        rows = s.execute(sql("select source, coalesce(sum(chars), 0) from library.documents "
                             "where source = any(:keys) group by source"), {"keys": keys}).all()
    got = {k: int(n) for k, n in rows}
    return {k: got.get(k, 0) for k in keys}


def shelve_verticals(doc: dict, chars: dict[str, int] | None = None) -> dict:
    """Put the vertical packs' collections on their wings, each in its room (VERTICAL_ROOM), with its sources weighted
    by their characters in the register and nothing drawn. A collection already shelved keeps its editions and
    selections; only its name, about, sources and room are brought up to date. Runs on the five wings (after
    five_wings), and leaves each wing's collections in its rooms' order. Idempotent."""

    keys = sorted({k for *_, srcs in VERTICAL_COLLECTIONS for k in srcs})
    chars = chars if chars is not None else _source_chars(keys)
    by = {w["key"]: w for w in doc["wings"]}
    for wkey, key, name, about, origin, lang, srcs in VERTICAL_COLLECTIONS:
        w = by.get(wkey)
        if w is None:
            continue
        total = sum(chars.get(k, 0) for k in srcs)
        weights = {k: round(chars.get(k, 0) / total, 4) for k in srcs if total and chars.get(k, 0)}
        col = next((c for c in w["collections"] if c["key"] == key), None)
        if col is None:
            col = {"key": key, "editions": [{"edition": 1, "made": "2026-12-11", "note": _SHELVED, "selections": {}}],
                   "packing": "chunkable"}
            w["collections"].append(col)
        # its characters: what `sources` divides; here the whole of each source, since no ship has drawn from it
        col.update(name=name, about=about, origin=origin, language=lang, sources=weights, chars=total,
                   room=VERTICAL_ROOM[key], note=VERTICAL_SAID)
    for w in doc["wings"]:
        order = {r["key"]: i for i, r in enumerate(w.get("rooms") or [])}
        w["collections"].sort(key=lambda c: order.get(c.get("room"), len(order)))
    return doc


def room_of(old_wing: str, col: dict) -> str:
    """The room a collection of one of the eight old wings sits in among the five."""
    if col["key"] in ROOM_OF:
        return ROOM_OF[col["key"]]
    if old_wing == "chat":
        cat = (col.get("categories") or ["general"])[0]
        return "working-together" if cat == "general" else cat
    return ROOM_OF_WING.get(old_wing) or UNSORTED


def five_wings(doc: dict) -> dict:
    """Regroup the Library's wings as the five, each collection in its room, and add each size's aims up into the
    five (a size's aims written by the eight, as history_and_500m writes the 500m's, are added up too). Idempotent."""

    old = {w["key"]: w for w in doc["wings"]}
    if set(old) - {k for k, *_ in FIVE}:
        cols: dict[str, list[dict]] = {k: [] for k, *_ in FIVE}
        for wkey, w in old.items():
            for c in w["collections"]:
                new = WING_OF_COLLECTION.get(c["key"]) or WING_OF.get(wkey, wkey)
                c = {k: v for k, v in c.items() if k != "categories"}
                c["room"] = c.get("room") or room_of(wkey, {**c, "categories": next(
                    (x.get("categories") for x in w["collections"] if x["key"] == c["key"]), None)})
                cols[new].append(c)
        wings = []
        for key, name, aim, lang, rooms in FIVE:
            if key == "conversation":
                rooms = conversation_rooms()
            order = {r[0]: i for i, r in enumerate(rooms)}
            wings.append({"key": key, "name": name, "aim": aim, "language": lang, "cap": 4,
                          "rooms": [{"key": k, "name": n, "about": a} for k, n, a in rooms],
                          "collections": sorted(cols[key], key=lambda c: order.get(c["room"], len(order)))})
        doc["wings"] = wings
        doc["wings_said"] = FIVE_SAID
    else:
        _rooms_as_now(doc)
    for t in (doc.get("targets") or {}).values():
        if set(t["shares"]) - {k for k, *_ in FIVE}:
            summed: dict[str, float] = {k: 0.0 for k, *_ in FIVE}
            for k, v in t["shares"].items():
                summed[WING_OF.get(k, k)] += v
            t["was_shares"] = t["shares"]
            t["shares"] = {k: round(v, 4) for k, v in summed.items()}
    return doc


def _rooms_as_now(doc: dict) -> None:
    """A document already in the five wings takes the rooms as FIVE has them now: a wing's rooms are rewritten, a
    collection a wing other than its own now reads moves to it (the legal corpus to Knowledge, decision 579), and a
    collection whose room is gone takes the room ROOM_OF or its wing's catch-all gives it."""

    by = {w["key"]: w for w in doc["wings"]}
    for key, name, aim, lang, rooms in FIVE:
        w = by.get(key)
        if not w:
            continue
        if key == "conversation":
            rooms = conversation_rooms()
        w.update(name=name, aim=aim, language=lang, rooms=[{"key": k, "name": n, "about": a} for k, n, a in rooms])
    for c_key, to in WING_OF_COLLECTION.items():
        for w in doc["wings"]:
            hit = next((c for c in w["collections"] if c["key"] == c_key), None)
            if hit and w["key"] != to and to in by:
                w["collections"].remove(hit)
                by[to]["collections"].append(hit)
    for w in doc["wings"]:
        keys = [r["key"] for r in w["rooms"]]
        for c in w["collections"]:
            want = ROOM_OF.get(c["key"])
            if want in keys or want == UNSORTED:
                c["room"] = want
            elif c.get("room") not in keys:
                c["room"] = UNSORTED if w["key"] == "knowledge" else keys[0]
        order = {k: i for i, k in enumerate(keys)}
        w["collections"].sort(key=lambda c: order.get(c["room"], len(order)))
    t = (doc.get("targets") or {}).get("0.5B")
    if t is not None:
        t["room_shares"] = ROOM_SHARES_500M


def _latest(size: str, key: str) -> tuple[int, str, dict]:
    """A size's current charter version (its latest where none is current), its status, and the spec it renders (the
    rendered file where the store's render cannot be had). The current one, not the newest draft (9 December: the 70m's
    page read "latest charter, version 29" while drafts 30-32 sat above it; a draft is not what the ship reads)."""
    charter_render = _protocols.hook_proxy("charter_render_mod")
    charter_store = _protocols.hook_proxy("charter_store_mod")

    v = charter_store.current_version(size) or charter_store.latest_version(size)
    if v is None:
        raise LookupError(f"{size}: no charter")
    status = charter_store.version_row(size, v).get("status") or ""
    try:
        spec = charter_render.render(key, v)
    except Exception:  # noqa: BLE001 - a draft the renderer refuses: the spec written from it, if any
        f = paths.ROOT / "ships/specs/voyages" / f"{size}@c{v}.json"
        if not f.exists():
            raise
        spec = json.loads(f.read_text(encoding="utf-8"))
    return v, status, spec


def charter_reading(doc: dict, sizes: list[str] | None = None) -> dict:
    """Put on every selection what its size's latest charter reads of it: `charter_books` (its books the charter
    reads), `charter_tokens` (their unique tokens) and `charter_read` (tokens x the passes the charter reads each book
    at), and on the size the charter itself (`sizes.<size>.charter`). Matched by book, not by list."""
    purposes = _protocols.hook_proxy("purposes_mod")

    for size in sizes or [s for s in doc["sizes"] if any(c["editions"][-1]["selections"].get(s)
                                                         for w in doc["wings"] for c in w["collections"])]:
        try:
            v, status, spec = _latest(size, doc["sizes"][size]["key"])
        except Exception:  # noqa: BLE001 - a size with no charter yet (the 500m): its selections are counted as drawn
            continue
        passes: dict[str, float] = collections.defaultdict(float)
        for st in purposes.stages_of(spec):
            for b in _resolve(st["recipe"]):
                passes[b] += float(st["passes"])
        # A book the charter reads in two stages is read at both stages' passes (data.MixedStream gives each stage its
        # own stream: 70m@c29 reads 64 books 8x, On evil's scripture also in Character among them), and a list's
        # repeated row is read again. Its reading is shared among the collections that hold it, so no book is counted
        # twice across the page.
        sels = [(c["editions"][-1]["selections"].get(size)) for w in doc["wings"] for c in w["collections"]]
        ids_of = {id(sel): [b for rel in sel["lists"] for b in _resolve(rel)] for sel in sels if sel}
        holders = collections.Counter(b for ids in ids_of.values() for b in set(ids))
        held = set(holders)
        read = 0
        for sel in sels:
            if not sel:
                continue
            ids = ids_of[id(sel)]
            inside = [b for b in dict.fromkeys(ids) if b in passes]
            if not inside or sel.get("tokens") is None:
                sel.update(charter_books=len(inside), charter_tokens=0, charter_read=0)
                continue
            wt = _weights(list(dict.fromkeys(ids)), sel.get("tokeniser"), _books(ids))
            scale = sel["tokens"] / (sum(wt[b] for b in ids) or 1)  # its tokens count a repeated row each time
            sel.update(charter_books=len(inside),
                       charter_tokens=int(round(scale * sum(wt[b] for b in inside))),
                       charter_read=int(round(scale * sum(wt[b] * passes[b] / holders[b] for b in inside))))
            read += sel["charter_read"]
        unheld = sorted(set(passes) - held)
        doc["sizes"][size]["charter"] = {"version": v, "name": f"{size}@c{v}", "status": status,
                                         "tokens_read": read, "unheld_books": len(unheld)}
        if unheld:
            print(f"  {size}@c{v}: {len(unheld)} books it reads are in no collection: {unheld[:5]}", file=sys.stderr)
    return doc


def context_reading(doc: dict, sizes: list[str] | None = None) -> dict:
    """Populate `packing` on every collection and `<eos>`-span `by_context` histograms on every selection."""
    from nothingup.corpus import context_spans as cs

    caches: dict[str, cs.SpanBinCache] = {}
    sep_map: dict[str, tuple[int, ...] | None] = {}

    def _cache_for(tok_id: str | None) -> tuple[cs.SpanBinCache | None, tuple[int, ...] | None]:
        if not tok_id:
            return None, None
        if tok_id not in caches:
            caches[tok_id] = cs.SpanBinCache(tok_id)
            sep_map[tok_id] = cs._sep_ids_for(tok_id)
        return caches[tok_id], sep_map[tok_id]

    target_sizes = set(sizes) if sizes else None
    for w in doc["wings"]:
        for c in w["collections"]:
            c["packing"] = c.get("packing") or cs.packing_of(c["key"], w["key"])
            latest = c["editions"][-1]
            for size, sel in latest["selections"].items():
                if target_sizes is not None and size not in target_sizes:
                    continue
                ids: list[str] = []
                for rel in sel.get("lists") or []:
                    try:
                        ids.extend(_resolve(rel))
                    except Exception:  # noqa: BLE001
                        continue
                if not ids:
                    continue
                unique_ids = list(dict.fromkeys(ids))
                meta = _books(unique_ids)
                tok_id = sel.get("tokeniser")
                cache, sep_ids = _cache_for(tok_id)
                total_chars = sum(int(meta.get(b, {}).get("chars") or 0) for b in unique_ids)
                sel_tokens = int(sel.get("tokens") or 0)
                rate = (sel_tokens / total_chars) if (sel_tokens > 0 and total_chars > 0) else 0.25

                raw_bins = cs.empty_bins()
                any_estimated = False
                for b in unique_ids:
                    info = meta.get(b) or {}
                    b_bins, est = cs.book_span_bins(
                        b,
                        tok_id,
                        source=info.get("source"),
                        chars=info.get("chars"),
                        rate=rate,
                        sep_ids=sep_ids,
                        cache=cache,
                    )
                    any_estimated = any_estimated or est
                    cs.merge_bins(raw_bins, b_bins)

                raw_toks = sum(v["tokens"] for v in raw_bins.values())
                if raw_toks <= 0 and sel_tokens > 0:
                    raw_bins = cs.bins_from_lengths([sel_tokens])
                    raw_toks = sel_tokens
                    any_estimated = True

                # Scale bin token totals to match `sel["tokens"]` (and `charter_read` when present)
                by_ctx: dict[str, dict[str, int]] = {}
                target_toks = sel_tokens if sel_tokens > 0 else raw_toks
                tok_alloc = _share(target_toks, {k: raw_bins[k]["tokens"] for k in cs.BIN_KEYS})
                has_charter = "charter_read" in sel
                ch_alloc = (
                    _share(int(sel["charter_read"] or 0), {k: raw_bins[k]["tokens"] for k in cs.BIN_KEYS})
                    if has_charter
                    else None
                )
                for k in cs.BIN_KEYS:
                    entry: dict[str, int] = {"spans": int(raw_bins[k]["spans"]), "tokens": int(tok_alloc[k])}
                    if ch_alloc is not None:
                        entry["charter_read"] = int(ch_alloc[k])
                    by_ctx[k] = entry
                sel["by_context"] = by_ctx
                if any_estimated:
                    sel["spans_estimated"] = True
                else:
                    sel.pop("spans_estimated", None)

    for cache in caches.values():
        cache.save()
    return doc


def main() -> int:
    doc = library_doc.load()
    doc = context_reading(charter_reading(shelve_verticals(five_wings(history_and_500m(split_general(doc))))))
    if found := library_doc.problems(doc):
        print("the Library does not hold:\n  " + "\n  ".join(found), file=sys.stderr)
        return 1
    Path(library_doc.CURRENT).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    view = library_doc.view(doc)
    for size, r in view["reading"].items():
        if r["tokens_read"]:
            ch = doc["sizes"][size].get("charter") or {}
            print(f"  {size} ({ch.get('name')}, {ch.get('status')}): {r['tokens_read'] / 1e9:.2f}B read; " + ", ".join(
                f"{k} {v['share']:.1%}" for k, v in r["by_wing"].items() if v.get("share")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
