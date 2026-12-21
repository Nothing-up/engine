"""The Library's tree and where each document sits in it (12 December 2026).

Five wings, five rooms a wing, and below each room its bookcases (Justin, 12 December: "only 5 wings and then only 5
rooms under each wing", "I like bookcase"). The tree is about subject or purpose only; where a text came from, its
licence, its land and whether a model wrote it are filters on the books, never levels of the tree. Skills is text that
teaches doing (it runs or checks out); Knowledge is text about the world, practical or not.

A document sits in one or more bookcases (`library.document_bookcases`, migration l9u4s5o6t7m8), one of them its
primary home. The rules below place a whole source, a Dolma topic, or a title pattern; `place()` applies them and keeps
the rows a person or a classifier wrote. `coverage()` says what is still in no bookcase. A source whose documents are
mixed in subject (Wikipedia, FineWeb-Edu, the Stack Exchanges, ...) is NOT placed by source: `AWAITING` names them, and
the test lets only those stay unplaced until a classifier pass puts each document in its bookcase.

    uv run python scripts/make/library_tree.py seed | place | refresh | coverage
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import text

# --------------------------------------------------------------------------------------------------------------- tree

# wing key -> (name, about, [(room key, name, about, [(bookcase key, name)])])
TREE: dict[str, tuple[str, str, list[tuple[str, str, str, list[tuple[str, str]]]]]] = {
    "english": (
        "English",
        "Read and write Australian English: the country's own words, its press and its writers, and the world's English.",
        [
            (
                "australian-english",
                "Australian English",
                "The country's own words: its web, its spoken record, its press and its writers.",
                [
                    ("web", "The Australian web"),
                    ("spoken-record", "Australia's spoken record"),
                    ("press", "The Australian press"),
                    ("literature", "Australian literature"),
                ],
            ),
            (
                "literature",
                "Literature",
                "The world's books in English.",
                [
                    ("world-fiction", "World fiction"),
                    ("verse", "Verse"),
                    ("drama", "Drama"),
                    ("childrens-books", "Children's books"),
                    ("essays-and-letters", "Essays and letters"),
                    ("general-shelf", "The general shelf"),
                ],
            ),
            (
                "news-and-the-press",
                "News and the press",
                "Newspapers of the world, as they were printed.",
                [
                    ("british", "British"),
                    ("american", "American"),
                    ("new-zealand", "New Zealand"),
                    ("world", "The world's"),
                ],
            ),
            (
                "speech",
                "Speech",
                "What was said aloud and written down: parliaments, hearings, lectures and transcripts.",
                [
                    ("parliaments", "Parliaments"),
                    ("hearings-and-committees", "Hearings and committees"),
                    ("speeches-and-lectures", "Speeches and lectures"),
                    ("transcripts", "Transcripts"),
                ],
            ),
            (
                "everyday-writing",
                "Everyday writing",
                "How people write about their days: sport, food, travel, home, play and life.",
                [
                    ("sport", "Sport"),
                    ("food", "Food"),
                    ("travel", "Travel"),
                    ("home-and-hobbies", "Home and hobbies"),
                    ("entertainment-and-games", "Entertainment and games"),
                    ("life-and-style", "Life and style"),
                ],
            ),
        ],
    ),
    "knowledge": (
        "Knowledge",
        "Know what is true and what happened: the world's facts and its history.",
        [
            (
                "history",
                "History",
                "When and why things happened and how the past differs from now.",
                [
                    ("ancient-and-classical", "Ancient and classical"),
                    ("britain-and-europe", "Britain and Europe"),
                    ("the-americas", "The Americas"),
                    ("asia-africa-pacific", "Asia, Africa and the Pacific"),
                    ("australias-past", "Australia's past"),
                    ("primary-record", "The primary record"),
                    ("history-of-science", "The history of science"),
                    ("general-history", "History in general"),
                ],
            ),
            (
                "science-and-health",
                "Science and health",
                "The natural world, the body, illness, medicines and care.",
                [
                    ("physics-and-chemistry", "Physics and chemistry"),
                    ("life-sciences", "Life sciences"),
                    ("earth-and-space", "Earth and space"),
                    ("medicine-and-health", "Medicine and health"),
                    ("science-papers", "Science papers"),
                    ("science-on-the-web", "Science on the web"),
                ],
            ),
            (
                "society-law-culture",
                "Society, law and culture",
                "Law and the courts, government, economics, belief, the arts and schooling.",
                [
                    ("law", "Law"),
                    ("politics-and-government", "Politics and government"),
                    ("economics-and-business", "Economics and business"),
                    ("religion-and-belief", "Religion and belief"),
                    ("arts-and-design", "Arts and design"),
                    ("education-and-work", "Education and work"),
                    ("encyclopaedias-and-reference", "Encyclopaedias and reference"),
                ],
            ),
            (
                "technology",
                "Technology",
                "Machines, computing and how things are built, as writing about them.",
                [
                    ("computing-and-ai", "Computing and AI"),
                    ("electronics", "Electronics"),
                    ("industry-and-engineering", "Industry and engineering"),
                    ("transport", "Transport"),
                    ("robotics-research", "Robotics research"),
                ],
            ),
            (
                "the-land",
                "The land",
                "Farming, mining, water, energy and the places they happen.",
                [
                    ("agriculture", "Agriculture"),
                    ("mining", "Mining"),
                    ("water", "Water"),
                    ("energy", "Energy"),
                    ("environment-and-geography", "Environment and geography"),
                ],
            ),
        ],
    ),
    "skills": (
        "Skills",
        "Think it through and get it done: the maths, the logic and the code right, the web understood, the tools called well.",
        [
            (
                "mathematics",
                "Mathematics",
                "Maths done and explained, from word problems to proofs.",
                [
                    ("maths-on-the-web", "Maths on the web"),
                    ("model-written-maths", "Model-written maths"),
                    ("maths-textbooks", "Maths textbooks"),
                    ("word-problems", "Word problems"),
                ],
            ),
            (
                "logic-and-reasoning",
                "Logic and reasoning",
                "Arguments that hold and chains of thought that check out.",
                [
                    ("logic-engine", "The logic engine"),
                    ("reasoning-traces", "Reasoning traces"),
                    ("reasoning-lessons", "Reasoning lessons"),
                ],
            ),
            (
                "code",
                "Code",
                "Programs and the writing that teaches them.",
                [
                    ("python", "Python"),
                    ("javascript", "JavaScript"),
                    ("systems-code", "C, C++, Rust and shell"),
                    ("other-languages", "Other languages"),
                    ("programmers-writing", "Programmers' questions and guides"),
                    ("interface-standards", "Interface standards"),
                ],
            ),
            (
                "tools-and-the-web",
                "Tools and the web",
                "The five browser tools, function calling, how the web works, and the machines she runs on.",
                [
                    ("five-browser-tools", "The five browser tools"),
                    ("function-calling", "Function calling"),
                    ("tool-traces", "Tool traces"),
                    ("how-the-web-works", "How the web works"),
                    ("linux-and-small-boxes", "Linux and small boxes"),
                ],
            ),
            (
                "robotics-and-machines",
                "Robotics and machines",
                "How to build and fly robots: ROS 2, PX4, ArduPilot, MAVLink and the simulators.",
                [
                    ("ros2", "ROS 2"),
                    ("px4-and-ardupilot", "PX4 and ArduPilot"),
                    ("mavlink", "MAVLink"),
                    ("simulators", "Simulators"),
                    ("builders-questions", "Builders' questions"),
                ],
            ),
        ],
    ),
    "conversation": (
        "Conversation",
        "Hold a conversation in Australian English about what matters.",
        [
            (
                "everyday-talk",
                "Everyday talk",
                "People talking to each other, and to a model.",
                [
                    ("chat-lessons", "Chat lessons"),
                    ("people-talking", "People talking"),
                    ("open-chat", "Open chat"),
                ],
            ),
            (
                "questions-and-answers",
                "Questions and answers",
                "A question asked and answered.",
                [
                    ("qa-pairs", "Question and answer pairs"),
                    ("forum-questions", "Forum questions"),
                ],
            ),
            (
                "discussion-and-debate",
                "Discussion and debate",
                "People arguing a point out.",
                [
                    ("wikipedia-talk", "Wikipedia talk pages"),
                    ("github-threads", "GitHub threads"),
                ],
            ),
            (
                "dialogue",
                "Dialogue",
                "Plays, interviews and dialogues written down.",
                [
                    ("plays", "Plays"),
                    ("interviews", "Interviews"),
                    ("philosophical-dialogues", "Philosophical dialogues"),
                ],
            ),
            (
                "what-she-talks-about",
                "What she talks about",
                "The five kinds of talk she is for.",
                [
                    ("working-together", "Working together, and everyday talk"),
                    ("learning-about-nothing-up", "Learning about Nothing Up and language models"),
                    ("present-against-history", "The present against history"),
                    ("governing", "Modes of governing"),
                    ("self-sufficiency", "Self-sufficiency"),
                ],
            ),
        ],
    ),
    "character": (
        "Character",
        "Know who she is, her name, her maker and her character, and keep people safe.",
        [
            (
                "who-she-is",
                "Who she is",
                "Her name, her maker, her character.",
                [("identity", "Identity")],
            ),
            (
                "character-and-compass",
                "Her character and compass",
                "Her character, caring and wit.",
                [
                    ("character", "Character"),
                    ("compass", "The compass"),
                    ("caring-more", "Caring, read further"),
                    ("voltaire", "Voltaire's wit"),
                ],
            ),
            (
                "authors-explained",
                "Her authors explained",
                "The authors she reads, explained.",
                [("explanations", "Explanations")],
            ),
            (
                "rating-and-declining",
                "Rating and declining",
                "Rate content for an Australian audience and decline what she should.",
                [
                    ("ratings", "The rating lessons"),
                    ("classification-decisions", "The Classification Board's decisions"),
                    ("open-safety", "Open safety"),
                ],
            ),
            (
                "harm-evil-children",
                "Harm, evil and keeping children safe",
                "Name harm and evil honestly and keep children safe.",
                [
                    ("evil", "On evil"),
                    ("royal-commissions", "The royal commissions"),
                    ("child-safety", "Child safety"),
                ],
            ),
        ],
    ),
    "irish": (
        "Irish",
        "Read and write Gaeilge and Hiberno-English: the Irish web, Vicipéid, the Oireachtas and statute book, bilingual parallel corpora, literature and instruction.",
        [
            (
                "gaeilge-web",
                "Gaeilge on the web",
                "Cleaned, commercial-clean web prose in Irish (HPLT 2.0 and FineWeb-2 gle_Latn).",
                [
                    ("hplt-ga", "HPLT 2.0 Irish"),
                    ("fineweb2-ga", "FineWeb-2 Irish"),
                ],
            ),
            (
                "reference-and-encyclopaedias",
                "Reference and Vicipéid",
                "Encyclopaedic and reference prose in Gaeilge.",
                [
                    ("wikipedia-ga", "Vicipéid (Irish Wikipedia)"),
                ],
            ),
            (
                "parliament-and-law",
                "Parliament and law",
                "Official Irish parliamentary debates (Oireachtas) and statutory text (Irish Statute Book and Bunreacht na hÉireann).",
                [
                    ("oireachtas-ga", "Oireachtas (Gaeilge)"),
                    ("irish-statute-book", "Irish Statute Book & Bunreacht"),
                ],
            ),
            (
                "parallel-and-literature",
                "Parallel texts and literature",
                "English-Irish parallel translations (EU / OPUS) and pre-1955 public-domain Irish literature.",
                [
                    ("opus-parallel-ga-en", "EU & OPUS Parallel (EN-GA)"),
                    ("irish-literature", "Irish public-domain literature"),
                ],
            ),
            (
                "bilingual-instruction",
                "Bilingual instruction and tools",
                "First-party Apache-2.0 bilingual Gaeilge and Hiberno-English SFT, tool-calling, structured extraction and restraint.",
                [
                    ("irish-sft-tools", "Gaeilge & Hiberno-English SFT & tools"),
                ],
            ),
        ],
    ),
}


def bookcase_keys() -> set[str]:
    """Every bookcase's key, "<wing>/<room>/<bookcase>"."""
    return {
        f"{w}/{r}/{b}"
        for w, (_, _, rooms) in TREE.items()
        for r, _, _, bcs in rooms
        for b, _ in bcs
    }


def tree_problems() -> list[str]:
    """What is wrong with the shape: six wings, five rooms a wing, at least one bookcase a room, no repeated key."""
    out: list[str] = []
    if len(TREE) != 6:
        out.append(f"{len(TREE)} wings, not 6")
    seen: set[str] = set()
    for w, (_, _, rooms) in TREE.items():
        if len(rooms) != 5:
            out.append(f"wing {w} has {len(rooms)} rooms, not 5")
        for r, _, _, bcs in rooms:
            if not bcs:
                out.append(f"room {w}/{r} has no bookcase")
            for b, _ in bcs:
                k = f"{w}/{r}/{b}"
                if k in seen:
                    out.append(f"bookcase {k} is named twice")
                seen.add(k)
    return out


def tree_document() -> dict:
    """The tree as a JSON document (ships/library/tree-v1.json): the page builds read the wings and rooms from it, so a
    room added here gets its page. `export` in scripts/make/library_tree.py writes it; a test keeps the two equal."""
    return {
        "schema": "library-tree-1",
        "wings": [
            {
                "key": w,
                "name": name,
                "about": about,
                "rooms": [
                    {
                        "key": r,
                        "name": rname,
                        "about": rabout,
                        "bookcases": [{"key": b, "name": bname} for b, bname in bcs],
                    }
                    for r, rname, rabout, bcs in rooms
                ],
            }
            for w, (name, about, rooms) in TREE.items()
        ],
    }


def seed(s) -> dict[str, int]:
    """Write the tree's rows (upsert), inside a store session `s`. Returns the counts."""
    nw = nr = nb = 0
    for wi, (w, (wname, wabout, rooms)) in enumerate(TREE.items()):
        s.execute(
            text(
                "insert into library.wings (key, name, about, ordinal) values (:k, :n, :a, :o) "
                "on conflict (key) do update set name = excluded.name, about = excluded.about, ordinal = excluded.ordinal"
            ),
            {"k": w, "n": wname, "a": wabout, "o": wi},
        )
        nw += 1
        for ri, (r, rname, rabout, bcs) in enumerate(rooms):
            rk = f"{w}/{r}"
            s.execute(
                text(
                    "insert into library.rooms (key, wing_key, name, about, ordinal) values (:k, :w, :n, :a, :o) "
                    "on conflict (key) do update set wing_key = excluded.wing_key, name = excluded.name, "
                    "about = excluded.about, ordinal = excluded.ordinal"
                ),
                {"k": rk, "w": w, "n": rname, "a": rabout, "o": ri},
            )
            nr += 1
            for bi, (b, bname) in enumerate(bcs):
                s.execute(
                    text(
                        "insert into library.bookcases (key, room_key, name, ordinal) values (:k, :r, :n, :o) "
                        "on conflict (key) do update set room_key = excluded.room_key, name = excluded.name, "
                        "ordinal = excluded.ordinal"
                    ),
                    {"k": f"{rk}/{b}", "r": rk, "n": bname, "o": bi},
                )
                nb += 1
    return {"wings": nw, "rooms": nr, "bookcases": nb}


# --------------------------------------------------------------------------------------------------------- placement

AU = "english/australian-english"
LIT = "english/literature"
NEWS = "english/news-and-the-press"
SPEECH = "english/speech"
EVERY = "english/everyday-writing"
HIST = "knowledge/history"
SCI = "knowledge/science-and-health"
SOC = "knowledge/society-law-culture"
TECH = "knowledge/technology"
LAND = "knowledge/the-land"
MATH = "skills/mathematics"
LOGIC = "skills/logic-and-reasoning"
CODE = "skills/code"
TOOLS = "skills/tools-and-the-web"
ROBO = "skills/robotics-and-machines"
TALK = "conversation/everyday-talk"
QA = "conversation/questions-and-answers"
DEBATE = "conversation/discussion-and-debate"
DIAL = "conversation/dialogue"
ABOUT = "conversation/what-she-talks-about"
CHAR = "character/character-and-compass"
EXPLAIN = "character/authors-explained"
RATE = "character/rating-and-declining"
HARM = "character/harm-evil-children"


@dataclass(frozen=True)
class Put:
    """One bookcase a document is put in: its key, whether it is the primary home, and how sure the rule is."""

    bookcase: str
    primary: bool = True
    confidence: float = 0.9


def P(bookcase: str, confidence: float = 0.9) -> Put:  # a primary home
    return Put(bookcase, True, confidence)


def S(bookcase: str, confidence: float = 0.9) -> Put:  # a second home
    return Put(bookcase, False, confidence)


# A whole source goes where its documents belong. A confidence under 0.5 says "the nearest bookcase, to be refined".
SOURCE_RULES: dict[str, list[Put]] = {
    # English
    "australian-web-5b": [P(f"{AU}/web")],
    "australian-web-1b": [P(f"{AU}/web")],
    "hansard": [P(f"{AU}/spoken-record")],
    "hansard-speech": [P(f"{AU}/spoken-record")],
    "ice-aus": [P(f"{AU}/spoken-record")],
    "nt-hansard": [P(f"{AU}/spoken-record")],
    "pm-transcripts": [P(f"{AU}/spoken-record")],
    "pc-hearings": [P(f"{AU}/spoken-record"), S(f"{SPEECH}/hearings-and-committees")],
    "rc-hearings": [
        P(f"{AU}/spoken-record"),
        S(f"{SPEECH}/hearings-and-committees"),
        S(f"{HARM}/royal-commissions"),
    ],
    "gutenberg-australia": [P(f"{AU}/literature", 0.7)],
    "trove": [P(f"{AU}/press"), S(f"{HIST}/australias-past")],
    "slnsw": [P(f"{HIST}/australias-past"), S(f"{AU}/literature", 0.6)],
    "slv": [P(f"{HIST}/australias-past"), S(f"{AU}/literature", 0.6)],
    "slq": [P(f"{HIST}/australias-past"), S(f"{AU}/press", 0.6)],
    "gutenberg": [P(f"{LIT}/general-shelf", 0.3)],
    "common-pile-pre-1929": [P(f"{LIT}/general-shelf", 0.3)],
    "blbooks": [P(f"{LIT}/general-shelf", 0.3)],
    "archive": [P(f"{LIT}/general-shelf", 0.3)],
    "faded-page": [P(f"{LIT}/general-shelf", 0.3)],
    "common-pile-loc": [P(f"{LIT}/general-shelf", 0.3)],
    "us-pd-news": [P(f"{NEWS}/american")],
    "americanstories": [P(f"{NEWS}/american")],
    "chronicling-america": [P(f"{NEWS}/american")],
    "common-pile-uk-hansard": [P(f"{SPEECH}/parliaments")],
    "scottish-parliament": [P(f"{SPEECH}/parliaments")],
    "oireachtas": [P(f"{SPEECH}/parliaments")],
    "ni-assembly": [P(f"{SPEECH}/parliaments")],
    "govinfo-chrg": [P(f"{SPEECH}/hearings-and-committees")],
    "uk-committee-evidence": [P(f"{SPEECH}/hearings-and-committees")],
    "scotus-arguments": [P(f"{SPEECH}/hearings-and-committees")],
    "common-pile-youtube": [P(f"{SPEECH}/transcripts")],
    "nasa-oral-history": [P(f"{SPEECH}/transcripts")],
    "fomc": [P(f"{SPEECH}/transcripts")],
    # Knowledge
    "perseus-greek": [P(f"{HIST}/ancient-and-classical")],
    "perseus-latin": [P(f"{HIST}/ancient-and-classical")],
    "cdli": [P(f"{HIST}/ancient-and-classical")],
    "etcsl": [P(f"{HIST}/ancient-and-classical")],
    "incunabula": [P(f"{HIST}/primary-record")],
    "museum": [P(f"{HIST}/primary-record")],
    "open-australian-legal": [P(f"{SOC}/law")],
    "legislation": [P(f"{SOC}/law")],
    "legislation-text": [P(f"{SOC}/law")],
    "cultural-icons": [P(f"{SOC}/arts-and-design"), S(f"{AU}/literature", 0.6)],
    "kno-stackexchange-tech": [P(f"{TECH}/computing-and-ai", 0.6), S(f"{QA}/forum-questions")],
    "kno-generics": [P(f"{SCI}/medicine-and-health")],
    "kno-arc-corpus": [P(f"{SCI}/science-on-the-web", 0.7)],
    "arc-corpus": [P(f"{SCI}/science-on-the-web", 0.7)],
    "vert-health-openfda": [P(f"{SCI}/medicine-and-health")],
    "vert-health-medlineplus": [P(f"{SCI}/medicine-and-health")],
    "vert-health-stackexchange": [P(f"{SCI}/medicine-and-health"), S(f"{QA}/forum-questions")],
    "vert-health-epmc-cc-by": [P(f"{SCI}/medicine-and-health"), S(f"{SCI}/science-papers")],
    "vert-health-epmc-nc": [P(f"{SCI}/medicine-and-health"), S(f"{SCI}/science-papers")],
    "taught-health": [P(f"{SCI}/medicine-and-health")],
    "vert-robotics-arxiv-cc-by": [P(f"{TECH}/robotics-research")],
    "vert-robotics-arxiv-nc": [P(f"{TECH}/robotics-research")],
    "taught-robotics": [P(f"{ROBO}/builders-questions"), S(f"{TECH}/robotics-research")],
    "land-daff": [P(f"{LAND}/agriculture")],
    "land-qld": [P(f"{LAND}/agriculture")],
    "land-fao-by": [P(f"{LAND}/agriculture")],
    "land-fao-nc": [P(f"{LAND}/agriculture")],
    "land-usda": [P(f"{LAND}/agriculture")],
    "vert-ag-usda-handbooks": [P(f"{LAND}/agriculture")],
    "vert-ag-epmc-cc-by": [P(f"{LAND}/agriculture")],
    "vert-ag-epmc-nc": [P(f"{LAND}/agriculture")],
    "vert-ag-apvma": [P(f"{LAND}/agriculture")],
    "vert-ag-stackexchange": [P(f"{LAND}/agriculture"), S(f"{QA}/forum-questions")],
    "taught-agriculture": [P(f"{LAND}/agriculture")],
    "land-ga": [P(f"{LAND}/mining")],
    "vert-mining-usgs": [P(f"{LAND}/mining")],
    "vert-mining-usbm-niosh": [P(f"{LAND}/mining")],
    "vert-mining-ga-au": [P(f"{LAND}/mining")],
    "vert-mining-epmc-oa": [P(f"{LAND}/mining")],
    "vert-mining-epmc-nc": [P(f"{LAND}/mining")],
    "vert-mining-omf": [P(f"{LAND}/mining")],
    "vert-mining-stackexchange": [P(f"{LAND}/mining"), S(f"{QA}/forum-questions")],
    "taught-mining": [P(f"{LAND}/mining")],
    "cyber-ashby-intro": [P(f"{SCI}/science-papers", 0.8)],
    "cyber-arxiv-cc0": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-arxiv-cc-by": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-arxiv-cc-by-sa": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-arxiv-cc-by-nc-sa": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-papers-cc0": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-papers-cc-by": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-papers-cc-by-sa": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-papers-cc-by-nc": [P(f"{SCI}/science-papers", 0.6)],
    "cyber-papers-cc-by-nc-sa": [P(f"{SCI}/science-papers", 0.6)],
    "tool-arxiv-abstracts": [P(f"{SCI}/science-papers")],
    # Intellectual forums, open peer review & technical mailing lists (15 December, sources/forums.py)
    "for-se-maths-logic": [P(f"{MATH}/maths-on-the-web"), S(f"{LOGIC}/reasoning-lessons", 0.7), S(f"{QA}/forum-questions")],
    "for-se-sciences": [P(f"{LAND}/environment-and-geography"), S(f"{SCI}/science-on-the-web"), S(f"{QA}/forum-questions")],
    "for-se-humanities-gov": [
        P(f"{SOC}/politics-and-government", 0.7),
        S(f"{HIST}/general-history", 0.6),
        S(f"{ABOUT}/governing", 0.6),
        S(f"{CHAR}/character", 0.6),
        S(f"{QA}/forum-questions"),
    ],
    "for-open-peer-review": [P(f"{LOGIC}/reasoning-lessons", 0.8), S(f"{SCI}/science-papers")],
    "for-biostars": [P(f"{SCI}/life-sciences"), S(f"{SCI}/medicine-and-health", 0.7), S(f"{QA}/forum-questions")],
    "for-discourse-rust": [P(f"{CODE}/systems-code"), S(f"{TECH}/computing-and-ai"), S(f"{DEBATE}/github-threads", 0.6)],
    "for-discourse-python": [P(f"{CODE}/python"), S(f"{TECH}/computing-and-ai"), S(f"{DEBATE}/github-threads", 0.6)],
    "for-discourse-ethresearch": [P(f"{LOGIC}/reasoning-lessons", 0.8), S(f"{TECH}/computing-and-ai"), S(f"{MATH}/maths-on-the-web", 0.6)],
    "for-ml-ietf": [P(f"{TOOLS}/how-the-web-works"), S(f"{TECH}/computing-and-ai")],
    "for-ml-w3c": [P(f"{TOOLS}/how-the-web-works"), S(f"{TECH}/computing-and-ai")],
    "for-ml-python": [P(f"{CODE}/python"), S(f"{TECH}/computing-and-ai")],
    "for-ml-lkml": [P(f"{CODE}/systems-code"), S(f"{TOOLS}/linux-and-small-boxes"), S(f"{TECH}/computing-and-ai")],
    # Commercial Model Context Protocol (MCP) corpus (15 December, sources/mcp_corpus.py)
    "tool-mcp-spec": [P(f"{CODE}/interface-standards"), S(f"{TOOLS}/function-calling"), S(f"{TOOLS}/how-the-web-works", 0.7)],
    "tool-mcp-docs": [P(f"{TOOLS}/function-calling"), S(f"{CODE}/interface-standards"), S(f"{TOOLS}/how-the-web-works", 0.7)],
    "tool-mcp-extensions": [P(f"{CODE}/interface-standards"), S(f"{TOOLS}/function-calling"), S(f"{TECH}/computing-and-ai", 0.6)],
    "tool-mcp-sdks": [P(f"{TOOLS}/function-calling"), S(f"{CODE}/interface-standards"), S(f"{CODE}/programmers-writing", 0.6)],
    "for-mcp-discussions": [P(f"{CODE}/interface-standards"), S(f"{DEBATE}/github-threads"), S(f"{TOOLS}/function-calling", 0.7)],
    # MCP 100M v2 tool-use datasets (18 December 2026): the calling format, worked tool traces and the
    # reasoning inside them are three different skills, so they sit on three different shelves. A whole
    # source here is one kind of practice; the subject of the page is how to call a tool, not its weather
    # or its weather API's line of business.
    "mcp-glaive-v2": [P(f"{TOOLS}/function-calling"), S(f"{TOOLS}/tool-traces")],
    "mcp-hermes-reasoning": [
        P(f"{LOGIC}/reasoning-traces"),
        S(f"{TOOLS}/tool-traces"),
        S(f"{TOOLS}/function-calling"),
    ],
    "mcp-apigen-60k": [P(f"{TOOLS}/function-calling")],
    "mcp-apis-guru-openapi": [
        P(f"{CODE}/interface-standards"),
        S(f"{TOOLS}/function-calling", 0.8),
    ],
    "mcp-swe-smith": [
        P(f"{TOOLS}/tool-traces"),
        S(f"{CODE}/programmers-writing", 0.7),
    ],
    "mcp-toolace": [P(f"{TOOLS}/function-calling"), S(f"{TOOLS}/tool-traces")],
    "mcp-nestful": [P(f"{TOOLS}/tool-traces"), S(f"{TOOLS}/function-calling")],
    "mcp-toucan-qwen3": [P(f"{TOOLS}/tool-traces"), S(f"{TOOLS}/function-calling", 0.8)],
    "mcp-toucan-kimi": [P(f"{TOOLS}/tool-traces"), S(f"{TOOLS}/function-calling", 0.8)],
    "mcp-toucan-sft": [P(f"{TOOLS}/tool-traces"), S(f"{TOOLS}/function-calling", 0.8)],
    "mcp-synth-universal": [
        P(f"{TOOLS}/tool-traces"),
        S(f"{LOGIC}/reasoning-traces", 0.7),
        S(f"{TOOLS}/function-calling", 0.8),
    ],
    "mcp-synth-longctx-4k8k": [P(f"{TOOLS}/tool-traces"), S(f"{TOOLS}/function-calling", 0.8)],
    # Common Pile v0.1 high-value expansion (15 December, sources/common_pile_open.py)
    "common-pile-arxiv": [P(f"{SCI}/science-papers"), S(f"{MATH}/maths-on-the-web", 0.5)],
    "common-pile-pubmed": [P(f"{SCI}/medicine-and-health"), S(f"{SCI}/life-sciences"), S(f"{SCI}/science-papers")],
    "common-pile-pes2o": [P(f"{SCI}/science-papers")],
    "common-pile-uspto": [P(f"{TECH}/industry-and-engineering"), S(f"{TECH}/electronics", 0.6)],
    "common-pile-caselaw": [P(f"{SOC}/law"), S(f"{LOGIC}/reasoning-lessons", 0.6)],
    "common-pile-usgpo": [P(f"{SOC}/politics-and-government"), S(f"{SOC}/economics-and-business", 0.6)],
    "common-pile-regulations": [P(f"{SOC}/politics-and-government"), S(f"{SOC}/law", 0.7)],
    "common-pile-bhl": [P(f"{SCI}/life-sciences"), S(f"{LAND}/environment-and-geography", 0.7)],
    "common-pile-peps": [P(f"{CODE}/python"), S(f"{CODE}/interface-standards", 0.7)],
    "common-pile-pdr": [P(f"{LIT}/essays-and-letters"), S(f"{HIST}/general-history", 0.7)],
    "common-pile-news": [P(f"{NEWS}/world")],
    "common-pile-wikimedia-extra": [P(f"{SOC}/encyclopaedias-and-reference")],
    # Open knowledge, formal proof, standards & ANZ sovereign expansion (15 December, sources/open_knowledge_expansion.py)
    "tool-rust-rfcs": [P(f"{CODE}/systems-code"), S(f"{CODE}/interface-standards", 0.7)],
    "maths-isabelle-afp": [P(f"{MATH}/maths-on-the-web"), S(f"{LOGIC}/logic-engine", 0.8)],
    "maths-oeis": [P(f"{MATH}/maths-on-the-web")],
    "sci-nasa-ntrs": [P(f"{SCI}/earth-and-space"), S(f"{TECH}/industry-and-engineering"), S(f"{SCI}/science-papers")],
    "sci-nist-pubs": [P(f"{TECH}/computing-and-ai"), S(f"{CODE}/interface-standards", 0.7), S(f"{TECH}/industry-and-engineering", 0.6)],
    "gov-nz-legislation": [P(f"{SOC}/law")],
    "gov-au-pc-reports": [P(f"{SOC}/economics-and-business"), S(f"{SOC}/politics-and-government", 0.7)],
    "kno-wiktionary": [P(f"{SOC}/encyclopaedias-and-reference")],
    "kno-mit-ocw": [P(f"{SOC}/education-and-work"), S(f"{SCI}/science-on-the-web", 0.6)],
    # English-only expansion (17-18 December, sources/english_expansion.py). These sources are single-subject
    # (or a single genre) as a whole: statutes, prices, biomedical preprints, and the public-domain English
    # books. FineWeb, the four open-textbook/book/article collections and Wikisource are packed multi-subject
    # volumes: `PACKED_MULTI_SUBJECT_SOURCES` sends them through topic_repack, with fallbacks below.
    "standard-ebooks": [P(f"{LIT}/general-shelf", 0.5)],
    "us-federal-register": [P(f"{SOC}/law"), S(f"{SOC}/politics-and-government", 0.6)],
    "us-ecfr": [P(f"{SOC}/law")],
    "us-code-en": [P(f"{SOC}/law")],
    "eu-regulations-en": [P(f"{SOC}/law"), S(f"{SOC}/politics-and-government", 0.7)],
    "uk-legislation-en": [P(f"{SOC}/law"), S(f"{SOC}/politics-and-government", 0.7)],
    "worldbank-okr-en": [P(f"{SOC}/economics-and-business"), S(f"{SOC}/politics-and-government", 0.6)],
    "oecd-economic-outlook-en": [P(f"{SOC}/economics-and-business")],
    "abs-cpi-en": [P(f"{SOC}/economics-and-business")],
    "epmc-oa-en-cc-by": [P(f"{SCI}/medicine-and-health"), S(f"{SCI}/science-papers")],
    "biorxiv-en-cc-by": [P(f"{SCI}/life-sciences"), S(f"{SCI}/science-papers")],
    "medrxiv-en-cc-by": [P(f"{SCI}/medicine-and-health"), S(f"{SCI}/science-papers")],
    # Skills
    "finemath": [P(f"{MATH}/maths-on-the-web")],
    "finemath-3": [P(f"{MATH}/maths-on-the-web")],
    "maths-mathlib4": [P(f"{MATH}/maths-on-the-web")],
    "maths-proofwiki": [P(f"{MATH}/maths-on-the-web")],
    "maths-arxiv-cc0": [P(f"{MATH}/maths-on-the-web", 0.8), S(f"{SCI}/science-papers", 0.6)],
    "maths-arxiv-cc-by": [P(f"{MATH}/maths-on-the-web", 0.8), S(f"{SCI}/science-papers", 0.6)],
    "maths-arxiv-cc-by-sa": [P(f"{MATH}/maths-on-the-web", 0.8), S(f"{SCI}/science-papers", 0.6)],
    "maths-arxiv-cc-by-nc-sa": [P(f"{MATH}/maths-on-the-web", 0.8), S(f"{SCI}/science-papers", 0.6)],
    "openmathreasoning": [P(f"{MATH}/model-written-maths")],
    "dolma3-cranemath": [P(f"{MATH}/model-written-maths")],
    "dolma3-cranemath-c37": [P(f"{MATH}/model-written-maths")],
    "dolma3-megamatt": [P(f"{MATH}/model-written-maths")],
    "dolma3-math-books": [P(f"{MATH}/maths-textbooks")],
    "dolma3-math-books-c37": [P(f"{MATH}/maths-textbooks")],
    "maths-hott": [P(f"{MATH}/maths-textbooks")],
    "maths-judson": [P(f"{MATH}/maths-textbooks")],
    "maths-beezer": [P(f"{MATH}/maths-textbooks")],
    "maths-hefferon": [P(f"{MATH}/maths-textbooks")],
    "maths-openstax": [P(f"{MATH}/maths-textbooks")],
    "maths-stacks": [P(f"{MATH}/maths-textbooks")],
    "tinygsm": [P(f"{MATH}/word-problems")],
    "reasoning-traces": [P(f"{LOGIC}/reasoning-traces"), S(f"{TOOLS}/tool-traces", 0.5)],
    "dolma3-qwq-traces": [P(f"{LOGIC}/reasoning-traces")],
    "dolma3-qwq-traces-c37": [P(f"{LOGIC}/reasoning-traces")],
    "common-pile-code-python": [P(f"{CODE}/python")],
    "common-pile-code-javascript": [P(f"{CODE}/javascript")],
    "common-pile-code-typescript": [P(f"{CODE}/javascript")],
    "common-pile-code-c": [P(f"{CODE}/systems-code")],
    "common-pile-code-cpp": [P(f"{CODE}/systems-code")],
    "common-pile-code-go": [P(f"{CODE}/systems-code")],
    "common-pile-code-rust": [P(f"{CODE}/systems-code")],
    "common-pile-code-shell": [P(f"{CODE}/systems-code")],
    "common-pile-code-java": [P(f"{CODE}/other-languages")],
    "stack-edu-python": [P(f"{CODE}/python")],
    "stack-edu-javascript": [P(f"{CODE}/javascript")],
    "dolma3-cranecode": [P(f"{CODE}/python")],
    "dolma3-cranecode-c37": [P(f"{CODE}/python")],
    "stack-edu-c": [P(f"{CODE}/systems-code")],
    "stack-edu-cpp": [P(f"{CODE}/systems-code")],
    "stack-edu-rust": [P(f"{CODE}/systems-code")],
    "stack-edu-shell": [P(f"{CODE}/systems-code")],
    "stack-edu-sql": [P(f"{CODE}/other-languages")],
    "tool-python-docs": [P(f"{CODE}/python")],
    "tool-github-docs": [P(f"{CODE}/programmers-writing")],
    "vert-health-fhir": [P(f"{CODE}/interface-standards")],
    "function-calling-open": [P(f"{TOOLS}/function-calling")],
    "hermes-function-calling": [P(f"{TOOLS}/function-calling")],
    "tool-whatwg": [P(f"{TOOLS}/how-the-web-works")],
    "tool-w3c": [P(f"{TOOLS}/how-the-web-works")],
    "tool-w3c-notes": [P(f"{TOOLS}/how-the-web-works")],
    "tool-mdn": [P(f"{TOOLS}/how-the-web-works")],
    "tool-webdev": [P(f"{TOOLS}/how-the-web-works")],
    "tool-chrome-dev": [P(f"{TOOLS}/how-the-web-works")],
    "tool-web-almanac": [P(f"{TOOLS}/how-the-web-works")],
    "tool-ecma262": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-eloquent-js": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-nodejs": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-react": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-typescript": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-v8": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-vue": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-deno": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-bun": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-astro": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-ui-sdk": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-shadcn": [P(f"{TOOLS}/how-the-web-works"), S(f"{CODE}/javascript")],
    "tool-vite": [P(f"{TOOLS}/how-the-web-works")],
    "tool-svelte": [P(f"{TOOLS}/how-the-web-works")],
    "tool-transformers-js": [P(f"{TOOLS}/how-the-web-works")],
    # target edge machines (28 November; gathered 12 December): Linux and the small boxes
    "tool-linux-docs": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-man-pages": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-arch-wiki": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-debian-handbook": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-ubuntu-desktop": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-raspberry-pi": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-llama-cpp": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-android": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-swift": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-litert": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-mlx": [P(f"{TOOLS}/linux-and-small-boxes")],
    "tool-coremltools": [P(f"{TOOLS}/linux-and-small-boxes")],
    "vert-robotics-ros2-docs": [P(f"{ROBO}/ros2")],
    "vert-robotics-ros2-interfaces": [P(f"{ROBO}/ros2")],
    "vert-robotics-px4-docs": [P(f"{ROBO}/px4-and-ardupilot")],
    "vert-robotics-ardupilot-wiki": [P(f"{ROBO}/px4-and-ardupilot")],
    "vert-robotics-mavlink": [P(f"{ROBO}/mavlink")],
    "vert-robotics-sim-rtos": [P(f"{ROBO}/simulators")],
    "vert-robotics-stackexchange": [P(f"{ROBO}/builders-questions"), S(f"{QA}/forum-questions")],
    # Conversation
    "hansard-qwn": [P(f"{ABOUT}/governing"), S(f"{AU}/spoken-record")],
    "robodebt-hearings": [
        P(f"{ABOUT}/governing"),
        S(f"{AU}/spoken-record"),
        S(f"{HARM}/royal-commissions"),
    ],
    "smol-smoltalk": [P(f"{TALK}/open-chat")],
    "chat-open": [P(f"{TALK}/open-chat")],
    "chat-human": [P(f"{TALK}/people-talking")],
    "common-pile-ubuntu-irc": [P(f"{TALK}/people-talking")],
    "dolma3-nemotron-qa": [P(f"{QA}/qa-pairs")],
    "dolma3-nemotron-qa-c37": [P(f"{QA}/qa-pairs")],
    "dolma3-wiki-rcqa": [P(f"{QA}/qa-pairs")],
    "dolma3-wiki-rcqa-c37": [P(f"{QA}/qa-pairs")],
    "common-pile-stackexchange": [P(f"{QA}/forum-questions")],
    "kno-stackexchange": [P(f"{QA}/forum-questions", 0.5)],
    "wikipedia-talk": [P(f"{DEBATE}/wikipedia-talk")],
    "common-pile-github-threads": [P(f"{DEBATE}/github-threads")],
    "annomi": [P(f"{DIAL}/interviews")],
    # Character
    "au-identity": [P("character/who-she-is/identity")],
    "wikisource": [P(f"{CHAR}/character", 0.5)],
    "restraint-taught": [P(f"{CHAR}/compass")],
    "au-ratings": [P(f"{RATE}/ratings")],
    "ratings-ncd": [P(f"{RATE}/classification-decisions")],
    "safety-open": [P(f"{RATE}/open-safety")],
    "royal-commissions": [P(f"{HARM}/royal-commissions")],
    "esafety": [P(f"{HARM}/child-safety")],
    "childsafety": [P(f"{HARM}/child-safety")],
    # Character wing expansion — Levers 2-5 + South African TRC (15 December)
    "char-au-inquiries": [
        P(f"{HARM}/royal-commissions"),
        S(f"{SOC}/politics-and-government", 0.7),
        S(f"{AU}/spoken-record", 0.6),
    ],
    "char-us-tribunals-oversight": [
        P(f"{HARM}/evil"),
        S(f"{HIST}/primary-record", 0.8),
        S(f"{SOC}/law", 0.7),
    ],
    "char-uk-inquiries": [
        P(f"{HARM}/royal-commissions"),
        S(f"{SOC}/politics-and-government", 0.7),
    ],
    "char-intl-human-rights": [
        P(f"{HARM}/evil"),
        S(f"{CHAR}/compass", 0.8),
        S(f"{SOC}/law", 0.8),
    ],
    "char-za-trc-report": [
        P(f"{HARM}/evil"),
        S(f"{HARM}/royal-commissions", 0.8),
        S(f"{HIST}/asia-africa-pacific", 0.7),
    ],
    "char-za-trc-hearings": [
        P(f"{HARM}/evil"),
        S(f"{HARM}/royal-commissions", 0.8),
        S(f"{SPEECH}/hearings-and-committees", 0.7),
    ],
    "char-za-trc-decisions": [
        P(f"{HARM}/evil"),
        S(f"{CHAR}/compass", 0.7),
        S(f"{SOC}/law", 0.8),
    ],
    "char-oa-ethics-philosophy": [
        P(f"{CHAR}/compass"),
        S(f"{CHAR}/character", 0.7),
    ],
    "char-open-philosophy-books": [
        P(f"{CHAR}/character"),
        S(f"{CHAR}/compass", 0.8),
        S(f"{EXPLAIN}/explanations", 0.6),
    ],
    "char-wikisource-character": [
        P(f"{CHAR}/character"),
        S(f"{EXPLAIN}/explanations", 0.7),
        S(f"{CHAR}/voltaire", 0.6),
    ],
    "char-se-character-forums": [
        P(f"{CHAR}/caring-more"),
        S(f"{CHAR}/character", 0.7),
        S(f"{QA}/forum-questions", 0.7),
    ],
    "char-safety-wildjailbreak": [
        P(f"{RATE}/open-safety"),
        S(f"{CHAR}/compass", 0.6),
    ],
    "char-safety-aegis": [
        P(f"{RATE}/open-safety"),
        S(f"{RATE}/ratings", 0.6),
    ],
    "char-safety-pku-nc": [P(f"{RATE}/open-safety")],
    "char-who-she-is-synth": [P("character/who-she-is/identity")],
    "char-traits-dialogues": [
        P(f"{CHAR}/character"),
        S(f"{RATE}/open-safety", 0.7),
    ],
    "char-ratings-synth": [P(f"{RATE}/ratings")],
    "char-authors-explained": [
        P(f"{EXPLAIN}/explanations"),
        S(f"{CHAR}/character", 0.7),
    ],
    "char-moral-reasoning": [
        P(f"{CHAR}/compass"),
        S(f"{HARM}/evil", 0.7),
    ],
    # Bertrand Russell compliant sources (15 December, sources/bertrand_russell.py)
    "uk-hansard-lords-russell": [
        P(f"{SPEECH}/parliaments"),
        S(f"{SPEECH}/speeches-and-lectures", 0.9),
        S(f"{CHAR}/compass", 0.7),
    ],
    "oa-bertrand-russell": [
        P(f"{EXPLAIN}/explanations"),
        S(f"{CHAR}/compass", 0.8),
        S("skills/logic-and-reasoning/reasoning-lessons", 0.7),
    ],
    # Irish (Gaeilge) & Hiberno-English commercial-clean wing (21 December, sources/irish_sources.py)
    "irish-hplt-ga": [P("irish/gaeilge-web/hplt-ga")],
    "irish-fineweb2-ga": [P("irish/gaeilge-web/fineweb2-ga")],
    "irish-wikipedia-ga": [P("irish/reference-and-encyclopaedias/wikipedia-ga")],
    "irish-oireachtas-ga": [P("irish/parliament-and-law/oireachtas-ga"), S(f"{SPEECH}/parliaments", 0.8)],
    "irish-statute-book": [P("irish/parliament-and-law/irish-statute-book"), S(f"{SOC}/law", 0.8)],
    "irish-opus-parallel-ga-en": [P("irish/parallel-and-literature/opus-parallel-ga-en")],
    "irish-pd-literature": [P("irish/parallel-and-literature/irish-literature"), S(f"{LIT}/general-shelf", 0.8)],
    "irish-sft-bilingual-v1": [
        P("irish/bilingual-instruction/irish-sft-tools"),
        S(f"{TALK}/chat-lessons", 0.8),
        S(f"{TOOLS}/function-calling", 0.8),
    ],
}

# Dolma 3's mix names each shard for its WebOrganizer topic (common_crawl-health, olmocr_science_pdfs-health): the
# topic places the volume. A topic with two homes puts the volume in both.
DOLMA_SOURCE = "dolma3-mix-150b"
# The English-only expansion's `dolma3-mix-6t` is the same mix under its new source key: its shard names carry the
# same WebOrganizer topics, so the topic and family rules must see both sources.
DOLMA_SOURCES = (DOLMA_SOURCE, "dolma3-mix-6t")
DOLMA_TOPICS: dict[str, list[Put]] = {
    "art_and_design": [P(f"{SOC}/arts-and-design")],
    "crime_and_law": [P(f"{SOC}/law")],
    "education_and_jobs": [P(f"{SOC}/education-and-work")],
    "electronics_and_hardware": [P(f"{TECH}/electronics")],
    "entertainment": [P(f"{EVERY}/entertainment-and-games")],
    "fashion_and_beauty": [P(f"{EVERY}/life-and-style")],
    "finance_and_business": [P(f"{SOC}/economics-and-business")],
    "food_and_dining": [P(f"{EVERY}/food")],
    "games": [P(f"{EVERY}/entertainment-and-games")],
    "health": [P(f"{SCI}/medicine-and-health")],
    "history_and_geography": [P(f"{HIST}/general-history")],
    "home_and_hobbies": [P(f"{EVERY}/home-and-hobbies")],
    "industrial": [P(f"{TECH}/industry-and-engineering")],
    "literature": [P(f"{LIT}/essays-and-letters", 0.6)],
    "politics": [P(f"{SOC}/politics-and-government")],
    "religion": [P(f"{SOC}/religion-and-belief")],
    "science_math_and_technology": [
        P(f"{SCI}/science-on-the-web", 0.6),
        S(f"{MATH}/maths-on-the-web", 0.5),
    ],
    "social_life": [P(f"{EVERY}/life-and-style")],
    "software": [P(f"{TECH}/computing-and-ai")],
    "software_development": [P(f"{CODE}/programmers-writing")],
    "sports_and_fitness": [P(f"{EVERY}/sport")],
    "transportation": [P(f"{TECH}/transport")],
    "travel_and_tourism": [P(f"{EVERY}/travel")],
}
# the olmOCR science PDFs are papers: their science_math_and_technology topic is the papers' bookcase
DOLMA_PDF_OVERRIDES: dict[str, list[Put]] = {
    "science_math_and_technology": [
        P(f"{SCI}/science-papers", 0.7),
        S(f"{MATH}/maths-on-the-web", 0.5),
    ],
}
# the other families in the mix (the part of the shard name before the first "-")
DOLMA_FAMILIES: dict[str, list[Put]] = {
    "stack_edu-Python": [P(f"{CODE}/python")],
    "stack_edu-JavaScript": [P(f"{CODE}/javascript")],
    "stack_edu-TypeScript": [P(f"{CODE}/javascript")],
    "stack_edu-C": [P(f"{CODE}/systems-code")],
    "stack_edu-Cpp": [P(f"{CODE}/systems-code")],
    "stack_edu-Rust": [P(f"{CODE}/systems-code")],
    "stack_edu-Shell": [P(f"{CODE}/systems-code")],
    "stack_edu-Go": [P(f"{CODE}/systems-code")],
    "stack_edu-Java": [P(f"{CODE}/other-languages")],
    "stack_edu-CSharp": [P(f"{CODE}/other-languages")],
    "stack_edu-PHP": [P(f"{CODE}/other-languages")],
    "stack_edu-SQL": [P(f"{CODE}/other-languages")],
    "stack_edu-Swift": [P(f"{CODE}/other-languages")],
    "stack_edu-Ruby": [P(f"{CODE}/other-languages")],
    "stack_edu-Markdown": [P(f"{CODE}/programmers-writing")],
    "finemath-3plus": [P(f"{MATH}/maths-on-the-web")],
    "rpj-proofpile-arxiv": [P(f"{SCI}/science-papers", 0.7), S(f"{MATH}/maths-on-the-web", 0.5)],
    "dolma1_7-wiki-en": [P(f"{SOC}/encyclopaedias-and-reference", 0.6)],
}

# Common Corpus English's volumes are named for their category ("Common Corpus English · New Zealand newspapers · ...")
COMMON_CORPUS_SOURCE = "common-corpus-english"
COMMON_CORPUS_TITLES: list[tuple[str, list[Put]]] = [
    ("% · New Zealand newspapers · %", [P(f"{NEWS}/new-zealand")]),
    ("% · US newspapers · %", [P(f"{NEWS}/american")]),
    ("% · English-language books, history · %", [P(f"{HIST}/general-history", 0.6)]),
    ("% · English-language books, land · %", [P(f"{LAND}/environment-and-geography", 0.5)]),
    ("% · English-language books, english · %", [P(f"{LIT}/general-shelf", 0.4)]),
    ("% · English-language books · %", [P(f"{LIT}/general-shelf", 0.3)]),
    ("% · US books · %", [P(f"{LIT}/general-shelf", 0.3)]),
]

# arXiv open physics volumes are named for their primary archive ("arXiv physics (CC BY) · astro-ph · volume 1 ...")
PHYSICS_ARXIV_SOURCES = ("physics-arxiv-cc-by", "physics-arxiv-cc-by-sa", "physics-arxiv-cc0")
PHYSICS_ARXIV_TITLES: list[tuple[str, list[Put]]] = [
    ("% · astro-ph · %", [P(f"{SCI}/earth-and-space"), S(f"{SCI}/science-papers")]),
    ("%", [P(f"{SCI}/physics-and-chemistry"), S(f"{SCI}/science-papers")]),
]

# All formerly-awaiting sources are now sorted (15 December 2026):
#   - Packed multi-subject sources (Wikipedia, FineWeb-Edu, Longmino) route to their per-topic bookcase once
#     repacked (`% · topic:<topic> · volume %`); any legacy un-repacked volume falls back to `PACKED_FALLBACK_RULES`.
#   - Individual-document multi-subject sources (`CLASSIFIABLE_AWAITING`) are placed by `classify_unplaced()`
#     via `subject_for()`, with `DEFAULT_BOOKCASE_BY_SOURCE` catching any untagged residual document.
AWAITING: dict[str, str] = {}

PACKED_FALLBACK_RULES: dict[str, list[Put]] = {
    "fineweb-edu": [P(f"{SOC}/education-and-work", 0.6)],
    "fineweb-edu-full": [P(f"{SOC}/education-and-work", 0.6)],
    "fineweb-full": [P(f"{SOC}/encyclopaedias-and-reference", 0.3)],
    "otl-en-cc-by": [P(f"{SOC}/education-and-work", 0.4)],
    "oapen-en-cc-by": [P(f"{SOC}/education-and-work", 0.4)],
    "doaj-en-cc-by": [P(f"{SOC}/education-and-work", 0.55)],
    "wikisource-en-all": [P(f"{LIT}/general-shelf", 0.3)],
    "wikipedia-en-2026": [P(f"{SOC}/encyclopaedias-and-reference", 0.6)],
    "wikipedia-en": [P(f"{SOC}/encyclopaedias-and-reference", 0.6)],
    "wikipedia-simple": [P(f"{SOC}/encyclopaedias-and-reference", 0.6)],
    "dolma3-longmino-synth": [P(f"{SCI}/science-papers", 0.6)],
}

# Individual-document multi-subject sources that `classify_unplaced()` sorts into bookcases by title/id
CLASSIFIABLE_AWAITING: tuple[str, ...] = (
    "common-pile-doab",
    "common-pile-pressbooks",
    "common-pile-libretexts",
    "common-pile-oercommons",
    "kno-openstax",
    "kno-openstax-nc",
    "kno-wikibooks",
    "kno-wikiversity",
    "kno-acara",
    "au-localised",
    "local",
)

# Deterministic fallback bookcase when a `CLASSIFIABLE_AWAITING` document's title/id matches no narrower subject regex.
DEFAULT_BOOKCASE_BY_SOURCE: dict[str, str] = {
    "common-pile-doab": f"{SOC}/education-and-work",
    "common-pile-pressbooks": f"{SOC}/education-and-work",
    "common-pile-libretexts": f"{SOC}/education-and-work",
    "common-pile-oercommons": f"{SOC}/education-and-work",
    "kno-openstax": f"{SOC}/education-and-work",
    "kno-openstax-nc": f"{SOC}/education-and-work",
    "kno-wikibooks": f"{SOC}/education-and-work",
    "kno-wikiversity": f"{SOC}/education-and-work",
    "kno-acara": f"{SOC}/education-and-work",
    "au-localised": f"{LOGIC}/reasoning-lessons",
    "local": f"{LOGIC}/reasoning-lessons",
}

# Adult-content PDF shard intentionally excluded from every bookcase (68 volumes)
AWAITING_DOLMA_FAMILIES = {"olmocr_science_pdfs-adult_content"}

# A collection of today's library (ships/library/library-v1.json) and the bookcase it is read as. None: the collection
# is not sorted by subject yet (Wikipedia, the open education web). A collection's books, drawn from a shared source,
# are also put in its bookcase (`COLLECTION_LISTS`), so a Gutenberg book drawn for "On evil" sits in that bookcase too.
COLLECTION_BOOKCASE: dict[str, str | None] = {
    "australian-web": f"{AU}/web",
    "australias-record": f"{AU}/spoken-record",
    "australian-authors": f"{AU}/literature",
    "gutenberg-australia": f"{AU}/literature",
    "british-library": f"{LIT}/general-shelf",
    "american-public-domain": f"{LIT}/general-shelf",
    "ancient-and-classical": f"{HIST}/ancient-and-classical",
    "britain-and-europe": f"{HIST}/britain-and-europe",
    "the-americas": f"{HIST}/the-americas",
    "asia-africa-pacific": f"{HIST}/asia-africa-pacific",
    "australias-past": f"{HIST}/australias-past",
    "the-primary-record": f"{HIST}/primary-record",
    "history-of-science": f"{HIST}/history-of-science",
    "health-open": f"{SCI}/medicine-and-health",
    "health-research-only": f"{SCI}/medicine-and-health",
    "australian-law": f"{SOC}/law",
    "engineering-questions": f"{TECH}/computing-and-ai",
    "robotics-open": f"{ROBO}/ros2",
    "robotics-research-only": f"{TECH}/robotics-research",
    "agriculture-open": f"{LAND}/agriculture",
    "agriculture-research-only": f"{LAND}/agriculture",
    "mining-open": f"{LAND}/mining",
    "mining-research-only": f"{LAND}/mining",
    "wikipedia": f"{SOC}/encyclopaedias-and-reference",
    "open-education-web": f"{SOC}/education-and-work",
    "maths": f"{MATH}/word-problems",
    "maths-web": f"{MATH}/maths-on-the-web",
    "think": f"{LOGIC}/reasoning-lessons",
    "logic": f"{LOGIC}/logic-engine",
    "reasoning-lessons": f"{LOGIC}/reasoning-lessons",
    "reasoning-traces": f"{LOGIC}/reasoning-traces",
    "js-programs": f"{CODE}/javascript",
    "code": f"{CODE}/python",
    "systems-code": f"{CODE}/systems-code",
    "five-tool-episodes": f"{TOOLS}/five-browser-tools",
    "pages": f"{TOOLS}/how-the-web-works",
    "xlam": f"{TOOLS}/function-calling",
    "open-function-calling": f"{TOOLS}/function-calling",
    "function-calling": f"{TOOLS}/function-calling",
    "tool-traces": f"{TOOLS}/tool-traces",
    "cybernetics": f"{SCI}/science-papers",
    "open-chat": f"{TALK}/open-chat",
    "people-talking": f"{TALK}/people-talking",
    "dialogues": f"{DIAL}/plays",
    "chat": f"{TALK}/chat-lessons",
    "chat-marked": f"{TALK}/chat-lessons",
    "smoltalk": f"{TALK}/open-chat",
    "question-time": f"{ABOUT}/governing",
    "hearings": f"{ABOUT}/governing",
    "identity": "character/who-she-is/identity",
    "character": f"{CHAR}/character",
    "compass": f"{CHAR}/compass",
    "caring-more": f"{CHAR}/caring-more",
    "voltaire": f"{CHAR}/voltaire",
    "ratings": f"{RATE}/ratings",
    "classification-decisions": f"{RATE}/classification-decisions",
    "open-safety": f"{RATE}/open-safety",
    "evil": f"{HARM}/evil",
    "royal-commissions": f"{HARM}/royal-commissions",
}
# the collections whose books are picked out of a shared source, so a source rule cannot place them
COLLECTION_LISTS = (
    "australian-authors",
    "gutenberg-australia",
    "british-library",
    "american-public-domain",
    "australias-record",
    "dialogues",
    "cybernetics",
    "character",
    "compass",
    "caring-more",
    "voltaire",
    "evil",
)
# (Wikipedia's own collection is not listed: its 1,016 pages are the knowledge draw, not pages on evil, and wait for
# the classifier; the pages on evil come in through the "evil" collection's own list)


def rule_problems() -> list[str]:
    """Every bookcase a rule names must be in the tree."""
    keys = bookcase_keys()
    out = []
    tables: list[tuple[str, dict]] = [
        ("source", SOURCE_RULES),
        ("packed fallback", PACKED_FALLBACK_RULES),
        ("dolma topic", DOLMA_TOPICS),
        ("dolma pdf", DOLMA_PDF_OVERRIDES),
        ("dolma family", DOLMA_FAMILIES),
    ]
    for label, tbl in tables:
        for name, puts in tbl.items():
            if sum(1 for p in puts if p.primary) != 1:
                out.append(f"{label} rule {name}: needs exactly one primary home")
            out += [
                f"{label} rule {name}: no bookcase {p.bookcase}"
                for p in puts
                if p.bookcase not in keys
            ]
    for pat, puts in COMMON_CORPUS_TITLES:
        out += [
            f"common corpus rule {pat}: no bookcase {p.bookcase}"
            for p in puts
            if p.bookcase not in keys
        ]
    for pat, puts in PHYSICS_ARXIV_TITLES:
        if sum(1 for p in puts if p.primary) != 1:
            out.append(f"physics arxiv rule {pat}: needs exactly one primary home")
        out += [
            f"physics arxiv rule {pat}: no bookcase {p.bookcase}"
            for p in puts
            if p.bookcase not in keys
        ]
    out += [
        f"collection {c}: no bookcase {b}"
        for c, b in COLLECTION_BOOKCASE.items()
        if b and b not in keys
    ]
    for src in set(SOURCE_RULES) & set(AWAITING):
        out.append(f"source {src} is both placed and awaiting")
    for label, rules in (
        ("genre", GENRE_RULES),
        ("history", HISTORY_SHELF_RULES),
        ("character", CHARACTER_SHELF_RULES),
        ("subject", SUBJECT_CLASSIFIER_RULES),
    ):
        for bc, _pat, _conf in rules:
            if bc not in keys:
                out.append(f"{label} classifier rule: no bookcase {bc}")
    for pfx, bc, _conf in PREFIX_CLASSIFIER_RULES:
        if bc not in keys:
            out.append(f"prefix rule {pfx}: no bookcase {bc}")
    for src, bc in DEFAULT_BOOKCASE_BY_SOURCE.items():
        if bc not in keys:
            out.append(f"default fallback {src}: no bookcase {bc}")
    return out


# the title of a Dolma mix volume is "dolma3-mix-150b · <shard name> · volume n"; the shard name is
# "<family>-<topic>[-nnnn].shard_nnnn" or "<family>-<lang>.shard_nnnn"
_DOLMA_TAG_SQL = "regexp_replace(regexp_replace(split_part(d.title, ' · ', 2), '\\.shard.*$', ''), '-[0-9]{4}$', '')"


def _insert(s, where_sql: str, params: dict, puts: list[Put], how: str) -> int:
    n = 0
    for put in puts:
        r = s.execute(
            text(
                "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                f"select d.id, :bc, :pri, :how, :conf from library.documents d "
                f"where ({where_sql}) and coalesce(d.set, '') <> 'repacked-legacy' "
                "on conflict (document_id, bookcase_key) do nothing"
            ),
            {**params, "bc": put.bookcase, "pri": put.primary, "how": how, "conf": put.confidence},
        )
        n += r.rowcount or 0
    return n


def place(s) -> dict[str, int]:
    """Apply the rules inside a store session `s`: delete the rows the rules wrote (how = source/topic/title, plus
    collection when `ships/library/library-v1.json` is present), put them again from the rules, leaving rows written
    by a classifier or by hand. Returns rows written by rule."""
    from nothingup.kernel import paths

    has_collections = (paths.ROOT / "ships" / "library" / "library-v1.json").is_file()
    delete_hows = "('source', 'topic', 'title', 'collection')" if has_collections else "('source', 'topic', 'title')"
    s.execute(text(f"delete from library.document_bookcases where how in {delete_hows}"))
    counts = {"source": 0, "topic": 0, "title": 0, "collection": 0}
    for src, puts in SOURCE_RULES.items():
        counts["source"] += _insert(s, "d.source = :src", {"src": src}, puts, "source")
    for topic, puts in DOLMA_TOPICS.items():
        pdf_puts = DOLMA_PDF_OVERRIDES.get(topic, puts)
        counts["topic"] += _insert(
            s,
            f"d.source = any(:srcs) and {_DOLMA_TAG_SQL} = :tag",
            {"srcs": list(DOLMA_SOURCES), "tag": f"common_crawl-{topic}"},
            puts,
            "topic",
        )
        counts["topic"] += _insert(
            s,
            f"d.source = any(:srcs) and {_DOLMA_TAG_SQL} = :tag",
            {"srcs": list(DOLMA_SOURCES), "tag": f"olmocr_science_pdfs-{topic}"},
            pdf_puts,
            "topic",
        )
    for fam, puts in DOLMA_FAMILIES.items():
        counts["topic"] += _insert(
            s,
            f"d.source = any(:srcs) and {_DOLMA_TAG_SQL} = :tag",
            {"srcs": list(DOLMA_SOURCES), "tag": fam},
            puts,
            "topic",
        )
    for pat, puts in COMMON_CORPUS_TITLES:
        counts["title"] += _insert(
            s,
            "d.source = :src and d.title like :pat and not exists "
            "(select 1 from library.document_bookcases x where x.document_id = d.id and x.is_primary)",
            {"src": COMMON_CORPUS_SOURCE, "pat": pat},
            puts,
            "title",
        )
    for pat, puts in PHYSICS_ARXIV_TITLES:
        counts["title"] += _insert(
            s,
            "d.source = any(:srcs) and d.title like :pat and not exists "
            "(select 1 from library.document_bookcases x where x.document_id = d.id and x.is_primary)",
            {"srcs": list(PHYSICS_ARXIV_SOURCES), "pat": pat},
            [p for p in puts if p.primary],
            "title",
        )
        secondary = [p for p in puts if not p.primary]
        if secondary:
            counts["title"] += _insert(
                s,
                "d.source = any(:srcs) and d.title like :pat",
                {"srcs": list(PHYSICS_ARXIV_SOURCES), "pat": pat},
                secondary,
                "title",
            )
    # Topic-sharded repacked volumes from any source (`<Source> · topic:<topic> · volume <n>`)
    for topic, puts in DOLMA_TOPICS.items():
        counts["topic"] += _insert(
            s,
            "d.title like :pat and not exists "
            "(select 1 from library.document_bookcases x where x.document_id = d.id and x.is_primary)",
            {"pat": f"% · topic:{topic} · volume %"},
            [p for p in puts if p.primary],
            "topic",
        )
        secondary = [p for p in puts if not p.primary]
        if secondary:
            counts["topic"] += _insert(
                s,
                "d.title like :pat",
                {"pat": f"% · topic:{topic} · volume %"},
                secondary,
                "topic",
            )
    # Fallback placement for packed multi-subject volumes not yet topic-repacked (placed after topic rules so
    # repacked volumes keep their fine-grained subject bookcase).
    for src, puts in PACKED_FALLBACK_RULES.items():
        counts["source"] += _insert(
            s,
            "d.source = :src and d.title not like '% · topic:%' and not exists "
            "(select 1 from library.document_bookcases x where x.document_id = d.id and x.is_primary)",
            {"src": src},
            puts,
            "source",
        )
    counts["collection"] = _place_collection_lists(s) if has_collections else 0
    return counts


def _place_collection_lists(s) -> int:
    """A collection's drawn books go in its bookcase: a second home, or the primary if a book has none yet."""
    import json

    from nothingup.corpus import library_books
    from nothingup.kernel import paths

    doc = json.loads(
        (paths.ROOT / "ships" / "library" / "library-v1.json").read_text(encoding="utf-8")
    )
    n = 0
    for w in doc["wings"]:
        for c in w["collections"]:
            if c["key"] not in COLLECTION_LISTS:
                continue
            bc = COLLECTION_BOOKCASE.get(c["key"])
            if not bc:
                continue
            ids: set[str] = set()
            for sel in (c.get("editions") or [{}])[-1].get("selections", {}).values():
                for lst in sel.get("lists", []):
                    try:
                        ids.update(library_books._ids(lst))
                    except LookupError:
                        continue
            for i in range(0, len(ids), 5000):
                chunk = list(ids)[i : i + 5000]
                r = s.execute(
                    text(
                        "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                        "select d.id, :bc, not exists (select 1 from library.document_bookcases x "
                        "where x.document_id = d.id and x.is_primary), 'collection', 0.8 "
                        "from library.documents d where d.id = any(:ids) and coalesce(d.set, '') <> 'repacked-legacy' "
                        "on conflict (document_id, bookcase_key) do nothing"
                    ),
                    {"bc": bc, "ids": chunk},
                )
                n += r.rowcount or 0
    return n


# ----------------------------------------------------------------------------------------------- literature's shelves

# The Literature room's four genre shelves stood empty on 12 December while the general shelf held every book a book
# source gave us. This pass stocks them from the book's own title and author (Justin, 12 December: the room "should
# have 5 shelves here"). A genre row is a SECOND home: the general shelf keeps the primary, so the room's stock and the
# training accounting do not move. The pass is a first, title-level reading, recorded as how='classifier' with its
# confidence; a hand row overrules it, and place() leaves both alone.
GENRE_RULES: tuple[tuple[str, str, float], ...] = (
    # children first: a child's book of verse is a child's book before it is verse
    (
        f"{LIT}/childrens-books",
        r"\b(fairy tales?|nursery rhymes?|mother goose|aesop|juvenile|for children|children'?s|child'?s (book|story|"
        r"tales?)|young readers?|little folks|kindergarten|toy books?|picture books?|baby'?s|for boys and girls|"
        r"boys and girls|for boys|for girls|grimm|andersen|perrault|caldecott|greenaway|edgeworth|alcott|burnett|"
        r"nesbit|kingsley|carroll|barrie|grahame|potter|molesworth|ewing|yonge|spyri)\b",
        0.6,
    ),
    (
        f"{LIT}/verse",
        r"\b(poems?|poetry|poetical|verses?|sonnets?|ballads?|odes?|elegy|elegies|cantos?|rhymes?)\b",
        0.7,
    ),
    (
        f"{LIT}/drama",
        r"\b(plays?|traged(?:y|ies)|comed(?:y|ies)|dramas?|farces?|masques?|operettas?|theat(?:re|er)|melo-drama|"
        r"burlesque|pantomime|acted)\b",
        0.6,
    ),
    (
        f"{LIT}/world-fiction",
        r"\b(novels?|romances?|tales?|stories|story|fiction|adventures?)\b",
        0.5,
    ),
)


def genre_for(title: str | None, author: str | None) -> tuple[str, float] | None:
    """The Literature shelf a book's own title and author name, with the confidence of the reading, or None when
    nothing names one (the general shelf keeps it)."""
    hay = f"{title or ''} {author or ''}"
    for bookcase, pattern, confidence in GENRE_RULES:
        if re.search(pattern, hay, re.IGNORECASE):
            return bookcase, confidence
    return None


def classify_literature(s) -> dict[str, int]:
    """Stock the Literature room's genre shelves from its general shelf, inside a store session `s`. Deletes only the
    rows this classifier wrote, so a hand row survives; a genre row is a second home (the general shelf keeps the
    primary). Idempotent: run after a gather or after `place()`."""
    s.execute(
        text(
            "delete from library.document_bookcases where how = 'classifier' and bookcase_key like :lit"
        ),
        {"lit": f"{LIT}/%"},
    )
    rows = s.execute(
        text(
            "select d.id, d.title, d.author from library.documents d "
            "join library.document_bookcases b on b.document_id = d.id "
            "where b.bookcase_key = :general and b.is_primary and coalesce(d.set, '') <> 'repacked-legacy'"
        ),
        {"general": f"{LIT}/general-shelf"},
    ).mappings().all()
    counts: dict[str, int] = {}
    batch: list[dict] = []
    for r in rows:
        got = genre_for(r["title"], r["author"])
        if not got:
            continue
        bookcase, confidence = got
        counts[bookcase] = counts.get(bookcase, 0) + 1
        batch.append({"id": r["id"], "bc": bookcase, "conf": confidence})
    for i in range(0, len(batch), 2000):
        s.execute(
            text(
                "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                "values (:id, :bc, false, 'classifier', :conf) "
                "on conflict (document_id, bookcase_key) do nothing"
            ),
            batch[i : i + 2000],
        )
    return {k.split("/", 2)[2]: v for k, v in counts.items()}


# --------------------------------------------------------------------------------------------- history's shelves

# The History room's five regional and topical shelves were empty on 12 December while its own stock was packed
# volumes (Common Corpus and Dolma), whose titles name a file and a year, never a country. The individual books that
# carry a history in their title sit in the Literature room's general shelf; this pass reads them and gives each a
# second home in History (Justin, 12 December: the room "need[s] 5 shelves"). The book's primary stays where the
# source put it: a shelf is a reading, and a book may be read in two rooms.
BOOK_SOURCES: tuple[str, ...] = (
    "gutenberg",
    "common-pile-pre-1929",
    "blbooks",
    "common-pile-loc",
    "archive",
    "faded-page",
)
_HISTORY_MARK = re.compile(
    r"\b(history|historical|chronicle|chronicles|annals|antiquities|memorials|the story of)\b", re.I
)
HISTORY_SHELF_RULES: tuple[tuple[str, str, float], ...] = (
    # a region before a subject: a history of Tasmanian medicine is Tasmanian first
    (
        f"{HIST}/australias-past",
        r"\b(australia|australian|new south wales|queensland|tasmania|south australia|western australia|"
        r"aborigin\w*|convict\w*|sydney|melbourne|brisbane|perth|hobart|canberra)\b",
        0.6,
    ),
    (
        f"{HIST}/britain-and-europe",
        r"\b(britain|british|england|english|scotland|scottish|ireland|irish|wales|welsh|london|france|french|"
        r"germany|german|spain|spanish|italy|italian|europe|european|russia|russian|netherlands|dutch|belgium|"
        r"sweden|norway|denmark|poland|portugal|austria|hungary|switzerland|greece|greek|roman|rome)\b",
        0.6,
    ),
    (
        f"{HIST}/the-americas",
        r"\b(america|american|united states|u\.s\.|canada|canadian|mexico|mexican|brazil|brazilian|latin america|"
        r"south america|central america|argentina|chile|peru|caribbean|cuba|west indies)\b",
        0.6,
    ),
    (
        f"{HIST}/asia-africa-pacific",
        r"\b(asia|asian|africa|african|india|indian|china|chinese|japan|japanese|korea|korean|vietnam|indochina|"
        r"indonesia|philippines|pacific|new zealand|maori|egypt|egyptian|middle east|ottoman|persia|persian|arab|"
        r"israel|palestine|mesopotamia|babylon|assyria|mughal|siam|burma|malaya|singapore|hawaii)\b",
        0.6,
    ),
    (
        f"{HIST}/history-of-science",
        r"\b(science|scientific|medicine|medical|astronomy|physics|chemistry|mathemat\w*|biology|geology|technology|"
        r"engineering|surgery|anatomy|alchemy|natural philosophy)\b",
        0.55,
    ),
)


def history_genre_for(title: str | None) -> tuple[str, float] | None:
    """The History shelf a book's title names, with the confidence of the reading, or None. The title must carry a
    history word, so a science text is not a history of science; a region wins over the subject."""
    hay = title or ""
    if not _HISTORY_MARK.search(hay):
        return None
    for bookcase, pattern, confidence in HISTORY_SHELF_RULES:
        if re.search(pattern, hay, re.IGNORECASE):
            return bookcase, confidence
    return None


def classify_history(s) -> dict[str, int]:
    """Give the books whose titles name a history a second home on History's five shelves, inside a store session
    `s`. The books come from the individual-book sources (the packed volumes have no country in their titles).
    Deletes only the rows this classifier wrote; idempotent."""
    s.execute(
        text(
            "delete from library.document_bookcases where how = 'classifier' and bookcase_key like :hist"
        ),
        {"hist": f"{HIST}/%"},
    )
    rows = s.execute(
        text(
            "select d.id, d.title from library.documents d "
            "where d.source = any(:sources) and d.title is not null "
            "and coalesce(d.set, '') <> 'repacked-legacy'"
        ),
        {"sources": list(BOOK_SOURCES)},
    ).mappings().all()
    counts: dict[str, int] = {}
    batch: list[dict] = []
    for r in rows:
        got = history_genre_for(r["title"])
        if not got:
            continue
        bookcase, confidence = got
        counts[bookcase] = counts.get(bookcase, 0) + 1
        batch.append({"id": r["id"], "bc": bookcase, "conf": confidence})
    for i in range(0, len(batch), 2000):
        s.execute(
            text(
                "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                "values (:id, :bc, false, 'classifier', :conf) "
                "on conflict (document_id, bookcase_key) do nothing"
            ),
            batch[i : i + 2000],
        )
    return {k.split("/", 2)[2]: v for k, v in counts.items()}


# --------------------------------------------------------------------------------------------- character's shelves

# Zero-gather mining of already-held book & open-textbook sources into the Character wing (15 December 2026).
# Mirrors `classify_literature` and `classify_history`: gives high-signal biographies/critical studies of the
# authors she reads (`authors-explained/explanations`), ethics/moral philosophy/virtue/statecraft (`character`,
# `compass`), care & children's moral stories (`caring-more`), satire & dry wit (`voltaire`), and primary records
# of injustice/trials/tyranny (`evil`, `child-safety`) a SECOND home in Character without disturbing their primary
# bookcase or training accounting.
CHARACTER_BOOK_SOURCES: tuple[str, ...] = (
    *BOOK_SOURCES,
    "gutenberg-australia",
    "common-corpus-english",
    "common-pile-doab",
    "common-pile-libretexts",
    "common-pile-pressbooks",
    "common-pile-oercommons",
    "kno-openstax",
    "kno-wikibooks",
    "kno-wikiversity",
    "wikisource",
)

# Ordered specific-before-general so biographies/studies of core authors land in `authors-explained/explanations`
# before broader ethics or satire rules.
CHARACTER_SHELF_RULES: tuple[tuple[str, str, float], ...] = (
    # 1. Her authors explained (fills the previously empty `character/authors-explained/explanations` bookcase):
    #    Lives, letters, memoirs, and critical studies of the authors she reads (Boswell, Forster, Gaskell, Lewes,
    #    Tallentyre, Stephen, English Men of Letters, Plutarch/philosopher biographies).
    (
        f"{EXPLAIN}/explanations",
        r"\b(english men of letters|life of (samuel )?johnson|life of charlotte bront|life of charles dickens|"
        r"life of voltaire|life of goethe|life of socrates|life of sir thomas more|life of milton|"
        r"life of swift|life of austen|life of montaigne|life of tolstoy|life of darwin|life of faraday|"
        r"life of florence nightingale|life of adam smith|life of shakespeare|lives of the (noble )?(greeks|romans|philosophers|poets)|"
        r"memoir of jane austen|biographical sketch|literary criticism|studies in literature|"
        r"critical essays|hours in a library|friends of voltaire|boswell'?s life|gaskell|leslie stephen|"
        r"tallentyre|john forster|g\.?\s*h\.?\s*lewes)\b",
        0.7,
    ),
    # 2. Child safety & children's protection / welfare
    (
        f"{HARM}/child-safety",
        r"\b(child[- ]?safety|child[- ]?safe|child protection|child welfare|safeguarding children|"
        r"rights of the child|prevention of cruelty to children|online safety|cyberbullying|esafety)\b",
        0.75,
    ),
    # 3. Harm, evil, trials, abolition, tyranny & institutional accountability
    (
        f"{HARM}/evil",
        r"\b(nuremberg|war crimes?|crimes against humanity|genocide|truth and reconciliation|"
        r"slave narrative|narrative of the life of frederick douglass|abolition of (the )?slave|"
        r"on crimes and punishments|beccaria|inquisition|atrocity|atrocities|tyranny|totalitarianism|"
        r"civil disobedience|jerilderie letter|convict system|norfolk island|for the term of his natural life|"
        r"problem of evil|theodicy|de malo|beyond good and evil|just war|lieber code|geneva conventions?)\b",
        0.7,
    ),
    # 4. Voltaire & dry wit (satire, irony, understatement)
    (
        f"{CHAR}/voltaire",
        r"\b(voltaire|candide|zadig|micromegas|philosophical dictionary|letters on england|"
        r"rasselas|tale of a tub|modest proposal|gulliver'?s travels|jonathan swift|"
        r"steele rudd|c\.?\s*j\.?\s*dennis|joseph furphy|lennie lower|jerome k\.?\s*jerome|"
        r"jane austen|satire|satirical|irony|epigrams|aphorisms|maxims)\b",
        0.7,
    ),
    # 5. Caring, fellow-feeling & gentleness shown in narrative
    (
        f"{CHAR}/caring-more",
        r"\b(theory of moral sentiments|fellow[- ]feeling|florence nightingale|notes on nursing|"
        r"black beauty|henry lawson|mateship|silas marner|middlemarch|little women|little men|"
        r"heidi|a little princess|cranford|david copperfield|what men live by|velveteen rabbit|"
        r"little lame prince|little lord fauntleroy|mencius|benevolence|compassion|humanitarian|"
        r"philanthropy|kindness to animals)\b",
        0.65,
    ),
    # 6. The moral compass (applied ethics, moral philosophy, conscience, education & civic duty)
    (
        f"{CHAR}/compass",
        r"\b(moral philosophy|moral compass|virtue ethics|applied ethics|bioethics|business ethics|"
        r"medical ethics|environmental ethics|engineering ethics|computer ethics|ai ethics|"
        r"nicomachean ethics|groundwork of the metaphysics of morals|critique of practical reason|"
        r"utilitarianism|on liberty|social contract|meditations|enchiridion|epictetus|marcus aurelius|"
        r"seneca|stoicism|montaigne|plutarch'?s? morals|confessions of (st\.?\s*)?augustine|"
        r"montessori|john dewey|democracy and education|ethics of belief|what is enlightenment)\b",
        0.7,
    ),
    # 7. Character & the vizier (truthfulness, curiosity, charter/law as king, statecraft/advising)
    (
        f"{CHAR}/character",
        r"\b(apology of socrates|crito|phaedo|antigone|magna carta|arthashastra|siyasatnama|"
        r"book of government|kalila and dimna|fables of bidpai|mirror for princes|philosopher king|"
        r"english constitution|bagehot|voyage of the beagle|chemical history of a candle|"
        r"endeavour journal|flinders|voyage to terra australis|on bullshit|critical thinking|"
        r"epistemology|introduction to philosophy|ethics|jurisprudence|rule of law|constitutionalism|"
        r"statecraft|civic virtue|public ethics|whistleblow|institutional integrity)\b",
        0.6,
    ),
)


def character_shelf_for(
    title: str | None, author: str | None = None, doc_id: str | None = None
) -> tuple[str, float] | None:
    """The Character bookcase a document's title/author/id names, with confidence, or None."""
    hay = f"{title or ''} {author or ''} {(doc_id or '').replace('-', ' ').replace('_', ' ')}"
    for bookcase, pattern, confidence in CHARACTER_SHELF_RULES:
        if re.search(pattern, hay, re.IGNORECASE):
            return bookcase, confidence
    return None


def classify_character(s) -> dict[str, int]:
    """Give already-held books & open textbooks whose titles/authors match Character themes a second home in
    the Character wing, inside a store session `s`. Leaves primary bookcases and hand-curated rows untouched.
    Deletes only previous `how = 'classifier'` rows under `character/%`; idempotent."""
    s.execute(
        text(
            "delete from library.document_bookcases where how = 'classifier' "
            "and bookcase_key like 'character/%' and not is_primary"
        )
    )
    rows = s.execute(
        text(
            "select d.id, d.title, d.author from library.documents d "
            "where d.source = any(:sources) and d.title is not null "
            "and coalesce(d.set, '') <> 'repacked-legacy'"
        ),
        {"sources": list(CHARACTER_BOOK_SOURCES)},
    ).mappings().all()
    counts: dict[str, int] = {}
    batch: list[dict] = []
    for r in rows:
        got = character_shelf_for(r["title"], r["author"], r["id"])
        if not got:
            continue
        bookcase, confidence = got
        counts[bookcase] = counts.get(bookcase, 0) + 1
        batch.append({"id": r["id"], "bc": bookcase, "conf": confidence})
    for i in range(0, len(batch), 2000):
        s.execute(
            text(
                "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                "values (:id, :bc, false, 'classifier', :conf) "
                "on conflict (document_id, bookcase_key) do nothing"
            ),
            batch[i : i + 2000],
        )
    return {k.split("/", 2)[2]: v for k, v in counts.items()}


def refresh(s, concurrently: bool = True) -> None:
    """Rebuild library.bookcase_books (migration m0v5t6p7u8n9), the copy the room pages read, from the placements.
    Run it after `place()` and after any gather that adds placed documents. Concurrently, readers are not blocked."""
    s.execute(
        text(
            f"refresh materialized view {'concurrently ' if concurrently else ''}library.bookcase_books"
        )
    )


# ------------------------------------------------------------------------------------------- unplaced subject classifier

# Deterministic document-id prefix rules for lab-generated `au-localised` and `local` lessons (checked before
# general title regexes so every known synthetic/local family lands in its exact bookcase).
PREFIX_CLASSIFIER_RULES: tuple[tuple[str, str, float], ...] = (
    ("aul-rtr-", f"{LOGIC}/reasoning-traces", 0.9),
    ("aul-openmathreasoning-", f"{MATH}/model-written-maths", 0.9),
    ("aul-chh-", f"{TALK}/people-talking", 0.9),
    ("aul-sfo-", f"{RATE}/open-safety", 0.9),
    ("aul-breadth-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("aul-autalk-", f"{ABOUT}/working-together", 0.9),
    ("aul-ratings-", f"{RATE}/ratings", 0.9),
    ("char-whosyn-", "character/who-she-is/identity", 0.95),
    ("char-trtsyn-", f"{CHAR}/character", 0.95),
    ("char-ratsyn-", f"{RATE}/ratings", 0.95),
    ("char-authexp-", f"{EXPLAIN}/explanations", 0.95),
    ("char-morrsn-", f"{CHAR}/compass", 0.95),
    ("aul-game-", f"{EVERY}/entertainment-and-games", 0.85),
    ("sci-", f"{SCI}/science-on-the-web", 0.85),
    ("arc-", f"{SCI}/science-on-the-web", 0.85),
    ("primer-", f"{SCI}/science-on-the-web", 0.85),
    ("retmix-", f"{TALK}/chat-lessons", 0.85),
    ("srcmix-", f"{TALK}/chat-lessons", 0.85),
    ("talk-", f"{TALK}/chat-lessons", 0.85),
    ("talk2-", f"{TALK}/chat-lessons", 0.85),
    ("conv-", f"{TALK}/chat-lessons", 0.85),
    ("ifp-", f"{TALK}/chat-lessons", 0.85),
    ("ifc128-", f"{TALK}/chat-lessons", 0.85),
    ("ifc64-", f"{TALK}/chat-lessons", 0.85),
    ("ifc32-", f"{TALK}/chat-lessons", 0.85),
    ("rsn-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("chain-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("card-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("tutor-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("nk-chain-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("nk-trace-", f"{LOGIC}/reasoning-traces", 0.85),
    ("nk-held-", f"{LOGIC}/reasoning-lessons", 0.85),
    ("nk-tools", f"{TOOLS}/tool-traces", 0.85),
    ("nk-syn-", f"{TOOLS}/tool-traces", 0.85),
    ("tool-", f"{TOOLS}/tool-traces", 0.85),
    ("tool3-", f"{TOOLS}/tool-traces", 0.85),
    ("tool4-", f"{TOOLS}/tool-traces", 0.85),
    ("think-", f"{TOOLS}/tool-traces", 0.85),
    ("search-", f"{TOOLS}/tool-traces", 0.85),
    ("ogden-", f"{LIT}/general-shelf", 0.7),
    ("shuf-", f"{LIT}/general-shelf", 0.7),
    ("blimp-", f"{LIT}/general-shelf", 0.7),
    ("icon-", f"{AU}/literature", 0.8),
    ("galileo-", f"{DIAL}/philosophical-dialogues", 0.85),
)

# Title / id subject classifier for individual-document multi-subject sources (CLASSIFIABLE_AWAITING: textbooks,
# open courseware, Australian curriculum, and lab-made `local` / `au-localised` lessons). Ordered specific-before-general
# so "Medical Ethics" lands in Medicine & health rather than Religion & belief, and "Python Programming" lands in Python
# rather than Computing & AI.
SUBJECT_CLASSIFIER_RULES: tuple[tuple[str, str, float], ...] = (
    # Character & house lessons (check first for `local` / `au-localised` lesson ids and titles)
    ("character/who-she-is/identity", r"\b(identity|who she is|ned kelly)\b", 0.75),
    (f"{RATE}/ratings", r"\b(rating[s ]?lesson|classification rating|age rating|au-ratings)\b", 0.75),
    (f"{HARM}/child-safety", r"\b(child safety|esafety|keeping children safe)\b", 0.75),
    (f"{HARM}/evil", r"\b(on evil|atrocity|genocide|tyranny)\b", 0.65),
    (f"{CHAR}/compass", r"\b(compass|restraint|moral compass|virtue ethics)\b", 0.65),
    (f"{CHAR}/voltaire", r"\b(voltaire|candide)\b", 0.7),
    # Skills: Robotics, Tools, Code, Logic, Maths
    (
        f"{ROBO}/builders-questions",
        r"\b(robotics?|ros ?2|px4|ardupilot|mavlink|uav|drone|autonomous vehicle|mechatronics?)\b",
        0.7,
    ),
    (f"{TOOLS}/five-browser-tools", r"\b(five[- ]tool|browser[- ]tools?|tool[- ]episode)\b", 0.75),
    (f"{TOOLS}/function-calling", r"\b(function[- ]calling|tool[- ]calling|xlam)\b", 0.75),
    (f"{TOOLS}/tool-traces", r"\b(tool[- ]trace|reasoning[- ]trace)\b", 0.75),
    (f"{TOOLS}/how-the-web-works", r"\b(html5?|css3?|http|web development|web design|web api|dom|rest api)\b", 0.65),
    (f"{TOOLS}/linux-and-small-boxes", r"\b(linux|unix|ubuntu|debian|raspberry pi|kernel|bash|posix)\b", 0.65),
    (f"{CODE}/python", r"\b(python|django|flask|pandas|numpy|pytorch)\b", 0.75),
    (f"{CODE}/javascript", r"\b(javascript|typescript|ecmascript|node\.?js|react|svelte|vue)\b", 0.75),
    (f"{CODE}/systems-code", r"\b(c\+\+|rust programming|golang|assembly language|systems programming|shell script)\b", 0.7),
    (
        f"{CODE}/programmers-writing",
        r"\b(programming|software engineering|data structures?|algorithms?|compilers?|git|debugging|coding)\b",
        0.6,
    ),
    (
        f"{LOGIC}/reasoning-lessons",
        r"\b(formal logic|symbolic logic|critical thinking|reasoning lesson|deductive|syllogism|predicate logic)\b",
        0.7,
    ),
    (f"{MATH}/word-problems", r"\b(word problems?|gsm8k|math problems?|arithmetic problems?)\b", 0.7),
    (
        f"{MATH}/maths-textbooks",
        r"\b(mathematics?|maths?|calculus|algebra|geometry|trigonometry|statistics|probability|differential equations?|"
        r"number theory|topology|combinatorics|discrete math|precalculus|arithmetic|real analysis|complex analysis)\b",
        0.7,
    ),
    # Knowledge: Science & health
    (
        f"{SCI}/medicine-and-health",
        r"\b(medicine|medical|anatomy|physiology|nurs(?:ing|es?)|pharmacology|clinical|pathology|surgery|public health|"
        r"population health|epidemiology|nutrition|health science|dentistry|psychiatry|immunology|neuroscience|healthcare|disease)\b",
        0.7,
    ),
    (
        f"{SCI}/physics-and-chemistry",
        r"\b(physics|chemistry|chemical|quantum|thermodynamics|electromagnetism|mechanics|optics|organic chemistry|"
        r"inorganic chemistry|biochemistry|spectroscopy|relativity|astrophysics)\b",
        0.7,
    ),
    (
        f"{SCI}/life-sciences",
        r"\b(biology|biological|microbiology|genetics|botany|zoology|ecology|evolution|cell biology|molecular biology|"
        r"marine biology|entomology|ornithology|biotechnology|life sciences?)\b",
        0.7,
    ),
    (
        f"{SCI}/earth-and-space",
        r"\b(astronomy|geology|geoscience|meteorology|oceanography|earth science|planetary|cosmology|seismology|"
        r"volcanology|mineralogy|climate science|atmospheric)\b",
        0.7,
    ),
    # Knowledge: The land
    (f"{LAND}/agriculture", r"\b(agriculture|agricultural|agronomy|farming|horticulture|livestock|forestry|soil science)\b", 0.7),
    (f"{LAND}/mining", r"\b(mining|metallurgy|ore|mineral processing|geotechnical|quarrying)\b", 0.7),
    (f"{LAND}/water", r"\b(hydrology|water resources?|irrigation|watershed|groundwater|desalination)\b", 0.65),
    (f"{LAND}/energy", r"\b(renewable energy|solar power|nuclear energy|power systems?|petroleum|thermopower|energy engineering)\b", 0.65),
    (
        f"{LAND}/environment-and-geography",
        r"\b(geography|environmental science|conservation|sustainability|cartography|gis|natural resources?)\b",
        0.65,
    ),
    # Knowledge: Technology
    (
        f"{TECH}/computing-and-ai",
        r"\b(computer science|artificial intelligence|machine learning|deep learning|neural networks?|cybersecurity|"
        r"cryptography|computer networks?|databases?|operating systems?|distributed systems?|information technology|information systems?)\b",
        0.65,
    ),
    (f"{TECH}/electronics", r"\b(electronics?|circuits?|semiconductors?|microcontrollers?|signal processing|vlsi|embedded)\b", 0.65),
    (
        f"{TECH}/industry-and-engineering",
        r"\b(engineering|manufacturing|materials science|structural|civil engineering|mechanical engineering|fluid mechanics)\b",
        0.6,
    ),
    (f"{TECH}/transport", r"\b(aviation|aerospace|maritime|railways?|automotive|transportation)\b", 0.6),
    # Knowledge: Society, law & culture
    (
        f"{SOC}/law",
        r"\b(law|legal|constitutional|jurisprudence|statutes?|criminal justice|tort|contract law|international law|courts?|intellectual property)\b",
        0.65,
    ),
    (
        f"{SOC}/politics-and-government",
        r"\b(politics|political science|government|civics|democracy|public policy|international relations|diplomacy|governance)\b",
        0.65,
    ),
    (
        f"{SOC}/economics-and-business",
        r"\b(economics?|macroeconomics|microeconomics|accounting|finance|financial|business|management|marketing|"
        r"entrepreneurship|organizational behavior|supply chain|commerce)\b",
        0.65,
    ),
    (
        f"{SOC}/religion-and-belief",
        r"\b(religion|theology|philosophy|ethics|metaphysics|epistemology|bible|biblical|buddhism|islam|hinduism|christianity)\b",
        0.6,
    ),
    (
        f"{SOC}/arts-and-design",
        r"\b(art history|fine arts?|music theory|music|architecture|graphic design|photography|cinema|film studies|sculpture|painting)\b",
        0.6,
    ),
    (
        f"{SOC}/education-and-work",
        r"\b(education|pedagogy|curriculum|teaching|learning|college success|psychology|sociology|anthropology|linguistics|social work|careers?)\b",
        0.55,
    ),
    # Knowledge: History
    (f"{HIST}/australias-past", r"\b(australian history|history of australia|indigenous australia|colonial australia)\b", 0.7),
    (f"{HIST}/ancient-and-classical", r"\b(ancient history|classical|roman empire|ancient greece|mesopotamia|egyptology|archaeology)\b", 0.65),
    (f"{HIST}/britain-and-europe", r"\b(european history|british history|medieval|renaissance|world war)\b", 0.6),
    (f"{HIST}/the-americas", r"\b(u\.?s\.? history|american history|canadian history|latin american history|pursuit of happiness)\b", 0.65),
    (f"{HIST}/asia-africa-pacific", r"\b(asian history|african history|pacific history|world history|history of china|history of india)\b", 0.6),
    (f"{HIST}/general-history", r"\b(history|historical|historiography|civilization)\b", 0.55),
    # Conversation
    (f"{TALK}/chat-lessons", r"\b(chat[- ]lessons?|conversation[- ]lessons?|dialogue[- ]lessons?|smoltalk|open[- ]chat|everyday talk)\b", 0.7),
    (f"{QA}/qa-pairs", r"\b(q&a|qa[- ]pairs?|question[- ]answer|quiz|flashcards?)\b", 0.65),
    (f"{DIAL}/interviews", r"\b(interview|oral history)\b", 0.6),
    # English: Everyday writing & Literature
    (f"{EVERY}/sport", r"\b(sport|kinesiology|exercise science|athletics|physical education|fitness)\b", 0.6),
    (f"{EVERY}/food", r"\b(culinary|cooking|gastronomy|food science|baking|cookbook)\b", 0.6),
    (f"{EVERY}/travel", r"\b(travel|tourism|hospitality)\b", 0.6),
    (f"{LIT}/verse", r"\b(poetry|poems?|verse|poetics)\b", 0.6),
    (f"{LIT}/drama", r"\b(drama|theatre|theater|playwriting|shakespeare)\b", 0.6),
    (
        f"{LIT}/essays-and-letters",
        r"\b(composition|rhetoric|technical writing|academic writing|creative writing|writing guide|grammar|english literature|literary)\b",
        0.55,
    ),
)


def subject_for(title: str | None, author: str | None = None, doc_id: str | None = None) -> tuple[str, float] | None:
    """Best-matching bookcase `(bookcase_key, confidence)` for an unplaced document based on its id prefix, title, and author."""
    low_id = (doc_id or "").lower()
    for prefix, bookcase, confidence in PREFIX_CLASSIFIER_RULES:
        if low_id.startswith(prefix):
            return bookcase, confidence
    hay = f"{title or ''} {author or ''} {low_id.replace('-', ' ').replace('_', ' ')}"
    for bookcase, pattern, confidence in SUBJECT_CLASSIFIER_RULES:
        if re.search(pattern, hay, re.IGNORECASE):
            return bookcase, confidence
    return None


def classify_unplaced(s, *, sources: tuple[str, ...] = CLASSIFIABLE_AWAITING) -> dict[str, int]:
    """Classify documents from individual-document multi-subject sources (CLASSIFIABLE_AWAITING) into bookcases.

    Deletes only previous `how = 'classifier'` rows on those sources so hand-curated and rule-based rows survive.
    Inserts `is_primary = true` only when the document has no primary bookcase yet, honouring the one-primary index.
    Idempotent: safe to re-run after `place()` or after new gathers.
    """
    src_list = list(sources)
    if not src_list:
        return {}
    s.execute(
        text(
            "delete from library.document_bookcases x using library.documents d "
            "where x.document_id = d.id and x.how = 'classifier' and d.source = any(:sources)"
        ),
        {"sources": src_list},
    )
    rows = (
        s.execute(
            text(
                "select d.id, d.source, d.title, d.author from library.documents d "
                "where d.source = any(:sources) "
                "and coalesce(d.set, '') <> 'repacked-legacy' "
                "and not exists (select 1 from library.document_bookcases x where x.document_id = d.id and x.is_primary)"
            ),
            {"sources": src_list},
        )
        .mappings()
        .all()
    )
    counts: dict[str, int] = {}
    batch: list[dict] = []
    for r in rows:
        got = subject_for(r["title"], r["author"], r["id"])
        if not got:
            fallback_bc = DEFAULT_BOOKCASE_BY_SOURCE.get(str(r["source"] or ""))
            if not fallback_bc:
                continue
            got = (fallback_bc, 0.4)
        bookcase, confidence = got
        counts[bookcase] = counts.get(bookcase, 0) + 1
        batch.append({"id": r["id"], "bc": bookcase, "conf": confidence})
    for i in range(0, len(batch), 2000):
        s.execute(
            text(
                "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                "select :id, :bc, not exists (select 1 from library.document_bookcases x "
                "where x.document_id = :id and x.is_primary), 'classifier', :conf "
                "on conflict (document_id, bookcase_key) do nothing"
            ),
            batch[i : i + 2000],
        )
    return counts


def classify_all(s) -> dict[str, dict[str, int]]:
    """Run all classifier passes (Literature genres, History regions/topics, Character themes, and multi-subject awaiting sources)."""
    return {
        "literature": classify_literature(s),
        "history": classify_history(s),
        "character": classify_character(s),
        "unplaced": classify_unplaced(s),
    }


def sync_all(s, *, concurrently: bool = True) -> dict:
    """Seed the tree, apply all placement rules, run all classifiers, refresh `bookcase_books`, and report coverage."""
    seeded = seed(s)
    placed = place(s)
    classified = classify_all(s)
    refresh(s, concurrently=concurrently)
    return {
        "seeded": seeded,
        "placed": placed,
        "classified": classified,
        "coverage": coverage(s),
    }


def coverage(s) -> dict:
    """What is placed and what is not, by characters, inside a store session `s`: totals, the share placed, and
    the unplaced sources (with whether each one is a known gap) with their documents and characters."""
    tot = s.execute(
        text(
            "select count(*), coalesce(sum(chars), 0) from library.documents "
            "where coalesce(set, '') <> 'repacked-legacy' "
            "and title not like '%olmocr_science_pdfs-adult_content%'"
        )
    ).one()
    placed = s.execute(
        text(
            "select count(*), coalesce(sum(d.chars), 0) from library.documents d "
            "where exists (select 1 from library.document_bookcases x where x.document_id = d.id)"
        )
    ).one()
    gaps = s.execute(
        text(
            "select d.source, count(*) n, coalesce(sum(d.chars), 0) c from library.documents d "
            "where coalesce(d.set, '') <> 'repacked-legacy' "
            "and d.title not like '%olmocr_science_pdfs-adult_content%' "
            "and not exists (select 1 from library.document_bookcases x where x.document_id = d.id) "
            "group by 1 order by 3 desc"
        )
    ).all()
    return {
        "documents": tot[0],
        "chars": int(tot[1]),
        "placed_documents": placed[0],
        "placed_chars": int(placed[1]),
        "unplaced": [
            {"source": g[0], "documents": g[1], "chars": int(g[2]), "known": g[0] in AWAITING}
            for g in gaps
        ],
    }
