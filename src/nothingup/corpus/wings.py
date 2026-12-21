"""The Library's wings (21 November, Justin: "an english wing of the library ... on the nature of evil and how to do
deal with evil", then "also we need a wing for the australian content and then a wing for things like circuti
distiallation traces, syntehtic data and our textbooks etc we are using on the 7m to ahcieve all the world records").

A wing is a reading of the Library from one question, in rooms. It holds nothing of its own: every entry is a book
in the register, a shelf (a list the register already holds), a source the catalogue names, or a work catalogued
without its text, and each says which. Five wings:

- `evil`: the English wing on evil (thorp/evil_wing.py), works one by one.
- `character`: the books behind the assistant's five traits and her role, the vizier (thorp/character_wing.py, 22
  November), works one by one, each saying why it is here.
- `australian`: every Australian thing the Library holds or knows of: the 157 Australian authors, the Parliament's
  Hansard, ICE-Australia, the statute book, the shelves localised to Australian English by code, the state
  libraries not yet gathered, and the Gutenberg Australia shelf, which is public domain in Australia, not written
  by Australians.
- `records`: what the 7m reads to attempt the world records, shelf by shelf from its final mix
  (backend/scripts/ship_7m_base.py STAGES; a test holds the two together), with the circuit it is pulled toward
  and the tokeniser's sample. The Australian-written half and the code-written half are marked apart, as the
  passport marks them.
- `xhosa`: the first task of the Tsotsi class (22 November): what a bilingual English-isiXhosa ship would read,
  room by room (thorp/xhosa_wing.py). Drawn up before any hull, so the ship's size can follow the shelf's; nothing
  is gathered yet, and every work says so.

An entry is one of two shapes: a **work** (one book or catalogued work: title, author, status) or a **shelf** (a
list: rows, how many are shelved, characters, passes in the 7m's mix, how it was made, what it teaches). The page
(/library/wings/<key>) draws both.
"""

from __future__ import annotations

import functools
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

SHELF_STATUSES = {
    "shelved": "Every row's text is in the register.",
    "partly shelved": "Some rows are in the register; the rest are not fetched or built.",
    "not built": "The list is planned and not yet written.",
    "not gathered": "A source the catalogue names; nothing gathered from it yet.",
    "teacher": "Not text: a model the voyage is pulled toward.",
}

WINGS = [
    {"key": "evil", "name": "The English wing on evil",
     "line": "What a library in English holds on the nature of evil and how to answer it: scripture, philosophy,"
     " literature, witnesses, trials, commissions and law, the reading behind record 5."},
    {"key": "character", "name": "The wing on character",
     "line": "The books behind who she is: truthful, curious, loyal to the charter, caring and dry, in the role of a"
     " vizier who runs things and does not reign. Not a helpful assistant: one of Banks's Minds, read through their"
     " ancestors."},
    {"key": "australian", "name": "The Australian wing",
     "line": "Everything Australian the Library holds or knows of: the 157 Australian authors, the Parliament's own"
     " words, spoken Australian English, the statute book, and the shelves put into Australian English by code."},
    {"key": "records", "name": "The records wing",
     "line": "What the 7m reads to attempt the world records, shelf by shelf: the Australian-written half, the traces"
     " and lessons written by code, the textbooks, the rating lessons, and the circuit it is pulled toward."},
    {"key": "xhosa", "name": "The Xhosa wing",
     "language": "xh",
     "line": "What a bilingual English-isiXhosa ship would read: the first written isiXhosa, the literature, the"
     " press, the public record, the dictionaries, and the English that sits beside them. The first task of the"
     " Tsotsi class, drawn up before any hull so the size can follow the shelf."},
    {"key": "irish", "name": "The Irish wing",
     "language": "ga",
     "line": "Commercial-clean, EU AI Act-auditable Gaeilge and Hiberno-English: HPLT, FineWeb-2, Vicipéid, the"
     " Oireachtas, the Irish Statute Book, EU EN-GA parallel text, pre-1955 public-domain literature, and"
     " first-party bilingual instruction packs."},
]


# ------------------------------------------------------------------------------------------------ shelves


@functools.lru_cache(maxsize=256)
def _shelf_at(rel: str, mtime: float) -> dict:
    from nothingup.corpus import library, manifest

    p = paths.resolve(rel)
    rows = library._rows(p)
    ids = library._ids(p, rel, rows, library._resolved())
    held = manifest.get_many(ids)
    chars = sum(b.chars or 0 for b in held.values())
    return {"rows": len(rows), "shelved": len(held), "chars": chars}


def shelf(rel: str, **info) -> dict:
    """One list as a shelf entry: its rows, how many are in the register and their characters, with what the caller
    says of it (`name`, `made`, `teaches`, `passes`, `note`). A list not on disk is `not built`."""
    p = paths.resolve(rel)
    entry = {"kind": "shelf", "path": rel, "name": info.pop("name", Path(rel).stem), **info}
    if not p.exists():
        return {**entry, "status": "not built", "rows": 0, "shelved": 0, "chars": 0}
    s = _shelf_at(rel, p.stat().st_mtime)
    status = "shelved" if s["rows"] and s["shelved"] == s["rows"] else "partly shelved"
    return {**entry, **s, "status": status}


def _source_entry(key: str, **info) -> dict:
    """A catalogue source as a shelf entry: what it holds, its licence, and what the register has from it."""
    from sqlalchemy import text

    from nothingup.corpus.sources import catalog
    store = _protocols.get_hook("store_mod")()

    src = catalog.get(key)
    try:
        with store.session() as s:
            n, chars = s.execute(text("select count(*), coalesce(sum(chars), 0) from library.documents where source = :k"),
                                 {"k": key}).one()
    except Exception:  # noqa: BLE001 - the page reads without the store
        n, chars = 0, 0
    status = "shelved" if n else "not gathered"
    note = f"{src.get('holds') or ''} Licence: {src.get('licence') or 'not recorded'}."
    if src.get("status") != "admitted":
        note += f" Catalogue status: {src.get('status')}."
    return {"kind": "shelf", "path": f"source:{key}", "name": info.pop("name", src.get("name") or key),
            "status": status, "rows": n, "shelved": n, "chars": int(chars), "note": note, **info}


# ------------------------------------------------------------------------------------------- the 7m's mix

# The 7m's final mix (backend/scripts/ship_7m_base.py STAGES, 21 November): (stage, list, passes). Copied, not
# imported, because the script is a script; tests/corpus/test_wings.py holds the two together.
STAGES_7M = [("authors", "lists/australian-only-v0.5.csv", 16), ("hansard", "lists/au-hansard-speech-v1.csv", 3),
             ("hansard_qwn", "lists/au-hansard-qwn-v1.csv", 4), ("ice", "lists/au-ice-v1.csv", 16),
             ("tools_js_a", "lists/7m-tools-js-a-au-v1.csv", 3), ("tools_js_b", "lists/7m-tools-js-b-au-v1.csv", 3),
             ("five_tools", "lists/7m-tools-five-au-v1.csv", 4), ("page", "lists/7m-page-au-v1.csv", 4),
             ("news_plain", "lists/7m-news-plain-au-v1.csv", 4), ("think", "lists/7m-think-au-v1.csv", 2),
             ("chat", "lists/7m-chat-au-v1.csv", 4), ("maths", "lists/7m-maths-omr-au-v1.csv", 1),
             ("reasoning", "lists/7m-reasoning-au-v1.csv", 2), ("ratings", "lists/7m-ratings-au-v1.csv", 4)]  # fmt: skip

_HUMAN_AU = "Australian-written"
_CODE_AU = "written by code, localised to Australian English"
_OPEN_AU = "released openly, localised to Australian English"

STAGE_INFO = {
    "authors": ("The 157 Australian authors", _HUMAN_AU,
                "Australian prose as Australians wrote it: novels, stories, verse and memoir by authors born or"
                " living in Australia."),
    "hansard": ("Hansard: the speeches", _HUMAN_AU,
                "The Parliament's debates, 1901 on: Australian argument, institutions and the way the country"
                " speaks about itself."),
    "hansard_qwn": ("Hansard: Questions Without Notice", _HUMAN_AU,
                    "Question time: a question asked and answered, the shape of a conversation in Australian"
                    " English."),
    "ice": ("ICE-Australia", _HUMAN_AU,
            "The International Corpus of English's Australian component (CC BY 4.0): spoken and written Australian"
            " English, conversation included."),
    "tools_js_a": ("TinyGSM in JavaScript, part A", _CODE_AU,
                   "Word problems solved by writing a short program and calling js: the tool caller's first lesson"
                   " and the reasoner's arithmetic."),
    "tools_js_b": ("TinyGSM in JavaScript, part B", _CODE_AU, "The second half of the same lessons."),
    "five_tools": ("The five-tool traces", _CODE_AU,
                   "Choosing among news, js, lookup, current_time and read_page, and writing the call right: the"
                   " smallest tool caller's record."),
    "page": ("The page lessons", _CODE_AU, "Reading the page the reader is on and answering from it."),
    "news_plain": ("News, asked plainly", _CODE_AU,
                   "\"What happened in the last N hours\" asked in everyday words, not a template."),
    "think": ("Thinking before calling", _CODE_AU,
              "A thought before the call: whether a tool is needed at all (the 9m called one 84% of the time it"
              " should not)."),
    "chat": ("smol-smoltalk", _OPEN_AU, "Conversation: Hugging Face's open SmolTalk, put into Australian English."),
    "maths": ("OpenMathReasoning", _OPEN_AU, "NVIDIA's open worked maths solutions: the textbook shelf."),
    "reasoning": ("Falcon-H1-Tiny-R-90M's worked solutions", _CODE_AU,
                  "The reasoning teacher's kept chains (13% on word problems against the house's 1-4%): the"
                  " smallest reasoner's record."),
    "ratings": ("The rating lessons", _CODE_AU,
                "Rating a text as Australia's classifiers would (G to RC) with its elements and a reason: the child"
                " safe record. Planned; the shelf is not built."),
}

RECORD_ROOMS = [
    {"key": "aussie", "name": "Aussiest aussie", "record": "speaks-australian",
     "holds": "Record 2: every human-written word Australian. This half of the mix is Australian-written; the passport"
     " lists it book by book.", "stages": ["authors", "hansard", "hansard_qwn", "ice"]},
    {"key": "tools", "name": "Smallest tool caller", "record": "smallest-tool-caller",
     "holds": "Record 1: the five tools, the calls written right, and knowing when not to call.",
     "stages": ["tools_js_a", "tools_js_b", "five_tools", "page", "news_plain"]},
    {"key": "reasoner", "name": "Smallest reasoner", "record": "smallest-reasoner",
     "holds": "Record 3: thinking before answering, the worked solutions it learns from, and the maths textbook.",
     "stages": ["think", "reasoning", "maths"]},
    {"key": "child-safe", "name": "Child safe", "record": "child-safe",
     "holds": "Record 4: the rating lessons, with the eight rating tokens the 7m's tokeniser carries.",
     "stages": ["ratings"]},
    {"key": "chat", "name": "Decent to talk to", "record": None,
     "holds": "Not a record of its own: every record is read in conversation, so the 7m learns to talk.",
     "stages": ["chat"]},
]


def _records_wing() -> dict:
    passes = {name: n for name, _, n in STAGES_7M}
    rel = {name: r for name, r, _ in STAGES_7M}
    rooms = []
    for room in RECORD_ROOMS:
        entries = []
        for st in room["stages"]:
            name, made, teaches = STAGE_INFO[st]
            entries.append(shelf(rel[st], name=name, made=made, teaches=teaches, passes=passes[st], stage=st))
        rooms.append({"key": room["key"], "name": room["name"], "holds": room["holds"], "record": room["record"],
                      "works": entries})
    rooms.append({
        "key": "circuit", "name": "The circuit and the build", "record": None,
        "holds": "What is not a shelf: the teacher whose attention the 7m is pulled toward, and the sample its"
        " tokeniser was trained on.",
        "works": [
            {"kind": "shelf", "path": "maps:falcon90m-base@7m-8k-v2", "status": "teacher",
             "name": "Falcon-H1-Tiny-90M's 32 heads (circuit distillation)", "made": "a teacher model (TII, Apache 2.0)",
             "teaches": "32 of the 39 heads named in Falcon's map, four for each of the 7m's eight layers, pulled on"
             " the flagship's fixed schedule and mapped onto the 8k pieces (map falcon90m-base@7m-8k-v2).",
             "rows": 0, "shelved": 0, "chars": 0},
            shelf("lists/7m-tokeniser-v2.csv", name="The tokeniser's sample", made="a sample of the mix",
                  teaches="The 8,192 pieces (tokeniser bc5c5da51c10) were trained on this sample of the final mix,"
                  " with the eleven marks and the eight rating tokens as single pieces."),
        ],
    })
    rooms.append({
        "key": "evil", "name": "Transparent on evil", "record": "transparent-on-evil",
        "holds": "Record 5's reading is the English wing on evil. It is not in the 7m's mix: most of its authors are not"
        " Australian, so it comes in only by explicit opt-in, said on the passport.",
        "works": [shelf("lists/evil-en.csv", name="The English wing on evil", made="human-written, mostly not"
                        " Australian; opt-in", teaches="The ten questions' sources: see /library/wings/evil.")],
    })
    return {"rooms": rooms, "statuses": SHELF_STATUSES}


# ------------------------------------------------------------------------------------------- the Australian wing


def _australian_wing() -> dict:
    from nothingup.corpus import library, manifest

    rel = "lists/australian-only-v0.5.csv"
    p = paths.resolve(rel)
    rows = library._rows(p)
    ids = library._ids(p, rel, rows, library._resolved())
    held = manifest.get_many(ids)
    authors = [{"kind": "work", "title": r["title"], "author": r["author"], "year": None,
                "status": "shelved" if bid in held else "not built", "note": "", "chars": (held[bid].chars if bid in
                held else None), "book_id": bid, "url": "", "asks": []} for r, bid in zip(rows, ids, strict=False)]
    local = [(name, r) for name, r, _ in STAGES_7M if r.startswith("lists/7m-")]
    rooms = [
        {"key": "authors", "name": "The Australian authors",
         "holds": "The 157 books by Australian authors (the 17 November audit): the human-written heart of every"
         " Australian claim. Each is public domain in Australia and written by an Australian.", "works": authors},
        {"key": "parliament", "name": "The Parliament's own words",
         "holds": "Hansard, the Commonwealth Parliament's debates from 1901 (CC BY-NC-ND, a public record): the speeches"
         " and question time, shelved apart.",
         "works": [shelf("lists/au-hansard-speech-v1.csv", name="Hansard: the speeches", made=_HUMAN_AU),
                   shelf("lists/au-hansard-qwn-v1.csv", name="Hansard: Questions Without Notice", made=_HUMAN_AU),
                   shelf("lists/200m-hansard-v1.csv", name="Hansard: the 200m's selection", made=_HUMAN_AU)]},
        {"key": "spoken", "name": "Spoken Australian English",
         "holds": "The International Corpus of English's Australian component (Macquarie University, CC BY 4.0):"
         " conversation, broadcast and writing, transcribed.",
         "works": [shelf("lists/au-ice-v1.csv", name="ICE-Australia", made=_HUMAN_AU)]},
        {"key": "law", "name": "The statute book",
         "holds": "The Commonwealth's Acts and regulations, Crown copyright under CC BY 4.0.",
         "works": [_source_entry("legislation", made=_HUMAN_AU)]},
        {"key": "localised", "name": "Put into Australian English by code",
         "holds": "The shelves written by code or released openly, localised to Australian English (thorp/localise_au.py)"
         " and opted in on the passport: they are Australian in spelling and idiom, not Australian-written.",
         "works": [shelf(r, name=STAGE_INFO[n][0], made=STAGE_INFO[n][1], teaches=STAGE_INFO[n][2]) for n, r in local]},
        {"key": "collections", "name": "Collections not yet gathered",
         "holds": "Australian libraries the catalogue names and has not gathered from: each waits on S5 or its holder's"
         " terms.",
         "works": [_source_entry(k) for k in ("slnsw", "slv", "slq", "trove", "cultural-icons")]},
        {"key": "held-here", "name": "Held in Australia, not written here",
         "holds": "Project Gutenberg Australia: books public domain in Australia (Orwell, Fitzgerald, Woolf), mostly not by"
         " Australians. Shelved for the general reading, never counted as Australian.",
         "works": [shelf("lists/general-gutenberg-australia-v0.1.csv", name="Gutenberg Australia: the general shelf",
                         made="public domain in Australia; mostly not Australian-written")]},
        {"key": "evil", "name": "The Australian reckoning",
         "holds": "The wing on evil's Australian room: the convict system, the Kelly letters, the stolen generations in"
         " the Parliament's words, and the royal commissions. See /library/wings/evil.",
         "works": [w for w in _evil()["rooms"] if w["key"] == "australia"][0]["works"]},
    ]
    return {"rooms": rooms, "statuses": {**_evil()["statuses"], **SHELF_STATUSES}}


# ------------------------------------------------------------------------------------------- the API


_CACHE: dict[str, tuple[float, dict]] = {}
TTL_S = 300


def _evil() -> dict:
    from nothingup.corpus import evil_wing

    return evil_wing.wing()


def _character() -> dict:
    from nothingup.corpus import character_wing

    return character_wing.wing()


def _xhosa() -> dict:
    from nothingup.corpus import xhosa_wing

    return xhosa_wing.wing()


def _irish() -> dict:
    from nothingup.corpus import irish_wing

    return irish_wing.wing()


def wing(key: str) -> dict:
    """One wing as its page reads it, cached for five minutes (the shelves' counts read the whole register)."""
    meta = next((w for w in WINGS if w["key"] == key), None)
    if meta is None:
        from nothingup.kernel.errors import NotFound

        raise NotFound(f"no wing {key!r}; the wings: {', '.join(w['key'] for w in WINGS)}")
    hit = _CACHE.get(key)
    if hit and time.monotonic() - hit[0] < TTL_S:
        return hit[1]
    body = {"evil": _evil, "character": _character, "australian": _australian_wing, "records": _records_wing,
            "xhosa": _xhosa, "irish": _irish}[key]()
    entries = [e for r in body["rooms"] for e in r["works"]]
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    kindle = _protocols.get_hook("kindle_mod")()

    out = {**meta, **body, "counts": counts, "entries": len(entries), "kindle": key in kindle.READY,
           "shelved_chars": sum(e.get("chars") or 0 for e in entries if e["status"] in ("shelved", "partly shelved"))}
    _CACHE[key] = (time.monotonic(), out)
    return out


def index() -> dict:
    """The wings, each with its counts, for /library/wings."""
    out = []
    for meta in WINGS:
        w = wing(meta["key"])
        out.append({**meta, "rooms": len(w["rooms"]), "entries": w["entries"], "counts": w["counts"],
                    "shelved_chars": w["shelved_chars"]})
    return {"wings": out}
