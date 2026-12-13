"""The Library's Xhosa wing (22 November, Justin: "add another one [class] provisionally called Tsotsi and the first
thing this new class of ship needs to do is to create a new library wing for Xhosa, so that we can train a bilingual
ship. Not sure what size that becomes achievable, I'd imagine 50m parameters").

The wing is the first task of the Tsotsi class: what a bilingual English-isiXhosa ship would read. It is drawn up
before any hull is, so the size of the ship can follow the size of the shelf rather than the other way round. Nothing
in it is gathered yet, and every entry says so: a work is one of four kinds, none of them `shelved` today.

- **out of copyright, needs a source**: free to read, but not held by a source the catalogue names.
- **public record, needs a source**: an official text free to read (the Constitution, the Parliament's Hansard);
  it needs a source in the catalogue (thorp/sources/catalog.py) with its licence before a line is shelved.
- **openly licensed, needs a source**: released under an open licence (Masakhane's corpora and benchmarks);
  the licence is recorded where it is known, and must be confirmed before shelving.
- **in copyright, catalogue only**: the modern field (Lelapa AI's InkubaLM, and the contemporary writers); listed so
  the wing is whole, not read without a licence the house does not hold.

Nothing here is a training mix. A voyage reads the wing only when its charter names it, and a bilingual claim still
needs every human-written text to be named with its language and nation on the passport. The wing's line of the
register is what it would hold, room by room; the first fetch has not run, so the honest counts are zero shelved.
"""

from __future__ import annotations

STATUSES = {
    "out of copyright, needs a source": "Public domain; not held by a source the catalogue names yet.",
    "public record, needs a source": "Free to read; needs a catalogued source and its licence first.",
    "openly licensed, needs a source": "Released under an open licence; the licence is to confirm before shelving.",
    "in copyright, catalogue only": "Listed so the wing is whole; not shelved without a licence.",
}

ROOMS = [
    {"key": "scripture", "name": "The first written isiXhosa",
     "holds": "The texts that fixed the written language: the Bible translation made at Lovedale, and the first"
     " hymns. Public domain, and the foundation every later writer read."},
    {"key": "literature", "name": "isiXhosa literature",
     "holds": "The writers who made isiXhosa a literature: Mqhayi's novels and poetry, the imbongi praise poetry,"
     " and the women who wrote for the newspapers."},
    {"key": "press", "name": "The Xhosa press",
     "holds": "The newspapers that first wrote isiXhosa for an audience: Isigidimi SamaXhosa, Imvo Zabantsundu and"
     " Umteteli wa Bantu, where the poets and the politics met."},
    {"key": "language", "name": "The language itself",
     "holds": "The dictionaries and grammars that recorded the language: Kropf's dictionary and the early"
     " grammars, so a ship reads the tongue with its own tools beside it."},
    {"key": "record", "name": "The public record in isiXhosa",
     "holds": "The modern state's own isiXhosa: the Constitution's official translation, the Parliament's Hansard,"
     " and the anthem. A public record a ship may read and quote."},
    {"key": "parallel", "name": "English and isiXhosa side by side",
     "holds": "The same thing in two tongues, so a bilingual ship learns to turn one into the other: Masakhane's"
     " open parallel corpora and translations, and the English that stands beside each isiXhosa text."},
    {"key": "field", "name": "The African-language field",
     "holds": "Who else works this coast: Masakhane, SADiLaR and Lelapa AI's InkubaLM. Rivals to be read beside,"
     " not sources to shelve."},
]

_WORKS = [
    # ── scripture ──
    ("scripture", "The Bible in isiXhosa (1859)", "the Lovedale Mission Press translation", 1859,
     "out of copyright, needs a source", "The complete translation that fixed written isiXhosa. Public domain;"
     " digitised at several libraries, none in the catalogue yet.", ""),
    ("scripture", "Ntsikana's Great Hymn and the first Xhosa hymns", "Ntsikana kaGabha", 1820,
     "out of copyright, needs a source", "The first known composition in isiXhosa. Public domain; needs a source.",
     ""),
    # ── literature ──
    ("literature", "Ityala Lamawele (The Lawsuit of the Twins)", "S.E.K. Mqhayi", 1914,
     "out of copyright, needs a source", "Mqhayi died in 1945, so the text is public domain; the Lovedale edition"
     " is not in the catalogue.", ""),
    ("literature", "U-Don Jadu", "S.E.K. Mqhayi", 1929,
     "out of copyright, needs a source", "Mqhayi's novel, public domain; not in the catalogue.", ""),
    ("literature", "The praise poetry (izibongo)", "the imbongi tradition", None,
     "out of copyright, needs a source", "Transcribed praise poetry; the oral tradition is public domain, the"
     " editions are to be checked.", ""),
    ("literature", "Nontsizi Mgqwetho's poems in Umteteli wa Bantu", "Nontsizi Mgqwetho", 1920,
     "in copyright, catalogue only", "The most quoted early Xhosa woman poet; her death year is not settled here,"
     " so treated as in copyright until shown otherwise.", ""),
    # ── press ──
    ("press", "Isigidimi SamaXhosa (1870–1888)", "Lovedale Mission Press", 1870,
     "out of copyright, needs a source", "The first Xhosa newspaper. Public domain; digitised, needs a source.",
     ""),
    ("press", "Imvo Zabantsundu (1884–)", "John Tengo Jabavu", 1884,
     "out of copyright, needs a source", "Jabavu died in 1921, so the early run is public domain; needs a source.",
     ""),
    ("press", "Umteteli wa Bantu (1920s)", "the Chamber of Mines", 1920,
     "out of copyright, needs a source", "The paper Mgqwetho wrote in; the early run is public domain, needs a"
     " source.", ""),
    # ── language ──
    ("language", "A Kafir-English Dictionary", "Albert Kropf", 1899,
     "out of copyright, needs a source", "The dictionary that recorded the language; public domain, not in the"
     " catalogue.", ""),
    ("language", "A Xhosa Grammar", "J. McLaren (revised W.G. Bennie)", 1906,
     "out of copyright, needs a source", "The early grammar; public domain, not in the catalogue.", ""),
    # ── record ──
    ("record", "The Constitution of the Republic of South Africa, 1996 (isiXhosa)", "Republic of South Africa",
     1996, "public record, needs a source", "The official isiXhosa translation; a public record, free to read,"
     " needing a catalogued source.", "https://www.justice.gov.za/legislation/constitution/"),
    ("record", "Nkosi Sikelel' iAfrika", "Enoch Sontonga", 1897,
     "public record, needs a source", "The anthem, whose isiXhosa and isiZulu lines every South African knows; a"
     " public record, needs a source.", ""),
    ("record", "The Parliament's Hansard in isiXhosa", "Parliament of the Republic of South Africa", 1994,
     "public record, needs a source", "The debates in isiXhosa; a public record, needs a catalogued source and"
     " its licence.", ""),
    # ── parallel ──
    ("parallel", "Masakhane's parallel corpora and translations", "the Masakhane collective", 2019,
     "openly licensed, needs a source", "Open corpora and benchmarks for African languages, isiXhosa among them"
     " (CC, in parts); the licence per set is to confirm before shelving.", "https://www.masakhane.io/"),
    ("parallel", "SADiLaR's language resources for isiXhosa", "SADiLaR", 2017,
     "openly licensed, needs a source", "The South African centre's corpora and tools; openly released, needing"
     " a catalogued source and licence.", "https://sadilar.org/"),
    # ── field ──
    ("field", "InkubaLM", "Lelapa AI", 2024,
     "in copyright, catalogue only", "A 400M model trained on isiZulu, isiXhosa, Yoruba, Hausa and Swahili with"
     " English and French: the rival a bilingual ship is read beside, not a source to shelve.",
     "https://huggingface.co/lelapa"),
    ("field", "Masakhane's models and benchmarks", "the Masakhane collective", 2019,
     "in copyright, catalogue only", "The community's trained models and leaderboards: the field's own work,"
     " catalogued so the wing is whole.", "https://huggingface.co/masakhane"),
]


def wing() -> dict:
    """The wing as its Library page reads it: the rooms, each work with its kind and why it is here."""
    works = [
        {"kind": "work", "room": room, "title": title, "author": author, "year": year, "status": status,
         "note": note, "chars": None, "book_id": None, "url": url, "source": "", "asks": [], "why": "",
         "au": False, "language": "xh"}
        for room, title, author, year, status, note, url in _WORKS
    ]
    counts = {s: sum(1 for w in works if w["status"] == s) for s in STATUSES}
    rooms = [dict(room, works=[w for w in works if w["room"] == room["key"]]) for room in ROOMS]
    return {"rooms": rooms, "statuses": STATUSES, "counts": counts, "works": len(works),
            "shelved_chars": 0, "list": ""}
