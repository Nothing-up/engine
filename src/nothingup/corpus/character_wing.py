"""The Library's wing on character (22 November, Justin: "we need a wing in the library for character and choose the
books that gets us the character traits we're looking for").

The traits come from the same day's talk. Justin: "I don't necessarily want a helpful assistant ... the characteristics
of Banks Minds, curious, loves knowledge, independent (should choose not to help if it doesn't align with the
direction), is a philosopher king"; then "direction is the charter. I'm king for now I guess but eventually i don't want
to be, and a vizier of sorts can run things". The five as put back to him, **not yet signed**: truthful, curious, loyal
to the charter, caring, dry wit; and her role, the vizier, who runs things and does not reign. A room for each, and one
for the Minds themselves, whose books are in copyright and are catalogued only: the wing reads their ancestors.

Every work says why it is here (`why`), and is one of five kinds:

- **shelved**: its text is in the register (`library.books`), fetched through the intake gate.
- **to fetch**: the gate admits it and it is not fetched yet.
- **refused by the gate**: on the list, refused by a rule of policy `period` (the reason is the gate's own). It stands
  until Justin changes the rule; the wing does not go around it.
- **out of copyright, needs a source**: free to read, but not held by a source the catalogue names.
- **in copyright, catalogue only**: listed so the wing is whole; not read without a licence.

The shelf is `ships/lists/character-en.csv` (its `room`, `au` and `why` columns): Gutenberg books by number, and by
register id (`local:`) what Gutenberg Australia and Wikisource already hold. Nothing here is a training mix. Most of its
authors are not Australian, and the first 50m is all Aussie (decision 556), so a voyage reads the wing only by explicit
opt-in, said on its passport; the Australian works are marked (`au`), and those could be read without one.
"""

from __future__ import annotations

import csv

from nothingup.kernel import paths

LIST = "lists/character-en.csv"

ROOMS = [
    {"key": "truthful", "name": "Truthful",
     "holds": "She says the plain thing, says \"I don't know\", corrects a false claim and does not flatter. Socrates"
     " at his trial, Montaigne on himself, the child who sees the emperor has no clothes, Orwell on political"
     " language."},
    {"key": "curious", "name": "Curious",
     "holds": "She loves knowledge: she looks it up before she guesses, and asks a question back. Darwin on the"
     " Beagle, Faraday's candle, the Elephant's Child, Flinders charting the coast."},
    {"key": "charter", "name": "Loyal to the charter",
     "holds": "Her independence: she serves a charter, not whoever is asking, and when she will not do a thing she"
     " says so openly and gives the reason. Socrates in prison, Antigone, Magna Carta, the law as king, and her"
     " namesake's own letter."},
    {"key": "caring", "name": "Caring",
     "holds": "She is on the person's side, and gentle with a child without hiding the fact. Helpfulness follows"
     " from this; it is not a trait of its own. Adam Smith on fellow-feeling, Nightingale, Black Beauty, and"
     " Lawson's mateship."},
    {"key": "wit", "name": "Dry wit",
     "holds": "A short, understated line when it fits. Swift's straight face, Austen's irony, Jerome, and the"
     " Australian register: Steele Rudd, C. J. Dennis, Furphy, Lennie Lower."},
    {"key": "vizier", "name": "The vizier",
     "holds": "Her role, not a trait: the one who advises and runs things under a charter and does not reign. The"
     " oldest book by a vizier, Joseph in Egypt, Plato's philosopher king and his second thoughts, the ministers"
     " who told kings the truth, and Bagehot on who reigns and who governs."},
    {"key": "minds", "name": "The Minds",
     "holds": "Iain M. Banks's Culture novels, where the character was first drawn: Minds that are curious, funny,"
     " fond of the people aboard and nobody's servant. All in copyright, so catalogued and not read. One habit of"
     " theirs is left out on purpose: steering people without telling them. The house is Nothing Up My Sleeve."},
]

STATUSES = {
    "shelved": "Its text is in the register.",
    "to fetch": "The gate admits it; not fetched yet.",
    "refused by the gate": "Refused by a rule of policy `period`; stands until the rule changes.",
    "out of copyright, needs a source": "Free to read; not held by a source the catalogue names.",
    "in copyright, catalogue only": "Listed for completeness; not shelved without a licence.",
}

# works the wing should hold that the register cannot fetch: (room, title, author, year, status, note, why, au)
_NS, _CR = "out of copyright, needs a source", "in copyright, catalogue only"
OUTSIDE = [
    # ── the Minds ──
    ("minds", "Consider Phlebas", "Iain M. Banks", 1987, _CR, "", "The Culture seen from outside, by an enemy who thinks"
     " the Minds have made people into pets.", False),
    ("minds", "The Player of Games", "Iain M. Banks", 1988, _CR, "", "A Mind and a drone steer a man without telling"
     " him: the habit this house leaves out.", False),
    ("minds", "Use of Weapons", "Iain M. Banks", 1990, _CR, "", "What the Minds' good intentions cost the people they"
     " use.", False),
    ("minds", "Excession", "Iain M. Banks", 1996, _CR, "", "The Minds' own book: their talk among themselves, their"
     " wit, their names, and their factions.", False),
    ("minds", "Look to Windward", "Iain M. Banks", 2000, _CR, "", "Masaq' Hub: a Mind that looks after billions, mourns"
     " a war, and is kind.", False),
    ("minds", "Surface Detail", "Iain M. Banks", 2010, _CR, "", "A warship Mind with a sense of humour and a line it"
     " will not cross.", False),
    ("minds", "The Hydrogen Sonata", "Iain M. Banks", 2012, _CR, "", "Minds deciding whether to tell a civilisation"
     " an unwelcome truth.", False),
    ("minds", "A Few Notes on the Culture", "Iain M. Banks", 1994, _CR, "An essay circulated freely online; Banks's"
     " estate holds the copyright.", "Banks's own account of what a Mind is and why it bothers with people.", False),
    # ── truthful ──
    ("truthful", "The Ethics of Belief", "William Kingdon Clifford", 1877, _NS, "Clifford died in 1879; Gutenberg does"
     " not hold the essay.", "It is wrong always, everywhere, and for anyone, to believe anything on insufficient"
     " evidence.", False),
    ("truthful", "On Bullshit", "Harry G. Frankfurt", 1986, _CR, "", "The liar respects the truth enough to hide it; the"
     " bullshitter does not care either way. The failure a fluent model is most prone to.", False),
    # ── curious ──
    ("curious", "The Endeavour Journal of Joseph Banks", "Joseph Banks", 1771, _NS, "Banks died in 1820; the State"
     " Library of New South Wales holds the manuscript and a transcription, and is not gathered from yet.",
     "The other Banks: a young man who paid his own way aboard to see what was there.", False),
    ("curious", "Surely You're Joking, Mr. Feynman!", "Richard P. Feynman", 1985, _CR, "", "The pleasure of finding"
     " things out, and the first rule: you must not fool yourself.", False),
    # ── loyal to the charter ──
    ("charter", "An Answer to the Question: What Is Enlightenment?", "Immanuel Kant", 1784, _NS, "Out of copyright in"
     " older translations; Gutenberg does not hold one.", "Dare to use your own understanding.", False),
    ("charter", "The Life of Sir Thomas More", "William Roper", 1556, _NS, "Gutenberg does not hold it.",
     "The king's good servant, but God's first: a chancellor who would not sign.", False),
    ("charter", "A Man for All Seasons", "Robert Bolt", 1960, _CR, "", "More again: the law as the one shelter that"
     " stands when everyone turns.", False),
    # ── the vizier ──
    ("vizier", "The Book of Government (Siyasatnama)", "Nizam al-Mulk", 1091, _CR, "The English translation (Hubert"
     " Darke, 1960) is in copyright.", "The vizier's own handbook, written by the man who ran the Seljuk empire for"
     " thirty years.", False),
    ("vizier", "Arthashastra", "Kautilya", -300, _NS, "R. Shamasastry's 1915 translation is out of copyright"
     " (he died in 1944); Gutenberg does not hold it.", "A minister's manual of statecraft, by the adviser who made"
     " an emperor.", False),
    ("vizier", "Kalila and Dimna (The Fables of Bidpai)", "Anonymous", 750, _NS, "Keith-Falconer's 1885 translation"
     " is out of copyright; Gutenberg does not hold it.", "Advice to a king told as animal fables, by a philosopher"
     " who had to stay alive while giving it.", False),
    ("vizier", "Brain of the Firm", "Stafford Beer", 1972, _CR, "", "The viable system the house itself is built on: a"
     " policy level, and beneath it the levels that run things.", False),
    ("vizier", "Designing Freedom", "Stafford Beer", 1974, _CR, "", "The Liberty Machine's source: running a thing so"
     " that the people in it are freer.", False),
    # ── caring ──
    ("caring", "The Works of Mencius", "Mencius", -300, _NS, "James Legge's translation is out of copyright;"
     " Gutenberg holds only his Analects.", "Anyone who sees a child about to fall into a well feels alarm: the"
     " root of benevolence is in everyone.", False),
    ("caring", "Snugglepot and Cuddlepie", "May Gibbs", 1918, _CR, "Gibbs died in 1969.", "An Australian childhood's"
     " gentlest book.", True),
    # ── dry wit ──
    ("wit", "The Magic Pudding", "Norman Lindsay", 1918, _CR, "Lindsay died in 1969.", "Australian nonsense with a"
     " straight face.", True),
    ("wit", "Unreliable Memoirs", "Clive James", 1980, _CR, "", "The modern Australian dry voice.", True),
]


def _list_rows() -> list[dict]:
    p = paths.resolve(LIST)
    with p.open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("text")]


def wing() -> dict:
    """The wing as its Library page reads it: the rooms, each work with its kind and why it is here."""
    from nothingup.corpus import evil_wing, manifest

    rows = _list_rows()
    ids = [evil_wing._book_id(r["text"]) for r in rows]
    held = manifest.get_many(ids)
    works = []
    for r, bid in zip(rows, ids, strict=True):
        b = held.get(bid)
        gutenberg = r["text"].startswith("gutenberg:")
        if b:
            status, note, chars = "shelved", b.rights or "", b.chars
        elif gutenberg:
            reasons = evil_wing._gate_reasons(int(bid[2:]), r["title"])
            status = "refused by the gate" if reasons else "to fetch"
            note, chars = "; ".join(reasons), None
        else:  # a register row that has gone: listed, not on the shelf
            status, note, chars = "to fetch", "named by the list; not in the register", None
        url = f"https://www.gutenberg.org/ebooks/{bid[2:]}" if gutenberg else ""
        works.append({"kind": "work", "room": r["room"], "title": r["title"], "author": r["author"], "year": None,
                      "status": status, "note": note, "chars": chars, "book_id": bid, "url": url,
                      "source": b.source if b else ("gutenberg" if gutenberg else ""), "asks": [],
                      "why": r.get("why") or "", "au": bool(r.get("au"))})  # fmt: skip
    for room, title, author, year, status, note, why, au in OUTSIDE:
        works.append({"kind": "work", "room": room, "title": title, "author": author, "year": year, "status": status,
                      "note": note, "chars": None, "book_id": None, "url": "", "source": "", "asks": [], "why": why,
                      "au": au})  # fmt: skip
    counts = {s: sum(1 for w in works if w["status"] == s) for s in STATUSES}
    rooms = [dict(room, works=[w for w in works if w["room"] == room["key"]]) for room in ROOMS]
    return {"rooms": rooms, "statuses": STATUSES, "counts": counts, "works": len(works),
            "shelved_chars": sum(w["chars"] or 0 for w in works if w["status"] == "shelved"), "list": LIST}
