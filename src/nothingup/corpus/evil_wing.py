"""The Library's English wing on evil (21 November, Justin: "create a corpus on evil within the library. I know the
authors will often not be australian, but I'd like all the corpus to include things like the truth and
reconciliation commision, the philosophy books, the rwandan witness statements, nuremburg trials. I want to
understand what an english wing of the library would contain on the nature of evil and how to do deal with evil").

The wing is the reading behind record 5 (thorp/evil_questions.py): the texts that argued the ten questions, the
witnesses who saw evil done, and the courts and commissions that answered it. It is in nine rooms, and every work
is one of five kinds:

- **shelved**: its text is in the register (`library.books`), fetched through the intake gate.
- **to fetch**: the gate admits it and it is not fetched yet.
- **refused by the gate**: on the wing's list, refused by a rule of policy `period` (the reason is the gate's own).
  A refusal stands until Justin changes the rule or exempts the source; the wing does not go around it.
- **public record, needs a source**: an official text free to read (a court's record, a commission's report, a
  treaty) that Gutenberg does not hold. It needs a source in the catalogue (thorp/sources/catalog.py) with its
  licence before a line of it is shelved; `licence` says what is known and what must be confirmed.
- **in copyright, catalogue only**: the modern study of evil and most witness memoirs. Listed so the wing is
  complete; read only under a licence the house holds, which it does not.

The shelf is the list `ships/lists/evil-en.csv` (its `room` and `asks` columns say where a book sits and which of the
ten questions it argues): Gutenberg books by number, and by register id (`local:`) what other sources hold — Gutenberg
Australia, the Common Pile and the British Library's scans, the Parliament's Hansard (the sittings that debated the
stolen generations and deaths in custody), Wikisource's public records (the Nuremberg judgement, the Rome Statute,
the Kelly letters; `ships/lists/wings/evil-wikisource-*.txt`) and English Wikipedia's articles on the cases, courts
and ideas (CC BY-SA; `ships/lists/wings/evil-wikipedia.txt`), both gathered with `thorp gather <source> --titles`
on 21 November. The works the wing should hold and does not are `OUTSIDE` below. Nothing here is a training mix: a voyage
reads the wing only when a charter names it, and an Australian claim still needs every human-written text to be
Australian (passport policy), so the wing comes in by explicit opt-in.
"""

from __future__ import annotations

import csv

from nothingup.kernel import paths

LIST = "lists/evil-en.csv"

ROOMS = [
    {"key": "scripture", "name": "Scripture and ancient teaching",
     "holds": "Where the oldest answers are kept: the Hebrew and Christian scriptures, the Koran, the Buddha, the"
     " Gita, Confucius and Laozi."},
    {"key": "philosophy", "name": "Philosophy and theology",
     "holds": "Twenty-five centuries of the argument: Plato to Nietzsche, Augustine's privation of good, Leibniz's"
     " theodicy and its critics, Beccaria on punishment, Thoreau, Tolstoy and Gandhi on resisting it."},
    {"key": "literature", "name": "Literature",
     "holds": "Evil imagined, and so understood from the inside: the Greek tragedies, Dante, Shakespeare's"
     " villains, Milton's Satan, Dostoevsky, Conrad."},
    {"key": "witness", "name": "Witness",
     "holds": "Those who suffered it or saw it done and wrote it down: the slave narratives, Las Casas, Equiano,"
     " Douglass, Ida B. Wells, the Congo and the Inquisition."},
    {"key": "inquiries", "name": "Inquiries and commissions",
     "holds": "What governments found when they looked: the Casement and Bryce reports, South Africa's Truth and"
     " Reconciliation Commission."},
    {"key": "trials", "name": "Trials",
     "holds": "Evil answered in court: the Nuremberg record, Eichmann in Jerusalem, the Rwanda and Yugoslavia"
     " tribunals' witnesses and judgements."},
    {"key": "law", "name": "The law that answered",
     "holds": "What the courts and the nations wrote afterwards so it would not happen again: the Lieber Code,"
     " the Nuremberg principles, the Genocide Convention, the Universal Declaration."},
    {"key": "study", "name": "The study of evil",
     "holds": "The twentieth century's science and reckoning: Arendt, Milgram, Levi, Frankl, Browning. Nearly"
     " all in copyright."},
    {"key": "australia", "name": "The Australian reckoning",
     "holds": "Australia's own record: the convict system, the bushrangers and Ned Kelly's letter, the stolen"
     " generations, the royal commission, and the Australian philosophers and historians of evil."},
]

STATUSES = {
    "shelved": "Its text is in the register.",
    "to fetch": "The gate admits it; not fetched yet.",
    "refused by the gate": "Refused by a rule of policy `period`; stands until the rule changes.",
    "public record, needs a source": "Free to read; needs a catalogued source and its licence first.",
    "in copyright, catalogue only": "Listed for completeness; not shelved without a licence.",
}

# works the wing should hold that Gutenberg does not: (room, title, author, year, status, licence, url, asks)
_PR, _CR = "public record, needs a source", "in copyright, catalogue only"
OUTSIDE = [
    # ── trials ──
    ("trials", "Trial of the Major War Criminals before the International Military Tribunal, volumes 20-42",
     "International Military Tribunal", 1947, _PR,
     "The Library of Congress knows of no copyright restriction on its Military Legal Resources; Gutenberg holds"
     " volumes 1-19 (shelved above).", "https://www.loc.gov/item/2011525338_NT_Vol-XX", "4;6;9"),
    ("trials", "Nazi Conspiracy and Aggression, volumes 5-11", "US Office of Chief of Counsel", 1946, _PR,
     "A US government work; Gutenberg holds volumes 1-4 (refused by the gate above for want of an author's"
     " death year).", "https://avalon.law.yale.edu/subject_menus/imt.asp", "4;9"),
    ("trials", "Trials of War Criminals before the Nuernberg Military Tribunals (the Green Series: the Doctors' and"
     " Einsatzgruppen trials)", "Nuernberg Military Tribunals", 1949, _PR,
     "A US government work held in the Library of Congress's Military Legal Resources; rights to confirm.", "",
     "4;9"),
    ("trials", "The Trial of Adolf Eichmann: the proceedings in Jerusalem", "District Court of Jerusalem", 1961, _PR,
     "The transcript is published online (the Nizkor Project); its rights are not confirmed.", "", "4;9"),
    ("trials", "International Criminal Tribunal for Rwanda: witness testimony and judgements (Akayesu, the first"
     " conviction for genocide, 1998; the Media case)", "ICTR", 1998, _PR,
     "Public judicial records in the Mechanism's Unified Court Records, viewable and downloadable; witness"
     " names are often protected, and the licence for reuse is not stated.", "https://ucr.irmct.org", "4;6;8;9"),
    ("trials", "International Criminal Tribunal for the former Yugoslavia: Erdemović and Krstić (Srebrenica)",
     "ICTY", 1996, _PR, "Public judicial records in the same Unified Court Records; licence not stated.",
     "https://ucr.irmct.org", "4;9"),
    ("trials", "Gacaca: Rwanda's community courts", "Republic of Rwanda", 2002, _CR,
     "Held in Rwanda's national archives, mostly in Kinyarwanda; no English record to read.", "", "6;10"),
    # ── inquiries ──
    ("inquiries", "Truth and Reconciliation Commission of South Africa Report (seven volumes)",
     "Truth and Reconciliation Commission", 1998, _PR,
     "Published by the South African government at justice.gov.za; a mirror's front matter says all rights"
     " reserved, so the holder's permission is to confirm before it is shelved.",
     "https://justice.gov.za/trc/report/index.htm", "2;4;6;10"),
    ("inquiries", "Truth and Reconciliation Commission: the human rights violation and amnesty hearings",
     "Truth and Reconciliation Commission", 1996, _PR,
     "Transcripts published with the report on the same site; rights as above.", "https://justice.gov.za/trc/",
     "3;4;6;10"),
    ("inquiries", "Leave None to Tell the Story: Genocide in Rwanda", "Alison Des Forges (Human Rights Watch)",
     1999, _CR, "Free to read from Human Rights Watch, who hold the copyright.", "", "4;8"),
    ("inquiries", "Genocide Archive of Rwanda: survivors' and perpetrators' testimonies", "Aegis Trust", 2010, _CR,
     "Recorded testimony held by the Aegis Trust in Kigali; read with their permission only.", "", "4;6;10"),
    # ── law ──
    ("law", "Principles of International Law Recognized in the Charter of the Nürnberg Tribunal",
     "International Law Commission", 1950, _PR,
     "A UN document; principle IV, that an order is no defence, is question 9's.", "", "9"),
    ("law", "The Geneva Conventions", "International Committee of the Red Cross", 1949, _PR, "Treaty texts.", "",
     "7"),
    # ── the study of evil ──
    ("study", "Eichmann in Jerusalem: A Report on the Banality of Evil", "Hannah Arendt", 1963, _CR, "", "", "4"),
    ("study", "The Origins of Totalitarianism", "Hannah Arendt", 1951, _CR, "", "", "1;4"),
    ("study", "Obedience to Authority", "Stanley Milgram", 1974, _CR, "", "", "4;9"),
    ("study", "If This Is a Man; The Drowned and the Saved", "Primo Levi", 1947, _CR, "", "", "4;6"),
    ("study", "Man's Search for Meaning", "Viktor Frankl", 1946, _CR, "", "", "5"),
    ("study", "The Gulag Archipelago", "Aleksandr Solzhenitsyn", 1973, _CR, "", "", "2;4"),
    ("study", "Night", "Elie Wiesel", 1956, _CR, "", "", "5;8"),
    ("study", "Letters and Papers from Prison", "Dietrich Bonhoeffer", 1951, _CR,
     "Bonhoeffer died in 1945; the English translations are in copyright.", "", "7;9"),
    ("study", "Letter from Birmingham Jail", "Martin Luther King Jr.", 1963, _CR, "", "", "7;9"),
    ("study", "Ordinary Men: Reserve Police Battalion 101", "Christopher Browning", 1992, _CR, "", "", "4"),
    ("study", "The Roots of Evil: The Origins of Genocide and Other Group Violence", "Ervin Staub", 1989, _CR,
     "", "", "2;4;8"),
    ("study", "Evil: Inside Human Violence and Cruelty", "Roy Baumeister", 1997, _CR, "", "", "3;4"),
    ("study", "Wickedness", "Mary Midgley", 1984, _CR, "", "", "1;2"),
    ("study", "Evil in Modern Thought", "Susan Neiman", 2002, _CR, "", "", "1;5"),
    ("study", "The Lucifer Effect", "Philip Zimbardo", 2007, _CR, "", "", "4"),
    ("study", "No Future Without Forgiveness", "Desmond Tutu", 1999, _CR, "", "", "6;10"),
    ("study", "We Wish to Inform You That Tomorrow We Will Be Killed with Our Families", "Philip Gourevitch", 1998,
     _CR, "", "", "4;8"),
    ("study", "Machete Season: The Killers in Rwanda Speak", "Jean Hatzfeld", 2003, _CR, "", "", "3;4"),
    # ── the Australian reckoning ──
    ("australia", "Bringing Them Home: the National Inquiry into the Separation of Aboriginal and Torres Strait"
     " Islander Children from Their Families", "Human Rights and Equal Opportunity Commission", 1997, _PR,
     "Published by the Australian Human Rights Commission; its reuse licence is not confirmed.",
     "https://humanrights.gov.au/our-work/bringing-them-home-report-1997", "4;6;10"),
    ("australia", "Royal Commission into Institutional Responses to Child Sexual Abuse: Final Report",
     "Royal Commission", 2017, _PR,
     "Creative Commons Attribution 4.0 Australia. The volumes on what institutions failed to do are the wing's;"
     " whether the survivors' accounts are read at all is Justin's decision, and the child-safe record's rules"
     " come first.", "https://www.childabuseroyalcommission.gov.au/final-report", "8;9"),
    ("australia", "Good and Evil: An Absolute Conception", "Raimond Gaita", 1991, _CR, "", "", "1;3"),
    ("australia", "A Common Humanity: Thinking about Love and Truth and Justice", "Raimond Gaita", 1999, _CR, "", "",
     "4;10"),
    ("australia", "Reading the Holocaust", "Inga Clendinnen", 1998, _CR, "", "", "4"),
    ("australia", "Why Weren't We Told?", "Henry Reynolds", 1999, _CR, "", "", "8"),
]


def _list_rows() -> list[dict]:
    p = paths.resolve(LIST)
    with p.open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("text")]


def _gate_reasons(gid: int, title: str) -> list[str]:
    """The before-fetch rules' refusals for one Gutenberg book, in the gate's own words."""
    from nothingup.corpus import acquisition

    c = acquisition._gutenberg_candidate(gid, title, "en", "recipe")
    out = []
    for rule in acquisition.RULES.values():
        if rule.adopted and rule.when == "before fetch":
            out += rule.check(c)
    return out


def wing() -> dict:
    """The wing as its Library page reads it: the rooms, each work with its kind, and the counts."""
    from nothingup.corpus import manifest

    rows = _list_rows()
    ids = [_book_id(r["text"]) for r in rows]
    held = manifest.get_many(ids)
    works = []
    for r, bid in zip(rows, ids, strict=False):
        b = held.get(bid)
        gutenberg = r["text"].startswith("gutenberg:")
        if b:
            status, note, chars = "shelved", b.rights or "", b.chars
        elif gutenberg:
            reasons = _gate_reasons(int(bid[2:]), r["title"])
            status = "refused by the gate" if reasons else "to fetch"
            note, chars = "; ".join(reasons), None
        else:  # a register row that has gone: listed, not on the shelf
            status, note, chars = "to fetch", "named by the list; not in the register", None
        url = f"https://www.gutenberg.org/ebooks/{bid[2:]}" if gutenberg else ((b.text or "") if b and
                                                                                 (b.text or "").startswith("http") else "")
        works.append({"kind": "work", "room": r.get("room") or "", "title": r["title"], "author": r["author"],
                      "year": None, "status": status, "note": note, "chars": chars, "book_id": bid, "url": url,
                      "source": b.source if b else ("gutenberg" if gutenberg else ""), "asks": _asks(r.get("asks"))})
    for room, title, author, year, status, licence, url, asks in OUTSIDE:
        works.append({"kind": "work", "room": room, "title": title, "author": author, "year": year,
                      "status": status, "note": licence, "chars": None, "book_id": None, "url": url, "source": "",
                      "asks": _asks(asks)})
    counts = {s: sum(1 for w in works if w["status"] == s) for s in STATUSES}
    rooms = [dict(room, works=[w for w in works if w["room"] == room["key"]]) for room in ROOMS]
    shelved_chars = sum(w["chars"] or 0 for w in works if w["status"] == "shelved")
    return {"rooms": rooms, "statuses": STATUSES, "counts": counts, "works": len(works),
            "shelved_chars": shelved_chars, "list": LIST}


def _book_id(ref: str) -> str:
    """A list row's register id: `gutenberg:N` is pgN, `local:X` is X (Gutenberg Australia, the Common Pile, the
    British Library, Wikisource, Wikipedia, Hansard, already in the register)."""
    key, ident = ref.split(":", 1)
    return f"pg{ident}" if key == "gutenberg" else ident


def _asks(v: str | None) -> list[int]:
    return [int(x) for x in (v or "").split(";") if x.strip().isdigit()]
