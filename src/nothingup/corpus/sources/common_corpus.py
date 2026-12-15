"""Common Corpus's clean English, as a bulk source (28 November 2026; Justin: "Yes, add it").

Common Corpus (PleIAs/common_corpus) is 2.27T tokens of public-domain and openly licensed text, one even shuffle of
~10,000-token pieces. Its English heritage slice is held in data/catalogue/common-corpus/kept
(backend/scripts/gather_common_corpus.py), and the clean-English filter has scored every document of it into
data/catalogue/clean-english/cc-index (backend/scripts/make_clean_english_index.py, thorp/sources/clean_english.py).
This adapter reads the documents that index keeps and joins them into volumes of about 4M characters, one document a
row with `<eos>`/`<bos>` between, as the open corpora are (thorp/sources/open_corpus.py), so `thorp gather` can put
them through the intake gate:

    uv run thorp gather common-corpus-english --allow-unsigned --limit 20 --dry-run
    uv run thorp gather common-corpus-english --allow-unsigned --limit 20
    uv run thorp gather common-corpus-english --allow-unsigned --collection us-newspapers --limit 500

A volume mixes hundreds of pieces from many works, so the gate cannot read one author or one printing year off it.
Each document is therefore put to the gate's own period rules first, by name, with its own creator and year
(`acquisition.admit`, not a copy of the rules): English, every named person dead by 1955, printed before 1930, not
a held-out deck's book, and an unsigned piece only when its printing year is known. Only the documents that pass are
joined, and the volume says so honestly: authors "Various", printed in the latest year of its pieces. The gate then
judges the volume as it judges any book. As a volume is written, each piece is also checked against the decks'
text (the gate's shingle rule), and a piece that matches is left out of it.

What this leaves out, by the rules and not by choice here: everything printed in 1930 or later (the 1930 to 1963
newspapers, the case law to 2006), undated unsigned pieces (two thirds of US-PD-Books carries no year), and books
whose named people have no death year unless printed before 1870. Those need a licence set or a public-record
entry of their own, which is Justin's to open.

Volumes do not cross a kept file, and a volume's number is its place within its file and group, so a volume's id
never changes when more of the corpus is gathered. `--offset` skips volumes without reading any text.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, repair_long_s, safe_id
from nothingup.corpus.sources.open_corpus import SEP, TARGET_CHARS
from nothingup.kernel import paths

KEY = "common-corpus-english"
REPO = "PleIAs/common_corpus"
PERIOD_RULES = {"english", "dead-by-1955", "printed-before-1930", "not-a-deck-book", "signed"}
GROUPS = {  # collection -> (the group's key in a volume's id, the words a reader sees)
    "US-PD-Newspapers": ("us-newspapers", "US newspapers"),
    "NewZealand-PD-Newspapers": ("nz-newspapers", "New Zealand newspapers"),
    "English-PD": ("books", "English-language books"),
    "US-PD-Books": ("us-books", "US books"),
    "LoC-PD-Books": ("loc-books", "Library of Congress books"),
}
OTHER = ("other", "other collections")
# Shelves by title (28 November, Justin, of the 300m's English and History: "Yes, both", to "Fill English from these
# categories and send its history to History?"): a book collection read by its titles, as the British Library is.
# `<group>-english` keeps novels, biography, travel, poetry, essays, education, drama, children's books and every
# Australia and Pacific title; `<group>-history` keeps the histories, less county and parish histories, genealogies
# and regimental rolls. Periodicals, law, reference, sermons and titles no rule sorts are on neither shelf. Asked for
# by `--collection books-english` (or `books-history`, `us-books-history`, `loc-books-history`); a plain group's
# volumes are cut as before, so the ids of what is already gathered do not move.
SHELF_TITLES = {
    "pacific": r"\b(australia|new south wales|victoria|queensland|tasmania|new zealand|south seas|polynesia|melanesia)\w*",
    "out": r"\b(magazine|journal of the|review|quarterly|monthly|annual report|proceedings|transactions|bulletin|gazette|"
           r"almanac|register|report of|dictionary|encyclop|lexicon|catalogue|catalog|index|directory|concordance|"
           r"glossary|law|laws|statutes?|acts?|legislat\w*|court|constitution|congress|parliament|senate|treaty|legal|"
           r"sermons?|catechism|hymns?|prayers?|theolog\w*|county|parish|genealog\w*|pedigree|visitation|regiment\w*|"
           r"muster|roll of)\b",
    "history": r"\b(history|historical|annals|chronicles?|antiquities|empire|reign|revolution|conquest|ancient|"
               r"medieval|middle ages|war of|wars of|the war|campaigns?)\b",
    "english": r"\b(novels?|romance|a tale|tales|stories|story of|life of|lives of|memoirs?|biograph\w*|letters of|"
               r"autobiograph\w*|recollections|reminiscences|diary|travels?|voyages?|journey|tour in|tour through|"
               r"expedition|explor\w*|poems?|poetry|poetical|verses|ballads?|sonnets?|essays?|philosoph\w*|ethics|"
               r"education|school|lessons|reader|primer|plays?|drama|tragedy|comedy|children|juvenile|fairy|nursery)\b",
    # The Land, food, water and energy room (28 November, Justin, for the 300M's Knowledge wing: "start a Land, food,
    # water and energy gather from those sources"): farming, gardening, soil, irrigation, water supply, forestry,
    # dairy, poultry, bees, cookery and food preserving, sanitation, fuel and energy. Read only from the titles
    # neither shelf above takes (on_land_shelf), so no book is on two shelves and English and History are unchanged.
    "land": r"\b(agricultur\w*|agronom\w*|farm\w*|husbandry|tillage|plough\w*|plow\w*|crops?|cereals?|wheat|maize|"
            r"cotton|tobacco|sugar[- ]?cane|hay|silage|grasses|pastures?|grazing|forage|fodder|live[- ]?stock|cattle|"
            r"sheep|swine|hogs|pigs|goats|dairy\w*|butter|cheese|milk|poultry|eggs|bees|bee[- ]?keep\w*|apiar\w*|"
            r"apicultur\w*|pomolog\w*|gardens?|gardening|gardener\w*|horticultur\w*|fruits?|fruit[- ]grow\w*|orchards?|"
            r"vegetables?|vines?|vineyards?|viticultur\w*|grapes?|soils?|manures?|fertili[sz]\w*|drainage|irrigat\w*|"
            r"water[- ]?supply|water[- ]?works|reservoirs?|sewage|sewerage|sanitar\w*|sanitation|forestry|forests|"
            r"forest trees|timber|trees|woodlands?|weeds|insect pests|injurious insects|plant diseases|seeds|cookery|"
            r"cook[- ]?books?|cooking|recipes|foods?|preserving|preserves|canning|pickl\w*|jams|bread[- ]making|"
            r"housekeeping|household|domestic economy|home economics|fuels?|coal|peat|petroleum|natural gas|firewood|"
            r"charcoal|wind[- ]?mills?|water[- ]power|energy|fisher(y|ies)|fish[- ]culture|pisciculture|rural)\b",
    "land_out": r"\b(law|laws|statutes?|legislat\w*|court|constitution|treaty|legal|sermons?|catechism|hymns?|"
                r"prayers?|theolog\w*|genealog\w*|pedigree|visitation|regiment\w*|muster|roll of|dictionary|encyclop|"
                r"lexicon|catalogue|catalog|price[- ]list|index|directory|concordance|glossary|herd[- ]?book|"
                r"stud[- ]?book|flock[- ]?book|statistic\w*|census)\b",
}
_SHELF_RX = {k: re.compile(v, re.I) for k, v in SHELF_TITLES.items()}
SHELF_GROUPS = {"books", "us-books", "loc-books"}


def on_land_shelf(title: str) -> bool:
    """A title for the Land, food, water and energy shelf (`<group>-land`): about the land, food, water or energy,
    not a law, sermon, register or reference book, and on neither the English nor the History shelf."""
    t = title or ""
    return (shelf_of(t) is None and bool(_SHELF_RX["land"].search(t))
            and not _SHELF_RX["land_out"].search(t))  # fmt: skip


def shelf_of(title: str) -> str | None:
    """The shelf a book's title puts it on: 'english', 'history' or None (neither). Australia and the Pacific go to
    English whatever else the title says, unless it is a history."""
    t = title or ""
    if _SHELF_RX["out"].search(t):
        return None
    if _SHELF_RX["history"].search(t):
        return "history"
    if _SHELF_RX["pacific"].search(t):
        return "english"
    return "english" if _SHELF_RX["english"].search(t) else None
_FILE = re.compile(r"common_corpus_(\d+)__subset_(\d+)_(\d+)\.parquet$")


def kept_dir() -> Path:
    return paths.data_dir() / "catalogue" / "common-corpus" / "kept"


def index_dir() -> Path:
    return paths.data_dir() / "catalogue" / "clean-english" / "cc-index"


def file_key(index_name: str) -> str:
    """`common_corpus_3__subset_100_7.parquet` -> `03-100-07`: the kept file a volume was cut from."""
    m = _FILE.search(index_name)
    if not m:
        raise ValueError(f"not a Common Corpus index file: {index_name}")
    return f"{int(m.group(1)):02d}-{int(m.group(2)):03d}-{int(m.group(3)):02d}"


def authors_of(creator: str | None) -> str:
    """Common Corpus writes several people as `A | B`; the gate reads them one per `;`. `None` is no one."""
    if not creator or creator == "None":
        return ""
    return "; ".join(p.strip() for p in creator.split("|") if p.strip())


@functools.lru_cache(maxsize=200_000)
def period_verdict(title: str, authors: str, year: int | None) -> str:
    """'' when the gate's period rules admit a document with these words and this year, else the first reason.
    The proposed 'signed' rule only notes; here a note of it refuses, because for unsigned work the printing
    year is the only period evidence there is."""
    from nothingup.corpus import acquisition

    c = acquisition.Candidate(book_id="", title=title, authors=authors, language="en", set="recipe", source=KEY,
                              published=year)  # fmt: skip
    v = acquisition.admit(c, ("before fetch",), only=PERIOD_RULES)
    if v.refused:
        return v.refused[0]
    if deck_title_within(title):
        return "deck-title-within: a held-out deck's title inside a longer one"
    return next((n for n in v.notes if n.startswith("signed")), "")


@functools.cache
def _deck_pattern() -> re.Pattern | None:
    from nothingup.corpus import acquisition

    titles = {" ".join(re.findall(r"[a-z0-9]+", t.lower())) for t in acquisition._deck_titles()}
    titles = sorted((t for t in titles if len(t.split()) >= 2), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in titles) + r")\b") if titles else None


def deck_title_within(title: str) -> bool:
    """The gate's deck rule matches a whole title, so `Moby-Dick; or, The whale` passes it while `Moby Dick` is
    held out. Scans title one work many ways, so here a deck's title of two words or more found anywhere in a
    piece's title leaves the piece out. It errs towards the decks: `A short history of war and peace` goes too
    (about 0.07B tokens of the held slice in all). One-word deck titles (`Ulysses`) keep the gate's exact rule,
    and an untitled piece cannot be caught by title at all."""
    pat = _deck_pattern()
    return bool(pat and title and pat.search(" ".join(re.findall(r"[a-z0-9]+", title.lower()))))


def deck_text(text: str) -> bool:
    """A piece is a held-out deck's text (the gate's shingle rule), so it is left out of its volume."""
    from nothingup.corpus import acquisition

    c = acquisition.Candidate(book_id="", title="", authors="", language="en", set="recipe", source=KEY, text=text)
    return bool(acquisition.admit(c, ("after fetch",), only={"not-a-deck-text"}).refused)


def plan_file(index_path: Path, shelves: bool = False, land: bool = False) -> tuple[list[dict], dict[str, int]]:
    """One kept file's volumes, from its index and the kept file's title and creator columns: no text is read.
    Returns ([{group, label, n, rows: [(row, year)], years}], {reason out: tokens})."""
    import pyarrow.parquet as pq

    folder, name = index_path.name.split("__", 1)
    idx = pq.read_table(index_path, columns=["row", "collection", "year", "tokens", "chars", "reason"]).to_pylist()
    meta = pq.read_table(kept_dir() / folder / name, columns=["title", "creator"])
    titles, creators = meta["title"].to_pylist(), meta["creator"].to_pylist()
    out: dict[str, int] = {}
    open_vols: dict[str, dict] = {}
    done: list[dict] = []
    counts: dict[str, int] = {}

    def close(group: str) -> None:
        v = open_vols.pop(group, None)
        if v and v["rows"]:
            counts[group] = counts.get(group, 0) + 1
            v["n"] = counts[group]
            done.append(v)

    for r in idx:
        if r["reason"] != "keep":
            continue
        title = titles[r["row"]] if titles[r["row"]] not in (None, "None") else ""
        why = period_verdict(title, authors_of(creators[r["row"]]), r["year"])
        if why:
            key = why.split(":")[0]
            out[key] = out.get(key, 0) + r["tokens"]
            continue
        group, label = GROUPS.get(r["collection"], OTHER)
        if shelves and group in SHELF_GROUPS:  # a book collection read by its titles' shelves
            shelf = shelf_of(title)
            if shelf is None:
                continue
            group, label = f"{group}-{shelf}", f"{label}, {shelf}"
        elif land and group in SHELF_GROUPS:  # the Land, food, water and energy shelf (on_land_shelf)
            if not on_land_shelf(title):
                continue
            group, label = f"{group}-land", f"{label}, land"
        v = open_vols.setdefault(group, {"group": group, "label": label, "rows": [], "chars": 0, "tokens": 0})
        v["rows"].append((r["row"], r["year"]))
        v["chars"] += r["chars"] + len(SEP)
        v["tokens"] += r["tokens"]
        if v["chars"] >= TARGET_CHARS:
            close(group)
    for group in sorted(open_vols):
        close(group)
    for v in done:
        years = [y for _, y in v["rows"] if y is not None]
        v["years"] = (min(years), max(years)) if years else None
    return done, out


class CommonCorpusEnglish:
    key, prefix, name, unsigned = KEY, "cce-", "Common Corpus (clean English)", True

    def books(self, *, limit: int | None = None, offset: int = 0, collection: str | None = None, **_) -> Iterator[BulkBook]:
        import pyarrow.parquet as pq

        skipped = seen = 0
        for index_path in sorted(index_dir().glob("*.parquet")):
            shelves = bool(collection) and collection.rsplit("-", 1)[-1] in ("english", "history")
            land = bool(collection) and collection.rsplit("-", 1)[-1] == "land"
            vols, _out = plan_file(index_path, shelves=shelves, land=land)
            vols = [v for v in vols if not collection or v["group"] == collection]
            if skipped + len(vols) <= offset:
                skipped += len(vols)
                continue
            folder, name = index_path.name.split("__", 1)
            texts = pq.read_table(kept_dir() / folder / name, columns=["text"])["text"]
            fkey = file_key(index_path.name)
            for v in vols:
                if skipped < offset:
                    skipped += 1
                    continue
                docs = []
                for row, year in v["rows"]:
                    raw_val = texts[row].as_py()
                    if not raw_val:
                        continue
                    t = (repair_long_s(str(raw_val), year) or "").strip()
                    if t and not deck_text(t):
                        docs.append(t)
                if not docs:
                    continue
                lo, hi = v["years"] or (None, None)
                span = f" ({lo}–{hi})" if lo else ""
                yield BulkBook(
                    ident=safe_id(f"{v['group']}-{fkey}-{v['n']:02d}"),
                    title=f"Common Corpus English · {v['label']} · {fkey} · volume {v['n']}{span}",
                    authors="Various",
                    language="en",
                    published=hi,
                    origin=f"https://huggingface.co/datasets/{REPO}",
                    text=SEP.join(docs) + "\n",
                    extra={"rows": len(docs), "group": v["group"], "file": fkey, "years": v["years"]},
                )
                seen += 1
                if limit is not None and seen >= limit:
                    return


register_bulk(CommonCorpusEnglish())
