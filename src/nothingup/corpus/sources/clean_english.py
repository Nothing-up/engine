"""The clean-English filter: which documents of a scanned corpus read like English (28 November 2026).

Justin, 28 November, after the review of the Common Corpus slice and Harvard's books: "Yes, build it", the filter
that makes the clean, de-duplicated English set for the 0.5B. The review found the English mostly clean but a
tenth to a fifth of it rough (scan noise, tables, dictionaries), a third of the book titles in both corpora, and
some of it already in the library.

This module is the rule, with no I/O beyond reading a vocabulary: `backend/scripts/make_clean_english_index.py`
runs it over every document and writes the keep index. Nothing here enters the library: a kept document still
goes through `thorp gather` and the intake gate like any other text.

The measure is the share of a document's words found in a reference vocabulary (English Wikipedia's words seen
three times or more, plus the system word list where there is one), read from three 2,000-character windows:
its start, middle and end. Clean hand-made text scores a median of 97% (Wikipedia 96.9%, Gutenberg 98.6%), so a
document within five points of that is kept; the review's "rough" band is everything under 85%.
"""

from __future__ import annotations

import gzip
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

KEEP_AT = 0.92  # within five points of clean text
ROUGH_UNDER = 0.85
MIN_LETTERS = 0.60  # under this share of letters a document is a table, an index or a listing
MIN_WORDS = 50  # shorter than this is a fragment (LibriLight's one-line utterances)
WINDOW = 2000
SCORED_WORDS = 30  # fewer words than this in the windows and the score means nothing

WORD = re.compile(r"[^\W\d_]{2,}")
BOOK_COLLECTIONS = {"English-PD", "US-PD-Books", "LoC-PD-Books", "Gutenberg", "Wikisource", "Multilingual-PD"}
# a collection dropped whole, and why
DROPPED = {"Wikipedia": "wikipedia-2023"}  # the library reads the November 2026 dump instead


def windows(text: str) -> str:
    """The start, middle and end of a document, 2,000 characters each (all of it when it is that short)."""
    if len(text) <= 3 * WINDOW:
        return text
    mid = len(text) // 2 - WINDOW // 2
    return text[:WINDOW] + " " + text[mid : mid + WINDOW] + " " + text[-WINDOW:]


def score(text: str, vocab: set[str]) -> tuple[float | None, float]:
    """(share of words known, share of characters that are letters) over the document's windows."""
    win = windows(text)
    letters = sum(ch.isalpha() for ch in win) / max(len(win), 1)
    words = [w.lower() for w in WORD.findall(win)]
    if len(words) < SCORED_WORDS:
        return None, letters
    return sum(w in vocab for w in words) / len(words), letters


def decide(collection: str, words: int, known: float | None, letters: float, held: bool) -> str:
    """'keep', or the one reason a document is left out. The order is the order of the checks."""
    if collection in DROPPED:
        return DROPPED[collection]
    if held:
        return "held"  # the library already has this work whole
    if words < MIN_WORDS:
        return "short"
    if letters < MIN_LETTERS:
        return "listing"
    if known is None:
        return "unscored"
    if known < ROUGH_UNDER:
        return "rough"
    if known < KEEP_AT:
        return "fair"
    return "keep"


def work_id(collection: str, identifier: str) -> str:
    """The work a chunk belongs to: Common Corpus cuts a book into pieces named `<work>_<n>`
    (Gutenberg: `<number>-<x>-<n>`)."""
    if collection == "Gutenberg":
        return identifier.split("-")[0]
    m = re.match(r"^(.*)_(\d+)$", identifier)
    return m.group(1) if m else identifier


_ISSUE_DATE = re.compile(r"_(1[6-9]\d\d|20\d\d)-\d\d-\d\d")


def year_of(date, identifier: str) -> int | None:
    """The record's year, else the issue date a newspaper's identifier carries (`sn88077573_1907-08-08_…`)."""
    if date:
        return int(date)
    m = _ISSUE_DATE.search(identifier or "")
    return int(m.group(1)) if m else None


def norm_title(title: str | None) -> str | None:
    """A title's first seven words, lower case and unaccented: how the same work is matched across two scans.
    Crude on purpose: it joins generic titles and misses reworded ones. Fewer than three words is no match."""
    if not title or title == "None":
        return None
    plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z0-9]+", plain)
    return " ".join(words[:7]) if len(words) >= 3 else None


def build_vocab(texts: Iterable[str], min_count: int = 3, extra: Iterable[str] = ()) -> set[str]:
    counts: Counter = Counter()
    for t in texts:
        counts.update(w.lower() for w in WORD.findall(t))
    return {w for w, n in counts.items() if n >= min_count} | {w.strip().lower() for w in extra if w.strip()}


def save_vocab(vocab: set[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(sorted(vocab)))


def load_vocab(path: Path) -> set[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return set(f.read().split("\n"))


def harvard_keep(books: list[dict], min_ocr: int = 90) -> dict[str, str]:
    """barcode -> 'keep' or the reason out, for Harvard's English books, from its own catalogue: the book is
    English, its generated OCR score is 90 or more, and of each set it flags as likely duplicates one stays
    (the best scan, then the lowest barcode)."""
    by_code = {b["barcode_src"]: b for b in books}

    def rank(code: str) -> tuple:
        b = by_code.get(code) or {}
        return (-(b.get("ocr_score_gen") or 0), code)

    out: dict[str, str] = {}
    for b in books:
        code = b["barcode_src"]
        if b.get("language_gen") != "eng":
            continue
        if (b.get("ocr_score_gen") or 0) < min_ocr:
            out[code] = "rough"
            continue
        group = [code, *(b.get("likely_duplicates_barcodes_gen") or [])]
        best = min(group, key=rank)
        out[code] = "keep" if best == code else "duplicate"
    return out
