"""Chapters in a long plain text (20 November 2026, Justin: the museum's texts open "in a kindle component that allows
jumping between chapters").

A Gutenberg-style text marks its chapters with a line such as `CHAPTER 5. EXPLORATION OF NORTH ISLAND.` or `BOOK II`,
and usually lists them again in a table of contents near the top. `split` finds the marks and keeps the real ones: a
run of three or more marks within `MIN_GAP` characters of each other is a contents list, not chapters.

    split(text) -> [{"title": "Chapter 5. Exploration of North Island", "start": 123, "end": 456}, ...]

A text with no marks is numbered parts when it is long (`parts`). A volume of separate documents gives its own
anchors (`at_anchors`). Whatever comes before the first mark is the front matter (title page, preface, introduction) and is returned as the
first piece, titled `FRONT`, when it is long enough to be worth reading.
"""

from __future__ import annotations

import functools
import re

from nothingup.kernel import protocols as _protocols

MIN_GAP = 1500  # characters between two real chapter marks; a contents list is far closer than this
AUTO_PART = 40_000  # a text longer than this with no chapter marks is cut into numbered parts about this long
MIN_FRONT = 600  # front matter shorter than this is only a title page, and is not offered as a chapter
FRONT = "Front matter"

# `CHAPTER 5.`, `CHAPTER V`, `BOOK II`, `PART THE FIRST`, `SECTION ONE`, at the start of a short line. The word must be
# followed by a number (digits, a roman numeral or a spelled-out one), and the line must be followed by a blank line, so a
# sentence that begins "Part of the island" or a wrapped line that begins "Book First gave me…" is not a heading.
_NUM = (r"(?:[IVXLC]+|\d+|(?:THE[ \t]+)?(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE|FIRST|SECOND|THIRD"
        r"|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|LAST))")
MARK = re.compile(
    r"^[ \t]*((?:CHAPTER|BOOK|PART|SECTION)[ \t]+" + _NUM + r"(?![A-Za-z])[^\n]{0,90})[ \t]*$(?=\n[ \t]*\n)",
    re.IGNORECASE | re.MULTILINE,
)
_SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the", "to", "from", "with"}


def nice(heading: str) -> str:
    """A shouted heading in sentence-ish case: `CHAPTER 5. ENGLAND TO RIO JANEIRO.` -> `Chapter 5. England to Rio Janeiro`."""
    words = " ".join(heading.split()).rstrip(".").split(" ")
    out = []
    for i, w in enumerate(words):
        low = w.lower()
        if re.fullmatch(r"[ivxlc]+\.?", low) and len(low) <= 6 and i > 0:
            out.append(w.upper())  # a roman number stays shouted
        elif i and low in _SMALL and not words[i - 1].endswith("."):
            out.append(low)
        else:
            out.append(low[:1].upper() + low[1:])
    return " ".join(out)


def _key(title: str) -> str:
    """`Chapter 5. Exploration of North Island` -> `chapter 5`: what a contents entry and its heading share."""
    return " ".join(title.lower().replace(".", " ").split()[:2])


def _real(marks: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """The marks that are chapters: a run of three or more marks, each within MIN_GAP of the next, is a table of
    contents and is dropped, unless no mark follows it (then it is all there is). Its last entry is kept only when
    the same chapter number is already in the run: that one is the first real heading, right after the list."""
    runs: list[list[tuple[int, str]]] = []
    for mark in marks:
        if runs and mark[0] - runs[-1][-1][0] < MIN_GAP:
            runs[-1].append(mark)
        else:
            runs.append([mark])
    out: list[tuple[int, str]] = []
    for k, run in enumerate(runs):
        if len(run) < 3 or k == len(runs) - 1:
            out += run
        elif _key(run[-1][1]) in {_key(t) for _, t in run[:-1]}:
            out.append(run[-1])
    return out


def parts(text: str) -> list[dict]:
    """A long text with no chapters, cut into numbered parts at paragraph breaks, each about `AUTO_PART` long."""
    n = max(1, round(len(text) / AUTO_PART))
    cuts = [0]
    for k in range(1, n):
        at = text.find("\n\n", len(text) * k // n)
        if at < 0 or at <= cuts[-1]:
            break
        cuts.append(at + 2)
    cuts.append(len(text))
    return [{"title": f"Part {i + 1} of {len(cuts) - 1}", "start": a, "end": b} for i, (a, b) in enumerate(zip(cuts, cuts[1:], strict=False))]


def at_anchors(text: str, anchors: list[tuple[str, str]]) -> list[dict]:
    """Pieces cut where each `(title, regex)` anchor first matches after the one before it (a reading's own sections,
    for a volume of separate documents). What comes before the first anchor is the front matter. Raises when an
    anchor is not found: the text is pinned by its hash, so a miss means the anchors are wrong."""
    marks, pos = [], 0
    for title, rx in anchors:
        m = re.compile(rx).search(text, pos)
        if not m:
            raise ValueError(f"section {title!r}: nothing matches {rx!r} after offset {pos}")
        marks.append((m.start(), title))
        pos = m.end()
    pieces = [{"title": FRONT, "start": 0, "end": marks[0][0]}] if marks and marks[0][0] >= MIN_FRONT else []
    for i, (at, title) in enumerate(marks):
        pieces.append({"title": title, "start": at, "end": marks[i + 1][0] if i + 1 < len(marks) else len(text)})
    return pieces


def split(text: str, pattern: str | None = None) -> list[dict]:
    """The pieces of `text`, each `{"title", "start", "end"}` (character offsets into `text`), in order. `pattern` is
    a reading's own mark (one capture group: the heading line) in place of CHAPTER/BOOK/PART; a text with no marks is
    one piece, or numbered parts when it is long."""
    rx = re.compile(pattern, re.MULTILINE) if pattern else MARK
    real = _real([(m.start(), " ".join(m.group(1).split()) if pattern else nice(m.group(1))) for m in rx.finditer(text)])
    if not real:
        return parts(text) if len(text) > AUTO_PART * 1.5 else [{"title": "The text", "start": 0, "end": len(text)}]
    pieces = []
    if real[0][0] >= MIN_FRONT and text[: real[0][0]].strip():
        pieces.append({"title": FRONT, "start": 0, "end": real[0][0]})
    for i, (at, title) in enumerate(real):
        end = real[i + 1][0] if i + 1 < len(real) else len(text)
        pieces.append({"title": title, "start": at, "end": end})
    return pieces


# ---- a Library book's chapters (27 November, Justin: "could we add a chapter section so people can navigate to
# chapters"). The museum's `split` above wants a numbered mark (CHAPTER 5., BOOK II) with a blank line after it, as its
# pinned texts have; the register's books head their chapters more loosely, so `find` also takes a short block that
# opens with a book word (Prologue, Introduction, Letter 1 ...), a run of capitals lines (PROEM, ACT I), or roman
# numerals alone where a book has several, and joins a bare "Chapter 9" to the name in the block after it
# ("Chapter 9 · Isles of the Dead"). The reader (frontend BookReader.tsx, through /api/book/chapters) turns a chapter at
# a time, and the Kindle copy (library_books.epub) lists the same chapters in its contents.

# a heading's book word, at the start of a short block
_WORD = re.compile(
    r"^(chapter|chap\.|book|part|volume|vol\.|prologue|epilogue|foreword|preface|introduction|conclusion|appendix"
    r"|interlude|postscript|afterword|canto|act|letter|section)\b",
    re.I,
)
_ROMAN = re.compile(r"^(?=[IVXLC])M{0,3}(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})\.?$")
_BLOCK = re.compile(r"\n[ \t]*\n+")
MAX_HEAD = 80  # a heading is a short block: longer is prose
RUN_GAP = 400  # headings closer than this to the next, three or more in a row, are a contents list
LONG_AFTER = 2000  # ... unless the last of them has this much text after it
MIN_CHAPTERS = 2


def _blocks(text: str) -> list[tuple[int, str]]:
    """The text's blank-line blocks with where each starts."""
    out, at = [], 0
    for m in _BLOCK.finditer(text):
        out.append((at, text[at:m.start()]))
        at = m.end()
    out.append((at, text[at:]))
    return [(a + (len(b) - len(b.lstrip())), b.strip()) for a, b in out if b.strip()]


def _kind(block: str) -> str | None:
    """'word' (opens with a book word), 'caps' (a short line in capitals) or 'roman' (a numeral alone), else None."""
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    if not lines or len(lines) > 2 or max(len(ln) for ln in lines) > MAX_HEAD:
        return None
    first = lines[0]
    if "[" in block or "]" in block:  # an illustration's caption ("[Illustration: ... Chapter I.]"), not a heading
        return None
    if _WORD.match(first) and first[0].isupper():  # "act done under ..." in a debate is prose, "Act I" a heading
        return "word"
    if _ROMAN.match(first) and len(lines) == 1:
        return "roman"
    if len(lines) == 1 and len(first) < 60 and re.search(r"[A-Z]{2}", first) and first == first.upper():
        return "caps"
    return None


def _norm(block: str) -> str:
    """A heading's first words, for telling a contents line from the heading it names."""
    return " ".join(re.findall(r"[a-z0-9]+", block.lower())[:5])


def _title(block: str, nxt: str | None) -> str:
    """The heading's words, with the chapter's own name when it stands in the next short block ("Chapter I" then
    "The Arrival" reads "Chapter I · The Arrival")."""
    head = " ".join(ln.strip() for ln in block.split("\n") if ln.strip())
    head = re.sub(r"\s*[-–—:.]\s*$", "", head)
    bare = re.fullmatch(r"(?i)(chapter|chap\.|book|part|canto|letter)\s+[\w.]+\.?|[IVXLC]+\.?", head)
    if bare and nxt and "\n" not in nxt.strip() and len(nxt) <= 70 and not nxt.rstrip().endswith((".", ",", ";")) \
            and not _kind(nxt) and "[" not in nxt:  # fmt: skip
        head = f"{head.rstrip('.')} · {nxt.strip()}"
    head = re.sub(r"(?<!\w)[_*]+|[_*]+(?!\w)", "", head)  # Gutenberg's _italic_ and *bold* marks
    return head if len(head) <= 90 else head[:88] + "…"


_PIECE_SEP = re.compile(r"\n<eos>\n<bos>\n")


def find(text: str) -> list[dict]:
    """[{title, at}]: each chapter's heading and the character offset it starts at, in order. A book with fewer than
    two found has none (it is read in parts instead). A packed volume of papers (`<eos>/<bos>` separated) uses each
    paper's opening header line as its chapter."""
    if "\n<eos>\n<bos>\n" in text:
        pieces = []
        for m in _PIECE_SEP.finditer(text):
            at = m.end()
            eol = text.find("\n", at)
            line = text[at : len(text) if eol < 0 else eol].strip()
            if not line:
                continue
            line = re.sub(r"\s*·\s*licence\s+.*$", "", line, flags=re.IGNORECASE).strip()
            title = line if len(line) <= 90 else line[:88] + "…"
            pieces.append({"title": title, "at": at})
        if len(pieces) >= MIN_CHAPTERS:
            return pieces
    blocks = _blocks(text)
    cands = []
    for i, (at, b) in enumerate(blocks):
        k = _kind(b)
        if k:
            cands.append({"at": at, "kind": k, "block": b, "next": blocks[i + 1][1] if i + 1 < len(blocks) else None})
    if not cands:
        return []
    # a lone roman numeral or a capitals line is a heading only where the book has several of them
    by_kind = {k: sum(1 for c in cands if c["kind"] == k) for k in ("word", "caps", "roman")}
    cands = [c for c in cands if c["kind"] == "word" or by_kind[c["kind"]] >= 3]
    # a run of three or more headings each close to the next is a contents list, not the chapters
    drop: set[int] = set()
    i = 0
    while i < len(cands):
        j = i
        while j + 1 < len(cands) and cands[j + 1]["at"] - cands[j]["at"] < RUN_GAP:
            j += 1
        if j - i + 1 >= 3:
            # the run's last heading opens real text when a long stretch follows it: the contents list ran into it
            # (and is not itself a contents line whose heading comes again later, as "Book the Third" does)
            follows = (cands[j + 1]["at"] if j + 1 < len(cands) else len(text)) - cands[j]["at"]
            again = any(_norm(c["block"]) == _norm(cands[j]["block"]) for c in cands[j + 1:])
            drop.update(range(i, j + 1 if follows < LONG_AFTER or again else j))
        i = j + 1
    cands = [c for n, c in enumerate(cands) if n not in drop]
    # a heading with next to nothing under it that comes again later is a contents line on its own
    # ("Book the Third" in A Tale of Two Cities' contents); "Part I" then "Chapter I" is kept, as "Part I" is not repeated
    cands = [c for n, c in enumerate(cands)
             if not (n + 1 < len(cands) and cands[n + 1]["at"] - c["at"] < 2 * RUN_GAP
                     and any(_norm(d["block"]) == _norm(c["block"]) for d in cands[n + 1:]))]
    # where the book has chapters by name, capitals lines are its shouting, not its chapters
    if sum(1 for c in cands if c["kind"] == "word") >= MIN_CHAPTERS:
        cands = [c for c in cands if c["kind"] != "caps"]
    out = [{"title": _title(c["block"], c["next"]), "at": c["at"]} for c in cands]
    return out if len(out) >= MIN_CHAPTERS else []


@functools.lru_cache(maxsize=256)
def _for_book(book_id: str, chars: int) -> tuple[tuple[tuple[str, int], ...], tuple[int, int]]:
    """(chapters, body): the chapters inside the book's body, and the body's span (kindle.body_span: the stretch the
    reader shows, without a Gutenberg Australia text's banner, licence and closing lines)."""
    kindle = _protocols.get_hook("kindle_mod")()
    from nothingup.corpus import manifest

    text = _whole(book_id)
    book = manifest.get(book_id)
    start, end = kindle.body_span(book.source if book else "", book_id, text)
    found = find(text[start:end])
    return tuple((c["title"], start + c["at"]) for c in found), (start, end)


def _whole(book_id: str) -> str:
    """The whole of the text /api/book serves in slices (its slice is capped at 100,000 characters)."""
    server = _protocols.get_hook("dash_server_mod")()

    out, at = [], 0
    while True:
        d = server.api_book(book_id, at, 100000)
        if not d["text"]:
            break
        out.append(d["text"])
        at += len(d["text"])
        if at >= d["chars"]:
            break
    return "".join(out)


def for_book(book_id: str) -> dict:
    """/api/book/chapters: a book's chapters, and the span of it the reader shows (`body`, [start, end)), as offsets
    into the very text /api/book serves, so the reader can turn to a chapter and a saved place or a cited passage still
    lands where it did. Kept per book and length, so a book read again is not searched again."""
    server = _protocols.get_hook("dash_server_mod")()

    chars = server.api_book(book_id, 0, 1000)["chars"]
    found, body = _for_book(book_id, chars)
    return {"book_id": book_id, "chars": chars, "body": list(body), "chapters": [{"title": t, "at": a} for t, a in found]}
