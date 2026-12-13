"""The `lookup` tool's library is the book, Nothing Up (20 November 2026).

Justin, 20 November: "instead of wikipedia can we include the nothing up my sleeve book". The library a 300k searches
in the browser, and in the chat console, is the book's own text: each chapter cut into short passages (whole
sentences, at most `tools.PASSAGE_CHARS`, so a passage is shown whole), titled by its chapter and searched with the
same BM25 as the Wikipedia index (`thorp/reasoning/index.py`, whose `Index` this builds).

What is left out of a passage: the chapter's date line, block quotes (the epigraphs are other people's words), figure
lines, footnote definitions and their `[^q34]` marks, and markdown. The book is edited most days, so the index is
built from the chapters as they stand (it takes well under a second) and `digest()` says which text it was.

The lookup traces (`book_lookup`) ask about a term the book uses (a chapter or section title, a name it gives in
capitals more than once, a word of its own trade) and answer with the sentence that names it, from the first passage
shown that does: the skill is finding and copying, which is what the circuit leg did best on 20 November.

    from nothingup.reasoning import book
    ix = book.load()
    ix.search("Statute of Charitable Uses")
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning import index as wiki
from nothingup.corpus.reasoning import tools
from nothingup.kernel import paths

SOURCE = "nothingup"
TITLE = "Nothing Up"
_PARTS = re.compile(r"^0\d-")
_FOOT_DEF = re.compile(r"^\[\^[^\]]+\]:")
_FOOT = re.compile(r"\[\^[^\]]+\]")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_DATE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4} · ")
_SENT = re.compile(r"(?<=[.?!])[\"'”’)]?\s+(?=[\"'“‘(]?[A-Z0-9])")
_CAPS = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:of|the|and|de|von)?\s*[A-Z][a-z]+){1,3})\b")
_WORD = re.compile(r"[A-Za-z][a-z]+(?:-[a-z]+)?")


def root() -> Path:
    return paths.ROOT / "docs" / "writings" / SOURCE


def chapters(base: Path | None = None) -> list[Path]:
    """The chapters in reading order: the five parts' files, not their notes."""
    base = base or root()
    return sorted(p for d in sorted(base.iterdir()) if d.is_dir() and _PARTS.match(d.name)
                  for p in d.glob("*.md") if not p.name.endswith(".notes.md"))  # fmt: skip


def clean(line: str) -> str:
    line = _FOOT.sub("", _LINK.sub(r"\1", line))
    line = line.replace("**", "").replace("*", "").replace("`", "").replace("_", " ")
    return " ".join(line.split())


def sentences(para: str) -> list[str]:
    return [s.strip() for s in _SENT.split(para) if s.strip()]


def passages_of(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(chapter title, [(section, passage)]) for a chapter's markdown."""
    title, section, out, para = "", "", [], []

    def flush():
        if not para:
            return
        cur = ""
        for s in sentences(clean(" ".join(para))):
            if len(s) > tools.PASSAGE_CHARS:  # a very long sentence is its own passage, cut at a word when shown
                if cur:
                    out.append((section, cur))
                out.append((section, s))
                cur = ""
            elif len(cur) + 1 + len(s) > tools.PASSAGE_CHARS:
                out.append((section, cur))
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            out.append((section, cur))
        para.clear()

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# ") and not title:
            title = clean(s[2:])
            continue
        if s.startswith("#"):
            flush()
            section = clean(s.lstrip("#"))
            continue
        if not s:
            flush()
            continue
        if s.startswith((">", "![", "|", "<", "---")) or _FOOT_DEF.match(s) or _DATE.match(s):
            flush()
            continue
        para.append(s)
    flush()
    return title, [(sec, p) for sec, p in out if len(p) >= 40]


def passages(base: Path | None = None) -> list[tuple[str, str, str]]:
    """(chapter, section, passage) for the whole book."""
    out = []
    for p in chapters(base):
        title, ps = passages_of(p.read_text(encoding="utf-8", errors="replace"))
        out += [(title or p.stem, sec, txt) for sec, txt in ps]
    return out


def build(base: Path | None = None) -> wiki.Index:
    """The book as a lookup index: one document a passage, titled by its chapter."""
    ix = wiki.Index()
    for chapter, _section, text in passages(base):
        doc = len(ix.titles)
        ix.titles.append(chapter)
        ix.ledes.append(text)
        ix.by_title.setdefault(chapter.lower(), doc)
        tf = Counter(wiki.words(text) + wiki.words(chapter) * 3)
        ix.lengths.append(sum(tf.values()))
        for w, c in tf.items():
            ix.postings.setdefault(w, []).append((doc, c))
    return ix


def load() -> wiki.Index:
    return build()


def digest(base: Path | None = None) -> str:
    """Which text of the book an index or a corpus was made from: a hash of its passages."""
    h = hashlib.sha1()
    for c, s, t in passages(base):
        h.update(f"{c}\t{s}\t{t}\n".encode())
    return h.hexdigest()[:12]


def export(path: Path, base: Path | None = None) -> dict:
    """The library as the browser and the console take it: `{"book", "digest", "passages": [[chapter, text], …]}`."""
    ps = passages(base)
    doc = {"book": TITLE, "digest": digest(base), "passages": [[c, t] for c, _s, t in ps]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {"passages": len(ps), "bytes": path.stat().st_size}


# ------------------------------------------------------------------------------------------------ the terms asked


def terms(base: Path | None = None, wiki_df: dict[str, int] | None = None) -> list[str]:
    """What a person might ask the book about: its chapter and section titles, the names it gives in capitals twice
    or more, and the long words it uses in two to eight passages (its own trade: distillation, tokeniser)."""
    ps = passages(base)
    out: dict[str, None] = {}
    for c, s, _t in ps:
        for x in (c, s):
            x = x.rstrip("?!.:")
            if x and 3 <= len(x) <= 60:
                out.setdefault(x, None)
    caps: Counter = Counter()
    lower: Counter = Counter()
    for _c, _s, t in ps:
        for sent in sentences(t):
            body = sent.split(" ", 1)[1] if " " in sent else ""  # the first word is capitalised anyway
            caps.update(set(_CAPS.findall(body)))
        lower.update({w.lower() for w in _WORD.findall(t) if len(w) >= 9 and w.islower()})
    for name, n in caps.items():
        if n >= 2:
            out.setdefault(name, None)
    for w, n in lower.items():
        if 2 <= n <= 8:
            out.setdefault(w, None)
    return list(out)


ASKS = ("What does the book say about {t}?", "What does Nothing Up say about {t}?",
        "Look up {t} in the book.", "What is {t}, in the book?", "Does the book mention {t}?",
        "Find {t} in Nothing Up.", "Tell me what the book says about {t}.",
        "In the book, what about {t}?")  # fmt: skip


def answer_for(hits: list[tuple[str, str]], term: str) -> str | None:
    """The sentence that names the term, from the first passage shown that names it (as the result is cut)."""
    t = term.lower()
    for _title, p in hits[: tools.LOOKUP_K]:
        shown = tools.cut(p, tools.PASSAGE_CHARS)
        if t not in shown.lower():
            continue
        for s in sentences(shown.rstrip(" …")):
            if t in s.lower() and len(s) >= 25:
                return s
    return None


def book_lookup(ix: wiki.Index, rng: random.Random, term: str, ask: str | None = None) -> dict | None:
    """A lookup in the book: ask about the term, look it up, answer with the sentence that names it."""
    from nothingup.corpus.reasoning import traces

    hits = ix.search(term, tools.LOOKUP_K)
    ans = answer_for(hits, term)
    if not ans:
        return None
    q = (ask or rng.choice(ASKS)).format(t=term)
    th = rng.choice(("The book is the library here; look it up.", "Check the book rather than guess.", ""))
    steps = ([traces.think(th)] if th else []) + [{"call": traces._call(T.BROWSER_LOOKUP, query=term),
                                                   "result": tools.render_lookup(hits, term)}]
    t = traces.trace("lookup-fact", q, steps, ans, source=f"{tools.VERSION}:book", rights=traces.OWN)
    t["topic"] = term  # the held-out split is by term, so a held-out question asks about a term never trained on
    return t
