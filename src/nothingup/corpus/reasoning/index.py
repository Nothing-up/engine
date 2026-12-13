"""The `lookup` tool's index: Simple English Wikipedia's opening paragraphs, searched by BM25 (19 November 2026).

What ships to the browser is the same thing: each article's title and opening (up to LEDE_CHARS), and an inverted
index over them. `report()` says how big that is, which is the number the browser's storage has to hold. The index
here is the corpus builder's: a lookup in a trace is answered by this, so the passages in the corpus are the passages
the page will return.

    from nothingup.reasoning import index
    ix = index.load()               # built once from data/texts/wikipedia-simple, cached in data/reasoning/
    ix.search("Ned Kelly")          # [("Ned Kelly", "Edward 'Ned' Kelly (… 1855 – 11 November 1880) was …"), …]
"""

from __future__ import annotations

import gzip
import math
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from nothingup.kernel import paths

LEDE_CHARS = 400
SOURCE = "wikipedia-simple"
RIGHTS = "cc-by-sa-4.0"
_HEAD = re.compile(r"^== (.+?) ==\s*$", re.M)
_WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    "a an and are as at be by for from has have he her his in is it its of on or she that the their they this to was"
    " were what when where which who will with how many much did does do i you me tell about".split()
)
K1, B = 1.2, 0.75


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOP]


def articles(path: Path) -> list[tuple[str, str]]:
    """(title, opening) for each article in a Simple Wikipedia volume; disambiguation and list pages left out."""
    text = path.read_text(encoding="utf-8", errors="replace")
    heads = list(_HEAD.finditer(text))
    out = []
    for i, m in enumerate(heads):
        title = m.group(1).strip()
        if "(disambiguation)" in title or title.startswith("List of"):
            continue
        body = text[m.end() : heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        lede = ""
        for p in paras:
            if len(lede) >= 120:
                break
            if len(p) < 30 and not lede:
                continue
            lede = f"{lede} {p}".strip()
        lede = clean(lede)
        if len(lede) >= 40:
            out.append((title, lede[: LEDE_CHARS * 2]))
    return out


_EMPTY = re.compile(r"\(\s*[,;:'\"]*\s*\)\s?")


def clean(lede: str) -> str:
    """An opening with the dump's leftovers taken out: a caption cut off before `]]`, empty brackets ("()",
    "(, ')") where a pronunciation was, and doubled spaces."""
    head = lede[:160]
    if "]]" in head:
        lede = lede[head.rfind("]]") + 2 :]
    lede = _EMPTY.sub("", lede)
    return " ".join(lede.split()).lstrip(" ,;:")


@dataclass
class Index:
    titles: list[str] = field(default_factory=list)
    ledes: list[str] = field(default_factory=list)
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    lengths: list[int] = field(default_factory=list)
    by_title: dict[str, int] = field(default_factory=dict)

    def search(self, query: str, k: int = 3) -> list[tuple[str, str]]:
        """The k best (title, opening) for a query; an exact title match comes first."""
        q = words(query)
        scores: dict[int, float] = defaultdict(float)
        n = len(self.titles)
        avg = (sum(self.lengths) / n) if n else 1.0
        for w in set(q):
            plist = self.postings.get(w)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for doc, tf in plist:
                scores[doc] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * self.lengths[doc] / avg))
        exact = self.by_title.get(query.strip().lower())
        if exact is not None:
            scores[exact] += 1e6
        best = sorted(scores, key=lambda d: (-scores[d], d))[:k]
        return [(self.titles[d], self.ledes[d][:LEDE_CHARS]) for d in best]


def build(src: Path | None = None, limit: int | None = None) -> Index:
    src = Path(src) if src else paths.texts_dir(SOURCE)
    ix = Index()
    seen: set[str] = set()
    for p in sorted(src.glob("*.txt"))[:limit]:
        for title, lede in articles(p):
            key = title.lower()
            if key in seen:
                continue
            seen.add(key)
            doc = len(ix.titles)
            ix.titles.append(title)
            ix.ledes.append(lede)
            ix.by_title[key] = doc
            tf = Counter(words(lede) + words(title) * 3)  # the title counts three times
            ix.lengths.append(sum(tf.values()))
            for w, c in tf.items():
                ix.postings.setdefault(w, []).append((doc, c))
    return ix


def cache_path() -> Path:
    return paths.data_dir() / "reasoning" / "lookup-index-v1.pkl.gz"


class _CompatUnpickler(pickle.Unpickler):
    """Map pre-Phase-2 `thorp.reasoning.*` pickle paths to `nothingup.corpus.reasoning.*`."""

    def find_class(self, module: str, name: str):
        if module == "thorp.reasoning" or module.startswith("thorp.reasoning."):
            module = "nothingup.corpus." + module.removeprefix("thorp.")
        return super().find_class(module, name)


def load(rebuild: bool = False) -> Index:
    p = cache_path()
    if p.exists() and not rebuild:
        with gzip.open(p, "rb") as f:
            return _CompatUnpickler(f).load()  # noqa: S301  our own cache, written below
    ix = build()
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wb") as f:
        pickle.dump(ix, f)
    return ix


def report(ix: Index) -> dict:
    """What the browser would hold: the openings' bytes raw and gzipped, and the postings' size as packed integers."""
    text = "\n".join(f"{t}\t{lede[:LEDE_CHARS]}" for t, lede in zip(ix.titles, ix.ledes, strict=True)).encode()
    pairs = sum(len(v) for v in ix.postings.values())
    return {"articles": len(ix.titles), "terms": len(ix.postings), "postings": pairs,
            "openings_mb": round(len(text) / 1e6, 1), "openings_gzip_mb": round(len(gzip.compress(text, 6)) / 1e6, 1),
            "postings_mb_packed": round(pairs * 5 / 1e6, 1)}  # fmt: skip
