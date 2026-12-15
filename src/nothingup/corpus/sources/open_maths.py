"""Open mathematics as plain-text books: formal proofs, ProofWiki and five open textbooks (28 November 2026; Justin,
for the 300M's Reasoning wing: "bring the maths up to a world class level, so whatever gets it to have the corpus of
the top mathematicians of the day").

The raw copies are on the drive in data/sources/open-maths, each at the commit or record named in SNAPSHOTS (git
clones at depth 1, the NaturalProofs ProofWiki file from Zenodo). This adapter turns them into books for
`thorp gather <key> --set modern`, so the intake gate judges them as it judges any book; nothing here writes the
register itself.

    key               books                                                  licence (each book's header names it)
    maths-mathlib4    Lean 4 mathlib, the Mathlib/ tree in volumes of ~4M     Apache-2.0
    maths-proofwiki   ProofWiki's theorems with their proofs, definitions     CC BY-SA 4.0 (NaturalProofs' ProofWiki
                      and axioms, in volumes                                  file; ProofWiki's own text CC BY-SA)
    maths-stacks      the Stacks project (algebraic geometry), LaTeX          GFDL 1.2
    maths-hott        Homotopy Type Theory: Univalent Foundations, LaTeX     CC BY-SA 3.0
    maths-judson      Judson, Abstract Algebra: Theory and Applications       GFDL 1.3 (no invariant sections)
    maths-beezer      Beezer, A First Course in Linear Algebra                GFDL 1.2 (no invariant sections)
    maths-hefferon    Hefferon, Linear Algebra, LaTeX                         CC BY-SA 2.5 (or GFDL, the author's choice)

How text is made, mechanically: Lean and LaTeX are kept byte for byte, each file under a `-- File:` or `% File:` line;
PreTeXt XML loses its tags, its inline maths kept as `$...$` and its display maths as `$$...$$`, its Sage cells and
comments left out; ProofWiki's wikitext keeps its words and its TeX, a link keeps only the words it shows. No
sentence is written here: the only words that are not the source's are each book's header, which names the work,
where it came from, its licence and that it was converted (the licences ask for attribution and for changes to be
indicated).

Each piece (a file, a chapter, a ProofWiki page) is checked against the maths evals before it is packed: a piece that
shares any 13-word run with MATH-500 (ships/lists/math500.csv) or the GSM8K test set (thorp/dedup.py's
NGramDecontaminator) is left out of its volume, and the volume's `extra` counts it.

Not read here, by their licences and not by choice: OpenStax's maths (Prealgebra to Calculus 3, Statistics: their
collection files name CC BY-NC-SA 4.0, not CC BY) and NaturalProofs' Trench real-analysis file (CC BY-NC-SA 4.0); both
are on the drive, held for Justin's non-commercial decision.

    python -m thorp.sources.open_maths count            # books and characters, no register write
    python -m thorp.sources.open_maths lists            # ships/lists/maths-*-v1.csv from the register
"""

from __future__ import annotations

import functools
import html
import json
import re
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-11-28"
TARGET_CHARS = 4_000_000  # a volume, as the open corpora's (open_corpus.py)
SEP = "\n<eos>\n<bos>\n"  # between the pieces of a volume, as the open corpora's
NGRAM = 13


def root() -> Path:
    return paths.data_dir() / "sources" / "open-maths"


#: the raw copies' pins (git HEAD of each clone, the Zenodo record of the ProofWiki file)
SNAPSHOTS = {
    "maths-mathlib4": ("https://github.com/leanprover-community/mathlib4", "f9388e8dd988e8a6727407b07c27e72b76b44de1"),
    "maths-proofwiki": ("https://zenodo.org/records/4902289", "naturalproofs_proofwiki.json (2021-06-04)"),
    "maths-stacks": ("https://github.com/stacks/stacks-project", "a04446e57ec1fbc252a871afcec7752fb2807b14"),
    "maths-hott": ("https://github.com/HoTT/book", "578b85cc8d586b1677ec4335148adeb443057d24"),
    "maths-judson": ("https://github.com/twjudson/aata", "3069910e3ded72ff5e18837a97a0e810c92790e2"),
    "maths-beezer": ("https://github.com/rbeezer/fcla", "80047cc1e14d584fafcb4e2cdc818e63e293ac45"),
    "maths-hefferon": ("https://gitlab.com/jim.hefferon/linear-algebra", "a8f619d9153318f0afae137bcff60de9ef03af80"),
    "maths-openstax": ("https://github.com/openstax", "osbooks-prealgebra-bundle@efab2179, "
                       "osbooks-college-algebra-bundle@709c7417, osbooks-calculus-bundle@018da4da, "
                       "osbooks-introductory-statistics-bundle@24e98847"),
}

GFDL_12 = "https://www.gnu.org/licenses/old-licenses/fdl-1.2.html"
SOURCES: dict[str, dict] = {
    "maths-mathlib4": {
        "prefix": "om-mathlib4-", "name": "Lean 4 mathlib", "dir": "mathlib4", "authors": "The mathlib Community",
        "rights": "apache-2.0", "publisher": "The mathlib Community (leanprover-community)",
        "licence": "Apache License 2.0", "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "by": "Copyright the mathlib authors; each file's own header names its authors.",
        "topic": "formal proofs", "level": "research",
    },
    "maths-proofwiki": {
        "prefix": "om-proofwiki-", "name": "ProofWiki", "dir": ".", "authors": "ProofWiki contributors",
        "rights": "cc-by-sa-4.0", "publisher": "ProofWiki (through NaturalProofs, Welleck et al. 2021)",
        "licence": "CC BY-SA 4.0", "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "by": "From ProofWiki (proofwiki.org), its contributors; as extracted by NaturalProofs (Welleck et al., 2021).",
        "topic": "proofs", "level": "university",
    },
    "maths-stacks": {
        "prefix": "om-stacks-", "name": "The Stacks project", "dir": "stacks-project", "authors": "The Stacks project authors",
        "rights": "gfdl-1.2", "publisher": "The Stacks project (Columbia University)",
        "licence": "GNU Free Documentation License 1.2", "licence_url": GFDL_12,
        "by": "Copyright the Stacks project authors (stacks.math.columbia.edu).", "topic": "algebra", "level": "research",
    },
    "maths-hott": {
        "prefix": "om-hott-", "name": "Homotopy Type Theory: Univalent Foundations of Mathematics", "dir": "book",
        "authors": "The Univalent Foundations Program", "rights": "cc-by-sa-3.0",
        "publisher": "The Univalent Foundations Program (Institute for Advanced Study)",
        "licence": "CC BY-SA 3.0", "licence_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "by": "The Univalent Foundations Program, Institute for Advanced Study (homotopytypetheory.org/book).",
        "topic": "logic/foundations", "level": "research",
    },
    "maths-judson": {
        "prefix": "om-judson-", "name": "Abstract Algebra: Theory and Applications", "dir": "aata",
        "authors": "Judson, Thomas W.", "rights": "gfdl-1.3", "publisher": "Thomas W. Judson (abstract.ups.edu)",
        "licence": "GNU Free Documentation License 1.3 or later, no invariant sections",
        "licence_url": "https://www.gnu.org/licenses/fdl-1.3.html",
        "by": "Copyright (C) 1997-2026 Thomas W. Judson; Sage material Robert A. Beezer.", "topic": "algebra",
        "level": "university",
    },
    "maths-beezer": {
        "prefix": "om-beezer-", "name": "A First Course in Linear Algebra", "dir": "fcla", "authors": "Beezer, Robert A.",
        "rights": "gfdl-1.2", "publisher": "Robert A. Beezer (linear.ups.edu)",
        "licence": "GNU Free Documentation License 1.2 or later, no invariant sections", "licence_url": GFDL_12,
        "by": "Copyright (c) 2004 Robert A. Beezer.", "topic": "algebra", "level": "university",
    },
    "maths-hefferon": {
        "prefix": "om-hefferon-", "name": "Linear Algebra", "dir": "linear-algebra", "authors": "Hefferon, Jim",
        "rights": "cc-by-sa-2.5", "publisher": "Jim Hefferon (hefferon.net/linearalgebra)",
        "licence": "CC BY-SA 2.5 (the author offers it under this or the GFDL, at the reader's choice)",
        "licence_url": "https://creativecommons.org/licenses/by-sa/2.5/", "by": "Copyright Jim Hefferon.",
        "topic": "algebra", "level": "university",
    },
    # Justin, 28 November 2026 (decision 578): "openstax matchs and arxivs are fine" -- non-commercial, so lab use
    # only, never the commercial arm
    "maths-openstax": {
        "prefix": "om-openstax-", "name": "OpenStax mathematics", "dir": ".", "authors": "OpenStax (Rice University)",
        "rights": "cc-by-nc-sa-4.0", "publisher": "OpenStax (Rice University)",
        "licence": "CC BY-NC-SA 4.0 (non-commercial, share-alike: lab use only, not the commercial arm)",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "by": "Access for free at openstax.org. Copyright Rice University (OpenStax); each book's own authors.",
        "topic": "school maths", "level": "school",
    },
}

#: OpenStax's maths collections, in reading order (bundle, collection file, topic, level). A module shared by two
#: books (College Algebra and its corequisite edition) is read once, in the first book that has it.
OPENSTAX = [
    ("osbooks-prealgebra-bundle", "prealgebra-2e", "arithmetic and algebra", "school"),
    ("osbooks-prealgebra-bundle", "elementary-algebra-2e", "algebra", "school"),
    ("osbooks-prealgebra-bundle", "intermediate-algebra-2e", "algebra", "school"),
    ("osbooks-college-algebra-bundle", "college-algebra-2e", "algebra", "university"),
    ("osbooks-college-algebra-bundle", "college-algebra-corequisite-support-2e", "algebra", "university"),
    ("osbooks-college-algebra-bundle", "algebra-and-trigonometry-2e", "algebra and geometry", "school"),
    ("osbooks-college-algebra-bundle", "precalculus-2e", "analysis", "school"),
    ("osbooks-calculus-bundle", "calculus-volume-1", "analysis", "university"),
    ("osbooks-calculus-bundle", "calculus-volume-2", "analysis", "university"),
    ("osbooks-calculus-bundle", "calculus-volume-3", "analysis", "university"),
    ("osbooks-introductory-statistics-bundle", "introductory-statistics-2e", "probability", "university"),
    ("osbooks-introductory-statistics-bundle", "introductory-business-statistics-2e", "probability", "university"),
    ("osbooks-prealgebra-bundle", "healthcare-foundations", "arithmetic and algebra", "school"),
]

CNXML_CHANGES = ("converted from CNXML to plain text by Nothing Up: markup, figures and link targets left out, MathML "
                 "written as TeX between $ signs; no words changed")  # fmt: skip
CODE_CHANGES = "source files joined into one text by Nothing Up, each under a `File:` line; nothing else changed"
PTX_CHANGES = ("converted from PreTeXt XML to plain text by Nothing Up: tags, comments and Sage cells left out, "
               "maths kept as TeX between $ signs; no words changed")  # fmt: skip
WIKI_CHANGES = ("ProofWiki's pages as NaturalProofs extracted them, joined by Nothing Up: link targets and "
                "templates left out, the words and TeX kept; no words changed")  # fmt: skip


def header(key: str, title: str, changes: str) -> str:
    s = SOURCES[key]
    url, pin = SNAPSHOTS[key]
    return "\n".join([title, f"Source: {url} ({pin})", f"Licence: {s['licence']} ({s['licence_url']})", s["by"],
                      f"Changes: {changes}"]) + "\n"  # fmt: skip


# ------------------------------------------------------------------------------------------------ the evals


@functools.cache
def decontaminator():
    """MATH-500's problems and answers and GSM8K's test questions and answers, as 13-word runs."""
    import csv

    from nothingup.corpus.dedup import NGramDecontaminator

    d = NGramDecontaminator(n=NGRAM)
    with paths.resolve("lists/math500.csv").open(newline="", encoding="utf-8") as f:
        d.add_benchmark("math500", (f"{r['problem']}\n{r['answer']}" for r in csv.DictReader(f)))
    d.add_benchmark("gsm8k-test", gsm8k_test())
    return d


def gsm8k_test() -> list[str]:
    """GSM8K's 1,319 test questions with their answers (openai/gsm8k, MIT), from the Hub into data/catalogue/hf."""
    import pyarrow.parquet as pq

    from nothingup.corpus.sources.bulk import hf_download

    t = pq.read_table(hf_download("openai/gsm8k", "main/test-00000-of-00001.parquet"))
    return [f"{q}\n{a}" for q, a in zip(t["question"].to_pylist(), t["answer"].to_pylist(), strict=True)]


def clean_pieces(pieces: list[str]) -> tuple[list[str], int]:
    """The pieces that share no 13-word run with the maths evals, and how many were left out."""
    d = decontaminator()
    kept = [p for p in pieces if not d.check(p)]
    return kept, len(pieces) - len(kept)


# ------------------------------------------------------------------------------------------------ conversion

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_SAGE = re.compile(r"<sage\b.*?</sage>", re.S)
_DROP = re.compile(r"<(idx|notation|image|latex-image|sageplot|asymptote|program|console|xi:fallback)\b.*?</\1>", re.S)
_M = re.compile(r"<m>(.*?)</m>", re.S)
_ME = re.compile(r"<(me|men|alignmath|equation|ltdefn)\b[^>]*>(.*?)</\1>", re.S)  # the last three: FCLA's own XML
_MD = re.compile(r"<(md|mdn)\b[^>]*>(.*?)</\1>", re.S)
_MROW = re.compile(r"<mrow\b[^>]*>(.*?)</mrow>", re.S)
_TITLE = re.compile(r"<title>(.*?)</title>", re.S)
_TAG = re.compile(r"<[^>]+>")
_BLOCK_END = re.compile(r"</(p|li|statement|proof|solution|hint|answer|caption|row|exercise|example|theorem|"
                        r"definition|proposition|lemma|corollary|cell)>")  # fmt: skip


def ptx_text(src: str) -> str:
    """A PreTeXt file's text: tags out, maths as TeX, a title on its own line, paragraphs apart."""
    t = _COMMENT.sub("", src)
    t = re.sub(r"<!\[CDATA\[(.*?)\]\]>", lambda m: html.escape(m.group(1), quote=False), t, flags=re.S)
    t = re.sub(r'<acroref\s+type="(\w+)"\s+acro="(\w+)"\s*/>', lambda m: f"{m.group(1).title()} {m.group(2)}", t)
    t = _SAGE.sub("", t)
    t = _DROP.sub("", t)
    t = _MD.sub(lambda m: "\n$$" + r" \\ ".join(x.strip() for x in _MROW.findall(m.group(2))) + "$$\n"
                if "<mrow" in m.group(2) else "\n$$" + m.group(2).strip() + "$$\n", t)  # fmt: skip
    t = _ME.sub(lambda m: "\n$$" + m.group(2).strip() + "$$\n", t)
    t = _M.sub(lambda m: "$" + m.group(1).strip() + "$", t)
    t = _TITLE.sub(lambda m: "\n\n" + " ".join(m.group(1).split()) + "\n", t)
    t = _BLOCK_END.sub("\n\n", t)
    t = t.replace("<li>", "\n- ")
    t = html.unescape(_TAG.sub("", t))
    lines = [" ".join(ln.split()) for ln in t.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def ptx_files(top: Path) -> list[Path]:
    """A PreTeXt book's files in reading order, by its xi:include tree from the top file."""
    out: list[Path] = []
    seen: set[Path] = set()

    def walk(p: Path) -> None:
        if p in seen or not p.exists():
            return
        seen.add(p)
        out.append(p)
        for href in re.findall(r'<xi:include\s+href="([^"]+\.(?:xml|ptx))"', _COMMENT.sub("", p.read_text(encoding="utf-8"))):
            walk((p.parent / href).resolve())

    walk(top.resolve())
    return out


_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")


def wiki_text(lines: list[str]) -> str:
    t = "\n".join(lines)
    t = _LINK.sub(r"\1", t)
    for _ in range(3):
        t = _TEMPLATE.sub("", t)
    t = re.sub(r"'''?", "", t)
    t = re.sub(r"</?onlyinclude>|<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", t, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def proofwiki_pieces() -> list[str]:
    """Each theorem with its proofs, then each definition and axiom, as a page of its own."""
    d = json.loads((root() / "naturalproofs_proofwiki.json").read_text(encoding="utf-8"))["dataset"]
    pieces = []
    for t in d["theorems"]:
        body = [f"== {t['title']} ==", wiki_text(t["contents"])]
        for i, p in enumerate(t.get("proofs") or [], 1):
            body += [f"=== Proof {i} ===" if len(t["proofs"]) > 1 else "=== Proof ===", wiki_text(p["contents"])]
        pieces.append("\n\n".join(x for x in body if x))
    for t in d["definitions"]:
        pieces.append(f"== {t['title']} ==\n\n{wiki_text(t['contents'])}")
    for t in d["others"]:  # axioms and the like; their first lines are the dump's revision fields
        lines = t["contents"]
        start = next((i for i, ln in enumerate(lines) if ln.startswith("==")), len(lines))
        if start < len(lines):
            pieces.append(f"== {t['title']} ==\n\n{wiki_text(lines[start:])}")
    return [p for p in pieces if len(p) > 80]


def _file_pieces(base: Path, files: list[Path], mark: str) -> list[str]:
    return [f"{mark} File: {p.relative_to(base)}\n{p.read_text(encoding='utf-8', errors='replace')}" for p in files]


def tex_includes(top: Path, pattern: str) -> list[str]:
    """The names a TeX file includes, in order (\\include{..} / \\includeonly{..} lists), comments ignored."""
    src = "\n".join(ln.split("%", 1)[0] for ln in top.read_text(encoding="utf-8").splitlines())
    names: list[str] = []
    for m in re.finditer(pattern, src, re.S):
        names += [x.strip() for x in m.group(1).split(",") if x.strip() and "\\" not in x and "{" not in x]
    return list(dict.fromkeys(names))


_MATHML = "{http://www.w3.org/1998/Math/MathML}"
_CNX = "{http://cnx.rice.edu/cnxml}"
_TEX_OPS = {"\u2212": "-", "\u00d7": "\\times ", "\u00b7": "\\cdot ", "\u2264": "\\le ", "\u2265": "\\ge ",
            "\u2260": "\\ne ", "\u221e": "\\infty ", "\u2192": "\\to ", "\u00b1": "\\pm ", "\u2208": "\\in ",
            "\u222b": "\\int ", "\u2211": "\\sum ", "\u220f": "\\prod ", "\u03c0": "\\pi ", "\u03b8": "\\theta ",
            "\u2061": "", "\u2062": "", "\u00a0": " "}  # fmt: skip


def _tex_text(t: str | None) -> str:
    t = " ".join((t or "").split())
    return "".join(_TEX_OPS.get(ch, ch) for ch in t)


def mathml_tex(el) -> str:
    """A MathML element as TeX: fractions, powers, roots, scripts, tables and fences; other elements are their
    children's TeX in order. Only the source's symbols are written."""
    tag = el.tag.replace(_MATHML, "")
    kids = [c for c in el if not isinstance(c.tag, str) or c.tag.replace(_MATHML, "") != "annotation"]
    k = [mathml_tex(c) for c in kids]
    if tag in ("mi", "mn", "mo", "mtext", "ms"):
        x = _tex_text(el.text)
        return f"\\text{{{x}}}" if tag == "mtext" and x.strip() else x
    if tag == "mspace":
        return " "
    if tag in ("mphantom", "none", "mprescripts", "annotation", "annotation-xml"):
        return ""
    if tag == "mfrac" and len(k) == 2:
        return f"\\frac{{{k[0]}}}{{{k[1]}}}"
    if tag == "msup" and len(k) == 2:
        return f"{{{k[0]}}}^{{{k[1]}}}"
    if tag == "msub" and len(k) == 2:
        return f"{{{k[0]}}}_{{{k[1]}}}"
    if tag == "msubsup" and len(k) == 3:
        return f"{{{k[0]}}}_{{{k[1]}}}^{{{k[2]}}}"
    if tag == "munder" and len(k) == 2:
        return f"{k[0]}_{{{k[1]}}}"
    if tag == "mover" and len(k) == 2:
        return f"\\overset{{{k[1]}}}{{{k[0]}}}"
    if tag == "munderover" and len(k) == 3:
        return f"{k[0]}_{{{k[1]}}}^{{{k[2]}}}"
    if tag == "msqrt":
        return f"\\sqrt{{{''.join(k)}}}"
    if tag == "mroot" and len(k) == 2:
        return f"\\sqrt[{k[1]}]{{{k[0]}}}"
    if tag == "mfenced":
        return f"{el.get('open', '(')}{el.get('separators', ',')[:1].join(k)}{el.get('close', ')')}"
    if tag == "mtable":
        return "\\begin{array}{" + "c" * max((len(r) for r in kids), default=1) + "}" + " \\\\ ".join(k) + "\\end{array}"
    if tag in ("mtr", "mlabeledtr"):
        return " & ".join(k)
    return "".join(k)


_CNX_BLOCKS = {"para", "title", "item", "row", "caption", "note", "example", "exercise", "problem", "solution",
               "commentary", "equation", "definition", "term", "meaning", "section", "list", "table", "label"}
_CNX_SKIP = {"metadata", "media", "image", "iframe", "glossary"}


def cnxml_text(src: str) -> str:
    """An OpenStax module's text: titles and paragraphs on their own lines, list items marked, table cells joined
    with |, maths as $TeX$ (block maths $$TeX$$); figures, media and metadata left out."""
    import xml.etree.ElementTree as ET

    root_el = ET.fromstring(src)
    out: list[str] = []

    def walk(el, buf: list[str]) -> None:
        tag = el.tag.replace(_CNX, "")
        if tag.startswith(_MATHML):
            tex = mathml_tex(el).strip()
            if tex:
                buf.append(f"$${tex}$$" if el.get("display") == "block" else f"${tex}$")
            if el.tail:
                buf.append(el.tail)
            return
        if tag in _CNX_SKIP:
            if el.tail:
                buf.append(el.tail)
            return
        block = tag in _CNX_BLOCKS
        if block:
            # Flush any preceding parent inline text before emitting nested block so order is preserved
            if buf:
                pre = "\n".join(" ".join(x.split()) for x in "".join(buf).split("\x01")).strip(" |\n")
                if pre:
                    out.append(pre)
                buf.clear()
            mine: list[str] = []
        else:
            mine = buf
        if tag == "newline":
            mine.append("\x01")  # the source's own line break, kept through the whitespace fold
        if el.text:
            mine.append(el.text)
        for c in el:
            walk(c, mine)
            if tag == "row":
                mine.append(" | ")
        if block:
            text = "\n".join(" ".join(x.split()) for x in "".join(mine).split("\x01")).strip(" |\n")
            if text:
                out.append(("- " if tag == "item" else "") + text)
        if el.tail:
            buf.append(el.tail)

    walk(root_el, [])
    return "\n\n".join(out) + "\n"


def openstax_series() -> list[tuple[str, str, str, str, list[str]]]:
    """(slug, book title, topic, level, module texts) for each collection, a module read once across the books."""
    import xml.etree.ElementTree as ET

    seen: set[str] = set()
    out = []
    for bundle, slug, topic, level in OPENSTAX:
        base = root() / bundle
        col = ET.parse(base / "collections" / f"{slug}.collection.xml").getroot()
        title = next((e.text for e in col.iter() if e.tag.endswith("}title")), slug)
        texts = []
        for m in col.iter():
            if m.tag.endswith("}module") and (doc := m.get("document")) and doc not in seen:
                seen.add(doc)
                p = base / "modules" / doc / "index.cnxml"
                if p.exists():
                    texts.append(cnxml_text(p.read_text(encoding="utf-8")))
        out.append((slug, title, topic, level, texts))
    return out


def openstax_books() -> list[BulkBook]:
    key, s = "maths-openstax", SOURCES["maths-openstax"]
    url, pin = SNAPSHOTS[key]
    out = []
    for slug, title, topic, level, texts in openstax_series():
        kept, dropped = clean_pieces([t for t in texts if t.strip()])
        vols = pack(kept)
        for n, vol in enumerate(vols, 1):
            tail = f" · volume {n} of {len(vols)}" if len(vols) > 1 else ""
            name = f"{title}{tail} (OpenStax, {SNAPSHOT} snapshot)"
            text = SEP.join([header(key, name, CNXML_CHANGES), *vol]) + "\n"
            out.append(BulkBook(ident=safe_id(f"{slug}-{n:03d}"), title=name, authors=s["authors"], language="en",
                                published=None, origin=f"https://openstax.org/details/books/{slug}", text=text,
                                extra={"pieces": len(vol), "left_out_for_evals": dropped if n == 1 else 0,
                                       "topic": topic, "level": level, "pin": pin}))  # fmt: skip
    return out


def pieces_for(key: str) -> tuple[list[str], str]:
    """A source's pieces in reading order, and how they were changed."""
    base = root() / SOURCES[key]["dir"]
    if key == "maths-mathlib4":
        return _file_pieces(base, sorted((base / "Mathlib").rglob("*.lean")), "--"), CODE_CHANGES
    if key == "maths-proofwiki":
        return proofwiki_pieces(), WIKI_CHANGES
    if key == "maths-stacks":
        mk = (base / "Makefile").read_text(encoding="utf-8")
        names = re.search(r"^LIJST = (.*?)\n\n", mk, re.S | re.M).group(1).replace("\\", " ").split()
        return _file_pieces(base, [base / f"{n}.tex" for n in names if (base / f"{n}.tex").exists()], "%"), CODE_CHANGES
    if key == "maths-hott":
        names = tex_includes(base / "main.tex", r"\\include\{([^}]*)\}")
        return _file_pieces(base, [base / f"{n}.tex" for n in names if (base / f"{n}.tex").exists()], "%"), CODE_CHANGES
    if key == "maths-hefferon":
        src = base / "src"
        names = tex_includes(src / "book.tex", r"\\includeonly\{(.*?)\n\}")
        files = [src / f"{n}.tex" for n in names if (src / f"{n}.tex").exists() and not n.startswith("cover/")]
        return _file_pieces(src, files, "%"), CODE_CHANGES
    top = {"maths-judson": base / "src" / "aata.xml", "maths-beezer": base / "src" / "fcla.xml"}[key]
    return [ptx_text(p.read_text(encoding="utf-8")) for p in ptx_files(top)[1:]], PTX_CHANGES


def pack(pieces: list[str], target: int = TARGET_CHARS) -> list[list[str]]:
    vols: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for p in pieces:
        if cur and size + len(p) > target:
            vols.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p) + len(SEP)
    if cur:
        vols.append(cur)
    return vols


def books_for(key: str) -> list[BulkBook]:
    if key == "maths-openstax":
        return openstax_books()
    s = SOURCES[key]
    pieces, changes = pieces_for(key)
    pieces = [p for p in pieces if p.strip()]
    kept, dropped = clean_pieces(pieces)
    vols = pack(kept)
    url, pin = SNAPSHOTS[key]
    out = []
    for n, vol in enumerate(vols, 1):
        tail = f" · volume {n} of {len(vols)}" if len(vols) > 1 else ""
        title = f"{s['name']}{tail} ({SNAPSHOT} snapshot)"
        text = SEP.join([header(key, title, changes), *vol]) + "\n"
        out.append(BulkBook(ident=safe_id(f"{n:03d}"), title=title, authors=s["authors"], language="en",
                            published=None, origin=url, text=text,
                            extra={"pieces": len(vol), "left_out_for_evals": dropped if n == 1 else 0, "pin": pin}))  # fmt: skip
    return out


class OpenMaths:
    unsigned = False

    def __init__(self, key: str):
        self.key, self.prefix, self.name = key, SOURCES[key]["prefix"], SOURCES[key]["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        seen = 0
        for i, b in enumerate(books_for(self.key)):
            if i < offset:
                continue
            yield b
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in SOURCES:
    register_bulk(OpenMaths(_key))
del _key


# ------------------------------------------------------------------------------------------------ the lists

LISTS = {
    "lists/maths-mathlib-v1.csv": ["maths-mathlib4"],
    "lists/maths-proofwiki-v1.csv": ["maths-proofwiki"],
    "lists/maths-open-texts-v1.csv": ["maths-stacks", "maths-hott", "maths-judson", "maths-beezer", "maths-hefferon"],
    "lists/maths-openstax-v1.csv": ["maths-openstax"],
}

#: OpenStax books by their slug in the book id, for each row's topic and level
_OPENSTAX_ROWS = {slug: (topic, level) for _b, slug, topic, level in OPENSTAX}


def topic_level(source: str, book_id: str) -> tuple[str, str]:
    if source == "maths-openstax":
        rest = book_id[len(SOURCES[source]["prefix"]):].rsplit("-", 1)[0]
        return _OPENSTAX_ROWS.get(rest, (SOURCES[source]["topic"], SOURCES[source]["level"]))
    return SOURCES[source]["topic"], SOURCES[source]["level"]


def write_lists(log=print) -> dict[str, int]:
    """Each list from the register: one row a book, `local:<book id>`, with its topic and level; written only when
    the register holds books for it."""
    import csv

    from nothingup.corpus import manifest

    books = [b for b in manifest.all_books() if b.source in SOURCES]
    out = {}
    for name, keys in LISTS.items():
        rows = [b for b in books if b.source in keys]
        if not rows:
            continue
        path = paths.resolve(name)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["title", "author", "language", "family", "text", "topic", "level"])
            for b in sorted(rows, key=lambda x: (keys.index(x.source), x.id)):
                w.writerow([b.title, b.author, b.language or "en", "Germanic", f"local:{b.id}", *topic_level(b.source, b.id)])
        out[name] = len(rows)
        log(f"{name}: {len(rows)} books")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="open mathematics: lists from the register, or a dry count")
    ap.add_argument("what", choices=["lists", "count"])
    ap.add_argument("--source", default="")
    a = ap.parse_args(argv)
    if a.what == "lists":
        write_lists()
        return 0
    for key in [a.source] if a.source else SOURCES:
        bs = books_for(key)
        chars = sum(len(b.text) for b in bs)
        print(f"{key}: {len(bs)} books, {chars:,} chars, ~{int(chars * 0.25):,} tokens, "
              f"{sum(b.extra['pieces'] for b in bs)} pieces, {bs[0].extra['left_out_for_evals'] if bs else 0} left out "
              "for the evals")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
