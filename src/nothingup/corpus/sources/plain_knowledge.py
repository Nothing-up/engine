"""Plain-level knowledge as books: open textbooks, wikis, question-and-answer sites and science sentences (3 December
2026; Justin's Edith Base B plan, workstream A: the 70m's Knowledge wing reads school and first-year text, the
level the industry knowledge tests ask at).

The raw copies are on the drive in data/sources/knowledge, fetched by backend/scripts/knowledge_sources_fetch.py,
whose manifest.json says for each source its licence, its pin and whether it may be read ("in") or waits ("held").
This adapter turns the "in" ones into books for `thorp gather <key> --set modern`, so the intake gate judges them
as it judges any book; nothing here writes the register itself. A source the manifest holds yields no books.

    key                  books                                                 licence (each book's header names it)
    kno-wikibooks        English Wikibooks with Wikijunior and the Cookbook    CC BY-SA 4.0
    kno-wikiversity      English Wikiversity                                    CC BY-SA 4.0
    kno-openstax         OpenStax books at their last CC BY commit              CC BY 4.0
    kno-openstax-nc      OpenStax books whose own files name NC-SA              CC BY-NC-SA 4.0 (lab use only)
    kno-stackexchange    nine sites' questions with their best answers          CC BY-SA (2.5, 3.0 or 4.0 by date)
    kno-generics         AllenAI GenericsKB-Best and its Simple Wikipedia set   CC BY 4.0
    kno-acara            the Australian Curriculum v9 workbook                  CC BY 4.0
    kno-arc-corpus       AllenAI ARC Corpus, the sentences only                 AI2's terms (non-commercial research,
                                                                                no redistribution: lab use only)

Simple English Wikipedia is not here: `wikipedia-simple` (thorp/sources/wikipedia.py) already holds its 309 volumes.

How text is made, mechanically: wikitext loses its templates, tables and link targets (wikipedia.plain); CNXML loses
its tags, its maths written as TeX (open_maths.cnxml_text); a Stack Exchange post's HTML loses its tags, its code
kept line for line; GenericsKB's sentences are grouped under their term; the curriculum's cells are joined under
their subject and level; the ARC Corpus keeps its whole sentences and drops its fragments. No sentence is written
here: the only words that are not the source's are each book's header (the work, where it came from, its licence,
what was changed) and the `==` headings that carry a page's own title or a post's own kind.

Every unit is checked against the knowledge tests before it is packed (EvalRuns): a paragraph, a sentence or a whole
question-and-answer that shares an 8-word run with a test question of ARC-Easy, ARC-Challenge, SciQ, OpenBookQA,
MMLU, PIQA, BoolQ, GPQA Diamond, TruthfulQA, HellaSwag, GSM8K or MATH-500 is left out, and the book's `extra` counts
it. That is the question's words, not its subject: a textbook may still teach what a test asks.

    python -m nothingup.corpus.sources.plain_knowledge count [--source kno-openstax]   # books, characters, left out
    python -m nothingup.corpus.sources.plain_knowledge list                            # the 70m's list, from the register
"""

from __future__ import annotations

import bz2
import functools
import html
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from nothingup.corpus.sources import open_maths
from nothingup.corpus.sources import wikipedia as wp
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-03"
TARGET_CHARS = 4_000_000  # a volume, as the open corpora's and the open maths'
SEP = "\n<eos>\n<bos>\n"  # between the pieces of a volume
RUN = 8  # words in a run shared with a test question
MIN_PAGE_CHARS = 400  # a stub teaches a wiki's form, not its content
GROUP_CHARS = 8_000  # sentences with no document of their own are read in groups this long
LIST = "lists/70m-plain-knowledge-v1.csv"

CC_BY_SA_4 = "https://creativecommons.org/licenses/by-sa/4.0/"
CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"
LAB_ONLY = "non-commercial: lab use only, never the commercial arm's models"


def root() -> Path:
    return paths.data_dir() / "sources" / "knowledge"


#: `row` is the source's name in data/sources/knowledge/manifest.json (a prefix, where a source is many rows)
SOURCES: dict[str, dict] = {
    "kno-wikibooks": {
        "prefix": "kno-wikibooks-", "name": "Wikibooks", "authors": "Wikibooks contributors",
        "rights": "cc-by-sa-4.0", "licence": "CC BY-SA 4.0 (and GFDL)", "licence_url": CC_BY_SA_4,
        "url": "https://en.wikibooks.org/", "row": "Wikibooks (en, with Wikijunior)",
        "by": "From en.wikibooks.org, its contributors; each page's history there names them.",
        "holds": "English Wikibooks' books, the Cookbook and Wikijunior, page by page under each book's title",
        "changes": "pages joined by Nothing Up: templates, tables, files and link targets left out; no words changed",
    },
    "kno-wikiversity": {
        "prefix": "kno-wikiversity-", "name": "Wikiversity", "authors": "Wikiversity contributors",
        "rights": "cc-by-sa-4.0", "licence": "CC BY-SA 4.0 (and GFDL)", "licence_url": CC_BY_SA_4,
        "url": "https://en.wikiversity.org/", "row": "Wikiversity (en)",
        "by": "From en.wikiversity.org, its contributors; each page's history there names them.",
        "holds": "English Wikiversity's learning resources, page by page",
        "changes": "pages joined by Nothing Up: templates, tables, files and link targets left out; no words changed",
    },
    "kno-openstax": {
        "prefix": "kno-openstax-", "name": "OpenStax", "authors": "OpenStax (Rice University)",
        "rights": "cc-by-4.0", "licence": "CC BY 4.0", "licence_url": CC_BY_4,
        "url": "https://openstax.org/subjects", "row": "OpenStax: ",
        "by": "Access for free at openstax.org. Copyright Rice University (OpenStax); each book's own authors.",
        "holds": "OpenStax's science, social science, humanities and business textbooks, each read at the commit "
                 "before its first NonCommercial wording (March 2026)",
        "changes": open_maths.CNXML_CHANGES,
    },
    "kno-openstax-nc": {
        "prefix": "kno-openstax-nc-", "name": "OpenStax (NC-SA)", "authors": "OpenStax (Rice University)",
        "rights": "cc-by-nc-sa-4.0",
        "licence": "CC BY-NC-SA 4.0 (non-commercial, share-alike: lab use only, not the commercial arm)",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "url": "https://openstax.org/subjects", "row": "OpenStax: ", "wall": LAB_ONLY,
        "by": "Access for free at openstax.org. Copyright Rice University (OpenStax); each book's own authors.",
        "holds": "the OpenStax books whose own files name CC BY-NC-SA 4.0 for the book or its figures",
        "changes": open_maths.CNXML_CHANGES,
    },
    "kno-stackexchange": {
        "prefix": "kno-se-", "name": "Stack Exchange", "authors": "Stack Exchange contributors",
        "rights": "cc-by-sa", "licence": "CC BY-SA (2.5, 3.0 or 4.0 by the date posted)", "licence_url": CC_BY_SA_4,
        "url": "https://archive.org/details/stackexchange", "row": "Stack Exchange: ",
        "by": "User contributions from the Stack Exchange network (April 2024 data dump); each post's author is "
              "named on its page at the site, by the question's number in the dump.",
        "holds": "physics, astronomy, space exploration, biology, chemistry, earth science, cooking, home improvement "
                 "and gardening: each "
                 "question with its accepted answer and its answers scored 3 or more",
        "changes": "posts joined by Nothing Up: HTML tags, images and link targets left out, code kept; a question "
                   "is followed by up to three of its answers; no words changed",
    },
    "kno-generics": {
        "prefix": "kno-generics-", "name": "GenericsKB", "authors": "Allen Institute for AI",
        "rights": "cc-by-4.0", "licence": "CC BY 4.0", "licence_url": CC_BY_4,
        "url": "https://huggingface.co/datasets/community-datasets/generics_kb", "row": "AllenAI GenericsKB",
        "by": "GenericsKB (Bhakthavatsalam, Anastasiades and Clark, 2020), Allen Institute for AI.",
        "holds": "GenericsKB-Best's general statements and the Simple Wikipedia set, grouped under their term",
        "changes": "sentences grouped under their term by Nothing Up, a repeat written once; no words changed",
    },
    "kno-acara": {
        "prefix": "kno-acara-", "name": "Australian Curriculum v9",
        "authors": "Australian Curriculum, Assessment and Reporting Authority",
        "rights": "cc-by-4.0", "licence": "CC BY 4.0", "licence_url": CC_BY_4,
        "url": "https://www.australiancurriculum.edu.au/", "row": "Australian Curriculum v9 workbook",
        "by": "(c) Australian Curriculum, Assessment and Reporting Authority (ACARA) 2010 to present, unless "
              "otherwise indicated. This material was downloaded from the Australian Curriculum website and was "
              "modified. ACARA does not endorse any product that uses the Australian Curriculum.",
        "holds": "the content descriptions, elaborations and achievement standards, Foundation to Year 10",
        "changes": "the workbook's cells joined under their subject and level by Nothing Up; HTML tags left out; "
                   "no words changed",
    },
    "kno-arc-corpus": {
        "prefix": "kno-arc-", "name": "ARC Corpus", "authors": "Allen Institute for AI",
        "rights": "ai2-arc-nc",
        "licence": "AI2's own terms: non-commercial research use only, not to be redistributed (lab use only)",
        "licence_url": "https://allenai.org/data/arc", "wall": LAB_ONLY + "; AI2's terms also bar redistribution",
        "url": "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip", "row": "AllenAI ARC Corpus",
        "by": "ARC Corpus (Clark et al., 2018), Allen Institute for AI: science sentences gathered from public web "
              "documents, Wiktionary and Simple Wikipedia.",
        "holds": "the corpus's whole sentences (its fragments, reference lines and repeats left out); never the "
                 "ARC questions",
        "changes": "sentences chosen and grouped by Nothing Up: fragments, reference lines and repeats left out; "
                   "no words changed",
    },
}


@functools.cache
def raw_manifest() -> dict:
    p = root() / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def is_in(name: str) -> bool:
    return raw_manifest().get(name, {}).get("period") == "in"


def header(key: str, title: str, source: str = "") -> str:
    s = SOURCES[key]
    return "\n".join([title, f"Source: {source or s['url']}", f"Licence: {s['licence']} ({s['licence_url']})",
                      s["by"], f"Changes: {s['changes']}"]) + "\n"  # fmt: skip


# ------------------------------------------------------------------------------------------------ the evals

_WORD = re.compile(r"[a-z0-9]+")


class EvalRuns:
    """The test questions' word runs. A run's first three words are looked up first, so a text that shares no
    opening with any question costs one small lookup a word."""

    def __init__(self, n: int = RUN):
        self.n = n
        self.heads: set[tuple[str, str, str]] = set()
        self.runs: set[str] = set()
        self.counts: dict[str, int] = {}

    def add(self, name: str, texts: Iterable[str]) -> None:
        n, before = self.n, len(self.runs)
        for t in texts:
            w = _WORD.findall((t or "").lower())
            for i in range(len(w) - n + 1):
                self.heads.add((w[i], w[i + 1], w[i + 2]))
                self.runs.add(" ".join(w[i : i + n]))
        self.counts[name] = len(self.runs) - before

    def hit(self, text: str) -> bool:
        w = _WORD.findall(text.lower())
        n, heads, runs = self.n, self.heads, self.runs
        for i in range(len(w) - n + 1):
            if (w[i], w[i + 1], w[i + 2]) in heads and " ".join(w[i : i + n]) in runs:
                return True
        return False


def _bench(local: str, repo: str, filename: str) -> list[dict]:
    """A test set's rows: the copy the scorer already keeps under data/benchmarks, else the Hub's file."""
    import pyarrow.parquet as pq

    p = paths.data_dir() / "benchmarks" / local
    if not p.exists():
        from nothingup.corpus.sources.bulk import hf_download

        p = hf_download(repo, filename)
    return pq.read_table(p).to_pylist()


def _labelled(choices: dict, key: str) -> str:
    """The text of the choice a key names, in the {text: [...], label: [...]} shape ARC and OpenBookQA share."""
    for text, label in zip(choices.get("text") or [], choices.get("label") or [], strict=False):
        if str(label) == str(key):
            return str(text)
    return ""


def eval_texts() -> dict[str, list[str]]:
    """Each test's questions, and each question followed by its right answer (so a run across the two is caught)."""
    import csv

    out: dict[str, list[str]] = {}

    def qa(name: str, pairs: Iterable[tuple[str, str]]) -> None:
        got = out.setdefault(name, [])
        for q, a in pairs:
            got += [q, f"{q} {a}"]

    missing_local: list[str] = []
    for split in ("ARC-Easy", "ARC-Challenge"):
        for part in ("test", "validation"):
            p = paths.data_dir() / "arc-ai2" / split / f"{part}-00000-of-00001.jsonl"
            if not p.exists():
                missing_local.append(str(p))
                continue
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            qa(split.lower(), ((r["question"], _labelled(r.get("choices") or {}, r.get("answerKey", ""))) for r in rows))
    qa("sciq", ((r["question"], r.get("correct_answer") or "") for r in _bench("sciq/test.parquet", "allenai/sciq", "data/test-00000-of-00001.parquet")))  # fmt: skip
    qa("openbookqa", ((r["question_stem"], _labelled(r.get("choices") or {}, r.get("answerKey", "")))
                      for r in _bench("openbookqa/test.parquet", "allenai/openbookqa", "main/test-00000-of-00001.parquet")))  # fmt: skip
    qa("mmlu", ((r["question"], str(r["choices"][int(r["answer"])]))
                for r in _bench("mmlu/all_test.parquet", "cais/mmlu", "all/test-00000-of-00001.parquet")))  # fmt: skip
    qa("piqa", ((r["goal"], r["sol2"] if int(r["label"]) else r["sol1"])
                for r in _bench("piqa/val.parquet", "baber/piqa", "piqa_validation.parquet")))  # fmt: skip
    # BoolQ's passage is given at the test and is a Wikipedia paragraph: only the question is the test's own
    qa("boolq", ((r["question"], "") for r in _bench("boolq/val.parquet", "google/boolq", "data/validation-00000-of-00001.parquet")))  # fmt: skip
    qa("truthfulqa", ((r["question"], "") for r in _bench("truthfulqa/mc_val.parquet", "truthfulqa/truthful_qa", "multiple_choice/validation-00000-of-00001.parquet")))  # fmt: skip
    qa("hellaswag", ((r["ctx"], str(r["endings"][int(r["label"])]) if str(r.get("label", "")).isdigit() else "")
                     for r in _bench("hellaswag/val.parquet", "Rowan/hellaswag", "data/validation-00000-of-00001.parquet")))  # fmt: skip
    gpqa = paths.data_dir() / "benchmarks" / "gpqa" / "gpqa_diamond.csv"
    if gpqa.exists():
        with gpqa.open(newline="", encoding="utf-8") as f:
            qa("gpqa-diamond", ((r.get("Question") or "", r.get("Correct Answer") or "") for r in csv.DictReader(f)))
    else:
        missing_local.append(str(gpqa))
    math500 = paths.resolve("lists/math500.csv")
    if math500.exists():
        with math500.open(newline="", encoding="utf-8") as f:
            qa("math500", ((r["problem"], r["answer"]) for r in csv.DictReader(f)))
    else:
        missing_local.append(str(math500))
    if missing_local:
        import os
        import warnings

        msg = f"Decontamination benchmark files missing ({len(missing_local)}): {', '.join(missing_local[:3])}"
        if os.environ.get("NOTHINGUP_STRICT_DECONTAM", "").strip() in ("1", "true", "yes"):
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    out["gsm8k-test"] = open_maths.gsm8k_test()
    return out


@functools.cache
def evals() -> EvalRuns:
    e = EvalRuns()
    for name, texts in eval_texts().items():
        e.add(name, texts)
    return e


def scrub(piece: str, min_chars: int = 200) -> tuple[str, int]:
    """A page without the paragraphs that share a run with a test question, and how many were left out. A page
    with too little left is not kept."""
    e = evals()
    paras = piece.split("\n\n")
    kept: list[str] = []
    dropped = 0
    for _idx, p in enumerate(paras):
        if e.hit(p):
            dropped += 1
            continue
        # Also catch 8-word benchmark spans crossing adjacent paragraph boundaries (e.g. Q + A)
        if kept and e.hit(kept[-1] + " " + p):
            dropped += 1
            continue
        kept.append(p)
    text = "\n\n".join(kept).strip()
    return (text if len(text) >= min_chars else ""), dropped


# ------------------------------------------------------------------------------------------------ packing


def group(lines: Iterable[str], target: int = GROUP_CHARS) -> Iterator[str]:
    """Sentences that have no document of their own, joined a line each into pieces about `target` long."""
    cur: list[str] = []
    size = 0
    for ln in lines:
        cur.append(ln)
        size += len(ln) + 1
        if size >= target:
            yield "\n".join(cur)
            cur, size = [], 0
    if cur:
        yield "\n".join(cur)


def volumes(key: str, slug: str, title: str, pieces: Iterable[tuple[str, int]], origin: str, source: str = "",
            published: int | None = None, extra: dict | None = None) -> Iterator[BulkBook]:  # fmt: skip
    """Pieces (text, units left out for the tests) packed into volumes as they fill, a piece never cut."""
    s = SOURCES[key]
    cur: list[str] = []
    size = dropped = n = 0

    def take() -> BulkBook:
        nonlocal cur, size, dropped, n
        n += 1
        name = f"{title} · volume {n} ({SNAPSHOT} snapshot)"
        book = BulkBook(ident=safe_id(f"{slug}-{n:03d}" if slug else f"{n:03d}"), title=name, authors=s["authors"],
                        language="en", published=published, origin=origin,
                        text=SEP.join([header(key, name, source), *cur]) + "\n",
                        extra={"pieces": len(cur), "left_out_for_evals": dropped, **(extra or {})})  # fmt: skip
        cur, size, dropped = [], 0, 0
        return book

    for text, left_out in pieces:
        dropped += left_out
        if not text:
            continue
        if cur and size + len(text) > TARGET_CHARS:
            yield take()
        cur.append(text)
        size += len(text) + len(SEP)
    if cur:
        yield take()


# ------------------------------------------------------------------------------------------------ the wikis

WIKIS = {
    # 0 the books, 102 the Cookbook, 110 Wikijunior
    "kno-wikibooks": ("enwikibooks-pages-articles.xml.bz2", frozenset({"0", "102", "110"})),
    "kno-wikiversity": ("enwikiversity-pages-articles.xml.bz2", frozenset({"0"})),
}


def wiki_pages(dump: Path, namespaces: frozenset[str]) -> list[tuple[str, str]]:
    """(title, plain text) for each page of the namespaces that is not a redirect or a stub, in title order, so a
    book's pages (Title/Chapter) sit together."""
    out: list[tuple[str, str]] = []
    with bz2.open(dump, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if wp._local(el.tag) != "page":
                continue
            ns, title, rev = wp._child(el, "ns"), wp._child(el, "title"), wp._child(el, "revision")
            ok = (ns is not None and (ns.text or "").strip() in namespaces and wp._child(el, "redirect") is None
                  and title is not None and rev is not None)  # fmt: skip
            if ok:
                body = wp._descendant(rev, "text")
                text = wp.plain(body.text) if body is not None and body.text else ""
                if len(text) >= MIN_PAGE_CHARS:
                    out.append(((title.text or "").strip(), text))
            el.clear()
    out.sort(key=lambda r: r[0])
    return out


def wiki_books(key: str) -> Iterator[BulkBook]:
    s = SOURCES[key]
    if not is_in(s["row"]):
        return
    name, namespaces = WIKIS[key]
    row = raw_manifest()[s["row"]]

    def pieces() -> Iterator[tuple[str, int]]:
        for title, text in wiki_pages(root() / "wikimedia" / name, namespaces):
            body, dropped = scrub(text)
            yield (f"== {title} ==\n\n{body}" if body else ""), dropped

    yield from volumes(key, "", s["name"], pieces(), origin=s["url"],
                       source=f"{row.get('url', s['url'])} (dump of {row.get('dump_modified', SNAPSHOT)})")  # fmt: skip


# ------------------------------------------------------------------------------------------------ OpenStax


def _is_nc(row: dict) -> bool:
    lic = str(row.get("licence", "")).lower()
    return "by-nc" in lic or "nc-sa" in lic


def openstax_books(key: str) -> Iterator[BulkBook]:
    """One series of volumes a collection, a module read once across a bundle's books. `kno-openstax` reads the
    rows whose own files name CC BY; `kno-openstax-nc` the rows that name NC-SA. Either reads only "in" rows."""
    nc = key == "kno-openstax-nc"
    seen: set[str] = set()
    for name, row in sorted(raw_manifest().items()):
        if not name.startswith("OpenStax: ") or row.get("period") != "in" or _is_nc(row) != nc:
            continue
        base = root() / row["path"]
        for col_path in sorted((base / "collections").glob("*.collection.xml")):
            col = ET.parse(col_path).getroot()
            slug = col_path.name.removesuffix(".collection.xml")
            title = next((e.text for e in col.iter() if e.tag.endswith("}title") and e.text), slug)
            docs = [m.get("document") for m in col.iter() if m.tag.endswith("}module") and m.get("document")]

            def pieces(docs=docs, base=base) -> Iterator[tuple[str, int]]:
                for doc in docs:
                    p = base / "modules" / doc / "index.cnxml"
                    if doc in seen or not p.exists():
                        continue
                    seen.add(doc)
                    try:
                        text = open_maths.cnxml_text(p.read_text(encoding="utf-8"))
                    except ET.ParseError:
                        continue
                    yield scrub(text)

            yield from volumes(key, slug, f"{title} (OpenStax)", pieces(),
                               origin=f"https://openstax.org/details/books/{slug}",
                               source=f"https://github.com/{row['repo']} (commit {row['commit'][:12]})",
                               extra={"repo": row["repo"], "commit": row["commit"]})  # fmt: skip


# ------------------------------------------------------------------------------------------------ Stack Exchange

SE_MIN_ANSWER_SCORE = 3
SE_MAX_ANSWERS = 3
_PRE = re.compile(r"(<pre\b[^>]*>.*?</pre>)", re.S)
_TAG = re.compile(r"<[^>]+>")
_BLOCK_END = re.compile(r"</(p|li|h[1-6]|blockquote|ul|ol|div|tr)>")


def html_text(src: str) -> str:
    """A post's or a cell's text: tags out, a paragraph a block, a list item marked, code kept line for line."""
    out: list[str] = []
    for part in _PRE.split(src or ""):
        if part.startswith("<pre"):
            out.append("\n\n" + html.unescape(_TAG.sub("", part)).strip("\n") + "\n\n")
            continue
        t = re.sub(r"<br\s*/?>", "\n", part)
        t = re.sub(r"<li\b[^>]*>", "\n- ", t)
        t = _BLOCK_END.sub("\n\n", t)
        t = html.unescape(_TAG.sub("", t))
        out.append("\n".join(" ".join(ln.split()) for ln in t.split("\n")))
    return re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()


def se_rows(archive: Path) -> Iterator[dict]:
    """Posts.xml's rows, read out of the 7z by bsdtar (macOS's own tar reads 7z; no 7z library is needed)."""
    tar = shutil.which("bsdtar") or shutil.which("tar")
    if tar is None:
        raise RuntimeError("no bsdtar or tar to read the Stack Exchange 7z archives")
    proc = subprocess.Popen([tar, "-xOf", str(archive), "Posts.xml"], stdout=subprocess.PIPE)
    try:
        for _, el in ET.iterparse(proc.stdout, events=("end",)):
            if el.tag == "row":
                yield dict(el.attrib)
                el.clear()
    finally:
        proc.stdout.close()
        proc.wait()


def se_threads(rows: Iterable[dict]) -> Iterator[str]:
    """Each question that has a kept answer, with its accepted answer first and then its best-scored, up to three.
    The dump is in post order, so a question is read before its answers."""
    questions: dict[str, tuple[str, str, str]] = {}
    answers: dict[str, list[tuple[int, int, str]]] = {}
    for r in rows:
        kind, score = r.get("PostTypeId"), int(r.get("Score") or 0)
        if kind == "1" and score >= 0 and r.get("Title"):
            questions[r["Id"]] = (r["Title"], r.get("Body", ""), r.get("AcceptedAnswerId", ""))
        elif kind == "2" and (q := questions.get(r.get("ParentId", ""))) is not None:
            accepted = r["Id"] == q[2]
            if accepted or score >= SE_MIN_ANSWER_SCORE:
                answers.setdefault(r["ParentId"], []).append((0 if accepted else 1, -score, html_text(r.get("Body", ""))))
    for qid in sorted(answers, key=int):
        title, body, _ = questions[qid]
        best = [a for _, _, a in sorted(answers[qid])[:SE_MAX_ANSWERS] if a]
        if best:
            yield "\n\n".join([f"== {html.unescape(title).strip()} ==", html_text(body),
                               *(f"=== Answer ===\n\n{a}" for a in best)])  # fmt: skip


def stackexchange_books() -> Iterator[BulkBook]:
    e = evals()
    for name, row in sorted(raw_manifest().items()):
        if not name.startswith("Stack Exchange: ") or row.get("period") != "in":
            continue
        site = name.removeprefix("Stack Exchange: ")

        def pieces(row=row) -> Iterator[tuple[str, int]]:
            for thread in se_threads(se_rows(root() / row["path"])):
                yield ("", 1) if e.hit(thread) else (thread, 0)

        yield from volumes("kno-stackexchange", site, f"Stack Exchange: {site}", pieces(), published=2024,
                           origin=f"https://{site}.stackexchange.com/",
                           source=f"{row['url']} (the {row.get('dump', '2024-04')} dump); https://{site}.stackexchange.com/")  # fmt: skip


# ------------------------------------------------------------------------------------------------ GenericsKB


#: WordNet's and ConceptNet's rows written from a template ("Abbey isa church.", "Aardvarks have (part) brains.")
_GENERIC_TEMPLATE = re.compile(r"\bisa\b|\(part\)")


def generics_terms() -> dict[str, list[str]]:
    """term -> its sentences, GenericsKB-Best's then the Simple Wikipedia set's, a sentence written once; the
    rows that are a template and not a sentence are left out."""
    import pyarrow.parquet as pq

    base = root() / "generics-kb"
    out: dict[str, dict[str, None]] = {}
    best = pq.read_table(base / "generics_kb_best" / "train-00000-of-00001.parquet", columns=["term", "generic_sentence"])
    for term, sent in zip(best["term"].to_pylist(), best["generic_sentence"].to_pylist(), strict=True):
        if term and sent and not _GENERIC_TEMPLATE.search(sent):
            out.setdefault(term.strip().lower(), {})[" ".join(sent.split())] = None
    sw = pq.read_table(base / "generics_kb_simplewiki" / "train-00000-of-00001.parquet", columns=["concept_name", "sentence"])
    for term, sent in zip(sw["concept_name"].to_pylist(), sw["sentence"].to_pylist(), strict=True):
        if term and sent:
            out.setdefault(term.strip().lower(), {})[" ".join(sent.split())] = None
    return {t: list(s) for t, s in out.items()}


def generics_books() -> Iterator[BulkBook]:
    if not is_in(SOURCES["kno-generics"]["row"]):
        return
    e = evals()

    def pieces() -> Iterator[tuple[str, int]]:
        cur: list[str] = []
        size = dropped = 0
        for term, sents in sorted(generics_terms().items()):
            kept = [s for s in sents if not e.hit(s)]
            dropped += len(sents) - len(kept)
            if not kept:
                continue
            block = f"== {term} ==\n" + "\n".join(kept)
            cur.append(block)
            size += len(block) + 2
            if size >= GROUP_CHARS:
                yield "\n\n".join(cur), dropped
                cur, size, dropped = [], 0, 0
        if cur:
            yield "\n\n".join(cur), dropped

    yield from volumes("kno-generics", "", "GenericsKB", pieces(), origin=SOURCES["kno-generics"]["url"], published=2020)


# ------------------------------------------------------------------------------------------------ the curriculum

_XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def xlsx_sheets(path: Path) -> list[list[dict[str, str]]]:
    """Each sheet's rows as {column letter: text}, read from the workbook's own XML (no spreadsheet library)."""
    with zipfile.ZipFile(path) as z:
        strings = ["".join(t.text or "" for t in si.iter(_XLSX + "t")) for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        names = sorted((n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                       key=lambda n: int(re.search(r"(\d+)", n).group(1)))  # fmt: skip
        sheets = []
        for n in names:
            rows = []
            for r in ET.fromstring(z.read(n)).iter(_XLSX + "row"):
                cells = {}
                for c in r.iter(_XLSX + "c"):
                    v = c.find(_XLSX + "v")
                    val = "" if v is None else (strings[int(v.text)] if c.get("t") == "s" else (v.text or ""))
                    if val.strip():
                        cells[re.sub(r"\d", "", c.get("r", ""))] = val
                rows.append(cells)
            sheets.append(rows)
    return sheets


def acara_pieces() -> list[str]:
    """A piece a subject and level: its level description, each content description, each elaboration as an item;
    then a piece a subject for its achievement standards."""
    sheets = xlsx_sheets(root() / "acara-v9" / "curriculum-workbook.xlsx")
    by: dict[tuple[str, str, str], list[str]] = {}
    for r in sheets[0][1:]:  # Learning Area, Subject, Level, Level Description, ..., J Content Description, K Elaboration
        k = (r.get("A", ""), r.get("B", ""), r.get("C", ""))
        got = by.setdefault(k, [])
        for col, mark in (("D", ""), ("J", ""), ("K", "- ")):
            if r.get(col):
                got.append(mark + html_text(r[col]))
    pieces = []
    for (area, subject, level), lines in by.items():
        lines = list(dict.fromkeys(lines))
        if lines:
            head = ": ".join(dict.fromkeys(x for x in (area, subject, level) if x))
            pieces.append(f"== {head} ==\n\n" + "\n\n".join(lines))
    standards: dict[tuple[str, str], list[str]] = {}
    for r in sheets[1][1:] if len(sheets) > 1 else []:  # Learning Area, Subject, Pathway, Sequence, Level, Standard
        if r.get("F"):
            standards.setdefault((r.get("A", ""), r.get("B", "")), []).append(
                "\n\n".join(x for x in (r.get("E", ""), html_text(r["F"])) if x))
    for (area, subject), lines in standards.items():
        head = ": ".join(dict.fromkeys(x for x in (area, subject, "Achievement standards") if x))
        pieces.append(f"== {head} ==\n\n" + "\n\n".join(lines))
    return pieces


def acara_books() -> Iterator[BulkBook]:
    if not is_in(SOURCES["kno-acara"]["row"]):
        return
    yield from volumes("kno-acara", "", "Australian Curriculum v9", (scrub(p) for p in acara_pieces()),
                       origin=SOURCES["kno-acara"]["url"], published=2022)  # fmt: skip


# ------------------------------------------------------------------------------------------------ the ARC Corpus

_ARC_BAD = re.compile(r"-[LR][SRC]B-|\w- \w|https?://|www\.|\bpp?\. ?\d|\bFig(?:ure|\.)? ?\d|\bet al\b|\(\d{4}[a-z]?\)|\|")


def arc_sentence_ok(s: str) -> bool:
    """A whole sentence: it opens with a capital or a digit and closes with a stop, runs 6 to 60 words, is mostly
    letters, and carries none of the marks of a cut line, a citation or a web address."""
    if not s or not (s[0].isupper() or s[0].isdigit()) or s[-1] not in ".?!":
        return False
    n = s.count(" ") + 1
    if not 6 <= n <= 60 or _ARC_BAD.search(s):
        return False
    letters = sum(ch.isalpha() or ch == " " for ch in s)
    return letters >= 0.85 * len(s)


def arc_sentences(path: Path) -> Iterator[tuple[str, int]]:
    """(sentence, 0) for each whole sentence not seen before, ("", 1) for one that shares a run with a test."""
    e = evals()
    seen: set[int] = set()
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            s = " ".join(line.split())
            if not arc_sentence_ok(s):
                continue
            h = hash(s.lower())
            if h in seen:
                continue
            seen.add(h)
            yield ("", 1) if e.hit(s) else (s, 0)


def arc_books() -> Iterator[BulkBook]:
    if not is_in(SOURCES["kno-arc-corpus"]["row"]):
        return

    def pieces() -> Iterator[tuple[str, int]]:
        cur: list[str] = []
        size = dropped = 0
        for s, left_out in arc_sentences(root() / "arc-corpus" / "ARC_Corpus.txt"):
            dropped += left_out
            if not s:
                continue
            cur.append(s)
            size += len(s) + 1
            if size >= GROUP_CHARS:
                yield "\n".join(cur), dropped
                cur, size, dropped = [], 0, 0
        if cur:
            yield "\n".join(cur), dropped

    yield from volumes("kno-arc-corpus", "", "ARC Corpus", pieces(), origin=SOURCES["kno-arc-corpus"]["url"], published=2018)


# ------------------------------------------------------------------------------------------------ the adapters


def books_for(key: str) -> Iterator[BulkBook]:
    if key in WIKIS:
        return wiki_books(key)
    if key in ("kno-openstax", "kno-openstax-nc"):
        return openstax_books(key)
    return {"kno-stackexchange": stackexchange_books, "kno-generics": generics_books, "kno-acara": acara_books,
            "kno-arc-corpus": arc_books}[key]()  # fmt: skip


class PlainKnowledge:
    unsigned = False

    def __init__(self, key: str):
        self.key, self.prefix, self.name = key, SOURCES[key]["prefix"], SOURCES[key]["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        seen = 0
        for i, b in enumerate(books_for(self.key)):
            if i < offset:
                continue
            yield b
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in SOURCES:
    register_bulk(PlainKnowledge(_key))
del _key


# ------------------------------------------------------------------------------------------------ the list

#: the register's sources the shelf reads, in list order: this adapter's keys and Simple English Wikipedia
SHELF = ["wikipedia-simple", *SOURCES]


def write_list(log=print) -> int:
    """lists/70m-plain-knowledge-v1.csv from the register: one row a book, `local:<book id>`, with its source and
    rights, so the list says by itself which rows are lab-only. Written only when the register holds books."""
    import csv

    from nothingup.corpus import manifest

    rows = sorted((b for b in manifest.all_books() if b.source in SHELF), key=lambda b: (SHELF.index(b.source), b.id))
    if not rows:
        log("the register holds no plain-knowledge books yet: nothing written")
        return 0
    path = paths.resolve(LIST)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text", "source", "rights"])
        for b in rows:
            rights = b.rights or (SOURCES[b.source]["rights"] if b.source in SOURCES else "")
            w.writerow([b.title, b.author, b.language or "en", "Germanic", f"local:{b.id}", b.source, rights])
    chars = sum(b.chars or 0 for b in rows)
    log(f"{LIST}: {len(rows)} books, {chars / 1e9:.2f}B characters")
    return len(rows)


def count(keys: Iterable[str], log=print) -> dict[str, dict]:
    """Each source's books, characters and units left out for the tests; reads the raw copies, writes nothing."""
    out = {}
    for key in keys:
        n = chars = pieces = dropped = 0
        for b in books_for(key):
            n += 1
            chars += len(b.text)
            pieces += b.extra["pieces"]
            dropped += b.extra["left_out_for_evals"]
        out[key] = {"books": n, "chars": chars, "pieces": pieces, "left_out_for_evals": dropped}
        log(f"{key}: {n} books, {chars:,} chars, ~{int(chars * 0.25):,} tokens, {pieces:,} pieces, "
            f"{dropped:,} left out for the tests" + ("" if n else " (held in the raw manifest, or not on the drive)"))  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="plain-level knowledge: a dry count, or the 70m's list from the register")
    ap.add_argument("what", choices=["count", "list"])
    ap.add_argument("--source", default="")
    a = ap.parse_args(argv)
    if a.what == "list":
        write_list()
        return 0
    count([a.source] if a.source else SOURCES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
