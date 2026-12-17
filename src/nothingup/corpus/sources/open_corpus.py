"""The open corpora the 200m reads beside the library (19 November 2026; Justin: "get all the new library corpus we
need", for a 200m that "must achieve reasoning", calls tools and is "decent to chat to").

The library holds knowledge and voice, not procedure (ships/plans/reasoning-research-2026-11-19.md §5): no code, no
worked maths, no chat, no tool traces. These six fill those gaps. Each is a bulk source (`thorp gather <key> --set
modern --limit N`), so its books pass the same intake gate, land in the same register, and are bound by the same
digest as every other book; its licence is its register `rights` (corpus_digest.RIGHTS_BY_SOURCE).

    key                       what                                   licence (the dataset card's)        download
    fineweb-edu               educational web pages, scored 3+       ODC-By 1.0                          28.5 GB (10BT sample)
    finemath                  maths pages, FineMath score 4+         ODC-By 1.0                          18.4 GB
    openmathreasoning         worked solutions (DeepSeek-R1, QwQ):   CC BY 4.0                           49.5 GB (read: cot
                              the write-up after the thinking,                                            shards, a slice)
                              kept when short
    tinygsm                   grade-school problems as Python        MIT; written by GPT-3.5-turbo,      3.75 GB
                              programs (the TinyGSM 125M's data)     so OpenAI's terms are a question
    smol-smoltalk             short chats for small models           Apache-2.0                          0.97 GB
    hermes-function-calling   function-calling conversations         Apache-2.0                          38 MB (two files)

Rows are rendered in the house's marks (thorp/marks.py) where they are turns: a chat is `<question>…<answer>…<end>`
an exchange, a worked solution `<question>problem<think>steps<answer>answer<end>`, a function-calling conversation
keeps its `<tools>` declaration and its calls in the standard's JSON. Plain pages (FineWeb-Edu, FineMath) and
TinyGSM's programs stay plain text. Rows are joined into volumes of about TARGET_CHARS, one document a row
(`<eos>`/`<bos>` between), so a volume is a book the register can hash.

Nothing is fetched until `thorp gather` is run, and every download here is over the 5 GB line except the last
three: Justin's yes comes first (S5 proposal filed 19 November).
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable, Iterator

from nothingup.corpus import marks
from nothingup.corpus.sources.bulk import BulkBook, hf_download, hf_files, register_bulk, safe_id

TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
SHORT_SOLUTION = 2_500  # characters: a worked solution longer than this is a long trace, which a small student
#                         learns worse from (the learnability gap, arXiv 2502.12143)


def text_row(r: dict) -> str | None:
    t = (r.get("text") or "").strip()
    return t or None


def omr_row(r: dict) -> str | None:
    """The written-up solution after the teacher's thinking: R1's thinking runs to a median of ~20,000 characters (2 in a
    thousand under SHORT_SOLUTION, measured 19 November), the solution it writes after `</think>` to ~2,000."""
    raw = r.get("generated_solution") or ""
    sol = (raw.split("</think>", 1)[1] if "</think>" in raw else raw).strip()
    q, a = (r.get("problem") or "").strip(), (r.get("expected_answer") or "").strip()
    if not (q and sol and a) or len(sol) > SHORT_SOLUTION:
        return None
    return f"{marks.QUESTION_OPEN}{q}{marks.THINK_OPEN}{sol}{marks.ANSWER_OPEN}{a}{marks.END}"


def tinygsm_row(r: dict) -> str | None:
    q, code = (r.get("question") or "").strip(), (r.get("code") or "").strip()
    return f"{q}\n\n```python\n{code}\n```" if q and code else None


def chat_row(r: dict) -> str | None:
    """A chat as marked exchanges: each user turn and the reply that follows it; a system turn is left out."""
    msgs = [m for m in (r.get("messages") or []) if m.get("role") in ("user", "assistant")]
    out, i = [], 0
    while i + 1 < len(msgs):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            u_txt = str(msgs[i].get("content") or "").strip()
            a_txt = str(msgs[i + 1].get("content") or "").strip()
            if u_txt and a_txt:
                out.append(f"{marks.QUESTION_OPEN}{u_txt}{marks.ANSWER_OPEN}{a_txt}{marks.END}")
            i += 2
        else:
            i += 1
    return "\n".join(out) or None


_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TOOLS = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)


def _obj(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(raw)  # Hermes writes some calls as Python dicts; literal_eval runs no code
        except (ValueError, SyntaxError):
            return None


def hermes_row(r: dict) -> str | None:
    """A Hermes conversation in the house frame: its declarations, then each human turn, the calls (re-written in the
    standard's compact JSON), the tool's responses, and the reply."""
    conv = r.get("conversations") or []
    head = ""
    sys_turn = next((str(c.get("value") or "") for c in conv if c.get("from") == "system"), "")
    # the row's own `tools`, else the last non-empty <tools> block (the prompt names the tags once, empty, first)
    decl = _obj(r["tools"]) if isinstance(r.get("tools"), str) and r["tools"].strip() else None
    for body in reversed(_TOOLS.findall(sys_turn)):
        if decl is None and body.strip():
            decl = _obj(body)
    if isinstance(decl, list):
        fns = [d.get("function", d) for d in decl if isinstance(d, dict)]
        head = marks.tools_block(fns) + "\n"
    parts: list[str] = []
    for c in conv:
        who, v = c.get("from"), (c.get("value") or "").strip()
        if who == "human":
            if parts and not parts[-1].endswith(marks.END):
                parts.append(marks.END)
            parts.append(f"{marks.QUESTION_OPEN}{v}")
        elif who == "gpt":
            calls = [_obj(b) for b in _BLOCK.findall(v)]
            calls = [x for x in calls if isinstance(x, dict) and x.get("name")]
            if calls:
                for x in calls:
                    args = x.get("arguments")
                    if isinstance(args, str):
                        args = _obj(args)
                    if not isinstance(args, dict):
                        args = {}
                    parts.append(marks.tool_call(x["name"], args))
            else:
                parts.append(f"{marks.ANSWER_OPEN}{v}{marks.END}")
        elif who == "tool":
            body = re.sub(r"</?tool_response>", "", v).strip()
            parts.append(marks.tool_response(body))
    if parts and not parts[-1].endswith(marks.END):
        parts.append(marks.END)  # a single-turn row ends on its calls, as the record's call-then-end lessons do
    text = "".join(parts)
    return head + text if marks.QUESTION_OPEN in text else None


SOURCES: list[dict] = [
    {"key": "fineweb-edu", "repo": "HuggingFaceFW/fineweb-edu", "files": "sample/10BT/*.parquet", "columns": ["text"],
     "row": text_row, "name": "FineWeb-Edu", "authors": "Hugging Face (FineWeb-Edu); the pages' own authors"},
    # The full English web sets (17 December 2026, the English-only acquisition list): the 10BT sample above
    # was only the pilot; these two read every parquet shard of the same ODC-By repositories.
    {"key": "fineweb-full", "repo": "HuggingFaceFW/fineweb", "files": "data/*/*.parquet", "columns": ["text"],
     "row": text_row, "name": "FineWeb (full)", "authors": "Hugging Face (FineWeb); the pages' own authors"},
    {"key": "fineweb-edu-full", "repo": "HuggingFaceFW/fineweb-edu", "files": "data/*/*.parquet",
     "columns": ["text"], "row": text_row, "name": "FineWeb-Edu (full)",
     "authors": "Hugging Face (FineWeb-Edu); the pages' own authors"},
    {"key": "finemath", "repo": "HuggingFaceTB/finemath", "files": "finemath-4plus/*.parquet", "columns": ["text"],
     "row": text_row, "name": "FineMath 4+", "authors": "Hugging Face (FineMath); the pages' own authors"},
    # FineMath's score-3 pages (28 November, Justin: "Yes, fetch it", to fetching FineMath 3+ for the 300m's
    # Mathematics room): the 3+ files hold the 4+ pages too, which `finemath` already shelves, so only score 3 is read
    {"key": "finemath-3", "repo": "HuggingFaceTB/finemath", "files": "finemath-3plus/*.parquet",
     "columns": ["text", "int_score"], "row": lambda r: text_row(r) if r.get("int_score") == 3 else None,
     "name": "FineMath 3", "authors": "Hugging Face (FineMath); the pages' own authors"},
    {"key": "openmathreasoning", "repo": "nvidia/OpenMathReasoning", "files": "data/cot-*.parquet",
     "columns": ["problem", "generated_solution", "expected_answer"], "row": omr_row,
     "name": "OpenMathReasoning (short solutions)", "authors": "NVIDIA (OpenMathReasoning)"},
    {"key": "tinygsm", "repo": "TinyGSM/TinyGSM", "files": "data/*.parquet", "columns": ["question", "code"],
     "row": tinygsm_row, "name": "TinyGSM", "authors": "Liu et al. (TinyGSM)"},
    {"key": "smol-smoltalk", "repo": "HuggingFaceTB/smol-smoltalk", "files": "data/train-*.parquet",
     "columns": ["messages"], "row": chat_row, "name": "smol-smoltalk", "authors": "Hugging Face (SmolTalk)"},
    {"key": "hermes-function-calling", "repo": "NousResearch/hermes-function-calling-v1",
     "files": "func-calling*.json", "columns": None, "row": hermes_row, "name": "Hermes function calling v1",
     "authors": "Nous Research"},
    # the HF Australian harvest (24 November, Justin: "look for more australian datasets on HF"): the web shelves
    # are FineWeb-style crawls of Australian pages (CC BY 4.0, per-row url/date), read only under the modern general
    # shelf's opt-in; the legal corpus is the courts and the state legislation (open public record, per-source
    # licences at intake)
    {"key": "australian-web-1b", "repo": "JoeyLLM/australian-dataset-1b", "files": "*.parquet", "columns": ["text"],
     "row": text_row, "name": "Australian web text (1B)", "authors": "JoeyLLM; the pages' own authors",
     "pages": ["url", "date", "dump"], "unsigned": True},
    {"key": "australian-web-5b", "repo": "JoeyLLM/australian-dataset-5b", "files": "*.parquet", "columns": ["text"],
     "row": text_row, "name": "Australian web text (5B)", "authors": "JoeyLLM; the pages' own authors",
     "pages": ["url", "date", "dump"], "unsigned": True},
    {"key": "open-australian-legal", "repo": "isaacus/open-australian-legal-corpus", "files": "corpus.jsonl",
     "columns": ["text"], "row": text_row, "name": "Open Australian Legal Corpus",
     "authors": "the courts and the parliaments (OALC)", "unsigned": True},
]  # fmt: skip


def rows(src: dict) -> Iterator[dict]:
    for f in hf_files(src["repo"], src["files"]):
        p = hf_download(src["repo"], f)
        if f.endswith((".json", ".jsonl")):
            if f.endswith(".jsonl"):
                with p.open(encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.strip():
                            try:
                                yield json.loads(line)
                            except json.JSONDecodeError:
                                continue
                continue
            yield from json.loads(p.read_text(encoding="utf-8"))
            continue
        import pyarrow.parquet as pq

        base_cols = list(src["columns"] or [])
        cols = base_cols + [c for c in src.get("pages") or [] if c not in base_cols]
        for batch in pq.ParquetFile(p).iter_batches(batch_size=4096, columns=cols or None):
            yield from batch.to_pylist()


def volumes(src: dict, docs: Iterator[dict], row: Callable[[dict], str | None], *, limit: int | None = None,
            offset: int = 0) -> Iterator[BulkBook]:  # fmt: skip
    buf: list[str] = []
    size = n = seen = 0

    def vol() -> BulkBook:
        return BulkBook(ident=safe_id(f"{n:05d}"), title=f"{src['name']} · volume {n}", authors=src["authors"],
                        language="en", published=2026, origin=f"https://huggingface.co/datasets/{src['repo']}",
                        text=SEP.join(buf) + "\n", extra={"rows": len(buf), "chars": size})  # fmt: skip

    for r in docs:
        t = row(r)
        if not t:
            continue
        buf.append(t)
        size += len(t) + len(SEP)
        if size < TARGET_CHARS:
            continue
        n += 1
        if n > offset:
            yield vol()
            seen += 1
            if limit is not None and seen >= limit:
                return
        buf, size = [], 0
    if buf:
        n += 1
        if n > offset:
            yield vol()


def page_index(src: dict, docs: Iterator[dict], row: Callable[[dict], str | None]) -> Iterator[tuple[int, str, list]]:
    """Each volume `volumes` makes, as (its number, the sha1 of its text, its pages), the page fields kept that
    `volumes` drops (26 November, Justin: "re-gather joeyllm with urls and dates"): a page is [its offset in the
    volume's text, its chars, and the source's `pages` columns (url, date, dump)]. The same rows in the same order
    as `volumes`, so a volume's sha1 here is its sha1 in the register, and the index can be checked against it."""
    import hashlib

    fields = list(src.get("pages") or [])
    buf: list[str] = []
    meta: list[list] = []
    size = n = 0

    def done():
        text = SEP.join(buf) + "\n"
        at, pages = 0, []
        for t, m in zip(buf, meta, strict=True):
            pages.append([at, len(t), *m])
            at += len(t) + len(SEP)
        return n, hashlib.sha1(text.encode("utf-8")).hexdigest(), pages

    for r in docs:
        t = row(r)
        if not t:
            continue
        buf.append(t)
        meta.append([None if r.get(f) is None else str(r.get(f)) for f in fields])
        size += len(t) + len(SEP)
        if size < TARGET_CHARS:
            continue
        n += 1
        yield done()
        buf, meta, size = [], [], 0
    if buf:
        n += 1
        yield done()


PAGE_FIELDS = ("at", "chars")  # then the source's `pages` columns, in order


def pages_path(source: str, book_id: str):
    """Where a volume's page index is kept: beside its text, as <id>.pages.json."""
    from nothingup.kernel import paths

    return paths.texts_dir(source) / f"{book_id}.pages.json"


_SUMMARY = re.compile(r'"count":\s*(\d+),\s*"crawled":\s*(null|\["([^"]*)",\s*"([^"]*)"\])')


def summaries_path(source: str):
    """Every volume's page count and crawl dates for a source, in one file: {id: [count, first, last]}."""
    from nothingup.kernel import paths

    return paths.texts_dir(source) / "pages-summary.json"


_SUMMARIES: dict[str, tuple[float, dict]] = {}


def _summaries(source: str) -> dict:
    p = summaries_path(source)
    if not p.exists():
        return {}
    mtime = p.stat().st_mtime
    got = _SUMMARIES.get(source)
    if got is None or got[0] != mtime:
        got = (mtime, json.loads(p.read_text(encoding="utf-8")))
        _SUMMARIES[source] = got
    return got[1]


def write_summaries(source: str) -> int:
    """Gather every volume's summary from the head of its index into the source's one summary file."""
    from nothingup.kernel import paths

    out = {}
    for f in sorted(paths.texts_dir(source).glob("*.pages.json")):
        bid = f.name.removesuffix(".pages.json")
        with f.open(encoding="utf-8") as fh:
            m = _SUMMARY.search(fh.read(2048))
        if m:
            out[bid] = [int(m.group(1)), m.group(3), m.group(4)]
    summaries_path(source).write_text(json.dumps(out), encoding="utf-8")
    return len(out)


def pages_summary(source: str, book_id: str) -> dict | None:
    """A volume's page count and crawl dates: from the source's summary file, else the head of its own index (the
    pages are never parsed)."""
    row = _summaries(source).get(book_id)
    if row:
        return {"count": row[0], "crawled": [row[1], row[2]] if row[1] else None}
    p = pages_path(source, book_id)
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        m = _SUMMARY.search(f.read(2048))
    if not m:
        return None
    return {"count": int(m.group(1)), "crawled": [m.group(3), m.group(4)] if m.group(3) else None}


def pages_of(source: str, book_id: str) -> dict | None:
    """A volume's page index, or None: {"fields": [...], "pages": [[at, chars, url, date, dump], ...]}."""
    p = pages_path(source, book_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def credited(source: str, book_id: str, text: str) -> str:
    """A volume as a reader sees it: each page opened by its address and the day Common Crawl fetched it, the
    <eos>/<bos> marks between pages taken out (26 November: CC BY 4.0 asks each page be credited). Only for reading:
    the voyages read the text as it is. A volume with no index is returned as it is."""
    idx = pages_of(source, book_id)
    if not idx:
        return text
    f = {name: i for i, name in enumerate(idx["fields"])}
    out = []
    for pg in idx["pages"]:
        body = text[pg[f["at"]]: pg[f["at"]] + pg[f["chars"]]]
        head = _head(pg, f)
        out.append(f"[{head}]\n\n{body}" if head else body)
    return "\n\n\n".join(out) + "\n"


def _head(pg: list, f: dict) -> str:
    url, date = pg[f["url"]] if "url" in f else None, pg[f["date"]] if "date" in f else None
    return " · ".join(x for x in (url, f"crawled {date[:10]}" if date else None) if x)


def shown_starts(idx: dict) -> list[int]:
    """Where each page starts in the text `credited` shows (its heading's first character), from the index alone:
    a page opens in the reader at itself."""
    f = {name: i for i, name in enumerate(idx["fields"])}
    starts, at = [], 0
    for pg in idx["pages"]:
        starts.append(at)
        head = _head(pg, f)
        at += (len(head) + 4 if head else 0) + pg[f["chars"]] + 3  # "[head]\n\n" + body + the "\n\n\n" between
    return starts


class OpenCorpus:
    def __init__(self, src: dict):
        self.src = src
        self.key = src["key"]
        self.prefix = f"{src['key']}-"
        self.name = src["name"]
        self.unsigned = bool(src.get("unsigned", False))

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        if limit is not None and limit <= 0:
            return
        yield from volumes(self.src, rows(self.src), self.src["row"], limit=limit, offset=offset)


for _s in SOURCES:
    register_bulk(OpenCorpus(_s))
