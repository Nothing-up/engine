"""Stack-Edu's Python and JavaScript, permissive files only (20 November 2026; Justin: "Yes, permissive only").

The library had no code corpus: its Python was TinyGSM's functions and the code blocks in smol-smoltalk's chats, and
its JavaScript was the `js` calls in our own reasoning traces, nearly all straight-line arithmetic (the TinyGSM
carrier skips loops, branches, strings and lists). Stack-Edu (HuggingFaceTB/stack-edu, SmolLM2's code data, arXiv
2502.02737) is StarCoder2's code kept where a classifier scored it as teaching code: Python 21.8B tokens in 25.3M
files, JavaScript 11.1B in 13.3M (the SmolLM2 tokeniser). It is the same family as FineWeb-Edu and FineMath.

    key                    config        IDs on the Hub      the files
    stack-edu-python       Python        5 shards, ~500 MB   Software Heritage's bucket, one gzipped file a blob
    stack-edu-javascript   JavaScript    3 shards, ~430 MB   the same

How a file comes in:
- The Hub holds only each file's Software Heritage ID, its repository, path, licences and score. The text is fetched
  from `https://softwareheritage.s3.amazonaws.com/content/<blob_id>`: anonymous HTTPS, gzipped (measured 20 November:
  no credentials, no requester-pays).
- Only `license_type == "permissive"` is read: a file whose licence was detected as a permissive one (MIT, Apache,
  BSD and their kin). A `no_license` file has no stated rights at all and is never fetched. In the first hundred
  JavaScript rows, 16 were permissive.
- A file over MAX_BYTES (a bundle or a generated table, not teaching code) is skipped, as is one that will not decode.
- Each file is written with a one-line header in its own language's comment: its repository and path and the
  licences detected in it, so every file in a volume carries its own provenance.

The dataset card states no licence of its own and refers to The Stack v2's: the per-file licences are the rights,
and the register's `rights` says so (`permissive-per-file`, corpus_digest.RIGHTS_BY_SOURCE).

    uv run thorp gather stack-edu-javascript --set modern --limit 2
"""

from __future__ import annotations

import functools
import gzip
import os
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from nothingup.corpus.sources.bulk import BulkBook, hf_download, hf_files, register_bulk, safe_id

REPO = "HuggingFaceTB/stack-edu"
SWH = "https://softwareheritage.s3.amazonaws.com/content/"
TARGET_CHARS = 4_000_000  # a volume, as the open corpora's (open_corpus.py)
SEP = "\n<eos>\n<bos>\n"
MAX_BYTES = 100_000  # a file longer than this is a bundle or generated data, not teaching code
WORKERS = int(os.environ.get("NOTHINGUP_STACK_EDU_WORKERS") or 16)  # files fetched at once from Software Heritage
BATCH = 256  # permissive rows fetched as one batch, in the parquet's order
COLUMNS = ["blob_id", "repo_name", "path", "src_encoding", "length_bytes", "detected_licenses", "license_type"]

SOURCES: list[dict] = [
    {"key": "stack-edu-python", "config": "Python", "name": "Stack-Edu · Python", "comment": "#"},
    {"key": "stack-edu-javascript", "config": "JavaScript", "name": "Stack-Edu · JavaScript", "comment": "//"},
    {"key": "stack-edu-c", "config": "C", "name": "Stack-Edu · C", "comment": "//"},
    {"key": "stack-edu-cpp", "config": "Cpp", "name": "Stack-Edu · C++", "comment": "//"},
    {"key": "stack-edu-rust", "config": "Rust", "name": "Stack-Edu · Rust", "comment": "//"},
    {"key": "stack-edu-shell", "config": "Shell", "name": "Stack-Edu · Shell", "comment": "#"},
    {"key": "stack-edu-sql", "config": "SQL", "name": "Stack-Edu · SQL", "comment": "--"},
]
AUTHORS = "Hugging Face (Stack-Edu); each file's own authors, named by its repository"


def permissive(r: dict) -> bool:
    """A file is read only when its licence was detected as a permissive one and it is short enough to be code."""
    try:
        length = int(float(r.get("length_bytes") or 0))
    except (TypeError, ValueError):
        return False
    return r.get("license_type") == "permissive" and 0 < length <= MAX_BYTES


def fetch(blob_id: str, *, timeout: float = 30.0, client=None) -> bytes | None:
    """One file from Software Heritage, ungzipped, with retries on transient errors; None when absent."""
    import time

    url = SWH + blob_id
    for attempt in range(3):
        try:
            if client is not None:
                resp = client.get(url, timeout=timeout)
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return gzip.decompress(resp.content)
            with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310  (a fixed https host)
                return gzip.decompress(resp.read())
        except Exception:  # noqa: BLE001
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
                continue
            return None
    return None


def render(r: dict, raw: bytes, comment: str) -> str | None:
    """The file with its provenance on its first line: `// owner/repo/path · MIT`."""
    try:
        code = raw.decode(r.get("src_encoding") or "utf-8")
    except (LookupError, UnicodeDecodeError):
        return None
    code = code.strip("\n")
    if not code.strip():
        return None
    licences = ", ".join(r.get("detected_licenses") or []) or "permissive"
    repo_name = r.get("repo_name") or ""
    rel_path = r.get("path") or ""
    sep = "" if (not repo_name or not rel_path or rel_path.startswith("/")) else "/"
    return f"{comment} {repo_name}{sep}{rel_path} · {licences}\n{code}"


def rows(src: dict) -> Iterator[dict]:
    import pyarrow.parquet as pq

    for f in hf_files(REPO, f"{src['config']}/*.parquet"):
        p = hf_download(REPO, f)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=4096, columns=COLUMNS):
            yield from batch.to_pylist()


NGRAM = 13  # the decontamination run, as open_maths.NGRAM
DROPPED = {"evals": 0}  # files left out for sharing a run with HumanEval, this process


@functools.cache
def decontaminator():
    """HumanEval's 164 prompts and canonical solutions as 13-word runs (8 December 2026: HumanEval's problems are
    copied across GitHub, so Stack-Edu can carry them; a file sharing a run with one is left out)."""
    import pyarrow.parquet as pq

    from nothingup.corpus.dedup import NGramDecontaminator

    d = NGramDecontaminator(n=NGRAM)
    t = pq.read_table(hf_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"))
    d.add_benchmark("humaneval", (f"{p}\n{s}" for p, s in zip(t["prompt"].to_pylist(), t["canonical_solution"].to_pylist(), strict=True)))
    return d


def clean(text: str, *, decon=None) -> bool:
    """Whether a file shares no 13-word run with HumanEval."""
    return not (decon or decontaminator()).check(text)


def files(src: dict, docs: Iterator[dict], *, fetch_one=None, decon=None) -> Iterator[str]:
    """Permissive files that share no run with HumanEval, fetched with one pooled HTTP client & ThreadPoolExecutor."""
    import httpx

    batch: list[dict] = []
    # Only load Python HumanEval benchmark when gathering Python (or when explicitly supplied)
    active_decon = decon if decon is not None else (decontaminator() if src.get("config") == "Python" else None)

    with httpx.Client(
        limits=httpx.Limits(max_connections=WORKERS * 2, max_keepalive_connections=WORKERS),
        follow_redirects=True,
    ) as client, ThreadPoolExecutor(WORKERS) as pool:
        fetcher = fetch_one if fetch_one is not None else (lambda bid: fetch(bid, client=client))

        def drain() -> Iterator[str]:
            for r, raw in zip(batch, pool.map(lambda x: fetcher(x["blob_id"]), batch), strict=False):
                t = render(r, raw, src["comment"]) if raw is not None else None
                if t and active_decon is not None and not clean(t, decon=active_decon):
                    DROPPED["evals"] += 1
                    continue
                if t:
                    yield t

        for r in docs:
            if not permissive(r):
                continue
            batch.append(r)
            if len(batch) >= BATCH:
                yield from drain()
                batch = []
        if batch:
            yield from drain()


def volumes(src: dict, texts: Iterator[str], *, limit: int | None = None, offset: int = 0) -> Iterator[BulkBook]:
    if limit is not None and limit <= 0:
        return
    buf: list[str] = []
    size = n = seen = 0
    left_out = DROPPED["evals"]  # the files left out for HumanEval while this volume was filled

    def vol() -> BulkBook:
        return BulkBook(ident=safe_id(f"{n:05d}"), title=f"{src['name']} · volume {n}", authors=AUTHORS,
                        language="en", published=2026, origin=f"https://huggingface.co/datasets/{REPO}",
                        text=SEP.join(buf) + "\n", extra={"files": len(buf), "chars": size,
                                                          "left_out_for_evals": DROPPED["evals"] - left_out})  # fmt: skip

    for t in texts:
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
        buf, size, left_out = [], 0, DROPPED["evals"]
    if buf and (limit is None or seen < limit):
        n += 1
        if n > offset:
            yield vol()


class StackEdu:
    unsigned = False

    def __init__(self, src: dict):
        self.src = src
        self.key = src["key"]
        self.prefix = f"{src['key']}-"
        self.name = src["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, use_cache: bool = True, **_):
        if use_cache:
            import json

            from nothingup.kernel import paths

            try:
                cached = paths.data_dir() / "sources" / "verticals" / "core" / "stack_edu_systems" / f"{self.key}.jsonl"
                if cached.exists() and cached.stat().st_size > 0:
                    seen = 0
                    with cached.open(encoding="utf-8") as fh:
                        for idx, line in enumerate(fh, 1):
                            if idx <= offset:
                                continue
                            rec = json.loads(line)
                            yield BulkBook(
                                ident=rec["ident"],
                                title=rec["title"],
                                authors=rec["authors"],
                                language="en",
                                published=2026,
                                origin=rec["origin"],
                                text=rec["text"],
                                extra=rec.get("extra") or {},
                            )
                            seen += 1
                            if limit is not None and seen >= limit:
                                return
                    if seen > 0:
                        return
            except OSError:
                pass
        yield from volumes(self.src, files(self.src, rows(self.src)), limit=limit, offset=offset)


for _s in SOURCES:
    register_bulk(StackEdu(_s))
