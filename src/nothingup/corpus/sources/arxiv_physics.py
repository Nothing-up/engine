"""arXiv's openly licensed physics and astronomy: count, sample and measure (12 December 2026).

The physics and astronomy audit of 11 December found the textbook layer thin (OpenStax's five books, about 4.5M
tokens). Justin: "Yes, gather them", then, on the licence count of the harvested metadata, "Yes, fetch sample".

The papers are the physics set's records in arXiv's OAI-PMH metadata (data/sources/arxiv-physics-meta, CC0,
harvested by `backend/scripts/tool_corpus_inventory.py arxiv-harvest --set physics`) whose primary archive is one of
PHYSICS below and whose own licence lets Nothing Up read them. The licence families and the reading of the LaTeX are
thorp/corpus/sources/arxiv_maths.py's, unchanged: CC BY, CC BY-SA and CC0 are open; CC BY-NC-SA is lab use only;
arXiv's own licence and every no-derivatives licence are never read. math-ph stays with arxiv_maths, which already
claims it.

On 12 December the harvest held 1.57 million physics papers, 244,825 of them open (15.6%), of which 52,478 are
astro-ph. All of them is far over the house's 5 GB one-download cap and about 8.5 days at arXiv's asked pace, so the
first step is a measured sample: `sample` draws papers from each archive in proportion to its open papers (a floor
of a few from each), `fetch-sample` downloads their e-prints (one request every three seconds) into
data/sources/arxiv-physics-open/eprints, and `measure` reads them back: bytes an e-print, how many are PDF only, and
characters of LaTeX an e-print yields.

The 208-paper sample (12 December): e-prints average 3.75 MB (median 1.6 MB), 87% carry TeX, about 63,000
characters a paper over all, roughly 58% of it prose; all open physics would be about 900 GB down and 15B characters
of text. Justin, on that table: "All physics". So `fetch` takes every open paper, astro-ph first and then each
archive in turn, past the house's 5 GB cap on his word. The download cannot shrink (arXiv sends the figures and the
TeX in one file), but the drive keeps only the TeX: each e-print is read as it lands and stored as its .tex files
alone (<id>.tex.json.gz), or as an empty <id>.none when it carries no TeX (a PDF-only paper), so the whole set
needs about 15 GB of disk. A rerun carries on where the last stopped.

The books: one key a licence family (physics-arxiv-cc-by, -cc-by-sa, -cc0; the CC BY-NC-SA papers were not
chosen), each archive's papers packed in id order into volumes of about 4M characters. An archive's volumes are
offered to `thorp gather` only once every open paper in it is on the drive, so a volume's text never changes after
it is admitted. Each paper is checked against the knowledge tests' questions before it is packed (plain_knowledge's
8-word runs: ARC, SciQ, OpenBookQA, MMLU, GPQA Diamond and the rest) and left out on a hit.

    python -m nothingup.corpus.sources.arxiv_physics count                # open papers by archive and family
    python -m nothingup.corpus.sources.arxiv_physics fetch-sample [--n 200]
    python -m nothingup.corpus.sources.arxiv_physics measure
    python -m nothingup.corpus.sources.arxiv_physics fetch                # every open paper, astro-ph first (weeks)
    python -m nothingup.corpus.sources.arxiv_physics progress             # held, PDF only, still to fetch, by archive
    uv run thorp gather physics-arxiv-cc-by --set modern              # the archives whose papers are all held
"""

from __future__ import annotations

import functools
import gzip
import json
import random
import re
import statistics
import tarfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from nothingup.corpus.sources import arxiv_maths as am
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-12"
SEED = 20261212
#: primary archives read as physics (math-ph is arxiv_maths')
PHYSICS = ("astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th", "nlin", "nucl-ex", "nucl-th",
           "physics", "quant-ph")
OPEN = ("cc-by", "cc-by-sa", "cc0")
FLOOR = 4  # papers drawn from every archive, however few its open papers
FIRST = "astro-ph"  # fetched first: the gap the audit found
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
RETRIES = 4
#: arXiv asks for at least three seconds between requests. The wait is paced between request *starts*, not completions,
#: so one paper's transfer overlaps the wait for the next; 3.5 s keeps a margin under the asked pace (17 a minute).
SPACING_S = 3.5
#: requests in flight: enough that a ~3.5 s transfer hides inside the wait, so the asked pace is actually filled
WORKERS = 3
#: arxiv_maths' family keys, read here by their licence alone
FAMILY = {"maths-arxiv-cc-by": "cc-by", "maths-arxiv-cc-by-sa": "cc-by-sa", "maths-arxiv-cc0": "cc0",
          "maths-arxiv-cc-by-nc-sa": "cc-by-nc-sa"}


FAMILIES: dict[str, dict] = {
    "physics-arxiv-cc-by": {"family": "cc-by", "prefix": "phys-ccby-", "name": "arXiv physics (CC BY)",
                            "rights": "cc-by", "licence": "CC BY (each paper's own version, named in its opening line)"},
    "physics-arxiv-cc-by-sa": {"family": "cc-by-sa", "prefix": "phys-ccbysa-", "name": "arXiv physics (CC BY-SA)",
                               "rights": "cc-by-sa",
                               "licence": "CC BY-SA (each paper's own version, named in its opening line)"},
    "physics-arxiv-cc0": {"family": "cc0", "prefix": "phys-cc0-", "name": "arXiv physics (CC0 and public domain)",
                          "rights": "cc0-1.0", "licence": "CC0 1.0, or the author's public-domain dedication"},
}
for _f in FAMILIES.values():
    _f.update(authors="arXiv authors (each paper's own, in its opening line)", publisher="arXiv (Cornell University)")
del _f


def meta_dir() -> Path:
    return paths.data_dir() / "sources" / "arxiv-physics-meta"


def eprint_dir() -> Path:
    return paths.data_dir() / "sources" / "arxiv-physics-open" / "eprints"


def sample_path() -> Path:
    return paths.data_dir() / "sources" / "arxiv-physics-open" / "sample.json"


def eprint_path(arxiv_id: str) -> Path:
    """The whole e-print as downloaded: the sample's form, before the full fetch kept TeX alone."""
    return eprint_dir() / (arxiv_id.replace("/", "_") + ".bin")


def tex_path(arxiv_id: str) -> Path:
    return eprint_dir() / (arxiv_id.replace("/", "_") + ".tex.json.gz")


def none_path(arxiv_id: str) -> Path:
    return eprint_dir() / (arxiv_id.replace("/", "_") + ".none")


def held(arxiv_id: str) -> bool:
    return tex_path(arxiv_id).exists() or none_path(arxiv_id).exists() or eprint_path(arxiv_id).exists()


def keep_tex(arxiv_id: str, data: bytes) -> int:
    """Store an e-print as its .tex files alone (or an empty marker when it has none); the bytes written."""
    files = am.sources_of(data)
    if not files:
        none_path(arxiv_id).write_bytes(b"")
        return 0
    blob = gzip.compress(json.dumps(files).encode("utf-8"))
    tmp = tex_path(arxiv_id).with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(tex_path(arxiv_id))
    return len(blob)


def tex_files(arxiv_id: str) -> dict[str, str] | None:
    """A held paper's .tex files, from whichever form it is in; None when it has none or is not held."""
    if tex_path(arxiv_id).exists():
        return json.loads(gzip.decompress(tex_path(arxiv_id).read_bytes()))
    if eprint_path(arxiv_id).exists():
        return am.sources_of(eprint_path(arxiv_id).read_bytes())
    return None


def archive_of(categories: str) -> str | None:
    first = (categories or "").split()[:1]
    arch = first[0].split(".")[0] if first else ""
    return arch if arch in PHYSICS else None


def family_of(licence_url: str) -> str | None:
    """cc-by, cc-by-sa, cc0, cc-by-nc-sa, or None (arXiv-only, no-derivatives, anything else)."""
    key = am.family_of(licence_url)
    return FAMILY[key] if key else None


def records() -> list[dict]:
    """The readable primary-physics records, one an id (the last harvested version wins), in id order."""
    by_id: dict[str, dict] = {}
    for p in sorted(meta_dir().glob("part-*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                fam, arch = family_of(r.get("license") or ""), archive_of(r.get("categories") or "")
                if fam and arch:
                    by_id[r["id"]] = {"id": r["id"], "title": r.get("title") or "", "license": r.get("license") or "",
                                      "created": r.get("created") or "", "family": fam, "archive": arch}
                else:
                    by_id.pop(r["id"], None)
    return [by_id[k] for k in sorted(by_id)]


def count() -> dict:
    by: dict[str, Counter] = defaultdict(Counter)
    for r in records():
        by[r["archive"]][r["family"]] += 1
    return {a: dict(c) for a, c in sorted(by.items())}


def draw(rs: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """n open papers, each archive's share in proportion to its open papers, with FLOOR from every archive."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rs:
        if r["family"] in OPEN:
            by[r["archive"]].append(r)
    total = sum(len(v) for v in by.values())
    if not total:
        return []
    rng = random.Random(seed)
    out = []
    for arch in sorted(by):
        k = min(len(by[arch]), max(FLOOR, round(n * len(by[arch]) / total)))
        out += rng.sample(by[arch], k)
    return sorted(out, key=lambda r: r["id"])


def fetch_sample(n: int = 200, log=print) -> dict:
    """Draw the sample (kept in sample.json so a rerun fetches the same papers) and download each e-print not yet on
    the drive, one request every three seconds, stopping before the house's 5 GB cap."""
    import urllib.request

    sp = sample_path()
    if sp.exists():
        picked = json.loads(sp.read_text())
    else:
        picked = [{k: r[k] for k in ("id", "archive", "family", "license", "title", "created")}
                  for r in draw(records(), n)]
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(picked, indent=1))
    eprint_dir().mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p in eprint_dir().glob("*.bin"))
    got = failed = 0
    for r in picked:
        p = eprint_path(r["id"])
        if p.exists():
            continue
        req = urllib.request.Request(f"https://export.arxiv.org/e-print/{r['id']}", headers={"User-Agent": am.UA})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001  (one missing e-print is not the sample's failure)
            failed += 1
            log(f"  failed {r['id']}: {str(e)[:80]}")
            time.sleep(am.INTERVAL_S)
            continue
        if total + len(data) > am.CAP_BYTES:
            log(f"stopped at the 5 GB cap: {total:,} bytes held")
            break
        p.write_bytes(data)
        total += len(data)
        got += 1
        if got % 25 == 0:
            log(f"  {got} fetched, {total / 1e6:.1f} MB")
        time.sleep(am.INTERVAL_S)
    return {"sample": len(picked), "fetched": got, "failed": failed, "bytes": total}


def measure() -> dict:
    """The sample's e-prints read back: bytes, PDF-only share, and characters of LaTeX each yields, by archive."""
    picked = json.loads(sample_path().read_text())
    rows = []
    for r in picked:
        p = eprint_path(r["id"])
        if not p.exists():  # measured from the whole e-print; once kept as TeX alone, its bytes are gone
            continue
        data = p.read_bytes()
        files = am.sources_of(data)
        tex = am.paper_tex(files) if files else None
        rows.append({"archive": r["archive"], "bytes": len(data), "chars": len(tex) if tex else 0})
    if not rows:
        return {"papers": 0}

    def summary(rs: list[dict]) -> dict:
        b, c = [x["bytes"] for x in rs], [x["chars"] for x in rs if x["chars"]]
        return {"papers": len(rs), "mean_bytes": int(statistics.mean(b)), "median_bytes": int(statistics.median(b)),
                "no_tex": sum(1 for x in rs if not x["chars"]),
                "mean_chars": int(statistics.mean(c)) if c else 0,
                "median_chars": int(statistics.median(c)) if c else 0}  # fmt: skip

    by: dict[str, list[dict]] = defaultdict(list)
    for x in rows:
        by[x["archive"]].append(x)
    return {"all": summary(rows), "by_archive": {a: summary(v) for a, v in sorted(by.items())}}


# ------------------------------------------------------------------------------------------------ the full fetch


def fetch_order(rs: list[dict]) -> list[dict]:
    """Open papers, astro-ph first, then each archive in PHYSICS order, each in id order."""
    rank = {a: i for i, a in enumerate([FIRST, *(a for a in PHYSICS if a != FIRST)])}
    return sorted((r for r in rs if r["family"] in OPEN), key=lambda r: (rank[r["archive"]], r["id"]))


class Pacer:
    """Hands out request slots SPACING_S apart, however many threads ask for one.

    arXiv's pace is a rate, not a queue: it is the *starts* that must be three seconds apart, so a thread waits here
    for its slot and then spends its transfer time beside the next thread's wait. The old loop slept three seconds
    after every download, which spent half the day doing nothing.
    """

    def __init__(self, spacing: float) -> None:
        self.spacing = spacing
        self._lock = threading.Lock()
        self._next = time.monotonic()

    def wait(self) -> None:
        with self._lock:
            slot = max(time.monotonic(), self._next)
            self._next = slot + self.spacing
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def fetch(log=print) -> dict:
    """Every open paper not yet on the drive, one request every 3.5 seconds, keeping its TeX alone. No byte cap:
    Justin chose all physics (12 December) on the measured ~900 GB. The wait is paced between request starts rather
    than completions, so a transfer overlaps the wait for the next (WORKERS in flight): arXiv's asked pace, filled.
    A failed request is retried with a longer wait; a paper that still fails is left for the next run; a withdrawn
    one (404, 410) is marked as without TeX."""
    import urllib.error
    import urllib.request

    eprint_dir().mkdir(parents=True, exist_ok=True)
    todo = [r for r in fetch_order(records()) if not held(r["id"])]
    log(f"{len(todo):,} papers to fetch")
    pacer, lock = Pacer(SPACING_S), threading.Lock()
    tally = {"got": 0, "none": 0, "failed": 0, "down": 0, "kept": 0}

    def one(r: dict) -> None:
        data = None
        for attempt in range(RETRIES):
            req = urllib.request.Request(f"https://export.arxiv.org/e-print/{r['id']}", headers={"User-Agent": am.UA})
            pacer.wait()
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    body = resp.read()
                    # Detect HTML rate-limit / CAPTCHA pages returned with HTTP 200 so we never blacklist valid papers as .none
                    head = body[:512].lstrip().lower()
                    if "text/html" in ctype or head.startswith((b"<!doctype html", b"<html")):
                        raise RuntimeError("HTML rate-limit/block page returned instead of e-print")
                    data = body
                break
            except urllib.error.HTTPError as e:
                if e.code in (404, 410):  # withdrawn or gone: marked like a PDF-only paper, so its archive can complete
                    data = b""
                    break
                pause = am.INTERVAL_S * 10 * (attempt + 1)
                log(f"  {r['id']} attempt {attempt + 1}: HTTP {e.code}; waiting {pause:.0f} s")
                time.sleep(pause)
            except Exception as e:  # noqa: BLE001  (a dropped connection is retried, then left for the next run)
                pause = am.INTERVAL_S * 10 * (attempt + 1)
                log(f"  {r['id']} attempt {attempt + 1}: {str(e)[:80]}; waiting {pause:.0f} s")
                time.sleep(pause)
        if data is None:
            with lock:
                tally["failed"] += 1
            return
        try:
            n = keep_tex(r["id"], data)
        except Exception as e:  # noqa: BLE001  (an e-print that will not unpack is left for the next run)
            log(f"  {r['id']} could not be kept: {str(e)[:80]}")
            with lock:
                tally["failed"] += 1
            return
        with lock:
            tally["down"] += len(data)
            tally["kept"] += n
            tally["got"] += 1
            tally["none"] += 0 if n else 1
            if tally["got"] % 200 == 0:
                log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {r['archive']} {tally['got']:,}/{len(todo):,} fetched, "
                    f"{tally['down'] / 1e9:.1f} GB down, {tally['kept'] / 1e9:.2f} GB kept, "
                    f"{tally['none']:,} without TeX, {tally['failed']} failed")

    # at most twice the workers queued, so a stalled request cannot let the queue drift past the pace
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        pending: set = set()
        for r in todo:
            while len(pending) >= WORKERS * 2:
                _, pending = wait(pending, return_when=FIRST_COMPLETED)
            pending.add(pool.submit(one, r))
    return {"fetched": tally["got"], "without_tex": tally["none"], "failed": tally["failed"],
            "bytes_down": tally["down"], "bytes_kept": tally["kept"]}


def progress() -> dict:
    by: dict[str, Counter] = defaultdict(Counter)
    for r in records():
        if r["family"] not in OPEN:
            continue
        c = by[r["archive"]]
        c["open"] += 1
        if tex_path(r["id"]).exists() or eprint_path(r["id"]).exists():
            c["tex"] += 1
        elif none_path(r["id"]).exists():
            c["no_tex"] += 1
    return {a: {**c, "complete": c["tex"] + c["no_tex"] == c["open"]} for a, c in sorted(by.items())}


def gathered_path() -> Path:
    return paths.data_dir() / "sources" / "arxiv-physics-open" / "gathered.json"


def pending() -> list[str]:
    """The archives whose papers are all held but which the watcher has not yet gathered and exported."""
    done = set(json.loads(gathered_path().read_text())) if gathered_path().exists() else set()
    return [a for a in complete_archives(records()) if a not in done]


def mark_gathered(archives: list[str]) -> list[str]:
    done = set(json.loads(gathered_path().read_text())) if gathered_path().exists() else set()
    done |= set(archives)
    gathered_path().write_text(json.dumps(sorted(done)))
    return sorted(done)


# ------------------------------------------------------------------------------------------------ S3 bulk tar ingest

_LEGACY_ARXIV_ID = re.compile(r"^([a-z-]+)(\d{7})$")


def arxiv_id_from_bulk_member(member_name: str) -> str | None:
    """Derive a canonical arXiv id from an S3 bulk `arXiv_src_YYMM_NNN.tar` member path.

    Examples:
        `2301/2301.01234.gz`  -> `2301.01234`
        `0601/astro-ph0601001.gz` -> `astro-ph/0601001`
        `2301/2301.01234.pdf` -> `2301.01234`
    """
    stem = Path(member_name).name
    for suffix in (".tar.gz", ".ps.gz", ".gz", ".pdf"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if not stem:
        return None
    if "." in stem and stem.split(".", 1)[0].isdigit():
        return stem
    m = _LEGACY_ARXIV_ID.match(stem)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return None


def ingest_bulk_tar(tar_path: Path, *, open_ids: set[str] | None = None, log=print) -> dict[str, int]:
    """Extract ONLY open-licence physics `.tex` files from an arXiv S3 bulk tarball (`s3://arxiv/src/*.tar`).

    Bypasses `export.arxiv.org`'s 3.5s per-paper pacing (weeks -> hours) while keeping the exact same on-disk
    `<id>.tex.json.gz` / `<id>.none` format and strict licence filter (`OPEN` = CC BY, CC BY-SA, CC0 only).
    """
    if open_ids is None:
        open_ids = {r["id"] for r in records() if r["family"] in OPEN}
    eprint_dir().mkdir(parents=True, exist_ok=True)
    tally = {"scanned": 0, "kept_tex": 0, "marked_none": 0, "skipped_closed": 0, "already_held": 0, "bytes_kept": 0}
    with tarfile.open(tar_path, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            aid = arxiv_id_from_bulk_member(member.name)
            if not aid:
                continue
            tally["scanned"] += 1
            if aid not in open_ids:
                tally["skipped_closed"] += 1
                continue
            if held(aid):
                tally["already_held"] += 1
                continue
            if member.name.lower().endswith(".pdf"):
                none_path(aid).write_bytes(b"")
                tally["marked_none"] += 1
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            with f:
                data = f.read()
            try:
                n = keep_tex(aid, data)
            except Exception:  # noqa: BLE001
                continue
            if n:
                tally["kept_tex"] += 1
                tally["bytes_kept"] += n
            else:
                tally["marked_none"] += 1
    log(
        f"bulk tar {tar_path.name}: scanned {tally['scanned']:,}, kept_tex {tally['kept_tex']:,}, "
        f"no_tex {tally['marked_none']:,}, skipped_closed {tally['skipped_closed']:,}, "
        f"already_held {tally['already_held']:,}"
    )
    return tally


def ingest_bulk_dir(tar_dir: Path, log=print) -> dict[str, int]:
    """Ingest every `*.tar` bundle in `tar_dir` against the open-licence physics manifest."""
    open_ids = {r["id"] for r in records() if r["family"] in OPEN}
    totals = {"tars": 0, "scanned": 0, "kept_tex": 0, "marked_none": 0, "skipped_closed": 0, "already_held": 0, "bytes_kept": 0}
    for tp in sorted(tar_dir.glob("*.tar")):
        sub = ingest_bulk_tar(tp, open_ids=open_ids, log=log)
        totals["tars"] += 1
        for k, v in sub.items():
            totals[k] += v
    return totals


# ------------------------------------------------------------------------------------------------ the books


@functools.cache
def _evals():
    from nothingup.corpus.sources import plain_knowledge as pk

    return pk.evals()


def complete_archives(rs: list[dict]) -> list[str]:
    """The archives whose every open paper is on the drive (with its TeX or its no-TeX marker), in fetch order."""
    by: dict[str, bool] = {}
    for r in fetch_order(rs):
        by[r["archive"]] = by.get(r["archive"], True) and held(r["id"])
    return [a for a, ok in by.items() if ok]


def family_books(key: str) -> Iterator[BulkBook]:
    """A family's volumes, archive by archive (complete archives only), packed as the papers are read."""
    s = FAMILIES[key]
    rs = records()
    for arch in complete_archives(rs):
        cur: list[str] = []
        size = n = dropped = no_tex = 0

        def take(arch: str = arch) -> BulkBook:
            nonlocal cur, size, dropped, no_tex, n
            n += 1
            title = f"{s['name']} · {arch} · volume {n} ({SNAPSHOT} snapshot)"
            head = "\n".join([title, "Source: arXiv (https://arxiv.org), each paper's e-print as its authors posted it",
                              f"Licence: {s['licence']}", "Each paper opens with its arXiv id, title and licence; "
                              "its authors are named in its own \\author lines.",
                              "Changes: LaTeX sources joined by Nothing Up: \\input files put in place, comments and "
                              "the preamble (but for \\title and \\author) left out; figures never kept; no words "
                              "changed"]) + "\n"  # fmt: skip
            book = BulkBook(ident=safe_id(f"{arch}-{n:04d}"), title=title, authors=s["authors"], language="en",
                            published=None, origin="https://arxiv.org/", text=SEP.join([head, *cur]) + "\n",
                            extra={"pieces": len(cur), "archive": arch, "left_out_for_evals": dropped,
                                   "no_tex": no_tex})  # fmt: skip
            cur, size, dropped, no_tex = [], 0, 0, 0
            return book

        for r in rs:
            if r["archive"] != arch or r["family"] != s["family"]:
                continue
            files = tex_files(r["id"])
            tex = am.paper_tex(files) if files else None
            if not tex:
                no_tex += 1
                continue
            piece = am.piece_of(r, tex)
            if _evals().hit(piece):
                dropped += 1
                continue
            if cur and size + len(piece) > TARGET_CHARS:
                yield take()
            cur.append(piece)
            size += len(piece) + len(SEP)
        if cur:
            yield take()


class ArxivPhysics:
    unsigned = False

    def __init__(self, key: str):
        self.key, self.prefix, self.name = key, FAMILIES[key]["prefix"], FAMILIES[key]["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        seen = 0
        for i, b in enumerate(family_books(self.key)):
            if i < offset:
                continue
            yield b
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in FAMILIES:
    register_bulk(ArxivPhysics(_key))
del _key


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="arXiv's open physics and astronomy: count, sample, measure, bulk S3 ingest")
    ap.add_argument(
        "what",
        choices=["count", "fetch-sample", "measure", "fetch", "progress", "pending", "mark-gathered", "ingest-bulk"],
    )
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tar-dir", type=Path, default=None, help="ingest-bulk: directory containing s3://arxiv/src/*.tar bundles")
    ap.add_argument("archives", nargs="*", help="mark-gathered: the archives the watcher has gathered and exported")
    a = ap.parse_args(argv)
    if a.what == "pending":
        print(" ".join(pending()))
        return 0
    if a.what == "mark-gathered":
        print(json.dumps(mark_gathered(a.archives)))
        return 0
    if a.what == "ingest-bulk":
        if not a.tar_dir:
            ap.error("ingest-bulk requires --tar-dir <path>")
        print(json.dumps(ingest_bulk_dir(a.tar_dir), indent=1))
        return 0
    out = {"count": count, "measure": measure, "fetch": fetch, "progress": progress}.get(a.what,
                                                                                      lambda: fetch_sample(a.n))()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
