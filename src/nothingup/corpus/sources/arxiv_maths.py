"""arXiv's openly licensed mathematics as plain-text books (28 November 2026; Justin, decision 578: "openstax matchs
and arxivs are fine").

The papers are the math set's records in arXiv's OAI-PMH metadata (data/sources/arxiv-math-meta, CC0, harvested with
backend/scripts/tool_corpus_inventory.py's harvester on the `math` set) whose primary category is mathematics
(math.* or math-ph) and whose own licence lets Nothing Up read them:

    key                         licence of the paper          note
    maths-arxiv-cc-by           CC BY (any version)
    maths-arxiv-cc-by-sa        CC BY-SA
    maths-arxiv-cc0             CC0, or arXiv's older "public domain" mark
    maths-arxiv-cc-by-nc-sa     CC BY-NC-SA                   non-commercial: lab use only, not the commercial arm

Never read: arXiv's own licence (nonexclusive-distrib, assumed-1991-2003: distribution by arXiv alone) and every
no-derivatives licence (CC BY-NC-ND, CC BY-ND).

How a paper comes in: `python -m thorp.sources.arxiv_maths fetch` downloads each open paper's source (the e-print,
export.arxiv.org, one request every three seconds) into data/sources/arxiv-math-open/eprints, after counting what the
whole download would come to, and stops before 5 GB. The adapter reads the LaTeX: the main file (the one with
\\documentclass and \\begin{document}) with its \\input and \\include files put in place, comments taken out, the
preamble left out but for the paper's own \\title and \\author, and the document's body kept as the authors wrote it,
maths and all. A paper whose e-print is only a PDF is counted and left out. Each paper is one piece, opened by a line
naming it, its arXiv id and its licence (CC BY asks for attribution and a link to the licence); a piece that shares a
13-word run with MATH-500 or GSM8K's test set is left out (thorp/sources/open_maths.py `clean_pieces`).

    python -m thorp.sources.arxiv_maths count     # the open papers by licence, and the download's size estimate
    python -m thorp.sources.arxiv_maths fetch     # the e-prints, within the 5 GB cap
    uv run thorp gather maths-arxiv-cc-by --set modern
    python -m thorp.sources.arxiv_maths lists     # ships/lists/maths-arxiv-open-v1.csv from the register
"""

from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import time
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-11-28"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
CAP_BYTES = 5_000_000_000  # the house's one-download limit: stop and ask above it
INTERVAL_S = 3.0  # arXiv's asked pace for programmatic access
UA = "nothing-up-corpus/0.1 (research; open-licence papers only)"

FAMILIES: dict[str, dict] = {
    "maths-arxiv-cc-by": {
        "prefix": "oa-ccby-", "name": "arXiv mathematics (CC BY)", "patterns": ("/licenses/by/",),
        "rights": "cc-by", "licence": "CC BY (each paper's own version, named in its opening line)",
    },
    "maths-arxiv-cc-by-sa": {
        "prefix": "oa-ccbysa-", "name": "arXiv mathematics (CC BY-SA)", "patterns": ("/licenses/by-sa/",),
        "rights": "cc-by-sa", "licence": "CC BY-SA (each paper's own version, named in its opening line)",
    },
    "maths-arxiv-cc0": {
        "prefix": "oa-cc0-", "name": "arXiv mathematics (CC0 and public domain)",
        "patterns": ("/publicdomain/zero/", "/licenses/publicdomain/"), "rights": "cc0-1.0",
        "licence": "CC0 1.0, or the author's public-domain dedication",
    },
    "maths-arxiv-cc-by-nc-sa": {
        "prefix": "oa-ccbyncsa-", "name": "arXiv mathematics (CC BY-NC-SA)", "patterns": ("/licenses/by-nc-sa/",),
        "rights": "cc-by-nc-sa", "licence": "CC BY-NC-SA (non-commercial, share-alike: lab use only)",
    },
}
for _f in FAMILIES.values():
    _f.update(authors="arXiv authors (each paper's own, in its opening line)", publisher="arXiv (Cornell University)")
del _f


def meta_dir() -> Path:
    return paths.data_dir() / "sources" / "arxiv-math-meta"


def eprint_dir() -> Path:
    return paths.data_dir() / "sources" / "arxiv-math-open" / "eprints"


def family_of(licence_url: str) -> str | None:
    """The family a paper's licence URL puts it in, or None (arXiv-only, no-derivatives, anything else)."""
    u = licence_url or ""
    if "-nd/" in u or "/by-nd" in u or "nonexclusive-distrib" in u or "assumed-1991-2003" in u:
        return None
    for key in ("maths-arxiv-cc-by-nc-sa", "maths-arxiv-cc-by-sa", "maths-arxiv-cc0", "maths-arxiv-cc-by"):
        if any(p in u for p in FAMILIES[key]["patterns"]):
            return key
    return None


def primary_maths(categories: str) -> bool:
    first = (categories or "").split()[:1]
    return bool(first) and (first[0].startswith("math.") or first[0] == "math-ph")


def records() -> list[dict]:
    """The open, primary-maths records, one an id (the last harvested version of the record wins), in id order."""
    by_id: dict[str, dict] = {}
    for p in sorted(meta_dir().glob("part-*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                fam = family_of(r.get("license") or "")
                if fam and primary_maths(r.get("categories") or ""):
                    by_id[r["id"]] = {**r, "family": fam}
                else:
                    by_id.pop(r["id"], None)
    return [by_id[k] for k in sorted(by_id)]


def eprint_path(arxiv_id: str) -> Path:
    return eprint_dir() / (arxiv_id.replace("/", "_") + ".bin")


# ------------------------------------------------------------------------------------------------ LaTeX to text

_INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


def _strip_comments(tex: str) -> str:
    out = []
    for line in tex.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def _braced(tex: str, command: str) -> list[str]:
    """Each `\\command[...]{...}` in tex, with its braces balanced."""
    found = []
    for m in re.finditer(rf"\\{command}\s*(\[[^\]]*\])?\s*\{{", tex):
        depth, i = 1, m.end()
        while i < len(tex) and depth:
            depth += {"{": 1, "}": -1}.get(tex[i], 0)
            i += 1
        found.append(tex[m.start(): i])
    return found


def sources_of(data: bytes) -> dict[str, str] | None:
    """An e-print's TeX files {name: text}, or None when it is a PDF or holds no TeX."""
    import zlib

    if data[:4] == b"%PDF":
        return None
    raw = data
    if data[:2] == b"\x1f\x8b":
        try:
            raw = gzip.decompress(data)
        except (OSError, EOFError, zlib.error):
            return None
    if raw[:4] == b"%PDF":
        return None
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            files = {}
            for m in tar.getmembers():
                if m.isfile() and m.name.lower().endswith((".tex", ".ltx")) and m.size < 5_000_000:
                    f = tar.extractfile(m)
                    if f:
                        with f:
                            norm = m.name.lstrip("./") if m.name.startswith("./") else m.name
                            files[norm] = f.read().decode("utf-8", errors="replace")
            return files or None
    except (tarfile.TarError, OSError, EOFError):
        text = raw.decode("utf-8", errors="replace")
        return {"main.tex": text} if "\\begin{document}" in text else None


def paper_tex(files: dict[str, str]) -> str | None:
    """The paper's own words: its title and authors, then its body with every \\input in place, comments out."""
    norm_files = {(k[2:] if k.startswith("./") else k): v for k, v in files.items()}
    main = next(
        (n for n, t in norm_files.items() if ("\\documentclass" in t or "\\documentstyle" in t) and "\\begin{document}" in t),
        None,
    )
    if main is None:
        return None
    base = str(Path(main).parent)

    def resolve(name: str) -> str | None:
        clean_name = name[2:] if name.startswith("./") else name
        for cand in (clean_name, f"{clean_name}.tex"):
            for key in (cand, str(Path(base) / cand) if base not in ("", ".") else cand):
                if key in norm_files:
                    return norm_files[key]
        return None

    def inline(tex: str, depth: int = 0) -> str:
        tex = _strip_comments(tex)
        if depth > 5:
            return tex
        return _INPUT.sub(lambda m: inline(resolve(m.group(1).strip()) or "", depth + 1), tex)

    full = inline(norm_files[main])
    start, end = full.find("\\begin{document}"), full.rfind("\\end{document}")
    if start < 0:
        return None
    preamble, body = full[:start], full[start: end + len("\\end{document}") if end > start else None]
    head = [x for c in ("title", "author") for x in _braced(preamble, c)]
    return "\n".join(head + [body.strip()]).strip()


def piece_of(rec: dict, tex: str) -> str:
    title = " ".join((rec.get("title") or "").split())
    return f"arXiv:{rec['id']} · {title} · licence {rec['license']}\n\n{tex}"


# ------------------------------------------------------------------------------------------------ the books


def family_books(key: str) -> tuple[list[BulkBook], dict[str, int]]:
    from nothingup.corpus.sources.open_maths import clean_pieces, pack

    s = FAMILIES[key]
    pieces, counts = [], {"papers": 0, "not fetched": 0, "pdf or no TeX": 0}
    for r in records():
        if r["family"] != key:
            continue
        counts["papers"] += 1
        p = eprint_path(r["id"])
        if not p.exists():
            counts["not fetched"] += 1
            continue
        files = sources_of(p.read_bytes())
        tex = paper_tex(files) if files else None
        if not tex:
            counts["pdf or no TeX"] += 1
            continue
        pieces.append(piece_of(r, tex))
    kept, counts["left out for the evals"] = clean_pieces(pieces)
    vols = pack(kept, TARGET_CHARS)
    out = []
    for n, vol in enumerate(vols, 1):
        tail = f" · volume {n} of {len(vols)}" if len(vols) > 1 else ""
        title = f"{s['name']}{tail} ({SNAPSHOT} snapshot)"
        head = "\n".join([title, "Source: arXiv (https://arxiv.org), each paper's e-print as its authors posted it",
                          f"Licence: {s['licence']}", "Each paper opens with its arXiv id, title and licence; its "
                          "authors are named in its own \\author lines.",
                          "Changes: LaTeX sources joined by Nothing Up: \\input files put in place, comments and the "
                          "preamble (but for \\title and \\author) left out; no words changed"]) + "\n"  # fmt: skip
        out.append(BulkBook(ident=safe_id(f"{n:03d}"), title=title, authors=s["authors"], language="en",
                            published=None, origin="https://arxiv.org/", text=SEP.join([head, *vol]) + "\n",
                            extra={"pieces": len(vol), **(counts if n == 1 else {})}))  # fmt: skip
    return out, counts


class ArxivMaths:
    unsigned = False

    def __init__(self, key: str):
        self.key, self.prefix, self.name = key, FAMILIES[key]["prefix"], FAMILIES[key]["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        seen = 0
        for i, b in enumerate(family_books(self.key)[0]):
            if i < offset:
                continue
            yield b
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in FAMILIES:
    register_bulk(ArxivMaths(_key))
del _key


# ------------------------------------------------------------------------------------------------ count, fetch, list


def count(sample_mean_bytes: float | None = None) -> dict:
    from collections import Counter

    rs = records()
    by = Counter(r["family"] for r in rs)
    held = sum(eprint_path(r["id"]).stat().st_size for r in rs if eprint_path(r["id"]).exists())
    out = {"papers": len(rs), "by_family": dict(by), "fetched_bytes": held}
    if sample_mean_bytes:
        out["estimated_download_bytes"] = int(len(rs) * sample_mean_bytes)
    return out


def fetch(cap: int = CAP_BYTES, mean_bytes: float = 170_000, log=print) -> dict:
    """Every open paper's e-print not yet on the drive, one request every three seconds; refuses to start when the
    estimate is over the cap, and stops before the bytes on disk would pass it."""
    import urllib.request

    rs = records()
    est = int(len(rs) * mean_bytes)
    if est > cap:
        raise SystemExit(f"{len(rs):,} papers, about {est / 1e9:.1f} GB: over the {cap / 1e9:.0f} GB cap, not fetched")
    eprint_dir().mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p in eprint_dir().glob("*.bin"))
    got = failed = 0
    for r in rs:
        p = eprint_path(r["id"])
        if p.exists():
            continue
        req = urllib.request.Request(f"https://export.arxiv.org/e-print/{r['id']}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001  (one missing e-print is not the corpus's failure)
            failed += 1
            log(f"  failed {r['id']}: {str(e)[:80]}")
            time.sleep(INTERVAL_S)
            continue
        if total + len(data) > cap:
            log(f"stopped at the {cap / 1e9:.0f} GB cap: {total:,} bytes held")
            break
        p.write_bytes(data)
        total += len(data)
        got += 1
        if got % 200 == 0:
            log(f"  {got:,} fetched, {total / 1e9:.2f} GB")
        time.sleep(INTERVAL_S)
    return {"fetched": got, "failed": failed, "bytes": total}


def write_lists(log=print) -> int:
    import csv

    from nothingup.corpus import manifest

    books = sorted((b for b in manifest.all_books() if b.source in FAMILIES),
                   key=lambda b: (list(FAMILIES).index(b.source), b.id))  # fmt: skip
    if not books:
        return 0
    with paths.resolve("lists/maths-arxiv-open-v1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text", "topic", "level"])
        for b in books:
            w.writerow([b.title, b.author, "en", "Germanic", f"local:{b.id}", "research papers", "research"])
    log(f"lists/maths-arxiv-open-v1.csv: {len(books)} books")
    return len(books)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="arXiv's open mathematics: count, fetch, lists")
    ap.add_argument("what", choices=["count", "fetch", "lists"])
    ap.add_argument("--mean-bytes", type=float, default=170_000, help="an e-print's mean size, from a sample")
    a = ap.parse_args(argv)
    if a.what == "count":
        print(json.dumps(count(a.mean_bytes), indent=1))
    elif a.what == "fetch":
        print(json.dumps(fetch(mean_bytes=a.mean_bytes), indent=1))
    else:
        write_lists()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
