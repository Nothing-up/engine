"""Stafford Beer, the VSM and the cybernetists: their openly licensed literature as plain-text books (28 November 2026)

Justin, 28 November: "tool calling will be heavily influenced by stafford beer's VSM and the cybernetists, so can you
give me a proposal to gather as much content as we can", then "gather as much beer and cybernetistics as possible i'll
reach out to the beer estate in a few weeks". Read for the Skills wing's Tool calling room (purposes._L["tools"]).

Three kinds of text, each through the gate as `thorp gather <key> --set modern`:

    key                          what                                                  licence
    cyber-arxiv-cc-by            arXiv papers: cybernetics by name, then primary        CC BY (each paper's own)
    cyber-arxiv-cc-by-sa         cs.MA (multi-agent systems), then primary eess.SY /    CC BY-SA
    cyber-arxiv-cc0              cs.SY (systems and control), from the cs metadata on   CC0 or public domain
    cyber-arxiv-cc-by-nc-sa      the drive (data/sources/arxiv-cs-meta)                 CC BY-NC-SA: lab use only
    cyber-papers-cc-by           open-access papers OpenAlex finds on the VSM, Beer,    CC BY
    cyber-papers-cc-by-sa        Cybersyn, organisational and second-order cybernetics, CC BY-SA
    cyber-papers-cc0             requisite variety, Ashby, Pask, von Foerster,          CC0 or public domain
    cyber-papers-cc-by-nc        autopoiesis, soft systems and systems thinking, read   CC BY-NC: lab use only
    cyber-papers-cc-by-nc-sa     from Europe PMC's XML or the paper's own open PDF      CC BY-NC-SA: lab use only
    cyber-ashby-intro            W. Ross Ashby, An Introduction to Cybernetics (1956),  the Ashby estate's notice:
                                 the Principia Cybernetica electronic edition (1999)     non-profit use only

Never read: arXiv's own licence (nonexclusive-distrib, assumed-1991-2003), every no-derivatives licence, a paper
whose own text does not state its licence, and anything only free to read (Principia Cybernetica Web's pages, the
Beer, Wiener, Bateson, McCulloch, von Foerster and Maturana-Varela books: the permissions list, not this adapter).

A paper's licence is OpenAlex's record of its open copy (Unpaywall's reading of the publisher's page), checked
against the paper's own words: its text must name a Creative Commons licence or a public-domain dedication; a
no-derivatives mark anywhere near it leaves the paper out; a non-commercial or share-alike mark puts it in the
stricter family. Each paper is one piece, opened by a line naming it, its DOI or arXiv id and its licence; a piece
that shares a 13-word run with MATH-500 or GSM8K's test set is left out (open_maths.clean_pieces).

    python -m thorp.sources.cybernetics count             # what the metadata holds, by family
    python -m thorp.sources.cybernetics openalex          # the candidate papers (OpenAlex's API, CC0 metadata)
    uv run --with pypdf python -m thorp.sources.cybernetics papers     # their text, within the 5 GB cap
    uv run --with pypdf python -m thorp.sources.cybernetics editions   # the Ashby electronic edition
    python -m thorp.sources.cybernetics arxiv             # the arXiv e-prints, within the 5 GB cap
    uv run thorp gather cyber-papers-cc-by --set modern
    python -m thorp.sources.cybernetics lists             # ships/lists/cybernetics-{open,arxiv}-v1.csv
"""

from __future__ import annotations

import gzip
import json
import re
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-11-28"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
CAP_BYTES = 5_000_000_000  # the house's one-download limit: stop and ask above it
ARXIV_INTERVAL_S = 3.0  # arXiv's asked pace
HOST_INTERVAL_S = 2.0  # any other host
MIN_CHARS = 5_000  # a paper shorter than this is a stub, an abstract or a failed extraction
MAX_PDF_BYTES = 40_000_000
UA = "nothing-up-corpus/0.1 (research; open-licence papers only)"
SAID = ("Justin, 28 November 2026: \"tool calling will be heavily influenced by stafford beer's VSM and the "
        "cybernetists, so can you give me a proposal to gather as much content as we can\", then \"gather as much "
        "beer and cybernetistics as possible i'll reach out to the beer estate in a few weeks\"")  # fmt: skip

_RIGHTS = {"cc-by": "CC BY", "cc-by-sa": "CC BY-SA", "cc0": "CC0 or public domain",
           "cc-by-nc": "CC BY-NC (non-commercial: lab use only)",
           "cc-by-nc-sa": "CC BY-NC-SA (non-commercial, share-alike: lab use only)"}  # fmt: skip
FAMILIES: dict[str, dict] = {}
for _r in ("cc-by", "cc-by-sa", "cc0", "cc-by-nc-sa"):
    FAMILIES[f"cyber-arxiv-{_r}"] = {
        "kind": "arxiv", "licence_family": _r, "prefix": f"cyb-ax-{_r.replace('-', '')}-",
        "name": f"arXiv cybernetics, multi-agent and control papers ({_RIGHTS[_r].split(' (')[0]})",
        "rights": "cc0-1.0" if _r == "cc0" else _r, "licence": _RIGHTS[_r] + " (each paper's own, in its opening line)",
        "authors": "arXiv authors (each paper's own, in its opening line)", "publisher": "arXiv (Cornell University)",
    }  # fmt: skip
for _r in ("cc-by", "cc-by-sa", "cc0", "cc-by-nc", "cc-by-nc-sa"):
    FAMILIES[f"cyber-papers-{_r}"] = {
        "kind": "papers", "licence_family": _r, "prefix": f"cyb-pp-{_r.replace('-', '')}-",
        "name": f"Open papers on the VSM and cybernetics ({_RIGHTS[_r].split(' (')[0]})",
        "rights": "cc0-1.0" if _r == "cc0" else _r, "licence": _RIGHTS[_r] + " (each paper's own, in its opening line)",
        "authors": "each paper's own authors, in its opening line",
        "publisher": "each paper's own journal or repository (found by OpenAlex)",
    }  # fmt: skip
FAMILIES["cyber-ashby-intro"] = {
    "kind": "edition", "licence_family": "ashby-estate-nc", "prefix": "cyb-ed-",
    "name": "W. Ross Ashby, An Introduction to Cybernetics (Principia Cybernetica electronic edition, 1999)",
    "rights": "ashby-estate-noncommercial",
    "licence": "\"Copyright (c) 1956, 1999 by The Estate of W. Ross Ashby. Non-profit reproduction and distribution of "
               "this text for educational and research reasons is permitted providing this copyright statement is "
               "included\" (the edition's own title page): non-commercial, lab use only",
    "authors": "Ashby, W. Ross (William Ross), 1903-1972", "publisher": "Principia Cybernetica (the Ashby estate)",
}  # fmt: skip
del _r


def root() -> Path:
    return paths.data_dir() / "sources" / "cybernetics"


def _get(url: str, *, timeout: int = 60, max_bytes: int | None = None) -> tuple[int, bytes, str]:
    """(status, body, content type); a 4xx or 5xx is returned, not raised, so a wall is counted, not retried."""
    import httpx

    with httpx.stream("GET", url, headers={"User-Agent": UA}, timeout=timeout, follow_redirects=True) as r:
        if r.status_code >= 400:
            return r.status_code, b"", r.headers.get("content-type", "")
        body, n = [], 0
        for chunk in r.iter_bytes(65536):
            n += len(chunk)
            if max_bytes and n > max_bytes:
                return 413, b"", r.headers.get("content-type", "")
            body.append(chunk)
        return r.status_code, b"".join(body), r.headers.get("content-type", "")


# ------------------------------------------------------------------------------------------------ licence in a text

_CC = re.compile(r"creative\s*commons|creativecommons\.org|\bCC[\s-]?BY\b|\bCC0\b|publicdomain/zero|public\s+domain",
                 re.I)  # fmt: skip
_ND = re.compile(r"no\s*-?\s*deriv|\bby-nc-nd\b|\bby-nd\b|\bCC[\s-]?BY[\s-]NC[\s-]ND\b|\bCC[\s-]?BY[\s-]ND\b|"
                 r"/by-nc-nd/|/by-nd/", re.I)  # fmt: skip
_NC = re.compile(r"non\s*-?\s*commercial|\bby-nc\b|/by-nc|\bCC[\s-]?BY[\s-]NC\b", re.I)
_SA = re.compile(r"share\s*-?\s*alike|\bby-sa\b|/by-sa/|-sa/|\bCC[\s-]?BY[\s-](NC[\s-])?SA\b", re.I)
_ZERO = re.compile(r"\bCC0\b|publicdomain/zero|public\s+domain\s+dedication|dedicated\s+to\s+the\s+public\s+domain", re.I)
_OPEN = ("cc-by", "cc-by-sa", "cc0", "public-domain", "cc-by-nc", "cc-by-nc-sa")


def licence_in_text(text: str) -> dict | None:
    """What the paper's own words say of its licence, read within 300 characters of each Creative Commons or public-
    domain mention: {"nd", "nc", "sa", "zero"} as found, or None when the text names no such licence."""
    wins = [text[max(0, m.start() - 300): m.end() + 300] for m in _CC.finditer(text)]
    if not wins:
        return None
    w = "\n".join(wins)
    return {"nd": bool(_ND.search(w)), "nc": bool(_NC.search(w)), "sa": bool(_SA.search(w)),
            "zero": bool(_ZERO.search(w)), "by": bool(re.search(r"\bBY\b|/by|attribution", w, re.I))}  # fmt: skip


def settle_licence(openalex: str, text: str) -> tuple[str | None, str]:
    """(the paper's licence family, why): the stricter of OpenAlex's record and the paper's own words, or None (left
    out) when the paper names no licence or a no-derivatives one."""
    if openalex not in _OPEN or "nd" in openalex:
        return None, f"OpenAlex records {openalex!r}"
    found = licence_in_text(text)
    if found is None:
        return None, "the paper's own text names no licence"
    if found["nd"]:
        return None, "the paper's own text names a no-derivatives licence"
    nc = found["nc"] or "nc" in openalex
    sa = found["sa"] or openalex.endswith("-sa")
    if openalex in ("cc0", "public-domain") and found["zero"] and not (nc or sa):
        return "cc0", "public domain or CC0, by OpenAlex and the paper"
    if not (found["by"] or found["zero"]):
        return None, "the paper's text does not name CC BY or CC0 (e.g. generic public-domain mention)"
    fam = "cc-by-nc-sa" if nc and sa else "cc-by-nc" if nc else "cc-by-sa" if sa else "cc-by"
    return fam, f"OpenAlex {openalex}; the paper's text agrees or is stricter"


# ------------------------------------------------------------------------------------------------ PDF and XML to text

_FRAG = re.compile(r"[ \t]*\n[ \t]+\n[ \t]*")  # pypdf's font-change breaks: a line holding only a space
_HYPHEN = re.compile(r"(\w)-\n(\w)")
_PAGE_NO = re.compile(r"^\s*(\d{1,4}|[ivxlc]{1,6})\s*$", re.M | re.I)


def pdf_text(data: bytes) -> str:
    """A PDF's text, its pages in order: pypdf's fragment breaks joined, words broken at a line end rejoined, page-
    number lines dropped, runs of blank lines folded. pypdf is not a backend dependency: run with `uv run --with
    pypdf`."""
    import io
    import logging

    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = pypdf.PdfReader(io.BytesIO(data))
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:  # noqa: BLE001 - one unreadable page is not the paper's failure
            pages.append("")
    t = "\n\n".join(pages).replace("\r\n", "\n").replace("­", "")
    t = _FRAG.sub(" ", t)
    t = _HYPHEN.sub(r"\1\2", t)
    t = _PAGE_NO.sub("", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def jats_text(xml: str) -> tuple[str, str]:
    """(licence words, body text) of a JATS article from Europe PMC: the <license>'s link and paragraphs, and the
    title, abstract and body with each section's title on its own line."""
    import xml.etree.ElementTree as ET

    root_ = ET.fromstring(xml)
    lic = []
    for el in root_.iter():
        if el.tag.endswith("license"):
            lic += [v for k, v in el.attrib.items() if k.endswith("href")]
            lic.append(" ".join("".join(el.itertext()).split()))
    out = []

    def walk(el):
        tag = el.tag.split("}")[-1]
        if tag in ("title", "article-title", "p"):
            s = " ".join("".join(el.itertext()).split())
            if s:
                out.append(s)
            return
        if tag in ("table-wrap", "fig", "ref-list", "xref", "disp-formula", "graphic", "media", "supplementary-material"):
            return
        for c in el:
            walk(c)

    for part in ("article-title", "abstract", "body"):
        for el in root_.iter():
            if el.tag.split("}")[-1] == part:
                walk(el)
                break
    return " ".join(lic), "\n\n".join(out)


# ------------------------------------------------------------------------------------------------ OpenAlex candidates

TOPICS: list[tuple[str, str]] = [  # priority order: Beer and the VSM first, systems thinking last
    ("vsm", '"viable system model"'), ("vsm", '"viable system"'), ("beer", '"Stafford Beer"'),
    ("cybersyn", "Cybersyn"), ("syntegrity", "syntegrity"), ("management-cybernetics", '"management cybernetics"'),
    ("organisational-cybernetics", '"organizational cybernetics"'),
    ("organisational-cybernetics", '"organisational cybernetics"'),
    ("variety", '"requisite variety"'), ("regulator", '"good regulator"'), ("ashby", '"Ross Ashby"'),
    ("pask", '"Gordon Pask"'), ("pask", '"conversation theory"'), ("von-foerster", '"von Foerster"'),
    ("second-order", '"second-order cybernetics"'), ("second-order", '"second order cybernetics"'),
    ("cybernetics", "cybernetics"), ("cybernetics", "cybernetic"), ("autopoiesis", "autopoiesis"),
    ("soft-systems", '"soft systems"'), ("systems-thinking", '"systems thinking"'),
]  # fmt: skip
_OA_FILTER = "best_oa_location.license:cc-by|cc-by-sa|cc0|public-domain|cc-by-nc|cc-by-nc-sa,language:en"
_OA_SELECT = "id,doi,display_name,publication_year,authorships,best_oa_location,locations,ids,type"


def candidates_path() -> Path:
    return root() / "papers" / "candidates.jsonl"


def harvest_openalex(log=print) -> dict:
    """Every work OpenAlex holds for each topic, by title and abstract, whose open copy carries an open licence, one a
    line in papers/candidates.jsonl (first topic wins; a second run adds to the first). OpenAlex's metadata is CC0.
    Without an API key a network shares one small daily budget (about a hundred requests): when OpenAlex refuses
    (401 or 429) the harvest stops, keeps what it has, and the next day's run carries on from the pages not read."""
    import httpx

    seen: dict[str, dict] = {w["id"]: w for w in candidates()}
    done_path = candidates_path().with_name("pages-read.json")
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    stopped = False
    for pri, (topic, q) in enumerate(TOPICS):
        page, n = 1, 0
        while not stopped:
            tag = f"{q}#{page}"
            if tag in done:
                page += 1
                n += 200
                continue
            r = httpx.get("https://api.openalex.org/works", follow_redirects=True, headers={"User-Agent": UA}, timeout=60, params={
                "filter": f"title_and_abstract.search:{q},{_OA_FILTER}", "select": _OA_SELECT,
                "per-page": 200, "page": page})  # fmt: skip
            if r.status_code in (401, 429):
                log(f"  OpenAlex refused ({r.status_code}): today's free budget is spent; carry on tomorrow")
                stopped = True
                break
            if r.status_code != 200:
                log(f"  {topic} {q} page {page}: HTTP {r.status_code}, topic stopped")
                break
            d = r.json()
            res = d.get("results", [])
            for w in res:
                n += 1
                if w["id"] not in seen:
                    seen[w["id"]] = {**w, "topic": topic, "priority": pri}
            done.add(tag)
            if len(res) < 200 or page * 200 >= min(d.get("meta", {}).get("count", 0), 10_000):
                break
            page += 1
            time.sleep(0.5)
        log(f"  {topic} {q}: {n:,} works read, {len(seen):,} in all")
        if stopped:
            break
    p = candidates_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for w in sorted(seen.values(), key=lambda w: (w["priority"], w["id"])):
            f.write(json.dumps(w) + "\n")
    done_path.write_text(json.dumps(sorted(done)))
    return {"works": len(seen), "stopped_for_budget": stopped}


def candidates() -> list[dict]:
    p = candidates_path()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.open(encoding="utf-8")]


def _authors(w: dict, most: int = 12) -> str:
    names = [a.get("author", {}).get("display_name") or "" for a in (w.get("authorships") or [])]
    names = [n for n in names if n]
    return "; ".join(names[:most]) + ("; et al." if len(names) > most else "")


def _routes(w: dict) -> list[tuple[str, str, str]]:
    """(kind, url, OpenAlex licence) to try for a work's text: Europe PMC's XML first, then each open PDF whose
    location carries an open licence, the best location first."""
    out = []
    pmcid = ((w.get("ids") or {}).get("pmcid") or "").rstrip("/").split("/")[-1]
    best = w.get("best_oa_location") or {}
    if pmcid:
        pmc = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
        out.append(("jats", f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML",
                    best.get("license") or ""))  # fmt: skip
    for loc in [best, *(w.get("locations") or [])]:
        u, lic = (loc or {}).get("pdf_url"), (loc or {}).get("license") or ""
        if u and lic in _OPEN and ("pdf", u, lic) not in out:
            out.append(("pdf", u, lic))
    return out


def paper_dir() -> Path:
    return root() / "papers" / "text"


def paper_path(work_id: str) -> Path:
    return paper_dir() / (work_id.rsplit("/", 1)[-1] + ".json")


class _Robots:
    def __init__(self):
        self.cache: dict[str, object] = {}

    def allowed(self, url: str) -> bool:
        import urllib.robotparser

        host = urlparse(url).netloc
        if host not in self.cache:
            rp = urllib.robotparser.RobotFileParser()
            try:
                status, body, _ = _get(f"{urlparse(url).scheme}://{host}/robots.txt", timeout=20, max_bytes=500_000)
                rp.parse(body.decode("utf-8", "replace").splitlines() if status == 200 else [])
            except Exception:  # noqa: BLE001 - no robots.txt to read: nothing forbids
                rp.parse([])
            self.cache[host] = rp
        return self.cache[host].can_fetch(UA, url)


def fetch_papers(cap: int = CAP_BYTES, limit: int | None = None, log=print) -> dict:
    """Each candidate's text, in priority order, saved as papers/text/<W id>.json with its settled licence (or the
    reason it was left out, so it is not asked for again). Two seconds between requests to one host; robots.txt
    obeyed; a host that refuses five times running (403, a bot wall) is left alone for the rest of the run; the bytes
    downloaded stop before the 5 GB cap."""
    paper_dir().mkdir(parents=True, exist_ok=True)
    batch = time.strftime("%Y%m%d-%H%M")  # a run's papers are packed into volumes of their own (family_books)
    robots, last, refused = _Robots(), {}, {}
    total = got = 0
    counts: dict[str, int] = {}
    for w in candidates():
        p = paper_path(w["id"])
        if p.exists():
            continue
        if limit is not None and sum(counts.values()) >= limit:
            break
        rec = {"id": w["id"], "doi": w.get("doi"), "title": " ".join((w.get("display_name") or "").split()),
               "authors": _authors(w), "year": w.get("publication_year"), "topic": w["topic"],
               "source": ((w.get("best_oa_location") or {}).get("source") or {}).get("display_name"),
               "batch": batch}  # fmt: skip
        why = "no open route"
        for kind, url, oa_lic in _routes(w):
            host = urlparse(url).netloc
            if refused.get(host, 0) >= 5:
                why = f"{host} refuses scripted requests"
                continue
            if not robots.allowed(url):
                why = f"robots.txt forbids {host}"
                continue
            wait = HOST_INTERVAL_S - (time.time() - last.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            try:
                status, body, ctype = _get(url, max_bytes=MAX_PDF_BYTES)
            except Exception as e:  # noqa: BLE001 - one unreachable copy is not the corpus's failure
                last[host] = time.time()
                why = f"{host}: {str(e)[:80]}"
                continue
            last[host] = time.time()
            total += len(body)
            if status in (401, 403, 429):
                refused[host] = refused.get(host, 0) + 1
                why = f"{host}: HTTP {status}"
                continue
            refused[host] = 0
            if status != 200 or not body:
                why = f"{host}: HTTP {status}"
                continue
            try:
                if kind == "jats":
                    lic_words, text = jats_text(body.decode("utf-8", "replace"))
                    text_for_licence = lic_words
                elif body[:5] == b"%PDF-":
                    text = pdf_text(body)
                    text_for_licence = text
                else:
                    why = f"{host}: not a PDF ({ctype[:40]})"
                    continue
            except Exception as e:  # noqa: BLE001 - an unreadable file
                why = f"{host}: unreadable ({str(e)[:60]})"
                continue
            if len(text) < MIN_CHARS:
                why = f"{host}: {len(text):,} characters of text (a scan, a stub or an abstract)"
                continue
            fam, lic_why = settle_licence(oa_lic, text_for_licence)
            if fam is None:
                why = lic_why
                continue
            rec.update(family=fam, licence_note=lic_why, openalex_licence=oa_lic, url=url, route=kind, text=text)
            break
        if "family" not in rec:
            rec["left_out"] = why
            # Don't permanently blacklist papers whose only failure was a transient network/429/5xx error.
            if any(tok in (why or "").lower() for tok in ("http 429", "http 500", "http 502", "http 503", "http 504", "timeout", "timed out", "connect")):
                counts["transient"] = counts.get("transient", 0) + 1
                continue
        from nothingup.corpus.sources.base import atomic_write_text

        atomic_write_text(p, json.dumps(rec))
        k = rec.get("family") or "left out"
        counts[k] = counts.get(k, 0) + 1
        got += "family" in rec
        if sum(counts.values()) % 200 == 0:
            log(f"  {sum(counts.values()):,} tried, {got:,} kept, {total / 1e9:.2f} GB downloaded; {counts}")
        if total > cap:
            log(f"stopped at the {cap / 1e9:.0f} GB cap: {total:,} bytes downloaded")
            break
    return {"tried": sum(counts.values()), "kept": got, "bytes": total, "by_family": counts}


def papers() -> list[dict]:
    """The papers fetched and kept, in priority order (the candidates' order)."""
    out = []
    for w in candidates():
        p = paper_path(w["id"])
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("family"):
                out.append(rec)
    return out


def paper_piece(rec: dict) -> str:
    ident = rec.get("doi") or rec["id"]
    lic = _RIGHTS[rec["family"]].split(" (")[0]
    head = f"{rec['title']} · {rec['authors']} · {rec.get('year') or 'undated'} · {ident} · licence {lic}"
    return f"{head}\n\n{rec['text']}"


# ------------------------------------------------------------------------------------------------ the Ashby edition

ASHBY_URL = "http://pespmc1.vub.ac.be/books/IntroCyb.pdf"
ASHBY_NOTICE = re.compile(r"Non-?\s*profit\s+reproduction\s+and\s+distribution\s+of\s+this\s+text\s+for\s+educational\s+"
                          r"and\s+research\s+reasons\s+is\s+permitted", re.I)  # fmt: skip


def edition_path() -> Path:
    return root() / "editions" / "ashby-introduction-to-cybernetics.txt"


def fetch_editions(log=print) -> dict:
    """The Ashby electronic edition: its PDF read to text, kept only when its own title page carries the estate's
    non-profit notice (which the book's header then repeats, as the notice asks)."""
    status, body, _ = _get(ASHBY_URL, max_bytes=MAX_PDF_BYTES)
    if status != 200 or body[:5] != b"%PDF-":
        raise SystemExit(f"{ASHBY_URL}: HTTP {status}, not fetched")
    text = pdf_text(body)
    if not ASHBY_NOTICE.search(text[:5000]):
        raise SystemExit("the edition's title page does not carry the estate's notice: not kept")
    edition_path().parent.mkdir(parents=True, exist_ok=True)
    edition_path().write_text(text, encoding="utf-8")
    log(f"{edition_path()}: {len(text):,} characters")
    return {"chars": len(text)}


# ------------------------------------------------------------------------------------------------ arXiv

_CYBER = re.compile(r"cybernet|viable system|requisite variety|autopoie|homeostat|stafford beer|ross ashby|"
                    r"good regulator|von foerster|gordon pask|conversation theory|cybersyn|syntegrity", re.I)  # fmt: skip
_ARXIV_PRIMARY = ("cs.MA", "eess.SY", "cs.SY")


def arxiv_meta_dir() -> Path:
    return paths.data_dir() / "sources" / "arxiv-cs-meta"


def arxiv_dir() -> Path:
    return root() / "arxiv-eprints"


def arxiv_family(licence_url: str) -> str | None:
    from nothingup.corpus.sources.arxiv_maths import family_of

    fam = family_of(licence_url)
    return fam.replace("maths-arxiv-", "cyber-arxiv-") if fam else None


def arxiv_priority(r: dict) -> int | None:
    """0 cybernetics by name, 1 primary cs.MA, 2 primary systems and control, None not this corpus (a primary-maths
    paper is the maths corpus's, never read twice)."""
    cats = (r.get("categories") or "").split()
    if not cats or cats[0].startswith("math"):
        return None
    if _CYBER.search(f"{r.get('title') or ''} {r.get('abstract') or ''}"):
        return 0
    if cats[0] == "cs.MA":
        return 1
    if cats[0] in ("eess.SY", "cs.SY"):
        return 2
    return None


def arxiv_records() -> list[dict]:
    """The open papers of this corpus, one an id (the last harvested version wins), by priority then id."""
    by_id: dict[str, dict] = {}
    for p in sorted(arxiv_meta_dir().glob("part-*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                fam, pri = arxiv_family(r.get("license") or ""), arxiv_priority(r)
                if fam and pri is not None:
                    by_id[r["id"]] = {**r, "family": fam, "priority": pri}
                else:
                    by_id.pop(r["id"], None)
    return sorted(by_id.values(), key=lambda r: (r["priority"], r["id"]))


def arxiv_path(arxiv_id: str) -> Path:
    return arxiv_dir() / (arxiv_id.replace("/", "_") + ".bin")


def fetch_arxiv(cap: int = CAP_BYTES, log=print) -> dict:
    """Each open paper's e-print not yet on the drive, cybernetics first, one request every three seconds; stops
    before the bytes on disk would pass the cap and says how many were left."""
    import urllib.request

    rs = arxiv_records()
    arxiv_dir().mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p in arxiv_dir().glob("*.bin"))
    got = failed = 0
    for i, r in enumerate(rs):
        p = arxiv_path(r["id"])
        if p.exists():
            continue
        req = urllib.request.Request(f"https://export.arxiv.org/e-print/{r['id']}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001
            failed += 1
            log(f"  failed {r['id']}: {str(e)[:80]}")
            time.sleep(ARXIV_INTERVAL_S)
            continue
        if total + len(data) > cap:
            log(f"stopped at the {cap / 1e9:.0f} GB cap: {total:,} bytes held, {len(rs) - i:,} papers not fetched")
            break
        p.write_bytes(data)
        total += len(data)
        got += 1
        if got % 200 == 0:
            log(f"  {got:,} fetched, {total / 1e9:.2f} GB (priority {r['priority']})")
        time.sleep(ARXIV_INTERVAL_S)
    return {"papers": len(rs), "fetched": got, "failed": failed, "bytes": total}


# ------------------------------------------------------------------------------------------------ the books


def _volume_head(title: str, s: dict, source: str, changes: str) -> str:
    return "\n".join([title, f"Source: {source}", f"Licence: {s['licence']}",
                      "Each piece opens with its title, authors, year, identifier and licence.",
                      f"Changes: {changes}"]) + "\n"  # fmt: skip


def family_books(key: str) -> tuple[list[BulkBook], dict[str, int]]:
    from nothingup.corpus.sources.arxiv_maths import paper_tex, piece_of, sources_of
    from nothingup.corpus.sources.open_maths import clean_pieces, pack

    s = FAMILIES[key]
    counts: dict[str, int] = {}
    if s["kind"] == "edition":
        p = edition_path()
        if not p.exists():
            return [], {"not fetched": 1}
        body = p.read_text(encoding="utf-8")
        kept, counts["left out for the evals"] = clean_pieces([body])
        if not kept:
            return [], counts
        head = _volume_head(s["name"], s, ASHBY_URL, "the PDF's text as pypdf reads it, fragments joined and page "
                            "numbers dropped; no words changed")  # fmt: skip
        return [BulkBook(ident="ashby-introduction-to-cybernetics", title=s["name"], authors=s["authors"],
                         language="en", published=1956, origin=ASHBY_URL, text=head + "\n" + kept[0] + "\n",
                         extra={"licence": s["licence"]})], counts  # fmt: skip
    pieces: list[tuple[str, str]] = []  # (batch, piece): a later fetch's papers make volumes of their own
    if s["kind"] == "arxiv":
        counts = {"papers": 0, "not fetched": 0, "pdf or no TeX": 0}
        for r in arxiv_records():
            if r["family"] != key:
                continue
            counts["papers"] += 1
            p = arxiv_path(r["id"])
            if not p.exists():
                counts["not fetched"] += 1
                continue
            files = sources_of(p.read_bytes())
            tex = paper_tex(files) if files else None
            if not tex:
                counts["pdf or no TeX"] += 1
                continue
            pieces.append((time.strftime("%Y%m%d", time.localtime(p.stat().st_mtime)), piece_of(r, tex)))
        source = "arXiv (https://arxiv.org), each paper's e-print as its authors posted it"
        changes = ("LaTeX sources joined by Nothing Up: \\input files put in place, comments and the preamble (but "
                   "for \\title and \\author) left out; no words changed")  # fmt: skip
    else:
        recs = [r for r in papers() if r["family"] == s["licence_family"]]
        counts["papers"] = len(recs)
        pieces = [(r.get("batch") or "20261128-0000", paper_piece(r)) for r in recs]
        source = "each paper's open copy (Europe PMC's XML or the publisher's or repository's PDF), found by OpenAlex"
        changes = "the paper's text as its XML or PDF gives it; figures, tables and reference lists of XML left out"
    batches: dict[str, list[str]] = {}
    for b, piece in pieces:
        batches.setdefault(b, []).append(piece)
    out, left = [], 0
    for b in sorted(batches):
        kept, n_left = clean_pieces(batches[b])
        left += n_left
        vols = pack(kept, TARGET_CHARS)
        for n, vol in enumerate(vols, 1):
            tail = f" · batch {b}, volume {n} of {len(vols)}"
            title = f"{s['name']}{tail} ({SNAPSHOT} snapshot)"
            out.append(BulkBook(ident=safe_id(f"{b}-{n:03d}"), title=title, authors=s["authors"], language="en",
                                published=None, origin="https://arxiv.org/" if s["kind"] == "arxiv" else
                                "https://openalex.org/", text=SEP.join([_volume_head(title, s, source, changes), *vol])
                                + "\n", extra={"pieces": len(vol)}))  # fmt: skip
    counts["left out for the evals"] = left
    if out:
        out[0].extra.update(counts)
    return out, counts


class Cybernetics:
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
    register_bulk(Cybernetics(_key))
del _key


# ------------------------------------------------------------------------------------------------ count, lists


def count() -> dict:
    from collections import Counter

    rs = arxiv_records()
    cands = candidates()
    return {"arxiv_papers": len(rs), "arxiv_by_family": dict(Counter(r["family"] for r in rs)),
            "arxiv_by_priority": dict(Counter(r["priority"] for r in rs)),
            "arxiv_abstract_chars": sum(len(r.get("abstract") or "") for r in rs),
            "openalex_candidates": len(cands), "openalex_by_topic": dict(Counter(w["topic"] for w in cands)),
            "papers_kept": dict(Counter(r["family"] for r in papers()))}  # fmt: skip


LISTS = {
    "lists/cybernetics-open-commercial-v1.csv": ("papers", False),
    "lists/cybernetics-open-nc-v1.csv": ("papers", True),
    "lists/cybernetics-arxiv-commercial-v1.csv": ("arxiv", False),
    "lists/cybernetics-arxiv-nc-v1.csv": ("arxiv", True),
}


def write_lists(log=print) -> dict[str, int]:
    """The house CSVs of the books the gate registered, strictly split into commercial vs NC (lab-only)."""
    import csv

    from nothingup.corpus import manifest

    order = list(FAMILIES)
    books = sorted((b for b in manifest.all_books() if b.source in FAMILIES),
                   key=lambda b: (order.index(b.source), b.id))  # fmt: skip
    out = {}
    for path, (kind, is_nc) in LISTS.items():
        kinds = (kind, "edition") if kind == "papers" else (kind,)
        rows = [
            b
            for b in books
            if FAMILIES[b.source]["kind"] in kinds and bool(FAMILIES[b.source].get("nc")) == is_nc
        ]
        if not rows:
            continue
        with paths.resolve(path).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["title", "author", "language", "family", "text"])
            for b in rows:
                w.writerow([b.title, b.author, "en", "Germanic", f"local:{b.id}"])
        out[path] = len(rows)
        log(f"{path}: {len(rows)} books")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="the VSM and cybernetics corpus: count, harvest, fetch, lists")
    ap.add_argument("what", choices=["count", "openalex", "papers", "editions", "arxiv", "lists"])
    a = ap.parse_args(argv)
    fn = {"count": count, "openalex": harvest_openalex, "papers": fetch_papers, "editions": fetch_editions,
          "arxiv": fetch_arxiv, "lists": write_lists}[a.what]  # fmt: skip
    print(json.dumps(fn(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
