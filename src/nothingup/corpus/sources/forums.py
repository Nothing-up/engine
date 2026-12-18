"""Intellectual forums, open peer review, and technical mailing lists as Library books.

Reads raw dumps fetched by `scripts/forums_fetch.py` under `data/sources/forums/<source>/`,
applies `plain_knowledge.scrub` (8-word benchmark-question decontamination), attaches per-volume
provenance and licence headers, and yields ~4M-char `BulkBook` volumes separated by
`\\n<eos>\\n<bos>\\n` for `thorp gather <key> --set modern --allow-unsigned`.

Strict licence-wall split (enforced at fetch and again at pack):
- Commercial-eligible (`wall == ""`, `credit` / `commercial_attributed` tier):
  - `for-se-maths-logic`      (CC BY-SA 4.0) — MathOverflow, Math SE, CSTheory SE
  - `for-se-sciences`         (CC BY-SA 4.0) — Sustainability SE (physics/chemistry/biology/astronomy already in `kno-stackexchange`)
  - `for-se-humanities-gov`   (CC BY-SA 4.0) — History, HSM, Philosophy, Economics, Politics, Law, Skeptics, Linguistics, Literature, Psychology (CogSci)
  - `for-open-peer-review`    (CC BY 4.0)    — eLife, F1000Research, PeerJ, PLOS open peer-review threads (ND/NC/unlicensed strictly excluded)
  - `for-biostars`            (CC BY 4.0)    — Biostars computational biology & genomics Q&A
- Research / Lab-only (`wall == LAB_ONLY`, `noncommercial` tier — NEVER mixed into Commercial):
  - `for-discourse-rust`        (CC BY-NC-SA 3.0)       — internals.rust-lang.org
  - `for-discourse-python`      (CC BY-NC-SA 3.0)       — discuss.python.org
  - `for-discourse-ethresearch` (CC BY-NC-SA 3.0)       — ethresear.ch
  - `for-ml-ietf`               (noncommercial-archive) — IETF BCP 78/79 mailing lists (ietf, tls, httpbis, quic, dnsop)
  - `for-ml-w3c`                (noncommercial-archive) — W3C public design lists (www-tag, public-webapps, www-style)
  - `for-ml-python`             (noncommercial-archive) — Python core mailing lists (python-dev, python-ideas)
  - `for-ml-lkml`               (noncommercial-archive) — Linux kernel architecture/design threads (lore.kernel.org, diffs stripped)
"""

from __future__ import annotations

import email
import email.header
import email.policy
import email.utils
import gzip
import html
import json
import mailbox
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
LAB_ONLY = "non-commercial: lab use only, never the commercial arm's models"

# Stack Exchange site slugs already ingested in `kno-stackexchange`, `kno-stackexchange-tech`,
# and `vert-*-stackexchange`. Never duplicate any of these in `for-se-*`.
ALREADY_HELD_SE_SITES: frozenset[str] = frozenset(
    {
        # kno-stackexchange-tech
        "engineering",
        "electronics",
        "cs",
        "stats",
        "gis",
        "dsp",
        "scicomp",
        # vert-*-stackexchange
        "robotics",
        "raspberrypi",
        "arduino",
        "gardening",
        "earthscience",
        "medicalsciences",
        "health",
        "bioinformatics",
        # kno-stackexchange (plain_knowledge.py)
        "physics",
        "chemistry",
        "biology",
        "astronomy",
        "space",
        "cooking",
        "diy",
    }
)

# Exact archive.org/download/stackexchange/<filename> archives per pack (all verified non-duplicate).
# Note: `physics`, `chemistry`, `biology`, and `astronomy` are already held in `kno-stackexchange`
# (110 volumes), so `for-se-sciences` retains only the non-duplicate `sustainability` slice.
SE_PACK_FILES: dict[str, tuple[str, ...]] = {
    "for-se-maths-logic": (
        "mathoverflow.net.7z",
        "math.stackexchange.com.7z",
        "cstheory.stackexchange.com.7z",
    ),
    "for-se-sciences": (
        "sustainability.stackexchange.com.7z",
    ),
    "for-se-humanities-gov": (
        "history.stackexchange.com.7z",
        "hsm.stackexchange.com.7z",
        "philosophy.stackexchange.com.7z",
        "economics.stackexchange.com.7z",
        "politics.stackexchange.com.7z",
        "law.stackexchange.com.7z",
        "skeptics.stackexchange.com.7z",
        "linguistics.stackexchange.com.7z",
        "literature.stackexchange.com.7z",
        "cogsci.stackexchange.com.7z",
    ),
}


def forums_root() -> Path:
    return paths.data_dir() / "sources" / "forums"


SOURCES: dict[str, dict[str, Any]] = {
    # ---- A. Commercial-eligible (`wall == ""`, `credit` tier) -----------------------------------------------
    "for-se-maths-logic": {
        "group": "se-maths-logic",
        "wing": "skills",
        "prefix": "for-semath-",
        "name": "Stack Exchange · Mathematics, MathOverflow & Theoretical CS",
        "authors": "Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (user contributions from mathoverflow.net, math, cstheory)",
        "url": "https://archive.org/details/stackexchange",
        "holds": "Research-level and university mathematics, proof reasoning, logic, and theoretical computer science Q&A",
        "wall": "",
    },
    "for-se-sciences": {
        "group": "se-sciences",
        "wing": "knowledge",
        "prefix": "for-sesci-",
        "name": "Stack Exchange · Sustainability & Applied Sciences",
        "authors": "Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (sustainability.stackexchange.com; physics/chemistry/biology/astronomy held in kno-stackexchange)",
        "url": "https://archive.org/details/stackexchange",
        "holds": "Sustainable energy, circular economy, ecology, water, agriculture and environmental systems Q&A",
        "wall": "",
    },
    "for-se-humanities-gov": {
        "group": "se-humanities-gov",
        "wing": "knowledge",
        "prefix": "for-sehum-",
        "name": "Stack Exchange · History, Philosophy, Economics, Law, Politics & Humanities",
        "authors": "Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (history, hsm, philosophy, economics, politics, law, skeptics, linguistics, literature, psychology)",
        "url": "https://archive.org/details/stackexchange",
        "holds": "History, history of science & mathematics, philosophy, economics, politics, law, skepticism, linguistics, literature and psychology Q&A",
        "wall": "",
    },
    "for-open-peer-review": {
        "group": "open-peer-review",
        "wing": "skills",
        "prefix": "for-peerrev-",
        "name": "Open Peer Review Threads (eLife, F1000Research, PeerJ & PLOS)",
        "authors": "Open-access peer reviewers, editors and scientific authors",
        "rights": "cc-by",
        "licence": "CC BY 4.0 / CC0 (verified per JATS XML article and sub-article; all ND, NC and unlicensed records excluded)",
        "url": "https://europepmc.org/",
        "holds": "Structured multi-turn scientific peer reviews, decision letters, eLife assessments and author responses",
        "wall": "",
    },
    "for-biostars": {
        "group": "biostars",
        "wing": "knowledge",
        "prefix": "for-biostars-",
        "name": "Biostars Bioinformatics & Computational Biology Q&A",
        "authors": "Biostars contributors",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Biostars public Q&A contributions)",
        "url": "https://www.biostars.org/",
        "holds": "Answered, positive-score computational biology, genomics, RNA-seq, phylogenetics and bioinformatics Q&A threads",
        "wall": "",
    },
    # ---- B. Research / Lab-only (`wall == LAB_ONLY`, `noncommercial` tier) ----------------------------------
    "for-discourse-rust": {
        "group": "discourse-rust",
        "wing": "skills",
        "prefix": "for-drust-",
        "name": "Rust Internals Forum (internals.rust-lang.org)",
        "authors": "Rust Internals contributors",
        "rights": "cc-by-nc-sa",
        "licence": "CC BY-NC-SA 3.0 (verified in /tos; non-commercial research only)",
        "url": "https://internals.rust-lang.org/",
        "holds": "Rust language design, RFCs, borrow checker, memory model, compiler architecture and type-system discussions",
        "wall": LAB_ONLY,
    },
    "for-discourse-python": {
        "group": "discourse-python",
        "wing": "skills",
        "prefix": "for-dpy-",
        "name": "Python Discussions Forum (discuss.python.org)",
        "authors": "Python Discussions contributors",
        "rights": "cc-by-nc-sa",
        "licence": "CC BY-NC-SA 3.0 (verified in /tos; non-commercial research only)",
        "url": "https://discuss.python.org/",
        "holds": "Python PEPs, CPython core development, typing, packaging, concurrency and language governance discussions",
        "wall": LAB_ONLY,
    },
    "for-discourse-ethresearch": {
        "group": "discourse-ethresearch",
        "wing": "skills",
        "prefix": "for-deth-",
        "name": "Ethereum Research Forum (ethresear.ch)",
        "authors": "ethresear.ch contributors",
        "rights": "cc-by-nc-sa",
        "licence": "CC BY-NC-SA 3.0 (verified in /tos; non-commercial research only)",
        "url": "https://ethresear.ch/",
        "holds": "Cryptography, zero-knowledge proofs, consensus protocols, mechanism design, auction theory and distributed systems discussions",
        "wall": LAB_ONLY,
    },
    "for-ml-ietf": {
        "group": "ml-ietf",
        "wing": "skills",
        "prefix": "for-mlietf-",
        "name": "IETF Technical Mailing Lists (ietf, tls, httpbis, quic, dnsop)",
        "authors": "IETF working group contributors",
        "rights": "noncommercial-archive",
        "licence": "IETF BCP 78/79 public technical archive (non-commercial research only)",
        "url": "https://mailarchive.ietf.org/",
        "holds": "Internet protocol engineering and standards discussions across IETF, TLS, HTTPbis, QUIC and DNSOP",
        "wall": LAB_ONLY,
    },
    "for-ml-w3c": {
        "group": "ml-w3c",
        "wing": "skills",
        "prefix": "for-mlw3c-",
        "name": "W3C Public Architecture & Standards Mailing Lists",
        "authors": "W3C working group and TAG contributors",
        "rights": "noncommercial-archive",
        "licence": "W3C public mailing-list archive (non-commercial research only)",
        "url": "https://lists.w3.org/Archives/Public/",
        "holds": "Web platform architecture, DOM/HTML/CSS standards and Technical Architecture Group (www-tag, public-webapps, www-style) design threads",
        "wall": LAB_ONLY,
    },
    "for-ml-python": {
        "group": "ml-python",
        "wing": "skills",
        "prefix": "for-mlpy-",
        "name": "Python Core Mailing Lists (python-dev & python-ideas)",
        "authors": "Python core developers and contributors",
        "rights": "noncommercial-archive",
        "licence": "Python Software Foundation public mailing-list archive (non-commercial research only)",
        "url": "https://mail.python.org/archives/",
        "holds": "Historical CPython core design, PEP debates, standard library architecture and language semantics threads",
        "wall": LAB_ONLY,
    },
    "for-ml-lkml": {
        "group": "ml-lkml",
        "wing": "skills",
        "prefix": "for-mllkml-",
        "name": "Linux Kernel Engineering Mailing Lists (lore.kernel.org)",
        "authors": "Linux kernel developers and maintainers",
        "rights": "noncommercial-archive",
        "licence": "Public kernel engineering mailing-list archive (non-commercial research only; raw diffs stripped)",
        "url": "https://lore.kernel.org/",
        "holds": "Linux kernel architecture, memory management and systems design discussions with raw patch diffs removed",
        "wall": LAB_ONLY,
    },
}

COMMERCIAL_SOURCES: tuple[str, ...] = tuple(k for k, v in SOURCES.items() if not v["wall"])
RESEARCH_SOURCES: tuple[str, ...] = tuple(k for k, v in SOURCES.items() if v["wall"])


def se_site_slug(filename: str) -> str:
    """Canonical short slug for an archive.org Stack Exchange `.7z` filename."""
    stem = Path(filename).name.removesuffix(".7z").lower()
    for suffix in (".stackexchange.com", ".net", ".com", ".org"):
        if stem.endswith(suffix):
            stem = stem.removesuffix(suffix)
            break
    return stem


# ------------------------------------------------------------------------------------------------ Packing

def _header(key: str, vol_title: str) -> str:
    s = SOURCES[key]
    return (
        f"# {vol_title}\n"
        f"Source: {s['name']} ({s['url']})\n"
        f"Licence: {s['licence']}\n"
        f"Converted to plain text by Nothing Up ({SNAPSHOT}), benchmark-decontaminated."
    )


def _pack_volumes(key: str, pieces: Iterable[str], *, published: int = 2026) -> Iterator[BulkBook]:
    s = SOURCES[key]
    buf: list[str] = []
    size = dropped_total = vol_n = 0

    def flush() -> BulkBook:
        nonlocal buf, size, dropped_total, vol_n
        vol_n += 1
        title = f"{s['name']} · volume {vol_n}"
        book = BulkBook(
            ident=safe_id(f"{vol_n:04d}"),
            title=title,
            authors=s["authors"],
            language="en",
            published=published,
            origin=s["url"],
            text=SEP.join([_header(key, title), *buf]) + "\n",
            extra={
                "pieces": len(buf),
                "left_out_for_evals": dropped_total,
                "group": s["group"],
                "wall": s["wall"],
            },
        )
        buf, size, dropped_total = [], 0, 0
        return book

    for raw_piece in pieces:
        cleaned, dropped = pk.scrub(raw_piece, min_chars=250)
        dropped_total += dropped
        if not cleaned:
            continue
        if len(cleaned) > TARGET_CHARS:
            paras = cleaned.split("\n\n")
            chunk: list[str] = []
            csize = 0
            for p in paras:
                if chunk and csize + len(p) > TARGET_CHARS // 2:
                    sub = "\n\n".join(chunk)
                    if buf and size + len(sub) > TARGET_CHARS:
                        yield flush()
                    buf.append(sub)
                    size += len(sub) + len(SEP)
                    chunk, csize = [], 0
                chunk.append(p)
                csize += len(p) + 2
            if chunk:
                sub = "\n\n".join(chunk)
                if buf and size + len(sub) > TARGET_CHARS:
                    yield flush()
                buf.append(sub)
                size += len(sub) + len(SEP)
            continue
        if buf and size + len(cleaned) > TARGET_CHARS:
            yield flush()
        buf.append(cleaned)
        size += len(cleaned) + len(SEP)
    if buf:
        yield flush()


# ------------------------------------------------------------------------------------------------ 1. Stack Exchange

SE_MIN_ANSWER_SCORE = 2
SE_MAX_ANSWERS = 4
SE_MIN_COMMENT_SCORE = 2
SE_MIN_COMMENT_CHARS = 100
SE_MAX_COMMENTS_PER_POST = 2


def se_archive_rows(archive: Path, xml_member: str = "Posts.xml") -> Iterator[dict[str, str]]:
    """Stream `<row>` attributes from `Posts.xml` or `Comments.xml` inside a Stack Exchange `.7z` archive."""
    tar = shutil.which("bsdtar") or shutil.which("tar")
    if tar is None:
        raise RuntimeError("no bsdtar or tar to read Stack Exchange 7z archives")
    proc = subprocess.Popen(
        [tar, "-xOf", str(archive), xml_member],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        for _, el in ET.iterparse(proc.stdout, events=("end",)):
            if el.tag == "row":
                yield dict(el.attrib)
                el.clear()
    except ET.ParseError:
        return
    finally:
        proc.stdout.close()
        proc.wait()


def se_threads_enhanced(
    rows: Iterable[dict[str, str]],
    *,
    comments: Iterable[dict[str, str]] | None = None,
    site_label: str = "",
    min_answer_score: int = SE_MIN_ANSWER_SCORE,
    max_answers: int = SE_MAX_ANSWERS,
) -> Iterator[str]:
    """Build clean Stack Exchange Q&A threads preserving LaTeX intact.

    Drops closed/deleted/negative-score questions and low-score stubs. Keeps accepted answers
    and positive-score answers (`>= min_answer_score`), plus optional substantive comments.
    """
    comments_by_post: dict[str, list[tuple[int, str]]] = defaultdict(list)
    if comments is not None:
        for c in comments:
            pid = c.get("PostId", "")
            cscore = int(c.get("Score") or 0)
            ctext = html.unescape(c.get("Text") or "").strip()
            if pid and cscore >= SE_MIN_COMMENT_SCORE and len(ctext) >= SE_MIN_COMMENT_CHARS:
                comments_by_post[pid].append((-cscore, ctext))

    # Store cleaned question text and drop unanswered/closed/negative questions immediately to bound RAM.
    questions: dict[str, tuple[str, str, str, str]] = {}
    answers: dict[str, list[tuple[int, int, str, str]]] = {}

    for r in rows:
        kind = r.get("PostTypeId")
        score = int(r.get("Score") or 0)
        if kind == "1":
            if score < 0 or r.get("ClosedDate") or r.get("DeletionDate") or not r.get("Title"):
                continue
            ans_count = r.get("AnswerCount")
            if ans_count is not None and ans_count.isdigit() and int(ans_count) == 0:
                continue
            qbody = pk.html_text(r.get("Body", ""))
            if len(qbody) < 40:
                continue
            tags = re.findall(r"<([^>]+)>", r.get("Tags") or "")
            tag_line = ", ".join(tags[:6])
            questions[r["Id"]] = (
                html.unescape(r["Title"]).strip(),
                qbody,
                r.get("AcceptedAnswerId", ""),
                tag_line,
            )
        elif kind == "2":
            pid = r.get("ParentId", "")
            q = questions.get(pid)
            if q is None:
                continue
            accepted = r["Id"] == q[2]
            if not (accepted or score >= min_answer_score):
                continue
            if accepted and score < 0:
                continue
            abody = pk.html_text(r.get("Body", ""))
            if len(abody) < 40:
                continue
            answers.setdefault(pid, []).append((0 if accepted else 1, -score, r["Id"], abody))

    for qid in sorted(answers, key=int):
        title, qbody, _, tag_line = questions[qid]
        ranked = sorted(answers[qid])[:max_answers]
        if not ranked:
            continue
        heading = f"== {title} =="
        meta_parts = [x for x in (site_label, f"Tags: {tag_line}" if tag_line else "") if x]
        sections = [heading]
        if meta_parts:
            sections.append(" · ".join(meta_parts))
        sections.append(qbody)

        q_comms = sorted(comments_by_post.get(qid, ()))[:SE_MAX_COMMENTS_PER_POST]
        if q_comms:
            sections.append(
                "=== Question Notes ===\n\n" + "\n".join(f"- {txt}" for _, txt in q_comms)
            )

        for is_not_acc, _, aid, abody in ranked:
            label = "=== Accepted Answer ===" if is_not_acc == 0 else "=== Answer ==="
            block = f"{label}\n\n{abody}"
            a_comms = sorted(comments_by_post.get(aid, ()))[:SE_MAX_COMMENTS_PER_POST]
            if a_comms:
                block += "\n\nNotes:\n" + "\n".join(f"- {txt}" for _, txt in a_comms)
            sections.append(block)

        yield "\n\n".join(sections)


def _se_dir_pieces(se_dir: Path) -> Iterator[str]:
    if not se_dir.exists():
        return
    for arch in sorted(se_dir.glob("*.7z")):
        slug = se_site_slug(arch.name)
        if slug in ALREADY_HELD_SE_SITES:
            continue
        # Only load comments for smaller archives (< 300 MB) to keep RAM bounded on math.SE (3.6 GB).
        comments = None
        if arch.stat().st_size < 300_000_000:
            comments = se_archive_rows(arch, "Comments.xml")
        yield from se_threads_enhanced(
            se_archive_rows(arch, "Posts.xml"),
            comments=comments,
            site_label=f"Stack Exchange: {slug}",
        )


# ------------------------------------------------------------------------------------------------ 2. Open Peer Review (JATS XML)

_ND_RE = re.compile(r"no\s*-?\s*deriv|\bby[\s_-]*nc[\s_-]*nd\b|\bby[\s_-]*nd\b|/by-nc-nd/|/by-nd/", re.I)
_NC_RE = re.compile(r"non\s*-?\s*commercial|\bby[\s_-]*nc\b|/by-nc", re.I)
_SA_RE = re.compile(r"share\s*-?\s*alike|\bby[\s_-]*sa\b|/by-sa", re.I)
_CC0_RE = re.compile(r"\bcc0\b|publicdomain/zero|public\s+domain", re.I)
_CCBY_RE = re.compile(
    r"creativecommons\.org/licenses/by(?:/|\b(?!-))|\bcc[\s_-]?by\b(?!\s*[-_\s]?(?:sa|nc|nd)\b)|creative\s+commons\s+attribution(?!\s*[-–—]?\s*share)",
    re.I,
)

_REVIEW_SUBARTICLE_TYPES: dict[str, str] = {
    "decision-letter": "Decision Letter",
    "editor-report": "Editor's Evaluation / Peer Review Summary",
    "referee-report": "Peer Review Report",
    "reviewer-report": "Peer Review Report",
    "author-comment": "Author Response",
    "reply": "Author Response",
}


def _strip_xml_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _xml_text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def classify_open_peer_review_licence(xml_text: str) -> str | None:
    """Strict commercial licence check for JATS XML open peer reviews.

    Parses `<permissions>` / `<license>` blocks across both the article and any `<sub-article>`.
    Hard-excludes ANY `ND`, `NC`, or unlicensed record. Returns `'cc0'` or `'cc-by'`, else `None`.
    """
    if not xml_text or "statpearls" in xml_text[:60_000].lower():
        return None
    lic_blocks = re.findall(
        r"<permissions\b.*?</permissions>|<license\b.*?</license>|<license\b[^>]*/>",
        xml_text,
        flags=re.S | re.I,
    )
    if not lic_blocks:
        return None
    blob = "\n".join(lic_blocks)
    # Hard reject if ANY licence/permissions block anywhere in the article or sub-articles mentions ND, NC, or SA.
    if _ND_RE.search(blob) or _NC_RE.search(blob) or _SA_RE.search(blob):
        return None
    if _CC0_RE.search(blob):
        return "cc0"
    if _CCBY_RE.search(blob):
        return "cc-by"
    return None


def _subarticle_paragraphs(sub: ET.Element) -> list[str]:
    out: list[str] = []
    body = sub.find(".//body")
    target = body if body is not None else sub
    for child in target:
        tag = _strip_xml_ns(child.tag)
        if tag == "sec":
            stitle = _xml_text(child.find("./title"))
            if stitle:
                out.append(f"### {stitle}")
            for p in child.findall(".//p"):
                txt = _xml_text(p)
                if len(txt) >= 20:
                    out.append(txt)
        elif tag == "p":
            txt = _xml_text(child)
            if len(txt) >= 20:
                out.append(txt)
        elif tag == "disp-quote":
            txt = _xml_text(child)
            if len(txt) >= 20:
                out.append(f"> {txt}")
    if not out:
        for p in target.findall(".//p"):
            txt = _xml_text(p)
            if len(txt) >= 20:
                out.append(txt)
    return out


def parse_jats_peer_review(xml_text: str) -> dict[str, Any] | None:
    """Parse a JATS XML record into a structured paper-context + peer-review dialogue dict.

    Returns `None` if licence fails commercial CC-BY/CC0 verification or if no substantive
    peer-review dialogue is present.
    """
    lic_kind = classify_open_peer_review_licence(xml_text)
    if lic_kind is None:
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    title = _xml_text(root.find(".//article-meta//article-title")) or _xml_text(root.find(".//article-title"))
    if not title:
        return None

    journal = _xml_text(root.find(".//journal-title")) or "Open-Access Journal"
    doi = ""
    for aid in root.findall(".//article-meta/article-id"):
        if aid.attrib.get("pub-id-type") == "doi" and aid.text:
            doi = aid.text.strip()
            break

    lic_el = root.find(".//article-meta//license")
    if lic_el is None:
        lic_el = root.find(".//license")
    lic_href = ""
    if lic_el is not None:
        for k, v in lic_el.attrib.items():
            if "href" in k.lower():
                lic_href = v
                break
    lic_str = lic_href or ("CC0 1.0" if lic_kind == "cc0" else "CC BY 4.0")

    abstract_text = ""
    assessment_text = ""
    for abs_el in root.findall(".//article-meta/abstract"):
        atype = (abs_el.attrib.get("abstract-type") or "").lower()
        txt = _xml_text(abs_el)
        if not txt:
            continue
        if atype in ("editor-assessment", "elife-assessment", "executive-summary") and not assessment_text:
            assessment_text = txt
        elif not atype and not abstract_text:
            abstract_text = txt

    turns: list[tuple[str, str]] = []
    if assessment_text and len(assessment_text) >= 80:
        turns.append(("eLife Assessment", assessment_text))

    for sub in root.findall(".//sub-article"):
        stype = (sub.attrib.get("article-type") or "").lower().strip()
        heading = _REVIEW_SUBARTICLE_TYPES.get(stype)
        if not heading:
            continue
        sub_title = _xml_text(sub.find(".//front-stub//article-title"))
        paras = _subarticle_paragraphs(sub)
        body = "\n\n".join(paras).strip()
        if len(body) < 120:
            continue
        label = f"{heading}: {sub_title}" if sub_title and sub_title.lower() not in heading.lower() else heading
        turns.append((label, body))

    dialogue_chars = sum(len(b) for _, b in turns)
    if not turns or dialogue_chars < 300:
        return None

    parts: list[str] = [f"== {title} =="]
    meta_bits = [x for x in (journal, f"DOI: {doi}" if doi else "", f"Licence: {lic_str}") if x]
    parts.append(" · ".join(meta_bits))
    if abstract_text:
        parts.append(f"## Abstract\n\n{abstract_text}")
    for label, body in turns:
        parts.append(f"## {label}\n\n{body}")

    return {
        "title": title,
        "journal": journal,
        "doi": doi,
        "licence": lic_str,
        "licence_kind": lic_kind,
        "turns": len(turns),
        "text": "\n\n".join(parts),
    }


def _open_peer_review_pieces(opr_dir: Path) -> Iterator[str]:
    if not opr_dir.exists():
        return
    seen_dois: set[str] = set()
    # 1. Pre-extracted JSONL records (written by forums_fetch.py with strict CC-BY/CC0 check)
    for jp in sorted(opr_dir.glob("*.jsonl")):
        with jp.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                # Strict allowlist commercial licence check on read (CC BY / CC0 only; no NC/ND/SA/unlicensed)
                lic = str(rec.get("licence") or rec.get("license") or "").strip()
                if not lic or _ND_RE.search(lic) or _NC_RE.search(lic) or _SA_RE.search(lic):
                    continue
                if not (_CC0_RE.search(lic) or _CCBY_RE.search(lic)):
                    continue
                doi = str(rec.get("doi") or "").strip().lower()
                if doi:
                    if doi in seen_dois:
                        continue
                    seen_dois.add(doi)
                txt = str(rec.get("text") or "").strip()
                if len(txt) >= 400:
                    yield txt
    # 2. Any raw JATS XML files directly on disk (skip _-prefixed scratch/clone dirs to avoid double counting)
    for xp in sorted(opr_dir.rglob("*.xml")):
        if any(part.startswith("_") for part in xp.relative_to(opr_dir).parts):
            continue
        try:
            xml_text = xp.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        parsed = parse_jats_peer_review(xml_text)
        if parsed is not None:
            doi = str(parsed.get("doi") or "").strip().lower()
            if doi:
                if doi in seen_dois:
                    continue
                seen_dois.add(doi)
            yield parsed["text"]


# ------------------------------------------------------------------------------------------------ 3. Biostars

def _biostars_pieces(bio_dir: Path) -> Iterator[str]:
    if not bio_dir.exists():
        return
    # Support Parquet (e.g. cannin/biostars_qa CC-BY-4.0)
    for pq_path in sorted(bio_dir.glob("*.parquet")):
        try:
            import pyarrow.parquet as pq

            rows = pq.read_table(pq_path).to_pylist()
        except Exception:  # noqa: BLE001
            continue
        for r in rows:
            q_title = str(r.get("title") or r.get("question_title") or "").strip()
            q_body = pk.html_text(str(r.get("INSTRUCTION") or r.get("question") or r.get("body") or ""))
            ans = pk.html_text(str(r.get("RESPONSE") or r.get("answer") or ""))
            score = r.get("vote_count")
            if score is not None:
                try:
                    if int(score) < 0:
                        continue
                except (TypeError, ValueError):
                    pass
            if len(q_body) < 30 or len(ans) < 50:
                continue
            head = f"== {q_title} ==" if q_title else "== Biostars Q&A =="
            tags = str(r.get("tags") or r.get("tag_val") or "").strip()
            meta = f"Biostars · Tags: {tags}" if tags else "Biostars · CC BY 4.0"
            yield f"{head}\n\n{meta}\n\n{q_body}\n\n=== Answer ===\n\n{ans}"

    # Support JSONL threads fetched from Biostars API / dumps
    for jp in sorted(bio_dir.glob("*.jsonl")):
        with jp.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if int(rec.get("score") or 0) < 0:
                    continue
                title = html.unescape(str(rec.get("title") or "")).strip()
                qbody = pk.html_text(str(rec.get("question") or rec.get("body") or ""))
                answers = rec.get("answers") or []
                if isinstance(answers, str):
                    answers = [answers]
                cleaned_ans = [pk.html_text(str(a)) for a in answers if len(pk.html_text(str(a))) >= 40]
                if not title or len(qbody) < 30 or not cleaned_ans:
                    continue
                parts = [f"== {title} ==", qbody, *(f"=== Answer ===\n\n{a}" for a in cleaned_ans[:4])]
                yield "\n\n".join(parts)


# ------------------------------------------------------------------------------------------------ 4. Discourse

_DISCOURSE_NC_SA_RE = re.compile(
    r"attribution-noncommercial-sharealike|cc[\s-]?by-nc-sa",
    re.I,
)
_DISCOURSE_TRIVIAL_CAT_RE = re.compile(
    r"\b(meta|announcements?|site feedback|off-topic|uncategorized|jobs?|events?)\b",
    re.I,
)
_DISCOURSE_ONEBOX_RE = re.compile(r"<aside\b[^>]*class=\"quote\"[^>]*>.*?</aside>", re.S | re.I)


def verify_discourse_tos(tos_html: str) -> bool:
    """Confirm a Discourse site's `/tos` page explicitly specifies CC BY-NC-SA."""
    return bool(_DISCOURSE_NC_SA_RE.search(tos_html or ""))


def _clean_discourse_cooked(cooked_html: str) -> str:
    # Remove nested Discourse quote boxes to avoid repeating prior posts verbatim
    stripped = _DISCOURSE_ONEBOX_RE.sub("", cooked_html or "")
    return pk.html_text(stripped)


def format_discourse_thread(
    topic: dict[str, Any],
    *,
    site_name: str = "",
    min_posts: int = 2,
    min_chars: int = 600,
) -> str | None:
    """Format a Discourse topic JSON payload into a clean multi-turn discussion.

    Applies quality filters: skips pinned/trivial announcements, poll-only topics,
    low-engagement stubs, and requires `>= min_posts` substantive posts.
    """
    if topic.get("pinned_globally") or topic.get("archived") and int(topic.get("posts_count") or 0) < min_posts:
        return None
    title = html.unescape(str(topic.get("title") or "")).strip()
    if not title or title.lower().startswith(("about the ", "welcome to ")):
        return None
    cat = str(topic.get("category_name") or "").strip()
    if cat and _DISCOURSE_TRIVIAL_CAT_RE.search(cat):
        return None

    posts = ((topic.get("post_stream") or {}).get("posts")) or topic.get("posts") or []
    turns: list[str] = []
    authors: set[str] = set()
    total_chars = 0

    for p in posts:
        # post_type 1 = regular user post (skip 2=moderator action, 3=small action, 4=whisper)
        if int(p.get("post_type") or 1) != 1:
            continue
        if p.get("deleted_at") or p.get("hidden"):
            continue
        raw_cooked = str(p.get("cooked") or "")
        # Skip poll-only posts
        if 'class="poll"' in raw_cooked and len(_clean_discourse_cooked(raw_cooked)) < 120:
            continue
        body = _clean_discourse_cooked(raw_cooked)
        if len(body) < 60:
            continue
        user = str(p.get("username") or p.get("name") or "participant").strip()
        created = str(p.get("created_at") or "")[:10]
        pnum = p.get("post_number") or (len(turns) + 1)
        authors.add(user)
        total_chars += len(body)
        date_part = f" ({created})" if created else ""
        turns.append(f"### Post {pnum} — @{user}{date_part}\n\n{body}")

    if len(turns) < min_posts or len(authors) < 2 or total_chars < min_chars:
        return None

    meta_parts = [x for x in (site_name, f"Category: {cat}" if cat else "") if x]
    header = [f"== {title} =="]
    if meta_parts:
        header.append(" · ".join(meta_parts))
    return "\n\n".join([*header, *turns])


def _discourse_pieces(disc_dir: Path, site_name: str) -> Iterator[str]:
    if not disc_dir.exists():
        return
    for jp in sorted(disc_dir.glob("*.jsonl")):
        with jp.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    topic = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                formatted = format_discourse_thread(topic, site_name=site_name)
                if formatted:
                    yield formatted


# ------------------------------------------------------------------------------------------------ 5. Mailing Lists (mbox / threads)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ANGLE_EMAIL_RE = re.compile(r"<[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}>")
_BOT_SENDER_RE = re.compile(
    r"(noreply|no-reply|dependabot|github-actions|gitlab-ci|kernel test robot|lkp@intel|"
    r"syzbot|patchwork|buildbot|bugzilla|mailman-owner|internet-drafts@ietf|iesg-secretary|"
    r"datatracker|cron daemon|automated)",
    re.I,
)
_BOT_SUBJECT_RE = re.compile(
    r"^(\[?(git|svn|cvs|ci|buildbot|bugzilla|new bug|pr|pull request|ann|digest)\b|"
    r"i-d action:|last call:|document action:|weekly summary|digest, vol)",
    re.I,
)
_ON_WROTE_RE = re.compile(
    r"^(On\s+.{5,160}\bwrote:|In\s+(?:article|message)\s+<[^>]+>|"
    r"Le\s+.{5,120}\ba\s+[eé]crit\s*:|Am\s+.{5,120}\bschrieb\s+.+:)\s*$",
    re.I,
)
_ORIG_MSG_RE = re.compile(
    r"^(?:-----Original Message-----|_____+\s*From:|From:\s+.+@.+<[^>]+>\s*$)",
    re.I,
)
_LIST_FOOTER_RE = re.compile(
    r"^(?:Unsubscribe:|To unsubscribe|Mailing list:|"
    r"https?://mail\.python\.org/mailman|https?://www\.ietf\.org/mailman|"
    r"https?://lists\.w3\.org/|"
    r"_{40,}$)",
    re.I,
)
_GIT_TRAILER_RE = re.compile(
    r"^(Signed-off-by|Reviewed-by|Acked-by|Tested-by|Reported-by|Suggested-by|"
    r"Co-developed-by|Fixes|Link|Closes|Change-Id|Cc|From|Message-Id|Base-commit):\s+",
    re.I,
)
_DIFFSTAT_LINE_RE = re.compile(r"^\s*[\w./-]+\s+\|\s+\d+\s+[+-]+\s*$")
_DIFFSTAT_SUMMARY_RE = re.compile(r"^\s*\d+\s+files?\s+changed,\s+\d+\s+(?:insertions?|deletions?)", re.I)


def strip_pii(text: str) -> str:
    """Remove raw email addresses from mailing-list prose for PII hygiene."""
    out = _ANGLE_EMAIL_RE.sub("", text or "")
    out = _EMAIL_RE.sub("[redacted-email]", out)
    return out


def clean_sender_name(from_header: str) -> str:
    """Extract display name only from a `From:` header, never emitting raw email addresses."""
    if not from_header:
        return "Participant"
    try:
        decoded = str(email.header.make_header(email.header.decode_header(from_header)))
    except Exception:  # noqa: BLE001
        decoded = from_header
    name, addr = email.utils.parseaddr(decoded)
    name = name.strip().strip('"').strip("'").strip()
    if name and "@" not in name:
        return name
    if addr and "@" in addr:
        local = addr.split("@", 1)[0]
        cleaned = re.sub(r"[._+-]+", " ", local).strip()
        return cleaned.title() if cleaned else "Participant"
    return "Participant"


def clean_email_body(raw_body: str, *, strip_patches: bool = False) -> str:
    """Clean a mailing-list message body: strip quotes, signatures, list footers, PII, and optional diffs."""
    if not raw_body:
        return ""
    text = raw_body.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    out: list[str] = []
    in_diff = False

    for i, line in enumerate(lines):
        s = line.strip()

        # Standard signature delimiter `-- ` or mailing-list footer -> stop reading message
        if line == "-- " or s == "--" or _LIST_FOOTER_RE.match(s):
            break
        if _ORIG_MSG_RE.match(s) and out:
            break

        # Diff / patch stripping (LKML and inline patches)
        if strip_patches:
            if (
                s.startswith("diff --git ")
                or s.startswith("Index: ")
                or (s.startswith("--- a/") and i + 1 < len(lines) and lines[i + 1].startswith("+++ b/"))
            ):
                in_diff = True
                continue
            if in_diff:
                if (
                    s.startswith(("+++ ", "--- ", "@@ ", "index ", "new file ", "deleted file ", "similarity ", "rename "))
                    or line.startswith(("+", "-", " "))
                    or not s
                ):
                    continue
                in_diff = False
            if _DIFFSTAT_LINE_RE.match(line) or _DIFFSTAT_SUMMARY_RE.match(line):
                continue
            if _GIT_TRAILER_RE.match(s):
                continue
            if s == "---" and any(
                _DIFFSTAT_LINE_RE.match(nxt) or nxt.startswith("diff --git ")
                for nxt in lines[i + 1 : i + 12]
            ):
                in_diff = True
                continue

        # Strip quoted reply lines (`>`, `|`) and attribution lead-ins (`On ... wrote:`)
        if s.startswith(">"):
            continue
        if _ON_WROTE_RE.match(s):
            continue
        # Multi-line "On Tue, Jan 1, 2024 at 10:00 AM Alice <a@b.com>\nwrote:"
        if s.startswith("On ") and i + 1 < len(lines) and lines[i + 1].strip().lower().endswith("wrote:"):
            continue
        if s.lower() == "wrote:":
            continue

        out.append(line.rstrip())

    joined = "\n".join(out)
    joined = strip_pii(joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined


@dataclass
class MailMessage:
    message_id: str
    in_reply_to: str
    references: list[str]
    subject: str
    sender_name: str
    sender_raw: str
    date_iso: str
    body: str
    list_name: str = ""
    date_sort: str = ""


def _norm_msgid(raw: str | None) -> str:
    if not raw:
        return ""
    m = re.search(r"<([^>\s]+)>", raw)
    return (m.group(1) if m else raw.strip()).lower()


def _parse_references(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [m.lower() for m in re.findall(r"<([^>\s]+)>", raw)]


def _decode_header(val: str | None) -> str:
    if not val:
        return ""
    try:
        return str(email.header.make_header(email.header.decode_header(val))).strip()
    except Exception:  # noqa: BLE001
        return str(val).strip()


def _extract_plain_payload(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = (part.get_content_type() or "").lower()
            disp = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            if ctype == "text/plain":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
        for part in msg.walk():
            if (part.get_content_type() or "").lower() == "text/html":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    return pk.html_text(payload.decode(charset, errors="replace"))
        return ""
    payload = msg.get_payload(decode=True)
    if payload is None:
        return str(msg.get_payload() or "")
    charset = msg.get_content_charset() or "utf-8"
    text = payload.decode(charset, errors="replace")
    if (msg.get_content_type() or "").lower() == "text/html":
        return pk.html_text(text)
    return text


def _date_iso(raw_date: str | None) -> tuple[str, str]:
    """Return `(YYYY-MM-DD, YYYY-MM-DDTHH:MM:SS)` for display and chronological ordering."""
    if not raw_date:
        return "", ""
    try:
        dt = email.utils.parsedate_to_datetime(raw_date)
        if dt.tzinfo is not None:

            dt = dt.astimezone(UTC)
        return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:  # noqa: BLE001
        m = re.search(r"\b(19\d{2}|20\d{2})\b", str(raw_date))
        y = m.group(1) if m else ""
        return y, y


def is_automated_message(sender_raw: str, subject: str, headers: dict[str, str] | None = None) -> bool:
    """Detect automated bot, CI, digest, or notification messages."""
    if _BOT_SENDER_RE.search(sender_raw or ""):
        return True
    if _BOT_SUBJECT_RE.search(subject or ""):
        return True
    if headers:
        auto = (headers.get("auto-submitted") or "").lower()
        if auto and auto != "no":
            return True
    return False


def parse_mbox_messages(
    mbox_path: Path,
    *,
    list_name: str = "",
    strip_patches: bool = False,
) -> list[MailMessage]:
    """Parse an `.mbox`, `.mail`, or `.mbox.gz` file into cleaned `MailMessage` objects."""
    if not mbox_path.exists():
        return []
    tmp_file: Path | None = None
    open_path = mbox_path
    if mbox_path.suffix == ".gz":
        with tempfile.NamedTemporaryFile(suffix=".mbox", delete=False) as tf:
            tmp_file = Path(tf.name)
            with gzip.open(mbox_path, "rb") as gz:
                shutil.copyfileobj(gz, tf)
        open_path = tmp_file

    msgs: list[MailMessage] = []
    mb = None
    try:
        mb = mailbox.mbox(str(open_path), create=False)
        for raw_msg in mb:
            sender_raw = _decode_header(raw_msg.get("From"))
            subject = _decode_header(raw_msg.get("Subject"))
            headers_map = {k.lower(): str(v) for k, v in raw_msg.items()}
            if is_automated_message(sender_raw, subject, headers_map):
                continue
            mid = _norm_msgid(raw_msg.get("Message-ID") or raw_msg.get("Message-Id"))
            if not mid:
                continue
            irt = _norm_msgid(raw_msg.get("In-Reply-To"))
            refs = _parse_references(raw_msg.get("References"))
            raw_body = _extract_plain_payload(raw_msg)
            body = clean_email_body(raw_body, strip_patches=strip_patches)
            if len(body) < 80:
                continue
            d_iso, d_sort = _date_iso(raw_msg.get("Date"))
            msgs.append(
                MailMessage(
                    message_id=mid,
                    in_reply_to=irt,
                    references=refs,
                    subject=re.sub(r"^(?:(?:Re|Fwd|Aw):\s*)+", "", subject, flags=re.I).strip() or subject,
                    sender_name=clean_sender_name(sender_raw),
                    sender_raw=sender_raw,
                    date_iso=d_iso,
                    date_sort=d_sort,
                    body=body,
                    list_name=list_name,
                )
            )
    except Exception:  # noqa: BLE001
        pass
    finally:
        if mb is not None:
            mb.close()
        if tmp_file is not None:
            tmp_file.unlink(missing_ok=True)
    return msgs


def reconstruct_threads(
    messages: Iterable[MailMessage],
    *,
    min_turns: int = 2,
    min_chars: int = 500,
    single_post_min_chars: int = 1200,
) -> Iterator[str]:
    """Reconstruct threaded mailing-list discussions via `Message-ID` / `In-Reply-To` / `References`.

    Deduplicates by `Message-ID`, links each message to its root ancestor (protecting against
    cycles), orders turns chronologically within each thread, and emits clean multi-turn prose.
    """
    by_id: dict[str, MailMessage] = {}
    for m in messages:
        if m.message_id and m.message_id not in by_id:
            by_id[m.message_id] = m

    parent_of: dict[str, str] = {}
    for mid, m in by_id.items():
        if m.in_reply_to and m.in_reply_to in by_id and m.in_reply_to != mid:
            parent_of[mid] = m.in_reply_to
        else:
            for ref in reversed(m.references):
                if ref in by_id and ref != mid:
                    parent_of[mid] = ref
                    break

    def find_root(mid: str) -> str:
        seen: set[str] = set()
        cur = mid
        while cur in parent_of and cur not in seen:
            seen.add(cur)
            cur = parent_of[cur]
        return cur

    threads: dict[str, list[MailMessage]] = defaultdict(list)
    for mid, m in by_id.items():
        threads[find_root(mid)].append(m)

    for root_id in sorted(threads):
        items = sorted(
            threads[root_id],
            key=lambda x: (0 if x.message_id == root_id else 1, x.date_sort or x.date_iso or "9999-99-99", x.message_id),
        )
        total_chars = sum(len(x.body) for x in items)
        if len(items) < min_turns:
            if not (len(items) == 1 and total_chars >= single_post_min_chars):
                continue
        if total_chars < min_chars:
            continue

        root_msg = by_id.get(root_id, items[0])
        subj = strip_pii(root_msg.subject or items[0].subject or "Technical Discussion").strip()
        dates = [x.date_iso for x in items if x.date_iso]
        date_span = f"{dates[0]} to {dates[-1]}" if len(dates) >= 2 and dates[0] != dates[-1] else (dates[0] if dates else "")
        meta = " · ".join(x for x in (root_msg.list_name, date_span, f"{len(items)} messages") if x)

        parts = [f"== {subj} =="]
        if meta:
            parts.append(meta)
        for idx, m in enumerate(items, 1):
            dpart = f" ({m.date_iso})" if m.date_iso else ""
            parts.append(f"### Turn {idx} — {m.sender_name}{dpart}\n\n{m.body}")
        yield "\n\n".join(parts)


def _ml_dir_pieces(ml_dir: Path, *, strip_patches: bool = False) -> Iterator[str]:
    if not ml_dir.exists():
        return
    # Group mbox/mail/mbox.gz files by immediate list subdirectory so cross-month threads stitch together.
    subdirs = [p for p in sorted(ml_dir.iterdir()) if p.is_dir()]
    dirs_to_scan = subdirs if subdirs else [ml_dir]
    if dirs_to_scan:
        for list_dir in dirs_to_scan:
            all_msgs: list[MailMessage] = []
            for p in sorted(list_dir.iterdir()):
                if p.is_file() and (p.suffix in (".mbox", ".mail") or p.name.endswith(".mbox.gz")):
                    all_msgs.extend(
                        parse_mbox_messages(p, list_name=list_dir.name, strip_patches=strip_patches)
                    )
            if all_msgs:
                yield from reconstruct_threads(all_msgs)
            # Also support pre-parsed JSONL messages (e.g. W3C Hypermail HTML archives)
            for jp in sorted(list_dir.glob("*.jsonl")):
                j_msgs: list[MailMessage] = []
                with jp.open(encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            d = json.loads(line)
                        except Exception:  # noqa: BLE001
                            continue
                        sender_raw = str(d.get("from") or "")
                        subject = str(d.get("subject") or "")
                        if is_automated_message(sender_raw, subject):
                            continue
                        body = clean_email_body(str(d.get("body") or ""), strip_patches=strip_patches)
                        if len(body) < 80:
                            continue
                        d_iso, d_sort = _date_iso(str(d.get("date") or ""))
                        if not d_iso and d.get("date"):
                            d_iso = str(d.get("date"))[:10]
                            d_sort = str(d.get("date"))[:19]
                        j_msgs.append(
                            MailMessage(
                                message_id=_norm_msgid(d.get("message_id")),
                                in_reply_to=_norm_msgid(d.get("in_reply_to")),
                                references=[_norm_msgid(x) for x in (d.get("references") or []) if _norm_msgid(x)],
                                subject=re.sub(r"^(?:(?:Re|Fwd|Aw):\s*)+", "", subject, flags=re.I).strip() or subject,
                                sender_name=clean_sender_name(sender_raw),
                                sender_raw=sender_raw,
                                date_iso=d_iso,
                                date_sort=d_sort,
                                body=body,
                                list_name=str(d.get("list_name") or list_dir.name),
                            )
                        )
                if j_msgs:
                    yield from reconstruct_threads(j_msgs)


# ------------------------------------------------------------------------------------------------ Dispatch & Registration

def _pieces_for_key(key: str) -> Iterator[str]:
    fr = forums_root()
    if key in SE_PACK_FILES:
        return _se_dir_pieces(fr / SOURCES[key]["group"])
    if key == "for-open-peer-review":
        return _open_peer_review_pieces(fr / "open-peer-review")
    if key == "for-biostars":
        return _biostars_pieces(fr / "biostars")
    if key == "for-discourse-rust":
        return _discourse_pieces(fr / "discourse-rust", "Rust Internals (internals.rust-lang.org)")
    if key == "for-discourse-python":
        return _discourse_pieces(fr / "discourse-python", "Python Discussions (discuss.python.org)")
    if key == "for-discourse-ethresearch":
        return _discourse_pieces(fr / "discourse-ethresearch", "Ethereum Research (ethresear.ch)")
    if key == "for-ml-ietf":
        return _ml_dir_pieces(fr / "ml-ietf", strip_patches=False)
    if key == "for-ml-w3c":
        return _ml_dir_pieces(fr / "ml-w3c", strip_patches=False)
    if key == "for-ml-python":
        return _ml_dir_pieces(fr / "ml-python", strip_patches=False)
    if key == "for-ml-lkml":
        return _ml_dir_pieces(fr / "ml-lkml", strip_patches=True)
    return iter(())


class ForumSource:
    unsigned = True

    def __init__(self, key: str, meta: dict[str, Any]):
        self.key = key
        self.meta = meta
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_: Any) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        seen = 0
        for idx, book in enumerate(_pack_volumes(self.key, _pieces_for_key(self.key)), 1):
            if idx <= offset:
                continue
            yield book
            seen += 1
            if limit is not None and seen >= limit:
                return


for _k, _m in SOURCES.items():
    register_bulk(ForumSource(_k, _m))
del _k, _m


# ------------------------------------------------------------------------------------------------ CLI Summary

def count(keys: Iterable[str] | None = None, log=print) -> dict[str, dict[str, Any]]:
    """Count volumes, documents (pieces), characters, and estimated tokens for each forum source."""
    out: dict[str, dict[str, Any]] = {}
    for key in (keys or SOURCES):
        vols = chars = pieces = dropped = 0
        for b in _pack_volumes(key, _pieces_for_key(key)):
            vols += 1
            chars += len(b.text)
            pieces += int(b.extra.get("pieces") or 0)
            dropped += int(b.extra.get("left_out_for_evals") or 0)
        s = SOURCES[key]
        tier = "research (LAB_ONLY)" if s["wall"] else "commercial (credit)"
        out[key] = {
            "volumes": vols,
            "documents": pieces,
            "chars": chars,
            "est_tokens": int(chars * 0.25),
            "left_out_for_evals": dropped,
            "rights": s["rights"],
            "tier": tier,
        }
        log(
            f"{key:26s} | {tier:20s} | rights={s['rights']:21s} | "
            f"vols={vols:4d} | docs={pieces:7,d} | chars={chars:12,d} | ~tok={int(chars * 0.25):11,d} | eval_drop={dropped:,d}"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Intellectual forums, open peer review & mailing lists corpus summary")
    ap.add_argument("what", choices=["count", "list"])
    ap.add_argument("--source", default="", help="Single source key (default: all)")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    if args.what == "list":
        for k, s in SOURCES.items():
            tier = "LAB_ONLY" if s["wall"] else "COMMERCIAL"
            print(f"{k:26s}  {tier:10s}  wing={s['wing']:10s}  rights={s['rights']}")
        return 0
    selected = [args.source] if args.source else list(SOURCES)
    res = count(selected, log=(lambda *_: None) if args.as_json else print)
    if args.as_json:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
