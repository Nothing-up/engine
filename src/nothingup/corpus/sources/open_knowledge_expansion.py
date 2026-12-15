"""Open knowledge, formal proof, technical standards & ANZ sovereign corpus expansion (15 December 2026).

Reads raw repositories, dumps, XML trees and JSONL exports fetched by `scripts/expansion_fetch.py` under
`<data_dir>/sources/expansion/<group>/`, verifies each item's licence strictly, applies `plain_knowledge.scrub`
(8-word benchmark-question decontamination), attaches per-volume provenance and licence headers, and yields
~4M-char `BulkBook` volumes separated by `\\n<eos>\\n<bos>\\n` for `thorp gather <key> --set modern --allow-unsigned`.

Strict licence-wall separation (enforced at fetch AND again at pack):
- Commercial-eligible (`wall == ""`):
  - `tool-rust-rfcs`     (MIT / Apache-2.0)    — Official Rust language & library design RFCs (`rust-lang/rfcs`)
  - `maths-isabelle-afp` (BSD-3-Clause)        — Isabelle Archive of Formal Proofs (BSD entries ONLY; LGPL excluded)
  - `maths-oeis`         (CC BY-SA 4.0)        — Online Encyclopedia of Integer Sequences (definitions, terms, formulas)
  - `sci-nasa-ntrs`      (US Gov PD)           — NASA Technical Reports Server (public-domain / US Gov works ONLY)
  - `sci-nist-pubs`      (US Gov PD)           — NIST Special Publications & FIPS (US Gov public domain)
  - `gov-nz-legislation` (Public Domain NZ)    — New Zealand Legislation Acts & Bills XML (NZ Copyright Act 1994 s 27)
  - `gov-au-pc-reports`  (CC BY 4.0)           — Australian Productivity Commission final inquiry & research reports
  - `kno-wiktionary`     (CC BY-SA 4.0)        — Direct English Wiktionary XML dump (definitions, etymologies, usage)
- Research / Lab-only (`wall == LAB_ONLY` — NEVER mixed into Commercial):
  - `kno-mit-ocw`        (CC BY-NC-SA 4.0)     — MIT OpenCourseWare lecture notes, problem sets & worked solutions
"""

from __future__ import annotations

import bz2
import gzip
import html
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
LAB_ONLY = "non-commercial: lab use only, never the commercial arm's models"


def expansion_root() -> Path:
    return paths.data_dir() / "sources" / "expansion"


SOURCES: dict[str, dict[str, Any]] = {
    # ---- Commercial-clean & commercial-attributed (`wall == ""`) --------------------------------------------
    "tool-rust-rfcs": {
        "group": "rust-rfcs",
        "wing": "skills",
        "land": "mixed",
        "prefix": "exp-rustrfc-",
        "name": "Rust Language & Library RFCs (rust-lang/rfcs)",
        "authors": "Rust Project RFC authors",
        "publisher": "Rust Project (rust-lang/rfcs)",
        "rights": "apache-2.0",
        "licence": "Dual-licensed MIT or Apache-2.0 (rust-lang/rfcs LICENSE-MIT & LICENSE-APACHE)",
        "url": "https://github.com/rust-lang/rfcs",
        "holds": "Accepted Rust design RFCs: memory model, async, traits, const generics, cargo, standard library and compiler design rationales",
        "wall": "",
    },
    "maths-isabelle-afp": {
        "group": "isabelle-afp",
        "wing": "skills",
        "land": "mixed",
        "prefix": "exp-afp-",
        "name": "Isabelle Archive of Formal Proofs (BSD-3-Clause subset)",
        "authors": "Isabelle AFP contributors (named per entry)",
        "publisher": "Archive of Formal Proofs (TU Munich / Isabelle)",
        "rights": "bsd-3-clause",
        "licence": "BSD-3-Clause (verified per AFP entry metadata; LGPL entries strictly excluded)",
        "url": "https://www.isa-afp.org/",
        "holds": "Machine-checked Isabelle/HOL formal mathematics, logic, algorithms and verification proofs under BSD-3-Clause",
        "wall": "",
    },
    "maths-oeis": {
        "group": "oeis",
        "wing": "skills",
        "land": "mixed",
        "prefix": "exp-oeis-",
        "name": "OEIS · Online Encyclopedia of Integer Sequences",
        "authors": "OEIS contributors (The OEIS Foundation)",
        "publisher": "The OEIS Foundation (oeis.org)",
        "rights": "cc-by-sa-4.0",
        "licence": "CC BY-SA 4.0 (The OEIS End-User License Agreement)",
        "url": "https://oeis.org/",
        "holds": "Integer sequence definitions, initial terms, mathematical formulas, recurrences and cross-references",
        "wall": "",
    },
    "sci-nasa-ntrs": {
        "group": "nasa-ntrs",
        "wing": "knowledge",
        "land": "north-america",
        "prefix": "exp-nasa-",
        "name": "NASA Technical Reports Server (US Gov Public Domain)",
        "authors": "NASA authors and civil servants",
        "publisher": "NASA Scientific and Technical Information Program (NTRS)",
        "rights": "public-domain-us-gov",
        "licence": "Public domain (17 U.S.C. § 105 United States Government works; third-party copyrighted items excluded)",
        "url": "https://ntrs.nasa.gov/",
        "holds": "NASA technical reports, memoranda, systems engineering handbooks, aerospace, propulsion, robotics and earth-science studies",
        "wall": "",
    },
    "sci-nist-pubs": {
        "group": "nist-pubs",
        "wing": "knowledge",
        "land": "north-america",
        "prefix": "exp-nist-",
        "name": "NIST Special Publications & FIPS (US Gov Public Domain)",
        "authors": "National Institute of Standards and Technology",
        "publisher": "National Institute of Standards and Technology (NIST)",
        "rights": "public-domain-us-gov",
        "licence": "Public domain (17 U.S.C. § 105 United States Government works)",
        "url": "https://csrc.nist.gov/publications",
        "holds": "NIST Special Publications (SP 800-series, SP 1800-series, AI RMF), FIPS cryptography & security standards and engineering guides",
        "wall": "",
    },
    "gov-nz-legislation": {
        "group": "nz-legislation",
        "wing": "knowledge",
        "land": "commonwealth-other",
        "prefix": "exp-nzleg-",
        "name": "New Zealand Legislation (Acts & Bills XML)",
        "authors": "New Zealand Parliament / Parliamentary Counsel Office",
        "publisher": "New Zealand Parliamentary Counsel Office (legislation.govt.nz)",
        "rights": "public-domain-nz",
        "licence": "No copyright: New Zealand Copyright Act 1994, s 27",
        "url": "https://www.legislation.govt.nz/",
        "holds": "Official XML text of New Zealand Acts of Parliament and Bills from the Parliamentary Counsel Office bulk subscribe archive",
        "wall": "",
    },
    "gov-au-pc-reports": {
        "group": "au-pc-reports",
        "wing": "knowledge",
        "land": "australia",
        "prefix": "exp-aupc-",
        "name": "Australian Productivity Commission Final Reports",
        "authors": "Productivity Commission (Commonwealth of Australia)",
        "publisher": "Productivity Commission (Commonwealth of Australia)",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Commonwealth of Australia; Coat of Arms, logos and third-party submissions excluded)",
        "url": "https://www.pc.gov.au/inquiries/completed",
        "holds": "Completed Australian Productivity Commission inquiry and research reports: economic modelling, policy analysis and recommendations",
        "wall": "",
    },
    "kno-wiktionary": {
        "group": "wiktionary",
        "wing": "knowledge",
        "land": "mixed",
        "prefix": "exp-wikt-",
        "name": "English Wiktionary (Definitions, Etymologies & Usage)",
        "authors": "Wiktionary contributors",
        "publisher": "Wikimedia Foundation (en.wiktionary.org)",
        "rights": "cc-by-sa-4.0",
        "licence": "CC BY-SA 4.0 (and GFDL)",
        "url": "https://en.wiktionary.org/",
        "holds": "Structured English Wiktionary entries: parts of speech, definitions, etymologies, synonyms and usage examples from official XML dumps",
        "wall": "",
    },
    # ---- Research / Lab-only (`wall == LAB_ONLY`) -----------------------------------------------------------
    "kno-mit-ocw": {
        "group": "mit-ocw",
        "wing": "knowledge",
        "land": "north-america",
        "prefix": "exp-mitocw-",
        "name": "MIT OpenCourseWare (Lecture Notes & Problem Sets)",
        "authors": "MIT faculty and OpenCourseWare contributors",
        "publisher": "Massachusetts Institute of Technology (MIT OpenCourseWare)",
        "rights": "cc-by-nc-sa-4.0",
        "licence": "CC BY-NC-SA 4.0 (non-commercial research only: lab use only, never commercial builds)",
        "url": "https://ocw.mit.edu/",
        "holds": "MIT university course syllabi, lecture notes, problem sets, exams and worked solutions across STEM, CS and economics",
        "wall": LAB_ONLY,
    },
}

COMMERCIAL_SOURCES: tuple[str, ...] = tuple(k for k, v in SOURCES.items() if not v["wall"])
RESEARCH_SOURCES: tuple[str, ...] = tuple(k for k, v in SOURCES.items() if v["wall"])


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
        cleaned, dropped = pk.scrub(raw_piece, min_chars=180)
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


# ------------------------------------------------------------------------------------------------ 1. Rust RFCs


_RFC_META_LINE = re.compile(r"^\s*-\s*([A-Za-z][A-Za-z0-9 _-]+):\s*(.+)$")


def verify_rust_rfcs_license(repo_dir: Path) -> bool:
    """Confirm `rust-lang/rfcs` carries MIT and/or Apache-2.0 licence files and no NC/ND/GPL terms."""
    found = False
    for name in ("LICENSE-APACHE", "LICENSE-MIT", "LICENSE", "LICENSE.md", "LICENSE.txt"):
        p = repo_dir / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"non-?commercial|no-?deriv|gnu general public license", txt, re.I):
            return False
        if re.search(r"apache license.{0,40}2\.0|permission is hereby granted, free of charge", txt, re.I | re.S):
            found = True
    return found


def format_rust_rfc(md_path: Path) -> str | None:
    """Clean one Rust RFC Markdown file, keeping metadata header, rationale, guide, and code blocks intact."""
    raw = md_path.read_text(encoding="utf-8", errors="replace").strip()
    if len(raw) < 300:
        return None
    # Strip HTML comments
    cleaned = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) < 250:
        return None
    stem = md_path.stem
    first_heading = next(
        (ln.lstrip("# ").strip() for ln in cleaned.splitlines() if ln.strip().startswith("#")),
        stem,
    )
    return f"== Rust RFC {stem}: {first_heading} ==\nSource file: text/{md_path.name} · Licence: MIT / Apache-2.0\n\n{cleaned}"


def _rust_rfcs_pieces(base: Path) -> Iterator[str]:
    repo_dir = base / "repo"
    if not repo_dir.exists() or not verify_rust_rfcs_license(repo_dir):
        return
    text_dir = repo_dir / "text"
    if not text_dir.exists():
        return
    for md in sorted(text_dir.glob("*.md")):
        if md.name.lower() in ("0000-template.md", "readme.md"):
            continue
        piece = format_rust_rfc(md)
        if piece:
            yield piece


# ------------------------------------------------------------------------------------------------ 2. Isabelle AFP (BSD only)


_AFP_LGPL_RE = re.compile(r"\blgpl\b|lesser\s+general\s+public|gnu\s+general\s+public|\bgpl\b", re.I)
_AFP_BSD_RE = re.compile(r"\bbsd\b|redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms", re.I)


def is_afp_entry_bsd(entry_dir: Path, entry_meta: dict[str, Any] | None = None) -> bool:
    """Strict BSD-only gate for Isabelle AFP entries. Hard-rejects LGPL / GPL / unknown entries."""
    if entry_meta is not None:
        lic = str(entry_meta.get("license") or entry_meta.get("licence") or "").strip()
        if not lic or _AFP_LGPL_RE.search(lic):
            return False
        if not _AFP_BSD_RE.search(lic):
            return False
    lic_file = entry_dir / "LICENSE"
    if lic_file.is_file():
        txt = lic_file.read_text(encoding="utf-8", errors="replace")
        if _AFP_LGPL_RE.search(txt):
            return False
        return bool(_AFP_BSD_RE.search(txt))
    return entry_meta is not None


def _isabelle_afp_pieces(base: Path) -> Iterator[str]:
    if not base.exists():
        return
    # Optional metadata index JSON written by expansion_fetch.py (entry_name -> {title, authors, license, abstract})
    meta_path = base / "entries_metadata.json"
    meta_by_entry: dict[str, dict[str, Any]] = {}
    if meta_path.is_file():
        try:
            meta_by_entry = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta_by_entry = {}

    thys_root = base / "thys"
    if not thys_root.exists():
        return
    for entry_dir in sorted(p for p in thys_root.iterdir() if p.is_dir()):
        emeta = meta_by_entry.get(entry_dir.name)
        if not is_afp_entry_bsd(entry_dir, emeta):
            continue
        title = (emeta or {}).get("title") or entry_dir.name
        authors = (emeta or {}).get("authors") or ""
        abstract = (emeta or {}).get("abstract") or ""
        for thy in sorted(entry_dir.rglob("*.thy")):
            if thy.stat().st_size > 2_000_000:
                continue
            code = thy.read_text(encoding="utf-8", errors="replace").strip()
            if len(code) < 200:
                continue
            rel = thy.relative_to(thys_root)
            head = [f"== Isabelle AFP · {title} ({rel}) ==", "Licence: BSD-3-Clause"]
            if authors:
                head.append(f"Authors: {authors}")
            if abstract and thy.name == sorted(entry_dir.rglob("*.thy"))[0].name:
                head.append(f"Abstract: {abstract}")
            yield "\n".join(head) + "\n\n" + code


# ------------------------------------------------------------------------------------------------ 3. OEIS


def parse_oeis_tables(names_path: Path, stripped_path: Path) -> Iterator[str]:
    """Combine OEIS `names.gz` (A-number + description) and `stripped.gz` (terms) into grouped mathematical blocks."""
    seqs: dict[str, str] = {}
    opener_s = gzip.open if stripped_path.suffix == ".gz" else Path.open
    with opener_s(stripped_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].startswith("A"):
                seqs[parts[0]] = parts[1].strip(",")

    opener_n = gzip.open if names_path.suffix == ".gz" else Path.open
    batch: list[str] = []
    batch_chars = 0
    with opener_n(names_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split(" ", 1)
            if len(parts) != 2 or not parts[0].startswith("A"):
                continue
            anum, desc = parts[0], parts[1].strip()
            terms = seqs.get(anum, "")
            if not desc or not terms:
                continue
            entry = f"{anum}: {desc}\nTerms: {terms}"
            batch.append(entry)
            batch_chars += len(entry) + 2
            if batch_chars >= 6_000:
                yield "== OEIS Integer Sequences ==\n\n" + "\n\n".join(batch)
                batch, batch_chars = [], 0
    if batch:
        yield "== OEIS Integer Sequences ==\n\n" + "\n\n".join(batch)


def _oeis_pieces(base: Path) -> Iterator[str]:
    if not base.exists():
        return
    # 1. Rich JSONL records (if fetched via OEIS JSON API with formulas/comments/code)
    for jp in sorted(base.glob("*.jsonl")):
        with jp.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                anum = str(rec.get("id") or f"A{int(rec.get('number', 0)):06d}")
                name = str(rec.get("name") or "").strip()
                data = str(rec.get("data") or "").strip()
                if not name or not data:
                    continue
                parts = [f"== OEIS {anum}: {name} ==", f"Terms: {data}"]
                for field, label in (("comment", "Comments"), ("formula", "Formulas"), ("example", "Examples")):
                    vals = rec.get(field) or []
                    if isinstance(vals, list) and vals:
                        parts.append(f"### {label}\n" + "\n".join(str(v).strip() for v in vals[:12] if str(v).strip()))
                yield "\n\n".join(parts)
    # 2. Official bulk tables (`names.gz` + `stripped.gz`)
    for names_cand, strip_cand in (("names.gz", "stripped.gz"), ("names", "stripped")):
        np, sp = base / names_cand, base / strip_cand
        if np.is_file() and sp.is_file():
            yield from parse_oeis_tables(np, sp)
            break


# ------------------------------------------------------------------------------------------------ 4. NASA NTRS (US Gov PD only)


_NASA_PD_TYPES: frozenset[str] = frozenset(
    {
        "NO_COPYRIGHT",
        "PUBLIC_DOMAIN",
        "PUBLIC_USE_PERMITTED",
        "GOV_PUBLIC_USE_PERMITTED",
        "GOVERNMENT_WORK",
        "US_GOV_WORK",
        "NO_COPYRIGHT_WORK_OF_US_GOV",
    }
)
_NASA_COPYRIGHT_BLOCK_RE = re.compile(
    r"copyright\s+holder|all\s+rights\s+reserved|non-?commercial|no-?deriv|third[\s-]?party\s+copyright",
    re.I,
)


def is_nasa_ntrs_public_domain(rec: dict[str, Any]) -> bool:
    """Strict US Gov Public Domain gate for NASA NTRS records; excludes contractor/publisher copyrighted papers."""
    if rec.get("copyright_restricted") is True:
        return False
    ctype = str(rec.get("copyright_type") or "").strip().upper()
    notice = str(rec.get("copyright_notice") or rec.get("licence") or "").strip()
    if _NASA_COPYRIGHT_BLOCK_RE.search(notice):
        return False
    if ctype in _NASA_PD_TYPES:
        return True
    if re.search(r"no\s+copyright|public\s+domain|work\s+of\s+the\s+u\.?s\.?\s+gov", notice, re.I):
        return True
    return False


def _jsonl_document_pieces(base: Path, *, gate=None, label: str = "") -> Iterator[str]:
    if not base.exists():
        return
    seen_ids: set[str] = set()
    for jp in sorted(base.glob("*.jsonl")):
        with jp.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if gate is not None and not gate(rec):
                    continue
                rid = str(rec.get("id") or rec.get("url") or "").strip()
                if rid:
                    if rid in seen_ids:
                        continue
                    seen_ids.add(rid)
                title = str(rec.get("title") or "").strip()
                body = str(rec.get("text") or "").strip()
                if len(body) < 250:
                    continue
                meta_bits = [
                    x
                    for x in (
                        label,
                        f"ID: {rid}" if rid else "",
                        f"Year: {rec['year']}" if rec.get("year") else "",
                        f"Licence: {rec['licence']}" if rec.get("licence") else "",
                    )
                    if x
                ]
                head = f"== {title} ==" if title else f"== {label} {rid} =="
                if meta_bits:
                    yield f"{head}\n{' · '.join(meta_bits)}\n\n{body}"
                else:
                    yield f"{head}\n\n{body}"


# ------------------------------------------------------------------------------------------------ 5. NZ Legislation XML


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_nz_legislation_xml(xml_text: str) -> str | None:
    """Convert official New Zealand Parliamentary Counsel Office (PCO) legislation XML into clean structured text."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    title_el = root.find(".//cover/title")
    if title_el is None:
        title_el = root.find(".//title")
    title = re.sub(r"\s+", " ", "".join(title_el.itertext())).strip() if title_el is not None else ""
    if not title:
        return None
    year = root.attrib.get("year", "")
    act_no = root.attrib.get("act.no", "") or root.attrib.get("id", "")
    meta = f"New Zealand Legislation ({year}, No. {act_no}) · No copyright (Copyright Act 1994, s 27)"

    lines: list[str] = [f"== {title} ==", meta]
    body = root.find(".//body")
    target = body if body is not None else root

    for el in target.iter():
        tag = _xml_local(el.tag).lower()
        if tag in ("heading", "title"):
            txt = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
            if txt and txt != title:
                lines.append(f"### {txt}")
        elif tag in ("para", "p", "text", "def-para"):
            # Only emit leaf-ish text containers to avoid duplicating nested <para><text>...</text></para>
            if tag == "para" and any(_xml_local(c.tag).lower() in ("text", "para") for c in el):
                continue
            txt = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
            if len(txt) >= 12:
                lines.append(txt)

    # Deduplicate consecutive identical lines while preserving statutory order
    deduped: list[str] = []
    for ln in lines:
        if not deduped or deduped[-1] != ln:
            deduped.append(ln)
    out = "\n\n".join(deduped).strip()
    return out if len(out) >= 300 else None


def _nz_legislation_pieces(base: Path) -> Iterator[str]:
    if not base.exists():
        return
    for xp in sorted(base.rglob("*.xml")):
        try:
            raw = xp.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        parsed = parse_nz_legislation_xml(raw)
        if parsed:
            yield parsed
    yield from _jsonl_document_pieces(base, label="New Zealand Legislation")


# ------------------------------------------------------------------------------------------------ 6. Australian PC Reports


_CC_BY_OK_RE = re.compile(r"cc[\s-]?by\b(?!\s*[-_\s]?(?:sa|nc|nd)\b)|creative\s+commons\s+attribution\b(?!.*share[\s-]?alike)", re.I)
_NC_OR_ND_RE = re.compile(r"non[\s-]?commercial|\bby[\s_-]*nc\b|no[\s-]?deriv|\bby[\s_-]*nd\b|\bby[\s_-]*sa\b|share[\s-]?alike|all\s+rights\s+reserved", re.I)


def is_au_cc_by_record(rec: dict[str, Any]) -> bool:
    lic = str(rec.get("licence") or rec.get("license") or "").strip()
    if _NC_OR_ND_RE.search(lic):
        return False
    return bool(_CC_BY_OK_RE.search(lic))


def is_nist_public_domain(rec: dict[str, Any]) -> bool:
    """US Gov public-domain gate for NIST publications (rejects explicit third-party copyright/NC/ND)."""
    if rec.get("copyright_restricted") is True:
        return False
    lic = str(rec.get("licence") or rec.get("license") or rec.get("copyright_notice") or "").strip()
    if _NASA_COPYRIGHT_BLOCK_RE.search(lic):
        return False
    return True


# ------------------------------------------------------------------------------------------------ 7. Wiktionary XML Dump


_WIKT_EN_SECTION = re.compile(r"(?:^|\n)==\s*English\s*==\s*\n(.*?)(?=\n==[^=]|\Z)", re.S)
_WIKT_SKIP_SECTIONS = re.compile(
    r"\n===+\s*(?:Translations|Descendants|Further reading|References|External links|Anagrams|See also)\s*===+.*?(?=\n===+|\Z)",
    re.S | re.I,
)
_WIKT_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_WIKT_TEMPLATE_SIMPLE = re.compile(r"\{\{(?:lb|label|ux|usex|syn|ant|l|m|mention|term|gloss|qual|qualifier)\|[^|}]*\|([^}]+)\}\}", re.I)
_WIKT_TEMPLATE_ANY = re.compile(r"\{\{[^{}]*\}\}")


def extract_wiktionary_english(title: str, wikitext: str) -> str | None:
    """Extract a clean English-language Wiktionary entry (definitions, etymology, parts of speech, usage)."""
    if not title or ":" in title or not wikitext:
        return None
    m = _WIKT_EN_SECTION.search(wikitext)
    if not m:
        return None
    body = m.group(1)
    body = _WIKT_SKIP_SECTIONS.sub("", body)
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", body, flags=re.S)
    # Preserve key lexical template arguments (labels, usage examples, mentions) before stripping remaining templates
    body = _WIKT_TEMPLATE_SIMPLE.sub(lambda mm: " ".join(p.strip() for p in mm.group(1).split("|") if "=" not in p), body)
    for _ in range(4):
        body = _WIKT_TEMPLATE_ANY.sub("", body)
    body = _WIKT_LINK.sub(r"\1", body)
    body = re.sub(r"'''?", "", body)
    body = html.unescape(re.sub(r"<[^>]+>", "", body))

    cleaned_lines: list[str] = []
    for raw_ln in body.splitlines():
        ln = " ".join(raw_ln.split()).strip()
        if not ln:
            continue
        if ln.startswith("==="):
            cleaned_lines.append(ln.strip("=").strip() + ":")
        elif ln.startswith("#:"):
            ex = ln[2:].strip()
            if len(ex) >= 12:
                cleaned_lines.append(f"  Example: {ex}")
        elif ln.startswith("#"):
            defn = ln.lstrip("#*: ").strip()
            if len(defn) >= 8:
                cleaned_lines.append(f"- {defn}")
        elif len(ln) >= 20 and not ln.startswith(("{", "|", "!", "*")):
            cleaned_lines.append(ln)

    if len(cleaned_lines) < 2:
        return None
    out = f"== {title} ==\n" + "\n".join(cleaned_lines)
    return out if len(out) >= 80 else None


def _wiktionary_pieces(base: Path) -> Iterator[str]:
    if not base.exists():
        return
    # Group concise Wiktionary entries into ~8K-char dictionary blocks so each piece passes min_chars cleanly
    batch: list[str] = []
    batch_chars = 0

    def emit(entry: str) -> str | None:
        nonlocal batch, batch_chars
        batch.append(entry)
        batch_chars += len(entry) + 2
        if batch_chars >= 8_000:
            joined = "\n\n".join(batch)
            batch, batch_chars = [], 0
            return joined
        return None

    for dump in sorted(base.glob("*.xml.bz2")):
        with bz2.open(dump, "rb") as f:
            for _, el in ET.iterparse(f, events=("end",)):
                if _xml_local(el.tag) != "page":
                    continue
                ns = next((c.text for c in el if _xml_local(c.tag) == "ns"), "")
                title = next((c.text for c in el if _xml_local(c.tag) == "title"), "")
                has_redir = any(_xml_local(c.tag) == "redirect" for c in el)
                if (ns or "").strip() == "0" and not has_redir and title:
                    text_el = next((c for c in el.iter() if _xml_local(c.tag) == "text"), None)
                    if text_el is not None and text_el.text:
                        entry = extract_wiktionary_english(title.strip(), text_el.text)
                        if entry:
                            chunk = emit(entry)
                            if chunk:
                                yield chunk
                el.clear()

    for xml_p in sorted(base.glob("*.xml")):
        with xml_p.open("rb") as f:
            for _, el in ET.iterparse(f, events=("end",)):
                if _xml_local(el.tag) != "page":
                    continue
                ns = next((c.text for c in el if _xml_local(c.tag) == "ns"), "")
                title = next((c.text for c in el if _xml_local(c.tag) == "title"), "")
                has_redir = any(_xml_local(c.tag) == "redirect" for c in el)
                if (ns or "").strip() == "0" and not has_redir and title:
                    text_el = next((c for c in el.iter() if _xml_local(c.tag) == "text"), None)
                    if text_el is not None and text_el.text:
                        entry = extract_wiktionary_english(title.strip(), text_el.text)
                        if entry:
                            chunk = emit(entry)
                            if chunk:
                                yield chunk
                el.clear()

    if batch:
        yield "\n\n".join(batch)


# ------------------------------------------------------------------------------------------------ 8. MIT OCW (Lab-only)


def _mit_ocw_pieces(base: Path) -> Iterator[str]:
    yield from _jsonl_document_pieces(base, label="MIT OpenCourseWare (CC BY-NC-SA 4.0)")


# ------------------------------------------------------------------------------------------------ Adapter wiring


def _pieces_for_key(key: str) -> Iterator[str]:
    group = SOURCES[key]["group"]
    base = expansion_root() / group
    if key == "tool-rust-rfcs":
        return _rust_rfcs_pieces(base)
    if key == "maths-isabelle-afp":
        return _isabelle_afp_pieces(base)
    if key == "maths-oeis":
        return _oeis_pieces(base)
    if key == "sci-nasa-ntrs":
        return _jsonl_document_pieces(base, gate=is_nasa_ntrs_public_domain, label="NASA NTRS")
    if key == "sci-nist-pubs":
        return _jsonl_document_pieces(base, gate=is_nist_public_domain, label="NIST Publications")
    if key == "gov-nz-legislation":
        return _nz_legislation_pieces(base)
    if key == "gov-au-pc-reports":
        return _jsonl_document_pieces(base, gate=is_au_cc_by_record, label="Productivity Commission")
    if key == "kno-wiktionary":
        return _wiktionary_pieces(base)
    if key == "kno-mit-ocw":
        return _mit_ocw_pieces(base)
    return iter(())


class ExpansionSource:
    unsigned = True

    def __init__(self, key: str):
        s = SOURCES[key]
        self.key = key
        self.prefix = s["prefix"]
        self.name = s["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        seen = 0
        for i, book in enumerate(_pack_volumes(self.key, _pieces_for_key(self.key))):
            if i < offset:
                continue
            yield book
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in SOURCES:
    register_bulk(ExpansionSource(_key))
del _key
