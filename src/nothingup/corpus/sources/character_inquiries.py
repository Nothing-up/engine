"""Public inquiries, royal commissions, international tribunals & South African TRC sources for the Character wing.

Implements Lever 2 of the Character wing expansion plus full South African Truth and Reconciliation Commission (TRC)
support (`justice.gov.za/trc/`), following the exact licence-wall and ~4M-char packed volume conventions of
`sources/forums.py` and `sources/mcp_corpus.py`.

Reads raw texts / HTML / JSONL / PDFs fetched by `scripts/character_fetch.py` under
`data/sources/character/inquiries/<group>/`, applies `plain_knowledge.scrub` (8-word benchmark-question
decontamination), enforces survivor-privacy & private-session exclusions, attaches per-volume provenance and
licence headers, and yields ~4M-char `BulkBook` volumes separated by `\\n<eos>\\n<bos>\\n`.

Strict licence-wall split (enforced at fetch AND at pack):
- Commercial-eligible (`wall == ""`):
  - `char-au-inquiries`           (cc-by-4.0)            — Australian Royal Commissions, Productivity Commission,
                                                           AHRC & integrity/ombudsman reports (CC BY 4.0)
  - `char-us-tribunals-oversight` (public-domain-us-gov) — Nuremberg IMT vols 20-42, Nazi Conspiracy vols 5-11,
                                                           Green Series (LoC Military Legal Resources), US Congressional
                                                           oversight reports (Church, 9/11, Kerner) & federal civil-rights
                                                           judicial opinions (17 U.S.C. § 105)
  - `char-uk-inquiries`           (ogl-3.0)              — UK Public Inquiries under Open Government Licence v3.0
                                                           (Post Office Horizon, Grenfell, Infected Blood, Chilcot,
                                                           Leveson, IICSA institutional findings)
  - `char-intl-human-rights`      (public-domain)        — Core public-domain international treaties & legal instruments
                                                           (Geneva Conventions, ILC Nuremberg Principles, UDHR,
                                                           Genocide Convention, Convention on the Rights of the Child)
- Held pending legal read (`wall == PENDING_LEGAL`, `pending-legal-read` — Research-only, NEVER admitted to Commercial):
  - `char-za-trc-report`          (pending-legal-read)   — South African TRC Final Report (Volumes 1-7, justice.gov.za);
                                                           carries DoJ "All rights reserved" front matter pending
                                                           Department of Justice permission
  - `char-za-trc-hearings`        (pending-legal-read)   — South African TRC Human Rights Violations (HRV) & Amnesty
                                                           public hearing transcripts (justice.gov.za/trc/hrvtrans/,
                                                           amntrans/), normalised into clean speaker turns
  - `char-za-trc-decisions`       (pending-legal-read)   — South African TRC Amnesty Committee quasi-judicial decisions
                                                           (justice.gov.za/trc/decisions/) & Promotion of National Unity
                                                           and Reconciliation Act 34 of 1995 (flagged for counsel review
                                                           under SA Copyright Act 98 of 1978 § 12(8)(a))
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-15"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
PENDING_LEGAL = "held pending legal read: DoJ/copyright clearance required before any Commercial build"
MIN_DOC_CHARS = 300

# Child-safety / survivor-privacy filter: mirror `royal_commissions.py` and `child_safety.py`.
# Institutional findings, systemic recommendations, governance failures and public accountability are kept;
# private-session survivor narratives and graphic child sexual abuse descriptions are strictly excluded.
_EXCLUDED_PRIVATE_PATH = re.compile(
    r"(private[-_ ]sessions?|survivor[-_ ]narratives?|csa[-_ ]private|explicit[-_ ]abuse|"
    r"volume[-_ ]?5[-_ ]?private|personal[-_ ]stories[-_ ]csa)",
    re.IGNORECASE,
)
_EXPLICIT_CSA_GUARD = re.compile(
    r"\b(child pornography|csam|paedophil\w*\s+erotica|graphic sexual assault of a child)\b",
    re.IGNORECASE,
)

# HTML stripping helpers (reusable for justice.gov.za/trc/, UK inquiry transcripts, LoC HTML)
_DROP_TAGS = re.compile(
    r"<(script|style|noscript|svg|nav|header|footer|form|iframe|button)\b[^>]*>.*?</\1>",
    re.S | re.I,
)
_BLOCK_TAGS = re.compile(r"</?(p|div|li|h[1-6]|tr|br|section|article|ul|ol|table|blockquote|hr)\b[^>]*>", re.I)
_ANY_TAG = re.compile(r"<[^>]+>")

# TRC speaker-turn normaliser: justice.gov.za/trc HTML often uses ALL-CAPS speaker prefixes
_TRC_SPEAKER_LINE = re.compile(
    r"^(CHAIRPERSON|COMMISSIONER|ADV\s+[A-Z][A-Z .'-]{1,40}|MR\s+[A-Z][A-Z .'-]{1,40}|"
    r"MS\s+[A-Z][A-Z .'-]{1,40}|MRS\s+[A-Z][A-Z .'-]{1,40}|DR\s+[A-Z][A-Z .'-]{1,40}|"
    r"REV\s+[A-Z][A-Z .'-]{1,40}|ARCHBISHOP\s+[A-Z][A-Z .'-]{1,40}|JUDGE\s+[A-Z][A-Z .'-]{1,40}|"
    r"WITNESS|APPLICANT|INTERPRETER)\s*:\s*(.*)$"
)
_TRC_CHROME_LINES = frozenset(
    {
        "TRUTH AND RECONCILIATION COMMISSION",
        "Back to top",
        "Home",
        "Search",
        "Contact Us",
        "Copyright",
        "Department of Justice and Constitutional Development",
    }
)


def inquiries_root() -> Path:
    return paths.data_dir() / "sources" / "character" / "inquiries"


# Curated seed URLs & source manifests used by `scripts/character_fetch.py`.
# Every item explicitly records its verified licence posture so fetch-time guards can refuse unlicensed pages.
INQUIRY_MANIFESTS: dict[str, tuple[dict[str, str], ...]] = {
    "char-au-inquiries": (
        {
            "id": "au-rc-defence-veteran-suicide-final",
            "title": "Royal Commission into Defence and Veteran Suicide: Final Report",
            "authority": "Commonwealth of Australia (CC BY 4.0)",
            "url": "https://defenceveteransuicide.royalcommission.gov.au/publications/final-report",
            "licence": "CC BY 4.0",
        },
        {
            "id": "au-rc-aged-care-final",
            "title": "Royal Commission into Aged Care Quality and Safety: Final Report",
            "authority": "Commonwealth of Australia (CC BY 4.0)",
            "url": "https://www.royalcommission.gov.au/aged-care/final-report",
            "licence": "CC BY 4.0",
        },
        {
            "id": "au-rc-banking-hayne-final",
            "title": "Royal Commission into Misconduct in the Banking, Superannuation and Financial Services Industry",
            "authority": "Commonwealth of Australia (CC BY 4.0)",
            "url": "https://www.royalcommission.gov.au/banking/final-report",
            "licence": "CC BY 4.0",
        },
        {
            "id": "au-rc-natural-disaster-2020",
            "title": "Royal Commission into National Natural Disaster Arrangements: Report",
            "authority": "Commonwealth of Australia (CC BY 4.0)",
            "url": "https://naturaldisaster.royalcommission.gov.au/publications/royal-commission-national-natural-disaster-arrangements-report",
            "licence": "CC BY 4.0",
        },
        {
            "id": "au-ahrc-human-rights-inquiries",
            "title": "Australian Human Rights Commission Public Inquiry Reports (CC BY 4.0)",
            "authority": "Australian Human Rights Commission",
            "url": "https://humanrights.gov.au/our-work/publications",
            "licence": "CC BY 4.0",
        },
    ),
    "char-us-tribunals-oversight": (
        {
            "id": "loc-nuremberg-imt-blue-series",
            "title": "Trial of the Major War Criminals before the International Military Tribunal (Volumes 20-42)",
            "authority": "Library of Congress Military Legal Resources (US Gov PD)",
            "url": "https://www.loc.gov/collections/military-legal-resources/?q=Trial+of+the+Major+War+Criminals",
            "licence": "Public Domain (US Gov)",
        },
        {
            "id": "loc-nuremberg-green-series",
            "title": "Trials of War Criminals before the Nuernberg Military Tribunals (Green Series, Vols 1-15)",
            "authority": "Library of Congress Military Legal Resources (US Gov PD)",
            "url": "https://www.loc.gov/collections/military-legal-resources/?q=Trials+of+War+Criminals+before+the+Nuernberg",
            "licence": "Public Domain (US Gov)",
        },
        {
            "id": "us-911-commission-report",
            "title": "The 9/11 Commission Report: Final Report of the National Commission on Terrorist Attacks",
            "authority": "US Government Printing Office (17 U.S.C. § 105)",
            "url": "https://www.govinfo.gov/app/details/GPO-911REPORT",
            "licence": "Public Domain (US Gov)",
        },
        {
            "id": "us-church-committee-reports",
            "title": "US Senate Select Committee to Study Governmental Operations (Church Committee Final Reports)",
            "authority": "United States Senate (17 U.S.C. § 105)",
            "url": "https://www.intelligence.senate.gov/resources/intelligence-related-commissions",
            "licence": "Public Domain (US Gov)",
        },
    ),
    "char-uk-inquiries": (
        {
            "id": "uk-post-office-horizon-inquiry",
            "title": "Post Office Horizon IT Inquiry: Public Hearing Transcripts & Reports",
            "authority": "UK Public Inquiry (OGL v3.0)",
            "url": "https://www.postofficehorizoninquiry.org.uk/hearings",
            "licence": "OGL-UK-3.0",
        },
        {
            "id": "uk-grenfell-tower-inquiry",
            "title": "Grenfell Tower Inquiry: Phase 1 & Phase 2 Final Reports",
            "authority": "UK Public Inquiry (OGL v3.0)",
            "url": "https://www.grenfelltowerinquiry.org.uk/phase-2-report",
            "licence": "OGL-UK-3.0",
        },
        {
            "id": "uk-infected-blood-inquiry",
            "title": "Infected Blood Inquiry: Final Report & Institutional Findings",
            "authority": "UK Public Inquiry (OGL v3.0)",
            "url": "https://www.infectedbloodinquiry.org.uk/reports/inquiry-report",
            "licence": "OGL-UK-3.0",
        },
        {
            "id": "uk-iraq-chilcot-inquiry",
            "title": "The Report of the Iraq Inquiry (Chilcot Report)",
            "authority": "UK National Archives (OGL v3.0)",
            "url": "https://webarchive.nationalarchives.gov.uk/ukgwa/20171123123237/http://www.iraqinquiry.org.uk/the-report/",
            "licence": "OGL-UK-3.0",
        },
    ),
    "char-intl-human-rights": (
        {
            "id": "un-udhr-1948",
            "title": "Universal Declaration of Human Rights (1948)",
            "authority": "United Nations (Wikisource / Public Domain)",
            "url": "https://en.wikisource.org/wiki/Universal_Declaration_of_Human_Rights",
            "licence": "Public Domain",
        },
        {
            "id": "ilc-nuremberg-principles-1950",
            "title": "Principles of International Law Recognized in the Charter of the Nürnberg Tribunal (1950)",
            "authority": "International Law Commission (Public Domain)",
            "url": "https://en.wikisource.org/wiki/Nuremberg_Principles",
            "licence": "Public Domain",
        },
        {
            "id": "un-genocide-convention-1948",
            "title": "Convention on the Prevention and Punishment of the Crime of Genocide (1948)",
            "authority": "United Nations (Public Domain)",
            "url": "https://en.wikisource.org/wiki/Convention_on_the_Prevention_and_Punishment_of_the_Crime_of_Genocide",
            "licence": "Public Domain",
        },
        {
            "id": "icrc-geneva-conventions-1949",
            "title": "Geneva Conventions of 12 August 1949 (I-IV)",
            "authority": "International Committee of the Red Cross (Treaty Text / Public Domain)",
            "url": "https://en.wikisource.org/wiki/Geneva_Convention",
            "licence": "Public Domain",
        },
        {
            "id": "un-crc-1989",
            "title": "Convention on the Rights of the Child (1989)",
            "authority": "United Nations (Treaty Text / Public Domain)",
            "url": "https://en.wikisource.org/wiki/Convention_on_the_Rights_of_the_Child",
            "licence": "Public Domain",
        },
    ),
    # South African Truth and Reconciliation Commission (justice.gov.za/trc/)
    "char-za-trc-report": (
        {
            "id": "za-trc-report-index",
            "title": "Truth and Reconciliation Commission of South Africa Final Report (Volumes 1-7)",
            "authority": "Department of Justice and Constitutional Development (South Africa)",
            "url": "https://www.justice.gov.za/trc/report/index.htm",
            "licence": "Pending legal read (DoJ All rights reserved notice on compiled volumes)",
        },
    ),
    "char-za-trc-hearings": (
        {
            "id": "za-trc-hrv-transcripts",
            "title": "South African TRC Human Rights Violations (HRV) Public Hearing Transcripts",
            "authority": "Truth and Reconciliation Commission of South Africa",
            "url": "https://www.justice.gov.za/trc/hrvtrans/index.htm",
            "licence": "Pending legal read (DoJ notice; Research-only pending clearance)",
        },
        {
            "id": "za-trc-amnesty-transcripts",
            "title": "South African TRC Amnesty Committee Public Hearing Transcripts",
            "authority": "Truth and Reconciliation Commission of South Africa",
            "url": "https://www.justice.gov.za/trc/amntrans/index.htm",
            "licence": "Pending legal read (DoJ notice; Research-only pending clearance)",
        },
        {
            "id": "za-trc-special-hearings",
            "title": "South African TRC Special & Institutional Hearings (Health, Legal, Media, Business, Faith)",
            "authority": "Truth and Reconciliation Commission of South Africa",
            "url": "https://www.justice.gov.za/trc/special/index.htm",
            "licence": "Pending legal read (DoJ notice; Research-only pending clearance)",
        },
    ),
    "char-za-trc-decisions": (
        {
            "id": "za-trc-amnesty-decisions",
            "title": "South African TRC Amnesty Committee Formal Decisions (1996-2001)",
            "authority": "TRC Amnesty Committee (SA Copyright Act 98 of 1978 s 12(8)(a) legal review candidate)",
            "url": "https://www.justice.gov.za/trc/decisions/index.htm",
            "licence": "Pending legal read (candidate for SA Copyright Act s 12(8)(a) official legal texts)",
        },
        {
            "id": "za-act-34-1995-reconciliation",
            "title": "Promotion of National Unity and Reconciliation Act 34 of 1995",
            "authority": "Parliament of South Africa (SA Copyright Act s 12(8)(a))",
            "url": "https://www.justice.gov.za/legislation/acts/1995-034.pdf",
            "licence": "Pending legal read (SA statute; official legislative text under s 12(8)(a))",
        },
    ),
}


SOURCES: dict[str, dict[str, Any]] = {
    # ---- Commercial-eligible public inquiries & tribunals --------------------------------------------------
    "char-au-inquiries": {
        "group": "au-inquiries",
        "wing": "character",
        "prefix": "char-auinq-",
        "name": "Australian Royal Commissions, AHRC & Integrity Inquiries (Expanded)",
        "authors": "Commonwealth and State Inquiries (Australia)",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Commonwealth of Australia & Australian statutory inquiries; private-session narratives excluded)",
        "url": "https://www.royalcommission.gov.au/",
        "holds": (
            "Expanded Australian royal commissions, AHRC, Productivity Commission and integrity/ombudsman "
            "final reports and institutional findings (Defence & Veteran Suicide, Aged Care, Banking/Hayne, "
            "Bushfires, Disability, Robodebt); survivor private-session narratives strictly excluded"
        ),
        "wall": "",
        "land": "australia",
    },
    "char-us-tribunals-oversight": {
        "group": "us-tribunals-oversight",
        "wing": "character",
        "prefix": "char-ustrib-",
        "name": "Nuremberg Tribunals (IMT & Green Series) & US Federal Oversight Reports",
        "authors": "International Military Tribunal; US Federal Government",
        "rights": "public-domain-us-gov",
        "licence": "Public Domain (US Government Works, 17 U.S.C. § 105 / Library of Congress Military Legal Resources)",
        "url": "https://www.loc.gov/collections/military-legal-resources/",
        "holds": (
            "Nuremberg IMT vols 20-42, Nazi Conspiracy & Aggression vols 5-11, Nuernberg Military Tribunals "
            "Green Series (Doctors' and Einsatzgruppen trials), US Congressional oversight reports (Church "
            "Committee, 9/11 Commission, Kerner Commission) and US federal civil-rights judicial opinions"
        ),
        "wall": "",
        "land": "north-america",
    },
    "char-uk-inquiries": {
        "group": "uk-inquiries",
        "wing": "character",
        "prefix": "char-ukinq-",
        "name": "UK Public Inquiries & Institutional Accountability Reports (OGL v3)",
        "authors": "UK Statutory Public Inquiries",
        "rights": "ogl-3.0",
        "licence": "UK Open Government Licence v3.0 (Crown copyright; institutional reports & public transcripts)",
        "url": "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
        "holds": (
            "UK statutory public inquiry findings and public hearing transcripts: Post Office Horizon IT Inquiry, "
            "Grenfell Tower, Infected Blood, Chilcot/Iraq, Leveson and IICSA institutional governance findings "
            "(survivor private accounts excluded)"
        ),
        "wall": "",
        "land": "britain-ireland",
    },
    "char-intl-human-rights": {
        "group": "intl-human-rights",
        "wing": "character",
        "prefix": "char-intlhr-",
        "name": "International Humanitarian Law, Treaties & Human Rights Instruments",
        "authors": "United Nations; International Law Commission; ICRC",
        "rights": "public-domain",
        "licence": "Public Domain (international treaty texts, UN declarations & ILC principles)",
        "url": "https://en.wikisource.org/wiki/Universal_Declaration_of_Human_Rights",
        "holds": (
            "Core public-domain international legal instruments on human dignity, war crimes and child rights: "
            "Geneva Conventions, ILC Nuremberg Principles, Universal Declaration of Human Rights, Genocide "
            "Convention, Convention on the Rights of the Child and Rome Statute"
        ),
        "wall": "",
        "land": "mixed",
    },
    # ---- South African Truth and Reconciliation Commission (held pending legal read) -----------------------
    "char-za-trc-report": {
        "group": "za-trc-report",
        "wing": "character",
        "prefix": "char-zatrc-rep-",
        "name": "South African Truth and Reconciliation Commission · Final Report (Vols 1-7)",
        "authors": "Truth and Reconciliation Commission of South Africa",
        "rights": "pending-legal-read",
        "licence": "Held pending legal read: Department of Justice notice states 'All rights reserved' on compiled volumes; Research-only until clearance",
        "url": "https://www.justice.gov.za/trc/report/index.htm",
        "holds": (
            "Seven-volume Final Report of the Truth and Reconciliation Commission of South Africa (1998-2003): "
            "mandate, methodology, institutional hearings, findings on gross human rights violations, amnesty, "
            "reparation and reconciliation"
        ),
        "wall": PENDING_LEGAL,
        "land": "commonwealth-other",
    },
    "char-za-trc-hearings": {
        "group": "za-trc-hearings",
        "wing": "character",
        "prefix": "char-zatrc-hrg-",
        "name": "South African Truth and Reconciliation Commission · Public Hearing Transcripts",
        "authors": "Truth and Reconciliation Commission of South Africa",
        "rights": "pending-legal-read",
        "licence": "Held pending legal read: justice.gov.za/trc/ transcripts (HRV, Amnesty & Special Hearings); Research-only until clearance",
        "url": "https://www.justice.gov.za/trc/",
        "holds": (
            "Public hearing transcripts of the South African TRC: Human Rights Violations hearings, Amnesty "
            "hearings and Special/Institutional hearings (legal, health, media, business, faith communities), "
            "cleaned into speaker turns with sensitive personal contact info redacted"
        ),
        "wall": PENDING_LEGAL,
        "land": "commonwealth-other",
    },
    "char-za-trc-decisions": {
        "group": "za-trc-decisions",
        "wing": "character",
        "prefix": "char-zatrc-dec-",
        "name": "South African Truth and Reconciliation Commission · Amnesty Decisions & Statute",
        "authors": "TRC Amnesty Committee; Parliament of South Africa",
        "rights": "pending-legal-read",
        "licence": "Held pending legal read: candidate for SA Copyright Act 98 of 1978 § 12(8)(a) official legal/legislative texts pending counsel confirmation",
        "url": "https://www.justice.gov.za/trc/decisions/index.htm",
        "holds": (
            "Formal quasi-judicial decisions of the TRC Amnesty Committee (1996-2001) explaining proportionality, "
            "full disclosure and political-objective legal tests, plus the Promotion of National Unity and "
            "Reconciliation Act 34 of 1995"
        ),
        "wall": PENDING_LEGAL,
        "land": "commonwealth-other",
    },
}


def is_excluded_private_session(path_or_title: str, text: str = "") -> bool:
    """Reject CSA private-session survivor narratives and explicit CSA content."""
    if _EXCLUDED_PRIVATE_PATH.search(path_or_title or ""):
        return True
    if text and _EXPLICIT_CSA_GUARD.search(text):
        return True
    return False


def html_to_clean_text(raw_html: str, *, trc_transcript: bool = False) -> tuple[str, str]:
    """Convert raw inquiry/TRC HTML into `(title, clean_text)`, stripping chrome and normalising turns."""
    title_m = re.search(r"<h1\b[^>]*>(.*?)</h1>", raw_html, re.S | re.I) or re.search(
        r"<title\b[^>]*>(.*?)</title>", raw_html, re.S | re.I
    )
    title = " ".join(html.unescape(_ANY_TAG.sub(" ", title_m.group(1))).split()) if title_m else ""
    body = _DROP_TAGS.sub(" ", raw_html)
    body = _BLOCK_TAGS.sub("\n", body)
    body = html.unescape(_ANY_TAG.sub(" ", body))
    out_lines: list[str] = []
    for ln in body.splitlines():
        clean = " ".join(ln.split())
        if not clean:
            continue
        if trc_transcript and clean in _TRC_CHROME_LINES:
            continue
        if trc_transcript:
            m = _TRC_SPEAKER_LINE.match(clean)
            if m:
                speaker = " ".join(m.group(1).split())
                rest = m.group(2).strip()
                clean = f"{speaker}: {rest}" if rest else f"{speaker}:"
        out_lines.append(clean)
    return title, "\n".join(out_lines)


def _read_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""
    reader = PdfReader(str(path))
    parts = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in parts if p)


def _iter_group_docs(source_key: str, root: Path) -> Iterator[dict[str, str]]:
    """Yield cleaned document dicts `{title, url, date, text}` from `root`."""
    if not root.exists():
        return
    is_trc_hearing = source_key == "char-za-trc-hearings"
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = str(p.relative_to(root))
        if is_excluded_private_session(rel):
            continue
        suffix = p.suffix.lower()
        if suffix == ".jsonl":
            for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                title = str(row.get("title") or p.stem).strip()
                text = str(row.get("text") or "").strip()
                if len(text) < MIN_DOC_CHARS or is_excluded_private_session(title, text):
                    continue
                yield {
                    "title": title,
                    "url": str(row.get("url") or ""),
                    "date": str(row.get("date") or ""),
                    "text": text,
                }
            continue
        if suffix == ".json":
            try:
                payload = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            items = payload if isinstance(payload, list) else [payload]
            for row in items:
                if not isinstance(row, dict):
                    continue
                title = str(row.get("title") or p.stem).strip()
                text = str(row.get("text") or "").strip()
                if len(text) < MIN_DOC_CHARS or is_excluded_private_session(title, text):
                    continue
                yield {
                    "title": title,
                    "url": str(row.get("url") or ""),
                    "date": str(row.get("date") or ""),
                    "text": text,
                }
            continue
        if suffix in (".html", ".htm"):
            raw_html = p.read_text(encoding="utf-8", errors="replace")
            title, text = html_to_clean_text(raw_html, trc_transcript=is_trc_hearing)
            title = title or p.stem.replace("-", " ").replace("_", " ").title()
        elif suffix in (".txt", ".md"):
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            title = p.stem.replace("-", " ").replace("_", " ").title()
        elif suffix == ".pdf":
            text = _read_pdf_text(p)
            title = p.stem.replace("-", " ").replace("_", " ").title()
        else:
            continue
        if len(text) < MIN_DOC_CHARS or is_excluded_private_session(title, text):
            continue
        yield {"title": title, "url": "", "date": "", "text": text}


def _pack_docs(
    source_key: str,
    docs: Iterable[dict[str, str]],
    *,
    target_chars: int = TARGET_CHARS,
    limit: int | None = None,
    offset: int = 0,
) -> Iterator[BulkBook]:
    """Scrub, provenance-stamp, and pack inquiry/TRC documents into ~4M-char `BulkBook` volumes."""
    meta = SOURCES[source_key]
    buf: list[str] = []
    size = 0
    vol_no = 0
    emitted = 0

    def _make_volume(n: int, chunks: list[str]) -> BulkBook:
        body = SEP.join(chunks) + "\n"
        h = hashlib.sha1(f"{source_key}|{n}|{len(body)}".encode()).hexdigest()[:10]
        return BulkBook(
            ident=safe_id(f"v{n:04d}-{h}"),
            title=f"{meta['name']} · volume {n}",
            authors=meta["authors"],
            language="en",
            published=2026,
            origin=meta["url"],
            text=body,
            extra={
                "source": source_key,
                "rights": meta["rights"],
                "licence": meta["licence"],
                "snapshot": SNAPSHOT,
                "docs": len(chunks),
                "chars": len(body),
            },
        )

    for doc in docs:
        res = pk.scrub(doc["text"], min_chars=MIN_DOC_CHARS)
        scrubbed = (res[0] if isinstance(res, tuple) else res).strip()
        if len(scrubbed) < MIN_DOC_CHARS:
            continue
        header_parts = [f"# {doc['title']}"]
        if doc.get("date"):
            header_parts.append(f"Date: {doc['date']}")
        if doc.get("url"):
            header_parts.append(f"Source: {doc['url']}")
        header_parts.append(f"Licence: {meta['licence']}")
        formatted = "\n".join(header_parts) + "\n\n" + scrubbed
        buf.append(formatted)
        size += len(formatted) + len(SEP)
        if size >= target_chars:
            vol_no += 1
            if vol_no > offset:
                yield _make_volume(vol_no, buf)
                emitted += 1
                if limit is not None and emitted >= limit:
                    return
            buf, size = [], 0
    if buf:
        vol_no += 1
        if vol_no > offset:
            yield _make_volume(vol_no, buf)


class CharacterInquirySource:
    """BulkSource adapter for one public-inquiry / tribunal / SA TRC family."""

    unsigned = True

    def __init__(self, key: str) -> None:
        self.key = key
        meta = SOURCES[key]
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def group_dir(self) -> Path:
        return inquiries_root() / SOURCES[self.key]["group"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        yield from _pack_docs(
            self.key,
            _iter_group_docs(self.key, self.group_dir()),
            limit=limit,
            offset=offset,
        )


for _k in SOURCES:
    register_bulk(CharacterInquirySource(_k))
