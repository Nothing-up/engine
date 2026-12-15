#!/usr/bin/env python3
"""Polite fetcher for Australian-copyright-compliant Bertrand Russell Library sources.

Fetches ONLY strictly commercial-permissive, Australian-compliant material:
  1. `uk-hansard-lords-russell` (Open Parliament Licence v3.0):
     All six recorded House of Lords speeches delivered by Bertrand Russell (3rd Earl Russell, 1931-1970)
     from UK Parliament's official Hansard API (`hansard-api.parliament.uk`).
  2. `oa-bertrand-russell` (CC BY / CC BY-SA / CC0; zero NC, zero ND):
     Verified English open-access peer-reviewed papers on Bertrand Russell's philosophy, logic,
     Principia Mathematica, Russell's paradox, Theory of Descriptions, and Logical Atomism from
     EuropePMC, arXiv (OAI-PMH verified CC licence), and OpenAlex.

Writes clean JSONL records to `data/sources/bertrand-russell/`.

Usage:
    .venv/bin/python scripts/bertrand_russell_fetch.py
"""

from __future__ import annotations

import html
import io
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

if not os.environ.get("NOTHINGUP_DATA") and Path("/Volumes/Thorp/thorp-data").is_dir():
    os.environ["NOTHINGUP_DATA"] = "/Volumes/Thorp/thorp-data"

import httpx  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from nothingup.corpus.sources import licence_gates as lg  # noqa: E402
from nothingup.kernel import paths  # noqa: E402

UA = "NothingUpLibrary/0.2 (https://nothingup.org; polite corpus intake)"
OPL_ATTRIBUTION = "Contains Parliamentary information licensed under the Open Parliament Licence v3.0."

# All six recorded House of Lords speeches delivered by Bertrand Russell (3rd Earl Russell, 1931-1970).
# Verified against UK Parliament Hansard API (`hansard-api.parliament.uk`).
LORDS_SPEECHES: tuple[tuple[str, str, str, str], ...] = (
    (
        "1937-02-24",
        "Foreign Affairs",
        "b86f7321-db42-4165-ba5d-faeb42e9a6b1",
        "Maiden speech in the House of Lords on foreign affairs and European rearmament.",
    ),
    (
        "1945-11-28",
        "The International Situation",
        "21ca221b-0111-4f73-93d5-56409da21e20",
        "Address on the atomic bomb, thermonuclear prospects, and international control.",
    ),
    (
        "1945-12-05",
        "Situation in Central Europe",
        "1a642725-0f13-4764-8500-889268628619",
        "Address on post-war relief, food supply, and humanitarian conditions in Central Europe.",
    ),
    (
        "1947-04-30",
        "Atomic Energy Control",
        "edd851c3-3348-4cc2-a8f6-90eef3b19114",
        "Address on international control of atomic energy and preventing nuclear war.",
    ),
    (
        "1958-05-14",
        "World Government",
        "5768c4d0-19d9-408d-8308-15343214a063",
        "Address on international authority and world government in the nuclear age.",
    ),
    (
        "1959-02-11",
        "Nuclear Disarmament",
        "cf2c7ead-7565-43ab-b79e-ca89c45bb135",
        "Final speech in the House of Lords on nuclear disarmament and human survival.",
    ),
)

_EN_STOPWORDS = frozenset(
    {
        "the", "and", "of", "to", "in", "a", "is", "that", "for", "it",
        "as", "was", "with", "be", "by", "on", "not", "this", "are", "from",
        "or", "an", "which", "have", "has", "can", "we", "their", "but", "one",
    }
)

_RUSSELL_RELEVANCE_RE = re.compile(
    r"(?i)\b("
    r"bertrand\s+russell|"
    r"principia\s+mathematica|"
    r"russell['’]s\s+paradox|"
    r"russell\s+paradox|"
    r"theory\s+of\s+descriptions|"
    r"logical\s+atomism|"
    r"on\s+denoting|"
    r"ramified\s+type\s+theory|"
    r"russellian"
    r")\b"
)


def out_dir() -> Path:
    d = paths.data_dir() / "sources" / "bertrand-russell"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _clean_hansard_html(raw: str) -> str:
    s = re.sub(r'<span[^>]*class="column-number"[^>]*>.*?</span>', "", raw or "", flags=re.S | re.I)
    s = re.sub(r"</p>\s*<p[^>]*>", "\n\n", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _clean_xml_or_html(raw: str) -> str:
    s = re.sub(r"<(script|style|ref-list|back|table-wrap|fig)[^>]*>.*?</\1>", " ", raw or "", flags=re.S | re.I)
    s = re.sub(r"</(p|div|sec|h[1-6]|li|title)>", "\n\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _clean_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > 120:
        # Skip huge whole-journal/proceedings volumes
        return ""
    parts: list[str] = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            continue
        if t.strip():
            parts.append(t.strip())
    text = "\n\n".join(parts)
    # Fix soft hyphenation across line breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip lone UTF-16 surrogates & NUL bytes that pypdf occasionally emits from math fonts
    text = text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")
    return text.strip()


def _sanitise_utf8(s: str) -> str:
    return (s or "").replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


def _is_clean_english(text: str) -> bool:
    if len(text) < 2500 or len(text) > 350_000:
        return False
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    if ascii_chars / max(len(text), 1) < 0.85:
        return False
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) < 400:
        return False
    stop_ratio = sum(1 for w in words if w in _EN_STOPWORDS) / len(words)
    return stop_ratio >= 0.12


def fetch_lords_speeches(client: httpx.Client) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sitting_date, debate_title, ext_id, summary in LORDS_SPEECHES:
        url = f"https://hansard-api.parliament.uk/debates/debate/{ext_id}.json"
        r = client.get(url)
        r.raise_for_status()
        data = r.json()
        items = data.get("Items") or []

        # Collect all contiguous contributions belonging to Bertrand Russell (including OCR typo "EARL. RUSSELL"
        # and brief intervening interjection on 1945-12-05 so the continuation makes complete sense).
        russell_indices = [
            i
            for i, it in enumerate(items)
            if re.search(r"\bEARL\.?\s+RUSSELL\b", (it.get("AttributedTo") or "").strip(), re.I)
        ]
        if not russell_indices:
            raise RuntimeError(f"Could not find EARL RUSSELL in debate {ext_id} ({sitting_date})")

        start_i = min(russell_indices)
        end_i = max(russell_indices)
        speech_parts: list[str] = []
        for i in range(start_i, end_i + 1):
            it = items[i]
            attr = (it.get("AttributedTo") or "").strip()
            body = _clean_hansard_html(it.get("Value") or "")
            if not body:
                continue
            if re.search(r"\bEARL\.?\s+RUSSELL\b", attr, re.I):
                speech_parts.append(body)
            elif len(body) < 300 and attr:
                # Brief parliamentary interjection in the middle of Russell's speech
                speech_parts.append(f"[{attr.title()}: {body}]")

        full_body = "\n\n".join(speech_parts).strip()
        year = int(sitting_date[:4])
        pretty_date = time.strftime("%d %B %Y", time.strptime(sitting_date, "%Y-%m-%d")).lstrip("0")
        hansard_web_url = f"https://hansard.parliament.uk/Lords/{sitting_date}/debates/{ext_id}/{re.sub(r'[^A-Za-z0-9]+', '', debate_title)}"

        header = (
            f"House of Lords Debate: {debate_title}\n"
            f"Speaker: Bertrand Russell (3rd Earl Russell)\n"
            f"Date: {pretty_date}\n"
            f"Source: UK Parliament Hansard ({hansard_web_url})\n"
            f"Licence: {OPL_ATTRIBUTION}\n\n"
        )
        records.append(
            {
                "ident": f"lords-{sitting_date}-{ext_id[:8]}",
                "title": f"{debate_title} — House of Lords Speech ({pretty_date})",
                "authors": "Bertrand Russell (3rd Earl Russell)",
                "year": year,
                "sitting_date": sitting_date,
                "debate_ext_id": ext_id,
                "summary": summary,
                "licence": "open-parliament-licence-3.0",
                "url": hansard_web_url,
                "text": header + full_body + f"\n\n{OPL_ATTRIBUTION}\n",
            }
        )
        print(f"  [hansard] {sitting_date} | {debate_title} | {len(full_body):,} chars", flush=True)
        time.sleep(0.4)

    dest = out_dir() / "lords-speeches.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} House of Lords speeches -> {dest}", flush=True)
    return records


def _normalise_cc_licence(raw: str) -> str | None:
    s = (raw or "").strip().lower()
    if not s or not lg.is_commercial_licence_allowed(s):
        return None
    if "cc0" in s or "publicdomain/zero" in s:
        return "cc0-1.0"
    if "by-sa" in s or "by sa" in s:
        return "cc-by-sa-4.0" if "4.0" in s else "cc-by-sa"
    if "by" in s:
        return "cc-by-4.0" if "4.0" in s else "cc-by"
    return None


def fetch_oa_papers(client: httpx.Client, *, max_openalex: int = 80) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    # ---- A. EuropePMC full-text XML (strictly CC BY / CC BY-SA / CC0)
    print("\nFetching EuropePMC CC-BY papers on Bertrand Russell...", flush=True)
    try:
        r = client.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": '(TITLE:"Bertrand Russell" OR ABSTRACT:"Bertrand Russell" OR TITLE:"Principia Mathematica" OR TITLE:"Russell\'s paradox") AND OPEN_ACCESS:Y',
                "format": "json",
                "pageSize": 50,
                "resultType": "core",
            },
        )
        r.raise_for_status()
        for rec in ((r.json().get("resultList") or {}).get("result") or []):
            lic_id = _normalise_cc_licence(str(rec.get("license") or ""))
            pmcid = str(rec.get("pmcid") or "").strip()
            if not lic_id or not pmcid or pmcid in seen_keys:
                continue
            ft = client.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
            if ft.status_code != 200:
                continue
            body = _clean_xml_or_html(ft.text)
            title = re.sub(r"\s+", " ", str(rec.get("title") or "")).strip().rstrip(".")
            if not _is_clean_english(body) or not (_RUSSELL_RELEVANCE_RE.search(title) or _RUSSELL_RELEVANCE_RE.search(body[:8000])):
                continue
            seen_keys.add(pmcid)
            year = int(rec["pubYear"]) if str(rec.get("pubYear") or "").isdigit() else None
            url = f"https://europepmc.org/article/PMC/{pmcid}"
            records.append(
                {
                    "ident": f"epmc-{pmcid.lower()}",
                    "title": title,
                    "authors": str(rec.get("authorString") or "EuropePMC Authors").strip().rstrip("."),
                    "year": year,
                    "licence": lic_id,
                    "licence_raw": str(rec.get("license") or ""),
                    "url": url,
                    "origin_source": "europepmc",
                    "text": f"{title}\nAuthors: {rec.get('authorString') or ''}\nSource: {url}\nLicence: {lic_id}\n\n{body}\n",
                }
            )
            print(f"  [epmc] {pmcid} | {lic_id} | {len(body):,} chars | {title[:75]}", flush=True)
    except Exception as exc:
        print(f"  [epmc] error: {exc}", flush=True)

    # ---- B. arXiv (OAI-PMH verified CC BY / CC BY-SA / CC0 ONLY; zero nonexclusive-distrib or ND)
    print("\nFetching arXiv OAI-PMH verified CC-BY/SA/0 papers on Bertrand Russell...", flush=True)
    arxiv_queries = [
        'ti:"Bertrand Russell" OR abs:"Bertrand Russell"',
        'ti:"Principia Mathematica" OR ti:"Russell\'s paradox" OR ti:"Russell paradox"',
    ]
    seen_arxiv: set[str] = set()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for aq in arxiv_queries:
        try:
            r = client.get("http://export.arxiv.org/api/query", params={"search_query": aq, "max_results": 40})
            r.raise_for_status()
            root = ET.fromstring(r.text)
        except Exception as exc:
            print(f"  [arxiv] query error: {exc}", flush=True)
            continue
        for entry in root.findall("a:entry", ns):
            aid_full = (entry.findtext("a:id", "", ns) or "").rsplit("/abs/", 1)[-1]
            aid = re.sub(r"v\d+$", "", aid_full).strip()
            if not aid or aid in seen_arxiv:
                continue
            seen_arxiv.add(aid)
            title = re.sub(r"\s+", " ", entry.findtext("a:title", "", ns) or "").strip()
            summary = re.sub(r"\s+", " ", entry.findtext("a:summary", "", ns) or "").strip()
            if not (_RUSSELL_RELEVANCE_RE.search(title) or _RUSSELL_RELEVANCE_RE.search(summary)):
                continue
            # Strictly verify arXiv licence via OAI-PMH
            try:
                ro = client.get(
                    "https://export.arxiv.org/oai2",
                    params={"verb": "GetRecord", "metadataPrefix": "arXiv", "identifier": f"oai:arXiv.org:{aid}"},
                )
                m = re.search(r"<license>([^<]+)</license>", ro.text)
                lic_uri = m.group(1).strip() if m else ""
            except Exception:
                lic_uri = ""
            cl = lg.classify_arxiv_licence(lic_uri)
            if cl not in ("cc0", "cc-by", "cc-by-sa"):
                continue
            lic_id = "cc0-1.0" if cl == "cc0" else ("cc-by-sa-4.0" if cl == "cc-by-sa" else "cc-by-4.0")
            # Fetch arXiv HTML first, fallback to PDF
            body = ""
            try:
                rh = client.get(f"https://arxiv.org/html/{aid}")
                if rh.status_code == 200 and "<article" in rh.text:
                    art_m = re.search(r"<article[^>]*>(.*)</article>", rh.text, re.S | re.I)
                    body = _clean_xml_or_html(art_m.group(1) if art_m else rh.text)
            except Exception:
                pass
            if not _is_clean_english(body):
                try:
                    rp = client.get(f"https://arxiv.org/pdf/{aid}.pdf", timeout=60)
                    if rp.status_code == 200 and rp.content[:4] == b"%PDF":
                        body = _clean_pdf_bytes(rp.content)
                except Exception:
                    body = ""
            if not _is_clean_english(body):
                continue
            authors = ", ".join(
                (a.findtext("a:name", "", ns) or "").strip()
                for a in entry.findall("a:author", ns)[:8]
            )
            pub = (entry.findtext("a:published", "", ns) or "")[:4]
            year = int(pub) if pub.isdigit() else None
            url = f"https://arxiv.org/abs/{aid}"
            ident = f"arxiv-{re.sub(r'[^A-Za-z0-9]+', '-', aid).strip('-').lower()}"
            if ident in seen_keys:
                continue
            seen_keys.add(ident)
            seen_keys.add(re.sub(r"\W+", "", title.lower()))
            records.append(
                {
                    "ident": ident,
                    "title": title,
                    "authors": authors or "arXiv Authors",
                    "year": year,
                    "licence": lic_id,
                    "licence_raw": lic_uri,
                    "url": url,
                    "origin_source": "arxiv",
                    "text": f"{title}\nAuthors: {authors}\nSource: {url}\nLicence: {lic_id} ({lic_uri})\n\n{body}\n",
                }
            )
            print(f"  [arxiv] {aid} | {lic_id} | {len(body):,} chars | {title[:75]}", flush=True)
            time.sleep(0.5)

    # ---- C. OpenAlex English CC-BY / CC-BY-SA / CC0 peer-reviewed papers with direct PDFs
    print("\nFetching OpenAlex English CC-BY/SA/0 papers on Bertrand Russell...", flush=True)
    oa_filters = [
        'title.search:"Bertrand Russell",language:en,open_access.is_oa:true,best_oa_location.license:cc-by|cc-by-sa|cc0',
        'title.search:"Principia Mathematica"|"Russell\'s paradox"|"theory of descriptions"|"logical atomism"|"On Denoting",language:en,open_access.is_oa:true,best_oa_location.license:cc-by|cc-by-sa|cc0',
    ]
    candidates: list[dict[str, Any]] = []
    seen_oa_ids: set[str] = set()
    for filt in oa_filters:
        cursor = "*"
        while cursor and len(candidates) < max_openalex * 2:
            r = client.get("https://api.openalex.org/works", params={"filter": filt, "per-page": 100, "cursor": cursor})
            r.raise_for_status()
            d = r.json()
            res = d.get("results") or []
            if not res:
                break
            for w in res:
                oid = str(w.get("id") or "")
                if not oid or oid in seen_oa_ids:
                    continue
                seen_oa_ids.add(oid)
                loc = w.get("best_oa_location") or {}
                lic_raw = str(loc.get("license") or "").strip().lower()
                lic_id = _normalise_cc_licence(lic_raw)
                pdf_url = str(loc.get("pdf_url") or "").strip()
                if not lic_id or not pdf_url:
                    continue
                title = re.sub(r"\s+", " ", str(w.get("title") or "")).strip()
                if not title or not _RUSSELL_RELEVANCE_RE.search(title):
                    continue
                authors = ", ".join(
                    (a.get("author") or {}).get("display_name", "")
                    for a in (w.get("authorships") or [])[:6]
                    if (a.get("author") or {}).get("display_name")
                )
                candidates.append(
                    {
                        "oa_id": oid.rsplit("/", 1)[-1].lower(),
                        "title": title,
                        "authors": authors or "OpenAlex Authors",
                        "year": w.get("publication_year"),
                        "licence": lic_id,
                        "licence_raw": lic_raw,
                        "doi": str(w.get("doi") or ""),
                        "pdf_url": pdf_url,
                        "landing": str(loc.get("landing_page_url") or w.get("doi") or oid),
                    }
                )
            cursor = (d.get("meta") or {}).get("next_cursor")

    print(f"  OpenAlex candidates with direct PDFs & verified CC licence: {len(candidates)}", flush=True)
    browser_headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 NothingUpLibrary/0.2",
        "Accept": "application/pdf,application/octet-stream,*/*",
    }
    fetched_oa = 0
    for c in candidates:
        if fetched_oa >= max_openalex:
            break
        ident = f"oa-{c['oa_id']}"
        norm_t = re.sub(r"\W+", "", c["title"].lower())
        if ident in seen_keys or norm_t in seen_keys:
            continue
        try:
            rp = client.get(c["pdf_url"], headers=browser_headers, timeout=15)
            if rp.status_code != 200 or len(rp.content) < 5000 or rp.content[:4] != b"%PDF":
                continue
            body = _clean_pdf_bytes(rp.content)
        except Exception:
            continue
        if not _is_clean_english(body):
            continue
        # Require explicit mention of Russell (excludes Isaac Newton's Principia Mathematica papers)
        if not re.search(r"\brussell\b", body[:15000], re.I):
            continue
        if not _RUSSELL_RELEVANCE_RE.search(body[:12000]):
            continue
        # Skip non-English titles (e.g. Indonesian/Malay) that occasionally pass stopword checks
        if re.search(r"\b(persoalan|prediksi|analisis|filsafat|perspektif|menurut|bahasa|dalam)\b", c["title"], re.I):
            continue
        seen_keys.add(ident)
        seen_keys.add(norm_t)
        fetched_oa += 1
        src_url = c["doi"] or c["landing"] or c["pdf_url"]
        records.append(
            {
                "ident": ident,
                "title": c["title"],
                "authors": c["authors"],
                "year": int(c["year"]) if str(c.get("year") or "").isdigit() else None,
                "licence": c["licence"],
                "licence_raw": c["licence_raw"],
                "url": src_url,
                "origin_source": "openalex",
                "text": f"{c['title']}\nAuthors: {c['authors']}\nSource: {src_url}\nLicence: {c['licence']}\n\n{body}\n",
            }
        )
        print(f"  [openalex] {c['oa_id']} | {c['licence']} | {len(body):,} chars | {c['title'][:70]}", flush=True)
        time.sleep(0.3)

    dest = out_dir() / "oa-papers.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for rec in records:
            clean_rec = {k: (_sanitise_utf8(v) if isinstance(v, str) else v) for k, v in rec.items()}
            fh.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} verified English OA papers -> {dest}", flush=True)
    return records


def main() -> None:
    only_oa = "--oa-only" in sys.argv
    with httpx.Client(headers={"User-Agent": UA}, timeout=30, follow_redirects=True) as client:
        lords = [] if only_oa else fetch_lords_speeches(client)
        oa = fetch_oa_papers(client)
    print(
        f"\nDONE: {len(lords)} House of Lords speeches (OPL v3.0) + "
        f"{len(oa)} English OA papers (CC BY / CC BY-SA / CC0).",
        flush=True,
    )


if __name__ == "__main__":
    main()
