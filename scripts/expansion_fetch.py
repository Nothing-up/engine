#!/usr/bin/env python3
"""Resumable, polite fetcher for Open Knowledge, Formal Proof, Standards & ANZ Sovereign Expansion sources.

Writes raw repositories, dumps, XML trees and JSONL records under `<data_dir>/sources/expansion/<group>/`
with a pinned `manifest.json` recording provenance, commit SHAs and verified licence checks.

Strict commercial vs lab-only separation (enforced at fetch AND again at pack):
  Commercial (`--source commercial`):
    - tool-rust-rfcs     (MIT / Apache-2.0 — shallow clone of rust-lang/rfcs + LICENSE check)
    - maths-isabelle-afp (BSD-3-Clause only — AFP tarball / metadata filter; LGPL entries dropped)
    - maths-oeis         (CC BY-SA 4.0 — official oeis.org/names.gz & oeis.org/stripped.gz)
    - sci-nasa-ntrs      (US Gov PD — official ntrs.nasa.gov/api/citations/search; copyrighted items excluded)
    - sci-nist-pubs      (US Gov PD — NIST CSRC publications JSON feed + PDF text extraction via pypdf)
    - gov-nz-legislation (Public Domain NZ — legislation.govt.nz/subscribe/act/public/ bulk XML)
    - gov-au-pc-reports  (CC BY 4.0 — pc.gov.au completed inquiries & research reports; submissions excluded)
    - kno-wiktionary     (CC BY-SA 4.0 — dumps.wikimedia.org/enwiktionary/latest/enwiktionary-latest-pages-articles.xml.bz2)
  Research / Lab-only (`--source research`):
    - kno-mit-ocw        (CC BY-NC-SA 4.0 — MIT OpenCourseWare course sitemaps & lecture/problem-set text)

Examples:
    .venv/bin/python scripts/expansion_fetch.py --source tool-rust-rfcs
    .venv/bin/python scripts/expansion_fetch.py --source maths-oeis
    .venv/bin/python scripts/expansion_fetch.py --source sci-nasa-ntrs --limit 50
    .venv/bin/python scripts/expansion_fetch.py --source gov-nz-legislation --limit 50
    .venv/bin/python scripts/expansion_fetch.py --source commercial --limit 25
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nothingup.corpus.sources import open_knowledge_expansion as exp  # noqa: E402
from nothingup.kernel import paths  # noqa: E402

UA = "nothing-up-expansion-fetch/0.1 (open-licence corpus builder; polite rate limits; contact hello@nothingup.org)"
MAX_ONE_DOWNLOAD = 5_000_000_000  # 5 GB house ceiling per file

try:
    import truststore

    truststore.inject_into_ssl()
    SSL_CTX = ssl.create_default_context()
except ImportError:
    try:
        import certifi

        SSL_CTX = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        SSL_CTX = ssl.create_default_context()


def resolve_root(data_dir: str | None = None) -> Path:
    if data_dir:
        return Path(data_dir) / "sources" / "expansion"
    return paths.data_dir() / "sources" / "expansion"


def load_manifest(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "manifest.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def save_note(out_dir: Path, name: str, **row: Any) -> None:
    m = load_manifest(out_dir)
    m[name] = {**row, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_dir / "manifest.json")


def http_get(
    url: str,
    *,
    timeout: int = 45,
    tries: int = 4,
    max_bytes: int = MAX_ONE_DOWNLOAD,
    base_backoff: float = 2.0,
) -> bytes | None:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(262_144)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        print(f"  [skip] {url[:90]} exceeds {max_bytes} bytes", flush=True)
                        return None
                    chunks.append(chunk)
                return b"".join(chunks)
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return None
            wait = base_backoff * (2**attempt)
            print(f"  [retry] HTTP {e.code} for {url[:90]} (waiting {wait:.0f}s)", flush=True)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            wait = base_backoff * (2**attempt)
            print(f"  [retry] {str(e)[:80]} for {url[:90]} (waiting {wait:.0f}s)", flush=True)
            time.sleep(wait)
    return None


def download_stream(url: str, dest: Path, *, max_bytes: int = MAX_ONE_DOWNLOAD) -> bool:
    """Stream a large file directly to disk with atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=180, context=SSL_CTX) as resp, tmp.open("wb") as out:
            total = 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    tmp.unlink(missing_ok=True)
                    print(f"  [cap] {url} exceeded {max_bytes / 1e9:.1f} GB cap", flush=True)
                    return False
                out.write(chunk)
        tmp.replace(dest)
        print(f"  [ok] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        print(f"  [error] stream failed for {url}: {e}", flush=True)
        return False


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes using pypdf (if installed)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is required to extract PDF text (`uv run --with pypdf ...`)") from exc
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def _load_seen_ids(jsonl_path: Path) -> set[str]:
    seen: set[str] = set()
    if not jsonl_path.exists():
        return seen
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
                if rec.get("id"):
                    seen.add(str(rec["id"]))
            except Exception:  # noqa: BLE001
                continue
    return seen


# ============================================================================================================
# 1. Rust RFCs (MIT / Apache-2.0)
# ============================================================================================================


def fetch_rust_rfcs(root: Path) -> None:
    out_dir = root / "rust-rfcs"
    repo_dir = out_dir / "repo"
    url = "https://github.com/rust-lang/rfcs.git"
    out_dir.mkdir(parents=True, exist_ok=True)

    if (repo_dir / ".git").exists():
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only", "--depth", "1"], check=False, timeout=180)
    else:
        print("  [clone] rust-lang/rfcs...", flush=True)
        r = subprocess.run(
            ["git", "-c", "core.symlinks=false", "clone", "--depth", "1", url, str(repo_dir)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if r.returncode != 0:
            print(f"  [error] rust-lang/rfcs clone failed: {r.stderr[-200:]}", flush=True)
            return

    if not exp.verify_rust_rfcs_license(repo_dir):
        print("  [REJECTED LICENSE] rust-lang/rfcs failed MIT/Apache-2.0 verification; removing", flush=True)
        shutil.rmtree(repo_dir, ignore_errors=True)
        return

    sha = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15
    ).stdout.strip()
    count = len(list((repo_dir / "text").glob("*.md"))) if (repo_dir / "text").exists() else 0
    save_note(root, "tool-rust-rfcs", status="admitted", licence="MIT/Apache-2.0", commit=sha, files=count, url=url)
    print(f"  [ok] tool-rust-rfcs @ {sha[:10]} ({count} RFC markdown files)", flush=True)


# ============================================================================================================
# 2. Isabelle Archive of Formal Proofs (BSD-3-Clause subset ONLY)
# ============================================================================================================


def fetch_isabelle_afp(root: Path, *, limit: int | None = None) -> None:
    """Download the official AFP release tarball and extract ONLY BSD-licensed entries (LGPL strictly dropped)."""
    out_dir = root / "isabelle-afp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / "afp-current.tar.gz"
    url = "https://www.isa-afp.org/release/afp-current.tar.gz"
    if not download_stream(url, tar_path):
        return

    thys_out = out_dir / "thys"
    thys_out.mkdir(parents=True, exist_ok=True)
    metadata_index: dict[str, dict[str, Any]] = {}
    kept = skipped = 0

    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        # Index entry metadata / LICENSE files before extracting any .thy files
        by_entry: dict[str, list[tarfile.TarInfo]] = {}
        entry_lic: dict[str, str] = {}
        for m in members:
            parts = Path(m.name).parts
            if "thys" in parts:
                idx = parts.index("thys")
                if idx + 1 < len(parts):
                    ename = parts[idx + 1]
                    by_entry.setdefault(ename, []).append(m)
                    if m.isfile() and parts[-1] == "LICENSE":
                        f = tar.extractfile(m)
                        if f:
                            entry_lic[ename] = f.read().decode("utf-8", errors="replace")

        for ename in sorted(by_entry):
            if limit is not None and kept >= limit:
                break
            lic_txt = entry_lic.get(ename, "")
            if not lic_txt or exp._AFP_LGPL_RE.search(lic_txt) or not exp._AFP_BSD_RE.search(lic_txt):
                skipped += 1
                continue
            dest_entry = thys_out / ename
            dest_entry.mkdir(parents=True, exist_ok=True)
            for m in by_entry[ename]:
                if not m.isfile():
                    continue
                if not (m.name.endswith(".thy") or m.name.endswith("LICENSE")):
                    continue
                rel = Path(*Path(m.name).parts[Path(m.name).parts.index("thys") + 2 :])
                target = dest_entry / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                f = tar.extractfile(m)
                if f:
                    target.write_bytes(f.read())
            metadata_index[ename] = {"title": ename, "license": "BSD-3-Clause"}
            kept += 1

    (out_dir / "entries_metadata.json").write_text(json.dumps(metadata_index, indent=2), encoding="utf-8")
    save_note(
        root,
        "maths-isabelle-afp",
        status="admitted",
        licence="BSD-3-Clause",
        kept_entries=kept,
        skipped_non_bsd=skipped,
        url=url,
    )
    print(f"  [ok] maths-isabelle-afp: {kept} BSD entries extracted ({skipped} LGPL/non-BSD excluded)", flush=True)


# ============================================================================================================
# 3. OEIS (CC BY-SA 4.0)
# ============================================================================================================


def fetch_oeis(root: Path) -> None:
    out_dir = root / "oeis"
    ok1 = download_stream("https://oeis.org/names.gz", out_dir / "names.gz")
    time.sleep(1.0)
    ok2 = download_stream("https://oeis.org/stripped.gz", out_dir / "stripped.gz")
    if ok1 and ok2:
        save_note(root, "maths-oeis", status="admitted", licence="CC BY-SA 4.0", url="https://oeis.org/")


# ============================================================================================================
# 4. NASA Technical Reports Server (US Gov Public Domain ONLY)
# ============================================================================================================


def fetch_nasa_ntrs(root: Path, *, limit: int = 200) -> None:
    out_dir = root / "nasa-ntrs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "nasa_ntrs.jsonl"
    seen = _load_seen_ids(out_jsonl)
    got = skipped = 0
    page_size = 25
    start = 0

    with out_jsonl.open("a", encoding="utf-8") as fh:
        while got < limit:
            url = (
                "https://ntrs.nasa.gov/api/citations/search?"
                + urllib.parse.urlencode(
                    {
                        "stiType": "TECHNICAL_MEMORANDUM,TECHNICAL_REPORT,SPECIAL_PUBLICATION,HANDBOOK",
                        "distribution": "PUBLIC",
                        "page.size": page_size,
                        "page.from": start,
                    }
                )
            )
            raw = http_get(url)
            if not raw:
                break
            payload = json.loads(raw.decode("utf-8", errors="replace"))
            results = payload.get("results") or []
            if not results:
                break
            for item in results:
                if got >= limit:
                    break
                cid = str(item.get("id") or "")
                if not cid or cid in seen:
                    continue
                cright = item.get("copyright") or {}
                ctype = str(cright.get("determinationType") or "").upper()
                cnotice = str(cright.get("statement") or cright.get("licenseType") or "")
                probe = {
                    "copyright_type": ctype,
                    "copyright_notice": cnotice,
                    "copyright_restricted": bool(cright.get("thirdPartyContentCondition")),
                }
                if not exp.is_nasa_ntrs_public_domain(probe):
                    skipped += 1
                    continue
                # Prefer full-text PDF download from NTRS downloads if available, else rich abstract/description
                title = str(item.get("title") or "").strip()
                abstract = str(item.get("abstract") or "").strip()
                full_text = abstract
                for dl in item.get("downloads") or []:
                    links = dl.get("links") or {}
                    pdf_rel = links.get("fulltext") or links.get("pdf") or ""
                    if pdf_rel:
                        pdf_url = pdf_rel if pdf_rel.startswith("http") else f"https://ntrs.nasa.gov{pdf_rel}"
                        time.sleep(1.0)
                        pdf_bytes = http_get(pdf_url, max_bytes=30_000_000)
                        if pdf_bytes and pdf_bytes[:4] == b"%PDF":
                            try:
                                extracted = extract_pdf_text(pdf_bytes)
                                if len(extracted) > len(full_text):
                                    full_text = extracted
                            except Exception:  # noqa: BLE001
                                pass
                        break
                if len(full_text) < 250:
                    continue
                pub_year = ""
                for d in item.get("publications") or []:
                    if d.get("publicationDate"):
                        pub_year = str(d["publicationDate"])[:4]
                        break
                rec = {
                    "id": cid,
                    "title": title,
                    "year": pub_year,
                    "copyright_type": ctype,
                    "copyright_notice": cnotice or "US Government Work (Public Domain)",
                    "licence": "Public Domain (17 U.S.C. § 105)",
                    "url": f"https://ntrs.nasa.gov/citations/{cid}",
                    "text": full_text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                seen.add(cid)
                got += 1
            start += page_size
            time.sleep(1.5)

    save_note(
        root,
        "sci-nasa-ntrs",
        status="admitted",
        licence="public-domain-us-gov",
        fetched=got,
        skipped_copyrighted=skipped,
        url="https://ntrs.nasa.gov/",
    )
    print(f"  [ok] sci-nasa-ntrs: +{got} US Gov PD reports ({skipped} copyrighted skipped)", flush=True)


# ============================================================================================================
# 5. NIST Special Publications & FIPS (US Gov Public Domain)
# ============================================================================================================


def fetch_nist_pubs(root: Path, *, limit: int = 100) -> None:
    out_dir = root / "nist-pubs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "nist_pubs.jsonl"
    seen = _load_seen_ids(out_jsonl)

    # Official NIST CSRC publications index JSON
    index_url = "https://csrc.nist.gov/csrc/media/feeds/metanorma/csrc-publications.json"
    raw = http_get(index_url, timeout=60)
    if not raw:
        # Fallback: NIST CSRC Atom/JSON catalog endpoint
        index_url = "https://csrc.nist.gov/publications/sp"
        raw = http_get(index_url, timeout=60)
        if not raw:
            print("  [warn] could not fetch NIST CSRC index", flush=True)
            return

    got = 0
    if index_url.endswith(".json"):
        entries = json.loads(raw.decode("utf-8", errors="replace"))
        if isinstance(entries, dict):
            entries = entries.get("publications") or entries.get("items") or []
    else:
        # Extract nvlpubs.nist.gov PDF links from HTML listing
        pdfs = sorted(set(re.findall(r"https://nvlpubs\.nist\.gov/nistpubs/[^\"'\s>]+\.pdf", raw.decode("utf-8", errors="replace"))))
        entries = [{"doc_id": Path(u).stem, "title": Path(u).stem, "pdf_url": u} for u in pdfs]

    with out_jsonl.open("a", encoding="utf-8") as fh:
        for item in entries:
            if got >= limit:
                break
            doc_id = str(item.get("doc_id") or item.get("docidentifier") or item.get("id") or "").strip()
            pdf_url = str(item.get("pdf_url") or item.get("url") or "").strip()
            if not doc_id or doc_id in seen or not pdf_url.endswith(".pdf"):
                continue
            time.sleep(1.5)
            pdf_bytes = http_get(pdf_url, max_bytes=30_000_000)
            if not pdf_bytes or pdf_bytes[:4] != b"%PDF":
                continue
            try:
                text = extract_pdf_text(pdf_bytes)
            except Exception:  # noqa: BLE001
                continue
            if len(text) < 400:
                continue
            rec = {
                "id": doc_id,
                "title": str(item.get("title") or doc_id).strip(),
                "year": str(item.get("published") or item.get("year") or "")[:4],
                "licence": "Public Domain (17 U.S.C. § 105)",
                "url": pdf_url,
                "text": text,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            seen.add(doc_id)
            got += 1

    save_note(root, "sci-nist-pubs", status="admitted", licence="public-domain-us-gov", fetched=got, url=index_url)
    print(f"  [ok] sci-nist-pubs: +{got} NIST publications fetched", flush=True)


# ============================================================================================================
# 6. New Zealand Legislation Bulk XML (public-domain-nz — Copyright Act 1994, s 27)
# ============================================================================================================


def fetch_nz_legislation(root: Path, *, limit: int = 200) -> None:
    """Walk the official PCO `legislation.govt.nz/subscribe/act/public/` XML directory politely."""
    out_dir = root / "nz-legislation" / "xml"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://www.legislation.govt.nz/subscribe/act/public/"
    index_bytes = http_get(base_url)
    if not index_bytes:
        print("  [warn] could not fetch legislation.govt.nz subscribe index", flush=True)
        return
    years = sorted(
        set(re.findall(r'href="((?:19|20)\d{2}/)"', index_bytes.decode("utf-8", errors="replace"))),
        reverse=True,
    )
    got = 0
    for yr in years:
        if got >= limit:
            break
        yr_bytes = http_get(base_url + yr)
        if not yr_bytes:
            continue
        act_dirs = re.findall(r'href="(\d{4}/)"', yr_bytes.decode("utf-8", errors="replace"))
        for adir in act_dirs:
            if got >= limit:
                break
            dest = out_dir / f"nz-{yr.strip('/')}-{adir.strip('/')}.xml"
            if dest.exists():
                continue
            ver_url = f"{base_url}{yr}{adir}"
            ver_bytes = http_get(ver_url)
            if not ver_bytes:
                continue
            versions = sorted(re.findall(r'href="(\d+\.\d+/)"', ver_bytes.decode("utf-8", errors="replace")))
            if not versions:
                continue
            latest_url = ver_url + versions[-1]
            latest_bytes = http_get(latest_url)
            if not latest_bytes:
                continue
            xml_files = re.findall(r'href="([^"]+\.xml)"', latest_bytes.decode("utf-8", errors="replace"))
            if not xml_files:
                continue
            time.sleep(1.0)
            xml_bytes = http_get(latest_url + xml_files[0])
            if xml_bytes:
                dest.write_bytes(xml_bytes)
                got += 1

    save_note(root, "gov-nz-legislation", status="admitted", licence="public-domain-nz", fetched=got, url=base_url)
    print(f"  [ok] gov-nz-legislation: +{got} NZ Acts XML downloaded", flush=True)


# ============================================================================================================
# 7. Australian Productivity Commission Final Reports (CC BY 4.0)
# ============================================================================================================


def fetch_au_pc_reports(root: Path, *, limit: int = 50) -> None:
    """Fetch completed Productivity Commission final inquiry reports (excluding third-party submissions)."""
    out_dir = root / "au-pc-reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "pc_reports.jsonl"
    seen = _load_seen_ids(out_jsonl)

    index_url = "https://www.pc.gov.au/inquiries/completed"
    raw = http_get(index_url)
    if not raw:
        print("  [warn] could not fetch pc.gov.au completed inquiries index", flush=True)
        return
    slugs = sorted(
        set(re.findall(r'href="(/inquiries/completed/[a-z0-9-]+)"', raw.decode("utf-8", errors="replace")))
    )
    got = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for slug in slugs:
            if got >= limit:
                break
            report_url = f"https://www.pc.gov.au{slug}/report"
            time.sleep(2.0)
            page = http_get(report_url)
            if not page:
                continue
            html_str = page.decode("utf-8", errors="replace")
            # Only fetch official report PDFs (never /submissions/ which carry third-party copyright)
            pdfs = [
                u
                for u in sorted(set(re.findall(r'href="([^"]+\.pdf)"', html_str, re.I)))
                if "submission" not in u.lower()
            ]
            for rel_pdf in pdfs[:3]:
                if got >= limit:
                    break
                pdf_url = rel_pdf if rel_pdf.startswith("http") else f"https://www.pc.gov.au{rel_pdf}"
                rid = f"{slug.strip('/')}/{Path(urllib.parse.urlparse(pdf_url).path).stem}"
                if rid in seen:
                    continue
                time.sleep(2.0)
                pdf_bytes = http_get(pdf_url, max_bytes=40_000_000)
                if not pdf_bytes or pdf_bytes[:4] != b"%PDF":
                    continue
                try:
                    text = extract_pdf_text(pdf_bytes)
                except Exception:  # noqa: BLE001
                    continue
                if len(text) < 500:
                    continue
                rec = {
                    "id": rid,
                    "title": f"Productivity Commission Report: {slug.split('/')[-1].replace('-', ' ').title()}",
                    "licence": "CC BY 4.0 (Commonwealth of Australia, Productivity Commission)",
                    "url": pdf_url,
                    "text": text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                seen.add(rid)
                got += 1

    save_note(root, "gov-au-pc-reports", status="admitted", licence="cc-by-4.0", fetched=got, url=index_url)
    print(f"  [ok] gov-au-pc-reports: +{got} Productivity Commission reports fetched", flush=True)


# ============================================================================================================
# 8. English Wiktionary Dump (CC BY-SA 4.0)
# ============================================================================================================


def fetch_wiktionary(root: Path) -> None:
    out_dir = root / "wiktionary"
    url = "https://dumps.wikimedia.org/enwiktionary/latest/enwiktionary-latest-pages-articles.xml.bz2"
    dest = out_dir / "enwiktionary-latest-pages-articles.xml.bz2"
    if download_stream(url, dest):
        save_note(root, "kno-wiktionary", status="admitted", licence="CC BY-SA 4.0", url=url)


# ============================================================================================================
# 9. MIT OpenCourseWare (CC BY-NC-SA 4.0 — Research / Lab-only)
# ============================================================================================================


def fetch_mit_ocw(root: Path, *, limit: int = 30) -> None:
    """Fetch MIT OCW public course sitemaps & text pages (CC BY-NC-SA 4.0, strictly lab-only)."""
    out_dir = root / "mit-ocw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "mit_ocw.jsonl"
    seen = _load_seen_ids(out_jsonl)

    sitemap_url = "https://ocw.mit.edu/sitemap.xml"
    raw = http_get(sitemap_url)
    if not raw:
        print("  [warn] could not fetch ocw.mit.edu sitemap", flush=True)
        return
    course_sitemaps = re.findall(r"<loc>(https://ocw\.mit\.edu/courses/[^<]+/sitemap\.xml)</loc>", raw.decode("utf-8", errors="replace"))
    got = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for cs_url in course_sitemaps:
            if got >= limit:
                break
            time.sleep(1.5)
            cs_raw = http_get(cs_url)
            if not cs_raw:
                continue
            pages = [
                u
                for u in re.findall(r"<loc>(https://ocw\.mit\.edu/courses/[^<]+)</loc>", cs_raw.decode("utf-8", errors="replace"))
                if any(k in u for k in ("lecture-notes", "syllabus", "readings", "assignments", "exams"))
            ]
            for page_url in pages[:4]:
                if got >= limit:
                    break
                if page_url in seen:
                    continue
                time.sleep(1.5)
                html_bytes = http_get(page_url)
                if not html_bytes:
                    continue
                html_str = html_bytes.decode("utf-8", errors="replace")
                m_title = re.search(r"<title>(.*?)</title>", html_str, re.S | re.I)
                title = re.sub(r"\s+", " ", m_title.group(1)).strip() if m_title else page_url
                # Extract main article text
                m_main = re.search(r"<main\b[^>]*>(.*?)</main>", html_str, re.S | re.I)
                body_html = m_main.group(1) if m_main else html_str
                body_html = re.sub(r"<(script|style|nav|header|footer)\b.*?</\1>", "", body_html, flags=re.S | re.I)
                text = exp.pk.html_text(body_html)
                if len(text) < 400:
                    continue
                rec = {
                    "id": page_url,
                    "title": title,
                    "licence": "CC BY-NC-SA 4.0 (MIT OpenCourseWare — non-commercial lab use only)",
                    "url": page_url,
                    "text": text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                seen.add(page_url)
                got += 1

    save_note(root, "kno-mit-ocw", status="admitted", licence="cc-by-nc-sa-4.0", fetched=got, url=sitemap_url)
    print(f"  [ok] kno-mit-ocw (LAB ONLY): +{got} MIT OCW course pages fetched", flush=True)


# ============================================================================================================
# CLI
# ============================================================================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch open knowledge, formal proof, standards & sovereign expansion corpora")
    ap.add_argument(
        "--source",
        default="commercial",
        choices=["all", "commercial", "research", *exp.SOURCES.keys()],
        help="Which source or licence tier to fetch (default: commercial)",
    )
    ap.add_argument("--limit", type=int, default=100, help="Per-source item limit for API/web fetchers")
    ap.add_argument("--data-dir", default=None, help="Override Nothing Up data directory")
    args = ap.parse_args(argv)

    root = resolve_root(args.data_dir)
    if args.source == "all":
        targets = list(exp.SOURCES.keys())
    elif args.source == "commercial":
        targets = list(exp.COMMERCIAL_SOURCES)
    elif args.source == "research":
        targets = list(exp.RESEARCH_SOURCES)
    else:
        targets = [args.source]

    for key in targets:
        print(f"=== Fetching {key} ===", flush=True)
        if key == "tool-rust-rfcs":
            fetch_rust_rfcs(root)
        elif key == "maths-isabelle-afp":
            fetch_isabelle_afp(root, limit=args.limit)
        elif key == "maths-oeis":
            fetch_oeis(root)
        elif key == "sci-nasa-ntrs":
            fetch_nasa_ntrs(root, limit=args.limit)
        elif key == "sci-nist-pubs":
            fetch_nist_pubs(root, limit=args.limit)
        elif key == "gov-nz-legislation":
            fetch_nz_legislation(root, limit=args.limit)
        elif key == "gov-au-pc-reports":
            fetch_au_pc_reports(root, limit=args.limit)
        elif key == "kno-wiktionary":
            fetch_wiktionary(root)
        elif key == "kno-mit-ocw":
            fetch_mit_ocw(root, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
