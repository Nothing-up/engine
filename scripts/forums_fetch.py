#!/usr/bin/env python3
"""Resumable, polite fetcher for Intellectual Forums, Open Peer Review & Technical Mailing Lists.

Writes raw dumps under `<data_dir>/sources/forums/<group>/` with per-source `manifest.json`
and resume checkpoints so interrupted runs continue cleanly without duplicating work.

Strict licence-wall separation:
  Phase 1 (Commercial, wall=""):
    - for-se-maths-logic      (CC BY-SA 4.0)
    - for-se-sciences         (CC BY-SA 4.0; skips already-held physics/chemistry/biology/astronomy)
    - for-se-humanities-gov   (CC BY-SA 4.0)
    - for-open-peer-review    (CC BY 4.0 / CC0 verified per JATS XML; ND/NC/unlicensed rejected)
    - for-biostars            (CC BY 4.0)
  Phase 2 (Research / Lab-only, wall=LAB_ONLY):
    - for-discourse-rust        (CC BY-NC-SA 3.0, /tos verified before saving)
    - for-discourse-python      (CC BY-NC-SA 3.0, /tos verified before saving)
    - for-discourse-ethresearch (CC BY-NC-SA 3.0, /tos verified before saving)
    - for-ml-ietf               (noncommercial-archive via official rsync.ietf.org)
    - for-ml-w3c                (noncommercial-archive via lists.w3.org)
    - for-ml-python             (noncommercial-archive via mail.python.org HyperKitty exports)
    - for-ml-lkml               (noncommercial-archive via lore.kernel.org public-inbox t.mbox.gz)

Examples:
    .venv/bin/python scripts/forums_fetch.py --source for-se-sciences --limit 1
    .venv/bin/python scripts/forums_fetch.py --source phase1
    .venv/bin/python scripts/forums_fetch.py --source phase2
"""

from __future__ import annotations

import argparse
import html
import json
import re
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure `src/` is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nothingup.corpus.sources import forums  # noqa: E402
from nothingup.kernel import paths  # noqa: E402

UA = "nothing-up-forums-fetch/0.1 (open-licence corpus builder; polite rate limits; contact hello@nothingup.org)"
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


def resolve_forums_dir(data_dir: str | None = None) -> Path:
    if data_dir:
        return Path(data_dir) / "sources" / "forums"
    return paths.data_dir() / "sources" / "forums"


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
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "manifest.json")


def http_get(
    url: str,
    *,
    timeout: int = 30,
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
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404, 410):
                print(f"  [http {exc.code}] {url[:95]}", flush=True)
                return None
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait = float(retry_after) if (retry_after and retry_after.isdigit()) else base_backoff * (2**attempt)
            wait = min(wait, 60.0)
            print(f"  [http {exc.code}] {url[:85]} — retry {attempt + 1}/{tries} in {wait:.1f}s", flush=True)
            time.sleep(wait)
        except Exception as exc:  # noqa: BLE001
            wait = min(base_backoff * (2**attempt), 45.0)
            print(f"  [{type(exc).__name__}] {url[:85]} — retry {attempt + 1}/{tries} in {wait:.1f}s: {exc}", flush=True)
            time.sleep(wait)
    return None


def download_file(url: str, dest: Path, *, timeout: int = 600) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": UA}
            mode = "wb"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
                if existing > 0 and resp.status == 200:
                    # Server ignored Range header; start cleanly
                    mode = "wb"
                    existing = 0
                total = existing
                last_log = time.monotonic()
                with tmp.open(mode) as fh:
                    while True:
                        chunk = resp.read(524_288)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_ONE_DOWNLOAD:
                            raise RuntimeError(f"exceeded {MAX_ONE_DOWNLOAD} byte download cap")
                        fh.write(chunk)
                        now = time.monotonic()
                        if now - last_log >= 20.0:
                            print(f"    [downloading] {dest.name}: {total / 1e6:.1f} MB", flush=True)
                            last_log = now
            tmp.replace(dest)
            print(f"  [saved] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            wait = min(8 * (attempt + 1), 45)
            print(f"  [retry {attempt + 1}/4] {dest.name} in {wait}s: {exc}", flush=True)
            time.sleep(wait)
    return False


# ============================================================================================================
# 1. STACK EXCHANGE (Commercial, CC BY-SA 4.0)
# ============================================================================================================

def fetch_se_pack(source_key: str, root_dir: Path, *, limit: int | None = None) -> None:
    files = list(forums.SE_PACK_FILES[source_key])
    # Guard against accidental duplication of already-ingested SE sites
    for fname in files:
        slug = forums.se_site_slug(fname)
        if slug in forums.ALREADY_HELD_SE_SITES:
            raise ValueError(f"Refusing to fetch duplicate Stack Exchange site {slug!r} in {source_key}")

    out_dir = root_dir / forums.SOURCES[source_key]["group"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # When --limit is set (smoke test), fetch smallest files first
    if limit is not None:
        # Order smaller archives first so smoke tests stay fast
        small_first = sorted(files, key=lambda n: (1 if "math.stackexchange" in n or "mathoverflow" in n else 0, n))
        files = small_first[:limit]

    print(f"\n=== [{source_key}] Fetching {len(files)} Stack Exchange archive(s) -> {out_dir} ===", flush=True)
    for fname in files:
        url = f"https://archive.org/download/stackexchange/{fname}"
        dest = out_dir / fname
        if download_file(url, dest, timeout=900):
            save_note(
                out_dir,
                f"stackexchange:{forums.se_site_slug(fname)}",
                period="in",
                licence="CC BY-SA 4.0",
                url=url,
                path=fname,
                bytes=dest.stat().st_size,
            )


# ============================================================================================================
# 2. OPEN PEER REVIEW (Commercial, CC BY 4.0 / CC0)
# ============================================================================================================

OPR_QUERIES: list[tuple[str, str, int]] = [
    ("f1000", 'JOURNAL:"F1000Res" AND OPEN_ACCESS:y AND HAS_FT:y', 300),
    ("peerj", 'JOURNAL:"PeerJ" AND OPEN_ACCESS:y AND HAS_FT:y', 100),
    ("plos", 'PUBLISHER:"Public Library of Science" AND OPEN_ACCESS:y AND HAS_FT:y AND "Decision Letter"', 100),
]


def _harvest_elife_github(out_dir: Path, *, max_threads: int = 5000) -> int:
    """Shallow-clone `elifesciences/elife-article-xml` and extract verified CC BY/CC0 peer reviews."""
    elife_jsonl = out_dir / "elife_github_reviews.jsonl"
    if elife_jsonl.exists() and elife_jsonl.stat().st_size > 0:
        existing = sum(1 for _ in elife_jsonl.open(encoding="utf-8"))
        if existing >= min(max_threads, 500):
            print(f"  [opr:elife-gh] cached {existing:,} eLife peer-review threads", flush=True)
            return existing

    repo_dir = out_dir / "_elife_article_xml"
    if not (repo_dir / ".git").exists():
        print("  [opr:elife-gh] shallow cloning elifesciences/elife-article-xml...", flush=True)
        r = subprocess.run(
            [
                "git",
                "-c",
                "core.symlinks=false",
                "clone",
                "--depth",
                "1",
                "https://github.com/elifesciences/elife-article-xml.git",
                str(repo_dir),
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if r.returncode != 0:
            print(f"  [opr:elife-gh] clone failed: {r.stderr.strip()[-200:]}", flush=True)
            return 0

    articles_dir = repo_dir / "articles"
    if not articles_dir.exists():
        return 0
    # Keep only the latest version (highest -vN) per article ID to avoid duplicating revisions
    latest_by_id: dict[str, Path] = {}
    for xp in sorted(articles_dir.glob("*.xml")):
        base_id = re.sub(r"-v\d+\.xml$", "", xp.name)
        latest_by_id[base_id] = xp
    xml_files = sorted(latest_by_id.values(), reverse=True)
    print(f"  [opr:elife-gh] parsing {len(xml_files):,} unique eLife articles (cap {max_threads:,})...", flush=True)

    kept = rejected_lic = no_review = 0
    tmp_path = elife_jsonl.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for xp in xml_files:
            if kept >= max_threads:
                break
            try:
                xml_str = xp.read_text(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                continue
            if forums.classify_open_peer_review_licence(xml_str) is None:
                rejected_lic += 1
                continue
            parsed = forums.parse_jats_peer_review(xml_str)
            if parsed is None:
                no_review += 1
                continue
            rec = {
                "id": xp.stem,
                "source_venue": "elife-github",
                "url": f"https://elifesciences.org/articles/{xp.stem.split('-')[1] if '-' in xp.stem else xp.stem}",
                **parsed,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 500 == 0:
                print(f"    [opr:elife-gh] extracted {kept:,} threads (rejected_lic={rejected_lic})", flush=True)
    tmp_path.replace(elife_jsonl)
    print(f"  [opr:elife-gh] done: {kept:,} CC BY/CC0 eLife threads (rejected_lic={rejected_lic}, no_review={no_review})", flush=True)
    return kept


def fetch_open_peer_review(root_dir: Path, *, limit: int | None = None, workers: int = 4) -> None:
    out_dir = root_dir / "open-peer-review"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "peer_reviews.jsonl"
    seen_path = out_dir / "seen_pmcids.txt"

    elife_gh_kept = 0
    if limit is None:
        elife_gh_kept = _harvest_elife_github(out_dir, max_threads=8000)

    seen: set[str] = set()
    if seen_path.exists():
        seen = {ln.strip() for ln in seen_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    kept = 0
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as fh:
            kept = sum(1 for _ in fh)

    queries = [("elife", 'JOURNAL:"Elife" AND OPEN_ACCESS:y AND HAS_FT:y', limit)] if limit is not None else OPR_QUERIES
    target_total = limit if limit is not None else (kept + sum(cap for _, _, cap in OPR_QUERIES))
    print(
        f"\n=== [for-open-peer-review] EPMC supplement target {target_total} (cached: {kept}, elife_gh: {elife_gh_kept:,}) ===",
        flush=True,
    )
    if kept >= target_total:
        print(f"  [cached] already have {kept} EPMC open peer-review threads", flush=True)
        return

    rejected_lic = 0
    no_review = 0
    lock = threading.Lock()

    def _pull(pmcid: str, pub_year: str, source_tag: str) -> tuple[str, dict[str, Any] | None]:
        raw = http_get(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
            timeout=45,
            tries=2,
            max_bytes=20_000_000,
        )
        if not raw:
            return ("no_review", None)
        xml_str = raw.decode("utf-8", errors="replace")
        if forums.classify_open_peer_review_licence(xml_str) is None:
            return ("rejected_lic", None)
        parsed = forums.parse_jats_peer_review(xml_str)
        if parsed is None:
            return ("no_review", None)
        rec = {
            "id": pmcid,
            "source_venue": source_tag,
            "year": pub_year,
            "url": f"https://europepmc.org/article/PMC/{pmcid}",
            **parsed,
        }
        return ("ok", rec)

    with (
        jsonl_path.open("a", encoding="utf-8") as out_fh,
        seen_path.open("a", encoding="utf-8") as seen_fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for tag, query, default_cap in queries:
            if kept >= target_total:
                break
            q_cap = min(default_cap, target_total - kept)
            q_kept = 0
            cursor = "*"
            pages_checked = 0
            max_pages = 3 if limit is not None else 15
            print(f"  [opr:{tag}] searching up to {q_cap} threads...", flush=True)
            while q_kept < q_cap and kept < target_total and pages_checked < max_pages:
                pages_checked += 1
                params = urllib.parse.urlencode(
                    {
                        "query": query,
                        "resultType": "lite",
                        "pageSize": "50" if limit is not None else "100",
                        "cursorMark": cursor,
                        "format": "json",
                    }
                )
                raw = http_get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}", timeout=30, tries=3)
                if not raw:
                    break
                payload = json.loads(raw.decode("utf-8"))
                results = ((payload.get("resultList") or {}).get("result")) or []
                next_cursor = payload.get("nextCursorMark")
                if not results:
                    break

                batch: list[tuple[str, str]] = []
                for item in results:
                    pmcid = str(item.get("pmcid") or "").strip()
                    if not pmcid or pmcid in seen:
                        continue
                    seen.add(pmcid)
                    seen_fh.write(pmcid + "\n")
                    batch.append((pmcid, str(item.get("pubYear") or "")[:4]))
                    if limit is not None and len(batch) >= max(limit * 3, 12):
                        break
                seen_fh.flush()

                if batch:
                    futs = [pool.submit(_pull, pmcid, yr, tag) for pmcid, yr in batch]
                    for fut in as_completed(futs):
                        status, rec = fut.result()
                        with lock:
                            if status == "ok" and rec is not None and kept < target_total and q_kept < q_cap:
                                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                kept += 1
                                q_kept += 1
                                if kept % 50 == 0:
                                    out_fh.flush()
                                    print(
                                        f"    [opr] epmc_kept={kept}/{target_total} (rejected_lic={rejected_lic}, no_review={no_review})",
                                        flush=True,
                                    )
                            elif status == "rejected_lic":
                                rejected_lic += 1
                            else:
                                no_review += 1
                    out_fh.flush()

                if not next_cursor or next_cursor == cursor:
                    break
                cursor = next_cursor

    save_note(
        out_dir,
        "open_peer_review",
        period="in",
        licence="CC BY 4.0 / CC0 (verified per XML; ND/NC excluded)",
        elife_github_threads=elife_gh_kept,
        epmc_threads=kept,
        rejected_licence=rejected_lic,
        no_review_subarticles=no_review,
        path="elife_github_reviews.jsonl + peer_reviews.jsonl",
    )
    print(
        f"  [for-open-peer-review] done: {elife_gh_kept:,} eLife GitHub + {kept:,} EPMC threads "
        f"(rejected_lic={rejected_lic}, no_review={no_review})",
        flush=True,
    )


# ============================================================================================================
# 3. BIOSTARS (Commercial, CC BY 4.0)
# ============================================================================================================

def fetch_biostars(root_dir: Path, *, limit: int | None = None) -> None:
    """Fetch CC BY 4.0 Biostars Q&A corpus via sanctioned Hugging Face dataset `cannin/biostars_qa`.

    (Direct `www.biostars.org` API endpoints currently return HTTP 403 WAF; `cannin/biostars_qa`
    is explicitly licensed CC BY 4.0 and contains answered, positive-vote Biostars Q&A threads.)
    """
    out_dir = root_dir / "biostars"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/datasets/cannin/biostars_qa/resolve/main/biostars_qa.parquet"
    dest = out_dir / "biostars_qa.parquet"
    print(f"\n=== [for-biostars] Fetching CC BY 4.0 Biostars Q&A parquet -> {dest} ===", flush=True)
    if download_file(url, dest, timeout=300):
        rows_count = 0
        try:
            import pyarrow.parquet as pq

            tbl = pq.read_table(dest)
            rows_count = tbl.num_rows
            if limit is not None and limit < rows_count:
                # For smoke-test mode, leave full parquet cached (only ~3 MB) and note row count
                print(f"  [for-biostars] parquet has {rows_count:,} rows (limit={limit} applies at pack/verify)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] could not count parquet rows: {exc}", flush=True)
        save_note(
            out_dir,
            "biostars_qa_hf",
            period="in",
            licence="CC BY 4.0",
            url=url,
            path="biostars_qa.parquet",
            rows=rows_count,
            bytes=dest.stat().st_size,
        )


# ============================================================================================================
# 4. DISCOURSE TECHNICAL FORUMS (Research / LAB_ONLY, CC BY-NC-SA 3.0)
# ============================================================================================================

DISCOURSE_HOSTS: dict[str, str] = {
    "for-discourse-rust": "https://internals.rust-lang.org",
    "for-discourse-python": "https://discuss.python.org",
    "for-discourse-ethresearch": "https://ethresear.ch",
}


def fetch_discourse(source_key: str, root_dir: Path, *, limit: int | None = None, delay_s: float = 0.8) -> None:
    base_url = DISCOURSE_HOSTS[source_key].rstrip("/")
    out_dir = root_dir / forums.SOURCES[source_key]["group"]
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "topics.jsonl"
    seen_path = out_dir / "seen_topics.txt"

    # Mandatory ToS licence verification BEFORE saving any content
    tos_raw = http_get(f"{base_url}/tos", timeout=20, tries=3)
    if not tos_raw or not forums.verify_discourse_tos(tos_raw.decode("utf-8", errors="replace")):
        raise RuntimeError(f"[{source_key}] Refusing to fetch: {base_url}/tos did not confirm CC BY-NC-SA!")
    print(f"\n=== [{source_key}] Verified CC BY-NC-SA in {base_url}/tos ===", flush=True)

    seen: set[int] = set()
    if seen_path.exists():
        for ln in seen_path.read_text(encoding="utf-8").splitlines():
            if ln.strip().isdigit():
                seen.add(int(ln.strip()))

    saved = 0
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as fh:
            saved = sum(1 for _ in fh)

    target = limit if limit is not None else 400
    if saved >= target:
        print(f"  [cached] {source_key}: already have {saved} topics (target {target})", flush=True)
        return

    # Load category map once for clean category names & trivial-category filtering
    cat_map: dict[int, str] = {}
    cats_raw = http_get(f"{base_url}/categories.json", timeout=20, tries=2)
    if cats_raw:
        try:
            for c in ((json.loads(cats_raw).get("category_list") or {}).get("categories")) or []:
                cat_map[int(c["id"])] = str(c.get("name") or "")
        except Exception:  # noqa: BLE001
            pass

    # Walk /top.json?period=all first (highest-signal design threads), then /latest.json
    feeds = [f"{base_url}/top.json?period=all", f"{base_url}/latest.json"]
    with jsonl_path.open("a", encoding="utf-8") as out_fh, seen_path.open("a", encoding="utf-8") as seen_fh:
        for feed_base in feeds:
            if saved >= target:
                break
            page = 0
            max_pages = 2 if limit is not None else 25
            while saved < target and page < max_pages:
                sep = "&" if "?" in feed_base else "?"
                list_url = f"{feed_base}{sep}page={page}"
                raw = http_get(list_url, timeout=25, tries=3)
                time.sleep(delay_s)
                if not raw:
                    break
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    break
                topics = ((data.get("topic_list") or {}).get("topics")) or []
                if not topics:
                    break

                for t in topics:
                    if saved >= target:
                        break
                    tid = int(t.get("id") or 0)
                    if not tid or tid in seen:
                        continue
                    # Pre-filter low-signal stubs before fetching individual topic JSON
                    posts_count = int(t.get("posts_count") or 0)
                    if posts_count < 3 or t.get("pinned_globally"):
                        seen.add(tid)
                        seen_fh.write(f"{tid}\n")
                        continue

                    seen.add(tid)
                    seen_fh.write(f"{tid}\n")
                    seen_fh.flush()

                    t_raw = http_get(f"{base_url}/t/{tid}.json?include_raw=false", timeout=25, tries=3)
                    time.sleep(delay_s)
                    if not t_raw:
                        continue
                    try:
                        t_json = json.loads(t_raw.decode("utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    cid = t_json.get("category_id")
                    if cid is not None and int(cid) in cat_map:
                        t_json["category_name"] = cat_map[int(cid)]
                    # Confirm topic passes quality formatting before saving
                    if forums.format_discourse_thread(t_json) is None:
                        continue
                    out_fh.write(json.dumps(t_json, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    saved += 1
                    if saved % 25 == 0:
                        print(f"    [{source_key}] saved {saved}/{target} multi-turn threads", flush=True)
                page += 1

    save_note(
        out_dir,
        source_key,
        period="in",
        licence="CC BY-NC-SA 3.0 (verified in /tos)",
        wall=forums.LAB_ONLY,
        url=base_url,
        topics=saved,
        path="topics.jsonl",
        bytes=jsonl_path.stat().st_size if jsonl_path.exists() else 0,
    )
    print(f"  [{source_key}] done: {saved} verified multi-turn threads", flush=True)


# ============================================================================================================
# 5. STANDARDS & OSS MAILING LISTS (Research / LAB_ONLY, noncommercial-archive)
# ============================================================================================================

IETF_LISTS: tuple[str, ...] = ("ietf", "tls", "httpbis", "quic", "dnsop")
IETF_YEARS: tuple[str, ...] = ("2023", "2024", "2025", "2026")


def fetch_ml_ietf(root_dir: Path, *, limit: int | None = None) -> None:
    """Sync bounded recent monthly mbox files from official `rsync.ietf.org::mailman-archive`."""
    out_dir = root_dir / "ml-ietf"
    out_dir.mkdir(parents=True, exist_ok=True)
    lists = IETF_LISTS[:1] if limit is not None else IETF_LISTS
    print(f"\n=== [for-ml-ietf] Syncing IETF lists {lists} via official rsync.ietf.org ===", flush=True)

    total_files = 0
    total_bytes = 0
    for lst in lists:
        lst_dir = out_dir / lst
        lst_dir.mkdir(parents=True, exist_ok=True)
        # List remote files first so we can bound cleanly by year or --limit
        ls_proc = subprocess.run(
            ["rsync", f"rsync.ietf.org::mailman-archive/{lst}/"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if ls_proc.returncode != 0:
            print(f"  [warn] rsync list failed for {lst}: {ls_proc.stderr.strip()[:200]}", flush=True)
            continue
        remote_files: list[str] = []
        for line in ls_proc.stdout.splitlines():
            parts = line.split()
            if not parts:
                continue
            fname = parts[-1]
            if fname.endswith(".mail") and any(fname.startswith(y + "-") for y in IETF_YEARS):
                remote_files.append(fname)
        remote_files.sort()
        if limit is not None:
            remote_files = remote_files[-limit:]
        print(f"  [ietf:{lst}] syncing {len(remote_files)} monthly mbox files...", flush=True)
        for fname in remote_files:
            dest = lst_dir / fname
            if dest.exists() and dest.stat().st_size > 0:
                total_files += 1
                total_bytes += dest.stat().st_size
                continue
            r = subprocess.run(
                ["rsync", "-az", f"rsync.ietf.org::mailman-archive/{lst}/{fname}", str(dest)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if r.returncode == 0 and dest.exists():
                total_files += 1
                total_bytes += dest.stat().st_size
            else:
                print(f"    [warn] failed {lst}/{fname}: {r.stderr.strip()[:120]}", flush=True)

    save_note(
        out_dir,
        "ietf_mailman_archive",
        period="in",
        licence="noncommercial-archive (IETF BCP 78/79)",
        wall=forums.LAB_ONLY,
        lists=list(lists),
        files=total_files,
        bytes=total_bytes,
    )
    print(f"  [for-ml-ietf] done: {total_files} monthly mbox files ({total_bytes / 1e6:.1f} MB)", flush=True)


W3C_LISTS: tuple[str, ...] = ("www-tag", "public-webapps", "www-style")


def _parse_w3c_hypermail_html(page_html: str, list_name: str) -> dict[str, Any] | None:
    def _comment(key: str) -> str:
        m = re.search(rf"<!--\s*{re.escape(key)}=[\"']([^\"']*)[\"']\s*-->", page_html, re.I)
        return html.unescape(m.group(1)).strip() if m else ""

    def _meta(name: str) -> str:
        m = re.search(
            rf"<meta\s+name=[\"']{re.escape(name)}[\"']\s+content=[\"']([^\"']*)[\"']",
            page_html,
            re.I,
        )
        return html.unescape(m.group(1)).strip() if m else ""

    msgid = _comment("id")
    if not msgid:
        return None
    irt = _comment("inreplyto")
    author = _meta("Author") or _comment("name")
    subject = _meta("Subject") or _comment("subject")
    date_str = _meta("Date") or _comment("sent")
    # Prefer the dedicated <pre id="body"> block (excludes Hypermail's From/To/Cc/Message-ID header block)
    pm = re.search(r'<pre\b[^>]*id=["\']body["\'][^>]*>(.*?)</pre>', page_html, re.S | re.I)
    if pm:
        raw_body = pm.group(1)
    else:
        bm = re.search(r'<!--\s*body="start"\s*-->(.*?)<!--\s*body="end"\s*-->', page_html, re.S | re.I)
        chunk = bm.group(1) if bm else page_html
        pm2 = re.search(r"<pre\b[^>]*>(.*?)</pre>", chunk, re.S | re.I)
        raw_body = pm2.group(1) if pm2 else chunk
    body = html.unescape(re.sub(r"<[^>]+>", "", raw_body))
    body = re.sub(r"\n?Received on [^\n]+UTC\s*$", "", body, flags=re.I).strip()
    if len(body) < 80:
        return None
    return {
        "message_id": msgid,
        "in_reply_to": irt,
        "references": [irt] if irt else [],
        "from": author,
        "subject": subject,
        "date": date_str,
        "body": body,
        "list_name": f"w3c:{list_name}",
    }


def fetch_ml_w3c(root_dir: Path, *, limit: int | None = None, delay_s: float = 0.25) -> None:
    """Fetch bounded recent Hypermail messages from W3C public design lists (`lists.w3.org`)."""
    out_dir = root_dir / "ml-w3c"
    out_dir.mkdir(parents=True, exist_ok=True)
    lists = W3C_LISTS[:1] if limit is not None else W3C_LISTS
    per_list_cap = limit if limit is not None else 350
    print(f"\n=== [for-ml-w3c] Fetching W3C lists {lists} (cap {per_list_cap} msgs/list) ===", flush=True)

    total_msgs = 0
    for lst in lists:
        lst_dir = out_dir / lst
        lst_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = lst_dir / "messages.jsonl"
        seen_path = lst_dir / "seen_urls.txt"
        seen = (
            {ln.strip() for ln in seen_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
            if seen_path.exists()
            else set()
        )
        saved = sum(1 for _ in jsonl_path.open(encoding="utf-8")) if jsonl_path.exists() else 0
        if saved >= per_list_cap:
            print(f"  [w3c:{lst}] cached {saved} messages", flush=True)
            total_msgs += saved
            continue

        idx_raw = http_get(f"https://lists.w3.org/Archives/Public/{lst}/", timeout=25, tries=3)
        if not idx_raw:
            continue
        months = re.findall(r'href="(\d{4}[A-Z][a-z]{2}/)"', idx_raw.decode("utf-8", errors="replace"))
        # Deduplicate preserving reverse-chronological order; walk back far enough to find active threads
        months = list(dict.fromkeys(months))[: (15 if limit is not None else 120)]

        with jsonl_path.open("a", encoding="utf-8") as out_fh, seen_path.open("a", encoding="utf-8") as seen_fh:
            for mon in months:
                if saved >= per_list_cap:
                    break
                m_raw = http_get(f"https://lists.w3.org/Archives/Public/{lst}/{mon}thread.html", timeout=25, tries=2)
                if not m_raw:
                    continue
                msg_files = list(dict.fromkeys(re.findall(r'href="(\d+\.html)"', m_raw.decode("utf-8", errors="replace"))))
                for mf in msg_files:
                    if saved >= per_list_cap:
                        break
                    msg_url = f"https://lists.w3.org/Archives/Public/{lst}/{mon}{mf}"
                    if msg_url in seen:
                        continue
                    seen.add(msg_url)
                    seen_fh.write(msg_url + "\n")
                    seen_fh.flush()
                    page_raw = http_get(msg_url, timeout=20, tries=2)
                    time.sleep(delay_s)
                    if not page_raw:
                        continue
                    rec = _parse_w3c_hypermail_html(page_raw.decode("utf-8", errors="replace"), lst)
                    if rec is None:
                        continue
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    saved += 1
                    if saved % 50 == 0:
                        print(f"    [w3c:{lst}] saved {saved}/{per_list_cap} messages", flush=True)
        total_msgs += saved
        print(f"  [w3c:{lst}] total saved: {saved} messages", flush=True)

    save_note(
        out_dir,
        "w3c_public_lists",
        period="in",
        licence="noncommercial-archive (W3C public mailing list archive)",
        wall=forums.LAB_ONLY,
        lists=list(lists),
        messages=total_msgs,
    )


PYTHON_ML_LISTS: tuple[str, ...] = ("python-dev", "python-ideas")


def _month_ranges(start_year: int, end_year: int) -> list[tuple[str, str, str]]:
    """Return `(label, start_iso, end_iso)` for each month from `start_year-01` through `end_year-12`."""
    out: list[tuple[str, str, str]] = []
    for yr in range(start_year, end_year + 1):
        for mo in range(1, 13):
            ny, nm = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
            out.append((f"{yr:04d}-{mo:02d}", f"{yr:04d}-{mo:02d}-01", f"{ny:04d}-{nm:02d}-01"))
    return out


def fetch_ml_python(root_dir: Path, *, limit: int | None = None, delay_s: float = 1.0) -> None:
    """Download bounded historical `.mbox.gz` exports from `mail.python.org` (HyperKitty)."""
    out_dir = root_dir / "ml-python"
    out_dir.mkdir(parents=True, exist_ok=True)
    lists = PYTHON_ML_LISTS[:1] if limit is not None else PYTHON_ML_LISTS
    # Active core design years (2020-2022) before Python core moved primarily to Discourse
    months = _month_ranges(2020, 2022)
    if limit is not None:
        months = months[-limit:]
    print(f"\n=== [for-ml-python] Fetching {len(months)} months x {lists} from mail.python.org ===", flush=True)

    total_files = 0
    total_bytes = 0
    for lst in lists:
        lst_dir = out_dir / lst
        lst_dir.mkdir(parents=True, exist_ok=True)
        for label, start_iso, end_iso in months:
            dest = lst_dir / f"{lst}-{label}.mbox.gz"
            if dest.exists() and dest.stat().st_size > 0:
                total_files += 1
                total_bytes += dest.stat().st_size
                continue
            url = (
                f"https://mail.python.org/archives/list/{lst}@python.org/export/"
                f"{lst}@python.org-{label}.mbox.gz?start={start_iso}&end={end_iso}"
            )
            if download_file(url, dest, timeout=180):
                total_files += 1
                total_bytes += dest.stat().st_size
            time.sleep(delay_s)

    save_note(
        out_dir,
        "python_core_lists",
        period="in",
        licence="noncommercial-archive (Python Software Foundation mailing-list archive)",
        wall=forums.LAB_ONLY,
        lists=list(lists),
        files=total_files,
        bytes=total_bytes,
    )
    print(f"  [for-ml-python] done: {total_files} mbox.gz files ({total_bytes / 1e6:.1f} MB)", flush=True)


LKML_LISTS: tuple[str, ...] = ("linux-arch", "linux-mm")


def fetch_ml_lkml(root_dir: Path, *, limit: int | None = None, delay_s: float = 0.6) -> None:
    """Fetch bounded architecture/design thread mbox archives from `lore.kernel.org`."""
    out_dir = root_dir / "ml-lkml"
    out_dir.mkdir(parents=True, exist_ok=True)
    lists = LKML_LISTS[:1] if limit is not None else LKML_LISTS
    per_list_cap = limit if limit is not None else 80
    print(f"\n=== [for-ml-lkml] Fetching up to {per_list_cap} threads/list from lore.kernel.org {lists} ===", flush=True)

    total_threads = 0
    total_bytes = 0
    atom_ns = {"a": "http://www.w3.org/2005/Atom"}
    for lst in lists:
        lst_dir = out_dir / lst
        lst_dir.mkdir(parents=True, exist_ok=True)
        seen_path = lst_dir / "seen_threads.txt"
        seen = (
            {ln.strip() for ln in seen_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
            if seen_path.exists()
            else set()
        )
        saved = len(list(lst_dir.glob("*.mbox.gz")))
        if saved >= per_list_cap:
            print(f"  [lore:{lst}] cached {saved} thread mboxes", flush=True)
            total_threads += saved
            total_bytes += sum(p.stat().st_size for p in lst_dir.glob("*.mbox.gz"))
            continue

        # Query lore.kernel.org Atom feed (paginated via search ?q=rt:.. or new.atom)
        # Prefer threads with discussion ("Re:" or RFC/architecture) rather than bare patch submissions
        feed_urls = [
            f"https://lore.kernel.org/{lst}/?q=s:Re:&x=A",
            f"https://lore.kernel.org/{lst}/new.atom",
        ]
        cand_links: list[str] = []
        for furl in feed_urls:
            raw = http_get(furl, timeout=30, tries=3)
            time.sleep(delay_s)
            if not raw:
                continue
            try:
                root = ET.fromstring(raw)
            except ET.ParseError:
                continue
            for entry in root.findall("a:entry", atom_ns):
                title = (entry.findtext("a:title", default="", namespaces=atom_ns) or "").strip()
                if "[GIT PULL]" in title.upper():
                    continue
                link_el = entry.find("a:link", atom_ns)
                href = link_el.attrib.get("href", "") if link_el is not None else ""
                if href and href.startswith(f"https://lore.kernel.org/{lst}/"):
                    cand_links.append(href.rstrip("/"))

        cand_links = list(dict.fromkeys(cand_links))
        with seen_path.open("a", encoding="utf-8") as seen_fh:
            for href in cand_links:
                if saved >= per_list_cap:
                    break
                msgid_slug = href.rsplit("/", 1)[-1]
                if not msgid_slug or msgid_slug in seen:
                    continue
                seen.add(msgid_slug)
                seen_fh.write(msgid_slug + "\n")
                seen_fh.flush()

                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", msgid_slug)[:90]
                dest = lst_dir / f"{safe_name}.mbox.gz"
                if download_file(f"{href}/t.mbox.gz", dest, timeout=60):
                    saved += 1
                    total_bytes += dest.stat().st_size
                time.sleep(delay_s)
        total_threads += saved
        print(f"  [lore:{lst}] total saved: {saved} thread mboxes", flush=True)

    save_note(
        out_dir,
        "lore_kernel_threads",
        period="in",
        licence="noncommercial-archive (lore.kernel.org public-inbox; raw diffs stripped at pack)",
        wall=forums.LAB_ONLY,
        lists=list(lists),
        threads=total_threads,
        bytes=total_bytes,
    )


# ============================================================================================================
# CLI ENTRYPOINT
# ============================================================================================================

def expand_sources(raw_sources: list[str]) -> list[str]:
    out: list[str] = []
    for token in raw_sources:
        for part in token.split(","):
            k = part.strip()
            if not k:
                continue
            if k == "all":
                out.extend(forums.SOURCES.keys())
            elif k == "phase1":
                out.extend(forums.COMMERCIAL_SOURCES)
            elif k == "phase2":
                out.extend(forums.RESEARCH_SOURCES)
            elif k in forums.SOURCES:
                out.append(k)
            else:
                raise SystemExit(
                    f"Unknown source {k!r}. Choose from: phase1, phase2, all, "
                    + ", ".join(forums.SOURCES.keys())
                )
    return list(dict.fromkeys(out))


def fetch_one(source_key: str, root_dir: Path, *, limit: int | None = None) -> None:
    if source_key in forums.SE_PACK_FILES:
        fetch_se_pack(source_key, root_dir, limit=limit)
    elif source_key == "for-open-peer-review":
        fetch_open_peer_review(root_dir, limit=limit)
    elif source_key == "for-biostars":
        fetch_biostars(root_dir, limit=limit)
    elif source_key in DISCOURSE_HOSTS:
        fetch_discourse(source_key, root_dir, limit=limit)
    elif source_key == "for-ml-ietf":
        fetch_ml_ietf(root_dir, limit=limit)
    elif source_key == "for-ml-w3c":
        fetch_ml_w3c(root_dir, limit=limit)
    elif source_key == "for-ml-python":
        fetch_ml_python(root_dir, limit=limit)
    elif source_key == "for-ml-lkml":
        fetch_ml_lkml(root_dir, limit=limit)
    else:
        raise ValueError(f"Unhandled source key: {source_key}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Resumable fetcher for intellectual forums, open peer review & technical mailing lists."
    )
    ap.add_argument(
        "--source",
        action="append",
        required=True,
        help="Source key(s), comma-separated or repeated: phase1, phase2, all, or any for-* key",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Small cap per source for fast smoke testing (e.g. --limit 2)",
    )
    ap.add_argument(
        "--data-dir",
        default=None,
        help="Override NOTHINGUP_DATA root (defaults to paths.data_dir())",
    )
    args = ap.parse_args(argv)
    root_dir = resolve_forums_dir(args.data_dir)
    keys = expand_sources(args.source)
    print(f"Forums fetch root: {root_dir}", flush=True)
    print(f"Selected sources ({len(keys)}): {', '.join(keys)}", flush=True)
    for k in keys:
        fetch_one(k, root_dir, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
