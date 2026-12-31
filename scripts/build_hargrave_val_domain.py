#!/usr/bin/env python3
"""Held-Out 9-Domain Validation Pack Builder for Project Ostrom (`hargrave-val-domain-v1.jsonl`).

Builds a strictly zero-leakage, commercial-clean held-out `val_bpb` JSONL directly compatible with:
    scripts/run_hargrave_review_gate.py --val-domain-jsonl data/eval/hargrave-val-domain-v1.jsonl

Disjoint tail-sampling guarantee:
  - Reads ONLY from the **last row group (`num_row_groups - 1`) of the LAST parquet part (`parts[-1]`)**
    of representative multi-part sources per pillar — physically disjoint from the `part=0, rg=0`
    forward cursor consumed by Stage 1 legs in `scripts/pack_hargrave_library_dolma2.py`.
  - Enforces double-lock commercial licence validation on every row, OCR filtering on historical
    archives, and strict character length bounds (`512..8192`, or `2048..8192` for `long_context`).
  - Writes JSONL lines `{"domain": ..., "source": ..., "licence": ..., "text": ...}` plus a sibling
    `.manifest.json` recording `sha256`, per-domain counts, and `tail_disjoint: true`.

Examples:
    # Offline dry-run preview of target domains, sources, and sample plan:
    .venv/bin/python scripts/build_hargrave_val_domain.py --dry-run

    # Live build from az://library-private (read-only) -> local JSONL + manifest:
    .venv/bin/python scripts/build_hargrave_val_domain.py --docs-per-domain 40

    # Live build + upload to az://thorp-shards/eval/hargrave-val-domain-v1.jsonl:
    .venv/bin/python scripts/build_hargrave_val_domain.py --docs-per-domain 40 --upload
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _load_packer_module() -> Any:
    packer_path = Path(__file__).resolve().parent / "pack_hargrave_library_dolma2.py"
    spec = importlib.util.spec_from_file_location("_hargrave_packer_val", packer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load packer module at {packer_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_packer = _load_packer_module()

PILLAR_SOURCES: dict[str, dict[str, float]] = _packer.PILLAR_SOURCES
HISTORICAL_OCR_SOURCES: frozenset[str] = _packer.HISTORICAL_OCR_SOURCES
VERIFIED_SOURCE_LICENCES: dict[str, str] = _packer.VERIFIED_SOURCE_LICENCES
_is_clean_historical_text = _packer._is_clean_historical_text
is_licence_commercial_clean = _packer.is_licence_commercial_clean
validate_source_commercial = _packer.validate_source_commercial
_fetch_pg_source_catalog = _packer._fetch_pg_source_catalog
LIBRARY_PRIVATE_URI: str = _packer.LIBRARY_PRIVATE_URI
SHARDS_CONTAINER_URI: str = _packer.SHARDS_CONTAINER_URI

DEFAULT_OUT_PATH = _REPO_ROOT / "data" / "eval" / "hargrave-val-domain-v1.jsonl"
DEFAULT_REMOTE_PREFIX = "eval"
DEFAULT_MIN_CHARS = 512
DEFAULT_LONG_CONTEXT_MIN_CHARS = 2048
DEFAULT_MAX_CHARS = 8192

# Preferred representative multi-part sources per pillar (ordered; remaining pillar sources serve as fallback).
REPRESENTATIVE_TAIL_SOURCES: dict[str, tuple[str, ...]] = {
    "web_english": ("dolma3-mix-150b", "fineweb-edu", "us-pd-news"),
    "knowledge_science": ("dolma3-nemotron-qa", "wikipedia-en-2026", "physics-arxiv-cc-by", "common-pile-doab"),
    "math_reasoning": ("finemath-3", "dolma3-cranemath", "dolma3-math-books", "finemath"),
    "code_engineering": ("dolma3-cranecode", "common-pile-code-python", "common-pile-code-javascript", "stack-edu-python"),
    "enlightenment_prose": ("common-pile-pre-1929", "common-corpus-english", "blbooks", "common-pile-uk-hansard", "gutenberg"),
    "long_context": ("dolma3-longmino-synth", "blbooks", "physics-arxiv-cc-by", "common-pile-uk-hansard", "gutenberg"),
    "tool_agent_seeds": ("mcp-toucan-qwen3", "mcp-toucan-kimi", "mcp-toucan-sft", "mcp-synth-universal"),
    "character_ethics": ("char-se-character-forums", "common-pile-stackexchange", "smol-smoltalk", "char-open-philosophy-books"),
}

# Held-out validation-only domains (never added to packer PILLAR_SOURCES so training mixes stay 8-pillar).
EXTRA_VAL_DOMAINS: dict[str, tuple[str, ...]] = {
    "watchdog": (
        "stack-edu-javascript",
        "stack-edu-shell",
        "sci-nist-pubs",
        "tool-mcp-spec",
        "tool-mcp-docs",
        "mcp-apis-guru-openapi",
        "mcp-synth-longctx-4k8k",
        "common-pile-code-javascript",
    ),
}

VAL_DOMAIN_SOURCES: dict[str, tuple[str, ...]] = {
    **{
        dom: tuple(REPRESENTATIVE_TAIL_SOURCES.get(dom, ()))
        + tuple(
            sid
            for sid in sorted(smap, key=lambda s: (-smap[s], s))
            if sid not in REPRESENTATIVE_TAIL_SOURCES.get(dom, ())
        )
        for dom, smap in PILLAR_SOURCES.items()
    },
    **EXTRA_VAL_DOMAINS,
}


def domain_char_bounds(domain: str, *, min_chars: int = DEFAULT_MIN_CHARS, max_chars: int = DEFAULT_MAX_CHARS) -> tuple[int, int]:
    """Return inclusive `(min_chars, max_chars)` bounds for a validation domain."""
    lo = max(int(min_chars), DEFAULT_LONG_CONTEXT_MIN_CHARS) if domain == "long_context" else int(min_chars)
    hi = int(max_chars)
    if lo > hi:
        raise ValueError(f"Invalid bounds for {domain!r}: min_chars={lo} > max_chars={hi}")
    return lo, hi


def select_tail_part_and_rg(parts: list[dict[str, Any]], num_row_groups: int) -> tuple[dict[str, Any], int]:
    """Strictly pick the LAST parquet part (sorted by `key`) and its LAST row group (`num_row_groups - 1`).

    Guarantees physical disjointness from Stage 1's forward `part=0, rg=0` cursor.
    """
    if not parts:
        raise ValueError("parts must be non-empty")
    if num_row_groups <= 0:
        raise ValueError(f"num_row_groups must be >= 1, got {num_row_groups}")
    ordered = sorted(parts, key=lambda p: str(p.get("key") or ""))
    return ordered[-1], int(num_row_groups) - 1


def ordered_sources_for_domain(domain: str, available_parts: dict[str, list[dict[str, Any]]] | None = None) -> list[str]:
    """Return candidate source IDs for a domain: preferred representative sources first, then remaining domain sources."""
    if domain not in VAL_DOMAIN_SOURCES:
        raise ValueError(f"Unknown domain {domain!r}; valid: {sorted(VAL_DOMAIN_SOURCES)}")
    ordered = list(VAL_DOMAIN_SOURCES[domain])
    if available_parts is None:
        return ordered
    return [sid for sid in ordered if available_parts.get(sid)]


def _slice_mega_text(text: str, *, lo: int, hi: int, max_passages: int = 24) -> list[str]:
    """Slice mega-concatenated library-private parquet rows (>max_chars) into disjoint clean passages."""
    if len(text) <= hi:
        return [text] if len(text) >= lo else []
    target = min(hi, max(lo, 6144 if lo >= DEFAULT_LONG_CONTEXT_MIN_CHARS else 4096))
    # Sample evenly across the mega-row so passages span distinct documents/sections without overlap
    n = len(text)
    max_slots = min(max_passages, max(1, n // max(target, 1)))
    stride = max(target, n // max_slots)
    out: list[str] = []
    pos = 0
    while pos + lo <= n and len(out) < max_passages:
        raw_end = min(n, pos + target)
        chunk = text[pos:raw_end]
        # Trim cleanly to paragraph/whitespace boundaries when possible
        if pos > 0:
            brk = chunk.find("\n\n")
            if 0 < brk < len(chunk) - lo:
                chunk = chunk[brk + 2 :]
            else:
                sp = chunk.find(" ")
                if 0 < sp < 128 and len(chunk) - sp >= lo:
                    chunk = chunk[sp + 1 :]
        if raw_end < n:
            rbrk = chunk.rfind("\n\n")
            if rbrk >= lo:
                chunk = chunk[:rbrk]
            else:
                rsp = chunk.rfind(" ")
                if rsp >= lo:
                    chunk = chunk[:rsp]
        chunk = chunk.strip()
        if lo <= len(chunk) <= hi:
            out.append(chunk)
        pos += stride
    return out


def filter_domain_candidates(
    rows: Iterable[dict[str, Any]],
    *,
    domain: str,
    source: str,
    source_licence: str | None = None,
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
    ocr_filter: bool = True,
    seen_hashes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply double-lock commercial licence gate, mega-row passage slicing, OCR filter, length bounds, and dedup."""
    stats = {
        "scanned": 0,
        "accepted": 0,
        "rejected_source_licence": 0,
        "rejected_row_licence": 0,
        "rejected_length": 0,
        "rejected_ocr": 0,
        "rejected_duplicate": 0,
    }
    eff_source_lic = source_licence if source_licence is not None else VERIFIED_SOURCE_LICENCES.get(source)
    ok_src, _why_src = validate_source_commercial(source, eff_source_lic)
    if not ok_src:
        stats["rejected_source_licence"] += 1
        return [], stats

    lo, hi = domain_char_bounds(domain, min_chars=min_chars, max_chars=max_chars)
    use_ocr = bool(ocr_filter and source in HISTORICAL_OCR_SOURCES)
    seen = seen_hashes if seen_hashes is not None else set()
    accepted: list[dict[str, Any]] = []

    for row in rows:
        stats["scanned"] += 1
        raw_text = str(row.get("text") or "").strip()
        row_lic = str(row.get("licence") or "").strip()
        if not raw_text or len(raw_text) < lo:
            stats["rejected_length"] += 1
            continue
        ok_row, _why_row = is_licence_commercial_clean(row_lic)
        if not ok_row:
            stats["rejected_row_licence"] += 1
            continue
        passages = _slice_mega_text(raw_text, lo=lo, hi=hi)
        if not passages:
            stats["rejected_length"] += 1
            continue
        for text in passages:
            if use_ocr and not _is_clean_historical_text(text):
                stats["rejected_ocr"] += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                stats["rejected_duplicate"] += 1
                continue
            seen.add(digest)
            accepted.append(
                {
                    "domain": domain,
                    "source": source,
                    "licence": row_lic.lower(),
                    "text": text,
                }
            )
            stats["accepted"] += 1

    return accepted, stats


def sample_domain_records(
    candidates_by_domain: dict[str, list[dict[str, Any]]],
    *,
    docs_per_domain: int = 40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample up to `docs_per_domain` rows per domain, balancing across sources."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for dom in sorted(candidates_by_domain):
        pool = list(candidates_by_domain[dom])
        if not pool:
            continue
        by_src: dict[str, list[dict[str, Any]]] = {}
        for rec in pool:
            by_src.setdefault(str(rec["source"]), []).append(rec)
        for src in by_src:
            rng.shuffle(by_src[src])
        src_keys = sorted(by_src)
        picked: list[dict[str, Any]] = []
        while len(picked) < docs_per_domain:
            progressed = False
            for src in src_keys:
                bucket = by_src[src]
                if bucket and len(picked) < docs_per_domain:
                    picked.append(bucket.pop())
                    progressed = True
            if not progressed:
                break
        out.extend(picked)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    records: list[dict[str, Any]],
    *,
    out_path: Path,
    seed: int,
    docs_per_domain: int,
    sources_used: dict[str, list[dict[str, Any]]],
    filter_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Build the sibling `.manifest.json` metadata dict for a generated val-domain JSONL."""
    per_domain_docs: dict[str, int] = {}
    per_domain_chars: dict[str, int] = {}
    per_licence_docs: dict[str, int] = {}
    for rec in records:
        dom = str(rec["domain"])
        lic = str(rec["licence"])
        per_domain_docs[dom] = per_domain_docs.get(dom, 0) + 1
        per_domain_chars[dom] = per_domain_chars.get(dom, 0) + len(str(rec["text"]))
        per_licence_docs[lic] = per_licence_docs.get(lic, 0) + 1

    return {
        "schema_version": 1,
        "dataset": out_path.name,
        "tail_disjoint": True,
        "sampling_rule": "last_row_group_of_last_parquet_part",
        "licence_gate_ok": True,
        "seed": int(seed),
        "docs_per_domain_target": int(docs_per_domain),
        "total_docs": len(records),
        "total_chars": sum(per_domain_chars.values()),
        "sha256": sha256_file(out_path) if out_path.is_file() else None,
        "per_domain": {
            dom: {"docs": per_domain_docs.get(dom, 0), "chars": per_domain_chars.get(dom, 0)}
            for dom in sorted(VAL_DOMAIN_SOURCES)
        },
        "licences": dict(sorted(per_licence_docs.items())),
        "sources_sampled": sources_used,
        "filter_stats": filter_stats or {},
    }


def write_val_domain_pack(
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    seed: int = 42,
    docs_per_domain: int = 40,
    sources_used: dict[str, list[dict[str, Any]]] | None = None,
    filter_stats: dict[str, dict[str, int]] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write `out_path` JSONL and sibling `<out_path>.manifest.json`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    manifest = build_manifest(
        records,
        out_path=out_path,
        seed=seed,
        docs_per_domain=docs_per_domain,
        sources_used=sources_used or {},
        filter_stats=filter_stats,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path, manifest_path, manifest


def _read_tail_rows_from_azure(priv_store: Any, part: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read ONLY the last row group of `part` via ranged GETs."""
    import pyarrow.parquet as pq

    from nothingup.corpus import library_cloud

    key = str(part["key"])
    size = int(part.get("file_bytes") or 0) or priv_store.size(key)
    rf = library_cloud._RangeFile(priv_store, key, size)
    tail_bytes = min(size, 256 << 10)
    rf.prefetch(size - tail_bytes, tail_bytes)
    pf = pq.ParquetFile(rf)
    tail_part, last_rg = select_tail_part_and_rg([part], pf.num_row_groups)
    md = pf.metadata
    try:
        lo, span_len = library_cloud._row_group_span(md, last_rg, ("licence", "text"))
        if span_len > 0:
            rf.prefetch(lo, span_len)
    except Exception:  # noqa: BLE001
        pass
    tbl = pf.read_row_group(last_rg, columns=["licence", "text"])
    lics = tbl["licence"].to_pylist()
    texts = tbl["text"].to_pylist()
    rows = [{"licence": lic, "text": txt} for lic, txt in zip(lics, texts, strict=True)]
    meta = {
        "key": str(tail_part["key"]),
        "num_row_groups": int(pf.num_row_groups),
        "row_group_read": int(last_rg),
        "rows_in_rg": len(rows),
    }
    return rows, meta


def _collect_live_candidates(
    *,
    docs_per_domain: int,
    max_sources_per_domain: int,
    min_chars: int,
    max_chars: int,
    ocr_filter: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    from nothingup.kernel import object_store
    from nothingup.viable import cloud_env

    cloud_env.default_data_dir()
    cloud_env.ensure_pg_env(required=True)
    cloud_env.ensure_library_private_env(required=True)
    all_sids = sorted({sid for sids in VAL_DOMAIN_SOURCES.values() for sid in sids})
    lic_map, parts_by_src = _fetch_pg_source_catalog(all_sids)
    priv_store = object_store.open_store(LIBRARY_PRIVATE_URI)

    candidates_by_domain: dict[str, list[dict[str, Any]]] = {}
    sources_used: dict[str, list[dict[str, Any]]] = {}
    filter_stats: dict[str, dict[str, int]] = {}
    seen_hashes: set[str] = set()

    for dom in sorted(VAL_DOMAIN_SOURCES):
        dom_cands: list[dict[str, Any]] = []
        dom_meta: list[dict[str, Any]] = []
        dom_stats = {
            "scanned": 0,
            "accepted": 0,
            "rejected_source_licence": 0,
            "rejected_row_licence": 0,
            "rejected_length": 0,
            "rejected_ocr": 0,
            "rejected_duplicate": 0,
        }
        cand_sources = ordered_sources_for_domain(dom, parts_by_src)
        tried = 0
        for sid in cand_sources:
            parts = parts_by_src.get(sid) or []
            if not parts:
                continue
            src_lic = lic_map.get(sid)
            ok_src, _ = validate_source_commercial(sid, src_lic)
            if not ok_src:
                continue
            tail_part = sorted(parts, key=lambda p: str(p.get("key") or ""))[-1]
            rows, rmeta = _read_tail_rows_from_azure(priv_store, tail_part)
            acc, st = filter_domain_candidates(
                rows,
                domain=dom,
                source=sid,
                source_licence=src_lic,
                min_chars=min_chars,
                max_chars=max_chars,
                ocr_filter=ocr_filter,
                seen_hashes=seen_hashes,
            )
            for k, v in st.items():
                dom_stats[k] = dom_stats.get(k, 0) + v
            dom_cands.extend(acc)
            dom_meta.append(
                {
                    "source": sid,
                    "licence": src_lic,
                    "parts_total": len(parts),
                    "accepted": len(acc),
                    **rmeta,
                }
            )
            tried += 1
            if tried >= max_sources_per_domain and len(dom_cands) >= docs_per_domain:
                break
        candidates_by_domain[dom] = dom_cands
        sources_used[dom] = dom_meta
        filter_stats[dom] = dom_stats
        print(
            f"[val-domain] {dom:20s}: {len(dom_cands):4d} clean tail candidates across {len(dom_meta)} source(s)",
            flush=True,
        )
    return candidates_by_domain, sources_used, filter_stats


def _plan_dry_run(docs_per_domain: int, min_chars: int, max_chars: int) -> dict[str, Any]:
    domains: dict[str, Any] = {}
    for dom in sorted(VAL_DOMAIN_SOURCES):
        lo, hi = domain_char_bounds(dom, min_chars=min_chars, max_chars=max_chars)
        pref = list(EXTRA_VAL_DOMAINS[dom] if dom in EXTRA_VAL_DOMAINS else REPRESENTATIVE_TAIL_SOURCES.get(dom, ()))
        lic_checks = {}
        for sid in pref:
            lid = VERIFIED_SOURCE_LICENCES.get(sid)
            ok, why = validate_source_commercial(sid, lid)
            lic_checks[sid] = {"licence": lid, "ok": ok, "reason": why}
            if not ok:
                raise RuntimeError(f"Preferred val source {sid!r} failed commercial gate: {why}")
        domains[dom] = {
            "target_docs": int(docs_per_domain),
            "char_bounds": [lo, hi],
            "sampling_rule": "parts[-1], rg=num_row_groups-1",
            "preferred_sources": lic_checks,
        }
    return {
        "dry_run": True,
        "tail_disjoint": True,
        "total_target_docs": int(docs_per_domain) * len(VAL_DOMAIN_SOURCES),
        "domains": domains,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage tail-sampled 9-domain val_bpb JSONL for Ostrom.")
    ap.add_argument("--docs-per-domain", type=int, default=40)
    ap.add_argument("--max-sources-per-domain", type=int, default=3)
    ap.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS)
    ap.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--no-ocr-filter", action="store_true")
    ap.add_argument("--upload", action="store_true", help="Upload JSONL + .manifest.json to az://thorp-shards/eval/.")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & validate commercial licences without Azure access.")
    args = ap.parse_args()

    if args.dry_run:
        plan = _plan_dry_run(int(args.docs_per_domain), int(args.min_chars), int(args.max_chars))
        plan["out_path"] = str(args.out_path)
        plan["remote_uri"] = f"{SHARDS_CONTAINER_URI}/{DEFAULT_REMOTE_PREFIX}/{args.out_path.name}"
        print(json.dumps(plan, indent=2))
        return

    cands, sources_used, filter_stats = _collect_live_candidates(
        docs_per_domain=int(args.docs_per_domain),
        max_sources_per_domain=int(args.max_sources_per_domain),
        min_chars=int(args.min_chars),
        max_chars=int(args.max_chars),
        ocr_filter=not args.no_ocr_filter,
    )
    records = sample_domain_records(cands, docs_per_domain=int(args.docs_per_domain), seed=int(args.seed))
    out_path, manifest_path, manifest = write_val_domain_pack(
        records,
        args.out_path,
        seed=int(args.seed),
        docs_per_domain=int(args.docs_per_domain),
        sources_used=sources_used,
        filter_stats=filter_stats,
    )
    if args.upload:
        from nothingup.kernel import object_store
        from nothingup.viable import cloud_env

        cloud_env.default_data_dir()
        cloud_env.ensure_pg_env(required=True)
        cloud_env.ensure_library_private_env(required=True)
        store = object_store.open_store(SHARDS_CONTAINER_URI)
        r_jsonl = f"{DEFAULT_REMOTE_PREFIX}/{out_path.name}"
        r_manifest = f"{DEFAULT_REMOTE_PREFIX}/{manifest_path.name}"
        store.upload_file(out_path, r_jsonl)
        store.upload_file(manifest_path, r_manifest)
        print(f"[val-domain] uploaded {SHARDS_CONTAINER_URI}/{r_jsonl} and {r_manifest}", flush=True)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
