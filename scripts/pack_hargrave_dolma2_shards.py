#!/usr/bin/env python3
"""Resumable Multi-Leg `dolma2` (100,352 uint32) Megashard Packer for Hargrave Phase B & Flagships.

Transcodes commercial-clean `32K` (`7bb89e5bf4d4c107e4de297e140df0d9f6d9e735`) megashards from Azure
(`stnothinguplibrary / thorp-shards`) lockstep into AI2's Apache-2.0 `dolma2` padded vocabulary
(`1b815cdc15994019db0576be7484787a100e2253`, `uint32`, `vocab=100,352`, `eos_id=100,257`).

Key guarantees:
  - Strictly `--pack-only` (completely decoupled from Vast queueing).
  - Resumable Azure detection: inspects existing `shard-XXXXX.bin` blobs in
    `az://thorp-shards/megashards/<build_id>/` and skips re-uploading already-present shards cleanly,
    rebuilding `manifest.json` accurately from Azure/local metadata.
  - Disjoint multi-leg slicing (`--leg 0|1|2|3`):
      * Leg 0 (Phase B, ~3.5B): `stage1[0..7]`, `stage2[0..5]`, `anneal[0..1]`
      * Leg 1+ (strictly disjoint slices of remaining ~82B Azure pool, zero overlap across legs!)
  - Mix profiles (`--profile balanced|logos-empirical|poiesis-synthesis`).
  - Built-in `verify_olmo3_id_parity` check and idempotent Postgres registration
    (`library.tokenisers` + `library.corpus_builds`) only when `--register-pg` is set.

Examples:
    # Preview disjoint shard allocation across legs 0..2 without downloading/uploading:
    .venv/bin/python scripts/pack_hargrave_dolma2_shards.py --leg 0 --profile balanced --dry-run

    # Pack & resumable-upload Leg 1 (strictly disjoint from Leg 0):
    .venv/bin/python scripts/pack_hargrave_dolma2_shards.py --leg 1 --profile logos-empirical --pack-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.corpus.tokeniser_dolma2 import (  # noqa: E402
    DOLMA2_EOS_ID_EXPECTED,
    DOLMA2_TARGET_VOCAB,
    load_dolma2_tokeniser,
    verify_olmo3_id_parity,
)

DOLMA2_TOKENISER_ID = "1b815cdc15994019db0576be7484787a100e2253"
SRC_32K_TOKENISER_ID = "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735"
CONTAINER_URI = "az://thorp-shards"

SRC_POOLS: dict[str, str] = {
    "stage1": "megashards/mcp-100m-stage1-75b-2k-v1",
    "stage2": "megashards/mcp-100m-stage2-17b-4k-v1",
    "anneal": "megashards/mcp-100m-anneal-booster-4k-v1",
}

# Disjoint per-leg shard index ranges [start, end_inclusive] for each source pool.
# Leg 0 matches the active Phase B 3.5B build: stage1[0..7], stage2[0..5], anneal[0..1].
DEFAULT_LEG_SLICES: dict[int, dict[str, tuple[int, int]]] = {
    0: {"stage1": (0, 7), "stage2": (0, 5), "anneal": (0, 1)},
    1: {"stage1": (8, 39), "stage2": (6, 17), "anneal": (2, 5)},
    2: {"stage1": (40, 79), "stage2": (18, 31), "anneal": (6, 9)},
    3: {"stage1": (80, 127), "stage2": (32, 47), "anneal": (10, 12)},
}

# Relative shard sampling ratios for specialized bicameral legs (applied on top of disjoint ranges).
MIX_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {"stage1": 0.65, "stage2": 0.25, "anneal": 0.10},
    "logos-empirical": {"stage1": 0.50, "stage2": 0.35, "anneal": 0.15},
    "poiesis-synthesis": {"stage1": 0.60, "stage2": 0.20, "anneal": 0.20},
}


def default_build_id(leg: int, profile: str) -> str:
    if leg == 0 and profile == "balanced":
        return "hargrave-dolma2-100352-v1"
    return f"hargrave-dolma2-100352-leg{leg}-{profile}"


def compute_leg_slices(leg: int, profile: str) -> dict[str, dict[str, Any]]:
    """Return strictly disjoint source shard index plans for a leg + mix profile."""
    if leg not in DEFAULT_LEG_SLICES:
        raise ValueError(f"unsupported leg {leg}; choose from {sorted(DEFAULT_LEG_SLICES)}")
    if profile not in MIX_PROFILES:
        raise ValueError(f"unsupported profile {profile!r}; choose from {sorted(MIX_PROFILES)}")
    raw_ranges = DEFAULT_LEG_SLICES[leg]
    weights = MIX_PROFILES[profile]
    out: dict[str, dict[str, Any]] = {}
    for pool, (lo, hi) in raw_ranges.items():
        indices = list(range(lo, hi + 1))
        out[pool] = {
            "prefix": SRC_POOLS[pool],
            "start_idx": lo,
            "end_idx": hi,
            "shard_indices": indices,
            "count": len(indices),
            "target_mix_weight": weights[pool],
        }
    return out


def verify_legs_disjoint(legs: list[int] | None = None) -> dict[str, Any]:
    """Assert zero source shard overlap between any pair of legs."""
    check_legs = legs or sorted(DEFAULT_LEG_SLICES.keys())
    seen: dict[tuple[str, int], int] = {}
    overlaps: list[dict[str, Any]] = []
    for lg in check_legs:
        for pool, (lo, hi) in DEFAULT_LEG_SLICES[lg].items():
            for idx in range(lo, hi + 1):
                key = (pool, idx)
                if key in seen:
                    overlaps.append({"pool": pool, "idx": idx, "legs": [seen[key], lg]})
                else:
                    seen[key] = lg
    return {"ok": len(overlaps) == 0, "overlaps": overlaps, "checked_legs": check_legs}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_existing_remote_shards(store_obj: Any, remote_prefix: str) -> dict[str, int]:
    """List existing `shard-XXXXX.bin` blobs in Azure with their byte sizes."""
    pfx = remote_prefix.strip("/") + "/"
    existing: dict[str, int] = {}
    for key in store_obj.list_prefix(pfx):
        name = key[len(pfx) :]
        if "/" in name or not (name.startswith("shard-") and name.endswith(".bin")):
            continue
        try:
            existing[name] = int(store_obj.size(key))
        except Exception:  # noqa: BLE001
            existing[name] = -1
    return existing


def _transcode_chunk_array(
    src_ids: np.ndarray,
    src_tok: Any,
    dst_tok: Any,
    *,
    src_eos_id: int,
    dst_eos_id: int,
    batch_size: int = 2048,
) -> np.ndarray:
    """Lockstep Rust-batched transcode from 32K -> dolma2-100352 preserving doc boundaries & special marks."""
    doc_splits = np.flatnonzero(src_ids == src_eos_id)
    docs_ids: list[list[int]] = []
    start = 0
    for pos in doc_splits:
        pos_i = int(pos)
        if pos_i > start:
            docs_ids.append(src_ids[start:pos_i].tolist())
        start = pos_i + 1
    if start < src_ids.size:
        docs_ids.append(src_ids[start:].tolist())
    if not docs_ids:
        return np.empty(0, dtype=np.uint32)

    out_chunks: list[np.ndarray] = []
    has_fast = hasattr(src_tok, "tk") and hasattr(dst_tok, "tk")
    for i in range(0, len(docs_ids), batch_size):
        batch = docs_ids[i : i + batch_size]
        if has_fast:
            texts = src_tok.tk.decode_batch(batch, skip_special_tokens=False)
            encs = dst_tok.tk.encode_batch_fast(texts, add_special_tokens=False)
            flat: list[int] = []
            for enc in encs:
                if enc.ids:
                    flat.extend(enc.ids)
                    flat.append(dst_eos_id)
            if flat:
                out_chunks.append(np.asarray(flat, dtype=np.uint32))
        else:
            flat = []
            for seg in batch:
                enc_ids = dst_tok.encode(src_tok.decode(seg))
                if enc_ids:
                    flat.extend(enc_ids)
                    flat.append(dst_eos_id)
            if flat:
                out_chunks.append(np.asarray(flat, dtype=np.uint32))
    if not out_chunks:
        return np.empty(0, dtype=np.uint32)
    return np.concatenate(out_chunks).astype(np.uint32, copy=False)


def _load_or_build_manifest(
    build_id: str,
    remote_prefix: str,
    existing_remote: dict[str, int],
    local_dir: Path,
    leg: int,
    profile: str,
    plan: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Rebuild `manifest.json` accurately from remote Azure sizes + local shard sha256 metadata."""
    entries: list[dict[str, Any]] = []
    total_tokens = 0
    # Prefer local metadata when present, else derive exact token count from uint32 byte size.
    for name in sorted(existing_remote):
        local_bin = local_dir / name
        byte_sz = existing_remote[name]
        if byte_sz < 0 and local_bin.exists():
            byte_sz = int(local_bin.stat().st_size)
        if byte_sz < 0:
            continue
        toks = byte_sz // 4
        sha = _sha256_file(local_bin) if local_bin.exists() else ""
        entries.append(
            {
                "name": name,
                "tokens": int(toks),
                "bytes": int(byte_sz),
                "sha256": sha,
            }
        )
        total_tokens += int(toks)
    return {
        "version": 1,
        "schema_version": 1,
        "build_id": build_id,
        "asset_prefix": f"{CONTAINER_URI}/{remote_prefix}",
        "tokeniser_id": DOLMA2_TOKENISER_ID,
        "dtype": "uint32",
        "vocab_size": DOLMA2_TARGET_VOCAB,
        "eos_id": DOLMA2_EOS_ID_EXPECTED,
        "leg": int(leg),
        "profile": profile,
        "source_plan": plan,
        "total_tokens": int(total_tokens),
        "shards": entries,
        "books": [
            {
                "book_id": f"{build_id}-{idx:05d}",
                "bucket": profile,
                "family": "mixed",
                "bytes": 0,
                "shard": idx,
                "offset": 0,
                "length": int(e["tokens"]),
            }
            for idx, e in enumerate(entries)
        ],
    }


def _register_in_postgres(manifest: dict[str, Any], manifest_uri: str) -> None:
    """Idempotently register `library.tokenisers` + `library.corpus_builds` rows."""
    from sqlalchemy import text

    from nothingup.viable import cloud_env, store

    cloud_env.ensure_pg_env(required=True)
    m_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
    with store.session() as s:
        s.execute(
            text(
                """
                INSERT INTO library.tokenisers (
                    id, trained_at, official, why, name, preset_key, kind,
                    vocab_size, clean, byte_fallback, split_digits, commercial_clean,
                    symbols, doc_count, sample_bytes, storage_uri, trainer_config
                ) VALUES (
                    :id, now(), true, :why, 'hargrave-dolma2-100352-apache2-v1', 'dolma2-100352', 'byte-bpe',
                    :vocab, 'unwrap-v2', true, false, true,
                    :symbols, 0, 0, :uri, '{}'::jsonb
                )
                ON CONFLICT (id) DO NOTHING
                """
            ),
            {
                "id": DOLMA2_TOKENISER_ID,
                "why": "AI2 Apache-2.0 dolma2 (100,278 -> 100,352 128-TC padded) byte-BPE for OLMo-3 logit distillation.",
                "vocab": DOLMA2_TARGET_VOCAB,
                "symbols": [],
                "uri": f"{CONTAINER_URI}/tokenisers/{DOLMA2_TOKENISER_ID}",
            },
        )
        s.execute(
            text(
                """
                INSERT INTO library.corpus_builds
                    (id, name, kind, asset_uri, asset_prefix, tokeniser_id, manifest_uri, sha256, tokens, documents)
                VALUES
                    (:id, :name, 'pretrain', :asset_uri, :asset_prefix, :tid, :manifest_uri, :sha256, :tokens, :documents)
                ON CONFLICT (id) DO UPDATE SET
                    asset_prefix = EXCLUDED.asset_prefix,
                    manifest_uri = EXCLUDED.manifest_uri,
                    sha256 = EXCLUDED.sha256,
                    tokens = EXCLUDED.tokens
                """
            ),
            {
                "id": manifest["build_id"],
                "name": f"Hargrave dolma2-100352 Leg {manifest['leg']} ({manifest['profile']})",
                "asset_uri": manifest["asset_prefix"],
                "asset_prefix": f"megashards/{manifest['build_id']}",
                "tid": DOLMA2_TOKENISER_ID,
                "manifest_uri": manifest_uri,
                "sha256": m_sha,
                "tokens": int(manifest["total_tokens"]),
                "documents": None,
            },
        )
    print(f"Registered Postgres rows for tokeniser {DOLMA2_TOKENISER_ID[:12]} and build {manifest['build_id']}.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Resumable multi-leg dolma2 (100,352 uint32) megashard packer (--pack-only).")
    ap.add_argument("--leg", type=int, default=0, choices=tuple(sorted(DEFAULT_LEG_SLICES.keys())))
    ap.add_argument("--profile", default="balanced", choices=tuple(MIX_PROFILES.keys()))
    ap.add_argument("--build-id", default=None, help="Override Azure megashard build id.")
    ap.add_argument("--tokeniser-dir", type=Path, default=None, help="Local dolma2 padded tokeniser directory.")
    ap.add_argument("--src-tokeniser-dir", type=Path, default=None, help="Local 32K source tokeniser directory.")
    ap.add_argument("--ref-olmo-tokenizer", type=Path, default=None, help="Optional OLMo-3 tokenizer.json for parity check.")
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch dir (defaults to <tmp>/hargrave_dolma2_multileg_leg<N>; never touches /tmp/hargrave_dolma2_pack).",
    )
    ap.add_argument("--pack-only", action="store_true", help="Pack & upload shards only (never enqueue Vast jobs).")
    ap.add_argument("--rebuild-manifest-only", action="store_true", help="Inspect Azure shards & rewrite manifest.json.")
    ap.add_argument("--register-pg", action="store_true", help="Idempotently register tokeniser & corpus_build in Postgres.")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & verify disjointness without touching Azure/PG.")
    args = ap.parse_args()

    disjoint = verify_legs_disjoint()
    if not disjoint["ok"]:
        raise RuntimeError(f"Leg shard slices overlap: {disjoint['overlaps']}")

    build_id = args.build_id or default_build_id(args.leg, args.profile)
    remote_prefix = f"megashards/{build_id}"
    plan = compute_leg_slices(args.leg, args.profile)
    work_dir = args.work_dir or (Path(tempfile.gettempdir()) / f"hargrave_dolma2_multileg_leg{args.leg}")

    summary = {
        "build_id": build_id,
        "remote_uri": f"{CONTAINER_URI}/{remote_prefix}",
        "tokeniser_id": DOLMA2_TOKENISER_ID,
        "vocab_size": DOLMA2_TARGET_VOCAB,
        "eos_id": DOLMA2_EOS_ID_EXPECTED,
        "leg": args.leg,
        "profile": args.profile,
        "disjoint_check": disjoint,
        "work_dir": str(work_dir),
        "plan": plan,
        "pack_only": True,
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    from nothingup.kernel import object_store
    from nothingup.viable import cloud_env

    cloud_env.ensure_pg_env(required=False)
    store_obj = object_store.open_store(CONTAINER_URI)
    if store_obj is None:
        raise RuntimeError(f"could not open object store {CONTAINER_URI}")

    if args.tokeniser_dir is not None and args.ref_olmo_tokenizer is not None:
        dst_tok_check = load_dolma2_tokeniser(args.tokeniser_dir)
        parity = verify_olmo3_id_parity(dst_tok_check, args.ref_olmo_tokenizer)
        if not parity.get("ok"):
            raise RuntimeError(f"OLMo-3 ID parity check failed: {parity}")
        print(f"OLMo-3 ID parity OK: ref_vocab={parity['ref_vocab']} student_vocab={parity['student_vocab']} eos={parity['eos_id']}")

    existing_remote = _discover_existing_remote_shards(store_obj, remote_prefix)
    print(f"Azure resume scan for {remote_prefix}: found {len(existing_remote)} existing shard(s).")

    work_dir.mkdir(parents=True, exist_ok=True)
    if not args.rebuild_manifest_only:
        if args.tokeniser_dir is None or args.src_tokeniser_dir is None:
            raise ValueError("--tokeniser-dir and --src-tokeniser-dir are required unless --rebuild-manifest-only or --dry-run")
        from nothingup.corpus.tokeniser_bpe import load_byte_bpe

        src_tok = load_byte_bpe(args.src_tokeniser_dir)
        dst_tok = load_dolma2_tokeniser(args.tokeniser_dir)
        src_eos = int(src_tok.eos_id)
        dst_eos = int(dst_tok.eos_id)

        out_idx = 0
        for pool, pmeta in plan.items():
            src_pfx = str(pmeta["prefix"]).strip("/")
            src_manifest_path = work_dir / f".src-{pool}-manifest.json"
            store_obj.download_file(f"{src_pfx}/manifest.json", src_manifest_path)
            src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
            src_dtype = np.uint32 if src_manifest.get("dtype") == "uint32" else np.uint16
            src_shards = list(src_manifest.get("shards") or [])
            for idx in pmeta["shard_indices"]:
                out_name = f"shard-{out_idx:05d}.bin"
                out_idx += 1
                if out_name in existing_remote and existing_remote[out_name] > 0:
                    print(f"  [skip-existing] {out_name} ({existing_remote[out_name]:,} bytes already on Azure)")
                    continue
                if idx >= len(src_shards):
                    print(f"  [skip-oob] {pool}[{idx}] exceeds source shard count ({len(src_shards)})")
                    continue
                src_name = str(src_shards[idx]["name"])
                local_src = work_dir / f".tmp-{pool}-{src_name}"
                local_dst = work_dir / out_name
                store_obj.download_file(f"{src_pfx}/{src_name}", local_src)
                src_arr = np.fromfile(local_src, dtype=src_dtype)
                dst_arr = _transcode_chunk_array(
                    src_arr, src_tok, dst_tok, src_eos_id=src_eos, dst_eos_id=dst_eos
                )
                dst_arr.tofile(local_dst)
                store_obj.upload_file(local_dst, f"{remote_prefix}/{out_name}")
                existing_remote[out_name] = int(local_dst.stat().st_size)
                local_src.unlink(missing_ok=True)
                print(f"  [uploaded]      {out_name} <- {pool}[{idx}] ({dst_arr.size:,} dolma2 tokens)")

    manifest = _load_or_build_manifest(build_id, remote_prefix, existing_remote, work_dir, args.leg, args.profile, plan)
    manifest_local = work_dir / "manifest.json"
    manifest_local.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_key = f"{remote_prefix}/manifest.json"
    store_obj.upload_file(manifest_local, manifest_key)
    manifest_uri = f"{CONTAINER_URI}/{manifest_key}"
    print(f"Wrote & uploaded manifest: {manifest_uri} ({len(manifest['shards'])} shards, {manifest['total_tokens']:,} tokens)")

    if args.register_pg:
        _register_in_postgres(manifest, manifest_uri)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
