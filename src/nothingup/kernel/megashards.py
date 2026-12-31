"""Packed content-addressed megashards + O(1)-FD deterministic stream + async prefetched loader.

Replaces 1-file-per-book `.npy` memmaps (which hit the 65,536 POSIX open-file limit at 50M/500M
and require streaming 100 GB-1 TB over SSH) with fixed-size binary shards (`shard-00000.bin`)
paired with a compact provenance manifest (`manifest.json`).

Every book's exact `(book_id, bucket, family, bytes, shard, offset, length)` stays indexed, so
Thorp's passport, three-bucket AU share, and per-book loss tracking work identically at 500B tokens
while holding only ~100-500 open file descriptors instead of millions.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nothingup.kernel.data import Batch
from nothingup.kernel.protocols import hook_proxy

shards = hook_proxy("shards_mod")

DEFAULT_SHARD_TOKENS = 100_000_000  # 100M tokens (~200 MB in uint16) per megashard
DEFAULT_SHARD_TOKENS_LARGE = 1_000_000_000  # 1B tokens (~2.0 GB in uint16) for >=300m hf_xet CDN packs

# Six canonical power-of-two `<eos>`-span length tiers matching `thorp/corpus/context_spans.py`
SPAN_TIERS: tuple[tuple[str, int, int | None], ...] = (
    ("lt_1k", 0, 1024),
    ("1k_2k", 1024, 2048),
    ("2k_4k", 2048, 4096),
    ("4k_8k", 4096, 8192),
    ("8k_16k", 8192, 16384),
    ("ge_16k", 16384, None),
)


def _span_tier_index(length: int) -> int:
    n = int(length)
    for idx, (_, lo, hi) in enumerate(SPAN_TIERS):
        if n >= lo and (hi is None or n < hi):
            return idx
    return 0


def _split_eos_spans(arr: np.ndarray, eos_id: int) -> list[np.ndarray]:
    """Split a 1-D token array into individual `<eos>`-terminated spans."""
    if arr.size == 0:
        return []
    eos_pos = np.nonzero(arr == int(eos_id))[0]
    if eos_pos.size == 0:
        return [arr]
    spans: list[np.ndarray] = []
    start = 0
    for ep in eos_pos.tolist():
        end = ep + 1
        if end > start:
            spans.append(arr[start:end])
        start = end
    if start < arr.size:
        spans.append(arr[start:])
    return spans


def recommended_shard_tokens(preset: str | None = None) -> int:
    """Choose 2.0 GB shards (1B uint16 tokens) for >=300M packs to maximize `hf_xet` CDN throughput."""
    p = str(preset or "").lower().strip()
    if any(p.startswith(k) for k in ("300m", "400m", "ostrom", "hargrave", "500m", "700m", "1b", "1.5b", "2b", "3b", "7b")):
        return DEFAULT_SHARD_TOKENS_LARGE
    return DEFAULT_SHARD_TOKENS


def bfd_pack_spans(spans: list[np.ndarray], context: int, *, eos_id: int) -> list[np.ndarray]:
    """Best-Fit Decreasing (BFD) bin packing of variable-length token spans into fixed `context`-token bins.

    Splits any span longer than `context` into contiguous `context`-sized chunks (carrying any tail remainder
    into BFD so zero tokens are lost), packs remaining spans in descending length order into the tightest open
    bin with `remaining >= len(span)`, and pads trailing slots of each bin with `eos_id`.
    """
    cap = int(context)
    if cap <= 0:
        raise ValueError(f"context must be > 0, got {context}")
    non_empty = [np.asarray(sp).reshape(-1) for sp in spans]
    non_empty = [sp for sp in non_empty if sp.size > 0]
    if not non_empty:
        return []
    out_dtype = np.result_type(non_empty[0].dtype, np.min_scalar_type(max(0, int(eos_id))))

    full_bins: list[np.ndarray] = []
    pieces_rem: list[np.ndarray] = []
    for sp in non_empty:
        if sp.size > cap:
            pos = 0
            while pos + cap <= sp.size:
                full_bins.append(np.ascontiguousarray(sp[pos : pos + cap], dtype=out_dtype))
                pos += cap
            if pos < sp.size:
                pieces_rem.append(sp[pos:])
        elif sp.size == cap:
            full_bins.append(np.ascontiguousarray(sp, dtype=out_dtype))
        else:
            pieces_rem.append(sp)

    if not pieces_rem:
        return full_bins

    pieces_rem.sort(key=lambda a: -int(a.size))
    bins: list[list[np.ndarray]] = []
    bin_assign = None
    try:
        from nothingup.kernel import cpp_ext

        if getattr(cpp_ext, "available", lambda: False)() and hasattr(cpp_ext, "bfd_pack_indices_cpp"):
            lengths = np.array([int(p.size) for p in pieces_rem], dtype=np.int64)
            bin_assign = cpp_ext.bfd_pack_indices_cpp(lengths, cap)
    except (ImportError, RuntimeError, OSError, AttributeError):
        bin_assign = None

    if bin_assign is not None:
        grouped: dict[int, list[np.ndarray]] = {}
        for piece, bi in zip(pieces_rem, np.asarray(bin_assign).tolist(), strict=True):
            grouped.setdefault(int(bi), []).append(piece)
        bins = [grouped[k] for k in sorted(grouped)]
    else:
        open_caps: list[int] = []
        open_buckets: dict[int, list[int]] = {}
        for piece in pieces_rem:
            need = int(piece.size)
            pos = bisect.bisect_left(open_caps, need)
            if pos < len(open_caps):
                rem = open_caps[pos]
                b_list = open_buckets[rem]
                bi = b_list.pop()
                if not b_list:
                    del open_buckets[rem]
                    open_caps.pop(pos)
                bins[bi].append(piece)
                new_rem = rem - need
            else:
                bi = len(bins)
                bins.append([piece])
                new_rem = cap - need
            if new_rem > 0:
                b_new = open_buckets.get(new_rem)
                if b_new is None:
                    open_buckets[new_rem] = [bi]
                    bisect.insort(open_caps, new_rem)
                else:
                    b_new.append(bi)

    out: list[np.ndarray] = list(full_bins)
    for parts in bins:
        if not parts:
            continue
        row = np.full(cap, eos_id, dtype=out_dtype)
        at = 0
        for p in parts:
            n = int(p.size)
            row[at : at + n] = p
            at += n
        out.append(row)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_assistant_mask(
    arr: np.ndarray,
    *,
    eos_id: int,
    answer_id: int | None,
    end_id: int | None,
) -> np.ndarray:
    """Build per-token uint8 loss mask over an `<eos>`-delimited packed shard.

    For each document segment (delimited by `eos_id`):
      - If the segment contains `answer_id`, mask ONLY `<answer>...<end>` (or `eos_id`) tokens as `1`.
      - If the segment contains NO `answer_id` (e.g. raw-prefix code completion docs), mask the
        entire segment (including its trailing `eos_id`) as `1` so it receives full gradient.
    """
    mask = np.zeros(arr.size, dtype=np.uint8)
    if answer_id is None or end_id is None or arr.size == 0:
        return mask
    toks = arr.tolist()
    n = len(toks)
    seg_start = 0
    while seg_start < n:
        seg_end = seg_start
        while seg_end < n and toks[seg_end] != eos_id:
            seg_end += 1
        incl_end = seg_end + 1 if seg_end < n else n
        if seg_end == seg_start:
            seg_start = incl_end
            continue
        seg_has_answer = any(toks[i] == answer_id for i in range(seg_start, incl_end))
        if not seg_has_answer:
            mask[seg_start:incl_end] = 1
        else:
            in_ans = False
            for i in range(seg_start, incl_end):
                tok = toks[i]
                if tok == answer_id:
                    in_ans = True
                    mask[i] = 1
                elif in_ans:
                    mask[i] = 1
                    if tok == end_id or tok == eos_id:
                        in_ans = False
        seg_start = incl_end
    return mask


def pack_arrays(
    items: list[tuple[str, np.ndarray, dict]],
    out_dir: Path,
    *,
    tokeniser_id: str,
    vocab_size: int,
    eos_id: int,
    shard_tokens: int | None = None,
    write_span_sidecars: bool = False,
    sort_by_span_tier: bool = False,
    bfd_context: int | None = None,
    answer_id: int | None = None,
    end_id: int | None = None,
) -> dict:
    """Pack `(book_id, token_array, meta_dict)` items into fixed-size binary megashards.

    Automatically selects `uint16` when `vocab_size <= 65535` and `uint32` above 65,535.
    Defaults `shard_tokens` to `DEFAULT_SHARD_TOKENS_LARGE` (1B tokens / 2.0 GB uint16) when
    total corpus tokens >= 50B, else 256M tokens (~512 MB).
    Appends `eos_id` if an array does not already end with `eos_id`.
    When `write_span_sidecars=True`, writes manifest `version: 2` (backward-compatible with `v1`)
    and a compact `shard-XXXXX.spans.npz` alongside each shard containing `eos_offsets` (int32)
    and optional `assistant_mask_bits` (packed uint8 bitmap of `<answer>...<end>` spans).
    When `sort_by_span_tier=True`, groups individual `<eos>`-delimited spans by the six canonical
    power-of-two context tiers and flushes shard boundaries between tiers so `RollingMegashardStream`
    can skip short-span super-blocks during Stage 3 long-context training without duplicating storage.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype_name = "uint16" if int(vocab_size) <= 65535 else "uint32"
    np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32
    if shard_tokens is None:
        est_tokens = sum(int(np.asarray(raw_arr).size) for _, raw_arr, _ in items)
        shard_tokens = DEFAULT_SHARD_TOKENS_LARGE if est_tokens >= 50_000_000_000 else 256_000_000

    shard_idx = 0
    buf: list[np.ndarray] = []
    buf_len = 0
    shard_records: list[dict] = []
    book_records: list[dict] = []
    total_tokens = 0
    bucket_tokens: dict[str, int] = {}
    tier_totals: dict[str, int] = {}

    def _build_assistant_mask(arr: np.ndarray) -> np.ndarray:
        return build_assistant_mask(arr, eos_id=eos_id, answer_id=answer_id, end_id=end_id)

    def flush_shard() -> None:
        nonlocal shard_idx, buf, buf_len
        if not buf:
            return
        name = f"shard-{shard_idx:05d}.bin"
        p = out_dir / name
        arr = np.concatenate(buf).astype(np_dtype, copy=False)
        arr.tofile(p)
        rec: dict = {"name": name, "tokens": int(arr.size), "bytes": int(p.stat().st_size), "sha256": _sha256_file(p)}
        if write_span_sidecars or sort_by_span_tier:
            eos_offsets = np.nonzero(arr == int(eos_id))[0].astype(np.int32)
            if eos_offsets.size > 0:
                prev = np.concatenate([np.array([-1], dtype=np.int64), eos_offsets[:-1].astype(np.int64)])
                span_lens = eos_offsets.astype(np.int64) - prev
                rec["span_min_tokens"] = int(span_lens.min())
                rec["span_max_tokens"] = int(span_lens.max())
                t_toks: dict[str, int] = {}
                for tname, lo, hi in SPAN_TIERS:
                    m = (span_lens >= lo) if hi is None else ((span_lens >= lo) & (span_lens < hi))
                    s_tok = int(span_lens[m].sum())
                    if s_tok:
                        t_toks[tname] = s_tok
                        tier_totals[tname] = tier_totals.get(tname, 0) + s_tok
                if t_toks:
                    rec["tier_tokens"] = t_toks
            if write_span_sidecars:
                spans_name = f"shard-{shard_idx:05d}.spans.npz"
                if answer_id is not None and end_id is not None:
                    np.savez_compressed(
                        out_dir / spans_name,
                        eos_offsets=eos_offsets,
                        assistant_mask_bits=np.packbits(_build_assistant_mask(arr)),
                    )
                else:
                    np.savez_compressed(out_dir / spans_name, eos_offsets=eos_offsets)
                rec["spans"] = spans_name
        shard_records.append(rec)
        shard_idx += 1
        buf = []
        buf_len = 0

    def _emit_array(book_id: str, arr: np.ndarray, meta: dict, first_chunk: bool = True) -> None:
        nonlocal buf_len, total_tokens
        if buf_len > 0 and buf_len + arr.size > shard_tokens:
            flush_shard()
        pos = 0
        while pos < arr.size:
            space = shard_tokens - buf_len
            take = min(space, arr.size - pos)
            part = arr[pos : pos + take]
            book_records.append(
                {
                    "book_id": book_id,
                    "bucket": str(meta.get("bucket") or ""),
                    "family": str(meta.get("family") or ""),
                    "bytes": int(meta.get("bytes") or 0) if (first_chunk and pos == 0) else 0,
                    "shard": shard_idx,
                    "offset": int(buf_len),
                    "length": int(take),
                }
            )
            buf.append(part)
            buf_len += int(take)
            total_tokens += int(take)
            bkt = str(meta.get("bucket") or "unspecified")
            bucket_tokens[bkt] = bucket_tokens.get(bkt, 0) + int(take)
            pos += take
            if buf_len >= shard_tokens:
                flush_shard()

    if sort_by_span_tier:
        tiered: list[list[tuple[str, np.ndarray, dict, bool]]] = [[] for _ in SPAN_TIERS]
        for book_id, raw_arr, meta in items:
            arr = np.asarray(raw_arr, dtype=np_dtype).reshape(-1)
            if arr.size == 0:
                continue
            if int(arr[-1]) != int(eos_id):
                arr = np.concatenate([arr, np.array([eos_id], dtype=np_dtype)])
            for s_idx, sp in enumerate(_split_eos_spans(arr, int(eos_id))):
                tiered[_span_tier_index(int(sp.size))].append((book_id, sp, meta, s_idx == 0))
        for tier_items in tiered:
            if not tier_items:
                continue
            if buf_len > 0:
                flush_shard()
            if bfd_context is not None and int(bfd_context) > 0:
                tier_spans = [sp for _, sp, _, _ in tier_items]
                packed_bins = bfd_pack_spans(tier_spans, int(bfd_context), eos_id=int(eos_id))
                buckets_seen = {str(m.get("bucket") or "") for _, _, m, _ in tier_items}
                b_meta = (
                    tier_items[0][2]
                    if len(buckets_seen) == 1
                    else {"bucket": "mixed", "family": ""}
                )
                for bi, packed in enumerate(packed_bins):
                    _emit_array(f"bfd-t-{bi:06d}", packed, b_meta, first_chunk=True)
            else:
                for book_id, sp, meta, is_first in tier_items:
                    _emit_array(book_id, sp, meta, first_chunk=is_first)
    elif bfd_context is not None and int(bfd_context) > 0:
        all_spans: list[np.ndarray] = []
        buckets_seen: set[str] = set()
        first_meta: dict = {}
        for _, raw_arr, meta in items:
            arr = np.asarray(raw_arr, dtype=np_dtype).reshape(-1)
            if arr.size == 0:
                continue
            if int(arr[-1]) != int(eos_id):
                arr = np.concatenate([arr, np.array([eos_id], dtype=np_dtype)])
            all_spans.extend(_split_eos_spans(arr, int(eos_id)))
            buckets_seen.add(str(meta.get("bucket") or ""))
            if not first_meta:
                first_meta = meta
        b_meta = first_meta if len(buckets_seen) == 1 else {"bucket": "mixed", "family": ""}
        for bi, packed in enumerate(bfd_pack_spans(all_spans, int(bfd_context), eos_id=int(eos_id))):
            _emit_array(f"bfd-{bi:06d}", packed, b_meta, first_chunk=True)
    else:
        for book_id, raw_arr, meta in items:
            arr = np.asarray(raw_arr, dtype=np_dtype).reshape(-1)
            if arr.size == 0:
                continue
            if int(arr[-1]) != int(eos_id):
                arr = np.concatenate([arr, np.array([eos_id], dtype=np_dtype)])
            _emit_array(book_id, arr, meta, first_chunk=True)

    flush_shard()
    digest_h = hashlib.sha256()
    for sr in shard_records:
        digest_h.update(f"{sr['name']}:{sr['tokens']}:{sr['sha256']}\n".encode())
    manifest = {
        "version": 2 if write_span_sidecars else 1,
        "tokeniser_id": tokeniser_id,
        "vocab_size": int(vocab_size),
        "eos_id": int(eos_id),
        "dtype": dtype_name,
        "shard_tokens": int(shard_tokens),
        "total_tokens": int(total_tokens),
        "bucket_tokens": bucket_tokens,
        **({"tier_tokens": tier_totals} if tier_totals else {}),
        **({"bfd_context": int(bfd_context)} if (bfd_context is not None and int(bfd_context) > 0) else {}),
        "shards": shard_records,
        "books": book_records,
        "sha256": digest_h.hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def pack_books(
    book_ids: list[str],
    tokeniser_id: str,
    out_dir: Path,
    *,
    shard_tokens: int | None = None,
    buckets: dict[str, str] | None = None,
    families: dict[str, str] | None = None,
    log=print,
) -> dict:
    """Pack existing Thorp books/shards for `tokeniser_id` into megashards under `out_dir`."""
    from nothingup.kernel import protocols

    tokmod = protocols.require_hook("tokeniser_mod")()

    tok = tokmod.load(tokeniser_id)
    items: list[tuple[str, np.ndarray, dict]] = []
    for bid in sorted(book_ids):
        arr = np.asarray(shards.load(tokeniser_id, bid, tok))
        meta = {
            "bucket": (buckets or {}).get(bid, ""),
            "family": (families or {}).get(bid, ""),
            "bytes": tok.text_bytes(bid),
        }
        items.append((bid, arr, meta))
    m = pack_arrays(
        items,
        out_dir,
        tokeniser_id=tokeniser_id,
        vocab_size=tok.vocab_size,
        eos_id=tok.eos_id,
        shard_tokens=shard_tokens,
    )
    log(
        f"packed {len(items):,} books ({m['total_tokens']:,} tokens) into {len(m['shards'])} megashard(s) "
        f"({m['dtype']}) at {out_dir}"
    )
    return m


def _feistel_round(r: np.ndarray, key: np.uint64, mask: np.uint64) -> np.ndarray:
    """SplitMix64-based round mixer for 64-bit Feistel permutation."""
    x = (r ^ key) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return x & mask


def feistel_indices(positions: np.ndarray, n: int, seed: int) -> np.ndarray:
    """O(1)-RAM, deterministic 4-round cycle-walking Feistel bijection over `[0, n)`.

    Evaluates a pseudorandom permutation at the requested `positions` without ever materializing
    an `O(n)` permutation array in RAM (saving >1.2 GB per pass at 150M+ windows).
    """
    pos = np.asarray(positions, dtype=np.int64)
    if n <= 1 or pos.size == 0:
        return np.zeros_like(pos, dtype=np.int64)
    bits = max(2, int(n - 1).bit_length())
    if bits & 1:
        bits += 1
    half = bits // 2
    shift = np.uint64(half)
    mask = np.uint64((1 << half) - 1)
    n_u64 = np.uint64(n)
    s0 = int(seed) & 0xFFFFFFFFFFFFFFFF
    with np.errstate(over="ignore"):
        keys = tuple(
            np.uint64(((s0 + (i + 1) * 0x9E3779B97F4A7C15) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
            for i in range(4)
        )
        v = pos.astype(np.uint64, copy=True)
        active = np.ones(v.shape, dtype=bool)
        while np.any(active):
            cur = v[active]
            left = (cur >> shift) & mask
            right = cur & mask
            for k in keys:
                left, right = right, left ^ _feistel_round(right, k, mask)
            nxt = (left << shift) | right
            v[active] = nxt
            active[active] = nxt >= n_u64
    return v.astype(np.int64)


class MegashardStream:
    """Deterministic, O(1)-FD stream over packed megashards with optional multi-GPU rank sharding.

    Presents the same interface as `thorp.data.Stream` (`total_steps`, `tokens_per_step`, `unique_tokens`,
    `book_ids`, `families`, `batch(step)`, `iter_from(start_step)`).
    """

    def __init__(
        self,
        pack_dir: Path,
        seed: int,
        batch_tokens: int,
        context: int,
        passes: int = 1,
        *,
        rank: int = 0,
        world_size: int = 1,
        min_span_tokens: int | None = None,
        max_span_tokens: int | None = None,
        atomic_pack: bool = False,
    ):
        self.pack_dir = Path(pack_dir)
        self.manifest = json.loads((self.pack_dir / "manifest.json").read_text(encoding="utf-8"))
        self.dtype = np.uint16 if self.manifest["dtype"] == "uint16" else np.uint32
        self.eos_id = int(self.manifest.get("eos_id", 0))
        self.seed = int(seed)
        self.context = int(context)
        self.passes = int(passes)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.min_span_tokens = int(min_span_tokens) if min_span_tokens is not None else None
        self.max_span_tokens = int(max_span_tokens) if max_span_tokens is not None else None
        self.atomic_pack = bool(atomic_pack)
        self.batch_size = max(1, int(batch_tokens) // self.context)
        if self.world_size > 1 and self.batch_size % self.world_size != 0:
            raise ValueError(
                f"batch_size ({self.batch_size} windows) must be divisible by world_size ({self.world_size})"
            )
        self.local_batch_size = self.batch_size // self.world_size
        self.pre_sharded = True

        # Open only the K megashard files (typically 10-500 files even for 500B tokens!)
        self._shards: list[np.ndarray] = [
            np.memmap(self.pack_dir / sr["name"], dtype=self.dtype, mode="r") for sr in self.manifest["shards"]
        ]
        self._shard_lens = np.array([len(s) for s in self._shards], dtype=np.int64)
        self._shard_ends = np.cumsum(self._shard_lens)
        self._shard_starts = self._shard_ends - self._shard_lens
        self._shard_assistant_masks: list[np.ndarray] | None = None
        self._shard_eos_offsets: list[np.ndarray] | None = None
        if int(self.manifest.get("version", 1)) >= 2:
            masks_loaded: list[np.ndarray] = []
            eos_loaded: list[np.ndarray] = []
            for sr, slen in zip(self.manifest["shards"], self._shard_lens.tolist(), strict=True):
                sp_name = sr.get("spans")
                sp_path = (self.pack_dir / sp_name) if sp_name else None
                if sp_path is not None and sp_path.exists():
                    with np.load(sp_path) as npz:
                        if "eos_offsets" in npz:
                            eos_loaded.append(np.asarray(npz["eos_offsets"], dtype=np.int64))
                        if "assistant_mask_bits" in npz:
                            masks_loaded.append(np.unpackbits(npz["assistant_mask_bits"], count=int(slen)))
            if len(masks_loaded) == len(self._shards):
                self._shard_assistant_masks = masks_loaded
            if len(eos_loaded) == len(self._shards):
                self._shard_eos_offsets = eos_loaded

        # Build compact book lookup table for provenance / per-book loss logging
        books = self.manifest.get("books") or []
        unique_books = sorted({b["book_id"] for b in books})
        self.book_ids = unique_books or ["megashard"]
        bid_to_idx = {b: i for i, b in enumerate(self.book_ids)}
        fam_map = {b["book_id"]: b.get("family", "") for b in books}
        self.families = [fam_map.get(b, "") for b in self.book_ids]
        # Global token start of each book segment (sorted by shard, offset)
        seg_ends, seg_owner = [], []
        for b in books:
            g_end = int(self._shard_starts[b["shard"]]) + int(b["offset"]) + int(b["length"])
            seg_ends.append(g_end)
            seg_owner.append(bid_to_idx[b["book_id"]])
        self._seg_ends = np.array(seg_ends, dtype=np.int64)
        self._seg_owner = np.array(seg_owner, dtype=np.int32)

        self.unique_tokens = int(self._shard_ends[-1]) if len(self._shard_ends) else 0
        self.width = self.context + 1
        self._packed_windows: list[list[tuple[int, int]]] | None = None
        if self.atomic_pack or self.min_span_tokens is not None or self.max_span_tokens is not None:
            built = self._build_span_windows()
            if built:
                self._packed_windows = built
        if self._packed_windows is not None:
            self.windows_per_pass = len(self._packed_windows)
        else:
            self.windows_per_pass = self.unique_tokens // self.width
        self.total_windows = self.windows_per_pass * self.passes
        self.steps_per_pass = self.windows_per_pass // self.batch_size
        self.pass_steps = [self.steps_per_pass] * self.passes
        self.total_steps = sum(self.pass_steps)
        self.tokens_per_step = self.batch_size * self.context

    def _iter_global_spans(self) -> list[tuple[int, int]]:
        """Return `(global_start, length)` for every `<eos>`-delimited span across shards."""
        spans: list[tuple[int, int]] = []
        for si, sh in enumerate(self._shards):
            g_base = int(self._shard_starts[si])
            if self._shard_eos_offsets is not None:
                eos_pos = self._shard_eos_offsets[si]
            else:
                eos_pos = np.nonzero(np.asarray(sh) == self.eos_id)[0].astype(np.int64)
            start = 0
            for ep in eos_pos.tolist():
                end = ep + 1
                if end > start:
                    spans.append((g_base + start, end - start))
                start = end
            if start < len(sh):
                spans.append((g_base + start, len(sh) - start))
        return spans

    def _build_span_windows(self) -> list[list[tuple[int, int]]]:
        """Build `<eos>`-filtered and optionally atomically bin-packed windows of length `self.width`."""
        min_len = self.min_span_tokens or 1
        max_len = self.max_span_tokens
        if self.atomic_pack:
            max_len = min(max_len, self.width) if max_len is not None else self.width
        windows: list[list[tuple[int, int]]] = []
        cur: list[tuple[int, int]] = []
        cur_len = 0
        for g_start, length in self._iter_global_spans():
            if length < min_len:
                continue
            if max_len is not None and length > max_len:
                continue
            if self.atomic_pack:
                if length > self.width:
                    continue
                if cur_len + length > self.width:
                    if cur:
                        windows.append(cur)
                    cur = [(g_start, length)]
                    cur_len = length
                else:
                    cur.append((g_start, length))
                    cur_len += length
            else:
                # Chunkable span >= min_len: slice into full `width`-token windows
                pos = 0
                while pos + self.width <= length:
                    windows.append([(g_start + pos, self.width)])
                    pos += self.width
                rem = length - pos
                if rem > 0 and rem >= min_len:
                    if cur_len + rem > self.width:
                        if cur:
                            windows.append(cur)
                        cur = [(g_start + pos, rem)]
                        cur_len = rem
                    else:
                        cur.append((g_start + pos, rem))
                        cur_len += rem
        if cur:
            windows.append(cur)
        return windows

    def _read_packed_window(self, win_idx: int) -> tuple[np.ndarray, np.ndarray | None, int]:
        assert self._packed_windows is not None
        segs = self._packed_windows[win_idx]
        toks = np.full(self.width, self.eos_id, dtype=np.int32)
        amask = np.zeros(self.width, dtype=np.uint8) if self._shard_assistant_masks is not None else None
        pos = 0
        for g_start, length in segs:
            take = min(length, self.width - pos)
            if take <= 0:
                break
            toks[pos : pos + take] = self._read_span(g_start, take)
            if amask is not None:
                amask[pos : pos + take] = self._read_assistant_mask_span(g_start, take)
            pos += take
        return toks, amask, segs[0][0]

    def _pass_seed(self, p: int) -> int:
        return ((self.seed * 0x9E3779B97F4A7C15) ^ (int(p) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

    def _deal_slice(self, p: int, start: int, count: int) -> np.ndarray:
        """O(1)-RAM Feistel permutation slice for pass `p`."""
        pos = np.arange(start, start + count, dtype=np.int64)
        return feistel_indices(pos, self.windows_per_pass, self._pass_seed(p))

    def _read_span(self, g_start: int, length: int) -> np.ndarray:
        out = np.empty(length, dtype=np.int32)
        filled = 0
        si = int(np.searchsorted(self._shard_ends, g_start, side="right"))
        while filled < length:
            local = g_start + filled - int(self._shard_starts[si])
            take = min(length - filled, int(self._shard_lens[si]) - local)
            out[filled : filled + take] = self._shards[si][local : local + take]
            filled += take
            si += 1
        return out

    def _owner_of(self, g_start: int) -> int:
        if not len(self._seg_ends):
            return 0
        seg_i = int(np.clip(np.searchsorted(self._seg_ends, g_start, side="right"), 0, len(self._seg_owner) - 1))
        return int(self._seg_owner[seg_i])

    def window(self, k: int) -> tuple[np.ndarray, int, int]:
        """Read global window `k` across passes in O(1) RAM (drop-in for `data.MixedRows`)."""
        wpp = max(1, self.windows_per_pass)
        p = int(k) // wpp
        local = int(k) - p * wpp
        idx = int(feistel_indices(np.array([local], dtype=np.int64), self.windows_per_pass, self._pass_seed(p))[0])
        g_start = idx * self.width
        return self._read_span(g_start, self.width), self._owner_of(g_start), p

    def _read_assistant_mask_span(self, g_start: int, length: int) -> np.ndarray:
        assert self._shard_assistant_masks is not None
        out = np.empty(length, dtype=np.uint8)
        filled = 0
        si = int(np.searchsorted(self._shard_ends, g_start, side="right"))
        while filled < length:
            local = g_start + filled - int(self._shard_starts[si])
            take = min(length - filled, int(self._shard_lens[si]) - local)
            out[filled : filled + take] = self._shard_assistant_masks[si][local : local + take]
            filled += take
            si += 1
        return out

    def batch(self, step: int) -> Batch:
        p = step // max(1, self.steps_per_pass)
        k = step - p * self.steps_per_pass
        base = k * self.batch_size + self.rank * self.local_batch_size
        idx = self._deal_slice(p, base, self.local_batch_size)
        toks = np.empty((len(idx), self.width), dtype=np.int32)
        amask = (
            np.empty((len(idx), self.width), dtype=np.uint8)
            if self._shard_assistant_masks is not None
            else None
        )
        if self._packed_windows is not None:
            starts = np.empty(len(idx), dtype=np.int64)
            for r, wi in enumerate(idx.tolist()):
                row_t, row_m, g_start = self._read_packed_window(wi)
                toks[r] = row_t
                starts[r] = g_start
                if amask is not None and row_m is not None:
                    amask[r] = row_m
        else:
            starts = idx.astype(np.int64) * self.width
            for r, s in enumerate(starts.tolist()):
                toks[r] = self._read_span(s, self.width)
                if amask is not None:
                    amask[r] = self._read_assistant_mask_span(s, self.width)
        if len(self._seg_ends):
            seg_i = np.clip(np.searchsorted(self._seg_ends, starts, side="right"), 0, len(self._seg_owner) - 1)
            owners = self._seg_owner[seg_i]
        else:
            owners = np.zeros(len(idx), dtype=np.int32)
        return Batch(step, p, toks, owners, token_starts=starts, assistant_mask=amask)

    def iter_from(self, start_step: int) -> Iterator[Batch]:
        for s in range(start_step, self.total_steps):
            yield self.batch(s)

    def __iter__(self) -> Iterator[Batch]:
        return self.iter_from(0)


class MixedMegashardStream:
    """Deterministic row-level mixer across multiple wing/domain `MegashardStream` packs.

    Supports O(1) deterministic resume at arbitrary step `k` and disjoint multi-GPU sharding
    across `world_size` ranks without re-packing a corpus when mixing ratios change.
    """

    def __init__(
        self,
        packs: list[tuple[MegashardStream, float]],
        seed: int,
        *,
        total_steps: int | None = None,
        rank: int = 0,
        world_size: int = 1,
    ):
        if not packs:
            raise ValueError("MixedMegashardStream requires at least one (pack, weight) entry")
        self.packs = [p for p, _ in packs]
        self.wing_names = [p.pack_dir.name for p in self.packs]
        raw_w = np.asarray([float(w) for _, w in packs], dtype=np.float64)
        if np.any(raw_w < 0) or raw_w.sum() <= 0:
            raise ValueError("MixedMegashardStream weights must be non-negative with positive sum")
        self.weights = raw_w / raw_w.sum()
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self._explicit_total_steps = total_steps

        ref = self.packs[0]
        self.context = ref.context
        self.width = ref.width
        self.batch_size = ref.batch_size
        if self.batch_size % self.world_size != 0:
            raise ValueError(f"global batch_size ({self.batch_size}) must divide by world_size ({self.world_size})")
        self.local_batch_size = self.batch_size // self.world_size
        self.tokens_per_step = self.batch_size * self.context
        self.unique_tokens = sum(p.unique_tokens for p in self.packs)
        self.pre_sharded = True
        for p in self.packs[1:]:
            if p.width != self.width:
                raise ValueError(f"all mixed packs must share width {self.width}, got {p.width}")
        self.total_steps = int(total_steps) if total_steps is not None else max(p.total_steps for p in self.packs)
        self.steps_per_pass = self.total_steps
        self.book_ids = [f"pack_{i}" for i in range(len(self.packs))]
        self.families = [p.families[0] if p.families else "" for p in self.packs]
        self.manifest: dict = {
            "mixed": True,
            "total_tokens": self.unique_tokens,
            "wings": [
                {"name": name, "weight": float(w), "sha256": p.manifest.get("sha256", "")}
                for name, w, p in zip(self.wing_names, self.weights.tolist(), self.packs, strict=True)
            ],
        }

    def reconfigure(
        self,
        *,
        context: int | None = None,
        batch_tokens: int | None = None,
        weights: list[float] | dict[str, float] | None = None,
        min_span_tokens: int | None = None,
        max_span_tokens: int | None = None,
        short_replay_frac: float | None = None,
        atomic_pack: bool | None = None,
    ) -> None:
        """Live phase-boundary reconfiguration across local megashard packs."""
        if short_replay_frac not in (None, 0, 0.0):
            from nothingup.kernel.errors import UnsupportedPhaseSetting

            raise UnsupportedPhaseSetting(
                "short_replay_frac",
                "this local megashard data path does not implement short_replay_frac; "
                "the phase would train without the replay it asks for",
            )
        if weights is not None:
            if isinstance(weights, dict):
                vals = [max(0.0, float(weights.get(n, weights.get(f"pack_{i}", 0.0)))) for i, n in enumerate(self.wing_names)]
            else:
                vals = [max(0.0, float(x)) for x in weights]
            arr = np.asarray(vals, dtype=np.float64)
            if arr.sum() > 0:
                self.weights = arr / arr.sum()
        new_ctx = int(context) if context is not None else self.context
        new_bt = int(batch_tokens) if batch_tokens is not None else self.tokens_per_step
        span_changed = any(
            x is not None for x in (min_span_tokens, max_span_tokens, atomic_pack)
        )
        if new_ctx != self.context or new_bt != self.tokens_per_step or span_changed:
            self.packs = [
                MegashardStream(
                    p.pack_dir,
                    p.seed,
                    new_bt,
                    new_ctx,
                    p.passes,
                    rank=0,
                    world_size=1,
                    min_span_tokens=min_span_tokens,
                    max_span_tokens=max_span_tokens,
                    atomic_pack=bool(atomic_pack),
                )
                for p in self.packs
            ]
            self.context = new_ctx
            self.width = new_ctx + 1
            self.batch_size = max(1, new_bt // new_ctx)
            self.local_batch_size = max(1, self.batch_size // self.world_size)
            self.tokens_per_step = self.batch_size * self.context

    def batch(self, step: int) -> Batch:
        rng = np.random.default_rng((self.seed * 1_000_003 + int(step) * 2654435761) & 0xFFFFFFFFFFFFFFFF)
        # Draw global batch pack assignments & window offsets, then slice this rank's disjoint rows
        chosen_packs = rng.choice(len(self.packs), size=self.batch_size, p=self.weights)
        lo = self.rank * self.local_batch_size
        hi = lo + self.local_batch_size
        toks = np.empty((self.local_batch_size, self.width), dtype=np.int32)
        owners = np.empty(self.local_batch_size, dtype=np.int32)
        starts = np.empty(self.local_batch_size, dtype=np.int64)
        for row_global in range(self.batch_size):
            pi = int(chosen_packs[row_global])
            pack = self.packs[pi]
            if pack._packed_windows is not None:
                n_win = len(pack._packed_windows)
                win_idx = int(rng.integers(0, max(1, n_win)))
                if lo <= row_global < hi:
                    r = row_global - lo
                    row_t, _row_m, g_start = pack._read_packed_window(win_idx)
                    toks[r] = row_t
                    owners[r] = pi
                    starts[r] = g_start
            else:
                n_win = int(pack.manifest["total_tokens"]) // pack.width
                win_idx = int(rng.integers(0, max(1, n_win)))
                if lo <= row_global < hi:
                    r = row_global - lo
                    s = win_idx * self.width
                    toks[r] = pack._read_span(s, self.width)
                    owners[r] = pi
                    starts[r] = s
        return Batch(step, 0, toks, owners, token_starts=starts)

    def iter_from(self, start_step: int) -> Iterator[Batch]:
        for s in range(start_step, self.total_steps):
            yield self.batch(s)

    def __iter__(self) -> Iterator[Batch]:
        return self.iter_from(0)


class PrefetchedLoader:
    """Background-thread batch prefetcher with pinned-memory H2D transfer & optional SFT masking.

    When `loss_mask_fn` is provided, computes the vectorized assistant loss mask inside the
    background worker thread (100% overlapped with GPU compute) and yields
    `(batch, x_gpu, y_masked_gpu, valid_token_count)` with masked targets encoded as `ignore_index` (-100).
    """

    def __init__(
        self,
        stream,
        start_step: int,
        device=None,
        prefetch: int = 4,
        *,
        stop_step: int | None = None,
        loss_mask_fn=None,
        lmask_fn=None,
        doc_eos_id: int | None = None,
        micro_rows: int | None = None,
        ignore_index: int = -100,
        static_cu_seqlens_len: int | None = None,
        topk_reader=None,
        topk_dist_rank: int = 0,
        topk_world_size: int = 1,
        topk_pre_sharded: bool = True,
    ):
        self.stream = stream
        self.start_step = int(start_step)
        self.stop_step = int(stop_step) if stop_step is not None else None
        self.device = device
        self.prefetch = max(1, int(prefetch))
        self.loss_mask_fn = loss_mask_fn
        self.lmask_fn = lmask_fn
        self.doc_eos_id = int(doc_eos_id) if doc_eos_id is not None else None
        self.micro_rows = int(micro_rows) if micro_rows is not None and int(micro_rows) > 0 else None
        self.ignore_index = int(ignore_index)
        self.static_cu_seqlens_len = (
            int(static_cu_seqlens_len) if static_cu_seqlens_len is not None and int(static_cu_seqlens_len) > 0 else None
        )
        self.topk_reader = topk_reader
        self.topk_dist_rank = int(topk_dist_rank)
        self.topk_world_size = max(1, int(topk_world_size))
        self.topk_pre_sharded = bool(topk_pre_sharded)

    def __iter__(self):
        import torch

        from nothingup.kernel.models import packing

        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()
        is_cuda = self.device is not None and getattr(self.device, "type", "") == "cuda"
        ring_size = self.prefetch + 2
        # Per-key fixed ring of pinned CPU tensors (allocated lazily on first batch; reallocated only on shape/dtype change)
        ring: dict[str, tuple[tuple[int, ...], np.dtype, list[torch.Tensor]]] = {}
        # Growable 1-D pinned ring buffers for variable-length cu_seqlens (avoids per-step reallocation)
        varlen_ring: dict[str, tuple[int, np.dtype, list[torch.Tensor]]] = {}
        slot_events: list[object | None] = [None] * ring_size
        max_docs = (self.static_cu_seqlens_len - 1) if self.static_cu_seqlens_len is not None else None

        def _stage(key: str, arr: np.ndarray, slot_idx: int) -> torch.Tensor:
            src = np.ascontiguousarray(arr)
            entry = ring.get(key)
            if entry is None or entry[0] != src.shape or entry[1] != src.dtype:
                torch_dt = torch.from_numpy(np.empty(0, dtype=src.dtype)).dtype
                slots = [
                    torch.empty(src.shape, dtype=torch_dt, pin_memory=True)
                    if is_cuda
                    else torch.empty(src.shape, dtype=torch_dt)
                    for _ in range(ring_size)
                ]
                ring[key] = (src.shape, src.dtype, slots)
            else:
                slots = entry[2]
            dst = slots[slot_idx]
            np.copyto(dst.numpy(), src)
            return dst

        def _stage_varlen_1d(key: str, arr: np.ndarray, slot_idx: int) -> torch.Tensor:
            src = np.ascontiguousarray(arr).reshape(-1)
            need = int(src.size)
            entry = varlen_ring.get(key)
            if entry is None or entry[0] < need or entry[1] != src.dtype:
                cap = max(256, 1 << (max(1, need) - 1).bit_length())
                torch_dt = torch.from_numpy(np.empty(0, dtype=src.dtype)).dtype
                slots = [
                    torch.empty((cap,), dtype=torch_dt, pin_memory=True)
                    if is_cuda
                    else torch.empty((cap,), dtype=torch_dt)
                    for _ in range(ring_size)
                ]
                varlen_ring[key] = (cap, src.dtype, slots)
            else:
                slots = entry[2]
            dst = slots[slot_idx][:need]
            if need > 0:
                np.copyto(dst.numpy(), src)
            return dst

        def _pack_one(x_slice: np.ndarray, eos_id: int, slot_idx: int, tag: str):
            cu_np, max_len, doc_np, pos_np = packing.cu_seqlens_and_positions_np(
                x_slice, eos_id, max_docs=max_docs
            )
            if self.static_cu_seqlens_len is None or cu_np.shape[0] != self.static_cu_seqlens_len:
                cu_t = _stage_varlen_1d(f"cu_var_{tag}", cu_np, slot_idx)
            else:
                cu_t = _stage(f"cu_{tag}", cu_np, slot_idx)
            return (cu_t, max_len, _stage(f"doc_{tag}", doc_np, slot_idx), _stage(f"pos_{tag}", pos_np, slot_idx))

        def _doc_pack(x_np: np.ndarray, slot_idx: int):
            eos_id = self.doc_eos_id
            if eos_id is None:
                return None
            rows = x_np.shape[0]
            if self.micro_rows is not None and 0 < self.micro_rows < rows and rows % self.micro_rows == 0:
                n_micro = rows // self.micro_rows
                return [
                    _pack_one(x_np[j * self.micro_rows : (j + 1) * self.micro_rows], eos_id, slot_idx, str(j))
                    for j in range(n_micro)
                ]
            return _pack_one(x_np, eos_id, slot_idx, "0")

        def _to_dev(t: torch.Tensor) -> torch.Tensor:
            if is_cuda:
                return t.to(self.device, non_blocking=True)
            # On CPU, clone out of the reused ring slot so callers holding multiple batches never see aliasing.
            return t.to(self.device).clone() if self.device is not None else t.clone()

        def _doc_to_dev(dm):
            if dm is None:
                return None
            if isinstance(dm, list):
                return [(_to_dev(cu_t), max_len, _to_dev(doc_t), _to_dev(pos_t)) for cu_t, max_len, doc_t, pos_t in dm]
            cu_t, max_len, doc_t, pos_t = dm
            return (_to_dev(cu_t), max_len, _to_dev(doc_t), _to_dev(pos_t))

        def _stage_topk(batch_obj, bsz_full: int, seq_len: int, slot_idx: int):
            reader = self.topk_reader
            if reader is None:
                return None
            starts = getattr(batch_obj, "token_starts", None)
            if starts is None:
                raise ValueError(
                    "PrefetchedLoader(topk_reader=...) requires batch.token_starts aligned to the teacher pack"
                )
            K = int(reader.k)
            n_avail = int(reader.n)
            local_bsz = bsz_full if (self.topk_pre_sharded or self.topk_world_size <= 1) else (bsz_full // self.topk_world_size)
            row_off = (self.topk_dist_rank * local_bsz) if (self.topk_world_size > 1 and not self.topk_pre_sharded) else 0
            ids_np = np.empty((local_bsz, seq_len, K), dtype=np.int32)
            lp_np = np.empty((local_bsz, seq_len, K), dtype=np.float16)
            compact_fn = getattr(reader, "slice_compact", None)
            for r in range(local_bsz):
                src_r = r if self.topk_pre_sharded else (row_off + r)
                if src_r >= len(starts):
                    raise ValueError(
                        f"PrefetchedLoader topk missing token_starts entry for row {src_r} (len={len(starts)})"
                    )
                s = int(starts[src_r])
                if s < 0 or s + seq_len > n_avail:
                    raise ValueError(
                        f"PrefetchedLoader topk offset out of range: start={s}, seq_len={seq_len}, available={n_avail}"
                    )
                if compact_fn is not None:
                    i_r, lp_r = compact_fn(s, seq_len)
                else:
                    i_r_raw, lp_r_raw = reader.slice(s, seq_len)
                    i_r = np.asarray(i_r_raw, dtype=np.int32)
                    lp_r = np.asarray(lp_r_raw, dtype=np.float16)
                ids_np[r] = i_r
                lp_np[r] = lp_r
            return (_stage("tk_ids", ids_np, slot_idx), _stage("tk_lp", lp_np, slot_idx))

        def _tk_to_dev(tk):
            if tk is None:
                return None
            return (_to_dev(tk[0]), _to_dev(tk[1]))

        def worker():
            try:
                # a thread starts on GPU 0: pin it to its own rank's card. A one-GPU run's device is plain "cuda", which
                # set_device refuses (it wants an index) and which already means the right card.
                if is_cuda and self.device is not None and torch.device(self.device).index is not None:
                    torch.cuda.set_device(self.device)
                slot_idx = 0
                for batch in self.stream.iter_from(self.start_step):
                    if stop.is_set() or (self.stop_step is not None and batch.step >= self.stop_step):
                        break
                    cur_slot = slot_idx
                    slot_idx = (slot_idx + 1) % ring_size
                    if is_cuda:
                        ev = slot_events[cur_slot]
                        if ev is not None:
                            ev.synchronize()  # type: ignore[union-attr]
                            slot_events[cur_slot] = None
                    arr = np.asarray(batch.tokens, dtype=np.int64)
                    dm = _doc_pack(arr[:, :-1], cur_slot)
                    tk = _stage_topk(batch, arr.shape[0], arr.shape[1] - 1, cur_slot)
                    if self.loss_mask_fn is not None:
                        x_np = arr[:, :-1]
                        y_np = arr[:, 1:]
                        if batch.assistant_mask is not None and batch.assistant_mask.shape == arr.shape:
                            m_np = batch.assistant_mask[:, 1:]
                        else:
                            m_np = self.loss_mask_fn(x_np, y_np)
                        y_masked_np = np.where(m_np > 0, y_np, self.ignore_index).astype(np.int64)
                        valid_count = int((m_np > 0).sum())
                        xt = _stage("x", x_np, cur_slot)
                        yt = _stage("y", y_masked_np, cur_slot)
                        q.put((batch, cur_slot, (xt, yt, valid_count, dm, tk), None))
                    elif self.lmask_fn is not None:
                        m_np = np.asarray(self.lmask_fn(arr), dtype=np.float32)
                        valid_count = float(m_np.sum())
                        t = _stage("tokens", arr, cur_slot)
                        mt = _stage("lmask", m_np, cur_slot)
                        q.put((batch, cur_slot, (t, mt, valid_count, dm, tk), None))
                    else:
                        t = _stage("tokens", arr, cur_slot)
                        q.put((batch, cur_slot, (t, dm, tk), None))
            except BaseException as exc:
                q.put((None, -1, None, exc))
            finally:
                q.put(None)

        th = threading.Thread(target=worker, daemon=True, name="thorp-prefetch")
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                batch, cur_slot, payload, err = item
                if err is not None:
                    raise err
                if self.loss_mask_fn is not None:
                    xt, yt, valid_count, dm, tk = payload
                    xd, yd, dmd, tkd = _to_dev(xt), _to_dev(yt), _doc_to_dev(dm), _tk_to_dev(tk)
                    if is_cuda:
                        ev = torch.cuda.Event()
                        ev.record(torch.cuda.current_stream(self.device))
                        slot_events[cur_slot] = ev
                    out = (batch, xd, yd, valid_count) + ((dmd,) if dmd is not None else ()) + ((tkd,) if tkd is not None else ())
                    yield out
                elif self.lmask_fn is not None:
                    tensor, mt, valid_count, dm, tk = payload
                    td, md, dmd, tkd = _to_dev(tensor), _to_dev(mt), _doc_to_dev(dm), _tk_to_dev(tk)
                    if is_cuda:
                        ev = torch.cuda.Event()
                        ev.record(torch.cuda.current_stream(self.device))
                        slot_events[cur_slot] = ev
                    out = (batch, td, md, valid_count) + ((dmd,) if dmd is not None else ()) + ((tkd,) if tkd is not None else ())
                    yield out
                else:
                    tensor, dm, tk = payload
                    td, dmd, tkd = _to_dev(tensor), _doc_to_dev(dm), _tk_to_dev(tk)
                    if is_cuda:
                        ev = torch.cuda.Event()
                        ev.record(torch.cuda.current_stream(self.device))
                        slot_events[cur_slot] = ev
                    out = (batch, td) + ((dmd,) if dmd is not None else ()) + ((tkd,) if tkd is not None else ())
                    yield out
        finally:
            stop.set()
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=2.0)


class ShardPrefetcher:
    """Single-background-thread, bounded-queue (`maxsize=1`) next-shard prefetcher.

    Prefetches the next shard's `.bin` and optional `.spans.npz` sidecar while the current shard
    is being consumed, surfacing any background I/O exception on `wait()` and shutting down cleanly
    on `close()` or garbage collection.
    """

    def __init__(self, fetch_fn, *, name: str = "thorp-shard-prefetch") -> None:
        self._fetch_fn = fetch_fn
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._done: set = set()
        self._inflight: object | None = None
        self._errors: dict = {}
        self._stop = threading.Event()
        self._cv = threading.Condition(self._lock)
        self._thread = threading.Thread(target=self._worker, daemon=True, name=name)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                self._queue.task_done()
                break
            with self._cv:
                self._inflight = item
            try:
                self._fetch_fn(item)
            except BaseException as exc:  # noqa: BLE001 - re-raised to caller in wait()
                with self._cv:
                    self._errors[item] = exc
            finally:
                with self._cv:
                    self._done.add(item)
                    self._inflight = None
                    self._cv.notify_all()
                self._queue.task_done()

    def submit(self, item) -> bool:
        """Schedule `item` for prefetch if not already queued, running, or completed."""
        with self._cv:
            if self._stop.is_set() or item in self._done or item == self._inflight:
                return False
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            return False

    def wait(self, item) -> None:
        """Ensure `item` has been fetched (running synchronously if it was not yet queued) and raise errors."""
        should_run_sync = False
        with self._cv:
            if item in self._errors:
                raise self._errors.pop(item)
            if item in self._done:
                return
            if self._inflight == item:
                while item not in self._done and not self._stop.is_set():
                    self._cv.wait(timeout=0.1)
                if item in self._errors:
                    raise self._errors.pop(item)
                return
            should_run_sync = True
        if should_run_sync:
            self._fetch_fn(item)
            with self._cv:
                self._done.add(item)
                self._cv.notify_all()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def __enter__(self) -> ShardPrefetcher:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class RollingMegashardStream:
    """Dual-store rolling super-block megashard stream (Phase 6.3, `disk_gb: 120` for 300B tokens).

    Partitions a remote megashard pack (`hf://` / `az://` / `file://`) into deterministic super-blocks
    of `super_block_shards` shards (default 8 × 2.0 GB = 16 GB):
      - Level 1: Permutes super-block order per pass using `feistel_indices`.
      - Level 2: Permutes windows *within* each super-block using O(1)-RAM `feistel_indices`.
      - Rank 0 downloads the active super-block into `cache_dir` before `barrier_fn()`, then all ranks
        `np.memmap` the shared local files (one OS page cache across all 8 processes).
      - While training on super-block `b`, Rank 0's background thread prefetches super-block `b + 1`
        and unlinks super-block `b - 1` after a `barrier_fn()` handoff, bounding peak NVMe to <= 3 blocks.
      - Arbitrary step `k` resume / spot preemption jumps directly to the owning super-block in O(1).
    """

    def __init__(
        self,
        remote_store,
        remote_prefix: str,
        cache_dir: Path,
        seed: int,
        batch_tokens: int,
        context: int,
        passes: int = 1,
        *,
        super_block_shards: int = 8,
        rank: int = 0,
        world_size: int = 1,
        barrier_fn=None,
        min_span_tokens: int | None = None,
        max_span_tokens: int | None = None,
        short_replay_frac: float | None = None,
        coord_rank: int | None = None,
        coord_world_size: int | None = None,
    ):
        self.remote_store = remote_store
        self.remote_prefix = remote_prefix.strip("/")
        self.cache_dir = Path(cache_dir)
        self.seed = int(seed)
        self.context = int(context)
        self.width = self.context + 1
        self.passes = max(1, int(passes))
        self.super_block_shards = max(1, int(super_block_shards))
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self._coord_rank = int(rank) if coord_rank is None else int(coord_rank)
        self._coord_world_size = max(1, self.world_size if coord_world_size is None else int(coord_world_size))
        self._barrier = barrier_fn or (lambda: None)
        self.min_span_tokens = int(min_span_tokens) if min_span_tokens is not None else None
        self.max_span_tokens = int(max_span_tokens) if max_span_tokens is not None else None
        self.short_replay_frac = float(short_replay_frac) if short_replay_frac is not None else None
        self.batch_size = max(1, int(batch_tokens) // self.context)
        if self.world_size > 1 and self.batch_size % self.world_size != 0:
            raise ValueError(
                f"batch_size ({self.batch_size} windows) must be divisible by world_size ({self.world_size})"
            )
        self.local_batch_size = self.batch_size // self.world_size
        self.pre_sharded = True
        self.tokens_per_step = self.batch_size * self.context

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._coord_dir = self.cache_dir / f".coord_{self.context}_{self.batch_size}"
        manifest_local = self.cache_dir / "manifest.json"
        if self._coord_rank == 0:
            if self._coord_dir.exists():
                for old_marker in self._coord_dir.iterdir():
                    old_marker.unlink(missing_ok=True)
            self._coord_dir.mkdir(parents=True, exist_ok=True)
            if not manifest_local.exists():
                key = f"{self.remote_prefix}/manifest.json" if self.remote_prefix else "manifest.json"
                self.remote_store.download_file(key, manifest_local)
        self._barrier()
        self.manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
        self.dtype = np.uint16 if self.manifest["dtype"] == "uint16" else np.uint32
        self._shard_records: list[dict] = list(self.manifest["shards"])
        self.unique_tokens = int(sum(int(sr["tokens"]) for sr in self._shard_records))

        # Partition shards into contiguous super-blocks
        self._blocks: list[list[dict]] = [
            self._shard_records[i : i + self.super_block_shards]
            for i in range(0, len(self._shard_records), self.super_block_shards)
        ]
        self.num_blocks = len(self._blocks)
        self._block_tokens = [sum(int(sr["tokens"]) for sr in blk) for blk in self._blocks]
        self._block_global_starts: list[int] = []
        _g_off = 0
        for _bt in self._block_tokens:
            self._block_global_starts.append(_g_off)
            _g_off += _bt
        self._block_windows = [toks // self.width for toks in self._block_tokens]
        self._block_steps = [wins // self.batch_size for wins in self._block_windows]

        # Classify super-blocks against `[min_span_tokens, max_span_tokens]` when shard metadata is present
        def _block_matches(blk: list[dict]) -> bool:
            if self.min_span_tokens is None and self.max_span_tokens is None:
                return True
            for sr in blk:
                smin = sr.get("span_min_tokens")
                smax = sr.get("span_max_tokens")
                if smin is None or smax is None:
                    return True  # untiered legacy shard: always keep
                if self.min_span_tokens is not None and int(smax) < self.min_span_tokens:
                    continue
                if self.max_span_tokens is not None and int(smin) > self.max_span_tokens:
                    continue
                return True
            return False

        matched_ids = [bid for bid, blk in enumerate(self._blocks) if _block_matches(blk) and self._block_steps[bid] > 0]
        replay_ids = [
            bid
            for bid in range(self.num_blocks)
            if bid not in matched_ids and self._block_steps[bid] > 0
        ]
        if not matched_ids:
            matched_ids = [bid for bid in range(self.num_blocks) if self._block_steps[bid] > 0]
            replay_ids = []
        self._eligible_block_ids = list(matched_ids)

        # Build per-pass permuted super-block schedule so step -> (pass, block_id, local_step) is O(log B)
        self._schedule: list[tuple[int, int, int, int]] = []  # (start_step, end_step, pass_idx, block_id)
        cur = 0
        for p in range(self.passes):
            order_pos = feistel_indices(
                np.arange(len(matched_ids), dtype=np.int64),
                len(matched_ids),
                self._pass_seed(p, 0xA5A5),
            ).tolist()
            pass_blocks = [matched_ids[i] for i in order_pos]
            if replay_ids and self.short_replay_frac and self.short_replay_frac > 0.0:
                n_replay = max(1, int(round(len(pass_blocks) * min(0.9, self.short_replay_frac) / max(0.1, 1.0 - min(0.9, self.short_replay_frac)))))
                r_order = feistel_indices(
                    np.arange(len(replay_ids), dtype=np.int64),
                    len(replay_ids),
                    self._pass_seed(p, 0x5A5A),
                ).tolist()
                chosen_replay = [replay_ids[r_order[i % len(r_order)]] for i in range(n_replay)]
                # Interleave replay blocks evenly among primary long-context blocks
                merged: list[int] = []
                stride = max(1, len(pass_blocks) // len(chosen_replay))
                ri = 0
                for idx_b, bid in enumerate(pass_blocks):
                    merged.append(bid)
                    if ri < len(chosen_replay) and (idx_b + 1) % stride == 0:
                        merged.append(chosen_replay[ri])
                        ri += 1
                merged.extend(chosen_replay[ri:])
                pass_blocks = merged
            for bid in pass_blocks:
                st = self._block_steps[bid]
                if st > 0:
                    self._schedule.append((cur, cur + st, p, int(bid)))
                    cur += st
        self._sched_ends = np.array([e for _, e, _, _ in self._schedule], dtype=np.int64)
        self.total_steps = cur
        self.steps_per_pass = self.total_steps // max(1, self.passes)

        # Preserve book provenance & per-super-block segment ownership (matches MegashardStream)
        books = self.manifest.get("books") or []
        unique_books = sorted({b["book_id"] for b in books})
        self.book_ids = unique_books or ["rolling_megashard"]
        bid_to_idx = {b: i for i, b in enumerate(self.book_ids)}
        fam_map = {b["book_id"]: b.get("family", "") for b in books}
        self.families = [fam_map.get(b, "") for b in self.book_ids] if unique_books else [""]

        # Precompute shard -> (super_block_id, local_offset_within_super_block)
        shard_to_block: dict[int, tuple[int, int]] = {}
        for bid, blk in enumerate(self._blocks):
            local_off = 0
            base_idx = bid * self.super_block_shards
            for j, sr in enumerate(blk):
                shard_to_block[base_idx + j] = (bid, local_off)
                local_off += int(sr["tokens"])
        per_block_segs: list[list[tuple[int, int]]] = [[] for _ in range(self.num_blocks)]
        for b in books:
            s_idx = int(b["shard"])
            if s_idx in shard_to_block:
                bid, local_off = shard_to_block[s_idx]
                seg_end = local_off + int(b["offset"]) + int(b["length"])
                per_block_segs[bid].append((seg_end, bid_to_idx[b["book_id"]]))
        self._block_seg_ends: list[np.ndarray] = []
        self._block_seg_owner: list[np.ndarray] = []
        for segs in per_block_segs:
            segs.sort(key=lambda t: t[0])
            self._block_seg_ends.append(np.array([t[0] for t in segs], dtype=np.int64))
            self._block_seg_owner.append(np.array([t[1] for t in segs], dtype=np.int32))

        # Active super-block memmaps + Rank-0 background prefetcher state
        self._active_bid: int | None = None
        self._active_mmaps: list[np.ndarray] = []
        self._active_lens = np.zeros(0, dtype=np.int64)
        self._active_ends = np.zeros(0, dtype=np.int64)
        self._active_starts = np.zeros(0, dtype=np.int64)
        self._prefetch_lock = threading.Lock()
        self._prefetch_threads: dict[int, threading.Thread] = {}
        self._prefetch_errors: list[BaseException] = []
        self._shard_prefetcher: ShardPrefetcher | None = (
            ShardPrefetcher(self._download_block, name="thorp-sb-prefetch")
            if self._coord_rank == 0
            else None
        )

    def _pass_seed(self, p: int, salt: int) -> int:
        return ((self.seed * 0x9E3779B97F4A7C15) ^ (int(p) * 0xBF58476D1CE4E5B9) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF

    def _shard_key(self, name: str) -> str:
        return f"{self.remote_prefix}/{name}" if self.remote_prefix else name

    def _download_block(self, bid: int) -> None:
        """Download all shards (and optional `.spans.npz` sidecars) of super-block `bid` into `cache_dir` atomically (Rank 0 only)."""
        for sr in self._blocks[bid]:
            names = [sr["name"]]
            if sr.get("spans"):
                names.append(str(sr["spans"]))
            for fname in names:
                dst = self.cache_dir / fname
                if dst.exists():
                    continue
                tmp = self.cache_dir / f".{fname}.part"
                self.remote_store.download_file(self._shard_key(fname), tmp)
                tmp.replace(dst)

    def _ensure_block_async(self, bid: int) -> None:
        if self._coord_rank != 0 or bid < 0 or bid >= self.num_blocks:
            return
        if self._shard_prefetcher is not None:
            self._shard_prefetcher.submit(bid)

    @staticmethod
    def _write_marker(path: Path, text: str = "ok") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def _wait_block(self, sched_idx: int, bid: int) -> None:
        """Ensure super-block `bid` is downloaded locally before any rank memmaps it.

        Coordinates ranks via atomic marker files in `cache_dir` rather than NCCL `dist.barrier()`
        because `PrefetchedLoader` invokes `batch()` from a background thread concurrently with
        main-thread NCCL collectives (calling NCCL from a background thread deadlocks multi-GPU runs
        and spins GPUs at 100% during multi-GB downloads).
        """
        import time

        ready_path = self._coord_dir / f"ready-{sched_idx}-b{bid}"
        error_path = self._coord_dir / f"error-{sched_idx}-b{bid}"
        if self._coord_rank == 0:
            try:
                if self._shard_prefetcher is not None:
                    self._shard_prefetcher.wait(bid)
                else:
                    th = None
                    with self._prefetch_lock:
                        th = self._prefetch_threads.pop(bid, None)
                    if th is not None:
                        th.join()
                    if self._prefetch_errors:
                        raise self._prefetch_errors.pop(0)
                    self._download_block(bid)
                # Verify local files exist even after a prior eviction cycle re-requests the same block.
                self._download_block(bid)
            except BaseException as exc:
                if self._coord_world_size > 1:
                    self._write_marker(error_path, f"{type(exc).__name__}: {exc}")
                raise
            if self._coord_world_size > 1:
                self._write_marker(ready_path, "ok")
        elif self._coord_world_size > 1:
            deadline = time.monotonic() + 3600.0
            while not ready_path.exists():
                if error_path.exists():
                    msg = error_path.read_text(encoding="utf-8", errors="replace").strip()
                    raise RuntimeError(f"Rank 0 failed downloading super-block {bid}: {msg}")
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Rank {self._coord_rank} timed out waiting for super-block {bid} (sched {sched_idx})"
                    )
                time.sleep(0.05)

    def _evict_block(self, sched_idx: int, bid: int) -> None:
        import time

        if bid < 0 or bid >= self.num_blocks:
            return
        if self._coord_world_size > 1:
            self._write_marker(self._coord_dir / f"closed-{sched_idx}-b{bid}.r{self._coord_rank}", "ok")
            if self._coord_rank != 0:
                return
            deadline = time.monotonic() + 3600.0
            while True:
                if all(
                    (self._coord_dir / f"closed-{sched_idx}-b{bid}.r{r}").exists()
                    for r in range(self._coord_world_size)
                ):
                    break
                if time.monotonic() > deadline:
                    break
                time.sleep(0.05)
        if self._coord_rank == 0:
            for sr in self._blocks[bid]:
                p = self.cache_dir / sr["name"]
                if p.exists():
                    p.unlink(missing_ok=True)
            if self._coord_world_size > 1:
                for r in range(self._coord_world_size):
                    (self._coord_dir / f"closed-{sched_idx}-b{bid}.r{r}").unlink(missing_ok=True)

    def _activate_block(self, sched_idx: int) -> None:
        _, _, _, bid = self._schedule[sched_idx]
        if self._active_bid == bid:
            return
        old_bid = self._active_bid
        # Close old memmaps first so every rank signals eviction cleanly before Rank 0 unlinks old shards
        self._active_mmaps = []
        self._active_bid = None
        if old_bid is not None and old_bid != bid:
            self._evict_block(sched_idx, old_bid)
        self._wait_block(sched_idx, bid)
        self._active_mmaps = [
            np.memmap(self.cache_dir / sr["name"], dtype=self.dtype, mode="r") for sr in self._blocks[bid]
        ]
        self._active_lens = np.array([len(m) for m in self._active_mmaps], dtype=np.int64)
        self._active_ends = np.cumsum(self._active_lens)
        self._active_starts = self._active_ends - self._active_lens
        self._active_bid = bid
        # Prefetch next super-block in schedule asynchronously on Rank 0
        if sched_idx + 1 < len(self._schedule):
            _, _, _, next_bid = self._schedule[sched_idx + 1]
            if next_bid != bid:
                self._ensure_block_async(next_bid)

    def _read_block_span(self, b_start: int, length: int) -> np.ndarray:
        out = np.empty(length, dtype=np.int32)
        filled = 0
        si = int(np.searchsorted(self._active_ends, b_start, side="right"))
        while filled < length:
            local = b_start + filled - int(self._active_starts[si])
            take = min(length - filled, int(self._active_lens[si]) - local)
            out[filled : filled + take] = self._active_mmaps[si][local : local + take]
            filled += take
            si += 1
        return out

    def batch(self, step: int) -> Batch:
        if step < 0 or step >= self.total_steps:
            raise IndexError(f"step {step} out of range [0, {self.total_steps})")
        sched_idx = int(np.searchsorted(self._sched_ends, step, side="right"))
        s_start, _, p, bid = self._schedule[sched_idx]
        self._activate_block(sched_idx)
        local_step = step - s_start
        base = local_step * self.batch_size + self.rank * self.local_batch_size
        pos = np.arange(base, base + self.local_batch_size, dtype=np.int64)
        idx = feistel_indices(pos, self._block_windows[bid], self._pass_seed(p, bid + 1))
        local_starts = idx.astype(np.int64) * self.width
        global_base = int(self._block_global_starts[bid]) if bid < len(self._block_global_starts) else 0
        toks = np.empty((len(idx), self.width), dtype=np.int32)
        for r, s in enumerate(local_starts.tolist()):
            toks[r] = self._read_block_span(s, self.width)
        seg_ends = self._block_seg_ends[bid]
        seg_owner = self._block_seg_owner[bid]
        if len(seg_ends):
            seg_i = np.clip(np.searchsorted(seg_ends, local_starts, side="right"), 0, len(seg_owner) - 1)
            owners = seg_owner[seg_i]
        else:
            owners = np.zeros(len(idx), dtype=np.int32)
        return Batch(step, p, toks, owners, token_starts=global_base + local_starts)

    def iter_from(self, start_step: int) -> Iterator[Batch]:
        for s in range(start_step, self.total_steps):
            yield self.batch(s)

    def __iter__(self) -> Iterator[Batch]:
        return self.iter_from(0)

    def cached_shard_names(self) -> list[str]:
        return sorted(p.name for p in self.cache_dir.glob("shard-*.bin"))

    def close(self) -> None:
        if self._shard_prefetcher is not None:
            self._shard_prefetcher.close()
            self._shard_prefetcher = None
        with self._prefetch_lock:
            threads = list(self._prefetch_threads.values())
            self._prefetch_threads.clear()
        for th in threads:
            th.join(timeout=5.0)
        self._active_mmaps = []
        self._active_bid = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


@dataclass(frozen=True)
class WingPackSpec:
    """Descriptor for one wing-level rolling megashard pack (e.g. `english`, `code`, `long-context`)."""

    name: str
    remote_store: object
    remote_prefix: str
    cache_dir: Path
    passes: int = 1
    super_block_shards: int = 8


def _apportion_rows(total_rows: int, weights: list[float]) -> list[int]:
    """Deterministic O(M) Hamilton largest-remainder apportionment of `total_rows` across `weights`.

    Monotonically non-decreasing in `total_rows` for fixed weights, enabling O(1) arbitrary-step
    resume without replaying steps `0..step-1`.
    """
    if total_rows <= 0 or not weights:
        return [0] * len(weights)
    w_sum = sum(max(0.0, float(w)) for w in weights)
    if w_sum <= 0.0:
        norm = [1.0 / len(weights)] * len(weights)
    else:
        norm = [max(0.0, float(w)) / w_sum for w in weights]
    exact = [total_rows * w for w in norm]
    floors = [int(math.floor(x)) for x in exact]
    rem = total_rows - sum(floors)
    if rem > 0:
        order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - floors[i]), i))
        for i in order[:rem]:
            floors[i] += 1
    return floors


class MixedRollingMegashardStream:
    """Wing-indexed multi-pack rolling megashard stream with O(1) resume & live phase reconfiguration.

    Wraps `M` independent `RollingMegashardStream`s (including e.g. a dedicated `long-context`
    wing pack), schedules rows deterministically across arbitrary wing weights in O(1) per step,
    supports `reconfigure(context=..., batch_tokens=..., weights=...)` at phase boundaries without
    re-packing a single shard, and bounds total local NVMe cache across all wings to `max_local_gb`.
    """

    def __init__(
        self,
        wings: list[WingPackSpec],
        weights: list[float] | dict[str, float],
        seed: int,
        batch_tokens: int,
        context: int,
        *,
        total_steps: int | None = None,
        max_local_gb: float = 48.0,
        rank: int = 0,
        world_size: int = 1,
        barrier_fn=None,
    ):
        if not wings:
            raise ValueError("MixedRollingMegashardStream requires at least one WingPackSpec")
        self.wing_specs = list(wings)
        self.wing_names = [w.name for w in self.wing_specs]
        self.seed = int(seed)
        self.max_local_gb = float(max_local_gb)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self._barrier = barrier_fn or (lambda: None)
        self._explicit_total_steps = total_steps
        self._weights = self._normalize_weights(weights)
        self._streams: list[RollingMegashardStream] = []
        self._book_offsets: list[int] = []
        self.book_ids: list[str] = []
        self.families: list[str] = []
        self._build_substreams(context=int(context), batch_tokens=int(batch_tokens))

    def _normalize_weights(self, weights: list[float] | dict[str, float]) -> list[float]:
        if isinstance(weights, dict):
            raw = [max(0.0, float(weights.get(name, 0.0))) for name in self.wing_names]
        else:
            if len(weights) != len(self.wing_specs):
                raise ValueError(f"weights length ({len(weights)}) != wings length ({len(self.wing_specs)})")
            raw = [max(0.0, float(w)) for w in weights]
        s = sum(raw)
        if s <= 0.0:
            raise ValueError("wing weights must sum to > 0")
        return [w / s for w in raw]

    def _build_substreams(
        self,
        *,
        context: int,
        batch_tokens: int,
        min_span_tokens: int | None = None,
        max_span_tokens: int | None = None,
        short_replay_frac: float | None = None,
    ) -> None:
        self.close()
        self.context = int(context)
        self.width = self.context + 1
        self.min_span_tokens = min_span_tokens
        self.max_span_tokens = max_span_tokens
        self.short_replay_frac = short_replay_frac
        self.batch_size = max(1, int(batch_tokens) // self.context)
        if self.world_size > 1 and self.batch_size % self.world_size != 0:
            raise ValueError(
                f"batch_size ({self.batch_size} windows) must be divisible by world_size ({self.world_size})"
            )
        self.local_batch_size = self.batch_size // self.world_size
        self.pre_sharded = True
        self.tokens_per_step = self.batch_size * self.context

        # Build each wing stream with batch_tokens = context (1-row granularity so any row count can be drawn)
        self._streams = []
        self._book_offsets = []
        self.book_ids = []
        self.families = []
        for idx, ws in enumerate(self.wing_specs):
            st = RollingMegashardStream(
                ws.remote_store,
                ws.remote_prefix,
                ws.cache_dir,
                seed=self.seed + idx * 1009,
                batch_tokens=self.context,
                context=self.context,
                passes=ws.passes,
                super_block_shards=ws.super_block_shards,
                rank=0,
                world_size=1,
                barrier_fn=self._barrier,
                min_span_tokens=min_span_tokens,
                max_span_tokens=max_span_tokens,
                short_replay_frac=short_replay_frac,
                coord_rank=self.rank,
                coord_world_size=self.world_size,
            )
            self._book_offsets.append(len(self.book_ids))
            self.book_ids.extend(f"{ws.name}:{b}" for b in st.book_ids)
            self.families.extend(st.families)
            self._streams.append(st)

        self.unique_tokens = sum(s.unique_tokens for s in self._streams)
        if self._explicit_total_steps is not None:
            self.total_steps = int(self._explicit_total_steps)
        else:
            total_windows = sum(s.total_steps for s in self._streams)
            self.total_steps = max(1, total_windows // self.batch_size)
        self.steps_per_pass = self.total_steps
        self.manifest: dict = {
            "mixed": True,
            "rolling": True,
            "total_tokens": self.unique_tokens,
            "wings": [
                {"name": name, "weight": float(w), "sha256": st.manifest.get("sha256", "")}
                for name, w, st in zip(self.wing_names, self._weights, self._streams, strict=True)
            ],
        }

    @property
    def weights(self) -> dict[str, float]:
        return dict(zip(self.wing_names, self._weights, strict=True))

    def reconfigure(
        self,
        *,
        context: int | None = None,
        batch_tokens: int | None = None,
        weights: list[float] | dict[str, float] | None = None,
        min_span_tokens: int | None = None,
        max_span_tokens: int | None = None,
        short_replay_frac: float | None = None,
        atomic_pack: bool | None = None,
    ) -> None:
        """Live phase-boundary reconfiguration without re-packing a single shard."""
        if atomic_pack:
            from nothingup.kernel.errors import UnsupportedPhaseSetting

            raise UnsupportedPhaseSetting(
                "atomic_pack",
                "the rolling megashard data path does not implement atomic_pack; "
                "the phase would train without the atomic windows it asks for",
            )
        if weights is not None:
            # Snapshot per-wing token progress before changing weights so cursors stay monotonic
            if not hasattr(self, "_wing_cursors"):
                self._wing_cursors = [0] * len(self.wing_specs)
            if hasattr(self, "_last_step_seen"):
                prev_cum = _apportion_rows((self._last_step_seen + 1) * self.batch_size, self._weights)
                for wi, cnt in enumerate(prev_cum):
                    self._wing_cursors[wi] = max(self._wing_cursors[wi], int(cnt))
            self._weights = self._normalize_weights(weights)
            self._reconfig_base_step = int(getattr(self, "_last_step_seen", -1) + 1)
        new_ctx = int(context) if context is not None else self.context
        new_bt = int(batch_tokens) if batch_tokens is not None else self.tokens_per_step
        span_changed = (
            min_span_tokens != getattr(self, "min_span_tokens", None)
            or max_span_tokens != getattr(self, "max_span_tokens", None)
            or short_replay_frac != getattr(self, "short_replay_frac", None)
        )
        if new_ctx != self.context or new_bt != self.tokens_per_step or span_changed:
            self._build_substreams(
                context=new_ctx,
                batch_tokens=new_bt,
                min_span_tokens=min_span_tokens,
                max_span_tokens=max_span_tokens,
                short_replay_frac=short_replay_frac,
            )

    def local_cache_bytes(self) -> int:
        total = 0
        for ws in self.wing_specs:
            if ws.cache_dir.exists():
                for p in ws.cache_dir.glob("shard-*.bin"):
                    if p.is_file():
                        total += p.stat().st_size
        return total

    def _enforce_cache_budget(self, active_wing_indices: set[int]) -> None:
        limit_bytes = int(self.max_local_gb * (1024**3))
        if limit_bytes <= 0:
            return
        # Coordinate eviction decisions from rank 0 so ranks never enter _evict_block on different steps.
        if self.world_size > 1:
            if self.rank != 0:
                self._barrier()
                return
            if self.local_cache_bytes() <= limit_bytes:
                self._barrier()
                return
        elif self.local_cache_bytes() <= limit_bytes:
            return
        for idx, st in enumerate(self._streams):
            if idx in active_wing_indices:
                continue
            if st._active_bid is not None:
                bid = st._active_bid
                st._active_mmaps = []
                st._active_bid = None
                st._evict_block(-1 - idx, bid)
            if self.local_cache_bytes() <= limit_bytes:
                break
        if self.world_size > 1:
            self._barrier()

    def batch(self, step: int) -> Batch:
        if step < 0 or step >= self.total_steps:
            raise IndexError(f"step {step} out of range [0, {self.total_steps})")
        base_step = int(getattr(self, "_reconfig_base_step", 0))
        rel_step = max(0, step - base_step)
        w_cursors = list(getattr(self, "_wing_cursors", [0] * len(self._streams)))
        r0 = rel_step * self.batch_size
        r1 = r0 + self.batch_size
        cum0 = _apportion_rows(r0, self._weights)
        cum1 = _apportion_rows(r1, self._weights)
        self._last_step_seen = max(int(getattr(self, "_last_step_seen", -1)), step)

        all_rows: list[np.ndarray] = []
        all_owners: list[int] = []
        all_starts: list[int] = []
        active_wings: set[int] = set()

        for wi, (c0, c1) in enumerate(zip(cum0, cum1, strict=True)):
            if c1 <= c0:
                continue
            active_wings.add(wi)
            st = self._streams[wi]
            boff = self._book_offsets[wi]
            cap = max(1, st.total_steps)
            w_off = w_cursors[wi] if wi < len(w_cursors) else 0
            for row_idx in range(w_off + c0, w_off + c1):
                sub_b = st.batch(row_idx % cap)
                all_rows.append(sub_b.tokens[0])
                all_owners.append(int(sub_b.book_index[0]) + boff)
                all_starts.append(int(sub_b.token_starts[0]) if sub_b.token_starts is not None else 0)

        self._enforce_cache_budget(active_wings)

        # Deterministic seeded row permutation before DDP rank slicing so every rank sees a balanced mix.
        if len(all_rows) > 1 and self.world_size > 1:
            perm = np.random.default_rng(self.seed + step * 1000003).permutation(len(all_rows))
            all_rows = [all_rows[i] for i in perm]
            all_owners = [all_owners[i] for i in perm]
            all_starts = [all_starts[i] for i in perm]

        # Deterministic shard slice for (rank, world_size)
        lo = self.rank * self.local_batch_size
        hi = lo + self.local_batch_size
        toks = np.stack(all_rows[lo:hi], axis=0).astype(np.int32, copy=False)
        owners = np.array(all_owners[lo:hi], dtype=np.int32)
        starts = np.array(all_starts[lo:hi], dtype=np.int64)
        return Batch(step, 0, toks, owners, token_starts=starts)

    def iter_from(self, start_step: int) -> Iterator[Batch]:
        for s in range(start_step, self.total_steps):
            yield self.batch(s)

    def __iter__(self) -> Iterator[Batch]:
        return self.iter_from(0)

    def close(self) -> None:
        for st in self._streams:
            st.close()
        self._streams = []
