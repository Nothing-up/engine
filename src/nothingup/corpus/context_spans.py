"""Contiguous `<eos>`-delimited span histograms and context-stage eligibility rules.

Bulk corpora (`thorp/corpus/sources/open_corpus.py`) pack hundreds of short rows into ~4 MB
volumes separated by `\\n<eos>\\n<bos>\\n`, while `model.doc_mask = True` resets causal attention
and DeltaNet state at `<eos>`. Measuring raw `library.books.chars` would therefore misclassify packed
300-token chats as `8k+` long-context books.

This module measures individual contiguous `<eos>`-free spans into six canonical power-of-two
token bins (`lt_1k`, `1k_2k`, `2k_4k`, `4k_8k`, `8k_16k`, `ge_16k`) and classifies each Library
collection as either:
- `atomic`: structured turn/tool/reasoning/rating episodes that must fit whole inside `context`
  without mid-episode truncation (`span <= ctx` in Stage 1/2), or
- `chunkable`: continuous prose, speeches, web articles, code, or papers that can be windowed
  at Stage 1/2 and must provide genuine contiguous long spans (`>= 4k` / `>= 8k`) in Stage 3.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nothingup.corpus import shards
from nothingup.kernel import paths

PackingKind = Literal["atomic", "chunkable"]
FilterMode = Literal["eligible", "strict"]

# Six canonical power-of-two token bins: (key, min_inclusive, max_exclusive_or_None)
BINS: tuple[tuple[str, int, int | None], ...] = (
    ("lt_1k", 0, 1024),
    ("1k_2k", 1024, 2048),
    ("2k_4k", 2048, 4096),
    ("4k_8k", 4096, 8192),
    ("8k_16k", 8192, 16384),
    ("ge_16k", 16384, None),
)
BIN_KEYS: tuple[str, ...] = tuple(k for k, _, _ in BINS)

# Context stage shorthand -> token window size
CONTEXT_TOKENS: dict[str, int] = {
    "1k": 1024,
    "2k": 2048,
    "4k": 4096,
    "8k": 8192,
    "16k": 16384,
}

# Collection key -> packing mode ("atomic" for structured marked turns/traces/schemas/ratings,
# "chunkable" for continuous prose, literature, law, web pages, hearings, code repos, and papers).
COLLECTION_PACKING: dict[str, PackingKind] = {
    # English
    "australian-web": "chunkable",
    "australias-record": "chunkable",
    "australian-authors": "chunkable",
    "gutenberg-australia": "chunkable",
    "british-library": "chunkable",
    "american-public-domain": "chunkable",
    # Knowledge
    "ancient-and-classical": "chunkable",
    "britain-and-europe": "chunkable",
    "the-americas": "chunkable",
    "asia-africa-pacific": "chunkable",
    "australias-past": "chunkable",
    "the-primary-record": "chunkable",
    "history-of-science": "chunkable",
    "australian-law": "chunkable",
    "wikipedia": "chunkable",
    "open-education-web": "chunkable",
    # Skills
    "maths": "atomic",
    "maths-web": "chunkable",
    "think": "atomic",
    "logic": "atomic",
    "reasoning-lessons": "atomic",
    "reasoning-traces": "atomic",
    "js-programs": "atomic",
    "code": "chunkable",
    "five-tool-episodes": "atomic",
    "ontology-episodes": "atomic",
    "pages": "atomic",
    "xlam": "atomic",
    "open-function-calling": "atomic",
    "function-calling": "atomic",
    "tool-traces": "atomic",
    "cybernetics": "chunkable",
    # Conversation
    "open-chat": "atomic",
    "people-talking": "atomic",
    "dialogues": "chunkable",
    "chat": "atomic",
    "chat-marked": "atomic",
    "smoltalk": "atomic",
    "question-time": "atomic",
    "hearings": "chunkable",
    # Character
    "identity": "atomic",
    "character": "chunkable",
    "compass": "chunkable",
    "caring-more": "chunkable",
    "voltaire": "chunkable",
    "ratings": "atomic",
    "classification-decisions": "atomic",
    "open-safety": "atomic",
    "evil": "chunkable",
    "royal-commissions": "chunkable",
}

_BULK_PACKED_SEP = "\n<eos>\n<bos>\n"
_EOS_MARKER = "<eos>"


def packing_of(collection_key: str, wing_key: str = "") -> PackingKind:
    if collection_key in COLLECTION_PACKING:
        return COLLECTION_PACKING[collection_key]
    if wing_key in ("english", "knowledge"):
        return "chunkable"
    return "atomic" if wing_key in ("conversation",) else "chunkable"


def empty_bins() -> dict[str, dict[str, int]]:
    return {k: {"spans": 0, "tokens": 0} for k in BIN_KEYS}


def bin_of_length(n_tokens: int) -> str:
    n = int(n_tokens)
    for key, lo, hi in BINS:
        if n >= lo and (hi is None or n < hi):
            return key
    return "lt_1k"


def bins_from_lengths(lengths: Iterable[int]) -> dict[str, dict[str, int]]:
    """Aggregate an iterable of positive span token lengths into the 6 canonical bins."""
    arr = np.asarray(list(lengths), dtype=np.int64)
    out = empty_bins()
    if arr.size == 0:
        return out
    arr = arr[arr > 0]
    if arr.size == 0:
        return out
    for key, lo, hi in BINS:
        mask = (arr >= lo) if hi is None else ((arr >= lo) & (arr < hi))
        cnt = int(np.count_nonzero(mask))
        if cnt:
            out[key]["spans"] = cnt
            out[key]["tokens"] = int(arr[mask].sum())
    return out


def span_lengths_from_tokens(
    arr: np.ndarray,
    eos_id: int | None = None,
    sep_ids: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Return contiguous document-separator span lengths (in tokens) from a 1-D token array.

    Every Thorp shard ends with SentencePiece `</s>` (`tok.eos_id`), while packed bulk volumes
    separate individual documents with the user-defined `<eos>` piece (`sp.piece_to_id('<eos>')`).
    `sep_ids` checks all separator IDs together so packed volumes are measured per document.
    """
    a = np.asarray(arr).reshape(-1)
    if a.size == 0:
        return np.zeros(0, dtype=np.int64)
    if sep_ids:
        mask = np.isin(a, np.asarray(sep_ids, dtype=a.dtype))
        eos_pos = np.nonzero(mask)[0]
    else:
        sep = int(a[-1]) if eos_id is None else int(eos_id)
        eos_pos = np.nonzero(a == sep)[0]
    if eos_pos.size == 0:
        return np.array([int(a.size)], dtype=np.int64)
    prev = np.concatenate([np.array([-1], dtype=np.int64), eos_pos[:-1]])
    lens = eos_pos - prev
    # Include any trailing non-EOS tokens if the array did not end on a separator
    tail = int(a.size - 1 - eos_pos[-1])
    if tail > 0:
        lens = np.concatenate([lens, np.array([tail], dtype=np.int64)])
    # Filter out zero/1-token separator-only gaps (e.g. `<eos>` immediately followed by `</s>`)
    return lens[lens > 1] if lens.size > 1 else lens[lens > 0]


def merge_bins(target: dict[str, dict[str, int]], addition: dict[str, dict[str, int]], *, weight: float = 1.0) -> None:
    for k in BIN_KEYS:
        src = addition.get(k)
        if not src:
            continue
        dst = target.setdefault(k, {"spans": 0, "tokens": 0})
        dst["spans"] = int(dst.get("spans", 0)) + int(src.get("spans", 0))
        dst["tokens"] = int(dst.get("tokens", 0)) + int(round(int(src.get("tokens", 0)) * weight))


# -------------------------------------------------------------------------------- Sidecar cache


class SpanBinCache:
    """Per-tokeniser mtime-keyed cache (`data/shards/<tokeniser_id>/.span_bins.json`) for fast refreshes."""

    def __init__(self, tokeniser_id: str | None):
        self.tokeniser_id = tokeniser_id
        self.path: Path | None = (
            (paths.shards_dir() / tokeniser_id / ".span_bins_v2.json") if tokeniser_id else None
        )
        self._data: dict[str, list[Any]] = {}
        self._dirty = False
        if self.path is not None and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except (OSError, ValueError):
                self._data = {}

    def get(self, book_id: str, st_size: int, st_mtime_ns: int) -> dict[str, dict[str, int]] | None:
        hit = self._data.get(book_id)
        if not hit or len(hit) != 3 or hit[0] != st_size or hit[1] != st_mtime_ns:
            return None
        return hit[2]

    def put(self, book_id: str, st_size: int, st_mtime_ns: int, bins: dict[str, dict[str, int]]) -> None:
        self._data[book_id] = [st_size, st_mtime_ns, bins]
        self._dirty = True

    def save(self) -> None:
        if not self._dirty or self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".span_bins.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self._data, separators=(",", ":")), encoding="utf-8")
            tmp.replace(self.path)
            self._dirty = False
        except OSError:
            pass


def _sep_ids_for(tokeniser_id: str | None) -> tuple[int, ...] | None:
    """Return all document-separator token IDs for `tokeniser_id`: SentencePiece `</s>` plus `<eos>`."""
    if not tokeniser_id:
        return None
    try:
        from nothingup.corpus import tokeniser as tokmod

        tok = tokmod.load(tokeniser_id)
        ids: list[int] = [int(tok.eos_id)]
        sp = getattr(tok, "sp", None)
        if sp is not None:
            unk = int(sp.unk_id())
            for piece in ("<eos>", "<|endoftext|>"):
                pid = int(sp.piece_to_id(piece))
                if pid >= 0 and pid != unk and pid not in ids:
                    ids.append(pid)
        return tuple(ids)
    except Exception:  # noqa: BLE001
        return None


def _eos_id_for(tokeniser_id: str | None) -> int | None:
    seps = _sep_ids_for(tokeniser_id)
    return seps[0] if seps else None


def book_span_bins(
    book_id: str,
    tokeniser_id: str | None = None,
    *,
    source: str | None = None,
    chars: int | None = None,
    rate: float = 0.25,
    eos_id: int | None = None,
    sep_ids: tuple[int, ...] | None = None,
    cache: SpanBinCache | None = None,
) -> tuple[dict[str, dict[str, int]], bool]:
    """Return `(bins, estimated)` for one registered book or bulk volume.

    1. Exact shard scan when `data/shards/<tokeniser_id>/<book_id>.npy` is readable (`estimated=False`).
    2. Bulk volume `<book_id>.pages.json` char lengths × `rate` (`estimated=True`).
    3. Raw text file split on `<eos>` × `rate` (`estimated=True`).
    4. Single-span `chars * rate` register fallback (`estimated=True`).
    """
    if tokeniser_id:
        sp = shards.shard_path(tokeniser_id, book_id)
        try:
            if sp.exists():
                st = sp.stat()
                if cache is not None:
                    hit = cache.get(book_id, st.st_size, st.st_mtime_ns)
                    if hit is not None:
                        return hit, False
                arr = np.load(sp, mmap_mode="r")
                seps = sep_ids if sep_ids is not None else (_sep_ids_for(tokeniser_id) if eos_id is None else None)
                lens = span_lengths_from_tokens(arr, eos_id=eos_id, sep_ids=seps)
                bins = bins_from_lengths(lens.tolist())
                if cache is not None:
                    cache.put(book_id, st.st_size, st.st_mtime_ns, bins)
                return bins, False
        except OSError:
            pass

    if source:
        try:
            from nothingup.corpus.sources import open_corpus

            idx = open_corpus.pages_of(source, book_id)
            if idx and idx.get("pages"):
                fields = {name: i for i, name in enumerate(idx.get("fields") or ("at", "chars"))}
                ci = fields.get("chars", 1)
                lens = [max(1, int(round(int(pg[ci]) * rate))) for pg in idx["pages"] if pg[ci]]
                if lens:
                    return bins_from_lengths(lens), True
        except Exception:  # noqa: BLE001
            pass

        try:
            from nothingup.corpus import manifest

            tp = manifest.text_path(source, book_id)
            if tp.exists():
                raw = tp.read_text(encoding="utf-8", errors="ignore")
                if _BULK_PACKED_SEP in raw:
                    parts = raw.split(_BULK_PACKED_SEP)
                elif _EOS_MARKER in raw:
                    parts = raw.split(_EOS_MARKER)
                else:
                    parts = [raw]
                lens = [max(1, int(round(len(p.strip()) * rate))) for p in parts if p.strip()]
                if lens:
                    return bins_from_lengths(lens), True
        except OSError:
            pass

    est_tokens = max(0, int(round(int(chars or 0) * rate)))
    if est_tokens > 0:
        return bins_from_lengths([est_tokens]), True
    return empty_bins(), True


# -------------------------------------------------------------------------------- Stage eligibility


def _parse_ctx_tokens(ctx: str | int | None) -> int | None:
    if ctx is None or ctx == "" or str(ctx).lower() == "all":
        return None
    if isinstance(ctx, int):
        return ctx
    s = str(ctx).strip().lower()
    if s in CONTEXT_TOKENS:
        return CONTEXT_TOKENS[s]
    try:
        return int(s)
    except ValueError:
        return None


def eligible_bin_keys(
    ctx: str | int | None,
    *,
    mode: FilterMode = "eligible",
    packing: PackingKind = "chunkable",
    stage3_min_tokens: int | None = None,
) -> tuple[str, ...]:
    """Return the canonical bin keys included under `(ctx, mode, packing)`.

    - `mode == "strict"`: exclusive length bracket for `ctx` (`<=1k`, `1k-2k`, `2k-4k`, `4k-8k`,
      `8k-16k`, `16k+`; for `2k` strict includes `<1k` + `1k-2k`, for `8k` strict includes `4k-8k`
      + `8k-16k` + `16k+` if `8k` is the top 70m stage, or exact bracket `4k-8k` / `8k+`).
      Specifically:
        - `1k`: `("lt_1k",)`
        - `2k`: `("lt_1k", "1k_2k")`
        - `4k`: `("2k_4k",)`
        - `8k`: `("4k_8k", "8k_16k", "ge_16k")`
        - `16k`: `("8k_16k", "ge_16k")`
    - `mode == "eligible"` (Stage-Eligible default):
        - `1k` / `2k` / `4k`:
            - `atomic`: all bins with `hi <= ctx_tokens` (complete episodes that fit without truncation)
            - `chunkable`: all 6 bins (continuous prose windows cleanly at any stage context)
        - `8k` (or `16k`, long-context stage):
            - requires contiguous spans `>= min_tok` (default `ctx_tokens // 2`, i.e. `>= 4,096` for `8k`
              and `>= 8,192` for `16k`), for both `chunkable` and `atomic` collections.
    """
    ctx_tok = _parse_ctx_tokens(ctx)
    if ctx_tok is None:
        return BIN_KEYS

    if mode == "strict":
        if ctx_tok <= 1024:
            return ("lt_1k",)
        if ctx_tok <= 2048:
            return ("lt_1k", "1k_2k")
        if ctx_tok <= 4096:
            return ("2k_4k",)
        if ctx_tok <= 8192:
            return ("4k_8k", "8k_16k", "ge_16k")
        return ("8k_16k", "ge_16k")

    # Stage-Eligible mode
    if ctx_tok >= 8192:
        min_tok = stage3_min_tokens if stage3_min_tokens is not None else (ctx_tok // 2)
        return tuple(k for k, lo, hi in BINS if (hi is None or hi > min_tok) and lo >= min_tok)

    if packing == "chunkable":
        return BIN_KEYS

    # Atomic structured episodes: only complete spans <= ctx_tok
    return tuple(k for k, _, hi in BINS if hi is not None and hi <= ctx_tok)


def filter_bins_summary(
    by_context: dict[str, dict[str, int]] | None,
    ctx: str | int | None,
    *,
    mode: FilterMode = "eligible",
    packing: PackingKind = "chunkable",
    field: str = "tokens",
) -> dict[str, int]:
    """Sum `(spans, tokens, deferred_tokens)` for a collection or book under `(ctx, mode, packing)`."""
    if not by_context:
        return {"spans": 0, "tokens": 0, "deferred_tokens": 0}
    keep = set(eligible_bin_keys(ctx, mode=mode, packing=packing))
    spans = tokens = deferred = 0
    for k, cell in by_context.items():
        val = int(cell.get(field) if field in cell else cell.get("tokens", 0))
        sp = int(cell.get("spans", 0))
        if k in keep:
            spans += sp
            tokens += val
        elif packing == "atomic" and mode == "eligible":
            deferred += val
    return {"spans": spans, "tokens": tokens, "deferred_tokens": deferred}
