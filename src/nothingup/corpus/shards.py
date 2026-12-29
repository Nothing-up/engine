"""Token shards: data/shards/<tokeniser_id>/<book_id>.npy, uint16 (or uint32 when vocab_size > 65536),
each ending in EOS, written once. A shard is the book as its tokeniser reads it (tokeniser.clean): a cleaned
tokeniser has its own id, so its shards never mix with raw ones."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np

from nothingup.corpus import tokeniser as tokmod
from nothingup.kernel import paths


def shard_path(tokeniser_id: str, book_id: str) -> Path:
    return paths.shards_dir() / tokeniser_id / f"{book_id}.npy"


def encode(tokeniser_id: str, book_id: str, tok: tokmod.Tokeniser | None = None) -> Path:
    p = shard_path(tokeniser_id, book_id)
    bp = p.with_suffix(".bytes")
    if p.exists() and bp.exists():
        return p
    tok = tok or tokmod.load(tokeniser_id)
    text = tok.text(book_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        dtype = np.uint32 if tok.vocab_size > 65536 else np.uint16
        ids = tok.encode(text) + [tok.eos_id]
        tmp = p.with_name(f".{p.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, np.asarray(ids, dtype=dtype))
        tmp.rename(p)
    if not bp.exists():
        tmp_b = bp.with_name(f".{p.stem}.{os.getpid()}.tmp.bytes")
        tmp_b.write_text(str(len(text.encode("utf-8"))), encoding="utf-8")
        tmp_b.rename(bp)
    return p


def load(tokeniser_id: str, book_id: str, tok: tokmod.Tokeniser | None = None) -> np.ndarray:
    if tok is not None and hasattr(tok, "book_ids"):  # an outside model's tokeniser brings its own (thorp/outside_deck.py)
        return tok.book_ids(book_id)
    return np.load(encode(tokeniser_id, book_id, tok), mmap_mode="r")


OPEN_AT_ONCE = 4096  # the shards a stream holds memory-mapped at once (`Lazy`)


@functools.lru_cache(maxsize=OPEN_AT_ONCE)
def _mapped(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="r")


class Lazy:
    """One book's shard, memory-mapped only when a window reads it (26 November). A stream held every book's map
    open, one descriptor a book, and the 50m@c22 recipe is 161,958 books: past this Mac's 122,880 a process, so it
    could be neither quoted nor rehearsed here. Its length is read from the .npy header (the file is opened and
    closed); its tokens through a shared cache of `OPEN_AT_ONCE` maps, the least recently read closed first. The
    windows and their order are unchanged: `data.Windows` asks a book only its length and a slice."""

    __slots__ = ("path", "n")

    def __init__(self, path: Path):
        self.path = str(path)
        with open(path, "rb") as f:
            fmt = np.lib.format
            v = fmt.read_magic(f)
            shape, _, _ = fmt.read_array_header_1_0(f) if v == (1, 0) else fmt.read_array_header_2_0(f)
        self.n = int(shape[0])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, k):
        return _mapped(self.path)[k]


def lazy(tokeniser_id: str, book_id: str):
    """The book as a `Lazy` shard when its file is here; otherwise what `load` gives (it writes the shard, and a
    test's stand-in for `load` gives its own array)."""
    p = shard_path(tokeniser_id, book_id)
    if not p.exists():
        arr = load(tokeniser_id, book_id)
        if not p.exists():
            return np.asarray(arr)
    return Lazy(p)
