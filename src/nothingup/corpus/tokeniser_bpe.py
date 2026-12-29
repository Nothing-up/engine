"""500M-grade byte-level BPE tokeniser with GPT-4/Qwen-style regex pre-tokenization (`tokenizers`).

Addresses three scaling limits of SentencePiece BPE (`thorp/tokeniser.py`):
1. Streaming iterator training (never writes a giant monolithic `corpus.txt` to disk).
2. Regex pre-tokenization preserving clean punctuation, JSON braces, code indentation, and single-digit
   boundaries (fixing operand/unit/JSON tokenization splits).
3. Tensor-Core-aligned vocabulary sizes (32,768 / 49,152 / 65,536) and native HuggingFace `tokenizer.json`
   compatibility so `thorp export hf` and `thorp export gguf` achieve bit-exact tokenizer parity.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from nothingup.corpus import marks, turns
from nothingup.kernel import paths

# Qwen2.5/Qwen3-style pre-tokenization pattern: clean English contractions, words, single digits,
# punctuation, and newlines/indentation (keeps JSON/code/numbers cleanly segmented).
QWEN_STYLE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

DEFAULT_SPECIALS = (
    "<unk>",
    "<bos>",
    "<eos>",
    *tuple(s for s in turns.FLEET_SYMBOLS if s not in ("<bos>", "<eos>")),
    "</think>",
    *marks.RATING_CONTROL_TOKENS,
    "</question>",
    "</answer>",
    "<tools>",
    "</tools>",
)


@functools.lru_cache(maxsize=1)
def _unicode_to_byte() -> dict[str, int]:
    """Inverse of GPT-2 / HuggingFace `ByteLevel` byte-to-unicode table (bijective over 0..255)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


class _ByteBPESPShim:
    """SentencePieceProcessor-compatible adapter so evaluators, probes, and exporters calling `tok.sp.*` work seamlessly."""

    def __init__(self, parent: BPETokeniser):
        self._p = parent

    def get_piece_size(self) -> int:
        return self._p.vocab_size

    def id_to_piece(self, idx: int) -> str:
        return self._p.id_to_piece(int(idx))

    def piece_to_id(self, piece: str) -> int:
        return self._p.piece_to_id(piece)

    def unk_id(self) -> int:
        return self._p.unk_id

    def bos_id(self) -> int:
        return self._p.bos_id

    def eos_id(self) -> int:
        return self._p.eos_id

    def encode(self, text, out_type=int, **_kwargs):
        if isinstance(text, list):
            return [self.encode(t, out_type=out_type) for t in text]
        ids = self._p.encode(str(text))
        if out_type is str:
            return [self._p.id_to_piece(i) for i in ids]
        return ids

    def decode(self, ids: list[int]) -> str:
        return self._p.decode(ids)

    def is_unknown(self, idx: int) -> bool:
        return int(idx) == self._p.unk_id

    def is_control(self, idx: int) -> bool:
        i = int(idx)
        return i in self._p._special_ids and i != self._p.unk_id

    def is_unused(self, _idx: int) -> bool:
        return False

    def is_byte(self, idx: int) -> bool:
        i = int(idx)
        return i not in self._p._special_ids and len(self._p.piece_bytes_list[i]) == 1

    def get_score(self, idx: int) -> float:
        return -float(idx)


@dataclass
class BPETokeniser:
    """Drop-in duck-type compatible wrapper matching `thorp.tokeniser.Tokeniser`."""

    id: str
    dir: Path
    tk: Tokenizer

    @functools.cached_property
    def _meta(self) -> dict:
        meta_p = self.dir / "settings.json"
        if meta_p.exists():
            try:
                data = json.loads(meta_p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                return {}
        return {}

    @functools.cached_property
    def _special_ids(self) -> frozenset[int]:
        meta = self._meta
        specials = list(meta.get("special_tokens") or meta.get("symbols") or DEFAULT_SPECIALS)
        ids = {tid for s in specials if (tid := self.tk.token_to_id(s)) is not None}
        ids.update({self.unk_id, self.bos_id, self.eos_id})
        return frozenset(int(i) for i in ids)

    @functools.cached_property
    def sp(self) -> _ByteBPESPShim:
        return _ByteBPESPShim(self)

    @property
    def vocab_size(self) -> int:
        return int(self.tk.get_vocab_size())

    @property
    def eos_id(self) -> int:
        meta = self._meta
        if meta.get("eos_id") is not None:
            return int(meta["eos_id"])
        for tok_str in (meta.get("eos_token"), "<eos>", "<|endoftext|>"):
            if tok_str:
                tid = self.tk.token_to_id(str(tok_str))
                if tid is not None:
                    return int(tid)
        return 2

    @property
    def bos_id(self) -> int:
        meta = self._meta
        if meta.get("bos_id") is not None:
            return int(meta["bos_id"])
        for tok_str in (meta.get("bos_token"), "<bos>"):
            if tok_str:
                tid = self.tk.token_to_id(str(tok_str))
                if tid is not None:
                    return int(tid)
        return 1

    @property
    def unk_id(self) -> int:
        meta = self._meta
        if meta.get("unk_id") is not None:
            return int(meta["unk_id"])
        for tok_str in (meta.get("unk_token"), "<unk>"):
            if tok_str:
                tid = self.tk.token_to_id(str(tok_str))
                if tid is not None:
                    return int(tid)
        return 0

    @property
    def newline_id(self) -> int:
        ids = self.encode("\n")
        return int(ids[0]) if ids else self.unk_id

    def piece_to_id(self, piece: str) -> int:
        tid = self.tk.token_to_id(piece)
        return int(tid) if tid is not None else self.unk_id

    def id_to_piece(self, idx: int) -> str:
        return self.tk.id_to_token(int(idx)) or ""

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tk.encode_batch_fast([text], add_special_tokens=False)[0].ids)

    def decode(self, ids: list[int]) -> str:
        return self.tk.decode([int(i) for i in ids], skip_special_tokens=False)

    def pieces(self) -> list[str]:
        return [self.id_to_piece(i) for i in range(self.vocab_size)]

    @functools.cached_property
    def piece_bytes_list(self) -> list[bytes]:
        u2b = _unicode_to_byte()
        specials = self._special_ids
        out: list[bytes] = []
        for i in range(self.vocab_size):
            if i in specials:
                out.append(b"")
                continue
            p = self.id_to_piece(i)
            try:
                out.append(bytes(u2b[ch] for ch in p))
            except KeyError:
                out.append(p.encode("utf-8"))
        return out

    def byte_piece_mask(self) -> np.ndarray:
        specials = self._special_ids
        return np.array(
            [i not in specials and len(b) == 1 for i, b in enumerate(self.piece_bytes_list)],
            dtype=bool,
        )

    @functools.cached_property
    def clean(self) -> str:
        p = self.dir / "settings.json"
        if p.exists():
            try:
                return str(json.loads(p.read_text(encoding="utf-8")).get("clean") or "raw")
            except (OSError, ValueError):
                return "raw"
        return "raw"

    def text(self, book_id: str) -> str:
        from nothingup.corpus.sources import load_text

        return load_text(book_id, self.clean)

    def stats(self) -> dict:
        p = self.dir / "stats.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def text_bytes(self, book_id: str) -> int:
        from nothingup.corpus import manifest

        if self.clean == "raw":
            book = manifest.get(book_id)
            if book is not None and getattr(book, "bytes", None):
                return int(book.bytes)
        cached = (self.stats().get(book_id) or {}).get("bytes")
        if cached:
            return int(cached)
        p = paths.shards_dir() / self.id / f"{book_id}.bytes"
        if p.exists():
            return int(p.read_text(encoding="utf-8"))
        n = len(self.text(book_id).encode("utf-8"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(n), encoding="utf-8")
        return n


def train_byte_bpe(
    texts: Iterable[str],
    out_dir: Path,
    *,
    vocab_size: int = 32768,
    special_tokens: tuple[str, ...] = DEFAULT_SPECIALS,
    min_frequency: int = 2,
    pattern: str = QWEN_STYLE_PATTERN,
    clean: str = "raw",
    extra_meta: dict | None = None,
) -> BPETokeniser:
    """Train a lossless byte-level BPE tokeniser from a streaming text iterator."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Deduplicate specials preserving order
    specials = list(dict.fromkeys(special_tokens))
    tk = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=False))
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=int(min_frequency),
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tk.train_from_iterator(texts, trainer=trainer)
    tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in specials])

    tok_file = out_dir / "tokenizer.json"
    tk.save(str(tok_file))
    tid = hashlib.sha1(tok_file.read_bytes()).hexdigest()
    meta = {
        "kind": "byte-bpe",
        "id": tid,
        "vocab": tk.get_vocab_size(),
        "vocab_size": tk.get_vocab_size(),
        "requested_vocab": int(vocab_size),
        "byte_fallback": True,
        "split_digits": True,
        "clean": clean,
        "symbols": [s for s in specials if s != "<unk>"],
        "special_tokens": specials,
        "pattern": pattern,
        **(extra_meta or {}),
    }
    (out_dir / "settings.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return BPETokeniser(id=tid, dir=out_dir, tk=tk)


def load_byte_bpe(tok_dir: Path) -> BPETokeniser:
    tok_dir = Path(tok_dir)
    tok_file = tok_dir / "tokenizer.json"
    tk = Tokenizer.from_file(str(tok_file))
    # Preserve directory ID when grafted; otherwise content-addressed SHA-1 of tokenizer.json
    meta_p = tok_dir / "settings.json"
    tid = ""
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("pieces_of") and len(tok_dir.name) == 40:
                tid = tok_dir.name
        except (OSError, ValueError):
            pass
    if not tid:
        tid = hashlib.sha1(tok_file.read_bytes()).hexdigest()
    return BPETokeniser(id=tid, dir=tok_dir, tk=tk)
