"""Content-addressed SentencePiece BPE tokenisers.

A tokeniser's id is the SHA-1 of the sorted book ids it was trained on (plus the settings, when
they differ from the defaults, so a different vocabulary is a different directory). Training is
lossless: identity normalisation, no dummy prefix, newline as a user-defined piece, byte fallback
for anything else, so decode(encode(text)) == text and bits per byte is honest.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm

from nothingup.corpus import manifest
from nothingup.corpus.sources import load_text
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

DEFAULTS = {
    "kind": "spm-bpe",
    "vocab": 16384,
    "byte_fallback": True,
    "character_coverage": 0.9995,
    "clean": "raw",  # the cleaning version its books are read with (thorp/cleaning.py); raw moves no id
    # the control tokens the tokeniser declares as single pieces (9 November: the top ten, per SOP v0.0.6). A symbol
    # changes the tokeniser's id, so a voyage that declares them gets its own tokeniser, never a shared one.
    "symbols": (),
    # 16 November: one digit to a piece. It was hardcoded true until the Merlin 21m reading found the vocabulary holds
    # no piece with two digits in it, so 2026 is four pieces and a date pair is twenty. A tool model that must copy its
    # arguments wants them merged; `False` is a different tokeniser (its id says so), not a switch on this one.
    "split_digits": True,
}
NEWLINE = "\n"


# the tokeniser's own specials (unknown, and the begin and end sentencepiece reserves): a voyage that lists them
# among its control tokens gets no second piece for them
OWN_SPECIALS = ("<unk>", "<s>", "</s>")


def user_symbols(symbols) -> list[str]:
    """The control tokens to declare as single pieces: the voyage's list in its order, once each, without the
    tokeniser's own specials (sentencepiece refuses a user-defined piece it already defines)."""
    out: list[str] = []
    for s in symbols or ():
        if s and s not in OWN_SPECIALS and s != NEWLINE and s not in out:
            out.append(str(s))
    return out


def tokeniser_id(book_ids: list[str], settings: dict | None = None) -> str:
    key = "\n".join(sorted(book_ids))
    extra = {k: v for k, v in (settings or {}).items() if DEFAULTS.get(k) != v}
    if extra:
        key += "\n" + json.dumps(extra, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()


@dataclass
class Tokeniser:
    id: str
    dir: Path
    sp: spm.SentencePieceProcessor

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    @property
    def clean(self) -> str:
        """The cleaning version this tokeniser's books (and every shard it encodes) are read with."""
        p = self.dir / "settings.json"
        return (json.loads(p.read_text()).get("clean") if p.exists() else None) or "raw"

    def text(self, book_id: str) -> str:
        return load_text(book_id, self.clean)

    def text_bytes(self, book_id: str) -> int:
        """The bytes of the book as this tokeniser reads it: bits per byte divides by these. Raw text
        is the manifest's count; a cleaned text is counted once and kept beside the shards."""
        if self.clean == "raw":
            book = manifest.get(book_id)
            if book is not None:
                return book.bytes
        p = paths.shards_dir() / self.id / f"{book_id}.bytes"
        if p.exists():
            return int(p.read_text())
        n = len(self.text(book_id).encode("utf-8"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(n))
        return n

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    @property
    def newline_id(self) -> int:
        return self.sp.piece_to_id(NEWLINE)

    def encode(self, text: str) -> list[int]:
        """Encode line by line (newline is its own piece, so this equals encoding the whole)."""
        lines = text.split("\n")
        enc = self.sp.encode(lines, out_type=int, num_threads=os.cpu_count() or 4)
        nl = self.newline_id
        out: list[int] = []
        for i, ids in enumerate(enc):
            if i:
                out.append(nl)
            out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)

    def byte_piece_mask(self) -> np.ndarray:
        return np.array([self.sp.is_byte(i) for i in range(self.vocab_size)], dtype=bool)

    def stats(self) -> dict:
        p = self.dir / "stats.json"
        return json.loads(p.read_text()) if p.exists() else {}


def _load(tid: str) -> Tokeniser:
    d = paths.tokenisers_dir() / tid
    if not (d / "spm.model").exists() and (d / "tokenizer.json").exists():
        from nothingup.corpus import tokeniser_bpe

        return tokeniser_bpe.load_byte_bpe(d)  # type: ignore[return-value]
    sp = spm.SentencePieceProcessor(model_file=str(d / "spm.model"))
    return Tokeniser(tid, d, sp)


def load(tid: str) -> Tokeniser:
    return _load(tid)


def book_stats(tok: Tokeniser, book_ids: list[str]) -> dict:
    """Bytes per token and byte-fallback rate per book."""
    is_byte = tok.byte_piece_mask()
    out = {}
    books = manifest.get_many(book_ids)
    for b in book_ids:
        book = books.get(b)
        text = tok.text(b)
        ids = np.array(tok.encode(text), dtype=np.int64)
        nbytes = len(text.encode("utf-8"))
        out[b] = {
            "tokens": int(len(ids)),
            "bytes": int(nbytes),
            "bytes_per_token": nbytes / max(1, len(ids)),
            "byte_fallback_rate": float(is_byte[ids].mean()) if len(ids) else 0.0,
            "family": book.family if book else "",
            "language": book.language if book else "",
        }
    return out


CORPUS_LINE = 8000  # SentencePiece's trainer skips a sentence over max_sentence_length (16,384)


def _corpus_lines(text: str) -> str:
    """The text for the trainer's corpus file, a line over CORPUS_LINE characters cut at spaces: a
    cleaned (unwrapped) paragraph is one line, and the trainer would silently skip the long ones. Only
    the merges are learned from this; encoding still reads the text as it is."""
    out = []
    for line in text.split("\n"):
        while len(line) > CORPUS_LINE:
            cut = line.rfind(" ", 0, CORPUS_LINE)
            cut = cut if cut > 0 else CORPUS_LINE
            out.append(line[:cut])
            line = line[cut:]
        out.append(line)
    return "\n".join(out)


def train_or_load(book_ids: list[str], settings: dict | None = None, *, register_db: bool = False) -> Tokeniser:
    settings = {**DEFAULTS, **(settings or {})}
    tid = tokeniser_id(book_ids, settings)
    d = paths.tokenisers_dir() / tid
    if (d / "spm.model").exists() and (d / "stats.json").exists():
        return _load(tid)
    tmp = d.with_name(tid + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    corpus = tmp / "corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for b in sorted(book_ids):
            f.write(_corpus_lines(load_text(b, settings["clean"])))
            f.write("\n")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp / "spm"),
        model_type="bpe",
        vocab_size=settings["vocab"],
        byte_fallback=settings["byte_fallback"],
        character_coverage=settings["character_coverage"],
        normalization_rule_name="identity",
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        allow_whitespace_only_pieces=True,
        split_digits=bool(settings["split_digits"]),
        user_defined_symbols=[NEWLINE, *user_symbols(settings.get("symbols"))],
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        max_sentence_length=16384,
        input_sentence_size=4_000_000,
        shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4,
        minloglevel=2,
    )
    corpus.unlink()
    (tmp / "books.json").write_text(json.dumps(sorted(book_ids), indent=1))
    (tmp / "settings.json").write_text(json.dumps(settings, indent=1))
    sp = spm.SentencePieceProcessor(model_file=str(tmp / "spm.model"))
    stats = book_stats(Tokeniser(tid, tmp, sp), book_ids)
    (tmp / "stats.json").write_text(json.dumps(stats, indent=1))
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    if register_db:
        register(tid, d, settings, stats, book_ids)
    return _load(tid)


def pieces(tid: str) -> list[str]:
    """A tokeniser's piece table, id by id: what each number a model was trained on stands for."""
    tok = _load(tid)
    if hasattr(tok, "pieces"):
        return tok.pieces()
    sp = tok.sp
    return [sp.id_to_piece(i) for i in range(sp.get_piece_size())]


def same_pieces(a: str, b: str) -> bool:
    """Whether two tokenisers give every id the same piece, so weights trained with one read the other."""
    return a == b or pieces(a) == pieces(b)


def graft(seed_tid: str, book_ids: list[str], settings: dict | None = None, *, register_db: bool = False) -> Tokeniser:
    """The seed's piece table, read with this voyage's own cleaning (11 November, the return leg).

    A tokeniser's id carries its cleaning, so a leg that cleans its text another way than its seed did
    (`marks-v1` after a `raw` pretraining) would train a second tokeniser of its own. The merges are learned
    from the cleaned text, so the two tables need not agree: on Ogden v0.1.4 four of the 2,048 ids changed
    hands (`▁On` with `▁fine`, `▁bes` with a run of spaces), and the seed's weights would have read each as
    the other, with nothing refusing it. A grafted tokeniser is the seed's model file under this voyage's
    settings: the same pieces by construction, and every shard read through the leg's cleaning."""
    settings = {**DEFAULTS, **(settings or {}), "pieces_of": seed_tid}
    tid = tokeniser_id(book_ids, settings)
    d = paths.tokenisers_dir() / tid
    if ((d / "spm.model").exists() or (d / "tokenizer.json").exists()) and (d / "stats.json").exists():
        return _load(tid)
    src = paths.tokenisers_dir() / seed_tid
    if not (src / "spm.model").exists() and not (src / "tokenizer.json").exists():
        raise LookupError(f"the seed's tokeniser {seed_tid[:12]} is not on this machine")
    tmp = d.with_name(f"{tid}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name in ("spm.model", "spm.vocab", "tokenizer.json"):
        if (src / name).exists():
            shutil.copyfile(src / name, tmp / name)
    (tmp / "books.json").write_text(json.dumps(sorted(book_ids), indent=1))
    (tmp / "settings.json").write_text(json.dumps(settings, indent=1))
    stats: dict = {}  # per-book statistics are the seed's to report; a graft learns nothing from its books
    (tmp / "stats.json").write_text(json.dumps(stats))
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    if register_db:
        register(tid, d, settings, stats, book_ids)
    return _load(tid)


_PROMOTED_SETTINGS_KEYS = frozenset(
    {
        "kind",
        "vocab",
        "vocab_size",
        "clean",
        "byte_fallback",
        "split_digits",
        "symbols",
        "pieces_of",
        "id",
        "name",
        "commercial_clean",
    }
)


def derive_preset_key(kind: str, vocab_size: int) -> str:
    label = {
        65536: "65k",
        49152: "49k",
        32768: "32k",
        16384: "16k",
        8192: "8k",
        4096: "4k",
        2048: "2k",
        1024: "1k",
    }.get(int(vocab_size), str(int(vocab_size)))
    return f"{kind}-{label}"


def register(tid: str, d, settings: dict, stats: dict, book_ids, *, summary: dict | None = None) -> None:
    """Register a trained tokeniser in `library.tokenisers` + `library.tokeniser_documents` using normalised typed columns."""
    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()

    if store.papers():
        return
    _rm = _protocols.get_hook("records_mod")()
    TokeniserDocument, TokeniserRecord = _rm.TokeniserDocument, _rm.TokeniserRecord

    settings = dict(settings or {})
    stats = dict(stats or {})
    summary = dict(summary or {})

    kind = str(settings.get("kind") or "spm-bpe")
    vocab_size = int(settings.get("vocab") or settings.get("vocab_size") or stats.get("vocab_size") or 16384)
    clean_raw = str(settings.get("clean") or "raw")
    clean = clean_raw if clean_raw in ("raw", "unwrap-v1", "unwrap-v2", "marks-v1") else "raw"
    byte_fallback = bool(settings.get("byte_fallback", True))
    split_digits = bool(settings.get("split_digits", True))
    symbols = [str(x) for x in (settings.get("symbols") or [])]
    pieces_of = str(settings.get("pieces_of") or "").strip() or None
    trainer_cfg = json.loads(
        json.dumps({k: v for k, v in settings.items() if k not in _PROMOTED_SETTINGS_KEYS}, default=float)
    )
    unique_ids = sorted({str(b) for b in (book_ids or []) if b})

    with store.session() as s:
        if pieces_of:
            parent_exists = s.execute(
                text("SELECT 1 FROM library.tokenisers WHERE id = :p"),
                {"p": pieces_of},
            ).scalar_one_or_none()
            if not parent_exists:
                pieces_of = None

        doc_meta: dict[str, tuple[str | None, str | None, str | None, int | None, bool, bool]] = {}
        if unique_ids and not pieces_of:
            rows = s.execute(
                text(
                    """
                    SELECT d.id, d.wing, d.collection, d.source, d.bytes,
                           COALESCE(l.commercial_allowed, false),
                           (COALESCE(l.posture, 'unprovenanced') = 'commercial_clean'
                            AND COALESCE(l.share_alike, false) = false)
                    FROM library.documents d
                    LEFT JOIN library.licences l ON l.id = d.licence_id
                    WHERE d.id = ANY(:ids)
                    """
                ),
                {"ids": unique_ids},
            ).all()
            for did, wing, col, src, dbytes, comm_ok, comm_clean_ok in rows:
                doc_meta[str(did)] = (
                    wing,
                    col,
                    src,
                    int(dbytes) if dbytes is not None else None,
                    bool(comm_ok),
                    bool(comm_clean_ok),
                )

        admitted_ids = sorted(doc_meta.keys()) if not pieces_of else []

        # Aggregate prose_bpt, code_bpt, byte_fallback_rate, sample_bytes, commercial_clean
        prose_bytes = prose_toks = code_bytes = code_toks = 0
        bf_weighted = 0.0
        bf_toks = 0
        sample_bytes = 0
        for bid in admitted_ids:
            wing, _col, _src, dbytes, _comm, _clean_ok = doc_meta[bid]
            st_entry = stats.get(bid) if isinstance(stats.get(bid), dict) else {}
            b_sz = int(st_entry.get("bytes") or dbytes or 0)
            t_cnt = int(st_entry.get("tokens") or 0)
            bfr = st_entry.get("byte_fallback_rate")
            sample_bytes += b_sz
            if t_cnt > 0:
                if wing == "skills":
                    code_bytes += b_sz
                    code_toks += t_cnt
                else:
                    prose_bytes += b_sz
                    prose_toks += t_cnt
                if bfr is not None:
                    bf_weighted += float(bfr) * t_cnt
                    bf_toks += t_cnt

        prose_bpt = summary.get("prose_bpt")
        if prose_bpt is None and prose_toks > 0:
            prose_bpt = round(prose_bytes / prose_toks, 4)
        code_bpt = summary.get("code_bpt")
        if code_bpt is None and code_toks > 0:
            code_bpt = round(code_bytes / code_toks, 4)
        bf_rate = summary.get("byte_fallback_rate")
        if bf_rate is None:
            if bf_toks > 0:
                bf_rate = round(bf_weighted / bf_toks, 6)
            elif kind == "byte-bpe":
                bf_rate = 0.0

        # Distinguish strict commercial_clean (no ShareAlike) from ShareAlike commercial_allowed.
        comm_clean = bool(
            settings.get("commercial_clean")
            if "commercial_clean" in settings
            else (bool(admitted_ids) and all(doc_meta[b][5] for b in admitted_ids))
        )
        comm_allowed = bool(admitted_ids) and all(doc_meta[b][4] for b in admitted_ids)
        trainer_cfg.setdefault("commercial_allowed", comm_allowed)
        if summary.get("sample_bytes"):
            sample_bytes = max(sample_bytes, int(summary["sample_bytes"]))

        if pieces_of:
            parent = s.get(TokeniserRecord, pieces_of)
            if parent is not None:
                prose_bpt = parent.prose_bpt
                code_bpt = parent.code_bpt
                bf_rate = parent.byte_fallback_rate
                comm_clean = bool(parent.commercial_clean)

        default_name = (
            str(settings.get("name") or "").strip()
            or (f"Graft of {pieces_of[:12]} ({clean})" if pieces_of else f"{kind.upper()} {vocab_size} ({len(admitted_ids)} docs, {clean})")
        )

        r = s.get(TokeniserRecord, tid) or TokeniserRecord(id=tid)
        if not getattr(r, "name", ""):
            r.name = default_name
        r.preset_key = r.preset_key or derive_preset_key(kind, vocab_size)
        r.kind = kind
        r.vocab_size = vocab_size
        r.clean = clean
        r.byte_fallback = byte_fallback
        r.split_digits = split_digits
        r.commercial_clean = comm_clean
        r.symbols = symbols
        r.pieces_of_id = pieces_of
        r.doc_count = len(admitted_ids)
        r.sample_bytes = sample_bytes
        r.prose_bpt = float(prose_bpt) if prose_bpt is not None else None
        r.code_bpt = float(code_bpt) if code_bpt is not None else None
        r.byte_fallback_rate = float(bf_rate) if bf_rate is not None else None
        r.storage_uri = f"tokenisers/{tid}"
        r.trainer_config = trainer_cfg
        r = s.merge(r)
        s.flush()

        if admitted_ids:
            have = {
                row.document_id
                for row in s.query(TokeniserDocument).filter_by(tokeniser_id=tid)
            }
            new_rows = []
            for bid in admitted_ids:
                if bid in have:
                    continue
                wing, col, src, dbytes, _comm, _clean_ok = doc_meta[bid]
                st_entry = stats.get(bid) if isinstance(stats.get(bid), dict) else {}
                new_rows.append(
                    TokeniserDocument(
                        tokeniser_id=tid,
                        document_id=bid,
                        bucket=str(st_entry.get("bucket") or col or wing or src or ""),
                        bytes_sampled=(
                            int(st_entry["bytes"])
                            if st_entry.get("bytes") is not None
                            else dbytes
                        ),
                        token_count=(
                            int(st_entry["tokens"])
                            if st_entry.get("tokens") is not None
                            else None
                        ),
                        byte_fallback_rate=(
                            float(st_entry["byte_fallback_rate"])
                            if st_entry.get("byte_fallback_rate") is not None
                            else (0.0 if kind == "byte-bpe" else None)
                        ),
                    )
                )
            if new_rows:
                s.add_all(new_rows)
