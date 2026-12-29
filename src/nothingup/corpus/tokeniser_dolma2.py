"""AI2 `dolma2` (100,278 -> 100,352 padded) tokenizer wrapper for OLMo-3 / OLMo-3.1 logit distillation.

Preserves base token IDs `0..100,277` bit-for-bit identical to every Apache-2.0 AI2 OLMo 3 / OLMo 3.1
checkpoint (`7B Base`, `32B Base`, `32B Instruct`, `32B Think`) while appending Nothing Up special marks
and `<pad_extra_i>` fillers into slots `100,278..100,351` for clean 128-multiple Tensor Core / FP8 alignment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Tokenizer

from nothingup.corpus.tokeniser_bpe import DEFAULT_SPECIALS, BPETokeniser, load_byte_bpe

DOLMA2_BASE_VOCAB = 100_278
DOLMA2_TARGET_VOCAB = 100_352
DOLMA2_DEFAULT_REPO = "allenai/Olmo-3-1125-32B"
DOLMA2_EOS_TOKEN = "<|endoftext|>"
DOLMA2_EOS_ID_EXPECTED = 100_257

# Canonical Nothing Up marks appended strictly after the base OLMo-3 vocabulary (deduplicated at build time).
NOTHINGUP_DOLMA2_SPECIALS: tuple[str, ...] = tuple(dict.fromkeys(DEFAULT_SPECIALS))

_PARITY_PROBES: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "Harbour tide at 06:30 AEST: 1.42 metres, barometer 1013.2 hPa.",
    "def blend(a: float, b: float) -> float:\n    return 0.5 * (a + b)\n",
    '{"name": "internet.search", "arguments": {"query": "OLMo 3 dolma2"}}',
    "1234567890 + 9876543210 = 11111111100",
)


def _resolve_special_id(tk: Tokenizer, candidates: tuple[str, ...]) -> tuple[str | None, int | None]:
    for cand in candidates:
        tid = tk.token_to_id(cand)
        if tid is not None:
            return cand, int(tid)
    return None, None


def build_dolma2_tokeniser(
    source_tokenizer_json: Path,
    out_dir: Path,
    *,
    target_vocab: int = DOLMA2_TARGET_VOCAB,
    special_tokens: tuple[str, ...] = NOTHINGUP_DOLMA2_SPECIALS,
    source_repo: str | None = None,
    clean: str = "raw",
) -> BPETokeniser:
    """Build a 128-aligned padded `dolma2` BPETokeniser preserving all source token IDs bit-for-bit."""
    source_tokenizer_json = Path(source_tokenizer_json)
    out_dir = Path(out_dir)
    if not source_tokenizer_json.exists():
        raise FileNotFoundError(f"source tokenizer.json not found: {source_tokenizer_json}")

    tk = Tokenizer.from_file(str(source_tokenizer_json))
    base_vocab = int(tk.get_vocab_size())
    target_vocab = int(target_vocab)
    if base_vocab > target_vocab:
        raise ValueError(f"source vocab ({base_vocab}) exceeds target_vocab ({target_vocab})")

    existing_vocab = tk.get_vocab()
    # Record native OLMo-3 EOS before adding Nothing Up tokens so `<|endoftext|>` stays canonical.
    eos_tok, eos_id = _resolve_special_id(tk, (DOLMA2_EOS_TOKEN, "<eos>", "</s>"))

    added_specials: list[str] = []
    for tok_str in dict.fromkeys(special_tokens):
        if tok_str in existing_vocab:
            continue
        if int(tk.get_vocab_size()) >= target_vocab:
            raise ValueError(
                f"insufficient padding slots to add special token {tok_str!r} "
                f"(base={base_vocab}, target={target_vocab}, added={len(added_specials)})"
            )
        added_specials.append(tok_str)

    if added_specials:
        tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in added_specials])

    # Fill remaining slots up to exact `target_vocab` with unique `<pad_extra_i>` tokens.
    existing_vocab = tk.get_vocab()
    pad_tokens: list[str] = []
    pad_idx = 0
    while int(tk.get_vocab_size()) < target_vocab:
        cand = f"<pad_extra_{pad_idx}>"
        pad_idx += 1
        if cand in existing_vocab:
            continue
        pad_tokens.append(cand)
        existing_vocab[cand] = -1  # reserve in local set
        if int(tk.get_vocab_size()) + len(pad_tokens) >= target_vocab:
            break

    if pad_tokens:
        tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in pad_tokens])

    final_vocab = int(tk.get_vocab_size())
    if final_vocab != target_vocab:
        raise RuntimeError(f"expected padded vocab size {target_vocab}, got {final_vocab}")

    if eos_tok is None or eos_id is None:
        eos_tok, eos_id = _resolve_special_id(tk, (DOLMA2_EOS_TOKEN, "<eos>", "</s>"))
    bos_tok, bos_id = _resolve_special_id(tk, ("<bos>", "<|begin_of_text|>", "<s>"))
    unk_tok, unk_id = _resolve_special_id(tk, ("<unk>", "<|unk|>"))

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_file = out_dir / "tokenizer.json"
    tk.save(str(tok_file))
    tid = hashlib.sha1(tok_file.read_bytes()).hexdigest()

    all_specials = list(
        dict.fromkeys(
            [
                *([eos_tok] if eos_tok else []),
                *([bos_tok] if bos_tok else []),
                *([unk_tok] if unk_tok else []),
                *[s for s in special_tokens if tk.token_to_id(s) is not None],
                *pad_tokens,
            ]
        )
    )
    meta: dict[str, Any] = {
        "kind": "dolma2",
        "id": tid,
        "vocab": final_vocab,
        "vocab_size": final_vocab,
        "base_vocab": base_vocab,
        "requested_vocab": target_vocab,
        "padded_slots": final_vocab - base_vocab,
        "added_specials": added_specials,
        "pad_extra_count": len(pad_tokens),
        "byte_fallback": True,
        "split_digits": False,
        "clean": clean,
        "licence": "Apache-2.0",
        "source_repo": source_repo or DOLMA2_DEFAULT_REPO,
        "eos_token": eos_tok,
        "eos_id": eos_id,
        "bos_token": bos_tok,
        "bos_id": bos_id if bos_id is not None else eos_id,
        "unk_token": unk_tok,
        "unk_id": unk_id if unk_id is not None else eos_id,
        "symbols": [s for s in all_specials if s != "<unk>"],
        "special_tokens": all_specials,
    }
    (out_dir / "settings.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return BPETokeniser(id=tid, dir=out_dir, tk=tk)


def fetch_and_build_dolma2_tokeniser(
    out_dir: Path,
    *,
    repo_id: str = DOLMA2_DEFAULT_REPO,
    target_vocab: int = DOLMA2_TARGET_VOCAB,
) -> BPETokeniser:
    """Download Apache-2.0 `tokenizer.json` from Hugging Face Hub and build the padded `dolma2` wrapper."""
    from huggingface_hub import hf_hub_download

    downloaded = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json"))
    return build_dolma2_tokeniser(
        downloaded,
        out_dir,
        target_vocab=target_vocab,
        source_repo=repo_id,
    )


def load_dolma2_tokeniser(tok_dir: Path) -> BPETokeniser:
    """Load a padded `dolma2` BPETokeniser from `tok_dir` (same interface as `load_byte_bpe`)."""
    return load_byte_bpe(Path(tok_dir))


def verify_olmo3_id_parity(tok: BPETokeniser, ref_tokenizer_json: Path) -> dict[str, Any]:
    """Verify bit-for-bit token ID parity over `0..ref_vocab-1` and encoding equivalence on probe strings."""
    ref_tokenizer_json = Path(ref_tokenizer_json)
    ref = Tokenizer.from_file(str(ref_tokenizer_json))
    ref_vocab = int(ref.get_vocab_size())
    student_vocab = int(tok.vocab_size)

    mismatches: list[dict[str, Any]] = []
    if student_vocab < ref_vocab:
        mismatches.append({"error": "student_vocab_smaller_than_ref", "student_vocab": student_vocab, "ref_vocab": ref_vocab})
    else:
        for i in range(ref_vocab):
            a = tok.tk.id_to_token(i)
            b = ref.id_to_token(i)
            if a != b:
                mismatches.append({"id": i, "student": a, "ref": b})
                if len(mismatches) >= 20:
                    break

    probe_mismatches: list[dict[str, Any]] = []
    for text in _PARITY_PROBES:
        s_ids = tok.encode(text)
        r_ids = list(ref.encode_batch_fast([text], add_special_tokens=False)[0].ids)
        if s_ids != r_ids:
            probe_mismatches.append({"text": text[:60], "student_ids": s_ids[:16], "ref_ids": r_ids[:16]})

    return {
        "ok": len(mismatches) == 0 and len(probe_mismatches) == 0,
        "ref_vocab": ref_vocab,
        "student_vocab": student_vocab,
        "padded_slots": student_vocab - ref_vocab,
        "mismatches": mismatches,
        "probe_mismatches": probe_mismatches,
        "eos_id": tok.eos_id,
        "eos_token": tok.id_to_piece(tok.eos_id),
    }
