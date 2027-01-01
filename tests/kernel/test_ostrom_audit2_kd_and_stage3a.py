"""Tests for Ostrom Audit #2 Track 2 fixes (#3A, #3C, #5).

Covers:
  - Fix #3A: `build_teacher_control_token_map` & `OnlineHFTeacher` vectorized LUT remapping
             (zero `<|endoftext|>` injection on Dolma2 out-of-vocab control tokens).
  - Fix #3C: `chunk_tokens == 8192` in both `stage2_spec` and `stage3a_spec` passing `validate_specs`.
  - Fix #5:  `try_stream_pg_library_docs` real `pack_hargrave_library_dolma2` catalog/iterator wiring,
             decontamination filtering, and graceful offline fallback.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.kernel.spec import RunSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_audit2_t2_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockTK:
    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = dict(vocab)

    def token_to_id(self, text: str) -> int | None:
        return self._vocab.get(text)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


class _MockDolma2Tok:
    def __init__(self, vocab: dict[str, int], *, eos_id: int = 100257) -> None:
        self.tk = _MockTK(vocab)
        self.eos_id = eos_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self.tk._vocab:
            return [self.tk._vocab[text]]
        # Multi-token fallback for regular strings
        return [10 + (ord(ch) % 20) for ch in text]


# ---------------------------------------------------------------------------
# Fix #3A: Semantic Dolma2 control-token map & OnlineHFTeacher LUT remap
# ---------------------------------------------------------------------------


def test_fix3a_build_teacher_control_token_map_dolma2() -> None:
    torch = pytest.importorskip("torch")
    del torch
    from nothingup.kernel.distill import build_teacher_control_token_map

    t_vocab = 100278
    eos_id = 100257
    im_start = 100264
    im_end = 100265
    nl_id = 198
    pad_id = 100277

    vocab = {
        "<|endoftext|>": eos_id,
        "<|im_start|>": im_start,
        "<|im_end|>": im_end,
        "<|pad|>": pad_id,
        "\n": nl_id,
        "<bos>": 100278,
        "<question>": 100279,
        "</question>": 100280,
        "<answer>": 100281,
        "</answer>": 100282,
        "<think>": 100283,
        "</think>": 100284,
        "<tool_call>": 100285,
        "</tool_call>": 100286,
        "<tool_response>": 100287,
        "</tool_response>": 100288,
        "<tools>": 100289,
        "</tools>": 100290,
        "<end>": 100291,
        "<rate>": 100292,
        "<G>": 100293,
        "<RC>": 100294,
        "<pad_extra_0>": 100350,
        "<pad_extra_1>": 100351,
    }
    tok = _MockDolma2Tok(vocab, eos_id=eos_id)
    cmap = build_teacher_control_token_map(tok, t_vocab)

    # Every mapped target must be strictly < teacher_vocab and NEVER eos_id.
    assert cmap
    assert all(src >= t_vocab for src in cmap)
    assert all(0 <= dst < t_vocab and dst != eos_id for dst in cmap.values())

    # Exact semantic mappings
    for s in ("<question>", "<answer>", "<tools>", "<bos>"):
        assert cmap[vocab[s]] == im_start
    for s in ("</question>", "</answer>", "</tools>", "<end>"):
        assert cmap[vocab[s]] == im_end
    for s in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"):
        assert cmap[vocab[s]] == nl_id
    for s in ("<rate>", "<G>", "<RC>", "<pad_extra_0>", "<pad_extra_1>"):
        assert cmap[vocab[s]] == pad_id


def test_fix3a_build_teacher_control_token_map_fallbacks_never_eos() -> None:
    torch = pytest.importorskip("torch")
    del torch
    from nothingup.kernel.distill import build_teacher_control_token_map

    # Encode-only tokenizer (no `.tk` attribute), no <|im_start|>/<|im_end|>/<|pad|>, only "\n"
    class _EncodeOnlyTok:
        eos_id = 0

        def encode(self, text: str) -> list[int]:
            table = {
                "\n": [5],
                "<question>": [100],
                "</question>": [101],
                "<answer>": [102],
                "</answer>": [103],
                "<think>": [104],
                "</think>": [105],
            }
            return table.get(text, [1, 2])

    cmap = build_teacher_control_token_map(_EncodeOnlyTok(), 64)
    assert cmap == {100: 5, 101: 5, 102: 5, 103: 5, 104: 5, 105: 5}
    assert 0 not in cmap.values()

    # Even if "\n" is also missing and eos_id == 0, fallback must be 1 (never eos_id == 0)
    class _NoNlTok:
        eos_id = 0

        def encode(self, text: str) -> list[int]:
            return {"<question>": [100], "</question>": [101]}.get(text, [1, 2])

    cmap2 = build_teacher_control_token_map(_NoNlTok(), 64)
    assert cmap2 == {100: 1, 101: 1}
    assert 0 not in cmap2.values()


def test_fix3a_online_hf_teacher_preserves_conditioning_no_eos_injection() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel import distill

    t_vocab = 64
    s_vocab = 80
    eos_id = 50
    im_start = 52
    im_end = 53
    nl_id = 54
    pad_id = 55

    vocab = {
        "<|endoftext|>": eos_id,
        "<|im_start|>": im_start,
        "<|im_end|>": im_end,
        "<|pad|>": pad_id,
        "\n": nl_id,
        "<question>": 64,
        "</question>": 65,
        "<answer>": 66,
        "</answer>": 67,
        "<think>": 68,
        "</think>": 69,
    }
    tok = _MockDolma2Tok(vocab, eos_id=eos_id)

    class _CapturingMockTeacher(torch.nn.Module):
        def __init__(self, v: int, d: int = 16) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=v)
            self.emb = torch.nn.Embedding(v, d)
            self.head = torch.nn.Linear(d, v, bias=False)
            self.seen_inputs: list[torch.Tensor] = []

        def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None):
            del position_ids
            assert int(input_ids.min().item()) >= 0
            assert int(input_ids.max().item()) < self.config.vocab_size
            self.seen_inputs.append(input_ids.detach().clone())
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    torch.manual_seed(7)
    mock = _CapturingMockTeacher(t_vocab)
    teacher = distill.OnlineHFTeacher(
        mock,
        device=torch.device("cpu"),
        k=8,
        dtype="fp32",
        eos_id=eos_id,
        student_vocab=s_vocab,
        student_tokenizer=tok,
    )
    assert teacher._oov_fallback_id == pad_id
    assert teacher._id_remap_lut is not None

    # <question> Q </question> <answer> <think> T </think> A </answer> [unmapped OOV 75] [neg -1] [huge 999]
    seq = torch.tensor(
        [[64, 11, 65, 66, 68, 12, 69, 13, 67, 75, -1, 999]],
        dtype=torch.long,
    )
    y = torch.tensor(
        [[11, 65, 66, 68, 12, 69, 13, 67, 14, 15, -100, 16]],
        dtype=torch.long,
    )
    ids_tk, lp_tk = teacher.topk_for_batch(seq)
    assert ids_tk.shape == (1, seq.shape[1], 8)
    assert lp_tk.shape == (1, seq.shape[1], 8)
    assert torch.all(torch.isfinite(lp_tk))

    assert len(mock.seen_inputs) == 1
    expected_remapped = torch.tensor(
        [[im_start, 11, im_end, im_start, nl_id, 12, nl_id, 13, im_end, pad_id, pad_id, pad_id]],
        dtype=torch.long,
    )
    assert torch.equal(mock.seen_inputs[0], expected_remapped)
    # Strictly ZERO eos_id anywhere inside the sequence!
    assert int((mock.seen_inputs[0] == eos_id).sum().item()) == 0

    # valid_teacher_token_mask continues to mask positions where student x or y >= teacher_vocab
    kl_mask = distill.valid_teacher_token_mask(seq, y, max_teacher_vocab=t_vocab)
    assert kl_mask is not None
    assert kl_mask.shape == seq.shape
    # Position 1 (x=11, y=65 OOV) -> 0; position 7 (x=13, y=67 OOV) -> 0; position 0 (x=64 OOV) -> 0
    assert float(kl_mask[0, 0].item()) == 0.0
    assert float(kl_mask[0, 1].item()) == 0.0
    assert float(kl_mask[0, 7].item()) == 0.0


# ---------------------------------------------------------------------------
# Fix #3C: chunk_tokens == 8192 in stage2_spec and stage3a_spec
# ---------------------------------------------------------------------------


def test_fix3c_flagship_specs_set_chunk_tokens_8192() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    for winner, label in (("phaseb-synthesis", "synthesis"), ("phaseb-logos", "logos")):
        bundle = pb.build_flagship_cooldown_specs(winner=winner)
        s2 = bundle["runs"][f"stage2-{label}-8k-kd"]
        s3a = bundle["runs"][f"stage3a-{label}-kd-whisper"]

        assert s2["optim"]["distill_online"]["chunk_tokens"] == 8192
        assert s3a["optim"]["distill_online"]["chunk_tokens"] == 8192

        RunSpec.from_dict(s2).check_backend("torch")
        RunSpec.from_dict(s3a).check_backend("torch")

        rep = pb.validate_specs(bundle["runs"], smoke=False)
        assert rep["ok"], rep["errors"]


# ---------------------------------------------------------------------------
# Fix #5: Real az://library-private Parquet streaming in Stage 3A packer
# ---------------------------------------------------------------------------


def test_fix5_try_stream_pg_library_docs_mocked_and_offline(monkeypatch) -> None:
    s3a = _load_script("build_hargrave_stage3a_megashard")
    s3 = s3a._get_s3_module()
    forbidden_codename = next(iter(s3.HELD_OUT_EVAL_CODENAMES))

    clean_doc = "def verify_sha256(data: bytes, expected: str) -> bool:\n    import hashlib\n    return hashlib.sha256(data).hexdigest() == expected\n"
    short_doc = "too short"
    contaminated_doc = f"This document leaks {forbidden_codename} " + ("x" * 120)
    clean_doc_2 = "function normalizeHeader(name) { return String(name || '').trim().toLowerCase(); } // commercial clean code sample"

    seen_calls: list[tuple[str, list[dict]]] = []

    def _fake_catalog(source_ids):
        assert "stack-edu-javascript" in source_ids
        return (
            {"stack-edu-javascript": "apache-2.0", "sec-nvd-cve-pd": "public-domain-us-gov"},
            {
                "stack-edu-javascript": [{"key": "v1/stack-edu-javascript/part-0.parquet", "file_bytes": 4096}],
                "sec-nvd-cve-pd": [],
            },
        )

    def _fake_iter_docs(store, source, parts, cursor, *, min_chars=80, max_epochs=1, batch_texts=200):
        del store, min_chars, max_epochs, batch_texts
        seen_calls.append((source, parts))
        cursor["part_idx"] = 1
        yield [clean_doc, short_doc, contaminated_doc, clean_doc_2]

    docs, used = s3a.try_stream_pg_library_docs(
        sources=("stack-edu-javascript", "sec-nvd-cve-pd"),
        max_docs_per_source=10,
        _catalog_fn=_fake_catalog,
        _iter_docs_fn=_fake_iter_docs,
        _store=object(),
    )
    assert used == ["stack-edu-javascript"]
    assert docs == {"stack-edu-javascript": [clean_doc.strip(), clean_doc_2.strip()]}
    assert len(seen_calls) == 1 and seen_calls[0][0] == "stack-edu-javascript"

    # Also verify live default path wires packer._fetch_pg_source_catalog + _iter_source_documents
    fake_packer = SimpleNamespace(
        LIBRARY_PRIVATE_URI="az://library-private",
        _fetch_pg_source_catalog=_fake_catalog,
        _iter_source_documents=_fake_iter_docs,
        validate_source_commercial=lambda sid, lid: (lid in ("apache-2.0", "public-domain-us-gov"), "ok"),
    )
    monkeypatch.setattr(s3a, "_get_packer_module", lambda: fake_packer)
    from nothingup.kernel import object_store
    from nothingup.viable import cloud_env

    monkeypatch.setattr(cloud_env, "ensure_pg_env", lambda required=False: None)
    monkeypatch.setattr(cloud_env, "ensure_library_private_env", lambda required=False: None)
    monkeypatch.setattr(object_store, "open_store", lambda uri: object() if uri == "az://library-private" else None)

    docs_live, used_live = s3a.try_stream_pg_library_docs(
        sources=("stack-edu-javascript", "sec-nvd-cve-pd"),
        max_docs_per_source=1,
    )
    assert used_live == ["stack-edu-javascript"]
    assert docs_live == {"stack-edu-javascript": [clean_doc.strip()]}

    # Graceful offline fallback when object store / credentials are unavailable
    monkeypatch.setattr(object_store, "open_store", lambda _uri: None)
    docs_off, used_off = s3a.try_stream_pg_library_docs(sources=("stack-edu-javascript",))
    assert docs_off == {} and used_off == []
