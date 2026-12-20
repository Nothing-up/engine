"""Unit tests for cloud megashard wing mixing via `data.mix` (Charter v6 Stages 3 & 4)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import nothingup.corpus  # noqa: F401 - register kernel hooks
import nothingup.eval  # noqa: F401
import nothingup.viable  # noqa: F401
from nothingup.eval import heldout_leak
from nothingup.kernel import object_store, paths, protocols
from nothingup.kernel import train_mlx as train
from nothingup.viable import charter_arms
from nothingup.viable import charter_catalogue as seed
from nothingup.viable.charter_render import Catalogue
from nothingup.viable.s1_operations import cargo, charter_quote, store_preflight


class _FakeWingStore:
    """In-memory object store per cloud wing URI that records every download."""

    def __init__(self, uri: str, files: dict[str, bytes]):
        self.uri = uri
        self._files = dict(files)
        self.downloaded: list[str] = []
        self.synced: list[str] = []

    def exists(self, key: str) -> bool:
        return key.lstrip("/") in self._files

    def download_file(self, key: str, dst: Path) -> None:
        k = key.lstrip("/")
        if k not in self._files:
            raise FileNotFoundError(f"missing {self.uri}/{k}")
        self.downloaded.append(k)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(self._files[k])

    def sync_down(self, prefix: str, local_dir: Path) -> None:
        self.synced.append(prefix)
        raise AssertionError("sync_down must not be called in manifest-only mode")


def _patch_tok_bpe_hook(monkeypatch, tok_id: str = "tok-v6-100m", vocab_size: int = 32768) -> None:
    orig_require_hook = protocols.require_hook
    fake = SimpleNamespace(
        load_byte_bpe=lambda tok_dir: SimpleNamespace(
            id=tok_id, vocab_size=vocab_size, eos_id=0, tok_dir=Path(tok_dir)
        )
    )
    monkeypatch.setattr(
        protocols,
        "require_hook",
        lambda name: (lambda: fake) if name == "tokeniser_bpe_mod" else orig_require_hook(name),
    )


def _manifest_bytes(
    *,
    tokens: int,
    shards: int = 2,
    books: list[str] | None = None,
    tok_id: str = "tok-v6-100m",
    dtype: str = "uint16",
) -> bytes:
    per_shard = tokens // shards
    payload = {
        "dtype": dtype,
        "tokeniser_id": tok_id,
        "total_tokens": tokens,
        "shards": [{"name": f"shard-{i:05d}.bin", "tokens": per_shard} for i in range(shards)],
        "books": [{"book_id": b} for b in (books or [])],
    }
    return json.dumps(payload).encode("utf-8")


def _stage_mix_spec(mix, *, steps: int | None = None, tok_cfg: dict | None = None) -> dict:
    data: dict = {"mix": mix, "passes": 1}
    if steps is not None:
        data["steps"] = steps
    return {
        "name": "100m@c6-s3-mix-test",
        "seed": 42,
        "model": {"backend": "torch", "preset": "100m", "context": 2048, "positions": "rope"},
        "optim": {"name": "adamw", "lr": 1e-4, "batch_tokens": 8192},
        "tokeniser": tok_cfg or {"kind": "byte-bpe", "id": "tok-v6-100m"},
        "data": data,
        "eval": {"sets": [], "evaluators": []},
    }


def test_prepare_local_data_mix_dict_without_recipe(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    w1 = tmp_path / "wings" / "english"
    w2 = tmp_path / "wings" / "code"
    w1.mkdir(parents=True)
    w2.mkdir(parents=True)
    (w1 / "manifest.json").write_bytes(_manifest_bytes(tokens=20_000, shards=1, books=["book_a"]))
    (w2 / "manifest.json").write_bytes(_manifest_bytes(tokens=30_000, shards=2, books=["book_b", "book_a"]))
    (w2 / "tokenizer").mkdir()
    (w2 / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

    _patch_tok_bpe_hook(monkeypatch)
    monkeypatch.setattr(train, "_corpus_to_claim", lambda log, book_ids, rid, **kw: {"books": len(book_ids)})

    logs: list[str] = []
    spec = _stage_mix_spec({str(w1): 0.6, str(w2): 0.4})
    prep = train.prepare(spec, resolver=lambda p: ([], []), log=logs.append)

    assert prep.recipe == ["book_a", "book_b"]
    assert prep.tokeniser.id == "tok-v6-100m"
    assert prep.tokeniser.tok_dir == w2 / "tokenizer"
    assert any("2 wing(s)" in line and "3 shard(s)" in line and "50,000 tokens" in line for line in logs)


def test_prepare_cloud_data_mix_dict_manifest_only(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.setenv("NOTHINGUP_MEGASHARD_MANIFEST_ONLY", "1")
    u1 = "az://thorp-shards/megashards/stage3-en"
    u2 = "az://thorp-shards/megashards/stage3-tools"
    stores = {
        u1: _FakeWingStore(
            u1,
            {
                "manifest.json": _manifest_bytes(tokens=40_000, shards=2, books=["en_1"]),
                "tokenizer/tokenizer.json": b"{}",
                "tokenizer/settings.json": b"{}",
                "shard-00000.bin": b"\x00" * 1024,
            },
        ),
        u2: _FakeWingStore(
            u2,
            {
                "manifest.json": _manifest_bytes(tokens=60_000, shards=3, books=["tool_1"]),
                "shard-00000.bin": b"\x00" * 1024,
            },
        ),
    }
    monkeypatch.setattr(object_store, "open_store", lambda uri=None: stores[uri])
    _patch_tok_bpe_hook(monkeypatch)
    monkeypatch.setattr(train, "_corpus_to_claim", lambda log, book_ids, rid, **kw: {"books": len(book_ids)})

    logs: list[str] = []
    spec = _stage_mix_spec({u1: 0.7, u2: 0.3})
    prep = train.prepare(spec, resolver=lambda p: ([], []), log=logs.append)

    assert prep.recipe == ["en_1", "tool_1"]
    assert prep.tokeniser.id == "tok-v6-100m"
    assert prep.tokeniser.tok_dir == paths.data_dir() / "megashards" / "stage3-en" / "tokenizer"
    assert stores[u1].downloaded == ["manifest.json", "tokenizer/tokenizer.json", "tokenizer/settings.json"]
    assert stores[u2].downloaded == ["manifest.json"]
    assert all("shard-" not in k for st in stores.values() for k in st.downloaded)
    assert any("2 wing(s)" in line and "5 shard(s)" in line and "100,000 tokens" in line for line in logs)


def test_prepare_cloud_data_mix_list_manifest_only(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    u1 = "az://thorp-shards/megashards/stage4-chat"
    u2 = "az://thorp-shards/megashards/stage4-mcp"
    stores = {
        u1: _FakeWingStore(u1, {"manifest.json": _manifest_bytes(tokens=16_384, shards=1, books=["chat_1"])}),
        u2: _FakeWingStore(u2, {"manifest.json": _manifest_bytes(tokens=16_384, shards=1, books=["mcp_1"])}),
    }
    tok_dir = paths.data_dir() / "tokenisers" / "tok-v6-100m"
    tok_dir.mkdir(parents=True)
    monkeypatch.setattr(object_store, "open_store", lambda uri=None: stores[uri])
    _patch_tok_bpe_hook(monkeypatch)
    monkeypatch.setattr(train, "_corpus_to_claim", lambda log, book_ids, rid, **kw: {"books": len(book_ids)})

    spec = _stage_mix_spec(
        [
            {"name": "chat", "megashards": u1, "weight": 0.5},
            {"name": "mcp", "megashards": u2, "weight": 0.5},
        ]
    )
    prep = train.prepare(spec, resolver=lambda p: ([], []))

    assert prep.recipe == ["chat_1", "mcp_1"]
    assert prep.tokeniser.tok_dir == tok_dir
    assert stores[u1].downloaded == ["manifest.json"]
    assert stores[u2].downloaded == ["manifest.json"]


def test_charter_quote_plan_and_quote_with_cloud_data_mix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.delenv("NOTHINGUP_MEGASHARD_MANIFEST_ONLY", raising=False)
    u1 = "az://thorp-shards/megashards/s3-wing-a"
    u2 = "az://thorp-shards/megashards/s3-wing-b"
    stores = {
        u1: _FakeWingStore(
            u1,
            {
                "manifest.json": _manifest_bytes(tokens=40_980, shards=1, books=["a1"]),
                "tokenizer/tokenizer.json": b"{}",
            },
        ),
        u2: _FakeWingStore(
            u2,
            {
                "manifest.json": _manifest_bytes(tokens=40_980, shards=1, books=["b1"]),
            },
        ),
    }
    monkeypatch.setattr(object_store, "open_store", lambda uri=None: stores[uri])
    _patch_tok_bpe_hook(monkeypatch)
    monkeypatch.setattr(train, "_corpus_to_claim", lambda log, book_ids, rid, **kw: {"books": len(book_ids)})

    from nothingup.viable.s1_operations import ckpt_home

    monkeypatch.setattr(ckpt_home, "home_step", lambda rid: 0)
    monkeypatch.setattr(
        charter_quote.s5,
        "terms",
        lambda: {
            "disk_gb": 120,
            "megashard_disk_gb": 40,
            "gpus": {"RTX 4090": 0.4},
            "min_reliability": 0.9,
            "min_inet_down_mbps": 100,
            "min_inet_up_mbps": 50,
            "min_cuda": 12.0,
        },
    )
    monkeypatch.setattr(charter_quote, "avoided_now", lambda: frozenset())
    monkeypatch.setattr(charter_quote, "_priced", lambda *a, **k: [{"gpu": "RTX 4090", "disk_gb": 40, "breaks": []}])

    # Stage 3 style dict mix (no data.megashards, no data.recipe)
    spec_s3 = _stage_mix_spec({u1: 0.75, u2: 0.25})
    spec_path = tmp_path / "stage3.json"
    spec_path.write_text(json.dumps(spec_s3), encoding="utf-8")

    seen_mo: list[str | None] = []
    orig_prepare = train.prepare

    def _spy_prepare(*args, **kwargs):
        seen_mo.append(os.environ.get("NOTHINGUP_MEGASHARD_MANIFEST_ONLY"))
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(train, "prepare", _spy_prepare)
    q = charter_quote.quote(str(spec_path), vast=charter_quote._Ceilings(), resolver=None, log=lambda *_: None)

    assert seen_mo == ["1"]
    assert "NOTHINGUP_MEGASHARD_MANIFEST_ONLY" not in os.environ
    # 40_980 // 2049 = 20 windows per wing -> 40 windows / 4 batch_rows = 10 steps
    assert q["plan"]["total_steps"] == 10
    assert q["plan"]["tokens_per_step"] == 8192
    assert q["plan"]["tokens_left"] == 81_920
    assert charter_quote.effective_disk_gb({"disk_gb": 120, "megashard_disk_gb": 40}, spec_s3) == 40

    # Stage 4 style list mix with explicit data.steps
    spec_s4 = _stage_mix_spec(
        [
            {"name": "wing_a", "megashards": u1, "weight": 0.6},
            {"name": "wing_b", "megashards": u2, "weight": 0.4},
        ],
        steps=25,
    )
    p4 = charter_quote.plan(spec_s4, q["prep"])
    assert p4["total_steps"] == 25
    assert p4["tokens_left"] == 25 * 8192
    assert cargo.uses_cloud_megashards_only(spec_s4) is True
    assert charter_quote.effective_disk_gb({"disk_gb": 120, "megashard_disk_gb": 40}, spec_s4) == 40


def test_cargo_preflight_and_heldout_leak_for_data_mix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.delenv("NOTHINGUP_OBJECT_STORE", raising=False)
    monkeypatch.delenv("NOTHINGUP_SHARD_STORE", raising=False)

    u1 = "az://thorp-shards/megashards/w1"
    u2 = "az://thorp-shards/megashards/w2"
    spec_dict = _stage_mix_spec({u1: 0.7, u2: 0.3})
    assert cargo.stage_megashard_packs(spec_dict) == [u1, u2]
    assert cargo.uses_cloud_megashards_only(spec_dict) is True
    assert store_preflight._iter_data_cloud_uris(spec_dict) == [u1, u2]

    spec_list = _stage_mix_spec(
        [
            {"name": "w1", "megashards_prefix": u1, "weight": 0.5},
            {"name": "w2", "megashards": u2, "weight": 0.5},
        ]
    )
    assert cargo.stage_megashard_packs(spec_list) == [u1, u2]
    assert cargo.uses_cloud_megashards_only(spec_list) is True

    # heldout_leak reads book IDs from list-form data.mix manifests
    local_w = tmp_path / "local_wing"
    local_w.mkdir()
    (local_w / "manifest.json").write_bytes(_manifest_bytes(tokens=1000, shards=1, books=["pg100", "pg200"]))
    spec_local = _stage_mix_spec([{"name": "local", "megashards": str(local_w), "weight": 1.0}])
    assert heldout_leak.megashard_book_ids(spec_local) == ["pg100", "pg200"]


def test_charter_arms_delta_problems_allows_data_mix_dict_and_legacy_values() -> None:
    cat = Catalogue(params={p["key"]: p for p in seed.PARAMS}, components={})
    assert cat.params["data.mix"]["kind"] == "json"
    assert cat.params["data.mix"]["allowed"] is None
    for val in (
        False,
        True,
        "rows",
        {"az://thorp-shards/megashards/w1": 0.7, "az://thorp-shards/megashards/w2": 0.3},
        [{"name": "w1", "megashards": "az://thorp-shards/megashards/w1", "weight": 1.0}],
    ):
        assert charter_arms._delta_problems(cat, {"data.mix": val}) == []


def test_megashard_corpus_to_claim_never_calls_full_register_verify(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.delenv("NOTHINGUP_PAPERS", raising=False)

    orig_require_hook = protocols.require_hook
    calls: list[str] = []

    def _boom(name: str):
        calls.append(name)
        raise AssertionError(f"must not call corpus_digest.{name} for unmatched megashard pack")

    fake_cd = SimpleNamespace(
        for_book_ids=lambda book_ids, run_id=None: (calls.append("for_book_ids"), None)[1],
        latest=lambda: _boom("latest"),
        verify=lambda vid=None: _boom("verify"),
        read_register=lambda: _boom("read_register"),
    )
    fake_tok = SimpleNamespace(
        load_byte_bpe=lambda tok_dir: SimpleNamespace(
            id="tok-v6-100m", vocab_size=32768, eos_id=0, tok_dir=Path(tok_dir)
        )
    )
    monkeypatch.setattr(
        protocols,
        "require_hook",
        lambda name: (
            (lambda: fake_cd)
            if name == "corpus_digest_mod"
            else ((lambda: fake_tok) if name == "tokeniser_bpe_mod" else orig_require_hook(name))
        ),
    )

    u1 = "az://thorp-shards/megashards/mcp-100m-stage4a-sft-300m-v1"
    u2 = "az://thorp-shards/megashards/mcp-100m-stage4a-sft-300m-v2"
    m1 = {"dtype": "uint16", "tokeniser_id": "tok-v6-100m", "total_tokens": 16_384, "sha256": "a" * 64,
          "shards": [{"name": "shard-00000.bin", "tokens": 16_384}], "books": [{"book_id": "sft:0"}]}
    m2 = {"dtype": "uint16", "tokeniser_id": "tok-v6-100m", "total_tokens": 16_384, "sha256": "b" * 64,
          "shards": [{"name": "shard-00000.bin", "tokens": 16_384}], "books": [{"book_id": "sft:1"}]}
    stores = {
        u1: _FakeWingStore(u1, {"manifest.json": json.dumps(m1).encode("utf-8"), "tokenizer/tokenizer.json": b"{}"}),
        u2: _FakeWingStore(u2, {"manifest.json": json.dumps(m2).encode("utf-8")}),
    }
    monkeypatch.setattr(object_store, "open_store", lambda uri=None: stores[uri])

    logs: list[str] = []
    prep = train.prepare(_stage_mix_spec({u1: 0.5, u2: 0.5}), resolver=lambda p: ([], []), log=logs.append)
    expected_sha = train._megashard_manifest_sha([u1, u2], [m1, m2])
    assert expected_sha == train._megashard_manifest_sha([u2, u1], [m2, m1])
    assert train._megashard_manifest_sha([u1], [m1]) == "a" * 64
    assert calls == ["for_book_ids"]
    assert prep.corpus == {
        "version": f"megashard:{expected_sha[:12]}",
        "digest": expected_sha,
        "rows": 2,
        "holes": 0,
        "scope": "megashard_manifest",
    }
    assert any("megashard manifest digest" in line for line in logs)

    # Verify charter_poll.passport_at_home uses stamp_run (not legacy stamp) for megashard_manifest scope
    from nothingup.corpus import corpus_digest
    from nothingup.viable import passport
    from nothingup.viable.s1_operations import charter_poll

    stamped: list[tuple] = []
    monkeypatch.setattr(corpus_digest, "stamp_run", lambda rid, sha, ver: stamped.append((rid, sha, ver)))
    monkeypatch.setattr(corpus_digest, "stamp", lambda *a, **k: _boom("stamp"))
    monkeypatch.setattr(passport, "emit", lambda rid, log=print: {"ok": True, "why": "emitted"})
    got = charter_poll.passport_at_home("r" * 40, prep, log=lambda *_: None)
    assert got["ok"] is True
    assert stamped == [("r" * 40, expected_sha, f"megashard:{expected_sha[:12]}")]


def test_corpus_digest_now_streams_pg_matching_summarise(monkeypatch) -> None:
    from contextlib import contextmanager

    from nothingup.corpus import corpus_digest, manifest

    sample_rows = [
        {"id": "a1", "sha256": "1" * 64, "source": "gutenberg", "nation": "AU", "rights": "pd", "bytes": 100},
        {"id": "b2", "sha256": "", "source": "hansard", "nation": "unprovenanced", "rights": "", "bytes": 250},
        {"id": "c3", "sha256": "3" * 64, "source": "wiki", "nation": "US", "rights": "cc-by-sa", "bytes": 50},
    ]
    seen_opts: list[dict | None] = []

    class _FakeSession:
        def execute(self, stmt, params=None, execution_options=None):
            seen_opts.append(execution_options)
            return [
                (r["id"], r["sha256"], r["source"], r["nation"], r["rights"], r["bytes"])
                for r in sample_rows
            ]

    class _FakeStore:
        @contextmanager
        def session(self):
            yield _FakeSession()

    orig_get_hook = protocols.get_hook
    monkeypatch.setattr(manifest, "_pg", lambda: True)
    monkeypatch.setattr(
        protocols,
        "get_hook",
        lambda name: (lambda: _FakeStore()) if name == "store_mod" else orig_get_hook(name),
    )

    streamed = corpus_digest.now()
    expected = corpus_digest.summarise(sample_rows)
    assert streamed == expected
    assert seen_opts == [{"stream_results": True, "yield_per": 5000}]
