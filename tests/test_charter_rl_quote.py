"""Unit tests for RLSpec (`rl:` block) fast paths in prepare(), plan(), quote(), and cargo."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import nothingup.corpus  # noqa: F401 - register hooks
import nothingup.eval  # noqa: F401
import nothingup.viable  # noqa: F401
from nothingup.kernel import object_store, protocols
from nothingup.kernel import train_mlx as train
from nothingup.viable.s1_operations import cargo, charter_quote


def _patch_tok_bpe(monkeypatch, tok_id: str = "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735", vocab: int = 32768) -> None:
    orig_require = protocols.require_hook
    fake_mod = SimpleNamespace(
        load_byte_bpe=lambda tok_dir: SimpleNamespace(
            id=tok_id, vocab_size=vocab, eos_id=2, tok_dir=Path(tok_dir)
        )
    )
    monkeypatch.setattr(
        protocols,
        "require_hook",
        lambda name: (lambda: fake_mod) if name == "tokeniser_bpe_mod" else orig_require(name),
    )


def _charter_v6_simpo_spec(*, tok_path: str | None = None) -> dict:
    tok_cfg: dict = {"kind": "byte-bpe", "id": "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735", "vocab": 32768}
    if tok_path:
        tok_cfg["path"] = tok_path
    return {
        "name": "100m@c6-s6-simpo-test",
        "seed": 46,
        "model": {"backend": "torch", "preset": "100m", "context": 2048, "positions": "rope"},
        "optim": {"name": "adamw", "lr": 5e-6, "batch_tokens": 16384},
        "tokeniser": tok_cfg,
        "data": {"clean": "unwrap-v2", "licence": "commercial"},
        "rl": {
            "mode": "simpo",
            "steps": 600,
            "prompts_path": "az://thorp/rl/stage4a5_simpo_v2_blended.jsonl",
            "prompts_sha256": "deadbeef" * 8,
            "prompts_per_step": 16,
            "max_sequence_tokens": 1024,
        },
        "eval": {"sets": [], "evaluators": []},
    }


def _charter_v6_grpo_spec(*, tok_path: str | None = None) -> dict:
    tok_cfg: dict = {"kind": "byte-bpe", "id": "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735", "vocab": 32768}
    if tok_path:
        tok_cfg["path"] = tok_path
    return {
        "name": "100m@c6-s7-grpo-test",
        "seed": 46,
        "model": {"backend": "torch", "preset": "100m", "context": 2048, "positions": "rope"},
        "optim": {"name": "adamw", "lr": 1e-6},
        "tokeniser": tok_cfg,
        "data": {"clean": "unwrap-v2", "licence": "commercial"},
        "rl": {
            "mode": "grpo",
            "steps": 400,
            "prompts_path": "az://thorp/rl/rlvr_100m_pack_13k_v2.jsonl",
            "prompts_sha256": "cafebabe" * 8,
            "prompts_per_step": 8,
            "max_sequence_tokens": 1536,
        },
        "eval": {"sets": [], "evaluators": []},
    }


@pytest.mark.parametrize("builder", [_charter_v6_simpo_spec, _charter_v6_grpo_spec])
def test_rl_spec_prepare_plan_cargo_and_disk(tmp_path: Path, monkeypatch, builder) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    _patch_tok_bpe(monkeypatch)

    spec = builder(tok_path=str(tok_dir))

    # cargo.uses_cloud_megashards_only recognizes cloud RL prompts_path
    assert cargo.uses_cloud_megashards_only(spec) is True

    # Local prompts_path should NOT be marked cloud-only
    local_spec = json.loads(json.dumps(spec))
    local_spec["rl"]["prompts_path"] = "/tmp/local_prompts.jsonl"
    assert cargo.uses_cloud_megashards_only(local_spec) is False

    # effective_disk_gb shrinks to megashard_disk_gb for cloud RL specs
    terms = {"disk_gb": 200, "megashard_disk_gb": 40}
    assert charter_quote.effective_disk_gb(terms, spec) == 40
    assert charter_quote.effective_disk_gb(terms, local_spec) == 200

    # train_mlx.prepare() succeeds without data.recipe / data.megashards / data.mix
    logs: list[str] = []
    prep = train.prepare(spec, resolver=lambda p: ([], []), log=logs.append)
    assert prep.recipe == ["rl_prompts"]
    assert prep.eval_sets == {}
    assert prep.tokeniser.tok_dir == tok_dir
    assert prep.corpus["scope"] == "rl_prompts"
    assert prep.corpus["digest"] == spec["rl"]["prompts_sha256"]
    assert prep.corpus["version"] == f"rl_prompts:{spec['rl']['prompts_sha256'][:12]}"

    # charter_quote.plan() computes steps & tokens_left without calling prep.books()
    monkeypatch.setattr(
        "nothingup.viable.s1_operations.ckpt_home.home_step",
        lambda rid: 50,
    )
    p = charter_quote.plan(spec, prep)
    assert p["total_steps"] == spec["rl"]["steps"]
    assert p["start"] == 50
    expected_tps = int(
        spec["optim"].get("batch_tokens")
        or (spec["rl"]["prompts_per_step"] * spec["rl"]["max_sequence_tokens"])
    )
    assert p["tokens_per_step"] == expected_tps
    assert p["tokens_left"] == (spec["rl"]["steps"] - 50) * expected_tps


def test_rl_spec_prepare_fetches_tokenizer_from_store_and_stages_empty_manifest(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    _patch_tok_bpe(monkeypatch)

    class _FakeTokStore:
        def exists(self, key: str) -> bool:
            return key in ("tokenisers/7bb89e5bf4d4c107e4de297e140df0d9f6d9e735/tokenizer.json", "tokenisers/7bb89e5bf4d4c107e4de297e140df0d9f6d9e735/settings.json")

        def download_file(self, key: str, dst: Path) -> None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(object_store, "open_shard_store", lambda: _FakeTokStore())

    spec = _charter_v6_simpo_spec(tok_path=None)
    prep = train.prepare(spec, resolver=lambda p: ([], []), log=lambda _msg: None)
    assert (prep.tokeniser.tok_dir / "tokenizer.json").is_file()

    # cargo.stage() exports empty manifest.sqlite for RL spec with no eval sets
    exported: list[bool] = []
    monkeypatch.setattr(
        "nothingup.viable.manifest_store.export_sqlite",
        lambda path, empty=False: (exported.append(bool(empty)), Path(path).write_bytes(b""))[1],
    )
    st_dir = cargo.stage("rl-test-run", spec=spec)
    assert (st_dir / "manifest.sqlite").exists()
    assert exported == [True]


def test_rl_spec_prepare_and_plan_do_not_require_torch(tmp_path: Path, monkeypatch) -> None:
    """Stateless CPU coordinator containers omit torch; RL quote/prepare/plan must never import torch."""
    import sys

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "nothingup.kernel.rl_runner", raising=False)

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    _patch_tok_bpe(monkeypatch)
    monkeypatch.setattr("nothingup.viable.s1_operations.ckpt_home.home_step", lambda rid: 0)

    spec = _charter_v6_simpo_spec(tok_path=str(tok_dir))
    prep = train.prepare(spec, resolver=lambda p: ([], []), log=lambda _m: None)
    p = charter_quote.plan(spec, prep)
    assert p["total_steps"] == 600
    assert "nothingup.kernel.rl_runner" not in sys.modules


def test_bid_beats_ondemand_requires_20pct_savings_for_long_or_multigpu() -> None:
    """Multi-card or >=4h voyages keep on-demand when bid is within 20% to avoid preemption drag."""
    od_4x = {"gpu": "RTX 5090", "cost": 28.0, "expected_cost": 28.0, "hours": 12.0, "offer_type": "on-demand"}
    bid_close = {"gpu": "RTX 5090", "cost": 23.0, "expected_cost": 23.0, "hours": 12.0, "offer_type": "bid"}  # 17.9% cheaper
    bid_cheap = {"gpu": "RTX 5090", "cost": 21.0, "expected_cost": 21.0, "hours": 12.0, "offer_type": "bid"}  # 25.0% cheaper

    assert charter_quote.bid_beats_ondemand(bid_close, od_4x, cards=4) is False
    assert charter_quote.bid_beats_ondemand(bid_cheap, od_4x, cards=4) is True
    assert charter_quote.bid_beats_ondemand(bid_close, od_4x, cards=1) is False  # 12h >= 4h
    # Short 1-card run (<4h) allows any cheaper bid
    od_short = {"gpu": "RTX 5090", "cost": 2.0, "expected_cost": 2.0, "hours": 2.5, "offer_type": "on-demand"}
    bid_short = {"gpu": "RTX 5090", "cost": 1.8, "expected_cost": 1.8, "hours": 2.5, "offer_type": "bid"}
    assert charter_quote.bid_beats_ondemand(bid_short, od_short, cards=1) is True
    # No on-demand fallback -> bid wins
    assert charter_quote.bid_beats_ondemand(bid_close, None, cards=4) is True
