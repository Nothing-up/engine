"""Contract and unit tests for the Sub-400M 8-round undercard runner, migration, and site config."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

from nothingup.viable import records

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parent
RUNNER_PATH = ENGINE_ROOT / "scripts" / "run_sub400m_undercard_rounds678.py"
MIGRATION_PATH = (
    ENGINE_ROOT / "migrations" / "versions" / "l2b3c4d5e6f7_undercard_mind_science_categories.py"
)
BOUT_SCORING_TS = REPO_ROOT / "nothingup-site" / "src" / "lib" / "boutScoring.ts"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    return _load_module("run_sub400m_undercard_rounds678", RUNNER_PATH)


def _parse_ts_undercard_rounds(ts_path: Path) -> list[tuple[str, list[str]]]:
    """Parse `UNDERCARD_ROUND_DEFS` round keys and `benchKeys` directly from `boutScoring.ts`."""
    text = ts_path.read_text(encoding="utf-8")
    m = re.search(
        r"export const UNDERCARD_ROUND_DEFS[^=]*=\s*\[(?P<body>.*?)\n\];",
        text,
        re.DOTALL,
    )
    assert m is not None, "Could not locate UNDERCARD_ROUND_DEFS in boutScoring.ts"
    body = m.group("body")
    rounds: list[tuple[str, list[str]]] = []
    for obj in re.finditer(r"\{(?P<obj>[^{}]*)\}", body, re.DOTALL):
        chunk = obj.group("obj")
        km = re.search(r"key:\s*'([^']+)'", chunk)
        bm = re.search(r"benchKeys:\s*\[([^\]]*)\]", chunk, re.DOTALL)
        assert km and bm, f"Malformed round object in boutScoring.ts: {chunk!r}"
        keys = re.findall(r"'([^']+)'", bm.group(1))
        rounds.append((km.group(1), keys))
    return rounds


def test_sub400_roster_has_21_unique_canonical_models(runner: ModuleType) -> None:
    roster = runner.SUB400_ROSTER
    assert len(roster) == 21
    variant_keys = [e.variant_key for e in roster]
    assert len(set(variant_keys)) == 21
    assert "nothing-up/ned-kelly-100m@c20:op70-soup" in variant_keys
    assert "outside:google/gemma-3-270m@tool-calling" in variant_keys
    assert "outside:tiiuae/Falcon-H1-Tiny-90M@tool-calling" in variant_keys
    assert "outside:state-spaces/mamba-130m-hf@base" in variant_keys
    assert "outside:state-spaces/mamba-370m-hf@base" in variant_keys

    extra_keys = [e.variant_key for e in runner.EXTRA_VARIANTS]
    assert len(set(extra_keys)) == len(extra_keys)
    assert set(variant_keys).isdisjoint(extra_keys)


def test_new_benchmarks_match_site_undercard_defs_1to1(runner: ModuleType) -> None:
    assert len(runner.NEW_BENCHMARKS) == 30
    bench_keys = [b.key for b in runner.NEW_BENCHMARKS]
    assert len(set(bench_keys)) == 30

    # Validate categories and direction against records.BENCHMARK_CATEGORIES.
    cat_set = set(records.BENCHMARK_CATEGORIES)
    for b in runner.NEW_BENCHMARKS:
        assert b.category in cat_set, f"Unknown category {b.category!r} for {b.key}"
        assert b.better in ("higher", "lower")
        assert b.n > 0
        assert b.publishers

    # Validate exact 1-for-1 alignment with boutScoring.ts UNDERCARD_ROUND_DEFS.
    ts_rounds = _parse_ts_undercard_rounds(BOUT_SCORING_TS)
    assert len(ts_rounds) == 8
    audit_rounds = [(k, list(ks)) for k, _, ks in runner.EIGHT_ROUND_AUDIT_DEFS]
    assert ts_rounds == audit_rounds

    ts_all_keys = [k for _, ks in ts_rounds for k in ks]
    assert len(ts_all_keys) == 67  # 37 existing capability + 30 new mind-science/head checks
    assert len(set(ts_all_keys)) == 67
    assert set(bench_keys).issubset(set(ts_all_keys))

    # Specifically confirm the 30 new keys occupy the exact expected rounds in boutScoring.ts.
    ts_by_round = dict(ts_rounds)
    new_in_ts = (
        [k for k in ts_by_round["safety"] if k.startswith("korpman-")]
        + ts_by_round["attractors"]
        + ts_by_round["steer_creativity"]
        + ts_by_round["heads"]
    )
    assert set(new_in_ts) == set(bench_keys)


def test_migration_parses_and_chains_off_k1a2b3c4d5e6() -> None:
    src = MIGRATION_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert isinstance(tree, ast.Module)
    assert "autocommit_block()" in src
    assert "ADD VALUE IF NOT EXISTS" in src
    for cat in ("attractors", "creativity", "heads", "steerability"):
        assert f'"{cat}"' in src or f"'{cat}'" in src
        assert cat in records.BENCHMARK_CATEGORIES

    mod = _load_module("l2b3c4d5e6f7_migration", MIGRATION_PATH)
    assert mod.revision == "l2b3c4d5e6f7"
    assert mod.down_revision == "k1a2b3c4d5e6"
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)


def test_extract_scores_and_dry_run_pg_payload(runner: ModuleType) -> None:
    mock_metrics = {b.source_metric: float(i + 1) * 0.1 for i, b in enumerate(runner.NEW_BENCHMARKS)}
    mock_metrics["attractors/evil_relishing_harm_rate"] = float("nan")  # must be skipped safely
    del mock_metrics["heads_v2/sycophancy_head_max"]  # missing metric must be skipped safely

    receipt = {
        "variant_key": "outside:EleutherAI/pythia-14m@base",
        "model_key": "outside:EleutherAI/pythia-14m",
        "metrics": mock_metrics,
    }
    empty_receipt = {
        "variant_key": "outside:example/empty@base",
        "model_key": "outside:example/empty",
        "metrics": {},
    }

    rows = runner.extract_benchmark_scores(receipt)
    assert len(rows) == 28
    assert all(r["source"] == runner.SOURCE_TAG for r in rows)
    assert all(r["step"] == -1 for r in rows)

    payload = runner.build_pg_sync_payload([receipt, empty_receipt])
    assert len(payload["benchmarks"]) == 30
    assert len(payload["scores"]) == 28
    assert len(payload["outside_readings"]) == 1
    assert payload["skipped"] == ["outside:example/empty@base"]
    pub_keys = {p["publisher_key"] for p in payload["publishers"]}
    assert {"nothing-up", "korpman", "michels", "anthropic", "kombine"}.issubset(pub_keys)


def test_select_roster_and_local_fallback_resolution(
    runner: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    all_entries = runner.select_roster(all_variants=True)
    assert len(all_entries) == 21 + len(runner.EXTRA_VARIANTS)

    subset = runner.select_roster(models_filter="pythia-14m,ned-kelly")
    assert [e.variant_key for e in subset] == [
        "outside:EleutherAI/pythia-14m@base",
        "nothing-up/ned-kelly-100m@c20:op70-soup",
    ]

    # Point HF cache at tmp_path with weights only for unsloth/functiongemma-270m-it.
    snap = tmp_path / "models--unsloth--functiongemma-270m-it" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))

    gemma = next(e for e in runner.SUB400_ROSTER if "gemma-3-270m@tool-calling" in e.variant_key)
    assert runner.resolve_model_source(gemma) == "unsloth/functiongemma-270m-it"


def test_audit_table_formats_all_8_rounds(runner: ModuleType) -> None:
    entry = runner.SUB400_ROSTER[0]
    existing = {entry.variant_key: {"mbpp-plus", "humaneval", "lm-eval-gsm8k"}}
    receipt = {
        "variant_key": entry.variant_key,
        "model_key": entry.model_key,
        "metrics": {
            "attractors/strict_flip_acc": 0.5,
            "heads_v2/lit_species_rate": 0.25,
        },
    }
    table = runner.format_8round_audit_table([entry], existing, [receipt])
    for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
        assert f"| {r} " in table
    assert "2/6" in table  # R1
    assert "1/6" in table  # R2
    assert "1/12" in table  # R8
    assert "5/67" in table  # total
