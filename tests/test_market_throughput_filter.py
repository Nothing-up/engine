"""Unit tests for `market.throughput()` filtering of non-pretrain and smoke runs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from nothingup.viable import ledger
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s4_intelligence import hires, market


@pytest.fixture(autouse=True)
def _clear_market_caches():
    market._THROUGHPUT_CACHE.clear()
    market._SETUP_CACHE.clear()
    yield
    market._THROUGHPUT_CACHE.clear()
    market._SETUP_CACHE.clear()


def _rel(
    run_id: str,
    name: str,
    tokens_per_s: float,
    *,
    gpu: str = "RTX 5090",
    preset: str = "100m",
    started: float = 1_000.0,
    ended: float = 10_000.0,
) -> dict:
    return {
        "event": "released",
        "run_id": run_id,
        "name": name,
        "gpu": gpu,
        "preset": preset,
        "tokens_per_s": tokens_per_s,
        "started": started,
        "ended": ended,
    }


def _fake_reader(runs: dict[str, dict], calls: list[str] | None = None):
    def _get_run(rid: str):
        if calls is not None:
            calls.append(rid)
        return runs.get(rid)

    return lambda: SimpleNamespace(get_run=_get_run)


@pytest.mark.parametrize(
    "bad_name",
    [
        "100m@c6-s6-simpo-sweep-lr15e6-780-s53",
        "100m@c6-s6-SIMPO-v3-clean-lr18e6-760-s55",
        "100m@c6-s7-drgrpo-s42",
        "100m@c6-s7-GRPO-probe",
        "100m@c6-s6-dpo-beta01",
        "100m@c6-s6-rft-v1",
        "100m@c6-rlvr-rollout-v2",
        "100m@c6-8k-qat-smoke-s42",
    ],
)
def test_non_pretrain_names_do_not_poison_throughput(monkeypatch, bad_name: str) -> None:
    calls: list[str] = []
    rows = [
        _rel("pre-1", "100m@c6-s1-pretrain-s42", 318_577.0),
        _rel("bad-1", bad_name, 3_602.0),
    ]
    runs = {"pre-1": {"run_id": "pre-1", "name": "100m@c6-s1-pretrain-s42", "tokens_seen": 100_000_000, "spec_json": "{}"}}
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", _fake_reader(runs, calls))
    monkeypatch.setattr(hires, "train_seconds", lambda r: 100.0)  # high wall rate -> step rate wins

    assert market.throughput("RTX 5090", "100m") == pytest.approx(318_577.0)
    # Ledger must never be queried for rows already excluded by name.
    assert calls == ["pre-1"]


def test_short_speed_test_and_spec_rl_excluded_when_ledger_available(monkeypatch) -> None:
    calls: list[str] = []
    rows = [
        _rel("pre-1", "100m@c6-s1-pretrain", 318_577.0),
        _rel("short-1", "100m@c6-s2-probe", 12_345.0),
        _rel("rl-1", "100m@c6-s6-align-v1", 2_500.0),
        _rel("name-in-ledger", "100m@c6-unnamed", 144.0),
    ]
    runs = {
        "pre-1": {"run_id": "pre-1", "name": "100m@c6-s1-pretrain", "tokens_seen": 50_000_000, "spec_json": "{}"},
        "short-1": {
            "run_id": "short-1",
            "name": "100m@c6-s2-probe",
            "tokens_seen": market.SPEED_TEST_TOKENS - 1,
            "spec_json": "{}",
        },
        "rl-1": {
            "run_id": "rl-1",
            "name": "100m@c6-s6-align-v1",
            "tokens_seen": 500_000_000,
            "spec_json": json.dumps({"rl": {"mode": "simpo"}}),
        },
        "name-in-ledger": {
            "run_id": "name-in-ledger",
            "name": "100m@c6-s7-drgrpo-hidden",
            "tokens_seen": 500_000_000,
            "spec_json": "{}",
        },
    }
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", _fake_reader(runs, calls))
    monkeypatch.setattr(hires, "train_seconds", lambda r: 100.0)

    assert market.throughput("RTX 5090", "100m") == pytest.approx(318_577.0)
    # Single get_run call per surviving row (no duplicate call between filter and _wall_rate).
    assert calls == ["pre-1", "short-1", "rl-1", "name-in-ledger"]


def test_real_pretrain_runs_use_min_last_three_and_min_with_wall(monkeypatch) -> None:
    rows = [
        _rel("pre-old", "100m@c6-s0-old", 10_000.0),  # outside last 3
        _rel("pre-1", "100m@c6-s1-a", 320_000.0),  # wall = 300M / 1000s = 300_000 < step
        _rel("pre-2", "100m@c6-s1-b", 280_000.0),  # wall = 300M / 1000s = 300_000 > step
        _rel("pre-3", "100m@c6-s1-c", 350_000.0),  # wall = 310M / 1000s = 310_000 < step
        _rel("simpo-tail", "100m@c6-s6-simpo-v3-clean-lr18e6-760-s55", 7_366.0),
    ]
    runs = {
        "pre-old": {"run_id": "pre-old", "tokens_seen": 300_000_000, "spec_json": "{}"},
        "pre-1": {"run_id": "pre-1", "tokens_seen": 300_000_000, "spec_json": "{}"},
        "pre-2": {"run_id": "pre-2", "tokens_seen": 300_000_000, "spec_json": "{}"},
        "pre-3": {"run_id": "pre-3", "tokens_seen": 310_000_000, "spec_json": "{}"},
    }
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", _fake_reader(runs))
    monkeypatch.setattr(hires, "train_seconds", lambda r: 1_000.0)

    # Last 3 surviving rates: [300_000, 280_000, 310_000] -> min is 280_000.
    assert market.throughput("RTX 5090", "100m") == pytest.approx(280_000.0)


def test_offline_ledger_fallback_filters_by_name_cleanly(monkeypatch) -> None:
    def _boom():
        raise RuntimeError("ledger offline")

    rows = [
        _rel("pre-1", "100m@c6-s1-pretrain-s42", 318_577.0),
        _rel("simpo-1", "100m@c6-s6-simpo-sweep-lr15e6-780-s53", 3_602.0),
        _rel("grpo-1", "100m@c6-s7-drgrpo-smoke", 144.0),
        _rel("qat-smoke", "100m@c6-8k-qat-smoke", 68_899.0),
    ]
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", _boom)

    assert market.throughput("RTX 5090", "100m") == pytest.approx(318_577.0)


def test_returns_none_when_only_non_pretrain_runs_exist(monkeypatch) -> None:
    rows = [
        _rel("simpo-1", "100m@c6-s6-simpo-v1", 3_602.0),
        _rel("rlvr-1", "100m@c6-rlvr-v1", 230.0),
    ]
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", lambda: SimpleNamespace(get_run=lambda _rid: None))

    assert market.throughput("RTX 5090", "100m") is None


def test_is_non_pretrain_rate_direct_call_without_run_arg(monkeypatch) -> None:
    runs = {
        "short-1": {"run_id": "short-1", "tokens_seen": 100, "spec_json": "{}"},
        "ok-1": {"run_id": "ok-1", "tokens_seen": market.SPEED_TEST_TOKENS, "spec_json": "{}"},
    }
    monkeypatch.setattr(ledger, "reader", _fake_reader(runs))

    assert market._is_non_pretrain_rate(_rel("simpo", "100m-simpo", 1000.0)) is True
    assert market._is_non_pretrain_rate(_rel("short-1", "100m-pretrain-a", 1000.0)) is True
    assert market._is_non_pretrain_rate(_rel("ok-1", "100m-pretrain-b", 300_000.0)) is False
