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


def test_stage3_incident_excludes_slow_never_boarded_and_hedge_losers(monkeypatch) -> None:
    """Replay the 6 live Stage 3 RTX 5090 / 100m released rows: keep preempted and completed
    real runs, exclude slow host, never boarded, and tiny-cost hedge losers."""
    rows = [
        {
            "event": "released",
            "instance": 67159605,
            "run_id": "stage3",
            "name": "ned-kelly-100m-stage3",
            "gpu": "RTX 5090",
            "preset": "100m",
            "tokens_per_s": 152_321.58,
            "cost": 0.42,
            "started": 1_797_876_000.0,
            "ended": 1_797_877_000.0,
            "status": "lost",
            "error": "slow host: its sea trial read 149,131 tokens/s, under 80% of 350,000",
        },
        {
            "event": "released",
            "instance": 67172039,
            "run_id": "stage3",
            "name": "ned-kelly-100m-stage3",
            "gpu": "RTX 5090",
            "preset": "100m",
            "tokens_per_s": 152_321.58,
            "cost": 0.002,
            "started": 1_797_877_140.9,
            "ended": 1_797_877_776.0,
            "error": None,
        },
        {
            "event": "released",
            "instance": 67172035,
            "run_id": "stage3",
            "name": "ned-kelly-100m-stage3",
            "gpu": "RTX 5090",
            "preset": "100m",
            "tokens_per_s": 152_321.58,
            "cost": 0.331,
            "started": 1_797_877_140.9,
            "ended": 1_797_878_000.0,
            "error": "never boarded: ssh root@host Connection refused",
        },
        {
            "event": "released",
            "instance": 67174480,
            "run_id": "stage3",
            "name": "ned-kelly-100m-stage3",
            "gpu": "RTX 5090",
            "preset": "100m",
            "tokens_per_s": 152_321.58,
            "cost": 0.001,
            "started": 1_797_878_101.2,
            "ended": 1_797_878_141.9,
            "error": None,
        },
        {
            "event": "released",
            "instance": 67174488,
            "run_id": "stage3",
            "name": "ned-kelly-100m-stage3",
            "gpu": "RTX 5090",
            "preset": "100m",
            "tokens_per_s": 392_912.70,
            "cost": 10.135,
            "started": 1_797_878_101.2,
            "ended": 1_797_896_101.2,
            "status": "lost",
            "error": "preempted: instance gone (404)",
            "sailed": True,
        },
        {
            "event": "released",
            "instance": 67217794,
            "run_id": "stage3",
            "name": "ned-kelly-100m-stage3",
            "gpu": "RTX 5090",
            "preset": "100m",
            "tokens_per_s": 445_725.41,
            "cost": 1.758,
            "started": 1_797_896_200.0,
            "ended": 1_797_900_200.0,
            "status": "home",
            "error": None,
            "sailed": True,
        },
    ]
    calls: list[str] = []
    runs = {"stage3": {"run_id": "stage3", "name": "ned-kelly-100m-stage3", "tokens_seen": 500_000_000, "spec_json": "{}"}}
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", _fake_reader(runs, calls))
    monkeypatch.setattr(hires, "train_seconds", lambda r: 100.0)  # high wall rate so step rate wins

    assert market.throughput("RTX 5090", "100m") == pytest.approx(392_912.70)
    assert len(calls) == 2  # only 67174488 and 67217794 hit the ledger


@pytest.mark.parametrize(
    "bad_extra",
    [
        {"error": "slow host: its sea trial read 149,131 tokens/s"},
        {"error": "never boarded: ssh Connection refused"},
        {"error": "never booted: container exited"},
        {"error": "fit-out timed out"},
        {"error": "sea trial failed"},
        {"error": "box trial failed"},
        {"status": "hedged: the other box came up first"},
        {"status": "hedged: released with its pair"},
        {"status": "slow host"},
        {"cost": 0.001},
        {"started": 1_000.0, "ended": 1_040.7},
        {"sailed": False},
        {"train_s": 0.0},
    ],
)
def test_non_training_release_rows_excluded_from_throughput(monkeypatch, bad_extra: dict) -> None:
    good = _rel("good-1", "100m@pretrain", 400_000.0)
    bad = _rel("bad-1", "100m@pretrain", 150_000.0)
    bad.update(bad_extra)
    runs = {"good-1": {"run_id": "good-1", "tokens_seen": 500_000_000, "spec_json": "{}"}}
    monkeypatch.setattr(s3, "log", lambda: [good, bad])
    monkeypatch.setattr(ledger, "reader", _fake_reader(runs))
    monkeypatch.setattr(hires, "train_seconds", lambda r: 100.0)

    assert market.throughput("RTX 5090", "100m") == pytest.approx(400_000.0)


def test_minimal_synthetic_release_dict_remains_compatible(monkeypatch) -> None:
    rows = [
        {"event": "released", "gpu": "RTX 5090", "preset": "100m", "tokens_per_s": 350_000.0},
        {"event": "released", "gpu": "RTX 5090", "preset": "100m", "tokens_per_s": 375_000.0},
    ]
    monkeypatch.setattr(s3, "log", lambda: rows)
    monkeypatch.setattr(ledger, "reader", lambda: SimpleNamespace(get_run=lambda _rid: None))

    assert market.throughput("RTX 5090", "100m") == pytest.approx(350_000.0)


def test_release_writer_does_not_stamp_stale_tokens_per_s(monkeypatch) -> None:
    from nothingup.viable.s1_operations import charter_poll
    from nothingup.viable.s2_coordination import charter as s2

    recorded: list[dict] = []
    queries: list[tuple[str, dict]] = []

    class _FakePhases:
        def __init__(self, sailed: bool):
            self._sailed = sailed

        def record(self, _ended: float) -> dict:
            return {"sailed": self._sailed, "train_s": 100.0 if self._sailed else None, "failed_in": None if self._sailed else "provision"}

    class _FakeRec:
        def query(self, sql: str, params: dict) -> list[dict]:
            queries.append((sql, params))
            since = params.get("since_ts")
            rows = [
                {"value": 152_321.58, "ts": 1_000.0},  # prior slow host
                {"value": 392_912.70, "ts": 5_000.0},  # current box
            ]
            return [r for r in rows if since is None or r["ts"] >= since]

    class _FakeVast:
        def release(self, _instance: int) -> None:
            pass

    monkeypatch.delenv("NOTHINGUP_KEEP_BOX", raising=False)
    monkeypatch.setattr(s3, "record", lambda event, **kw: recorded.append({"event": event, **kw}) or {"event": event, **kw})
    monkeypatch.setattr(s2, "note", lambda *_a, **_kw: None)

    def _run_case(instance: int, status: str, error: str | None, sailed: bool, started: float) -> dict:
        recorded.clear()
        queries.clear()
        monkeypatch.setattr(charter_poll, "_pop_phases", lambda _inst: _FakePhases(sailed))
        hire = {"instance": instance, "run_id": "stage3", "gpu": "RTX 5090", "dph": 0.4, "preset": "100m", "started": started, "start_step": 0}
        charter_poll._release(_FakeVast(), hire, status, _FakeRec(), lambda _m: None, error=error)
        return recorded[-1]

    # Hedge loser never sailed -> None, no query
    out = _run_case(67174480, "hedged: the other box came up first", None, sailed=False, started=4_000.0)
    assert out["tokens_per_s"] is None
    assert queries == []

    # Never boarded -> None, no query
    out = _run_case(67172035, "lost", "never boarded: ssh Connection refused", sailed=False, started=4_000.0)
    assert out["tokens_per_s"] is None
    assert queries == []

    # Slow host rejected after sea trial started -> None, no query
    out = _run_case(67159605, "lost", "slow host: its sea trial read 149,131 tokens/s", sailed=True, started=4_000.0)
    assert out["tokens_per_s"] is None
    assert queries == []

    # Real preempted run that sailed -> queries with ts >= started and skips prior 152,321.58 metric
    out = _run_case(67174488, "lost", "preempted: instance gone", sailed=True, started=4_000.0)
    assert out["tokens_per_s"] == pytest.approx(392_912.70)
    assert len(queries) == 1
    assert "ts>=:since_ts" in queries[0][0]
    assert queries[0][1]["since_ts"] == pytest.approx(4_000.0)
