"""What the 100M's night of 19 December taught: a voyage stopped on purpose stays stopped, a slow box is swapped only when
that pays, a spend cap is kept, and a phase setting one remote pack cannot honour is refused before a hire."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from nothingup.kernel import train_common
from nothingup.viable.s1_operations import charter, sea_trial
from nothingup.viable.s2_coordination import lanes

T0 = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def row(minute, event, **kw):
    at = T0 + timedelta(minutes=minute)
    return {"at": at.isoformat(), "event": event, "run_id": "run", **({"ended": at.timestamp()} if event == "released" else {}), **kw}


def ended(*rows):
    return lanes.how_it_ended(SimpleNamespace(run_id="run", text="v"), T0.timestamp(), log=list(rows))


def test_a_stopped_voyage_is_not_a_failure_because_a_hedge_lost():
    assert ended(row(0, "hired"), row(0, "hired"), row(1, "released", status="hedged: the other box came up first"),
                 row(20, "at sea"), row(400, "released", status="recalled (SIGTERM)")) == "recalled"  # fmt: skip


def test_a_stopped_voyage_is_not_a_failure_because_a_box_was_slow():
    assert ended(row(0, "hired"), row(9, "released", status="slow host: 60%"), row(10, "hired"), row(20, "at sea"),
                 row(40, "released", status="recalled (SIGTERM)")) == "recalled"  # fmt: skip


def test_a_hedge_released_with_its_recalled_pair_is_still_a_recall():
    assert ended(row(0, "hired"), row(2, "released", status="recalled (SIGTERM)"),
                 row(3, "released", status="hedged: released with its pair")) == "recalled"  # fmt: skip


def test_a_voyage_that_fails_after_a_recall_has_failed():
    assert ended(row(0, "hired"), row(5, "released", status="recalled (SIGTERM)"), row(6, "hired"), row(10, "at sea"),
                 row(200, "released", status="failed (exit 1)")) == "voyage-failed"  # fmt: skip


# ------------------------------------------------------------------ the speed trial


def trial(monkeypatch, tps, tokens_left, refuse_slow=True, latest=None):
    monkeypatch.delenv("NOTHINGUP_SLOW_HOST", raising=False)
    monkeypatch.setattr(sea_trial, "best", lambda *_a, **_k: (400_000.0, "best"))
    monkeypatch.setattr("nothingup.viable.s3_control.charter.violations", lambda *_a: [])
    monkeypatch.setattr("nothingup.viable.s3_control.charter.record", lambda *_a, **_k: {})
    q = {"gpu": "RTX 5090", "dph": 2.0, "hours": 1.0, "cost": 2.0}
    said: list[str] = []
    t = sea_trial.Trial({"optim": {"batch_tokens": 1}}, q, {"start": 0, "tokens_left": tokens_left}, {"overrun": 1.5}, None,
                        {"started": 0.0}, refuse_slow=refuse_slow, log=said.append)  # fmt: skip
    t.latest = latest
    log = "\n".join(f"step {s}/99999 loss 2.0 lr 3.00e-04 {tps} tok/s" for s in range(200, 600, 50))
    return t.feed(log, 1000.0), t, " ".join(said)


def test_a_slow_box_is_kept_when_little_is_left(monkeypatch):
    verdict, _, said = trial(monkeypatch, 270_000, 0.8e9)  # 49 minutes against 33
    assert verdict == "ok" and "kept" in said


def test_a_slow_box_is_swapped_when_much_is_left(monkeypatch):
    assert trial(monkeypatch, 300_000, 65e9)[0] == "slow"  # 15 hours lost


def test_a_broken_box_is_swapped_even_on_a_short_voyage(monkeypatch):
    assert trial(monkeypatch, 60_000, 0.8e9)[0] == "slow"


def test_the_last_hire_keeps_a_slow_box(monkeypatch):
    assert trial(monkeypatch, 300_000, 65e9, refuse_slow=False)[0] == "ok"


def test_no_deadline_is_set_past_the_spend_cap(monkeypatch):
    assert trial(monkeypatch, 400_000, 65e9, latest=5000.0)[1].deadline == 5000.0
    assert trial(monkeypatch, 400_000, 65e9)[1].deadline > 5000.0


# ------------------------------------------------------------------ the spend cap


def capped(monkeypatch, cap, *costs):
    monkeypatch.setattr(charter.store, "one", lambda *_a, **_k: {"spend_cap": cap})
    rows = [{"event": "released", "run_id": "run", "cost": c} for c in costs] + [{"event": "released", "run_id": "other", "cost": 99}]
    monkeypatch.setattr(charter.s3, "log", lambda: rows)


def test_a_spent_cap_refuses_the_next_hire(monkeypatch):
    capped(monkeypatch, 3, 1.6, 1.5)
    with pytest.raises(charter.SpendCapReached):
        charter.require_cap("run")


def test_money_left_under_the_cap_hires(monkeypatch):
    capped(monkeypatch, 3, 1.0)
    charter.require_cap("run")
    assert charter.cap_left("run") == pytest.approx(2.0)


def test_a_voyage_with_no_cap_is_as_it_was(monkeypatch):
    capped(monkeypatch, None, 500.0)
    charter.require_cap("run")
    assert charter.cap_left("run") is None


def test_a_cap_that_cannot_be_read_stops_the_hire(monkeypatch):
    def down(*_a, **_k):
        raise RuntimeError("no store")

    monkeypatch.setattr(charter.store, "one", down)
    with pytest.raises(RuntimeError, match="no store"):
        charter.require_cap("run")


# ------------------------------------------------------------------ one remote pack


def test_one_remote_pack_refuses_phase_settings_it_cannot_honour():
    spec = {"data": {"megashards": "az://shards/pack"}, "model": {"context": 2048}, "optim": {"batch_tokens": 8},
            "phases": [{"name": "midtrain", "max_span_tokens": 2048, "short_replay_frac": 0.1}]}  # fmt: skip
    said = " ".join(train_common.phase_stream_problems(spec))
    assert "max_span_tokens" in said and "short_replay_frac" in said
    spec["phases"] = [{"name": "pretrain", "context": 2048, "batch_tokens": 8}]
    assert train_common.phase_stream_problems(spec) == []
