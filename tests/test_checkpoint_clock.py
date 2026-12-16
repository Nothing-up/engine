"""Time-based checkpoints (16 December audit, finding 8): the work a preemption loses is the time since the last
checkpoint, so `checkpoint.every_minutes` tightens `every_steps` to the voyage's own pace, one number for every card
and every caller of `checkpoint_due`."""

from __future__ import annotations

import pytest

from nothingup.kernel import train_common as T
from nothingup.kernel.trainer import TrainerEngine


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    T.set_effective_checkpoint_every(None)
    monkeypatch.delenv("NOTHINGUP_CHECKPOINT_EVERY_MIN", raising=False)
    yield
    T.set_effective_checkpoint_every(None)


def spec(every=1000, minutes=None):
    return {"checkpoint": {"every_steps": every, **({"every_minutes": minutes} if minutes is not None else {})}}


# ------------------------------------------------------------------ the arithmetic


def test_minutes_become_steps_at_the_voyages_pace():
    assert T.steps_for_minutes(12, 2.0, 1000) == 360  # 720 s at 2 s a step
    assert T.steps_for_minutes(12, 0.1, 100_000) == 7200  # a fast card checkpoints often in steps, and no longer than 12 min apart
    assert T.steps_for_minutes(12, 30.0, 1000) == 24  # a slow shape: every 24 steps


def test_the_time_rule_only_ever_tightens():
    assert T.steps_for_minutes(12, 2.0, 300) is None  # every_steps is already more often than every 12 minutes
    assert T.steps_for_minutes(12, 2.0, 360) is None
    assert T.steps_for_minutes(12, None, 1000) is None and T.steps_for_minutes(12, 0, 1000) is None  # the pace is not known yet
    assert T.steps_for_minutes(0.001, 50.0, 1000) == 1  # never below one step


def test_the_minutes_come_from_the_spec_then_the_box_environment(monkeypatch):
    assert T.checkpoint_minutes(spec()) is None
    monkeypatch.setenv("NOTHINGUP_CHECKPOINT_EVERY_MIN", "12")
    assert T.checkpoint_minutes(spec()) == 12.0
    assert T.checkpoint_minutes(spec(minutes=5)) == 5.0  # the spec says, and the environment is only the default
    monkeypatch.setenv("NOTHINGUP_CHECKPOINT_EVERY_MIN", "soon")
    assert T.checkpoint_minutes(spec()) is None
    monkeypatch.setenv("NOTHINGUP_CHECKPOINT_EVERY_MIN", "0")
    assert T.checkpoint_minutes(spec()) is None


def test_checkpoint_due_follows_the_effective_number_everywhere():
    sp = spec(1000)
    assert [s for s in range(1, 3001) if T.checkpoint_due(sp, s, 5000)] == [1000, 2000, 3000]
    T.set_effective_checkpoint_every(360)
    assert [s for s in range(1, 1100) if T.checkpoint_due(sp, s, 5000)] == [360, 720, 1080]
    assert T.checkpoint_due(sp, 777, 777)  # the last step always saves
    T.set_effective_checkpoint_every(None)
    assert T.checkpoint_every(sp) == 1000


# ------------------------------------------------------------------ the trainer's retune, on every card


def trainer(spec_, *, is_main=True, sync=None, minutes=12.0):
    t = object.__new__(TrainerEngine)
    t.spec, t.is_main, t.sync_scalar, t.ckpt_minutes, t._pace_mark = spec_, is_main, sync, minutes, None
    t.said = []
    t.log = t.said.append
    return t


def test_the_first_reading_only_marks_the_pace():
    t = trainer(spec(1000))
    t._retune_checkpoint_every(100, 5000.0)
    assert T.checkpoint_every(t.spec) == 1000 and t._pace_mark == (5000.0, 100)


def test_the_second_reading_fits_the_minutes_to_the_pace():
    t = trainer(spec(1000))
    t._retune_checkpoint_every(100, 5000.0)
    t._retune_checkpoint_every(200, 5200.0)  # 100 steps in 200 s: 2 s a step
    assert T.checkpoint_every(t.spec) == 360 and any("every 360 steps now" in m for m in t.said)


def test_a_spec_already_more_frequent_than_the_clock_is_left_alone():
    t = trainer(spec(300))
    t._retune_checkpoint_every(100, 5000.0)
    t._retune_checkpoint_every(200, 5200.0)
    assert T.checkpoint_every(t.spec) == 300


def test_the_interval_follows_the_pace_as_it_changes():
    t = trainer(spec(10_000))
    t._retune_checkpoint_every(100, 0.0)
    t._retune_checkpoint_every(200, 100.0)  # 1 s a step: 720 steps
    assert T.checkpoint_every(t.spec) == 720
    t._retune_checkpoint_every(300, 500.0)  # the card slowed to 4 s a step: 180 steps
    assert T.checkpoint_every(t.spec) == 180


def test_every_card_takes_the_main_cards_number():
    """A card that measured a different pace must not save at a step the main card does not: the main's answer is
    broadcast, and each card, main or not, sets what it is given."""
    sent = []

    def broadcast(x):  # the collective: whatever the main card sends arrives on every card
        sent.append(x)
        return 360.0

    worker = trainer(spec(1000), is_main=False, sync=broadcast)
    worker._retune_checkpoint_every(100, 0.0)
    worker._retune_checkpoint_every(200, 9999.0)  # its own clock is nonsense, and does not matter
    assert sent[-1] == 0.0  # a non-main card contributes nothing to the broadcast
    assert T.checkpoint_every(worker.spec) == 360

    main = trainer(spec(1000), is_main=True, sync=lambda x: x)
    main._retune_checkpoint_every(100, 0.0)
    main._retune_checkpoint_every(200, 200.0)
    assert T.checkpoint_every(main.spec) == 360


def test_a_broadcast_of_zero_clears_the_override():
    t = trainer(spec(1000), sync=lambda x: 0.0)
    T.set_effective_checkpoint_every(360)
    t._retune_checkpoint_every(100, 0.0)
    t._retune_checkpoint_every(200, 200.0)
    assert T.checkpoint_every(t.spec) == 1000


# ------------------------------------------------------------------ the real loop, over a fake engine and clock


def test_the_voyage_loop_saves_on_the_clock(monkeypatch, tmp_path):
    """700 steps at 2 s a step with `every_steps: 1000` and `every_minutes: 12`: the loop measures its pace at step 100 and
    200 and saves every 360 steps from then on (and at the end), though the spec alone would only save at the last step."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from nothingup.kernel import trainer as trainer_mod

    now = [1_000_000.0]
    monkeypatch.setattr(trainer_mod, "time", SimpleNamespace(time=lambda: now[0]))
    saved: list[int] = []

    class FakeEngine:
        def step_item(self, item):
            now[0] += 2.0
            return SimpleNamespace(extras={"step": item, "tokens_seen": item * 1000}, tokens=1000)

        def run_eval(self, step):
            return {}

        def save_checkpoint(self, step, tokens_seen, wall, **kw):
            saved.append(step)
            return tmp_path / f"step-{step}"

    monkeypatch.setattr(T, "end_finished", lambda *a, **k: {"status": "finished"})
    monkeypatch.setattr(T, "judge_milestones", lambda *a, **k: None)
    monkeypatch.setattr(T, "read_voyage", lambda *a, **k: None)
    rec = MagicMock()
    sp = {"checkpoint": {"every_steps": 1000, "every_minutes": 12}, "eval": {"every_steps": 10_000}}
    eng = TrainerEngine(run_id="r" * 40, spec=sp, engine=FakeEngine(), total_steps=700, loader=iter(range(1, 701)), rec=rec,
                        log=lambda s: None, is_main=True)  # fmt: skip
    eng.run_voyage()
    assert saved == [360, 700]  # the pace was read at steps 100 and 200 (2 s each), so every 360 steps; and the last step


def test_without_the_minutes_the_loop_saves_as_it_always_did(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from nothingup.kernel import trainer as trainer_mod

    now = [1_000_000.0]
    monkeypatch.setattr(trainer_mod, "time", SimpleNamespace(time=lambda: now[0]))
    saved: list[int] = []

    class FakeEngine:
        def step_item(self, item):
            now[0] += 2.0
            return SimpleNamespace(extras={"step": item, "tokens_seen": item * 1000}, tokens=1000)

        def run_eval(self, step):
            return {}

        def save_checkpoint(self, step, tokens_seen, wall, **kw):
            saved.append(step)
            return tmp_path / f"step-{step}"

    monkeypatch.setattr(T, "end_finished", lambda *a, **k: {"status": "finished"})
    monkeypatch.setattr(T, "judge_milestones", lambda *a, **k: None)
    monkeypatch.setattr(T, "read_voyage", lambda *a, **k: None)
    sp = {"checkpoint": {"every_steps": 250}, "eval": {"every_steps": 10_000}}
    TrainerEngine(run_id="r" * 40, spec=sp, engine=FakeEngine(), total_steps=700, loader=iter(range(1, 701)), rec=MagicMock(),
                  log=lambda s: None, is_main=True).run_voyage()  # fmt: skip
    assert saved == [250, 500, 700]


# ------------------------------------------------------------------ the review's findings (PR #1)


def test_the_loop_retunes_even_when_most_steps_are_deferred(monkeypatch, tmp_path):
    """C3: with the default `sync_every` of 16 most steps return `deferred_sync` and the loop skips them. The retune used to sit
    after that skip, so it ran only on a sync step that fell on a multiple of 100 (every 400th), and the interval the clock
    set was never one the engine would sync on."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from nothingup.kernel import trainer as trainer_mod

    now = [1_000_000.0]
    monkeypatch.setattr(trainer_mod, "time", SimpleNamespace(time=lambda: now[0]))
    saved: list[int] = []
    sp = {"checkpoint": {"every_steps": 1000, "every_minutes": 12}, "eval": {"every_steps": 10_000}}

    class DeferringEngine:
        """Like the torch engine: a step is a sync step only at a multiple of `sync_every`, the last step, or a checkpoint step
        at the interval in force now (`checkpoint_every`)."""

        def step_item(self, item):
            now[0] += 2.0
            sync = item % 16 == 0 or item == 700 or item % T.checkpoint_every(sp) == 0
            return SimpleNamespace(extras={"step": item, "tokens_seen": item * 1000, **({} if sync else {"deferred_sync": 1.0})}, tokens=1000)

        def run_eval(self, step):
            return {}

        def save_checkpoint(self, step, tokens_seen, wall, **kw):
            saved.append(step)
            return tmp_path / f"step-{step}"

    monkeypatch.setattr(T, "end_finished", lambda *a, **k: {"status": "finished"})
    monkeypatch.setattr(T, "judge_milestones", lambda *a, **k: None)
    monkeypatch.setattr(T, "read_voyage", lambda *a, **k: None)
    TrainerEngine(run_id="r" * 40, spec=sp, engine=DeferringEngine(), total_steps=700, loader=iter(range(1, 701)), rec=MagicMock(),
                  log=lambda s: None, is_main=True).run_voyage()  # fmt: skip
    assert saved == [360, 700]  # steps 100 and 200 are deferred steps, and still read the pace


def test_the_torch_loop_reads_the_interval_live():
    """C3: `train_torch` captured `every_steps` once, so `is_sync_step` never knew the interval the clock set. It cannot be
    imported without torch, so the line is read."""
    from pathlib import Path

    text = (Path(T.__file__).parent / "train_torch.py").read_text()
    assert "every_ckpt=train_common.checkpoint_every(spec)" in text and 'int(spec["checkpoint"]["every_steps"])' not in text


def test_a_sync_step_falls_on_the_effective_interval():
    import re
    from pathlib import Path

    src = (Path(T.__file__).parent / "step_torch.py").read_text()
    body = src[src.index("def is_sync_step(") :]
    assert re.search(r"n % every_ckpt == 0", body), "is_sync_step no longer syncs on the checkpoint interval it is given"
