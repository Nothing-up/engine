"""The trainer's live receipt (18 December 2026): stop if the live build differs from the spec."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nothingup.kernel import receipt as R
from nothingup.kernel import train_common
from nothingup.kernel.trainer import StepResult, TrainerEngine


class _Param:
    def __init__(self, dtype="bfloat16", shape=(4, 4)):
        self.dtype = dtype
        self.shape = shape

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


class _Attn:
    q_norm = object()
    k_norm = object()
    attn_gate = "softplus"
    value_residual = True


class _Block:
    kind = "attn"
    ffn_kind = "swiglu"
    attn = _Attn()
    delta = None
    ssm = None
    mlp = object()


class _Model:
    layers = [_Block()]
    mtp = 0

    def named_modules(self):
        return iter([])

    def named_parameters(self):
        return iter([("layers.0.w", _Param())])


class AdamW:
    betas = (0.9, 0.95)
    weight_decay = 0.1


class Muon:
    learning_rate = 0.02
    momentum = 0.95
    weight_decay = 0.01
    decoupled_wd = True
    rms_match = True


def _spec():
    return {
        "name": "receipt-test",
        "seed": 42,
        "data": {"recipe": "english", "passes": 1},
        "model": {
            "family": "gpt",
            "preset": "9m",
            "layers": 1,  # as many as `_Model` has
            "width": 256,
            "heads": 4,
            "context": 2048,
            "qk_norm": True,
            "attn_gate": "softplus",
            "value_residual": True,
        },
        "optim": {
            "name": "adamw+muon",
            "lr": 3e-4,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "warmup_steps": 0,
            "min_lr_ratio": 0.1,
            "batch_tokens": 1024,
            "muon": {
                "lr": 0.02,
                "momentum": 0.95,
                "weight_decay": 0.01,
                "decoupled_wd": True,
                "rms_match": True,
            },
        },
        "eval": {"evaluators": ["when2call"], "every_steps": 10},
    }


def _live(muon=True):
    spec = _spec()
    return R.build_receipt(
        spec,
        model=_Model(),
        master={"layers.0.w": _Param("float32")},
        opt=AdamW(),
        muon=Muon() if muon else None,
        muon_keys={"layers.0.w"} if muon else set(),
        stream=SimpleNamespace(total_steps=10, manifest={"sha256": "abc"}),
        lr_fn=lambda step: train_common.scheduled_lr(spec["optim"], None, step, 10),
        total_steps=10,
    )


def test_receipt_reads_the_live_build_and_matches_the_spec() -> None:
    rec = _live()
    assert rec["optimizers"]["adamw"]["class"] == "AdamW"
    assert rec["optimizers"]["muon"]["class"] == "Muon"
    assert rec["optimizers"]["muon_tensors"] == 1
    assert rec["parameter_dtypes"] == ["bfloat16"]
    assert rec["master_dtypes"] == ["float32"]
    assert rec["data_manifest_sha256"] == "abc"
    assert rec["switches"] == {"qk_norm": True, "value_residual": True, "attn_gate": "softplus"}
    assert R.compare_receipt(rec, _spec()) == []


def _at_cooldown(adamw_lr=None, muon_lr=None):
    """A receipt written where the second phase starts, after the schedule has moved both rates."""
    from nothingup.kernel import curriculum

    spec = _spec()
    spec["phases"] = [
        {"name": "main", "until_frac": 0.8, "lr_scale": [1.0, 0.85], "schedule": "linear"},
        {"name": "cooldown", "until_frac": 1.0, "lr_scale": [0.85, 0.0], "schedule": "linear"},
    ]
    ctrl = curriculum.CurriculumController.from_spec(spec, total_steps=10, tokens_per_step=1024)

    def lr_fn(step):
        return train_common.scheduled_lr(spec["optim"], ctrl, step, 10)

    opt, muon, at = AdamW(), Muon(), 8
    opt.learning_rate = lr_fn(at - 1) if adamw_lr is None else adamw_lr
    muon.learning_rate = lr_fn(at - 1) * (0.02 / 3e-4) if muon_lr is None else muon_lr
    rec = R.build_receipt(
        spec, model=_Model(), master={"layers.0.w": _Param("float32")}, opt=opt, muon=muon, muon_keys={"layers.0.w"},
        stream=SimpleNamespace(total_steps=10, manifest={"sha256": "abc"}), lr_fn=lr_fn, total_steps=10, start_step=at,
        phase_index=1, boundaries=(at,), stream_steps=10, tokens_per_step=1024,
    )  # fmt: skip
    return rec, spec


def test_a_receipt_at_a_phase_change_takes_the_rate_the_schedule_moved_to() -> None:
    rec, spec = _at_cooldown()
    assert rec["optimizers"]["adamw"]["learning_rate"] != spec["optim"]["lr"]  # the schedule has moved it
    assert R.compare_receipt(rec, spec) == []
    rec, spec = _at_cooldown(adamw_lr=3e-4, muon_lr=0.02)  # a resume there: the optimisers as they were built
    assert R.compare_receipt(rec, spec) == []


def test_a_receipt_at_a_phase_change_still_stops_a_wrong_rate() -> None:
    rec, spec = _at_cooldown(adamw_lr=1e-4)
    assert any("AdamW lr" in p for p in R.compare_receipt(rec, spec))
    rec, spec = _at_cooldown(muon_lr=0.01)
    assert any("Muon lr" in p for p in R.compare_receipt(rec, spec))


def test_receipt_stops_muon_present_in_spec_but_not_built() -> None:
    rec = _live(muon=False)
    problems = R.compare_receipt(rec, _spec())
    assert any("Muon" in p and "no Muon tensors" in p for p in problems)
    with pytest.raises(R.ReceiptMismatch, match="no Muon tensors"):
        R.verify_or_raise(rec, _spec())


def test_receipt_records_a_fingerprint_and_is_read_back_from_the_ledger() -> None:
    rec = _live()
    artifacts = []

    class Rec:
        def artifact(self, run_id, step, kind, path, sha1, text):
            artifacts.append((run_id, step, kind, sha1, text))

        def latest_artifact_text(self, run_id, kind):
            return artifacts[-1][4] if artifacts and artifacts[-1][2] == kind else None

    rid = "a" * 40
    finger = R.record_receipt(Rec(), rid, 0, rec)
    assert finger == R.receipt_fingerprint(rec)
    assert R.stored_receipt(rid, Rec()) == rec
    assert R.verify_stored_receipt(rid, _spec(), Rec()) == []


def test_changed_spec_fingerprint_fails_even_without_other_changes() -> None:
    rec = _live()
    changed = _spec()
    changed["data"]["passes"] = 2
    assert any("fingerprint" in p for p in R.compare_receipt(rec, changed))


class _Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class _Engine:
    def __init__(self, clock, step_seconds=100.0, save=True):
        self.clock = clock
        self.step_seconds = step_seconds
        self.save = save
        self.saved = []

    def step_item(self, _item):
        self.clock.now += self.step_seconds
        return StepResult(loss=1.0, tokens=10, lr=1e-3)

    def run_eval(self, _step):
        return {}

    def save_checkpoint(self, step, *_args, **_kwargs):
        self.saved.append(step)
        return R.Path(f"/tmp/fake-receipt-{step}") if self.save else None


class _Rec:
    artifacts: list = []

    def artifact(self, *args):
        self.artifacts.append(args)


def _runtime_spec(*, every_minutes=None, eval_every=0):
    spec = _spec()
    spec["checkpoint"] = {"every_steps": 99999}
    if every_minutes is not None:
        spec["checkpoint"]["every_minutes"] = every_minutes
    if eval_every:
        spec["eval"]["every_steps"] = eval_every
    else:
        spec["eval"]["every_steps"] = 99999
    return spec


def test_trainer_saves_when_the_clock_says_so_even_off_the_step_cadence(monkeypatch) -> None:
    from nothingup.kernel import checkpoint_guard, trainer

    clock = _Clock()
    monkeypatch.setattr(trainer.time, "time", clock)
    monkeypatch.setattr(checkpoint_guard, "checkpoint_problems", lambda *_a, **_k: [])
    monkeypatch.setattr(
        trainer.train_common, "end_finished", lambda rid, *_a, **_k: {"run_id": rid, "status": "finished"}
    )
    eng = _Engine(clock, step_seconds=61.0)
    alerts = []
    out = TrainerEngine(
        run_id="r" * 40,
        spec=_runtime_spec(every_minutes=1),
        engine=eng,
        rec=_Rec(),
        total_steps=2,
        loader=iter([None, None]),
        alert_fn=lambda kind, message: alerts.append((kind, message)),
    ).run_voyage()
    assert eng.saved and eng.saved[0] == 1
    assert not [k for k, _ in alerts if k == "checkpoint_overdue"]
    assert out["status"] == "finished"


def test_trainer_alerts_when_no_checkpoint_lands_within_twenty_minutes(monkeypatch) -> None:
    from nothingup.kernel import trainer

    clock = _Clock()
    monkeypatch.setattr(trainer.time, "time", clock)
    monkeypatch.setattr(
        trainer.train_common, "end_finished", lambda rid, *_a, **_k: {"run_id": rid, "status": "finished"}
    )
    eng = _Engine(clock, step_seconds=1300.0, save=False)
    alerts = []
    TrainerEngine(
        run_id="r" * 40,
        spec=_runtime_spec(),
        engine=eng,
        total_steps=2,
        loader=iter([None, None]),
        alert_fn=lambda kind, message: alerts.append((kind, message)),
    ).run_voyage()
    assert any(kind == "checkpoint_overdue" for kind, _ in alerts)


def test_every_card_takes_the_main_cards_word_on_a_timed_save(monkeypatch) -> None:
    from nothingup.kernel import trainer

    clock = _Clock()
    monkeypatch.setattr(trainer.time, "time", clock)
    loop = TrainerEngine(
        run_id="r" * 40, spec=_runtime_spec(every_minutes=1), engine=_Engine(clock), total_steps=2,
        sync_scalar=lambda _mine: 0.0,  # the main card says: not yet
    )
    assert loop._time_to_save(clock.now - 3600) is False
    loop.sync_scalar = lambda _mine: 1.0
    assert loop._time_to_save(clock.now) is True


def test_an_evaluator_that_fails_is_said_out_loud(monkeypatch) -> None:
    from nothingup.eval import evaluators
    from nothingup.kernel import step_mlx

    def broken(_name):
        def run(_ctx):
            raise RuntimeError("the deck is missing")

        return run

    monkeypatch.setattr(evaluators, "get", broken)
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    lines: list[str] = []
    prep = SimpleNamespace(books=lambda: {}, eval_sets={}, recipe=[], tokeniser=SimpleNamespace(vocab_size=8))
    rec = SimpleNamespace(artifact=lambda *a: None, metrics=lambda *a: None, clear_step=lambda *a, **k: None)
    spec = {"model": {"context": 8}, "eval": {"evaluators": ["when2call"]}}
    step_mlx.run_evaluators(spec, "r" * 40, 5, None, prep, rec, lines.append)
    assert any("ALERT eval_missed" in line and "the deck is missing" in line for line in lines)


def test_first_checkpoint_guard_checks_muon_buffers_and_dtypes(tmp_path) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    from nothingup.kernel import checkpoint_guard

    save_file({"layers.0.w": np.zeros((2, 2), dtype=np.float32)}, tmp_path / "model.safetensors")
    save_file(
        {
            "step": np.array(1, dtype=np.uint64),
            "m.layers.0.w": np.zeros((2, 2), dtype=np.float32),
        },
        tmp_path / "optimizer.safetensors",
    )
    assert checkpoint_guard.checkpoint_problems(tmp_path, _spec()) != []
    assert any(
        "no Muon buffers" in why
        for why in checkpoint_guard.checkpoint_problems(tmp_path, _spec())
    )

    save_file(
        {
            "step": np.array(1, dtype=np.uint64),
            "muon:step": np.array(1, dtype=np.uint64),
            "m.layers.0.w": np.zeros((2, 2), dtype=np.float32),
            "muon:layers.0.w.v": np.zeros((2, 2), dtype=np.float32),
        },
        tmp_path / "optimizer.safetensors",
    )
    assert checkpoint_guard.checkpoint_problems(tmp_path, _spec()) == []

    adamw = _spec()
    adamw["optim"]["name"] = "adamw"
    adamw["optim"].pop("muon")
    assert any(
        "carries Muon buffers" in why
        for why in checkpoint_guard.checkpoint_problems(tmp_path, adamw)
    )
