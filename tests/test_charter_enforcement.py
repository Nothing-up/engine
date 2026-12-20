"""Regression tests for the first charter-enforcement pass (18 December 2026)."""

from __future__ import annotations

import json
import warnings

import pytest

from nothingup.kernel import run_schema
from nothingup.kernel.spec import MUON_REQUIRED, RunSpec

FULL_MUON = {
    "lr": 0.02,
    "momentum": 0.95,
    "weight_decay": 0.01,
    "decoupled_wd": True,
    "rms_match": True,
}


def _spec(*, optim: dict | None = None) -> dict:
    return {
        "name": "charter-enforcement-test",
        "seed": 42,
        "data": {"recipe": "english", "passes": 1},
        "model": {"family": "gpt", "preset": "9m", "layers": 4, "width": 256, "heads": 4},
        "optim": optim
        or {
            "name": "adamw",
            "lr": 3e-4,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "batch_tokens": 1024,
        },
    }


def _muon_optim(*, settings: dict | None = None) -> dict:
    return {
        "name": "adamw+muon",
        "lr": 3e-4,
        "betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "batch_tokens": 1024,
        "muon": dict(FULL_MUON if settings is None else settings),
    }


def test_muon_optimizer_must_declare_every_setting() -> None:
    assert RunSpec.from_dict(_spec(optim=_muon_optim())).run_id
    for missing in MUON_REQUIRED:
        settings = {k: v for k, v in FULL_MUON.items() if k != missing}
        with pytest.raises(ValueError, match=missing):
            RunSpec.from_dict(_spec(optim=_muon_optim(settings=settings)))

    with pytest.raises(ValueError):
        RunSpec.from_dict(_spec(optim={**_muon_optim(), "muon": None}))


def test_muon_settings_under_adamw_are_refused() -> None:
    optim = {**_spec()["optim"], "muon": FULL_MUON}
    with pytest.raises(ValueError, match="optim.muon"):
        RunSpec.from_dict(_spec(optim=optim))


def test_generated_launch_id_is_the_run_id() -> None:
    from nothingup.kernel.spec import run_id

    spec = _spec()
    spec["chartered"] = {
        "size": "100m",
        "version": 3,
        "stage": 2,
        "arm": "base",
        "variant": "base",
        "seed": 42,
        "launch_id": "a" * 40,
    }
    assert run_id(spec) == "a" * 40
    assert RunSpec.from_dict(spec).run_id == "a" * 40


def test_new_chartered_spec_must_come_from_a_launch_row() -> None:
    from nothingup.viable import charter_policy

    spec = _spec()
    spec["chartered"] = {"size": "100m", "version": 3, "arm": "base", "seed": 42}
    why = charter_policy.check_chartered(spec)
    assert why and "launch row" in why[0]


def test_charter_comparison_includes_phases() -> None:
    from nothingup.viable.charter_render import _differ

    got = {"phases": [{"name": "p", "until_tokens": 1}], "execution": {"kernels": "auto"}}
    want = {"phases": [{"name": "p", "until_tokens": 2}], "execution": {}}
    differences = _differ(got, want)
    assert "phases" in differences
    assert "execution" not in differences


def test_legacy_muon_needs_an_already_sailed_identity(tmp_path, monkeypatch) -> None:
    bad = _spec(optim={"name": "adamw+muon", "lr": 3e-4, "batch_tokens": 1024})
    with pytest.raises(run_schema.SchemaError, match="optim.muon"):
        run_schema.validate(bad)
    assert run_schema.legacy_muon_only(bad) is True
    assert RunSpec.from_dict(bad, allow_legacy_muon=True).name == bad["name"]

    from nothingup.kernel import train_common
    from nothingup.kernel import train_mlx as train

    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    from nothingup.kernel.spec import run_id

    original_id = run_id(bad)
    with pytest.raises(run_schema.SchemaError):
        train.load_spec(path)

    monkeypatch.setattr(train_common, "already_sailed", lambda *_a, **_k: True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        loaded = train.load_spec(path)
    assert loaded["optim"]["name"] == "adamw+muon"
    assert run_id(loaded) == original_id
    assert any("already in the ledger" in str(w.message) for w in seen)

    # Any other shape problem is not forgiven just because the id exists.
    other = {**bad, "optim": {**bad["optim"], "mystery_setting": True}}
    assert run_schema.legacy_muon_only(other) is False


def test_make_muon_refuses_to_fall_back_to_adamw() -> None:
    pytest.importorskip("torch")
    from nothingup.kernel.step_torch import make_muon

    log: list[str] = []
    with pytest.raises(ValueError, match="missing"):
        make_muon({"name": "adamw+muon"}, {}, log.append)
    with pytest.raises(ValueError, match="optim.muon"):
        make_muon({"name": "adamw", "muon": FULL_MUON}, {}, log.append)

    # Only the explicit resume path may reproduce the old AdamW fallback, and it says so.
    got = make_muon({"name": "adamw+muon"}, {}, log.append, allow_legacy_missing=True)
    assert got == (None, set())
    assert "WARNING" in log[-1]


def test_sail_runs_the_full_policy_gate_before_hiring(monkeypatch) -> None:
    from nothingup.viable import liberty_machine
    from nothingup.viable.s1_operations import charter

    class Rec:
        def get_run(self, _rid):
            return None

    monkeypatch.setattr(charter.coordinated, "require", lambda _p: None)
    monkeypatch.setattr(
        charter,
        "quote",
        lambda *_a, **_k: {
            "spec": {"name": "new-run"},
            "plan": {"run_id": "new-run-id"},
            "terms": {},
            "vast": object(),
            "quotes": [{}],
            "prep": None,
        },
    )

    seen = []

    def fake_gate(spec, known_run=False, *, where="voyage"):
        seen.append((spec["name"], known_run, where))
        raise liberty_machine.GateRefused("no charter")

    monkeypatch.setattr(liberty_machine, "gate", fake_gate)
    with pytest.raises(liberty_machine.GateRefused, match="no charter"):
        charter.sail("ignored.json", rec=Rec(), log=lambda *_a: None)
    assert seen == [("new-run", False, "charter")]


def test_sail_refuses_when_the_gate_cannot_read_its_store(monkeypatch) -> None:
    from nothingup.viable.s1_operations import charter

    class Down:
        def get_run(self, _rid):
            raise RuntimeError("Postgres is down")

    monkeypatch.setattr(charter.coordinated, "require", lambda _p: None)
    monkeypatch.setattr(
        charter,
        "quote",
        lambda *_a, **_k: {
            "spec": {"name": "new-run"},
            "plan": {"run_id": "new-run-id"},
            "terms": {},
            "vast": object(),
            "quotes": [{}],
            "prep": None,
        },
    )
    with pytest.raises(charter.RehearsalFailed, match="cannot read the ledger"):
        charter.sail("ignored.json", rec=Down(), log=lambda *_a: None)


def test_stream_refuses_phase_settings_it_would_discard() -> None:
    from nothingup.kernel import data, megashards
    from nothingup.kernel.errors import UnsupportedPhaseSetting

    rolling = object.__new__(megashards.MixedRollingMegashardStream)
    with pytest.raises(UnsupportedPhaseSetting, match="atomic_pack"):
        rolling.reconfigure(atomic_pack=True)

    local_mixed = object.__new__(megashards.MixedMegashardStream)
    with pytest.raises(UnsupportedPhaseSetting, match="short_replay_frac"):
        local_mixed.reconfigure(short_replay_frac=0.2)

    plain = object.__new__(data.Stream)
    with pytest.raises(UnsupportedPhaseSetting, match="atomic_pack"):
        plain.reconfigure(atomic_pack=True)

    rows = object.__new__(data.MixedRows)
    with pytest.raises(UnsupportedPhaseSetting, match="max_span_tokens"):
        rows.reconfigure(max_span_tokens=2048)


def test_gate_refuses_phase_settings_the_chosen_path_would_discard() -> None:
    from nothingup.kernel.train_common import phase_stream_problems

    rolling = _spec()
    rolling["data"] = {"megashards": "az://thorp-shards/megashards/test"}
    rolling["phases"] = [{"name": "p", "atomic_pack": True}]
    assert any("atomic_pack" in why and "rolling" in why for why in phase_stream_problems(rolling))

    # One remote pack has no `reconfigure` (the 100m's charter version 4 died on this, 19 December); a mix of packs has.
    rolling["phases"] = [{"name": "p", "max_span_tokens": 2048, "short_replay_frac": 0.2}]
    assert any("max_span_tokens" in why for why in phase_stream_problems(rolling))
    rolling["data"] = {"mix": [{"name": "english", "megashards": "az://thorp-shards/megashards/test"}]}
    rolling["phases"] = [{"name": "p", "max_span_tokens": 2048, "short_replay_frac": 0.2}]
    assert phase_stream_problems(rolling) == []

    plain = _spec()
    plain["phases"] = [{"name": "p", "max_span_tokens": 2048, "mix_weights": {"english": 1.0}}]
    assert any("max_span_tokens" in why for why in phase_stream_problems(plain))


def test_curriculum_allows_legacy_discard_only_with_warning() -> None:
    from nothingup.kernel.curriculum import CurriculumController
    from nothingup.kernel.errors import UnsupportedPhaseSetting

    spec = {
        "model": {"context": 2048},
        "optim": {"batch_tokens": 2048},
        "phases": [{"name": "p", "until_frac": 1.0, "atomic_pack": True}],
    }

    class Stream:
        context = 2048
        tokens_per_step = 2048
        calls: list[dict] = []

        def reconfigure(self, *, context=None, batch_tokens=None, weights=None, **extra):
            self.calls.append(dict(extra))
            if extra.get("atomic_pack"):
                raise UnsupportedPhaseSetting(
                    "atomic_pack", "the rolling path does not implement atomic_pack"
                )

    ctrl = CurriculumController.from_spec(spec, total_steps=2)
    with pytest.raises(UnsupportedPhaseSetting):
        ctrl.apply_phase_transition(0, stream=Stream())

    ctrl = CurriculumController.from_spec(spec, total_steps=2)
    stream = Stream()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ctrl.apply_phase_transition(0, stream=stream, allow_legacy_discard=True)
    assert any("existing run resumes" in str(w.message) for w in seen)
    assert stream.calls[0].get("atomic_pack") is True
    assert stream.calls[-1].get("atomic_pack") is None


def test_hull_screen_builder_writes_complete_muon_block() -> None:
    from nothingup.factory.hull_screen_service import _build_custom_screen_arm_spec

    _arm, spec = _build_custom_screen_arm_spec(
        "screen-test", 0, {"mixer": "4:1-gdn"}, ship="100m", target_tokens=2_500_000_000, seed=42
    )
    muon = spec["optim"]["muon"]
    assert set(MUON_REQUIRED) <= set(muon)
    assert all(muon[key] is not None for key in MUON_REQUIRED)
    assert RunSpec.from_dict(spec).optim.name == "adamw+muon"


def test_charter_render_refuses_when_the_store_is_down(monkeypatch) -> None:
    from nothingup.viable import charter_render, store

    def down(cls):
        raise store.StoreDown("the store cannot be reached")

    monkeypatch.setattr(charter_render.Catalogue, "load", classmethod(down))
    spec = _spec()
    spec["chartered"] = {"size": "9m", "version": 1, "arm": "base", "seed": 42}
    problems = charter_render.check(spec)
    assert problems and "charter store cannot be read" in problems[0]


def test_charter_values_must_define_complete_muon() -> None:
    from nothingup.viable import charter_render

    cat = charter_render.Catalogue.from_seed()
    problems = charter_render.validate(cat, "9m", {"optim.name": "adamw+muon"}, {})
    assert any("optim.muon" in why for why in problems)

    problems = charter_render.validate(
        cat, "9m", {"optim.name": "adamw", "optim.muon": {"lr": 0.02}}, {}
    )
    assert any("optim.muon" in why for why in problems)


def test_gate_and_policy_check_reject_incomplete_muon(monkeypatch) -> None:
    from nothingup.viable import charter_policy, liberty_machine

    bad = _spec(optim={"name": "adamw+muon", "lr": 3e-4})
    assert charter_policy.check_optimizer(bad)
    monkeypatch.setattr(liberty_machine, "_record_gate", lambda *_a, **_k: None)
    with pytest.raises(liberty_machine.GateRefused, match="optim.muon"):
        liberty_machine.gate(bad)
    assert any("optim.muon" in reason for reason in liberty_machine.gate_refusals(bad))


def test_gate_refuses_a_discarded_phase_setting_without_touching_the_store(monkeypatch) -> None:
    from nothingup.viable import liberty_machine

    bad = _spec()
    bad["data"] = {"megashards": "az://thorp-shards/megashards/test"}
    bad["phases"] = [{"name": "p", "atomic_pack": True}]
    monkeypatch.setattr(liberty_machine, "_record_gate", lambda *_a, **_k: None)
    with pytest.raises(liberty_machine.GateRefused, match="atomic_pack"):
        liberty_machine.gate(bad)
    assert any("atomic_pack" in reason for reason in liberty_machine.gate_refusals(bad))
