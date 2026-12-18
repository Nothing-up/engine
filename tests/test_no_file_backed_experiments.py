"""Experiments and runs are Postgres records, never YAML/JSON files."""

from __future__ import annotations

from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
SITE = ENGINE.parent / "nothingup-site"


def test_no_experiment_or_run_specs_in_files() -> None:
    specs = ENGINE / "ships" / "specs"
    assert not list(specs.rglob("*.yaml")) if specs.exists() else True
    assert not list(specs.rglob("*.json")) if specs.exists() else True
    assert not (SITE / "src" / "data" / "experiments-100m.json").exists()
    assert not list((SITE / "src" / "data").glob("experiments*.json"))
