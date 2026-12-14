"""Offline tests for `nothingup.kernel.spec`: canonical hashing, NOT_HASHED invariance, run_id, and schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nothingup.kernel import spec as spec_mod


def _minimal_spec(**overrides) -> dict:
    base = {
        "name": "test-voyage-9m",
        "seed": 42,
        "data": {"recipe": "english", "passes": 1},
        "tokeniser": {"vocab": 4096},
        "model": {"family": "gpt", "preset": "9m", "layers": 4, "width": 256, "heads": 4},
        "optim": {"lr": 3e-4, "steps": 100, "batch": 8, "context": 256},
    }
    base.update(overrides)
    return base


def test_canonical_and_run_id_are_deterministic_and_key_order_independent():
    a = _minimal_spec()
    b = dict(reversed(list(a.items())))
    assert spec_mod.canonical(a) == spec_mod.canonical(b)
    assert spec_mod.run_id(a) == spec_mod.run_id(b)
    assert len(spec_mod.run_id(a)) == 40


def test_not_hashed_fields_do_not_change_canonical_or_run_id():
    base = _minimal_spec()
    base_id = spec_mod.run_id(base)

    mutated = _minimal_spec(
        description="human note",
        notes="ignored by hash",
        tags=["experiment", "smoke"],
    )
    # Only include keys that are genuinely in NOT_HASHED
    for k in list(mutated.keys()):
        if k not in base and k not in spec_mod.NOT_HASHED:
            mutated.pop(k)

    for non_hashed in list(spec_mod.NOT_HASHED)[:4]:
        probe = dict(base)
        probe[non_hashed] = "synthetic-metadata-value"
        assert spec_mod.canonical(probe) == spec_mod.canonical(base)
        assert spec_mod.run_id(probe) == base_id


def test_chartered_spec_uses_chartered_identity():
    s1 = _minimal_spec(chartered={"size": "70m", "version": "c30", "arm": "base", "seed": 42})
    s2 = _minimal_spec(
        name="different-display-name",
        chartered={"size": "70m", "version": "c30", "arm": "base", "seed": 42},
    )
    s3 = _minimal_spec(chartered={"size": "70m", "version": "c30", "arm": "base", "seed": 99})
    assert spec_mod.run_id(s1) == spec_mod.run_id(s2)
    assert spec_mod.run_id(s1) != spec_mod.run_id(s3)


def test_known_paths_and_schema_dict_cover_core_fields():
    all_paths = spec_mod.known_paths()
    mlx_paths = spec_mod.known_paths("mlx")
    torch_paths = spec_mod.known_paths("torch")

    assert "name" in all_paths
    assert "model.preset" in all_paths
    assert "optim.lr" in all_paths
    assert mlx_paths <= all_paths
    assert torch_paths <= all_paths

    schema = spec_mod.schema_dict()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "properties" in schema
    assert "model" in schema["properties"]


def test_unknown_field_produces_clear_validation_error():
    bad = _minimal_spec(definitely_not_a_known_key=123)
    with pytest.raises(ValidationError) as exc_info:
        spec_mod.RunSpec.model_validate(bad)
    msg = spec_mod.format_validation_error(exc_info.value)
    assert "definitely_not_a_known_key" in msg
    assert "a key this loop has not been taught" in msg
