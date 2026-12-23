"""Workstream 1 tests: Alembic head linearity, stage hardware profile, and corpus SHA-256 integrity."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

from nothingup.viable import charter_stages

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_alembic_single_linear_head_includes_d3b4c5e6f7a8():
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    script = ScriptDirectory.from_config(cfg)
    heads = script.get_heads()
    assert len(heads) == 1, f"expected a single head, got {heads}"
    chain = [r.revision for r in script.walk_revisions("base", heads[0])]
    assert chain.index("e4d5c6b7a8f9") + 1 == chain.index("d3b4c5e6f7a8")
    rev = script.get_revision("d3b4c5e6f7a8")
    assert rev is not None
    assert rev.down_revision == "c2a3b4c5d6e7"


def test_hardware_profile_extraction_and_validation():
    empty = charter_stages.hardware_profile({})
    assert empty == {"gpu": None, "cards": None, "max_usd_per_hr": None, "spend_cap_usd": None}

    full = charter_stages.hardware_profile(
        {"gpu": " RTX 5090 ", "cards": 2, "max_usd_per_hr": 1.25, "spend_cap_usd": 45.0}
    )
    assert full == {"gpu": "RTX 5090", "cards": 2, "max_usd_per_hr": 1.25, "spend_cap_usd": 45.0}

    with pytest.raises(ValueError, match="cards"):
        charter_stages.hardware_profile({"cards": 0})
    with pytest.raises(ValueError, match="max_usd_per_hr"):
        charter_stages.hardware_profile({"max_usd_per_hr": -0.5})
    with pytest.raises(ValueError, match="spend_cap_usd"):
        charter_stages.hardware_profile({"spend_cap_usd": 0.0})


def test_verify_stage_corpus_sha256_catches_drift_and_allows_match_or_unset():
    sha_v1 = "a" * 64
    sha_v2 = "b" * 64

    # Both unset -> ok
    assert charter_stages.verify_stage_corpus_sha256({"name": "s7", "rl": {}}, {"id": "cb1"}) == []
    # Only one side set -> ok
    assert charter_stages.verify_stage_corpus_sha256(
        {"name": "s7", "rl": {"prompts_sha256": sha_v1}}, {"id": "cb1", "sha256": None}
    ) == []
    assert charter_stages.verify_stage_corpus_sha256(
        {"name": "s7", "rl": {}}, {"id": "cb1", "sha256": sha_v1}
    ) == []
    # Matching (case-insensitive) -> ok
    assert charter_stages.verify_stage_corpus_sha256(
        {"name": "s7", "rl": {"prompts_sha256": sha_v1.upper()}}, {"id": "cb1", "sha256": sha_v1}
    ) == []
    # Mismatch -> explicit error naming both hashes
    errs = charter_stages.verify_stage_corpus_sha256(
        {"name": "stage-7-rlvr", "rl": {"prompts_sha256": sha_v1}},
        {"id": "mcp-100m-stage4b-rlvr-10k", "sha256": sha_v2},
    )
    assert len(errs) == 1
    assert "mismatch" in errs[0]
    assert sha_v1[:16] in errs[0]
    assert sha_v2[:16] in errs[0]
