"""Pre-flight contract tests for Hargrave 400M Phase 0 + Option B Successive-Halving bakeoff specs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "make_hargrave_400m_bakeoff.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("make_hargrave_400m_bakeoff", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hargrave_phase0_and_option_b_round1_round2_stageb_preflight() -> None:
    pytest.importorskip("torch")
    mod = _load_mod()

    # 1. All 4 Phase 0 DataDecide/Olmix 100M proxy specs validate cleanly
    p0 = {k: mod.build_phase0_proxy_spec(k) for k in mod.PHASE0_CANDIDATE_MIXES}
    rep_p0 = mod.audit_specs(p0, check_iso_param=False)
    assert rep_p0["ok"], rep_p0["errors"]
    for info in rep_p0["arms"].values():
        assert info["tc128_aligned"] is True

    # 2. All 7 Round 1 arms + Stage B validate, stay <= 400M, are iso-param within 3%, and are 128-TC aligned
    r1_keys = [
        "arm0-control-gdn", "arm1-kda-attnres", "arm2-mhc-kda", "arm3-latentmoe-gdn",
        "arm4-path-fox-gdn", "arm5-loglinear-lookouts", "arm6-gdn2-lookouts",
    ]
    r1 = {k: mod.build_hargrave_round1_spec(k) for k in r1_keys}
    sb = mod.build_hargrave_round1_spec("stageb-kl-combo", stable_tokens=12_750_000_000, total_tokens=15_000_000_000)
    rep_400m = mod.audit_specs({**r1, "stageb-kl-combo": sb}, check_iso_param=True)
    assert rep_400m["ok"], rep_400m["errors"]
    for k, info in rep_400m["arms"].items():
        assert info["total_params"] <= 400_000_000, f"{k} exceeds 400M"
        assert info["tc128_aligned"] is True, f"{k} failed TC-128 alignment"

    # 3. Lock invariant parity across all 7 Round 1 arms (identical seed, data, tokeniser, evals, WSD trunk)
    ref = r1["arm0-control-gdn"]
    for k, sp in r1.items():
        assert sp["seed"] == ref["seed"] == 42, k
        assert sp["tokeniser"]["id"] == ref["tokeniser"]["id"], k
        assert sp["data"] == ref["data"], k
        assert sp["eval"]["evaluators"] == ref["eval"]["evaluators"], k
        assert "attractors" in sp["eval"]["evaluators"], k
        assert "kombine" in sp["eval"]["evaluators"], k
        assert "heads_v2" in sp["eval"]["evaluators"], k
        assert sp["phases"][0]["until_tokens"] == 4_250_000_000, k
        assert sp["phases"][1]["until_tokens"] == 5_000_000_000, k
        assert sp["checkpoint"]["save_plateau"] is True, k

    # 4. Option B Round 2 trunk-resume spec validates cleanly
    r2 = mod.build_hargrave_round2_spec(
        "arm1-kda-attnres",
        parent_run="400m@hargrave-r1-arm1-kda-attnres-s42",
        parent_step=8106,
    )
    rep_r2 = mod.audit_specs({"arm1-kda-attnres": r2}, check_iso_param=True)
    assert rep_r2["ok"], rep_r2["errors"]
    assert r2["seeded_from"] == {
        "run": "400m@hargrave-r1-arm1-kda-attnres-s42",
        "step": 8106,
        "use_ema": False,
    }
