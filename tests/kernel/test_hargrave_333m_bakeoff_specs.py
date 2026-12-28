"""Pre-flight contract tests for Hargrave 333M (20L x 1024w) Upgraded Plan B bake-off specs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "make_hargrave_333m_bakeoff.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("make_hargrave_333m_bakeoff", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hargrave_333m_upgraded_plan_b_preflight() -> None:
    pytest.importorskip("torch")
    mod = _load_mod()

    # 1. All 4 Phase 0 DataDecide/Olmix 100M proxy specs validate cleanly (1.5B tokens)
    p0 = {k: mod.build_phase0_proxy_spec(k) for k in mod.PHASE0_CANDIDATE_MIXES}
    rep_p0 = mod.audit_specs(p0, check_iso_param=False)
    assert rep_p0["ok"], rep_p0["errors"]
    for k, sp in p0.items():
        assert rep_p0["arms"][k]["tc128_aligned"] is True
        assert sp["phases"][1]["until_tokens"] == 1_500_000_000

    # 2. Blind Spot #3: All 9 LR micro-checks (mHC, LatentMoE, GDN-2 x 0.7x/1.0x/1.4x, 150M tok) validate cleanly
    lrm = {
        f"{arm}_{m}": mod.build_lr_micro_spec(arm, m)
        for arm in mod.LR_MICRO_ARMS
        for m in mod.LR_MICRO_MULTIPLIERS
    }
    rep_lr = mod.audit_specs(lrm, check_iso_param=False)
    assert rep_lr["ok"], rep_lr["errors"]
    assert len(lrm) == 9
    for sp in lrm.values():
        assert sp["phases"][1]["until_tokens"] == 150_000_000

    # 3. All 7 Round 1 arms + Stage B validate, stay <= 340M, iso-param within 3%, and 128-TC aligned
    r1_keys = [
        "arm0-control-gdn", "arm1-kda-attnres", "arm2-mhc-kda", "arm3-latentmoe-gdn",
        "arm4-path-fox-gdn", "arm5-loglinear-lookouts", "arm6-gdn2-lookouts",
    ]
    r1 = {k: mod.build_hargrave_333m_round1_spec(k) for k in r1_keys}
    sb = mod.build_hargrave_333m_round1_spec(
        "stageb-kl-combo", stable_tokens=6_800_000_000, total_tokens=8_000_000_000
    )
    rep_333 = mod.audit_specs({**r1, "stageb-kl-combo": sb}, check_iso_param=True)
    assert rep_333["ok"], rep_333["errors"]
    for k, info in rep_333["arms"].items():
        assert info["total_params"] <= 340_000_000, f"{k} exceeds 340M"
        assert info["inference_params"] <= 335_000_000, f"{k} deploy params exceed 335M"
        assert info["tc128_aligned"] is True, f"{k} failed TC-128 alignment"

    # 4. Invariant parity + Blind Spot #1 (4K/8K zero-shot NIAH) & #2 (task_bpb) + Mind-Science
    ref = r1["arm0-control-gdn"]
    for k, sp in r1.items():
        assert sp["seed"] == ref["seed"] == 42, k
        assert sp["model"]["layers"] == 20 and sp["model"]["width"] == 1024, k
        assert sp["tokeniser"]["id"] == ref["tokeniser"]["id"], k
        assert sp["data"] == ref["data"], k
        assert sp["eval"]["evaluators"] == ref["eval"]["evaluators"], k
        for req in ("niah_bpb", "task_bpb", "attractors", "kombine", "heads_v2"):
            assert req in sp["eval"]["evaluators"], (k, req)
        assert sp["eval"]["options"]["niah_bpb"]["extrap_contexts"] == [4096, 8192], k
        assert sp["phases"][0]["until_tokens"] == 2_550_000_000, k
        assert sp["phases"][1]["until_tokens"] == 3_000_000_000, k
        assert sp["checkpoint"]["save_plateau"] is True, k

    # 5. Plan B Round 2 (2.55B -> 8.0B = 1.20x Chinchilla) trunk-resume spec validates cleanly
    r2 = mod.build_hargrave_333m_round2_spec(
        "arm6-gdn2-lookouts",
        parent_run="333m@hargrave-r1-arm6-gdn2-lookouts-s42",
        parent_step=4864,
        lr_mult=1.4,
    )
    rep_r2 = mod.audit_specs({"arm6-gdn2-lookouts": r2}, check_iso_param=True)
    assert rep_r2["ok"], rep_r2["errors"]
    assert r2["seeded_from"] == {
        "run": "333m@hargrave-r1-arm6-gdn2-lookouts-s42",
        "step": 4864,
        "use_ema": False,
    }
    assert r2["phases"][1]["until_tokens"] == 5_450_000_000
