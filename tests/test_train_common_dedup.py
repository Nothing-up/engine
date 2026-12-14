"""Regression tests for shared train_common schedule helpers and split viable modules."""

from __future__ import annotations

import math

from nothingup.kernel import step_mlx, train_common
from nothingup.viable import (
    fleet,
    fleet_catalog,
    fleet_expeditions,
    liberty_audit,
    liberty_machine,
    liberty_policy_checks,
)
from nothingup.viable.s2_coordination import lane_daemon, lanes


def test_step_mlx_shares_train_common_helpers():
    for name in (
        "lr_at",
        "micro_rows",
        "scaffold_weight",
        "scaffold_weights",
        "scaffold_on",
        "probe_windows",
        "probe_at",
        "pull_idle",
        "offline_evaluators",
        "prune_plan",
        "latest_checkpoint",
    ):
        assert getattr(step_mlx, name) is getattr(train_common, name), f"{name} drifted between step_mlx and train_common"


def test_lr_at_cosine_wsd_and_wsd_slope():
    cos_opt = {"lr": 1e-3, "warmup_steps": 10, "min_lr_ratio": 0.1, "schedule": "cosine"}
    assert math.isclose(train_common.lr_at(0, 100, cos_opt), 1e-4)
    assert math.isclose(train_common.lr_at(9, 100, cos_opt), 1e-3)
    assert math.isclose(train_common.lr_at(100, 100, cos_opt), 1e-4)

    wsd_slope = {"lr": 1e-3, "warmup_steps": 10, "min_lr_ratio": 0.1, "schedule": "wsd-slope", "cooldown": 0.2}
    # At mid-plateau, wsd-slope glides smoothly between 1.0*lr and 0.5*lr
    mid = train_common.lr_at(45, 100, wsd_slope)
    assert 5e-4 < mid < 1e-3
    assert math.isclose(train_common.lr_at(100, 100, wsd_slope), 1e-4)


def test_split_viable_modules_reexport_symbols():
    assert fleet.STARS is fleet_catalog.STARS
    assert fleet.TRICKS is fleet_catalog.TRICKS
    assert fleet.EXPEDITIONS is fleet_expeditions.EXPEDITIONS
    assert liberty_machine.Policy is liberty_policy_checks.Policy
    assert liberty_machine.audit is liberty_audit.audit
    assert lanes._run_loop is lane_daemon._run_loop
