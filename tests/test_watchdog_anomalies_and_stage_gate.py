"""Workstream 4 tests: AnomalyDetector triggers/no-false-positives, hardware inheritance, and stage gate."""

from __future__ import annotations

import math

import pytest

from nothingup.viable import charter_stages
from nothingup.viable.s1_operations.watchdog import AnomalyDetector
from nothingup.viable.s2_coordination.stage_gate import evaluate_stage_gate


def test_anomaly_detector_nan_and_inf_loss_trigger_immediately():
    det = AnomalyDetector(warmup_steps=100)
    assert det.feed(step=1, loss=math.nan) == "anomaly:nan_loss"
    det2 = AnomalyDetector(warmup_steps=100)
    assert det2.feed(step=1, loss=math.inf) == "anomaly:nan_loss"


def test_anomaly_detector_loss_divergence_trigger():
    det = AnomalyDetector(divergence_delta=0.35, divergence_strikes=3)
    for s in range(1, 5):
        assert det.feed(step=s, loss=2.0) is None
    assert det.feed(step=5, loss=2.5) is None  # strike 1
    assert det.feed(step=6, loss=2.6) is None  # strike 2
    assert det.feed(step=7, loss=2.7) == "anomaly:loss_divergence"  # strike 3


def test_anomaly_detector_grad_explosion_trigger():
    det = AnomalyDetector(grad_floor=50.0, grad_factor=10.0, grad_strikes=5)
    for s in range(1, 6):
        assert det.feed(step=s, loss=2.0 - s * 0.01, grad_norm=1.0) is None
    for s in range(6, 10):
        assert det.feed(step=s, loss=1.9 - s * 0.01, grad_norm=60.0) is None
    assert det.feed(step=10, loss=1.7, grad_norm=65.0) == "anomaly:grad_explosion"


def test_anomaly_detector_throughput_drop_trigger():
    det = AnomalyDetector(slow_fraction=0.65, slow_strikes=3)
    for s in range(1, 5):
        assert det.feed(step=s, loss=2.0 - s * 0.02, tokens_per_s=100_000.0) is None
    assert det.feed(step=5, loss=1.9, tokens_per_s=50_000.0) is None
    assert det.feed(step=6, loss=1.88, tokens_per_s=48_000.0) is None
    assert det.feed(step=7, loss=1.86, tokens_per_s=45_000.0) == "anomaly:throughput_drop"


def test_anomaly_detector_loss_stall_trigger():
    det = AnomalyDetector(stall_window=5, stall_tol=1e-5)
    for s in range(1, 5):
        assert det.feed(step=s, loss=1.5) is None
    assert det.feed(step=5, loss=1.5 + 1e-6) == "anomaly:loss_stall"


def test_anomaly_detector_no_false_positives_during_warmup_eval_and_noisy_descent():
    det = AnomalyDetector(warmup_steps=10, divergence_delta=0.35, divergence_strikes=3, stall_window=20)
    # Wild warmup spikes & low warmup throughput -> ignored
    for s in range(10):
        assert det.feed(step=s, loss=10.0 - s * 0.7, grad_norm=200.0, tokens_per_s=10_000.0) is None
    # Eval pauses/dips -> ignored
    assert det.feed(step=10, loss=9.9, grad_norm=999.0, tokens_per_s=1.0, is_eval=True) is None
    # Normal noisy descent with occasional single-step spike -> healthy
    losses = [2.5, 2.45, 2.75, 2.38, 2.35, 2.31, 2.60, 2.28, 2.22, 2.19, 2.16, 2.12, 2.10, 2.05]
    for i, lv in enumerate(losses, start=10):
        assert det.feed(step=i, loss=lv, grad_norm=1.5 + (i % 3) * 0.4, tokens_per_s=95_000.0 + (i % 4) * 2000) is None


def test_charter_stage_launch_inherits_hardware_profile_and_allows_override(monkeypatch, tmp_path):
    captured: dict = {}

    fake_row = {
        "run_id": "run-abc",
        "launch_id": "launch-abc",
        "charter_stage": 5,
        "spec": {"name": "s5-sft", "model": {"preset": "100m"}},
    }
    monkeypatch.setattr(charter_stages, "create_launch_row", lambda *_a, **_kw: fake_row)
    monkeypatch.setattr(
        charter_stages,
        "stage",
        lambda *_a, **_kw: {"gpu": "RTX 5090", "cards": 1, "max_usd_per_hr": 0.9, "spend_cap_usd": 20.0},
    )

    from nothingup.viable import charter_render

    def fake_write(spec, **_kw):
        captured["spec"] = dict(spec)
        return tmp_path / "spec.yaml", True

    monkeypatch.setattr(charter_render, "write", fake_write)

    # Inherit stage defaults when gpu/cards omitted
    charter_stages.launch("100m", 7, 5)
    assert captured["spec"]["gpu"] == "RTX 5090"
    assert captured["spec"]["cards"] == 1

    # Explicit override wins
    charter_stages.launch("100m", 7, 5, gpu="H100 SXM", cards=2)
    assert captured["spec"]["gpu"] == "H100 SXM"
    assert captured["spec"]["cards"] == 2


def test_evaluate_stage_gate_stages_1_3_5_7():
    # Stage 1 pass (default hold) vs auto_advance
    s1_pass = evaluate_stage_gate(1, {"niah_8k": 0.70, "uuid_4k": 5.0 / 6.0})
    assert s1_pass["passed"] is True
    assert s1_pass["next_stage"] == 2
    assert s1_pass["action"] == "hold"

    s1_auto = evaluate_stage_gate(1, {"niah_8k": 0.70, "uuid_4k": 1.0}, auto_advance=True)
    assert s1_auto["passed"] is True
    assert s1_auto["action"] == "advance"

    s1_fail = evaluate_stage_gate(1, {"niah_8k": 0.50, "uuid_4k": 1.0}, auto_advance=True)
    assert s1_fail["passed"] is False
    assert s1_fail["action"] == "hold"
    assert "NIAH 8k Recall" in s1_fail["failed_checks"]

    # Stage 3 pass & fail
    s3_ok = evaluate_stage_gate(
        3, {"q4_uuid_4k": 1.0, "q4_prose_delta_pct": 0.3, "qat_embeddings_rounded": True}, auto_advance=True
    )
    assert s3_ok["passed"] is True and s3_ok["next_stage"] == 4 and s3_ok["action"] == "advance"

    s3_bad = evaluate_stage_gate(
        3, {"q4_uuid_4k": 1.0, "q4_prose_delta_pct": 0.9, "qat_embeddings_rounded": False}
    )
    assert s3_bad["passed"] is False
    assert "Q4 Prose Drift (%)" in s3_bad["failed_checks"]
    assert "QAT Embeddings Rounded" in s3_bad["failed_checks"]

    # Stage 5 pass & fail
    s5_ok = evaluate_stage_gate(5, {"assistant_mask_verified": True, "bfcl_live_improved": True}, auto_advance=True)
    assert s5_ok["passed"] is True and s5_ok["next_stage"] == 6 and s5_ok["action"] == "advance"

    s5_bad = evaluate_stage_gate(5, {"assistant_mask_verified": False, "bfcl_live_improved": True})
    assert s5_bad["passed"] is False

    # Stage 7 delegates to evaluate_flagship_100m_gate(..., require_top100_mcp=True)
    s7_missing_mcp = evaluate_stage_gate(
        7,
        {
            "bfcl_live": 0.70,
            "bfcl_multiturn": 0.40,
            "bfcl_irrelevance": 0.80,
            "js_assisted_math": 0.80,
            "think_median_tokens": 50,
            "think_loop_rate": 0.01,
            "webgpu_q4_mb": 60.0,
            "hf_parity_max_abs_diff": 1e-4,
            "schema_needle_recall": 0.95,
            "commercial_clean": True,
        },
        auto_advance=True,
    )
    assert s7_missing_mcp["passed"] is False
    assert "Top-100 Real MCP Eval" in s7_missing_mcp["failed_checks"]

    s7_ok = evaluate_stage_gate(
        7,
        {
            "bfcl_live": 0.75,
            "bfcl_multiturn": 0.60,
            "bfcl_irrelevance": 0.85,
            "js_assisted_math": 0.80,
            "think_median_tokens": 50,
            "think_loop_rate": 0.01,
            "webgpu_q4_mb": 60.0,
            "hf_parity_max_abs_diff": 1e-4,
            "schema_needle_recall": 0.95,
            "top100_mcp": 0.85,
            "commercial_clean": True,
        },
        auto_advance=True,
    )
    assert s7_ok["passed"] is True
    assert s7_ok["next_stage"] is None
    assert s7_ok["action"] == "release"

    with pytest.raises(ValueError, match="unsupported stage_ordinal"):
        evaluate_stage_gate(2, {})
