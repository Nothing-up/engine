"""Tests for Vast.ai `$/TFLOP` value ranking, stage spend cap guard, and `train_torch` helper re-exports."""

from __future__ import annotations

import pytest

from nothingup.viable.s1_operations.vast import check_stage_spend_cap, rank_offers_by_value


def test_rank_offers_by_value_filters_and_sorts_by_usd_per_tflop():
    offers = [
        {"id": 1, "dph_total": 1.00, "total_flops": 100.0, "reliability": 0.99},  # 0.010 $/TFLOP
        {"id": 2, "dph_total": 1.50, "total_flops": 300.0, "reliability": 0.98},  # 0.005 $/TFLOP (winner)
        {"id": 3, "dph_total": 2.50, "total_flops": 800.0, "reliability": 0.99},  # filtered by max_usd_per_hr
        {"id": 4, "dph_total": 0.80, "total_flops": 200.0, "reliability": 0.90},  # filtered by reliability
        {"id": 5, "dph_total": 0.60, "total_flops": 40.0, "reliability": 0.99},   # filtered by min_tflops
        {"id": 6, "dph_total": 1.00, "total_flops": 100.0, "reliability": 0.999}, # tie with id=1, higher rel wins
    ]
    ranked = rank_offers_by_value(offers, max_usd_per_hr=2.0, min_tflops=50.0, min_reliability=0.95)
    assert [o["id"] for o in ranked] == [2, 6, 1]
    assert ranked[0]["usd_per_tflop"] == pytest.approx(0.005)
    assert ranked[1]["usd_per_tflop"] == pytest.approx(0.010)


def test_rank_offers_by_value_accepts_normalized_offer_keys():
    offers = [
        {"offer_id": 10, "dph": 0.9, "tflops": 90.0, "reliability": 0.97},
        {"offer_id": 11, "dph": 0.8, "tflops": 160.0, "reliability": 0.96},
    ]
    ranked = rank_offers_by_value(offers, max_usd_per_hr=1.0)
    assert [o["offer_id"] for o in ranked] == [11, 10]


def test_check_stage_spend_cap_thresholds():
    uncapped = check_stage_spend_cap(500.0, None)
    assert uncapped == {"status": "ok", "spent_usd": 500.0, "spend_cap_usd": None, "remaining_usd": None}

    ok = check_stage_spend_cap(40.0, 100.0)
    assert ok["status"] == "ok"
    assert ok["remaining_usd"] == pytest.approx(60.0)

    warn = check_stage_spend_cap(85.0, 100.0)
    assert warn["status"] == "warn"
    assert warn["remaining_usd"] == pytest.approx(15.0)

    stop = check_stage_spend_cap(100.0, 100.0)
    assert stop["status"] == "stop"
    assert stop["remaining_usd"] == pytest.approx(0.0)

    zero_cap = check_stage_spend_cap(0.0, 0.0)
    assert zero_cap["status"] == "stop"


def test_train_torch_reexports_extracted_helpers():
    pytest.importorskip("torch")
    from nothingup.kernel import torch_ckpt_helpers, torch_eval_helpers, train_torch

    assert train_torch.save_torch_checkpoint is torch_ckpt_helpers.save_torch_checkpoint
    assert train_torch.verify_torch_checkpoint is torch_ckpt_helpers.verify_torch_checkpoint
    assert train_torch.write_training_receipt is torch_eval_helpers.write_training_receipt
    assert train_torch.run_torch_eval is torch_eval_helpers.run_torch_eval
    assert train_torch.score_torch_unread is torch_eval_helpers.score_torch_unread
