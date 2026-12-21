from __future__ import annotations

import json

from nothingup.eval import top100_mcp_eval
from nothingup.viable import charter_api, charter_stages, charter_store, flagship_claims, store
from nothingup.viable.s2_coordination import async_score


def test_claims_for_current_charter_unified_payload(monkeypatch):
    spec = {
        "optim": {"name": "adamw+muon", "precision": "bf16", "fp8": False, "z_loss": 0.0001},
        "model": {"layers": 25, "attn_gate": "softplus", "qk_norm": True, "value_residual": True},
        "checkpoint": {"every_minutes": 15},
    }
    receipt = {
        "optimizers": {"muon_tensors": 12},
        "parameter_dtypes": ["bfloat16"],
        "fp8": {"enabled": False},
        "z_loss": 0.0001,
        "layers": [{}] * 25,
        "switches": {"attn_gate": "softplus", "qk_norm": True, "value_residual": True},
    }

    monkeypatch.setattr(charter_store, "key_of", lambda size: size)
    monkeypatch.setattr(charter_store, "current_version", lambda size: 7)
    monkeypatch.setattr(
        store,
        "one",
        lambda sql, **kw: (
            {"run_id": "run-v7-1", "launch_id": "lnch-123", "charter_stage": 5, "status": "running"}
            if "fleet.runs" in sql
            else {"text": json.dumps(receipt)}
        ),
    )
    monkeypatch.setattr(
        charter_stages,
        "launch_row",
        lambda _id: {"spec": spec, "stage": 5, "charter_key": "100m", "charter_version": 7},
    )
    monkeypatch.setattr(
        store,
        "rows",
        lambda sql, **kw: (
            [{"ordinal": 5, "name": "stage5-sft", "gpu": "RTX 5090", "cards": 1}]
            if "charter_stage_summary" in sql
            else [{"metric": "top100_mcp", "value": 0.84}]
        ),
    )

    out = flagship_claims.claims_for_current_charter("100m")
    assert out["version"] == 7
    assert out["stage"] == 5
    assert out["launch_id"] == "lnch-123"
    assert out["state"] == "running"  # checkpoint_minutes has no receipt check -> running
    assert out["scores"] == {"top100_mcp": 0.84}
    assert out["stages"][0]["ordinal"] == 5
    assert any(c["key"] == "optimizer" and c["state"] == "verified" for c in out["claims"])

    api_res = charter_api.live_status("100m")
    assert api_res["available"] is True
    assert api_res["version"] == 7


def test_claims_for_current_charter_falls_back_to_upstream_verified_run(monkeypatch):
    spec = {
        "optim": {"name": "adamw", "precision": "bf16", "fp8": False, "z_loss": 0.0001},
        "model": {"layers": 25, "attn_gate": "softplus", "qk_norm": True, "value_residual": True},
        "checkpoint": {"every_minutes": 15},
    }
    receipt = {
        "optimizers": {"muon_tensors": 0},
        "parameter_dtypes": ["bfloat16"],
        "fp8": {"enabled": False},
        "z_loss": 0.0001,
        "layers": [{}] * 25,
        "switches": {"attn_gate": "softplus", "qk_norm": True, "value_residual": True},
    }

    monkeypatch.setattr(charter_store, "key_of", lambda size: size)
    monkeypatch.setattr(charter_store, "current_version", lambda size: 10)

    def _fake_one(sql: str, **kw):
        if "charter_version = :v" in sql:
            return None  # No run directly launched under v10 yet
        if "charter_version <= :v" in sql:
            return {
                "run_id": "run-s3",
                "launch_id": "d4d37ec6c2bb999c632b373ee34f9fca344f5eee",
                "charter_stage": 3,
                "charter_version": 6,
                "status": "running",
            }
        return {"text": json.dumps(receipt)}

    monkeypatch.setattr(store, "one", _fake_one)
    monkeypatch.setattr(
        charter_stages,
        "launch_row",
        lambda _id: {"spec": spec, "stage": 3, "charter_key": "100m", "charter_version": 6},
    )
    monkeypatch.setattr(
        store,
        "rows",
        lambda sql, **kw: (
            [{"ordinal": 5, "name": "sft-v7", "gpu": "RTX 5090", "cards": 1}]
            if "charter_stage_summary" in sql
            else []
        ),
    )

    out = flagship_claims.claims_for_current_charter("100m")
    assert out["version"] == 10
    assert out["inherited_from_version"] == 6
    assert out["stage"] == 3
    assert out["launch_id"] == "d4d37ec6c2bb999c632b373ee34f9fca344f5eee"
    assert any(c["key"] == "optimizer" and c["value"] == "adamw" and c["state"] == "verified" for c in out["claims"])


def test_charter_api_live_status_handles_store_down(monkeypatch):
    def _boom(_size: str = "100m"):
        raise store.StoreDown("db unreachable")

    monkeypatch.setattr(flagship_claims, "claims_for_current_charter", _boom)
    res = charter_api.live_status("100m")
    assert res["available"] is False
    assert res["state"] == "unavailable"
    assert res["claims"] == []


def test_score_checkpoint_and_gate_integrates_top100_and_stage_gate():
    sample_items = top100_mcp_eval.build_top100_mcp_eval()[:2]

    def _runner(item: dict) -> str:
        exp = item["expected_calls"]
        calls = "".join(f"<tool_call>{json.dumps(c)}</tool_call>" for c in exp)
        return f"{calls}<answer>{item.get('gold_answer') or 'Done'}</answer><end>"

    res = async_score.score_checkpoint_and_gate(
        "run-s1",
        5000,
        "/tmp/step-5000/ema.safetensors",
        stage_ordinal=1,
        scores_override={"niah_8k": 0.75, "uuid_4k": 0.9},
        auto_advance=False,
        eval_runner=_runner,
        items=sample_items,
    )
    assert res["stage"] == 1
    assert res["top100_mcp"] is not None
    assert res["top100_mcp"]["accuracy"] == 1.0
    assert res["scores"]["top100_mcp"] == 1.0
    assert res["gate"]["passed"] is True
    assert res["gate"]["action"] == "hold"  # auto_advance defaults to False
    assert res["gate"]["next_stage"] == 2
