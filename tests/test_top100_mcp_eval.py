"""Unit tests for the held-out Top-100 Real MCP evaluation benchmark (Workstream 4)."""

from __future__ import annotations

import json
from pathlib import Path

from nothingup.eval.flagship_100m_gate import evaluate_flagship_100m_gate
from nothingup.eval.top100_mcp_eval import (
    N_ITEMS,
    SLICE_NAMES,
    build_top100_mcp_eval,
    eval_overlap_markers,
    evaluate_top100_mcp,
    score_top100_mcp_item,
)


def _perfect_response(item: dict) -> str:
    calls = "".join(f"<tool_call>{json.dumps(c)}</tool_call>" for c in item["expected_calls"])
    ans = item["gold_answer"] or "I cannot perform that action with the connected tools."
    return f"<think>Plan.</think>{calls}<answer>{ans}<end>"


def test_top100_eval_structure_and_provenance() -> None:
    items = build_top100_mcp_eval()
    assert len(items) == N_ITEMS == 100
    assert len({it["server"] for it in items}) == 100
    for s in SLICE_NAMES:
        assert sum(1 for it in items if it["slice"] == s) == 20
    assert all(it["license"] == "Apache-2.0" and it["commercial_clean"] is True for it in items)
    # Long extraction responses should genuinely exceed 4k chars
    long_items = [it for it in items if it.get("mode") == "long_extract"]
    assert len(long_items) == 10
    for it in long_items:
        body = it["prompt"].split("<tool_response>", 1)[1].split("</tool_response>", 1)[0]
        assert len(body) >= 4000


def test_top100_eval_scoring_and_strict_extra_key_rejection() -> None:
    items = build_top100_mcp_eval()
    report = evaluate_top100_mcp(_perfect_response, items)
    assert report["accuracy"] == 1.0
    assert report["extra_key_rejections"] == 0
    assert report["commercial_clean"] is True
    assert all(v == 1.0 for v in report["slices"].values())

    # Inject an undeclared extra argument key into a strict_schema item
    strict_it = next(it for it in items if it["slice"] == "strict_schema")
    bad_call = dict(strict_it["expected_calls"][0])
    bad_call["arguments"] = {**bad_call["arguments"], "extra_undeclared_key": "nope"}
    res = score_top100_mcp_item(strict_it, f"<tool_call>{json.dumps(bad_call)}</tool_call><answer>done<end>")
    assert res["passed"] is False
    assert res["extra_keys"] >= 1

    # Abstention item fails if model hallucinates any tool call
    abs_it = next(it for it in items if it.get("mode") == "abstain")
    res_abs = score_top100_mcp_item(abs_it, '<tool_call>{"name":"zip_archive.read_local_meta","arguments":{"name":"x"}}</tool_call><answer>done<end>')
    assert res_abs["passed"] is False


def test_gate_integration_backward_compatible_and_top100_gated() -> None:
    base = {
        "bfcl_live": 0.80,
        "bfcl_multiturn": 0.65,
        "bfcl_irrelevance": 0.90,
        "js_assisted_math": 0.85,
        "think_median_tokens": 45.0,
        "think_loop_rate": 0.005,
        "webgpu_q4_mb": 62.0,
        "hf_parity_max_abs_diff": 1e-5,
        "schema_needle_recall": 0.95,
        "commercial_clean": True,
    }
    assert evaluate_flagship_100m_gate(base)["passed"] is True
    assert evaluate_flagship_100m_gate(base, require_top100_mcp=True)["passed"] is False
    assert "Top-100 Real MCP Eval" in evaluate_flagship_100m_gate(base, require_top100_mcp=True)["failed_checks"]
    assert evaluate_flagship_100m_gate({**base, "top100_mcp": 0.60})["passed"] is False
    assert evaluate_flagship_100m_gate({**base, "top100_mcp": 0.82}, require_top100_mcp=True)["passed"] is True


def test_zero_overlap_with_training_catalog_and_generated_packs_if_present() -> None:
    items = build_top100_mcp_eval()
    markers = eval_overlap_markers(items)
    assert len(markers) >= 100
    root = Path(__file__).resolve().parents[2] / "charter-v6" / "top100"
    for fname in ("stage4_sft_top100_25k.jsonl", "stage4_simpo_top100_5k.jsonl", "rlvr_top100_3k.jsonl"):
        p = root / fname
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8").lower()
        hits = [m for m in markers if m in text]
        assert hits == [], f"Overlap detected between {fname} and held-out eval: {hits[:5]}"
