"""Tests for the commercial-clean 100M Universal Multi-Turn Tool + Micro-Reasoning Synthesizer."""

from __future__ import annotations

import json
from pathlib import Path

from nothingup.corpus.universal_agent_100m import (
    MAX_MICRO_THINK_TOKENS,
    generate_rlvr_pack,
    generate_sft_episodes,
    write_agent_100m_pack,
)


def test_sft_episodes_enforce_70_30_split_restraint_and_micro_think_budget() -> None:
    rows = generate_sft_episodes(400, seed=42, ontology_share=0.30)
    assert len(rows) == 400

    ont_share = sum(1 for r in rows if r["source_family"] == "ontology_v2_mcp") / len(rows)
    assert 0.22 <= ont_share <= 0.38, f"Expected ~30% Ontology v2 MCP share, got {ont_share:.2%}"

    abstain_share = sum(1 for r in rows if r["mode"] == "restraint_abstain") / len(rows)
    assert abstain_share >= 0.18, f"Expected ~25% restraint share, got {abstain_share:.2%}"

    no_think_direct = [r for r in rows if r["mode"] == "direct_lookup_no_think"]
    assert no_think_direct and all(not r["has_think"] for r in no_think_direct)

    chains = [r for r in rows if r["mode"] == "multi_turn_chain"]
    assert chains and all(r["num_turns"] >= 2 for r in chains)

    parallels = [r for r in rows if r["mode"] == "parallel_calls"]
    assert parallels and all(r["text"].count("<tool_call>") >= 2 for r in parallels)

    recoveries = [r for r in rows if r["mode"] == "error_recovery"]
    assert recoveries and all('"error":' in r["text"] and r["num_turns"] == 2 for r in recoveries)

    for r in rows:
        assert r["licence"] == "apache-2.0"
        assert r["commercial_ok"] is True
        assert r["voice"] == "neutral-global"
        assert r["num_tools_declared"] >= 6
        assert "<tools>" in r["text"] and "</tools>" in r["text"]
        assert "<question>" in r["text"] and "<answer>" in r["text"] and "<end>" in r["text"]
        if r["mode"] == "restraint_abstain":
            assert "<tool_call>" not in r["text"]
        else:
            assert "<tool_call>" in r["text"] and "<tool_response>" in r["text"]
        assert r["think_tokens_est"] <= MAX_MICRO_THINK_TOKENS * max(1, r["num_turns"])


def test_rlvr_pack_and_disk_export(tmp_path: Path) -> None:
    items = generate_rlvr_pack(120, seed=99)
    assert len(items) == 120
    for it in items:
        assert it["task"] == "multi_turn_tools"
        assert it["max_think_tokens"] == MAX_MICRO_THINK_TOKENS
        assert it["commercial_ok"] is True
        assert "<tools>" in it["prompt"]
        if it["mode"] == "restraint_abstain":
            assert it["expected_calls"] == []
            assert it["restraint_mode"] in ("abstain", "clarify")
        else:
            assert len(it["expected_calls"]) >= 1
            for c in it["expected_calls"]:
                assert c["name"] in it["tool_mocks"]

    summary = write_agent_100m_pack(tmp_path / "pack", sft_n=50, rlvr_n=25, seed=7)
    assert summary["sft_count"] == 50
    assert summary["rlvr_count"] == 25
    assert (tmp_path / "pack" / "sft_universal_agent_100m.jsonl").is_file()
    assert (tmp_path / "pack" / "rlvr_universal_agent_100m.jsonl").is_file()
    manifest = json.loads((tmp_path / "pack" / "manifest.json").read_text())
    assert manifest["licence"] == "apache-2.0"
