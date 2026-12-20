"""Tests for the commercial-clean 100M Universal Multi-Turn Tool + Micro-Reasoning Synthesizer."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from nothingup.corpus.universal_agent_100m import (
    DEFAULT_PROTOCOL,
    MAX_MICRO_THINK_TOKENS,
    generate_rlvr_pack,
    generate_sft_episodes,
    write_agent_100m_pack,
)

_GLAIVE_REFUSAL_RE = re.compile(
    r"functions provided|current capabilities are limited|unable to perform external tasks|as an ai\b",
    re.IGNORECASE,
)


def test_sft_episodes_enforce_canonical_grammar_diversity_and_direct_answers() -> None:
    rows = generate_sft_episodes(1000, seed=42, ontology_share=0.30)
    assert len(rows) == 1000

    ont_share = sum(1 for r in rows if r["source_family"] == "ontology_v2_mcp") / len(rows)
    assert 0.22 <= ont_share <= 0.38, f"Expected ~30% Ontology v2 MCP share, got {ont_share:.2%}"

    abstain_share = sum(1 for r in rows if r["mode"] == "restraint_abstain") / len(rows)
    assert abstain_share >= 0.16, f"Expected ~20% restraint share, got {abstain_share:.2%}"

    direct_qa = [r for r in rows if r["mode"] == "tools_present_direct_answer"]
    assert len(direct_qa) >= 150, f"Expected ~22% tools_present_direct_answer, got {len(direct_qa)}"
    for r in direct_qa:
        assert "<tools>" in r["text"] and "browser.read_page" in r["text"]
        assert "<tool_call>" not in r["text"]
        assert r["tool_calls"] == []
        assert not _GLAIVE_REFUSAL_RE.search(r["answer"]), f"refusal leaked into direct answer: {r['answer']!r}"

    no_think_direct = [r for r in rows if r["mode"] == "direct_lookup_no_think"]
    assert no_think_direct and all(not r["has_think"] for r in no_think_direct)

    chains = [r for r in rows if r["mode"] == "multi_turn_chain"]
    assert chains and all(r["num_turns"] >= 2 for r in chains)

    parallels = [r for r in rows if r["mode"] == "parallel_calls"]
    assert parallels and all(r["text"].count("<tool_call>") >= 2 for r in parallels)

    recoveries = [r for r in rows if r["mode"] == "error_recovery"]
    assert recoveries and all('"error":' in r["text"] and r["num_turns"] == 2 for r in recoveries)

    path_counts: Counter[str] = Counter()
    for r in rows:
        txt = r["text"]
        assert r["licence"] == "apache-2.0"
        assert r["commercial_ok"] is True
        assert r["voice"] == "neutral-global"
        assert r["protocol"] == DEFAULT_PROTOCOL == "plain"
        assert r["num_tools_declared"] >= 5
        # Canonical chat.ts wire grammar checks
        assert txt.startswith("<tools>\n[") and "\n</tools>\n<question>" in txt
        assert "</question>\n<answer>" in txt
        assert txt.endswith("</answer><end>")
        assert '"inputSchema"' not in txt
        assert '"type":"function"' not in txt
        if r["mode"] in ("restraint_abstain", "tools_present_direct_answer"):
            assert "<tool_call>" not in txt
        else:
            assert "<tool_call>" in txt and "</answer><end>\n<tool_response>" in txt
            assert "</tool_response>\n<answer>" in txt
        assert r["think_tokens_est"] <= MAX_MICRO_THINK_TOKENS * max(1, r["num_turns"])
        for p in set(re.findall(r"/(?:docs|guides|specs|rfcs|runbooks|notes|architecture|api|manuals|playbooks|reference|workspace)/[A-Za-z0-9_./-]+", txt)):
            path_counts[p] += 1

    # No single path should be over-memorised (and /docs/gdn-q4 must not appear)
    assert path_counts.get("/docs/gdn-q4", 0) == 0
    if path_counts:
        top_path, top_n = path_counts.most_common(1)[0]
        assert top_n <= 10, f"Path {top_path!r} repeated {top_n} times in 1,000 episodes (>1%)"


def test_rlvr_pack_and_disk_export(tmp_path: Path) -> None:
    items = generate_rlvr_pack(120, seed=99)
    assert len(items) == 120
    for it in items:
        assert it["task"] == "multi_turn_tools"
        assert it["max_think_tokens"] == MAX_MICRO_THINK_TOKENS
        assert it["commercial_ok"] is True
        assert "<tools>\n[" in it["prompt"]
        assert it["prompt"].endswith("</question>\n")
        if it["mode"] == "restraint_abstain":
            assert it["expected_calls"] == []
            assert it["restraint_mode"] in ("abstain", "clarify")
        elif it["mode"] == "tools_present_direct_answer":
            assert it["expected_calls"] == []
            assert it["restraint_mode"] == "direct_answer"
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
