"""Unit tests for the continuous 100M-7B Simple Scratch planner, dynamic Library allocator, and spec_compose."""

from __future__ import annotations

from nothingup.corpus import library_tree
from nothingup.viable import scratch_planner, spec_compose


def test_awaiting_sources_are_fully_sorted():
    assert library_tree.AWAITING == {}
    assert library_tree.tree_problems() == []
    assert library_tree.rule_problems() == []
    for src in ("fineweb-edu", "wikipedia-en-2026", "wikipedia-en", "wikipedia-simple", "dolma3-longmino-synth"):
        assert src in library_tree.PACKED_FALLBACK_RULES
    for src in library_tree.CLASSIFIABLE_AWAITING:
        assert src in library_tree.DEFAULT_BOOKCASE_BY_SOURCE


def test_synthesize_hull_across_100m_to_7b():
    for target in (100_000_000, 175_000_000, 250_000_000, 500_000_000, 1_000_000_000, 2_000_000_000, 3_000_000_000, 7_000_000_000):
        hull = scratch_planner.synthesize_hull(target)
        m = hull["model"]
        assert m["width"] % 128 == 0
        assert m["layers"] >= 25 and m["layers"] % 5 == 0
        assert m["head_dim"] == 128
        assert m["attn_gate"] == "softplus"
        assert m["value_residual"] is True
        assert hull["optim"]["name"] == "adamw"
        assert "muon" not in hull["optim"]
        assert hull["ffn_hidden"] % 128 == 0
        assert m["positions"] == "nope"
        assert "deltanet:neg_eigval" in m["pattern"]
        assert abs(hull["actual_params"] - target) / target < 0.25

    h100 = scratch_planner.synthesize_hull(100_000_000)
    assert h100["model"]["layers"] == 25
    assert h100["model"]["width"] == 512
    assert h100["model"]["heads"] == 4
    assert h100["model"]["kv_heads"] == 2
    assert h100["ffn_hidden"] == 1408


def test_competitive_token_budgets_decrease_tpp_with_scale():
    b_100m = scratch_planner.competitive_token_budgets(100_000_000)
    b_1b = scratch_planner.competitive_token_budgets(1_000_000_000)
    b_7b = scratch_planner.competitive_token_budgets(7_000_000_000)

    assert b_100m["chinchilla"]["tokens_per_param"] == 20
    assert b_100m["competitive"]["tokens_per_param"] == 1000
    assert b_1b["competitive"]["tokens_per_param"] == 800
    assert b_7b["competitive"]["tokens_per_param"] == 350
    assert b_100m["competitive"]["tokens"] < b_1b["competitive"]["tokens"] < b_7b["competitive"]["tokens"]


def _sample_tree() -> dict:
    return {
        "wings": [
            {
                "key": "english",
                "name": "English",
                "rooms": [
                    {
                        "key": "australian-english",
                        "name": "Australian English",
                        "bookcases": [
                            {"key": "literature", "name": "Australian literature", "commercial_tokens": 90_000_000, "research_tokens": 90_000_000},
                            {"key": "web", "name": "The Australian web", "commercial_tokens": 6_900_000_000, "research_tokens": 6_900_000_000},
                        ],
                    }
                ],
            },
            {
                "key": "skills",
                "name": "Skills",
                "rooms": [
                    {
                        "key": "code",
                        "name": "Code",
                        "bookcases": [
                            {"key": "python", "name": "Python", "commercial_tokens": 200_000_000, "research_tokens": 200_000_000},
                        ],
                    }
                ],
            },
        ]
    }


def test_allocator_trims_surplus_english_for_small_model_preserving_curated():
    # 100M model at Chinchilla 20x = 2B total tokens, English only -> 2B budget vs 6.99B English stock
    plan = scratch_planner.allocate_library(
        _sample_tree(),
        target_tokens=2_000_000_000,
        licence="commercial",
        purposes=["general-assistant"],
        selected_wings=["english"],
    )
    eng = plan["wings"][0]
    assert eng["status"] == "trimmed"
    assert eng["allocated_tokens"] == 2_000_000_000
    bcs = {b["bookcase_key"]: b for b in eng["bookcases"]}
    # Small curated shelf included whole at 1.0x; bulk web shelf sampled to exact remainder
    assert bcs["english/australian-english/literature"]["state"] == "included"
    assert bcs["english/australian-english/literature"]["allocated_tokens"] == 90_000_000
    assert bcs["english/australian-english/web"]["state"] == "sampled"
    assert bcs["english/australian-english/web"]["allocated_tokens"] == 1_910_000_000


def test_allocator_reports_gap_honestly_at_4x_ceiling():
    plan = scratch_planner.allocate_library(
        _sample_tree(),
        target_tokens=500_000_000_000,
        licence="commercial",
        purposes=["coding"],
        selected_wings=["english", "skills"],
    )
    assert plan["has_gap"] is True
    assert plan["gap_notice"] is not None
    assert plan["allocated_tokens"] == plan["available_4x_tokens"]


def test_spec_compose_continuous_scratch():
    spec = spec_compose.compose(
        {
            "target_params": 1_000_000_000,
            "target_tokens": 800_000_000_000,
            "purposes": ["coding", "tool-calling"],
            "domain_tags": ["robotics"],
            "licence": "commercial",
            "compute_tier": "balanced",
            "from_scratch": True,
            "name": "wallaby-1b",
        }
    )
    assert spec["scratch"] is True
    assert spec["model"]["layers"] == 25
    assert spec["model"]["width"] == 1664
    assert spec["data"]["target_tokens"] == 800_000_000_000
    assert spec["data"]["domain_tags"] == ["robotics"]
    assert len(spec["phases"]) == 3
    assert spec["phases"][2]["until_tokens"] == 800_000_000_000

    desc = spec_compose.describe({"target_params": 1_000_000_000, "licence": "commercial", "from_scratch": True})
    assert desc["sailable"] is True
    assert desc["quotes"]["selected_quote"]["train_tokens"] > 0


def test_control_tokens_respect_tool_calling_and_reasoning_toggles():
    both = scratch_planner.control_tokens_for("nothingup-qwen3", tool_calling=True, reasoning=True)
    assert "<tool_call>" in both and "<think>" in both

    tools_only = scratch_planner.control_tokens_for("nothingup-qwen3", tool_calling=True, reasoning=False)
    assert "<tool_call>" in tools_only and "<think>" not in tools_only

    reasoning_only = scratch_planner.control_tokens_for("gemma", tool_calling=False, reasoning=True)
    assert "<thought>" in reasoning_only and "<start_function_call>" not in reasoning_only

    spec = spec_compose.compose(
        {
            "target_params": 100_000_000,
            "licence": "commercial",
            "tool_calling": False,
            "reasoning": True,
            "control_token_standard": "chatml",
            "from_scratch": True,
            "name": "chatml-think-100m",
        }
    )
    assert "<|im_start|>" in spec["tokeniser"]["symbols"]
    assert "<think>" in spec["tokeniser"]["symbols"]
    assert "<tool_call>" not in spec["tokeniser"]["symbols"]
    assert spec["data"]["tool_calling"] is False
    assert spec["data"]["reasoning"] is True


def test_quotes_and_stage_split_follow_ned_kelly() -> None:
    hull = scratch_planner.synthesize_hull(100_000_000)
    q = scratch_planner.estimate_continuous_quotes(params=hull["actual_params"], target_tokens=100_000_000_000)
    sel = q["selected_quote"]
    assert abs(sel["tok_per_sec"] - 340_000) < 5_000
    assert 160 < sel["total_usd"] < 175
    assert scratch_planner.stage_bounds(100_000_000_000) == (62_000_000_000, 88_000_000_000, 100_000_000_000)
