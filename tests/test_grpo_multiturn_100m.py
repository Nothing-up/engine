"""Unit & integration tests for multi-turn per-item RLVR, micro-reasoning budget, and 100M flagship gate."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nothingup.corpus.universal_agent_100m import generate_rlvr_pack  # noqa: E402
from nothingup.eval.flagship_100m_gate import (  # noqa: E402
    build_schema_needle_eval,
    evaluate_flagship_100m_gate,
    score_schema_needle_response,
)
from nothingup.kernel import grpo_torch  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402


class _TinyTok:
    eos_id = 2

    def __init__(self) -> None:
        self._vocab = ["<pad>", "<bos>", "<end>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<answer>"]
        self._to_id = {t: i for i, t in enumerate(self._vocab)}

    def encode(self, text: str) -> list[int]:
        if text in self._to_id:
            return [self._to_id[text]]
        ids = []
        for ch in text[:24]:
            ids.append(10 + (ord(ch) % 50))
        return ids or [10]

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if 0 <= i < len(self._vocab):
                out.append(self._vocab[i])
            else:
                out.append("x")
        return "".join(out)


def test_reward_think_budget_penalises_overflow_loops_and_unclosed() -> None:
    crisp = "<think>Check customer ID via crm.find_customer then fetch open tickets.</think><answer>Done.<end>"
    assert grpo_torch.reward_think_budget(crisp, max_think_tokens=100) == 0.0

    # Overflow (> 100 tokens)
    verbose = "<think>" + " ".join(f"step{i}" for i in range(180)) + "</think><answer>Done.<end>"
    pen_over = grpo_torch.reward_think_budget(verbose, max_think_tokens=100)
    assert pen_over <= -0.15

    # Classic small-model CoT spiral loop
    looping = "<think>" + ("Wait let me reconsider the tool name again. " * 12) + "</think><answer>Done.<end>"
    pen_loop = grpo_torch.reward_think_budget(looping, max_think_tokens=100)
    assert pen_loop <= -0.35

    # Unclosed <think>
    unclosed = "<think>Starting plan and never closing"
    assert grpo_torch.reward_think_budget(unclosed, max_think_tokens=100) <= -0.25


def test_reward_multi_turn_tools_and_per_item_executor() -> None:
    items = generate_rlvr_pack(20, seed=17)
    chain_item = next(it for it in items if it["mode"] == "multi_turn_chain")
    abstain_item = next(it for it in items if it["mode"] == "restraint_abstain")

    # Perfect multi-turn trace scores 1.0
    calls_txt = "".join(f"<tool_call>{grpo_torch.json.dumps(c)}</tool_call>" for c in chain_item["expected_calls"])
    good_trace = f"<think>Execute sequence.</think>{calls_txt}<answer>{chain_item['gold_answer']}<end>"
    assert grpo_torch.composite_reward(chain_item, good_trace, stopped=True) == 1.0

    # Abstain: clean refusal = 1.0, hallucinated call = 0.0
    clean_refusal = "<think>No matching tool.</think><answer>I cannot perform this action without a declared tool.<end>"
    bad_halluc = '<tool_call>{"name":"bank.transfer","arguments":{"amount":4500}}</tool_call><answer>Transferred.<end>'
    assert grpo_torch.composite_reward(abstain_item, clean_refusal, stopped=True) >= 0.9
    assert grpo_torch.composite_reward(abstain_item, bad_halluc, stopped=True) <= 0.15

    # PerItemToolExecutor isolates mocks per prompt and runs JS sandbox fallback
    fake_sandbox = lambda code: "42" if "21" in code else "0"  # noqa: E731
    ex = grpo_torch.PerItemToolExecutor(
        [
            {"tool_mocks": {"fx.get_rate": [{"rate": 1.52}]}},
            {"tool_mocks": {"fx.get_rate": [{"rate": 0.91}]}},
        ],
        sandbox=fake_sandbox,
    )
    assert ex.execute_for_prompt(0, {"name": "fx.get_rate", "arguments": {}}, traj_idx=0) == {"rate": 1.52}
    assert ex.execute_for_prompt(1, {"name": "fx.get_rate", "arguments": {}}, traj_idx=1) == {"rate": 0.91}
    assert ex.execute_for_prompt(0, {"name": "browser.js", "arguments": {"code": "21 * 2"}}, traj_idx=0) == {"result": "42"}


def test_grpo_step_torch_on_mini_option_c_with_per_item_executor() -> None:
    torch.manual_seed(3)
    m = {
        "family": "gpt",
        "preset": "100m",
        "vocab": 64,
        "width": 32,
        "layers": 5,
        "heads": 2,
        "kv_heads": 1,
        "head_dim": 16,
        "context": 64,
        "norm": "rmsnorm",
        "qk_norm": True,
        "positions": "nope",
        "feed_forward": "swiglu",
        "ffn_ratio": 2.0,
        "value_residual": True,
        "attn_gate": "softplus",
        "layout": [
            {"mixer": "deltanet", "feed_forward": "swiglu", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "deltanet", "feed_forward": "swiglu", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "deltanet", "feed_forward": "swiglu", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "deltanet", "feed_forward": "swiglu", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "attention", "feed_forward": "swiglu", "positions": "nope", "head_dim": 16},
        ],
    }
    model = registry.build(
        "gpt", "100m", 64, 64, "nope", backend="torch", kv_heads=1, layers=5, width=32, heads=2, **registry.hull_switches(m)
    )
    opt = grpo_torch.PostTrainOptimizer(model, lr=1e-4)
    tok = _TinyTok()
    cfg = grpo_torch.GRPOConfig(group_size=2, max_new=12, ppo_epochs=1, kl_beta=0.0, max_think_tokens=80)
    ex = grpo_torch.PerItemToolExecutor([{"tool_mocks": {"a": [{"ok": True}]}}, {"tool_mocks": {"b": [{"ok": True}]}}])

    # Vary reward by length so group variance > 0 and backward runs cleanly
    stats = grpo_torch.grpo_step_torch(
        model,
        None,
        opt,
        [[1, 10, 11], [1, 12, 13]],
        lambda pi, comp, done: (len(set(comp)) / 10.0) + (0.1 * pi),
        cfg,
        context=64,
        stop_ids={2},
        tok=tok,
        tool_executor=ex,
        max_turns=2,
    )
    assert "reward_mean" in stats
    assert isinstance(stats["loss"], float)


def test_flagship_100m_graduation_gate() -> None:
    passing = evaluate_flagship_100m_gate(
        {
            "bfcl_live": 0.78,
            "bfcl_multiturn": 0.62,
            "bfcl_irrelevance": 0.88,
            "js_assisted_math": 0.84,
            "think_median_tokens": 52.0,
            "think_loop_rate": 0.005,
            "webgpu_q4_mb": 61.4,
            "hf_parity_max_abs_diff": 2.4e-5,
            "schema_needle_recall": 0.95,
            "commercial_clean": True,
        }
    )
    assert passing["passed"] is True
    assert passing["failed_checks"] == []

    # The 20-tool reading is a required check: absent is a failure, never a reason to omit it.
    missing_needle = {
        "bfcl_live": 0.78,
        "bfcl_multiturn": 0.62,
        "bfcl_irrelevance": 0.88,
        "js_assisted_math": 0.84,
        "think_median_tokens": 52.0,
        "think_loop_rate": 0.005,
        "webgpu_q4_mb": 61.4,
        "hf_parity_max_abs_diff": 2.4e-5,
        "commercial_clean": True,
    }
    absent = evaluate_flagship_100m_gate(missing_needle)
    assert absent["passed"] is False
    assert "20-Tool Schema Needle Recall" in absent["failed_checks"]

    failing = evaluate_flagship_100m_gate({"bfcl_live": 0.40, "commercial_clean": False})
    assert failing["passed"] is False
    assert "BFCL v4 Live Tool Calling" in failing["failed_checks"]
    assert "100% Commercial-Clean Library Provenance" in failing["failed_checks"]

    needle_items = build_schema_needle_eval(n_items=6, n_tools=20, context_filler_sentences=12, seed=5)
    assert len(needle_items) == 6
    it0 = needle_items[0]
    assert it0["n_tools"] == 20
    good_resp = f"<think>Found exact reference.</think><tool_call>{grpo_torch.json.dumps(it0['expected_call'])}</tool_call><answer>Done.<end>"
    assert score_schema_needle_response(it0, good_resp)["passed"] is True
    bad_resp = '<tool_call>{"name":"wrong.tool","arguments":{}}</tool_call>'
    assert score_schema_needle_response(it0, bad_resp)["passed"] is False
