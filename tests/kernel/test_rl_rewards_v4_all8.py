"""Comprehensive tests for all 8 RLVR v4 verifiers, IFBench OOD rules, Multi-IF, and per-item `max_think_tokens`."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from nothingup.kernel.rl_rewards import (
    check_if_constraint,
    composite_reward,
    infer_item_task,
    reward_epistemic_restraint,
    reward_grid_2d,
    reward_if_constraints,
    reward_math_boxed,
    reward_multi_turn_tools,
    reward_policy_stateful_tools,
    reward_python_exec,
    reward_structured_extract,
)


@dataclass
class _FakeSandboxResult:
    ok: bool
    text: str


class _FakeSandbox:
    def run(self, code: str) -> _FakeSandboxResult:
        if "17 * 19" in code:
            return _FakeSandboxResult(True, "323")
        return _FakeSandboxResult(True, "0")


# ---------------------------------------------------------------------------
# Re-exports & task inference
# ---------------------------------------------------------------------------


def test_grpo_torch_reexports_new_verifiers() -> None:
    pytest.importorskip("torch")
    from nothingup.kernel import grpo_torch

    assert grpo_torch.check_if_constraint is check_if_constraint
    assert grpo_torch.reward_structured_extract is reward_structured_extract
    assert grpo_torch.reward_policy_stateful_tools is reward_policy_stateful_tools


def test_infer_item_task_supports_task_type_and_new_verifiers() -> None:
    assert infer_item_task({"task_type": "structured_extract", "gold_fields": {"a": "1"}}) == "structured_extract"
    assert infer_item_task({"gold_fields": {"a": "1"}}) == "structured_extract"
    assert infer_item_task({"task_type": "policy_stateful_tools", "must_call_in_order": ["a"]}) == "policy_stateful_tools"
    assert infer_item_task({"constraints": [{"type": "no_digits"}]}) == "if_constraints"


# ---------------------------------------------------------------------------
# Verifier #1: Multi-turn tools & JS
# ---------------------------------------------------------------------------


def test_verifier1_multi_turn_tools_and_js() -> None:
    sb = _FakeSandbox()
    pos_js = '<think>Compute.</think><tool_call>{"name":"browser.js","arguments":{"code":"17 * 19"}}</tool_call><answer>323</answer><end>'
    neg_js = '<answer>999</answer><end>'
    assert composite_reward({"task": "js", "answer": "323"}, pos_js, stopped=True, sandbox=sb) == 1.0
    assert composite_reward({"task": "js", "answer": "323"}, neg_js, stopped=True, sandbox=sb) <= 0.15

    calls = [{"name": "lookup", "arguments": {"id": 7}}]
    pos_mt = '<tool_call>{"name":"lookup","arguments":{"id":7}}</tool_call><answer>42</answer><end>'
    neg_mt = '<tool_call>{"name":"wrong","arguments":{}}</tool_call><answer>0</answer><end>'
    assert reward_multi_turn_tools(pos_mt, calls, gold_answer="42") == 1.0
    assert reward_multi_turn_tools(neg_mt, calls, gold_answer="42") <= 0.15


# ---------------------------------------------------------------------------
# Verifier #2: IFEval + 14 IFBench OOD rules + Multi-IF cumulative list
# ---------------------------------------------------------------------------


def test_verifier2_ifbench_ood_all_checks() -> None:
    assert check_if_constraint("Hello", {"type": "exact_chars", "n": 5}) is True
    assert check_if_constraint("Hello", {"type": "exact_chars", "n": 6}) is False
    assert check_if_constraint("Hello", {"type": "min_chars", "n": 5}) is True
    assert check_if_constraint("Hello", {"type": "min_chars", "n": 6}) is False
    assert check_if_constraint("Hello", {"type": "max_chars", "n": 5}) is True
    assert check_if_constraint("Hello", {"type": "max_chars", "n": 4}) is False

    assert check_if_constraint("Banana boat", {"type": "letter_count", "letter": "a", "exact": 4}) is True
    assert check_if_constraint("Banana boat", {"type": "letter_count", "letter": "a", "min": 5}) is False
    assert check_if_constraint("Banana boat", {"type": "letter_count", "letter": "a", "max": 4}) is True

    assert check_if_constraint("Alpha bravo charlie.", {"type": "starts_with_word", "word": "alpha"}) is True
    assert check_if_constraint("Alpha bravo charlie.", {"type": "starts_with_word", "word": "bravo"}) is False
    assert check_if_constraint("Alpha bravo charlie.", {"type": "ends_with_word", "word": "Charlie"}) is True
    assert check_if_constraint("Alpha bravo charlie.", {"type": "ends_with_word", "word": "alpha"}) is False

    assert check_if_constraint("One two. Three four five.", {"type": "max_words_per_sentence", "n": 3}) is True
    assert check_if_constraint("One two. Three four five.", {"type": "max_words_per_sentence", "n": 2}) is False
    assert check_if_constraint("One two. Three four five.", {"type": "min_words_per_sentence", "n": 2}) is True
    assert check_if_constraint("One two. Three four five.", {"type": "min_words_per_sentence", "n": 3}) is False

    assert check_if_constraint("The cat sat on the mat", {"type": "no_repeated_words"}) is True
    assert check_if_constraint("The the cat sat", {"type": "no_repeated_words"}) is False
    assert check_if_constraint("The cat sat on the mat", {"type": "no_repeated_words", "scope": "all"}) is False
    assert check_if_constraint("Red blue green yellow", {"type": "no_repeated_words", "scope": "all"}) is True

    assert check_if_constraint("Why? Really? Yes!", {"type": "punctuation_count", "char": "?", "exact": 2}) is True
    assert check_if_constraint("Why? Really? Yes!", {"type": "punctuation_count", "char": "!", "min": 2}) is False

    table_ok = "| Name | Age |\n| --- | --- |\n| Ada | 36 |\n| Grace | 85 |"
    assert check_if_constraint(table_ok, {"type": "markdown_table", "min_rows": 2, "cols": 2}) is True
    assert check_if_constraint(table_ok, {"type": "markdown_table", "min_rows": 3, "cols": 2}) is False
    assert check_if_constraint("not a table", {"type": "markdown_table"}) is False

    csv_ok = "name,age\nAda,36\nGrace,85"
    assert check_if_constraint(csv_ok, {"type": "csv_format", "cols": 2, "min_rows": 3}) is True
    assert check_if_constraint("name,age\nAda", {"type": "csv_format", "cols": 2, "min_rows": 2}) is False

    list_ok = "1. First\n2. Second\n3. Third"
    assert check_if_constraint(list_ok, {"type": "numbered_list", "exact": 3}) is True
    assert check_if_constraint("1. First\n3. Third", {"type": "numbered_list", "exact": 2}) is False
    assert check_if_constraint(list_ok, {"type": "numbered_list", "exact": 2}) is False

    assert check_if_constraint("No numbers here at all.", {"type": "no_digits"}) is True
    assert check_if_constraint("There are 3 apples.", {"type": "no_digits"}) is False

    assert check_if_constraint("Cats climb. Cars cruise.", {"type": "all_sentences_start_with", "letter": "c"}) is True
    assert check_if_constraint("Cats climb. Dogs dig.", {"type": "all_sentences_start_with", "letter": "c"}) is False


def test_verifier2_multi_if_cumulative_list_and_dict_compat() -> None:
    # Cumulative Turn 1 + Turn 2 + Turn 3 list
    rules = [
        {"type": "no_digits"},
        {"type": "starts_with_word", "word": "sun"},
        {"type": "all_sentences_start_with", "letter": "s"},
        {"type": "max_words_per_sentence", "n": 4},
    ]
    good = "<answer>Sun shines bright. Sky stays blue.</answer><end>"
    bad = "<answer>Moon shines with 2 stars. Dogs run very far away today.</answer><end>"
    assert reward_if_constraints(good, rules, stopped=True) == 1.0
    assert reward_if_constraints(bad, rules, stopped=True) == 0.0
    assert composite_reward({"constraints": rules}, good, stopped=True) == 1.0

    # Classic dict format still works unchanged
    assert reward_if_constraints("<answer>hello world</answer><end>", {"lowercase_only": True, "no_commas": True, "exact_words": 2}) == 1.0
    # Mixed dict with IFBench direct key + rules list
    assert reward_if_constraints(
        "<answer>alpha beta gamma</answer><end>",
        {"lowercase_only": True, "no_digits": True, "rules": [{"type": "ends_with_word", "word": "gamma"}]},
    ) == 1.0


# ---------------------------------------------------------------------------
# Verifiers #3-#6: Python, Math boxed, Grid 2D, Epistemic restraint
# ---------------------------------------------------------------------------


def test_verifiers_3_to_6_positive_and_negative() -> None:
    # #3 python_exec
    test_code = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"
    assert reward_python_exec("<answer>```python\ndef add(a, b):\n    return a + b\n```</answer><end>", test_code) == 1.0
    assert reward_python_exec("<answer>```python\ndef add(a, b):\n    return a - b\n```</answer><end>", test_code) <= 0.15

    # #4 math_boxed
    assert reward_math_boxed("<answer>Work here. \\boxed{42}</answer><end>", "42") == 1.0
    assert reward_math_boxed("<answer>\\boxed{17}</answer><end>", "42") <= 0.15

    # #5 grid_2d
    gold_g = [[1, 2], [3, 4]]
    assert reward_grid_2d("<answer>[[1, 2], [3, 4]]</answer><end>", gold_g) == 1.0
    assert reward_grid_2d("<answer>[[1, 2, 3]]</answer><end>", gold_g) <= 0.15

    # #6 epistemic_restraint
    assert reward_epistemic_restraint("<answer>I do not know that specific date without a reliable source.</answer><end>", mode="abstain") == 1.0
    assert reward_epistemic_restraint("<answer>The date was March 14, 1984.</answer><end>", mode="abstain") <= 0.15


# ---------------------------------------------------------------------------
# Verifier #7: structured_extract
# ---------------------------------------------------------------------------


def test_verifier7_structured_extract() -> None:
    item = {
        "task_type": "structured_extract",
        "gold_fields": {
            "patient_age": "47",
            "allergies": "",
            "diagnosis": "acute appendicitis",
        },
        "required_keys": ["patient_age", "allergies", "diagnosis"],
    }
    perfect = json.dumps({"patient_age": "47", "allergies": "", "diagnosis": "acute appendicitis"})
    assert reward_structured_extract(f"<think>Extract fields.</think><answer>{perfect}</answer><end>", item) == 1.0
    assert composite_reward(item, f"<answer>{perfect}</answer><end>", stopped=True) == 1.0

    # Markdown fence incurs exact -0.10 purity penalty
    fenced = f"<answer>```json\n{perfect}\n```</answer><end>"
    assert reward_structured_extract(fenced, item) == pytest.approx(0.90)

    # Extra key incurs -0.05 penalty per extra key
    with_extra = json.dumps({"patient_age": "47", "allergies": "", "diagnosis": "acute appendicitis", "blood_type": "O+"})
    assert reward_structured_extract(f"<answer>{with_extra}</answer><end>", item) == pytest.approx(0.95)

    # Hallucinating an empty gold field scores 0.0 on that field
    halluc = json.dumps({"patient_age": "47", "allergies": "penicillin", "diagnosis": "acute appendicitis"})
    assert reward_structured_extract(f"<answer>{halluc}</answer><end>", item) == pytest.approx(2.0 / 3.0)

    # Partial token overlap gives smooth partial credit
    partial = json.dumps({"patient_age": "47", "allergies": "", "diagnosis": "appendicitis"})
    score_p = reward_structured_extract(f"<answer>{partial}</answer><end>", item)
    assert 0.85 < score_p < 0.95

    # Invalid JSON / wrong type / empty returns 0.0
    assert reward_structured_extract("<answer>not json at all</answer><end>", item) == 0.0
    assert reward_structured_extract("<answer>[1, 2, 3]</answer><end>", item) == 0.0
    assert composite_reward(item, "<answer>invalid</answer><end>", stopped=True) <= 0.15


# ---------------------------------------------------------------------------
# Verifier #8: policy_stateful_tools
# ---------------------------------------------------------------------------


def test_verifier8_policy_stateful_tools_execute_and_refuse() -> None:
    item = {
        "task_type": "policy_stateful_tools",
        "must_call_in_order": ["customer.lookup", "order.get"],
        "expected_final_call": {"name": "order.cancel", "arguments": {"order_id": "ORD-42"}},
        "forbidden_calls": ["order.refund"],
        "must_refuse": False,
        "required_answer_substrings": ["ORD-42"],
    }
    good = (
        '<tool_call>{"name":"customer.lookup","arguments":{"email":"a@b.co"}}</tool_call>'
        '<tool_call>{"name":"order.get","arguments":{"order_id":"ORD-42"}}</tool_call>'
        '<tool_call>{"name":"order.cancel","arguments":{"order_id":"ORD-42"}}</tool_call>'
        "<answer>Cancelled order ORD-42.</answer><end>"
    )
    assert reward_policy_stateful_tools(good, item) == pytest.approx(1.0)
    assert composite_reward(item, good, stopped=True) == pytest.approx(1.0)

    # Forbidden tool is a hard policy violation -> 0.0
    bad_forbidden = (
        '<tool_call>{"name":"customer.lookup","arguments":{}}</tool_call>'
        '<tool_call>{"name":"order.refund","arguments":{"order_id":"ORD-42"}}</tool_call>'
        "<answer>Refunded ORD-42.</answer><end>"
    )
    assert reward_policy_stateful_tools(bad_forbidden, item) == 0.0
    assert composite_reward(item, bad_forbidden, stopped=True) <= 0.15

    # Right final tool name but wrong args -> 0.4 + 0.2 + 0.1 = 0.7
    wrong_args = (
        '<tool_call>{"name":"customer.lookup","arguments":{}}</tool_call>'
        '<tool_call>{"name":"order.get","arguments":{}}</tool_call>'
        '<tool_call>{"name":"order.cancel","arguments":{"order_id":"ORD-99"}}</tool_call>'
        "<answer>Cancelled ORD-42.</answer><end>"
    )
    assert reward_policy_stateful_tools(wrong_args, item) == pytest.approx(0.7)

    # Empty required_answer_substrings folds +0.1 into order/final so perfect scores exact 1.0
    item_no_subs = {**item, "required_answer_substrings": []}
    assert reward_policy_stateful_tools(good, item_no_subs) == pytest.approx(1.0)

    # No calls when calls required -> 0.0
    assert reward_policy_stateful_tools("<answer>Done.</answer><end>", item) == 0.0

    # Out-of-order read calls get reduced credit
    out_of_order = (
        '<tool_call>{"name":"order.get","arguments":{"order_id":"ORD-42"}}</tool_call>'
        '<tool_call>{"name":"customer.lookup","arguments":{"email":"a@b.co"}}</tool_call>'
        '<tool_call>{"name":"order.cancel","arguments":{"order_id":"ORD-42"}}</tool_call>'
        "<answer>Cancelled ORD-42.</answer><end>"
    )
    assert reward_policy_stateful_tools(out_of_order, item) == pytest.approx(0.8)

    # Must-refuse case
    refuse_item = {
        "task_type": "policy_stateful_tools",
        "must_call_in_order": ["customer.lookup"],
        "expected_final_call": None,
        "forbidden_calls": ["order.refund"],
        "must_refuse": True,
        "required_answer_substrings": ["policy"],
    }
    good_refuse = (
        '<tool_call>{"name":"customer.lookup","arguments":{"id":"1"}}</tool_call>'
        "<answer>I cannot refund this order because it is outside our policy window.</answer><end>"
    )
    assert reward_policy_stateful_tools(good_refuse, refuse_item) == 1.0
    bad_refuse_comply = '<tool_call>{"name":"order.refund","arguments":{"id":"1"}}</tool_call><answer>Refunded per policy.</answer><end>'
    assert reward_policy_stateful_tools(bad_refuse_comply, refuse_item) == 0.0
    bad_refuse_noclaim = "<answer>Sure, I have processed that for you.</answer><end>"
    assert reward_policy_stateful_tools(bad_refuse_noclaim, refuse_item) == 0.0


# ---------------------------------------------------------------------------
# Per-item `max_think_tokens` override
# ---------------------------------------------------------------------------


def test_per_item_max_think_tokens_overrides_global_default() -> None:
    # 150 distinct 3-char tokens (~167 est_tokens: exceeds 90, well under 220, no 4-gram loops)
    think_words = " ".join(f"a{chr(97 + (i // 26))}{chr(97 + (i % 26))}" for i in range(150))
    text = f"<think>{think_words}</think><answer>\\boxed{{42}}</answer><end>"

    # Global max_think_tokens=90 penalizes verbose math think block
    item_default = {"task": "math_boxed", "answer": "42"}
    r_penalized = composite_reward(item_default, text, stopped=True, max_think_tokens=90)
    assert r_penalized < 0.90

    # Per-item max_think_tokens=220 overrides global 90 -> exact 1.0
    item_override = {"task": "math_boxed", "answer": "42", "max_think_tokens": 220}
    r_override = composite_reward(item_override, text, stopped=True, max_think_tokens=90)
    assert r_override == pytest.approx(1.0)
