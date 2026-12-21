"""Unit tests ensuring `reward_exact_answer` and `reward_js_execution` strip `</answer>` cleanly."""

from __future__ import annotations

from dataclasses import dataclass

from nothingup.kernel.rl_rewards import (
    composite_reward,
    reward_exact_answer,
    reward_js_execution,
)


@dataclass
class _FakeSandboxResult:
    ok: bool
    text: str


class _FakeSandbox:
    def run(self, code: str) -> _FakeSandboxResult:
        if "90 * 70 + 33" in code:
            return _FakeSandboxResult(True, "6333")
        return _FakeSandboxResult(True, "0")


def test_reward_exact_answer_strips_closing_answer_tag() -> None:
    assert reward_exact_answer("<answer>6333</answer><end>", "6333") == 1.0
    assert reward_exact_answer("<answer>6333<end>", "6333") == 1.0
    assert reward_exact_answer("<think>calc</think><answer>  6,333. </answer><eos>", "6333") == 1.0
    assert reward_exact_answer("<answer>wrong</answer><end>", "6333") == 0.0


def test_reward_js_execution_scores_one_with_closing_answer_tag() -> None:
    sb = _FakeSandbox()
    text = (
        '<think>Evaluate via browser.js.</think>'
        '<tool_call>{"name":"browser.js","arguments":{"code":"90 * 70 + 33"}}</tool_call>'
        "<answer>6333</answer><end>"
    )
    assert reward_js_execution(text, "6333", sandbox=sb) == 1.0
    item = {"task": "js", "answer": "6333"}
    assert composite_reward(item, text, stopped=True, sandbox=sb, max_think_tokens=90) == 1.0
