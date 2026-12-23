"""Unit tests for the flagship 10-lantern evaluators, HF parity `use_cache` fix, and Postgres score lookup."""

from __future__ import annotations

import shutil

import pytest

from nothingup.eval.benchmarks import flagship_100m_gate as gate
from nothingup.viable import flagship_claims as fc


def test_js_assisted_math_sandbox_and_scoring() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    res = gate.run_js_sandbox("(17 + 25) * 3", timeout_s=10.0)
    assert res["ok"] is True, res
    assert res["result"] == 126

    items = gate.build_js_assisted_math_eval(n_items=6, seed=42)
    assert len(items) == 6

    def perfect_runner(item: dict) -> str:
        return (
            f'<tool_call>{{"name":"js.eval","arguments":{{"code":"{item["gold_str"]}"}}}}</tool_call>\n'
            f'<tool_response>{{"ok":true,"result":{item["gold_str"]}}}</tool_response>\n'
            f'The final answer is {item["gold_str"]}.'
        )

    rep = gate.evaluate_js_assisted_math(perfect_runner, items=items)
    assert rep["accuracy"] == 1.0
    assert rep["tool_used_rate"] == 1.0
    assert rep["passed"] == 6


def test_think_budget_tokens_and_loop_detection() -> None:
    items = gate.build_think_budget_eval(n_items=4)
    responses = [
        "<think>Multiply 65 by 3 to get 195, then 80 by 2 to get 160, sum 355.</think>355 km.",
        "<think>step one check value step one check value step one check value step one check value</think>42",
        "Direct answer with no think block.",
        "<think>Short plan here.</think>Done.",
    ]
    it_iter = iter(responses)

    class _FakeTok:
        def encode(self, s: str) -> list[int]:
            return s.split()

    rep = gate.evaluate_think_budget(lambda _item: next(it_iter), tokenizer=_FakeTok(), items=items)
    assert rep["n"] == 4
    assert rep["loop_count"] == 1
    assert rep["think_loop_rate"] == pytest.approx(0.25)
    assert rep["think_present_rate"] == pytest.approx(0.75)
    assert rep["think_median_tokens"] == pytest.approx(16.0)


def test_flagship_claims_lantern_lookup_preserves_benchmark_key(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_rows = [
        {"benchmark_key": "bfcl-v4", "metric": "live_simple", "value": 0.30},
        {"benchmark_key": "bfcl-v4", "metric": "multi_turn", "value": 0.0},
        {"benchmark_key": "bfcl-v4", "metric": "irrelevance", "value": 0.10},
        {"benchmark_key": "js-assisted-math", "metric": "js_assisted_math", "value": 0.45},
        {"benchmark_key": "think-budget", "metric": "think_median_tokens", "value": 42.0},
        {"benchmark_key": "think-budget", "metric": "think_loop_rate", "value": 0.0},
        {"benchmark_key": "webgpu-q4", "metric": "webgpu_q4_mb", "value": 96.83},
        {"benchmark_key": "hf-parity", "metric": "hf_parity_max_abs_diff", "value": 5.15e-5},
        {"benchmark_key": "mcp-schema-needle", "metric": "recall", "value": 1.0},
        {"benchmark_key": "top100-mcp", "metric": "pass_rate", "value": 0.35},
    ]
    monkeypatch.setattr(fc.store, "rows", lambda *_a, **_kw: fake_rows)
    scores = fc._safe_latest_scores("fake-run")
    lanterns = {l["key"]: l for l in fc._lantern_readings(scores)}
    assert all(l["value"] is not None for l in lanterns.values())
    assert lanterns["schema_needle_recall"]["passed"] is True
    assert lanterns["hf_parity_max_abs_diff"]["passed"] is True
    assert lanterns["think_median_tokens"]["passed"] is True
    assert lanterns["think_loop_rate"]["passed"] is True
    assert lanterns["webgpu_q4_mb"]["passed"] is False


def test_nothingup_gdn_config_has_use_cache_default() -> None:
    pytest.importorskip("transformers")
    from nothingup.kernel.hf_nothingup_gdn import NothingUpGDNConfig

    cfg = NothingUpGDNConfig()
    assert cfg.use_cache is True
    cfg_off = NothingUpGDNConfig(use_cache=False)
    assert cfg_off.use_cache is False
