"""Unit tests for Top-100 MCP hardening in `grpo_torch.py` (Workstream 3)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from nothingup.kernel import grpo_torch  # noqa: E402


def test_reward_multi_turn_penalizes_extra_keys_against_expected_and_schema() -> None:
    expected = [{"name": "context7.query-docs", "arguments": {"context7CompatibleLibraryID": "/vercel/next.js", "mode": "code"}}]
    schemas = {
        "context7.query-docs": {
            "type": "object",
            "properties": {
                "context7CompatibleLibraryID": {"type": "string"},
                "topic": {"type": "string"},
                "mode": {"type": "string", "enum": ["code", "info"]},
            },
            "required": ["context7CompatibleLibraryID"],
        }
    }

    exact = (
        "<think>Fetch code docs.</think>"
        + f"<tool_call>{json.dumps(expected[0])}</tool_call>"
        + "<answer>Fetched.<end>"
    )
    with_extra = (
        "<think>Fetch code docs.</think>"
        + f'<tool_call>{json.dumps({"name": "context7.query-docs", "arguments": {"context7CompatibleLibraryID": "/vercel/next.js", "mode": "code", "hallucinated": True}})}</tool_call>'
        + "<answer>Fetched.<end>"
    )
    with_two_extras = (
        "<think>Fetch code docs.</think>"
        + f'<tool_call>{json.dumps({"name": "context7.query-docs", "arguments": {"context7CompatibleLibraryID": "/vercel/next.js", "mode": "code", "foo": 1, "bar": 2}})}</tool_call>'
        + "<answer>Fetched.<end>"
    )

    s_exact = grpo_torch.reward_multi_turn_tools(exact, expected, tool_schemas=schemas)
    s_one = grpo_torch.reward_multi_turn_tools(with_extra, expected, tool_schemas=schemas)
    s_two = grpo_torch.reward_multi_turn_tools(with_two_extras, expected, tool_schemas=schemas)

    assert s_exact == 1.0
    assert s_one == pytest.approx(0.85, abs=1e-6)
    assert s_two == pytest.approx(0.70, abs=1e-6)

    # Empty expected_args still penalizes undeclared schema keys when tool_schemas is provided
    s_empty_ok = grpo_torch.reward_multi_turn_tools(
        '<tool_call>{"name":"sqlite.list_tables","arguments":{}}</tool_call><answer>ok<end>',
        [{"name": "sqlite.list_tables", "arguments": {}}],
        tool_schemas={"sqlite.list_tables": {"type": "object", "properties": {}}},
    )
    s_empty_extra = grpo_torch.reward_multi_turn_tools(
        '<tool_call>{"name":"sqlite.list_tables","arguments":{"schema":"main"}}</tool_call><answer>ok<end>',
        [{"name": "sqlite.list_tables", "arguments": {}}],
        tool_schemas={"sqlite.list_tables": {"type": "object", "properties": {}}},
    )
    assert s_empty_ok == 1.0
    assert s_empty_extra == pytest.approx(0.85, abs=1e-6)


def test_per_item_tool_executor_validates_tool_schemas_before_mock() -> None:
    schema = {
        "type": "object",
        "properties": {
            "ids": {"type": "array", "items": {"type": "string"}},
            "vs_currencies": {"type": "array", "items": {"type": "string", "enum": ["usd", "aud", "eur"]}},
            "include_24hr_change": {"type": "boolean"},
        },
        "required": ["ids", "vs_currencies"],
    }
    ex = grpo_torch.PerItemToolExecutor([
        {
            "tool_schemas": {"coingecko.get_coin_price": schema},
            "tool_mocks": {"coingecko.get_coin_price": [{"bitcoin": {"usd": 99000}}]},
        }
    ])

    # Missing required field
    err_missing = ex.execute_for_prompt(0, {"name": "coingecko.get_coin_price", "arguments": {"ids": ["bitcoin"]}})
    assert "error" in err_missing and "missing vs_currencies" in err_missing["error"]

    # Unknown extra field
    err_extra = ex.execute_for_prompt(0, {"name": "coingecko.get_coin_price", "arguments": {"ids": ["bitcoin"], "vs_currencies": ["usd"], "currency": "usd"}})
    assert "error" in err_extra and "no field currency" in err_extra["error"]

    # Enum violation inside array
    err_enum = ex.execute_for_prompt(0, {"name": "coingecko.get_coin_price", "arguments": {"ids": ["bitcoin"], "vs_currencies": ["jpy"]}})
    assert "error" in err_enum and "vs_currencies" in err_enum["error"]

    # Valid call returns mock
    ok = ex.execute_for_prompt(0, {"name": "coingecko.get_coin_price", "arguments": {"ids": ["bitcoin"], "vs_currencies": ["usd"], "include_24hr_change": True}})
    assert ok == {"bitcoin": {"usd": 99000}}
    # Mock cursor was NOT consumed by the failed validation calls
    ok2 = ex.execute_for_prompt(0, {"name": "coingecko.get_coin_price", "arguments": {"ids": ["bitcoin"], "vs_currencies": ["aud"]}})
    assert ok2 == {"bitcoin": {"usd": 99000}}
