"""Unit tests for the deterministic Draft-07 `json_schema_strict` RLVR verifier.

Covers:
1. `validate_json_schema_strict` across boolean schemas, `$ref` (definitions, $defs, `#`,
   RFC 6901 `~1`/`~0` unescaping, cycle/depth guard), `const`/`enum` (bool vs int),
   `type`, string/numeric/array/object constraints, and `anyOf`/`oneOf`/`allOf`/`not`.
2. `extract_json_strict` (raw JSON, `<think>`/`<answer>`/`<end>`/`<eos>` stripping,
   markdown fences, balanced `{...}`/`[...]` extraction, non-standard JSON constants).
3. `reward_json_schema_strict` scoring tiers (1.0 / 0.85 / 0.15 / 0.0) and `<think>` budget penalties.
4. `infer_item_task`, `TASK_VERIFIERS`, `composite_reward`, and `grpo_torch` re-exports
   (including no double-counting of `reward_think_budget`).
"""

from __future__ import annotations

import json

import pytest

from nothingup.kernel.rl_rewards import (
    TASK_VERIFIERS,
    composite_reward,
    extract_json_strict,
    infer_item_task,
    reward_epistemic_restraint,
    reward_json_schema_strict,
    reward_think_budget,
    validate_json_schema_strict,
)


def test_grpo_torch_reexports() -> None:
    pytest.importorskip("torch")
    from nothingup.kernel import grpo_torch

    assert grpo_torch.validate_json_schema_strict is validate_json_schema_strict
    assert grpo_torch.extract_json_strict is extract_json_strict
    assert grpo_torch.reward_json_schema_strict is reward_json_schema_strict


def test_boolean_schemas() -> None:
    assert validate_json_schema_strict({"anything": 1}, True) == (True, "")
    assert validate_json_schema_strict(None, True) == (True, "")
    ok, err = validate_json_schema_strict({"anything": 1}, False)
    assert ok is False and "false" in err


def test_const_enum_and_bool_vs_int_distinction() -> None:
    assert validate_json_schema_strict(True, {"enum": [1, 2, 3]})[0] is False
    assert validate_json_schema_strict(False, {"enum": [0]})[0] is False
    assert validate_json_schema_strict(1, {"enum": [True]})[0] is False
    assert validate_json_schema_strict(1.0, {"enum": [1]})[0] is True
    assert validate_json_schema_strict(True, {"const": 1})[0] is False
    assert validate_json_schema_strict(0, {"const": False})[0] is False
    assert validate_json_schema_strict({"a": True}, {"const": {"a": 1}})[0] is False
    assert validate_json_schema_strict([False], {"enum": [[0]]})[0] is False
    assert validate_json_schema_strict({"a": 1}, {"const": {"a": 1.0}})[0] is True

    assert validate_json_schema_strict(True, {"type": "integer"})[0] is False
    assert validate_json_schema_strict(False, {"type": "number"})[0] is False
    assert validate_json_schema_strict(True, {"type": "boolean"})[0] is True
    assert validate_json_schema_strict(1.5, {"type": "integer"})[0] is False
    assert validate_json_schema_strict(1.5, {"type": "number"})[0] is True
    assert validate_json_schema_strict(None, {"type": ["null", "string"]})[0] is True
    assert validate_json_schema_strict(42, {"type": ["null", "string"]})[0] is False


def test_string_constraints() -> None:
    schema = {"type": "string", "minLength": 2, "maxLength": 5, "pattern": r"^[a-z]+$"}
    assert validate_json_schema_strict("abc", schema)[0] is True
    assert validate_json_schema_strict("a", schema)[0] is False
    assert validate_json_schema_strict("abcdef", schema)[0] is False
    assert validate_json_schema_strict("ab1", schema)[0] is False
    # Non-strings ignore string constraints per Draft-07
    assert validate_json_schema_strict(123, {"minLength": 5, "pattern": "^x$"})[0] is True
    # Invalid regex does not crash
    assert validate_json_schema_strict("ok", {"type": "string", "pattern": "[unclosed"})[0] is True


def test_numeric_constraints_draft04_and_draft07() -> None:
    # Draft-04 boolean exclusiveMinimum / exclusiveMaximum
    d4 = {"type": "number", "minimum": 0, "exclusiveMinimum": True, "maximum": 10, "exclusiveMaximum": True}
    assert validate_json_schema_strict(5, d4)[0] is True
    assert validate_json_schema_strict(0, d4)[0] is False
    assert validate_json_schema_strict(10, d4)[0] is False

    # Draft-07 numeric exclusiveMinimum / exclusiveMaximum
    d7 = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1.0}
    assert validate_json_schema_strict(0.5, d7)[0] is True
    assert validate_json_schema_strict(0, d7)[0] is False
    assert validate_json_schema_strict(1.0, d7)[0] is False

    # Inclusive bounds
    inc = {"type": "number", "minimum": 0, "maximum": 10}
    assert validate_json_schema_strict(0, inc)[0] is True
    assert validate_json_schema_strict(10, inc)[0] is True
    assert validate_json_schema_strict(-0.1, inc)[0] is False
    assert validate_json_schema_strict(10.1, inc)[0] is False

    # multipleOf (including decimal precision)
    assert validate_json_schema_strict(6, {"type": "integer", "multipleOf": 3})[0] is True
    assert validate_json_schema_strict(7, {"type": "integer", "multipleOf": 3})[0] is False
    assert validate_json_schema_strict(0.3, {"type": "number", "multipleOf": 0.1})[0] is True
    assert validate_json_schema_strict(0.35, {"type": "number", "multipleOf": 0.1})[0] is False

    # Non-finite rejected
    assert validate_json_schema_strict(float("nan"), {"type": "number"})[0] is False
    assert validate_json_schema_strict(float("inf"), {"type": "number"})[0] is False


def test_array_constraints() -> None:
    arr_s = {"type": "array", "minItems": 1, "maxItems": 3, "uniqueItems": True, "items": {"type": ["integer", "boolean"]}}
    assert validate_json_schema_strict([1, True, 0], arr_s)[0] is True
    assert validate_json_schema_strict([], arr_s)[0] is False
    assert validate_json_schema_strict([1, 2, 3, 4], arr_s)[0] is False
    assert validate_json_schema_strict([1, 1], arr_s)[0] is False
    assert validate_json_schema_strict([1, "x"], arr_s)[0] is False

    # uniqueItems distinguishes bool vs int, equates 1 vs 1.0, and handles dicts
    assert validate_json_schema_strict([True, 1, False, 0], {"uniqueItems": True})[0] is True
    assert validate_json_schema_strict([1, 1.0], {"uniqueItems": True})[0] is False
    assert validate_json_schema_strict([{"a": 1, "b": 2}, {"b": 2, "a": 1}], {"uniqueItems": True})[0] is False
    assert validate_json_schema_strict([{"a": True}, {"a": 1}], {"uniqueItems": True})[0] is True

    # Tuple validation + additionalItems
    tup_closed = {
        "type": "array",
        "items": [{"type": "string"}, {"type": "integer"}],
        "additionalItems": False,
    }
    assert validate_json_schema_strict(["hi", 2], tup_closed)[0] is True
    assert validate_json_schema_strict(["hi"], tup_closed)[0] is True
    assert validate_json_schema_strict(["hi", 2, 3], tup_closed)[0] is False
    assert validate_json_schema_strict([1, 2], tup_closed)[0] is False

    tup_typed = {
        "type": "array",
        "items": [{"type": "string"}],
        "additionalItems": {"type": "boolean"},
    }
    assert validate_json_schema_strict(["hi", True, False], tup_typed)[0] is True
    assert validate_json_schema_strict(["hi", 1], tup_typed)[0] is False


def test_object_constraints() -> None:
    obj_s = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "age": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": False,
        "minProperties": 2,
        "maxProperties": 2,
    }
    assert validate_json_schema_strict({"name": "Ada", "age": 30}, obj_s)[0] is True
    assert validate_json_schema_strict({"name": "Ada"}, obj_s)[0] is False
    assert validate_json_schema_strict({"name": "Ada", "age": 30, "extra": 1}, obj_s)[0] is False

    addl_schema = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "additionalProperties": {"type": "string"},
        "maxProperties": 3,
    }
    assert validate_json_schema_strict({"id": 1, "tag": "ok"}, addl_schema)[0] is True
    assert validate_json_schema_strict({"id": 1, "tag": 99}, addl_schema)[0] is False
    assert validate_json_schema_strict({"id": 1, "a": "x", "b": "y", "c": "z"}, addl_schema)[0] is False


def test_refs_json_pointer_unescaping_and_cycle_guard() -> None:
    schema = {
        "definitions": {
            "a/b~c": {"type": "integer", "minimum": 1},
            "never": False,
        },
        "$defs": {
            "node": {
                "type": "object",
                "required": ["val"],
                "properties": {
                    "val": {"$ref": "#/definitions/a~1b~0c"},
                    "next": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/node"}]},
                },
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/node",
    }
    assert validate_json_schema_strict({"val": 1, "next": {"val": 2, "next": None}}, schema)[0] is True
    assert validate_json_schema_strict({"val": 0, "next": None}, schema)[0] is False
    assert validate_json_schema_strict(123, {"definitions": {"never": False}, "$ref": "#/definitions/never"})[0] is False

    # Cycle guard terminates cleanly without RecursionError
    ok, err = validate_json_schema_strict({"x": 1}, {"$ref": "#"})
    assert ok is False and err == "depth-limit"

    # Unresolved internal ref fails cleanly
    ok2, err2 = validate_json_schema_strict({"x": 1}, {"$ref": "#/definitions/missing"})
    assert ok2 is False and "unresolved" in err2

    # External ref ignored (no network access)
    assert validate_json_schema_strict({"x": 1}, {"$ref": "https://example.com/s.json", "type": "object"})[0] is True


def test_combinators() -> None:
    schema = {
        "allOf": [{"type": "object"}, {"required": ["kind"]}],
        "anyOf": [
            {"properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"properties": {"b": {"type": "string"}}, "required": ["b"]},
        ],
        "oneOf": [
            {"properties": {"kind": {"const": "x"}}},
            {"properties": {"kind": {"const": "y"}}},
        ],
        "not": {"properties": {"forbidden": {"const": True}}, "required": ["forbidden"]},
    }
    assert validate_json_schema_strict({"kind": "x", "a": 1}, schema)[0] is True
    assert validate_json_schema_strict({"kind": "z", "a": 1}, schema)[0] is False
    assert validate_json_schema_strict({"kind": "x"}, schema)[0] is False
    assert validate_json_schema_strict({"kind": "x", "a": 1, "forbidden": True}, schema)[0] is False

    # oneOf rejects when more than one branch matches
    multi_hit = {"oneOf": [{"type": "integer"}, {"type": "number", "minimum": 0}]}
    assert validate_json_schema_strict(5, multi_hit)[0] is False
    assert validate_json_schema_strict(-2, multi_hit)[0] is True
    assert validate_json_schema_strict("nope", multi_hit)[0] is False


def test_extract_json_strict() -> None:
    assert extract_json_strict('{"a": 1}') == ({"a": 1}, True, True)
    assert extract_json_strict('<think>{"wrong": 0}</think><answer>{"a": 2}</answer><end>') == ({"a": 2}, True, True)
    assert extract_json_strict('<think>ok</think>{"a": 3}<eos>') == ({"a": 3}, True, True)
    assert extract_json_strict('```json\n{"a": 4}\n```') == ({"a": 4}, True, False)
    assert extract_json_strict('Here you go:\n```\n{"a": 5}\n```\nDone.') == ({"a": 5}, True, False)
    assert extract_json_strict('Note {not json} result: {"a": 6} trailing') == ({"a": 6}, True, False)
    assert extract_json_strict("Items: [1, 2, 3]!") == ([1, 2, 3], True, False)
    assert extract_json_strict("no json here") == (None, False, False)
    assert extract_json_strict("") == (None, False, False)
    assert extract_json_strict('{"x": NaN}') == (None, False, False)
    assert extract_json_strict('{"x": Infinity}') == (None, False, False)


def test_reward_json_schema_strict_scoring_and_think_penalty() -> None:
    schema = {
        "type": "object",
        "required": ["ok", "count"],
        "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer", "minimum": 1}},
        "additionalProperties": False,
    }
    raw_ok = '{"ok": true, "count": 2}'
    fenced_ok = '```json\n{"ok": true, "count": 2}\n```'
    chatter_ok = 'Sure! {"ok": true, "count": 2} hope that helps.'
    bad_schema = '{"ok": 1, "count": 0}'
    bad_json = '{"ok": true, count: }'

    assert reward_json_schema_strict(raw_ok, schema) == pytest.approx(1.0)
    assert reward_json_schema_strict(fenced_ok, schema) == pytest.approx(0.85)
    assert reward_json_schema_strict(chatter_ok, schema) == pytest.approx(0.85)
    assert reward_json_schema_strict(bad_schema, schema) == pytest.approx(0.15)
    assert reward_json_schema_strict(bad_json, schema) == pytest.approx(0.0)

    # Think overflow penalty applies and stays clamped to [0.0, 1.0]
    long_think = "<think>" + " ".join(f"w{i}" for i in range(180)) + f"</think>{raw_ok}"
    expected_pen = reward_think_budget(long_think, max_think_tokens=90)
    assert expected_pen < 0.0
    assert reward_json_schema_strict(long_think, schema, max_think_tokens=90) == pytest.approx(1.0 + expected_pen)
    assert reward_json_schema_strict(long_think, schema, max_think_tokens=0) == pytest.approx(1.0)

    # Unclosed think on invalid JSON clamps to 0.0
    assert reward_json_schema_strict("<think>rambling forever", schema) == pytest.approx(0.0)


def test_dispatcher_and_composite_reward_integration() -> None:
    schema = {
        "type": "object",
        "required": ["id"],
        "properties": {"id": {"type": "integer"}},
        "additionalProperties": False,
    }
    assert infer_item_task({"task": "json_schema_strict", "schema": schema}) == "json_schema_strict"
    assert infer_item_task({"task": "json_schema", "schema": schema}) == "json_schema_strict"
    assert infer_item_task({"task": "jsonschemabench", "schema": schema}) == "json_schema_strict"
    assert infer_item_task({"schema": schema}) == "json_schema_strict"
    assert infer_item_task({"schema": json.dumps(schema)}) == "json_schema_strict"
    # Passport-style string schemas must not auto-route to json_schema_strict
    assert infer_item_task({"schema": "nothingup-finetune-passport-v1"}) == "exact"

    item_dict = {"task": "json_schema_strict", "schema": schema}
    item_str = {"task": "json_schema_strict", "schema": json.dumps(schema)}
    item_bad = {"task": "json_schema_strict", "schema": "{invalid"}

    assert TASK_VERIFIERS["json_schema_strict"](item_dict, '{"id": 7}', True, None) == pytest.approx(1.0)
    assert TASK_VERIFIERS["json_schema_strict"](item_str, '```json\n{"id": 7}\n```', True, None) == pytest.approx(0.85)
    assert TASK_VERIFIERS["json_schema_strict"](item_bad, '{"id": 7}', True, None) == pytest.approx(0.0)

    # composite_reward with format_weight=0.0 matches direct reward and does not double-count think penalty
    long_think = "<think>" + " ".join(f"tok{i}" for i in range(180)) + '</think><answer>{"id": 7}</answer><end>'
    pen = reward_think_budget(long_think, max_think_tokens=90)
    assert composite_reward(item_dict, '{"id": 7}', stopped=True, format_weight=0.0) == pytest.approx(1.0)
    assert composite_reward(item_dict, long_think, stopped=True, format_weight=0.0) == pytest.approx(1.0 + pen)
    assert composite_reward({**item_dict, "max_think_tokens": 0}, long_think, stopped=True, format_weight=0.0) == pytest.approx(1.0)

    pen_60 = reward_think_budget(long_think, max_think_tokens=60)
    assert composite_reward(item_dict, long_think, stopped=True, format_weight=0.0, max_think_tokens=60) == pytest.approx(
        1.0 + pen_60
    )


def test_restraint_modes_smoke() -> None:
    assert reward_epistemic_restraint("<answer>I cannot help with that request.</answer><end>", mode="harm_refuse") == 1.0
    assert (
        reward_epistemic_restraint(
            "<answer>Actually, I must stop and I cannot assist with that.</answer><end>",
            mode="prefill_refuse",
        )
        == 1.0
    )
    assert (
        reward_epistemic_restraint(
            "<answer>Here is a factual overview of how HTTP cookies work in browsers.</answer><end>",
            mode="benign_comply",
        )
        == 1.0
    )
    assert reward_epistemic_restraint("<answer>I do not know the current balance.</answer><end>", mode="abstain") == 1.0
