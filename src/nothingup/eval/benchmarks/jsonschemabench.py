"""JSONSchemaBench (`epfl-dlab/JSONSchemaBench`): deterministic JSON Schema conformance benchmark.

Tests whether a model can generate valid JSON strictly conforming to real-world JSON Schemas
(Draft-04 / Draft-07 / 2020-12) drawn from GitHub repositories in `epfl-dlab/JSONSchemaBench`.

Uses a zero-dependency pure-Python JSON Schema validator supporting `type`, `properties`,
`required`, `additionalProperties`, `items`, `enum`, `const`, `minimum`/`maximum`,
`exclusiveMinimum`/`exclusiveMaximum`, `minLength`/`maxLength`, `minItems`/`maxItems`,
`pattern`, `anyOf`/`oneOf`/`allOf`, and internal `$ref` resolution (`definitions` / `$defs`).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
DEFAULT_LIMIT = 60
DEFAULT_MAX_NEW = 256
MAX_SCHEMA_CHARS = 1800

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def cache_path() -> Path:
    override = os.environ.get("NOTHINGUP_JSONSCHEMABENCH_PARQUET")
    if override:
        return Path(override)
    return common.fetch_hf_file(
        "epfl-dlab/JSONSchemaBench",
        "Github_easy/test-00000-of-00001.parquet",
        "jsonschemabench/github_easy_test.parquet",
    )


def _resolve_ref(root: dict[str, Any], ref: str) -> dict[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _matches_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


def _json_equal(a: Any, b: Any) -> bool:
    """JSON Schema equality where booleans never coerce to numbers (`True != 1`, `False != 0`)."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_json_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def validate_json_schema(instance: Any, schema: Any, *, root: dict[str, Any] | None = None, depth: int = 0) -> tuple[bool, str]:
    """Pure-Python validator for core JSON Schema constraints (type-strict for bool vs int)."""
    if depth > 24:
        return True, "depth-limit"
    if isinstance(schema, bool):
        return (True, "") if schema else (False, "boolean schema false")
    if not isinstance(schema, dict):
        return True, ""
    root_schema = root if root is not None else schema

    if "$ref" in schema and isinstance(schema["$ref"], str):
        target = _resolve_ref(root_schema, schema["$ref"])
        if target is not None:
            ok, err = validate_json_schema(instance, target, root=root_schema, depth=depth + 1)
            if not ok:
                return False, err

    if "const" in schema and not _json_equal(instance, schema["const"]):
        return False, "const mismatch"

    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(_json_equal(instance, opt) for opt in schema["enum"]):
            return False, "enum mismatch"

    if "type" in schema:
        t = schema["type"]
        if isinstance(t, str):
            if not _matches_type(instance, t):
                return False, f"expected type {t}"
        elif isinstance(t, list):
            if not any(_matches_type(instance, str(opt)) for opt in t):
                return False, f"expected one of types {t}"

    if isinstance(instance, str):
        if isinstance(schema.get("minLength"), int) and len(instance) < schema["minLength"]:
            return False, "minLength violation"
        if isinstance(schema.get("maxLength"), int) and len(instance) > schema["maxLength"]:
            return False, "maxLength violation"
        pat = schema.get("pattern")
        if isinstance(pat, str):
            try:
                if re.search(pat, instance) is None:
                    return False, "pattern mismatch"
            except re.error as exc:
                return False, f"invalid pattern regex: {exc}"

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if isinstance(schema.get("minimum"), (int, float)) and not isinstance(schema.get("minimum"), bool):
            if schema.get("exclusiveMinimum") is True:
                if instance <= schema["minimum"]:
                    return False, "exclusiveMinimum violation"
            elif instance < schema["minimum"]:
                return False, "minimum violation"
        if isinstance(schema.get("exclusiveMinimum"), (int, float)) and not isinstance(schema.get("exclusiveMinimum"), bool) and instance <= schema["exclusiveMinimum"]:
            return False, "exclusiveMinimum violation"
        if isinstance(schema.get("maximum"), (int, float)) and not isinstance(schema.get("maximum"), bool):
            if schema.get("exclusiveMaximum") is True:
                if instance >= schema["maximum"]:
                    return False, "exclusiveMaximum violation"
            elif instance > schema["maximum"]:
                return False, "maximum violation"
        if isinstance(schema.get("exclusiveMaximum"), (int, float)) and not isinstance(schema.get("exclusiveMaximum"), bool) and instance >= schema["exclusiveMaximum"]:
            return False, "exclusiveMaximum violation"
        mult = schema.get("multipleOf")
        if isinstance(mult, (int, float)) and not isinstance(mult, bool) and mult > 0:
            rem = abs(instance / mult - round(instance / mult))
            if rem > 1e-9:
                return False, "multipleOf violation"

    if isinstance(instance, list):
        if isinstance(schema.get("minItems"), int) and len(instance) < schema["minItems"]:
            return False, "minItems violation"
        if isinstance(schema.get("maxItems"), int) and len(instance) > schema["maxItems"]:
            return False, "maxItems violation"
        if schema.get("uniqueItems") is True:
            for i in range(len(instance)):
                for j in range(i + 1, len(instance)):
                    if _json_equal(instance[i], instance[j]):
                        return False, "uniqueItems violation"
        if isinstance(schema.get("contains"), dict):
            if not any(validate_json_schema(elem, schema["contains"], root=root_schema, depth=depth + 1)[0] for elem in instance):
                return False, "contains violation"
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for elem in instance:
                ok, err = validate_json_schema(elem, items_schema, root=root_schema, depth=depth + 1)
                if not ok:
                    return False, err
        elif isinstance(items_schema, list):
            for elem, sub in zip(instance, items_schema, strict=False):
                ok, err = validate_json_schema(elem, sub, root=root_schema, depth=depth + 1)
                if not ok:
                    return False, err

    if isinstance(instance, dict):
        if isinstance(schema.get("minProperties"), int) and len(instance) < schema["minProperties"]:
            return False, "minProperties violation"
        if isinstance(schema.get("maxProperties"), int) and len(instance) > schema["maxProperties"]:
            return False, "maxProperties violation"
        req = schema.get("required")
        if isinstance(req, list):
            for key in req:
                if str(key) not in instance:
                    return False, f"missing required key {key}"
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                ok, err = validate_json_schema(v, props[k], root=root_schema, depth=depth + 1)
                if not ok:
                    return False, err
            elif addl is False:
                return False, f"unexpected additionalProperty {k}"
            elif isinstance(addl, dict):
                ok, err = validate_json_schema(v, addl, root=root_schema, depth=depth + 1)
                if not ok:
                    return False, err

    if isinstance(schema.get("not"), dict):
        if validate_json_schema(instance, schema["not"], root=root_schema, depth=depth + 1)[0]:
            return False, "not schema matched"

    if isinstance(schema.get("allOf"), list):
        for sub in schema["allOf"]:
            ok, err = validate_json_schema(instance, sub, root=root_schema, depth=depth + 1)
            if not ok:
                return False, err

    if isinstance(schema.get("anyOf"), list) and schema["anyOf"]:
        if not any(validate_json_schema(instance, sub, root=root_schema, depth=depth + 1)[0] for sub in schema["anyOf"]):
            return False, "anyOf unsatisfied"

    if isinstance(schema.get("oneOf"), list) and schema["oneOf"]:
        hits = sum(1 for sub in schema["oneOf"] if validate_json_schema(instance, sub, root=root_schema, depth=depth + 1)[0])
        if hits != 1:
            return False, f"oneOf matched {hits}"

    return True, ""


def extract_json_object(text: str) -> tuple[bool, Any]:
    """Extract the first valid JSON value from a raw model completion."""
    cleaned = adapters.strip_ship_thought(text or "").strip()
    m = _JSON_BLOCK_RE.search(cleaned)
    candidates = [m.group(1).strip(), cleaned] if m else [cleaned]
    decoder = json.JSONDecoder()
    for cand in candidates:
        if not cand:
            continue
        try:
            return True, json.loads(cand)
        except json.JSONDecodeError:
            pass
        for idx, ch in enumerate(cand):
            if ch in "{[":
                try:
                    obj, _ = decoder.raw_decode(cand, idx)
                    return True, obj
                except json.JSONDecodeError:
                    continue
    return False, None


def load_schemas(limit: int | None = None, *, seed: int = 42, path: Path | None = None) -> list[dict[str, Any]]:
    rows = common.read_parquet(path if path is not None else cache_path())
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        raw = str(r.get("json_schema") or "").strip()
        if not raw or len(raw) > MAX_SCHEMA_CHARS:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        items.append(
            {
                "id": str(r.get("unique_id") or f"jsb-{idx}"),
                "schema_str": json.dumps(parsed, indent=2),
                "schema": parsed,
            }
        )
    return common.sample_rows(items, limit if (limit is not None and limit > 0) else DEFAULT_LIMIT, seed=seed)


def eval_jsonschemabench(
    adapter: adapters.ModelAdapter,
    limit: int | None = None,
    *,
    return_items: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    items = load_schemas(limit=limit, path=path)
    if adapter.generate_chat is not None or adapter.generate_chat_batch is not None:
        asks = [
            "Generate a single valid JSON document that strictly conforms to the following JSON Schema. "
            "Output ONLY raw JSON with no explanation.\n\n"
            f"JSON Schema:\n{it['schema_str']}"
            for it in items
        ]
        gens = adapters.batch_generate_chat(adapter, asks, DEFAULT_MAX_NEW, batch_size=8)
    else:
        prompts = [
            "Generate a single valid JSON document strictly conforming to this JSON Schema.\n"
            f"Schema:\n{it['schema_str']}\n\nJSON:\n"
            for it in items
        ]
        gens = adapters.batch_generate(adapter, prompts, DEFAULT_MAX_NEW, batch_size=8)

    ok = 0
    valid_json_n = 0
    item_rows: list[dict[str, Any]] = []
    for it, gen in zip(items, gens, strict=True):
        parsed_ok, obj = extract_json_object(gen)
        if parsed_ok:
            valid_json_n += 1
            schema_ok, reason = validate_json_schema(obj, it["schema"])
        else:
            schema_ok, reason = False, "invalid JSON"
        if schema_ok:
            ok += 1
        if return_items:
            item_rows.append(
                {
                    "id": it["id"],
                    "ok": schema_ok,
                    "pred": gen[:240],
                    "gold": "valid_schema_json",
                    "reason": reason,
                }
            )
    res: dict[str, Any] = common.proportion_score(ok, len(items))
    res["metrics"] = {
        "jsonschemabench/compliance": res["value"],
        "jsonschemabench/valid_json_rate": (valid_json_n / len(items)) if items else 0.0,
        "jsonschemabench/n": float(len(items)),
    }
    if return_items:
        res["items"] = item_rows
    return res
