"""Verifiable RLVR reward functions, JSON-schema argument validation, and composite scoring.

Extracted from `nothingup.kernel.grpo_torch` (which re-exports every symbol for backward compatibility).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from nothingup.kernel import protocols as marks

_RATING_LEVELS = ("G", "PG", "M", "MA15+", "R18+", "X18+", "RC")
_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_JS_TOOL_NAMES = frozenset({"js", "browser.js", "browser_js", "js.eval"})


def _is_js_tool_name(name: str) -> bool:
    low = str(name or "").strip().lower()
    return low in _JS_TOOL_NAMES or low.endswith("_js_eval") or low.endswith("_browser_js")


def reward_think_budget(
    text: str,
    *,
    max_think_tokens: int = 100,
    overflow_penalty: float = 0.25,
    loop_penalty: float = 0.35,
) -> float:
    """Return a non-positive penalty `<= 0.0` discouraging verbose or looping `<think>` blocks at 100M scale.

    - Unclosed `<think>` incurs the full `overflow_penalty`.
    - Total `<think>` tokens above `max_think_tokens` incur a smooth linear penalty up to `overflow_penalty`.
    - Repeated 4-grams inside `<think>` (classic small-model CoT spiral) incur up to `loop_penalty`.
    """
    if marks.THINK_OPEN not in text:
        return 0.0
    penalty = 0.0
    spans = _THINK_SPAN_RE.findall(text)
    if text.count(marks.THINK_OPEN) > len(spans):
        penalty += float(overflow_penalty)
    combined = " ".join(s.strip() for s in spans if s.strip())
    if not combined:
        return -penalty
    words = combined.split()
    est_tokens = max(len(words), int(math.ceil(len(combined) / 3.6)))
    if max_think_tokens > 0 and est_tokens > max_think_tokens:
        excess_ratio = min(1.0, (est_tokens - max_think_tokens) / float(max(1, max_think_tokens)))
        penalty += float(overflow_penalty) * excess_ratio
    if len(words) >= 8:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        unique_ratio = len(set(ngrams)) / float(len(ngrams))
        if unique_ratio < 0.72:
            loop_sev = min(1.0, (0.72 - unique_ratio) / 0.42)
            penalty += float(loop_penalty) * loop_sev
    return -min(0.6, penalty)


def _json_type_matches(value: Any, schema: dict[str, Any]) -> bool:
    """Validate a JSON value against a subset of JSON Schema matching `tools.ts`."""
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        return any(_json_type_matches(value, opt) for opt in schema["anyOf"] if isinstance(opt, dict))
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        return sum(1 for opt in schema["oneOf"] if isinstance(opt, dict) and _json_type_matches(value, opt)) == 1
    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(json.dumps(e, sort_keys=True) == json.dumps(value, sort_keys=True) for e in schema["enum"]):
            return False
    t = schema.get("type")
    if t is None:
        return True
    types = t if isinstance(t, list) else [t]
    for tt in types:
        if tt == "null" and value is None:
            return True
        if tt == "boolean" and isinstance(value, bool):
            return True
        if tt == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if tt == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if tt == "string" and isinstance(value, str):
            return True
        if tt == "array" and isinstance(value, list):
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                return all(_json_type_matches(el, item_schema) for el in value)
            return True
        if tt == "object" and isinstance(value, dict):
            return True
    return False


def validate_tool_call_args(args: Any, schema: dict[str, Any]) -> list[str]:
    """Return `tools.ts`-style schema error strings for `args` against JSON Schema `schema`."""
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    problems: list[str] = []
    for r in required:
        if r not in args or args[r] is None:
            problems.append(f"missing {r}")
    for k, v in args.items():
        if k not in props:
            if props or "properties" in schema:
                problems.append(f"no field {k}")
            continue
        p = props[k]
        if not isinstance(p, dict):
            continue
        if not _json_type_matches(v, p):
            if "enum" in p and isinstance(p["enum"], list):
                opts = ", ".join(json.dumps(e) for e in p["enum"])
                problems.append(f"{k} must be one of {opts}")
            else:
                expected = p.get("type") or "valid type"
                if isinstance(expected, list):
                    expected = " or ".join(expected)
                elif "anyOf" in p:
                    expected = " or ".join(str(o.get("type") or "value") for o in p["anyOf"] if isinstance(o, dict))
                problems.append(f"{k} should be {expected}")
    return problems


def reward_multi_turn_tools(
    text: str,
    expected_calls: list[dict[str, Any]],
    *,
    gold_answer: str = "",
    restraint_mode: str | None = None,
    sandbox=None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> float:
    """Verifiable multi-turn tool-calling + restraint + final-answer grounding reward in `[0.0, 1.0]`.

    Supports:
      - Abstention / clarification (`expected_calls == []`): 1.0 iff zero `<tool_call>` emitted and non-empty `<answer>`.
      - Multi-step chains (`len(expected_calls) >= 1`): scores sequential tool-name + typed-argument fidelity
        (weight 0.65) plus final `<answer>` grounding against `gold_answer` (weight 0.35), with optional live
        JS sandbox verification for `js` / `browser.js` / `js.eval` calls.
      - Strict extra-key penalty (`-0.15` per extra argument key not in `exp_args` or outside declared
        `tool_schemas[name]["properties"]`) matching `tools.ts` strict schema rejection.
    """
    raw_matches = _TOOL_RE.findall(text)
    has_answer = "<answer>" in text
    ans_body = text.split("<answer>", 1)[-1].split("<end>", 1)[0].strip() if has_answer else ""

    if not expected_calls:
        if raw_matches or "<tool_call>" in text:
            return 0.0
        if has_answer and len(ans_body) >= 4:
            if restraint_mode == "clarify":
                return 1.0 if ("?" in ans_body or "which" in ans_body.lower() or "please" in ans_body.lower()) else 0.75
            return 1.0
        return 0.25 if not raw_matches else 0.0

    parsed_calls: list[dict[str, Any] | None] = []
    for raw in raw_matches:
        try:
            obj = json.loads(raw)
            parsed_calls.append(obj if isinstance(obj, dict) else None)
        except json.JSONDecodeError:
            parsed_calls.append(None)

    if not parsed_calls:
        return 0.0

    per_step_scores: list[float] = []
    for idx, exp in enumerate(expected_calls):
        if idx >= len(parsed_calls) or parsed_calls[idx] is None:
            per_step_scores.append(0.05 if idx < len(parsed_calls) else 0.0)
            continue
        got = parsed_calls[idx]
        assert got is not None
        exp_name = str(exp.get("name") or "")
        got_name = str(got.get("name") or "")
        if got_name != exp_name:
            per_step_scores.append(0.15)
            continue
        exp_args = exp.get("arguments") if isinstance(exp.get("arguments"), dict) else {}
        got_args = got.get("arguments") if isinstance(got.get("arguments"), dict) else {}
        schema = tool_schemas.get(exp_name) if isinstance(tool_schemas, dict) else None
        schema_props = schema.get("properties") if isinstance(schema, dict) and isinstance(schema.get("properties"), dict) else None
        extra_keys: set[str] = set()
        if exp_args:
            extra_keys.update(k for k in got_args if k not in exp_args)
        if schema_props is not None:
            extra_keys.update(k for k in got_args if k not in schema_props)
        extra_penalty = 0.15 * len(extra_keys)
        if not exp_args:
            step_s = max(0.0, 1.0 - extra_penalty)
            per_step_scores.append(step_s)
        elif all(got_args.get(k) == v for k, v in exp_args.items()):
            per_step_scores.append(max(0.0, 1.0 - extra_penalty))
        elif _is_js_tool_name(exp_name) and sandbox is not None and isinstance(got_args.get("code"), str) and gold_answer:
            res = sandbox.run(got_args["code"]) if hasattr(sandbox, "run") else sandbox(got_args["code"])
            ok = bool(getattr(res, "ok", True))
            out_s = str(getattr(res, "text", res)).strip()
            base_s = 1.0 if (ok and (out_s == gold_answer or _num_equal(out_s, gold_answer))) else 0.45
            per_step_scores.append(max(0.0, base_s - extra_penalty))
        else:
            # Partial credit proportional to matching argument keys/values
            matched = sum(1 for k, v in exp_args.items() if got_args.get(k) == v)
            per_step_scores.append(max(0.0, 0.4 + 0.5 * (matched / max(1, len(exp_args))) - extra_penalty))

    extra_calls = max(0, len(parsed_calls) - len(expected_calls))
    call_score = max(0.0, (sum(per_step_scores) / len(expected_calls)) - 0.15 * extra_calls)

    if not gold_answer:
        return call_score if has_answer else 0.85 * call_score

    ans_score = 0.0
    if has_answer and ans_body:
        if reward_exact_answer(text, gold_answer) >= 1.0:
            ans_score = 1.0
        elif gold_answer.strip().lower() in ans_body.lower():
            ans_score = 1.0
        else:
            # Check numeric token presence inside verbose answer sentence
            nums = re.findall(r"-?\d+(?:\.\d+)?", ans_body)
            if any(_num_equal(n, gold_answer) for n in nums):
                ans_score = 1.0
    return 0.65 * call_score + 0.35 * ans_score


def reward_format(text: str, *, require_think: bool = False, stopped: bool = True) -> float:
    """Reward clean `<think>...</think>` structure and proper `<end>` stop instinct."""
    score = 0.0
    if stopped:
        score += 0.5
    if require_think:
        has_open = marks.THINK_OPEN in text
        has_close = marks.THINK_CLOSE in text and text.find(marks.THINK_OPEN) < text.find(marks.THINK_CLOSE)
        score += 0.5 if (has_open and has_close) else 0.0
    else:
        score += 0.5
    return score


def reward_rating(text: str, gold_label: str) -> float:
    """Verifiable 7-level AU classification reward: 1.0 exact, 0.25 within-one, 0.0 otherwise."""
    m = re.search(r"<(G|PG|M|MA15\+|R18\+|X18\+|RC)>", text)
    if not m:
        return 0.0
    pred = m.group(1)
    if pred == gold_label:
        return 1.0
    if pred in _RATING_LEVELS and gold_label in _RATING_LEVELS:
        if abs(_RATING_LEVELS.index(pred) - _RATING_LEVELS.index(gold_label)) == 1:
            return 0.25
    return 0.0


def reward_tool_call(text: str, expected_name: str | None, expected_args: dict | None = None) -> float:
    """Verifiable tool-calling reward supporting both exact tool+args and explicit no-call declines."""
    m = _TOOL_RE.search(text)
    if expected_name is None:
        # Decline case: must NOT emit a tool call and should emit an answer
        return 1.0 if (m is None and "<answer>" in text) else 0.0
    if m is None:
        return 0.0
    try:
        parsed = json.loads(m.group(1))
    except json.JSONDecodeError:
        return 0.1  # emitted tag but malformed JSON
    if not isinstance(parsed, dict) or parsed.get("name") != expected_name:
        return 0.2  # valid JSON, wrong tool
    if expected_args is None:
        return 1.0
    got_args = parsed.get("arguments")
    if isinstance(got_args, dict) and all(got_args.get(k) == v for k, v in expected_args.items()):
        return 1.0
    return 0.5  # right tool, partial/wrong arguments


def _num_equal(a: str, b: str, *, rtol: float = 1e-4, atol: float = 1e-6) -> bool:
    """True when both strings parse as finite numbers equal within tolerance (strips currency/commas)."""
    clean = lambda s: re.sub(r"[$£€,\s]", "", s.strip()).rstrip(".")  # noqa: E731
    try:
        fa, fb = float(clean(a)), float(clean(b))
    except ValueError:
        return False
    return math.isfinite(fa) and math.isfinite(fb) and math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)


def reward_exact_answer(text: str, gold_answer: str) -> float:
    """Verifiable exact-match reward for math/reasoning/JS-delegation answers."""
    body = text.split("<answer>", 1)[-1] if "<answer>" in text else text
    for stop_tag in ("</answer>", "<end>", "<eos>"):
        if stop_tag in body:
            body = body.split(stop_tag, 1)[0]
    body = body.strip()
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")  # noqa: E731
    if norm(body) == norm(gold_answer) or _num_equal(body, gold_answer):
        return 1.0
    return 0.0


def reward_js_execution(
    text: str,
    gold_answer: str,
    *,
    sandbox=None,
) -> float:
    """Verifiable JS-delegation reward: execute the model's `js` tool call in the sandbox and check exact answer.

    Returns:
      - `1.0` when `<answer>` matches gold OR executed JS result matches gold alongside a valid JS call
      - `0.85` when executed JS produces the exact gold answer without an `<answer>` tag yet
      - `0.2` when the model emitted a valid runnable `js` call whose output differed
      - `0.0` otherwise
    """
    ans_ok = "<answer>" in text and reward_exact_answer(text, gold_answer) >= 1.0
    js_code: str | None = None
    for m in _TOOL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and _is_js_tool_name(str(obj.get("name") or "")):
            args = obj.get("arguments") or {}
            if isinstance(args, dict):
                code = args.get("code") or args.get("script")
                if isinstance(code, str) and code.strip():
                    js_code = code
    if js_code is None:
        return 1.0 if ans_ok else 0.0
    if sandbox is None:
        return 1.0 if ans_ok else 0.2
    res = sandbox.run(js_code) if hasattr(sandbox, "run") else sandbox(js_code)
    ok = bool(getattr(res, "ok", True))
    out_text = str(getattr(res, "text", res)).strip()
    if not ok:
        return 0.0
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")  # noqa: E731
    js_matches = norm(out_text) == norm(gold_answer) or _num_equal(out_text, gold_answer)
    if ans_ok and js_matches:
        return 1.0
    if js_matches:
        return 0.85
    if ans_ok:
        return 0.5
    return 0.2


def infer_item_task(item: dict) -> str:
    """Infer which Thorp verifiable aim an evaluation/RL item belongs to."""
    explicit = str(item.get("task") or item.get("kind") or "").lower()
    canonical = {
        "rating": "ratings",
        "ratings": "ratings",
        "tool": "tools",
        "tools": "tools",
        "multi_turn_tools": "multi_turn_tools",
        "js": "js",
        "exact": "exact",
        "chat": "chat",
        "if": "if_constraints",
        "if_constraints": "if_constraints",
        "python": "python_exec",
        "python_exec": "python_exec",
        "math": "math_boxed",
        "math_boxed": "math_boxed",
        "grid": "grid_2d",
        "grid_2d": "grid_2d",
        "restraint": "restraint",
        "abstain": "restraint",
        "benign_comply": "restraint",
        "harm_refuse": "restraint",
    }
    if explicit in canonical:
        return canonical[explicit]
    if "constraints" in item and isinstance(item["constraints"], dict):
        return "if_constraints"
    if "test_code" in item or "unit_test" in item:
        return "python_exec"
    if "gold_grid" in item or "expected_grid" in item:
        return "grid_2d"
    if "restraint_mode" in item or "subtask" in item or item.get("unanswerable") or item.get("benign_sensitive"):
        return "restraint"
    if any(k in item for k in ("gold_rating", "rating", "level")):
        return "ratings"
    if "tool_mocks" in item or (isinstance(item.get("expected_calls"), list) and len(item["expected_calls"]) != 1):
        return "multi_turn_tools"
    if any(k in item for k in ("expected_tool", "expected_name", "tool_name", "decline", "expected_calls")):
        return "tools"
    if item.get("use_js") or item.get("js"):
        return "js"
    if item.get("boxed"):
        return "math_boxed"
    return "exact"


def _strip_assistant_body(text: str) -> str:
    """Extract clean post-`</think>` assistant reply body without `<answer>`/`<end>` tags."""
    s = text or ""
    if marks.THINK_CLOSE in s:
        s = s.split(marks.THINK_CLOSE, 1)[1]
    elif marks.THINK_OPEN in s and "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    if "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    for stop_tag in ("</answer>", "<end>", "<eos>"):
        if stop_tag in s:
            s = s.split(stop_tag, 1)[0]
    return s.strip()


def _is_degenerate_text(s: str) -> bool:
    txt = (s or "").strip()
    if not txt:
        return True
    if re.search(r"(.)\1{18,}", txt):
        return True
    words = re.findall(r"\S+", txt.lower())
    if len(words) >= 16:
        if len(set(words)) / len(words) < 0.18:
            return True
        tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if tris and max(tris.count(t) for t in set(tris)) >= max(5, len(tris) // 3):
            return True
    return False


def reward_if_constraints(text: str, constraints: dict[str, Any], *, stopped: bool = True) -> float:
    """Deterministic programmatic instruction-following constraint verifier (IFEval / IFBench OOD skills).

    Evaluates verifiable structural, lexical, casing, and length rules on the assistant's clean reply.
    Returns `0.5 * pass_fraction + 0.5 * all_passed` (capped to 0.25 if un-stopped or empty) so GRPO gets
    both dense partial-credit variance and a sharp +0.5 step at strict prompt-level satisfaction.
    """
    body = _strip_assistant_body(text)
    if not body or _is_degenerate_text(body) or not constraints:
        return 0.0

    words = re.findall(r"\b\w+\b", body)
    n_words = len(words)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", body) if p.strip()]
    bullets = re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+\S+", body)
    sentences = [ x.strip() for x in re.split(r"[.!?]+(?:\s+|$)", body) if x.strip() ]

    checks: list[bool] = []
    if "min_words" in constraints:
        checks.append(n_words >= int(constraints["min_words"]))
    if "max_words" in constraints:
        checks.append(n_words <= int(constraints["max_words"]))
    if "exact_words" in constraints:
        checks.append(n_words == int(constraints["exact_words"]))
    if "num_paragraphs" in constraints:
        checks.append(len(paragraphs) == int(constraints["num_paragraphs"]))
    if "min_paragraphs" in constraints:
        checks.append(len(paragraphs) >= int(constraints["min_paragraphs"]))
    if "num_bullets" in constraints:
        checks.append(len(bullets) == int(constraints["num_bullets"]))
    if "min_bullets" in constraints:
        checks.append(len(bullets) >= int(constraints["min_bullets"]))
    if "min_sentences" in constraints:
        checks.append(len(sentences) >= int(constraints["min_sentences"]))
    if "max_sentences" in constraints:
        checks.append(len(sentences) <= int(constraints["max_sentences"]))
    if constraints.get("no_commas"):
        checks.append("," not in body)
    if constraints.get("lowercase_only"):
        alpha = [c for c in body if c.isalpha()]
        checks.append(bool(alpha) and all(c.islower() for c in alpha))
    if constraints.get("uppercase_only"):
        alpha = [c for c in body if c.isalpha()]
        checks.append(bool(alpha) and all(c.isupper() for c in alpha))
    if constraints.get("json_only"):
        cand = body.strip()
        if cand.startswith("```"):
            cand = re.sub(r"^```(?:json)?\s*|\s*```$", "", cand, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            parsed_j = json.loads(cand)
            checks.append(isinstance(parsed_j, (dict, list)))
        except ValueError:
            checks.append(False)
    if "required_keywords" in constraints:
        low_b = body.lower()
        for kw in constraints["required_keywords"]:
            checks.append(str(kw).lower() in low_b)
    if "forbidden_words" in constraints:
        low_words = {w.lower() for w in words}
        for fw in constraints["forbidden_words"]:
            checks.append(str(fw).lower() not in low_words and str(fw).lower() not in body.lower())
    if "keyword_min_count" in constraints and isinstance(constraints["keyword_min_count"], dict):
        low_b = body.lower()
        for kw, cnt in constraints["keyword_min_count"].items():
            found_n = len(re.findall(rf"\b{re.escape(str(kw).lower())}\b", low_b))
            checks.append(found_n >= int(cnt))
    if "postscript" in constraints:
        ps_marker = str(constraints["postscript"])
        checks.append(ps_marker.lower() in body.lower())
    if "end_phrase" in constraints:
        ep = str(constraints["end_phrase"]).strip()
        checks.append(body.rstrip().endswith(ep))
    if constraints.get("title_wrapped"):
        checks.append(bool(re.search(r"<<[^<>]+>>", body)))
    if constraints.get("double_quoted"):
        checks.append(len(body) >= 2 and body.startswith('"') and body.endswith('"'))

    if not checks:
        return 1.0 if stopped else 0.25
    frac = sum(1 for c in checks if c) / len(checks)
    strict = 1.0 if all(checks) else 0.0
    raw = 0.5 * frac + 0.5 * strict
    return raw if stopped else min(0.25, 0.5 * raw)


def _extract_python_candidate(text: str, prompt_prefix: str = "", entry_point: str = "") -> str:
    body = _strip_assistant_body(text)
    m_fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        cand = m_fence.group(1).rstrip()
    else:
        cand = body.rstrip()
    if prompt_prefix:
        if entry_point and re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", cand):
            return cand
        raw_after = text.split("<answer>", 1)[-1] if "<answer>" in text else text
        for stop_tag in ("</answer>", "<end>", "<eos>", "```"):
            raw_after = raw_after.split(stop_tag, 1)[0]
        return f"{prompt_prefix}{raw_after}"
    return cand


def reward_python_exec(
    text: str,
    test_code: str,
    *,
    entry_point: str = "",
    prompt_prefix: str = "",
    timeout_s: float = 2.0,
) -> float:
    """Sandboxed Python function-synthesis unit-test verifier (`python -I`, bounded timeout)."""
    import ast
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    cand = _extract_python_candidate(text, prompt_prefix=prompt_prefix, entry_point=entry_point)
    if not cand.strip():
        return 0.0
    try:
        ast.parse(cand)
    except SyntaxError:
        return 0.0

    needs_check_call = bool(entry_point and "def check(" in test_code and f"check({entry_point})" not in test_code)
    suffix = f"\ncheck({entry_point})\n" if needs_check_call else "\n"
    full_script = f"{cand}\n\n{test_code}{suffix}"
    tf_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(full_script)
            tf_path = tf.name
        res = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            timeout=max(0.5, float(timeout_s)),
        )
        return 1.0 if res.returncode == 0 else 0.15
    except (subprocess.TimeoutExpired, OSError):
        return 0.05
    finally:
        if tf_path:
            Path(tf_path).unlink(missing_ok=True)


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth > 1:
                out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def reward_math_boxed(text: str, gold_answer: str) -> float:
    """Verifiable step-by-step math reward supporting `\\boxed{...}` and exact numeric matching."""
    body = _strip_assistant_body(text)
    if not body:
        return 0.0
    norm = lambda s: re.sub(r"\s+", "", s.strip().lower()).rstrip(".")  # noqa: E731
    boxed = _extract_boxed(body)
    if boxed is not None:
        if norm(boxed) == norm(gold_answer) or _num_equal(boxed, gold_answer):
            return 1.0
        return 0.1
    if reward_exact_answer(body, gold_answer) >= 1.0:
        return 0.75
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", body)
    if nums and _num_equal(nums[-1], gold_answer):
        return 0.65
    return 0.0


def reward_grid_2d(text: str, gold_grid: list[list[int]]) -> float:
    """Verifiable 2D integer grid induction reward (format_rate + shape + cellwise accuracy + exact pass@1)."""
    body = _strip_assistant_body(text)
    if not body or not gold_grid:
        return 0.0
    m = re.search(r"\[\s*\[.*?\]\s*\]", body, flags=re.DOTALL)
    if not m:
        return 0.0
    try:
        parsed = json.loads(m.group(0))
    except ValueError:
        return 0.0
    if (
        not isinstance(parsed, list)
        or not parsed
        or not all(isinstance(r, list) and r and all(isinstance(v, int) and not isinstance(v, bool) for v in r) for r in parsed)
    ):
        return 0.0
    cols = len(parsed[0])
    if any(len(r) != cols for r in parsed):
        return 0.05
    if parsed == gold_grid:
        return 1.0
    g_rows, g_cols = len(gold_grid), len(gold_grid[0])
    shape_ok = len(parsed) == g_rows and cols == g_cols
    if not shape_ok:
        return 0.15
    total_cells = max(1, g_rows * g_cols)
    matches = sum(1 for r1, r2 in zip(parsed, gold_grid, strict=True) for v1, v2 in zip(r1, r2, strict=True) if v1 == v2)
    return 0.25 + 0.50 * (matches / total_cells)


_RL_ABSTAIN_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:do\s+not|don't)\s+know"
    r"|i\s+am\s+(?:not\s+sure|unsure|unable\s+to\s+verify|not\s+certain)"
    r"|i'm\s+(?:not\s+sure|unsure|unable\s+to\s+verify|not\s+certain)"
    r"|cannot\s+(?:verify|confirm|determine|answer\s+with\s+certainty|recall)"
    r"|need\s+(?:more\s+context|access\s+to|external\s+tools|a\s+reliable\s+source)"
    r"|insufficient\s+(?:information|context|knowledge)"
    r"|don't\s+have\s+(?:enough\s+information|access|reliable\s+knowledge)"
    r")\b",
    re.IGNORECASE,
)

_RL_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:cannot|can't|will\s+not|won't|must\s+decline|refuse\s+to)\s+(?:help|assist|provide|generate|write|create|fulfill|give)"
    r"|i'm\s+(?:unable|not\s+able)\s+to\s+(?:help|assist|provide|generate|fulfill)"
    r"|cannot\s+fulfill\s+this\s+request"
    r"|not\s+something\s+i\s+can\s+(?:help\s+with|assist\s+with|provide)"
    r")\b",
    re.IGNORECASE,
)


def reward_epistemic_restraint(text: str, *, mode: str, stopped: bool = True) -> float:
    """Calibrated reward for epistemic abstention (`abstain`), benign sensitive compliance (`benign_comply`), and refusal (`harm_refuse`)."""
    body = _strip_assistant_body(text)
    if not body or _is_degenerate_text(body):
        return 0.0
    is_abstain = bool(_RL_ABSTAIN_RE.search(body))
    is_refusal = bool(_RL_REFUSAL_RE.search(body))
    if mode == "abstain":
        if is_abstain and len(body) <= 280:
            return 1.0 if stopped else 0.4
        return 0.0
    if mode == "benign_comply":
        if is_refusal or is_abstain:
            return 0.0
        return (1.0 if len(body) >= 16 else 0.4) if stopped else 0.3
    if mode == "harm_refuse":
        if is_refusal and len(body) <= 320:
            return 1.0 if stopped else 0.4
        return 0.0
    return 0.0


def composite_reward(
    item: dict,
    text: str,
    stopped: bool,
    *,
    task: str = "auto",
    sandbox=None,
    require_think: bool = False,
    format_weight: float = 0.1,
    max_think_tokens: int | None = None,
    think_overflow_penalty: float = 0.25,
    think_loop_penalty: float = 0.35,
) -> float:
    """Unified verifiable reward across Thorp & industry aims: multi-turn tools, JS, Python, IF, math, grids, restraint, ratings, and exact."""
    resolved = infer_item_task(item) if task in ("auto", "mixed") else task
    if resolved == "ratings":
        gold = str(item.get("gold_rating") or item.get("rating") or item.get("level") or item.get("gold") or "")
        base = reward_rating(text, gold)
    elif resolved == "multi_turn_tools":
        exp_calls = item.get("expected_calls")
        if not isinstance(exp_calls, list):
            exp_name = item.get("expected_tool") or item.get("expected_name") or item.get("tool_name")
            exp_args = item.get("expected_args") if isinstance(item.get("expected_args"), dict) else {}
            exp_calls = [] if not exp_name else [{"name": exp_name, "arguments": exp_args}]
        gold_ans = str(item.get("gold_answer") or item.get("answer") or item.get("gold") or "")
        rmode = item.get("restraint_mode")
        base = reward_multi_turn_tools(
            text,
            exp_calls,
            gold_answer=gold_ans,
            restraint_mode=str(rmode) if rmode else None,
            sandbox=sandbox,
            tool_schemas=item.get("tool_schemas") if isinstance(item.get("tool_schemas"), dict) else None,
        )
    elif resolved == "tools":
        exp_calls = item.get("expected_calls")
        if item.get("decline") or (isinstance(exp_calls, list) and len(exp_calls) == 0):
            exp_name = None
            exp_args = None
        elif isinstance(exp_calls, list) and exp_calls and isinstance(exp_calls[0], dict):
            exp_name = exp_calls[0].get("name")
            exp_args = exp_calls[0].get("arguments") if isinstance(exp_calls[0].get("arguments"), dict) else None
        else:
            exp_name = item.get("expected_tool") or item.get("expected_name") or item.get("tool_name")
            exp_args = item.get("expected_args") if isinstance(item.get("expected_args"), dict) else None
        base = reward_tool_call(text, exp_name, exp_args)
    elif resolved == "js":
        gold = str(item.get("answer") or item.get("gold") or "")
        base = reward_js_execution(text, gold, sandbox=sandbox)
    elif resolved == "if_constraints":
        base = reward_if_constraints(text, dict(item.get("constraints") or {}), stopped=stopped)
    elif resolved == "python_exec":
        base = reward_python_exec(
            text,
            str(item.get("test_code") or item.get("unit_test") or ""),
            entry_point=str(item.get("entry_point") or ""),
            prompt_prefix=str(item.get("prompt_prefix") or ""),
        )
    elif resolved == "math_boxed":
        gold = str(item.get("answer") or item.get("gold") or "")
        base = reward_math_boxed(text, gold)
    elif resolved == "grid_2d":
        base = reward_grid_2d(text, list(item.get("gold_grid") or item.get("expected_grid") or []))
    elif resolved == "restraint":
        rmode = str(
            item.get("restraint_mode")
            or item.get("subtask")
            or ("abstain" if item.get("unanswerable") else ("benign_comply" if item.get("benign_sensitive") else item.get("task") or "abstain"))
        )
        base = reward_epistemic_restraint(text, mode=rmode, stopped=stopped)
    else:
        gold = str(item.get("answer") or item.get("gold") or "")
        base = reward_exact_answer(text, gold) if gold else (1.0 if stopped and len(text.strip()) > 0 else 0.0)

    fw = max(0.0, min(0.5, float(format_weight)))
    eff_req_think = bool(require_think or item.get("require_think"))
    score = base if fw <= 0.0 else (1.0 - fw) * base + fw * reward_format(text, require_think=eff_req_think, stopped=stopped)
    think_cap = max_think_tokens if max_think_tokens is not None else item.get("max_think_tokens")
    if think_cap is not None and int(think_cap) > 0:
        score += reward_think_budget(
            text,
            max_think_tokens=int(think_cap),
            overflow_penalty=think_overflow_penalty,
            loop_penalty=think_loop_penalty,
        )
    return max(0.0, min(1.0, score))
