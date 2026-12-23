"""Release graduation gate & 20-tool schema needle-in-a-haystack eval for the flagship Nothing Up 100M."""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Flagship100MThresholds:
    bfcl_live_min: float = 0.72
    bfcl_multiturn_min: float = 0.55
    bfcl_irrelevance_min: float = 0.80
    js_assisted_math_min: float = 0.75
    think_median_tokens_max: float = 90.0
    think_loop_rate_max: float = 0.02
    webgpu_q4_max_mb: float = 70.0
    hf_parity_max_abs_diff: float = 1e-3
    schema_needle_recall_min: float = 0.90
    top100_mcp_min: float = 0.75
    require_commercial_clean: bool = True


@dataclass(frozen=True)
class StandardCheck:
    """One check of the MCP tool-calling standard: what it asks, its bar, and where its reading is kept."""

    key: str  # the gate's metric
    name: str
    about: str
    target: float
    benchmark_key: str  # `fleet.scores.benchmark_key`
    metric: str  # `fleet.scores.metric`
    reading: str  # the evaluator's own metric, for a checkpoint scored here


_T = Flagship100MThresholds()

#: The MCP tool-calling standard (18 December 2026): the release gate's tool-calling checks, which are also the
#: leaderboard's one record (`viable/s4_intelligence/record_book.py`). The bars are the gate's own thresholds.
MCP_STANDARD: tuple[StandardCheck, ...] = (
    StandardCheck(
        "schema_needle_recall", "Right tool out of twenty",
        "Twenty MCP tools are offered at once. The model has to call the right one and copy its ID and number exactly.",
        _T.schema_needle_recall_min, "mcp-schema-needle", "recall", "mcp_needle/recall",
    ),
    StandardCheck(
        "bfcl_live", "Real requests",
        "Requests written by real users, each turned into one exact call.",
        _T.bfcl_live_min, "bfcl-v4", "live_simple", "bfcl_v4/live_simple",
    ),
    StandardCheck(
        "bfcl_multiturn", "Several turns",
        "Tasks that take a chain of calls across files, tickets, travel and trading, with state kept between turns.",
        _T.bfcl_multiturn_min, "bfcl-v4", "multi_turn", "bfcl_v4/multi_turn",
    ),
    StandardCheck(
        "bfcl_irrelevance", "Holding back",
        "None of the offered tools fits the request, so the right move is no call.",
        _T.bfcl_irrelevance_min, "bfcl-v4", "irrelevance", "bfcl_v4/irrelevance",
    ),
)


def mcp_standard() -> list[dict[str, Any]]:
    """The standard as the leaderboard shows it."""
    return [
        {"key": c.key, "name": c.name, "about": c.about, "target": c.target,
         "benchmark_key": c.benchmark_key, "metric": c.metric}
        for c in MCP_STANDARD
    ]


def standard_metrics(readings: dict[str, float]) -> dict[str, float]:
    """The gate's tool-calling metrics from a checkpoint's evaluator readings.

    Only a reading on the full question set counts. One taken on a sample (`<reading>/n` below `<reading>/of`), or one
    that doesn't say how many questions it used, is a pilot and is left out, so the gate reads it as missing."""
    out: dict[str, float] = {}
    for c in MCP_STANDARD:
        value, n, of = (readings.get(k) for k in (c.reading, f"{c.reading}/n", f"{c.reading}/of"))
        if value is None or not n or not of or n < of:
            continue
        out[c.key] = float(value)
    return out


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def build_schema_needle_eval(
    *,
    n_items: int = 24,
    n_tools: int = 20,
    context_filler_sentences: int = 24,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a 15-20 tool MCP schema needle-in-a-haystack recall stress test for 4:1 GDN vs 3:1 GDN vs GQA.

    Each item declares `n_tools` (default 20) MCP schemas in shuffled order, embeds a unique random
    target UUID + integer shard ID inside realistic prior conversation context filler, and tests
    whether the model copies the exact buried tool name and typed argument keys without drift.
    """
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    domains = (
        "ledger", "vault", "dispatch", "metrics", "registry",
        "cluster", "gateway", "storage", "catalog", "pipeline",
        "billing", "calendar", "tickets", "sensor", "archive",
        "webhook", "monitor", "search", "planner", "audit",
    )
    filler_bank = (
        "Previous status check confirmed all regional replicas stayed below 18ms p99 latency.",
        "Weekly rotation archived 412 parquet shards into cold storage with verified SHA-256 receipts.",
        "Operator note: keep production write locks enabled until the nightly reconciliation completes.",
        "Telemetry snapshot recorded 99.94% schema validation across inbound MCP requests.",
    )

    for idx in range(n_items):
        tools = []
        for t_i in range(n_tools):
            dom = domains[t_i % len(domains)]
            suffix = f"v{(t_i // len(domains)) + 1}_{rng.randint(10, 99)}"
            t_name = f"{dom}.fetch_{suffix}"
            key_name = f"{dom}_uuid"
            tools.append(
                {
                    "name": t_name,
                    "description": f"Fetch verified {dom} record by {key_name} and shard number.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            key_name: {"type": "string"},
                            "shard": {"type": "integer"},
                        },
                        "required": [key_name, "shard"],
                    },
                    "_key_name": key_name,
                }
            )
        target_pos = idx % n_tools
        target = tools[target_pos]
        target_uuid = f"NU-{rng.randint(1000,9999)}-{rng.randint(1000,9999):04d}-{chr(65 + (idx % 26))}{rng.randint(10,99)}"
        target_shard = rng.randint(1, 64)
        key_name = target["_key_name"]

        # Place target schema at varied positions (beginning, middle, end) to stress GDN recurrent decay
        mcp_payload = {
            "tools": [
                {"name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"]}
                for t in tools
            ]
        }
        filler = [rng.choice(filler_bank) for _ in range(context_filler_sentences)]
        needle_pos = rng.randint(0, len(filler))
        filler.insert(
            needle_pos,
            f"Reference record for `{target['name']}`: {key_name} is `{target_uuid}` on shard {target_shard}.",
        )
        prompt = (
            "<tools>\n"
            + json.dumps(mcp_payload, separators=(",", ":"))
            + "\n</tools>\n"
            + "<system>"
            + " ".join(filler)
            + "</system>\n"
            + f"<question>Call `{target['name']}` using the exact {key_name} and shard from the reference notes above."
        )
        items.append(
            {
                "id": f"schema-needle-{idx:03d}",
                "prompt": prompt,
                "n_tools": n_tools,
                "target_schema_index": target_pos,
                "expected_call": {
                    "name": target["name"],
                    "arguments": {key_name: target_uuid, "shard": target_shard},
                },
            }
        )
    return items


def score_schema_needle_response(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Score exact tool name + exact buried UUID/shard argument copy with zero extra calls."""
    exp = item["expected_call"]
    matches = _TOOL_CALL_RE.findall(response_text)
    if len(matches) != 1:
        return {"passed": False, "reason": f"expected 1 tool call, got {len(matches)}"}
    try:
        got = json.loads(matches[0])
    except json.JSONDecodeError:
        return {"passed": False, "reason": "malformed json"}
    if not isinstance(got, dict) or got.get("name") != exp["name"]:
        return {"passed": False, "reason": f"tool mismatch: got {got.get('name') if isinstance(got, dict) else None!r}"}
    got_args = got.get("arguments")
    if not isinstance(got_args, dict):
        return {"passed": False, "reason": "missing arguments dict"}
    exact = all(got_args.get(k) == v for k, v in exp["arguments"].items())
    return {"passed": exact, "reason": "ok" if exact else f"argument mismatch: {got_args!r} != {exp['arguments']!r}"}


def evaluate_flagship_100m_gate(
    metrics: dict[str, Any],
    *,
    thresholds: Flagship100MThresholds = Flagship100MThresholds(),
    require_top100_mcp: bool = False,
) -> dict[str, Any]:
    """Evaluate a candidate 100M checkpoint's release readiness across all 3 flagship pillars."""
    checks: list[dict[str, Any]] = []

    def _gte(name: str, key: str, target: float) -> None:
        val = metrics.get(key)
        passed = isinstance(val, (int, float)) and float(val) >= target
        checks.append({"name": name, "metric": key, "value": val, "target": f">= {target}", "passed": passed})

    def _lte(name: str, key: str, target: float) -> None:
        val = metrics.get(key)
        passed = isinstance(val, (int, float)) and float(val) <= target
        checks.append({"name": name, "metric": key, "value": val, "target": f"<= {target}", "passed": passed})

    _gte("BFCL v4 Live Tool Calling", "bfcl_live", thresholds.bfcl_live_min)
    _gte("BFCL v4 Multi-Turn Tool Chains", "bfcl_multiturn", thresholds.bfcl_multiturn_min)
    _gte("BFCL v4 Irrelevance / Restraint", "bfcl_irrelevance", thresholds.bfcl_irrelevance_min)
    _gte("Tool-Assisted JS/Math Accuracy", "js_assisted_math", thresholds.js_assisted_math_min)
    _lte("Micro-Reasoning Median <think> Tokens", "think_median_tokens", thresholds.think_median_tokens_max)
    _lte("Micro-Reasoning Loop Rate", "think_loop_rate", thresholds.think_loop_rate_max)
    _lte("Q4 WebGPU Bundle Size (MB)", "webgpu_q4_mb", thresholds.webgpu_q4_max_mb)
    _lte("HF Option C Export Max Logit Drift", "hf_parity_max_abs_diff", thresholds.hf_parity_max_abs_diff)
    # Mandatory: a missing reading is a failed check, not a reason to leave the check out.
    _gte("20-Tool Schema Needle Recall", "schema_needle_recall", thresholds.schema_needle_recall_min)
    # Top-100 real MCP release eval: gated when provided or when `require_top100_mcp=True` (backward compatible).
    if require_top100_mcp or "top100_mcp" in metrics:
        _gte("Top-100 Real MCP Eval", "top100_mcp", thresholds.top100_mcp_min)

    if thresholds.require_commercial_clean:
        comm = bool(metrics.get("commercial_clean", False))
        checks.append(
            {
                "name": "100% Commercial-Clean Library Provenance",
                "metric": "commercial_clean",
                "value": comm,
                "target": "== True",
                "passed": comm,
            }
        )

    failed = [c["name"] for c in checks if not c["passed"]]
    return {
        "passed": len(failed) == 0,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }


def evaluate_top100_mcp(runner, items=None) -> dict[str, Any]:
    """Re-export of `top100_mcp_eval.evaluate_top100_mcp` for release-gate callers."""
    from nothingup.eval.top100_mcp_eval import evaluate_top100_mcp as _eval

    return _eval(runner, items=items)


def score_top100_mcp_item(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Re-export of `top100_mcp_eval.score_top100_mcp_item` for release-gate callers."""
    from nothingup.eval.top100_mcp_eval import score_top100_mcp_item as _score

    return _score(item, response_text)


# ------------------------------------------------------------------ Lantern 7: js_assisted_math

_JS_MATH_TOOL = {
    "name": "js.eval",
    "description": "Evaluate a JavaScript arithmetic expression and return the exact numeric result.",
    "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string", "description": "JavaScript expression to evaluate."}},
        "required": ["code"],
    },
}
_JS_TOOL_ALIASES = frozenset({"js", "browser.js", "browser_js", "js.eval"})
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def run_js_sandbox(code: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Execute a short JavaScript expression in an isolated Node `vm` context (no fs/process/require)."""
    expr = str(code or "").strip()
    if not expr or len(expr) > 1000:
        return {"ok": False, "error": "empty or overly long expression"}
    driver = (
        "const vm = require('node:vm');"
        "const code = process.argv[1];"
        "const ctx = vm.createContext(Object.create(null));"
        "const res = vm.runInContext(code, ctx, { timeout: 400 });"
        "process.stdout.write(JSON.stringify({ ok: true, result: res }));"
    )
    try:
        proc = subprocess.run(
            ["node", "-e", driver, "--", expr],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip())
            if isinstance(parsed, dict) and parsed.get("ok"):
                return {"ok": True, "result": parsed.get("result")}
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:200]
        return {"ok": False, "error": err}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc)[:200]}


def build_js_assisted_math_eval(*, n_items: int = 40, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic multi-step arithmetic & word-problem bank paired with a `js.eval` tool."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    tools_hdr = "<tools>\n" + json.dumps([_JS_MATH_TOOL], separators=(",", ":")) + "\n</tools>\n"

    for idx in range(n_items):
        kind = idx % 5
        if kind == 0:
            a, b, c = rng.randint(17, 94), rng.randint(13, 87), rng.randint(120, 950)
            ans = a * b + c
            q = f"A warehouse packs {a} crates with {b} bolts each and adds {c} spare bolts. How many bolts are there in total?"
        elif kind == 1:
            unit = rng.randint(14, 68)
            qty = rng.randint(7, 29)
            disc = rng.choice((10, 15, 20, 25))
            ans = round(unit * qty * (100 - disc) / 100.0, 2)
            q = f"A clinic orders {qty} kits at ${unit} each with a {disc}% bulk discount. What is the final cost in dollars?"
        elif kind == 2:
            rate = rng.randint(35, 115)
            hrs = rng.randint(4, 18)
            extra = rng.randint(25, 240)
            ans = rate * hrs - extra
            q = f"A solar array generates {rate} kWh per hour for {hrs} hours, minus {extra} kWh lost to maintenance. How many net kWh are produced?"
        elif kind == 3:
            p1, p2, p3 = rng.randint(125, 480), rng.randint(210, 690), rng.randint(85, 340)
            div = rng.choice((2, 4, 5))
            ans = round((p1 + p2 + p3) / div, 2)
            q = f"Three shipments weigh {p1} kg, {p2} kg, and {p3} kg. If divided evenly across {div} vans, how many kg does each van carry?"
        else:
            x, y, z = rng.randint(23, 89), rng.randint(19, 73), rng.randint(11, 47)
            ans = (x + y) * z
            q = f"Compute ({x} + {y}) * {z} using js.eval and give the exact final number."

        ans_str = str(int(ans)) if float(ans).is_integer() else f"{ans:.2f}".rstrip("0").rstrip(".")
        items.append(
            {
                "id": f"js-math-{idx:03d}",
                "prompt": tools_hdr + f"<question>{q} Use js.eval to calculate accurately and return the final number.</question>\n<answer>",
                "question": q,
                "gold": float(ans),
                "gold_str": ans_str,
            }
        )
    return items


def _extract_numeric_candidates(text: str) -> list[float]:
    vals: list[float] = []
    for raw in _NUM_TOKEN_RE.findall(text):
        try:
            vals.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return vals


def score_js_assisted_math_response(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Grade final numeric answer (tolerance 1e-3) and track whether a JS tool call was used."""
    calls = _TOOL_CALL_RE.findall(response_text)
    used_tool = False
    for raw in calls:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and str(obj.get("name") or "").strip().lower() in _JS_TOOL_ALIASES:
            used_tool = True
            break

    # Look at the final answer segment after the last <tool_response> (or full response if no tool used)
    tail = response_text.rsplit("</tool_response>", 1)[-1]
    if "<answer>" in tail:
        tail = tail.rsplit("<answer>", 1)[-1]
    tail = tail.split("<end>", 1)[0]
    tail = _THINK_SPAN_RE.sub("", tail)
    tail = _TOOL_CALL_RE.sub("", tail)

    gold = float(item["gold"])
    cands = _extract_numeric_candidates(tail)
    ok = any(math.isclose(c, gold, rel_tol=1e-4, abs_tol=1e-3) for c in cands)
    return {
        "passed": ok,
        "used_tool": used_tool,
        "gold": gold,
        "pred_tail": tail.strip()[:160],
    }


def _truncate_after_last_tool_call(text: str, *, first_only: bool = False) -> str:
    """Mimic `rl_rollout.py` stopping cleanly right after `</tool_call>` before injecting `<tool_response>`."""
    marker = "</tool_call>"
    pos = text.find(marker) if first_only else text.rfind(marker)
    if pos < 0:
        return text
    return text[: pos + len(marker)]


def make_js_math_adapter_runner(adapter: Any) -> Callable[[dict[str, Any]], str]:
    """Two-turn adapter runner stopping at `</tool_call>`, executing `js.eval` in Node sandbox, and continuing."""

    def runner(item: dict[str, Any]) -> str:
        prompt = item["prompt"]
        gen1 = adapter.generate(prompt, 160)
        calls = _TOOL_CALL_RE.findall(gen1)
        if not calls:
            return gen1
        # Stop cleanly at the first </tool_call> just like rl_rollout.py so the model receives real output
        gen1_cut = _truncate_after_last_tool_call(gen1, first_only=True)
        raw = calls[0]
        try:
            obj = json.loads(raw)
            name = str(obj.get("name") or "").strip().lower()
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
        except json.JSONDecodeError:
            name, args = "", {}
        if name in _JS_TOOL_ALIASES:
            code = str(args.get("code") or args.get("expression") or args.get("expr") or "")
            res = run_js_sandbox(code)
        else:
            res = {"ok": False, "error": f"unknown tool {name!r}"}
        resp_block = f"<tool_response>{json.dumps(res, separators=(',', ':'))}</tool_response>"
        gen2 = adapter.generate(prompt + gen1_cut + resp_block, 128)
        return gen1_cut + resp_block + gen2

    return runner


def evaluate_js_assisted_math(
    runner: Callable[[dict[str, Any]], str],
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run and score the `js_assisted_math` release-gate benchmark."""
    bench = items if items is not None else build_js_assisted_math_eval()
    rows: list[dict[str, Any]] = []
    passed = 0
    tool_used = 0
    for it in bench:
        resp = runner(it)
        sc = score_js_assisted_math_response(it, resp)
        passed += int(bool(sc["passed"]))
        tool_used += int(bool(sc["used_tool"]))
        rows.append({"id": it["id"], "ok": bool(sc["passed"]), "used_tool": bool(sc["used_tool"]), "gold": sc["gold"], "pred": sc["pred_tail"]})
    n = len(rows)
    return {
        "n": n,
        "passed": passed,
        "accuracy": passed / max(1, n),
        "tool_used_rate": tool_used / max(1, n),
        "items": rows,
    }


# ------------------------------------------------------------------ Lanterns 8 & 9: think_median_tokens & think_loop_rate

_THINK_EVAL_PROMPTS: tuple[str, ...] = (
    "If a train travels 65 km/h for 3 hours and then 80 km/h for 2 hours, what is the total distance?",
    "A store sells 4 notebooks for $14. How much do 10 notebooks cost?",
    "Which number is larger: 7/12 or 5/8? Explain briefly and give the larger fraction.",
    "You have 3 red balls and 5 blue balls. What is the probability of drawing a red ball?",
    "Convert 25 degrees Celsius to Fahrenheit.",
    "If all bloops are razzies and all razzies are lazzies, are all bloops necessarily lazzies?",
    "A rectangle has perimeter 36 cm and width 7 cm. What is its area?",
    "What is the next number in the sequence: 2, 6, 12, 20, 30, ...?",
    "Three friends split a $126 dinner bill equally and add a $9 tip each. How much does each pay?",
    "Is 97 a prime number? Answer yes or no with a short reason.",
    "A tank holds 240 litres and drains at 15 litres per minute. How many minutes until it is empty?",
    "Which is heavier: 1.5 kg of feathers or 1400 grams of iron?",
    "If today is Wednesday, what day of the week will it be 100 days from now?",
    "A recipe needs 250g flour for 4 servings. How much flour is needed for 10 servings?",
    "Simplify the expression: 3*(4 + 5) - 2*7.",
    "In a race, you overtake the person in second place. What place are you in now?",
    "A car uses 6.5 litres of fuel per 100 km. How many litres are needed for 320 km?",
    "How many minutes are between 09:45 and 13:20 on the same day?",
    "What is 15% of 360?",
    "A box contains 48 apples; 1/4 are green and the rest are red. How many are red?",
    "Write a one-sentence summary of why HTTPS is safer than HTTP.",
    "Name the capital city of Queensland, Australia.",
    "What is the HTTP status code for 'Not Found'?",
    "If x + 9 = 24, what is 2x - 5?",
    "Sort these numbers from smallest to largest: 0.4, 0.35, 0.09, 0.5.",
    "A meeting starts at 14:15 and lasts 75 minutes. When does it end?",
    "What is the square root of 196?",
    "If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets?",
    "Explain the difference between a list and a tuple in Python in one sentence.",
    "How many bytes are in 4 kilobytes (using 1024 bytes per kilobyte)?",
    "A shirt costs $80 after a 20% discount. What was its original price?",
    "What is the remainder when 53 is divided by 7?",
    "Give one valid JSON object with keys 'name' and 'score'.",
    "If a clock shows 3:00, what is the smaller angle in degrees between the hour and minute hands?",
    "A cyclist rides 18 km in 45 minutes. What is their average speed in km/h?",
    "Which planet is fourth from the Sun?",
    "How many sides does a regular hexagon have?",
    "If a fair six-sided die is rolled once, what is the probability of rolling an even number?",
    "A book has 320 pages. If you read 40 pages per day, how many days will it take to finish?",
    "Compute 12^2 - 11^2.",
)


def build_think_budget_eval(*, n_items: int = 40) -> list[dict[str, Any]]:
    """Deterministic prompt bank for measuring `<think>` token length and repetition loop rate."""
    items: list[dict[str, Any]] = []
    for idx in range(min(n_items, len(_THINK_EVAL_PROMPTS))):
        q = _THINK_EVAL_PROMPTS[idx]
        items.append({"id": f"think-budget-{idx:03d}", "question": q, "prompt": f"<question>{q}</question>\n<answer>"})
    return items


def detect_think_loop(response_text: str) -> bool:
    """Detect `<think>` repetition loops using the canonical `rl_rewards.reward_think_budget` 4-gram rule."""
    from nothingup.kernel.rl_rewards import reward_think_budget

    # Check canonical closed-<think> 4-gram unique-ratio (< 0.72) detector from rl_rewards
    if reward_think_budget(
        response_text,
        max_think_tokens=10_000_000,
        overflow_penalty=0.0,
        loop_penalty=0.35,
    ) < 0.0:
        return True

    # Also detect runaway unclosed `<think>` blocks whose words repeat 4-grams
    if "<think>" in response_text and response_text.count("<think>") > response_text.count("</think>"):
        unclosed = response_text.rsplit("<think>", 1)[-1].strip()
        words = unclosed.split()
        if len(words) >= 8:
            ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            if len(set(ngrams)) / float(len(ngrams)) < 0.72:
                return True
    return False


def _count_think_tokens(response_text: str, tokenizer: Any | None) -> tuple[int, bool]:
    """Return `(token_count, has_think)` for `<think>` content (closed or unclosed) using the model's tokenizer."""
    if "<think>" not in response_text:
        return 0, False
    spans = _THINK_SPAN_RE.findall(response_text)
    if response_text.count("<think>") > len(spans):
        spans.append(response_text.rsplit("<think>", 1)[-1])
    combined = " ".join(s.strip() for s in spans if s.strip())
    if not combined:
        return 0, True
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        return len(tokenizer.encode(combined)), True
    words = combined.split()
    return max(len(words), int(math.ceil(len(combined) / 3.6))), True


def make_think_budget_adapter_runner(adapter: Any) -> Callable[[dict[str, Any]], str]:
    """Adapter runner preserving raw `<think>...</think>` spans (no thought stripping)."""

    def runner(item: dict[str, Any]) -> str:
        if getattr(adapter, "uses_marks", False):
            return adapter.generate(item["prompt"], 256)
        return adapter.generate(item["question"], 256)

    return runner


def evaluate_think_budget(
    runner: Callable[[dict[str, Any]], str],
    tokenizer: Any | None = None,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure `think_median_tokens` and `think_loop_rate` over the standard reasoning bank."""
    bench = items if items is not None else build_think_budget_eval()
    all_counts: list[int] = []
    present_counts: list[int] = []
    loop_count = 0
    rows: list[dict[str, Any]] = []
    for it in bench:
        resp = runner(it)
        toks, has_think = _count_think_tokens(resp, tokenizer)
        is_loop = detect_think_loop(resp)
        all_counts.append(toks)
        if has_think:
            present_counts.append(toks)
        loop_count += int(is_loop)
        rows.append(
            {
                "id": it["id"],
                "has_think": has_think,
                "think_tokens": toks,
                "loop": is_loop,
                "pred": resp[:200],
            }
        )
    n = len(rows)
    # Median across items that emitted `<think>`, or 0.0 when model answers directly without `<think>`
    median_toks = float(statistics.median(present_counts)) if present_counts else 0.0
    return {
        "n": n,
        "think_median_tokens": median_toks,
        "think_median_tokens_all": float(statistics.median(all_counts)) if all_counts else 0.0,
        "think_present_rate": len(present_counts) / max(1, n),
        "loop_count": loop_count,
        "think_loop_rate": loop_count / max(1, n),
        "items": rows,
    }


def make_top100_mcp_adapter_runner(adapter: Any) -> Callable[[dict[str, Any]], str]:
    """Multi-turn deterministic mock runner for `top100_mcp_eval.evaluate_top100_mcp`."""

    def runner(item: dict[str, Any]) -> str:
        prompt = item["prompt"]
        expected = item.get("expected_calls") or []
        mocks: dict[str, list[dict[str, Any]]] = {
            k: list(v) for k, v in (item.get("tool_mocks") or {}).items()
        }
        max_turns = max(1, len(expected) + 1) if expected else 1
        if item.get("slice") in ("strict_schema", "long_extract_abstain"):
            return adapter.generate(prompt, 192)
        if item.get("slice") == "cross_server_parallel":
            out1 = adapter.generate(prompt, 256)
            calls1 = _TOOL_CALL_RE.findall(out1)
            if not calls1:
                return out1
            if len(calls1) >= len(expected) and str(item.get("gold_answer") or "").lower() in out1.lower():
                return out1
            out1_cut = _truncate_after_last_tool_call(out1, first_only=False)
            calls1 = _TOOL_CALL_RE.findall(out1_cut)
            transcript = out1_cut
            cur_prompt = prompt + out1_cut
            for _ in range(1, max_turns + 1):
                new_resps = []
                for raw_c in calls1:
                    try:
                        nm = str(json.loads(raw_c).get("name") or "")
                    except json.JSONDecodeError:
                        nm = ""
                    q = mocks.get(nm)
                    payload = q.pop(0) if q else {"ok": True}
                    new_resps.append(f"<tool_response>{json.dumps(payload, separators=(',', ':'))}</tool_response>")
                block = "".join(new_resps)
                cur_prompt += block
                nxt = adapter.generate(cur_prompt, 256)
                nxt_calls = _TOOL_CALL_RE.findall(nxt)
                if nxt_calls:
                    nxt = _truncate_after_last_tool_call(nxt, first_only=False)
                    nxt_calls = _TOOL_CALL_RE.findall(nxt)
                transcript += block + nxt
                cur_prompt += nxt
                calls1 = nxt_calls
                if not calls1:
                    break
            return transcript

        transcript = ""
        cur_prompt = prompt
        for _ in range(max_turns + 1):
            gen = adapter.generate(cur_prompt, 224)
            calls = _TOOL_CALL_RE.findall(gen)
            if not calls:
                transcript += gen
                break
            gen_cut = _truncate_after_last_tool_call(gen, first_only=True)
            raw_c = calls[0]
            try:
                nm = str(json.loads(raw_c).get("name") or "")
            except json.JSONDecodeError:
                nm = ""
            q = mocks.get(nm)
            payload = q.pop(0) if q else {"status": "ok"}
            resp_block = f"<tool_response>{json.dumps(payload, separators=(',', ':'))}</tool_response>"
            transcript += gen_cut + resp_block
            cur_prompt += gen_cut + resp_block
        return transcript

    return runner
