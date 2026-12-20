"""Release graduation gate & 20-tool schema needle-in-a-haystack eval for the flagship Nothing Up 100M."""

from __future__ import annotations

import json
import random
import re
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
