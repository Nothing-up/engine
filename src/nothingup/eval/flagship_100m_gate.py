"""Release graduation gate for the flagship Nothing Up 100M Browser-Native Agentic Micro-Operator."""

from __future__ import annotations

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
    require_commercial_clean: bool = True


def evaluate_flagship_100m_gate(
    metrics: dict[str, Any],
    *,
    thresholds: Flagship100MThresholds = Flagship100MThresholds(),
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
