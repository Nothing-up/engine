"""Automated stage-end graduation gate runner for multi-stage flagship voyages.

Evaluates stage-specific objective criteria and returns a structured verdict recommending
``advance``, ``release``, or ``hold``. ``auto_advance`` defaults to ``False`` so human
review remains the default unless explicitly opted in.
"""

from __future__ import annotations

from typing import Any

from nothingup.eval.flagship_100m_gate import evaluate_flagship_100m_gate

DEFAULT_STAGE_THRESHOLDS: dict[int, dict[str, Any]] = {
    1: {
        "niah_8k_min": 0.625,
        "uuid_4k_min": 5.0 / 6.0,
    },
    3: {
        "q4_uuid_4k_min": 5.0 / 6.0,
        "q4_prose_delta_pct_max": 0.5,
        "require_qat_embeddings_rounded": True,
    },
    5: {
        "require_assistant_mask_verified": True,
        "require_bfcl_live_improved": True,
    },
}

_NEXT_STAGE: dict[int, int | None] = {
    1: 2,
    2: 3,
    3: 4,
    4: 5,
    5: 6,
    6: 7,
    7: None,
}


def _check_gte(checks: list[dict[str, Any]], name: str, metric: str, value: Any, target: float) -> None:
    passed = isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) >= float(target)
    checks.append({"name": name, "metric": metric, "value": value, "target": f">= {target}", "passed": passed})


def _check_lte(checks: list[dict[str, Any]], name: str, metric: str, value: Any, target: float) -> None:
    passed = isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) <= float(target)
    checks.append({"name": name, "metric": metric, "value": value, "target": f"<= {target}", "passed": passed})


def _check_true(checks: list[dict[str, Any]], name: str, metric: str, value: Any) -> None:
    passed = value is True
    checks.append({"name": name, "metric": metric, "value": value, "target": "== True", "passed": passed})


def evaluate_stage_gate(
    stage_ordinal: int,
    scores: dict[str, Any],
    *,
    thresholds: dict[str, Any] | None = None,
    auto_advance: bool = False,
) -> dict[str, Any]:
    """Evaluate graduation criteria for a charter stage ordinal (1, 3, 5, or 7)."""
    stage = int(stage_ordinal)
    th = {**DEFAULT_STAGE_THRESHOLDS.get(stage, {}), **(thresholds or {})}
    checks: list[dict[str, Any]] = []

    if stage == 1:
        _check_gte(checks, "NIAH 8k Recall", "niah_8k", scores.get("niah_8k"), float(th["niah_8k_min"]))
        _check_gte(checks, "UUID 4k Retrieval", "uuid_4k", scores.get("uuid_4k"), float(th["uuid_4k_min"]))
    elif stage == 3:
        _check_gte(checks, "Q4 UUID 4k Retrieval", "q4_uuid_4k", scores.get("q4_uuid_4k"), float(th["q4_uuid_4k_min"]))
        _check_lte(
            checks,
            "Q4 Prose Drift (%)",
            "q4_prose_delta_pct",
            scores.get("q4_prose_delta_pct"),
            float(th["q4_prose_delta_pct_max"]),
        )
        if th.get("require_qat_embeddings_rounded", True):
            _check_true(
                checks,
                "QAT Embeddings Rounded",
                "qat_embeddings_rounded",
                scores.get("qat_embeddings_rounded"),
            )
    elif stage == 5:
        if th.get("require_assistant_mask_verified", True):
            _check_true(
                checks,
                "Assistant Mask Verified",
                "assistant_mask_verified",
                scores.get("assistant_mask_verified"),
            )
        if th.get("require_bfcl_live_improved", True):
            _check_true(
                checks,
                "BFCL Live Improved",
                "bfcl_live_improved",
                scores.get("bfcl_live_improved"),
            )
    elif stage == 7:
        rel = evaluate_flagship_100m_gate(scores, require_top100_mcp=True)
        passed = bool(rel["passed"])
        action = "release" if (passed and auto_advance) else "hold"
        return {
            "passed": passed,
            "stage": stage,
            "next_stage": None,
            "action": action,
            "checks": list(rel["checks"]),
            "failed_checks": list(rel["failed_checks"]),
        }
    else:
        raise ValueError(f"unsupported stage_ordinal for stage gate: {stage} (expected 1, 3, 5, or 7)")

    failed = [c["name"] for c in checks if not c["passed"]]
    passed = len(failed) == 0
    next_stage = _NEXT_STAGE.get(stage)
    action = ("advance" if next_stage is not None else "release") if (passed and auto_advance) else "hold"
    return {
        "passed": passed,
        "stage": stage,
        "next_stage": next_stage,
        "action": action,
        "checks": checks,
        "failed_checks": failed,
    }
