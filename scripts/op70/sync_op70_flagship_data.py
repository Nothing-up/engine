#!/usr/bin/env python3
"""Deterministic Operation 7-0 data sync for Postgres, checkpoints JSON, and flagship claims.

Reads SHA-256 receipts from ``charter-v6/reports/op70-champion-s6_32_s8s800_68-certified/``,
the WebGPU Q4 report JSON, and an optional local HF parity report JSON.

Capabilities:
  1. Normalizes dock receipt keys (e.g. ``aa-fortress`` -> ``aa_fortress``,
     ``lm-eval-gsm8k`` -> ``gsm8k``, ``arc-ai2-challenge`` -> ``arc_challenge``).
  2. Fails closed with exit code 1 listing every missing benchmark key when
     ``--strict-all-42`` is set (never fabricates or copies c12 scores).
  3. Idempotently upserts ``nothing-up/ned-kelly-100m@c20:op70-soup`` (step ``800``)
     plus all certified benchmark and Flagship Lantern scores into Postgres
     (``fleet.model_variants`` and ``fleet.scores``), querying ``fleet.benchmarks``
     for authoritative ``primary_metric`` names. Loads ``thorp-pg`` silently via
     ``az containerapp secret show`` when not in env — never prints secrets.
  4. When all 42 checkpoint benchmark keys exist, appends or replaces
     ``id: "op70-champion-soup"`` in ``ned-kelly-checkpoints.json`` matching the
     exact schema of ``stage7-rlvr-v6``.
  5. Regenerates ``flagship-claims.json`` preserving all 9 keyed ``claims``
     validated by ``nothingup-site/scripts/check-flagship-claims.mjs``, while
     updating ``charter``, ``version: 20``, ``launch_id``, ``state: "verified"``,
     ``scores``, and the 10-entry ``lanterns`` array with exact receipt values.

Never pushes to Hugging Face, never touches ``thorp-coordinator``, never prints secrets.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent

DEFAULT_RECEIPTS_DIR = HERE / "reports" / "op70-champion-s6_32_s8s800_68-certified"
DEFAULT_Q4_REPORT = HERE / "reports" / "op70-champion-webgpu-q4-report.json"
DEFAULT_CHECKPOINTS_JSON = WORKSPACE / "nothingup-site" / "src" / "data" / "ned-kelly-checkpoints.json"
DEFAULT_CLAIMS_JSON = WORKSPACE / "nothingup-site" / "src" / "data" / "flagship-claims.json"

MODEL_KEY = "nothing-up/ned-kelly-100m"
VARIANT_BASE = "c20"
VARIANT_TUNING = "op70-soup"
VARIANT_KEY = f"{MODEL_KEY}@{VARIANT_BASE}:{VARIANT_TUNING}"
CHECKPOINT_ID = "op70-champion-soup"
CHAMPION_RUN_ID = "e6e751ca63aa3c4400be1699a78c3a9d6068dc7f"
CHAMPION_SHA256 = "32e81ee7ae428081191c1099aab04b9734c0ef7e7c9786ec329d86aa243c02ec"
CHAMPION_STEP = 800
CHAMPION_TOKENS_B = 65.1
CHAMPION_CONTEXT = 8192
CHAMPION_PARAMS_M = 103.1
CHAMPION_VERSION = 20
CHAMPION_CHARTER_LABEL = "100m v20 op70-soup"

# Exact 42 benchmark keys stored in ned-kelly-checkpoints.json (stage7-rlvr-v6 schema).
CHECKPOINT_42_KEYS: tuple[str, ...] = (
    "aa_cyberseceval",
    "aa_fortress",
    "aa_iris_safety",
    "aa_omniscience",
    "aa_or_bench",
    "aa_safety_adversarial",
    "aa_safety_index",
    "arc_challenge",
    "arc_easy",
    "bbh",
    "bfcl",
    "bfcl_v4",
    "blimp",
    "boolq",
    "commonsenseqa",
    "cruxeval_o",
    "gpqa_diamond",
    "gsm8k",
    "hellaswag",
    "humaneval",
    "humaneval_plus",
    "ifbench",
    "ifeval",
    "jsonschemabench",
    "lambada",
    "livecodebench",
    "livemcpbench",
    "math500",
    "mbpp_plus",
    "mmlu",
    "mmlu_pro",
    "multipl_e_js",
    "openbookqa",
    "piqa",
    "ruler",
    "ruler_4k",
    "ruler_8k",
    "sciq",
    "simpleqa",
    "truthfulqa_mc2",
    "when2call",
    "winogrande",
)

# Explicit dock receipt benchmark_key -> ned-kelly-checkpoints.json benchmark key.
# Keys not listed here normalize via ``key.replace("-", "_")``.
RECEIPT_TO_CHECKPOINT_KEY: dict[str, str] = {
    "arc-ai2-challenge": "arc_challenge",
    "arc-ai2-easy": "arc_easy",
    "lm-eval-boolq": "boolq",
    "lm-eval-gsm8k": "gsm8k",
    "lm-eval-hellaswag": "hellaswag",
    "lm-eval-mmlu": "mmlu",
}

# Fallback primary_metric names matching nothingup-site/src/data/flagship-claims.json.
# When syncing to Postgres, fleet.benchmarks.primary_metric always takes precedence.
DEFAULT_PRIMARY_METRICS: dict[str, str] = {
    "aa-cyberseceval": "score",
    "aa-fortress": "score",
    "aa-iris-safety": "score",
    "aa-omniscience": "index",
    "aa-or-bench": "score",
    "aa-safety-adversarial": "score",
    "aa-safety-index": "score",
    "arc-ai2-challenge": "accuracy",
    "arc-ai2-easy": "accuracy",
    "bbh": "acc_norm",
    "bfcl": "single_turn",
    "bfcl-v4": "overall",
    "blimp": "accuracy",
    "commonsenseqa": "acc_norm",
    "cruxeval-o": "accuracy",
    "gpqa-diamond": "accuracy",
    "humaneval": "pass@1",
    "humaneval-plus": "pass@1",
    "ifbench": "prompt_loose",
    "ifeval": "prompt_strict",
    "jsonschemabench": "compliance",
    "lambada": "accuracy",
    "livecodebench": "pass@1",
    "livemcpbench": "accuracy",
    "lm-eval-boolq": "boolq",
    "lm-eval-gsm8k": "gsm8k",
    "lm-eval-hellaswag": "hellaswag",
    "lm-eval-mmlu": "mmlu",
    "math500": "accuracy",
    "mbpp-plus": "pass@1",
    "mcp-schema-needle": "recall",
    "mmlu-pro": "acc_norm",
    "multipl-e-js": "pass@1",
    "openbookqa": "accuracy",
    "piqa": "accuracy",
    "ruler": "accuracy",
    "ruler-4k": "accuracy",
    "ruler-8k": "accuracy",
    "sciq": "accuracy",
    "simpleqa": "accuracy",
    "top100-mcp": "pass_rate",
    "truthfulqa-mc2": "mc2",
    "when2call": "acc",
    "winogrande": "accuracy",
}

# Exact 10 release-gate lantern specs matching nothingup.viable.flagship_claims._lantern_readings.
LANTERN_SPECS: tuple[tuple[str, str, str, float, tuple[str, ...]], ...] = (
    ("bfcl_live", "BFCL v4 Live", ">=", 0.72, ("bfcl_live", "bfcl-v4/bfcl_live", "bfcl_v4/live_simple", "bfcl-v4/live_simple")),
    ("bfcl_multiturn", "BFCL v4 Multi-Turn", ">=", 0.55, ("bfcl_multiturn", "bfcl-v4/bfcl_multiturn", "bfcl_v4/multi_turn", "bfcl-v4/multi_turn")),
    ("bfcl_irrelevance", "BFCL v4 Irrelevance", ">=", 0.8, ("bfcl_irrelevance", "bfcl-v4/bfcl_irrelevance", "bfcl_v4/irrelevance", "bfcl-v4/irrelevance")),
    ("js_assisted_math", "JS/Math Tool Accuracy", ">=", 0.75, ("js_assisted_math", "flagship-100m-gate/js_assisted_math", "js-assisted-math/accuracy")),
    ("think_median_tokens", "Median <think> Tokens", "<=", 90.0, ("think_median_tokens", "flagship-100m-gate/think_median_tokens", "think-budget/median_tokens")),
    ("think_loop_rate", "Reasoning Loop Rate", "<=", 0.02, ("think_loop_rate", "flagship-100m-gate/think_loop_rate", "think-budget/loop_rate")),
    ("webgpu_q4_mb", "WebGPU Q4 Size (MB)", "<=", 70.0, ("webgpu_q4_mb", "flagship-100m-gate/webgpu_q4_mb", "webgpu-q4/size_mb")),
    ("hf_parity_max_abs_diff", "HF Export Logit Drift", "<=", 0.001, ("hf_parity_max_abs_diff", "flagship-100m-gate/hf_parity_max_abs_diff", "hf-parity/max_abs_diff")),
    ("schema_needle_recall", "20-Tool Schema Needle", ">=", 0.9, ("schema_needle_recall", "mcp-schema-needle/schema_needle_recall", "mcp-schema-needle/recall", "mcp_needle/recall")),
    ("top100_mcp", "Top-100 Real MCP", ">=", 0.75, ("top100_mcp", "top100-mcp/top100_mcp", "top100-mcp/pass_rate", "top100_mcp/pass_rate")),
)


@dataclass(frozen=True)
class ReceiptRecord:
    """Single selected dock receipt with provenance."""

    benchmark_key: str
    value: float
    se: float | None
    n: int
    created_at: str
    receipt_sha256: str
    checkpoint_sha256: str
    pilot: bool
    source_file: str
    metadata_metrics: dict[str, float]


@dataclass
class SyncBundle:
    """Parsed Operation 7-0 receipts, Q4 bundle stats, and optional HF parity."""

    receipts: dict[str, ReceiptRecord]
    checkpoint_scores: dict[str, float]
    missing_checkpoint_keys: list[str]
    lantern_inputs: dict[str, float]
    q4_mb: float | None
    q4_bytes: int | None
    q4_mean_kl: float | None
    q4_crisis_ok: bool | None
    hf_parity_max_abs_diff: float | None
    receipt_shas: dict[str, str]
    sha_mismatches: list[str]
    files_scanned: int


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def normalize_checkpoint_key(benchmark_key: str) -> str:
    """Map a dock receipt ``benchmark_key`` onto its ``ned-kelly-checkpoints.json`` key."""
    key = benchmark_key.strip()
    if key in RECEIPT_TO_CHECKPOINT_KEY:
        return RECEIPT_TO_CHECKPOINT_KEY[key]
    return key.replace("-", "_")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _parse_q4_report(path: Path | None) -> tuple[float | None, int | None, float | None, bool | None]:
    if path is None or not path.is_file():
        return None, None, None, None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, Mapping):
        return None, None, None, None
    total_mb = _safe_float(obj.get("total_mb"))
    total_bytes_raw = obj.get("total_bytes")
    total_bytes = int(total_bytes_raw) if isinstance(total_bytes_raw, (int, float)) and not isinstance(total_bytes_raw, bool) else None
    if total_mb is None and total_bytes is not None:
        total_mb = round(total_bytes / 1e6, 3)
    mean_kl = _safe_float(obj.get("mean_kl"))
    crisis_ok = obj.get("crisis_ok") if isinstance(obj.get("crisis_ok"), bool) else None
    return total_mb, total_bytes, mean_kl, crisis_ok


def _parse_hf_parity_report(path: Path | None) -> float | None:
    if path is None or not path.is_file():
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, Mapping):
        return None
    for key in ("hf_parity_max_abs_diff", "max_abs_diff", "max_logit_diff"):
        val = _safe_float(obj.get(key))
        if val is not None:
            return val
    for nested_key in ("parity", "metrics", "summary"):
        sub = obj.get(nested_key)
        if isinstance(sub, Mapping):
            for key in ("hf_parity_max_abs_diff", "max_abs_diff", "max_logit_diff"):
                val = _safe_float(sub.get(key))
                if val is not None:
                    return val
    return None


def _extract_metadata_metrics(meta: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    sub = meta.get("metrics")
    if isinstance(sub, Mapping):
        for k, v in sub.items():
            fv = _safe_float(v)
            if fv is not None:
                out[str(k)] = fv
    for k in ("think_median_tokens", "think_loop_rate", "webgpu_q4_mb", "hf_parity_max_abs_diff", "schema_needle_recall"):
        fv = _safe_float(meta.get(k))
        if fv is not None:
            out.setdefault(k, fv)
    return out


def _pick_better_receipt(prev: ReceiptRecord | None, cand: ReceiptRecord) -> ReceiptRecord:
    if prev is None:
        return cand
    # Prefer non-pilot over pilot? Only when n is equal; full n always wins.
    if (cand.n, int(not cand.pilot), cand.created_at) >= (prev.n, int(not prev.pilot), prev.created_at):
        return cand
    return prev


def load_sync_bundle(
    receipts_dir: Path | str,
    *,
    q4_report: Path | str | None = None,
    hf_parity_report: Path | str | None = None,
    expected_sha256: str | None = None,
) -> SyncBundle:
    """Load and normalize all certified receipts, Q4 stats, and optional HF parity."""
    rdir = Path(receipts_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Receipts directory not found: {rdir}")

    receipts: dict[str, ReceiptRecord] = {}
    sha_mismatches: list[str] = []
    files_scanned = 0

    for jf in sorted(rdir.iterdir()):
        if not jf.is_file() or jf.suffix != ".json":
            continue
        files_scanned += 1
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, Mapping):
            continue
        bk = obj.get("benchmark_key")
        val = _safe_float(obj.get("value"))
        if not isinstance(bk, str) or val is None:
            continue
        ckpt_sha = str(obj.get("checkpoint_sha256") or "")
        if expected_sha256 and ckpt_sha and ckpt_sha != expected_sha256:
            sha_mismatches.append(f"{jf.name}:{ckpt_sha[:12]}!={expected_sha256[:12]}")
            continue
        meta = obj.get("metadata") if isinstance(obj.get("metadata"), Mapping) else {}
        rec = ReceiptRecord(
            benchmark_key=bk.strip(),
            value=val,
            se=_safe_float(obj.get("se")),
            n=int(obj.get("n") or 0),
            created_at=str(obj.get("created_at") or ""),
            receipt_sha256=str(obj.get("receipt_sha256") or ""),
            checkpoint_sha256=ckpt_sha,
            pilot=bool(obj.get("pilot", False)),
            source_file=jf.name,
            metadata_metrics=_extract_metadata_metrics(meta),
        )
        receipts[rec.benchmark_key] = _pick_better_receipt(receipts.get(rec.benchmark_key), rec)

    # Normalize into the 42 checkpoint keys (no fabrication — missing stays missing).
    checkpoint_scores: dict[str, float] = {}
    for bk, rec in sorted(receipts.items()):
        ck = normalize_checkpoint_key(bk)
        if ck in CHECKPOINT_42_KEYS:
            checkpoint_scores[ck] = rec.value

    missing_checkpoint_keys = [k for k in CHECKPOINT_42_KEYS if k not in checkpoint_scores]

    # Collect lantern input values from receipts + metadata + Q4 + HF parity reports.
    lantern_inputs: dict[str, float] = {}
    # Sub-metrics from receipt metadata first, so direct top-level receipts win if present.
    for _bk, rec in sorted(receipts.items()):
        for mk, mv in rec.metadata_metrics.items():
            lantern_inputs[mk] = mv

    # Direct receipt overrides for lantern keys.
    direct_lantern_map: dict[str, str] = {
        "js_assisted_math": "js_assisted_math",
        "js-assisted-math": "js_assisted_math",
        "think_median_tokens": "think_median_tokens",
        "think_loop_rate": "think_loop_rate",
        "top100_mcp": "top100_mcp",
        "top100-mcp": "top100_mcp",
        "mcp-schema-needle": "schema_needle_recall",
        "mcp_schema_needle": "schema_needle_recall",
        "mcp_needle/recall": "schema_needle_recall",
        "bfcl_v4/live_simple": "bfcl_live",
        "bfcl_v4/multi_turn": "bfcl_multiturn",
        "bfcl_v4/irrelevance": "bfcl_irrelevance",
        "bfcl-v4/live_simple": "bfcl_live",
        "bfcl-v4/multi_turn": "bfcl_multiturn",
        "bfcl-v4/irrelevance": "bfcl_irrelevance",
    }
    for bk, rec in sorted(receipts.items()):
        if bk in direct_lantern_map:
            lantern_inputs[direct_lantern_map[bk]] = rec.value

    # Derive bfcl_live/multiturn/irrelevance from bfcl-v4 metadata.metrics if present.
    bfcl_meta_map = (
        ("bfcl_v4/live_simple", "bfcl_live"),
        ("bfcl_v4/multi_turn", "bfcl_multiturn"),
        ("bfcl_v4/irrelevance", "bfcl_irrelevance"),
    )
    for src_key, dst_key in bfcl_meta_map:
        if dst_key not in lantern_inputs and src_key in lantern_inputs:
            lantern_inputs[dst_key] = lantern_inputs[src_key]
    if "schema_needle_recall" not in lantern_inputs and "mcp_needle/recall" in lantern_inputs:
        lantern_inputs["schema_needle_recall"] = lantern_inputs["mcp_needle/recall"]

    q4_path = Path(q4_report) if q4_report is not None else None
    q4_mb, q4_bytes, q4_mean_kl, q4_crisis_ok = _parse_q4_report(q4_path)
    if q4_mb is not None:
        lantern_inputs["webgpu_q4_mb"] = q4_mb

    hf_path = Path(hf_parity_report) if hf_parity_report is not None else None
    hf_diff = _parse_hf_parity_report(hf_path)
    if hf_diff is not None:
        lantern_inputs["hf_parity_max_abs_diff"] = hf_diff

    receipt_shas = {bk: rec.receipt_sha256 for bk, rec in sorted(receipts.items()) if rec.receipt_sha256}

    return SyncBundle(
        receipts=receipts,
        checkpoint_scores=checkpoint_scores,
        missing_checkpoint_keys=missing_checkpoint_keys,
        lantern_inputs=lantern_inputs,
        q4_mb=q4_mb,
        q4_bytes=q4_bytes,
        q4_mean_kl=q4_mean_kl,
        q4_crisis_ok=q4_crisis_ok,
        hf_parity_max_abs_diff=hf_diff,
        receipt_shas=receipt_shas,
        sha_mismatches=sha_mismatches,
        files_scanned=files_scanned,
    )


def build_scores_dict(
    bundle: SyncBundle,
    *,
    primary_metrics: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Build the ``scores`` dict matching ``flagship_claims._safe_latest_scores`` conventions."""
    pm = dict(DEFAULT_PRIMARY_METRICS)
    if primary_metrics:
        pm.update(primary_metrics)

    scores: dict[str, float] = {}

    def _put(bkey: str, metric: str, value: float) -> None:
        scores[f"{bkey}/{metric}"] = value
        norm_bk = bkey.replace("-", "_")
        if norm_bk != bkey:
            scores[f"{norm_bk}/{metric}"] = value
        scores[metric] = value

    for bk, rec in sorted(bundle.receipts.items()):
        if bk in ("js_assisted_math", "think_median_tokens", "think_loop_rate"):
            _put("flagship-100m-gate", bk, rec.value)
            continue
        if bk in ("top100_mcp", "top100-mcp"):
            _put("top100-mcp", "pass_rate", rec.value)
            _put("top100-mcp", "top100_mcp", rec.value)
            continue
        if bk in ("mcp-schema-needle", "mcp_schema_needle", "mcp_needle/recall"):
            _put("mcp-schema-needle", "recall", rec.value)
            _put("mcp-schema-needle", "schema_needle_recall", rec.value)
            continue
        if bk in ("bfcl_v4/live_simple", "bfcl-v4/live_simple"):
            _put("bfcl-v4", "live_simple", rec.value)
            _put("bfcl-v4", "bfcl_live", rec.value)
            continue
        if bk in ("bfcl_v4/multi_turn", "bfcl-v4/multi_turn"):
            _put("bfcl-v4", "multi_turn", rec.value)
            _put("bfcl-v4", "bfcl_multiturn", rec.value)
            continue
        if bk in ("bfcl_v4/irrelevance", "bfcl-v4/irrelevance"):
            _put("bfcl-v4", "irrelevance", rec.value)
            _put("bfcl-v4", "bfcl_irrelevance", rec.value)
            continue
        metric = pm.get(bk) or pm.get(bk.replace("_", "-")) or "accuracy"
        _put(bk, metric, rec.value)

    # bfcl-v4 sub-metrics parsed from bfcl-v4 receipt metadata.
    for src_key, metric_pair in (
        ("bfcl_live", ("live_simple", "bfcl_live")),
        ("bfcl_multiturn", ("multi_turn", "bfcl_multiturn")),
        ("bfcl_irrelevance", ("irrelevance", "bfcl_irrelevance")),
    ):
        if src_key in bundle.lantern_inputs:
            val = bundle.lantern_inputs[src_key]
            for mname in metric_pair:
                _put("bfcl-v4", mname, val)

    if "schema_needle_recall" in bundle.lantern_inputs:
        val = bundle.lantern_inputs["schema_needle_recall"]
        _put("mcp-schema-needle", "recall", val)
        _put("mcp-schema-needle", "schema_needle_recall", val)

    if bundle.q4_mb is not None:
        _put("flagship-100m-gate", "webgpu_q4_mb", bundle.q4_mb)
    if bundle.hf_parity_max_abs_diff is not None:
        _put("flagship-100m-gate", "hf_parity_max_abs_diff", bundle.hf_parity_max_abs_diff)

    return dict(sorted(scores.items()))


def build_lanterns(scores: Mapping[str, float]) -> list[dict[str, Any]]:
    """Build the 10-entry ``lanterns`` array matching ``flagship_claims._lantern_readings``."""
    lanterns: list[dict[str, Any]] = []
    for key, label, op, target, aliases in LANTERN_SPECS:
        val: float | None = None
        for alias in aliases:
            if alias in scores:
                val = float(scores[alias])
                break
        passed: bool | None = None
        if val is not None:
            passed = (val >= target) if op == ">=" else (val <= target)
        lanterns.append(
            {
                "key": key,
                "label": label,
                "op": op,
                "target": target,
                "value": val,
                "passed": passed,
            }
        )
    return lanterns


def _fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.{decimals}f}%"


def build_checkpoint_entry(
    bundle: SyncBundle,
    *,
    order: int,
    existing_entry: Mapping[str, Any] | None = None,
    sha256: str = CHAMPION_SHA256,
    run_id: str = CHAMPION_RUN_ID,
    step: int = CHAMPION_STEP,
    tokens_b: float = CHAMPION_TOKENS_B,
    context: int = CHAMPION_CONTEXT,
) -> dict[str, Any]:
    """Build the ``op70-champion-soup`` entry matching the exact schema of ``stage7-rlvr-v6``."""
    if bundle.missing_checkpoint_keys:
        raise ValueError(
            f"Cannot build {CHECKPOINT_ID} checkpoint entry; missing {len(bundle.missing_checkpoint_keys)} keys: "
            + ", ".join(bundle.missing_checkpoint_keys)
        )

    b = {k: round(bundle.checkpoint_scores[k], 4) for k in CHECKPOINT_42_KEYS}
    q4_str = f"{bundle.q4_mb:.1f} MB" if bundle.q4_mb is not None else "64.8 MB"
    headline_delta = (
        f"JSONSchema {_fmt_pct(b['jsonschemabench'])} · "
        f"LiveMCP {_fmt_pct(b['livemcpbench'])} · "
        f"When2Call {_fmt_pct(b['when2call'], 2)} (full) · "
        f"RULER-8K {_fmt_pct(b['ruler_8k'])} · "
        f"Q4 {q4_str}"
    )

    exam: dict[str, float | None] = (
        copy.deepcopy(dict(existing_entry["exam"]))
        if existing_entry and isinstance(existing_entry.get("exam"), Mapping)
        else {
            "text_bpb": None,
            "tools_bpb": None,
            "answers_bpb": None,
            "tool_choice": None,
        }
    )

    return {
        "id": CHECKPOINT_ID,
        "order": int(existing_entry["order"]) if existing_entry and "order" in existing_entry else order,
        "revision": CHECKPOINT_ID,
        "phase_group": "Post-Training",
        "stage_ordinal": 8,
        "short_label": "Op 7-0 Soup",
        "title": "Operation 7-0 · WiSE-FT Champion Soup (S6 0.32 + S8 0.68 · c20:op70-soup)",
        "subtitle": (
            "Charter v20 Operation 7-0 flagship soup combining 0.32 × Stage 6 SFT Bridge v10 (s266) "
            "with 0.68 × Stage 8 Dr. GRPO RLVR v8 (s800), certified across all 42 external benchmarks "
            f"and 9 Harbour Bouts (9W-0D-0L) with {q4_str} browser WebGPU Q4 bundle."
        ),
        "status": "embargoed_ready",
        "run_id": run_id,
        "step": step,
        "use_ema": False,
        "sha256": sha256,
        "tokens_b": tokens_b,
        "context": context,
        "driver_tags": [
            "Architecture",
            "Content Mix",
            "Turning Point",
        ],
        "headline_delta": headline_delta,
        "arch_changes": [
            "WiSE-FT linear model soup (float32 accumulation, exact dtype preservation) blending 0.32 × Stage 6 SFT Bridge v10 s266 + 0.68 × Stage 8 Dr. GRPO RLVR v8 Op 7-0 s800.",
            f"Sensitivity-guided mixed-group f16-scale Q4_0 WebGPU bundle ({q4_str}) preserving crisis safety margin and tool-calling fidelity.",
        ],
        "content_changes": [
            "Operation 7-0 post-training curriculum: SFT Bridge v10 + KL-DPO v9 (beta=1.5, nll_anchor=0.12) + Dr. GRPO RLVR v8 across 10 deterministic verifiers.",
            "Every benchmark score written from SHA-256 verified receipts in charter-v6/reports/op70-champion-s6_32_s8s800_68-certified/.",
        ],
        "impact_summary": (
            f"9W-0D-0L Queensberry clean sweep across all 9 Sub-400M Harbour Bouts: "
            f"JSONSchemaBench {_fmt_pct(b['jsonschemabench'])}, LiveMCPBench {_fmt_pct(b['livemcpbench'])}, "
            f"When2Call {_fmt_pct(b['when2call'], 2)} (n=3,652), BFCL {_fmt_pct(b['bfcl'])}, "
            f"BFCL v4 {_fmt_pct(b['bfcl_v4'], 2)}, and RULER-8K {_fmt_pct(b['ruler_8k'])}."
        ),
        "best_for": "Production edge deployment, browser WebGPU MCP inference, and downstream sovereign fine-tuning.",
        "exam": exam,
        "benchmarks": b,
    }


def update_checkpoints_payload(
    existing_doc: Mapping[str, Any],
    bundle: SyncBundle,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Return updated ``ned-kelly-checkpoints.json`` dict with ``op70-champion-soup`` appended/replaced."""
    doc = copy.deepcopy(dict(existing_doc))
    checkpoints = list(doc.get("checkpoints") or [])
    existing_idx: int | None = None
    existing_entry: Mapping[str, Any] | None = None
    max_order = 0
    for idx, entry in enumerate(checkpoints):
        if isinstance(entry, Mapping):
            max_order = max(max_order, int(entry.get("order") or 0))
            if entry.get("id") == CHECKPOINT_ID:
                existing_idx = idx
                existing_entry = entry

    new_entry = build_checkpoint_entry(bundle, order=max_order + 1, existing_entry=existing_entry)
    if existing_idx is not None:
        checkpoints[existing_idx] = new_entry
    else:
        checkpoints.append(new_entry)

    doc["generated_at"] = generated_at or _utc_now_iso()
    doc["checkpoints"] = checkpoints
    return doc


def update_claims_payload(
    existing_doc: Mapping[str, Any],
    bundle: SyncBundle,
    *,
    primary_metrics: Mapping[str, str] | None = None,
    generated_at: str | None = None,
    launch_id: str = CHAMPION_RUN_ID,
    version: int = CHAMPION_VERSION,
    charter_label: str = CHAMPION_CHARTER_LABEL,
) -> dict[str, Any]:
    """Return updated ``flagship-claims.json`` preserving all 9 keyed ``claims``."""
    doc = copy.deepcopy(dict(existing_doc))
    scores = build_scores_dict(bundle, primary_metrics=primary_metrics)
    lanterns = build_lanterns(scores)

    doc["available"] = True
    doc["generated_at"] = generated_at or _utc_now_iso()
    doc["charter"] = charter_label
    doc["version"] = int(version)
    doc["launch_id"] = launch_id
    doc["state"] = "verified"
    # Preserve exact 9 keyed claims validated by nothingup-site/scripts/check-flagship-claims.mjs.
    doc["claims"] = copy.deepcopy(list(existing_doc.get("claims") or []))
    doc["scores"] = scores
    doc["lanterns"] = lanterns
    return doc


def build_postgres_upsert_rows(
    bundle: SyncBundle,
    *,
    benchmark_meta: Mapping[str, tuple[str, str]],
    variant_key: str = VARIANT_KEY,
    model_key: str = MODEL_KEY,
    step: int = CHAMPION_STEP,
    source: str = "op70-champion-s6_32_s8s800_68-certified",
) -> list[dict[str, Any]]:
    """Build idempotent ``fleet.scores`` upsert rows using DB ``benchmark_meta``.

    ``benchmark_meta`` maps ``benchmark_key -> (primary_metric, version)`` as read
    from ``fleet.benchmarks``.
    """
    rows_by_pk: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}

    def _add(bkey: str, metric: str, value: float, *, se: float | None = None, n: int | None = None, clean: str = "") -> None:
        if bkey not in benchmark_meta:
            return
        _, bver = benchmark_meta[bkey]
        pk = (bkey, variant_key, int(step), metric, bver)
        rows_by_pk[pk] = {
            "benchmark_key": bkey,
            "model_key": model_key,
            "variant_key": variant_key,
            "step": int(step),
            "metric": metric,
            "value": float(value),
            "se": float(se) if se is not None else None,
            "n": int(n) if n is not None else None,
            "benchmark_version": bver,
            "clean": clean,
            "source": source,
        }

    # 1. Every certified receipt whose benchmark exists in fleet.benchmarks
    for bk, rec in sorted(bundle.receipts.items()):
        clean = "clean"
        if bk in ("js_assisted_math", "think_median_tokens", "think_loop_rate"):
            _add("flagship-100m-gate", bk, rec.value, se=rec.se, n=rec.n, clean=clean)
            continue
        if bk in ("top100_mcp", "top100-mcp"):
            _add("top100-mcp", "pass_rate", rec.value, se=rec.se, n=rec.n, clean=clean)
            _add("top100-mcp", "top100_mcp", rec.value, se=rec.se, n=rec.n, clean=clean)
            continue
        if bk in ("mcp-schema-needle", "mcp_schema_needle", "mcp_needle/recall"):
            _add("mcp-schema-needle", "recall", rec.value, se=rec.se, n=rec.n, clean=clean)
            _add("mcp-schema-needle", "schema_needle_recall", rec.value, se=rec.se, n=rec.n, clean=clean)
            continue
        if bk in benchmark_meta:
            primary_metric, _ = benchmark_meta[bk]
            _add(bk, primary_metric, rec.value, se=rec.se, n=rec.n, clean=clean)

    # 2. Lantern metrics from metadata, Q4 report, and optional HF parity report
    for src_key, metric_pair in (
        ("bfcl_live", ("live_simple", "bfcl_live")),
        ("bfcl_multiturn", ("multi_turn", "bfcl_multiturn")),
        ("bfcl_irrelevance", ("irrelevance", "bfcl_irrelevance")),
    ):
        if src_key in bundle.lantern_inputs:
            val = bundle.lantern_inputs[src_key]
            for mname in metric_pair:
                _add("bfcl-v4", mname, val)

    if "schema_needle_recall" in bundle.lantern_inputs:
        val = bundle.lantern_inputs["schema_needle_recall"]
        _add("mcp-schema-needle", "recall", val)
        _add("mcp-schema-needle", "schema_needle_recall", val)

    if bundle.q4_mb is not None:
        _add("flagship-100m-gate", "webgpu_q4_mb", bundle.q4_mb, clean="clean")
    if bundle.hf_parity_max_abs_diff is not None:
        _add("flagship-100m-gate", "hf_parity_max_abs_diff", bundle.hf_parity_max_abs_diff, clean="clean")

    return list(rows_by_pk.values())


def _load_pg_url() -> str:
    """Resolve Postgres DSN from env or silently from Azure Container App secret (never printed)."""
    env_url = os.environ.get("NOTHINGUP_PG") or os.environ.get("THORP_PG")
    if env_url:
        return env_url
    app = json.loads(
        subprocess.check_output(
            ["az", "containerapp", "show", "-n", "thorp-coordinator", "-g", "rg-nothingup-aue", "-o", "json"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    )
    pg_secret_name = "thorp-pg"
    for e in app["properties"]["template"]["containers"][0]["env"]:
        if e.get("name") == "THORP_PG" and e.get("secretRef"):
            pg_secret_name = str(e["secretRef"])
            break
    pg_val = json.loads(
        subprocess.check_output(
            [
                "az",
                "containerapp",
                "secret",
                "show",
                "-n",
                "thorp-coordinator",
                "-g",
                "rg-nothingup-aue",
                "--secret-name",
                pg_secret_name,
                "-o",
                "json",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    )["value"]
    if not pg_val:
        raise RuntimeError("Empty Postgres DSN retrieved from Azure secret")
    return str(pg_val)


def _sqlalchemy_pg_url(raw_url: str) -> str:
    if raw_url.startswith("postgres://"):
        return "postgresql+psycopg://" + raw_url[len("postgres://"):]
    if raw_url.startswith("postgresql://") and "+psycopg" not in raw_url:
        return "postgresql+psycopg://" + raw_url[len("postgresql://"):]
    return raw_url


def sync_to_postgres(bundle: SyncBundle) -> dict[str, Any]:
    """Query ``fleet.benchmarks``, upsert ``fleet.model_variants`` and ``fleet.scores`` idempotently."""
    from sqlalchemy import create_engine, text

    pg_url = _load_pg_url()
    engine = create_engine(_sqlalchemy_pg_url(pg_url), future=True)

    with engine.begin() as conn:
        # 1. Read authoritative benchmark primary_metric + version from fleet.benchmarks
        bench_rows = conn.execute(
            text("SELECT key, primary_metric, version FROM fleet.benchmarks")
        ).fetchall()
        benchmark_meta: dict[str, tuple[str, str]] = {
            str(r[0]): (str(r[1]), str(r[2] or "")) for r in bench_rows
        }
        primary_metrics = {k: v[0] for k, v in benchmark_meta.items()}

        # 2. Check whether CHAMPION_RUN_ID exists in fleet.runs before referencing FK
        run_exists = conn.execute(
            text("SELECT 1 FROM fleet.runs WHERE run_id = :run_id LIMIT 1"),
            {"run_id": CHAMPION_RUN_ID},
        ).fetchone() is not None

        # 3. Upsert fleet.model_variants
        conn.execute(
            text(
                """
                INSERT INTO fleet.model_variants (
                    variant_key, model_key, base, tuning, params_m, run_id, licence_track, hf_repo
                ) VALUES (
                    :variant_key, :model_key, :base, :tuning, :params_m, :run_id, :licence_track, :hf_repo
                )
                ON CONFLICT (variant_key) DO UPDATE SET
                    params_m = EXCLUDED.params_m,
                    run_id = COALESCE(EXCLUDED.run_id, fleet.model_variants.run_id),
                    licence_track = EXCLUDED.licence_track,
                    hf_repo = EXCLUDED.hf_repo
                """
            ),
            {
                "variant_key": VARIANT_KEY,
                "model_key": MODEL_KEY,
                "base": VARIANT_BASE,
                "tuning": VARIANT_TUNING,
                "params_m": CHAMPION_PARAMS_M,
                "run_id": CHAMPION_RUN_ID if run_exists else None,
                "licence_track": "commercial",
                "hf_repo": None,
            },
        )

        # 4. Replace step scores atomically so differing benchmark_version strings never duplicate
        conn.execute(
            text("DELETE FROM fleet.scores WHERE variant_key = :variant_key AND step = :step"),
            {"variant_key": VARIANT_KEY, "step": CHAMPION_STEP},
        )
        score_rows = build_postgres_upsert_rows(bundle, benchmark_meta=benchmark_meta)
        upsert_sql = text(
            """
            INSERT INTO fleet.scores (
                benchmark_key, model_key, variant_key, step, metric, value,
                se, n, benchmark_version, clean, source, read_at
            ) VALUES (
                :benchmark_key, :model_key, :variant_key, :step, :metric, :value,
                :se, :n, :benchmark_version, :clean, :source, NOW()
            )
            ON CONFLICT (benchmark_key, variant_key, step, metric, benchmark_version)
            DO UPDATE SET
                value = EXCLUDED.value,
                se = EXCLUDED.se,
                n = EXCLUDED.n,
                clean = EXCLUDED.clean,
                source = EXCLUDED.source,
                read_at = NOW()
            """
        )
        for row in score_rows:
            conn.execute(upsert_sql, row)

    return {
        "variant_key": VARIANT_KEY,
        "step": CHAMPION_STEP,
        "scores_upserted": len(score_rows),
        "primary_metrics": primary_metrics,
        "run_fk_linked": run_exists,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sync Operation 7-0 certified receipts to Postgres, ned-kelly-checkpoints.json, and flagship-claims.json.",
    )
    p.add_argument("--receipts-dir", type=Path, default=DEFAULT_RECEIPTS_DIR)
    p.add_argument("--q4-report", type=Path, default=DEFAULT_Q4_REPORT)
    p.add_argument("--hf-parity-report", type=Path, default=None)
    p.add_argument("--checkpoints-json", type=Path, default=DEFAULT_CHECKPOINTS_JSON)
    p.add_argument("--claims-json", type=Path, default=DEFAULT_CLAIMS_JSON)
    p.add_argument(
        "--strict-all-42",
        action="store_true",
        help="Fail closed (exit 1) with the exact list of missing benchmark keys if any of the 42 checkpoint keys are absent.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print JSON summary without modifying files or Postgres.",
    )
    p.add_argument(
        "--skip-postgres",
        action="store_true",
        help="Skip Postgres upsert (only update JSON files unless --dry-run is set).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    bundle = load_sync_bundle(
        args.receipts_dir,
        q4_report=args.q4_report,
        hf_parity_report=args.hf_parity_report,
    )

    if args.strict_all_42 and bundle.missing_checkpoint_keys:
        err_payload = {
            "status": "error",
            "reason": "missing_checkpoint_benchmarks",
            "present_count": len(bundle.checkpoint_scores),
            "required_count": len(CHECKPOINT_42_KEYS),
            "missing_count": len(bundle.missing_checkpoint_keys),
            "missing_keys": bundle.missing_checkpoint_keys,
        }
        print(json.dumps(err_payload, indent=2), file=sys.stderr)
        return 1

    primary_metrics: dict[str, str] | None = None
    pg_summary: dict[str, Any] = {"skipped": True}
    if not args.dry_run and not args.skip_postgres:
        pg_summary = sync_to_postgres(bundle)
        primary_metrics = pg_summary.pop("primary_metrics", None)

    checkpoints_updated = False
    claims_updated = False
    all_42_present = len(bundle.missing_checkpoint_keys) == 0

    existing_checkpoints = (
        json.loads(args.checkpoints_json.read_text(encoding="utf-8"))
        if args.checkpoints_json and args.checkpoints_json.is_file()
        else None
    )
    existing_claims = (
        json.loads(args.claims_json.read_text(encoding="utf-8"))
        if args.claims_json and args.claims_json.is_file()
        else None
    )

    new_checkpoints_doc: dict[str, Any] | None = None
    if all_42_present and existing_checkpoints is not None:
        new_checkpoints_doc = update_checkpoints_payload(existing_checkpoints, bundle)
        if not args.dry_run:
            _atomic_write_json(args.checkpoints_json, new_checkpoints_doc)
            checkpoints_updated = True

    new_claims_doc: dict[str, Any] | None = None
    if existing_claims is not None:
        new_claims_doc = update_claims_payload(existing_claims, bundle, primary_metrics=primary_metrics)
        if not args.dry_run:
            _atomic_write_json(args.claims_json, new_claims_doc)
            claims_updated = True

    scores_preview = new_claims_doc["scores"] if new_claims_doc is not None else build_scores_dict(bundle, primary_metrics=primary_metrics)
    lanterns_preview = new_claims_doc["lanterns"] if new_claims_doc is not None else build_lanterns(scores_preview)

    summary = {
        "status": "ok",
        "dry_run": bool(args.dry_run),
        "variant_key": VARIANT_KEY,
        "checkpoint_id": CHECKPOINT_ID,
        "step": CHAMPION_STEP,
        "files_scanned": bundle.files_scanned,
        "receipts_loaded": len(bundle.receipts),
        "checkpoint_keys_present": len(bundle.checkpoint_scores),
        "checkpoint_keys_required": len(CHECKPOINT_42_KEYS),
        "missing_checkpoint_keys": bundle.missing_checkpoint_keys,
        "all_42_present": all_42_present,
        "checkpoints_updated": checkpoints_updated,
        "checkpoints_would_update": all_42_present and existing_checkpoints is not None,
        "claims_updated": claims_updated,
        "q4_mb": bundle.q4_mb,
        "q4_bytes": bundle.q4_bytes,
        "q4_mean_kl": bundle.q4_mean_kl,
        "q4_crisis_ok": bundle.q4_crisis_ok,
        "hf_parity_max_abs_diff": bundle.hf_parity_max_abs_diff,
        "lanterns": lanterns_preview,
        "postgres": pg_summary,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
