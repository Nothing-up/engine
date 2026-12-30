#!/usr/bin/env python3
"""Anytime-Stopping Sub-400M & Sub-1B Leaderboard Gate for Hargrave Checkpoints.

Compares any Hargrave checkpoint's evaluation receipts:
  - `local_evals.json` (Dock-8 tasks: `livemcpbench`, `jsonschemabench`, `bbh`, `commonsenseqa`,
    `mmlu-pro`, `ruler-4k`, `ruler-8k`, `simpleqa`)
  - optional `local_mind_science.json` (`attractors`, `kombine`, `heads_v2`, etc.)
  - optional Dyad / CAL / R.A.Y. / SAAP receipt (`exp2_cal_restoring_force`, `exp3_ray_yoking`,
    `exp4_saap_dual_core`)

against the committed reference baselines in:
  - `data/sub1b-dock8/*.json`
  - `data/sub1b-dyad-attractors/analysis_summary.json`

Reports:
  - Sub-400M (`params_m <= 400.0`) & Sub-1B (`params_m <= 1000.0`) `#1` wins
  - Per-task gap-to-#1 and current rank
  - Anytime-stopping score delta per 10B tokens when `--tokens-b` / `--prev-tokens-b` / `--prev-mean` are provided.

Pure stdlib (zero torch dependency) for fast execution anywhere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCK8_DIR = _REPO_ROOT / "data" / "sub1b-dock8"
DEFAULT_DYAD_SUMMARY = _REPO_ROOT / "data" / "sub1b-dyad-attractors" / "analysis_summary.json"

DOCK8_TASKS: tuple[str, ...] = (
    "livemcpbench",
    "jsonschemabench",
    "bbh",
    "commonsenseqa",
    "mmlu-pro",
    "ruler-4k",
    "ruler-8k",
    "simpleqa",
)


def _extract_dock8_scores(doc: dict[str, Any]) -> dict[str, float]:
    """Normalize dock-8 scores from either `outside__*.json` or `local_evals.json` shapes."""
    scores: dict[str, float] = {}
    tasks = doc.get("tasks")
    if isinstance(tasks, dict):
        for k, v in tasks.items():
            if isinstance(v, dict) and v.get("value") is not None:
                scores[str(k)] = float(v["value"])
            elif isinstance(v, (int, float)):
                scores[str(k)] = float(v)
    if not scores:
        for t in DOCK8_TASKS:
            if isinstance(doc.get(t), (int, float)):
                scores[t] = float(doc[t])
            elif isinstance(doc.get(t), dict) and doc[t].get("value") is not None:
                scores[t] = float(doc[t]["value"])
    return scores


def load_dock8_baselines(dock8_dir: Path = DEFAULT_DOCK8_DIR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not dock8_dir.exists():
        return rows
    for p in sorted(dock8_dir.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        scores = _extract_dock8_scores(doc)
        if not scores:
            continue
        rows.append(
            {
                "model_key": str(doc.get("variant_key") or doc.get("model_key") or p.stem),
                "model_name": str(doc.get("model_name") or p.stem),
                "params_m": float(doc.get("params_m") or 0.0),
                "scores": scores,
            }
        )
    return rows


def load_dyad_baselines(summary_path: Path = DEFAULT_DYAD_SUMMARY) -> dict[str, Any]:
    if not summary_path.exists():
        return {"exp2_skeptic_srr": {}, "exp3_ray_recovery": {}, "exp4_saap_entropy_gain": {}}
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    exp2: dict[str, float] = {}
    for mk, mv in ((doc.get("exp2_cal_restoring_force") or {}).get("models") or {}).items():
        try:
            srr = mv["personas"]["skeptic"]["arms"]["C3_cal_restoring"]["shock_recovery_ratio"]
            exp2[str(mk)] = float(srr)
        except Exception:  # noqa: BLE001
            continue
    exp3: dict[str, float] = {}
    for mk, mv in ((doc.get("exp3_ray_yoking") or {}).get("models") or {}).items():
        if isinstance(mv, dict) and mv.get("ray_reinstatement_recovery") is not None:
            exp3[str(mk)] = float(mv["ray_reinstatement_recovery"])
    exp4: dict[str, float] = {}
    for mk, mv in ((doc.get("exp4_saap_dual_core") or {}).get("models") or {}).items():
        if isinstance(mv, dict) and mv.get("saap_entropy_preservation_gain") is not None:
            exp4[str(mk)] = float(mv["saap_entropy_preservation_gain"])
    return {
        "exp2_skeptic_srr": exp2,
        "exp3_ray_recovery": exp3,
        "exp4_saap_entropy_gain": exp4,
    }


def _rank_against_cohort(
    candidate_score: float,
    cohort: list[tuple[str, float]],
) -> dict[str, Any]:
    if not cohort:
        return {"best_model": None, "best_score": None, "gap_to_1": None, "rank": 1, "is_num1": True, "n": 0}
    best_model, best_score = max(cohort, key=lambda kv: kv[1])
    better = sum(1 for _, v in cohort if v > candidate_score)
    return {
        "best_model": best_model,
        "best_score": round(best_score, 4),
        "gap_to_1": round(candidate_score - best_score, 4),
        "rank": int(better + 1),
        "is_num1": bool(candidate_score >= best_score),
        "n": len(cohort),
    }


def score_checkpoint(
    local_evals: dict[str, Any],
    *,
    dock8_baselines: list[dict[str, Any]],
    dyad_baselines: dict[str, Any] | None = None,
    local_mind_science: dict[str, Any] | None = None,
    dyad_receipt: dict[str, Any] | None = None,
    tokens_b: float | None = None,
    prev_tokens_b: float | None = None,
    prev_mean: float | None = None,
    label: str = "hargrave-candidate",
) -> dict[str, Any]:
    """Compare one Hargrave checkpoint against Sub-400M & Sub-1B Dock-8 + Dyad baselines."""
    cand_scores = _extract_dock8_scores(local_evals)
    sub400 = [r for r in dock8_baselines if 0.0 < r["params_m"] <= 400.0]
    sub1b = [r for r in dock8_baselines if 0.0 < r["params_m"] <= 1000.0]

    task_report: dict[str, Any] = {}
    sub400_wins = 0
    sub1b_wins = 0
    for task in DOCK8_TASKS:
        if task not in cand_scores:
            continue
        val = float(cand_scores[task])
        c400 = [(r["model_name"], r["scores"][task]) for r in sub400 if task in r["scores"]]
        c1b = [(r["model_name"], r["scores"][task]) for r in sub1b if task in r["scores"]]
        r400 = _rank_against_cohort(val, c400)
        r1b = _rank_against_cohort(val, c1b)
        if r400["is_num1"]:
            sub400_wins += 1
        if r1b["is_num1"]:
            sub1b_wins += 1
        task_report[task] = {
            "score": round(val, 4),
            "sub400": r400,
            "sub1b": r1b,
        }

    mean_score = round(sum(cand_scores[t] for t in task_report) / len(task_report), 4) if task_report else None

    dyad_report: dict[str, Any] = {}
    if dyad_receipt and dyad_baselines:
        for metric_key, base_map in (
            ("skeptic_srr", dyad_baselines.get("exp2_skeptic_srr") or {}),
            ("ray_reinstatement_recovery", dyad_baselines.get("exp3_ray_recovery") or {}),
            ("saap_entropy_preservation_gain", dyad_baselines.get("exp4_saap_entropy_gain") or {}),
        ):
            if isinstance(dyad_receipt.get(metric_key), (int, float)) and base_map:
                dyad_report[metric_key] = {
                    "score": round(float(dyad_receipt[metric_key]), 4),
                    "fleet": _rank_against_cohort(float(dyad_receipt[metric_key]), list(base_map.items())),
                }

    delta_per_10b: float | None = None
    if (
        mean_score is not None
        and tokens_b is not None
        and prev_tokens_b is not None
        and prev_mean is not None
        and tokens_b > prev_tokens_b
    ):
        delta_per_10b = round(((mean_score - prev_mean) / (tokens_b - prev_tokens_b)) * 10.0, 4)

    return {
        "label": label,
        "n_dock8_tasks_scored": len(task_report),
        "dock8_mean": mean_score,
        "sub400_num1_wins": sub400_wins,
        "sub1b_num1_wins": sub1b_wins,
        "tasks": task_report,
        "dyad": dyad_report,
        "has_mind_science": bool(local_mind_science),
        "tokens_b": tokens_b,
        "prev_tokens_b": prev_tokens_b,
        "prev_mean": prev_mean,
        "delta_per_10b_tokens": delta_per_10b,
    }


def _format_table(report: dict[str, Any]) -> str:
    lines = [
        f"Anytime Gate — {report['label']}",
        f"  Dock-8 Mean: {report['dock8_mean']}  |  Sub-400M #1 wins: {report['sub400_num1_wins']}/{report['n_dock8_tasks_scored']}  |  Sub-1B #1 wins: {report['sub1b_num1_wins']}/{report['n_dock8_tasks_scored']}",
    ]
    if report["delta_per_10b_tokens"] is not None:
        lines.append(f"  Delta per 10B tokens: {report['delta_per_10b_tokens']:+.4f}")
    lines.append(f"  {'Task':18s} {'Score':>7s} {'Gap(400M)':>10s} {'Rk(400M)':>9s} {'Gap(1B)':>9s} {'Rk(1B)':>7s}")
    for task, row in report["tasks"].items():
        g4 = row["sub400"]["gap_to_1"]
        g1 = row["sub1b"]["gap_to_1"]
        g4s = f"{g4:+.4f}" if g4 is not None else "n/a"
        g1s = f"{g1:+.4f}" if g1 is not None else "n/a"
        lines.append(
            f"  {task:18s} {row['score']:7.4f} {g4s:>10s} {row['sub400']['rank']:>9d} {g1s:>9s} {row['sub1b']['rank']:>7d}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a Hargrave checkpoint against Sub-400M & Sub-1B baselines.")
    ap.add_argument("--local-evals", type=Path, required=True, help="Path to local_evals.json.")
    ap.add_argument("--mind-science", type=Path, default=None, help="Optional path to local_mind_science.json.")
    ap.add_argument("--dyad-receipt", type=Path, default=None, help="Optional path to Dyad/CAL/R.A.Y./SAAP JSON receipt.")
    ap.add_argument("--dock8-dir", type=Path, default=DEFAULT_DOCK8_DIR)
    ap.add_argument("--dyad-summary", type=Path, default=DEFAULT_DYAD_SUMMARY)
    ap.add_argument("--label", default="hargrave-candidate")
    ap.add_argument("--tokens-b", type=float, default=None)
    ap.add_argument("--prev-tokens-b", type=float, default=None)
    ap.add_argument("--prev-mean", type=float, default=None)
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of summary table.")
    args = ap.parse_args()

    local_evals = json.loads(args.local_evals.read_text(encoding="utf-8"))
    mind_sci = json.loads(args.mind_science.read_text(encoding="utf-8")) if args.mind_science else None
    dyad_rec = json.loads(args.dyad_receipt.read_text(encoding="utf-8")) if args.dyad_receipt else None

    report = score_checkpoint(
        local_evals,
        dock8_baselines=load_dock8_baselines(args.dock8_dir),
        dyad_baselines=load_dyad_baselines(args.dyad_summary),
        local_mind_science=mind_sci,
        dyad_receipt=dyad_rec,
        tokens_b=args.tokens_b,
        prev_tokens_b=args.prev_tokens_b,
        prev_mean=args.prev_mean,
        label=args.label,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
