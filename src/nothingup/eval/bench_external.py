"""Standardized external benchmark runner & industry-comparison scorecard (`thorp/bench_external.py`).

Runs apples-to-apples evaluations via `lm-evaluation-harness` (when installed) and formats comparison
tables directly against industry bars for 50M (Falcon-H1-Tiny-90M) and 500M (Qwen3-0.6B, Gemma 3,
SmolLM2-360M) so public launch claims carry exact, reproducible receipts.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Standard public benchmark suites by target model rung
SUITES: dict[str, list[str]] = {
    "50m": ["arc_easy", "piqa", "hellaswag", "winogrande", "gsm8k"],
    "500m": ["arc_easy", "arc_challenge", "hellaswag", "winogrande", "piqa", "mmlu", "gsm8k", "ifeval"],
}

# Published / internally verified baseline bars for side-by-side comparison tables
INDUSTRY_BARS: dict[str, dict[str, float]] = {
    "Falcon-H1-Tiny-90M": {"bfcl_simple": 0.542, "bfcl_multiple": 0.424, "bfcl_irrelevance": 0.575, "bfcl_live": 0.282},
    "Supra-50M": {"arc_easy": 0.435, "piqa": 0.600, "hellaswag": 0.282, "winogrande": 0.495},
    "Qwen3-0.6B": {"arc_challenge": 0.415, "hellaswag": 0.520, "mmlu": 0.528, "gsm8k": 0.596},
    "SmolLM2-360M": {"arc_easy": 0.562, "piqa": 0.717, "hellaswag": 0.545, "winogrande": 0.568},
}


@dataclass(frozen=True)
class BenchCommand:
    argv: list[str]
    out_dir: Path


def build_lm_eval_command(
    hf_model_dir: str | Path,
    tasks: list[str],
    out_dir: Path,
    *,
    device: str = "cuda",
    batch_size: str | int = "auto",
    limit: int | None = None,
) -> BenchCommand:
    """Construct a reproducible `lm_eval` CLI invocation for an exported HuggingFace Thorp model."""
    exe = shutil.which("lm_eval") or "lm_eval"
    out_dir = Path(out_dir)
    argv = [
        exe,
        "--model",
        "hf",
        "--model_args",
        f"pretrained={hf_model_dir},dtype=bfloat16",
        "--tasks",
        ",".join(tasks),
        "--device",
        device,
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(out_dir),
    ]
    if limit is not None:
        argv += ["--limit", str(int(limit))]
    return BenchCommand(argv=argv, out_dir=out_dir)


def run_lm_eval(
    hf_model_dir: str | Path,
    suite: str = "500m",
    out_dir: Path = Path("data/bench"),
    *,
    device: str = "cuda",
    limit: int | None = None,
    dry_run: bool = False,
) -> dict:
    tasks = SUITES.get(suite) or [t.strip() for t in suite.split(",") if t.strip()]
    cmd = build_lm_eval_command(hf_model_dir, tasks, out_dir, device=device, limit=limit)
    if dry_run:
        return {"command": cmd.argv, "tasks": tasks, "executed": False}
    cmd.out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd.argv, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"lm_eval failed (exit {r.returncode}): {r.stderr[-600:]}")
    results_files = sorted(cmd.out_dir.rglob("results*.json"))
    parsed = parse_lm_eval_results(results_files[-1]) if results_files else {}
    return {"command": cmd.argv, "tasks": tasks, "executed": True, "scores": parsed}


def parse_lm_eval_results(results_json: Path) -> dict[str, float]:
    """Extract primary accuracy / exact-match metric per task from `lm-evaluation-harness` JSON output."""
    raw = json.loads(Path(results_json).read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for task, metrics in (raw.get("results") or {}).items():
        if not isinstance(metrics, dict):
            continue
        for key in ("acc_norm,none", "acc,none", "exact_match,strict-match", "exact_match,flexible-extract", "prompt_level_strict_acc,none"):
            if key in metrics and isinstance(metrics[key], int | float):
                out[task] = round(float(metrics[key]), 4)
                break
    return out


def comparison_markdown(model_name: str, scores: dict[str, float], rivals: list[str] | None = None) -> str:
    """Render a clean Markdown scorecard comparing a Thorp ship directly against industry bars."""
    rivals = rivals or list(INDUSTRY_BARS)
    cols = [model_name] + [r for r in rivals if r in INDUSTRY_BARS]
    metrics = sorted(set(scores) | {m for r in cols[1:] for m in INDUSTRY_BARS[r]})
    header = "| benchmark | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    lines = [header, sep]
    for m in metrics:
        row = [f"{scores[m]:.3f}" if m in scores else "—"]
        for r in cols[1:]:
            v = INDUSTRY_BARS[r].get(m)
            row.append(f"{v:.3f}" if v is not None else "—")
        lines.append(f"| {m} | " + " | ".join(row) + " |")
    return "\n".join(lines)
