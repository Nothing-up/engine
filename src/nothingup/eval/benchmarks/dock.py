"""Unified resumable docking CLI (`python -m nothingup.eval.benchmarks.dock`).

Runs any preset (`mcp-gate`, `fast`, `bucket1`, `bucket2`, `coding`, `safety`, `all-37`) or explicit
task list on a local Thorp checkpoint (MLX or PyTorch, with strict `--ema`) or a HuggingFace model,
writing signed per-item receipts (`receipts.py`) and skipping verified cached receipts on resume.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import (
    adapters,
    common,
    flagship_100m_gate,
    industry_suite,
    receipts,
    registry,
)

SUITE_PRESETS: dict[str, tuple[str, ...]] = {
    "mcp-gate": tuple(c.reading for c in flagship_100m_gate.MCP_STANDARD),
    "fast": ("when2call", "blimp", "arc-ai2-easy", "arc-ai2-challenge", "bfcl"),
    "bucket1": industry_suite.BUCKET1,
    "bucket2": industry_suite.BUCKET2,
    "coding": industry_suite.CODING_TASKS,
    "safety": industry_suite.SAFETY_TASKS,
    "all-37": tuple(spec.key for spec in registry.INDUSTRY_BENCHMARKS),
}


def resolve_tasks(spec: str | Sequence[str]) -> list[str]:
    """Expand a preset name or comma/sequence task list into deduplicated canonical task keys."""
    raw_items: list[str]
    if isinstance(spec, str):
        raw_items = [tok.strip() for tok in spec.split(",") if tok.strip()]
    else:
        raw_items = [str(tok).strip() for tok in spec if str(tok).strip()]

    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        expanded = SUITE_PRESETS[item] if item in SUITE_PRESETS else (item,)
        for task in expanded:
            if task not in seen:
                seen.add(task)
                out.append(task)
    return out


def _git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _receipt_path(receipts_dir: Path, checkpoint_sha256: str, task: str) -> Path:
    short_sha = (checkpoint_sha256 or "unknown")[:12]
    safe_task = task.replace("/", "__")
    return receipts_dir / f"{short_sha}__{safe_task}.receipt.json"


def _default_evaluator_version(task: str) -> str:
    spec = registry.by_key(task)
    if spec is not None:
        return f"{spec.runner}:v1"
    return "dock:v1"


def _run_single_task(
    adapter: adapters.ModelAdapter,
    task: str,
    effective_limit: int | None,
) -> dict[str, Any]:
    gen_limit = 0 if effective_limit is None else effective_limit
    ind_key = task
    spec = registry.by_key(task)
    if spec is not None and spec.runner in ("industry_suite", "coding_suite"):
        ind_key = spec.evaluator_key
    if ind_key in industry_suite.TASK_TO_BENCHMARK:
        return industry_suite.run_task(adapter, ind_key, effective_limit, gen_limit, return_items=True)
    if task == "mcp_needle/recall":
        items = flagship_100m_gate.build_schema_needle_eval(
            n_items=(effective_limit if effective_limit is not None else 24)
        )
        gens = adapters.batch_generate_chat(adapter, [it["prompt"] for it in items], 128)
        rows = []
        ok = 0
        for it, gen in zip(items, gens, strict=True):
            sc = flagship_100m_gate.score_schema_needle_response(it, gen)
            passed = bool(sc["passed"])
            ok += int(passed)
            rows.append(
                {
                    "id": it["id"],
                    "ok": passed,
                    "pred": gen[:200],
                    "gold": json.dumps(it["expected_call"]),
                }
            )
        res: dict[str, Any] = common.proportion_score(ok, len(items))
        res["of"] = len(items)
        res["items"] = rows
        return res
    raise ValueError(
        f"Task {task!r} requires a specialized evaluator runner not wired into dock.py's default dispatch"
    )


def run_dock(
    adapter: adapters.ModelAdapter,
    *,
    tasks: Sequence[str] | str,
    limit: int | None = None,
    full: bool = False,
    receipts_dir: Path | str | None = None,
    resume: bool = True,
    metadata: dict[str, Any] | None = None,
    task_runner: Callable[[adapters.ModelAdapter, str, int | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run `tasks` on `adapter`, writing verified per-item receipts and skipping cached hits when `resume=True`."""
    task_list = resolve_tasks(tasks)
    effective_limit = None if full else limit
    meta = dict(metadata or {})
    checkpoint_id = str(meta.get("checkpoint_id") or adapter.name)
    checkpoint_sha256 = str(meta.get("checkpoint_sha256") or "")
    use_ema = bool(meta.get("use_ema", False))
    git_sha = str(meta.get("git_sha") or _git_sha())
    dataset_sha256 = str(meta.get("dataset_sha256") or "")
    eval_versions = dict(meta.get("evaluator_versions") or {})

    rdir = Path(receipts_dir) if receipts_dir is not None else None
    if rdir is not None:
        rdir.mkdir(parents=True, exist_ok=True)

    runner = task_runner or _run_single_task
    results: dict[str, dict[str, Any]] = {}
    cached_tasks: list[str] = []
    ran_tasks: list[str] = []

    for task in task_list:
        eval_ver = str(eval_versions.get(task) or meta.get("evaluator_version") or _default_evaluator_version(task))
        rpath = _receipt_path(rdir, checkpoint_sha256 or checkpoint_id, task) if rdir is not None else None

        if resume and rpath is not None and rpath.exists():
            try:
                existing = receipts.read_receipt(rpath, verify=True)
                if (
                    existing.benchmark_key == task
                    and existing.checkpoint_sha256 == checkpoint_sha256
                    and str(existing.evaluator_version) == eval_ver
                    and existing.limit == effective_limit
                ):
                    results[task] = {
                        "value": existing.value,
                        "se": existing.se,
                        "n": existing.n,
                        "of": existing.of,
                        "pilot": existing.pilot,
                        "evaluator_version": existing.evaluator_version,
                        "receipt_path": str(rpath),
                        "receipt_sha256": existing.receipt_sha256,
                        "cached": True,
                    }
                    cached_tasks.append(task)
                    continue
            except (OSError, ValueError, KeyError):
                pass

        raw = runner(adapter, task, effective_limit)
        n = int(raw.get("n", 0))
        of_raw = raw.get("of")
        of_val = int(of_raw) if of_raw is not None else None
        pilot = (n < of_val) if of_val is not None else (effective_limit is not None)
        value = float(raw.get("value", 0.0))
        se = float(raw.get("se", common.proportion_se(value, n)))
        items = list(raw.get("items") or [])
        task_eval_ver = str(raw.get("evaluator_version") or eval_ver)

        entry: dict[str, Any] = {
            "value": value,
            "se": se,
            "n": n,
            "of": of_val,
            "pilot": pilot,
            "evaluator_version": task_eval_ver,
            "cached": False,
        }
        if rpath is not None:
            rec = receipts.EvalReceipt(
                benchmark_key=task,
                checkpoint_id=checkpoint_id,
                checkpoint_sha256=checkpoint_sha256,
                use_ema=use_ema,
                git_sha=git_sha,
                evaluator_version=task_eval_ver,
                dataset_sha256=str(raw.get("dataset_sha256") or dataset_sha256),
                value=value,
                se=se,
                n=n,
                of=of_val,
                pilot=pilot,
                items=items,
                limit=effective_limit,
                metadata={k: v for k, v in raw.items() if k not in {"value", "se", "n", "of", "items"}},
            )
            digest = receipts.write_receipt(rpath, rec)
            entry["receipt_path"] = str(rpath)
            entry["receipt_sha256"] = digest

        results[task] = entry
        ran_tasks.append(task)

    return {
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": checkpoint_sha256,
        "use_ema": use_ema,
        "full": full,
        "limit": effective_limit,
        "tasks": results,
        "cached_tasks": cached_tasks,
        "ran_tasks": ran_tasks,
    }


def _load_adapter_from_args(args: argparse.Namespace) -> tuple[adapters.ModelAdapter, dict[str, Any]]:
    if args.hf:
        return adapters.load_hf_model(args.hf), {
            "checkpoint_id": args.hf,
            "checkpoint_sha256": "",
            "use_ema": False,
        }
    if not args.checkpoint:
        raise SystemExit("Either --checkpoint or --hf must be supplied")

    ck = Path(args.checkpoint)
    weights = adapters.checkpoint_weights_path(ck, use_ema=bool(args.ema))
    ck_sha = common.sha256_file(weights)
    state_path = ck / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    run_id = args.run_id or ck.parent.name
    step = int(args.step if args.step is not None else ck.name.removeprefix("step-"))
    run_name = args.run_name or str(state.get("run_name") or run_id)
    spec = state.get("spec") if isinstance(state.get("spec"), dict) else {}

    backend = args.backend
    if backend == "auto":
        backend = "mlx" if sys.platform == "darwin" else "torch"
    if backend == "mlx":
        ad = adapters.load_thorp_mlx(run_id, step, run_name=run_name, spec=spec, use_ema=bool(args.ema))
    else:
        ad = adapters.load_thorp_torch(run_id, step, run_name=run_name, spec=spec, use_ema=bool(args.ema))
    return ad, {
        "checkpoint_id": f"{run_id}:{step}",
        "checkpoint_sha256": ck_sha,
        "use_ema": bool(args.ema),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nothingup.eval.benchmarks.dock",
        description="Unified resumable evaluation docking CLI for Nothing Up checkpoints and HF models.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="Path to local checkpoint directory (containing model.safetensors / ema.safetensors)")
    src.add_argument("--hf", help="HuggingFace model repo ID")
    p.add_argument("--ema", action="store_true", help="Strictly evaluate ema.safetensors (fail if missing)")
    p.add_argument("--suite", default="fast", help=f"Preset ({', '.join(SUITE_PRESETS)}) or comma-separated task list")
    p.add_argument("--full", action="store_true", help="Run full benchmark splits (limit=None)")
    p.add_argument("--limit", type=int, default=None, help="Cap items per benchmark (pilot mode)")
    p.add_argument("--receipts-dir", type=Path, default=None, help="Directory for signed per-item eval receipts")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing verified receipts and recompute")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write full summary JSON")
    p.add_argument("--backend", choices=("auto", "mlx", "torch"), default="auto", help="Thorp inference backend")
    p.add_argument("--run-id", default=None, help="Override run_id for local checkpoints")
    p.add_argument("--step", type=int, default=None, help="Override step number for local checkpoints")
    p.add_argument("--run-name", default=None, help="Override run_name for local checkpoints")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    adapter, meta = _load_adapter_from_args(args)
    out = run_dock(
        adapter,
        tasks=args.suite,
        limit=args.limit,
        full=bool(args.full),
        receipts_dir=args.receipts_dir,
        resume=not args.no_resume,
        metadata=meta,
    )
    rendered = json.dumps(out, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
