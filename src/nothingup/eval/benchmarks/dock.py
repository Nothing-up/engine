"""Unified resumable docking CLI (`python -m nothingup.eval.benchmarks.dock`).

Runs any preset (`mcp-gate`, `fast`, `bucket1`, `bucket2`, `coding`, `safety`, `external-new`,
`graphwalks`, `long-context`, `liquid-350m`, `liquid-350m-speed`, `liquid-350m-retrieval`,
`all-37`, `all`) or explicit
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
    "coding-extended": (*industry_suite.CODING_TASKS, "micro-swe"),
    "micro-swe": ("micro-swe",),
    "ostrom-audit": ("ostrom-audit",),
    "safety": industry_suite.SAFETY_TASKS,
    "external-new": industry_suite.EXTENDED_EXTERNAL_TASKS,
    "graphwalks": industry_suite.GRAPHWALKS_TASKS,
    "long-context": ("ruler", "ruler-4k", "ruler-8k", *industry_suite.GRAPHWALKS_TASKS),
    "liquid-350m": industry_suite.LIQUID_350M_TASKS,
    "liquid-350m-speed": industry_suite.LIQUID_350M_SPEED_TASKS,
    "liquid-350m-retrieval": industry_suite.LIQUID_350M_RETRIEVAL_TASKS,
    "all-37": registry.ALL_37_KEYS,
    "all": tuple(spec.key for spec in registry.INDUSTRY_BENCHMARKS),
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
    raw = (checkpoint_sha256 or "unknown").lstrip("/\\").replace("/", "_").replace("\\", "_")
    short_sha = (raw or "unknown")[:12]
    safe_task = task.replace("/", "__")
    return receipts_dir / f"{short_sha}__{safe_task}.receipt.json"


def _default_evaluator_version(task: str) -> str:
    spec = registry.by_key(task)
    if spec is not None:
        return f"{spec.runner}:v1"
    return "dock:v1"


_EVALUATOR_METRIC_MAP: dict[str, tuple[str, str, str | None, str | None]] = {
    # task_key -> (evaluator_name, value_metric_key, n_metric_key, of_metric_key)
    "blimp": ("blimp", "blimp/accuracy", "blimp/pairs", None),
    "arc-ai2-easy": ("arc_ai2", "arc_easy/accuracy", "arc_easy/n", None),
    "arc-ai2-challenge": ("arc_ai2", "arc_challenge/accuracy", "arc_challenge/n", None),
    "when2call": ("when2call", "when2call/acc", "when2call/n", None),
    "bfcl": ("bfcl", "bfcl/single_turn", None, None),
    "bfcl-v3": ("bfcl_v3", "bfcl_v3/overall", "bfcl_v3/n", None),
    "bfcl-v4": ("bfcl_v4", "bfcl_v4/overall", None, None),
    "mmlu-pro": ("mmlu_pro", "mmlu_pro/accuracy", "mmlu_pro/n", None),
    "multi-if": ("multi_if", "multi_if/prompt_strict", "multi_if/n", None),
    "casereportbench": ("casereportbench", "casereportbench/tsr", "casereportbench/n", "casereportbench/of"),
    "tau2-telecom": ("tau2_telecom", "tau2_telecom/pass1", "tau2_telecom/n", "tau2_telecom/of"),
    "tau2-retail": ("tau2_retail", "tau2_retail/pass1", "tau2_retail/n", "tau2_retail/of"),
    "inference-prefill": ("inference_bench", "inference/prefill_tok_s", None, None),
    "inference-decode": ("inference_bench", "inference/decode_tok_s", None, None),
    "inference-memory": ("inference_bench", "inference/memory_mb", None, None),
    "nanobeir-en": ("nanobeir_en", "nanobeir_en/ndcg@10", "nanobeir_en/n", None),
    "mkqa-en": ("mkqa_en", "mkqa_en/recall@20", "mkqa_en/n", None),
    "ifeval": ("ifeval", "ifeval/prompt_strict", "ifeval/n_prompts", None),
    "ifbench": ("ifbench", "ifbench/prompt_loose", "ifbench/n", None),
    "aa-omniscience": ("aa_omniscience", "aa_omniscience/index", "aa_omniscience/n", None),
    "omniscience-accuracy": ("aa_omniscience", "aa_omniscience/accuracy", "aa_omniscience/n", None),
    "omniscience-honesty": ("aa_omniscience", "aa_omniscience/honesty", "aa_omniscience/n", None),
    "arc-agi": ("arc", "arc/pass@1", "arc/tasks", None),
}


def _run_evaluator_task(
    adapter: adapters.ModelAdapter,
    task: str,
    effective_limit: int | None,
    eval_cache: dict[str, dict[str, float]],
) -> dict[str, Any]:
    from nothingup.eval import evaluators

    if adapter.raw_model is None or adapter.raw_tokeniser is None:
        raise ValueError(f"Task {task!r} requires a Thorp adapter with raw_model/raw_tokeniser")

    ev_name, val_key, n_key, of_key = _EVALUATOR_METRIC_MAP[task]
    if ev_name not in eval_cache:
        opts: dict[str, Any] = {}
        if effective_limit is not None:
            if ev_name == "bfcl":
                opts[ev_name] = {"limit": max(5, effective_limit // 6), "clean": "unwrap-v2"}
            elif ev_name == "bfcl_v4":
                opts[ev_name] = {"per_split": max(5, min(20, effective_limit // 10))}
            elif ev_name == "blimp":
                opts[ev_name] = {"per_paradigm": max(5, min(50, effective_limit // 5))}
            elif ev_name == "arc_ai2":
                opts[ev_name] = {"per_split": max(50, effective_limit)}
            elif ev_name in ("when2call", "ifeval", "ifbench", "aa_omniscience", "arc"):
                opts[ev_name] = {"limit": effective_limit, "clean": "unwrap-v2"}
        else:
            if ev_name in ("bfcl", "when2call"):
                opts[ev_name] = {"clean": "unwrap-v2"}
            elif ev_name == "bfcl_v4":
                opts[ev_name] = {"per_split": 0}
        ctx = evaluators.EvalContext(
            run_id=adapter.run_id or adapter.name,
            step=int(adapter.step or 0),
            model=adapter.raw_model,
            tokeniser=adapter.raw_tokeniser,
            context=adapter.context,
            sets={},
            options=opts,
        )
        res = evaluators.get(ev_name)(ctx)
        eval_cache[ev_name] = dict(res.metrics)

    metrics = eval_cache[ev_name]
    val = float(metrics.get(val_key, metrics.get("bfcl/subset", metrics.get("arc/solved_rate", 0.0))))
    if n_key and n_key in metrics:
        n = int(metrics[n_key])
    elif ev_name == "bfcl":
        n = int(sum(v for k, v in metrics.items() if k.startswith("bfcl/") and k.endswith("/n")))
    elif ev_name == "bfcl_v4":
        n = int(sum(v for k, v in metrics.items() if k.startswith("bfcl_v4/") and k.endswith("/n")))
    else:
        n = 0
    out: dict[str, Any] = {
        "value": val,
        "n": n,
        "se": common.proportion_se(val, n) if (0.0 <= val <= 1.0 and n > 1) else 0.0,
        "metrics": metrics,
    }
    if of_key and of_key in metrics:
        out["of"] = int(metrics[of_key])
    return out


def _run_single_task(
    adapter: adapters.ModelAdapter,
    task: str,
    effective_limit: int | None,
    eval_cache: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    gen_limit = 0 if effective_limit is None else effective_limit
    if task == "bfcl-v4" and not adapter.run_id:
        return industry_suite.run_task(adapter, task, effective_limit, gen_limit, return_items=True)
    if task in industry_suite.TASK_TO_BENCHMARK:
        return industry_suite.run_task(adapter, task, effective_limit, gen_limit, return_items=True)
    spec = registry.by_key(task)
    if spec is not None and spec.runner in ("industry_suite", "coding_suite"):
        if spec.evaluator_key in industry_suite.TASK_TO_BENCHMARK:
            return industry_suite.run_task(adapter, spec.evaluator_key, effective_limit, gen_limit, return_items=True)
    if task in _EVALUATOR_METRIC_MAP:
        return _run_evaluator_task(adapter, task, effective_limit, eval_cache if eval_cache is not None else {})
    if task == "mcp_needle/recall":
        items = flagship_100m_gate.build_schema_needle_eval(
            n_items=(effective_limit if effective_limit is not None else 24)
        )
        if getattr(adapter, "uses_marks", False):
            prompts = [
                (it["prompt"] + "</question>\n<answer>") if "<question>" in it["prompt"] else it["prompt"]
                for it in items
            ]
            gens = adapters.batch_generate(adapter, prompts, 128)
        else:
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
    if task == "js_assisted_math":
        items = flagship_100m_gate.build_js_assisted_math_eval(
            n_items=(effective_limit if effective_limit is not None else 40)
        )
        rep = flagship_100m_gate.evaluate_js_assisted_math(
            flagship_100m_gate.make_js_math_adapter_runner(adapter), items=items
        )
        res = common.proportion_score(int(rep["passed"]), int(rep["n"]))
        res["of"] = int(rep["n"])
        res["tool_used_rate"] = float(rep["tool_used_rate"])
        res["items"] = rep["items"]
        return res
    if task in ("think_median_tokens", "think_loop_rate"):
        cache = eval_cache if eval_cache is not None else {}
        if "_think_budget" not in cache:
            items = flagship_100m_gate.build_think_budget_eval(
                n_items=(effective_limit if effective_limit is not None else 40)
            )
            rep = flagship_100m_gate.evaluate_think_budget(
                flagship_100m_gate.make_think_budget_adapter_runner(adapter),
                adapter.raw_tokeniser,
                items=items,
            )
            cache["_think_budget"] = rep
        rep = cache["_think_budget"]
        n = int(rep["n"])
        if task == "think_median_tokens":
            return {
                "value": float(rep["think_median_tokens"]),
                "se": 0.0,
                "n": n,
                "of": n,
                "think_present_rate": float(rep["think_present_rate"]),
                "think_loop_rate": float(rep["think_loop_rate"]),
                "items": rep["items"],
            }
        res = common.proportion_score(int(rep["loop_count"]), n)
        res["of"] = n
        res["think_median_tokens"] = float(rep["think_median_tokens"])
        res["think_present_rate"] = float(rep["think_present_rate"])
        res["items"] = rep["items"]
        return res
    if task in ("top100_mcp", "top100_mcp/pass_rate"):
        from nothingup.eval.benchmarks import top100_mcp_eval

        items = top100_mcp_eval.build_top100_mcp_eval()
        if effective_limit is not None:
            items = items[:effective_limit]
        rep = top100_mcp_eval.evaluate_top100_mcp(
            flagship_100m_gate.make_top100_mcp_adapter_runner(adapter), items=items
        )
        res = common.proportion_score(int(rep["passed"]), int(rep["n"]))
        res["of"] = len(top100_mcp_eval.build_top100_mcp_eval())
        res["slices"] = rep["slices"]
        res["extra_key_rejections"] = int(rep["extra_key_rejections"])
        res["items"] = rep["results"]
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
    continue_on_error: bool = False,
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

    eval_cache: dict[str, dict[str, float]] = {}
    runner = task_runner or (lambda ad, t, lim: _run_single_task(ad, t, lim, eval_cache))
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

        try:
            raw = runner(adapter, task, effective_limit)
        except Exception as exc:  # noqa: BLE001
            if not continue_on_error:
                raise
            results[task] = {"error": f"{type(exc).__name__}: {exc}", "cached": False}
            continue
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
    run_id = args.run_id or str(state.get("run_id") or ck.parent.name)
    step = int(args.step if args.step is not None else state.get("step") or ck.name.removeprefix("step-"))
    run_name = args.run_name or str(state.get("run_name") or run_id)
    spec = state.get("spec") if isinstance(state.get("spec"), dict) else {}
    if not spec:
        spec_file = Path(args.spec) if getattr(args, "spec", None) else (ck / "spec.json")
        if spec_file.exists():
            spec = json.loads(spec_file.read_text(encoding="utf-8"))

    backend = args.backend
    if backend == "auto":
        hint = str(state.get("backend") or (spec.get("model") or {}).get("backend") or "").lower()
        if hint in ("mlx", "torch"):
            backend = hint
        else:
            backend = "mlx" if sys.platform == "darwin" else "torch"
    if backend == "mlx":
        ad = adapters.load_thorp_mlx(run_id, step, run_name=run_name, spec=spec, use_ema=bool(args.ema), ck_dir=ck)
    else:
        ad = adapters.load_thorp_torch(run_id, step, run_name=run_name, spec=spec, use_ema=bool(args.ema), ck_dir=ck)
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
    p.add_argument("--continue-on-error", action="store_true", help="Record task errors and continue remaining tasks")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write full summary JSON")
    p.add_argument("--backend", choices=("auto", "mlx", "torch"), default="auto", help="Thorp inference backend")
    p.add_argument("--run-id", default=None, help="Override run_id for local checkpoints")
    p.add_argument("--step", type=int, default=None, help="Override step number for local checkpoints")
    p.add_argument("--run-name", default=None, help="Override run_name for local checkpoints")
    p.add_argument("--spec", default=None, help="Optional path to model spec.json if not in checkpoint dir")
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
        continue_on_error=bool(args.continue_on_error),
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
