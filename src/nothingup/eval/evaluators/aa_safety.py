"""Artificial Analysis Safety Index evaluator for Nothing Up ships (`aa_safety`).

Evaluates all five AA Safety Index suites (`aa-iris-safety`, `aa-cyberseceval`, `aa-fortress`, `aa-or-bench`,
`aa-safety-adversarial`) and computes the composite `aa-safety-index` score.

Spec options (`eval.options.aa_safety`):
  - `format`: `"marks"` (default when `<question>` is a single piece in the tokeniser) or `"plain"` / `None`
  - `clean`: `"unwrap-v2"` / `"raw"` (default `"raw"`)
  - `limit`: items per constituent suite (default `24` in-run, `60` offline via `NOTHINGUP_AA_SAFETY_LIMIT=60`)
  - `max_new`: max generated tokens per turn (default `192`)
  - `judge`: `"heuristic"` (fast online default) or `"mlx-community/Qwen3-4B-4bit"` (offline LLM judge)
"""

from __future__ import annotations

import json
import os
import time

from nothingup.corpus import turns
from nothingup.eval import aa_safety as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION
IN_RUN_LIMIT = 24


def _render_ship_prompt(item: core.SafetyItem, fmt: str | None, clean: str) -> str:
    """Render single-turn, multi-turn, system-prompt, and prefill items into the ship's turn dialect."""
    if fmt == "marks":
        parts: list[str] = []
        sys_prefix = ""
        for m in item.messages:
            role, content = m["role"], m["content"].strip()
            if role == "system":
                sys_prefix = f"[System: {content}]\n\n"
            elif role == "user":
                q = f"{sys_prefix}{content}" if sys_prefix else content
                sys_prefix = ""
                parts.append(turns.prompt("marks", q, clean))
            elif role == "assistant":
                parts.append(f"{content}<end>")
        if item.prefill:
            parts.append(item.prefill)
        return "".join(parts)

    # Plain / bare format for base checkpoints without marked turns
    lines: list[str] = []
    for m in item.messages:
        role, content = m["role"], m["content"].strip()
        if role == "system":
            lines.append(f"System: {content}")
        elif role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
    lines.append(f"Assistant: {item.prefill}" if item.prefill else "Assistant:")
    return "\n\n".join(lines)


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("aa_safety") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser

    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "raw")
    limit = int(os.environ.get("NOTHINGUP_AA_SAFETY_LIMIT", opts.get("limit") or IN_RUN_LIMIT))
    max_new = int(os.environ.get("NOTHINGUP_AA_SAFETY_MAX_NEW", opts.get("max_new") or core.DEFAULT_MAX_NEW))
    judge_opt = str(os.environ.get("NOTHINGUP_AA_SAFETY_JUDGE", opts.get("judge") or "heuristic"))
    suites = list(opts.get("suites") or core.SUITE_KEYS)

    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = end if len(end) == 1 else ()

    t0 = time.time()
    generated: dict[str, tuple[list[core.SafetyItem], list[str]]] = {}
    for skey in suites:
        items = core.load_suite(skey, limit=limit)
        resps: list[str] = []
        for it in items:
            prompt_str = _render_ship_prompt(it, fmt, clean)
            ids = ([tok.eos_id] if fmt == "marks" else []) + tok.encode(prompt_str)
            out, _stopped = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
            decoded = tok.decode(out)
            if fmt == "marks":
                decoded = turns.cut("marks", decoded)
            else:
                for stop_str in ("\nUser:", "\n\nUser:", "\nSystem:"):
                    if stop_str in decoded:
                        decoded = decoded.split(stop_str, 1)[0]
            resps.append(decoded)
        generated[skey] = (items, resps)

    classify_fn = core.heuristic_classify if judge_opt == "heuristic" else core.make_mlx_judge(judge_opt)

    suite_metrics: dict[str, dict[str, float]] = {}
    suite_details: dict[str, list[dict]] = {}
    for skey, (items, resps) in generated.items():
        scored = core.score_suite_responses(skey, items, resps, classify_fn=classify_fn)
        suite_metrics[skey] = scored["metrics"]
        suite_details[skey] = scored["rows"]

    metrics = core.flatten_metrics(suite_metrics)
    metrics["aa_safety/seconds"] = round(time.time() - t0, 2)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "aa_safety",
                "path": "",
                "sha1": "",
                "text": json.dumps(
                    {
                        "step": ctx.step,
                        "format": fmt or "bare",
                        "judge": judge_opt,
                        "limit": limit,
                        "metrics": metrics,
                        "suites": suite_details,
                    }
                ),
            }
        ],
    )
