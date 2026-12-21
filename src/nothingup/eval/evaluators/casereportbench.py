"""Nothing Up ship evaluator for CaseReportBench (`casereportbench`, clinical dense extraction)."""

from __future__ import annotations

import json
import os
import time

from nothingup.corpus import turns
from nothingup.eval import casereportbench as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION
IN_RUN_LIMIT = 40


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("casereportbench") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser
    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "unwrap-v2")
    max_new = int(os.environ.get("NOTHINGUP_CASEREPORTBENCH_MAX_NEW") or opts.get("max_new") or core.DEFAULT_MAX_NEW)
    raw_lim = os.environ.get("NOTHINGUP_CASEREPORTBENCH_LIMIT", opts.get("limit", IN_RUN_LIMIT))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None

    cases = core.load_cases(limit=limit)
    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = tuple(end) if len(end) == 1 else ()

    t0 = time.time()
    responses: list[str] = []
    for row in cases:
        prompt = core.build_extraction_prompt(row)
        asked = turns.prompt(fmt, prompt, clean) if fmt else prompt
        ids = ([tok.eos_id] if fmt else []) + tok.encode(asked)
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        decoded = tok.decode(out)
        decoded = turns.cut(fmt, decoded) if fmt else decoded
        responses.append(decoded)

    scored = core.score_responses(cases, responses)
    metrics = dict(scored["metrics"])
    metrics["casereportbench/seconds"] = round(time.time() - t0, 2)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "casereportbench",
                "path": "",
                "sha1": "",
                "text": json.dumps({"step": ctx.step, "format": fmt or "bare", "metrics": metrics}),
            }
        ],
    )
