"""Nothing Up ship evaluator for AllenAI's IFBench (`ifbench`)."""

from __future__ import annotations

import json
import os
import time

from nothingup.corpus import turns
from nothingup.eval import ifbench as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION
IN_RUN_LIMIT = 96
MAX_NEW = 512


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("ifbench") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser
    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "raw")
    max_new = int(os.environ.get("NOTHINGUP_IFBENCH_MAX_NEW") or opts.get("max_new") or MAX_NEW)
    limit = int(os.environ.get("NOTHINGUP_IFBENCH_LIMIT", opts.get("limit") or IN_RUN_LIMIT))

    cases = core.load_cases(limit)
    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = tuple(end) if len(end) == 1 else ()

    t0 = time.time()
    responses: list[str] = []
    stopped_flags: list[bool] = []
    for row in cases:
        asked = turns.prompt(fmt, row["prompt"], clean) if fmt else row["prompt"]
        ids = ([tok.eos_id] if fmt else []) + tok.encode(asked)
        out, stopped = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        decoded = tok.decode(out)
        decoded = turns.cut(fmt, decoded) if fmt else decoded
        responses.append(decoded)
        stopped_flags.append(bool(stopped))

    scored = core.score_responses(cases, responses, stopped_flags)
    metrics = dict(scored["metrics"])
    metrics["ifbench/seconds"] = round(time.time() - t0, 2)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "ifbench",
                "path": "",
                "sha1": "",
                "text": json.dumps({"step": ctx.step, "format": fmt or "bare", "metrics": metrics}),
            }
        ],
    )
