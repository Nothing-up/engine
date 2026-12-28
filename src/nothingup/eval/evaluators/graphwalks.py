"""Nothing Up ship evaluator for OpenAI GraphWalks (`graphwalks`, long-context multi-hop graph reasoning)."""

from __future__ import annotations

import hashlib
import json
import os
import time

from nothingup.corpus import turns
from nothingup.eval.benchmarks import graphwalks as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION
IN_RUN_LIMIT = 40


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("graphwalks") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser
    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "unwrap-v2")
    max_new = int(os.environ.get("NOTHINGUP_GRAPHWALKS_MAX_NEW") or opts.get("max_new") or core.DEFAULT_MAX_NEW)
    raw_lim = os.environ.get("NOTHINGUP_GRAPHWALKS_LIMIT", opts.get("limit", IN_RUN_LIMIT))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None
    target_ctx = opts.get("target_ctx", ctx.context)
    split = str(opts.get("split") or "short")

    items, total_eligible = core.load_graphwalks_with_total(
        limit=limit,
        target_ctx=int(target_ctx) if target_ctx else None,
        split=split,
    )
    if not items:
        return EvalResult()

    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = tuple(end) if len(end) == 1 else ()

    t0 = time.time()
    responses: list[str] = []
    for it in items:
        asked = turns.prompt(fmt, it["prompt"], clean) if fmt else it["prompt"]
        ids = ([tok.eos_id] if fmt else []) + tok.encode(asked)
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        decoded = tok.decode(out)
        decoded = turns.cut(fmt, decoded) if fmt else decoded
        responses.append(decoded)

    scored = core.score_responses(
        items,
        responses,
        metric_prefix="graphwalks",
        total_eligible=total_eligible,
    )
    metrics = dict(scored["metrics"])
    metrics["graphwalks/seconds"] = round(time.time() - t0, 2)
    text = json.dumps(
        {"step": ctx.step, "format": fmt or "bare", "target_ctx": target_ctx, "metrics": metrics},
        ensure_ascii=False,
    )
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "graphwalks",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
