"""Nothing Up ship evaluators for English dense retrieval (`nanobeir_en`, `mkqa_en`)."""

from __future__ import annotations

import os
import time

from nothingup.eval import retrieval_en as core
from nothingup.eval.benchmarks import adapters
from nothingup.eval.evaluators import EvalContext, EvalResult

VERSION = core.VERSION
IN_RUN_LIMIT = 50


def _make_adapter(ctx: EvalContext) -> adapters.ModelAdapter:
    return adapters.ModelAdapter(
        name=f"{ctx.run_id}:{ctx.step}",
        context=ctx.context,
        score_continuations=lambda _p: [],
        exact_next_match=lambda _p, _t: False,
        generate=lambda _p, _n: "",
        raw_model=ctx.model,
        raw_tokeniser=ctx.tokeniser,
        run_id=ctx.run_id,
        step=ctx.step,
    )


def evaluate_nanobeir_en(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("nanobeir_en") or {}) if isinstance(ctx.options, dict) else {}
    raw_lim = os.environ.get("NOTHINGUP_NANOBEIR_EN_LIMIT", opts.get("limit", IN_RUN_LIMIT))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None
    t0 = time.time()
    scored = core.run_retrieval(_make_adapter(ctx), "nanobeir-en", limit=limit)
    metrics = dict(scored["metrics"])
    metrics["nanobeir_en/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)


def evaluate_mkqa_en(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("mkqa_en") or {}) if isinstance(ctx.options, dict) else {}
    raw_lim = os.environ.get("NOTHINGUP_MKQA_EN_LIMIT", opts.get("limit", IN_RUN_LIMIT))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None
    t0 = time.time()
    scored = core.run_retrieval(_make_adapter(ctx), "mkqa-en", limit=limit)
    metrics = dict(scored["metrics"])
    metrics["mkqa_en/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)
