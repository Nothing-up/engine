"""Nothing Up ship evaluator for GPQA Diamond (`gpqa_diamond`, 198 graduate-level science MCQs)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

from nothingup.eval import arc_ai2
from nothingup.eval import gpqa_diamond as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel.models import ops

VERSION = core.VERSION


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("gpqa_diamond") or {}) if isinstance(ctx.options, dict) else {}
    raw_lim = os.environ.get("NOTHINGUP_GPQA_LIMIT", opts.get("limit"))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None
    batch = max(1, int(opts.get("batch") or 32))
    tok = ctx.tokeniser

    items = core.load_questions(limit=limit)
    if not items:
        return EvalResult()

    t0 = time.time()
    rows = arc_ai2.score_questions(
        lambda x, y: ops.token_ce(ctx.model, x, y),
        tok.encode,
        tok.eos_id,
        items,
        batch=batch,
        context=ctx.context,
    )
    s = arc_ai2.summary(rows)
    n_read = int(s["questions"])
    acc = float(s["accuracy"])
    se = math.sqrt(acc * (1.0 - acc) / n_read) if n_read > 1 else 0.0
    pilot = len(items) < core.TOTAL_COUNT

    metrics = {
        "gpqa_diamond/accuracy": round(acc, 6),
        "gpqa_diamond/se": round(se, 6),
        "gpqa_diamond/n": float(n_read),
        "gpqa_diamond/skipped": float(s["skipped"]),
        "gpqa_diamond/excess": round(float(s["excess"]), 6),
        "gpqa_diamond/pilot": 1.0 if pilot else 0.0,
        "gpqa_diamond/seconds": round(time.time() - t0, 2),
    }
    payload = {
        "step": ctx.step,
        "pilot": pilot,
        "items": len(items),
        "summary": s,
        "metrics": metrics,
    }
    text = json.dumps(payload, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "gpqa_diamond",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
