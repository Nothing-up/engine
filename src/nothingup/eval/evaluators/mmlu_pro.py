"""Nothing Up ship evaluator for MMLU-Pro (`mmlu_pro`, 10-option multiple choice across 14 domains)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

from nothingup.eval import arc_ai2
from nothingup.eval import mmlu_pro as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel.models import ops

VERSION = core.VERSION
IN_RUN_LIMIT = 280  # 20 stratified questions per domain across 14 domains


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("mmlu_pro") or {}) if isinstance(ctx.options, dict) else {}
    raw_lim = os.environ.get("NOTHINGUP_MMLU_PRO_LIMIT", opts.get("limit", IN_RUN_LIMIT))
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
        "mmlu_pro/accuracy": round(acc, 6),
        "mmlu_pro/se": round(se, 6),
        "mmlu_pro/n": float(n_read),
        "mmlu_pro/skipped": float(s["skipped"]),
        "mmlu_pro/excess": round(float(s["excess"]), 6),
        "mmlu_pro/pilot": 1.0 if pilot else 0.0,
        "mmlu_pro/seconds": round(time.time() - t0, 2),
    }
    payload = {"step": ctx.step, "pilot": pilot, "items": len(items), "summary": s, "metrics": metrics}
    text = json.dumps(payload, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "mmlu_pro",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
