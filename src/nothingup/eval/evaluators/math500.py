"""First-class Nothing Up ship evaluator for MATH-500 (`ships/lists/math500.csv`).

Scores stratified competition mathematics problems (`math_heads.questions`) using balanced `\\boxed{...}`
or `Answer:` extraction and LaTeX/numeric equivalence (`math_heads.correct`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

from nothingup.corpus import turns
from nothingup.eval import math_heads as mh
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = 1
IN_RUN_LIMIT = 50
MAX_NEW = 512


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("math500") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser
    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "raw")
    raw_lim = os.environ.get("NOTHINGUP_MATH500_LIMIT", opts.get("limit"))
    limit = int(raw_lim) if raw_lim not in (None, "") else IN_RUN_LIMIT
    if limit <= 0:
        limit = 500
    max_new = int(os.environ.get("NOTHINGUP_MATH500_MAX_NEW") or opts.get("max_new") or MAX_NEW)

    qs = mh.questions(limit, mh.SEED)
    if not qs:
        return EvalResult()

    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = tuple(end) if len(end) == 1 else ()

    t0 = time.time()
    n_ok = 0
    n_trunc = 0
    rows_out: list[dict] = []
    for q in qs:
        stem = f"{q['problem'].strip()}\n\nSolve it step by step, and put the final answer in \\boxed{{}}."
        asked = turns.prompt(fmt, stem, clean) if fmt else f"Problem: {stem}\nSolution:"
        ids = ([tok.eos_id] if fmt else []) + tok.encode(asked)
        out, stopped = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        decoded = tok.decode(out)
        decoded = turns.cut(fmt, decoded) if fmt else decoded
        got = mh.answer_line(decoded)
        is_ok = mh.correct(got, q["answer"])
        n_ok += int(is_ok)
        n_trunc += int(not stopped)
        rows_out.append(
            {
                "unique_id": q["unique_id"],
                "subject": q["subject"],
                "level": int(q["level"]),
                "want": q["answer"],
                "got": got,
                "correct": is_ok,
                "truncated": not bool(stopped),
            }
        )

    n = len(qs)
    acc = n_ok / n
    se = math.sqrt(acc * (1.0 - acc) / n) if n > 1 else 0.0
    metrics = {
        "math500/accuracy": round(acc, 6),
        "math500/se": round(se, 6),
        "math500/n": float(n),
        "math500/truncated": round(n_trunc / n, 6),
        "math500/pilot": 1.0 if n < 500 else 0.0,
        "math500/seconds": round(time.time() - t0, 2),
    }
    text = json.dumps({"step": ctx.step, "format": fmt or "bare", "metrics": metrics, "rows": rows_out}, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "math500",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
