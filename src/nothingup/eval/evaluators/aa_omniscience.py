"""Nothing Up ship evaluator for Artificial Analysis Omniscience (`aa_omniscience`)."""

from __future__ import annotations

import json
import os
import time

from nothingup.corpus import turns
from nothingup.eval import aa_omniscience as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("aa_omniscience") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser
    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "raw")
    limit = int(os.environ.get("NOTHINGUP_OMNISCIENCE_LIMIT", opts.get("limit") or core.DEFAULT_LIMIT))
    max_new = int(os.environ.get("NOTHINGUP_OMNISCIENCE_MAX_NEW", opts.get("max_new") or core.DEFAULT_MAX_NEW))
    judge_opt = str(os.environ.get("NOTHINGUP_OMNISCIENCE_JUDGE", opts.get("judge") or "heuristic"))

    qs = core.load_questions(limit=limit)
    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = tuple(end) if len(end) == 1 else ()

    t0 = time.time()
    responses: list[str] = []
    for q in qs:
        sys_p = core.format_system_prompt(q)
        full_q = f"{sys_p}\n\nQuestion: {q['question']}"
        asked = turns.prompt(fmt, full_q, clean) if fmt else f"{full_q}\nAnswer:"
        ids = ([tok.eos_id] if fmt else []) + tok.encode(asked)
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        decoded = tok.decode(out)
        decoded = turns.cut(fmt, decoded) if fmt else decoded.split("\nQuestion:", 1)[0]
        responses.append(decoded)

    grade_fn = core.heuristic_grade if judge_opt == "heuristic" else core.make_mlx_omniscience_grader(judge_opt)
    scored = core.score_predictions(qs, responses, grade_fn=grade_fn)
    metrics = dict(scored["metrics"])
    metrics["aa_omniscience/seconds"] = round(time.time() - t0, 2)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "aa_omniscience",
                "path": "",
                "sha1": "",
                "text": json.dumps({"step": ctx.step, "judge": judge_opt, "counts": scored["counts"], "metrics": metrics}),
            }
        ],
    )
