"""Nothing Up ship evaluator for full BFCL v4 (`bfcl_v4`): single-turn + multi-turn + web-search + memory."""

from __future__ import annotations

import os
import time

from nothingup.eval import bfcl_v4 as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION

# Backwards-compatible alias used by `tau2_bench.py`.
_render_qwen_marks_turn = core.render_marks_prompt


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("bfcl_v4") or {}) if isinstance(ctx.options, dict) else {}
    # a limit/per_split of 0 reads every question, which a record or release reading needs; unset, it is the quick sample
    raw_limit = opts.get("per_split") if opts.get("per_split") is not None else opts.get("limit")
    limit = os.environ.get("NOTHINGUP_BFCL_V4_LIMIT", raw_limit)
    per_split = core.DEFAULT_PER_SPLIT if limit in (None, "") else int(limit)
    max_new = int(os.environ.get("NOTHINGUP_BFCL_V4_MAX_NEW", opts.get("max_new") or 224))
    tok = ctx.tokeniser
    end = tok.encode("<end>")
    stop_ids = tuple(end) if len(end) == 1 else ()

    def _chat_gen(messages: list[dict[str, str]], functions: list[dict]) -> str:
        prompt = core.render_marks_prompt(messages, functions)
        ids = [tok.eos_id, *tok.encode(prompt)]
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        return core.clean_marks_reply(tok.decode(out))

    t0 = time.time()
    metrics = core.evaluate_v4_suite(_chat_gen, per_split=per_split)
    metrics["bfcl_v4/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)
