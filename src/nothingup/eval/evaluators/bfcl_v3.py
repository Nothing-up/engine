"""Nothing Up ship evaluator for BFCL v3 (`bfcl_v3`: single-turn + multi-turn, without v4 agentic splits)."""

from __future__ import annotations

import os
import time

from nothingup.eval import bfcl_v4 as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.bfcl_v4 import _render_qwen_marks_turn
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("bfcl_v3") or {}) if isinstance(ctx.options, dict) else {}
    limit = os.environ.get("NOTHINGUP_BFCL_V3_LIMIT", opts.get("limit"))
    per_split = core.DEFAULT_PER_SPLIT if limit in (None, "") else int(limit)
    max_new = int(os.environ.get("NOTHINGUP_BFCL_V3_MAX_NEW", opts.get("max_new") or 224))
    tok = ctx.tokeniser
    end = tok.encode("<end>")
    stop_ids = tuple(end) if len(end) == 1 else ()

    def _chat_gen(messages: list[dict[str, str]], functions: list[dict]) -> str:
        prompt = _render_qwen_marks_turn(messages, functions)
        ids = [tok.eos_id, *tok.encode(prompt)]
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        txt = tok.decode(out)
        if "<end>" in txt:
            txt = txt.split("<end>", 1)[0]
        return txt.strip()

    t0 = time.time()
    metrics = core.evaluate_v3_suite(_chat_gen, per_split=per_split)
    metrics["bfcl_v3/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)
