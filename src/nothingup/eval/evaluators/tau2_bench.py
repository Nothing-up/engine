"""Nothing Up ship evaluators for τ²-Bench Telecom (`tau2_telecom`) and Retail (`tau2_retail`)."""

from __future__ import annotations

import os
import time

from nothingup.eval import tau2_bench as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.bfcl_v4 import _render_qwen_marks_turn
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION
IN_RUN_LIMIT = 20


def _evaluate_domain(ctx: EvalContext, domain: str) -> EvalResult:
    key = f"tau2_{domain}"
    opts = ((ctx.options or {}).get(key) or {}) if isinstance(ctx.options, dict) else {}
    raw_lim = os.environ.get(f"NOTHINGUP_{key.upper()}_LIMIT", opts.get("limit", IN_RUN_LIMIT))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None
    max_new = int(os.environ.get(f"NOTHINGUP_{key.upper()}_MAX_NEW", opts.get("max_new") or core.DEFAULT_MAX_NEW))
    tok = ctx.tokeniser
    end = tok.encode("<end>")
    stop_ids = tuple(end) if len(end) == 1 else ()

    def _agent_fn(messages: list[dict[str, str]], functions: list[dict]) -> str:
        prompt = _render_qwen_marks_turn(messages, functions)
        ids = [tok.eos_id, *tok.encode(prompt)]
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        txt = tok.decode(out)
        if "<end>" in txt:
            txt = txt.split("<end>", 1)[0]
        return txt.strip()

    t0 = time.time()
    scored = core.eval_tau2_domain(domain, _agent_fn, limit=limit)
    metrics = dict(scored["metrics"])
    metrics[f"{key}/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)


def evaluate_telecom(ctx: EvalContext) -> EvalResult:
    return _evaluate_domain(ctx, "telecom")


def evaluate_retail(ctx: EvalContext) -> EvalResult:
    return _evaluate_domain(ctx, "retail")
