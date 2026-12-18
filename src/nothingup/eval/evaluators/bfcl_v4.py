"""Nothing Up ship evaluator for full BFCL v4 (`bfcl_v4`): single-turn + multi-turn + web-search + memory."""

from __future__ import annotations

import json
import os
import time

from nothingup.corpus import marks
from nothingup.eval import bfcl_v4 as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION


def _render_qwen_marks_turn(messages: list[dict[str, str]], functions: list[dict]) -> str:
    tools_json = json.dumps(functions, ensure_ascii=False, separators=(",", ":"))
    parts = [f"{marks.TOOLS_OPEN}{tools_json}{marks.TOOLS_CLOSE}\n"] if functions else []
    for m in messages:
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role == "system":
            parts.append(f"[System: {content}]\n")
        elif role == "user":
            parts.append(f"{marks.QUESTION_OPEN}{content}")
        elif role == "assistant":
            parts.append(f"{content}{marks.END}")
        elif role == "tool":
            parts.append(f"{marks.TOOL_RESPONSE_OPEN}{content}{marks.TOOL_RESPONSE_CLOSE}")
    return "".join(parts)


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("bfcl_v4") or {}) if isinstance(ctx.options, dict) else {}
    # a limit of 0 reads every question, which a record or release reading needs; unset, it is the quick sample
    limit = os.environ.get("NOTHINGUP_BFCL_V4_LIMIT", opts.get("limit"))
    per_split = core.DEFAULT_PER_SPLIT if limit in (None, "") else int(limit)
    max_new = int(os.environ.get("NOTHINGUP_BFCL_V4_MAX_NEW", opts.get("max_new") or 224))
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
    metrics = core.evaluate_v4_suite(_chat_gen, per_split=per_split)
    metrics["bfcl_v4/seconds"] = round(time.time() - t0, 2)
    return EvalResult(metrics=metrics)
