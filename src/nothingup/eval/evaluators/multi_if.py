"""Nothing Up ship evaluator for Multi-IF English 3-turn instruction following (`multi_if`)."""

from __future__ import annotations

import json
import os
import time

from nothingup.corpus import turns
from nothingup.eval import multi_if as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION
IN_RUN_LIMIT = 40  # 40 3-turn conversations = 120 turns


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("multi_if") or {}) if isinstance(ctx.options, dict) else {}
    tok = ctx.tokeniser
    default_fmt = "marks" if len(tok.encode("<question>")) == 1 and len(tok.encode("<answer>")) == 1 else None
    fmt = opts.get("format", default_fmt)
    clean = str(opts.get("clean") or "unwrap-v2")
    max_new = int(os.environ.get("NOTHINGUP_MULTI_IF_MAX_NEW") or opts.get("max_new") or core.DEFAULT_MAX_NEW)
    raw_lim = os.environ.get("NOTHINGUP_MULTI_IF_LIMIT", opts.get("limit", IN_RUN_LIMIT))
    limit = int(raw_lim) if raw_lim not in (None, "", 0, "0") else None

    conversations = core.load_conversations(limit=limit)
    end = tok.encode("<end>") if fmt == "marks" else []
    stop_ids = tuple(end) if len(end) == 1 else ()

    def _chat(messages: list[dict[str, str]]) -> str:
        if fmt == "marks":
            parts: list[str] = []
            for idx, m in enumerate(messages):
                if m["role"] == "user":
                    if idx == len(messages) - 1:
                        parts.append(turns.prompt("marks", m["content"], clean))
                    else:
                        parts.append(f"<question>{m['content']}<answer>")
                elif m["role"] == "assistant":
                    parts.append(f"{m['content']}<end>")
            prompt = "".join(parts)
        else:
            prompt = "\n\n".join(
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in messages
            ) + "\n\nAssistant:"
        ids = ([tok.eos_id] if fmt else []) + tok.encode(prompt)
        out, _ = greedy(ctx.model, tok, ids, max_new, ctx.context, stop_ids)
        decoded = tok.decode(out)
        return turns.cut(fmt, decoded) if fmt else decoded.strip()

    t0 = time.time()
    scored = core.eval_multi_if(_chat, conversations)
    metrics = dict(scored["metrics"])
    metrics["multi_if/seconds"] = round(time.time() - t0, 2)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "multi_if",
                "path": "",
                "sha1": "",
                "text": json.dumps({"step": ctx.step, "format": fmt or "bare", "metrics": metrics}),
            }
        ],
    )
