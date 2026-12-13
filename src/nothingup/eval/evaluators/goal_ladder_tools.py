"""The Goal Ladder tool-selection test: the 20 held-out tool cases. The model is asked to name the tool;
the evaluator records the right-tool and no-call decisions. It does not execute a tool or judge the prose."""

from __future__ import annotations

import json
import re

from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import generate


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def evaluate(ctx: EvalContext) -> EvalResult:
    from nothingup.eval import goal_ladder as GL

    size = str((ctx.options or {}).get("goal_ladder_size") or "9m")
    body = (GL.read(size).get("sets", {}).get("tools", {}) or {}).get("body") or {}
    cases = list(body.get("cases") or [])
    tools = list(body.get("tools") or [])
    if not cases:
        return EvalResult()
    key = ctx.step
    if not __import__("nothingup.kernel.models.ops", fromlist=["is_torch"]).is_torch(ctx.model):
        import mlx.core as mx

        key = mx.random.key(ctx.step)
    rows = []
    for c in cases:
        prompt = ("Choose one tool from this list, or say none. Answer with the tool name only.\n"
                  f"Tools: {', '.join(tools)}\nQuestion: {c['question']}\nTool:")
        text = generate(ctx.model, ctx.tokeniser, prompt, 0.0, 8, ctx.context, key)
        got = _norm(text)
        want = 'none' if c.get('no_call') else c['tool']
        hit = (want in got) if want == 'none' else (c['tool'] in got)
        rows.append({"id": c["id"], "want": want, "answer": text, "hit": int(hit)})
    n = len(rows)
    out = json.dumps({"size": size, "rows": rows}, ensure_ascii=False)
    import hashlib

    return EvalResult(
        metrics={"goal_ladder/tools/right": sum(r["hit"] for r in rows) / n},
        artifacts=[{"kind": "goal_ladder_tools", "path": "", "sha1": hashlib.sha1(out.encode()).hexdigest(), "text": out}],
    )
