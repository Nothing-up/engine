"""The Goal Ladder terminal test: each held-out script's user turns are run in order, the assistant's replies
are recorded, and the constraint/format checks are left to the judge. It is a multi-turn reading, not a tool."""

from __future__ import annotations

import json

from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import generate


def evaluate(ctx: EvalContext) -> EvalResult:
    from nothingup.eval import goal_ladder as GL

    size = str((ctx.options or {}).get("goal_ladder_size") or "9m")
    body = (GL.read(size).get("sets", {}).get("terminal", {}) or {}).get("body") or {}
    scripts = list(body.get("scripts") or [])
    if not scripts:
        return EvalResult()
    key = ctx.step
    if not __import__("nothingup.kernel.models.ops", fromlist=["is_torch"]).is_torch(ctx.model):
        import mlx.core as mx

        key = mx.random.key(ctx.step)
    rows = []
    for script in scripts:
        transcript = []
        replies = []
        for turn in script.get("turns") or []:
            if turn.get("role") != "user":
                continue
            transcript.append(f"User: {turn['text']}")
            prompt = "\n".join(transcript) + "\nAssistant:"
            text = generate(ctx.model, ctx.tokeniser, prompt, 0.2, 90, ctx.context, key,
                            top_p=0.9, repetition_penalty=1.05)
            transcript.append(f"Assistant: {text}")
            replies.append(text)
        rows.append({"id": script["id"], "replies": replies, "turn_count": len(replies),
                     "checks": script.get("checks") or []})
    out = json.dumps({"size": size, "rows": rows}, ensure_ascii=False)
    import hashlib

    return EvalResult(
        metrics={"goal_ladder/terminal/turns": sum(r["turn_count"] for r in rows) / len(rows)},
        artifacts=[{"kind": "goal_ladder_terminal", "path": "", "sha1": hashlib.sha1(out.encode()).hexdigest(), "text": out}],
    )
