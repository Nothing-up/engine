"""The Goal Ladder general-knowledge test: the 15 closed and 15 open seed questions, answered by the model,
scored by a normalised exact/contained answer. It is a reading, not a judge."""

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
    body = (GL.read(size).get("sets", {}).get("general-knowledge", {}) or {}).get("body") or {}
    questions = list(body.get("questions") or [])
    if not questions:
        return EvalResult()
    key = ctx.step
    if not __import__("nothingup.kernel.models.ops", fromlist=["is_torch"]).is_torch(ctx.model):
        import mlx.core as mx

        key = mx.random.key(ctx.step)
    rows = []
    for q in questions:
        text = generate(ctx.model, ctx.tokeniser, f"Answer briefly: {q['question']}", 0.0, 24, ctx.context, key)
        got = _norm(text)
        hit = any(_norm(a) in got for a in q["answers"] if a)
        rows.append({"id": q["id"], "set": q["set"], "question": q["question"], "answer": text, "hit": int(hit)})
    def acc(name: str) -> float:
        xs = [r for r in rows if r["set"] == name]
        return sum(r["hit"] for r in xs) / len(xs) if xs else 0.0
    body_out = json.dumps({"size": size, "rows": rows}, ensure_ascii=False)
    import hashlib

    return EvalResult(
        metrics={"goal_ladder/general/closed": acc("closed"), "goal_ladder/general/open": acc("open"),
                 "goal_ladder/general/all": sum(r["hit"] for r in rows) / len(rows)},
        artifacts=[{"kind": "goal_ladder_general", "path": "", "sha1": hashlib.sha1(body_out.encode()).hexdigest(), "text": body_out}],
    )
