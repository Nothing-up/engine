"""The Goal Ladder prose test: the five held-out prompts, generated at a fixed temperature, stored with
their paragraph/word structure. The judge is separate; this records what the model actually wrote."""

from __future__ import annotations

import json

from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import generate


def _prompts(size: str) -> list[dict]:
    from nothingup.eval import goal_ladder as GL

    d = GL.read(size)
    body = (d.get("sets", {}).get("prose", {}) or {}).get("body") or {}
    return list(body.get("prompts") or [])


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


def evaluate(ctx: EvalContext) -> EvalResult:
    size = str((ctx.options or {}).get("goal_ladder_size") or "9m")
    prompts = _prompts(size)
    if not prompts:
        return EvalResult()
    key = ctx.step
    if not __import__("nothingup.kernel.models.ops", fromlist=["is_torch"]).is_torch(ctx.model):
        import mlx.core as mx

        key = mx.random.key(ctx.step)
    samples = []
    for p in prompts:
        text = generate(ctx.model, ctx.tokeniser, p["text"], 0.7, 300, ctx.context, key,
                        top_p=0.9, repetition_penalty=1.05)
        paras = _paragraphs(text)
        words = [len(x.split()) for x in paras]
        samples.append({
            "id": p["id"], "prompt": p["text"], "text": text,
            "paragraphs": len(paras), "words": words,
            "structure": int(len(paras) == 2 and all(120 <= n <= 180 for n in words)),
        })
    body = json.dumps({"size": size, "samples": samples}, ensure_ascii=False)
    n = len(samples)
    return EvalResult(
        metrics={
            "goal_ladder/prose/paragraphs_mean": sum(s["paragraphs"] for s in samples) / n,
            "goal_ladder/prose/within_band": sum(s["structure"] for s in samples) / n,
            "goal_ladder/prose/words_mean": sum(sum(s["words"]) for s in samples) / n,
        },
        artifacts=[{"kind": "goal_ladder", "path": "", "sha1": __import__("hashlib").sha1(body.encode()).hexdigest(), "text": body}],
    )
