"""Fixed external logic checks: ProofWriter, RuleTaker and a LogiQA industry bar.

The files under ships/evals/logic are frozen subsets. Each item is scored by the model's likelihood of the
candidate answers after the prompt, not by free generation: a 300k often emits an empty answer, which says
nothing about its preference. Same items, same prompt, same options for every run."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel import paths
from nothingup.kernel.models import ops

DIR = "ships/evals/logic"


def _rows(name: str) -> list[dict]:
    p = paths.resolve(f"{DIR}/{name}-v0.1.jsonl")
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _choice(ctx: EvalContext, prompt: str, options: list[str]) -> str | None:
    tok = ctx.tokeniser
    ids = tok.encode(prompt)
    if len(ids) > ctx.context - 16:
        return None
    best, best_loss = None, float("inf")
    for opt in options:
        ans = tok.encode(" " + opt)
        seq = [tok.eos_id] + ids + ans
        if len(seq) > ctx.context:
            continue
        ce = ops.token_ce(ctx.model, [seq[:-1]], [seq[1:]])[0]
        loss = float(np.sum(ce[-len(ans):]))
        if loss < best_loss:
            best, best_loss = opt, loss
    return best


def _run(ctx: EvalContext, name: str, prompt_of, options: list[str]) -> EvalResult:
    rows = _rows(name)
    if not rows:
        return EvalResult()
    out, skipped = [], 0
    for r in rows:
        prompt = prompt_of(r)
        got = _choice(ctx, prompt, options)
        if got is None:
            skipped += 1
            continue
        want = r["answer"] if "answer" in r else ("True" if r["label"] == "entailment" else "False")
        if name == "logiqa":
            want = chr(65 + int(r["answer"]))
        out.append({"id": r.get("id"), "depth": r.get("depth"), "got": got, "want": want,
                    "hit": int(got.lower() == str(want).lower())})
    n = len(out)
    metrics = {f"{name}/accuracy": (sum(x["hit"] for x in out) / n) if n else 0.0,
               f"{name}/n": float(n), f"{name}/skipped": float(skipped)}
    for depth in sorted({x["depth"] for x in out if x.get("depth")}):
        xs = [x for x in out if x.get("depth") == depth]
        metrics[f"{name}/by_depth/{depth}"] = sum(x["hit"] for x in xs) / len(xs)
    body = json.dumps({"suite": name, "rows": out}, ensure_ascii=False)
    return EvalResult(metrics=metrics,
                      artifacts=[{"kind": name, "path": "", "sha1": hashlib.sha1(body.encode()).hexdigest(), "text": body}])


def evaluate_proofwriter(ctx: EvalContext) -> EvalResult:
    return _run(ctx, "proofwriter",
                lambda r: f"Facts and rules:\n{r['theory']}\nQuestion: {r['question']}\nAnswer:",
                ["True", "False", "Unknown"])


def evaluate_ruletaker(ctx: EvalContext) -> EvalResult:
    return _run(ctx, "ruletaker",
                lambda r: f"Facts and rules:\n{r['context']}\nQuestion: {r['question']}\nAnswer:",
                ["True", "False"])


def evaluate_logiqa(ctx: EvalContext) -> EvalResult:
    def prompt(r):
        return (f"Context: {r['context']}\nQuestion: {r['query']}\n" +
                "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(r["options"])) + "\nAnswer:")
    return _run(ctx, "logiqa", prompt, ["A", "B", "C", "D"])
