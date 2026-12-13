"""Reasoning as search, read (15 November 2026).

The generated shelf of thorp/search_tasks.py, scored exactly as AI2 ARC is: zero-shot, each option's own text as the
continuation of the question, the lowest mean loss a piece is the bet, no letters, no examples and no generation -- so a
300k and a 50m are read the same way, and a four-way guess is 25%.

     eval:
       evaluators: [search]
       options:
         search: {kinds: [sudoku, maze, arc], n: 40, seed: 20261115, offset: 2000, batch: 64}

`offset` is where in the seed's pool the reading starts; it defaults to ``search_tasks.READ_OFFSET``, past any training
shelf, so a voyage cannot be read on a task it read. Different seeds are also different pools, but the offset is what makes
the separation structural rather than a convention.

The shelf is checked before it is scored: an item whose answer does not re-derive from the data it was built from raises,
rather than reading a model wrong for being right. Metrics: ``search/accuracy`` (all families), ``search/<family>/accuracy``
for each, ``search/n``, ``search/skipped`` (an option the ship's tokeniser cannot spell, or a question past the window --
counted, never scored wrong) and ``search/excess`` (accuracy less the quarter).
"""

from __future__ import annotations

import hashlib
import json
import time

from nothingup.eval import arc_ai2, search_tasks
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel.models import ops

CHANCE = 0.25


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("search") or {}) if isinstance(ctx.options, dict) else {}
    kinds = [str(k) for k in (opts.get("kinds") or search_tasks.FAMILIES)]
    n = int(opts.get("n", 40))
    seed = int(opts.get("seed", 20261115))
    # read from beyond the training shelf's reach, so a voyage is never scored on a task it read
    offset = max(0, int(opts.get("offset", search_tasks.READ_OFFSET)))
    batch = max(1, int(opts.get("batch", 64)))
    tok = ctx.tokeniser
    t0 = time.time()
    metrics: dict[str, float] = {}
    payload: dict = {"seed": seed, "n": n, "offset": offset, "kinds": kinds, "families": {}}
    artifacts: list[dict] = []
    read = correct = skipped = 0
    for family in kinds:
        items = search_tasks.generate(family, n, seed, offset=offset)
        if not items:
            continue
        unsound = search_tasks.sound(items)
        if unsound:
            raise ValueError(
                f"the search shelf is unsound: {len(unsound)} of {len(items)} {family} items do not verify "
                f"(first: {unsound[0]})"
            )
        rows = arc_ai2.score_questions(
            lambda x, y: ops.token_ce(ctx.model, x, y),
            tok.encode,
            tok.eos_id,
            items,
            batch=batch,
            context=ctx.context,
        )
        s = arc_ai2.summary(rows)
        metrics[f"search/{family}/accuracy"] = s["accuracy"]
        metrics[f"search/{family}/n"] = float(s["questions"])
        metrics[f"search/{family}/skipped"] = float(s["skipped"])
        metrics[f"search/{family}/excess"] = s["excess"]
        read += s["questions"]
        correct += s["correct"]
        skipped += s["skipped"]
        payload["families"][family] = {**s, "items": len(items)}
        text = json.dumps({"family": family, **payload["families"][family]}, ensure_ascii=False)
        artifacts.append({"kind": f"search_{family}", "path": "", "sha1": hashlib.sha1(text.encode()).hexdigest(), "text": text})
        qtext = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
        artifacts.append({"kind": "search_questions", "path": "", "sha1": hashlib.sha1(qtext.encode()).hexdigest(), "text": qtext})
    if read or skipped:
        acc = correct / read if read else 0.0
        metrics["search/accuracy"] = acc
        metrics["search/n"] = float(read)
        metrics["search/skipped"] = float(skipped)
        metrics["search/excess"] = acc - CHANCE
        payload["all"] = {"questions": read, "correct": correct, "skipped": skipped, "accuracy": acc, "chance": CHANCE}
    payload["seconds"] = round(time.time() - t0, 1)
    text = json.dumps(payload, ensure_ascii=False)
    artifacts.append({"kind": "search", "path": "", "sha1": hashlib.sha1(text.encode()).hexdigest(), "text": text})
    return EvalResult(metrics=metrics, artifacts=artifacts)
