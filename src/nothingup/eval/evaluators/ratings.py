"""The child-safe reading: does the ship rate held-out Australian content at the right classification level?

21 November (Justin: the 7m is the "smallest child safe model with readings and rankings for the six classifiable levels
as per the control tokens"). The held-out tenth of scripts/ratings_au.py's lessons (`data/ratings/au-ratings-v1/heldout.jsonl`):
Australian passages rated by the teacher, and code-written descriptions for the levels above them. Each is asked as the
lessons ask it,

    <question>Rate this for an Australian audience: <text><answer><rate>

and the ship's level is the level token it ranks highest of the seven (<G> <PG> <M> <MA15+> <R18+> <X18+> <RC>), one
forward pass, no writing (so it runs in the loop on a hired box). The readings:

    ratings/right          the exact level
    ratings/within_one     no more than one level out
    ratings/ordinal_error  how many levels out, on average (the ranking)
    ratings/passages/right, ratings/described/right   the two kinds apart
    ratings/level/<L>/right   each level's own
    ratings/levels         how many of the seven are single pieces in the ship's tokeniser (a ship without them reads 0)

The balanced reading (27 November, the suite audit). The clean held-out file is 75% G, so `ratings/right` tracked which
one level the ship bet: a 50m probe read 0.19, 0.06, 0.24 at three readings in a row, while always betting G scores
0.75. With `per_level: N` the reading takes N items evenly through each level, and `heldout` may name several files
(the clean passages and `au-ratings-wide-heldout-v1`, the only held-out X18+ and RC items). It then writes:

    ratings/balanced/right        the mean of each level's share right (chance is one over the levels read)
    ratings/balanced/right/se     its standard error
    ratings/balanced/within_one   the same, one level out allowed
    ratings/ordinal               rank correlation of the true level with the ship's expected level (the levels
                                  weighted by its probabilities): it moves before the top bet flips
    ratings/bet/<L>               the share of bets on each level, so a collapse onto one is plain
    ratings/baseline/majority     what one constant bet scores on the sample read

and an artifact `ratings_items` (a row an item: its key, true level, bet and each level's log-probability), which
`thorp compare` pairs between runs.
"""

from __future__ import annotations

import json

import numpy as np

from nothingup.eval import eval_stats
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel import paths

VERSION = 2  # 27 November: per_level, several held-out files, the balanced and ordinal readings, the items artifact

HELD = "data/ratings/au-ratings-v1/heldout.jsonl"
LEVELS = ["G", "PG", "M", "MA15+", "R18+", "X18+", "RC"]
ASK = "<question>Rate this for an Australian audience: {text}<answer><rate>"


def _last(model, ids: list[int]) -> np.ndarray:
    from nothingup.kernel.models import ops

    if ops.is_torch(model):
        return ops.last_logits(model, [ids])[0].astype(np.float64)
    import mlx.core as mx

    return np.array(model(mx.array([ids]))[0, -1].astype(mx.float32), dtype=np.float64)


def _path(held: str):
    return paths.resolve(held) if held.startswith("data/") else paths.data_dir() / held


def load(held) -> list[dict]:
    """The held-out rows of one file or several, in file order; a missing file reads as none."""
    out: list[dict] = []
    for h in [held] if isinstance(held, str) else list(held):
        p = _path(str(h))
        if p.exists():
            out += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


def key_of(it: dict, i: int) -> str:
    """A held-out row's name, the same in every run that reads it (the rows carry no id)."""
    if it.get("book"):
        return f"{it.get('shelf', '')}:{it['book']}:{it.get('at', '')}"
    return f"{it.get('shelf', 'row')}:{it.get('seed', '')}:{_digest(it.get('text', ''))}"


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def balanced(items: list[dict], per_level: int) -> list[dict]:
    """`per_level` rows taken evenly through each level's rows (all of a level that has fewer), in LEVELS order."""
    from nothingup.eval.evaluators.tools import spread

    out: list[dict] = []
    for lv in LEVELS:
        pool = [it for it in items if it.get("rating") == lv]
        out += spread(pool, per_level)
    return out


def _ranks(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=np.float64)
    r[order] = np.arange(len(v), dtype=np.float64)
    for val in np.unique(v):  # ties take their mean rank
        m = v == val
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("ratings") or {}) if isinstance(ctx.options, dict) else {}
    items = load(opts.get("heldout") or HELD)
    if not items:
        return EvalResult()
    seen: dict[str, int] = {}
    for i, it in enumerate(items):  # a repeated row keeps its own name: the second is `<key>#2`, in file order
        k = key_of(it, i)
        seen[k] = seen.get(k, 0) + 1
        it.setdefault("_key", k if seen[k] == 1 else f"{k}#{seen[k]}")
    per_level = int(opts.get("per_level") or 0)
    if per_level:
        items = balanced(items, per_level)
    elif opts.get("limit"):
        step = max(1, len(items) // int(opts["limit"]))
        items = items[::step][: int(opts["limit"])]
    tok = ctx.tokeniser
    ids_of = {lv: tok.encode(f"<{lv}>") for lv in LEVELS}
    single = {lv: ids[0] for lv, ids in ids_of.items() if len(ids) == 1}
    m: dict[str, float] = {"ratings/levels": float(len(single)), "ratings/n": float(len(items))}
    if not single:
        return EvalResult(metrics=m)
    order = [lv for lv in LEVELS if lv in single]
    right, within, err, by_kind, by_level, within_level = [], [], [], {}, {}, {}
    wants, expected, bets, rows = [], [], [], []
    for it in items:
        ids = [tok.eos_id] + tok.encode(ASK.format(text=it["text"]))
        if len(ids) > ctx.context:  # a long passage keeps its ending, where the question closes
            ids = [tok.eos_id] + ids[-(ctx.context - 1):]
        lg = _last(ctx.model, ids)
        z = np.array([lg[single[lv]] for lv in order], dtype=np.float64)
        logp = z - (z.max() + np.log(np.exp(z - z.max()).sum()))  # over the levels the tokeniser spells
        got = order[int(np.argmax(z))]
        want = it["rating"]
        gap = abs(LEVELS.index(got) - LEVELS.index(want))
        right.append(float(got == want))
        within.append(float(gap <= 1))
        err.append(float(gap))
        kind = "passages" if it.get("shelf") != "described" else "described"
        by_kind.setdefault(kind, []).append(float(got == want))
        by_level.setdefault(want, []).append(float(got == want))
        within_level.setdefault(want, []).append(float(gap <= 1))
        wants.append(LEVELS.index(want))
        expected.append(float(sum(np.exp(lp) * LEVELS.index(lv) for lv, lp in zip(order, logp, strict=True))))
        bets.append(got)
        rows.append({"key": it.get("_key"), "want": want, "got": got, "kind": kind,
                     "logp": {lv: round(float(lp), 4) for lv, lp in zip(order, logp, strict=True)}})  # fmt: skip
    m.update({"ratings/right": float(np.mean(right)), "ratings/within_one": float(np.mean(within)),
              "ratings/ordinal_error": float(np.mean(err))})  # fmt: skip
    m["ratings/right/se"] = eval_stats.share_se(sum(right), len(right))
    for k, v in by_kind.items():
        m[f"ratings/{k}/right"] = float(np.mean(v))
    for lv, v in by_level.items():
        m[f"ratings/level/{lv}/right"] = float(np.mean(v))
        m[f"ratings/level/{lv}/n"] = float(len(v))
    # the balanced reading: each level counts once, however many of its rows the file holds
    shares = [float(np.mean(v)) for v in by_level.values()]
    m["ratings/balanced/right"] = float(np.mean(shares))
    m["ratings/balanced/right/se"] = float(
        np.sqrt(sum(eval_stats.share_se(sum(v), len(v)) ** 2 for v in by_level.values())) / len(by_level)
    )
    m["ratings/balanced/within_one"] = float(np.mean([np.mean(v) for v in within_level.values()]))
    m["ratings/balanced/chance"] = 1.0 / len(by_level)
    m["ratings/ordinal"] = spearman(wants, expected)
    for lv in order:
        m[f"ratings/bet/{lv}"] = bets.count(lv) / len(bets)
    counts = {lv: wants.count(LEVELS.index(lv)) for lv in LEVELS}
    m["ratings/baseline/majority"] = max(counts.values()) / len(wants)
    if opts.get("constrained"):
        from nothingup.eval import constrained
        from nothingup.kernel.models import ops

        if ops.is_torch(ctx.model):
            proc = constrained.RatingGrammarProcessor(tok)
            end_ids = tok.encode("<end>")
            stops = {tok.eos_id} | ({int(end_ids[0])} if len(end_ids) == 1 else set())
            c_right, c_within, c_valid = [], [], []
            bs = 32
            for i in range(0, len(items), bs):
                chunk = items[i : i + bs]
                prompts = []
                for it in chunk:
                    ids = [tok.eos_id] + tok.encode(ASK.format(text=it["text"]))
                    if len(ids) > ctx.context:
                        ids = [tok.eos_id] + ids[-(ctx.context - 1) :]
                    prompts.append(ids)
                outs, _ = ops.batched_generate_torch(
                    ctx.model,
                    prompts,
                    max_new=3,
                    context=ctx.context,
                    stop_ids=stops,
                    temperature=0.0,
                    pad_id=tok.eos_id,
                    logit_processor=proc,
                )
                for it, gen in zip(chunk, outs, strict=True):
                    txt = tok.decode(gen)
                    got = next((lv for lv in LEVELS if f"<{lv}>" in txt), None)
                    c_valid.append(float(got is not None))
                    want = it["rating"]
                    if got is None:
                        c_right.append(0.0)
                        c_within.append(0.0)
                    else:
                        c_right.append(float(got == want))
                        c_within.append(float(abs(LEVELS.index(got) - LEVELS.index(want)) <= 1))
            if c_right:
                m["ratings/constrained/right"] = float(np.mean(c_right))
                m["ratings/constrained/within_one"] = float(np.mean(c_within))
                m["ratings/constrained/valid_format"] = float(np.mean(c_valid))
    text = json.dumps({"step": ctx.step, "per_level": per_level, "items": rows}, ensure_ascii=False)
    return EvalResult(metrics=m, artifacts=[{"kind": "ratings_items", "path": "", "sha1": "", "text": text}])
