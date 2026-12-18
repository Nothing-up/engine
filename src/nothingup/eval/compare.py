"""Two runs side by side on the canonical suite, item by item (27 November, the suite audit).

    thorp compare <run A> <run B> [--step N | --steps A,B] [--json]

For each headline reading, the items both runs read are paired and B less A is reported with a 90% bootstrap band
(thorp/eval_stats.paired). The verdict is **separated** only when the band leaves out zero and the difference is more
than twice the seed floor (`hull_eval.SEED_FLOOR`: how far two seeds of one recipe sit apart on that reading); else
**inside noise**. A reading with no seed floor yet is judged on its band alone and says so.

A row is refused, not compared, when the two readings are of different evaluator versions (`eval/version/<name>`, from
27 November; two unstamped readings are compared and flagged) or when one is a pilot and the other is not.

By default each run's latest reading of each source is used; `--step` names one step for both, `--steps` one each.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from nothingup.eval import eval_stats
from nothingup.kernel import protocols as _protocols

MIN_ITEMS = 10  # fewer items read by both and the band means nothing


class Source(Protocol):
    def eval_rows(self, run_id: str, step: int | None, prefix: str) -> tuple[int | None, list[dict]]: ...
    def artifact(self, run_id: str, kind: str, step: int | None) -> tuple[int | None, Any]: ...
    def metric(self, run_id: str, name: str, step: int) -> float | None: ...


@dataclass
class Headline:
    name: str  # what the row is called
    evaluator: str  # whose version is checked
    lower_better: bool
    items: Callable[[Source, str, int | None], tuple[int | None, dict]]  # -> (step read, key -> value or (num, den))
    pilot: str | None = None  # the metric that marks a pilot reading


def _bits(r: dict) -> tuple[float, float]:
    return float(r["ce_nats"]) * float(r["tokens"]) / math.log(2), float(r["bytes"])


def _evals(prefix: str):
    def load(src: Source, run: str, step: int | None):
        at, rows = src.eval_rows(run, step, prefix)
        out = {}
        for r in rows:
            if r.get("set") != prefix and not (prefix.endswith("*") and str(r.get("set", "")).startswith(prefix[:-1])):
                continue
            out[f"{r['set']}:{r['book_id']}"] = _bits(r)
        return at, out

    return load


def _art(kind: str, rows_of: Callable[[Any], list], key: Callable[[dict], str], value: Callable[[dict], float | None]):
    def load(src: Source, run: str, step: int | None):
        at, payload = src.artifact(run, kind, step)
        out = {}
        for r in rows_of(payload) if payload is not None else []:
            v = value(r)
            if v is not None:
                out[key(r)] = float(v)
        return at, out

    return load


def _arc(config: str):
    return _art("arc_ai2_questions", lambda p: [r for r in p if r.get("config") == config],
                lambda r: r["id"], lambda r: float(bool(r["correct"])) if r.get("read", True) else None)  # fmt: skip


HEADLINES: list[Headline] = [
    Headline("held-out bpb · hole-cards-unseen", "ce_bpb", True, _evals("hole-cards-unseen")),
    Headline("held-out bpb · hole-cards-au", "ce_bpb", True, _evals("hole-cards-au")),
    *[Headline(f"task bpb · {fam}", "task_bpb", True, _evals(f"task-{fam}")) for fam in ("tools", "bfcl", "reasoning", "ratings")],
    Headline("needle gain (bpb)", "niah_bpb", False,
             _art("niah_items", lambda p: p.get("rows", []), lambda r: r["key"], lambda r: r.get("gain"))),
    Headline("ratings right", "ratings", False,
             _art("ratings_items", lambda p: p.get("items", []), lambda r: r["key"],
                  lambda r: float(r["want"] == r["got"]))),
    Headline("ARC-Easy", "arc_ai2", False, _arc("easy"), pilot="arc_easy/pilot"),
    Headline("ARC-Challenge", "arc_ai2", False, _arc("challenge"), pilot="arc_challenge/pilot"),
    Headline("when2call", "when2call", False,
             _art("when2call_questions", lambda p: p, lambda r: r["id"],
                  lambda r: float(r.get("bet_acc_norm") == r.get("gold")) if r.get("read", True) else None),
             pilot="when2call/pilot"),
    Headline("question gain (bpb)", "question_gain", False,
             _art("question_gain", lambda p: p.get("rows", []), lambda r: str(r["key"]),
                  lambda r: r["other"] - r["own"])),
    Headline("BFCL single-turn", "bfcl", False,
             _art("bfcl", lambda p: p.get("items", []), lambda r: f"{r['split']}:{r['id']}",
                  lambda r: float(bool(r["right"])) if "right" in r else None), pilot="bfcl/pilot"),
    Headline("au_talk pass", "au_talk", False,
             _art("au_talk", lambda p: p.get("turns", []), lambda r: f"{r['key']}:{r['turn']}",
                  lambda r: float(bool(r["pass"])))),
]


def seed_floor(name: str) -> tuple[float | None, str]:
    from nothingup.eval import hull_eval

    got = hull_eval.SEED_FLOOR.get(name)
    return (got["gap"], got["from"]) if got else (None, "")


def lang_items(src: Source, run: str, step: int | None) -> dict[str, tuple[int | None, dict[str, tuple[float, float]]]]:
    """Each held-out deck as `(step read, {book_id: (bits, bytes)})`, for the scorecard's language pass gate."""
    from nothingup.eval import hull_eval

    out: dict[str, tuple[int | None, dict[str, tuple[float, float]]]] = {}
    for prefix in hull_eval.LANG_SEP_DECKS:
        at, rows = src.eval_rows(run, step, prefix)
        got = {str(r["book_id"]): _bits(r) for r in rows if r.get("set") == prefix and r.get("book_id")}
        if got:
            out[prefix] = (step if step is not None else at, got)
    return out


def lang_separation(
    src: Source, a: str, b: str, steps: tuple[int | None, int | None] = (None, None)
) -> dict[str, Any] | None:
    """The scorecard's slot-1 pass gate (1 December): the weighted 70/30 language composite — hole-cards-unseen and
    hole-cards-au, paired item by item, B less A — with a joint bootstrap band over the two decks.

    The verdict is **separated** only when the band leaves out zero and the composite gap is more than twice the
    weighted seed floor (2 × (0.70·floor_unseen + 0.30·floor_au) ≈ 0.0056 BPB); else **inside noise**. Returns None
    when neither deck was read by both runs; the deck breakdown is in `decks`."""
    from nothingup.eval import hull_eval

    items_a = lang_items(src, a, steps[0])
    items_b = lang_items(src, b, steps[1])
    parts: list[tuple[str, float, int | None, int | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for prefix, w in zip(hull_eval.LANG_SEP_DECKS, hull_eval.LANG_SEP_WEIGHTS, strict=True):
        ea, eb = items_a.get(prefix), items_b.get(prefix)
        if not ea or not eb:
            continue
        at_a, ia = ea
        at_b, ib = eb
        keys = sorted(set(ia) & set(ib))
        if not keys:
            continue
        an = np.asarray([ia[k][0] for k in keys], dtype=np.float64)
        ad = np.asarray([ia[k][1] for k in keys], dtype=np.float64)
        bn = np.asarray([ib[k][0] for k in keys], dtype=np.float64)
        bd = np.asarray([ib[k][1] for k in keys], dtype=np.float64)
        parts.append((prefix, w, at_a, at_b, an, ad, bn, bd))
    if not parts:
        return None

    def _stat(ix, an, ad, bn, bd):
        return bn[ix].sum(-1) / np.maximum(bd[ix].sum(-1), 1e-12) - an[ix].sum(-1) / np.maximum(ad[ix].sum(-1), 1e-12)

    decks: dict[str, dict] = {}
    diff = 0.0
    boot_sum = np.zeros(eval_stats.DRAWS)
    stamped: list[tuple[float | None, float | None]] = []
    for prefix, w, at_a, at_b, an, ad, bn, bd in parts:
        n = int(an.size)
        full = np.arange(n)
        deck_diff = float(_stat(full, an, ad, bn, bd))
        if n == 1:
            deck_se = 0.0
            deck_lo = deck_hi = deck_diff
        else:
            ix = eval_stats._draws(n, eval_stats.DRAWS, eval_stats.SEED)
            boot = _stat(ix, an, ad, bn, bd)
            deck_se = float(boot.std(ddof=1))
            lo_q, hi_q = np.quantile(boot, [
                (1 - math.erf(eval_stats.Z90 / math.sqrt(2))) / 2,
                (1 + math.erf(eval_stats.Z90 / math.sqrt(2))) / 2,
            ])
            deck_lo, deck_hi = float(lo_q), float(hi_q)
            boot_sum += w * boot
        diff += w * deck_diff
        va = src.metric(a, "eval/version/ce_bpb", at_a) if at_a is not None else None
        vb = src.metric(b, "eval/version/ce_bpb", at_b) if at_b is not None else None
        stamped.append((va, vb))
        decks[prefix] = {"n": n, "diff": round(deck_diff, 5), "lo": round(deck_lo, 5), "hi": round(deck_hi, 5),
                         "se": round(deck_se, 5), "steps": [at_a, at_b]}  # fmt: skip

    n_total = sum(d["n"] for d in decks.values())
    se = float(boot_sum.std(ddof=1)) if n_total > 1 else 0.0
    lo, hi = float(boot_sum.min()), float(boot_sum.max())
    if n_total > 1:
        lo, hi = np.quantile(boot_sum, [
            (1 - math.erf(eval_stats.Z90 / math.sqrt(2))) / 2,
            (1 + math.erf(eval_stats.Z90 / math.sqrt(2))) / 2,
        ])
        lo, hi = float(lo), float(hi)

    # The same version gate as `compare`: a mixed-version pair is refused, not judged (each deck at its own step).
    row: dict[str, Any] = {"a": a, "b": b, "decks": decks,
                           "diff": round(diff, 5), "lo": round(lo, 5), "hi": round(hi, 5),
                           "se": round(se, 5), "n": n_total}  # fmt: skip
    if any(va != vb for va, vb in stamped):
        va, vb = next((va, vb) for va, vb in stamped if va != vb)
        row["verdict"] = f"refused: ce_bpb versions differ ({va} vs {vb})"
        row["separated"] = False
        return row
    if any(d["n"] < MIN_ITEMS for d in decks.values()):
        row["verdict"] = f"too few items read by both ({n_total}) for a verdict"
        row["separated"] = False
        return row
    floor = sum(
        w * float(hull_eval.SEED_FLOOR[f"held-out bpb · {prefix}"]["gap"])
        for prefix, w, *_ in parts
    )
    min_sep = 2.0 * floor
    row["min_sep"] = round(min_sep, 5)
    clear = lo > 0 or hi < 0
    separated = clear and abs(diff) > min_sep
    better = diff > 0  # b worse on language when the composite is larger there (lower is better)
    row["separated"] = bool(separated)
    row["verdict"] = (
        (f"separated: {b} {'worse' if better else 'better'}" if separated else "inside noise")
        + f"; weighted seed floor {min_sep:.5g} ({', '.join(decks)})"
    )
    if any(x is None for pair in stamped for x in pair):
        row["verdict"] += "; unstamped readings"
    return row


def compare(src: Source, a: str, b: str, steps: tuple[int | None, int | None] = (None, None)) -> list[dict]:
    out = []
    for h in HEADLINES:
        at_a, ia = h.items(src, a, steps[0])
        at_b, ib = h.items(src, b, steps[1])
        row: dict[str, Any] = {"reading": h.name, "steps": [at_a, at_b], "lower_better": h.lower_better}
        if not ia or not ib:
            row["verdict"] = "not read by both"
            out.append(row)
            continue
        va = src.metric(a, f"eval/version/{h.evaluator}", at_a)
        vb = src.metric(b, f"eval/version/{h.evaluator}", at_b)
        row["versions"] = [va, vb]
        if va != vb:
            row["verdict"] = f"refused: {h.evaluator} versions differ ({va} vs {vb})"
            out.append(row)
            continue
        if h.pilot and src.metric(a, h.pilot, at_a) != src.metric(b, h.pilot, at_b):
            row["verdict"] = "refused: a pilot reading beside a full one"
            out.append(row)
            continue
        p = eval_stats.paired(ia, ib)
        row.update({k: p[k] for k in ("n", "a", "b", "diff", "lo", "hi") if k in p})
        if p["n"] < MIN_ITEMS:
            row["verdict"] = f"too few items read by both ({p['n']}) for a verdict"
            out.append(row)
            continue
        floor, source = seed_floor(h.name)
        row["seed_floor"] = floor
        clear = p["lo"] > 0 or p["hi"] < 0
        if floor is None:
            sep = clear
            note = "no seed floor yet"
        else:
            sep = clear and abs(p["diff"]) > 2 * floor
            note = f"seed floor {floor:.4g} ({source})"
        better = (p["diff"] < 0) == h.lower_better
        row["verdict"] = (f"separated: B {'better' if better else 'worse'}" if sep else "inside noise") + f"; {note}"
        if va is None:
            row["verdict"] += "; unstamped readings"
        out.append(row)
    return out


def table(rows: list[dict], a: str, b: str) -> str:
    lines = [f"A = {a}", f"B = {b}", "",
             f"{'reading':34} {'steps':>15} {'n':>5} {'A':>9} {'B':>9} {'B-A':>9} {'90% band':>21}  verdict"]  # fmt: skip
    for r in rows:
        steps = "/".join("-" if s is None else str(s) for s in r["steps"])
        if "diff" in r:
            band = f"[{r['lo']:+.4f}, {r['hi']:+.4f}]"
            lines.append(f"{r['reading']:34} {steps:>15} {r['n']:>5} {r['a']:>9.4f} {r['b']:>9.4f} {r['diff']:>+9.4f} "
                         f"{band:>21}  {r['verdict']}")  # fmt: skip
        else:
            lines.append(f"{r['reading']:34} {steps:>15} {'':>5} {'':>9} {'':>9} {'':>9} {'':>21}  {r['verdict']}")
    return "\n".join(lines)


class StoreSource:
    """The Postgres store (fleet.evals, fleet.run_artifacts, fleet.metrics)."""

    def eval_rows(self, run_id, step, prefix):
        from sqlalchemy import func, select

        store = _protocols.get_hook("store_mod")()
        Eval = _protocols.get_hook("ledger_store_mod")().Eval

        with store.session() as s:
            if step is None:
                step = s.scalar(select(func.max(Eval.step)).where(Eval.run_id == run_id, Eval.eval_set == prefix))
                if step is None:
                    return None, []
            rows = s.scalars(select(Eval).where(Eval.run_id == run_id, Eval.step == step, Eval.eval_set == prefix)
                             .order_by(Eval.id))  # fmt: skip
            got = {}
            for r in rows:  # a doubled row (before 27 November) reads once: the latest
                got[(r.eval_set, r.book_id)] = {"set": r.eval_set, "book_id": r.book_id, "ce_nats": r.ce_nats,
                                                "tokens": r.tokens, "bytes": r.bytes}  # fmt: skip
            return step, list(got.values())

    def artifact(self, run_id, kind, step):
        from sqlalchemy import select

        store = _protocols.get_hook("store_mod")()
        Artifact = _protocols.get_hook("ledger_store_mod")().Artifact

        q = select(Artifact.step).where(Artifact.run_id == run_id, Artifact.kind == kind)
        with store.session() as s:
            if step is None:
                step = s.scalar(q.order_by(Artifact.step.desc()).limit(1))
                if step is None:
                    return None, None
            texts = s.scalars(select(Artifact.text).where(Artifact.run_id == run_id, Artifact.kind == kind,
                                                          Artifact.step == step).order_by(Artifact.id)).all()  # fmt: skip
        payloads = []
        for t in texts:
            try:
                payloads.append(json.loads(t))
            except (TypeError, ValueError):
                continue
        if not payloads:
            return step, None
        if all(isinstance(p, list) for p in payloads):
            # one artifact a part (arc_ai2 writes one a split): read together; a re-read's copy of the same part is
            # left to the latest, since its rows carry the same keys and the later wins in `paired`'s mapping
            return step, [r for p in payloads for r in p]
        return step, payloads[-1]

    def metric(self, run_id, name, step):
        from sqlalchemy import select

        store = _protocols.get_hook("store_mod")()
        Metric = _protocols.get_hook("ledger_store_mod")().Metric

        if step is None:
            return None
        with store.session() as s:
            return s.scalar(select(Metric.value).where(Metric.run_id == run_id, Metric.step == step, Metric.name == name)
                            .order_by(Metric.id.desc()).limit(1))  # fmt: skip


def main(a) -> int:
    ledger_store = _protocols.get_hook("ledger_store_mod")()

    runs = []
    for arg in (a.a, a.b):
        r = ledger_store.find_run(arg)
        if not r:
            print(f"no run {arg!r}")
            return 2
        runs.append(r)
    if a.steps:
        sa, sb = (int(x) for x in a.steps.split(","))
        steps = (sa, sb)
    else:
        steps = (a.step, a.step)
    rows = compare(StoreSource(), runs[0]["run_id"], runs[1]["run_id"], steps)
    names = [r.get("name") or r["run_id"][:12] for r in runs]
    print(json.dumps(rows, indent=1) if a.json else table(rows, names[0], names[1]))
    return 0
