"""Self-Improvement Memory (SIM) for the AutoRL supervisor, after Google's RSI paper (arXiv:2611.18856, 20 Nov 2026).

The paper's finding: a harness optimizer that keeps evolving a harness across changing benchmarks or policy models
repeats past mistakes unless it remembers *why* it made each edit. It groups past edits by the harness problem they
addressed, and stores next to each edit:

- the **rationale** (`why`),
- the **predicted outcome** (`expect`),
- the **observed outcome** — did the seeded arm's reading beat the run it was grown from?,
- the **evaluation context** — the corpus recipe, model preset and eval sets the fault was seen under.

The proposer and the selector both read this before proposing, so a recurring problem reuses the edit that improved
and avoids the one that worsened. The paper reports the optimizer improves 9 of 10 continued runs with this memory,
against 6 of 10 without, and that an Opus-evolved harness that starts below the plain seed harness on Gemini (68.41
against 73.89) recovers when its edits carry their reasons and results.

What this is here, and is not. The supervisor's authority does not change: SIM is a *reading*, like the ledger's
receipts, never a signed charter value. It stores what the store already carries (`fleet.charter_experiments`: the delta,
why, expect, seeded_from) and adds only the two columns the store does not: the observed outcome (read back from the
ledger) and the evaluation context (a fingerprint of the parent run's spec). `act` writes nothing here; `backfill`
reconstructs the memory from the store and the ledger, so the memory is a second reading of records that already
exist, not a second source of truth.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from nothingup.kernel import paths

# a reading must move by more than this to count as a change: the evaluators' own plateau epsilon
EPS = 1e-4

# what an edit's outcome can be
PENDING = "pending"
IMPROVED = "improved"
WORSENED = "worsened"
NO_CHANGE = "no_change"
UNMEASURED = "unmeasured"


@dataclass
class Entry:
    """One intervention, remembered the way the paper stores it.

    `problem` is the harness problem the edit addressed (the Perceptor's `kind`); `edit` is the charter delta; the
    rest is the four columns the paper names. `arm_run` is empty until a voyage of the arm has docked and its reading
    has been folded in.
    """

    problem: str
    size: str
    version: int
    arm: str
    spec: str
    parent_run: str
    metric: str | None = None
    arm_run: str | None = None
    rationale: str = ""
    predicted: str = ""
    edit: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    observed: str = PENDING
    observed_note: str = ""
    observed_at: str = ""


# ---------------------------------------------------------------- the context


def context_of(spec: dict | None) -> dict:
    """A fingerprint of the environment the fault was seen under: the corpus, the hull and the reading.

    This is the paper's "evaluation context": enough to know whether a problem has recurred under the same model and
    benchmark, or a changed one. It is read from the rendered spec, so it is what the run *is*, not what someone
    hoped it would be.
    """
    spec = spec or {}
    data = spec.get("data") or {}
    stages = data.get("stages") or []
    model = spec.get("model") or {}
    tok = spec.get("tokeniser") or {}
    ev = spec.get("eval") or {}
    recipe = data.get("recipe") or (stages[0].get("recipe") if stages else None)
    return {
        "recipe": recipe,
        "model_preset": model.get("preset"),
        "layers": model.get("layers"),
        "width": model.get("width"),
        "eval_sets": list(ev.get("sets") or []),
        "tokeniser_train_on": tok.get("train_on"),
        "vocab": tok.get("vocab"),
    }


def same_context(a: dict, b: dict) -> bool:
    """Two contexts are the same environment when the recipe, hull and reading all match.

    `eval_sets` and the recipe are the benchmark; the preset/shape is the policy model. The paper's point is exactly
    this: an edit that helped under one of these may not under another, and the memory must say which one it was.
    """
    for key in ("recipe", "model_preset", "layers", "width", "eval_sets", "tokeniser_train_on"):
        if a.get(key) != b.get(key):
            return False
    return True


# ---------------------------------------------------------------- the reading


def _best(stream, metric: str | None) -> float | None:
    """The best (lowest) reading on a metric: a loss or a bpb is lower-better, so this is the voyage's best."""
    if not metric:
        return None
    if metric.startswith("eval/") and metric.endswith("/bpb_mean"):
        rows = stream.evals.get(metric[len("eval/") : -len("/bpb_mean")]) or []
        vals = [v for _, v in rows]
    else:
        vals = stream.values(metric)
    return min(vals) if vals else None


def _metric_for(parent, arm, metric: str | None) -> str | None:
    """The series to read the outcome on: the signal's own metric when both runs carry it, else a shared eval set,
    else a shared loss. The parent and the arm read the same shelves, so a shared series is a fair before-and-after.
    """
    if metric:
        key = metric[len("eval/") : -len("/bpb_mean")] if metric.startswith("eval/") else metric
        if (key in parent.evals and key in arm.evals) or (parent.series(metric) and arm.series(metric)):
            return metric
    for name in parent.evals:
        if name in arm.evals:
            return f"eval/{name}/bpb_mean"
    if parent.series("loss") and arm.series("loss"):
        return "loss"
    return None


def outcome(before: float | None, after: float | None) -> str:
    """Did the edit help, hurt, or change nothing? Unmeasurable when either reading is missing."""
    if before is None or after is None:
        return UNMEASURED
    if after < before - EPS:
        return IMPROVED
    if after > before + EPS:
        return WORSENED
    return NO_CHANGE


# ---------------------------------------------------------------- the store


def _path() -> Path:
    return paths.data_dir() / "autorl" / "sim.json"


def load() -> list[Entry]:
    p = _path()
    if not p.exists():
        return []
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return []
    out: list[Entry] = []
    for r in rows:
        try:
            out.append(Entry(**r))
        except TypeError:
            continue
    return out


def save(entries: list[Entry]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(e) for e in entries], indent=1) + "\n", encoding="utf-8")


def record(**fields) -> Entry:
    """Append one remembered edit and return it. Unknown fields are dropped, so a caller may pass a Proposal's
    fields liberally."""
    known = {f for f in Entry.__dataclass_fields__}
    entry = Entry(**{k: v for k, v in fields.items() if k in known})
    entries = load()
    entries.insert(0, entry)
    save(entries)
    return entry


def recall(problem: str | None = None, size: str | None = None) -> list[Entry]:
    """The remembered edits, newest first, filtered to a problem and a size."""
    out = [e for e in load() if (problem is None or e.problem == problem) and (size is None or e.size == size)]
    return sorted(out, key=lambda e: e.observed_at, reverse=True)


def advise(signal, *, size: str | None = None, context: dict | None = None) -> list[str]:
    """What the proposer should know before proposing: has this problem been edited for before, and how did it go?

    Read-only. It names the edit that improved (reuse) and the one that worsened (avoid) under the same environment
    when the memory has one, so a person — or a future selector — sees the reason and the result next to the code,
    exactly as the paper asks.
    """
    entries = recall(problem=signal.kind, size=size)
    if not entries:
        return []
    same = [e for e in entries if context is None or same_context(e.context, context)]
    improved = [e for e in entries if e.observed == IMPROVED]
    worsened = [e for e in entries if e.observed == WORSENED]
    pending = sum(e.observed == PENDING for e in entries)
    unmeasured = sum(e.observed == UNMEASURED for e in entries)
    out = [
        f"SIM remembers {len(entries)} prior edit(s) on {signal.kind}: "
        f"{len(improved)} improved, {len(worsened)} worsened, {unmeasured} unmeasured, {pending} pending"
    ]
    if same:
        out.append(f"  same environment ({len(same)} of {len(entries)}): the recipe, hull and reading match this run's")
    for e in improved[:2]:
        delta = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(e.edit.items()) if k != "seeded_from")
        out.append(f"  reuse {e.arm}: {delta} · {e.observed_note}")
    for e in worsened[:2]:
        delta = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(e.edit.items()) if k != "seeded_from")
        out.append(f"  avoid {e.arm}: {delta} · {e.observed_note}")
    return out


def summary(entries: list[Entry]) -> str:
    """A human reading of the memory: one line an edit, with its reason, prediction and result together."""
    if not entries:
        return "SIM is empty: no intervention has been remembered yet (run `thorp autorl sim --backfill`)"
    lines = [f"SIM · {len(entries)} edit(s) remembered"]
    for e in entries:
        delta = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(e.edit.items()) if k != "seeded_from")
        lines.append(f"  {e.arm:28} {e.observed:11} on {e.problem} · {delta}")
        if e.observed_note:
            lines.append(f"    result: {e.observed_note}")
        lines.append(f"    why: {e.rationale[:120]}")
        lines.append(f"    expect: {e.predicted[:120]}")
    return "\n".join(lines)


# ---------------------------------------------------------------- the backfill


def _problem_of(row: dict, arm: str) -> str:
    """The harness problem an intervention addressed, from its `why`; the arm's key is the fallback.

    `why` is "an AutoRL intervention on a {kind} signal: …", and the key is `autorl-{kind}` (suffixed `-vN` when a
    prior one held the name), so either names the kind.
    """
    m = re.search(r"on a (\S+) signal", row.get("why") or "")
    if m:
        return m.group(1)
    rest = re.sub(r"^autorl-", "", arm)
    return re.sub(r"-v\d+$", "", rest)  # the _free_key suffix when a prior arm holds the name


def _observe(e: Entry, reader) -> None:
    """Fold one edit's observed outcome in: read the parent and the arm from the ledger, and compare their best
    reading on the series the edit was about. A missing run or reading leaves it pending or unmeasured, honestly.
    """
    from nothingup.viable.autorl import stream as AStream

    try:
        parent = AStream.from_ledger(e.parent_run, reader=reader)
    except LookupError:
        return  # the parent is not on this ledger: nothing to read against
    if not e.context:
        e.context = context_of(parent.spec)
    if not e.arm_run:
        rows = reader.query(
            "select run_id from runs where name = :name or name like :pat order by started desc limit 1",
            {"name": e.spec, "pat": e.spec + "-s%"},
        )
        if not rows:
            e.observed = PENDING
            return
        e.arm_run = str(rows[0]["run_id"])
    try:
        arm = AStream.from_ledger(e.arm_run, reader=reader)
    except LookupError:
        e.observed = PENDING
        return
    metric = _metric_for(parent, arm, e.metric)
    before, after = _best(parent, metric), _best(arm, metric)
    e.observed = outcome(before, after)
    if before is not None and after is not None:
        e.observed_note = f"{metric}: {before:.4f} -> {after:.4f}"
    else:
        e.observed_note = f"{metric or 'no shared reading'}: unmeasurable"


def backfill(size: str, reader=None) -> dict:
    """Reconstruct the memory from the store and the ledger, and fold every observable outcome in.

    The store rows (`fleet.charter_experiments`, via `supervisor.interventions`) are the source of truth for the delta, why,
    expect and seeded_from; this adds the observed outcome and the context by reading the two runs back. Entries the
    memory already holds are kept and re-observed; new ones are added. Returns what it found and added.
    """
    from nothingup.viable import ledger
    from nothingup.viable.autorl import supervisor

    r = reader or ledger.reader()
    rows = supervisor.interventions(size)
    entries = load()
    by_arm = {e.arm: e for e in entries}
    added = 0
    for row in rows:
        delta = row.get("delta") or {}
        seeded = delta.get("seeded_from") or {}
        arm = row.get("key") or ""
        if arm in by_arm:
            e = by_arm[arm]
        else:
            e = Entry(
                problem=_problem_of(row, arm),
                size=size,
                version=int(row.get("version") or 0),
                arm=arm,
                spec=row.get("spec") or "",
                parent_run=str(seeded.get("run") or ""),
                rationale=row.get("why") or "",
                predicted=row.get("expect") or "",
                edit={k: v for k, v in delta.items() if k != "seeded_from"},
            )
            entries.append(e)
            by_arm[arm] = e
            added += 1
        _observe(e, r)
    save(entries)
    return {"size": size, "entries": len(entries), "added": added}
