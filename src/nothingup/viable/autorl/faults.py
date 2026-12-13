"""Faults whose answer is known, so detection can be scored rather than admired.

Two kinds, and they are not interchangeable:

- **Real** faults are the ones this fleet actually had, read from the run's own status line. They are the honest
  test, and they are mostly not curve-visible: an `OutOfMemoryError` leaves one step of metrics behind, a `ValueError`
  leaves none, and a voyage recalled at its milestone leaves a curve that looks healthy up to the recall. Their
  steps are known because the status says so, and their charter rows are the ones a person actually changed
  afterwards.
- **Injected** faults are a controlled substitution on a real, healthy curve: one step's loss at eight times the
  median, the rate doubled mid-schedule, the evaluator flat for four readings. The curve is real, so the noise is
  real, and the step is known to the pipeline, so precision and recall mean something. An injected fault is a
  question about the Perceptor, never a claim about the voyage.

Nothing here reads the store: `inject` takes a stream and returns a copy, which is why the suite runs in a test in
under a second.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from nothingup.kernel.errors import NotFound
from nothingup.viable.autorl.stream import RunStream

# where in the voyage an injected fault is placed: late enough to have a healthy prefix to judge it against
AT = 0.6


@dataclass(frozen=True)
class Fault:
    """One fault, with the signal that should catch it and the charter rows that could answer it."""

    id: str
    run_id: str
    kind: str
    step: int
    source: str  # curve | status | fitout
    rows: tuple[str, ...]
    note: str
    tol: int | None = None  # how far a signal may be from `step` and still answer it


def _at(stream: RunStream, share: float = AT) -> int:
    """A step inside the run's curve, at `share` of the way through it."""
    if not stream.points:
        return 0
    i = max(1, min(len(stream.points) - 2, int(share * len(stream.points))))
    return stream.points[i].step


def _set(stream: RunStream, name: str, pick) -> None:
    """Rewrite one series in place (the caller has already copied the stream)."""
    for p in stream.points:
        if name in p.values:
            p.values[name] = pick(p.step, p.values[name])


# ---------------------------------------------------------------- the injectors
# Each takes a copy of a healthy stream and returns the fault it wrote. A series the run does not carry is left
# alone and the fault says so: a 300k run that never wrote mem_gb cannot be tested for a memory ramp.


def loss_spike(stream: RunStream) -> Fault:
    at = _at(stream)
    hit = False
    for p in stream.points:
        if p.step == at and "loss" in p.values:
            p.values["loss"] *= 8.0
            hit = True
    return Fault(f"inject/loss_spike/{stream.run_id[:8]}", stream.run_id, "loss_spike", at, "curve",
                 ("optim.lr", "optim.grad_clip", "optim.warmup_steps"),
                 "one step's loss at eight times the median" if hit else "the run carries no loss at that step")


def grad_blowup(stream: RunStream) -> Fault:
    at = _at(stream, 0.55)
    hit = False
    for p in stream.points:
        if p.step >= at and "grad_norm" in p.values:
            p.values["grad_norm"] *= 50.0
            at = p.step
            hit = True
            break
    return Fault(f"inject/grad_blowup/{stream.run_id[:8]}", stream.run_id, "grad_blowup", at, "curve",
                 ("optim.grad_clip", "optim.lr"),
                 "the gradient at fifty times its reading" if hit else "the run carries no gradient readings")


def nonfinite(stream: RunStream) -> Fault:
    at = _at(stream)
    for p in stream.points:
        if p.step == at and "loss" in p.values:
            p.values["loss"] = math.inf
    return Fault(f"inject/nonfinite/{stream.run_id[:8]}", stream.run_id, "nonfinite", at, "curve",
                 ("optim.lr", "optim.precision"), "an infinite loss at one step")


def lr_jump(stream: RunStream) -> Fault:
    at = _at(stream)
    for p in stream.points:
        if p.step >= at and "lr" in p.values:
            p.values["lr"] *= 2.0
    return Fault(f"inject/lr_jump/{stream.run_id[:8]}", stream.run_id, "lr_jump", at, "curve",
                 ("optim.schedule", "optim.lr", "optim.min_lr_ratio"),
                 "the rate doubled mid-voyage, as a schedule edit under a running run would")


def stagnation(stream: RunStream) -> Fault:
    at = _at(stream, 0.5)
    frozen = None
    for p in stream.points:
        if p.step >= at and "loss" in p.values:
            if frozen is None:
                frozen = p.values["loss"]
            p.values["loss"] = frozen
    span = max(20, len(stream.points) // 50)  # the Perceptor's own window: a frozen loss is seen 3 windows on
    return Fault(f"inject/stagnation/{stream.run_id[:8]}", stream.run_id, "stagnation", at, "curve",
                 ("optim.lr", "optim.schedule", "optim.min_lr_ratio", "data.passes"),
                 "the loss frozen for the second half of the voyage", tol=int(3 * span))


def throughput_collapse(stream: RunStream) -> Fault:
    at = _at(stream, 0.5)
    for p in stream.points:
        if p.step >= at and "tokens_per_s" in p.values:
            p.values["tokens_per_s"] *= 0.3
    return Fault(f"inject/throughput/{stream.run_id[:8]}", stream.run_id, "throughput_collapse", at, "curve",
                 ("optim.batch_tokens", "model.mixer"), "tokens/s at a third of the run's own rate")


def stall(stream: RunStream) -> Fault:
    at = _at(stream, 0.45)
    hit = 0
    for p in stream.points:
        if p.step >= at and "step_ms" in p.values and hit < 20:
            p.values["step_ms"] *= 4.0
            hit += 1
    return Fault(f"inject/stall/{stream.run_id[:8]}", stream.run_id, "stall", at, "curve",
                 ("optim.batch_tokens", "eval.every_steps"), f"step_ms at four times the median for {hit} steps")


def mem_jump(stream: RunStream) -> Fault:
    at = _at(stream, 0.3)
    prev = None
    for p in stream.points:
        if p.step >= at and "mem_gb" in p.values:
            if prev is None:
                prev = p.values["mem_gb"]
                continue
            p.values["mem_gb"] = prev * 1.8
            at = p.step
            break
    return Fault(f"inject/mem_jump/{stream.run_id[:8]}", stream.run_id, "mem_jump", at, "curve",
                 ("optim.batch_tokens", "model.context"),
                 "one memory reading 80% above the one before it, as a leak or a batch change does")


def eval_plateau(stream: RunStream) -> Fault:
    name = next(iter(stream.evals), None)
    if not name or len(stream.evals[name]) < 6:
        return Fault(f"inject/eval_plateau/{stream.run_id[:8]}", stream.run_id, "plateau", 0, "curve",
                     ("data.passes", "data.recipe"), "the run carries too few readings for a plateau")
    rows = stream.evals[name]
    k = max(1, int(AT * len(rows)))
    flat = rows[k][1]
    stream.evals[name] = [(s, v if i < k else flat + (0.0005 * (i % 2))) for i, (s, v) in enumerate(rows)]
    gap = median([rows[i][0] - rows[i - 1][0] for i in range(1, len(rows))]) or 640
    return Fault(f"inject/eval_plateau/{stream.run_id[:8]}", stream.run_id, "plateau", rows[k][0], "curve",
                 ("data.passes", "data.recipe", "optim.min_lr_ratio", "model.width"),
                 f"no new best on {name} after {len(rows) - k} readings", tol=int(6 * gap))


def eval_regression(stream: RunStream) -> Fault:
    name = next(iter(stream.evals), None)
    if not name or len(stream.evals[name]) < 6:
        return Fault(f"inject/eval_regression/{stream.run_id[:8]}", stream.run_id, "regression", 0, "curve",
                     ("optim.lr", "data.recipe"), "the run carries too few readings for a regression")
    rows = stream.evals[name]
    diffs = [rows[i][1] - rows[i - 1][1] for i in range(1, len(rows))]
    spread = median([abs(d) for d in diffs]) or 0.01
    out = list(rows)
    for i in range(len(out) - 3, len(out)):
        out[i] = (out[i][0], out[i][1] + 6 * spread)
    stream.evals[name] = out
    return Fault(f"inject/eval_regression/{stream.run_id[:8]}", stream.run_id, "regression", rows[-1][0], "curve",
                 ("optim.lr", "data.recipe", "optim.scaffold.weight"),
                 "the last three readings worse than the best by six spreads")


def starved(stream: RunStream) -> Fault:
    at = _at(stream, 0.5)
    frozen = None
    for p in stream.points:
        if p.step >= at and "tokens_seen" in p.values:
            if frozen is None:
                frozen = p.values["tokens_seen"]
            p.values["tokens_seen"] = frozen
    return Fault(f"inject/starved/{stream.run_id[:8]}", stream.run_id, "starved", at, "curve",
                 ("data.recipe", "data.stages", "data.passes"), "tokens_seen frozen: the loader returns nothing")


INJECTIONS = {
    "loss_spike": loss_spike,
    "grad_blowup": grad_blowup,
    "nonfinite": nonfinite,
    "lr_jump": lr_jump,
    "stagnation": stagnation,
    "throughput_collapse": throughput_collapse,
    "stall": stall,
    "mem_jump": mem_jump,
    "eval_plateau": eval_plateau,
    "eval_regression": eval_regression,
    "starved": starved,
}


def inject(stream: RunStream, kind: str) -> tuple[RunStream, Fault]:
    """A copy of a healthy stream carrying one fault, and the fault that says where and what."""
    if kind not in INJECTIONS:
        raise NotFound(f"no injection {kind!r}; the suite has {', '.join(sorted(INJECTIONS))}")
    copy = stream.copy()
    return copy, INJECTIONS[kind](copy)


def suite(streams: list[RunStream]) -> list[tuple[RunStream, Fault]]:
    """Every injection on every healthy stream that can carry it, in a stable order.

    A curve that already shows the fault is skipped for that fault: the substitution has to be the only one of its
    kind or the score is measuring the run, not the Perceptor. (The 300k's own gradient excursions are real: one
    voyage peaks at 60 where its median is 0.7, and injecting a second excursion into it proves nothing.)
    """
    from nothingup.viable.autorl.perceptors import perceive

    out: list[tuple[RunStream, Fault]] = []
    for stream in streams:
        already = {s.kind for s in perceive(stream) if s.source == "curve"}
        for kind in sorted(INJECTIONS):
            if kind in already:
                continue
            mutated, fault = inject(stream, kind)
            if fault.step > 0:  # a series the run does not carry is skipped by its own fault
                out.append((mutated, fault))
    return out


# ---------------------------------------------------------------- the real faults


STATUS_TRUTH = {
    "outofmemory": "oom",
    "overran": "overran",
    "killed": "killed",
    "milestone": "milestone_missed",
    "recalled": "recalled",
    "failed": "failed",
}


def real_faults(streams: list[RunStream]) -> list[Fault]:
    """The status-line faults, one per run, named the way a Perceptor names them.

    A run whose status is `stopped` is a pause, not a fault, and is left out deliberately: counting it would make
    the suite's recall look better for the wrong reason.
    """
    out = []
    for stream in streams:
        status = (stream.status or "").strip()
        low = status.lower()
        if not low or low == "finished" or low.startswith("stopped") or low.startswith("running"):
            continue
        for needle, kind in STATUS_TRUTH.items():
            if needle in low:
                rows = {
                    "oom": ("optim.batch_tokens", "model.context"),
                    "overran": ("optim.batch_tokens", "eval.every_steps", "data.passes"),
                    "killed": ("optim.batch_tokens",),
                    "milestone_missed": ("eval.targets", "optim.lr", "data.recipe"),
                    "recalled": ("eval.targets",),
                    "failed": ("data.recipe", "optim.precision"),
                }[kind]
                out.append(
                    Fault(f"real/{kind}/{stream.run_id[:8]}", stream.run_id, kind, stream.last_step, "status",
                          rows, status)
                )
                break
    return out
