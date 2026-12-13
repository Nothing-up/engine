"""T0: replay the voyages we already have, and score the Perceptors against faults whose answer is known.

The paper reports detection as case studies. This does it as a measurement: take healthy 300k voyages that someone
else sailed, inject one known fault into a copy of a real curve, read both through the same Perceptors, and count.

Three numbers matter, and they are kept apart because they mean different things:

- **recall** — of the faults that were there, how many were named at the right step with the right kind;
- **precision on the injected set** — of the signals raised where a fault was present, how many answered it rather
  than something else in the same curve;
- **the clean false-alarm rate** — signals raised on the untouched voyages. This is the number that decides whether a
  supervisor can be left alone: an alarm rate of one per voyage is unaffordable, because an intervention costs a run.

The status set is reported separately and honestly. The fleet's real failures are mostly not curve-visible: an
`OutOfMemoryError` leaves one step of metrics, a `ValueError` leaves none. So status truth is matched against the
status reading, and the gap between the two sets is the finding T0 exists to produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from nothingup.viable.autorl import faults as F
from nothingup.viable.autorl.perceptors import Signal, perceive
from nothingup.viable.autorl.stream import RunStream, failed_runs, finished_runs, from_ledger

# a signal answers a fault when it is this close to the injected step (or a share of the run, if that is larger)
TOLERANCE_STEPS = 50
TOLERANCE_SHARE = 0.05


@dataclass
class Report:
    """What the replay found, and how it scored."""

    size: str
    streams: list[RunStream] = field(default_factory=list)
    faulty: list[RunStream] = field(default_factory=list)  # the real failures, read for their status line
    faulty_warnings: list[Signal] = field(default_factory=list)  # curve signals on a run that went on to fail
    injections: list[tuple[RunStream, F.Fault]] = field(default_factory=list)
    injected_signals: list[Signal] = field(default_factory=list)
    attributed: list[Signal] = field(default_factory=list)  # injected signals the untouched curve did not raise
    clean_signals: list[Signal] = field(default_factory=list)
    status_signals: list[Signal] = field(default_factory=list)
    truths: list[F.Fault] = field(default_factory=list)
    matched: list[tuple[Signal, F.Fault]] = field(default_factory=list)
    missed: list[F.Fault] = field(default_factory=list)
    extra: list[Signal] = field(default_factory=list)

    # -- the numbers ---------------------------------------------------------

    def _truths(self, source: str) -> list[F.Fault]:
        return [t for t in self.truths if t.source == source]

    def recall(self, source: str = "curve") -> float:
        truths = self._truths(source)
        hits = [t for t in truths if any(m[1] is t for m in self.matched)]
        return len(hits) / len(truths) if truths else 0.0

    def precision(self, source: str = "curve") -> float:
        pool = self.attributed if source == "curve" else self.status_signals
        good = [s for s in pool if any(m[0] is s for m in self.matched)]
        return len(good) / len(pool) if pool else 0.0

    def f1(self, source: str = "curve") -> float:
        p, r = self.precision(source), self.recall(source)
        return 2 * p * r / (p + r) if p + r else 0.0

    def false_alarms_per_voyage(self) -> float:
        return len(self.clean_signals) / len(self.streams) if self.streams else 0.0

    def lag(self) -> float:
        """How many steps after the fault the signal arrived, on average."""
        lags = [s.step - t.step for s, t in self.matched if t.source == "curve"]
        return mean(lags) if lags else 0.0

    # -- the reading ---------------------------------------------------------

    def summary(self) -> str:
        steps = sum(s.last_step for s in self.streams) or 1
        lines = [f"AutoRL replay · {self.size} · {len(self.streams)} healthy voyages, {len(self.faulty)} failed, "
                 f"{len(self.injections)} injections, {len(self.truths)} faults"]
        lines.append(
            f"  the curve          recall {self.recall('curve'):5.0%} ({len(self._truths('curve')) - len([t for t in self.missed if t.source == 'curve'])}"
            f"/{len(self._truths('curve'))})   precision {self.precision('curve'):5.0%}   f1 {self.f1('curve'):.2f}"
        )
        lines.append(
            f"  the status line    recall {self.recall('status'):5.0%} ({len(self._truths('status')) - len([t for t in self.missed if t.source == 'status'])}"
            f"/{len(self._truths('status'))})   precision {self.precision('status'):5.0%}"
        )
        lines.append(
            f"  clean voyages      {len(self.clean_signals)} signal(s) on {len(self.streams)} untouched voyages = "
            f"{self.false_alarms_per_voyage():.2f} per voyage, {10000 * len(self.clean_signals) / steps:.2f} per 10k steps"
        )
        if self.faulty:
            lines.append(
                f"  before the end     {len(self.faulty_warnings)} curve signal(s) on the {len(self.faulty)} runs that "
                f"failed: the status line is a post-mortem, and this is what a curve could have said earlier"
            )
        if self.matched:
            lines.append(f"  detection lag      {self.lag():.0f} steps after the fault")
        by_kind: dict[str, list[str]] = {}
        for t in self.truths:
            by_kind.setdefault(t.kind, []).append("hit" if any(m[1] is t for m in self.matched) else "MISS")
        for kind in sorted(by_kind):
            seen = by_kind[kind]
            lines.append(f"  {kind:20} {seen.count('hit')}/{len(seen)}")
        if self.clean_signals:
            by_kind: dict[str, int] = {}
            for s in self.clean_signals:
                by_kind[f"{s.perceptor}/{s.kind}"] = by_kind.get(f"{s.perceptor}/{s.kind}", 0) + 1
            lines.append("  clean signals by kind: " + ", ".join(f"{k} {n}" for k, n in sorted(by_kind.items())))
        if self.missed:
            lines.append("  missed:")
            for t in self.missed[:12]:
                lines.append(f"    {t.kind:20} {t.run_id[:8]} step {t.step:>6} [{t.source}] · {t.note[:80]}")
        if self.extra:
            lines.append(f"  {len(self.extra)} signal(s) where a fault was present but answered another one:")
            for s in self.extra[:8]:
                lines.append(f"    {s.line()}")
        return "\n".join(lines)


def _tol(truth: F.Fault, run_steps: int) -> int:
    """How far a signal may be from the fault: the fault's own tolerance where a cadence sets it, else a share of
    the run (not of the fault's position: a fault at step 400 of a 16,000-step voyage is still judged against the
    whole run, because a rule needs a window to see anything)."""
    if truth.tol is not None:
        return truth.tol
    return max(TOLERANCE_STEPS, int(TOLERANCE_SHARE * max(1, run_steps)))


def replay(
    *,
    size: str = "300k",
    limit: int = 8,
    run_ids: list[str] | None = None,
    inject_all: bool = True,
    status_limit: int = 8,
    reader=None,
) -> Report:
    """Read the fleet's healthy voyages, inject the suite into copies, and score the Perceptors.

    `run_ids` replays exactly those; otherwise the newest `limit` finished voyages of the size are read. Nothing is
    written anywhere and no voyage is touched: this is a reading of the ledger.
    """
    ids = run_ids or finished_runs(size, limit=limit, reader=reader)
    if not ids:
        raise LookupError(f"no finished {size} voyages with a curve in the ledger")
    streams = [from_ledger(rid, reader=reader) for rid in ids]
    report = Report(size=size, streams=streams)
    report.faulty = [from_ledger(rid, reader=reader) for rid in failed_runs(None, limit=status_limit, reader=reader)]

    # the untouched voyages: a curve signal here is a false alarm, a status signal is the fleet's real failure
    for stream in streams:
        for signal in perceive(stream):
            (report.status_signals if signal.source == "status" else report.clean_signals).append(signal)

    # the injected faults, read on copies so the healthy curves stay untouched
    if inject_all:
        report.injections = F.suite(streams)
        for mutated, _ in report.injections:
            report.injected_signals.extend(s for s in perceive(mutated) if s.source == "curve")
        report.truths.extend(f for _, f in report.injections)

    # the real failures: their status is truth, and the status reading is the only stream that carries it
    for stream in report.faulty:
        for signal in perceive(stream):
            if signal.source == "status":
                report.status_signals.append(signal)
            else:
                report.faulty_warnings.append(signal)
    report.truths.extend(F.real_faults(report.faulty))

    steps_of = {s.run_id: s.last_step for s in streams}
    # a signal the untouched curve also raised at the same step is the run's own, not the injection's
    own = {(s.kind, s.run_id, s.step) for s in report.clean_signals}
    report.attributed = [s for s in report.injected_signals if (s.kind, s.run_id, s.step) not in own]
    used: dict[int, set[int]] = {}  # per pool: indexes are not comparable across the two
    for truth in report.truths:
        pool = report.attributed if truth.source == "curve" else report.status_signals
        taken = used.setdefault(id(pool), set())
        best = None
        for i, signal in enumerate(pool):
            if i in taken or signal.run_id != truth.run_id or signal.kind != truth.kind:
                continue
            if abs(signal.step - truth.step) > _tol(truth, steps_of.get(truth.run_id, truth.step)):
                continue
            best = (i, signal)
            break
        if best is None:
            report.missed.append(truth)
        else:
            taken.add(best[0])
            report.matched.append((best[1], truth))
    report.extra = [s for i, s in enumerate(report.attributed) if i not in used.get(id(report.attributed), set())]
    return report
