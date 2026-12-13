"""Four Perceptors, after AutoRL's: what the curve says is going wrong, and what to ask.

Each reads one view of a voyage and returns `Signal`s, never a fix. A Signal names the run, the step and the window
its evidence came from, the statistic and the threshold, the question a Proposer should answer, and the charter
parameters that could answer it. That last field is the difference from the paper's design: their Proposer writes a
patch, ours can only name a value of the charter, so the signal has to hand over the rows it bears on.

Two rules shaped every check here, and both came from reading real 300k curves rather than from the paper:

- **fire at the onset, not at the end.** A rule that compares the first third of a voyage with the last can only
  speak when the voyage is over, which is useless to a supervisor and scores as a miss against a fault that began
  half a run earlier. Every check below therefore scans forward over a trailing window and reports the first step
  at which the evidence is sufficient.
- **a false alarm costs a run.** Memory on this fleet climbs 80% over a healthy voyage as the allocator warms up, so
  "memory grew" is not a fault and a graded ramp is not a signal. What is a fault is a *jump*: one reading 40%
  above the one before it. The same discipline is applied to the plateau, which must be material (the best has
  stopped moving, not merely failed to improve by a ten-thousandth) and fires once per flat stretch.

The rules are still deliberately few. The paper's four views are kept: training, data, evaluation and efficiency,
with the run's own status line read as a runtime receipt, because on this fleet the failures that actually happened
(OOM at step 1, a recall at a milestone) leave no curve to read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from nothingup.viable.autorl.stream import RunStream

# how many trailing points a spike is measured against, and how many robust sigmas make it one
SPIKE_WINDOW = 50
SPIKE_Z = 6.0
SPIKE_RATIO = 1.5

# a gradient is blowing up when it is both this many times the run's own median and this many clips
GRAD_MEDIAN_MULT = 25.0
GRAD_CLIP_MULT = 10.0

# throughput, stalls and memory
THROUGHPUT_DROP = 0.6
THROUGHPUT_POINTS = 10
STALL_MULT = 3.0
STALL_RUN = 5
MEM_JUMP = 1.4  # one reading this much above the one before it: a leak, not a warm-up

# evals
PLATEAU_RUN = 5
PLATEAU_EPS = 1e-4
FLAT_RATE = 0.0002  # a reading must fall by less than 0.02% of the best per reading to count as flat
REGRESSION_SD = 3.0

# a voyage is stagnant when its improvement per window collapses against its own earlier rate, for several
# windows in a row: one bad window is noise, and every voyage has them
STAGNATION_POINTS = 10
STAGNATION_PERSIST = 3

# the same fault is not reported again inside this many steps
COOLDOWN = 1000


@dataclass(frozen=True)
class Signal:
    """What a Perceptor saw. `rows` is what a Proposer may change; `question` is what it has to answer."""

    perceptor: str
    kind: str
    severity: str
    run_id: str
    step: int
    window: tuple[int, int]
    metric: str
    value: float | None
    threshold: float | None
    question: str
    rows: tuple[str, ...]
    evidence: str
    source: str = "curve"

    @property
    def key(self) -> tuple[str, str]:
        return (self.run_id, self.kind)

    def line(self) -> str:
        v = "" if self.value is None else f" {self.value:.4g}"
        t = "" if self.threshold is None else f" (bar {self.threshold:.4g})"
        return f"{self.severity:8} {self.perceptor}/{self.kind:18} {self.run_id[:8]} step {self.step:>6}{v}{t} · {self.evidence}"


# ---------------------------------------------------------------- the statistics


def mad(values: list[float]) -> float:
    """The median absolute deviation, scaled to compare with a standard deviation."""
    if not values:
        return 0.0
    m = median(values)
    return 1.4826 * median([abs(v - m) for v in values])


def finite(values: list[float]) -> list[float]:
    return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]


def _dedupe(signals: list[Signal], cooldown: int = COOLDOWN) -> list[Signal]:
    """One signal per kind per cooldown: a broken curve is one alarm, not four hundred."""
    out: list[Signal] = []
    last: dict[tuple[str, str], int] = {}
    for s in sorted(signals, key=lambda x: (x.step, x.kind)):
        k = (s.kind, s.source)
        if s.step - last.get(k, -(10**9)) < cooldown:
            continue
        last[k] = s.step
        out.append(s)
    return out


# ---------------------------------------------------------------- the train perceptor


def train(stream: RunStream) -> list[Signal]:
    """Loss, the learning rate and the gradients: is this voyage still learning, and learning stably?"""
    out: list[Signal] = []
    run = stream.run_id

    for name in ("loss", "grad_norm", "param_norm"):
        for step, value in stream.series(name):
            if not math.isfinite(value):
                return [
                    Signal(
                        "train", "nonfinite", "critical", run, step, (step, step), name, value, None,
                        "is the update finite at all, and what wrote the inf?",
                        ("optim.lr", "optim.precision"),
                        f"{name} is {value} at step {step}: the loop wrote a non-finite reading",
                    )
                ]

    loss = stream.series("loss")
    if len(loss) > SPIKE_WINDOW:
        for i in range(SPIKE_WINDOW, len(loss)):
            step, value = loss[i]
            trailing = [v for _, v in loss[i - SPIKE_WINDOW : i]]
            m, s = median(trailing), mad(trailing)
            if m <= 0 or s <= 0:
                continue
            z = (value - m) / s
            if z > SPIKE_Z and value > SPIKE_RATIO * m:
                out.append(
                    Signal(
                        "train", "loss_spike", "warn", run, step, (loss[i - SPIKE_WINDOW][0], step), "loss",
                        value, m * SPIKE_RATIO,
                        "is the spike one bad batch or the learning rate being too high for this shelf?",
                        ("optim.lr", "optim.grad_clip", "optim.warmup_steps"),
                        f"loss {value:.4g} against a trailing median {m:.4g} (robust z {z:.1f})",
                    )
                )

    grad = stream.series("grad_norm")
    clip = stream.spec_value("optim.grad_clip", 1.0)
    if grad and isinstance(clip, (int, float)) and clip > 0:
        m = median(finite([v for _, v in grad])) or 0.0
        bar = max(GRAD_CLIP_MULT * float(clip), GRAD_MEDIAN_MULT * m)
        for step, value in grad:
            if math.isfinite(value) and value > bar:
                out.append(
                    Signal(
                        "train", "grad_blowup", "warn", run, step, (grad[0][0], step), "grad_norm", value, bar,
                        "is the clip doing the work, or is the rate too high for this hull?",
                        ("optim.grad_clip", "optim.lr"),
                        f"grad_norm {value:.4g} against a bar of {bar:.4g} (clip {clip})",
                    )
                )
                break

    lr = stream.series("lr")
    warmup = stream.spec_value("optim.warmup_steps", 0) or 0
    for i in range(1, len(lr)):
        (prev_step, prev), (step, value) = lr[i - 1], lr[i]
        if prev <= 0 or step <= warmup + 1:
            continue
        ratio = value / prev
        if ratio > 1.3 or ratio < 0.7:
            out.append(
                Signal(
                    "train", "lr_jump", "warn", run, step, (prev_step, step), "lr", value, prev,
                    "did the schedule restart, or was the rate edited under a running voyage?",
                    ("optim.schedule", "optim.lr", "optim.min_lr_ratio"),
                    f"lr {prev:.4g} to {value:.4g} at step {step} (x{ratio:.2f} between steps)",
                )
            )

    # the onset of a flat stretch: the improvement per window collapsing against this run's own earlier rate. A
    # frozen loss therefore fires a window or two after the freeze, which is soon enough to act on, and a voyage
    # that is merely noisy does not fire at all.
    if len(loss) > 4 * STAGNATION_POINTS:
        span = max(20, len(loss) // 50)
        wins = [(loss[i][0], median([v for _, v in loss[i : i + span]])) for i in range(0, len(loss) - span, span)]
        gains = []
        for j in range(1, len(wins)):
            prev, cur = wins[j - 1][1], wins[j][1]
            gains.append((wins[j][0], (prev - cur) / prev if prev > 0 else 0.0))
        base = median([g for _, g in gains[: max(3, len(gains) // 3)]])
        if base > 0.002:
            streak = 0
            for step, gain in gains:
                if step < wins[len(wins) // 4][0]:
                    continue
                streak = streak + 1 if (gain < 0.15 * base and gain < 0.001) else 0
                if streak >= STAGNATION_PERSIST:
                    out.append(
                        Signal(
                            "train", "stagnation", "warn", run, step, (step - span * 2, step), "loss",
                            wins[[w[0] for w in wins].index(step)][1], None,
                            "is the shelf exhausted, or is the rate too low to find anything else in it?",
                            ("optim.lr", "optim.schedule", "optim.min_lr_ratio", "data.passes"),
                            f"loss improved {100 * gain:.3f}% in the window against {100 * base:.3f}% earlier",
                        )
                    )
                    break
    return _dedupe(out)


# ---------------------------------------------------------------- the data perceptor


def data(stream: RunStream) -> list[Signal]:
    """What the voyage is reading and how fast: the run's own 'rollout' view, for a model taught on text."""
    out: list[Signal] = []
    run = stream.run_id

    rate = stream.series("tokens_per_s")
    if len(rate) > 3 * THROUGHPUT_POINTS:
        base = median(finite([v for _, v in rate[: 3 * THROUGHPUT_POINTS]]))
        if base > 0:
            for i in range(3 * THROUGHPUT_POINTS, len(rate)):
                recent = median(finite([v for _, v in rate[i - THROUGHPUT_POINTS + 1 : i + 1]]))
                if recent < THROUGHPUT_DROP * base:
                    out.append(
                        Signal(
                            "data", "throughput_collapse", "warn", run, rate[i][0],
                            (rate[0][0], rate[i][0]), "tokens_per_s", recent, THROUGHPUT_DROP * base,
                            "is the box busy with something else, or is the batch too large for its memory?",
                            ("optim.batch_tokens", "model.mixer"),
                            f"{recent:,.0f} tokens/s against {base:,.0f} early (x{recent / base:.2f})",
                        )
                    )
                    break

    seen = stream.series("tokens_seen")
    if len(seen) > 2 * THROUGHPUT_POINTS:
        for i in range(2 * THROUGHPUT_POINTS, len(seen)):
            back = seen[i - 2 * THROUGHPUT_POINTS]
            if seen[i][1] <= back[1]:
                out.append(
                    Signal(
                        "data", "starved", "critical", run, seen[i][0], (back[0], seen[i][0]), "tokens_seen",
                        seen[i][1], float(back[1]),
                        "is the shelf empty, or is the loader not returning rows?",
                        ("data.recipe", "data.stages", "data.passes"),
                        f"tokens_seen did not move for {2 * THROUGHPUT_POINTS} steps ({back[1]:,.0f} at {back[0]})",
                    )
                )
                break
    return _dedupe(out)


# ---------------------------------------------------------------- the eval perceptor


def _flat(recent: list[tuple[int, float]], best: float, rows: list[tuple[int, float]]) -> bool:
    """True when the recent readings are flat rather than still falling.

    "No new best in five readings" alone is not enough on a pretraining curve: the readings jitter by more than the
    best improves, so a healthy voyage raises it three times. What separates a plateau from noise is the trend: the
    least-squares slope across the stretch, relative to the best, per reading. A flat stretch has none; a voyage
    still finding something in its shelf has a small one.
    """
    if len(recent) < 3 or best <= 0:
        return False
    xs = [float(s) for s, _ in recent]
    ys = [v for _, v in recent]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return False
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False)) / den
    gap = median([rows[i][0] - rows[i - 1][0] for i in range(1, len(rows))]) or 640
    return (slope * gap) / best > -FLAT_RATE


def evals(stream: RunStream) -> list[Signal]:
    """The evaluators: a new best or not, the catastrophe the fleet's own guards watch for, and a regression."""
    out: list[Signal] = []
    run = stream.run_id
    for name, rows in stream.evals.items():
        # the split readings (bpb per character class) are kept for the record, not for supervision: a rare class
        # moves by nothing for thousands of steps and would raise a plateau on every voyage
        if len(rows) < 2 or "/split/" in name:
            continue
        metric = f"eval/{name}/bpb_mean"
        first = rows[0][1]
        for step, value in rows:
            if first and first > 0 and value > 1.5 * first:
                out.append(
                    Signal(
                        "eval", "catastrophe", "critical", run, step, (rows[0][0], step), metric, value, 1.5 * first,
                        "is this a real regression, or a reading on text the ship cannot read?",
                        ("optim.lr", "data.recipe", "eval.sets"),
                        f"{name} bpb {value:.3f} against {first:.3f} at the first reading",
                    )
                )
                break

        # a plateau: no new best for PLATEAU_RUN readings, and the best has stopped moving. Fires once, then re-arms
        # on a new best, so a supervisor hears about a flat stretch once.
        best_at, best = rows[0]
        since = rows[0]
        armed = True
        for step, value in rows[1:]:
            if value < best - PLATEAU_EPS:
                best_at, best, since, armed = step, value, (step, value), True
                continue
            run_len = len([1 for s, _ in rows if since[0] <= s <= step])
            recent = [(s, v) for s, v in rows if since[0] <= s <= step]
            if armed and run_len >= PLATEAU_RUN and _flat(recent, best, rows):
                out.append(
                    Signal(
                        "eval", "plateau", "warn", run, step, (since[0], step), metric, value, best - PLATEAU_EPS,
                        "is more of the same text worth a pass, or does the hull need more room?",
                        ("data.passes", "data.recipe", "optim.min_lr_ratio", "model.width"),
                        f"no new best on {name} for {run_len} readings (best {best:.4f} at step {best_at})",
                    )
                )
                armed = False
        if len(rows) >= 6:
            diffs = [rows[i][1] - rows[i - 1][1] for i in range(1, len(rows))]
            s = mad(diffs)
            step, value = rows[-1]
            if s > 0 and best and value > best + REGRESSION_SD * s:
                out.append(
                    Signal(
                        "eval", "regression", "warn", run, step, (best_at, step), metric, value,
                        best + REGRESSION_SD * s,
                        "did the last intervention make the reading worse, and should it be rolled back?",
                        ("optim.lr", "data.recipe", "optim.scaffold.weight"),
                        f"{name} {value:.4f} against a best of {best:.4f} (bar {best + REGRESSION_SD * s:.4f})",
                    )
                )
    return _dedupe(out)


# ---------------------------------------------------------------- the efficiency perceptor


def efficiency(stream: RunStream) -> list[Signal]:
    """Throughput, stalls, memory and the run's own status: the view that catches a voyage that is not learning
    because it is not running."""
    out: list[Signal] = []
    run = stream.run_id

    step_ms = stream.series("step_ms")
    if len(step_ms) >= STALL_RUN * 2:
        m = median(finite([v for _, v in step_ms]))
        if m > 0:
            run_len = 0
            for step, value in step_ms:
                run_len = run_len + 1 if value > STALL_MULT * m else 0
                if run_len == STALL_RUN:
                    out.append(
                        Signal(
                            "efficiency", "stall", "warn", run, step, (step - STALL_RUN, step), "step_ms", value,
                            STALL_MULT * m,
                            "is another lane holding the machine, or has the box stopped working?",
                            ("optim.batch_tokens", "eval.every_steps"),
                            f"step_ms above {STALL_MULT:g}x its median for {STALL_RUN} steps",
                        )
                    )
                    break

    # a jump, not a climb: memory that grows gradually is the allocator warming up (real 300k voyages climb 2.9 to
    # 5.3 GB and are healthy), while one reading 40% above the last is a leak or a batch that changed under the run
    mem = stream.series("mem_gb")
    for i in range(1, len(mem)):
        prev, (step, value) = mem[i - 1][1], mem[i]
        if prev > 0 and value > MEM_JUMP * prev:
            out.append(
                Signal(
                    "efficiency", "mem_jump", "warn", run, step, (mem[i - 1][0], step), "mem_gb", value,
                    MEM_JUMP * prev,
                    "did the batch or the window change under the run, or is something leaking?",
                    ("optim.batch_tokens", "model.context"),
                    f"mem_gb {prev:.2f} to {value:.2f} between readings",
                )
            )
            break

    out += _status(stream)
    return _dedupe(out)


STATUS_KINDS = (
    ("outofmemory", ("efficiency", "oom", "critical", ("optim.batch_tokens", "model.context"),
                     "did the hire need more memory than the spec said it would?")),
    ("overran", ("efficiency", "overran", "warn", ("optim.batch_tokens", "eval.every_steps", "data.passes"),
                 "was the quote wrong, or did the voyage slow down after it sailed?")),
    ("killed", ("efficiency", "killed", "critical", ("optim.batch_tokens",), "who killed it, and was it the box or us?")),
    ("milestone", ("eval", "milestone_missed", "critical", ("eval.targets", "optim.lr", "data.recipe"),
                   "was the milestone a catastrophe guard or a target, and should the voyage have gone on?")),
    ("recalled", ("eval", "recalled", "warn", ("eval.targets",), "was the recall the voyage's fault or the call's?")),
    ("failed", ("efficiency", "failed", "critical", ("data.recipe", "optim.precision"),
                "what does the failure say, and is it the spec or the box?")),
)


def _status(stream: RunStream) -> list[Signal]:
    """The run's status line, as a runtime receipt. `stopped` is a pause and is not read as a fault."""
    status = (stream.status or "").strip()
    low = status.lower()
    if not low or low == "finished" or low.startswith("stopped") or low.startswith("running"):
        return []
    for needle, (perceptor, kind, severity, rows, question) in STATUS_KINDS:
        if needle in low:
            return [
                Signal(
                    perceptor, kind, severity, stream.run_id, stream.last_step,
                    (stream.last_step, stream.last_step), "status", None, None, question, rows, status, "status",
                )
            ]
    return []


# RL fault thresholds (Rocket RLVR perceptors)
RL_KL_SPIKE_BAR = 0.25
RL_ZERO_ADV_BAR = 0.75
RL_ZERO_ADV_PERSIST = 3
RL_SAMPLER_DRIFT_BAR = 0.15
RL_LENGTH_HACK_MULT = 1.8


def rl(stream: RunStream) -> list[Signal]:
    """Rocket RLVR Perceptor: detects KL spikes, zero-advantage collapse, sampler-learner drift, and length hacking."""
    out: list[Signal] = []
    run = stream.run_id

    # 1. kl_spike
    kl = stream.series("rl/kl")
    for i, (step, value) in enumerate(kl):
        if not math.isfinite(value):
            continue
        trailing = finite([v for _, v in kl[max(0, i - 10) : i]])
        bar = max(RL_KL_SPIKE_BAR, 5.0 * median(trailing)) if trailing else RL_KL_SPIKE_BAR
        if value > bar:
            out.append(
                Signal(
                    "rl",
                    "kl_spike",
                    "critical",
                    run,
                    step,
                    (kl[max(0, i - 10)][0], step),
                    "rl/kl",
                    value,
                    bar,
                    "is the RL learning rate or clip_eps_high too aggressive for this policy?",
                    ("rl.kl_beta", "optim.lr", "rl.clip_eps_high"),
                    f"rl/kl spiked to {value:.4g} (bar {bar:.4g})",
                )
            )
            break

    # 2. zero_advantage_frac > 0.75
    zadv = stream.series("rl/zero_advantage_frac")
    consec = 0
    for step, value in zadv:
        if math.isfinite(value) and value > RL_ZERO_ADV_BAR:
            consec += 1
            if consec >= RL_ZERO_ADV_PERSIST:
                out.append(
                    Signal(
                        "rl",
                        "zero_advantage_collapse",
                        "warn",
                        run,
                        step,
                        (zadv[0][0], step),
                        "rl/zero_advantage_frac",
                        value,
                        RL_ZERO_ADV_BAR,
                        "are prompts too easy/hard or is filter_zero_var disabled?",
                        ("rl.filter_zero_var", "rl.group_size"),
                        f"rl/zero_advantage_frac stayed at {value:.3f} (> {RL_ZERO_ADV_BAR}) for {consec} readings",
                    )
                )
                break
        else:
            consec = 0

    # 3. sampler_learner_drift > 0.15
    for metric_name in ("rl/sampler_learner_kl", "rl/sampler_learner_max_abs_diff"):
        drift = stream.series(metric_name)
        for step, value in drift:
            if math.isfinite(value) and value > RL_SAMPLER_DRIFT_BAR:
                out.append(
                    Signal(
                        "rl",
                        "sampler_learner_drift",
                        "critical",
                        run,
                        step,
                        (drift[0][0], step),
                        metric_name,
                        value,
                        RL_SAMPLER_DRIFT_BAR,
                        "have sampler and learner diverged numerically or exceeded staleness_max?",
                        ("rl.staleness_max", "rl.sync_weights_every", "rl.tis_cap"),
                        f"{metric_name} reached {value:.4g} (> {RL_SAMPLER_DRIFT_BAR})",
                    )
                )
                break

    # 4. length_hack: completion length balloons >= 1.8x without reward improvement
    lengths = stream.series("rl/mean_completion_tokens")
    rewards = stream.series("rl/reward_mean")
    if len(lengths) >= 6 and len(rewards) >= 6:
        early_len = median(finite([v for _, v in lengths[:3]]))
        late_len = median(finite([v for _, v in lengths[-3:]]))
        early_rew = median(finite([v for _, v in rewards[:3]]))
        late_rew = median(finite([v for _, v in rewards[-3:]]))
        if early_len > 0 and late_len >= RL_LENGTH_HACK_MULT * early_len and late_rew <= early_rew + 0.01:
            step = lengths[-1][0]
            out.append(
                Signal(
                    "rl",
                    "length_hack",
                    "warn",
                    run,
                    step,
                    (lengths[0][0], step),
                    "rl/mean_completion_tokens",
                    late_len,
                    early_len * RL_LENGTH_HACK_MULT,
                    "is the policy padding completions without improving verified reward?",
                    ("rl.dr_grpo", "rl.max_turns", "rl.kl_beta"),
                    f"mean_completion_tokens grew {early_len:.1f} -> {late_len:.1f} while reward stayed {early_rew:.3f} -> {late_rew:.3f}",
                )
            )

    return _dedupe(out)


# ---------------------------------------------------------------- the reading


PERCEPTORS = (train, data, evals, efficiency, rl)


def perceive(stream: RunStream) -> list[Signal]:
    """Every signal the four Perceptors find in one voyage, in step order."""
    out: list[Signal] = []
    for fn in PERCEPTORS:
        out.extend(fn(stream))
    return sorted(out, key=lambda s: (s.step, s.perceptor, s.kind))
