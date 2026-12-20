"""A voyage at sea, judged by what its polls see (16 December audit, finding 4).

`_watch` ended a voyage only on an exit file, a dead trainer, the deadline, or the sea trial's early verdict. A trainer
stuck in a collective, a stalled data loader or a wedged object-store read stays alive and makes no steps, so it ran
until the deadline (the quote times 1.5): an H100 that hangs an hour into a ten-hour voyage bills about 13 more hours.
A box that still answered ssh after its card fell off the bus was never asked about at all.

Three judgements, each from data the poll already has or one more ssh round trip:

- **stall**: no new step for `max(STALL_MIN_S, 5 x the median step time + the longest pause seen)` (a save or an
  evaluation is a pause, so a run that evaluates for four minutes is not called stuck for it), and its log silent for as
  long: dump what the box is doing, then restart the trainer from its last checkpoint, or fail the voyage;
- **hardware fault**: an Xid in the kernel log that means the card or its memory is failing, ahead of any stall;
- **the instance**: Vast.ai asked every `VAST_EVERY_S` whatever ssh says, so a box that is gone, or an on-demand box
  that went offline, ends the watch at once."""

from __future__ import annotations

import math
import re
import statistics
from collections import deque

STALL_MIN_S = 600.0  # never called stuck before this long without a step
STALL_STEP_FACTOR = 5.0  # ... or before this many median steps, plus the longest pause seen
STRIDE_FACTOR = 4.0  # ... or before this many of the gaps between the step lines the trainer writes (it logs every 50th step)
STARTUP_GRACE_S = 1800.0  # until two step lines have been seen, and after a restart: loading, compiling, the checkpoint download
BUSY_PCT = 50  # a card this busy is working (compiling, evaluating, saving) as likely as stuck: ...
BUSY_FACTOR = 3.0  # ... so the limit is this many times longer while any card is (a hung all-reduce spins at 100% too)
VAST_EVERY_S = 300.0  # how often Vast.ai is asked about the instance, whatever ssh answers
# Xids that mean the card or its memory is failing (NVIDIA's Xid catalogue): double-bit ECC, row-remap failure, NVLink,
# a card that fell off the bus, a uncontained error, a GSP fault. 13 and 31 (an application's own fault) are not here.
FATAL_XIDS = frozenset({48, 63, 64, 74, 79, 92, 94, 95, 119, 120, 121, 140})
_XID_RE = re.compile(r"NVRM: Xid \(PCI:([0-9a-fA-F:.]+)\): (\d+)")
_XID_ANY = re.compile(r"NVRM: Xid \([^)]*\): (\d+)")


def norm_bus(bus: str) -> str:
    """A PCI bus id in one form: `00000000:3B:00.0` (nvidia-smi) and `0000:3b:00` (the kernel's Xid line) are both `0000:3b:00`."""
    b = bus.strip().lower().split(".")[0]
    parts = b.split(":")
    if len(parts) == 3:
        parts[0] = parts[0][-4:].rjust(4, "0")
    return ":".join(parts)


def xids_in(text: str, buses: set[str] | None = None) -> list[int]:
    """The Xid codes a kernel log excerpt names, in order. With `buses` (this box's cards, normalised), only those the kernel
    names on one of them: a Vast container reads the HOST's ring buffer, which holds other renters' cards' faults and old ones."""
    if not buses:
        return [int(m) for m in _XID_ANY.findall(text or "")]
    return [int(code) for bus, code in _XID_RE.findall(text or "") if norm_bus(bus) in buses]


def fatal_xid(text: str, buses: set[str] | None = None) -> int | None:
    """The first hardware-fault Xid in `text` (on `buses`, when given), or None."""
    return next((x for x in xids_in(text, buses) if x in FATAL_XIDS), None)


def parse_health(out: str) -> dict:
    """`Box.health`'s output: `<log age s>|<util, mem MiB;...>|<Xid lines new since the launch>|<this box's cards' PCI ids;...>` as
    {"log_age_s", "gpus": [(util %, mem MiB)], "xid_text", "buses"}. Fields that cannot be read are left out."""
    parts = (out or "").split("|", 3)
    info: dict = {}
    if parts and parts[0].strip().lstrip("-").isdigit():
        info["log_age_s"] = max(0, int(parts[0].strip()))
    gpus = []
    if len(parts) > 1:
        for card in parts[1].split(";"):
            bits = [b.strip() for b in card.split(",")]
            if len(bits) == 2 and bits[0].isdigit() and bits[1].isdigit():
                gpus.append((int(bits[0]), int(bits[1])))
    info["gpus"] = gpus
    info["xid_text"] = parts[2].strip() if len(parts) > 2 else ""
    info["buses"] = {norm_bus(b) for b in (parts[3].split(";") if len(parts) > 3 else []) if b.strip()}
    return info


class Progress:
    """The latest step and when it last moved, with the voyage's own pace: the median seconds a step takes, and the
    longest time the step stood still before moving on (a save, an evaluation)."""

    def __init__(self):
        self.step: int | None = None
        self.moved_at: float | None = None  # when the step was last seen to change
        self.seen_at: float | None = None
        self.samples: list[float] = []
        self.longest_pause = 0.0
        self.gaps: list[float] = []  # seconds between one step line and the next the trainer wrote
        self.grace_until = 0.0

    def feed(self, step: int | None, now: float) -> None:
        if step is None:
            return
        if self.step is None:
            self.step, self.moved_at, self.seen_at = step, now, now
            return
        if step != self.step:
            self.gaps = (self.gaps + [now - (self.moved_at if self.moved_at is not None else now)])[-20:]
            dstep = step - self.step
            if dstep > 0:
                per_step = (now - (self.seen_at or now)) / dstep
                if per_step > 0:
                    self.samples = (self.samples + [per_step])[-50:]
                pause = (now - (self.moved_at or now)) - dstep * self.median_step_s()
                self.longest_pause = max(self.longest_pause, pause)
            self.step, self.moved_at = step, now
        self.seen_at = now

    def median_step_s(self) -> float:
        return statistics.median(self.samples) if self.samples else 0.0

    def threshold_s(self) -> float:
        """Seconds without a new step line before the trainer counts as stuck. The trainer writes a step line every
        `METRICS_EVERY` (50) steps, so the gap between lines is what a step line's silence is measured against, not one
        step's time; until two lines have been seen the limit is the startup grace (a first step line comes after the compile)."""
        stride = STRIDE_FACTOR * statistics.median(self.gaps) if self.gaps else STARTUP_GRACE_S
        return max(STALL_MIN_S, STALL_STEP_FACTOR * self.median_step_s() + self.longest_pause, stride)

    def still_s(self, now: float) -> float:
        return 0.0 if self.moved_at is None else max(0.0, now - self.moved_at)

    def reset(self, now: float) -> None:
        """After a restart: the trainer starts again from a checkpoint, so its step goes back and the clock restarts, and it is
        given `STARTUP_GRACE_S` to download the checkpoint, load and compile before it can be called stuck again."""
        self.step, self.moved_at, self.seen_at = None, now, None
        self.grace_until = now + STARTUP_GRACE_S


class Watchdog:
    """What `_watch` asks each poll: is the voyage stuck, is the card failing, is it time to ask Vast.ai."""

    def __init__(self, started: float = 0.0):
        self.progress = Progress()
        self.vast_at = started
        self.last_health: dict = {}
        self.buses: set[str] = set()  # every card of this box ever read: one that fell off the bus is gone from nvidia-smi's list, not from here

    def feed_step(self, step: int | None, now: float) -> None:
        self.progress.feed(step, now)

    def feed_health(self, info: dict) -> str | None:
        """A hardware fault in a health reading, as a reason (or None)."""
        self.last_health = info or {}
        self.buses |= set(self.last_health.get("buses") or ())
        x = fatal_xid(self.last_health.get("xid_text", ""), self.buses or None)
        return f"gpu fault: Xid {x} in the kernel log" if x is not None else None

    def vast_due(self, now: float) -> bool:
        if now - self.vast_at >= VAST_EVERY_S:
            self.vast_at = now
            return True
        return False

    def stalled(self, now: float) -> str | None:
        """Why the voyage counts as stuck now (None when it does not): no step for the threshold, and the log as quiet
        when the box could say."""
        p = self.progress
        if p.moved_at is None or now < p.grace_until:
            return None
        still, need = p.still_s(now), p.threshold_s()
        gpus = self.last_health.get("gpus") or []
        if any(u >= BUSY_PCT for u, _ in gpus):
            need *= BUSY_FACTOR  # working hard: more likely a compile or an evaluation than a hang (which is still caught, later)
        if still < need:
            return None
        age = self.last_health.get("log_age_s")
        if age is not None and age < need:
            return None  # the trainer is still writing: slow, not stuck
        busy = f"; cards at {', '.join(f'{u}%' for u, _ in gpus)}" if gpus else ""
        return f"no new step for {still / 60:.0f} min (step {p.step}, limit {need / 60:.0f} min){busy}"


class AnomalyDetector:
    """Telemetry anomaly circuit breaker for live voyages.

    Detects five runaway failure modes without false positives during warmup, eval dips,
    or normal noisy loss descent:
    - ``anomaly:nan_loss``: non-finite loss (checked immediately, including warmup).
    - ``anomaly:loss_divergence``: loss > ``rolling_ema + divergence_delta`` for ``divergence_strikes`` consecutive logs.
    - ``anomaly:grad_explosion``: grad_norm > ``max(grad_floor, grad_factor * rolling_median)`` for ``grad_strikes`` logs.
    - ``anomaly:throughput_drop``: post-warmup tok/s < ``slow_fraction * baseline_median`` for ``slow_strikes`` polls.
    - ``anomaly:loss_stall``: loss moves < ``stall_tol`` over ``stall_window`` consecutive post-warmup logs.
    """

    def __init__(
        self,
        *,
        warmup_steps: int = 0,
        divergence_delta: float = 0.35,
        divergence_strikes: int = 3,
        grad_strikes: int = 5,
        grad_floor: float = 50.0,
        grad_factor: float = 10.0,
        slow_strikes: int = 3,
        slow_fraction: float = 0.65,
        stall_window: int = 20,
        stall_tol: float = 1e-5,
        ema_alpha: float = 0.2,
        window_size: int = 30,
    ) -> None:
        self.warmup_steps = max(0, int(warmup_steps))
        self.divergence_delta = float(divergence_delta)
        self.divergence_strikes = max(1, int(divergence_strikes))
        self.grad_strikes = max(1, int(grad_strikes))
        self.grad_floor = float(grad_floor)
        self.grad_factor = float(grad_factor)
        self.slow_strikes = max(1, int(slow_strikes))
        self.slow_fraction = float(slow_fraction)
        self.stall_window = max(2, int(stall_window))
        self.stall_tol = float(stall_tol)
        self.ema_alpha = float(ema_alpha)
        self._window_size = max(5, int(window_size))

        self._loss_ema: float | None = None
        self._loss_window: deque[float] = deque(maxlen=self.stall_window)
        self._grad_history: deque[float] = deque(maxlen=self._window_size)
        self._tps_history: deque[float] = deque(maxlen=self._window_size)

        self._div_count = 0
        self._grad_count = 0
        self._slow_count = 0
        self.last_verdict: str | None = None

    def feed(
        self,
        *,
        step: int | None = None,
        loss: float | None = None,
        grad_norm: float | None = None,
        tokens_per_s: float | None = None,
        is_warmup: bool = False,
        is_eval: bool = False,
    ) -> str | None:
        """Feed one telemetry sample and return an anomaly verdict string, or None when healthy."""
        # NaN / Inf loss is always fatal immediately (even during warmup).
        if loss is not None and not math.isfinite(float(loss)):
            self.last_verdict = "anomaly:nan_loss"
            return self.last_verdict

        if is_eval or is_warmup or (step is not None and int(step) < self.warmup_steps):
            return None

        # 1. Sustained loss divergence + 5. Loss stall
        if loss is not None:
            lf = float(loss)
            if self._loss_ema is None:
                self._loss_ema = lf
            elif lf > self._loss_ema + self.divergence_delta:
                self._div_count += 1
                if self._div_count >= self.divergence_strikes:
                    self.last_verdict = "anomaly:loss_divergence"
                    return self.last_verdict
            else:
                self._div_count = 0
                self._loss_ema = self.ema_alpha * lf + (1.0 - self.ema_alpha) * self._loss_ema

            self._loss_window.append(lf)
            if len(self._loss_window) >= self.stall_window:
                if (max(self._loss_window) - min(self._loss_window)) < self.stall_tol:
                    self.last_verdict = "anomaly:loss_stall"
                    return self.last_verdict

        # 2. Repeated grad-norm explosion
        if grad_norm is not None:
            gf = float(grad_norm)
            if not math.isfinite(gf):
                self._grad_count += 1
                if self._grad_count >= self.grad_strikes:
                    self.last_verdict = "anomaly:grad_explosion"
                    return self.last_verdict
            else:
                med = statistics.median(self._grad_history) if self._grad_history else 0.0
                limit = max(self.grad_floor, self.grad_factor * med)
                if gf > limit:
                    self._grad_count += 1
                    if self._grad_count >= self.grad_strikes:
                        self.last_verdict = "anomaly:grad_explosion"
                        return self.last_verdict
                else:
                    self._grad_count = 0
                    self._grad_history.append(gf)

        # 3. Post-warmup throughput collapse
        if tokens_per_s is not None and float(tokens_per_s) > 0.0:
            tps = float(tokens_per_s)
            if len(self._tps_history) >= 3:
                base = statistics.median(self._tps_history)
                if tps < self.slow_fraction * base:
                    self._slow_count += 1
                    if self._slow_count >= self.slow_strikes:
                        self.last_verdict = "anomaly:throughput_drop"
                        return self.last_verdict
                else:
                    self._slow_count = 0
                    self._tps_history.append(tps)
            else:
                self._tps_history.append(tps)

        return None
