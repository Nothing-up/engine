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

import re
import statistics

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
