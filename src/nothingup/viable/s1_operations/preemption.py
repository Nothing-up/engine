"""Mid-voyage spot preemption detection & exception type for interruptible (`bid`) Vast hires.

Used by `s1_operations/charter.py` (`_watch`, `_sail_one`, `sail`) so market evictions on
interruptible bids auto-rehire cleanly without counting against `rehires` or tripping
`lanes.py`'s `box_failures` circuit breaker.
"""

from __future__ import annotations

PREEMPTED_STATUSES = frozenset({"stopped", "exited", "offline", "created"})
MAX_PREEMPTIONS = 20
DOUBLE_PREEMPT_WINDOW_S = 15 * 60
OFFER_COOLDOWN_S = 2 * 60 * 60


class Preempted(RuntimeError):
    """An interruptible (`bid`) box was evicted/stopped by the market mid-voyage.

    Carries `penalize_host = False` so `sail()` does not ban the host machine or trip
    lane circuit breakers, and instead re-plans from the latest cloud/local checkpoint.
    """

    penalize_host: bool = False

    def __init__(self, message: str, *, offer_id: int | None = None, machine_id: int | None = None):
        super().__init__(message)
        self.offer_id = offer_id
        self.machine_id = machine_id


class HostLost(Preempted):
    """A box that was not taken back by the market but failed or vanished on its own: an on-demand instance gone offline,
    stopped or deleted at Vast, or a card reporting a hardware fault. Re-hired like a preemption (the voyage resumes from
    its last checkpoint), but the host is set aside (`penalize_host`) and avoided for the next hire."""

    penalize_host: bool = True


def box_lost(status: str | None) -> bool:
    """Whether a watch's last words say its box went away (taken back by the market, or failed on its own) rather than
    the voyage ending: the voyage can go on from its last checkpoint on another box."""
    return str(status or "").startswith(("preempted", "host lost"))


def is_preempted_instance(inst: dict | None, offer_type: str = "bid") -> tuple[bool, str]:
    """Return `(True, reason)` when `vast.show(instance_id)` indicates market eviction / stop."""
    if inst is None:
        return True, "instance disappeared from Vast"
    actual = str(inst.get("actual_status") or "").strip().lower()
    intended = str(inst.get("intended_status") or "").strip().lower()
    if actual in PREEMPTED_STATUSES:
        return True, f"actual_status={actual}"
    if offer_type == "bid" and intended and intended != "running":
        return True, f"intended_status={intended}"
    return False, ""


def detect_preemption(vast, instance_id: int, offer_type: str = "bid") -> tuple[bool, str]:
    """Poll `vast.show(instance_id)` safely and classify whether the box was preempted or lost. A 404 is a definite
    answer (the instance is gone: released by hand, evicted, or removed for want of credit); any other failure to ask
    is "not known", and the watch asks again."""
    if vast is None:
        return False, ""
    try:
        inst = vast.show(instance_id)
    except Exception as e:  # noqa: BLE001
        from nothingup.viable.s1_operations.vast import http_status

        if http_status(e) == 404:
            return True, "instance gone at Vast (404)"
        return False, ""
    return is_preempted_instance(inst, offer_type=offer_type)


def lost_kind(offer_type: str, reason: str) -> str:
    """How a lost box is told apart (16 December, audit finding 4). An interruptible box the market took back is the
    market's doing (`preempted`, the host is not blamed). Anything else is the host's: an on-demand box that went
    offline, stopped or vanished, or a card that failed (`host lost`, the host is set aside)."""
    if offer_type == "bid" and not reason.startswith(("gpu fault", "instance gone")):
        return "preempted"
    return "host lost"
