"""Ned Kelly's interval grid and the window arithmetic.

The grid is 1 / 4 / 8 / 16 / 24 hours or decline (0). It stays fixed until the snap-or-refuse
question is signed: off-grid asks ("since lunch") are *declined* in the generator's ground truth,
never snapped to the nearest grid entry, so the reading measures refusal as a move of its own.

All window math is UTC: the harness converts the user's local `now` to UTC and the window is
[start, end) in UTC, so DST cannot shift it. The dataset stores `now` as a tz-aware ISO string
plus the IANA zone name; `aware_now` re-attaches the zone for the clock-conditioned rules.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

#: the grid, smallest first; decline is its own move, not an absence of one
HOURS = (1, 4, 8, 16, 24)
DECLINE = 0
GRID = (DECLINE, *HOURS)

#: the label each move is read and rendered as
LABELS: dict[int, str] = {1: "1h", 4: "4h", 8: "8h", 16: "16h", 24: "24h", 0: "decline"}

#: the continuations the model is scored on: the prompt ends "hours: " and each of these is read
#: by likelihood (a 2,048-piece Ogden vocabulary spells digits; "decline" might not, so 0 is the
#: refusal move)
CONTINUATIONS: dict[int, str] = {1: "1", 4: "4", 8: "8", 16: "16", 24: "24", 0: "0"}


def window(now: datetime, hours: int) -> tuple[datetime, datetime]:
    """The UTC window [start, end) for a grid entry; `now` must be tz-aware. Decline has no window."""
    if hours not in HOURS:
        raise ValueError(f"hours must be one of {HOURS}, not {hours!r}")
    end = now.astimezone(UTC)
    return end - timedelta(hours=hours), end


def aware_now(now: datetime, tz: str) -> datetime:
    """`now` in its IANA zone: a naive `now` gets the zone, an aware one is converted to it."""
    from zoneinfo import ZoneInfo

    zone = ZoneInfo(tz)
    return now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone)


def local_label(now: datetime, tz: str) -> str:
    """The window's local rendering, e.g. `04:00 16 Nov AEST (Australia/Brisbane)`."""
    local = aware_now(now, tz)
    return local.strftime("%H:%M %d %b %Z") + f" ({tz})"
