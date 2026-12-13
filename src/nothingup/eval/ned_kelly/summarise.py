"""The summariser: fetched items into the three sections, newest first.

The summary is selection, not prose generation: the three categories are fixed (global, local,
sports), each section takes at most three admitted items ordered by ``published`` descending, and
the quote budget (600 characters a payload) is enforced across the kept snippets so a payload
never reads like a copy. An empty section stays empty and says so — the terminal shows the gap
instead of papering over it.
"""

from __future__ import annotations

from nothingup.eval.ned_kelly import au
from nothingup.eval.ned_kelly.payload import PER_SECTION


def _sort_key(item: dict) -> str:
    return str(item.get("published") or "")


def summarise(admitted_items: list[dict]) -> dict[str, list[dict]]:
    """Group the admitted items by category, newest first, at most ``PER_SECTION`` each."""
    sections: dict[str, list[dict]] = {"global": [], "local": [], "sports": []}
    by_category: dict[str, list[dict]] = {}
    for item in admitted_items:
        by_category.setdefault(str(item.get("category") or ""), []).append(item)
    for category in sections:
        rows = sorted(by_category.get(category, []), key=_sort_key, reverse=True)
        taken, budget = [], au.PAYLOAD_QUOTE_CHARS
        for row in rows[:PER_SECTION]:
            if len(str(row.get("snippet") or "")) > budget:
                row = {**row, "snippet": ""}  # the headline stands; the quote budget is spent
            taken.append(row)
            budget -= len(str(row.get("snippet") or ""))
        sections[category] = taken
    return sections
