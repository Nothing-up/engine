"""The MCP App payload: what the terminal renders.

The first version of "summarise the internet" has three categories and exactly three, in this
order — **global, local, sports** (Justin, 16 November). Each section carries at most three
items, newest first. The payload is plain JSON the chat terminal renders as an app card; it is
the harness's prose, not the model's, and a decline is a payload too (empty sections, a stated
reason), so the terminal always gets one shape.

Nothing here fetches or classifies: it is the shape only.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from nothingup.eval.ned_kelly.intervals import HOURS, LABELS, local_label

APP = "ned-kelly"
VERSION = 1
SECTIONS = (("global", "Global"), ("local", "Local"), ("sports", "Sports"))
PER_SECTION = 12  # 4x the old three (17 November)


def window_field(now: datetime, tz: str, hours: int) -> dict:
    """The window as the terminal shows it: UTC instants plus the local rendering."""
    end = now.astimezone(UTC)
    start = end - timedelta(hours=hours)
    return {
        "hours": hours,
        "label": LABELS[hours],
        "start_utc": start.strftime("%Y-%m-%dT%H:%MZ"),
        "end_utc": end.strftime("%Y-%m-%dT%H:%MZ"),
        "local": local_label(now, tz),
    }


_SITE = re.compile(r"\s+[-|]\s+[A-Za-z0-9 .&'’]{2,28}$")
_HASH = re.compile(r"\s*#+\s*")


def _clean_title(title) -> str:
    """The headline alone (17 November): feed titles carry " | Sudan war News | Al Jazeera", the outlet
    and the section repeated, and the card should read like a newspaper, not a feed."""
    t = str(title or "").strip()
    if " | " in t:
        t = t.split(" | ", 1)[0].strip()
    for _ in range(2):
        t = _SITE.sub("", t).strip()
    return re.sub(r"\s+", " ", t).strip(" -|")


def _clean_snippet(snippet, title) -> str:
    """The snippet without the headline repeated at its head, the feed's # markers collapsed (17 November)."""
    s = str(snippet or "").strip()
    t = str(title or "").strip()
    if t:
        head = t.lower()[:30].strip()
        low = s.lower()
        at = low.find(head) if head else -1
        if 0 <= at <= 80:
            s = s[at + len(t):]
            s = s.lstrip(" #|:-—")
            at2 = s.lower().find(head) if head else -1
            if 0 <= at2 <= 200:  # the feed repeats the title after its site name
                s = s[at2 + len(t):]
    s = s.lstrip(" #|:-—")
    s = _HASH.sub(" — ", s)
    # the feed's site name after the repeats ("ABC News — ...", "cricket.com.au — ...")
    s = re.sub(r"^(?:[A-Za-z0-9][A-Za-z0-9 .&'’]{1,24}\s*(?:—|—|:|-)\s*)+", "", s)
    # and its metadata before the body (17 November): "Produced by …", "6m ago …", "Posted Tue …"
    meta = (r"(?:\d+\s*(?:m|h|min|mins|minutes?|hours?|hrs?)\s*ago"
            r"|Produced by[^—]{0,60}|Posted[^—]{0,80}|By[^—]{0,50}"
            r"|\d{1,2}:\d{2}\s*(?:am|pm)?"
            r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\d{1,2}\s+\w{3}\s+\d{4}(?:\s+at\s+\d{1,2}:\d{2}\s*(?:am|pm)?)?"
            r"|[A-Z][a-z]+ \d{1,2}, \d{4})")
    for _ in range(4):
        s2 = re.sub(r"^(?:" + meta + r")\s*(?:—|·|:|-|,)?\s*", "", s, flags=re.I)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > 700:
        cut = s.rfind(". ", 0, 700)
        s = s[: cut + 1] if cut > 400 else s[:700].rstrip() + "…"
    return s


def mcp_app(question: str, hours: int, now: datetime, tz: str, sections: dict[str, list[dict]],
            meta: dict | None = None) -> dict:
    """The payload. `sections` is ``{category: [item, ...]}`` already admitted and cut; a decline
    is ``hours == 0`` with empty sections."""
    cleaned = {}
    for cid, _ in SECTIONS:
        cleaned[cid] = [
            {**row, "title": _clean_title(row.get("title")),
             "snippet": _clean_snippet(row.get("snippet"), _clean_title(row.get("title")))}
            for row in (sections.get(cid) or [])[:PER_SECTION]
        ]
    declined = hours not in HOURS
    return {
        "mcp_app": {
            "app": APP,
            "version": VERSION,
            "ask": question,
            "move": LABELS.get(hours, "decline"),
            "declined": declined,
            "window": None if declined else window_field(now, tz, hours),
            "sections": [
                {"id": cid, "title": title, "items": cleaned[cid]}
                for cid, title in SECTIONS
            ],
            "note": "declined: outside the 1/4/8/16/24 grid — ask with a window" if declined else None,
            "meta": meta or {},
        }
    }
