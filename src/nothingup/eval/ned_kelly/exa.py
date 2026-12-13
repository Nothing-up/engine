"""The Exa client, with a deterministic stub so the pipeline is testable before a key exists.

A key comes from ``EXA_API_KEY`` or ``data/secrets/exa-api-key`` (never committed, never carried
aboard — the charter's ``NOT_CARRIED`` list names the secrets directory). With no key, ``search``
returns canned items stamped inside the asked window: one of them is from a denied source, on
purpose, so the Australia-approved admission rule is exercised end to end even in the stub.

The live client is the smallest Exa search call that returns dated headlines: ``/search`` with the
published window and a short text extract. Every failure comes back as ``{"error": ...}`` in the
result list, never an exception through the terminal.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin

ENDPOINT = "https://api.exa.ai/search"
TIMEOUT = 20
# Exa is paid per call and `/a2a` (the fleet's open JSON-RPC door) and every card read reach it (18 November, audit
# 2.5: no cache, no cap). A live search is kept CACHE_SECONDS in this process, keyed by its query with the window
# floored to that same span (a window is "the last eight hours from now", so two asks a minute apart are the same
# question), and DAILY_CAP bounds the live calls a UTC day however many callers ask. Over the cap the answer is an
# error in the payload, never a call. The numbers: a news window is three calls and an icon's crawl one, so 300 is
# about a hundred windows a day, which a person reading the card cannot reach and a loop of strangers can.
CACHE_SECONDS = 600
DAILY_CAP = 300
_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, dict]] = {}
_DAY: dict = {"day": "", "n": 0}


class CapReached(RuntimeError):
    """The day's live Exa calls are spent."""


def _floored(body: dict) -> dict:
    """The body with its published window floored to CACHE_SECONDS, so a window that moves with the clock is the
    same cache key for the span."""
    out = dict(body)
    for k in ("startPublishedDate", "endPublishedDate"):
        if out.get(k):
            t = datetime.fromisoformat(str(out[k])).timestamp()
            out[k] = int(t // CACHE_SECONDS)
    return out


def _post(body: dict, headers: dict) -> dict:
    """One live search, through the window cache and the daily cap. Raises CapReached, or requests' errors."""
    import requests

    ck = json.dumps(_floored(body), sort_keys=True, default=str)
    now = time.time()
    with _LOCK:
        hit = _CACHE.get(ck)
        if hit and now - hit[0] < CACHE_SECONDS:
            return hit[1]
        today = datetime.now(UTC).date().isoformat()
        if _DAY["day"] != today:
            _DAY.update(day=today, n=0)
        if _DAY["n"] >= DAILY_CAP:
            raise CapReached(f"the day's {DAILY_CAP} live Exa calls are spent; the cap resets at 00:00 UTC")
        _DAY["n"] += 1
    r = requests.post(ENDPOINT, json=body, headers=headers, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json() or {}
    with _LOCK:
        if len(_CACHE) > 200:
            _CACHE.clear()
        _CACHE[ck] = (now, data)
    return data
PER_CATEGORY = 20  # 4x the old five (17 November): the window has room, the card has a magazine
QUERIES = {
    "global": "world news headlines today",
    "local": "Australian local news today",
    "sports": "Australian sport results today",
}

# One cycle of stub headlines per category. The stub places them at fixed offsets inside the
# window so a reading can eyeball the payload: newest first, times between start and end.
_STUB = {
    "global": [
        ("Talks resume on the strait crossing after a two-week pause", "https://www.abc.net.au/news/world/strait-talks"),
        ("Summit sets a date for the next climate stocktake", "https://www.sbs.com.au/news/article/climate-stocktake"),
        ("The dollar firms as the northern markets close higher", "https://www.smh.com.au/business/markets-close"),
        ("Humanitarian corridor opens for the fourth convoy this month", "https://www.theguardian.com/au/world/corridor"),
        ("Supply-chain storm: two ports reopen, one stays shut", "https://www.reuters.com/world/ports-reopen"),
    ],
    "local": [
        ("Parliament sits late over the energy guarantee bill", "https://www.aph.gov.au/news/energy-bill"),
        ("The east-coast low moves off; flood watches lifted in the north", "https://www.bom.gov.au/weather/warnings"),
        ("State budget lands with a rail package and a levy", "https://www.abc.net.au/news/state/budget-rail"),
        ("New national curriculum draft goes out for consultation", "https://www.education.gov.au/consultations/curriculum"),
        ("The city's night network trial gets a six-month extension", "https://www.theage.com.au/national/victoria/night-network"),
    ],
    "sports": [
        ("Grand final rematch goes to the last minute", "https://www.afl.com.au/news/rematch-thriller"),
        ("Test squad named for the summer series", "https://www.cricket.com.au/news/test-squad"),
        ("Finals race tightens after a top-eight upset", "https://www.nrl.com/news/finals-upset"),
        ("The derby ends level after a late equaliser", "https://www.foxsports.com.au/football/derby-draw"),
        ("Australian swimmers set two meet records on night one", "https://www.abc.net.au/news/sport/swim-records"),
    ],
}
_STUB_SNIPPETS = {
    "global": "the day's read in one line: what moved, who moved it",
    "local": "the domestic read in one line: what changed at home",
    "sports": "the results read in one line: who won and by how much",
}


def key() -> str | None:
    """The Exa key, env first then ``data/secrets/exa-api-key``."""
    from nothingup.kernel import paths

    env = os.environ.get("EXA_API_KEY")
    if env:
        return env
    p = Path(paths.resolve("data/secrets/exa-api-key"))
    try:
        text = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


_BAD_IMAGE = ("logo", "placeholder", "icon", "sprite", "default", "grey-", "1x1", "blank")


def _image(row: dict) -> str:
    """The story's picture: Exa's own `image` (a 1024px hero) or the first usable image link (17 November)."""
    img = str(row.get("image") or "").strip()
    if img.startswith("http") and not any(b in img.lower() for b in _BAD_IMAGE):
        return img
    for link in ((row.get("extras") or {}).get("imageLinks") or []):
        link = str(link or "").strip()
        if link.startswith("http") and not any(b in link.lower() for b in _BAD_IMAGE):
            return link
    return ""


def _stub(start: datetime, end: datetime) -> dict:
    """Deterministic canned items: timestamps are fixed fractions of the window, so the same
    window always yields the same payload and the admission rule always has one denial to make."""
    total = int((end - start).total_seconds())
    out: dict[str, list[dict]] = {}
    for category, rows in _STUB.items():
        out[category] = []
        for i, (title, url) in enumerate(rows):
            at = start + timedelta(seconds=round(total * (i + 1) / (len(rows) + 1)))
            out[category].append({
                "title": title,
                "url": url,
                "source": url.split("/")[2],
                "published": at.isoformat().replace("+00:00", "Z"),
                "category": category,
                "snippet": f"{_STUB_SNIPPETS[category]} ({title.lower()[:60]})",
            })
    return {"items": out, "stub": True}


def search(start: datetime, end: datetime) -> dict:
    """``{"items": {category: [item, ...]}}`` for the three categories, or ``{"error": ...}``.

    With a key: one live Exa search per category, the published window held in UTC, the text
    extract cut to what the admission rule may quote. Without a key: the deterministic stub."""
    k = key()
    if not k:
        return _stub(start, end)
    from nothingup.eval.ned_kelly import au as _au

    allowed = (_au._sources().get("allowed") or {})
    headers = {"x-api-key": k, "Content-Type": "application/json"}
    out: dict[str, list[dict]] = {}
    for category in ("global", "local", "sports"):
        domains = [d for d, cats in allowed.items() if category in cats]
        body = {
            "query": QUERIES[category],
            "startPublishedDate": start.astimezone(UTC).isoformat(),
            "endPublishedDate": end.astimezone(UTC).isoformat(),
            "numResults": PER_CATEGORY,
            "type": "neural",
            "category": "news",  # articles, not TV listings (17 November: the card read "Watch ... stream free")
            "includeDomains": domains,
            "contents": {"text": {"maxCharacters": 800}, "extras": {"imageLinks": 2}},
        }
        try:
            rows = _post(body, headers).get("results") or []
        except Exception as e:  # noqa: BLE001 - a fetch failure is the payload's to report
            return {"error": f"exa {category}: {e.__class__.__name__}: {e}"}
        out[category] = []
        for row in rows:
            text = (row.get("text") or "")
            out[category].append({
                "title": str(row.get("title") or ""),
                "url": urljoin("https://", str(row.get("url") or "")),
                "source": str(row.get("author") or (row.get("url") or "").split("/")[2] or ""),
                "published": str(row.get("publishedDate") or ""),
                "category": category,
                "snippet": text[:800] if isinstance(text, str) else "",
                "image": _image(row),
            })
    return {"items": out, "stub": False}


def search_query(query: str, domains: list[str], num_results: int = 8) -> dict:
    """One cultural icon's unique crawl and data fetch (17 November): a single neural search over the icon's own
    domains, contents cut to the admission rule's quote length. Without a key, the deterministic stub keyed to
    the query, with one off-list source on purpose so the icon's gate always has a denial to make."""
    k = key()
    if not k:
        import hashlib

        seed = int(hashlib.sha1(query.encode()).hexdigest()[:8], 16)
        items = []
        for i in range(min(num_results, 5)):
            dom = domains[i % len(domains)] if domains else "example.com"
            items.append({
                "title": f"{query.split()[0].title()} icon reading {i + 1}",
                "url": f"https://{dom}/icon/{seed:x}-{i + 1}",
                "source": dom,
                "published": "2026-11-17T00:00:00Z",
                "snippet": f"stub extract {i + 1}: {query[:80]}",
            })
        items.append({
            "title": "An off-list source the gate must deny",
            "url": "https://notapproved.example/icon/stray",
            "source": "notapproved.example",
            "published": "2026-11-17T00:00:00Z",
            "snippet": "stub extract from a domain no icon approved",
        })
        return {"items": items, "stub": True}
    import requests

    from nothingup.eval.ned_kelly import au as _au

    body = {
        "query": query,
        "numResults": num_results,
        "type": "neural",
        "contents": {"text": {"maxCharacters": _au.QUOTE_CHARS}},
    }
    if domains:
        body["includeDomains"] = domains
    headers = {"x-api-key": k, "Content-Type": "application/json"}
    try:
        data = _post(body, headers)
    except (requests.RequestException, CapReached) as ex:  # a crawl failure is an item, never an exception up
        return {"error": f"exa: {ex}"}
    items = []
    for row in (data.get("results") or []):
        url = str(row.get("url") or "")
        text = row.get("text")
        items.append({
            "title": str(row.get("title") or ""),
            "url": url,
            "source": url.split("/")[2] if url.startswith("http") else "",
            "published": str(row.get("publishedDate") or row.get("publishDate") or ""),
            "snippet": text[:_au.QUOTE_CHARS] if isinstance(text, str) else "",
        })
    return {"items": items, "stub": False}
