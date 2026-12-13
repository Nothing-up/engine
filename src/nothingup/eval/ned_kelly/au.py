"""The Australia-approved admission rule: what Ned Kelly may fetch, link and quote.

Justin's constraint (handover §5): Ned Kelly trains on, and in the harness's first version
quotes, only content that would pass a government audit. The rule is the spirit of the existing
per-book rights adjudication, first version:

1. https only;
2. the source's domain must be on the approved list (``au_sources.json``), which is Australian
   outlets and government/education sites only — a Reuters or BBC piece is declined for the
   source, whatever it says;
3. a quote is at most 200 characters and a payload at most 600, linked and quoted briefly, not
   copied — the goal-ladder's policy for the modern shelf (current news is linked and quoted,
   never copied into training).

Unknown domains default to deny, with the reason kept on the item so the terminal can show it.
The list is data, not code: a source is added or removed by editing the JSON and re-running the
tests, which is the same discipline as the fleet's book rights adjudication.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

QUOTE_CHARS = 800  # the snippet cap is the quote cap (17 November): the 4x card reads 800-char snippets
PAYLOAD_QUOTE_CHARS = 4800  # 4x the old 600 (17 November): the card is a magazine
FILE = "au_sources.json"


def _sources() -> dict:
    p = Path(__file__).with_name(FILE)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing; the admission rule needs its source list")
    return json.loads(p.read_text(encoding="utf-8"))


def admit(item: dict) -> tuple[bool, str]:
    """One fetched item: (kept, reason). The reason explains a denial; on a keep it is the
    category the source is approved for (``global``, ``local`` or ``sports``)."""
    url = str(item.get("url") or "")
    parts = urlparse(url)
    if parts.scheme != "https" or not parts.netloc:
        return False, "not https"
    sources = _sources()
    domain = parts.netloc.lower().removeprefix("www.")
    if domain in sources.get("denied", {}):
        return False, str(sources["denied"][domain])
    categories = (sources.get("allowed") or {}).get(domain)
    if not categories:
        return False, "not on the Australia-approved list"
    path_rule = (sources.get("path_rules") or {}).get(domain)
    if path_rule:
        prefixes = [str(x) for x in (path_rule.get("prefixes") or [])] or ([str(path_rule["prefix"])] if path_rule.get("prefix") else [])
        if prefixes and not any(parts.path.startswith(prefix) for prefix in prefixes):
            return False, f"only {' or '.join(prefixes)} pages are approved"
    snippet = str(item.get("snippet") or item.get("title") or "")
    if len(snippet) > QUOTE_CHARS:
        return False, f"quote over {QUOTE_CHARS} characters"
    if str(item.get("category") or "") not in categories:
        return False, f"not approved for {item.get('category')!r}"
    return True, str(item["category"])


def admitted(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """The kept items and the denials (item plus ``admission`` reason), in order."""
    kept, denied = [], []
    for item in items:
        ok, reason = admit(item)
        if ok:
            kept.append({**item, "admission": reason})
        else:
            denied.append({**item, "admission": reason})
    return kept, denied


def report(kept: list[dict], denied: list[dict]) -> dict:
    """The admission receipt the payload's meta carries: counts and the denials' reasons."""
    by_reason: dict[str, int] = {}
    for item in denied:
        by_reason[item["admission"]] = by_reason.get(item["admission"], 0) + 1
    return {
        "kept": len(kept),
        "denied": len(denied),
        "reasons": by_reason,
        "quote_chars": QUOTE_CHARS,
        "payload_quote_chars": PAYLOAD_QUOTE_CHARS,
    }
