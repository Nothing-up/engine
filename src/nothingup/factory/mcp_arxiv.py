"""First-party zero-auth Streamable HTTP MCP wrapper for arXiv (`/api/mcp/arxiv`).

Wraps the official arXiv Atom API (`https://export.arxiv.org/api/query`) with:
- 2 ultra-lean tools (<= 120 tokens total schema): `search_papers`, `get_paper`
- Server-side TTL cache (15 min searches, 24 hr paper IDs)
- Polite rate-limit pacing between upstream arXiv calls (default 3.0s)
- Safe XML parsing (blocks DTD/entity expansion, strips Atom namespaces cleanly)
- Compact responses capped <= 1,800 chars for Ned Kelly 100M's 4K context
- Injectable `httpx.BaseTransport` for deterministic offline tests
"""

from __future__ import annotations

import json
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from typing import Any

import httpx

from nothingup.factory.mcp_server_base import McpServer, McpToolError, McpToolSpec

ARXIV_API_URL = "https://export.arxiv.org/api/query"
UPSTREAM_TIMEOUT_S = 15.0
SEARCH_CACHE_TTL_S = 15 * 60.0  # 15 minutes
PAPER_CACHE_TTL_S = 24 * 60 * 60.0  # 24 hours
DEFAULT_MIN_UPSTREAM_INTERVAL_S = 3.0
MAX_CACHE_ENTRIES = 512

_ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")
_CATEGORY_RE = re.compile(r"^[a-zA-Z-]+\.[a-zA-Z-]+$")
_KNOWN_TOP_ARCHIVES = frozenset({
    "astro-ph", "cond-mat", "cs", "econ", "eess", "gr-qc", "hep-ex", "hep-lat",
    "hep-ph", "hep-th", "math", "math-ph", "nlin", "nucl-ex", "nucl-th", "physics",
    "q-bio", "q-fin", "quant-ph", "stat",
})
_XML_UNSAFE_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)

_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
_PAPER_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

_PACE_LOCK = threading.Lock()
_LAST_UPSTREAM_CALL = 0.0
_MIN_UPSTREAM_INTERVAL_S = DEFAULT_MIN_UPSTREAM_INTERVAL_S
_TRANSPORT_OVERRIDE: httpx.BaseTransport | None = None


def set_transport_override(transport: httpx.BaseTransport | None) -> None:
    """Inject an offline `httpx.BaseTransport` for deterministic tests."""
    global _TRANSPORT_OVERRIDE
    _TRANSPORT_OVERRIDE = transport


def set_min_upstream_interval(seconds: float) -> None:
    """Adjust polite pacing interval between upstream arXiv requests (used by tests)."""
    global _MIN_UPSTREAM_INTERVAL_S
    _MIN_UPSTREAM_INTERVAL_S = max(0.0, float(seconds))


def clear_cache() -> None:
    """Clear search and paper caches and reset pacing timestamp (used by tests)."""
    global _LAST_UPSTREAM_CALL
    with _CACHE_LOCK:
        _SEARCH_CACHE.clear()
        _PAPER_CACHE.clear()
    with _PACE_LOCK:
        _LAST_UPSTREAM_CALL = 0.0


def _cache_get(cache: OrderedDict[str, tuple[float, dict[str, Any]]], key: str, ttl_s: float) -> dict[str, Any] | None:
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = cache.get(key)
        if hit is None:
            return None
        ts, val = hit
        if now - ts >= ttl_s:
            cache.pop(key, None)
            return None
        cache.move_to_end(key)
        return val


def _cache_put(cache: OrderedDict[str, tuple[float, dict[str, Any]]], key: str, value: dict[str, Any]) -> None:
    now = time.monotonic()
    with _CACHE_LOCK:
        cache[key] = (now, value)
        cache.move_to_end(key)
        while len(cache) > MAX_CACHE_ENTRIES:
            cache.popitem(last=False)


def _pace_upstream() -> None:
    global _LAST_UPSTREAM_CALL
    interval = _MIN_UPSTREAM_INTERVAL_S
    if interval <= 0.0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        wait = interval - (now - _LAST_UPSTREAM_CALL)
        if _LAST_UPSTREAM_CALL > 0.0 and wait > 0.0:
            time.sleep(wait)
        _LAST_UPSTREAM_CALL = time.monotonic()


def normalize_arxiv_id(raw_id: str) -> str:
    """Strip optional `arXiv:` prefix and validate modern or legacy arXiv ID."""
    cleaned = str(raw_id or "").strip()
    if cleaned.lower().startswith("arxiv:"):
        cleaned = cleaned[6:].strip()
    if not _ARXIV_ID_RE.match(cleaned):
        raise McpToolError(f"invalid arXiv ID: {raw_id!r}")
    return cleaned


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    return re.sub(r"\s+", " ", raw).strip()


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(0, max_len - 3)].rstrip() + "..."


def _short_id(raw_id_url: str) -> str:
    val = raw_id_url.strip().rstrip("/")
    if "/abs/" in val:
        return val.split("/abs/", 1)[1]
    return val


def _parse_atom_feed(xml_bytes: bytes) -> list[dict[str, Any]]:
    text = xml_bytes.decode("utf-8", errors="replace")
    if _XML_UNSAFE_RE.search(text):
        raise McpToolError("rejected unsafe XML payload from arXiv")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise McpToolError(f"failed to parse arXiv XML feed: {exc}") from exc

    entries: list[dict[str, Any]] = []
    for child in root:
        if _local_tag(child.tag) != "entry":
            continue
        raw_id = ""
        title = ""
        summary = ""
        published = ""
        updated = ""
        authors: list[str] = []
        categories: list[str] = []

        for elem in child:
            tag = _local_tag(elem.tag)
            if tag == "id":
                raw_id = _clean_text(elem.text)
            elif tag == "title":
                title = _clean_text(elem.text)
            elif tag == "summary":
                summary = _clean_text(elem.text)
            elif tag == "published":
                published = _clean_text(elem.text)[:10]
            elif tag == "updated":
                updated = _clean_text(elem.text)[:10]
            elif tag == "author":
                for sub in elem:
                    if _local_tag(sub.tag) == "name":
                        name = _clean_text(sub.text)
                        if name:
                            authors.append(name)
            elif tag == "category":
                term = (elem.attrib.get("term") or "").strip()
                if term and term not in categories:
                    categories.append(term)

        aid = _short_id(raw_id)
        if not aid or not title:
            continue
        entries.append(
            {
                "id": aid,
                "title": title,
                "authors": authors,
                "published": published,
                "updated": updated,
                "categories": categories,
                "summary": summary,
            }
        )
    return entries


def _fetch_atom(params: dict[str, str | int]) -> bytes:
    _pace_upstream()
    try:
        with httpx.Client(
            transport=_TRANSPORT_OVERRIDE,
            timeout=UPSTREAM_TIMEOUT_S,
            follow_redirects=True,
            headers={"User-Agent": "nothingup-arxiv-mcp/1.0 (+https://nothingup.org)"},
        ) as client:
            resp = client.get(ARXIV_API_URL, params=params)
            resp.raise_for_status()
            return resp.content
    except httpx.TimeoutException as exc:
        raise McpToolError(f"arXiv API timed out after {UPSTREAM_TIMEOUT_S:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise McpToolError(f"arXiv API error: {exc}") from exc


def _format_authors(authors: list[str]) -> str:
    if not authors:
        return ""
    if len(authors) <= 3:
        return ", ".join(authors)
    return ", ".join(authors[:3]) + " et al."


def _tool_search_papers(args: dict[str, Any]) -> dict[str, Any]:
    query = _clean_text(str(args.get("query") or ""))
    if not query:
        raise McpToolError("query is required")

    raw_cat = _clean_text(str(args.get("category") or ""))
    # Ignore free-text hallucinations like "paper" or "txt" from small models instead of returning [].
    if raw_cat and not (_CATEGORY_RE.match(raw_cat) or raw_cat.lower() in _KNOWN_TOP_ARCHIVES):
        raw_cat = ""

    try:
        limit = max(1, min(5, int(args.get("limit", 3))))
    except (TypeError, ValueError):
        limit = 3

    cache_key = f"s:{raw_cat}:{limit}:{query.lower()}"
    cached = _cache_get(_SEARCH_CACHE, cache_key, SEARCH_CACHE_TTL_S)
    if cached is not None:
        return cached

    # Sanitize and AND-join multi-word queries so arXiv matches all terms cleanly.
    terms = [t for t in re.split(r"[\s()\"']+", query) if t]
    if not terms:
        raise McpToolError("query is required")
    search_expr = " AND ".join(f"all:{t}" for t in terms)
    if raw_cat:
        search_expr = f"({search_expr}) AND cat:{raw_cat}"

    xml_bytes = _fetch_atom(
        {
            "search_query": search_expr,
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    entries = _parse_atom_feed(xml_bytes)
    selected = entries[:limit]
    result: dict[str, Any] = {"papers": []}
    for summary_cap in (280, 240, 200, 160, 120, 80, 40, 0):
        papers = []
        for e in selected:
            aid = e["id"]
            item: dict[str, Any] = {
                "id": aid,
                "title": _truncate(e["title"], 120),
                "authors": _format_authors(e["authors"]),
                "published": e["published"],
                "categories": e["categories"][:3],
                "summary": _truncate(e["summary"], summary_cap) if summary_cap > 0 else "",
                "url": f"https://arxiv.org/abs/{aid}",
                "pdf_url": f"https://arxiv.org/pdf/{aid}",
                "ar5iv_url": f"https://ar5iv.labs.arxiv.org/html/{aid}",
            }
            if summary_cap == 0:
                item.pop("summary", None)
            papers.append(item)
        candidate = {"papers": papers}
        if len(json.dumps(candidate, ensure_ascii=False)) <= 1800:
            result = candidate
            break
    else:
        papers = [
            {
                "id": e["id"],
                "title": _truncate(e["title"], 90),
                "authors": _format_authors(e["authors"]),
                "published": e["published"],
                "summary": "",
                "url": f"https://arxiv.org/abs/{e['id']}",
                "pdf_url": f"https://arxiv.org/pdf/{e['id']}",
                "ar5iv_url": f"https://ar5iv.labs.arxiv.org/html/{e['id']}",
            }
            for e in selected
        ]
        result = {"papers": papers}
    _cache_put(_SEARCH_CACHE, cache_key, result)
    return result


def _tool_get_paper(args: dict[str, Any]) -> dict[str, Any]:
    aid = normalize_arxiv_id(str(args.get("arxiv_id") or ""))
    cache_key = f"p:{aid}"
    cached = _cache_get(_PAPER_CACHE, cache_key, PAPER_CACHE_TTL_S)
    if cached is not None:
        return cached

    xml_bytes = _fetch_atom({"id_list": aid, "max_results": 1})
    entries = _parse_atom_feed(xml_bytes)
    if not entries:
        raise McpToolError(f"paper not found: {aid}")

    e = entries[0]
    paper_id = e["id"] or aid
    result = {
        "id": paper_id,
        "title": e["title"],
        "authors": e["authors"][:10],
        "published": e["published"],
        "updated": e["updated"],
        "categories": e["categories"][:5],
        "abstract": _truncate(e["summary"], 1400),
        "url": f"https://arxiv.org/abs/{paper_id}",
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
        "ar5iv_url": f"https://ar5iv.labs.arxiv.org/html/{paper_id}",
    }
    _cache_put(_PAPER_CACHE, cache_key, result)
    return result


def build_arxiv_mcp_server() -> McpServer:
    """Build the read-only cached arXiv Streamable HTTP MCP server."""
    return McpServer(
        name="arxiv",
        version="1.0.0",
        max_response_chars=1800,
        tools=[
            McpToolSpec(
                name="search_papers",
                description="Search arXiv ML/LLM research papers and preprints.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                },
                handler=_tool_search_papers,
            ),
            McpToolSpec(
                name="get_paper",
                description="Fetch arXiv paper metadata, authors, and abstract by ID.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "arxiv_id": {"type": "string"},
                    },
                    "required": ["arxiv_id"],
                },
                handler=_tool_get_paper,
            ),
        ],
    )


ARXIV_MCP_SERVER = build_arxiv_mcp_server()
