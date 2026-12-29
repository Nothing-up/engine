"""FastAPI router for the Library wings, rooms, sources, and book reader (`/api/library/*`, `/api/book*`, `/api/wings*`).

Mounted by `nothingup.factory.server.create_app`:
  - `GET /api/library/tree`       — all five wings, their 25 rooms, bookcases, counts, and unsorted sources
  - `GET /api/library/room`       — one room's bookcases, sources, and filter facet counts
  - `GET /api/library/room_books` — paginated, filtered book rows for a wing, room, or bookcase
  - `GET /api/library/search`     — titles and authors across every wing, each book once
  - `GET /api/library_sources`    — source catalogue (publishers, licences, provenance)
  - `GET /api/library/summary`    — per-source and per-language document/word counts
  - `GET /api/book`               — chunked book text with licence/research-only gating
  - `GET /api/book/chapters`      — detected chapter offsets for a book
  - `GET /api/book/epub`          — Kindle EPUB export when rights permit
  - `GET /api/wings`, `/api/wings/library`, `/api/wing`, `/api/collection_books`, `/api/library`, `/api/library_summary`
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from nothingup.corpus import library_rooms, library_sources, library_tree
from nothingup.kernel.errors import NotFound


def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


class _FiniteJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(_finite(content), default=str).encode()

_CACHE_TTL_S = 300.0
_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, Any]] = {}
_REFRESHING: set[str] = set()


def clear_cache() -> None:
    """Clear in-process Library read caches (used by tests and after room placement)."""
    with _CACHE_LOCK:
        _CACHE.clear()
        _REFRESHING.clear()


def _refresh_bg(key: str, fn) -> None:
    try:
        val = fn()
        with _CACHE_LOCK:
            _CACHE[key] = (time.monotonic(), val)
    except Exception:  # noqa: BLE001
        pass
    finally:
        with _CACHE_LOCK:
            _REFRESHING.discard(key)


def _cached(key: str, fn) -> Any:
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit:
            if now - hit[0] < _CACHE_TTL_S:
                return hit[1]
            # Stale-while-revalidate: serve the cached answer immediately and refresh in the background
            if key not in _REFRESHING:
                _REFRESHING.add(key)
                threading.Thread(target=_refresh_bg, args=(key, fn), daemon=True).start()
            return hit[1]
    val = fn()
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), val)
    return val


def _empty_licence_counts() -> dict[str, int]:
    return {k: 0 for k in library_rooms.LICENCE_GROUPS}


def _empty_licence_metrics() -> dict[str, Any]:
    return {
        "licence": _empty_licence_counts(),
        "licence_chars": _empty_licence_counts(),
        "commercial_chars": 0,
        "research_chars": 0,
        "tokens": 0,
        "commercial_tokens": 0,
        "research_tokens": 0,
    }


def _empty_tree() -> dict[str, Any]:
    """Static empty tree built from `library_tree.TREE` for local/standalone mode without Postgres."""
    doc = library_tree.tree_document()
    wings = []
    for w in doc["wings"]:
        rooms = [
            {
                "key": r["key"],
                "name": r["name"],
                "about": r["about"],
                "documents": 0,
                "chars": 0,
                **_empty_licence_metrics(),
                "bookcases": [
                    {
                        "key": b["key"],
                        "name": b["name"],
                        "documents": 0,
                        "chars": 0,
                        **_empty_licence_metrics(),
                    }
                    for b in r["bookcases"]
                ],
            }
            for r in w["rooms"]
        ]
        wings.append(
            {
                "key": w["key"],
                "name": w["name"],
                "about": w["about"],
                "rooms": rooms,
                "documents": 0,
                "chars": 0,
                **_empty_licence_metrics(),
            }
        )
    return {
        "wings": wings,
        "library": {"documents": 0, "placed_documents": 0, "awaiting_documents": 0},
        "licence_labels": {k: v[1] for k, v in library_rooms.LICENCE_GROUPS.items()},
        "unsorted": [],
    }


def _empty_facets() -> dict[str, Any]:
    return {
        "licence": [
            {"value": k, "label": v[1], "documents": 0, "chars": 0, "on": False}
            for k, v in library_rooms.LICENCE_GROUPS.items()
        ],
        "by": [
            {"value": k, "label": v, "documents": 0, "chars": 0, "on": False}
            for k, v in library_rooms.BY_LABELS.items()
        ],
        "land": [
            {"value": k, "label": v, "documents": 0, "chars": 0, "on": False}
            for k, v in library_rooms.LAND_LABELS.items()
        ],
        "language": [],
        "source": [],
        "year": {
            "dated": 0,
            "documents": 0,
            "min": None,
            "max": None,
            "note": "the year a book was published is recorded for only some books; a year filter keeps those",
        },
        "documents": 0,
        "chars": 0,
        "volumes": 0,
    }


def _find_local_scope(wing: str, room: str | None = None, bookcase: str | None = None) -> tuple[dict, dict | None, dict | None]:
    doc = library_tree.tree_document()
    w = next((x for x in doc["wings"] if x["key"] == wing), None)
    if w is None:
        have = ", ".join(x["key"] for x in doc["wings"])
        raise NotFound(f"no wing {wing!r}; the wings are {have}")
    r = c = None
    if room:
        r = next((x for x in w["rooms"] if x["key"] == room), None)
        if r is None:
            have = ", ".join(x["key"] for x in w["rooms"])
            raise NotFound(f"no room {room!r} in {wing}; its rooms are {have}")
    if bookcase:
        if not r:
            raise ValueError("a bookcase is asked for with its room")
        c = next((x for x in r["bookcases"] if x["key"] == bookcase), None)
        if c is None:
            raise NotFound(f"no bookcase {bookcase!r} in {wing}/{room}")
    return w, r, c


def _summary_from_pg() -> dict[str, Any]:
    """Fast SQL aggregation over `library.documents` producing the `/api/library/summary` digest shape."""
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select source, coalesce(nullif(language, ''), 'en') as language, "
                    "count(*) as books, coalesce(sum(chars), 0) as chars "
                    "from library.documents "
                    "where coalesce(set, '') <> 'repacked-legacy' "
                    "group by 1, 2"
                )
            )
            .mappings()
            .all()
        )
    source_counts: dict[str, dict[str, int]] = {}
    lang_totals: dict[str, dict[str, Any]] = {}
    lang_stages: dict[str, dict[str, dict[str, int]]] = {}
    total_books = 0
    total_words = 0

    def _stage_of(src: str) -> str:
        if src in ("openmathreasoning", "tinygsm"):
            return "reasoning"
        if src in ("hermes-function-calling", "reasoning-traces"):
            return "tools"
        if src == "smol-smoltalk":
            return "chat"
        return "pretrain"

    for r in rows:
        src = str(r["source"] or "local")
        lang = str(r["language"] or "en")
        n = int(r["books"] or 0)
        w = round(int(r["chars"] or 0) / 5.7)
        total_books += n
        total_words += w

        sc = source_counts.setdefault(src, {"books": 0, "words": 0})
        sc["books"] += n
        sc["words"] += w

        ls = lang_totals.setdefault(
            lang,
            {"code": lang, "books": 0, "words": 0, "kinds": 0, "from": None, "to": None},
        )
        ls["books"] += n
        ls["words"] += w

        st = lang_stages.setdefault(
            lang,
            {
                "pretrain": {"books": 0, "words": 0},
                "reasoning": {"books": 0, "words": 0},
                "tools": {"books": 0, "words": 0},
                "chat": {"books": 0, "words": 0},
            },
        )
        bucket = st[_stage_of(src)]
        bucket["books"] += n
        bucket["words"] += w

    language_stats = sorted(lang_totals.values(), key=lambda x: (-x["books"], x["code"]))
    return {
        "book_count": total_books,
        "book_words": total_words,
        "source_counts": source_counts,
        "language_stats": language_stats,
        "language_stages": lang_stages,
        "languages": dict(library_rooms.LANGUAGE_LABELS),
        "branches": [],
        "branches_stored": False,
        "sizes": [],
        "fields": [],
        "collections": [],
        "kinds": {},
        "voices": {},
        "year": {},
        "fingerprint": "",
        "selection_keys": [],
    }


def _book_slice(book_id: str, offset: int = 0, length: int = 20000) -> dict[str, Any]:
    """Read a slice of a registered book's text (local drive or cloud Parquet copy)."""
    from nothingup.corpus import manifest
    from nothingup.corpus.sources import load_text

    book = manifest.get(book_id)
    if book is None:
        raise LookupError(f"no book {book_id}")
    raw_text = load_text(book_id)
    if book.source in ("australian-web-1b", "australian-web-5b"):
        from nothingup.corpus.sources import open_corpus

        raw_text = open_corpus.credited(book.source, book_id, raw_text)
    off = max(0, min(int(offset), len(raw_text)))
    span = max(1000, min(int(length), 1_000_000))
    return {
        "book_id": book_id,
        "title": book.title,
        "author": book.author,
        "language": book.language,
        "chars": len(raw_text),
        "offset": off,
        "text": raw_text[off : off + span],
    }


def _book_read(book_id: str, offset: int = 0, length: int = 20000, research: int = 0) -> dict[str, Any]:
    """Read a book with fail-closed register licence & research-only confirmation gating."""
    from nothingup.corpus import library_cloud, manifest

    try:
        r = library_cloud.rights(book_id)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"rights check unavailable for {book_id}") from exc
    if r and not r.get("readable"):
        raise PermissionError(
            f"{book_id}'s rights ({r.get('reader_label') or r.get('licence') or 'none recorded'}) "
            "do not let the site show it"
        )
    research_only = bool(r and r.get("research_only"))
    licence = (
        {"licence": r.get("licence"), "rights_label": r.get("reader_label"), "licence_url": r.get("url")}
        if r
        else {}
    )
    if research_only and not int(research or 0):
        book = manifest.get(book_id)
        if book is None:
            raise LookupError(f"no book {book_id}")
        return {
            "book_id": book_id,
            "title": book.title,
            "author": book.author,
            "chars": 0,
            "offset": 0,
            "text": "",
            "research_only": True,
            "confirm": True,
            **licence,
        }
    return {**_book_slice(book_id, offset, length), "research_only": research_only, **licence}


def _book_chapters(book_id: str) -> dict[str, Any]:
    """Detect chapter offsets for a readable book with fail-closed rights gating."""
    from nothingup.corpus import chapters, library_cloud

    try:
        r = library_cloud.rights(book_id)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"rights check unavailable for {book_id}") from exc
    if r and not r.get("readable"):
        raise PermissionError(
            f"{book_id}'s rights ({r.get('reader_label') or r.get('licence') or 'none recorded'}) "
            "do not let the site show it"
        )
    if r and r.get("research_only"):
        return {"book_id": book_id, "chars": 0, "body": [0, 0], "chapters": []}

    first = _book_slice(book_id, 0, 1_000_000)
    chars = int(first["chars"])
    parts = [first["text"]]
    at = len(first["text"])
    while at < chars:
        chunk = _book_slice(book_id, at, 1_000_000)
        if not chunk["text"]:
            break
        parts.append(chunk["text"])
        at += len(chunk["text"])
    full_text = "".join(parts)
    found = chapters.find(full_text)
    return {
        "book_id": book_id,
        "chars": chars,
        "body": [0, chars],
        "chapters": found,
    }


def _enrich_sources(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        pk = r.get("publisher_key") or ""
        out.append({**r, "publisher_href": f"/labs/{pk}" if pk else ""})
    return out


def build_library_router(*, local_mode: bool = False) -> APIRouter:
    """Build the FastAPI router for all public Library, Wing, Source, and Book Reader endpoints."""
    router = APIRouter(tags=["library"], default_response_class=_FiniteJSONResponse)

    # ---- Wings, Rooms, Bookcases (/library, /library/<wing>, /library/<wing>/<room>) ----

    @router.get("/api/library/tree")
    async def api_library_tree() -> dict[str, Any]:
        if local_mode:
            return _empty_tree()
        return await asyncio.to_thread(_cached, "library:tree", library_rooms.tree)

    @router.get("/api/library/room")
    async def api_library_room(
        request: Request,
        wing: str = Query(..., min_length=1),
        room: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        q = dict(request.query_params)
        if local_mode:
            try:
                w, r, _ = _find_local_scope(wing, room)
            except NotFound as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            assert r is not None
            return {
                "wing": {"key": w["key"], "name": w["name"], "about": w["about"]},
                "room": {"key": r["key"], "name": r["name"], "about": r["about"]},
                "bookcases": [
                    {
                        "key": b["key"],
                        "name": b["name"],
                        "documents": 0,
                        "chars": 0,
                        "staging": b["key"] == "general-shelf",
                    }
                    for b in r["bookcases"]
                ],
                "sources": [],
                "facets": _empty_facets(),
            }
        try:
            return await asyncio.to_thread(library_rooms.room, wing, room, q)
        except NotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/library/room_books")
    async def api_library_room_books(
        request: Request,
        wing: str = Query(..., min_length=1),
        room: str | None = Query(default=None),
        bookcase: str | None = Query(default=None),
    ) -> dict[str, Any]:
        q = dict(request.query_params)
        if local_mode:
            try:
                _find_local_scope(wing, room or None, bookcase or None)
            except NotFound as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            sort = (q.get("sort") or "title").strip() or "title"
            order = "desc" if (q.get("order") or "").lower() == "desc" else "asc"
            offset = max(0, int(q.get("offset") or 0))
            limit = min(library_rooms.LIMIT_MAX, max(1, int(q.get("limit") or 50)))
            return {
                "total": 0,
                "offset": offset,
                "limit": limit,
                "sort": sort,
                "order": order,
                "books": [],
                "facets": _empty_facets(),
            }
        try:
            return await asyncio.to_thread(
                library_rooms.books, wing, room or None, bookcase or None, q
            )
        except NotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/library/search")
    async def api_library_search(
        q: str = Query(..., min_length=1),
        limit: int = Query(default=50, ge=1, le=library_rooms.SEARCH_LIMIT_MAX),
        offset: int = Query(default=0, ge=0, le=library_rooms.SEARCH_CAP + library_rooms.SEARCH_TITLE_CAP),
    ) -> dict[str, Any]:
        if local_mode:
            return {
                "q": " ".join(q.split()),
                "total": 0,
                "total_capped": False,
                "offset": offset,
                "limit": limit,
                "books": [],
            }
        try:
            return await asyncio.to_thread(library_rooms.search, q, limit, offset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except library_rooms.SearchTimeout as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # ---- Sources & Digest (/library/sources, /library/sources/<key>) ----

    @router.get("/api/library_sources")
    async def api_library_sources() -> dict[str, Any]:
        rows = await asyncio.to_thread(library_sources.rows)
        return {"sources": _enrich_sources(rows)}

    @router.get("/api/library/summary")
    async def api_library_summary() -> dict[str, Any]:
        if local_mode:
            return {
                "book_count": 0,
                "book_words": 0,
                "source_counts": {},
                "language_stats": [],
                "language_stages": {},
                "languages": dict(library_rooms.LANGUAGE_LABELS),
                "branches": [],
                "branches_stored": False,
                "sizes": [],
                "fields": [],
                "collections": [],
                "kinds": {},
                "voices": {},
                "year": {},
                "fingerprint": "",
                "selection_keys": [],
            }
        return await asyncio.to_thread(_cached, "library:summary", _summary_from_pg)

    # ---- Book Reader & Kindle Export (/api/book, /api/book/chapters, /api/book/epub) ----

    @router.get("/api/book")
    async def api_book(
        id: str = Query(..., min_length=1),  # noqa: A002
        offset: int = Query(default=0, ge=0),
        length: int = Query(default=20000, ge=1, le=1_000_000),
        research: int = Query(default=0),
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(_book_read, id, offset, length, research)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (LookupError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.get("/api/book/chapters")
    async def api_book_chapters(id: str = Query(..., min_length=1)) -> dict[str, Any]:  # noqa: A002
        try:
            return await asyncio.to_thread(_book_chapters, id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (LookupError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.get("/api/book/epub")
    async def api_book_epub(id: str = Query(..., min_length=1)) -> Response:  # noqa: A002
        from nothingup.corpus import library_books

        try:
            data, meta = await asyncio.to_thread(library_books.epub, id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (TypeError, RuntimeError) as exc:
            raise HTTPException(status_code=501, detail=f"EPUB export unavailable: {exc}") from exc
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(meta.get("title") or "")).strip("-") or "book"
        return Response(
            content=data,
            media_type="application/epub+zip",
            headers={"Content-Disposition": f'attachment; filename="{slug}.epub"'},
        )

    # ---- Wings, Shelves & Collections (/library/wings, /library/wings/<key>) ----

    @router.get("/api/wings")
    async def api_wings() -> dict[str, Any]:
        from nothingup.corpus import wings

        try:
            return await asyncio.to_thread(_cached, "library:wings", wings.index)
        except FileNotFoundError:
            return {"wings": []}

    @router.get("/api/wings/library")
    async def api_wings_library() -> dict[str, Any]:
        from nothingup.corpus import library_doc

        try:
            return await asyncio.to_thread(_cached, "library:wings_doc", library_doc.view)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Library document not found: {exc}") from exc

    @router.get("/api/wing")
    async def api_wing(key: str = Query(default="")) -> dict[str, Any]:
        from nothingup.corpus import wings

        try:
            return await asyncio.to_thread(wings.wing, key)
        except (LookupError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/collection_books")
    async def api_collection_books(
        request: Request,
        list_path: str = Query(..., alias="list", min_length=1),
    ) -> dict[str, Any]:
        from nothingup.corpus import library_books

        q = dict(request.query_params)
        try:
            return await asyncio.to_thread(
                library_books.books,
                list_path,
                offset=int(q.get("offset") or 0),
                limit=int(q.get("limit") or 50),
                q=q.get("q") or "",
                sort=q.get("sort") or "",
                order=q.get("order") or "asc",
            )
        except (LookupError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/library")
    async def api_library() -> dict[str, Any]:
        from nothingup.corpus import library

        try:
            shelves = await asyncio.to_thread(_cached, "library:shelves", library.payload)
            return {"shelves": shelves}
        except FileNotFoundError:
            return {"shelves": []}

    @router.get("/api/library_summary")
    async def api_library_summary_path(path: str = Query(..., min_length=1)) -> dict[str, Any]:
        from pathlib import Path

        from nothingup.corpus import library
        from nothingup.kernel import paths

        raw = str(path or "").strip()
        rel = Path(raw)
        if not raw or rel.is_absolute() or ".." in rel.parts or "\x00" in raw:
            raise HTTPException(status_code=400, detail="invalid library list path")
        lists_root = (paths.ships_dir() / "lists").resolve()
        # Accept either "foo.jsonl" or "lists/foo.jsonl" / "ships/lists/foo.jsonl" normalized inside ships/lists.
        if rel.parts[:2] == ("ships", "lists"):
            rel = Path(*rel.parts[2:])
        elif rel.parts[:1] == ("lists",):
            rel = Path(*rel.parts[1:])
        resolved = (lists_root / rel).resolve()
        if not resolved.is_relative_to(lists_root) or not resolved.exists():
            raise HTTPException(status_code=404, detail="library list not found")
        try:
            return await asyncio.to_thread(library.summary, str(resolved))
        except (LookupError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
