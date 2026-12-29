"""FastAPI router for public site read endpoints: Museum, Held-out, Countries/Reach, Labs, Market, Decisions, Leaderboard, and Records.

Mounted by `nothingup.factory.server.create_app` so `nothingup.org` pages (`/library/museum`, `/library/held-out`,
`/countries`, `/labs`, `/open-source`, `/market`, `/decisions`, `/leaderboard`, `/leaderboard/records/*`) are served
directly from Postgres (`library.museum_*`, `metasystem.s4_*`, `metasystem.s5_*`, `fleet.*`).
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response

_CACHE_TTL_S = 60.0
_CACHE_MAX_KEYS = 256
_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, Any]] = {}


def clear_cache() -> None:
    """Clear in-process public route caches (used by tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _cached(key: str, fn) -> Any:
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and now - hit[0] < _CACHE_TTL_S:
            return hit[1]
    val = fn()
    now_set = time.monotonic()
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX_KEYS:
            expired = [k for k, (ts, _v) in _CACHE.items() if now_set - ts >= _CACHE_TTL_S]
            for k in expired:
                _CACHE.pop(k, None)
            if len(_CACHE) >= _CACHE_MAX_KEYS:
                oldest = sorted(_CACHE.items(), key=lambda kv: kv[1][0])[: max(1, _CACHE_MAX_KEYS // 4)]
                for k, _ in oldest:
                    _CACHE.pop(k, None)
        _CACHE[key] = (now_set, val)
    return val


async def _read_body_bounded(request: Request, limit: int) -> bytes | None:
    """Stream request body with a running byte counter; return None if limit exceeded."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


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


from nothingup.factory.public_pg_queries import (  # noqa: E402, F401
    _MUSEUM_THRESHOLD,
    _VENDOR_LAYERS,
    _charter_screen_from_pg,
    _continents_from_pg,
    _country_ai_from_pg,
    _country_notes_from_pg,
    _decision_one_from_pg,
    _decisions_page_from_pg,
    _docs_from_pg,
    _empty_fleet_leaderboard,
    _faction_leanings_from_pg,
    _faction_market_from_pg,
    _faction_registry_from_pg,
    _fleet_leaderboard_from_pg,
    _forum_trade_from_pg,
    _groupings_from_pg,
    _hub_categories_from_pg,
    _j,
    _lab_detail_from_pg,
    _lab_row_to_house,
    _labs_from_pg,
    _ladder_from_pg,
    _model_approaches_from_pg,
    _model_market_from_pg,
    _museum_from_pg,
    _overlays_from_pg,
    _reach_index_from_pg,
    _session,
    _startups_from_pg,
    _vendors_from_pg,
)

# --------------------------------------------------------------------------------------------------- Router


def build_public_router(*, local_mode: bool = False) -> APIRouter:
    """Build the FastAPI router serving public Museum, Held-out, Countries/Reach, Labs, Market, Decisions, and Leaderboard APIs."""
    router = APIRouter(tags=["public"], default_response_class=_FiniteJSONResponse)

    # ---- Museum (/library/museum) ----

    @router.get("/api/museum")
    async def api_museum() -> dict[str, Any]:
        if local_mode:
            return {
                "name": "Sleeper Service",
                "source": "UNESCO Memory of the World",
                "threshold": _MUSEUM_THRESHOLD,
                "wings": [],
                "exhibits": [],
                "lenders": [],
                "counts": {"wings": 0, "exhibits": 0, "lenders": 0, "sealed": 0},
            }
        return await asyncio.to_thread(_cached, "public:museum", _museum_from_pg)

    @router.get("/api/museum/text")
    async def api_museum_text(key: str = Query(..., min_length=1)) -> dict[str, Any]:
        raise HTTPException(status_code=404, detail=f"No museum companion text available for {key!r}")

    # ---- Held-out (/library/held-out) ----

    @router.get("/api/heldout")
    async def api_heldout() -> dict[str, Any]:
        from nothingup.eval import heldout

        return await asyncio.to_thread(_cached, "public:heldout", heldout.sets)

    @router.get("/api/heldout_items")
    async def api_heldout_items(
        key: str = Query(..., min_length=1),
        q: str = Query(default=""),
        kind: str = Query(default=""),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        from nothingup.eval import heldout

        return await asyncio.to_thread(heldout.items, key, q, kind, offset, limit)

    # ---- Leaderboard, World Records, Ladder & Passports (/leaderboard) ----

    @router.get("/api/records")
    async def api_records() -> dict[str, Any]:
        if local_mode:
            return {"records": [], "class": None, "as_of": None}
        from nothingup.viable.s4_intelligence import record_book

        return await asyncio.to_thread(_cached, "public:records", record_book.payload)

    @router.get("/api/fleet/leaderboard")
    async def api_fleet_leaderboard() -> dict[str, Any]:
        if local_mode:
            return _empty_fleet_leaderboard()
        return await asyncio.to_thread(_cached, "public:fleet_leaderboard", _fleet_leaderboard_from_pg)

    @router.get("/api/leaderboard")
    async def api_leaderboard() -> dict[str, Any]:
        if local_mode:
            return {"rows": [], "classes": [], "benchmarks": [], "summary": _empty_fleet_leaderboard()["summary"]}
        data = await asyncio.to_thread(_cached, "public:fleet_leaderboard", _fleet_leaderboard_from_pg)
        return {"rows": data["scores"], "models": data["models"], "benchmarks": data["benchmarks"], "summary": data["summary"]}

    @router.get("/api/ladder")
    async def api_ladder() -> dict[str, Any]:
        if local_mode:
            return {
                "rungs": [],
                "runs": [],
                "queue": [],
                "external": [],
                "foreign": [],
                "labs": [],
            }
        return await asyncio.to_thread(_cached, "public:ladder", _ladder_from_pg)

    @router.get("/api/smoking_qwen")
    async def api_smoking_qwen() -> dict[str, Any]:
        if local_mode:
            return {"points": [], "references": [], "forecast": None}
        from nothingup.eval import smoking_qwen

        return await asyncio.to_thread(_cached, "public:smoking_qwen", smoking_qwen.payload)

    @router.get("/api/passports")
    async def api_passports(preset: str = Query(default="")) -> dict[str, Any]:
        if local_mode:
            return {"preset": preset, "passports": []}
        from nothingup.viable import passport

        return await asyncio.to_thread(passport.listing, preset)

    @router.get("/api/passport")
    async def api_passport(run: str = Query(..., min_length=1)) -> dict[str, Any]:
        if local_mode:
            raise HTTPException(status_code=404, detail=f"no passport for {run}")
        from nothingup.viable import passport

        try:
            return await asyncio.to_thread(passport.for_run, run)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/passport_books")
    async def api_passport_books(run: str = Query(..., min_length=1)) -> dict[str, Any]:
        if local_mode:
            raise HTTPException(status_code=404, detail=f"no passport for {run}")
        from nothingup.viable import passport

        try:
            return await asyncio.to_thread(passport.books_of, run)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/voyage_page")
    async def api_voyage_page(run: str = Query(..., min_length=1)) -> dict[str, Any]:
        if local_mode:
            raise HTTPException(status_code=404, detail=f"no voyage {run}")
        from nothingup.viable import passport

        try:
            return await asyncio.to_thread(passport.voyage, run)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ---- Countries, Labs, Open Source & Market (/countries, /labs, /open-source, /market) ----

    @router.get("/api/groupings")
    async def api_groupings() -> dict[str, Any]:
        if local_mode:
            return {"alliances": [], "unaligned": {"name": "Unaligned", "full": "Unaligned", "about": ""}}
        return await asyncio.to_thread(_cached, "public:groupings", _groupings_from_pg)

    @router.get("/api/forum-trade")
    async def api_forum_trade() -> dict[str, Any]:
        if local_mode:
            return {"forums": {}}
        return await asyncio.to_thread(_cached, "public:forum_trade", _forum_trade_from_pg)

    @router.get("/api/country-ai")
    async def api_country_ai() -> dict[str, Any]:
        if local_mode:
            return {"chips_subs": [], "models_subs": [], "countries": {}}
        return await asyncio.to_thread(_cached, "public:country_ai", _country_ai_from_pg)

    @router.get("/api/country-notes")
    async def api_country_notes() -> dict[str, Any]:
        if local_mode:
            return {}
        return await asyncio.to_thread(_cached, "public:country_notes", _country_notes_from_pg)

    @router.get("/api/faction-registry")
    async def api_faction_registry() -> dict[str, Any]:
        if local_mode:
            return {"factions": []}
        return await asyncio.to_thread(_cached, "public:faction_registry", _faction_registry_from_pg)

    @router.get("/api/faction-leanings")
    async def api_faction_leanings() -> dict[str, Any]:
        if local_mode:
            return {}
        return await asyncio.to_thread(_cached, "public:faction_leanings", _faction_leanings_from_pg)

    @router.get("/api/faction-market")
    async def api_faction_market() -> dict[str, Any]:
        if local_mode:
            return {"funding": {}, "houses": []}
        return await asyncio.to_thread(_cached, "public:faction_market", _faction_market_from_pg)

    @router.get("/api/hub-categories")
    async def api_hub_categories() -> dict[str, Any]:
        if local_mode:
            return {"categories": []}
        return await asyncio.to_thread(_cached, "public:hub_categories", _hub_categories_from_pg)

    @router.get("/api/continents")
    async def api_continents() -> dict[str, Any]:
        if local_mode:
            return {"continents": []}
        return await asyncio.to_thread(_cached, "public:continents", _continents_from_pg)

    @router.get("/api/overlays")
    async def api_overlays() -> dict[str, Any]:
        if local_mode:
            return {"overlays": []}
        return await asyncio.to_thread(_cached, "public:overlays", _overlays_from_pg)

    @router.get("/api/labs")
    async def api_labs() -> dict[str, Any]:
        if local_mode:
            return {"as_of": "", "as_of_label": "", "houses": [], "next": []}
        return await asyncio.to_thread(_cached, "public:labs", _labs_from_pg)

    @router.get("/api/lab")
    async def api_lab(lab: str = Query(..., min_length=1)) -> dict[str, Any]:
        if local_mode:
            raise HTTPException(status_code=404, detail=f"no lab {lab!r}")
        got = await asyncio.to_thread(_lab_detail_from_pg, lab)
        if got is None:
            raise HTTPException(status_code=404, detail=f"no lab {lab!r}")
        return got

    @router.get("/api/reach_index")
    async def api_reach_index() -> dict[str, Any]:
        if local_mode:
            return {"labs": [], "models": []}
        return await asyncio.to_thread(_cached, "public:reach_index", _reach_index_from_pg)

    @router.get("/api/model-approaches")
    async def api_model_approaches() -> dict[str, Any]:
        if local_mode:
            return {"models": []}
        return await asyncio.to_thread(_cached, "public:model_approaches", _model_approaches_from_pg)

    @router.get("/api/charter-screen/{screen_id}")
    async def api_charter_screen(screen_id: str) -> dict[str, Any]:
        if local_mode:
            return {}
        return await asyncio.to_thread(
            _cached,
            f"public:charter_screen:{screen_id}",
            lambda: _charter_screen_from_pg(screen_id),
        )

    @router.get("/api/charter/{size}/live-status")
    async def api_charter_live_status(size: str):
        from fastapi.responses import JSONResponse

        from nothingup.viable import charter_api

        if local_mode:
            return {
                "available": False,
                "reason": "local_mode",
                "charter": size,
                "version": None,
                "launch_id": None,
                "stage": None,
                "state": "unavailable",
                "claims": [],
                "stages": [],
                "scores": {},
            }
        payload = await asyncio.to_thread(charter_api.live_status, size)
        if not payload.get("available"):
            return JSONResponse(payload, status_code=503)
        return payload

    @router.get("/api/flagship/claims")
    async def api_flagship_claims(size: str = Query(default="100m")):
        return await api_charter_live_status(size)

    @router.get("/api/flagship/checkpoints")
    async def api_flagship_checkpoints(size: str = Query(default="100m")) -> dict[str, Any]:
        from nothingup.viable import charter_api

        if local_mode:
            return await asyncio.to_thread(charter_api.flagship_checkpoints, size)
        return await asyncio.to_thread(
            _cached,
            f"public:flagship_checkpoints:{size}",
            lambda: charter_api.flagship_checkpoints(size),
        )

    @router.options("/api/mcp/public-proxy")
    async def api_mcp_public_proxy_options():
        from nothingup.factory.mcp_server_base import CORS_HEADERS

        return Response(status_code=204, headers=CORS_HEADERS)

    @router.post("/api/mcp/public-proxy")
    async def api_mcp_public_proxy(request: Request, url: str = Query(..., min_length=1)):
        from nothingup.factory.deps import client_ip as _resolve_client_ip
        from nothingup.factory.mcp_server_base import CORS_HEADERS
        from nothingup.factory.public_mcp_proxy import (
            MAX_REQUEST_BYTES,
            ProxyError,
            relay_public_mcp,
        )

        raw_body = await _read_body_bounded(request, MAX_REQUEST_BYTES)
        if raw_body is None:
            return JSONResponse(
                {"detail": f"request body exceeds {MAX_REQUEST_BYTES} bytes limit"},
                status_code=413,
                headers=CORS_HEADERS,
            )
        client_ip = _resolve_client_ip(request) or "unknown"
        try:
            res = await asyncio.to_thread(
                relay_public_mcp,
                target_url=url,
                raw_body=raw_body,
                inbound_headers=dict(request.headers),
                client_ip=client_ip,
            )
        except ProxyError as exc:
            return JSONResponse(
                {"detail": exc.detail},
                status_code=exc.status_code,
                headers=CORS_HEADERS,
            )
        return Response(
            content=res.body,
            status_code=res.status_code,
            headers={**res.headers, **CORS_HEADERS},
        )

    @router.options("/api/mcp/nothingup")
    async def api_mcp_nothingup_options():
        from nothingup.factory.mcp_nothingup import NOTHINGUP_MCP_SERVER

        return NOTHINGUP_MCP_SERVER.handle_options()

    @router.post("/api/mcp/nothingup")
    async def api_mcp_nothingup_post(request: Request):
        from nothingup.factory.deps import client_ip as _resolve_client_ip
        from nothingup.factory.mcp_nothingup import handle_post as _handle_nothingup_mcp
        from nothingup.factory.public_mcp_proxy import MAX_REQUEST_BYTES

        raw_body = await _read_body_bounded(request, MAX_REQUEST_BYTES)
        if raw_body is None:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        ip = _resolve_client_ip(request) or "unknown"
        return await asyncio.to_thread(_handle_nothingup_mcp, raw_body, client_ip=ip, local_mode=local_mode)

    @router.options("/api/mcp/arxiv")
    async def api_mcp_arxiv_options():
        from nothingup.factory.mcp_arxiv import ARXIV_MCP_SERVER

        return ARXIV_MCP_SERVER.handle_options()

    @router.post("/api/mcp/arxiv")
    async def api_mcp_arxiv_post(request: Request):
        from nothingup.factory.deps import client_ip as _resolve_client_ip
        from nothingup.factory.mcp_arxiv import ARXIV_MCP_SERVER
        from nothingup.factory.public_mcp_proxy import MAX_REQUEST_BYTES

        raw_body = await _read_body_bounded(request, MAX_REQUEST_BYTES)
        if raw_body is None:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        ip = _resolve_client_ip(request) or "unknown"
        return await asyncio.to_thread(ARXIV_MCP_SERVER.handle_post, raw_body, client_ip=ip)

    @router.get("/api/model-market")
    async def api_model_market() -> dict[str, Any]:
        if local_mode:
            return {"verticals": [], "functions": [], "who_pays": [], "models": []}
        return await asyncio.to_thread(_cached, "public:model_market", _model_market_from_pg)

    @router.get("/api/vendors")
    async def api_vendors(country: str = Query(default="")) -> dict[str, Any]:
        if local_mode:
            return {
                "as_of": "",
                "country": country.lower(),
                "country_name": country.upper(),
                "layers": [{"key": k, "label": lbl, "blurb": blurb, "count": 0} for k, lbl, blurb in _VENDOR_LAYERS],
                "makers": 0,
                "sellers": 0,
                "stands_on": [],
                "vendors": [],
            }
        return await asyncio.to_thread(_vendors_from_pg, country)

    @router.get("/api/startups")
    async def api_startups(country: str = Query(default="")) -> dict[str, Any]:
        if local_mode:
            return {"startups": []}
        return await asyncio.to_thread(_startups_from_pg, country)

    @router.get("/api/docs")
    async def api_docs() -> dict[str, Any]:
        if local_mode:
            return {}
        return await asyncio.to_thread(_cached, "public:docs", _docs_from_pg)

    @router.get("/api/icons")
    async def api_icons() -> dict[str, Any]:
        if local_mode:
            return {"icons": []}
        docs = await asyncio.to_thread(_cached, "public:docs", _docs_from_pg)
        icons = docs.get("icons")
        if isinstance(icons, dict) and "icons" in icons:
            return icons
        return {"icons": icons if isinstance(icons, list) else []}

    # ---- Decisions (/decisions) ----

    @router.get("/api/decisions")
    async def api_decisions(
        q: str = Query(default=""),
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        if local_mode:
            return {"book": {"title": "Decisions", "intro": "", "updated_at": None}, "count": 0, "entries": []}
        return await asyncio.to_thread(_decisions_page_from_pg, q, limit, offset)

    @router.get("/api/decisions/{slug}")
    async def api_decision_one(slug: str) -> dict[str, Any]:
        if local_mode:
            raise HTTPException(status_code=404, detail=f"no decision {slug!r}")
        row = await asyncio.to_thread(_decision_one_from_pg, slug)
        if row is None:
            raise HTTPException(status_code=404, detail=f"no decision {slug!r}")
        return row

    return router
