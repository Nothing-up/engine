"""Unified FastAPI server for Nothing Up Factory (shared by Web, Mac/PC Tauri Desktop, and TUI).

Every `/api/factory/*` route works identically in:
  - **Local / Standalone mode** (`local_mode=True` or `NOTHINGUP_LOCAL=1`): backed by local SQLite
    (`factory.sqlite`), zero Postgres required, auto-authenticated local operator session.
  - **Cloud / Server mode** (`local_mode=False`): backed by Postgres (`NOTHINGUP_PG`), full multi-user RBAC.
"""

from __future__ import annotations

import asyncio
import hmac
import os
import re
import sys
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nothingup import __version__
from nothingup.app.dash.routes import _router
from nothingup.app.dash.routes import factory as factory_routes
from nothingup.factory.capabilities import (
    EXPERIMENT_AXES,
    get_capabilities,
    render_openshell_policy_yaml,
)
from nothingup.factory.deps import resolve_caller
from nothingup.factory.hardware import probe_hardware
from nothingup.factory.smoke import run_local_smoke
from nothingup.kernel import finetune_hf, run_schema
from nothingup.kernel import spec as run_spec_mod
from nothingup.viable import content_pipelines, hf_preflight, local_desktop, pipeline_yaml


def _load_run_schema() -> dict[str, Any]:
    return run_spec_mod.schema_dict()


def _is_pg_configured() -> bool:
    return bool(os.environ.get("NOTHINGUP_PG", "").strip() or os.environ.get("THORP_PG", "").strip())


def build_experiment_plan(
    *,
    axis: str = "hull",
    ship: str = "ned-100m",
    tokens: str = "2B",
    cap_usd: float = 5.0,
    seed: int = 42,
    arms: list[str] | None = None,
) -> dict[str, Any]:
    """Build a canonical multi-arm controlled experiment plan and CLI command."""
    axis_meta = EXPERIMENT_AXES.get(axis, EXPERIMENT_AXES["hull"])
    chosen_arms = list(arms) if arms else list(axis_meta["arms"])
    cmd = (
        f"nothingup experiment --axis {axis} --ship {ship} "
        f"--tokens {tokens} --seed {seed} --cap-usd {cap_usd:g} --arms {','.join(chosen_arms)}"
    )
    return {
        "axis": axis,
        "axis_label": axis_meta["label"],
        "ship": ship,
        "tokens": tokens,
        "cap_usd": cap_usd,
        "seed": seed,
        "arms": chosen_arms,
        "command": cmd,
    }


def _configure_dash_router(*, local_mode: bool) -> None:
    """Wire `_router._RUNTIME` so `factory_routes.router` executes cleanly without the legacy server wrapper."""

    async def answered(fn, *, post: bool = False, rid: str = ""):  # noqa: ARG001
        try:
            result = await asyncio.to_thread(fn)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            # When running in local/SQLite mode, gracefully downgrade missing-Postgres failures
            # into clear local responses rather than crashing with a 500 stacktrace.
            msg = str(exc)
            if local_mode and any(tok in msg.lower() for tok in ("postgres", "psycopg", "connection refused", "nothingup_pg", "store")):
                return _router.FiniteJSONResponse(
                    content={"ok": True, "local_fallback": True, "items": [], "jobs": [], "pipelines": [], "note": msg},
                    status_code=200,
                )
            return _router.FiniteJSONResponse(content={"ok": False, "error": "request failed"}, status_code=400)
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], int):
            return _router.FiniteJSONResponse(content=result[1], status_code=result[0])
        return _router.FiniteJSONResponse(content=result, status_code=200)

    async def read_body(request: Request, limit: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                raise HTTPException(status_code=413, detail="Request body too large.")
            chunks.append(chunk)
        return b"".join(chunks)

    def q_fn(request: Request) -> dict[str, str]:
        return dict(request.query_params)

    def caller_fn(request: Request) -> str | None:
        try:
            return resolve_caller(request, local_mode=local_mode)
        except HTTPException:
            return None

    _router.configure(
        answered=answered,
        read_body=read_body,
        q_fn=q_fn,
        body_limit=16 * 1024 * 1024,
        caller_fn=caller_fn,
        local_mode=local_mode,
    )


def create_app(*, local_mode: bool | None = None, api_token: str | None = None) -> FastAPI:
    """Create the unified Nothing Up Factory FastAPI application."""
    if local_mode is None:
        env_local = os.environ.get("NOTHINGUP_LOCAL", "").strip().lower()
        local_mode = env_local in ("1", "true", "yes") or not _is_pg_configured()

    token = api_token if api_token is not None else os.environ.get("NOTHINGUP_API_TOKEN", "").strip()
    _configure_dash_router(local_mode=local_mode)

    app = FastAPI(
        title="Nothing Up Factory API",
        version=__version__,
        description="Unified Factory API serving Web, macOS/Windows/Linux Desktop (Tauri), and Textual TUI.",
        docs_url="/docs" if local_mode else None,
        redoc_url="/redoc" if local_mode else None,
        openapi_url="/openapi.json" if local_mode else None,
    )

    @app.middleware("http")
    async def request_context_and_auth(request: Request, call_next):
        request.state.rid = uuid.uuid4().hex[:12]
        if request.method == "OPTIONS":
            return await call_next(request)
        if token and request.url.path.startswith("/api/") and request.url.path != "/api/health":
            hdr = request.headers.get("x-nothingup-token", "")
            auth_hdr = request.headers.get("authorization", "")
            bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
            if not (hmac.compare_digest(hdr, token) or hmac.compare_digest(bearer, token)):
                return JSONResponse(status_code=401, content={"error": "Missing or invalid Nothing Up API token."})
        elif not local_mode and request.url.path.startswith("/api/"):
            from nothingup.app.dash import auth
            from nothingup.viable import api_keys

            path = request.url.path
            method = request.method
            auth_hdr = request.headers.get("authorization")
            authed_via_key = False
            key_user: str | None = None
            if api_keys.extract_bearer_api_key(auth_hdr):
                try:
                    info = await asyncio.to_thread(
                        auth.request_api_key_user,
                        auth_hdr,
                        method,
                        path,
                    )
                except PermissionError as exc:
                    return JSONResponse(status_code=403, content={"error": str(exc)})
                if info is None:
                    return JSONResponse(status_code=401, content={"error": "API key is invalid or revoked"})
                authed_via_key = True
                key_user = str(info.get("username") or "")
            if auth.needs_login(method, path):
                who = key_user if authed_via_key else await asyncio.to_thread(auth.request_user, request.headers.get("cookie"))
                if not who:
                    return JSONResponse(status_code=401, content={"error": "Authentication required."})
                # Default-deny mounted non-account routes to non-operators in cloud mode.
                # Unmounted paths (e.g. local-only routes in cloud mode) fall through to FastAPI 404.
                if not auth.is_account_route(method, path):
                    from starlette.routing import Match

                    route_matched = any(
                        r.matches(request.scope)[0] == Match.FULL for r in app.routes
                    )
                    if route_matched:
                        allowed_key_route = authed_via_key and auth.is_api_key_builder_route(method, path)
                        if not allowed_key_route:
                            try:
                                is_op = await asyncio.to_thread(auth.is_operator, who)
                            except Exception:  # noqa: BLE001 - fail closed when store is down/unconfigured
                                is_op = False
                            if not is_op:
                                return JSONResponse(status_code=403, content={"error": "Operator privileges required."})
        return await call_next(request)

    # Register CORSMiddleware AFTER the auth middleware so Starlette runs CORS outermost:
    # browser/WKWebView preflight OPTIONS requests from tauri://localhost succeed without
    # sending X-NothingUp-Token, and error responses still carry Access-Control headers.
    # Public zero-auth MCP endpoints (`/api/mcp/nothingup`, `/api/mcp/arxiv`) handle their
    # own open `Access-Control-Allow-Origin: *` headers so HF Space clients can call directly.
    from nothingup.factory.mcp_server_base import PUBLIC_MCP_SERVER_PATHS

    class _ScopedCORSMiddleware(CORSMiddleware):
        async def __call__(self, scope, receive, send):
            if scope["type"] == "http" and scope.get("path") in PUBLIC_MCP_SERVER_PATHS:
                await self.app(scope, receive, send)
                return
            await super().__call__(scope, receive, send)

    app.add_middleware(
        _ScopedCORSMiddleware,
        allow_origins=[
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "http://localhost:4321",
            "http://localhost:5173",
            "http://localhost:1420",
            "http://127.0.0.1:4321",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:1420",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Core status & auth ---

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "nothingup-engine",
            "version": __version__,
            "local_mode": local_mode,
        }

    if local_mode:
        @app.get("/api/login")
        def api_login_local() -> dict[str, Any]:
            return {
                "logged_in": True,
                "username": "local",
                "email": None,
                "configured": True,
                "has_passkey": False,
                "role": "owner",
                "role_label": "Local Operator",
                "monthly_credit_usd": 0,
                "orgs": [],
                "active_org_id": None,
                "needs_passkey_prompt": False,
                "local_mode": True,
            }
    else:
        from nothingup.factory.auth_routes import build_auth_router

        app.include_router(build_auth_router())

    # --- Unified Factory meta, hardware, schema, and local SQLite endpoints ---

    @app.get("/api/factory/capabilities")
    def api_factory_capabilities() -> dict[str, Any]:
        return get_capabilities(local_mode=local_mode)

    @app.get("/api/factory/schema")
    def api_factory_schema() -> dict[str, Any]:
        schema = _load_run_schema()
        templates_payload = factory_routes.api_factory_templates()
        templates = templates_payload.get("templates", []) if isinstance(templates_payload, dict) else []
        return {
            "ok": True,
            "schema_version": getattr(run_schema, "SCHEMA_VERSION", 1),
            "schema": schema,
            "templates": templates,
        }

    @app.post("/api/factory/experiment/plan")
    async def api_factory_experiment_plan(request: Request) -> dict[str, Any]:
        body = await request.json() if await request.body() else {}
        plan = build_experiment_plan(
            axis=str(body.get("axis") or "hull"),
            ship=str(body.get("ship") or "ned-100m"),
            tokens=str(body.get("tokens") or "2B"),
            cap_usd=float(body.get("cap_usd", 5.0)),
            seed=int(body.get("seed", 42)),
            arms=body.get("arms"),
        )
        if body.get("save"):
            if not local_mode:
                raise HTTPException(status_code=400, detail="Local experiment persistence is only available in local mode.")
            saved = local_desktop.save_local_job(
                run_name=f"exp-{plan['ship']}-{plan['axis']}-{int(time.time())}",
                kind="experiment-plan",
                spec=plan,
                status="planned",
            )
            return {"ok": True, "plan": plan, "job": saved}
        return {"ok": True, "plan": plan}

    @app.post("/api/factory/openshell-policy")
    async def api_factory_openshell_policy(request: Request) -> dict[str, Any]:
        body = await request.json() if await request.body() else {}
        model = str(body.get("model") or "ned-100m").strip() or "ned-100m"
        posture = str(body.get("posture") or "airgapped").strip() or "airgapped"
        return {
            "ok": True,
            "model": model,
            "posture": posture,
            "yaml": render_openshell_policy_yaml(model=model, posture=posture),
        }

    # Local-only hardware probe, smoke runner, SQLite endpoints, and overrides
    if local_mode:
        @app.get("/api/factory/hardware")
        def api_factory_hardware() -> dict[str, Any]:
            return probe_hardware()

        @app.post("/api/factory/smoke")
        async def api_factory_smoke(request: Request) -> dict[str, Any]:
            body = await request.json() if await request.body() else {}
            try:
                steps = int(body.get("steps", 20))
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="steps must be an integer between 1 and 100.") from exc
            if not (1 <= steps <= 100):
                raise HTTPException(status_code=400, detail="steps must be between 1 and 100.")
            return await asyncio.to_thread(run_local_smoke, steps)

        @app.get("/api/factory/local/runs")
        def api_factory_local_runs() -> dict[str, Any]:
            return {"ok": True, "runs": local_desktop.list_local_jobs()}

        @app.get("/api/factory/local/pipelines")
        def api_factory_local_pipelines() -> dict[str, Any]:
            return {"ok": True, "pipelines": local_desktop.list_local_pipelines()}

        @app.post("/api/factory/local/pipelines")
        async def api_factory_local_pipelines_save(request: Request) -> dict[str, Any]:
            body = await request.json()
            yaml_text = str(body.get("yaml") or body.get("yaml_text") or "")
            try:
                parsed = pipeline_yaml.parse_pipeline_yaml(yaml_text)
            except pipeline_yaml.PipelineYamlError as exc:
                return {"ok": False, "error": str(exc), "field": exc.field}

            slug = re.sub(r"[^a-z0-9-]+", "-", parsed["name"].lower()).strip("-") or "local-pack"
            out_dir = local_desktop.default_desktop_db_path().parent / "datasets" / slug
            docs = [f"Source `{s['label']}` ({s['kind']}, rights={s['rights']})" for s in parsed["sources"]]
            canon = content_pipelines.write_canonical_jsonl(
                out_dir,
                docs,
                licence_id=parsed["licence_id"],
                posture=parsed["licence_posture"],
                vertical=parsed["vertical"],
                region=parsed["region"],
            )
            canonical_yaml = pipeline_yaml.pipeline_to_yaml(parsed)
            saved = local_desktop.save_local_pipeline(
                name=parsed["name"],
                yaml_text=canonical_yaml,
                canonical_sha256=canon["sha256"],
            )
            return {"ok": True, "pipeline": saved, "canonical": canon, "yaml": canonical_yaml}

        @app.post("/api/factory/local/hf-finetune")
        async def api_factory_local_hf_finetune(request: Request) -> dict[str, Any]:
            body = await request.json()
            repo_id = str(body.get("repo_id") or "").strip()
            license_tag = str(body.get("license_tag") or "unknown").strip()
            posture = str(body.get("posture") or "commercial").strip()
            method = str(body.get("method") or "lora").strip()
            corpus_text = str(body.get("corpus_text") or "Sample local fine-tune document.")
            multimodal_samples = body.get("multimodal_samples")
            modalities = body.get("modalities")
            train_scope = body.get("train_scope")
            execute = bool(body.get("execute", False))

            if not repo_id:
                return {"ok": False, "error": "repo_id is required."}

            slug = re.sub(r"[^a-z0-9-]+", "-", f"{repo_id.split('/')[-1]}-{method}-{int(time.time())}".lower())
            root = local_desktop.default_desktop_db_path().parent / "runs" / slug
            canon_posture = "commercial_clean" if posture == "commercial" else "research"
            if isinstance(multimodal_samples, list) and multimodal_samples:
                # Never allow caller-supplied server `source_path` in API payloads.
                def _strip_src(obj: Any) -> Any:
                    if isinstance(obj, dict):
                        return {k: _strip_src(v) for k, v in obj.items() if k not in ("source_path", "_stage_root")}
                    if isinstance(obj, list):
                        return [_strip_src(v) for v in obj]
                    return obj

                safe_mm = _strip_src(multimodal_samples)
                try:
                    content_pipelines.write_canonical_multimodal_jsonl(
                        root / "canon",
                        safe_mm,
                        licence_id="own",
                        posture=canon_posture,
                        vertical="other",
                        region="LOCAL",
                        allow_source_path=False,
                    )
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
            else:
                docs = [p.strip() for p in corpus_text.split("\n\n") if p.strip()] or [corpus_text.strip() or "Sample text."]
                content_pipelines.write_canonical_jsonl(
                    root / "canon",
                    docs,
                    licence_id="own",
                    posture=canon_posture,
                    vertical="other",
                    region="LOCAL",
                )
            hf_base_cfg: dict[str, Any] = {
                "repo_id": repo_id,
                "license": license_tag,
                "method": method,
                "lora": {"rank": int(body.get("rank", 16)), "alpha": int(body.get("alpha", 32))},
                "iters": int(body.get("iters", 60)),
            }
            if isinstance(modalities, list) and modalities:
                hf_base_cfg["modalities"] = [str(m).strip().lower() for m in modalities if str(m).strip()]
            if isinstance(train_scope, str) and train_scope.strip():
                hf_base_cfg["train_scope"] = train_scope.strip().lower()
            spec = {
                "name": slug,
                "licence": posture,
                "hf_base": hf_base_cfg,
            }
            requested_backend = str(body.get("backend") or "").strip().lower()
            backend = requested_backend if requested_backend in ("mlx", "torch") else ("mlx" if sys.platform == "darwin" else "torch")
            try:
                plan = finetune_hf.build_hf_finetune_plan(
                    spec,
                    canonical_jsonl=root / "canon" / "canonical.jsonl",
                    work_dir=root,
                    backend=backend,
                )
            except finetune_hf.HfFineTuneError as exc:
                return {"ok": False, "error": str(exc)}

            res = await asyncio.to_thread(finetune_hf.execute_hf_finetune, plan, dry_run=not execute)
            saved = local_desktop.save_local_job(
                run_name=slug,
                kind="hf-finetune",
                spec=spec,
                status="prepared" if not execute else ("completed" if res.get("ok") else "failed"),
                passport=plan.passport,
            )
            return {
                "ok": bool(res.get("ok")),
                "job": saved,
                "command": plan.command,
                "passport": plan.passport,
                "result": res,
            }

        @app.get("/api/factory/jobs")
        def api_factory_jobs_local() -> dict[str, Any]:
            runs = local_desktop.list_local_jobs()
            return {"ok": True, "local_mode": True, "jobs": runs}

        @app.get("/api/factory/pipelines")
        def api_factory_pipelines_local() -> dict[str, Any]:
            pipes = local_desktop.list_local_pipelines()
            return {"ok": True, "local_mode": True, "pipelines": pipes}

        @app.get("/api/factory/hf/preflight")
        def api_factory_hf_preflight_local(repo: str = "", repo_id: str = "") -> dict[str, Any]:
            target = (repo or repo_id).strip()
            if not target:
                return {"ok": False, "error": "Provide ?repo=org/model"}
            return hf_preflight.preflight_hf_repo(target)

    # Mount Library wings, rooms, sources, and book reader routes (`/api/library/*`, `/api/book*`, `/api/wings*`)
    from nothingup.factory.library_routes import build_library_router
    from nothingup.factory.public_routes import build_public_router

    app.include_router(build_library_router(local_mode=local_mode))
    app.include_router(build_public_router(local_mode=local_mode))

    # Mount Australian DC Slurm integration routes (Mode A push & Mode B outbound bridge)
    from nothingup.factory.marketplace_routes import build_marketplace_router
    from nothingup.factory.slurm_routes import build_slurm_router

    app.include_router(build_marketplace_router(local_mode=local_mode))
    app.include_router(build_slurm_router(local_mode=local_mode))
    from nothingup.factory.release_alert_routes import build_release_alert_router

    app.include_router(build_release_alert_router(local_mode=local_mode))

    # Mount the complete `/api/factory/*` router (templates, ship-classes, modes, inspect, compose, register,
    # hull-screen, teaching, repairs, pipelines/catalogue, hpc, etc.)
    app.include_router(factory_routes.router)
    return app
