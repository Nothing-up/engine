"""FastAPI router for Australian DC Slurm integration (Mode A Push & Mode B Outbound Bridge).

Mounted at `/api/factory/slurm/*` by `nothingup.factory.server.create_app`:
  - `POST /api/factory/slurm/config-preview`      — public read-only `slurm.conf`, `epilog.sh`, Mode A & Mode B generator
  - `GET  /api/factory/slurm/clusters`            — list registered AU DC Slurm clusters (sanitized)
  - `POST /api/factory/slurm/clusters`            — register/update a Mode A or Mode B Slurm cluster
  - `POST /api/factory/slurm/clusters/{id}/probe` — probe live idle GPUs on a Mode A cluster
  - `POST /api/factory/slurm/enqueue`             — enqueue an `au-only` RunSpec into the Mode B lease queue
  - `GET  /api/factory/slurm/leases`              — list Slurm job leases & metering records
  - `POST /api/factory/slurm/bridge/heartbeat`    — Mode B outbound bridge heartbeat (`gpus_idle`, `gpus_active`)
  - `POST /api/factory/slurm/bridge/lease`        — Mode B outbound bridge atomic lease claim
  - `POST /api/factory/slurm/bridge/report`       — Mode B outbound bridge status, `sacct` GPU-hours & preemption report
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from nothingup.viable.s1_operations import slurm


def _caller(request: Request, *, local_mode: bool) -> str | None:
    if local_mode:
        return "local"
    from nothingup.app.dash import auth
    from nothingup.viable import api_keys

    who = auth.request_user(request.headers.get("cookie"))
    if who:
        return who
    authorization = request.headers.get("authorization")
    if api_keys.extract_bearer_api_key(authorization):
        try:
            info = auth.request_api_key_user(authorization, request.method, request.url.path)
            return info["username"] if info else None
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
    return None


def _is_operator(caller: str | None, *, local_mode: bool) -> bool:
    if local_mode:
        return True
    if not caller:
        return False
    from nothingup.app.dash import auth

    return bool(auth.is_operator(caller))


def _require_auth(request: Request, *, local_mode: bool) -> str:
    who = _caller(request, local_mode=local_mode)
    if not who:
        raise HTTPException(status_code=401, detail="Authentication required (cookie or nu_live_ bearer API key).")
    return who


def _require_cluster_access(caller: str, cluster_id: str, *, local_mode: bool, admin_only: bool = False) -> dict[str, Any]:
    cluster = slurm.get_cluster(cluster_id)
    if cluster is None:
        raise HTTPException(status_code=404, detail=f"Unknown Slurm cluster {cluster_id!r}.")
    if _is_operator(caller, local_mode=local_mode):
        return cluster
    org_id = cluster.get("org_id")
    if not org_id:
        raise HTTPException(status_code=403, detail="Operator access required for unlinked Slurm cluster.")
    from nothingup.viable import orgs

    memberships = orgs.user_orgs(caller)
    allowed_roles = ("admin",) if admin_only else ("admin", "ops")
    for m in memberships:
        if str(m.get("id")) == str(org_id) and str(m.get("role")) in allowed_roles:
            return cluster
    raise HTTPException(status_code=403, detail=f"Not authorised for Slurm cluster {cluster_id!r}.")


def _sanitize_cluster(cluster: dict[str, Any], *, include_private: bool) -> dict[str, Any]:
    if include_private:
        return dict(cluster)
    redacted = dict(cluster)
    for secret_like in ("login_host", "ssh_key_path", "rest_url", "rest_token_env"):
        redacted.pop(secret_like, None)
    return redacted


def build_slurm_router(*, local_mode: bool) -> APIRouter:
    router = APIRouter(prefix="/api/factory/slurm", tags=["slurm"])

    @router.post("/config-preview")
    async def api_slurm_config_preview(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        try:
            pack = await asyncio.to_thread(
                slurm.render_dc_integration_pack,
                operator=str(body.get("operator") or "Australian Compute Partner"),
                cluster_id=str(body.get("cluster_id") or "au-dc-slurm-01"),
                facility=str(body.get("facility") or "Sovereign AI Hall"),
                city=str(body.get("city") or "Melbourne"),
                state=str(body.get("state") or "VIC"),
                node_range=str(body.get("node_range") or "gpu-[001-032]"),
                production_partition=str(body.get("production_partition") or "production"),
                idle_partition=str(body.get("idle_partition") or "nothingup-idle"),
                slurm_account=str(body.get("slurm_account") or "nothingup"),
                gpu_model=str(body.get("gpu_model") or "H100 SXM"),
                gpu_count=int(body.get("gpu_count") or 8),
                grace_time_s=int(body.get("grace_time_s") if body.get("grace_time_s") is not None else 90),
                container_runtime=str(body.get("container_runtime") or "pyxis"),
                nem_region=str(body.get("nem_region") or "VIC1"),
                api_url=str(body.get("api_url") or "https://nothingup.org"),
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, **pack})

    @router.get("/clusters")
    async def api_slurm_list_clusters(request: Request, status: str = "", mode: str = "") -> JSONResponse:
        caller = _caller(request, local_mode=local_mode)
        is_op = _is_operator(caller, local_mode=local_mode)
        try:
            rows = await asyncio.to_thread(
                slurm.list_clusters,
                status=status.strip() or None,
                mode=mode.strip() or None,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(
            status_code=200,
            content={"ok": True, "clusters": [_sanitize_cluster(r, include_private=is_op) for r in rows]},
        )

    @router.post("/clusters")
    async def api_slurm_register_cluster(request: Request) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        body = await request.json() if await request.body() else {}
        is_op = _is_operator(who, local_mode=local_mode)
        org_id = str(body.get("org_id") or "").strip() or None
        if not is_op:
            if not org_id:
                raise HTTPException(status_code=403, detail="Provide an org_id where you are a partner admin.")
            from nothingup.viable import orgs

            if not any(str(m.get("id")) == org_id and m.get("role") == "admin" for m in orgs.user_orgs(who)):
                raise HTTPException(status_code=403, detail="Partner org admin role required to register a Slurm cluster.")
        try:
            created = await asyncio.to_thread(
                slurm.register_cluster,
                cluster_id=str(body.get("cluster_id") or ""),
                operator=str(body.get("operator") or ""),
                facility=str(body.get("facility") or ""),
                gpu_model=str(body.get("gpu_model") or ""),
                gpu_count=int(body.get("gpu_count") or 8),
                mode=str(body.get("mode") or "mode_b_bridge"),
                provider_id=str(body.get("provider_id") or "au-dc"),
                org_id=org_id,
                city=str(body.get("city") or "Melbourne"),
                state=str(body.get("state") or "VIC"),
                country=str(body.get("country") or "AU"),
                login_host=body.get("login_host"),
                ssh_port=int(body.get("ssh_port") or 22),
                ssh_user=str(body.get("ssh_user") or "nothingup"),
                ssh_key_path=body.get("ssh_key_path"),
                rest_url=body.get("rest_url"),
                rest_api_version=str(body.get("rest_api_version") or slurm.DEFAULT_REST_API_VERSION),
                rest_token_env=body.get("rest_token_env"),
                slurm_user=str(body.get("slurm_user") or "nothingup"),
                partition=str(body.get("partition") or "nothingup-idle"),
                account=str(body.get("account") or "nothingup"),
                qos=body.get("qos"),
                container_runtime=str(body.get("container_runtime") or "pyxis"),
                container_image=str(body.get("container_image") or slurm.DEFAULT_CONTAINER_IMAGE),
                vram_gb=int(body.get("vram_gb") or 80),
                grace_time_s=int(body.get("grace_time_s") if body.get("grace_time_s") is not None else 90),
                max_walltime_hours=float(body.get("max_walltime_hours") or 12.0),
                dph_aud=float(body.get("dph_aud") or 0.0),
                dph_usd=float(body.get("dph_usd") or 0.0),
                cooling=str(body.get("cooling") or "direct_liquid"),
                pue=float(body["pue"]) if body.get("pue") is not None else None,
                object_store_uri=body.get("object_store_uri"),
                nem_region=body.get("nem_region"),
                status=str(body.get("status") or "online"),
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, "cluster": created})

    @router.post("/clusters/{cluster_id}/probe")
    async def api_slurm_probe_cluster(cluster_id: str, request: Request) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        _require_cluster_access(who, cluster_id, local_mode=local_mode)
        try:
            info = await asyncio.to_thread(slurm.probe_cluster, cluster_id)
        except LookupError as exc:
            return JSONResponse(status_code=404, content={"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=502, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, "probe": info})

    @router.post("/enqueue")
    async def api_slurm_enqueue(request: Request) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        body = await request.json() if await request.body() else {}
        spec = body.get("spec")
        if not isinstance(spec, dict):
            return JSONResponse(status_code=400, content={"ok": False, "error": "Request body must contain a `spec` object."})
        try:
            lease = await asyncio.to_thread(
                slurm.enqueue_bridge_run,
                spec,
                cluster_id=str(body.get("cluster_id") or "").strip() or None,
                owner=str(body.get("owner") or who),
                requested_gpus=int(body["requested_gpus"]) if body.get("requested_gpus") is not None else None,
                gpu_model_filter=body.get("gpu_model_filter"),
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, "lease": lease})

    @router.get("/leases")
    async def api_slurm_list_leases(
        request: Request,
        cluster_id: str = "",
        status: str = "",
        run_id: str = "",
        limit: int = 100,
    ) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        cid = cluster_id.strip() or None
        if cid:
            _require_cluster_access(who, cid, local_mode=local_mode)
        elif not _is_operator(who, local_mode=local_mode):
            raise HTTPException(status_code=403, detail="Specify cluster_id or sign in as an operator.")
        leases = await asyncio.to_thread(
            slurm.list_leases,
            cluster_id=cid,
            status=status.strip() or None,
            run_id=run_id.strip() or None,
            limit=limit,
        )
        return JSONResponse(status_code=200, content={"ok": True, "leases": leases})

    @router.post("/bridge/heartbeat")
    async def api_slurm_bridge_heartbeat(request: Request) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        body = await request.json() if await request.body() else {}
        cid = str(body.get("cluster_id") or "").strip()
        if not cid:
            return JSONResponse(status_code=400, content={"ok": False, "error": "cluster_id is required."})
        _require_cluster_access(who, cid, local_mode=local_mode)
        try:
            updated = await asyncio.to_thread(
                slurm.record_heartbeat,
                cid,
                gpus_idle=int(body.get("gpus_idle") or 0),
                gpus_active=int(body.get("gpus_active") or 0),
                gpu_count=int(body["gpu_count"]) if body.get("gpu_count") is not None else None,
                bridge_version=body.get("bridge_version"),
                status=body.get("status"),
            )
        except (ValueError, LookupError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, "cluster": updated})

    @router.post("/bridge/lease")
    async def api_slurm_bridge_lease(request: Request) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        body = await request.json() if await request.body() else {}
        cid = str(body.get("cluster_id") or "").strip()
        if not cid:
            return JSONResponse(status_code=400, content={"ok": False, "error": "cluster_id is required."})
        _require_cluster_access(who, cid, local_mode=local_mode)
        try:
            claimed = await asyncio.to_thread(
                slurm.claim_bridge_lease,
                cid,
                gpus_idle=int(body.get("gpus_idle") or 0),
                gpus_active=int(body.get("gpus_active") or 0),
                gpu_count=int(body["gpu_count"]) if body.get("gpu_count") is not None else None,
                bridge_version=body.get("bridge_version"),
                work_root=str(body.get("work_root") or "/scratch/nothingup"),
            )
        except (ValueError, LookupError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        if claimed is None:
            return JSONResponse(status_code=200, content={"ok": True, "lease": None})
        return JSONResponse(status_code=200, content={"ok": True, **claimed})

    @router.post("/bridge/report")
    async def api_slurm_bridge_report(request: Request) -> JSONResponse:
        who = _require_auth(request, local_mode=local_mode)
        body = await request.json() if await request.body() else {}
        cid = str(body.get("cluster_id") or "").strip()
        lid = str(body.get("lease_id") or "").strip()
        if not cid or not lid:
            return JSONResponse(status_code=400, content={"ok": False, "error": "cluster_id and lease_id are required."})
        _require_cluster_access(who, cid, local_mode=local_mode)
        try:
            res = await asyncio.to_thread(
                slurm.report_bridge_event,
                lid,
                cluster_id=cid,
                status=str(body.get("status") or ""),
                slurm_job_id=body.get("slurm_job_id"),
                progress=body.get("progress") if isinstance(body.get("progress"), dict) else None,
                elapsed_seconds=float(body["elapsed_seconds"]) if body.get("elapsed_seconds") is not None else None,
                gpu_hours=float(body["gpu_hours"]) if body.get("gpu_hours") is not None else None,
                consumed_energy_joules=(
                    float(body["consumed_energy_joules"]) if body.get("consumed_energy_joules") is not None else None
                ),
                exit_code=body.get("exit_code"),
                error=body.get("error"),
                requeue_on_preempt=bool(body.get("requeue_on_preempt", True)),
            )
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"ok": False, "error": str(exc)})
        except LookupError as exc:
            return JSONResponse(status_code=404, content={"ok": False, "error": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        return JSONResponse(status_code=200, content={"ok": True, **res})

    return router
