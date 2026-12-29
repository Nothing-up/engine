"""S1 Australian Sovereign Data-Centre Slurm Integration (Mode A Push & Mode B Outbound Bridge).

Enables Australian data centres (ResetData, Firmus, NEXTDC, Sharon AI, Macquarie, CDC, Vault, DUG,
and university AI clusters) to route idle / off-peak / solar-surplus GPU capacity to Nothing Up
through overlapping Slurm scavenger partitions (`PriorityTier=1`, `PreemptType=preempt/partition_prio`,
`GraceTime=90`) with zero SLA impact on paying enterprise tenants:

  - **Mode A (Coordinator Push):**
      * `mode_a_ssh`  — Nothing Up connects to a scoped login-node SSH account, probes `sinfo`,
                        stages `RunSpec` + `voyage.slurm`, submits via `sbatch --parsable`, and
                        tracks via `squeue` / `sacct`.
      * `mode_a_rest` — Nothing Up talks directly to Slurm's `slurmrestd` HTTP/JSON API
                        (`/slurm/{ver}/nodes`, `/slurm/{ver}/job/submit`, `/slurmdb/{ver}/job/{id}`)
                        using `X-SLURM-USER-NAME` + `X-SLURM-USER-TOKEN` (resolved from an env var).
  - **Mode B (Outbound-Only DC Bridge — zero inbound firewall ports):**
      * `mode_b_bridge` — The data centre runs `nothingup slurm bridge` inside its management VLAN.
                          It polls Nothing Up over outbound HTTPS (`POST /api/factory/slurm/bridge/lease`),
                          submits `sbatch` locally on its own `slurmctld`, and streams `sacct` GPU-hours,
                          consumed energy, and checkpoint progress back out over HTTPS.

Graceful preemption:
  Every job script requests `--signal=B:TERM@<grace_time_s>` (default 90s). Nothing Up's `stoppable()`
  loop (`train_torch.py` / `train_common.py`) catches `SIGTERM`, finishes the active step, flushes a
  clean checkpoint to object storage, and exits `143`. When Slurm reports `PREEMPTED`, `TIMEOUT`, or
  exit `143`, S1 raises `preemption.Preempted(penalize_host=False)` after recording exact `sacct`
  GPU-hours and energy to `s3.record("released")`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text

from nothingup.kernel import spec as spec_mod
from nothingup.viable import pricing, store
from nothingup.viable.content_pipelines import validate_public_https_url
from nothingup.viable.s1_operations import preemption
from nothingup.viable.s1_operations.box import validate_ssh_host, validate_ssh_user
from nothingup.viable.s1_operations.slurm_bridge import (  # noqa: F401
    SlurmBridgeAgent,
    _TrackedLocalJob,
)
from nothingup.viable.s1_operations.slurm_clients import (  # noqa: F401
    SlurmRestClient,
    SlurmSSHClient,
    make_mode_a_client,
    probe_cluster,
    validate_rest_token_env,
)
from nothingup.viable.s1_operations.slurm_scripts import (  # noqa: F401
    _SAFE_TOKEN_RE,
    CONTAINER_RUNTIMES,
    DEFAULT_CONTAINER_IMAGE,
    DEFAULT_REST_API_VERSION,
    TERMINAL_LEASE_STATUSES,
    _clean_slurm_ident,
    _format_walltime,
    build_slurmrestd_submit_payload,
    format_walltime,
    parse_gres_gpu_count,
    parse_sacct_output,
    parse_sinfo_output,
    parse_squeue_state,
    parse_tres_gpu_count,
    render_dc_integration_pack,
    render_sbatch_headers,
    render_sbatch_script,
)

SLURM_MODES: tuple[str, ...] = ("mode_a_ssh", "mode_a_rest", "mode_b_bridge")
CLUSTER_STATUSES: tuple[str, ...] = ("online", "draining", "offline")
LEASE_STATUSES: tuple[str, ...] = (
    "queued",
    "leased",
    "submitted",
    "running",
    "completed",
    "preempted",
    "failed",
    "cancelled",
)
HEARTBEAT_STALE_S = 180


_CLUSTER_COLS = (
    "cluster_id, provider_id, org_id, operator, facility, city, state, country, mode, "
    "login_host, ssh_port, ssh_user, ssh_key_path, rest_url, rest_api_version, rest_token_env, "
    "slurm_user, partition, account, qos, container_runtime, container_image, "
    "gpu_model, gpu_count, gpus_idle, gpus_active, vram_gb, grace_time_s, max_walltime_hours, "
    "dph_aud, dph_usd, cooling, pue, object_store_uri, nem_region, status, "
    "last_heartbeat_at, bridge_version, gpu_hours_month, created_at, updated_at"
)

_LEASE_COLS = (
    "lease_id, cluster_id, run_id, spec_json, mode, slurm_job_id, requested_gpus, "
    "gpu_model_filter, status, owner_username, exit_code, elapsed_seconds, gpu_hours, "
    "consumed_energy_joules, progress_json, error, leased_at, started_at, ended_at, "
    "created_at, updated_at"
)


def _instance_id_for_cluster(cluster_id: str) -> int:
    """Deterministic negative integer instance ID for `metasystem.s3_spend_events.instance` (distinct from SSH pool)."""
    digest = int.from_bytes(hashlib.sha1(f"slurm:{cluster_id}".encode()).digest()[:4], "big")
    return -(1_000_000 + (digest % 890_000))


def _iso(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _format_cluster(row: dict[str, Any]) -> dict[str, Any]:
    fx = pricing.usd_to_aud_rate()
    dph_aud = float(row.get("dph_aud") or 0.0)
    dph_usd = float(row.get("dph_usd") or 0.0)
    if dph_aud > 0 and dph_usd <= 0:
        dph_usd = round(dph_aud / fx, 4)
    elif dph_usd > 0 and dph_aud <= 0:
        dph_aud = round(dph_usd * fx, 4)
    hb = row.get("last_heartbeat_at")
    hb_fresh = False
    if isinstance(hb, datetime):
        now = datetime.now(UTC) if hb.tzinfo else datetime.utcnow()
        hb_fresh = (now - hb).total_seconds() <= HEARTBEAT_STALE_S
    return {
        "cluster_id": str(row["cluster_id"]),
        "provider_id": str(row.get("provider_id") or "au-dc"),
        "org_id": str(row["org_id"]) if row.get("org_id") else None,
        "operator": str(row["operator"]),
        "facility": str(row["facility"]),
        "city": str(row.get("city") or "Melbourne"),
        "state": str(row.get("state") or "VIC"),
        "country": str(row.get("country") or "AU"),
        "mode": str(row.get("mode") or "mode_b_bridge"),
        "login_host": row.get("login_host"),
        "ssh_port": int(row.get("ssh_port") or 22),
        "ssh_user": str(row.get("ssh_user") or "nothingup"),
        "ssh_key_path": row.get("ssh_key_path"),
        "rest_url": row.get("rest_url"),
        "rest_api_version": str(row.get("rest_api_version") or DEFAULT_REST_API_VERSION),
        "rest_token_env": row.get("rest_token_env"),
        "slurm_user": str(row.get("slurm_user") or "nothingup"),
        "partition": str(row.get("partition") or "nothingup-idle"),
        "account": str(row.get("account") or "nothingup"),
        "qos": row.get("qos"),
        "container_runtime": str(row.get("container_runtime") or "pyxis"),
        "container_image": str(row.get("container_image") or DEFAULT_CONTAINER_IMAGE),
        "gpu_model": str(row["gpu_model"]),
        "gpu_count": int(row.get("gpu_count") or 1),
        "gpus_idle": int(row.get("gpus_idle") or 0),
        "gpus_active": int(row.get("gpus_active") or 0),
        "vram_gb": int(row.get("vram_gb") or 80),
        "grace_time_s": int(row.get("grace_time_s") if row.get("grace_time_s") is not None else 90),
        "max_walltime_hours": float(row.get("max_walltime_hours") or 12.0),
        "dph_aud": round(dph_aud, 4),
        "dph_usd": round(dph_usd, 4),
        "cooling": str(row.get("cooling") or "direct_liquid"),
        "pue": float(row["pue"]) if row.get("pue") is not None else None,
        "object_store_uri": row.get("object_store_uri"),
        "nem_region": row.get("nem_region"),
        "status": str(row.get("status") or "online"),
        "last_heartbeat_at": _iso(hb),
        "heartbeat_fresh": hb_fresh,
        "bridge_version": row.get("bridge_version"),
        "gpu_hours_month": round(float(row.get("gpu_hours_month") or 0.0), 3),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
        "instance_id": _instance_id_for_cluster(str(row["cluster_id"])),
    }


def _format_lease(row: dict[str, Any]) -> dict[str, Any]:
    progress = None
    if row.get("progress_json"):
        with contextlib.suppress(Exception):
            progress = json.loads(str(row["progress_json"]))
    spec_doc = None
    if row.get("spec_json"):
        with contextlib.suppress(Exception):
            spec_doc = json.loads(str(row["spec_json"]))
    return {
        "lease_id": str(row["lease_id"]),
        "cluster_id": str(row["cluster_id"]) if row.get("cluster_id") else None,
        "run_id": str(row["run_id"]),
        "spec": spec_doc,
        "mode": str(row.get("mode") or "mode_b_bridge"),
        "slurm_job_id": row.get("slurm_job_id"),
        "requested_gpus": int(row.get("requested_gpus") or 1),
        "gpu_model_filter": row.get("gpu_model_filter"),
        "status": str(row.get("status") or "queued"),
        "owner_username": row.get("owner_username"),
        "exit_code": row.get("exit_code"),
        "elapsed_seconds": float(row.get("elapsed_seconds") or 0.0),
        "gpu_hours": round(float(row.get("gpu_hours") or 0.0), 4),
        "consumed_energy_joules": (
            float(row["consumed_energy_joules"]) if row.get("consumed_energy_joules") is not None else None
        ),
        "progress": progress,
        "error": row.get("error"),
        "leased_at": _iso(row.get("leased_at")),
        "started_at": _iso(row.get("started_at")),
        "ended_at": _iso(row.get("ended_at")),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
    }


# ---------------------------------------------------------------------------
# Postgres registry CRUD (`datacentre.slurm_clusters`)
# ---------------------------------------------------------------------------


def register_cluster(
    *,
    cluster_id: str,
    operator: str,
    facility: str,
    gpu_model: str,
    gpu_count: int = 8,
    mode: str = "mode_b_bridge",
    provider_id: str = "au-dc",
    org_id: str | None = None,
    city: str = "Melbourne",
    state: str = "VIC",
    country: str = "AU",
    login_host: str | None = None,
    ssh_port: int = 22,
    ssh_user: str = "nothingup",
    ssh_key_path: str | None = None,
    rest_url: str | None = None,
    rest_api_version: str = DEFAULT_REST_API_VERSION,
    rest_token_env: str | None = None,
    slurm_user: str = "nothingup",
    partition: str = "nothingup-idle",
    account: str = "nothingup",
    qos: str | None = None,
    container_runtime: str = "pyxis",
    container_image: str = DEFAULT_CONTAINER_IMAGE,
    vram_gb: int = 80,
    grace_time_s: int = 90,
    max_walltime_hours: float = 12.0,
    dph_aud: float = 0.0,
    dph_usd: float = 0.0,
    cooling: str = "direct_liquid",
    pue: float | None = None,
    object_store_uri: str | None = None,
    nem_region: str | None = None,
    status: str = "online",
) -> dict[str, Any]:
    cid = str(cluster_id or "").strip().lower()
    if not cid:
        raise ValueError("cluster_id is required")
    if mode not in SLURM_MODES:
        raise ValueError(f"mode must be one of {', '.join(SLURM_MODES)}")
    if container_runtime not in CONTAINER_RUNTIMES:
        raise ValueError(f"container_runtime must be one of {', '.join(CONTAINER_RUNTIMES)}")
    if status not in CLUSTER_STATUSES:
        raise ValueError(f"status must be one of {', '.join(CLUSTER_STATUSES)}")
    for label, val in (("operator", operator), ("facility", facility), ("gpu_model", gpu_model)):
        if not str(val or "").strip():
            raise ValueError(f"{label} is required")
    if mode == "mode_a_ssh" and not str(login_host or "").strip():
        raise ValueError("mode_a_ssh requires login_host")
    if mode == "mode_a_rest" and not str(rest_url or "").strip():
        raise ValueError("mode_a_rest requires rest_url")

    clean_login_host = validate_ssh_host(login_host) if login_host and str(login_host).strip() else None
    clean_ssh_user = validate_ssh_user(str(ssh_user or "nothingup").strip() or "nothingup")
    clean_rest_url = (
        validate_public_https_url(str(rest_url).strip().rstrip("/"), resolve_dns=False)
        if rest_url and str(rest_url).strip()
        else None
    )
    clean_rest_token_env = validate_rest_token_env(rest_token_env)

    _clean_slurm_ident(partition, "partition")
    _clean_slurm_ident(account, "account")
    if qos:
        _clean_slurm_ident(qos, "qos")

    fx = pricing.usd_to_aud_rate()
    aud = float(dph_aud or 0.0)
    usd = float(dph_usd or 0.0)
    if aud > 0 and usd <= 0:
        usd = round(aud / fx, 4)
    elif usd > 0 and aud <= 0:
        aud = round(usd * fx, 4)

    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"""
                    INSERT INTO datacentre.slurm_clusters (
                        cluster_id, provider_id, org_id, operator, facility, city, state, country, mode,
                        login_host, ssh_port, ssh_user, ssh_key_path, rest_url, rest_api_version, rest_token_env,
                        slurm_user, partition, account, qos, container_runtime, container_image,
                        gpu_model, gpu_count, vram_gb, grace_time_s, max_walltime_hours,
                        dph_aud, dph_usd, cooling, pue, object_store_uri, nem_region, status
                    ) VALUES (
                        :cluster_id, :provider_id, cast(:org_id as uuid), :operator, :facility, :city, :state, :country, :mode,
                        :login_host, :ssh_port, :ssh_user, :ssh_key_path, :rest_url, :rest_api_version, :rest_token_env,
                        :slurm_user, :partition, :account, :qos, :container_runtime, :container_image,
                        :gpu_model, :gpu_count, :vram_gb, :grace_time_s, :max_walltime_hours,
                        :dph_aud, :dph_usd, :cooling, :pue, :object_store_uri, :nem_region, :status
                    )
                    ON CONFLICT (cluster_id) DO UPDATE SET
                        provider_id = EXCLUDED.provider_id,
                        org_id = COALESCE(EXCLUDED.org_id, datacentre.slurm_clusters.org_id),
                        operator = EXCLUDED.operator,
                        facility = EXCLUDED.facility,
                        city = EXCLUDED.city,
                        state = EXCLUDED.state,
                        country = EXCLUDED.country,
                        mode = EXCLUDED.mode,
                        login_host = EXCLUDED.login_host,
                        ssh_port = EXCLUDED.ssh_port,
                        ssh_user = EXCLUDED.ssh_user,
                        ssh_key_path = EXCLUDED.ssh_key_path,
                        rest_url = EXCLUDED.rest_url,
                        rest_api_version = EXCLUDED.rest_api_version,
                        rest_token_env = EXCLUDED.rest_token_env,
                        slurm_user = EXCLUDED.slurm_user,
                        partition = EXCLUDED.partition,
                        account = EXCLUDED.account,
                        qos = EXCLUDED.qos,
                        container_runtime = EXCLUDED.container_runtime,
                        container_image = EXCLUDED.container_image,
                        gpu_model = EXCLUDED.gpu_model,
                        gpu_count = EXCLUDED.gpu_count,
                        vram_gb = EXCLUDED.vram_gb,
                        grace_time_s = EXCLUDED.grace_time_s,
                        max_walltime_hours = EXCLUDED.max_walltime_hours,
                        dph_aud = EXCLUDED.dph_aud,
                        dph_usd = EXCLUDED.dph_usd,
                        cooling = EXCLUDED.cooling,
                        pue = EXCLUDED.pue,
                        object_store_uri = EXCLUDED.object_store_uri,
                        nem_region = EXCLUDED.nem_region,
                        status = EXCLUDED.status,
                        updated_at = now()
                    RETURNING {_CLUSTER_COLS}
                    """
                ),
                {
                    "cluster_id": cid,
                    "provider_id": str(provider_id or "au-dc").strip().lower(),
                    "org_id": org_id.strip() if org_id else None,
                    "operator": operator.strip(),
                    "facility": facility.strip(),
                    "city": city.strip() or "Melbourne",
                    "state": state.strip() or "VIC",
                    "country": (country.strip() or "AU").upper(),
                    "mode": mode,
                    "login_host": clean_login_host,
                    "ssh_port": int(ssh_port or 22),
                    "ssh_user": clean_ssh_user,
                    "ssh_key_path": ssh_key_path.strip() if ssh_key_path else None,
                    "rest_url": clean_rest_url,
                    "rest_api_version": rest_api_version.strip() or DEFAULT_REST_API_VERSION,
                    "rest_token_env": clean_rest_token_env,
                    "slurm_user": slurm_user.strip() or "nothingup",
                    "partition": partition.strip(),
                    "account": account.strip(),
                    "qos": qos.strip() if qos else None,
                    "container_runtime": container_runtime,
                    "container_image": container_image.strip() or DEFAULT_CONTAINER_IMAGE,
                    "gpu_model": gpu_model.strip(),
                    "gpu_count": max(1, int(gpu_count or 1)),
                    "vram_gb": max(1, int(vram_gb or 80)),
                    "grace_time_s": max(0, int(grace_time_s)),
                    "max_walltime_hours": max(0.25, float(max_walltime_hours or 12.0)),
                    "dph_aud": aud,
                    "dph_usd": usd,
                    "cooling": cooling.strip() or "direct_liquid",
                    "pue": float(pue) if pue is not None else None,
                    "object_store_uri": object_store_uri.strip() if object_store_uri else None,
                    "nem_region": nem_region.strip().upper() if nem_region else None,
                    "status": status,
                },
            )
            .mappings()
            .one()
        )
    from nothingup.viable.s1_operations import au_dc

    au_dc.ensure_lane_def()
    return _format_cluster(dict(r))


def get_cluster(cluster_id: str) -> dict[str, Any] | None:
    cid = str(cluster_id or "").strip().lower()
    if not cid:
        return None
    try:
        with store.session() as s:
            r = (
                s.execute(
                    text(f"SELECT {_CLUSTER_COLS} FROM datacentre.slurm_clusters WHERE cluster_id = :cid"),
                    {"cid": cid},
                )
                .mappings()
                .first()
            )
        return _format_cluster(dict(r)) if r else None
    except Exception:  # noqa: BLE001
        return None


def list_clusters(*, status: str | None = None, mode: str | None = None) -> list[dict[str, Any]]:
    if status is not None and status not in CLUSTER_STATUSES:
        raise ValueError(f"unknown status {status!r}")
    if mode is not None and mode not in SLURM_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if status:
        clauses.append("status = :st")
        params["st"] = status
    if mode:
        clauses.append("mode = :md")
        params["md"] = mode
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    try:
        with store.session() as s:
            rows = (
                s.execute(
                    text(f"SELECT {_CLUSTER_COLS} FROM datacentre.slurm_clusters {where} ORDER BY dph_aud ASC, cluster_id ASC"),
                    params,
                )
                .mappings()
                .all()
            )
        return [_format_cluster(dict(r)) for r in rows]
    except Exception:  # noqa: BLE001
        return []


def online_clusters(
    *,
    gpus: list[str] | None = None,
    min_cards: int = 1,
    modes: tuple[str, ...] | None = None,
    require_idle: bool = False,
) -> list[dict[str, Any]]:
    """Return online AU DC Slurm clusters matching optional GPU model, card count, and mode."""
    rows = [
        c
        for c in list_clusters(status="online")
        if c["gpu_count"] >= max(1, int(min_cards))
        and (not modes or c["mode"] in modes)
        and (not require_idle or c["gpus_idle"] >= max(1, int(min_cards)))
    ]
    if not gpus:
        return rows
    wanted = {g.strip().upper() for g in gpus if g and g.strip()}
    if not wanted:
        return rows
    return [c for c in rows if c["gpu_model"].upper() in wanted or any(w in c["gpu_model"].upper() for w in wanted)]


def set_cluster_status(cluster_id: str, status: str) -> dict[str, Any]:
    if status not in CLUSTER_STATUSES:
        raise ValueError(f"status must be one of {', '.join(CLUSTER_STATUSES)}")
    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"UPDATE datacentre.slurm_clusters SET status = :st, updated_at = now() "
                    f"WHERE cluster_id = :cid RETURNING {_CLUSTER_COLS}"
                ),
                {"st": status, "cid": str(cluster_id).strip().lower()},
            )
            .mappings()
            .first()
        )
    if r is None:
        raise LookupError(f"no Slurm cluster {cluster_id!r}")
    return _format_cluster(dict(r))


def record_heartbeat(
    cluster_id: str,
    *,
    gpus_idle: int,
    gpus_active: int = 0,
    gpu_count: int | None = None,
    bridge_version: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Update live GPU availability and heartbeat timestamp for a Mode A probe or Mode B bridge."""
    cid = str(cluster_id or "").strip().lower()
    if status is not None and status not in CLUSTER_STATUSES:
        raise ValueError(f"status must be one of {', '.join(CLUSTER_STATUSES)}")
    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"""
                    UPDATE datacentre.slurm_clusters
                    SET gpus_idle = :idle,
                        gpus_active = :active,
                        gpu_count = COALESCE(:total, gpu_count),
                        bridge_version = COALESCE(:bver, bridge_version),
                        status = COALESCE(:st, status),
                        last_heartbeat_at = now(),
                        updated_at = now()
                    WHERE cluster_id = :cid
                    RETURNING {_CLUSTER_COLS}
                    """
                ),
                {
                    "cid": cid,
                    "idle": max(0, int(gpus_idle)),
                    "active": max(0, int(gpus_active)),
                    "total": max(1, int(gpu_count)) if gpu_count is not None and gpu_count > 0 else None,
                    "bver": bridge_version.strip() if bridge_version else None,
                    "st": status,
                },
            )
            .mappings()
            .first()
        )
    if r is None:
        raise LookupError(f"unknown Slurm cluster {cluster_id!r}")
    return _format_cluster(dict(r))


# ---------------------------------------------------------------------------
# Mode A Execution: `sail_voyage`
# ---------------------------------------------------------------------------


def _record_s3_safe(event: str, **kwargs: Any) -> None:
    with contextlib.suppress(Exception):
        from nothingup.viable.s3_control import charter as s3

        s3.record(event, **kwargs)


def sail_voyage(
    spec_or_path: str | Path | dict[str, Any],
    *,
    cluster_id: str | None = None,
    owner: str | None = None,
    walltime_hours: float | None = None,
    work_root: str = "/scratch/nothingup",
    object_store_uri: str = "",
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    poll_s: float = 30.0,
    client_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Submit and watch an `au-only` training voyage on a Mode A Slurm cluster (SSH or `slurmrestd`).

    If Slurm preempts the job (`PREEMPTED`, `TIMEOUT`, or exit `143`), records exact `sacct`
    GPU-hours & energy to `datacentre.slurm_leases` and `s3.record("released")`, then raises
    `preemption.Preempted(penalize_host=False)` so S2 can resume cleanly from the latest checkpoint.
    """
    if isinstance(spec_or_path, dict):
        spec = json.loads(json.dumps(spec_or_path))
    else:
        spec = spec_mod.RunSpec.from_file(Path(spec_or_path)).to_raw_dict()
    spec.setdefault("residency", "au-only")
    parsed = spec_mod.RunSpec.from_dict(spec)
    rid = parsed.run_id
    cards = max(1, int(spec.get("cards") or 1))
    want_gpus = [str(spec["gpu"])] if spec.get("gpu") else None

    if cluster_id:
        cluster = get_cluster(cluster_id)
        if cluster is None:
            raise LookupError(f"unknown Slurm cluster {cluster_id!r}")
        if cluster["mode"] == "mode_b_bridge":
            # Enqueue cleanly into Mode B bridge lease queue instead of failing!
            lease = enqueue_bridge_run(spec, cluster_id=cluster["cluster_id"], owner=owner, requested_gpus=cards)
            return {
                "run_id": rid,
                "mode": "mode_b_bridge",
                "status": "queued",
                "cluster_id": cluster["cluster_id"],
                "lease_id": lease["lease_id"],
            }
    else:
        candidates = online_clusters(gpus=want_gpus, min_cards=cards, modes=("mode_a_rest", "mode_a_ssh"))
        if not candidates:
            # If only Mode B outbound bridge clusters are online, enqueue for the next bridge poll
            b_candidates = online_clusters(gpus=want_gpus, min_cards=cards, modes=("mode_b_bridge",))
            if b_candidates:
                lease = enqueue_bridge_run(spec, owner=owner, requested_gpus=cards, gpu_model_filter=spec.get("gpu"))
                return {
                    "run_id": rid,
                    "mode": "mode_b_bridge",
                    "status": "queued",
                    "cluster_id": None,
                    "lease_id": lease["lease_id"],
                }
            raise RuntimeError(f"no online AU DC Slurm cluster satisfies {cards}x {spec.get('gpu') or 'GPU'} for {rid}")
        cluster = candidates[0]

    lease_id = f"slm-{uuid.uuid4().hex[:16]}"
    started = time.time()
    instance_id = int(cluster["instance_id"])
    hw_stamp = (
        f"{cards}x {cluster['gpu_model']} (Slurm/{cluster['partition']}) · "
        f"{cluster['operator']} ({cluster['facility']}, {cluster['city']} {cluster['state']}, AU)"
    )

    client = client_factory(cluster) if client_factory else make_mode_a_client(cluster, log=log)
    job_id = ""
    final_status = "failed"
    elapsed_s = 0.0
    gpu_hours = 0.0
    energy_j: float | None = None
    exit_code: str | None = None
    error_msg: str | None = None
    was_preempted = False

    try:
        job_id, run_dir = client.submit(
            spec,
            run_id=rid,
            work_root=work_root,
            num_gpus=cards,
            walltime_hours=walltime_hours,
            object_store_uri=object_store_uri,
        )
        log(
            f"au-dc-slurm ({cluster['mode']}): submitted {rid} -> Slurm job {job_id} on "
            f"{cluster['cluster_id']} ({cards}x {cluster['gpu_model']}, partition={cluster['partition']})"
        )
        with contextlib.suppress(Exception):
            with store.session() as s:
                s.execute(
                    text(
                        """
                        INSERT INTO datacentre.slurm_leases (
                            lease_id, cluster_id, run_id, spec_json, mode, slurm_job_id,
                            requested_gpus, status, owner_username, leased_at, started_at
                        ) VALUES (
                            :lid, :cid, :rid, :spec, :mode, :jid,
                            :gpus, 'submitted', :owner, now(), now()
                        )
                        """
                    ),
                    {
                        "lid": lease_id,
                        "cid": cluster["cluster_id"],
                        "rid": rid,
                        "spec": json.dumps(spec),
                        "mode": cluster["mode"],
                        "jid": job_id,
                        "gpus": cards,
                        "owner": owner,
                    },
                )

        _record_s3_safe(
            "hired",
            instance=instance_id,
            run_id=rid,
            name=spec.get("name") or rid,
            gpu=cluster["gpu_model"],
            dph=cluster["dph_usd"],
            dph_aud=cluster["dph_aud"],
            started=started,
            provider="au-dc",
            scheduler="slurm",
            slurm_mode=cluster["mode"],
            slurm_job_id=job_id,
            cluster_id=cluster["cluster_id"],
            operator=cluster["operator"],
            facility=cluster["facility"],
            city=cluster["city"],
            **({"owner": owner} if owner else {}),
        )

        notified_running = False
        job_terminal = False
        max_wall_s = max(60.0, float(walltime_hours or cluster.get("max_walltime_hours") or 12.0) * 3600.0 * 1.25)
        poll_deadline = time.monotonic() + max_wall_s
        consecutive_poll_errors = 0
        max_poll_errors = 5
        while True:
            if time.monotonic() > poll_deadline:
                final_status = "timeout"
                error_msg = f"Slurm job {job_id} exceeded walltime cap ({max_wall_s:.0f}s)"
                raise TimeoutError(error_msg)
            try:
                info = client.poll_job(job_id)
                consecutive_poll_errors = 0
            except Exception as poll_exc:
                consecutive_poll_errors += 1
                if consecutive_poll_errors >= max_poll_errors:
                    raise RuntimeError(
                        f"Slurm poll_job failed {consecutive_poll_errors} consecutive times: {poll_exc}"
                    ) from poll_exc
                log(
                    f"[slurm:{cluster['cluster_id']}:{job_id}] transient poll error "
                    f"({consecutive_poll_errors}/{max_poll_errors}): {poll_exc}"
                )
                sleep(min(poll_s, 15.0 * consecutive_poll_errors))
                continue
            st = str(info.get("state") or "submitted")
            elapsed_s = float(info.get("elapsed_seconds") or elapsed_s)
            gpu_hours = float(info.get("gpu_hours") or gpu_hours)
            if info.get("consumed_energy_joules") is not None:
                energy_j = float(info["consumed_energy_joules"])
            exit_code = info.get("exit_code") or exit_code

            if st == "running" and not notified_running:
                notified_running = True
                _record_s3_safe(
                    "at sea",
                    instance=instance_id,
                    run_id=rid,
                    provider="au-dc",
                    scheduler="slurm",
                    slurm_job_id=job_id,
                    cluster_id=cluster["cluster_id"],
                    **({"owner": owner} if owner else {}),
                )
            prog = client.read_progress(run_dir)
            if prog:
                log(f"[slurm:{cluster['cluster_id']}:{job_id}] {json.dumps(prog)[:240]}")
            if info.get("terminal"):
                job_terminal = True
                final_status = st
                was_preempted = bool(info.get("preempted")) or st == "preempted"
                break
            sleep(poll_s)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if job_id and not job_terminal and hasattr(client, "cancel"):
            try:
                client.cancel(job_id)
                log(f"au-dc-slurm: cancelled non-terminal job {job_id} on {cluster['cluster_id']} during cleanup")
            except Exception as cancel_exc:  # noqa: BLE001
                log(f"au-dc-slurm: FAILED to cancel job {job_id} ({cancel_exc})")
        if hasattr(client, "close"):
            client.close()
        ended = time.time()
        if gpu_hours <= 0 and elapsed_s > 0:
            gpu_hours = round((elapsed_s / 3600.0) * cards, 4)
        cost_usd = round(gpu_hours * float(cluster["dph_usd"]) / max(1, cards), 4) if cluster["dph_usd"] else 0.0
        cost_aud = round(gpu_hours * float(cluster["dph_aud"]) / max(1, cards), 4) if cluster["dph_aud"] else 0.0
        with contextlib.suppress(Exception):
            with store.session() as s:
                s.execute(
                    text(
                        """
                        UPDATE datacentre.slurm_leases
                        SET status = :st,
                            exit_code = :ec,
                            elapsed_seconds = :el,
                            gpu_hours = :gh,
                            consumed_energy_joules = :ej,
                            error = :err,
                            ended_at = now(),
                            updated_at = now()
                        WHERE lease_id = :lid
                        """
                    ),
                    {
                        "lid": lease_id,
                        "st": final_status if final_status in LEASE_STATUSES else "failed",
                        "ec": exit_code,
                        "el": elapsed_s,
                        "gh": gpu_hours,
                        "ej": energy_j,
                        "err": error_msg[:600] if error_msg else None,
                    },
                )
                if gpu_hours > 0:
                    s.execute(
                        text(
                            "UPDATE datacentre.slurm_clusters "
                            "SET gpu_hours_month = gpu_hours_month + :gh, updated_at = now() "
                            "WHERE cluster_id = :cid"
                        ),
                        {"gh": gpu_hours, "cid": cluster["cluster_id"]},
                    )
        _record_s3_safe(
            "released",
            instance=instance_id,
            run_id=rid,
            name=spec.get("name") or rid,
            gpu=cluster["gpu_model"],
            dph=cluster["dph_usd"],
            dph_aud=cluster["dph_aud"],
            started=started,
            ended=ended,
            cost=cost_usd,
            cost_aud=cost_aud,
            gpu_hours=gpu_hours,
            consumed_energy_joules=energy_j,
            status="home" if final_status == "completed" else final_status,
            provider="au-dc",
            scheduler="slurm",
            slurm_mode=cluster["mode"],
            slurm_job_id=job_id,
            cluster_id=cluster["cluster_id"],
            operator=cluster["operator"],
            facility=cluster["facility"],
            city=cluster["city"],
            **({"owner": owner} if owner else {}),
            **({"error": error_msg[:600]} if error_msg else {}),
        )

    if was_preempted:
        raise preemption.Preempted(
            f"Slurm job {job_id} on {cluster['cluster_id']} ({cluster['partition']}) was preempted "
            f"(exit={exit_code}, gpu_hours={gpu_hours:.3f}); checkpoint flushed cleanly for resume"
        )

    return {
        "run_id": rid,
        "lease_id": lease_id,
        "slurm_job_id": job_id,
        "cluster_id": cluster["cluster_id"],
        "mode": cluster["mode"],
        "status": "home" if final_status == "completed" else final_status,
        "hardware": hw_stamp,
        "elapsed_seconds": elapsed_s,
        "gpu_hours": gpu_hours,
        "consumed_energy_joules": energy_j,
    }


# ---------------------------------------------------------------------------
# Mode B Server-Side Lease Queue (Outbound-Only DC Slurm Bridge)
# ---------------------------------------------------------------------------


def enqueue_bridge_run(
    spec: dict[str, Any],
    *,
    cluster_id: str | None = None,
    owner: str | None = None,
    requested_gpus: int | None = None,
    gpu_model_filter: str | None = None,
) -> dict[str, Any]:
    """Queue an `au-only` `RunSpec` for pickup by an outbound-only Mode B DC Slurm bridge."""
    clean = json.loads(json.dumps(spec))
    residency = str(clean.get("residency") or "au-only").strip().lower()
    if residency not in ("au-only", "any"):
        raise ValueError(f"invalid residency {residency!r}")
    clean["residency"] = "au-only"
    parsed = spec_mod.RunSpec.from_dict(clean)
    rid = parsed.run_id
    cards = max(1, int(requested_gpus if requested_gpus is not None else (clean.get("cards") or 1)))
    lease_id = f"slb-{uuid.uuid4().hex[:16]}"
    cid = cluster_id.strip().lower() if cluster_id else None

    with store.session() as s:
        row = (
            s.execute(
                text(
                    f"""
                    INSERT INTO datacentre.slurm_leases (
                        lease_id, cluster_id, run_id, spec_json, mode,
                        requested_gpus, gpu_model_filter, status, owner_username
                    ) VALUES (
                        :lid, :cid, :rid, :spec, 'mode_b_bridge',
                        :gpus, :gfilter, 'queued', :owner
                    )
                    RETURNING {_LEASE_COLS}
                    """
                ),
                {
                    "lid": lease_id,
                    "cid": cid,
                    "rid": rid,
                    "spec": json.dumps(clean),
                    "gpus": cards,
                    "gfilter": gpu_model_filter.strip() if gpu_model_filter else None,
                    "owner": owner,
                },
            )
            .mappings()
            .one()
        )
    return _format_lease(dict(row))


def claim_bridge_lease(
    cluster_id: str,
    *,
    gpus_idle: int,
    gpus_active: int = 0,
    gpu_count: int | None = None,
    bridge_version: str | None = None,
    work_root: str = "/scratch/nothingup",
) -> dict[str, Any] | None:
    """Record Mode B bridge heartbeat and atomically claim one queued `au-only` lease that fits `gpus_idle`."""
    cluster = record_heartbeat(
        cluster_id,
        gpus_idle=gpus_idle,
        gpus_active=gpus_active,
        gpu_count=gpu_count,
        bridge_version=bridge_version,
    )
    if cluster["status"] != "online" or gpus_idle < 1:
        return None

    cid = cluster["cluster_id"]
    cluster_gpu = cluster["gpu_model"].upper()

    with store.session() as s:
        rows = (
            s.execute(
                text(
                    f"""
                    SELECT {_LEASE_COLS}
                    FROM datacentre.slurm_leases
                    WHERE status = 'queued'
                      AND mode = 'mode_b_bridge'
                      AND requested_gpus <= :idle
                      AND (cluster_id IS NULL OR cluster_id = :cid)
                    ORDER BY (CASE WHEN cluster_id = :cid THEN 0 ELSE 1 END), created_at ASC
                    FOR UPDATE SKIP LOCKED
                    """
                ),
                {"idle": int(gpus_idle), "cid": cid},
            )
            .mappings()
            .all()
        )
        picked = None
        for r in rows:
            gf = str(r.get("gpu_model_filter") or "").strip().upper()
            if gf and gf not in cluster_gpu and cluster_gpu not in gf:
                continue
            picked = r
            break
        if picked is None:
            return None
        updated = (
            s.execute(
                text(
                    f"""
                    UPDATE datacentre.slurm_leases
                    SET status = 'leased',
                        cluster_id = :cid,
                        leased_at = now(),
                        updated_at = now()
                    WHERE lease_id = :lid
                    RETURNING {_LEASE_COLS}
                    """
                ),
                {"cid": cid, "lid": picked["lease_id"]},
            )
            .mappings()
            .one()
        )

    lease = _format_lease(dict(updated))
    run_dir = f"{work_root.rstrip('/')}/runs/{lease['run_id']}"
    sbatch_script = render_sbatch_script(
        lease["spec"] or {},
        cluster=cluster,
        run_id=lease["run_id"],
        run_dir=run_dir,
        work_root=work_root.rstrip("/"),
        num_gpus=lease["requested_gpus"],
        object_store_uri=cluster.get("object_store_uri") or "",
    )
    return {
        "lease": lease,
        "cluster": cluster,
        "run_dir": run_dir,
        "sbatch_script": sbatch_script,
    }


def report_bridge_event(
    lease_id: str,
    *,
    cluster_id: str,
    status: str,
    slurm_job_id: str | None = None,
    progress: dict[str, Any] | None = None,
    elapsed_seconds: float | None = None,
    gpu_hours: float | None = None,
    consumed_energy_joules: float | None = None,
    exit_code: str | None = None,
    error: str | None = None,
    requeue_on_preempt: bool = True,
) -> dict[str, Any]:
    """Record a Mode B bridge status/telemetry update and mirror S3 spend/impact metering."""
    if status not in LEASE_STATUSES:
        raise ValueError(f"invalid lease status {status!r}")
    cid = str(cluster_id or "").strip().lower()
    lid = str(lease_id or "").strip()

    with store.session() as s:
        existing = (
            s.execute(
                text(f"SELECT {_LEASE_COLS} FROM datacentre.slurm_leases WHERE lease_id = :lid"),
                {"lid": lid},
            )
            .mappings()
            .first()
        )
        if existing is None:
            raise LookupError(f"unknown Slurm lease {lease_id!r}")
        if existing["cluster_id"] and str(existing["cluster_id"]).lower() != cid:
            raise PermissionError(f"lease {lease_id!r} belongs to cluster {existing['cluster_id']!r}, not {cid!r}")

        prev_status = str(existing["status"])
        prev_gpu_hours = float(existing["gpu_hours"] or 0.0)
        new_gpu_hours = float(gpu_hours) if gpu_hours is not None else prev_gpu_hours
        delta_gh = max(0.0, new_gpu_hours - prev_gpu_hours)
        is_terminal = status in TERMINAL_LEASE_STATUSES

        updated = (
            s.execute(
                text(
                    f"""
                    UPDATE datacentre.slurm_leases
                    SET status = :st,
                        slurm_job_id = COALESCE(:jid, slurm_job_id),
                        progress_json = COALESCE(:prog, progress_json),
                        elapsed_seconds = COALESCE(:el, elapsed_seconds),
                        gpu_hours = :gh,
                        consumed_energy_joules = COALESCE(:ej, consumed_energy_joules),
                        exit_code = COALESCE(:ec, exit_code),
                        error = COALESCE(:err, error),
                        started_at = CASE WHEN :st = 'running' AND started_at IS NULL THEN now() ELSE started_at END,
                        ended_at = CASE WHEN :term THEN now() ELSE ended_at END,
                        updated_at = now()
                    WHERE lease_id = :lid
                    RETURNING {_LEASE_COLS}
                    """
                ),
                {
                    "lid": lid,
                    "st": status,
                    "jid": slurm_job_id,
                    "prog": json.dumps(progress) if progress is not None else None,
                    "el": float(elapsed_seconds) if elapsed_seconds is not None else None,
                    "gh": new_gpu_hours,
                    "ej": float(consumed_energy_joules) if consumed_energy_joules is not None else None,
                    "ec": exit_code,
                    "err": error[:600] if error else None,
                    "term": is_terminal,
                },
            )
            .mappings()
            .one()
        )
        if delta_gh > 0:
            s.execute(
                text(
                    "UPDATE datacentre.slurm_clusters "
                    "SET gpu_hours_month = gpu_hours_month + :gh, updated_at = now() "
                    "WHERE cluster_id = :cid"
                ),
                {"gh": delta_gh, "cid": cid},
            )

    lease = _format_lease(dict(updated))
    cluster = get_cluster(cid)
    if cluster is not None:
        inst_id = int(cluster["instance_id"])
        if status == "submitted" and prev_status != "submitted":
            _record_s3_safe(
                "hired",
                instance=inst_id,
                run_id=lease["run_id"],
                gpu=cluster["gpu_model"],
                dph=cluster["dph_usd"],
                dph_aud=cluster["dph_aud"],
                provider="au-dc",
                scheduler="slurm",
                slurm_mode="mode_b_bridge",
                slurm_job_id=lease["slurm_job_id"],
                cluster_id=cid,
                operator=cluster["operator"],
                facility=cluster["facility"],
                city=cluster["city"],
                **({"owner": lease["owner_username"]} if lease.get("owner_username") else {}),
            )
        elif status == "running" and prev_status != "running":
            _record_s3_safe(
                "at sea",
                instance=inst_id,
                run_id=lease["run_id"],
                provider="au-dc",
                scheduler="slurm",
                slurm_mode="mode_b_bridge",
                slurm_job_id=lease["slurm_job_id"],
                cluster_id=cid,
                **({"owner": lease["owner_username"]} if lease.get("owner_username") else {}),
            )
        elif is_terminal and prev_status not in TERMINAL_LEASE_STATUSES:
            _record_s3_safe(
                "released",
                instance=inst_id,
                run_id=lease["run_id"],
                gpu=cluster["gpu_model"],
                dph=cluster["dph_usd"],
                dph_aud=cluster["dph_aud"],
                gpu_hours=lease["gpu_hours"],
                consumed_energy_joules=lease["consumed_energy_joules"],
                status="home" if status == "completed" else status,
                provider="au-dc",
                scheduler="slurm",
                slurm_mode="mode_b_bridge",
                slurm_job_id=lease["slurm_job_id"],
                cluster_id=cid,
                operator=cluster["operator"],
                facility=cluster["facility"],
                city=cluster["city"],
                **({"owner": lease["owner_username"]} if lease.get("owner_username") else {}),
                **({"error": lease["error"]} if lease.get("error") else {}),
            )

    requeued_lease: dict[str, Any] | None = None
    if status == "preempted" and requeue_on_preempt and prev_status not in TERMINAL_LEASE_STATUSES and lease.get("spec"):
        requeued_lease = enqueue_bridge_run(
            lease["spec"],
            cluster_id=None,  # Allow ANY idle AU DC Slurm cluster to pick up the resumed checkpoint!
            owner=lease.get("owner_username"),
            requested_gpus=lease["requested_gpus"],
            gpu_model_filter=lease.get("gpu_model_filter"),
        )

    return {"lease": lease, "requeued_lease": requeued_lease}


def list_leases(
    *,
    cluster_id: str | None = None,
    status: str | None = None,
    run_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {"lim": max(1, min(500, int(limit or 100)))}
    if cluster_id:
        clauses.append("cluster_id = :cid")
        params["cid"] = cluster_id.strip().lower()
    if status:
        clauses.append("status = :st")
        params["st"] = status.strip().lower()
    if run_id:
        clauses.append("run_id = :rid")
        params["rid"] = run_id.strip()
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    try:
        with store.session() as s:
            rows = (
                s.execute(
                    text(f"SELECT {_LEASE_COLS} FROM datacentre.slurm_leases {where} ORDER BY created_at DESC LIMIT :lim"),
                    params,
                )
                .mappings()
                .all()
            )
        return [_format_lease(dict(r)) for r in rows]
    except Exception:  # noqa: BLE001
        return []


