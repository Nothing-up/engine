"""S1 Australian Sovereign Data-Centre SSH Pool (`datacentre.nodes` + `StaticSSHPoolProvider` execution).

Reuses Nothing Up's existing vendor-agnostic `Box` SSH/tar/zstd/rsync transport (`s1_operations/box.py`)
and deterministic CUDA container (`ghcr.io/demitonapp/thorp-box`) so any majority Australian-owned data
centre (ResetData, Firmus, NEXTDC, Macquarie, CDC, Sharon AI, Vault, DUG) can onboard 1–8+ GPU nodes via
standard SSH without requiring Kubernetes, OpenStack, or Slurm automation first.

Multi-tenant hygiene on persistent DC nodes:
- Atomic `FOR UPDATE SKIP LOCKED` lease/release in Postgres (`datacentre.nodes`).
- Optional `docker run --rm --gpus all` container execution + automatic post-run workspace & secret wipe
  (`rm -rf data/charter/<rid>* data/errands/<name>* data/checkpoints/<rid>`) before returning the node to `'idle'`.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import text

from nothingup.kernel import paths
from nothingup.viable import pricing, store

NODE_STATUSES: tuple[str, ...] = ("idle", "leased", "draining", "offline")

_COLS = (
    "node_id, provider_id, operator, facility, city, state, country, host, ssh_port, ssh_user, ssh_key_path, "
    "gpu_model, gpu_count, vram_gb, dph_aud, dph_usd, cooling, pue, container_isolation, docker_image, "
    "status, leased_by_run, leased_at, created_at"
)


def _instance_id_for_node(node_id: str) -> int:
    """Deterministic negative integer instance ID for `metasystem.s3_spend_events.instance` (avoids positive Vast IDs)."""
    digest = int.from_bytes(hashlib.sha1(node_id.encode("utf-8")).digest()[:4], "big")
    return -(10_000 + (digest % 890_000))


def _format_node(row: dict[str, Any]) -> dict[str, Any]:
    fx = pricing.usd_to_aud_rate()
    dph_aud = float(row.get("dph_aud") or 0.0)
    dph_usd = float(row.get("dph_usd") or 0.0)
    if dph_aud > 0 and dph_usd <= 0:
        dph_usd = round(dph_aud / fx, 4)
    elif dph_usd > 0 and dph_aud <= 0:
        dph_aud = round(dph_usd * fx, 4)
    return {
        "node_id": str(row["node_id"]),
        "provider_id": str(row.get("provider_id") or "au-dc"),
        "operator": str(row["operator"]),
        "facility": str(row["facility"]),
        "city": str(row.get("city") or "Melbourne"),
        "state": str(row.get("state") or "VIC"),
        "country": str(row.get("country") or "AU"),
        "host": str(row["host"]),
        "ssh_port": int(row.get("ssh_port") or 22),
        "ssh_user": str(row.get("ssh_user") or "root"),
        "ssh_key_path": row.get("ssh_key_path"),
        "gpu_model": str(row["gpu_model"]),
        "gpu_count": int(row.get("gpu_count") or 1),
        "vram_gb": int(row.get("vram_gb") or 80),
        "dph_aud": round(dph_aud, 4),
        "dph_usd": round(dph_usd, 4),
        "cooling": str(row.get("cooling") or "direct_liquid"),
        "pue": float(row["pue"]) if row.get("pue") is not None else None,
        "container_isolation": bool(row.get("container_isolation", True)),
        "docker_image": row.get("docker_image"),
        "status": str(row.get("status") or "idle"),
        "leased_by_run": row.get("leased_by_run"),
        "leased_at": row["leased_at"].isoformat() if row.get("leased_at") else None,
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
        "instance_id": _instance_id_for_node(str(row["node_id"])),
    }


def ensure_lane_def(*, seats: int = 4) -> None:
    """Register the `'au-dc'` charter lane in `metasystem.s2_lane_defs` once an Australian DC node or job exists."""
    with contextlib.suppress(Exception):
        with store.session() as s:
            s.execute(
                text(
                    """
                    INSERT INTO metasystem.s2_lane_defs (lane, kind, seats, shared_presets, resource_id, enabled, note)
                    VALUES (
                        'au-dc', 'charter', :seats, '{}', NULL, true,
                        'Australian sovereign data-centre SSH node pool (nothingup.viable.s1_operations.au_dc)'
                    )
                    ON CONFLICT (lane) DO NOTHING
                    """
                ),
                {"seats": max(1, int(seats))},
            )
        from nothingup.viable.s2_coordination import lanes

        lanes._DEFS["at"] = float("-inf")
        lanes._DEFS["defs"] = None


def register_node(
    *,
    node_id: str,
    operator: str,
    facility: str,
    host: str,
    gpu_model: str,
    gpu_count: int = 1,
    vram_gb: int = 80,
    ssh_port: int = 22,
    ssh_user: str = "root",
    ssh_key_path: str | None = None,
    provider_id: str = "au-dc",
    city: str = "Melbourne",
    state: str = "VIC",
    country: str = "AU",
    dph_aud: float = 0.0,
    dph_usd: float = 0.0,
    cooling: str = "direct_liquid",
    pue: float | None = None,
    container_isolation: bool = True,
    docker_image: str | None = None,
    status: str = "idle",
) -> dict[str, Any]:
    nid = str(node_id or "").strip().lower()
    if not nid:
        raise ValueError("node_id is required")
    if status not in NODE_STATUSES:
        raise ValueError(f"status must be one of {', '.join(NODE_STATUSES)}")
    for label, val in (("operator", operator), ("facility", facility), ("host", host), ("gpu_model", gpu_model)):
        if not str(val or "").strip():
            raise ValueError(f"{label} is required")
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
                    INSERT INTO datacentre.nodes (
                        node_id, provider_id, operator, facility, city, state, country, host, ssh_port,
                        ssh_user, ssh_key_path, gpu_model, gpu_count, vram_gb, dph_aud, dph_usd,
                        cooling, pue, container_isolation, docker_image, status
                    ) VALUES (
                        :node_id, :provider_id, :operator, :facility, :city, :state, :country, :host, :ssh_port,
                        :ssh_user, :ssh_key_path, :gpu_model, :gpu_count, :vram_gb, :dph_aud, :dph_usd,
                        :cooling, :pue, :container_isolation, :docker_image, :status
                    )
                    ON CONFLICT (node_id) DO UPDATE SET
                        provider_id = EXCLUDED.provider_id,
                        operator = EXCLUDED.operator,
                        facility = EXCLUDED.facility,
                        city = EXCLUDED.city,
                        state = EXCLUDED.state,
                        country = EXCLUDED.country,
                        host = EXCLUDED.host,
                        ssh_port = EXCLUDED.ssh_port,
                        ssh_user = EXCLUDED.ssh_user,
                        ssh_key_path = EXCLUDED.ssh_key_path,
                        gpu_model = EXCLUDED.gpu_model,
                        gpu_count = EXCLUDED.gpu_count,
                        vram_gb = EXCLUDED.vram_gb,
                        dph_aud = EXCLUDED.dph_aud,
                        dph_usd = EXCLUDED.dph_usd,
                        cooling = EXCLUDED.cooling,
                        pue = EXCLUDED.pue,
                        container_isolation = EXCLUDED.container_isolation,
                        docker_image = EXCLUDED.docker_image,
                        status = EXCLUDED.status
                    RETURNING {_COLS}
                    """
                ),
                {
                    "node_id": nid,
                    "provider_id": str(provider_id or "au-dc").strip().lower(),
                    "operator": operator.strip(),
                    "facility": facility.strip(),
                    "city": city.strip() or "Melbourne",
                    "state": state.strip() or "VIC",
                    "country": (country.strip() or "AU").upper(),
                    "host": host.strip(),
                    "ssh_port": int(ssh_port or 22),
                    "ssh_user": ssh_user.strip() or "root",
                    "ssh_key_path": ssh_key_path.strip() if ssh_key_path else None,
                    "gpu_model": gpu_model.strip(),
                    "gpu_count": max(1, int(gpu_count or 1)),
                    "vram_gb": max(1, int(vram_gb or 80)),
                    "dph_aud": aud,
                    "dph_usd": usd,
                    "cooling": cooling.strip() or "direct_liquid",
                    "pue": float(pue) if pue is not None else None,
                    "container_isolation": bool(container_isolation),
                    "docker_image": docker_image.strip() if docker_image else None,
                    "status": status,
                },
            )
            .mappings()
            .one()
        )
    ensure_lane_def()
    return _format_node(dict(r))


def list_nodes(*, status: str | None = None) -> list[dict[str, Any]]:
    if status is not None and status not in NODE_STATUSES:
        raise ValueError(f"unknown status {status!r}")
    where = "WHERE status = :st" if status else ""
    try:
        with store.session() as s:
            rows = (
                s.execute(
                    text(f"SELECT {_COLS} FROM datacentre.nodes {where} ORDER BY dph_aud ASC, node_id ASC"),
                    {"st": status},
                )
                .mappings()
                .all()
            )
        return [_format_node(dict(r)) for r in rows]
    except Exception:  # noqa: BLE001
        return []


def online_nodes(*, gpus: list[str] | None = None, min_cards: int = 1) -> list[dict[str, Any]]:
    """Return non-offline, non-draining Australian DC nodes matching optional GPU class & card count."""
    all_rows = [n for n in list_nodes() if n["status"] in ("idle", "leased") and n["gpu_count"] >= max(1, int(min_cards))]
    if not gpus:
        return all_rows
    wanted = {g.strip().upper() for g in gpus if g and g.strip()}
    if not wanted:
        return all_rows
    return [n for n in all_rows if n["gpu_model"].upper() in wanted or any(w in n["gpu_model"].upper() for w in wanted)]


def set_node_status(node_id: str, status: str) -> dict[str, Any]:
    if status not in NODE_STATUSES:
        raise ValueError(f"status must be one of {', '.join(NODE_STATUSES)}")
    with store.session() as s:
        r = (
            s.execute(
                text(
                    f"UPDATE datacentre.nodes SET status = :st, "
                    "leased_by_run = CASE WHEN :st = 'idle' THEN NULL ELSE leased_by_run END, "
                    "leased_at = CASE WHEN :st = 'idle' THEN NULL ELSE leased_at END "
                    f"WHERE node_id = :nid RETURNING {_COLS}"
                ),
                {"st": status, "nid": str(node_id).strip().lower()},
            )
            .mappings()
            .first()
        )
    if r is None:
        raise LookupError(f"no Australian DC node {node_id!r}")
    return _format_node(dict(r))


def lease_node(
    *,
    run_id: str,
    gpus: list[str] | None = None,
    min_cards: int = 1,
    max_dph_usd: float | None = None,
) -> dict[str, Any] | None:
    """Atomically claim an `'idle'` node in `datacentre.nodes` via `FOR UPDATE SKIP LOCKED`."""
    wanted = [g.strip().upper() for g in (gpus or []) if g and g.strip()]
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    f"""
                    SELECT {_COLS}
                    FROM datacentre.nodes
                    WHERE status = 'idle'
                      AND gpu_count >= :min_cards
                    ORDER BY dph_aud ASC, dph_usd ASC, node_id ASC
                    FOR UPDATE SKIP LOCKED
                    """
                ),
                {"min_cards": max(1, int(min_cards))},
            )
            .mappings()
            .all()
        )
        picked = None
        for r in rows:
            gm = str(r["gpu_model"]).upper()
            if wanted and gm not in wanted and not any(w in gm for w in wanted):
                continue
            node_fmt = _format_node(dict(r))
            if max_dph_usd is not None and node_fmt["dph_usd"] > float(max_dph_usd):
                continue
            picked = r
            break
        if picked is None:
            return None
        updated = (
            s.execute(
                text(
                    f"""
                    UPDATE datacentre.nodes
                    SET status = 'leased', leased_by_run = :rid, leased_at = now()
                    WHERE node_id = :nid
                    RETURNING {_COLS}
                    """
                ),
                {"rid": run_id, "nid": picked["node_id"]},
            )
            .mappings()
            .one()
        )
    return _format_node(dict(updated))


def release_node(
    node_id: str,
    *,
    box: Any | None = None,
    run_id: str | None = None,
    errand_name: str | None = None,
    container_isolation: bool = True,
    log=print,
) -> None:
    """Wipe per-job containers & tenant workspace files on persistent DC hardware, then mark node `'idle'`."""
    from nothingup.viable.s1_operations import charter as ch

    if box is not None and hasattr(box, "sh"):
        cleanup_parts: list[str] = []
        if container_isolation and run_id:
            cname = re.sub(r"[^a-zA-Z0-9_.-]", "-", f"thorp-{run_id}")
            cleanup_parts.append(f"docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true")
        if run_id:
            q_rid = shlex.quote(str(run_id))
            cleanup_parts.append(
                f"rm -rf {ch.REMOTE}/data/charter/{q_rid}* {ch.REMOTE}/data/checkpoints/{q_rid}"
            )
        if errand_name:
            q_err = shlex.quote(str(errand_name))
            cleanup_parts.append(f"rm -rf {ch.REMOTE}/data/errands/{q_err}*")
        if cleanup_parts:
            with contextlib.suppress(Exception):
                box.sh("; ".join(cleanup_parts), check=False, timeout=120, quiet=True)
    try:
        with store.session() as s:
            s.execute(
                text(
                    "UPDATE datacentre.nodes "
                    "SET status = CASE WHEN status = 'leased' THEN 'idle' ELSE status END, "
                    "    leased_by_run = NULL, leased_at = NULL "
                    "WHERE node_id = :nid"
                ),
                {"nid": str(node_id).strip().lower()},
            )
    except Exception as exc:  # noqa: BLE001
        log(f"au-dc: FAILED to mark node {node_id} idle ({exc!r})")


def _wrap_container_command(inner_cmd: str, *, node: dict[str, Any], run_id: str, remote_root: str) -> str:
    """Wrap command in ephemeral `--rm --gpus all` Docker container when `node['docker_image']` is set."""
    img = str(node.get("docker_image") or "").strip()
    if not node.get("container_isolation", True) or not img:
        return inner_cmd
    cname = re.sub(r"[^a-zA-Z0-9_.-]", "-", f"thorp-{run_id}")
    return (
        f"if command -v docker >/dev/null 2>&1; then "
        f"docker run --rm --gpus all --ipc=host --name {shlex.quote(cname)} "
        f"-v {shlex.quote(remote_root)}:{shlex.quote(remote_root)} -w {shlex.quote(remote_root)} "
        f"{shlex.quote(img)} sh -c {shlex.quote(inner_cmd)}; "
        f"else {inner_cmd}; fi"
    )


def _owner_of_run(rid: str) -> str | None:
    try:
        with store.session() as s:
            owner = s.execute(
                text("SELECT created_by FROM fleet.run_specs WHERE run_id = :r"),
                {"r": rid},
            ).scalar()
            if owner:
                return str(owner)
            owner = s.execute(
                text("SELECT owner_username FROM metasystem.s2_at_sea WHERE spec_id = :r LIMIT 1"),
                {"r": rid},
            ).scalar()
            return str(owner) if owner else None
    except Exception:  # noqa: BLE001
        return None


def sail_errand(
    name: str,
    command: str,
    packages: list[str],
    hours: float,
    gpus: list[str],
    home: Path,
    *,
    owner: str | None = None,
    log=print,
    sleep=time.sleep,
    box_factory=None,
    max_cost: float | None = None,
    carry: list[str] | None = None,
    apt: list[str] | None = None,
    poll_s: float = 60.0,
) -> dict[str, Any]:
    """Lease an idle Australian DC SSH node, run an errand (such as a sovereign `au-only` teaching job),
    pull outputs home, wipe tenant workspace, and release the node."""
    from nothingup.viable.s1_operations import charter as ch
    from nothingup.viable.s1_operations import errand as er
    from nothingup.viable.s3_control import charter as s3

    rid = f"errand-{name}"
    total_hours = max(0.1, float(hours) + er.SETUP_HOURS)
    max_dph = (float(max_cost) / total_hours) if (max_cost is not None and max_cost > 0) else None

    node = lease_node(run_id=rid, gpus=gpus, min_cards=1, max_dph_usd=max_dph)
    if node is None:
        online = online_nodes(gpus=gpus)
        if not online:
            raise ch.NoOffer(f"no online Australian sovereign DC node matches {', '.join(gpus) or 'any GPU'}")
        raise ch.NoOffer(
            f"all {len(online)} matching Australian sovereign DC node(s) are currently leased or above max_cost=${max_cost}"
        )

    instance = int(node["instance_id"])
    started = time.time()
    remote_out = f"data/errands/{name}"
    status, error = "lost", None
    box = None
    hire = {
        "instance": instance,
        "run_id": rid,
        "name": rid,
        "gpu": node["gpu_model"],
        "dph": node["dph_usd"],
        "dph_aud": node["dph_aud"],
        "started": started,
        "provider": "au-dc",
        "node_id": node["node_id"],
        "operator": node["operator"],
        "facility": node["facility"],
        "city": node["city"],
        **({"owner": owner} if owner else {}),
    }

    guard = ch._recallable(log)
    g = guard.__enter__()
    try:
        s3.record(
            "hired",
            **{k: v for k, v in hire.items() if k != "started"},
            started=started,
            offer=node["node_id"],
            quote=round(node["dph_usd"] * total_hours, 2),
            quote_aud=round(node["dph_aud"] * total_hours, 2),
            quote_hours=round(total_hours, 2),
            errand=True,
            command=command,
        )
        log(
            f"au-dc: leased {node['node_id']} ({node['gpu_count']}x {node['gpu_model']} at "
            f"{node['operator']} · {node['facility']}, {node['city']}) at A${node['dph_aud']:.2f}/h"
        )
        inst = {
            "ssh_host": node["host"],
            "ssh_port": node["ssh_port"],
            "ssh_user": node["ssh_user"],
            "ssh_key_path": node.get("ssh_key_path"),
            "node_id": node["node_id"],
        }
        box = (
            box_factory(inst)
            if box_factory
            else ch.Box(
                node["host"],
                node["ssh_port"],
                key_file=node.get("ssh_key_path"),
                user=node["ssh_user"],
                log=log,
            )
        )
        limit = ch.fitout_limit()
        box.deadline = time.time() + limit if limit else None
        box.wait_ssh(timeout_s=ch.BOARD_SSH_S, sleep=sleep)
        box.bootstrap()
        box.put_tar(paths.ROOT, ch.code_carried())
        if carry:
            box.put(paths.data_dir(), carry, dst="data")
        if not (node.get("container_isolation") and node.get("docker_image")):
            box.sync_env()
            if apt:
                box.sh(
                    "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
                    + " ".join(shlex.quote(x) for x in apt)
                    + " > /dev/null",
                    timeout=600,
                )
            if packages:
                box.sh(
                    f"cd {ch.REMOTE} && ~/.local/bin/uv pip install --python backend/.venv/bin/python "
                    + " ".join(shlex.quote(p) for p in packages),
                    timeout=1800,
                )

        exec_cmd = _wrap_container_command(command, node=node, run_id=rid, remote_root=ch.REMOTE)
        inner = f"cd {ch.REMOTE} && mkdir -p {remote_out} && {exec_cmd} > {remote_out}.out 2>&1; echo $? > {remote_out}.exit"
        box.sh(
            f"rm -f {ch.REMOTE}/{remote_out}.exit; nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null &",
            timeout=120,
        )
        box.deadline = None
        deadline = time.time() + max(0.5, float(hours)) * 1.5 * 3600
        with contextlib.suppress(Exception):
            s3.record("at sea", instance=instance, run_id=rid, deadline=deadline, provider="au-dc", owner=owner)
        pulled, said = time.time(), ""
        consecutive_poll_errors = 0
        max_poll_errors = 5
        while True:
            sleep(poll_s)
            if time.time() > deadline:
                status = "overran its deadline"
                with contextlib.suppress(Exception):
                    box.sh(
                        f"pkill -TERM -f {shlex.quote(remote_out)} 2>/dev/null || true; sleep 2; "
                        f"pkill -KILL -f {shlex.quote(remote_out)} 2>/dev/null || true",
                        check=False,
                        timeout=30,
                        quiet=True,
                    )
                break
            try:
                r = box.sh(
                    f"cat {ch.REMOTE}/{remote_out}.exit 2>/dev/null; echo '|'; tail -n 1 {ch.REMOTE}/{remote_out}/progress.jsonl 2>/dev/null",
                    check=False,
                    timeout=60,
                    quiet=True,
                )
                consecutive_poll_errors = 0
            except Exception as poll_exc:
                consecutive_poll_errors += 1
                if consecutive_poll_errors >= max_poll_errors:
                    raise RuntimeError(
                        f"au-dc SSH poll failed {consecutive_poll_errors} consecutive times: {poll_exc}"
                    ) from poll_exc
                log(
                    f"[au-dc:{node['node_id']}] transient poll error "
                    f"({consecutive_poll_errors}/{max_poll_errors}): {poll_exc}"
                )
                continue
            code, _, last = (r.stdout or "").partition("|")
            last = last.strip()
            if last and last != said:
                log(f"[au-dc:{node['node_id']}] {last[-300:]}")
                said = last
            if code.strip():
                status = "home" if code.strip() == "0" else f"failed (exit {code.strip()})"
                break
            if time.time() - pulled > er.PULL_EVERY_S:
                with contextlib.suppress(Exception):
                    box.get(f"{remote_out}/", home, timeout=600)
                pulled = time.time()
        box.get(f"{remote_out}/", home, timeout=1800)
        box.get(f"{remote_out}.out", home.with_suffix(".out"), timeout=300)
        if status != "home":
            tail = box.sh(f"tail -n 30 {ch.REMOTE}/{remote_out}.out", check=False, timeout=60, quiet=True).stdout or ""
            error = f"{status}: {tail.strip()[-600:]}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        g.closing()
        ended = time.time()
        elapsed_h = max(0.0, (ended - started) / 3600.0)
        cost_usd = round(elapsed_h * float(node["dph_usd"]), 4)
        cost_aud = round(elapsed_h * float(node["dph_aud"]), 4)
        try:
            release_node(
                node["node_id"],
                box=box,
                run_id=rid,
                errand_name=name,
                container_isolation=bool(node.get("container_isolation", True)),
                log=log,
            )
            with contextlib.suppress(Exception):
                s3.record(
                    "released",
                    instance=instance,
                    run_id=rid,
                    gpu=node["gpu_model"],
                    dph=node["dph_usd"],
                    dph_aud=node["dph_aud"],
                    name=rid,
                    started=started,
                    ended=ended,
                    cost=cost_usd,
                    cost_aud=cost_aud,
                    status=status,
                    errand=True,
                    provider="au-dc",
                    node_id=node["node_id"],
                    operator=node["operator"],
                    facility=node["facility"],
                    city=node["city"],
                    **({"owner": owner} if owner else {}),
                    **({"error": error[:600]} if error else {}),
                )
        finally:
            guard.__exit__(None, None, None)

    return {
        "errand": name,
        "status": status,
        "instance": instance,
        "node_id": node["node_id"],
        "operator": node["operator"],
        "facility": node["facility"],
        "city": node["city"],
        "home": str(home),
        "gpu": node["gpu_model"],
        "cost_usd": cost_usd,
        "cost_aud": cost_aud,
    }


def sail_voyage(
    spec_or_path: str | Path | dict[str, Any],
    *,
    owner: str | None = None,
    log=print,
    sleep=time.sleep,
    poll_s: float = 60.0,
    box_factory=None,
) -> dict[str, Any]:
    """Run a full training/fine-tuning `RunSpec` on an idle Australian sovereign DC SSH node via `Box`."""
    from nothingup.kernel import train_mlx as train
    from nothingup.viable.ledger import recorder
    from nothingup.viable.s1_operations import box as box_mod
    from nothingup.viable.s1_operations import charter as ch
    from nothingup.viable.s1_operations import sea_trial, shard_bucket
    from nothingup.viable.s2_coordination import charter as s2
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import charter as s5

    spec = dict(spec_or_path) if isinstance(spec_or_path, dict) else train.load_spec(spec_or_path)
    prep = train.prepare(spec)
    rid = prep.run_id
    resolved_owner = owner or _owner_of_run(rid)
    cards = max(1, int(spec.get("cards") or 1))
    want_gpus = [str(spec["gpu"])] if spec.get("gpu") else []

    node = None if str(spec.get("scheduler") or "").strip().lower() == "slurm" else lease_node(
        run_id=rid, gpus=want_gpus or None, min_cards=cards
    )
    if node is None:
        from nothingup.viable.s1_operations import slurm

        if slurm.online_clusters(gpus=want_gpus or None, min_cards=cards):
            return slurm.sail_voyage(
                spec,
                owner=resolved_owner,
                log=log,
                sleep=sleep,
                poll_s=poll_s,
            )
        raise ch.NoOffer(
            f"no idle Australian sovereign DC node in datacentre.nodes or online Slurm cluster in "
            f"datacentre.slurm_clusters satisfies {cards}x {spec.get('gpu') or 'GPU'} for {spec.get('name') or rid}"
        )

    rec = recorder()
    t = s5.terms()
    p = ch.plan(spec, prep)
    commit = train.git_commit()
    instance = int(node["instance_id"])
    started = time.time()
    est_hours = max(1.0, float(p.get("tokens_left") or 1_000_000) / (150_000.0 * cards * 3600.0) + 0.5)
    hw_stamp = (
        f"{cards}x {node['gpu_model']} · {node['operator']} "
        f"({node['facility']}, {node['city']} {node['state']}, AU)"
    )

    hire = {
        "instance": instance,
        "run_id": rid,
        "name": spec.get("name"),
        "gpu": node["gpu_model"],
        "dph": node["dph_usd"],
        "dph_aud": node["dph_aud"],
        "started": started,
        "preset": (spec.get("model") or {}).get("preset"),
        "start_step": p["start"],
        "provider": "au-dc",
        "node_id": node["node_id"],
        "operator": node["operator"],
        "facility": node["facility"],
        "city": node["city"],
        **({"owner": resolved_owner} if resolved_owner else {}),
    }

    status, counts, error = "lost", {}, None
    box = None
    with ch._recallable(log) as guard:
        try:
            s3.record(
                "hired",
                **{k: v for k, v in hire.items() if k != "started"},
                started=started,
                offer=node["node_id"],
                quote=round(node["dph_usd"] * est_hours, 2),
                quote_aud=round(node["dph_aud"] * est_hours, 2),
                quote_hours=round(est_hours, 2),
                commit=commit,
            )
            inst = {
                "ssh_host": node["host"],
                "ssh_port": node["ssh_port"],
                "ssh_user": node["ssh_user"],
                "ssh_key_path": node.get("ssh_key_path"),
                "node_id": node["node_id"],
            }
            box = (
                box_factory(inst)
                if box_factory
                else ch.Box(
                    node["host"],
                    node["ssh_port"],
                    key_file=node.get("ssh_key_path"),
                    user=node["ssh_user"],
                    log=log,
                )
            )
            limit = ch.fitout_limit()
            box.deadline = time.time() + limit if limit else None
            box.wait_ssh(timeout_s=ch.BOARD_SSH_S, sleep=sleep)
            with contextlib.suppress(Exception):
                box.groups = ch.groups_for(spec)
            box.bootstrap()
            sea_trial.card_check(box, spec, log)
            st = ch.stage(rid)
            code = ch.code_carried(spec)
            box.put_tar(paths.ROOT, code)
            (st / f"{rid}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
            (st / f"{rid}.json").write_text(json.dumps(spec, sort_keys=False, ensure_ascii=False, indent=2) + "\n")
            (st / f"{rid}.papers.json").write_text(json.dumps(store.papers_for_box(), ensure_ascii=False, indent=1))
            box.put(st, [f"{rid}.yaml", f"{rid}.json", f"{rid}.papers.json"], "data/charter")
            ch._carry_box_env(box, t, log, spec=spec)
            box.sync_env()
            aboard = ch.data_cargo(spec, prep, rid, rec)
            box.put_tar(paths.data_dir(), aboard, "data", codec="zstd")
            s2.papers(st / "ledger.sqlite", spec, rid, rec)
            box.put(st, sorted(f.name for f in st.glob("*.sqlite") if f.name != "ledger.sqlite"), "data")
            box.put(st, ["ledger.sqlite"])
            with contextlib.suppress(OSError):
                shutil.rmtree(st)
            if shard_bucket.used_for(rid):
                box.pull_shards(rid, shard_bucket.voyage_uri(rid), shard_bucket.box_token(shard_bucket.voyage_uri(rid)))
            with contextlib.suppress(Exception):
                box_mod.write_box_store_env(box, rid)
            box.launch(rid, **({"num_gpus": cards} if cards > 1 else {}))
            box.deadline = None
            deadline = time.time() + est_hours * float(t.get("overrun", 2.0)) * 3600
            with contextlib.suppress(Exception):
                s3.record("at sea", instance=instance, run_id=rid, deadline=deadline, provider="au-dc", owner=resolved_owner)
            status, counts = ch._watch(
                box, rid, p["start"], rec, hire, commit, deadline, log, sleep, poll_s,
                trial=None, vast=None, offer_type="ondemand",
            )
            counts = ch._last_pull(box, rid, p["start"], rec, hire, commit, log, sleep)
            ch._register_home(rec, rid, log)
            with contextlib.suppress(Exception):
                rec.run({"run_id": rid, "hardware": hw_stamp})
            if status == "home":
                ch.passport_at_home(rid, prep, log)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            guard.closing()
            ended = time.time()
            elapsed_h = max(0.0, (ended - started) / 3600.0)
            cost_usd = round(elapsed_h * float(node["dph_usd"]), 4)
            cost_aud = round(elapsed_h * float(node["dph_aud"]), 4)
            if box is not None:
                with contextlib.suppress(Exception):
                    box_mod.cleanup_box_store_env(box, rid)
            release_node(
                node["node_id"],
                box=box,
                run_id=rid,
                container_isolation=bool(node.get("container_isolation", True)),
                log=log,
            )
            with contextlib.suppress(Exception):
                s3.record(
                    "released",
                    instance=instance,
                    run_id=rid,
                    gpu=node["gpu_model"],
                    dph=node["dph_usd"],
                    dph_aud=node["dph_aud"],
                    name=spec.get("name") or rid,
                    preset=(spec.get("model") or {}).get("preset"),
                    started=started,
                    ended=ended,
                    cost=cost_usd,
                    cost_aud=cost_aud,
                    status=status,
                    provider="au-dc",
                    node_id=node["node_id"],
                    operator=node["operator"],
                    facility=node["facility"],
                    city=node["city"],
                    **({"owner": resolved_owner} if resolved_owner else {}),
                    **({"error": error[:600]} if error else {}),
                )
    return {
        "run_id": rid,
        "status": status,
        "node_id": node["node_id"],
        "hardware": hw_stamp,
        "cost_usd": cost_usd,
        "cost_aud": cost_aud,
        "counts": counts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nothingup.viable.s1_operations.au_dc", description="Australian sovereign DC SSH pool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list registered Australian DC SSH nodes")

    reg = sub.add_parser("register", help="register or update an Australian DC SSH GPU node")
    reg.add_argument("--node-id", required=True)
    reg.add_argument("--operator", required=True)
    reg.add_argument("--facility", required=True)
    reg.add_argument("--host", required=True)
    reg.add_argument("--port", type=int, default=22)
    reg.add_argument("--user", default="root")
    reg.add_argument("--key-path", default=None)
    reg.add_argument("--gpu", required=True)
    reg.add_argument("--cards", type=int, default=1)
    reg.add_argument("--vram-gb", type=int, default=80)
    reg.add_argument("--city", default="Melbourne")
    reg.add_argument("--state", default="VIC")
    reg.add_argument("--dph-aud", type=float, default=0.0)
    reg.add_argument("--cooling", default="direct_liquid")
    reg.add_argument("--pue", type=float, default=None)

    sail_p = sub.add_parser("sail", help="sail a RunSpec on an Australian DC SSH node")
    sail_p.add_argument("spec")

    args = ap.parse_args(argv)
    if args.cmd == "list":
        print(json.dumps({"nodes": list_nodes()}, indent=2))
        return 0
    if args.cmd == "register":
        row = register_node(
            node_id=args.node_id,
            operator=args.operator,
            facility=args.facility,
            host=args.host,
            ssh_port=args.port,
            ssh_user=args.user,
            ssh_key_path=args.key_path,
            gpu_model=args.gpu,
            gpu_count=args.cards,
            vram_gb=args.vram_gb,
            city=args.city,
            state=args.state,
            dph_aud=args.dph_aud,
            cooling=args.cooling,
            pue=args.pue,
        )
        print(json.dumps(row, indent=2))
        return 0
    if args.cmd == "sail":
        log = functools.partial(print, flush=True)
        out = sail_voyage(args.spec, log=log)
        print(json.dumps(out))
        return 0 if out["status"] == "home" else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
