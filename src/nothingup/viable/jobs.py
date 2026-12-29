"""Ownership on the queue (2 December).

`metasystem.s2_queue_lines` is the standing queue: what will sail, in what order. It has `added_by` — a free-text note of who
asked — but no owner, so any caller who can read the queue can read every line, and a student cannot be shown
"yours" without being shown everyone's.

A **job** is the queue line, and it is owned: `owner_username` names the account that put it there, `job_id` is a
ULID (not a position, which changes as the queue drains), and `visibility` says whether the line's existence is
public. The spec itself stays in `fleet.run_specs` — content-addressed and shareable — because two students who build
the same ship must still hold two jobs.
"""

from __future__ import annotations

import re
import time

from sqlalchemy import text

from nothingup.viable import store

_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")
_FORBIDDEN_QUEUE_PREFIXES = ("cmd:", "hold:", "wait:", "fill:")
_ALLOWED_QUEUE_KINDS = frozenset({"voyage", "spec"})


def validate_run_name(name: str) -> str:
    """Strictly validate a user-supplied run name so it cannot inject queue directives or shell syntax."""
    val = str(name or "").strip()
    if not val:
        raise ValueError("run name must not be empty")
    low = val.lower()
    if any(low.startswith(pfx) for pfx in _FORBIDDEN_QUEUE_PREFIXES):
        raise ValueError(f"run name {val!r} cannot start with a queue directive prefix")
    if ":" in val or not _SAFE_RUN_NAME_RE.fullmatch(val):
        raise ValueError(
            f"invalid run name {val!r}: use 1-128 chars of [A-Za-z0-9._@-] starting with alphanumeric"
        )
    return val


def validate_queue_text(text_line: str, *, allow_cmd: bool = False) -> str:
    """Validate a queue line string against directive injection (e.g., `vast: cmd:...`)."""
    raw = str(text_line or "").strip()
    if not raw or any(ch in raw for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"invalid queue line {text_line!r}")
    # Strip at most one leading lane prefix (e.g. "vast:", "au-dc:", "mac:")
    body = raw
    head, sep, rest = raw.partition(":")
    if sep and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", head.strip()):
        body = rest.strip()
        if head.strip().lower() in ("cmd", "hold", "wait", "fill") and not (
            allow_cmd and head.strip().lower() == "cmd"
        ):
            raise ValueError(f"queue directive prefix {head.strip()!r}: is not allowed")
    low_body = body.lower()
    for pfx in _FORBIDDEN_QUEUE_PREFIXES:
        if low_body.startswith(pfx):
            if allow_cmd and pfx == "cmd:":
                return raw
            raise ValueError(f"queue directive prefix {pfx!r} is not allowed in enqueued jobs")
    return raw


def _ulid() -> str:
    """A sortable, non-enumerable id. Crockford base32 of milliseconds + 80 random bits."""
    import os

    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    now = int(time.time() * 1000)
    head = ""
    for _ in range(10):
        head = alphabet[now % 32] + head
        now //= 32
    raw = int.from_bytes(os.urandom(10), "big")
    tail = ""
    for _ in range(16):
        tail = alphabet[raw % 32] + tail
        raw //= 32
    return (head + tail)[:26]


def enqueue(
    *,
    owner: str,
    text_line: str,
    lane: str,
    spec_id: str | None = None,
    kind: str = "voyage",
    payload: str = "",
    visibility: str = "private",
    allow_cmd: bool = False,
) -> dict:
    """Put a line on the queue for `owner`, serialized with `queue_store` via the `s2.queue` advisory lock."""
    from nothingup.viable.s2_coordination import queue_store

    clean_kind = str(kind or "voyage").strip().lower()
    if not allow_cmd and clean_kind not in _ALLOWED_QUEUE_KINDS:
        raise ValueError(f"queue kind {kind!r} is not allowed")
    clean_text = validate_queue_text(text_line, allow_cmd=allow_cmd)
    if payload and clean_kind in _ALLOWED_QUEUE_KINDS:
        validate_run_name(payload)
    job_id = _ulid()
    with store.session() as s:
        queue_store.queue_lock(s)
        nxt = s.execute(text("select coalesce(max(position), -1) + 1 from metasystem.s2_queue_lines")).scalar()
        pos = int(nxt if nxt is not None else 0)
        s.execute(
            text(
                "insert into metasystem.s2_queue_lines "
                "(position, text, kind, payload, lane, added_by, added_at, job_id, owner_username, visibility, spec_id) "
                "values (:position, :text, :kind, :payload, :lane, :added_by, :added_at, :job_id, :owner, :visibility, :spec_id)"
            ),
            {
                "position": pos,
                "text": clean_text,
                "kind": clean_kind,
                "payload": payload,
                "lane": lane,
                "added_by": owner,
                "added_at": str(int(time.time())),
                "job_id": job_id,
                "owner": owner,
                "visibility": visibility,
                "spec_id": spec_id,
            },
        )
    return {"job_id": job_id, "position": pos, "owner": owner, "text": clean_text, "lane": lane}


def mine(username: str, *, limit: int = 50) -> tuple[list[dict], dict[str, int]]:
    """This caller's lines, newest first, each with its place in the whole queue."""
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select job_id, position, text, kind, payload, lane, ship, added_at, spec_id, visibility "
                    "from metasystem.s2_queue_lines where owner_username = :u order by position limit :n"
                ),
                {"u": username, "n": int(limit)},
            )
            .mappings()
            .all()
        )
        total = s.execute(text("select count(*) from metasystem.s2_queue_lines")).scalar() or 0
        at_sea = s.execute(text("select count(*) from metasystem.s2_at_sea")).scalar() or 0
    return [dict(r) for r in rows], {"queued": int(total), "at_sea": int(at_sea)}


def coordinator_status(*, stale_after_s: int = 180) -> dict:
    """Return S2 coordinator liveness and per-lane state from Postgres (`metasystem.s2_lanes` + `s2_lane_defs`)."""
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    with store.session() as s:
        lane_rows = (
            s.execute(
                text(
                    "select d.lane, d.kind, d.enabled, d.note, d.breaker_state, "
                    "coalesce(l.seats, d.seats) as seats, l.line, l.since, l.updated_at "
                    "from metasystem.s2_lane_defs d "
                    "left join metasystem.s2_lanes l on l.lane = d.lane "
                    "order by d.lane"
                )
            )
            .mappings()
            .all()
        )
    lanes_out: list[dict] = []
    latest_dt = None
    for r in lane_rows:
        upd = r["updated_at"]
        if upd is not None:
            if upd.tzinfo is None:
                upd = upd.replace(tzinfo=UTC)
            if latest_dt is None or upd > latest_dt:
                latest_dt = upd
        enabled = bool(r["enabled"])
        note = str(r.get("note") or "")
        raw_bs = r.get("breaker_state")
        bs = dict(raw_bs) if isinstance(raw_bs, dict) else {}
        paused_reason = bs.get("paused_reason")
        if not paused_reason and "| paused " in note:
            paused_reason = note.split("| paused ", 1)[1].strip()
        breaker_out = {
            **bs,
            "box_failures": int(bs.get("box_failures") or 0),
            "paused_reason": paused_reason,
        }
        lanes_out.append(
            {
                "lane": r["lane"],
                "kind": r["kind"],
                "enabled": enabled,
                "paused": not enabled,
                "note": note,
                "breaker_state": breaker_out,
                "seats": int(r["seats"]) if r["seats"] is not None else 1,
                "line": r["line"],
                "since": r["since"],
                "updated_at": upd.isoformat() if upd is not None else None,
            }
        )
    age_s = int(max(0.0, (now - latest_dt).total_seconds())) if latest_dt is not None else None
    active = age_s is not None and age_s <= int(stale_after_s)
    return {
        "active": active,
        "last_heartbeat": latest_dt.isoformat() if latest_dt is not None else None,
        "age_s": age_s,
        "stale_after_s": int(stale_after_s),
        "lanes": lanes_out,
    }


def active_and_recent(*, include_all: bool = False, recent_limit: int = 10) -> tuple[list[dict], list[dict]]:
    """Return currently running `s2_at_sea` voyages (enriched with `fleet.runs` progress + live phase) and recent history."""
    if not include_all:
        return [], []
    with store.session() as s:
        sea_rows = (
            s.execute(
                text(
                    "select a.id, a.text, a.lane, a.seat, a.kind, a.name, a.run_id, a.started, a.started_ts, a.ship, "
                    "a.phase, a.phase_detail, a.instance_id, a.gpu_name, a.dph, a.phase_updated_at, "
                    "r.status as run_status, r.tokens_seen, r.wall_minutes, r.hardware "
                    "from metasystem.s2_at_sea a "
                    "left join fleet.runs r on r.run_id = a.run_id "
                    "order by a.id desc limit 25"
                )
            )
            .mappings()
            .all()
        )
        hist_rows = (
            s.execute(
                text(
                    "select id, text, lane, started, status, run, ship, error_tail "
                    "from metasystem.s2_queue_history "
                    "order by id desc limit :n"
                ),
                {"n": int(recent_limit)},
            )
            .mappings()
            .all()
        )
    sea_out = []
    for r in sea_rows:
        d = dict(r)
        if d.get("phase_updated_at") is not None and hasattr(d["phase_updated_at"], "isoformat"):
            d["phase_updated_at"] = d["phase_updated_at"].isoformat()
        sea_out.append(d)
    return sea_out, [dict(r) for r in hist_rows]


def retry_failed(
    *,
    owner: str,
    run_id: str | None = None,
    spec_id: str | None = None,
    text_line: str | None = None,
    lane: str | None = None,
) -> dict:
    """Re-enqueue a failed voyage cleanly onto its lane without manual DB surgery."""
    from nothingup.viable.s2_coordination import queue_store

    rid = (run_id or spec_id or "").strip() or None
    line_txt = (text_line or "").strip() or None
    chosen_lane = (lane or "").strip() or None
    payload = ""
    with store.session() as s:
        if not line_txt and rid:
            hrow = (
                s.execute(
                    text(
                        "select text, lane from metasystem.s2_queue_history "
                        "where run = :rid order by id desc limit 1"
                    ),
                    {"rid": rid},
                )
                .mappings()
                .first()
            )
            if hrow:
                line_txt = str(hrow["text"])
                chosen_lane = chosen_lane or str(hrow.get("lane") or "")
        if not line_txt and rid:
            rrow = (
                s.execute(
                    text("select name from fleet.runs where run_id = :rid limit 1"),
                    {"rid": rid},
                )
                .mappings()
                .first()
            )
            if rrow and rrow.get("name"):
                name = str(rrow["name"])
                chosen_lane = chosen_lane or "vast"
                line_txt = f"{chosen_lane}: {name}" if chosen_lane != "mac" else name
        if not line_txt:
            raise LookupError("could not resolve a queue line for retry (pass run_id, spec_id, or text)")
        parsed = queue_store.parse_line(line_txt)
        chosen_lane = chosen_lane or parsed["lane"]
        payload = parsed["payload"]
        # Avoid duplicate re-enqueue if already pending or at sea
        exists_q = s.execute(
            text("select job_id from metasystem.s2_queue_lines where text = :t limit 1"),
            {"t": line_txt},
        ).scalar()
        if exists_q:
            return {"retried": False, "already_queued": True, "job_id": str(exists_q), "text": line_txt, "lane": chosen_lane}
        exists_sea = s.execute(
            text("select id from metasystem.s2_at_sea where text = :t limit 1"),
            {"t": line_txt},
        ).scalar()
        if exists_sea:
            return {"retried": False, "already_at_sea": True, "text": line_txt, "lane": chosen_lane}
    enq = enqueue(
        owner=owner,
        text_line=line_txt,
        lane=chosen_lane,
        spec_id=rid,
        kind=parsed["kind"],
        payload=payload,
        visibility="private",
    )
    return {"retried": True, **enq}


def get(job_id: str) -> dict | None:
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select job_id, position, text, kind, lane, added_at, spec_id, visibility, owner_username "
                    "from metasystem.s2_queue_lines where job_id = :j"
                ),
                {"j": job_id},
            )
            .mappings()
            .first()
        )
    return dict(row) if row else None


def cancel(job_id: str, username: str) -> dict:
    """Atomically remove this caller's line under the `s2.queue` advisory lock.

    Someone else's line is indistinguishable from a missing one, on purpose.
    """
    from nothingup.viable.s2_coordination import queue_store

    with store.session() as s:
        queue_store.queue_lock(s)
        deleted = s.execute(
            text("delete from metasystem.s2_queue_lines where job_id = :j and owner_username = :u returning job_id"),
            {"j": job_id, "u": username},
        ).scalar()
        if not deleted:
            return {"cancelled": False, "error": "no such job"}
    return {"cancelled": True, "job_id": job_id}
