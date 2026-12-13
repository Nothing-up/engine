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

import time

from sqlalchemy import text

from nothingup.viable import store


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
) -> dict:
    """Put a line on the queue for `owner`, serialized with `queue_store` via the `s2.queue` advisory lock."""
    from nothingup.viable.s2_coordination import queue_store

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
                "text": text_line,
                "kind": kind,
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
    return {"job_id": job_id, "position": pos, "owner": owner, "text": text_line, "lane": lane}


def mine(username: str, *, limit: int = 50) -> tuple[list[dict], dict[str, int]]:
    """This caller's lines, newest first, each with its place in the whole queue."""
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select job_id, position, text, kind, lane, added_at, spec_id, visibility "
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
