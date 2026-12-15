"""The standing queue in Postgres (DECISIONS.md, "One store: Postgres, by the viable system", S2): `queue_lines`
(the pending lines, in order), `at_sea` (each line that has been launched and has not yet ended) and
`queue_history` (every line that started, from queue-done.txt). A line is in exactly one of the three.

This is the queue (16 November, Justin: "the queue coordinator must never read a text file. The queue is
Postgres, always"): the coordinator reads `queue_lines` and edits it there, and `specs/queue.txt` is only the
export `thorp queue` writes for a human to read. The read-only backfill that copied the old files into these
tables is kept for the record and for `thorp store queue`; nothing else reads the files back. The line parsing
mirrors `lanes.parse` (a `vast:` prefix, a `cmd:`/`wait:` prefix, else a spec), but does not load a spec, so the
backfill never imports mlx or torch.
"""

from __future__ import annotations

import contextlib
import os
import re
from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    Text,
    delete,
    func,
    select,
    text,
)
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Mapped, mapped_column

from nothingup.viable.s3_control.models import Base

METASYSTEM = "metasystem"

# ---------------------------------------------------------------- who may edit the queue (S5, 13 November)
# Justin: "another decision that needs to be enforced by s5 policy is that only the coordinator or an explicit
# instruction from me can edit the queue". The policy is liberty_machine.POLICIES["queue"]; it is enforced here,
# where every edit of the pending lines passes. An edit names who asked (`by`): the coordinator itself, or Justin with
# his words (`justin: <what he said, or the button he pressed>`). Anything else (a system of the Liberty Machine, a
# script, a Claude session acting on its own) is refused, and files an S5 proposal instead (`thorp proposals add`).
# A caller that cannot pass `by` (a script) may set NOTHINGUP_QUEUE_BY. Every edit, allowed or refused, is logged.
COORDINATOR = "coordinator"
EDITS_LOG = "queue-edits.jsonl"  # in data/runs


class QueueEditRefused(PermissionError):
    pass


def _justin(by: str) -> bool:
    head, sep, words = by.partition(":")
    return head.strip().lower() == "justin" and bool(sep) and len(words.strip()) >= 2


def _policy_on() -> bool:
    try:
        from nothingup.viable import liberty_machine

        return liberty_machine.enforced("queue")
    except Exception:  # noqa: BLE001  the switches cannot be read: the policy's default holds
        return True


def edits_path() -> Path:
    from nothingup.kernel import paths

    return paths.data_dir() / "runs" / EDITS_LOG


def _log_edit_file(by: str, what: str, allowed: bool, reason: str = "") -> None:
    import json
    import time

    with contextlib.suppress(OSError):
        log = edits_path()
        log.parent.mkdir(parents=True, exist_ok=True)
        entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "by": by, "what": what, "allowed": allowed}
        if reason:
            entry["reason"] = reason
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _log_edit(by: str, what: str, allowed: bool, *, reason: str = "", session=None) -> None:
    """Record a queue/lane edit in `metasystem.s3_queue_edits` (24 November, VSM audit #2: S5 policy `postgres`).
    Falls back to `data/runs/queue-edits.jsonl` only when Postgres cannot be reached."""
    if session is not None:
        session.add(QueueEdit(by=by, what=what, allowed=bool(allowed), reason=reason or None))
        return
    try:
        from nothingup.viable import store

        with store.session() as s:
            s.add(QueueEdit(by=by, what=what, allowed=bool(allowed), reason=reason or None))
    except Exception:  # noqa: BLE001 - fallback when store is down or not migrated
        _log_edit_file(by, what, allowed, reason)


def _coordinator_verified() -> bool:
    """Whether this process holds the verified coordinator credential (24 November, VSM audit #3)."""
    from nothingup.viable import coordinated

    return coordinated.coordinator_active()


def check_authorise(by: str | None, what: str) -> str:
    """Validate who asked for an edit without yet recording `allowed=True` (refusals are logged immediately).

    `COORDINATOR` is accepted only when this process holds the active coordinator credential (`coordinated.as_coordinator`),
    closing the bare-string impersonation loophole (24 November, VSM audit #3).
    """
    who = (by or os.environ.get("NOTHINGUP_QUEUE_BY") or "").strip()
    if who == COORDINATOR:
        ok = _coordinator_verified()
        if not ok and _policy_on():
            why = "coordinator identity is unverified outside the live coordinator process"
            _log_edit(who, what, False, reason=why)
            raise QueueEditRefused(
                f"the queue is edited only by the live coordinator or on Justin's explicit instruction (S5 policy 'queue'); "
                f"{why}. Quote his words (by='justin: ...', the CLI's --said, or NOTHINGUP_QUEUE_BY), or file a proposal: "
                "thorp proposals add"
            )
        return who
    ok = _justin(who)
    if not ok and _policy_on():
        _log_edit(who or "(nobody named)", what, False)
        raise QueueEditRefused(
            f"the queue is edited only by the coordinator or on Justin's explicit instruction (S5 policy 'queue'); "
            f"{'asked by ' + repr(who) if who else 'no one was named'}. Quote his words (by='justin: ...', the CLI's "
            "--said, or NOTHINGUP_QUEUE_BY), or file a proposal for him: thorp proposals add"
        )
    return who or "(nobody named)"


def authorise(by: str | None, what: str, *, session=None) -> str:
    """Who asked for this edit, if they may make it: the verified coordinator, or Justin in his words. Raises
    QueueEditRefused otherwise (while S5 enforces the queue policy). `what` is the edit, for the log."""
    who = check_authorise(by, what)
    _log_edit(who, what, True, session=session)
    return who


def edits(limit: int = 200) -> list[dict]:
    """The last edits of the queue, newest first (from `metasystem.s3_queue_edits`, falling back to `queue-edits.jsonl`)."""
    try:
        from nothingup.viable import store

        with store.session() as s:
            rows = s.scalars(select(QueueEdit).order_by(QueueEdit.id.desc()).limit(limit)).all()
            return [
                {
                    "id": r.id,
                    "at": r.at.astimezone().strftime("%Y-%m-%dT%H:%M:%S") if r.at else "",
                    "by": r.by,
                    "what": r.what,
                    "allowed": bool(r.allowed),
                    **({"reason": r.reason} if r.reason else {}),
                }
                for r in rows
            ]
    except Exception:  # noqa: BLE001 - fallback when store is down or not migrated
        pass
    import json

    log = edits_path()
    if not log.exists():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines()[-limit:]:
        with contextlib.suppress(ValueError):
            rows.append(json.loads(line))
    return rows[::-1]


def record_alert(
    message: str,
    *,
    kind: str = "general",
    severity: str = "warn",
    lane: str | None = None,
    line: str | None = None,
) -> int | None:
    """Write an S2 algedonic alarm to `metasystem.s5_alerts`. Returns its row id, or None if Postgres cannot be reached."""
    from nothingup.viable import store

    sev = severity if severity in ("info", "warn", "error", "critical") else "warn"
    try:
        with store.session() as s:
            row = QueueAlert(
                severity=sev,
                kind=(kind or "general").strip(),
                lane=lane,
                line=line,
                message=message,
            )
            s.add(row)
            s.flush()
            return int(row.id)
    except Exception:  # noqa: BLE001 - an alert record must never stop the queue
        return None


def alerts(*, unacked_only: bool = True, limit: int = 100) -> list[dict]:
    """S2's algedonic alarms from `metasystem.s5_alerts`, newest first."""
    from nothingup.viable import store

    with store.session() as s:
        q = select(QueueAlert)
        if unacked_only:
            q = q.where(QueueAlert.acked_at.is_(None))
        rows = s.scalars(q.order_by(QueueAlert.id.desc()).limit(limit)).all()
        return [
            {
                "id": r.id,
                "at": r.at.isoformat(timespec="minutes") if r.at else None,
                "severity": r.severity,
                "kind": r.kind,
                "lane": r.lane,
                "line": r.line,
                "message": r.message,
                "acked_at": r.acked_at.isoformat(timespec="minutes") if r.acked_at else None,
                "acked_by": r.acked_by,
            }
            for r in rows
        ]


def ack_alert(alert_id: int, by: str | None = None) -> bool:
    """Acknowledge an S2 alert (requires S5/coordinator authorisation)."""
    from datetime import UTC

    from nothingup.viable import store

    who = check_authorise(by, f"ack alert {alert_id}")
    with store.session() as s:
        row = s.get(QueueAlert, int(alert_id))
        if row is None:
            return False
        row.acked_at = datetime.now(UTC)
        row.acked_by = who
        _log_edit(who, f"ack alert {alert_id}", True, session=s)
        return True


def enabled() -> bool:
    """Whether this process treats the store as the home queue: Postgres unconditionally at home,
    and file-backed only aboard a hired box (`NOTHINGUP_SHIP_LOG=1`)."""
    from nothingup.viable import store

    return not store.aboard()


class QueueLine(Base):
    """One pending line of the standing queue, in order (its position is the queue's own order)."""

    __tablename__ = "s2_queue_lines"
    __table_args__ = (
        CheckConstraint("visibility in ('private','public')", name="queue_lines_visibility_check"),
        CheckConstraint("kind in ('spec','cmd','intelligence','wait','hold','voyage')", name="queue_lines_kind_check"),
        CheckConstraint("owner_username is null or btrim(owner_username) <> ''", name="queue_lines_owner_not_blank"),
        Index("queue_lines_job_id", "job_id", unique=True),
        Index("queue_lines_owner", "owner_username"),
        {"schema": METASYSTEM},
    )

    position: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)  # spec, cmd, intelligence, wait, hold or voyage
    payload: Mapped[str] = mapped_column(Text)  # the spec path under specs/, the shell command, or the voyage waited for
    lane: Mapped[str] = mapped_column(Text)  # mac or vast
    added_by: Mapped[str | None] = mapped_column(Text)
    added_at: Mapped[str | None] = mapped_column(Text)
    # the ship the line is building, read from the line itself (16 November, Justin: "goal attribution
    # shouldn't be enforced from expeditions they should be enforced from the ship"): a spec's
    # `chartered.size` else its `model.preset`; a cmd's the ship of the run it names. NULL where the line
    # names no ship (a rule, the queue's own upkeep, or a spec not written yet).
    ship: Mapped[str | None] = mapped_column(Text)
    # optional provenance, free text, never required and never checked against an expedition (16 November):
    # a goal id a person or an older caller wrote. It is not the line's attribution any more.
    goal_id: Mapped[str | None] = mapped_column(Text)
    # ownership & stable identity (2 December, migration c8d9e0f1a2b3 + e0f1a2b3c4d5)
    job_id: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("gen_random_uuid()::text"))
    owner_username: Mapped[str | None] = mapped_column(Text)
    visibility: Mapped[str] = mapped_column(Text, nullable=False, default="private", server_default="private")
    spec_id: Mapped[str | None] = mapped_column(Text)


class QueueHistory(Base):
    """One line that left the queue and started (from queue-done.txt: started, the line, its exit status)."""

    __tablename__ = "s2_queue_history"
    __table_args__ = {"schema": METASYSTEM}

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    text: Mapped[str] = mapped_column(Text)
    lane: Mapped[str | None] = mapped_column(Text)
    started: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    run: Mapped[str | None] = mapped_column(Text)
    ship: Mapped[str | None] = mapped_column(Text)  # the ship it built, carried from its at-sea row
    goal_id: Mapped[str | None] = mapped_column(Text)  # optional provenance, carried from its at-sea row
    error_tail: Mapped[str | None] = mapped_column(Text)  # sanitized last 30 lines / 2 KB on failure


class AtSea(Base):
    """One line that has left the queue and has not yet ended (11 November). Until this table, what was at sea
    lived only in the coordinator's memory: the line was deleted from `queue_lines` before the launch and
    `queue_history` was written only when the coordinator saw the exit, so a coordinator that died took the
    record of its voyages with it. The row is written in the step that takes the line, given its pid when the
    process exists, and deleted in the step that writes the line's history; a restarted coordinator adopts
    every row it finds (`lanes.run`)."""

    __tablename__ = "s2_at_sea"
    __table_args__ = {"schema": METASYSTEM}

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    text: Mapped[str] = mapped_column(Text)  # the line as it was queued
    lane: Mapped[str] = mapped_column(Text)  # mac or vast
    seat: Mapped[int] = mapped_column(Integer, default=0)  # the lane's seat (the helm slot on the Mac)
    kind: Mapped[str] = mapped_column(Text)  # spec, cmd or intelligence (a wait: never goes to sea)
    name: Mapped[str | None] = mapped_column(Text)  # the voyage's name, when the line is a voyage
    run_id: Mapped[str | None] = mapped_column(Text)  # its run id: where an adopted voyage's outcome is read
    pid: Mapped[int | None] = mapped_column(Integer)  # null between the take and the launch
    started: Mapped[str | None] = mapped_column(Text)  # as the coordinator writes it (ISO, its own clock)
    started_ts: Mapped[float | None] = mapped_column(Float)  # the same moment in seconds: a cmd:'s deadline
    coordinator: Mapped[int | None] = mapped_column(Integer)  # the pid of the coordinator that launched it
    # the ship it builds, carried from its queue_lines row when it is taken (16 November: attribution comes from
    # the ship, not an expedition goal)
    ship: Mapped[str | None] = mapped_column(Text)
    # optional provenance, carried from its queue_lines row (12 November: until this column the goal was lost the
    # moment a line sailed); never required, never checked against an expedition (16 November)
    goal_id: Mapped[str | None] = mapped_column(Text)
    # live voyage telemetry (15 December): phase progression, step/loss/tok/s detail, Vast instance & pricing
    phase: Mapped[str | None] = mapped_column(Text)
    phase_detail: Mapped[str | None] = mapped_column(Text)
    instance_id: Mapped[int | None] = mapped_column(BigInteger)
    gpu_name: Mapped[str | None] = mapped_column(Text)
    dph: Mapped[float | None] = mapped_column(Float)
    phase_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class QueueAlert(Base):
    """Algedonic channel in Postgres (`metasystem.s5_alerts`): operational alarms
    (stalls, breakers, missing specs, gate refusals, orphans, lost voyages, idle lanes, failures),
    routed directly to S5's feedback inbox."""

    __tablename__ = "s5_alerts"
    __table_args__ = (
        CheckConstraint("severity in ('info', 'warn', 'error', 'critical')", name="s2_alerts_severity_check"),
        Index("s2_alerts_unacked", "acked_at", "at"),
        Index("s2_alerts_kind_lane", "kind", "lane", "at"),
        {"schema": METASYSTEM},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    severity: Mapped[str] = mapped_column(Text, default="warn", server_default="warn")
    kind: Mapped[str] = mapped_column(Text, default="general", server_default="general")
    lane: Mapped[str | None] = mapped_column(Text)
    line: Mapped[str | None] = mapped_column(Text)
    message: Mapped[str] = mapped_column(Text)
    acked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    acked_by: Mapped[str | None] = mapped_column(Text)


class QueueEdit(Base):
    """S3* append-only audit log of every queue, lane, and seat edit (`metasystem.s3_queue_edits`)."""

    __tablename__ = "s3_queue_edits"
    __table_args__ = (Index("s2_queue_edits_at", "at"), {"schema": METASYSTEM})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    by: Mapped[str] = mapped_column(Text)
    what: Mapped[str] = mapped_column(Text)
    allowed: Mapped[bool] = mapped_column(Boolean)
    reason: Mapped[str | None] = mapped_column(Text)


def tables() -> list:
    """The tables this module defines, for the test fixtures' truncate."""
    return [m.local_table for m in Base.registry.mappers if m.class_.__module__ == __name__]


def _specs() -> Path:
    from nothingup.kernel import paths

    return paths.resolve("specs")


def parse_line(text: str) -> dict:
    """One queue line, read the way `lanes.parse` reads it, without loading the spec (no mlx, no torch).

    S4's scheduled intelligence audit keeps its `cmd:` prefix but is its own kind (`intelligence`), so the queue
    page can draw it apart from a general step (12 November)."""
    from nothingup.viable.s2_coordination.lanes import FILL, is_intelligence, split_lane

    if text.strip().startswith(FILL):  # `fill: <line>` (19 November) is the line inside, sailing only in spare time
        text = text.strip()[len(FILL) :].strip()
    lane, s = split_lane(text)  # `vast: <spec>`, or any lane metasystem.s2_lane_defs names (11 November, item 11)
    if s.startswith("cmd:"):
        kind = "intelligence" if is_intelligence(s) else "cmd"
        return {"kind": kind, "payload": s[len("cmd:") :].strip(), "lane": lane}
    if s.startswith("wait:"):
        return {"kind": "wait", "payload": s[len("wait:") :].strip(), "lane": lane}
    if s.startswith("hold:"):
        return {"kind": "hold", "payload": s[len("hold:") :].strip(), "lane": lane}
    return {"kind": "spec", "payload": s, "lane": lane}


def audit() -> list[dict]:
    """Every pending line against the charter rule: a spec line must carry `chartered`, its size must have a current
    version, and the spec must re-render to it; `cmd`/intelligence/wait/hold lines are not voyages and are exempt."""
    from nothingup.kernel import paths
    from nothingup.viable import charter_render, charter_store
    from nothingup.viable.s2_coordination import specs as spec_io

    out = []
    for r in lines():
        parsed = parse_line(r["text"])
        if parsed["kind"] != "spec":
            out.append({"text": r["text"], "kind": parsed["kind"], "status": "exempt"})
            continue
        spec = spec_io.load_spec(parsed["payload"])
        if spec is None:
            out.append({
                "text": r["text"],
                "kind": "spec",
                "status": "missing",
                "detail": f"no spec in fleet.run_specs or {paths.resolve('specs') / parsed['payload']}(.json|.yaml)",
            })
            continue
        size = (spec.get("model") or {}).get("preset") or ""
        ch = spec.get("chartered") or {}
        try:
            cur = charter_store.current_version(size) if size else None
            label = (charter_store.version_row(size, cur).get("label") if cur else None)
        except KeyError:
            cur, label = None, None
        if not ch:
            out.append({"text": r["text"], "kind": "spec", "size": size, "current": cur, "label": label,
                        "status": "not-chartered",
                        "detail": f"render it from {size} v{cur} ({label})" if cur else f"no current charter for {size or 'its size'}"})
            continue
        arm = ch.get("arm")
        if arm and arm != "base":
            try:
                from sqlalchemy import text as _sql

                from nothingup.viable import store as _store

                with _store.session() as _s:
                    ship = _s.execute(
                        _sql("select key, size from fleet.ships where role = 'arm' and (key = :a or name = :a) limit 1"),
                        {"a": arm},
                    ).first()
            except Exception:  # noqa: BLE001
                ship = None
            out.append({"text": r["text"], "kind": "spec", "size": size, "current": cur, "label": label,
                        "status": "arm" if ship else "drifted",
                        "detail": f"an arm of {ship[1] or size}" if ship else f"names the arm {arm!r}, which no ship carries"})
            continue
        if size and cur is not None and ch.get("version") != cur:
            out.append({"text": r["text"], "kind": "spec", "size": size, "current": cur, "label": label,
                        "status": "stale", "detail": f"chartered to v{ch.get('version')}; the current is v{cur}"})
            continue
        why = charter_render.check(spec)
        out.append({"text": r["text"], "kind": "spec", "size": size, "current": cur, "label": label,
                    "status": "chartered" if not why else "drifted",
                    "detail": "re-renders to its version" if not why else "; ".join(why[:3])})
    return out


def pending(queue: Path) -> list[str]:
    """The lines of a queue FILE, read only by the one-way `backfill`/`verify` (kept for `thorp store queue`).
    The coordinator reads `pending_texts()`, never this (16 November: it was the other way round, and the file
    had fallen twelve lines behind the store while the coordinator sailed it)."""
    if not queue.exists():
        return []
    return [
        ln.strip()
        for ln in queue.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]


def history(done: Path) -> list[dict]:
    """Every line of a queue-done FILE as {text, started, status}, read only by the one-way `backfill`/`verify`
    (`<ISO ts> <line> <exit status>`). The coordinator writes and reads the store's `queue_history`."""
    if not done.exists():
        return []
    out = []
    for ln in done.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) < 3:
            continue
        out.append({"text": " ".join(parts[1:-1]), "started": parts[0], "status": parts[-1]})
    return out


def backfill(queue: Path | None = None, done: Path | None = None) -> dict:
    """Copy the OLD queue files into the store, read-only, for the record and for `thorp store queue`: queue_lines
    from queue.txt, queue_history from queue-done.txt. Since the cut-over of 16 November nothing runs this to make
    the queue live; the coordinator reads the store directly. A no-op in counts on a second run (it replaces
    both tables)."""
    from nothingup.viable import store

    queue = queue or _specs() / "queue.txt"
    done = done or _specs() / "queue-done.txt"
    lines = pending(queue)
    hist = history(done)
    line_rows = [
        {"position": i, "text": t, "ship": ship_of_line(t), **parse_line(t)} for i, t in enumerate(lines)
    ]
    hist_rows = [
        {"text": h["text"], "started": h["started"], "status": h["status"],
         "lane": parse_line(h["text"])["lane"], "run": None, "ship": ship_of_line(h["text"])}
        for h in hist
    ]
    with store.session() as s:
        _lock(s)
        s.execute(delete(QueueLine))
        s.execute(delete(QueueHistory))
        if line_rows:
            s.execute(insert(QueueLine).values(line_rows))
        if hist_rows:
            for i, row in enumerate(hist_rows, start=1):
                row["id"] = i
            s.execute(insert(QueueHistory).values(hist_rows))
        # the backfill gives the history explicit ids; move the sequence past them or the next record() collides
        s.execute(
            text(
                "select setval(pg_get_serial_sequence('metasystem.s2_queue_history', 'id'), "
                "(select coalesce(max(id), 1) from metasystem.s2_queue_history))"
            )
        )
    return {"queue_lines": len(line_rows), "queue_history": len(hist_rows)}


def verify(queue: Path | None = None, done: Path | None = None) -> bool:
    """The store's counts against the old queue files (queue_lines vs the file's pending lines, queue_history vs
    its done lines), for the one-way backfill's check. Not a check the live queue has to pass (16 November)."""
    from nothingup.viable import store

    queue = queue or _specs() / "queue.txt"
    done = done or _specs() / "queue-done.txt"
    want = (len(pending(queue)), len(history(done)))
    with store.session() as s:
        got = (
            s.scalar(select(func.count()).select_from(QueueLine)),
            s.scalar(select(func.count()).select_from(QueueHistory)),
        )
    return got == want


# ---------------------------------------------------------------- the live queue
#
# The store IS the queue (16 November, Justin: "the queue coordinator must never read a text file. The queue is
# Postgres, always"). The coordinator reads `lines`, takes with `take`, and records each line's exit with
# `record`; `add`, `move` and `drop` are what `thorp queue` edits. `export` writes the file from the store, so
# `queue.txt` is a readable copy rather than a second source, and nothing reads it back.


def _rows(s) -> list[dict]:
    """The pending lines, in order, inside an open session. The kind is read from the line's text for
    unowned legacy rows (so an old intelligence audit stored as `cmd` reads cleanly), while owned `voyage`
    jobs preserve their declared kind and ownership fields across queue rewrites."""
    rows = s.scalars(select(QueueLine).order_by(QueueLine.position)).all()
    return [
        {
            "position": r.position,
            "text": r.text,
            "kind": r.kind if r.kind == "voyage" else parse_line(r.text)["kind"],
            "payload": r.payload,
            "lane": r.lane,
            "ship": r.ship,
            "goal_id": r.goal_id,
            # kept so `_write` does not blank them: every rewrite of the queue (a take, a move, a drop) wrote
            # the rows back from this dict, and without these fields lines lost ownership, job_id, and provenance
            "added_by": r.added_by,
            "added_at": r.added_at,
            "job_id": r.job_id,
            "owner_username": r.owner_username,
            "visibility": r.visibility or "private",
            "spec_id": r.spec_id,
        }
        for r in rows
    ]


def lines() -> list[dict]:
    """The pending lines, in order."""
    from nothingup.viable import store

    with store.session() as s:
        return _rows(s)


def pending_texts() -> list[str]:
    """The pending lines as the coordinator reads them (a list of strings, in order)."""
    return [r["text"] for r in lines()]


def _lock(s) -> None:
    """One edit of the queue at a time, held to the end of this transaction (18 November, the audit: every edit read the
    whole queue and wrote it back, at READ COMMITTED with no lock, so a `move` that read before the coordinator's
    `take_to_sea` committed wrote the line back and it sailed twice, or an edit was lost). It is the FIRST statement
    of each editing transaction, before `_rows` reads: the rows read are then the committed ones, and the next
    editor waits. The same advisory-lock pattern as `s2_coordination.charter` (the fold of one run at a time)."""
    s.execute(text("select pg_advisory_xact_lock(hashtext('s2.queue'))"))


queue_lock = _lock  # shared with `nothingup.viable.jobs` so every writer to `metasystem.s2_queue_lines` serializes on one lock


def _new_job_id() -> str:
    from nothingup.viable.jobs import _ulid

    return _ulid()


def _write(rows: list[dict], s) -> None:
    """Replace the pending queue with `rows` (positions 0..n, in the order given). Called only after `_lock(s)`.

    Preserves `job_id`, `owner_username`, `visibility`, and `spec_id` on every row so owned student/factory
    jobs never lose their identity or ownership when another line is added, moved, taken, or dropped.
    """
    s.execute(delete(QueueLine))
    if rows:
        s.execute(
            insert(QueueLine).values(
                [
                    {
                        "position": i,
                        "text": r["text"].strip(),
                        "kind": r["kind"],
                        "payload": r["payload"],
                        "lane": r["lane"],
                        "ship": r.get("ship"),
                        "added_by": r.get("added_by"),
                        "added_at": r.get("added_at"),
                        "goal_id": r.get("goal_id"),
                        "job_id": r.get("job_id") or _new_job_id(),
                        "owner_username": r.get("owner_username"),
                        "visibility": r.get("visibility") or "private",
                        "spec_id": r.get("spec_id"),
                    }
                    for i, r in enumerate(rows)
                ]
            )
        )


# ---------------------------------------------------------------- the ship a line builds (16 November)
#
# Justin: "goal attribution shouldn't be enforced from expeditions they should be enforced from the ship." A
# line's attribution is the ship it builds, read from the line itself: a spec's `chartered.size`, else its
# `model.preset` (`1m`, `21m`); for a `cmd:`, the ship of the run it names (`thorp score 1m@c4-...` -> `1m`).
# `goal_id` stays on the row as optional provenance: free text, nullable, never required and never checked
# against an expedition. So this module imports neither `expedition_goals` nor `fleet` to judge a line.


def _spec_of(payload: str) -> dict | None:
    """The spec a queue line names, read from the ships folder (`.json` or `.yaml`, no trainer, no mlx, no torch)."""
    from nothingup.viable.s2_coordination import specs as spec_io

    return spec_io.load_spec(payload)


def _ship_of_spec(payload: str) -> str | None:
    """The ship a spec builds: its `chartered.size`, else its `model.preset` ("" when it names neither)."""
    spec = _spec_of(payload)
    if spec is None:
        return None
    ch = spec.get("chartered")
    if isinstance(ch, dict) and str(ch.get("size") or "").strip():
        return str(ch["size"]).strip()
    preset = str(((spec.get("model") or {}).get("preset")) or "").strip()
    return preset or None


def _ship_in_words(words: str) -> str | None:
    """The ship a run name names: `1m@c4-...`, `fitouts/9m@v0.0.6`, `400k@c21-...`, `7m@c6-...` -> the size at its head."""
    from nothingup.kernel.models import registry, sizes

    for tok in re.split(r"[\s\"'=,;()\[\]]+", words):
        head = tok.rsplit("/", 1)[-1]
        head = re.split(r"[@-]", head, maxsplit=1)[0]
        if head in registry.PRESETS or head in sizes.KEPT:
            return head
    return None


def ship_of_line(text: str) -> str | None:
    """The ship a queue line builds, read from the line itself; None where it names none.

    A spec: its `chartered.size`, else its `model.preset`. A `cmd:`/intelligence: the ship of the run it names.
    A `wait:` or a `hold:` is a rule about other lines, not a ship."""
    parsed = parse_line(text)
    if parsed["kind"] == "spec":
        return _ship_of_spec(parsed["payload"])
    if parsed["kind"] in ("cmd", "intelligence"):
        return _ship_in_words(parsed["payload"])
    return None


def add(text: str, top: bool = False, ship: str | None = None, goal_id: str | None = None,
        by: str | None = None, *, charter: bool = True) -> None:  # fmt: skip
    """Queue one line (at the end, or at the top when `top`). Refuses a line already queued.

    The line's attribution is the SHIP it builds, read from the line itself (16 November, Justin: "goal
    attribution shouldn't be enforced from expeditions they should be enforced from the ship"): `ship` may be
    given by a caller that already parsed the line, otherwise `ship_of_line` reads it. A spec whose file exists
    and names neither `chartered.size` nor `model.preset` is refused, because the drift audit already assumes
    one. A spec whose file is not written yet is let in with no ship, for the gate to judge: the queue has always
    been able to hold such a line. A `cmd:` or a rule that names no ship is the exception, and is kept with none.

    `goal_id` is optional provenance: free text, nullable, never required and never checked against an
    expedition (a line queues with no goal). `charter=False` is for the coordinator re-queueing a line it already
    held, and for the fitout builder's old specs; a manual line and a rendered arm use the default and must carry
    `chartered`. `by` is who asked (see `authorise`).

    The queue is insertion order: a line goes at the end, or at the top with `top=True`, and nothing re-sorts it by
    a priority any more (16 November, Justin: "Priority ordering changes too often, retire it"). The old sort moved
    a line below the voyages it reads; that repair is gone, so a line added above a voyage it reads can sail first
    (the coordinator only waits on what is queued above it)."""
    import time

    from nothingup.viable import store

    text = text.strip()
    if not text:
        return
    what = f"add {text}" + (" at the top" if top else "")
    who = check_authorise(by, what)
    parsed = parse_line(text)
    if ship is None:
        ship = ship_of_line(text)
    if parsed["kind"] == "spec" and charter:
        # the charter's early gate (15 November): a new spec must render from its charter. A path the store cannot
        # find is left to the gate (the queue can hold a line before its file exists); the Liberty Machine policy
        # is the final word. It is checked before the ship, so a missing `chartered` says so in those words.
        from nothingup.viable import charter_policy

        if why := charter_policy.check_queue_line(text):
            raise ValueError(f"{text!r} {why}")
    if parsed["kind"] == "spec" and not ship and _spec_of(parsed["payload"]) is not None:
        raise ValueError(
            f"{text!r} names no ship: its spec gives neither `chartered.size` nor `model.preset` "
            "(the queue judges a line by the ship it builds)"
        )
    with store.session() as s:
        _lock(s)
        rows = _rows(s)
        if any(r["text"] == text for r in rows):
            raise ValueError(f"{text!r} is already queued")
        row = {
            "text": text,
            **parsed,
            "ship": ship or None,
            "added_by": who,
            "added_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "goal_id": goal_id or None,
        }
        _write(([row] + rows) if top else (rows + [row]), s)
        _log_edit(who, what, True, session=s)


def set_goal(text: str, goal_id: str, by: str | None = None) -> bool:
    """Give a pending line optional provenance (a goal id), free text: it is not checked against an expedition
    (16 November). False when no such line is queued."""
    from sqlalchemy import update

    from nothingup.viable import store

    authorise(by, f"goal {goal_id} for {text.strip()}")
    with store.session() as s:
        _lock(s)  # an update must not land between another editor's read and its rewrite of the whole queue
        r = s.execute(update(QueueLine).where(QueueLine.text == text.strip()).values(goal_id=str(goal_id)))
        return bool(r.rowcount)


def take(text: str) -> bool:
    """Remove the first copy of this line (it has started); False when it is no longer queued."""
    from nothingup.viable import store

    text = text.strip()
    with store.session() as s:
        _lock(s)
        rows = _rows(s)
        for i, r in enumerate(rows):
            if r["text"] == text:
                _write(rows[:i] + rows[i + 1 :], s)
                return True
    return False


# ---------------------------------------------------------------- what is at sea (11 November)

_SEA_FIELDS = (
    "lane",
    "seat",
    "kind",
    "name",
    "run_id",
    "pid",
    "started",
    "started_ts",
    "coordinator",
    "ship",
    "goal_id",
    "phase",
    "phase_detail",
    "instance_id",
    "gpu_name",
    "dph",
    "phase_updated_at",
)


def _sea_row(line: str, fields: dict) -> AtSea:
    known = {k: fields[k] for k in _SEA_FIELDS if fields.get(k) is not None}
    parsed = parse_line(line)
    known.setdefault("lane", parsed["lane"])
    known.setdefault("kind", parsed["kind"])
    known.setdefault("seat", 0)
    if "ship" not in known:  # no queued row carried one (an adopted process): read it off the line itself
        known["ship"] = ship_of_line(line)
    return AtSea(text=line.strip(), **known)


def to_sea(line: str, **fields) -> int:
    """Write the at-sea row of a line that is being launched; returns the row's id. For a process adopted from
    the old pid file, where there is no queued line to take in the same step (a line the coordinator takes from
    the store goes through `take_to_sea`, so it is never in neither place)."""
    from nothingup.viable import store

    with store.session() as s:
        row = _sea_row(line, fields)
        s.add(row)
        s.flush()
        return int(row.id)


def take_to_sea(line: str, **fields) -> int | None:
    """Take the first copy of this line from the queue and write its at-sea row, in one transaction: the line
    is in `queue_lines` or in `at_sea`, never in neither. Returns the row's id, or None when the line is no
    longer queued (edited away meanwhile)."""
    from nothingup.viable import store

    line = line.strip()
    with store.session() as s:
        _lock(s)
        rows = _rows(s)
        for i, r in enumerate(rows):
            if r["text"] == line:
                _write(rows[:i] + rows[i + 1 :], s)
                # the ship (and any goal provenance) goes to sea with the line: the queued row is deleted
                # here, and with it the only record of what the line builds (16 November)
                carried = {k: r[k] for k in ("ship", "goal_id") if r.get(k)}
                row = _sea_row(line, {**carried, **fields})
                s.add(row)
                s.flush()
                return int(row.id)
    return None


def set_pid(row_id: int, pid: int) -> None:
    """The launched process's pid, written to its at-sea row the moment the process exists."""
    from nothingup.viable import store

    with store.session() as s:
        row = s.get(AtSea, int(row_id))
        if row is not None:
            row.pid = int(pid)


def from_sea(row_id: int) -> None:
    """Remove an at-sea row with no history: a launch that failed and is being requeued, or a row whose
    history the store could not take and the fallback file kept."""
    from nothingup.viable import store

    with store.session() as s:
        s.execute(delete(AtSea).where(AtSea.id == int(row_id)))


def at_sea() -> list[dict]:
    """Every line at sea, oldest first, as the coordinator recorded it."""
    from nothingup.viable import store

    with store.session() as s:
        return [
            {"id": r.id, "text": r.text, **{k: getattr(r, k) for k in _SEA_FIELDS}}
            for r in s.scalars(select(AtSea).order_by(AtSea.id))
        ]


def update_at_sea_phase(
    run_id: str,
    phase: str,
    detail: str | None = None,
    *,
    instance_id: int | None = None,
    gpu: str | None = None,
    dph: float | None = None,
) -> bool:
    """Update live phase telemetry on `metasystem.s2_at_sea` for `run_id`. Never raises."""
    if not run_id or not enabled():
        return False
    from datetime import UTC

    from nothingup.viable import store

    try:
        with store.session() as s:
            sets = ["phase = :phase", "phase_updated_at = :now"]
            params: dict = {
                "rid": str(run_id),
                "phase": str(phase),
                "now": datetime.now(UTC),
            }
            if detail is not None:
                sets.append("phase_detail = :detail")
                params["detail"] = str(detail)[:2048]
            if instance_id is not None:
                sets.append("instance_id = :iid")
                params["iid"] = int(instance_id)
            if gpu is not None:
                sets.append("gpu_name = :gpu")
                params["gpu"] = str(gpu)
            if dph is not None:
                sets.append("dph = :dph")
                params["dph"] = float(dph)
            r = s.execute(
                text(f"update metasystem.s2_at_sea set {', '.join(sets)} where run_id = :rid"),
                params,
            )
            return bool(r.rowcount)
    except Exception:  # noqa: BLE001 - live telemetry must never interrupt a voyage
        return False


def record(line: str, started: str, status: str, at_sea: int | None = None, error_tail: str | None = None) -> None:
    """Write a line that ended to queue_history (the queue-done.txt row, in the store). `at_sea` is the id of
    the line's at-sea row, deleted in the same transaction: the line leaves the sea as it enters the history."""
    from nothingup.viable import store

    # `line`, not `text`: a parameter named `text` shadowed sqlalchemy.text below and made every
    # record fail with "'str' object is not callable" (10 November, after the sequence resync).
    line = line.strip()
    status_str = str(status)
    with store.session() as s:
        # one record at a time, serialized with the queue's other editors (24 November, the audit): two
        # records that resynced the sequence together drew the same id and one died on queue_history_pkey
        # (a release's record was lost entirely); a backfill's wholesale delete could take a just-written row.
        # The sequence itself is resynced by the backfill, the only writer that gives ids by hand; a record
        # trusts nextval (10 November's stale sequence came from the backfill, which now resyncs).
        _lock(s)
        sea = s.get(AtSea, int(at_sea)) if at_sea is not None else None
        tail = error_tail
        if tail is None and sea is not None and status_str not in ("0", "home", "already-finished", "released"):
            if sea.run_id:
                with contextlib.suppress(Exception):
                    row_tail = s.execute(
                        text(
                            "select detail->>'error_tail' from metasystem.s3_spend_events "
                            "where run_id = :rid and detail ? 'error_tail' "
                            "order by id desc limit 1"
                        ),
                        {"rid": sea.run_id},
                    ).scalar()
                    if row_tail:
                        tail = str(row_tail)[:2048]
            if not tail and sea.phase == "failed" and sea.phase_detail:
                tail = str(sea.phase_detail)[:2048]
        s.add(
            QueueHistory(
                text=line,
                lane=parse_line(line)["lane"],
                started=started,
                status=status_str,
                run=(sea.run_id if sea is not None else None),
                ship=(sea.ship if sea is not None else None) or ship_of_line(line),
                goal_id=sea.goal_id if sea is not None else None,
                error_tail=tail[:2048] if tail else None,
            )
        )
        if at_sea is not None:
            s.execute(delete(AtSea).where(AtSea.id == int(at_sea)))


def name_of(row: dict) -> str | None:
    """The voyage a spec line sails (its spec's `name`), or None (resolves `.json` and `.yaml`)."""
    if row.get("kind") != "spec":
        return None
    spec = _spec_of(row["payload"])
    return spec.get("name") if spec else None


def move(text: str, to: int, by: str | None = None) -> None:
    """Move a line to 1-based position `to`."""
    from nothingup.viable import store

    text = text.strip()
    what = f"move {text} to {to}"
    who = check_authorise(by, what)
    with store.session() as s:
        _lock(s)
        rows = _rows(s)
        i = next((k for k, r in enumerate(rows) if r["text"] == text), None)
        if i is None:
            raise LookupError(f"{text!r} is not queued")
        row = rows.pop(i)
        j = max(0, min(len(rows), int(to) - 1))
        rows.insert(j, row)
        _write(rows, s)
        _log_edit(who, what, True, session=s)


def release(text: str | None = None, by: str | None = None) -> str | None:
    """Release a hold: the named `hold:` line, or the first one in the queue. It leaves the queue and its
    release is kept in the history (status `released`) in ONE atomic transaction (24 November, VSM audit #2)."""
    import time

    from nothingup.viable import store

    what = f"release {text.strip() if text else 'the first hold'}"
    who = check_authorise(by, what)
    with store.session() as s:
        _lock(s)
        rows = _rows(s)
        want = text.strip() if text else None
        i = next((k for k, r in enumerate(rows) if r["kind"] == "hold" and (want is None or r["text"] == want)), None)
        if i is None:
            return None
        line = rows[i]["text"]
        _write(rows[:i] + rows[i + 1 :], s)
        s.add(
            QueueHistory(
                text=line,
                lane=parse_line(line)["lane"],
                started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                status="released",
                run=None,
                ship=rows[i].get("ship"),
                goal_id=rows[i].get("goal_id"),
            )
        )
        _log_edit(who, what, True, session=s)
    return line


def drop(text: str, by: str | None = None) -> bool:
    """Remove a line (the same as take, but named for the operator, and asked by someone: see `authorise`)."""
    from nothingup.viable import store

    text = text.strip()
    what = f"drop {text}"
    who = check_authorise(by, what)
    with store.session() as s:
        _lock(s)
        rows = _rows(s)
        for i, r in enumerate(rows):
            if r["text"] == text:
                _write(rows[:i] + rows[i + 1 :], s)
                _log_edit(who, what, True, session=s)
                return True
        _log_edit(who, what, True, session=s)
    return False


def export(queue: Path | None = None) -> Path:
    """Write specs/queue.txt from the store: a readable copy, not a second source."""
    queue = queue or _specs() / "queue.txt"
    texts = pending_texts()
    queue.write_text("\n".join(texts) + ("\n" if texts else ""), encoding="utf-8")
    return queue
