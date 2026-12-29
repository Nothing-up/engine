"""Postgres-free local SQLite persistence for Tauri v2 Desktop mode (`NOTHINGUP_DESKTOP_LOCAL=1`).

Stores local Apple Silicon / PC training runs, passports, and declarative pipelines under
`~/Library/Application Support/org.nothingup.factory/factory.sqlite` (or `NOTHINGUP_DESKTOP_DB`)
so the desktop app works 100% offline with zero Postgres setup.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[Path] = set()


def is_desktop_local_mode() -> bool:
    return os.environ.get("NOTHINGUP_DESKTOP_LOCAL", "").strip().lower() in ("1", "true", "yes")


def default_desktop_db_path() -> Path:
    explicit = os.environ.get("NOTHINGUP_DESKTOP_DB", "").strip()
    if explicit:
        return Path(explicit)
    from nothingup.kernel.paths import default_user_data_dir

    return default_user_data_dir() / "factory.sqlite"


@contextlib.contextmanager
def _connect(db_path: Path | None = None):
    p = (db_path or default_desktop_db_path()).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        need_init = p not in _INITIALIZED_PATHS
        if need_init:
            with _INIT_LOCK:
                if p not in _INITIALIZED_PATHS:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS local_jobs (
                            job_id TEXT PRIMARY KEY,
                            run_name TEXT NOT NULL,
                            kind TEXT NOT NULL,
                            status TEXT NOT NULL,
                            spec_json TEXT NOT NULL,
                            passport_json TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS local_pipelines (
                            pipeline_id TEXT PRIMARY KEY,
                            name TEXT NOT NULL,
                            yaml_text TEXT NOT NULL,
                            canonical_sha256 TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS compute_supply_offers (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            name TEXT NOT NULL,
                            contact TEXT NOT NULL,
                            hardware TEXT NOT NULL,
                            gpus INTEGER NOT NULL DEFAULT 1,
                            availability TEXT NOT NULL DEFAULT '',
                            location TEXT NOT NULL DEFAULT '',
                            notes TEXT NOT NULL DEFAULT '',
                            status TEXT NOT NULL DEFAULT 'new',
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS release_alert_subscribers (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            email TEXT NOT NULL,
                            email_lower TEXT NOT NULL UNIQUE,
                            source TEXT NOT NULL DEFAULT 'site',
                            unsubscribe_token TEXT NOT NULL UNIQUE,
                            status TEXT NOT NULL DEFAULT 'subscribed',
                            subscribed_at TEXT NOT NULL,
                            unsubscribed_at TEXT,
                            confirm_sent INTEGER NOT NULL DEFAULT 0
                        )
                        """
                    )
                    conn.commit()
                    _INITIALIZED_PATHS.add(p)
        with conn:
            yield conn
    finally:
        conn.close()


def save_local_job(
    *,
    run_name: str,
    kind: str,
    spec: dict[str, Any],
    status: str = "queued",
    passport: dict[str, Any] | None = None,
    job_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    jid = job_id or f"local-{int(time.time() * 1000)}"
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO local_jobs (job_id, run_name, kind, status, spec_json, passport_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
              status=excluded.status,
              spec_json=excluded.spec_json,
              passport_json=excluded.passport_json,
              updated_at=excluded.updated_at
            """,
            (
                jid,
                run_name,
                kind,
                status,
                json.dumps(spec, ensure_ascii=False),
                json.dumps(passport, ensure_ascii=False) if passport is not None else None,
                now,
                now,
            ),
        )
    return {
        "job_id": jid,
        "run_name": run_name,
        "kind": kind,
        "status": status,
        "spec": spec,
        "passport": passport,
        "created_at": now,
        "updated_at": now,
    }


def list_local_jobs(*, db_path: Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM local_jobs ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "job_id": r["job_id"],
                "run_name": r["run_name"],
                "kind": r["kind"],
                "status": r["status"],
                "spec": json.loads(r["spec_json"]),
                "passport": json.loads(r["passport_json"]) if r["passport_json"] else None,
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
        )
    return out


def save_local_pipeline(
    *,
    name: str,
    yaml_text: str,
    canonical_sha256: str | None = None,
    pipeline_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    pid = pipeline_id or f"lpipe-{int(time.time() * 1000)}"
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO local_pipelines (pipeline_id, name, yaml_text, canonical_sha256, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(pipeline_id) DO UPDATE SET
              name=excluded.name,
              yaml_text=excluded.yaml_text,
              canonical_sha256=excluded.canonical_sha256,
              updated_at=excluded.updated_at
            """,
            (pid, name, yaml_text, canonical_sha256, now, now),
        )
    return {
        "pipeline_id": pid,
        "name": name,
        "yaml_text": yaml_text,
        "canonical_sha256": canonical_sha256,
        "created_at": now,
        "updated_at": now,
    }


def list_local_pipelines(*, db_path: Path | None = None) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM local_pipelines ORDER BY updated_at DESC").fetchall()
    return [dict(r) for r in rows]
