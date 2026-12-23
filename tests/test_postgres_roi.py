"""Unit tests for Phase 2 (Postgres correctness, indexing & query performance)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from nothingup.viable import (
    flagship_claims,
    ledger_store,
    release,
    schema_tables,
    store,
)
from nothingup.viable.s3_control import models

# ------------------------------------------------------------------ 1. store.py defaults & read-only path


def test_store_statement_timeout_default_and_overrides(monkeypatch):
    monkeypatch.delenv("NOTHINGUP_PG_STATEMENT_TIMEOUT", raising=False)
    opts = store._pg_options()
    assert "-c statement_timeout=30s" in opts
    assert "-c lock_timeout=10s" in opts
    assert "-c idle_in_transaction_session_timeout=60s" in opts

    monkeypatch.setenv("NOTHINGUP_PG_STATEMENT_TIMEOUT", "120s")
    assert "-c statement_timeout=120s" in store._pg_options()

    monkeypatch.setenv("NOTHINGUP_PG_STATEMENT_TIMEOUT", "0")
    assert "-c statement_timeout=0" in store._pg_options()

    monkeypatch.setenv("NOTHINGUP_PG_STATEMENT_TIMEOUT", "off")
    assert "-c statement_timeout=0" in store._pg_options()

    monkeypatch.setenv("NOTHINGUP_PG_STATEMENT_TIMEOUT", "")
    assert "statement_timeout=" not in store._pg_options()


def test_store_read_helpers_use_autocommit_connect_not_session(monkeypatch):
    calls: list[tuple[str, dict]] = []
    options_seen: list[dict] = []

    class FakeRow:
        def __init__(self, mapping):
            self._mapping = mapping

    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def __iter__(self):
            return iter(self._rows)

        def scalar(self):
            return next(iter(self._rows[0]._mapping.values())) if self._rows else None

    class FakeConn:
        def execution_options(self, **kw):
            options_seen.append(kw)
            return self

        def execute(self, stmt, params):
            calls.append((str(stmt), dict(params)))
            return FakeResult([FakeRow({"n": 42, "name": "ok"})])

        def close(self):
            pass

    class FakeEngine:
        def connect(self):
            return FakeConn()

    def _forbidden_session():
        raise AssertionError("read-only helpers must not open store.session()")

    monkeypatch.setattr(store, "engine", lambda: FakeEngine())
    monkeypatch.setattr(store, "session", _forbidden_session)

    got_rows = store.rows("select n, name from fleet.runs where id = :i", i=7)
    got_one = store.one("select n, name from fleet.runs where id = :i", i=7)
    got_scalar = store.scalar("select n from fleet.runs where id = :i", i=7)

    assert got_rows == [{"n": 42, "name": "ok"}]
    assert got_one == {"n": 42, "name": "ok"}
    assert got_scalar == 42
    assert len(calls) == 3
    assert all(opt.get("isolation_level") == "AUTOCOMMIT" for opt in options_seen)


# ------------------------------------------------------------------ 2. flagship_claims._safe_latest_scores


def test_safe_latest_scores_joins_model_variants_and_warns_on_error(monkeypatch, caplog):
    seen_sql: list[str] = []

    def _rows(sql: str, **kw):
        seen_sql.append(" ".join(sql.lower().split()))
        assert kw == {"r": "run-abc"}
        return [{"metric": "top100_mcp", "value": 0.91}, {"metric": "bfcl_live", "value": 0.8}]

    monkeypatch.setattr(store, "rows", _rows)
    out = flagship_claims._safe_latest_scores("run-abc")
    assert out == {"top100_mcp": 0.91, "bfcl_live": 0.8}
    assert len(seen_sql) == 1
    q = seen_sql[0]
    assert "join fleet.model_variants" in q
    assert "mv.variant_key = s.variant_key" in q
    assert "where mv.run_id = :r" in q
    assert "fleet.scores.run_id" not in q
    assert "where run_id = :r" not in q

    def _boom(sql: str, **kw):
        raise RuntimeError("relation fleet.scores does not exist")

    monkeypatch.setattr(store, "rows", _boom)
    with caplog.at_level(logging.WARNING, logger="nothingup.viable.flagship_claims"):
        assert flagship_claims._safe_latest_scores("run-abc") == {}
    assert any("run-abc" in rec.message for rec in caplog.records)


# ------------------------------------------------------------------ 3. ledger_queries.runs_meta


def test_runs_meta_uses_single_lateral_jsonb_cast_and_preserves_fields(monkeypatch):
    seen_sql: list[str] = []

    class FakeResult:
        def mappings(self):
            return [
                {
                    "run_id": "r1",
                    "name": "100m@flagship",
                    "ship": "100m",
                    "status": "finished",
                    "started": "2026-12-01T00:00:00Z",
                    "finished": "2026-12-01T01:00:00Z",
                    "tokens_seen": 1000,
                    "wall_minutes": 60.0,
                    "commit": "abc",
                    "hardware": "RTX 5090",
                    "yard_id": "y1",
                    "corpus_sha": "sha",
                    "corpus_version": "v1",
                    "preset": "100m",
                    "seed": "42",
                    "sop": "default",
                    "fitout": "std",
                    "batch_tokens": "65536",
                    "first_set": "hole-cards",
                }
            ]

    class FakeSession:
        def execute(self, stmt):
            seen_sql.append(str(stmt))
            return FakeResult()

    monkeypatch.setattr(store, "session", lambda: nullcontext(FakeSession()))
    rows = ledger_store.runs_meta()

    assert len(rows) == 1
    row = rows[0]
    assert row["preset"] == "100m"
    assert row["seed"] == 42
    assert row["sop"] == "default"
    assert row["fitout"] == "std"
    assert row["batch_tokens"] == 65536
    assert row["first_set"] == "hole-cards"
    assert "spec_json" not in row

    sql = seen_sql[0].lower()
    assert "cross join lateral" in sql
    assert sql.count("spec_json::jsonb") == 1
    assert "r.spec_preset" in sql
    assert "r.spec_sop" in sql
    assert "r.seed" in sql


# ------------------------------------------------------------------ 4. release.table batching


def test_release_table_batches_queries_and_never_scans_fleet_metrics(monkeypatch):
    queries: list[str] = []

    def _rows(sql: str, **kw):
        q = " ".join(sql.lower().split())
        queries.append(q)
        assert "from fleet.metrics" not in q, f"must not scan fleet.metrics: {q}"
        if "and name like :s || '@flagship-%'" in q:
            return [{"name": "100m@flagship-v1"}]
        if "select run_id, spec_json, spec_chartered_version" in q:
            return [{"run_id": "rid-1", "spec_json": "{}", "spec_chartered_version": 3}]
        if "from fleet.charter_experiments" in q:
            return [{"key": "base", "name": "base", "spec": "100m@flagship-v1", "rigged": False, "kind": "base", "version": 3}]
        if "from metasystem.s4_size_benchmarks" in q:
            return []
        if "select m.name as metric, m.value, r.name as run" in q:
            return [
                {"metric": "arc_easy/accuracy", "value": 0.41, "run": "100m@flagship-v1", "run_id": "rid-1", "status": "finished"},
                {"metric": "blimp/accuracy", "value": 0.77, "run": "100m@flagship-v1", "run_id": "rid-1", "status": "finished"},
            ]
        if "like '%21tools%'" in q:
            return []
        if "m.name = 'ratings/right'" in q:
            return []
        if "status in ('running', 'finished')" in q:
            return [
                {"run_id": "rid-1", "name": "100m@flagship-v1", "status": "finished", "started": "2026-12-10"},
                {"run_id": "rid-2", "name": "100m@flagship-v1-s2", "status": "running", "started": "2026-12-11"},
            ]
        if "select run_id, name, step, value from fleet.metric_latest" in q:
            return [
                {"run_id": "rid-1", "name": "eval/task-bpb/tools", "step": 100, "value": 1.2},
                {"run_id": "rid-2", "name": "eval/task-bpb/tools", "step": 50, "value": 1.5},
            ]
        if "select distinct on (name) name, run_id from fleet.runs" in q:
            return [
                {"name": "100m@flagship-v1", "run_id": "rid-1"},
                {"name": "100m@flagship-v1-s2", "run_id": "rid-2"},
            ]
        if "select run_id, name, value from fleet.metric_latest" in q:
            return [{"run_id": "rid-1", "name": "eval/task-bpb/tools", "value": 1.2}]
        if "from fleet.charters where size" in q:
            return [{"key": "100m", "name": "100M", "metric": "eval/task-bpb/tools", "better": "lower"}]
        return []

    monkeypatch.setattr(store, "rows", _rows)
    monkeypatch.setattr(release, "_spec_file", lambda _name: {})

    out = release.table("100m")
    # 12 or fewer total queries (vs 30+ before batching)
    assert len(queries) <= 12, f"expected batched queries, got {len(queries)}: {queries}"
    assert out["size"] == "100m"
    assert out["bpb"] == {"tools": 1.2}
    assert len(out["live"]) == 2
    assert out["live"][0]["step"] == 100
    assert out["live"][1]["step"] == 50
    by_key = {t["key"]: t for t in out["tests"]}
    assert by_key["arc_easy"]["honest"]["value"] == 0.41
    assert by_key["blimp"]["honest"]["value"] == 0.77


# ------------------------------------------------------------------ 5. put_run() caching & heartbeat skip


def test_table_exists_cache_caches_true_only_and_resets():
    ledger_store.reset_table_cache()

    class FakeBind:
        pass

    bind = FakeBind()
    regclass_calls: list[str] = []
    present: set[str] = {"fleet.charter_versions"}

    class FakeSession:
        def get_bind(self):
            return bind

        def scalar(self, _stmt, params):
            name = params["name"]
            regclass_calls.append(name)
            return name in present

    s = FakeSession()
    assert ledger_store._table(s, "fleet.charter_versions") is True
    assert ledger_store._table(s, "fleet.charter_versions") is True
    assert regclass_calls == ["fleet.charter_versions"]  # cached True

    assert ledger_store._table(s, "fleet.missing_tbl") is False
    present.add("fleet.missing_tbl")
    assert ledger_store._table(s, "fleet.missing_tbl") is True  # False was not cached
    assert regclass_calls == ["fleet.charter_versions", "fleet.missing_tbl", "fleet.missing_tbl"]

    ledger_store.reset_table_cache()
    assert ledger_store._table(s, "fleet.charter_versions") is True
    assert len(regclass_calls) == 4


def test_put_run_skips_bind_subtransactions_on_unchanged_heartbeat(monkeypatch):
    calls: list[str] = []
    existing_state: dict = {"row": None}

    class FakeResult:
        def __init__(self, row):
            self._row = row

        def first(self):
            return self._row

    class FakeSession:
        def execute(self, stmt, *_a, **_kw):
            sql = str(stmt).lower()
            if sql.startswith("select "):
                return FakeResult(existing_state["row"])
            return FakeResult(None)

    monkeypatch.setattr(ledger_store, "_bind_charter", lambda s, r: calls.append("charter"))
    monkeypatch.setattr(ledger_store, "_bind_ship_base", lambda s, r: calls.append("ship_base"))
    monkeypatch.setattr(ledger_store, "_bind_stages", lambda s, r: calls.append("stages"))
    monkeypatch.setattr(ledger_store, "_bind_documents", lambda s, r: calls.append("documents"))

    s = FakeSession()

    # Initial insert: runs all bind steps
    ledger_store.put_run(s, {"run_id": "r1", "spec_json": '{"a": 1}', "spec_sha": "sha-1"})
    assert calls == ["charter", "ship_base", "stages", "documents"]

    # Heartbeat without spec_json: skips ship_base/stages/documents
    calls.clear()
    existing_state["row"] = ("100m", 3, 1, "lnch-1", "sha-1", True)
    ledger_store.put_run(s, {"run_id": "r1", "tokens_seen": 500})
    assert calls == ["charter"]

    # Heartbeat with identical spec_sha: skips ship_base/stages/documents
    calls.clear()
    ledger_store.put_run(s, {"run_id": "r1", "spec_json": '{"a": 1}', "spec_sha": "sha-1", "tokens_seen": 1000})
    assert calls == ["charter"]

    # Explicit ship_base_id / licence_track backfill without spec_sha change still binds
    calls.clear()
    ledger_store.put_run(s, {"run_id": "r1", "spec_json": '{"a": 1}', "spec_sha": "sha-1", "ship_base_id": "base-1"})
    assert calls == ["charter", "ship_base", "stages", "documents"]

    calls.clear()
    ledger_store.put_run(s, {"run_id": "r1", "licence_track": "commercial"})
    assert calls == ["charter", "ship_base", "stages", "documents"]

    # Update with changed spec_sha: re-runs bind steps
    calls.clear()
    ledger_store.put_run(s, {"run_id": "r1", "spec_json": '{"a": 2}', "spec_sha": "sha-2"})
    assert calls == ["charter", "ship_base", "stages", "documents"]


# ------------------------------------------------------------------ 6. Alembic graph & offline SQL


def test_alembic_single_head_and_offline_sql_renders_cleanly():
    engine_dir = Path(__file__).resolve().parents[1]
    env = {"NOTHINGUP_PG": "postgresql://localhost/test", "PATH": "/usr/bin:/bin", "PYTHONUTF8": "1"}
    for k in ("SYSTEMROOT", "WINDIR"):
        if k in os.environ:
            env[k] = os.environ[k]

    heads = subprocess.run(
        [sys.executable, "-m", "alembic", "heads"],
        cwd=engine_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    head_lines = [ln for ln in heads.stdout.splitlines() if ln.strip()]
    assert len(head_lines) == 1, f"expected 1 Alembic head, got: {head_lines}"

    sql_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "e4d5c6b7a8f9:head", "--sql"],
        cwd=engine_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    sql = sql_proc.stdout
    for expected in (
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_name_status_idx",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_ship_finished_idx",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_run_id_prefix_idx",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS sessions_handle_idx",
        "DROP INDEX CONCURRENTLY IF EXISTS fleet.runs_launch_idx",
        "DROP INDEX CONCURRENTLY IF EXISTS fleet.charter_stages_version_idx",
        "book_losses_run_pk_fkey",
        "book_losses_book_pk_fkey",
        "run_keys_run_id_fkey",
        "passports_run_id_fkey",
        "voyages_run_id_fkey",
        "evals_run_id_fkey",
        "run_artifacts_run_id_fkey",
        "s2_fold_marks_run_id_fkey",
        "s3_spend_events_run_id_fkey",
        "s4_bets_round_key_fkey",
        "NOT VALID",
        "VALIDATE CONSTRAINT",
    ):
        assert expected in sql, f"missing expected SQL fragment: {expected}"

    # Orphan cleanup ordering: run_keys must be cleaned BEFORE book_losses
    run_keys_del = sql.index("DELETE FROM fleet.run_keys")
    book_losses_del = sql.index("DELETE FROM fleet.book_losses")
    assert run_keys_del < book_losses_del, "fleet.run_keys orphans must be deleted before fleet.book_losses orphans"

    # Transaction lock safety: COMMIT must separate ADD CONSTRAINT ... NOT VALID from VALIDATE CONSTRAINT
    not_valid_pos = sql.index("NOT VALID")
    validate_pos = sql.index("VALIDATE CONSTRAINT")
    commit_between = sql.find("COMMIT;", not_valid_pos, validate_pos)
    assert commit_between != -1, "expected COMMIT; between NOT VALID and VALIDATE CONSTRAINT"


# ------------------------------------------------------------------ 7. Base.metadata coverage


@pytest.mark.parametrize(
    "qualified",
    [
        "public.accounts",
        "public.sessions",
        "public.api_keys",
        "public.orgs",
        "fleet.metric_latest",
        "fleet.charters",
        "fleet.charter_versions",
        "fleet.charter_stages",
        "fleet.charter_experiments",
    ],
)
def test_promoted_tables_present_in_base_metadata(qualified):
    schema, name = qualified.split(".", 1)
    assert qualified in models.Base.metadata.tables
    assert (schema, name) not in schema_tables.UNMODELLED_TABLE_SET
