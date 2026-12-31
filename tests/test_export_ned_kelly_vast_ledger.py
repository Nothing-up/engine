"""Tests for scripts/export_ned_kelly_vast_ledger.py (offline summary + Postgres-mocked reconciliation)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "export_ned_kelly_vast_ledger.py"
_SPEC = importlib.util.spec_from_file_location("export_ned_kelly_vast_ledger", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ledger_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ledger_mod)


def _write_billed_fixture(path: Path) -> Path:
    data = {
        "at": 1798720404.0,
        "rows": [
            {"instance": 1001, "kind": "gpu", "at": 1796083200.0, "amount": 10.25, "quantity": 20.5},
            {"instance": 1001, "kind": "storage", "at": 1796083200.0, "amount": 0.50, "quantity": 5.0},
            {"instance": 1002, "kind": "gpu", "at": 1796169600.0, "amount": 4.00, "quantity": 8.0},
            {"instance": 1002, "kind": "upload", "at": 1796169600.0, "amount": 0.25, "quantity": 50.0},
            {"instance": 9999, "kind": "gpu", "at": 1796169600.0, "amount": 25.00, "quantity": 50.0},
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_offline_billed_summary_and_sha256(tmp_path: Path):
    billed = _write_billed_fixture(tmp_path / "billed.json")
    out = tmp_path / "ned-kelly-vast-ledger.json"

    rc = ledger_mod.main(["--billed", str(billed), "--out", str(out), "--from-billed-summary"])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["mode"] == "billed_summary_offline"
    assert payload["provenance"]["segmented_by_charter"] is False
    assert payload["billed_summary"]["unique_instances"] == 3
    assert payload["billed_summary"]["total_usd"] == 40.0
    assert payload["billed_summary"]["totals_by_kind_usd"] == {"gpu": 39.25, "storage": 0.5, "upload": 0.25}
    assert payload["ledger_sha256"] == ledger_mod._canonical_sha256(payload)

    # Resumable: skips without --force
    rc_skip = ledger_mod.main(["--billed", str(billed), "--out", str(out), "--from-billed-summary"])
    assert rc_skip == 0


def test_pg_reconciliation_cross_checks_billed_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    billed = _write_billed_fixture(tmp_path / "billed.json")
    out = tmp_path / "ned-kelly-vast-ledger.json"
    fake_secret = "postgresql://user:SUPER_SECRET_PASSWORD@db.example/prod"
    monkeypatch.setenv("NOTHINGUP_PG", fake_secret)

    pg_rows = [
        {
            "instance": 1001,
            "run_id": "run-s1",
            "event": "hired",
            "at": "2026-12-01T00:00:00+00:00",
            "detail": {"gpu": "4x RTX 5090", "dph": 0.50},
            "charter_key": "100m",
            "charter_version": 12,
            "charter_stage": 1,
            "tokens_seen": 10_000_000_000,
        },
        {
            "instance": 1001,
            "run_id": "run-s1",
            "event": "released",
            "at": "2026-12-01T20:30:00+00:00",
            "detail": {"cost": 10.25},
            "charter_key": "100m",
            "charter_version": 12,
            "charter_stage": 1,
            "tokens_seen": 10_000_000_000,
        },
        {
            "instance": 1002,
            "run_id": "run-s8",
            "event": "released",
            "at": "2026-12-02T08:00:00+00:00",
            "detail": json.dumps({"cost": 4.10, "gpu": "1x RTX 5090"}),
            "charter_key": "100m",
            "charter_version": 20,
            "charter_stage": 8,
            "tokens_seen": 800,
        },
        {
            "instance": 1003,
            "run_id": "run-unbilled",
            "event": "released",
            "at": "2026-12-02T09:00:00+00:00",
            "detail": {"cost": 1.00},
            "charter_key": "100m",
            "charter_version": 20,
            "charter_stage": 8,
            "tokens_seen": 200,
        },
    ]
    monkeypatch.setattr(ledger_mod, "_fetch_pg_rows", lambda charter_key: pg_rows)

    rc = ledger_mod.main(["--billed", str(billed), "--out", str(out), "--force"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "SUPER_SECRET_PASSWORD" not in captured.out
    assert "SUPER_SECRET_PASSWORD" not in captured.err

    raw_text = out.read_text(encoding="utf-8")
    assert "SUPER_SECRET_PASSWORD" not in raw_text
    payload = json.loads(raw_text)
    assert payload["mode"] == "pg_reconciled"
    assert payload["provenance"]["segmented_by_charter"] is True
    assert payload["reconciliation"]["pg_instances"] == 3
    assert payload["reconciliation"]["matched_in_billed_json"] == 2
    assert payload["reconciliation"]["pg_total_usd"] == 15.35
    assert payload["reconciliation"]["billed_matched_total_usd"] == 15.0
    assert payload["reconciliation"]["delta_billed_minus_pg_usd"] == -0.35
    assert payload["reconciliation"]["by_stage"]["1"]["billed_usd"] == 10.75
    assert payload["reconciliation"]["by_stage"]["8"]["pg_cost_usd"] == 5.10
    assert payload["ledger_sha256"] == ledger_mod._canonical_sha256(payload)
