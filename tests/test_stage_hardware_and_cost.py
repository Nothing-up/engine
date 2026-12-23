from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nothingup.viable import charter_stages, charter_store, store


def test_default_100m_hardware_profiles_cover_all_7_stages():
    profiles = charter_stages.DEFAULT_100M_HARDWARE_PROFILES
    assert sorted(profiles) == [1, 2, 3, 4, 5, 6, 7]
    assert profiles[1]["cards"] == 4
    assert profiles[2]["cards"] == 4
    assert profiles[3]["cards"] == 2
    assert profiles[4]["cards"] == 2
    assert profiles[5]["cards"] == 1
    assert profiles[6]["cards"] == 1
    assert profiles[7]["cards"] == 2
    for prof in profiles.values():
        norm = charter_stages.hardware_profile(prof)
        assert norm["gpu"] == "RTX 5090"
        assert norm["cards"] >= 1
        assert norm["spend_cap_usd"] > 0


def test_stage_cost_summary_computes_spend_and_usd_per_billion(monkeypatch):
    monkeypatch.setattr(charter_store, "key_of", lambda s: s)
    seen_sql: list[str] = []

    def _fake_rows(sql: str, **kw):
        seen_sql.append(sql)
        if "fleet.charter_stages" in sql:
            return [
                {"ordinal": 1, "name": "stage1-pretrain", "gpu": "RTX 5090", "cards": 4, "max_usd_per_hr": 3.2, "spend_cap_usd": 240.0},
                {"ordinal": 5, "name": "stage5-sft", "gpu": "RTX 5090", "cards": 1, "max_usd_per_hr": 0.9, "spend_cap_usd": 20.0},
            ]
        return [
            {"charter_stage": 1, "cost_usd": 120.0, "tokens": 40_000_000_000},
            {"charter_stage": 1, "cost_usd": 30.0, "tokens": 10_000_000_000},
            {"charter_stage": 5, "cost_usd": 6.0, "tokens": 300_000_000},
        ]

    monkeypatch.setattr(store, "rows", _fake_rows)
    summary = charter_stages.stage_cost_summary("100m", 7)
    runs_sql = [s for s in seen_sql if "fleet.runs" in s][0]
    assert "metasystem.s3_spend_events" in runs_sql
    assert "r.tokens_seen" in runs_sql
    assert summary["charter"] == "100m"
    assert summary["version"] == 7
    assert summary["total_usd_spent"] == 156.0
    assert summary["total_tokens"] == 50_300_000_000
    assert summary["total_spend_cap_usd"] == 260.0
    assert summary["total_usd_per_b_tokens"] == summary["usd_per_billion_tokens"]

    s1 = summary["stages"][0]
    assert s1["ordinal"] == 1
    assert s1["runs"] == 2
    assert s1["usd_spent"] == 150.0
    assert s1["usd_per_billion_tokens"] == 3.0

    s5 = summary["stages"][1]
    assert s5["ordinal"] == 5
    assert s5["runs"] == 1
    assert s5["usd_spent"] == 6.0
    assert s5["usd_per_billion_tokens"] == 20.0


def test_set_stage_hardware_profiles_script_dry_run():
    script = Path(__file__).resolve().parents[2] / "charter-v6" / "top100" / "set_stage_hardware_profiles.py"
    if not script.is_file():
        pytest.skip(f"sibling workspace script not present: {script}")
    proc = subprocess.run(
        [sys.executable, str(script), "--version", "7"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["version"] == 7
    assert len(payload["updates"]) == 7
    assert payload["updates"][0]["cards"] == 4
    assert payload["updates"][4]["cards"] == 1
