from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import live_mcp8_bench  # noqa: E402


def test_open_mcp8_servers_and_16_tasks_layout():
    assert len(live_mcp8_bench.OPEN_MCP8_SERVERS) == 8
    assert len(live_mcp8_bench.TASKS) == 16
    cats = {}
    for t in live_mcp8_bench.TASKS:
        cats[t.category] = cats.get(t.category, 0) + 1
    assert cats == {"resolve_fetch": 8, "cross_server": 5, "abstain": 3}


def test_live_mcp8_bench_dry_run_passes_and_writes_reports(tmp_path: Path):
    json_out = tmp_path / "scorecard.json"
    md_out = tmp_path / "scorecard.md"
    rc = live_mcp8_bench.main(["--dry-run", "--json-out", str(json_out), "--md-out", str(md_out)])
    assert rc == 0

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["mode"] == "dry-run"
    assert data["total"] == 16
    assert data["passed"] == 16
    assert data["accuracy"] == 1.0

    md = md_out.read_text(encoding="utf-8")
    assert "| `resolve_fetch` | 8 | 8 | 100.0% |" in md
    assert "| `cross_server` | 5 | 5 | 100.0% |" in md
    assert "| `abstain` | 3 | 3 | 100.0% |" in md
