"""The leaderboard after 18 December 2026: one record (MCP tool calling), Ned Kelly 100M, and one way of scoring."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest

from nothingup.eval import bfcl, bfcl_v4, hull_eval
from nothingup.eval.flagship_100m_gate import MCP_STANDARD, Flagship100MThresholds, standard_metrics
from nothingup.factory import public_pg_queries as q
from nothingup.viable import canary
from nothingup.viable.s4_intelligence import record_book

RETIRED_NAMES = ("7m", "400k", "Edith", "Fred Emery")


def test_the_book_holds_one_record_and_it_is_mcp_tool_calling() -> None:
    book = record_book.payload()
    assert [r["id"] for r in book["records"]] == ["mcp-tool-caller"]
    assert book["records"][0]["status"] == "attempt"
    said = json.dumps(book)
    assert not [name for name in RETIRED_NAMES if name in said]


def test_the_record_reads_its_bars_from_the_release_gate() -> None:
    t = Flagship100MThresholds()
    assert {c["key"]: c["target"] for c in record_book.RECORDS[0]["standard"]} == {
        "schema_needle_recall": t.schema_needle_recall_min,
        "bfcl_live": t.bfcl_live_min,
        "bfcl_multiturn": t.bfcl_multiturn_min,
        "bfcl_irrelevance": t.bfcl_irrelevance_min,
    }


def test_a_reading_on_a_sample_never_reaches_the_gate() -> None:
    full = {"bfcl_v4/live_simple": 0.8, "bfcl_v4/live_simple/n": 258.0, "bfcl_v4/live_simple/of": 258.0}
    assert standard_metrics(full) == {"bfcl_live": 0.8}
    assert standard_metrics({**full, "bfcl_v4/live_simple/n": 15.0}) == {}
    assert standard_metrics({"bfcl_v4/live_simple": 0.8}) == {}


@pytest.fixture
def bfcl_files(tmp_path: Path) -> Path:
    """A tiny BFCL: three items a split, so a limit of two is a sample."""
    fn = {"name": "add", "description": "Adds.", "parameters": {"type": "dict", "required": ["a"],
          "properties": {"a": {"type": "integer"}}}}  # fmt: skip
    (tmp_path / "possible_answer").mkdir()
    for split in (*bfcl.SPLITS, *bfcl_v4.MULTI_TURN_SPLITS, *bfcl_v4.AGENTIC_SPLITS):
        items = [{"id": f"{split}_{i}", "question": [[{"role": "user", "content": "add 1"}]], "function": [fn],
                  "initial_config": {}, "involved_classes": [], "path": []} for i in range(3)]  # fmt: skip
        truth = [{"id": it["id"], "ground_truth": [{"add": {"a": [1]}}]} for it in items]
        (tmp_path / f"BFCL_v4_{split}.json").write_text("\n".join(map(json.dumps, items)))
        (tmp_path / "possible_answer" / f"BFCL_v4_{split}.json").write_text("\n".join(map(json.dumps, truth)))
    return tmp_path


def test_a_model_that_never_calls_scores_one_split_in_six(bfcl_files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bfcl_v4, "eval_multi_turn_item", lambda *a, **k: False)
    monkeypatch.setattr(bfcl_v4, "eval_web_search_split", lambda *a, **k: {"accuracy": 0.0, "n": 2.0})
    monkeypatch.setattr(bfcl_v4, "eval_memory_split", lambda *a, **k: {"accuracy": 0.0, "n": 2.0})
    got = bfcl_v4.evaluate_v4_suite(lambda messages, functions: "No.", per_split=2, base=bfcl_files)
    assert got["bfcl_v4/single_turn"] == pytest.approx(1 / 6, abs=1e-6)
    assert got["bfcl_v4/irrelevance"] == 1.0
    assert (got["bfcl_v4/irrelevance/n"], got["bfcl_v4/irrelevance/of"]) == (2.0, 3.0)
    assert (got["bfcl_v4/multi_turn/n"], got["bfcl_v4/multi_turn/of"]) == (8.0, 12.0)
    assert standard_metrics(got) == {}  # a sample
    whole = bfcl_v4.evaluate_v4_suite(lambda messages, functions: "No.", per_split=0, base=bfcl_files)
    assert standard_metrics(whole) == {"bfcl_live": 0.0, "bfcl_multiturn": 0.0, "bfcl_irrelevance": 1.0}


def test_our_ships_are_read_on_every_split() -> None:
    assert hull_eval.canonical_options()["bfcl"]["splits"] == list(bfcl.SPLITS)


# ---- the board


def _row(test: str, model: str, value: float, kind: str = "outside") -> dict:
    return {"benchmark_key": test, "rank": 99, "model_key": model, "variant_key": f"{model}@base", "kind": kind,
            "model_name": model, "org": "", "params_m": 90.0, "base": "", "tuning": "base", "hf_repo": None, "step": None,
            "value": value, "se": None, "n": 90, "clean": "", "read_at": None}  # fmt: skip


BENCHES = [{"key": k, "name": k, "publisher": p, "category": "tool_calling", "primary_metric": "m", "better": "higher",
            "version": "", "description": ""} for k, p in
           (("bfcl-v4", "UC Berkeley (Gorilla)"), ("tools-legacy", "Nothing Up"))]  # fmt: skip
MODELS = [{"model_key": k, "kind": kind, "name": k, "org": "", "params_m": 90.0} for k, kind in (
    ("nothing-up/edith-cowan", "ship"), ("nothing-up/fred-emery", "ship"), ("nothing-up/ned-kelly-7m", "ship"),
    ("outside:a", "outside"), ("outside:b", "outside"), ("outside:c", "outside"))]  # fmt: skip
SCORES = [_row("bfcl-v4", "nothing-up/edith-cowan", 0.9, "ship"), _row("bfcl-v4", "outside:a", 0.3),
          _row("bfcl-v4", "outside:b", 0.3), _row("bfcl-v4", "outside:c", 0.1), _row("tools-legacy", "outside:a", 0.5)]  # fmt: skip


class _Session:
    def execute(self, sql, params=None):
        s = str(sql)
        if "fleet.scores" in s:
            live = params["m"] == "live_simple"
            self.rows = [{"model_key": k, "variant_key": f"{k}@base", "value": 0.4, "se": None, "n": 15, "read_at": None}
                         for k in ("outside:a", "nothing-up/edith-cowan")] if live else []  # fmt: skip
        else:
            self.rows = next(v for k, v in {"fleet.benchmarks": BENCHES, "fleet.model_variants": [], "fleet.models": MODELS,
                                            "fleet.leaderboard": SCORES}.items() if k in s)  # fmt: skip
        return self

    def mappings(self):
        return self.rows


def test_the_board_shows_the_outside_models_and_the_flagship(monkeypatch: pytest.MonkeyPatch) -> None:
    @contextmanager
    def session():
        yield _Session()

    monkeypatch.setattr(q, "_session", session)
    board = q._fleet_leaderboard_from_pg()
    assert [m["model_key"] for m in board["models"]] == [record_book.FLAGSHIP_KEY, "outside:a", "outside:b", "outside:c"]
    flagship = board["models"][0]
    assert (flagship["params_m"], flagship["benchmarks_scored"]) == (103.1, 0)
    assert board["summary"]["ship_models"] == 1
    # the retired test is gone, our BFCL says it is ours, and the ranks close up with ties kept
    assert [b["key"] for b in board["benchmarks"]] == ["bfcl-v4"]
    assert "our version" in board["benchmarks"][0]["name"]
    assert [(s["model_key"], s["rank"]) for s in board["scores"]] == [("outside:a", 1), ("outside:b", 1), ("outside:c", 3)]
    assert board["benchmarks"][0]["leader_model"] == "outside:a"
    assert [c["key"] for c in board["standard"]] == [c.key for c in MCP_STANDARD]
    assert [(r["check"], r["model_key"]) for r in board["standard_readings"]] == [("bfcl_live", "outside:a")]


# ---- the claim base


def test_the_claim_base_drops_old_records_and_names_the_live_site(tmp_path: Path) -> None:
    old = tmp_path / "record-1-smallest-tool-caller.md"
    old.write_text("held")
    index = canary.build(tmp_path, "https://nothingup.org", today=date(2026, 12, 18))
    assert not old.exists()
    assert [c["id"] for c in index["claims"]] == ["record-1-mcp-tool-caller", "canary-001"]
    assert index["claims"][0]["status"] == "attempt"
    assert canary.verify(tmp_path) == []
    assert not [p.name for p in tmp_path.iterdir() if "localhost" in p.read_text()]


# ---- the twenty-tool MCP test


class _Letters:
    """One token a character, with the marks as their own ids."""

    eos_id = 0

    def encode(self, text: str) -> list[int]:
        return [1] if text in ("<tool_response>", "<end>") else [ord(c) for c in text]

    def decode(self, ids) -> str:
        return "".join(map(chr, ids))


def test_the_twenty_tool_test_scores_exact_calls_and_fails_what_does_not_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from nothingup.eval.evaluators import EvalContext, get
    from nothingup.eval.evaluators import mcp_schema_needle as needle
    from nothingup.eval.flagship_100m_gate import build_schema_needle_eval

    calls = {it["prompt"]: json.dumps(it["expected_call"]) for it in build_schema_needle_eval(n_items=needle.N_ITEMS)}

    def right(model, tok, ids, *a, **k):
        return tok.encode(f"<tool_call>{calls[tok.decode(ids[1:])]}</tool_call><tool_response>made up"), True

    monkeypatch.setattr(needle, "greedy", right)
    ctx = EvalContext(run_id="r", step=1, model=None, tokeniser=_Letters(), context=100_000, sets={})
    got = get("mcp_schema_needle")(ctx).metrics
    assert (got["mcp_needle/recall"], got["mcp_needle/recall/n"], got["mcp_needle/recall/of"]) == (1.0, 24.0, 24.0)
    assert standard_metrics(got) == {"schema_needle_recall": 1.0}

    ctx.context = 2048
    short = get("mcp_schema_needle")(ctx).metrics
    assert (short["mcp_needle/recall"], short["mcp_needle/too_long"]) == (0.0, 24.0)
