"""Unit tests for OpenAI GraphWalks (`graphwalks-8k`, `graphwalks-16k`, `graphwalks-32k`, `graphwalks`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nothingup.eval import evaluator_catalogue, evaluators
from nothingup.eval.benchmarks import (
    adapters,
    dock,
    graphwalks,
    industry_suite,
    receipts,
    registry,
)
from nothingup.eval.evaluators import graphwalks as graphwalks_eval


def _dummy_adapter(
    *,
    gen_fn=None,
    chat_fn=None,
    context: int = 32768,
) -> adapters.ModelAdapter:
    return adapters.ModelAdapter(
        name="hargrave-400m",
        context=context,
        score_continuations=lambda pairs: [(-1.0, 1) for _ in pairs],
        exact_next_match=lambda p, t: False,
        generate=gen_fn or (lambda prompt, max_new: ""),
        generate_chat=chat_fn,
    )


def _write_sample_parquet(path: Path) -> Path:
    rows = {
        "id": [
            "gw-p1",
            "gw-b1",
            "gw-p2",
            "gw-b2",
            "gw-p3",
            "gw-b3",
        ],
        "problem_type": [
            "parents",
            "bfs",
            "parents",
            "bfs",
            "parents",
            "bfs",
        ],
        "prompt": [
            "Edge list:\na1b2 -> c3d4\ne5f6 -> c3d4\nFind parents of c3d4.",
            "Edge list:\n1111 -> 2222\n2222 -> 3333\nBFS from 1111 depth 2.",
            "Edge list:\nx1 -> y1\n" + ("p -> q\n" * 3000),
            "Edge list:\nm1 -> n1\n" + ("r -> s\n" * 6000),
            "Edge list:\nu1 -> v1\n" + ("a -> b\n" * 12000),
            "Edge list:\nzero -> one\nFind unreachable depth 5.",
        ],
        "prompt_chars": [
            2_650,
            7_800,
            14_600,
            28_300,
            55_600,
            4_400,
        ],
        "answer_nodes": [
            ["a1b2", "e5f6"],
            ["2222", "3333"],
            ["x1"],
            ["n1"],
            ["u1"],
            [],
        ],
    }
    pq.write_table(pa.table(rows), path)
    return path


def test_registry_dock_and_evaluator_wiring() -> None:
    expected = ("graphwalks-8k", "graphwalks-16k", "graphwalks-32k", "graphwalks")
    for key in expected:
        spec = registry.by_key(key)
        assert spec is not None, f"missing {key} in registry"
        assert spec.primary_metric == "f1"
        assert spec.category == "needle"
        assert spec.better == "higher"
        assert key in industry_suite.TASK_TO_BENCHMARK
        assert industry_suite.TASK_TO_BENCHMARK[key] == (key, "f1")

    assert tuple(dock.resolve_tasks("graphwalks")) == expected
    assert set(expected).issubset(set(dock.resolve_tasks("long-context")))
    assert set(expected).issubset(set(dock.resolve_tasks("all")))
    assert "graphwalks" in evaluators.NAMES
    assert evaluator_catalogue.GROUPS["graphwalks"] == "industry"
    assert evaluators.version("graphwalks") == graphwalks.VERSION
    assert callable(evaluators.get("graphwalks"))


def test_parse_answer_nodes_edge_cases() -> None:
    # Standard format
    assert graphwalks.parse_answer_nodes("Let's trace...\nFinal Answer: [a1b2, c3d4]") == (["a1b2", "c3d4"], True)
    # Strips <think> blocks and takes the last Final Answer
    raw = (
        "<think>Example Final Answer: [wrong1]\nActually nodes are deadbeef and cafebabe.</think>\n"
        "Draft Final Answer: [wrong2]\n"
        "**Final Answer:** [`deadbeef`, 'cafebabe', \"deadbeef\"]"
    )
    assert graphwalks.parse_answer_nodes(raw) == (["deadbeef", "cafebabe"], True)
    # Explicit empty set
    assert graphwalks.parse_answer_nodes("No nodes match.\nFinal Answer: []") == ([], True)
    assert graphwalks.parse_answer_nodes("Final Answer: None.") == ([], True)
    # Bare bracketed final line fallback for base models
    assert graphwalks.parse_answer_nodes("Reasoning line\n[aa11, bb22]") == (["aa11", "bb22"], True)
    # Comma-separated Final Answer without brackets
    assert graphwalks.parse_answer_nodes("Final Answer: a1b2, c3d4") == (["a1b2", "c3d4"], True)
    # Unparseable prose must return parsed=False (never treated as valid empty set)
    assert graphwalks.parse_answer_nodes("I am not sure how to traverse this graph.") == ([], False)
    assert graphwalks.parse_answer_nodes("") == ([], False)
    assert graphwalks.extract_answer_nodes("Final Answer: [f00d]") == ["f00d"]


def test_score_prediction_set_f1_and_empty_guard() -> None:
    # Exact match (order independent)
    exact = graphwalks.score_prediction(["b", "a"], ["a", "b"], parsed=True)
    assert exact == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": True}

    # Partial overlap: 1 of 2 predicted right (P=0.5), 1 of 3 gold found (R=1/3) -> F1 = 0.4
    part = graphwalks.score_prediction(["a", "x"], ["a", "b", "c"], parsed=True)
    assert part["precision"] == pytest.approx(0.5)
    assert part["recall"] == pytest.approx(1.0 / 3.0)
    assert part["f1"] == pytest.approx(0.4)
    assert part["exact"] is False

    # Empty truth + explicit empty prediction -> F1=1.0
    empty_ok = graphwalks.score_prediction([], [], parsed=True)
    assert empty_ok == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": True}

    # Empty truth + UNPARSED gibberish -> MUST score 0.0, never 1.0
    empty_unparsed = graphwalks.score_prediction([], [], parsed=False)
    assert empty_unparsed == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact": False}


def test_context_tier_filtering_and_stratified_sampling(tmp_path: Path) -> None:
    pq_path = _write_sample_parquet(tmp_path / "gw.parquet")

    items_8k, total_8k = graphwalks.load_graphwalks_with_total(target_ctx=8192, path=pq_path)
    items_16k, total_16k = graphwalks.load_graphwalks_with_total(target_ctx=16384, path=pq_path)
    items_32k, total_32k = graphwalks.load_graphwalks_with_total(target_ctx=32768, path=pq_path)
    items_all, total_all = graphwalks.load_graphwalks_with_total(target_ctx=None, path=pq_path)

    assert [it["id"] for it in items_8k] == ["gw-p1", "gw-b1", "gw-b3"]
    assert total_8k == 3
    assert [it["id"] for it in items_16k] == ["gw-p1", "gw-b1", "gw-p2", "gw-b3"]
    assert total_16k == 4
    assert [it["id"] for it in items_32k] == ["gw-p1", "gw-b1", "gw-p2", "gw-b2", "gw-b3"]
    assert total_32k == 5
    assert total_all == len(items_all) == 6

    # Stratified sampling with limit=2 across full dataset should include 1 bfs + 1 parents
    strat = graphwalks.load_graphwalks(limit=2, path=pq_path, seed=42)
    assert len(strat) == 2
    assert {it["problem_type"] for it in strat} == {"bfs", "parents"}


def test_jsonl_loading_and_eval_graphwalks_with_se_and_submetrics(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "gw.jsonl"
    jsonl_rows = [
        {
            "id": "j1",
            "problem_type": "parents",
            "prompt": "Find parents of z.",
            "prompt_chars": 1200,
            "answer_nodes": ["a1", "b2"],
        },
        {
            "id": "j2",
            "problem_type": "bfs",
            "prompt": "BFS from s depth 2.",
            "prompt_chars": 1500,
            "answer_nodes": ["c3", "d4"],
        },
        {
            "id": "j3",
            "problem_type": "bfs",
            "prompt": "BFS empty result.",
            "prompt_chars": 1600,
            "answer_nodes": [],
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in jsonl_rows), encoding="utf-8")

    # j1: exact match (F1=1.0), j2: 1/2 recall & 1/1 prec (F1=2/3), j3: unparsed gibberish (F1=0.0)
    responses = iter(
        [
            "Tracing edges...\nFinal Answer: [b2, a1]",
            "Final Answer: [c3]",
            "sorry I cannot solve this",
        ]
    )
    ad = _dummy_adapter(chat_fn=lambda p, _: next(responses))
    res = graphwalks.eval_graphwalks(ad, target_ctx=8192, limit=10, return_items=True, path=jsonl_path)

    expected_f1s = [1.0, 2.0 / 3.0, 0.0]
    expected_mean = sum(expected_f1s) / 3.0
    var = sum((x - expected_mean) ** 2 for x in expected_f1s) / 2.0
    expected_se = math.sqrt(var / 3.0)

    assert res["n"] == 3
    assert res["of"] == 3
    assert res["value"] == pytest.approx(expected_mean)
    assert res["se"] == pytest.approx(expected_se)
    assert res["metrics"]["graphwalks_8k/f1"] == pytest.approx(expected_mean, abs=1e-5)
    assert res["metrics"]["graphwalks_8k/exact_match"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert res["metrics"]["graphwalks_8k/format_rate"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert res["metrics"]["graphwalks_8k/parents_f1"] == pytest.approx(1.0)
    assert res["metrics"]["graphwalks_8k/bfs_f1"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert len(res["items"]) == 3
    assert res["items"][2]["parsed"] is False
    assert res["items"][2]["f1"] == 0.0


def test_industry_suite_and_dock_receipt_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pq_path = _write_sample_parquet(tmp_path / "gw.parquet")
    monkeypatch.setenv("NOTHINGUP_GRAPHWALKS_PARQUET", str(pq_path))

    def _gen(prompt: str, _max_new: int) -> str:
        if "c3d4" in prompt:
            return "Final Answer: [a1b2, e5f6]"
        if "1111" in prompt:
            return "Final Answer: [2222, 3333]"
        return "Final Answer: []"

    ad = _dummy_adapter(gen_fn=_gen, context=8192)
    suite_res = industry_suite.run_task(ad, "graphwalks-8k", limit=10, gen_limit=10, return_items=True)
    assert suite_res["n"] == 3
    assert suite_res["of"] == 3
    assert suite_res["value"] == pytest.approx(1.0)

    rdir = tmp_path / "receipts"
    dock_out = dock.run_dock(
        ad,
        tasks=["graphwalks-8k"],
        limit=10,
        receipts_dir=rdir,
        metadata={"checkpoint_id": "hargrave:1", "checkpoint_sha256": "cafebabe0000", "git_sha": "g1"},
    )
    assert dock_out["ran_tasks"] == ["graphwalks-8k"]
    rec_path = Path(dock_out["tasks"]["graphwalks-8k"]["receipt_path"])
    verified = receipts.read_receipt(rec_path, verify=True)
    assert verified.benchmark_key == "graphwalks-8k"
    assert verified.value == pytest.approx(1.0)
    assert verified.n == 3
    assert verified.of == 3


def test_in_run_evaluator_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pq_path = _write_sample_parquet(tmp_path / "gw.parquet")
    monkeypatch.setenv("NOTHINGUP_GRAPHWALKS_PARQUET", str(pq_path))

    class _FakeTok:
        eos_id = 0

        def encode(self, s: str) -> list[int]:
            return [1, 2] if s in ("<question>", "<answer>", "<end>") else [3, 4]

        def decode(self, ids: list[int]) -> str:
            return "Final Answer: [a1b2, e5f6]"

    monkeypatch.setattr(graphwalks_eval, "greedy", lambda *_a, **_kw: ([99], False))

    ctx = evaluators.EvalContext(
        run_id="hargrave-test",
        step=500,
        model=object(),
        tokeniser=_FakeTok(),
        context=8192,
        sets={},
        options={"graphwalks": {"limit": 1}},
    )
    res = graphwalks_eval.evaluate(ctx)
    assert "graphwalks/f1" in res.metrics
    assert res.metrics["graphwalks/n"] == 1.0
    assert res.metrics["graphwalks/of"] == 3.0
    assert len(res.artifacts) == 1
    assert res.artifacts[0]["kind"] == "graphwalks"
