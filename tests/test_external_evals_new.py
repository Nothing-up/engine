"""Unit tests for the 7 extended external industry benchmarks:
ruler-4k, ruler-8k, jsonschemabench, livemcpbench, bbh, commonsenseqa, simpleqa.
"""

from __future__ import annotations

import json
from pathlib import Path

from nothingup.eval.benchmarks import (
    adapters,
    bbh_csqa,
    dock,
    industry_suite,
    jsonschemabench,
    livemcpbench,
    registry,
    ruler_long,
    simpleqa,
)


def _dummy_adapter(
    *,
    gen_fn=None,
    score_fn=None,
    uses_marks: bool = False,
) -> adapters.ModelAdapter:
    return adapters.ModelAdapter(
        name="dummy-100m",
        context=8192,
        score_continuations=score_fn or (lambda pairs: [(-1.0, 1) for _ in pairs]),
        exact_next_match=lambda p, t: False,
        generate=gen_fn or (lambda prompt, max_new: ""),
        uses_marks=uses_marks,
    )


def test_registry_and_dock_include_all_seven_new_external_evals():
    expected = ("ruler-4k", "ruler-8k", "jsonschemabench", "livemcpbench", "bbh", "commonsenseqa", "simpleqa")
    for key in expected:
        assert registry.by_key(key) is not None, f"missing {key} in registry"
        assert key in industry_suite.TASK_TO_BENCHMARK, f"missing {key} in TASK_TO_BENCHMARK"
    assert tuple(dock.resolve_tasks("external-new")) == expected


def test_ruler_4k_and_8k_generate_distinct_context_depths_and_score():
    items_4k = ruler_long.load_ruler_stress(4096, limit=6)
    items_8k = ruler_long.load_ruler_stress(8192, limit=6)
    assert len(items_4k) == 6
    assert len(items_8k) == 6
    # 8K prompts should be substantially longer than 4K prompts
    assert len(items_8k[0]["prompt"]) > len(items_4k[0]["prompt"]) * 1.7
    assert any(it["subtask"] == "vt" for it in items_4k)
    assert any(it["subtask"] == "mk_niah" for it in items_4k)

    gold_map = {it["prompt"]: it["gold"] for it in items_4k}
    ad = _dummy_adapter(gen_fn=lambda p, _: f"{gold_map[p]}.")
    res = ruler_long.eval_ruler_stress(ad, 4096, limit=6, return_items=True)
    assert res["value"] == 1.0
    assert res["n"] == 6


def test_jsonschemabench_validator_and_eval(tmp_path: Path):
    schema = {
        "type": "object",
        "required": ["name", "count"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 2},
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    }
    assert jsonschemabench.validate_json_schema({"name": "ned", "count": 3, "tags": ["mcp"]}, schema)[0] is True
    assert jsonschemabench.validate_json_schema({"name": "ned"}, schema)[0] is False
    assert jsonschemabench.validate_json_schema({"name": "ned", "count": 99}, schema)[0] is False
    assert jsonschemabench.validate_json_schema({"name": "ned", "count": 2, "extra": True}, schema)[0] is False

    import pyarrow as pa
    import pyarrow.parquet as pq

    pq_path = tmp_path / "jsb.parquet"
    pq.write_table(pa.table({"unique_id": ["s1", "s2"], "json_schema": [json.dumps(schema), json.dumps(schema)]}), pq_path)

    responses = iter(['```json\n{"name": "kelly", "count": 4}\n```', '{"name": "x"}'])
    ad = _dummy_adapter(gen_fn=lambda p, _: next(responses))
    res = jsonschemabench.eval_jsonschemabench(ad, limit=2, return_items=True, path=pq_path)
    assert res["n"] == 2
    assert res["value"] == 0.5
    assert res["metrics"]["jsonschemabench/valid_json_rate"] == 1.0


def test_livemcpbench_loader_and_routing_eval(tmp_path: Path):
    tasks_p = tmp_path / "tasks.json"
    tools_p = tmp_path / "tools.json"
    tasks_p.write_text(
        json.dumps(
            [
                {
                    "task_id": "t1",
                    "category": "Travel",
                    "Question": "Find parking near Melbourne Central.",
                    "Annotator Metadata": {"Tools": "1. find_parking\n2. reverse_geocode"},
                }
            ]
        ),
        encoding="utf-8",
    )
    tools_p.write_text(
        json.dumps(
            [
                {
                    "name": "Maps",
                    "category": "Travel",
                    "tools": {
                        "maps": {
                            "tools": [
                                {"name": "find_parking", "description": "Find parking", "inputSchema": {"type": "object"}},
                                {"name": "reverse_geocode", "description": "Geocode", "inputSchema": {"type": "object"}},
                                {"name": "weather_now", "description": "Weather", "inputSchema": {"type": "object"}},
                                {"name": "stock_price", "description": "Stocks", "inputSchema": {"type": "object"}},
                                {"name": "send_email", "description": "Mail", "inputSchema": {"type": "object"}},
                                {"name": "calc_sum", "description": "Math", "inputSchema": {"type": "object"}},
                            ]
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    def _score(pairs):
        return [(-0.1, 1) if cont.startswith("find_parking") else (-5.0, 1) for _, cont in pairs]

    ad = _dummy_adapter(score_fn=_score, uses_marks=True)
    res = livemcpbench.eval_livemcpbench(ad, limit=5, return_items=True, tasks_path=tasks_p, tools_path=tools_p)
    assert res["n"] == 1
    assert res["value"] == 1.0
    assert res["items"][0]["pred"] == "find_parking"


def test_simpleqa_normalisation_abstention_and_eval(tmp_path: Path):
    csv_p = tmp_path / "simpleqa.csv"
    csv_p.write_text(
        "metadata,problem,answer\n"
        "{},Who won the 2010 IEEE Frank Rosenblatt Award?,Michio Sugeno\n"
        "{},What year was Ned Kelly born?,1854\n",
        encoding="utf-8",
    )
    responses = iter(["The answer is Michio Sugeno.", "I don't know."])
    ad = _dummy_adapter(gen_fn=lambda p, _: next(responses))
    res = simpleqa.eval_simpleqa(ad, limit=2, return_items=True, path=csv_p)
    assert res["n"] == 2
    assert res["value"] == 0.5
    assert res["metrics"]["simpleqa/abstained_rate"] == 0.5
    assert res["metrics"]["simpleqa/attempted_accuracy"] == 1.0


def test_bbh_and_commonsenseqa_mc_scoring(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    csqa_p = tmp_path / "csqa.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["c1"],
                "question": ["A revolving door is used at a what?"],
                "choices": [{"label": ["A", "B", "C", "D", "E"], "text": ["bank", "tree", "cloud", "ocean", "moon"]}],
                "answerKey": ["A"],
            }
        ),
        csqa_p,
    )
    ad = _dummy_adapter(score_fn=lambda pairs: [(-0.1, 1) if "bank" in c else (-4.0, 1) for _, c in pairs])
    res = bbh_csqa.eval_commonsenseqa(ad, limit=5, return_items=True, path=csqa_p)
    assert res["n"] == 1
    assert res["value"] == 1.0

    # Verify BBH option parsing across all 4 task kinds
    assert bbh_csqa._bbh_choices_for("bool", "not True", "False") == ([" True", " False"], 1)
    assert bbh_csqa._bbh_choices_for("yesno", "Is it?", "Yes") == ([" Yes", " No"], 0)
    assert bbh_csqa._bbh_choices_for("valid", "Arg", "invalid") == ([" valid", " invalid"], 1)
    assert bbh_csqa._bbh_choices_for("options", "Options:\n(A) cat\n(B) dog", "(B)") == ([" (A)", " (B)"], 1)
