"""Offline unit & contract tests for all 11 new Liquid AI 350M benchmark modules."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nothingup.eval import casereportbench as crb_alias
from nothingup.eval import inference_bench as inf_alias
from nothingup.eval import mmlu_pro as mmlu_pro_alias
from nothingup.eval import multi_if as multi_if_alias
from nothingup.eval import retrieval_en as ret_alias
from nothingup.eval import tau2_bench as tau2_alias
from nothingup.eval.benchmarks import (
    adapters,
    bfcl,
    bfcl_v4,
    casereportbench,
    dock,
    inference_bench,
    mmlu_pro,
    multi_if,
    receipts,
    registry,
    retrieval_en,
    tau2_bench,
)


def _dummy_adapter(
    *,
    score_fn=None,
    generate_fn=None,
    generate_batch_fn=None,
    uses_marks: bool = False,
    run_id: str = "",
) -> adapters.ModelAdapter:
    return adapters.ModelAdapter(
        name="dummy",
        context=2048,
        score_continuations=score_fn or (lambda pairs: [(-1.0, 1) for _ in pairs]),
        exact_next_match=lambda _p, _t: False,
        generate=generate_fn or (lambda _p, _n: ""),
        generate_batch=generate_batch_fn,
        uses_marks=uses_marks,
        run_id=run_id,
    )


# ---------------------------------------------------------------------------
# 1. Alias shims
# ---------------------------------------------------------------------------


def test_new_alias_shims_share_module_object() -> None:
    assert mmlu_pro_alias is mmlu_pro
    assert multi_if_alias is multi_if
    assert crb_alias is casereportbench
    assert tau2_alias is tau2_bench
    assert inf_alias is inference_bench
    assert ret_alias is retrieval_en


# ---------------------------------------------------------------------------
# 2. MMLU-Pro stratified sampling & scoring
# ---------------------------------------------------------------------------


def test_mmlu_pro_stratified_sample_and_scoring(tmp_path: Path) -> None:
    rows = []
    for cat_idx, cat in enumerate(("biology", "chemistry", "physics", "math")):
        for j in range(5):
            rows.append(
                {
                    "question_id": f"{cat}_{j}",
                    "question": f"{cat} question {j}?",
                    "options": [f"opt{k}" for k in range(10)],
                    "answer_index": (cat_idx + j) % 10,
                    "category": cat,
                }
            )
    pq_path = tmp_path / "mmlu_pro.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    sampled = mmlu_pro.load_questions(limit=8, seed=42, path=pq_path)
    assert len(sampled) == 8
    cats = {it["category"] for it in sampled}
    assert cats == {"biology", "chemistry", "physics", "math"}

    # Score adapter picks exact right choice for first 4, wrong for last 4
    def score_fn(pairs: list[tuple[str, str]]) -> list[tuple[float, int]]:
        out = []
        for idx, (_p, cont) in enumerate(pairs):
            q_idx = idx // 10
            c_idx = idx % 10
            gold = sampled[q_idx]["answer"]
            want = gold if q_idx < 4 else (gold + 1) % 10
            out.append((-0.1 if c_idx == want else -5.0, max(1, len(cont.split()))))
        return out

    ad = _dummy_adapter(score_fn=score_fn)
    res = mmlu_pro.eval_mmlu_pro(ad, items=sampled, return_items=True)
    assert res["n"] == 8
    assert res["value"] == pytest.approx(0.5)
    assert len(res["items"]) == 8
    assert len(res["by_category"]) == 4


# ---------------------------------------------------------------------------
# 3. Multi-IF English filter, 3-turn rollout, strict/loose checks
# ---------------------------------------------------------------------------


def test_multi_if_english_filter_and_three_turn_rollout(tmp_path: Path) -> None:
    csv_path = tmp_path / "multi_if.csv"
    fieldnames = [
        "key",
        "language",
        "turn_1_prompt",
        "turn_1_instruction_id_list",
        "turn_1_kwargs",
        "turn_2_prompt",
        "turn_2_instruction_id_list",
        "turn_2_kwargs",
        "turn_3_prompt",
        "turn_3_instruction_id_list",
        "turn_3_kwargs",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerow(
            {
                "key": "en_1",
                "language": "English",
                "turn_1_prompt": json.dumps({"content": "Write without commas."}),
                "turn_1_instruction_id_list": json.dumps(["en:punctuation:no_comma"]),
                "turn_1_kwargs": json.dumps([{}]),
                "turn_2_prompt": json.dumps({"content": "Reply in JSON format."}),
                "turn_2_instruction_id_list": json.dumps(["detectable_format:json_format"]),
                "turn_2_kwargs": json.dumps([{}]),
                "turn_3_prompt": json.dumps({"content": "Include the keyword banana."}),
                "turn_3_instruction_id_list": json.dumps(["keywords:existence"]),
                "turn_3_kwargs": json.dumps([{"keywords": ["banana"]}]),
            }
        )
        w.writerow(
            {
                "key": "fr_1",
                "language": "French",
                "turn_1_prompt": json.dumps({"content": "Bonjour."}),
                "turn_1_instruction_id_list": json.dumps(["punctuation:no_comma"]),
                "turn_1_kwargs": json.dumps([{}]),
                "turn_2_prompt": "",
                "turn_2_instruction_id_list": "[]",
                "turn_2_kwargs": "[]",
                "turn_3_prompt": "",
                "turn_3_instruction_id_list": "[]",
                "turn_3_kwargs": "[]",
            }
        )

    convs = multi_if.load_conversations(path=csv_path)
    assert [c["key"] for c in convs] == ["en_1"]
    assert len(convs[0]["turns"]) == 3

    seen_histories: list[int] = []
    replies = iter(["Hello world no commas here", '{"ok": true}', "I like banana very much"])

    def chat_fn(messages: list[dict[str, str]]) -> str:
        seen_histories.append(len(messages))
        return next(replies)

    res = multi_if.eval_multi_if(chat_fn, convs, return_items=True)
    assert seen_histories == [1, 3, 5]
    assert res["n"] == 3
    assert res["value"] == pytest.approx(1.0)
    assert res["metrics"]["multi_if/all_turns_strict"] == pytest.approx(1.0)
    assert res["items"][0]["ok"] is True


# ---------------------------------------------------------------------------
# 4. CaseReportBench TSR, JSON/fenced/line parsing, scoring
# ---------------------------------------------------------------------------


def test_casereportbench_tsr_and_parsing() -> None:
    assert casereportbench.token_set_ratio("acute renal failure", "renal failure acute") == pytest.approx(1.0)
    assert casereportbench.token_set_ratio("", "") == pytest.approx(1.0)
    assert casereportbench.token_set_ratio("fever", "") == pytest.approx(0.0)
    assert 0.0 < casereportbench.token_set_ratio("severe chest pain", "mild chest discomfort") < 1.0

    case = {
        "id": "crb_001",
        "text": "65yo male with fever and cough.",
        "categories": ["constitutional", "pulmonary", "cardiac"],
        "labels": {"constitutional": "fever", "pulmonary": "cough", "cardiac": ""},
    }
    fenced = 'Sure:\n```json\n{"constitutional": "fever", "pulmonary": "persistent cough"}\n```'
    sc = casereportbench.score_case(case, fenced)
    assert sc["n_categories"] == 2
    assert sc["tsr"] == pytest.approx(1.0)  # token_set_ratio("persistent cough", "cough") == 1.0

    batch = casereportbench.score_responses([case], [fenced], return_items=True)
    assert batch["n"] == 1
    assert batch["value"] == pytest.approx(1.0)
    assert batch["items"][0]["ok"] is True


# ---------------------------------------------------------------------------
# 5. BFCL Liquid AI `<|tool_call_start|>` AST parsing + BFCL v3 suite
# ---------------------------------------------------------------------------


def test_bfcl_liquid_tool_call_parsing_and_v3_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    funcs = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}}]
    liquid = "<|tool_call_start|>[get_weather(city='Sydney', unit='C')]<|tool_call_end|>"
    assert bfcl.extract_calls(liquid, funcs) == [{"name": "get_weather", "arguments": {"city": "Sydney", "unit": "C"}}]
    assert bfcl_v4.extract_tool_calls(liquid, funcs) == [{"name": "get_weather", "arguments": {"city": "Sydney", "unit": "C"}}]

    def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    for sp in (*bfcl.SPLITS, *bfcl_v4.MULTI_TURN_SPLITS):
        rows = [
            {"id": f"{sp}_{i}", "function": [], "question": [[{"role": "user", "content": "hi"}]], "involved_classes": []}
            for i in range(2)
        ]
        write_jsonl(tmp_path / f"BFCL_v4_{sp}.json", rows)
        if sp not in bfcl.NO_CALL:
            write_jsonl(tmp_path / "possible_answer" / f"BFCL_v4_{sp}.json", [{"id": f"{sp}_{i}", "ground_truth": []} for i in range(2)])

    monkeypatch.setattr(bfcl_v4, "eval_multi_turn_item", lambda *_a, **_k: True)
    metrics = bfcl_v4.evaluate_v3_suite(lambda _m, _f: "No tool call needed.", per_split=2, base=tmp_path)
    assert "bfcl_v3/overall" in metrics
    assert "bfcl_v3/single_turn" in metrics
    assert metrics["bfcl_v3/multi_turn"] == pytest.approx(1.0)
    assert metrics["bfcl_v3/overall"] == pytest.approx(0.5 * (metrics["bfcl_v3/single_turn"] + 1.0))
    assert "bfcl_v3/web_search" not in metrics


# ---------------------------------------------------------------------------
# 6. tau2-bench Retail & Telecom envs + gold DB-state-hash grading
# ---------------------------------------------------------------------------


def test_tau2_retail_and_telecom_env_execution_and_grading() -> None:
    retail_db = {
        "users": {"alice": {"user_id": "alice", "email": "alice@example.com", "name": {"first_name": "Alice", "last_name": "Smith"}, "address": {"city": "Sydney"}}},
        "orders": {
            "#W1": {
                "order_id": "#W1",
                "user_id": "alice",
                "status": "pending",
                "address": {"city": "Sydney"},
                "items": [],
            }
        },
        "products": {},
    }
    task_r = {
        "id": "r1",
        "user_scenario": {"instructions": {"task_instructions": "Cancel order #W1"}},
        "evaluation_criteria": {
            "actions": [{"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "no longer needed"}}],
            "communicate_info": ["cancelled"],
        },
    }

    def retail_agent(history: list[dict[str, str]], _tools: list[dict[str, Any]]) -> str:
        if any(m["role"] == "tool" for m in history):
            return "Your order #W1 has been cancelled."
        return '<tool_call>{"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "no longer needed"}}</tool_call>'

    res_r = tau2_bench.eval_tau2_domain(
        "retail",
        retail_agent,
        bundle={"domain": "retail", "tasks": [task_r], "total_tasks": 1, "db": retail_db, "user_db": {}, "policy": "Be helpful."},
        user_fn=lambda _h, _t: "###STOP###",
        return_items=True,
    )
    assert res_r["value"] == pytest.approx(1.0)
    assert res_r["items"][0]["ok"] is True

    # Telecom env test
    telecom_db = {
        "customers": {"c1": {"customer_id": "c1", "full_name": "Bob", "line_ids": ["L1"]}},
        "lines": {"L1": {"line_id": "L1", "status": "Suspended", "data_refueling_gb": 0.0, "plan_id": "P1"}},
        "plans": {"P1": {"plan_id": "P1", "name": "Basic"}},
        "bills": {},
    }
    env_t = tau2_bench.TelecomEnv(telecom_db, {})
    env_t.call("resume_line", {"customer_id": "c1", "line_id": "L1"})
    assert env_t.db["lines"]["L1"]["status"] == "Active"


# ---------------------------------------------------------------------------
# 7. inference_bench metrics & llama-bench JSON parser
# ---------------------------------------------------------------------------


def test_inference_bench_llama_parser_and_torch_runner() -> None:
    sample_json = json.dumps(
        [
            {"model_type": "Q4_K - Medium", "model_size": 250 * 1024 * 1024, "model_n_params": 354_000_000, "n_prompt": 2048, "n_gen": 0, "avg_ts": 2991.5},
            {"model_type": "Q4_K - Medium", "model_size": 250 * 1024 * 1024, "model_n_params": 354_000_000, "n_prompt": 0, "n_gen": 128, "avg_ts": 313.2},
        ]
    )
    parsed = inference_bench.parse_llama_bench_output(sample_json, model_name="lfm2.5-350m.gguf", peak_rss_mb=434.0)
    assert parsed["prefill_tok_s"] == pytest.approx(2991.5, rel=1e-3)
    assert parsed["decode_tok_s"] == pytest.approx(313.2, rel=1e-3)
    assert parsed["memory_mb"] == pytest.approx(434.0, rel=1e-3)
    assert parsed["weight_mb"] == pytest.approx(250.0, rel=1e-3)
    assert parsed["ttft_ms"] == pytest.approx((2048 / 2991.5) * 1000.0, rel=1e-3)
    assert inference_bench._parse_macos_time_l_rss_mb("   455081984  maximum resident set size\n") == pytest.approx(434.0, rel=1e-3)

    # Pure-PyTorch tiny model benchmark (CPU, bf16/fp32 and 4bit)
    pytest.importorskip("torch")
    import torch.nn as nn

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 32)
            self.fc1 = nn.Linear(32, 32)
            self.head = nn.Linear(32, 64)

        def forward(self, x):
            return self.head(self.fc1(self.emb(x)))

    tiny = TinyLM()
    out_fp = inference_bench.benchmark_torch_model(
        tiny, model_name="tiny", device="cpu", dtype_name="fp32", quant="fp32", prompt_tokens=16, decode_tokens=4, runs=2, warmup_runs=1, vocab_size=64
    )
    assert out_fp["prefill_tok_s"] > 0
    assert out_fp["decode_tok_s"] > 0
    assert out_fp["cache_active"] is False

    out_q4 = inference_bench.benchmark_torch_model(
        TinyLM(), model_name="tiny-q4", device="cpu", dtype_name="fp32", quant="4bit", prompt_tokens=16, decode_tokens=4, runs=1, warmup_runs=0, vocab_size=64, group_size=16
    )
    assert "int4" in out_q4["quant_impl"]
    assert out_q4["prefill_tok_s"] > 0


# ---------------------------------------------------------------------------
# 8. retrieval_en exact NDCG@10 & Recall@20 math
# ---------------------------------------------------------------------------


def test_retrieval_en_exact_ndcg_and_recall() -> None:
    qrels = {"d1": 2.0, "d3": 1.0}
    ranked_perfect = ["d1", "d3", "d2"]
    assert retrieval_en.ndcg_at_k(ranked_perfect, qrels, k=10) == pytest.approx(1.0)
    assert retrieval_en.recall_at_k(["d2", "d1", "d4"], qrels, k=2) == pytest.approx(0.5)
    assert retrieval_en.recall_at_k(["d2", "d1", "d3"], qrels, k=3) == pytest.approx(1.0)

    # Known non-trivial NDCG@10: d3 (rel=1) at rank 1, d1 (rel=2) at rank 2
    dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert retrieval_en.ndcg_at_k(["d3", "d1", "d2"], qrels, k=10) == pytest.approx(dcg / idcg)

    # score_retrieval end-to-end with deterministic orthogonal embeddings
    vec_map = {
        "q1": np.array([1.0, 0.0], dtype=np.float32),
        "doc1": np.array([1.0, 0.0], dtype=np.float32),
        "doc2": np.array([0.0, 1.0], dtype=np.float32),
    }
    scored = retrieval_en.score_retrieval(
        [{"id": "q1", "text": "q1"}],
        [{"id": "d1", "text": "doc1"}, {"id": "d2", "text": "doc2"}],
        {"q1": {"d1": 1.0}},
        lambda texts, _role: np.stack([vec_map[t] for t in texts]),
        metric="ndcg@10",
        k=10,
    )
    assert scored["value"] == pytest.approx(1.0)
    assert scored["n"] == 1


# ---------------------------------------------------------------------------
# 9. dock.py presets, claims dict, and receipt round-trip
# ---------------------------------------------------------------------------


def test_dock_presets_liquid_claims_and_receipt_roundtrip(tmp_path: Path) -> None:
    assert len(registry.INDUSTRY_BENCHMARKS) == 55
    assert len(dock.SUITE_PRESETS["all-37"]) == 37
    assert len(dock.SUITE_PRESETS["all"]) == 55
    assert len(dock.SUITE_PRESETS["liquid-350m"]) == 13
    assert len(dock.SUITE_PRESETS["liquid-350m-speed"]) == 3
    assert len(dock.SUITE_PRESETS["liquid-350m-retrieval"]) == 2
    assert len(registry.LIQUID_350M_CLAIMS) == 15

    ad = _dummy_adapter()
    rdir = tmp_path / "r"
    out = dock.run_dock(
        ad,
        tasks="liquid-350m",
        limit=5,
        receipts_dir=rdir,
        metadata={"checkpoint_id": "test:1", "checkpoint_sha256": "deadbeef0000", "git_sha": "g1"},
        task_runner=lambda _ad, t, _lim: {"value": 0.42, "n": 5, "of": 10, "se": 0.1, "items": [{"id": f"{t}-0", "ok": True}]},
    )
    assert len(out["ran_tasks"]) == 13
    rec_path = Path(out["tasks"]["mmlu-pro"]["receipt_path"])
    verified = receipts.read_receipt(rec_path, verify=True)
    assert verified.benchmark_key == "mmlu-pro"
    assert verified.value == pytest.approx(0.42)
