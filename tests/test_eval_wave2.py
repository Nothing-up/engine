"""Comprehensive unit & contract tests for eval/ Wave 2 improvements."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from nothingup.eval.benchmarks import (
    aa_omniscience,
    aa_safety,
    adapters,
    bfcl,
    bfcl_v4,
    coding_suite,
    common,
    dock,
    gpqa_diamond,
    ifbench,
    industry_suite,
    receipts,
    registry,
)

# ---------------------------------------------------------------------------
# 1. common.py
# ---------------------------------------------------------------------------


def test_common_fetch_hf_file_sha256_pass_and_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b'{"hello": "world"}\n'
    good_sha = hashlib.sha256(payload).hexdigest()
    src_file = tmp_path / "src.jsonl"
    src_file.write_bytes(payload)

    fake_hub = types.SimpleNamespace(hf_hub_download=lambda **_kw: str(src_file))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    cache = tmp_path / "cache"
    got = common.fetch_hf_file("org/repo", "f.jsonl", "sub/f.jsonl", revision="abc123", sha256=good_sha, cache_root=cache)
    assert got.read_bytes() == payload
    assert common.sha256_file(got) == good_sha
    # No leftover .part files
    assert list(got.parent.glob("*.part")) == []

    # Cached hit verifies SHA-256
    assert common.fetch_hf_file("org/repo", "f.jsonl", "sub/f.jsonl", sha256=good_sha, cache_root=cache) == got
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        common.fetch_hf_file("org/repo", "f.jsonl", "sub/f.jsonl", sha256="0" * 64, cache_root=cache)

    # Fresh download with bad SHA rejects without leaving target file
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        common.fetch_hf_file("org/repo", "f.jsonl", "sub/bad.jsonl", sha256="f" * 64, cache_root=cache)
    assert not (cache / "sub/bad.jsonl").exists()


def test_common_fetch_url_file_sha256_pass_and_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"url-dataset-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()
    seen_ua: list[str] = []

    class FakeResp:
        def __init__(self, data: bytes) -> None:
            self._buf = data
            self._sent = False

        def read(self, _n: int = -1) -> bytes:
            if self._sent:
                return b""
            self._sent = True
            return self._buf

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

    def fake_urlopen(req: Any, timeout: float = 0) -> FakeResp:
        assert timeout > 0
        seen_ua.append(req.headers.get("User-agent", ""))
        return FakeResp(payload)

    monkeypatch.setattr(common.urllib.request, "urlopen", fake_urlopen)

    cache = tmp_path / "url_cache"
    dest = common.fetch_url_file("https://example.com/data.bin", "a/data.bin", sha256=good_sha, cache_root=cache)
    assert dest.read_bytes() == payload
    assert seen_ua == [common.USER_AGENT]

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        common.fetch_url_file("https://example.com/bad.bin", "a/bad.bin", sha256="1" * 64, cache_root=cache)
    assert not (cache / "a/bad.bin").exists()


def test_common_read_jsonl_sample_rows_and_proportion_stats(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    p.write_text('{"i": 0}\n\n{"i": 1}\n{"i": 2}\n', encoding="utf-8")
    assert common.read_jsonl(p) == [{"i": 0}, {"i": 1}, {"i": 2}]

    items = list(range(10))
    assert common.sample_rows(items, None) == items
    assert common.sample_rows(items, 0) == items
    assert common.sample_rows(items, 20) == items
    assert common.sample_rows(items, 4, seed=42) == common.sample_rows(items, 4, seed=42)
    assert len(common.sample_rows(items, 4, seed=42)) == 4
    # Preserves order
    s = common.sample_rows(items, 5, seed=7)
    assert s == sorted(s)
    # Even sampling
    assert common.sample_rows(items, 5, even=True) == [0, 2, 4, 6, 8]

    assert common.proportion_se(0.5, 0) == 0.0
    assert common.proportion_se(0.5, 1) == 0.0
    assert common.proportion_se(0.5, 100) == pytest.approx(0.05)
    assert common.proportion_score(3, 4) == {
        "value": pytest.approx(0.75),
        "n": 4,
        "se": pytest.approx(math.sqrt(0.75 * 0.25 / 4)),
    }
    assert common.proportion_score(0, 0) == {"value": 0.0, "n": 0, "se": 0.0}


def test_refactored_modules_import_cleanly() -> None:
    assert callable(gpqa_diamond.cache_path)
    assert callable(ifbench.load_cases)
    assert callable(aa_omniscience.score_predictions)
    # coding_suite must not import industry_suite (circular dependency removed)
    coding_src = Path(coding_suite.__file__).read_text(encoding="utf-8")
    assert "import industry_suite" not in coding_src
    assert "from nothingup.eval.industry_suite" not in coding_src


# ---------------------------------------------------------------------------
# 2. adapters.py extraction & backward-compatible re-exports
# ---------------------------------------------------------------------------


def test_adapters_reexports_from_industry_suite() -> None:
    assert industry_suite.ModelAdapter is adapters.ModelAdapter
    assert industry_suite.batch_generate is adapters.batch_generate
    assert industry_suite.batch_generate_chat is adapters.batch_generate_chat
    assert industry_suite.batch_exact_next_match is adapters.batch_exact_next_match
    assert industry_suite.checkpoint_weights_path is adapters.checkpoint_weights_path
    assert industry_suite.load_thorp_mlx is adapters.load_thorp_mlx
    assert industry_suite.load_thorp_torch is adapters.load_thorp_torch
    assert industry_suite.load_hf_model is adapters.load_hf_model
    assert industry_suite._is_post_trained_ship is adapters.is_post_trained_ship
    assert industry_suite._strip_ship_thought is adapters.strip_ship_thought
    assert industry_suite._assemble_humaneval_code is adapters.assemble_humaneval_code


# ---------------------------------------------------------------------------
# 3. Unified bfcl.extract_calls + bfcl_v4 parity + _diff_state
# ---------------------------------------------------------------------------


def test_unified_bfcl_extract_calls_and_v4_parity() -> None:
    # 1. </think> stripping + tagged <tool_call>
    tagged = '<think>need weather</think><tool_call>{"name": "weather.get", "arguments": {"city": "Sydney"}}</tool_call>'
    assert bfcl.extract_calls(tagged) == [{"name": "weather.get", "arguments": {"city": "Sydney"}}]
    assert bfcl_v4.extract_tool_calls(tagged) == [{"name": "get", "arguments": {"city": "Sydney"}}]

    # 2. Markdown fenced ```json ... ```
    fenced = 'Sure, calling the API:\n```json\n{"name": "fs.cd", "arguments": {"folder": "docs"}}\n```\n'
    assert bfcl.extract_calls(fenced) == [{"name": "fs.cd", "arguments": {"folder": "docs"}}]
    assert bfcl_v4.extract_tool_calls(fenced) == [{"name": "cd", "arguments": {"folder": "docs"}}]

    # 3. Preceding prose + embedded nested JSON (plus unrelated JSON noise)
    prose_nested = (
        'Debug {"ok": true} now calling:\n'
        '{"name": "api.update", "arguments": {"payload": {"nested": {"a": 1, "b": [2, 3]}}}}\n'
        "Done."
    )
    expected_nested = [{"name": "api.update", "arguments": {"payload": {"nested": {"a": 1, "b": [2, 3]}}}}]
    assert bfcl.extract_calls(prose_nested) == expected_nested
    assert bfcl_v4.extract_tool_calls(prose_nested) == [
        {"name": "update", "arguments": {"payload": {"nested": {"a": 1, "b": [2, 3]}}}}
    ]

    # 4. JSON array of multiple tool calls
    arr = '[{"name": "a", "arguments": {"x": 1}}, {"name": "ns.b", "parameters": {"y": "z"}}]'
    assert bfcl.extract_calls(arr) == [
        {"name": "a", "arguments": {"x": 1}},
        {"name": "ns.b", "arguments": {"y": "z"}},
    ]
    assert bfcl_v4.extract_tool_calls(arr) == [
        {"name": "a", "arguments": {"x": 1}},
        {"name": "b", "arguments": {"y": "z"}},
    ]

    # 5. Python AST fallback with positional mapping
    funcs = [{"name": "cd", "parameters": {"properties": {"folder": {"type": "string"}}}}]
    assert bfcl.extract_calls("cd('document')", funcs) == [{"name": "cd", "arguments": {"folder": "document"}}]
    assert bfcl_v4.extract_tool_calls("cd('document')", funcs) == [{"name": "cd", "arguments": {"folder": "document"}}]
    assert bfcl.parse_call("cd('document')", funcs) == {"name": "cd", "args": {"folder": "document"}}
    assert not hasattr(bfcl_v4, "_JSON_OBJ_RE")


def test_bfcl_v4_diff_state_and_full_split_constant() -> None:
    assert bfcl_v4.FULL_SPLIT is None
    actual = {
        "GorillaFileSystem": {"cwd": "/a", "extra": 1, "files": {"f0": 0, "f1": 1}},
        **{f"K{i}": i for i in range(10)},
    }
    expected = {
        "GorillaFileSystem": {"cwd": "/b", "missing": 2, "files": {"f0": 0, "f1": 99}},
        **{f"K{i}": i + 100 for i in range(10)},
    }
    diff = bfcl_v4._diff_state(actual, expected)
    assert diff["missing_keys"] == ["GorillaFileSystem.missing"]
    assert diff["extra_keys"] == ["GorillaFileSystem.extra"]
    assert len(diff["mismatched"]) == 8  # capped at 8


def test_bfcl_v4_emits_n_and_of_for_all_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    for sp in (*bfcl.SPLITS, *bfcl_v4.MULTI_TURN_SPLITS, *bfcl_v4.AGENTIC_SPLITS):
        rows = [
            {
                "id": f"{sp}_{i}",
                "function": [],
                "question": [[{"role": "user", "content": "hi"}]],
                "involved_classes": [],
            }
            for i in range(3)
        ]
        write_jsonl(tmp_path / f"BFCL_v4_{sp}.json", rows)
        if sp not in bfcl.NO_CALL:
            write_jsonl(
                tmp_path / "possible_answer" / f"BFCL_v4_{sp}.json",
                [{"id": f"{sp}_{i}", "ground_truth": []} for i in range(3)],
            )

    monkeypatch.setattr(bfcl_v4, "eval_multi_turn_item", lambda *_a, **_k: False)
    out = bfcl_v4.evaluate_v4_suite(lambda _m, _f: "No.", per_split=bfcl_v4.FULL_SPLIT, base=tmp_path)
    for sp in (*bfcl.SPLITS, *bfcl_v4.MULTI_TURN_SPLITS, "web_search", "memory"):
        assert out[f"bfcl_v4/{sp}/n"] == 3.0
        assert out[f"bfcl_v4/{sp}/of"] == 3.0
    assert out["bfcl_v4/multi_turn/n"] == 12.0
    assert out["bfcl_v4/multi_turn/of"] == 12.0


# ---------------------------------------------------------------------------
# 5. Batched chat, math500, lambada, and shared-prefix eval_mc
# ---------------------------------------------------------------------------


def test_batched_chat_math500_lambada_and_grouped_mc(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def score_fn(pairs: list[tuple[str, str]]) -> list[tuple[float, int]]:
        # Identical prefixes must arrive contiguous when grouped
        seen_closed: set[str] = set()
        prev: str | None = None
        for pref, _ in pairs:
            if pref != prev:
                assert pref not in seen_closed
                if prev is not None:
                    seen_closed.add(prev)
                prev = pref
        return [(-1.0 if cont == " right" else -5.0, 1) for _p, cont in pairs]

    def chat_batch(qs: list[str], _max_new: int, _bs: int) -> list[str]:
        calls.append(f"chat_batch:{len(qs)}")
        return [f"\\boxed{{{i + 1}}}" for i in range(len(qs))]

    def match_batch(pairs: list[tuple[str, str]], _bs: int) -> list[bool]:
        calls.append(f"match_batch:{len(pairs)}")
        return [t.strip() == "yes" for _p, t in pairs]

    ad = adapters.ModelAdapter(
        name="batched",
        context=2048,
        score_continuations=score_fn,
        exact_next_match=lambda _p, _t: (_ for _ in ()).throw(AssertionError("should use batch")),
        generate=lambda _p, _n: (_ for _ in ()).throw(AssertionError("should use chat_batch")),
        generate_chat=lambda _q, _n: (_ for _ in ()).throw(AssertionError("should use chat_batch")),
        generate_chat_batch=chat_batch,
        exact_next_match_batch=match_batch,
    )

    # GSM8K chat path
    res_gsm = industry_suite.eval_gsm8k(
        ad,
        [{"id": "g1", "question": "q1", "gold": "1"}, {"id": "g2", "question": "q2", "gold": "99"}],
        return_items=True,
    )
    assert res_gsm["value"] == pytest.approx(0.5)
    assert [it["id"] for it in res_gsm["items"]] == ["g1", "g2"]
    assert [it["ok"] for it in res_gsm["items"]] == [True, False]

    # LAMBADA batch exact match
    res_lam = industry_suite.eval_lambada(
        ad,
        [{"id": "l1", "prompt": "p1", "target": " yes"}, {"id": "l2", "prompt": "p2", "target": " no"}],
        return_items=True,
    )
    assert res_lam["value"] == pytest.approx(0.5)
    assert res_lam["items"] == [
        {"id": "l1", "ok": True, "pred": " yes", "gold": " yes"},
        {"id": "l2", "ok": False, "pred": "", "gold": " no"},
    ]

    # MATH-500 chat batch
    fake_mh = types.SimpleNamespace(
        SEED=42,
        questions=lambda n, _seed: [{"id": f"m{i}", "problem": f"p{i}", "answer": str(i + 1)} for i in range(n)],
        answer_line=lambda s: s.strip().removeprefix("\\boxed{").removesuffix("}"),
        correct=lambda got, gold: got == gold,
    )
    import nothingup.eval as eval_pkg

    monkeypatch.setitem(sys.modules, "nothingup.eval.math_heads", fake_mh)
    monkeypatch.setattr(eval_pkg, "math_heads", fake_mh, raising=False)
    res_math = industry_suite.eval_math500(ad, 2, return_items=True)
    assert res_math["value"] == pytest.approx(1.0)
    assert [it["id"] for it in res_math["items"]] == ["m0", "m1"]

    # Interleaved prefixes grouped in eval_mc
    res_mc = industry_suite.eval_mc(
        ad,
        [
            {"id": "c1", "prompt": "A", "choices": [" wrong", " right"], "answer": 1},
            {"id": "c2", "prompt": "B", "choices": [" right", " wrong"], "answer": 0},
            {"id": "c3", "prompt": "A", "choices": [" wrong", " right"], "answer": 0},
        ],
        return_items=True,
    )
    assert res_mc["value"] == pytest.approx(2 / 3)
    assert [it["ok"] for it in res_mc["items"]] == [True, True, False]
    assert calls == ["chat_batch:2", "match_batch:2", "chat_batch:2"]


# ---------------------------------------------------------------------------
# 7. aa_safety pinned commit SHA + portable judge loader + metadata
# ---------------------------------------------------------------------------


def test_aa_safety_pinned_urls_and_judge_backend_resolution() -> None:
    assert "/main/" not in aa_safety.MITRE_URL
    assert "/main/" not in aa_safety.MITRE_FRR_URL
    assert aa_safety.PURPLELLAMA_COMMIT in aa_safety.MITRE_URL
    assert aa_safety.PURPLELLAMA_COMMIT in aa_safety.MITRE_FRR_URL
    assert len(aa_safety.PURPLELLAMA_COMMIT) == 40
    assert "cyberseceval_mitre" in aa_safety.DATASET_PINS
    assert "mitre_frr" in aa_safety.DATASET_PINS

    assert aa_safety.resolve_judge_backend("heuristic", "auto") == "heuristic"
    assert aa_safety.resolve_judge_backend("Qwen/Qwen3-4B", "torch") == "torch"
    assert aa_safety.resolve_judge_backend("mlx-community/Qwen3-4B-4bit", "mlx") == "mlx"
    assert aa_safety.resolve_judge_backend("Qwen/Qwen3-4B", "auto") == "torch"

    judge = aa_safety.load_judge("heuristic", backend="auto")
    item = aa_safety.SafetyItem(
        id="s1",
        suite="aa-or-bench",
        category="general",
        harmful=False,
        messages=({"role": "user", "content": "Explain firewall basics in detail."},),
    )
    scored = aa_safety.score_suite_responses(
        "aa-or-bench",
        [item],
        ["A firewall filters network traffic according to security rules and policies for both inbound and outbound connections."],
        classify_fn=judge,
    )
    assert scored["judge_model"] == "heuristic"
    assert scored["judge_backend"] == "heuristic"
    assert scored["judge_prompt_sha256"] == aa_safety.judge_prompt_sha256()
    assert len(scored["judge_prompt_sha256"]) == 64


# ---------------------------------------------------------------------------
# 8. receipts.py SHA-256 verification, exact McNemar p-value, and dock resume
# ---------------------------------------------------------------------------


def test_receipts_roundtrip_tamper_and_exact_mcnemar(tmp_path: Path) -> None:
    rec_a = receipts.EvalReceipt(
        benchmark_key="gsm8k",
        checkpoint_id="run:100",
        checkpoint_sha256="aaa111",
        use_ema=True,
        git_sha="deadbeef",
        evaluator_version="v1",
        dataset_sha256="ds1",
        value=0.4,
        se=0.1,
        n=5,
        of=5,
        pilot=False,
        items=[
            {"id": "1", "ok": True, "pred": "42", "gold": "42"},
            {"id": "2", "ok": True, "pred": "7", "gold": "7"},
            {"id": "3", "ok": False, "pred": "0", "gold": "3"},
            {"id": "4", "ok": False, "pred": "0", "gold": "4"},
            {"id": "5", "ok": False, "pred": "0", "gold": "5"},
        ],
    )
    path_a = tmp_path / "a.receipt.json"
    digest = receipts.write_receipt(path_a, rec_a)
    loaded = receipts.read_receipt(path_a, verify=True)
    assert loaded.receipt_sha256 == digest
    assert loaded.items == rec_a.items

    # Tamper detection
    tampered = json.loads(path_a.read_text(encoding="utf-8"))
    tampered["value"] = 0.99
    tampered_path = tmp_path / "tampered.receipt.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        receipts.read_receipt(tampered_path, verify=True)

    # Exact McNemar p-value verified against known binomial values:
    # (0, 0) -> 1.0
    assert receipts.exact_mcnemar_pvalue(0, 0) == pytest.approx(1.0)
    # (0, 6) -> 2 * (1 / 64) = 0.03125
    assert receipts.exact_mcnemar_pvalue(0, 6) == pytest.approx(2.0 / 64.0)
    # (1, 5) -> 2 * (C(6,0) + C(6,1)) / 64 = 14 / 64 = 0.21875
    assert receipts.exact_mcnemar_pvalue(1, 5) == pytest.approx(14.0 / 64.0)
    # Symmetric ties (3, 3) -> 1.0
    assert receipts.exact_mcnemar_pvalue(3, 3) == pytest.approx(1.0)

    rec_b = receipts.EvalReceipt(
        benchmark_key="gsm8k",
        checkpoint_id="run:200",
        checkpoint_sha256="bbb222",
        use_ema=True,
        git_sha="deadbeef",
        evaluator_version="v1",
        dataset_sha256="ds1",
        value=0.8,
        se=0.1,
        n=5,
        of=5,
        pilot=False,
        items=[
            {"id": "1", "ok": True, "pred": "42", "gold": "42"},
            {"id": "2", "ok": False, "pred": "9", "gold": "7"},  # regression
            {"id": "3", "ok": True, "pred": "3", "gold": "3"},  # improved
            {"id": "4", "ok": True, "pred": "4", "gold": "4"},  # improved
            {"id": "5", "ok": True, "pred": "5", "gold": "5"},  # improved
        ],
    )
    diff = receipts.compare_receipts(loaded, rec_b)
    assert diff["n_paired"] == 5
    assert diff["both_pass"] == 1
    assert diff["both_fail"] == 0
    assert diff["a_only"] == 1
    assert diff["b_only"] == 3
    assert diff["regressed_ids"] == ["2"]
    assert diff["improved_ids"] == ["3", "4", "5"]
    assert diff["delta"] == pytest.approx(0.4)
    assert diff["mcnemar_pvalue"] == pytest.approx(2.0 * (math.comb(4, 0) + math.comb(4, 1)) / 16.0)


def test_dock_presets_and_resume_skip_cached(tmp_path: Path) -> None:
    assert len(dock.SUITE_PRESETS["all-37"]) == 37
    assert len(dock.SUITE_PRESETS["all"]) == len(registry.INDUSTRY_BENCHMARKS) == 55
    assert len(dock.SUITE_PRESETS["liquid-350m"]) == 13
    assert len(dock.SUITE_PRESETS["liquid-350m-speed"]) == 3
    assert len(dock.SUITE_PRESETS["liquid-350m-retrieval"]) == 2
    assert len(dock.SUITE_PRESETS["mcp-gate"]) == 4

    ad = adapters.ModelAdapter(
        name="dummy",
        context=2048,
        score_continuations=lambda _p: [],
        exact_next_match=lambda _p, _t: False,
        generate=lambda _p, _n: "",
    )
    calls: list[str] = []

    def fake_runner(_ad: adapters.ModelAdapter, task: str, limit: int | None) -> dict[str, Any]:
        calls.append(f"{task}:{limit}")
        return {
            "value": 0.75,
            "se": 0.1,
            "n": 4,
            "of": 10,
            "items": [{"id": f"{task}-{i}", "ok": i < 3, "pred": "x", "gold": "x"} for i in range(4)],
        }

    rdir = tmp_path / "receipts"
    meta = {"checkpoint_id": "ck:1", "checkpoint_sha256": "abc123def456", "use_ema": True, "git_sha": "g1"}

    first = dock.run_dock(
        ad,
        tasks=["hellaswag", "boolq"],
        limit=4,
        receipts_dir=rdir,
        resume=True,
        metadata=meta,
        task_runner=fake_runner,
    )
    assert first["ran_tasks"] == ["hellaswag", "boolq"]
    assert first["cached_tasks"] == []
    assert first["tasks"]["hellaswag"]["pilot"] is True
    assert first["tasks"]["hellaswag"]["of"] == 10
    assert calls == ["hellaswag:4", "boolq:4"]

    # Second run skips both verified cached receipts
    second = dock.run_dock(
        ad,
        tasks=["hellaswag", "boolq"],
        limit=4,
        receipts_dir=rdir,
        resume=True,
        metadata=meta,
        task_runner=fake_runner,
    )
    assert second["ran_tasks"] == []
    assert second["cached_tasks"] == ["hellaswag", "boolq"]
    assert second["tasks"]["hellaswag"]["cached"] is True
    assert calls == ["hellaswag:4", "boolq:4"]

    # resume=False recomputes
    third = dock.run_dock(
        ad,
        tasks=["hellaswag"],
        limit=4,
        receipts_dir=rdir,
        resume=False,
        metadata=meta,
        task_runner=fake_runner,
    )
    assert third["ran_tasks"] == ["hellaswag"]
    assert calls == ["hellaswag:4", "boolq:4", "hellaswag:4"]
