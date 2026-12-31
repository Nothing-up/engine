"""Comprehensive sandbox verification and unit tests for `Micro-SWE` (`micro-swe`)."""

from __future__ import annotations

import shutil
from collections import Counter

import pytest

from nothingup.eval.benchmarks import (
    adapters,
    coding_suite,
    dock,
    industry_suite,
    micro_swe,
    registry,
)


def _mock_adapter(fn) -> adapters.ModelAdapter:
    return adapters.ModelAdapter(
        name="mock-micro-swe",
        context=8192,
        score_continuations=lambda _p: [],
        exact_next_match=lambda _p, _t: False,
        generate=fn,
    )


# ---------------------------------------------------------------------------
# 1. Deck integrity & context bucket calibration
# ---------------------------------------------------------------------------


def test_micro_swe_deck_counts_and_buckets() -> None:
    tasks = micro_swe.load_micro_swe()
    assert len(tasks) == 60
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == 60

    lang_counts = Counter(t["language"] for t in tasks)
    assert lang_counts == {"python": 40, "javascript": 20}

    cat_counts = Counter(t["category"] for t in tasks)
    assert set(cat_counts.keys()) == set(micro_swe.CATEGORIES)
    assert all(c == 6 for c in cat_counts.values())

    short_tasks = [t for t in tasks if t["context_bucket"] == "short_<=2k"]
    long_tasks = [t for t in tasks if t["context_bucket"] == "long_>2k"]
    assert len(short_tasks) >= 24
    assert len(long_tasks) >= 24

    for t in short_tasks:
        tok = micro_swe.estimate_tokens(micro_swe.micro_swe_prompt(t))
        assert tok <= 1800, f"{t['id']} too long for short_<=2k: {tok} est tokens"

    for t in long_tasks:
        tok = micro_swe.estimate_tokens(micro_swe.micro_swe_prompt(t))
        assert 2100 <= tok < 6000, f"{t['id']} out of bounds for long_>2k: {tok} est tokens"


# ---------------------------------------------------------------------------
# 2. Real OS-sandboxed 3-lock contract on ALL 60 tasks
# ---------------------------------------------------------------------------


PYTHON_TASKS = [t.to_dict() for t in micro_swe.MICRO_SWE_TASKS if t.language == "python"]
JS_TASKS = [t.to_dict() for t in micro_swe.MICRO_SWE_TASKS if t.language == "javascript"]


@pytest.mark.parametrize("task", PYTHON_TASKS, ids=[t["id"] for t in PYTHON_TASKS])
def test_python_task_buggy_fails_and_reference_passes(task: dict) -> None:
    ok_buggy, _ = coding_suite.run_python(micro_swe._build_test_script(task, task["buggy_code"]), timeout=10.0)
    assert ok_buggy is False, f"{task['id']} buggy baseline unexpectedly PASSED"

    patched, fmt = micro_swe.apply_model_patch(task["buggy_code"], task["reference_patch"], language="python")
    assert fmt == "search_replace"
    assert patched is not None, f"{task['id']} reference patch failed to apply"

    ok_fixed, _ = coding_suite.run_python(micro_swe._build_test_script(task, patched), timeout=10.0)
    assert ok_fixed is True, f"{task['id']} reference patch FAILED under run_python"


@pytest.mark.skipif(shutil.which("node") is None, reason="node binary not available on PATH")
@pytest.mark.parametrize("task", JS_TASKS, ids=[t["id"] for t in JS_TASKS])
def test_javascript_task_buggy_fails_and_reference_passes(task: dict) -> None:
    ok_buggy, _ = coding_suite.run_node(micro_swe._build_test_script(task, task["buggy_code"]), timeout=10.0)
    assert ok_buggy is False, f"{task['id']} buggy baseline unexpectedly PASSED"

    patched, fmt = micro_swe.apply_model_patch(task["buggy_code"], task["reference_patch"], language="javascript")
    assert fmt == "search_replace"
    assert patched is not None, f"{task['id']} reference patch failed to apply"

    ok_fixed, _ = coding_suite.run_node(micro_swe._build_test_script(task, patched), timeout=10.0)
    assert ok_fixed is True, f"{task['id']} reference patch FAILED under run_node"


# ---------------------------------------------------------------------------
# 3. 3-format patch applier & <think> stripping
# ---------------------------------------------------------------------------


def test_patch_applier_formats_and_think_stripping() -> None:
    py_src = (
        "def add(a, b):\n"
        "    return a - b\n\n"
        "def mul(a, b):\n"
        "    return a + b\n\n"
        "def sub(a, b):\n"
        "    return a - b\n"
    )

    # 1a. Multi-hunk SEARCH/REPLACE with <think>...</think> prefix
    sr_multi = (
        "<think>add and mul have swapped operators</think>\n"
        "<<<<<<< SEARCH\n"
        "def add(a, b):\n"
        "    return a - b\n"
        "=======\n"
        "def add(a, b):\n"
        "    return a + b\n"
        ">>>>>>> REPLACE\n\n"
        "<<<<<<< SEARCH\n"
        "def mul(a, b):\n"
        "    return a + b\n"
        "=======\n"
        "def mul(a, b):\n"
        "    return a * b\n"
        ">>>>>>> REPLACE\n"
    )
    patched, fmt = micro_swe.apply_model_patch(py_src, sr_multi, language="python")
    assert fmt == "search_replace"
    assert patched is not None
    assert "return a + b" in patched and "return a * b" in patched

    # 1b. Stray closing </think> AFTER the patch (no opening <think>)
    stray_after = (
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a + b\n"
        ">>>>>>> REPLACE\n"
        "</think>\nDone!"
    )
    patched, fmt = micro_swe.apply_model_patch(py_src, stray_after, language="python")
    assert fmt == "search_replace"
    assert patched is not None and patched.startswith("def add(a, b):\n    return a + b")

    # 1c. Stray closing </think> BEFORE the patch
    stray_before = (
        "reasoning wandered here</think>\n"
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a + b\n"
        ">>>>>>> REPLACE\n"
    )
    patched, fmt = micro_swe.apply_model_patch(py_src, stray_before, language="python")
    assert fmt == "search_replace"
    assert patched is not None and "return a + b" in patched

    # 1d. Indentation-tolerant SEARCH/REPLACE fallback
    indented_sr = (
        "<<<<<<< SEARCH\n"
        "return a - b\n"
        "=======\n"
        "return a + b\n"
        ">>>>>>> REPLACE\n"
    )
    patched, fmt = micro_swe.apply_model_patch(py_src, indented_sr, language="python")
    assert fmt == "search_replace"
    assert patched is not None and "    return a + b" in patched

    # 1e. Partial multi-hunk mismatch returns None (never half-applies)
    bad_multi = (
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a + b\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "does_not_exist()\n"
        "=======\n"
        "fixed()\n"
        ">>>>>>> REPLACE\n"
    )
    assert micro_swe.apply_model_patch(py_src, bad_multi, language="python") == (None, "none")

    # 2. Pure-Python unified diff (fenced and bare)
    udiff = (
        "```diff\n"
        "--- a/math.py\n"
        "+++ b/math.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
        " \n"
        "```\n"
    )
    patched, fmt = micro_swe.apply_model_patch(py_src, udiff, language="python")
    assert fmt == "unified_diff"
    assert patched is not None and "def add(a, b):\n    return a + b" in patched

    # 3a. Fenced single-function Python symbol_splice
    py_long = py_src + "\n".join(f"\ndef helper_{i}(x):\n    return x + {i}\n" for i in range(6))
    splice_py = "Here is the fixed function:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    patched, fmt = micro_swe.apply_model_patch(py_long, splice_py, language="python")
    assert fmt == "symbol_splice"
    assert patched is not None
    assert "def add(a, b):\n    return a + b" in patched
    assert "def helper_5(x):" in patched

    # 3b. Fenced full-file replacement
    full_py = "```python\ndef add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n```\n"
    patched, fmt = micro_swe.apply_model_patch(py_src, full_py, language="python")
    assert fmt == "full_file"
    assert patched is not None and "return a * b" in patched

    # 3c. Fenced JS single-function symbol_splice
    js_src = (
        "function add(a, b) {\n"
        "  return a - b;\n"
        "}\n\n"
        + "\n".join(f"function util{i}(x) {{\n  return x + {i};\n}}\n" for i in range(6))
    )
    splice_js = "```js\nfunction add(a, b) {\n  return a + b;\n}\n```\n"
    patched, fmt = micro_swe.apply_model_patch(js_src, splice_js, language="javascript")
    assert fmt == "symbol_splice"
    assert patched is not None
    assert "function add(a, b) {\n  return a + b;\n}" in patched
    assert "function util5(x)" in patched

    # 4. Garbage returns (None, "none")
    assert micro_swe.apply_model_patch(py_src, "I am not sure how to fix this bug.", language="python") == (None, "none")


# ---------------------------------------------------------------------------
# 4. Evaluator telemetry, stratified loading, and engine/registry/dock wiring
# ---------------------------------------------------------------------------


def test_eval_micro_swe_oracle_and_garbage() -> None:
    sample = micro_swe.load_micro_swe(limit=4)
    assert len(sample) == 4
    # Stratified sample spans both languages and both context buckets
    assert {t["language"] for t in sample} == {"python", "javascript"}
    assert {t["context_bucket"] for t in sample} == {"short_<=2k", "long_>2k"}

    prompt_to_patch = {micro_swe.micro_swe_prompt(t): t["reference_patch"] for t in sample}
    oracle = _mock_adapter(lambda p, _n: f"<think>fixing</think>\n{prompt_to_patch[p]}")
    res_ok = micro_swe.eval_micro_swe(oracle, sample, return_items=True)
    assert res_ok["value"] == pytest.approx(1.0)
    assert res_ok["pass@1"] == pytest.approx(1.0)
    assert res_ok["patch_apply_rate"] == pytest.approx(1.0)
    assert res_ok["n"] == 4
    assert res_ok["of"] == 60
    assert res_ok["by_context_bucket"] == {"long_>2k": 1.0, "short_<=2k": 1.0}
    assert res_ok["by_language"] == {"javascript": 1.0, "python": 1.0}
    assert res_ok["format_counts"] == {"search_replace": 4}
    assert len(res_ok["items"]) == 4

    garbage = _mock_adapter(lambda _p, _n: "cannot fix")
    res_bad = micro_swe.eval_micro_swe(garbage, sample, return_items=True)
    assert res_bad["value"] == pytest.approx(0.0)
    assert res_bad["patch_apply_rate"] == pytest.approx(0.0)
    assert res_bad["format_counts"] == {"none": 4}


def test_engine_registry_and_dock_wiring() -> None:
    assert len(coding_suite.CODING_TASKS) == 5
    assert "micro-swe" not in coding_suite.CODING_TASKS
    assert "micro-swe" in coding_suite.EXTENDED_CODING_TASKS
    assert industry_suite.TASK_TO_BENCHMARK["micro-swe"] == ("micro-swe", "pass@1")

    spec = registry.by_key("micro-swe")
    assert spec is not None
    assert spec.category == "coding"
    assert spec.runner == "coding_suite"
    assert spec.module == "benchmarks/micro_swe.py"
    assert len(registry.ALL_37_KEYS) == 37
    assert "micro-swe" not in registry.ALL_37_KEYS

    assert dock.SUITE_PRESETS["micro-swe"] == ("micro-swe",)
    assert "micro-swe" in dock.SUITE_PRESETS["coding-extended"]
    assert "micro-swe" not in dock.SUITE_PRESETS["coding"]
    assert dock.resolve_tasks("micro-swe") == ["micro-swe"]
    assert len(dock.resolve_tasks("coding-extended")) == 6

    sample = micro_swe.load_micro_swe(limit=4)
    prompt_to_patch = {micro_swe.micro_swe_prompt(t): t["reference_patch"] for t in sample}
    oracle = _mock_adapter(lambda p, _n: prompt_to_patch[p])

    r_coding = coding_suite.run_coding(oracle, "micro-swe", 4)
    assert r_coding["value"] == pytest.approx(1.0)
    assert r_coding["n"] == 4

    r_ind = industry_suite.run_task(oracle, "micro-swe", limit=4, gen_limit=4, return_items=True)
    assert r_ind["value"] == pytest.approx(1.0)
    assert len(r_ind["items"]) == 4
