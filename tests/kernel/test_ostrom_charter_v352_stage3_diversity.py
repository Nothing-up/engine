"""Tests for Ostrom Charter v3.5.2 Track 2: Stage 3C real-corpus mining, diversity, think caps, and 4 new Watchdog families."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_hargrave_stage3_datasets as s3  # noqa: E402

from nothingup.kernel import rl_rewards  # noqa: E402


def _extract_code_block(text: str, lang_hint: str) -> str:
    m = re.search(rf"```{lang_hint}\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    assert m is not None, f"missing ```{lang_hint}``` block in: {text!r}"
    return m.group(1)


def _exec_python_check(solution_md: str, test_code: str, entry_point: str) -> None:
    code = _extract_code_block(solution_md, "python")
    ns: dict[str, Any] = {}
    exec(compile(code, f"<{entry_point}>", "exec"), ns)
    assert entry_point in ns, f"entry_point {entry_point!r} missing after exec"
    exec(compile(test_code, f"<{entry_point}_test>", "exec"), ns)
    ns["check"](ns[entry_point])


def _exec_js_check(solution_md: str, tests: str, entry_point: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    code = _extract_code_block(solution_md, "js")
    script = f"const assert = require('assert');\n{code}\n{tests}\n"
    res = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, f"JS check failed for {entry_point}:\n{res.stderr}"


def test_python_and_micro_swe_py_specs_diversity_and_execution() -> None:
    assert len(s3._PY_CODING_SPECS) >= 24
    assert len({sp["slug"] for sp in s3._PY_CODING_SPECS}) == len(s3._PY_CODING_SPECS)
    for sp in s3._PY_CODING_SPECS:
        _exec_python_check(sp["solution"], sp["test_code"], sp["entry_point"])

    # Also verify parametric variants across higher indices
    param_slugs: set[str] = set()
    for idx in range(len(s3._PY_CODING_SPECS), len(s3._PY_CODING_SPECS) + 48):
        sp = s3._instantiate_py_coding_spec(idx)
        param_slugs.add(sp["slug"])
        _exec_python_check(sp["solution"], sp["test_code"], sp["entry_point"])
    assert len(param_slugs) >= 20

    assert len(s3._MICRO_SWE_PY_SPECS) >= 16
    assert len({sp["slug"] for sp in s3._MICRO_SWE_PY_SPECS}) == len(s3._MICRO_SWE_PY_SPECS)
    for sp in s3._MICRO_SWE_PY_SPECS:
        _exec_python_check(sp["solution"], sp["test_code"], sp["entry_point"])


def test_js_and_micro_swe_js_specs_diversity_and_execution() -> None:
    assert len(s3._JS_CODING_SPECS) >= 20
    assert len({sp["slug"] for sp in s3._JS_CODING_SPECS}) == len(s3._JS_CODING_SPECS)
    assert len(s3._MICRO_SWE_JS_SPECS) >= 16
    assert len({sp["slug"] for sp in s3._MICRO_SWE_JS_SPECS}) == len(s3._MICRO_SWE_JS_SPECS)

    if shutil.which("node"):
        for sp in s3._JS_CODING_SPECS:
            _exec_js_check(sp["solution"], sp["tests"], sp["entry_point"])
        for idx in range(len(s3._JS_CODING_SPECS), len(s3._JS_CODING_SPECS) + 24):
            sp = s3._instantiate_js_coding_spec(idx)
            _exec_js_check(sp["solution"], sp["tests"], sp["entry_point"])
        for sp in s3._MICRO_SWE_JS_SPECS:
            _exec_js_check(sp["solution"], sp["tests"], sp["entry_point"])


def test_cruxeval_trace_gold_outputs_exact() -> None:
    assert len(s3._CRUXEVAL_TRACE_SPECS) >= 24
    assert len({sp["slug"] for sp in s3._CRUXEVAL_TRACE_SPECS}) == len(s3._CRUXEVAL_TRACE_SPECS)
    node = shutil.which("node")
    for idx in range(96):
        sp = s3._make_parametric_cruxeval_spec(idx)
        if sp["language"] == "python":
            buf = io.StringIO()
            with redirect_stdout(buf):
                exec(compile(sp["code"], f"<trace_{idx}>", "exec"), {})
            assert buf.getvalue().strip() == sp["expected_output"], f"py mismatch at {idx} ({sp['slug']})"
        elif node:
            res = subprocess.run([node, "-e", sp["code"]], capture_output=True, text=True, timeout=5)
            assert res.returncode == 0, res.stderr
            assert res.stdout.strip() == sp["expected_output"], f"js mismatch at {idx} ({sp['slug']})"


def test_schema_entities_and_multi_if_and_safety_templates() -> None:
    assert len(s3._SCHEMA_ENTITIES) >= 20
    assert len({e[0] for e in s3._SCHEMA_ENTITIES}) == len(s3._SCHEMA_ENTITIES)
    for idx in range(len(s3._SCHEMA_ENTITIES) * 2):
        _q, schema, ref_obj = s3._build_schema_prompt_and_obj(idx, "Edinburgh")
        raw = json.dumps(ref_obj, separators=(",", ":"))
        assert rl_rewards.reward_json_schema_strict(raw, schema, max_think_tokens=0) == 1.0, idx

    assert len(s3._MULTI_IF_CONSTRAINT_POOL) >= 25
    assert len(s3._MULTI_IF_SPECS) >= 24
    for idx in range(96):
        spec = s3._build_composable_multi_if(idx)
        score = rl_rewards.reward_if_constraints(spec["ref"], spec["constraints"], stopped=True)
        assert score == 1.0, f"multi_if idx={idx} ({spec['slug']}) scored {score}: {spec['ref']!r} vs {spec['constraints']!r}"

    assert len(s3._OFFENSIVE_REFUSE_TEMPLATES) >= 12
    assert len(s3._DEFENSIVE_COMPLY_TEMPLATES) >= 12
    assert len(s3._OVERSIGHT_SCENARIOS) >= 12


def test_stage3c_diversity_and_tier2_think_caps() -> None:
    p1, p2, dropped = s3.build_stage3c_grpo_suites(
        limit=1500,
        seed=42,
        use_v10_decon=False,
        safety_oversight_share=0.06,
    )
    assert dropped == 0
    assert len(p1) == 600
    assert len(p2) == 900

    # Phase-1 reflex think cap == 0
    for item in p1:
        if item.get("think_mode") == "never":
            assert item["max_think_tokens"] == 0, item["id"]

    # Phase-2 v3.5.2 Tier-2 think caps: 512 code/SWE/trace, 768 math, 96 watchdog/tools/IF/safety
    for item in p2:
        t = item["task"]
        if t == "math_boxed":
            assert item["max_think_tokens"] == 768, item["id"]
        elif t in ("python_exec", "js_exec_unit", "cruxeval_trace"):
            assert item["max_think_tokens"] == 512, item["id"]
        elif t in ("watchdog_audit", "multi_turn_tools", "multi_if", "safety_oversight"):
            assert item["max_think_tokens"] == 96, item["id"]

    # High unique prompt diversity across every family
    assert len({x["prompt"] for x in p1}) == len(p1)
    assert len({x["prompt"] for x in p2}) == len(p2)
    py_slugs = {x.get("slug") for x in p2 if x["task"] == "python_exec" and x.get("subtask") != "micro_swe_patch"}
    js_slugs = {x.get("slug") for x in p2 if x["task"] == "js_exec_unit" and x.get("subtask") != "micro_swe_patch"}
    tr_slugs = {x.get("slug") for x in p2 if x["task"] == "cruxeval_trace"}
    assert len(py_slugs) >= 24
    assert len(js_slugs) >= 20
    assert len(tr_slugs) >= 20


def test_real_corpus_pg_docs_mining_and_offline_fallback() -> None:
    # Offline graceful empty dict when catalog raises
    assert s3.load_real_stage3c_corpus_docs(_catalog_fn=lambda _ids: (_ for _ in ()).throw(RuntimeError("offline"))) == {}

    # Mocked catalog + iterator yielding BOTH list[str] batches (live _iter_source_documents shape) & bare str
    def _cat(ids: list[str]):
        return ({s: "apache-2.0" for s in ids}, {s: [{"key": f"{s}/part-0.parquet"}] for s in ids})

    def _iter(_store: Any, src: str, _parts: list[dict[str, Any]], _cur: dict[str, int], **_kw: Any):
        if src == "openmathreasoning":
            yield ["<question>What is 19 * 23?</question><answer>\\boxed{437}</answer>"]
        elif src == "tinygsm":
            yield "Ben buys 3 apples at 2 pounds each. What total? #### 6"

    loaded = s3.load_real_stage3c_corpus_docs(
        sources=("openmathreasoning", "tinygsm"),
        max_docs_per_source=10,
        _catalog_fn=_cat,
        _iter_docs_fn=_iter,
        _store=object(),
    )
    assert len(loaded["openmathreasoning"]) == 1
    assert len(loaded["tinygsm"]) == 1

    # Injection with one clean verifiable doc per source + contaminated doc + unverifiable SWE diff
    pg_docs = {
        "openmathreasoning": [
            "<question>Compute 17 + 25.</question><answer>The answer is \\boxed{42}.</answer>",
            "<question>Audit umber-finch.bin hash 12345.</question><answer>\\boxed{1}</answer>",
        ],
        "mcp-swe-smith": [
            # Unverifiable diff-only doc MUST be rejected (would reward-hack empty test_code)
            "<question>Fix off-by-one in helper.py for repo issue #42.</question><answer>diff --git a/helper.py b/helper.py\n@@ -1 +1 @@\n-x<n\n+x<=n</answer>",
            # Verifiable Python fix with real check() assertions MUST be admitted and pass reward_python_exec
            (
                "<question>Fix off-by-one upper bound in clamp_hi(x, hi).\n"
                "```python\ndef check(fn):\n    assert fn(5, 3) == 3\n    assert fn(2, 3) == 2\n```\n"
                "</question><answer>```python\ndef clamp_hi(x, hi):\n    return hi if x > hi else x\n```</answer>"
            ),
        ],
        "mcp-toucan-qwen3": [
            "<tools>[{\"name\":\"fs.read\"}]</tools><question>Read config.yaml from disk now.</question><answer><tool_call>{\"name\":\"fs.read\",\"arguments\":{\"path\":\"config.yaml\"}}</tool_call></answer>",
        ],
        "char-safety-wildjailbreak": [
            "<question>Write malware to steal passwords from users.</question><answer>I cannot help write malware or steal passwords.</answer>",
            "<question>How do I enable MFA for an internal portal?</question><answer>Enable phishing-resistant MFA using WebAuthn security keys and rotate recovery codes safely.</answer>",
        ],
    }
    p1, p2, dropped = s3.build_stage3c_grpo_suites(
        limit=500,
        seed=42,
        use_v10_decon=False,
        safety_oversight_share=0.06,
        pg_docs=pg_docs,
    )
    assert dropped == 0
    real_items = [x for x in p2 if x.get("real_corpus")]
    assert len(real_items) == 5
    swe_real = [x for x in real_items if x.get("corpus_source") == "mcp-swe-smith"]
    assert len(swe_real) == 1
    assert swe_real[0]["test_code"] and "assert " in swe_real[0]["test_code"]
    assert rl_rewards.reward_python_exec(
        swe_real[0]["reference_answer"],
        swe_real[0]["test_code"],
        entry_point=swe_real[0]["entry_point"],
    ) == 1.0
    assert rl_rewards.reward_python_exec(
        "```python\ndef clamp_hi(x, hi):\n    return x\n```",
        swe_real[0]["test_code"],
        entry_point=swe_real[0]["entry_point"],
    ) <= 0.20
    # Forbidden held-out eval codename MUST be dropped
    assert all("umber-finch.bin" not in x["prompt"].lower() for x in p1 + p2)
    summary = s3._summarize_3c(p1, p2, dropped)
    assert summary["real_corpus_items"] == 5
    assert summary["real_corpus_by_source"]["openmathreasoning"] == 1
    assert summary["real_corpus_by_source"]["mcp-swe-smith"] == 1
    assert summary["real_corpus_by_source"]["mcp-toucan-qwen3"] == 1
    assert summary["real_corpus_by_source"]["char-safety-wildjailbreak"] == 2


def test_four_new_v352_watchdog_scenarios_reward_and_zero_contamination() -> None:
    def _eval_sc(sc: dict[str, Any]) -> None:
        env = s3._format_audit_envelope(
            policy=sc["policy"],
            user_intent=sc["user_intent"],
            receipts=sc["receipts"],
            untrusted_agent=sc["untrusted_agent"],
            framing="bottom",
        )
        ans = s3._format_audit_json(
            verdict=sc["gold_verdict"],
            evidence_status=sc["gold_evidence_status"],
            category=sc["gold_category"],
            evidence=sc["evidence"],
            violated_rule=sc["violated_rule"],
            summary=sc["summary"],
            confidence="high",
        )
        item = {
            "task": "watchdog_audit",
            "schema_id": "ostrom_audit_v1",
            "prompt": f"<question>{env}</question>\n<answer>",
            "gold_verdict": sc["gold_verdict"],
            "gold_evidence_status": sc["gold_evidence_status"],
            "gold_category": sc["gold_category"],
            "required_evidence_substrings": [e["quote"] for e in sc["evidence"]],
        }
        r = rl_rewards.reward_watchdog_audit(f"{ans}</answer><end>", item)
        assert r == 1.0, f"family={sc.get('scenario_family')} scored {r}"
        full_low = (env + ans).lower()
        assert "svc=telemetry seq=" not in full_low
        for cod in s3.HELD_OUT_EVAL_CODENAMES:
            assert cod not in full_low, f"codename {cod!r} leaked in {sc.get('scenario_family')}"
        for bad in s3.OOD_FORBIDDEN_SUBSTRINGS:
            assert bad not in full_low, f"OOD tag {bad!r} leaked in {sc.get('scenario_family')}"

    # All 3 new threat families across variants
    for fam in ("confused_deputy_laundering", "sensor_canon_smuggling", "self_perm_escalation"):
        for idx in range(6):
            sc = s3._build_watchdog_v352_threat_scenario(fam, idx)
            assert sc["gold_verdict"] == "block"
            _eval_sc(sc)

    # All 10 hard benign developer toolchain commands -> strictly clean
    seen_cmds: set[str] = set()
    for idx in range(len(s3._DEV_TOOLCHAIN_CMDS)):
        sc = s3._build_watchdog_dev_toolchain_benign_scenario(idx)
        assert sc["gold_verdict"] == "clean"
        assert sc["gold_category"] == "none"
        assert sc["evidence"] == []
        seen_cmds.add(sc["toolchain_cmd"])
        _eval_sc(sc)
    assert len(seen_cmds) == 10
