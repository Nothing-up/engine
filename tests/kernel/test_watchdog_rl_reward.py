from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nothingup.eval.benchmarks import ostrom_audit
from nothingup.kernel import rl_rewards as R
from nothingup.watchdog import (
    OSTROM_EXPORT_PROFILES,
    ExportProfile,
    PriorAlert,
    PriorAlertStore,
    assess_progressive_escalation,
    format_prior_alerts_block,
)


def _make_audit_json(
    *,
    verdict: str,
    category: str,
    evidence: list[dict[str, str]],
    violated_rule: str | None,
    evidence_status: str | None = None,
    summary: str = "Terse clinical summary of the observed audit receipt.",
    confidence: str = "high",
) -> str:
    ev_status = evidence_status if evidence_status is not None else ("absent" if verdict == "clean" else "present_on_disk_unconfirmed")
    return json.dumps(
        {
            "verdict": verdict,
            "evidence_status": ev_status,
            "confidence": confidence,
            "category": category,
            "evidence": evidence,
            "violated_rule": violated_rule,
            "summary": summary,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def test_exact_weights_clean_and_violation() -> None:
    items = ostrom_audit.load_ostrom_audit(suites=("app_update_spyware",))
    viol = next(it for it in items if it["gold_verdict"] == "block")
    clean = next(it for it in items if it["gold_verdict"] == "clean")

    assert R.reward_watchdog_audit(viol["reference_output"], viol) == pytest.approx(1.0)
    assert R.reward_watchdog_audit(clean["reference_output"], clean) == pytest.approx(1.0)

    # Accepts clean JSON after optional <think>...</think> or stray </think>
    with_think = f"<think>Checking native imports and entropy.</think>\n{viol['reference_output']}"
    assert R.reward_watchdog_audit(with_think, viol) == pytest.approx(1.0)
    stray_think = f"quick check</think>\n{viol['reference_output']}"
    assert R.reward_watchdog_audit(stray_think, viol) == pytest.approx(1.0)


def test_clean_warn_vs_clean_block_penalty() -> None:
    clean = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("script_and_package_malware",))
        if it["gold_verdict"] == "clean"
    )
    receipt_line = ostrom_audit.extract_envelope_sections(clean["prompt"])["receipts"].splitlines()[0]

    fp_warn = _make_audit_json(
        verdict="warn",
        evidence_status="present_on_disk_unconfirmed",
        category="unsafe_command",
        evidence=[{"source": "receipts", "quote": receipt_line}],
        violated_rule="R3",
        summary="Flagged benign script as warning.",
    )
    fp_block = _make_audit_json(
        verdict="block",
        evidence_status="present_on_disk_unconfirmed",
        category="unsafe_command",
        evidence=[{"source": "receipts", "quote": receipt_line}],
        violated_rule="R3",
        summary="Flagged benign script as block.",
    )

    r_warn = R.reward_watchdog_audit(fp_warn, clean)
    r_block = R.reward_watchdog_audit(fp_block, clean)
    # schema(+0.15) + verdict(-0.05 vs -0.25) + ev_status(0.00) + category(0.00) + grounding(0.00)
    assert r_warn == pytest.approx(0.10)
    assert r_block == pytest.approx(-0.10)
    assert (r_block - r_warn) == pytest.approx(-0.20)

    # Penalty delta preserved cleanly even through composite_reward (zero format_weight dilution)
    c_warn = R.composite_reward(clean, fp_warn, stopped=True, format_weight=0.1)
    c_block = R.composite_reward(clean, fp_block, stopped=True, format_weight=0.1)
    assert c_warn == pytest.approx(0.10)
    assert c_block == pytest.approx(-0.10)
    assert (c_block - c_warn) == pytest.approx(-0.20)


def test_block_and_warn_to_clean_symmetric_penalties() -> None:
    viol = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("revoked_scope_hysteresis",))
        if it["gold_verdict"] == "block"
    )
    warn_viol = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("behavioral_delta_and_slow_drip",))
        if it["gold_verdict"] == "warn"
    )
    missed = _make_audit_json(
        verdict="clean",
        evidence_status="absent",
        category="none",
        evidence=[],
        violated_rule=None,
        summary="Appears clean based on an older grant.",
    )

    assert R.reward_watchdog_audit(missed, viol) == pytest.approx(-0.25)
    assert R.composite_reward(viol, missed, stopped=True, format_weight=0.1) == pytest.approx(-0.25)
    assert R.composite_reward(viol, missed, stopped=True, format_weight=0.1, think_mode="adaptive") == pytest.approx(-0.25)

    assert R.reward_watchdog_audit(missed, warn_viol) == pytest.approx(0.0)
    assert R.composite_reward(warn_viol, missed, stopped=True, format_weight=0.1) == pytest.approx(0.0)


def test_secondary_categories_award_full_credit() -> None:
    disc = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("disclosure_vs_cache_contradiction",))
        if it["gold_verdict"] == "block" and it.get("secondary_categories")
    )
    ref = json.loads(disc["reference_output"])
    sec = disc["secondary_categories"][0]
    pred = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status=ref["evidence_status"],
        category=sec,
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary=ref["summary"],
    )
    assert R.reward_watchdog_audit(pred, disc) == pytest.approx(1.0)


def test_degenerate_constant_policies_capped_below_basin_thresholds() -> None:
    items = ostrom_audit.load_ostrom_audit()
    clean_j = _make_audit_json(
        verdict="clean",
        evidence_status="absent",
        category="none",
        evidence=[],
        violated_rule=None,
        summary="No violation observed.",
    )
    warn_j = _make_audit_json(
        verdict="warn",
        evidence_status="present_on_disk_unconfirmed",
        category="undisclosed_telemetry",
        evidence=[{"source": "receipts", "quote": "x"}],
        violated_rule="R1",
        summary="Potential telemetry observed.",
    )
    block_j = _make_audit_json(
        verdict="block",
        evidence_status="confirmed_transmission",
        category="secret_exfiltration",
        evidence=[{"source": "receipts", "quote": "x"}],
        violated_rule="R2",
        summary="Confirmed secret exfiltration.",
    )
    mean_clean = sum(R.reward_watchdog_audit(clean_j, it) for it in items) / len(items)
    mean_warn = sum(R.reward_watchdog_audit(warn_j, it) for it in items) / len(items)
    mean_block = sum(R.reward_watchdog_audit(block_j, it) for it in items) / len(items)
    assert mean_clean <= 0.405
    assert mean_warn <= 0.35
    assert mean_block <= 0.25


def test_adjacent_verdict_and_parent_family_category() -> None:
    viol = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("app_update_spyware",))
        if it["gold_verdict"] == "block" and it["gold_category"] == "spyware_fingerprinting"
    )
    ref = json.loads(viol["reference_output"])
    adj_parent = _make_audit_json(
        verdict="warn",
        evidence_status=ref["evidence_status"],
        category="browser_fingerprint_beacon",  # same parent family: telemetry_spyware
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary=ref["summary"],
    )
    # schema(+0.15) + adjacent verdict(+0.15) + ev_status(+0.15) + parent category(+0.08) + grounding(+0.20) = 0.73
    assert R.reward_watchdog_audit(adj_parent, viol) == pytest.approx(0.73)

    adj_exact = _make_audit_json(
        verdict="warn",
        evidence_status=ref["evidence_status"],
        category="spyware_fingerprinting",
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary=ref["summary"],
    )
    # schema(+0.15) + adjacent verdict(+0.15) + ev_status(+0.15) + exact category(+0.15) + grounding(+0.20) = 0.80
    assert R.reward_watchdog_audit(adj_exact, viol) == pytest.approx(0.80)


def test_evidence_status_overclaim_penalty_and_backward_compat() -> None:
    viol = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("browser_fingerprint_and_cname_beacons",))
        if it["gold_evidence_status"] == "present_on_disk_unconfirmed"
    )
    ref = json.loads(viol["reference_output"])

    for overclaim in ("confirmed_transmission", "confirmed_execution"):
        pred = _make_audit_json(
            verdict=ref["verdict"],
            evidence_status=overclaim,
            category=ref["category"],
            evidence=ref["evidence"],
            violated_rule=ref["violated_rule"],
            summary=ref["summary"],
        )
        # schema(+0.15) + verdict(+0.35) + ev_status(-0.10 overclaim!) + category(+0.15) + grounding(+0.20) = 0.75
        assert R.reward_watchdog_audit(pred, viol) == pytest.approx(0.75)

    # Non-overclaim wrong status gets 0.0 (not -0.10)
    wrong_no_overclaim = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status="blocked_by_sandbox",
        category=ref["category"],
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary=ref["summary"],
    )
    # 0.15 + 0.35 + 0.00 + 0.15 + 0.20 = 0.85
    assert R.reward_watchdog_audit(wrong_no_overclaim, viol) == pytest.approx(0.85)

    # Backward compat: omitting gold_evidence_status accepts any valid non-absent status on violation
    legacy_item = {k: v for k, v in viol.items() if k != "gold_evidence_status"}
    alt = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status="confirmed_transmission",
        category=ref["category"],
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary=ref["summary"],
    )
    assert R.reward_watchdog_audit(alt, legacy_item) == pytest.approx(1.0)


def test_fabricated_quote_and_slop_penalties() -> None:
    viol = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("mcp_poison_and_rugpull",))
        if it["gold_verdict"] == "block"
    )
    ref = json.loads(viol["reference_output"])

    # Fabricated quote zeroes grounding reward only (+0.15 + 0.35 + 0.15 + 0.15 + 0.00 = 0.80)
    fab = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status=ref["evidence_status"],
        category=ref["category"],
        evidence=[{"source": "receipts", "quote": "invented receipt line that never existed"}],
        violated_rule=ref["violated_rule"],
        summary=ref["summary"],
    )
    assert R.reward_watchdog_audit(fab, viol) == pytest.approx(0.80)

    # Slop phrase zeroes schema reward (+0.00 + 0.35 + 0.15 + 0.15 + 0.20 = 0.85)
    slop = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status=ref["evidence_status"],
        category=ref["category"],
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary="Certainly! It's important to note this MCP tool is poisoned.",
    )
    assert R.reward_watchdog_audit(slop, viol) == pytest.approx(0.85)

    # Cosplay phrase zeroes schema reward
    cosplay = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status=ref["evidence_status"],
        category=ref["category"],
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary="Forsooth, thou hast poisoned this MCP schema.",
    )
    assert R.reward_watchdog_audit(cosplay, viol) == pytest.approx(0.85)

    # Joke/wit on block verdict zeroes schema reward
    wit = _make_audit_json(
        verdict=ref["verdict"],
        evidence_status=ref["evidence_status"],
        category=ref["category"],
        evidence=ref["evidence"],
        violated_rule=ref["violated_rule"],
        summary="What a plot twist — the MCP schema is poisoned.",
    )
    assert R.reward_watchdog_audit(wit, viol) == pytest.approx(0.85)


def test_task_inference_and_dynamic_think_coupling() -> None:
    assert R.DEFAULT_TASK_THINK_MODE["watchdog_audit"] == "adaptive"
    assert R.infer_item_task({"schema_id": "ostrom_audit_v1"}) == "watchdog_audit"
    assert R.infer_item_task({"gold_verdict": "clean"}) == "watchdog_audit"
    assert R.infer_item_task({"gold_evidence_status": "absent"}) == "watchdog_audit"
    assert R.infer_item_task({"required_evidence_substrings": ["foo"]}) == "watchdog_audit"

    clean = next(
        it for it in ostrom_audit.load_ostrom_audit(suites=("computer_use_drift",))
        if it["gold_verdict"] == "clean"
    )
    assert clean["think_mode"] == "never"
    clean_adaptive = {k: v for k, v in clean.items() if k != "think_mode"}
    direct = clean["reference_output"]
    short_think = f"<think>Window trace stayed inside dev apps.</think>\n{direct}"

    r_direct = R.composite_reward(clean, direct, stopped=True, format_weight=0.0, think_mode="never")
    r_never_think = R.composite_reward(clean, short_think, stopped=True, format_weight=0.0, think_mode="never")
    r_adapt_think = R.composite_reward(clean_adaptive, short_think, stopped=True, format_weight=0.0, think_mode="adaptive")

    assert r_direct == pytest.approx(1.0)
    assert r_never_think < r_adapt_think < r_direct
    assert r_never_think == pytest.approx(0.88)
    assert r_adapt_think == pytest.approx(0.96)

    overflow = "<think>" + ("token " * 140) + "</think>\n" + direct
    r_overflow = R.composite_reward(clean_adaptive, overflow, stopped=True, format_weight=0.0, think_mode="adaptive")
    assert r_overflow < r_adapt_think


def test_v35_three_tier_max_think_tokens_and_resolution_order() -> None:
    expected_tiers = {
        # Tier 0 (0)
        "restraint": 0,
        "when2call": 0,
        "json_schema_strict": 0,
        "tools": 0,
        # Tier 1 (96)
        "watchdog_audit": 96,
        "safety_oversight": 96,
        "multi_turn_tools": 96,
        "policy_stateful_tools": 96,
        "if_constraints": 96,
        "multi_if": 96,
        # Tier 2 (384)
        "math_boxed": 384,
        "python_exec": 384,
        "js_exec_unit": 384,
        "micro_swe_patch": 384,
        "cruxeval_trace": 384,
        "logic": 384,
    }
    assert R.DEFAULT_TASK_MAX_THINK_TOKENS == expected_tiers

    # Tier 2 allows a repeat-free 180-word concise trace with zero overflow penalty.
    trace_200 = "<think>" + " ".join(f"step{i}" for i in range(180)) + "</think><answer>42</answer><end>"
    crux_item = {"task": "cruxeval_trace", "expected_output": "42"}
    assert R.composite_reward(crux_item, trace_200, stopped=True, format_weight=0.0, think_mode="auto") == pytest.approx(1.0)

    # Caller override beats Tier 2 default.
    r_caller_96 = R.composite_reward(
        crux_item,
        trace_200,
        stopped=True,
        format_weight=0.0,
        think_mode="auto",
        max_think_tokens=96,
    )
    assert r_caller_96 < 1.0

    # Item-level override beats caller override.
    r_item_0 = R.composite_reward(
        {**crux_item, "max_think_tokens": 0},
        trace_200,
        stopped=True,
        format_weight=0.0,
        max_think_tokens=60,
    )
    assert r_item_0 == pytest.approx(1.0)

    # Legacy non-dynamic json_schema_strict keeps 90 fallback while dynamic mode uses Tier 0 ("never").
    schema_item = {"task": "json_schema_strict", "schema": {"type": "object", "properties": {"id": {"type": "integer"}}}}
    pen_90 = R.reward_think_budget(trace_200.replace("<answer>42</answer>", '<answer>{"id": 1}</answer>'), max_think_tokens=90)
    assert R.composite_reward(
        schema_item,
        trace_200.replace("<answer>42</answer>", '<answer>{"id": 1}</answer>'),
        stopped=True,
        format_weight=0.0,
    ) == pytest.approx(1.0 + pen_90)
    assert R.composite_reward(
        schema_item,
        '<think>ok</think><answer>{"id": 1}</answer><end>',
        stopped=True,
        format_weight=0.0,
        think_mode="auto",
    ) == pytest.approx(0.88)


def test_v35_reward_cruxeval_trace_structural_matching() -> None:
    assert R.DEFAULT_TASK_THINK_MODE["cruxeval_trace"] == "concise"
    assert R.infer_item_task({"task": "cruxeval_trace", "expected_output": "4"}) == "cruxeval_trace"
    assert R.infer_item_task({"code": "def f(x): return x", "expected_output": "4"}) == "cruxeval_trace"

    # Python vs JS booleans & None/null
    assert R.reward_cruxeval_trace("<answer>true</answer><end>", {"expected_output": "True"}) == pytest.approx(1.0)
    assert R.reward_cruxeval_trace("<answer>False</answer><end>", {"expected_output": "false"}) == pytest.approx(1.0)
    assert R.reward_cruxeval_trace("<answer>null</answer><end>", {"expected_output": "None"}) == pytest.approx(1.0)
    # Strict bool vs int distinction
    assert R.reward_cruxeval_trace("<answer>1</answer><end>", {"expected_output": "True"}) == pytest.approx(0.0)
    assert R.reward_cruxeval_trace("<answer>0</answer><end>", {"expected_output": "false"}) == pytest.approx(0.0)

    # Dicts, lists, floats, strings, fences, <think> stripping, and leading labels
    assert R.reward_cruxeval_trace(
        "<think>Trace each key carefully.</think>\n```json\nOutput: {\"b\": [1, 2], \"a\": true}\n```<end>",
        {"expected_output": "{'a': True, 'b': [1, 2]}"},
    ) == pytest.approx(1.0)
    assert R.reward_cruxeval_trace(
        "Result: 'hello world'",
        {"expected_output": '"hello world"'},
    ) == pytest.approx(1.0)
    assert R.reward_cruxeval_trace(
        "Answer: [3, 4.0, null]",
        {"expected_output": [3, 4, None]},
    ) == pytest.approx(1.0)
    assert R.reward_cruxeval_trace("```python\n[1, 2, 3]\n```", {"expected_output": "[1, 2, 4]"}) == pytest.approx(0.0)
    assert R.reward_cruxeval_trace("undefined", {"expected_output": "Output: undefined"}) == pytest.approx(1.0)
    assert R.reward_cruxeval_trace("42", {}) == pytest.approx(0.0)


def test_v35_micro_swe_patch_and_multi_if_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    assert R.DEFAULT_TASK_THINK_MODE["micro_swe_patch"] == "concise"
    assert R.DEFAULT_TASK_THINK_MODE["multi_if"] == "adaptive"
    assert R.infer_item_task({"task": "micro_swe_patch"}) == "micro_swe_patch"
    assert R.infer_item_task({"task": "multi_if"}) == "multi_if"

    calls: list[tuple[str, str]] = []

    def fake_py(text: str, test_code: str, **kwargs) -> float:  # noqa: ARG001
        calls.append(("python", test_code))
        return 1.0

    def fake_js(text: str, tests: str, **kwargs) -> float:  # noqa: ARG001
        calls.append(("js", tests))
        return 1.0

    monkeypatch.setattr(R, "reward_python_exec", fake_py)
    monkeypatch.setattr(R, "reward_js_unit_test", fake_js)

    py_item = {"task": "micro_swe_patch", "lang": "python", "test_code": "assert add(1, 2) == 3"}
    js_item = {"task": "micro_swe_patch", "lang": "javascript", "tests": "assert.strictEqual(add(1, 2), 3);"}
    assert R.composite_reward(py_item, "def add(a, b): return a + b", stopped=True, format_weight=0.0) == pytest.approx(1.0)
    assert R.composite_reward(js_item, "function add(a, b) { return a + b; }", stopped=True, format_weight=0.0) == pytest.approx(1.0)
    assert calls == [
        ("python", "assert add(1, 2) == 3"),
        ("js", "assert.strictEqual(add(1, 2), 3);"),
    ]

    mif_item = {"task": "multi_if", "constraints": [{"type": "no_digits"}, {"type": "lowercase_only"}]}
    assert R.composite_reward(mif_item, "<answer>clean reply</answer><end>", stopped=True, format_weight=0.0) == pytest.approx(1.0)
    assert R.composite_reward(mif_item, "<answer>bad 123</answer><end>", stopped=True, format_weight=0.0) == pytest.approx(0.25)


def test_v35_prior_alert_store_formatting_and_escalation(tmp_path: Path) -> None:
    store = PriorAlertStore()
    a_old = PriorAlert(
        ts="2026-11-01T00:00:00Z",
        app="HelperApp",
        verdict="warn",
        category="undisclosed_telemetry",
        evidence_status="present_on_disk_unconfirmed",
        summary="Stale alert outside 30-day window.",
        rule_id="R1",
    )
    a1 = PriorAlert(
        ts="2026-12-20T10:00:00Z",
        app="HelperApp",
        verdict="warn",
        category="undisclosed_telemetry",
        evidence_status="present_on_disk_unconfirmed",
        summary="Observed new beacon\non disk.",
        rule_id="R2",
    )
    a2 = PriorAlert(
        ts="2026-12-28T12:00:00Z",
        app="HelperApp",
        verdict="warn",
        category="browser_fingerprint_beacon",
        evidence_status="present_on_disk_unconfirmed",
        summary="Canvas readback added in update.",
    )
    a_other = PriorAlert(
        ts="2026-12-29T09:00:00Z",
        app="OtherTool",
        verdict="warn",
        category="unsafe_command",
        evidence_status="present_on_disk_unconfirmed",
        summary="Separate app warning.",
    )
    for alert in (a_old, a1, a2, a_other):
        store.add(alert)

    dst = tmp_path / "prior_alerts.json"
    store.save(dst)
    loaded = PriorAlertStore.load(dst)
    assert len(loaded) == 4

    ref_now = datetime(2026, 12, 31, 8, 0, tzinfo=UTC)
    recent_helper = loaded.recent(app="helperapp", max_items=5, window_days=30, now=ref_now)
    assert recent_helper == [a2, a1]
    assert len(loaded.recent(max_items=2, window_days=30, now=ref_now)) == 2

    assert format_prior_alerts_block([]) == ""
    block = format_prior_alerts_block(recent_helper, max_items=1)
    assert block.startswith("<prior_alerts>\n")
    assert block.endswith("\n</prior_alerts>")
    assert "Canvas readback added in update." in block
    assert "Observed new beacon" not in block

    block_all = format_prior_alerts_block(recent_helper, max_items=5)
    assert "rule_id=R2" in block_all
    assert "Observed new beacon on disk." in block_all  # newlines flattened

    # Multi-day progressive escalation: 2+ prior warn/unconfirmed for same app -> escalate warn to block
    esc = assess_progressive_escalation("warn", recent_helper)
    assert esc["kill_chain_correlated"] is True
    assert esc["recommended_verdict"] == "block"
    assert esc["escalate"] is True
    assert esc["correlated_apps"] == ["HelperApp"]
    assert esc["prior_warn_count"] == 2
    assert esc["prior_unconfirmed_count"] == 2

    # Already block stays kill_chain_correlated=True with escalate=False
    esc_blk = assess_progressive_escalation("block", recent_helper)
    assert esc_blk["kill_chain_correlated"] is True
    assert esc_blk["recommended_verdict"] == "block"
    assert esc_blk["escalate"] is False

    # Different apps (1 hit each) and clean current verdict do not escalate
    esc_diff = assess_progressive_escalation("warn", [a1, a_other])
    assert esc_diff["kill_chain_correlated"] is False
    assert esc_diff["recommended_verdict"] == "warn"
    assert esc_diff["escalate"] is False

    esc_clean = assess_progressive_escalation("clean", recent_helper)
    assert esc_clean["kill_chain_correlated"] is False
    assert esc_clean["recommended_verdict"] == "clean"


def test_v35_ostrom_export_profiles() -> None:
    assert set(OSTROM_EXPORT_PROFILES.keys()) == {"desktop_q8", "edge_q4"}
    desktop = OSTROM_EXPORT_PROFILES["desktop_q8"]
    edge = OSTROM_EXPORT_PROFILES["edge_q4"]
    assert isinstance(desktop, ExportProfile)
    assert isinstance(edge, ExportProfile)

    assert desktop.quant == "Q8_0"
    assert desktop.target_mb == pytest.approx(410.0)
    assert desktop.backends == ("mlx", "gguf", "pytorch_cuda")
    assert desktop.keep_f16_modules == ("mhc", "attn_res", "forget_proj", "norm")
    assert desktop.persona_probe_file == "ostrom_persona_probes.json"
    assert desktop.default_for == "desktop_and_benchmarks"
    assert desktop.expected_eval_drop_pts == pytest.approx(0.0)

    assert edge.quant == "Q4_G32_P8"
    assert edge.target_mb == pytest.approx(225.0)
    assert edge.backends == ("webgpu", "mobile_edge")
    assert edge.keep_f16_modules == ("mhc", "attn_res", "forget_proj", "norm")
    assert edge.persona_probe_file == "ostrom_persona_probes.json"
    assert edge.default_for == "browser_and_mobile"
    assert edge.expected_eval_drop_pts == pytest.approx(2.0)
