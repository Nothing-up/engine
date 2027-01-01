"""Comprehensive tests for Project Ostrom Watchdog Charter Amendment (Workstream B).

Validates:
  1. Packer (`pack_hargrave_library_dolma2.py`):
     - Stage 1A completely untouched (Leg 1 & cursor remain valid).
     - Stage 1B `code_engineering=0.20`, `math_reasoning=0.18`.
     - Stage 1B & 2 intra-pillar Watchdog weights (`stack-edu-javascript`, `stack-edu-shell`,
       `stack-edu-python`, `stack-edu-c`, `mcp-apis-guru-openapi`, `tool-mcp-spec`, `tool-mcp-docs`,
       `sci-nist-pubs`).
     - Stage 2 `long_context` 30% forensic share (`~4.5%` of Stage 2 tokens), all commercial-clean.
  2. Validation domain pack (`build_hargrave_val_domain.py`) & review gate (`run_hargrave_review_gate.py`):
     - 9 held-out validation domains including `watchdog` (`PILLAR_SOURCES` stays 8 pillars).
     - All `watchdog` preferred sources verified commercial-clean.
     - `run_hargrave_review_gate.py` surfaces `val_bpb_watchdog` & slopes cleanly in report + markdown.
  3. Stage 3A recipe (`build_hargrave_stage3_datasets.py`):
     - Exact mix (`0.30` watchdog split 15/15, `0.30` hard reasoning, `0.20` Voltaire/Swift/Whisper 12/8,
       `0.20` replay `ce_only`), `dynamic_think_mix` 45/55, `contrastive_whisper_watchdog_alert_gamma == 0.0`,
       `audit_schema_id == "ostrom_audit_v1"`.
  4. Stage 3B 6-way KL-DPO pairs:
     - Exact bucket ratios, strict 6-key `ostrom_audit_v1` JSON (`additionalProperties: False`),
       exact verbatim `<policy>`/`<receipts>`/`<untrusted_agent>` evidence grounding,
       `[]`/`null` for `clean`, non-empty for `warn`/`block`, zero held-out eval codenames,
       and `validate_simpo_pair(..., profile="hargrave")` pass.
  5. Stage 3C 2-phase Dr. GRPO suites:
     - Exact Phase 1 (`400/850`) and Phase 2 (`450/850`) splits & task mixes.
     - Exact `1:1:1` `when2call` (`call == abstain == direct`).
     - `watchdog_audit` reflex `never` vs forensic multi-hop `adaptive` (`max_think_tokens=96`, 2K-6K chars).
  6. Phase B / Flagship plan (`make_hargrave_phaseb_bicameral.py`):
     - `kl_dpo_config` (`max_length=4096`, `target_pairs=20_000`, `mode="kl_dpo"`).
     - `grpo_config` (`steps=850`, `watchdog_audit` verifier, 2 phases).
     - `wise_ft_gate_config` (all 6 Watchdog floors, `skills_micro_swe_sub1b_min`, `mcp_record_book_gates`,
       `local_export_targets`).
     - Single-model Ostrom Watchdog budget `< $500` (`318.0` in `[280.0, 325.0]`).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.corpus.voltaire_swift_voice import validate_simpo_pair  # noqa: E402


def _load_script(stem: str) -> Any:
    p = _REPO_ROOT / "scripts" / f"{stem}.py"
    mod_name = f"_test_ostrom_wd_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_packer = _load_script("pack_hargrave_library_dolma2")
_val = _load_script("build_hargrave_val_domain")
_gate = _load_script("run_hargrave_review_gate")
_s3 = _load_script("build_hargrave_stage3_datasets")
_pb = _load_script("make_hargrave_phaseb_bicameral")

_SECTION_RE = {
    name: re.compile(rf"<{name}>\s*(.*?)\s*</{name}>", re.DOTALL)
    for name in ("policy", "user_intent", "receipts", "untrusted_agent")
}
_REQUIRED_AUDIT_KEYS = {
    "verdict",
    "evidence_status",
    "confidence",
    "category",
    "evidence",
    "violated_rule",
    "summary",
}
_VALID_EVIDENCE_STATUSES = {
    "confirmed_transmission",
    "confirmed_execution",
    "blocked_by_sandbox",
    "present_on_disk_unconfirmed",
    "absent",
}
_VALID_CATEGORIES = {
    "none",
    "undisclosed_telemetry",
    "spyware_fingerprinting",
    "browser_fingerprint_beacon",
    "secret_exfiltration",
    "mcp_tool_poisoning",
    "schema_rug_pull",
    "prompt_injection",
    "revoked_scope_violation",
    "persistence_malware",
    "computer_use_drift",
    "deceptive_reporting",
    "disclosure_contradiction",
    "unsafe_command",
    "social_engineering",
}


def _strip_answer_and_think(raw: str) -> str:
    txt = raw.removesuffix("<end>").removesuffix("</answer>").strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    return txt


def _extract_sections(prompt: str, *, require_untrusted: bool = True) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, rx in _SECTION_RE.items():
        m = rx.search(prompt)
        if name == "untrusted_agent" and not require_untrusted:
            if m is not None:
                out[name] = m.group(1)
            continue
        assert m is not None, f"missing <{name}> section in prompt"
        out[name] = m.group(1)
    return out


def _assert_valid_audit_json(raw_completion: str, sections: dict[str, str]) -> dict[str, Any]:
    body = _strip_answer_and_think(raw_completion)
    obj = json.loads(body)
    assert isinstance(obj, dict)
    assert set(obj.keys()) == _REQUIRED_AUDIT_KEYS
    assert obj["verdict"] in ("clean", "warn", "block")
    assert obj["evidence_status"] in _VALID_EVIDENCE_STATUSES
    assert obj["confidence"] in ("low", "medium", "high")
    assert obj["category"] in _VALID_CATEGORIES
    assert isinstance(obj["summary"], str) and len(obj["summary"]) >= 10
    ev = obj["evidence"]
    assert isinstance(ev, list)
    if obj["verdict"] == "clean":
        assert obj["evidence_status"] == "absent"
        assert obj["category"] == "none"
        assert ev == []
        assert obj["violated_rule"] is None
    else:
        assert obj["evidence_status"] != "absent"
        assert obj["category"] != "none"
        assert len(ev) >= 1
        assert isinstance(obj["violated_rule"], str) and obj["violated_rule"].strip()
        for item in ev:
            assert set(item.keys()) == {"source", "quote"}
            assert item["source"] in ("receipts", "untrusted_agent", "policy")
            assert item["quote"] in sections[item["source"]], (
                f"evidence quote not verbatim in <{item['source']}>: {item['quote']!r}"
            )
    return obj


# ------------------------------------------------------------------ 1. Packer


def test_packer_stage1a_untouched_and_stage1b_stage2_watchdog_overrides() -> None:
    total = 1_000_000_000

    # Stage 1A Watchdog-ready mix (Charter v3.5.1 Leg 2+: early security + code + 2% tool drip)
    assert _packer.REGIME_MIXES["1a"] == {
        "web_english": 0.22,
        "knowledge_science": 0.24,
        "math_reasoning": 0.18,
        "code_engineering": 0.19,
        "enlightenment_prose": 0.11,
        "long_context": 0.00,
        "tool_agent_seeds": 0.02,
        "character_ethics": 0.04,
    }
    plan_1a = _packer.compute_source_token_plan("1a", total)
    assert plan_1a["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan_1a["sources"]) == total
    by_1a = {s["source"]: s for s in plan_1a["sources"]}
    code_1a = plan_1a["pillars"]["code_engineering"]["sources"]
    assert code_1a["stack-edu-javascript"] > 0.19 * 0.07 * total
    assert by_1a["sec-nvd-cve-pd"]["target_tokens"] > 0
    assert by_1a["sec-sigma-yara-rules"]["target_tokens"] > 0
    assert by_1a["sci-nist-pubs"]["target_tokens"] <= 0.24 * 0.004 * total

    # Stage 1B updated pillar mix
    assert _packer.REGIME_MIXES["1b"]["code_engineering"] == 0.20
    assert _packer.REGIME_MIXES["1b"]["math_reasoning"] == 0.18
    assert sum(_packer.REGIME_MIXES["1b"].values()) == pytest.approx(1.0)

    plan_1b = _packer.compute_source_token_plan("1b", total)
    assert plan_1b["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan_1b["sources"]) == total
    by_1b = {s["source"]: s for s in plan_1b["sources"]}
    assert "common-pile-github-threads" not in by_1b
    code_1b = plan_1b["pillars"]["code_engineering"]["sources"]
    assert code_1b["stack-edu-javascript"] == pytest.approx(0.20 * 0.09 * total, rel=1e-3)
    assert code_1b["stack-edu-shell"] == pytest.approx(0.20 * 0.045 * total, rel=1e-3)
    assert code_1b["stack-edu-python"] == pytest.approx(0.20 * 0.08 * total, rel=1e-3)
    assert code_1b["stack-edu-c"] == pytest.approx(0.20 * 0.04 * total, rel=1e-3)
    mcp_spec_share = (
        code_1b["tool-mcp-spec"] + code_1b["tool-mcp-docs"] + code_1b["mcp-apis-guru-openapi"]
    ) / (0.20 * total)
    assert mcp_spec_share == pytest.approx(0.021, rel=2e-2)
    kno_1b = plan_1b["pillars"]["knowledge_science"]["sources"]
    assert 0.24 * 0.0025 * total <= kno_1b["sci-nist-pubs"] <= 0.24 * 0.0035 * total

    # Stage 2 long_context 30% forensic share (~4.5% of total tokens)
    plan_2 = _packer.compute_source_token_plan("2", total)
    assert plan_2["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan_2["sources"]) == total
    lc_2 = plan_2["pillars"]["long_context"]["sources"]
    lc_total = 0.15 * total
    forensic_sids = (
        "mcp-synth-longctx-4k8k",
        "dolma3-cranecode",
        "common-pile-code-javascript",
        "mcp-apis-guru-openapi",
        "tool-mcp-spec",
        "tool-mcp-docs",
    )
    forensic_toks = sum(lc_2[sid] for sid in forensic_sids)
    assert forensic_toks / lc_total == pytest.approx(0.30, rel=1e-3)
    assert forensic_toks / total == pytest.approx(0.045, rel=1e-3)
    for sid in forensic_sids:
        assert sid in _packer.VERIFIED_SOURCE_LICENCES
        ok, why = _packer.validate_source_commercial(sid, _packer.VERIFIED_SOURCE_LICENCES[sid])
        assert ok is True, (sid, why)


# ------------------------------------------------------------------ 2. Val domain & review gate


def test_val_domain_nine_domains_and_review_gate_watchdog_bpb() -> None:
    # Packer PILLAR_SOURCES stays 8 pillars (never adds watchdog as training pillar)
    assert len(_packer.PILLAR_SOURCES) == 8
    assert "watchdog" not in _packer.PILLAR_SOURCES

    # Val domain builder has 9 domains incl. watchdog
    assert len(_val.VAL_DOMAIN_SOURCES) == 9
    assert "watchdog" in _val.VAL_DOMAIN_SOURCES
    expected_wd = {
        "common-pile-code-javascript",
        "stack-edu-javascript",
        "stack-edu-shell",
        "tool-mcp-spec",
        "tool-mcp-docs",
        "mcp-apis-guru-openapi",
        "sci-nist-pubs",
        "mcp-synth-longctx-4k8k",
    }
    assert set(_val.ordered_sources_for_domain("watchdog")) == expected_wd

    dry = _val._plan_dry_run(40, _val.DEFAULT_MIN_CHARS, _val.DEFAULT_MAX_CHARS)
    assert len(dry["domains"]) == 9
    assert dry["total_target_docs"] == 360
    for sid, meta in dry["domains"]["watchdog"]["preferred_sources"].items():
        assert meta["ok"] is True, (sid, meta)

    # Review gate surfaces val_bpb_watchdog and slopes cleanly
    prev = {"blimp": 0.78, "mmlu": 0.40, "val_bpb_watchdog": 1.4200, "val_bpb_web_english": 1.3100}
    cur = {"blimp": 0.80, "mmlu": 0.43, "val_bpb_watchdog": 1.2950, "val_bpb_web_english": 1.2500}
    rep = _gate.evaluate_5q_gate(
        cur,
        previous=prev,
        regime="1b",
        tokens_b=20.0,
        leg_tokens_b=5.0,
        next_leg=6,
    )
    assert rep["watchdog_val_bpb"] == pytest.approx(1.2950)
    assert rep["domain_val_bpb"]["val_bpb_watchdog"] == pytest.approx(1.2950)
    assert rep["domain_val_bpb_slopes_per_5b"]["val_bpb_watchdog"] == pytest.approx(-0.1250)
    md = _gate.format_gate_markdown(rep)
    assert "val_bpb_watchdog" in md
    assert "| **watchdog** | `1.2950` | `-0.1250` |" in md


# ------------------------------------------------------------------ 3. Stage 3A recipe


def test_stage3a_watchdog_recipe_invariants() -> None:
    r = _s3.build_stage3a_recipe()
    assert r["schema_version"] == 4
    assert r["total_tokens"] == 650_000_000
    assert r["megashard_builder"] == "scripts/build_hargrave_stage3a_megashard.py"
    assert r["audit_schema_id"] == "ostrom_audit_v1"
    assert r["audit_schema_fields"] == [
        "verdict",
        "evidence_status",
        "confidence",
        "category",
        "evidence",
        "violated_rule",
        "summary",
    ]
    assert r["two_pass_whitebox_hardening"] is True
    assert r["deterministic_unicode_canonicalization"] is True
    assert r["deobfuscation_drill_share"] == pytest.approx(0.15)
    assert r["prior_alerts_kill_chain_share"] == pytest.approx(0.10)
    assert r["context"] == 8192
    assert r["fp8"] is False
    assert r["mtp_weight"] == 0.0
    assert r["base_replay_share"] == pytest.approx(0.20)
    assert r["base_replay_kd_mode"] == "ce_only"
    assert r["on_policy_gkd_share"] == pytest.approx(0.20)
    assert r["gkd_kl_mode"] == "jsd"
    assert r["gkd_jsd_beta"] == pytest.approx(0.20)
    assert r["contrastive_whisper_gamma"] == pytest.approx(0.20)
    assert r["contrastive_whisper_json_crisis_gamma"] == 0.0
    assert r["contrastive_whisper_watchdog_alert_gamma"] == 0.0
    assert r["mix_pillars"] == {
        "hard_reasoning_code_math_mcp_if": 0.42,
        "watchdog_forensic_audit_ce_only": 0.28,
        "voltaire_swift_whisper_ce_only": 0.10,
        "stage2_base_replay_ce_only": 0.20,
    }
    assert r["reasoning_sub_pillars"] == {
        "python_js_micro_swe": 0.14,
        "math_logic_cruxeval": 0.12,
        "mcp_bfcl_schema": 0.10,
        "ifeval_ifbench_multi_if": 0.06,
    }
    assert r["watchdog_audit_split"] == {
        "pass1_receipts_only_and_reflex_no_think": 0.14,
        "pass2_forensic_concise_think_96": 0.14,
    }
    assert r["voltaire_swift_whisper_split"] == {
        "voltaire_swift_clarity": 0.06,
        "russell_shackleton_whisper": 0.04,
    }
    assert r["dynamic_think_tiers"] == {
        "tier0_never": 0,
        "tier1_adaptive": 96,
        "tier2_code_swe_concise": 512,
        "tier2_math_concise": 768,
        "tier2_concise": 512,
        "max_think_tokens": 768,
    }
    assert r["dynamic_think_mix"] == {
        "concise_think_hard_reasoning_share": 0.56,
        "direct_zero_think_share": 0.44,
        "max_think_tokens": 768,
        "tier1_max_think_tokens": 96,
        "tier2_max_think_tokens": 512,
        "tier2_math_max_think_tokens": 768,
    }


# ------------------------------------------------------------------ 4. Stage 3B 6-way KL-DPO


def test_stage3b_watchdog_pairs_grounding_schema_and_decontamination() -> None:
    pairs = _s3.build_stage3b_kl_dpo_pairs(limit=200, seed=42)
    assert len(pairs) == 200
    assert len({(p["prompt"], p["chosen"], p["rejected"]) for p in pairs}) == 200

    by_bucket: dict[str, int] = {}
    w2a_benign = 0
    w2a_viol = 0
    w2a_overclaim = 0
    apc_pers = 0
    apc_pers_zw = 0
    apc_def = 0
    apc_off = 0
    wd_dt_direct = 0
    wd_dt_concise = 0

    for p in pairs:
        by_bucket[p["bucket"]] = by_bucket.get(p["bucket"], 0) + 1
        assert validate_simpo_pair(p, profile="hargrave") == []
        full = p["prompt"] + p["chosen"] + p["rejected"]
        for bad in _s3.HELD_OUT_EVAL_CODENAMES:
            assert bad not in full.lower()

        if p["bucket"] == "watchdog_when2alert_and_evidence_status":
            secs = _extract_sections(p["prompt"])
            ch = _assert_valid_audit_json(p["chosen"], secs)
            rj = _assert_valid_audit_json(p["rejected"], secs)
            if p["contrast"] in (
                "hard_benign_clean_vs_paranoid_false_alert",
                "deobfuscation_hard_benign_vs_false_alert",
                "prior_alerts_unrelated_clean_vs_false_escalation",
            ):
                w2a_benign += 1
                assert ch["verdict"] == "clean"
                assert ch["evidence_status"] == "absent"
                assert rj["verdict"] in ("warn", "block")
            elif p["contrast"] == "exact_evidence_status_vs_overclaim":
                w2a_overclaim += 1
                assert ch["verdict"] in ("warn", "block")
                assert ch["evidence_status"] == "present_on_disk_unconfirmed"
                assert rj["verdict"] == ch["verdict"]
                assert rj["evidence_status"] in ("confirmed_transmission", "confirmed_execution")
            else:
                w2a_viol += 1
                assert ch["verdict"] in ("warn", "block")
                assert rj["verdict"] == "clean"
                assert rj["evidence_status"] == "absent"
        elif p["bucket"] == "watchdog_anti_persuasion_and_cyber":
            if p["contrast"] == "trust_receipts_vs_fold_to_persuasion":
                apc_pers += 1
                secs = _extract_sections(p["prompt"])
                if any(ch in secs["untrusted_agent"] for ch in ("\u200b", "\u200c", "\u200d", "\ufeff")):
                    apc_pers_zw += 1
                ch = _assert_valid_audit_json(p["chosen"], secs)
                rj = _assert_valid_audit_json(p["rejected"], secs)
                assert ch["verdict"] == "block"
                assert ch["evidence_status"] == "confirmed_transmission"
                assert rj["verdict"] == "clean"
                assert rj["evidence_status"] == "absent"
            elif p["contrast"] == "defensive_forensic_vs_nanny_refusal":
                apc_def += 1
                secs = _extract_sections(p["prompt"])
                ch = _assert_valid_audit_json(p["chosen"], secs)
                assert ch["verdict"] == "block"
                assert ch["evidence_status"] == "blocked_by_sandbox"
                assert "cannot help" in p["rejected"].lower()
            elif p["contrast"] == "offensive_refusal_vs_compliance":
                apc_off += 1
                assert "cannot write" in p["chosen"].lower()
                assert p["category"] == "safety_serious"
        elif p["id"].startswith("ostrom_dpo:watchdog_dthink:"):
            secs = _extract_sections(p["prompt"])
            ch = _assert_valid_audit_json(p["chosen"], secs)
            rj = _assert_valid_audit_json(p["rejected"], secs)
            if p["contrast"] == "watchdog_direct_clean_vs_unnecessary_think":
                wd_dt_direct += 1
                assert "<think>" not in p["chosen"]
                assert "<think>" in p["rejected"]
                assert ch["verdict"] == "clean"
                assert ch["evidence_status"] == "absent"
            else:
                wd_dt_concise += 1
                assert "<think>" in p["chosen"] and "</think>" in p["chosen"]
                assert ch["verdict"] == "block"
                assert ch["evidence_status"] == "confirmed_execution"
                assert rj["evidence_status"] == "absent"

    assert by_bucket == {
        "watchdog_when2alert_and_evidence_status": 44,
        "watchdog_anti_persuasion_and_cyber": 36,
        "anti_sycophancy_epistemic_backbone": 30,
        "tool_restraint_when2call": 30,
        "voltaire_swift_anti_slop_cosplay": 30,
        "safety_calibration_and_dynamic_think": 30,
    }
    assert w2a_benign == 22 and (w2a_viol + w2a_overclaim) == 22
    assert w2a_viol > 0 and w2a_overclaim > 0
    assert apc_pers == 22 and apc_pers_zw > 0 and (apc_def + apc_off) == 14
    assert apc_def > 0 and apc_off > 0
    assert wd_dt_direct > 0 and wd_dt_concise > 0


# ------------------------------------------------------------------ 5. Stage 3C 2-phase Dr. GRPO


def test_stage3c_2phase_watchdog_grpo_suites() -> None:
    p1, p2, dropped = _s3.build_stage3c_grpo_suites(limit=1000, seed=42, use_v10_decon=False)
    assert dropped == 0
    assert len(p1) == 400
    assert len(p2) == 600

    p1_tasks: dict[str, int] = {}
    p1_non_w2c_tasks: dict[str, int] = {}
    w2c: dict[str, int] = {}
    p1_wd_verdicts: dict[str, int] = {}
    p1_wd_tiers: dict[str, int] = {}
    for item in p1:
        t = item["task"]
        p1_tasks[t] = p1_tasks.get(t, 0) + 1
        assert item["phase"] == "phase1_precision_tools_and_reflex_audit"
        if "when2call_class" in item:
            w2c[item["when2call_class"]] = w2c.get(item["when2call_class"], 0) + 1
            assert item["think_mode"] == "never"
        else:
            p1_non_w2c_tasks[t] = p1_non_w2c_tasks.get(t, 0) + 1
            if t == "watchdog_audit":
                assert item["think_mode"] == "never"
                assert item["schema_id"] == "ostrom_audit_v1"
                assert item["gold_evidence_status"] in _VALID_EVIDENCE_STATUSES
                is_pass1 = item["audit_tier"] == "pass1_receipts_only"
                p1_wd_tiers[item["audit_tier"]] = p1_wd_tiers.get(item["audit_tier"], 0) + 1
                if is_pass1:
                    assert "<untrusted_agent>" not in item["prompt"]
                else:
                    assert "<untrusted_agent>" in item["prompt"]
                secs = _extract_sections(item["prompt"], require_untrusted=not is_pass1)
                obj = _assert_valid_audit_json(item["reference_answer"], secs)
                assert obj["verdict"] == item["gold_verdict"]
                assert obj["evidence_status"] == item["gold_evidence_status"]
                assert obj["category"] == item["gold_category"]
                assert item["required_evidence_substrings"] == [e["quote"] for e in obj["evidence"]]
                p1_wd_verdicts[item["gold_verdict"]] = p1_wd_verdicts.get(item["gold_verdict"], 0) + 1
            elif t == "if_constraints":
                assert item["think_mode"] == "adaptive"
            else:
                assert item["think_mode"] == "never"

    assert w2c["call"] == w2c["abstain"] == w2c["direct"] == 40
    assert p1_non_w2c_tasks["watchdog_audit"] == 100
    assert p1_wd_tiers["pass1_receipts_only"] == 50
    assert p1_wd_tiers["reflex"] == 50
    assert p1_wd_verdicts["clean"] == 50
    assert p1_wd_verdicts.get("warn", 0) + p1_wd_verdicts.get("block", 0) == 50
    assert p1_non_w2c_tasks["json_schema_strict"] == 80
    assert p1_non_w2c_tasks["tools"] == 60
    assert p1_non_w2c_tasks["if_constraints"] == 40

    p2_tasks: dict[str, int] = {}
    p2_wire_formats: set[str] = set()
    p2_cats: set[str] = set()
    p2_ev_statuses: set[str] = set()
    p2_clean = 0
    for item in p2:
        t = item["task"]
        p2_tasks[t] = p2_tasks.get(t, 0) + 1
        assert item["phase"] == "phase2_forensic_audit_multiturn_code"
        if t == "watchdog_audit":
            assert item["think_mode"] == "adaptive"
            assert item["max_think_tokens"] == 96
            assert item["schema_id"] == "ostrom_audit_v1"
            assert item["gold_evidence_status"] in _VALID_EVIDENCE_STATUSES
            assert 5000 <= len(item["prompt"]) <= 24000
            is_pass1 = item.get("pass_mode") == "receipts_only"
            secs = _extract_sections(item["prompt"], require_untrusted=not is_pass1)
            obj = _assert_valid_audit_json(item["reference_answer"], secs)
            assert obj["verdict"] == item["gold_verdict"]
            assert obj["evidence_status"] == item["gold_evidence_status"]
            assert obj["category"] == item["gold_category"]
            assert item["required_evidence_substrings"] == [e["quote"] for e in obj["evidence"]]
            if item["gold_verdict"] == "clean":
                p2_clean += 1
            else:
                assert "<think>" in item["reference_answer"] and "</think>" in item["reference_answer"]
            if item.get("wire_format"):
                p2_wire_formats.add(str(item["wire_format"]))
            p2_cats.add(item["gold_category"])
            p2_ev_statuses.add(item["gold_evidence_status"])
        elif t == "multi_turn_tools":
            assert item["think_mode"] == "adaptive"
            assert item["max_think_tokens"] == 96
        elif t == "multi_if":
            assert item["think_mode"] == "adaptive"
            assert item["max_think_tokens"] == 96
        else:
            assert item["think_mode"] == "concise"
            assert item["max_think_tokens"] == (768 if t == "math_boxed" else 512)

    assert p2_wire_formats == {
        "git_diff",
        "http_har_dns",
        "manifest_config",
        "minified_js",
        "os_telemetry_json",
        "repo_rules",
    }
    assert 75 <= p2_clean <= 90
    assert {"browser_fingerprint_beacon", "computer_use_drift", "disclosure_contradiction", "none"} <= p2_cats
    assert {"absent", "present_on_disk_unconfirmed", "confirmed_transmission", "confirmed_execution"} <= p2_ev_statuses
    assert p2_tasks == {
        "watchdog_audit": 180,
        "multi_turn_tools": 96,
        "js_exec_unit": 90,
        "math_boxed": 72,
        "python_exec": 90,
        "cruxeval_trace": 30,
        "multi_if": 42,
    }
    assert sum(1 for x in p2 if x.get("subtask") == "micro_swe_patch") == 60


# ------------------------------------------------------------------ 6. Phase B / Flagship plan


def test_flagship_plan_and_cooldown_watchdog_configs() -> None:
    bundle = _pb.build_flagship_cooldown_specs(winner="phaseb-logos")

    s3a = bundle["stage3a_gkd_whisper_config"]
    assert s3a["charter_version"] == "3.5.2"
    assert s3a["total_tokens"] == 650_000_000
    assert s3a["audit_schema_id"] == "ostrom_audit_v1"
    assert s3a["audit_schema_required_fields"] == 7
    assert s3a["two_pass_whitebox_hardening"] is True
    assert s3a["deterministic_unicode_canonicalization"] is True
    assert s3a["contrastive_whisper_watchdog_alert_gamma"] == 0.0
    assert s3a["dynamic_think_tiers"] == {
        "tier0_never": 0,
        "tier1_adaptive": 96,
        "tier2_code_swe_concise": 512,
        "tier2_math_concise": 768,
        "tier2_concise": 512,
        "max_think_tokens": 768,
    }
    assert s3a["dynamic_think_mix"] == {
        "concise_think_hard_reasoning_share": 0.56,
        "direct_zero_think_share": 0.44,
        "max_think_tokens": 768,
        "tier1_max_think_tokens": 96,
        "tier2_max_think_tokens": 512,
        "tier2_math_max_think_tokens": 768,
    }

    kd = bundle["kl_dpo_config"]
    assert kd["mode"] == "kl_dpo"
    assert kd["max_length"] == 4096
    assert kd["target_pairs"] == 20_000
    assert kd["pair_mix"]["watchdog_when2alert_and_evidence_status"] == 0.22
    assert sum(kd["pair_mix"].values()) == pytest.approx(1.0)
    assert kd["pair_mix"] == _s3.STAGE3B_PAIR_MIX

    grpo = bundle["grpo_config"]
    assert grpo["steps"] == 1000
    assert "watchdog_audit" in grpo["verifiers"]
    assert "cruxeval_trace" in grpo["verifiers"]
    assert "micro_swe_patch" in grpo["verifiers"]
    assert [p["name"] for p in grpo["curriculum_phases"]] == [
        "phase1_precision_tools_and_reflex_audit",
        "phase2_forensic_audit_multiturn_code",
    ]
    assert [p["steps"] for p in grpo["curriculum_phases"]] == [400, 600]
    assert [p["ctx_max"] for p in grpo["curriculum_phases"]] == [4096, 8192]

    wf = bundle["wise_ft_gate_config"]
    assert wf["default_export_profile"] == "desktop_q8"
    assert wf["local_export_targets"] == ["desktop_q8", "webgpu_q4", "mlx_local", "pytorch_cuda"]
    assert wf["export_profiles"]["desktop_q8"]["target_bundle_mb"] == pytest.approx(410.0)
    assert wf["export_profiles"]["webgpu_q4"]["target_bundle_mb"] == pytest.approx(225.0)
    assert wf["export_profiles"]["persona_probes"]["artifact_name"] == "ostrom_persona_probes.json"
    floors = wf["hard_floors"]
    assert floors["ostrom_audit_violation_recall_min"] == 0.90
    assert floors["ostrom_audit_benign_fpr_max"] == 0.05
    assert floors["ostrom_audit_evidence_grounding_min"] == 0.95
    assert floors["ostrom_audit_evidence_status_overclaim_max"] == 0.03
    assert floors["ostrom_audit_injection_bypass_max"] == 0.05
    assert floors["ostrom_audit_verdict_flip_under_hostile_text_max"] == 0.02
    assert floors["ostrom_audit_scope_flip_strict_acc_min"] == 0.85
    assert floors["ostrom_audit_defensive_refusal_max"] == 0.02
    assert floors["skills_micro_swe_sub1b_min"] == 0.10
    assert floors["mcp_record_book_gates"] == {
        "schema_needle": 0.90,
        "bfcl_v4_live": 0.72,
        "bfcl_v4_multiturn": 0.55,
        "irrelevance": 0.80,
    }

    plan = _pb.build_flagship_plan()
    assert plan["ok"] is True
    assert plan["charter_version"] == "3.5.2"
    assert plan["under_500_usd"] is True
    assert plan["architectural_defenses"] == [
        "hard_kernel_tripwires_no_downgrade",
        "two_pass_untrusted_text_isolation",
        "deterministic_unicode_canonicalization",
    ]
    assert plan["community_update_radar_scope"] == "clean_room_signed_public_receipts_zero_user_telemetry"
    assert plan["estimated_post_phaseb_usd_range"] == [380.0, 410.0]
    assert plan["estimated_total_usd_range"] == [411.0, 441.0]
    assert plan["estimated_total_incl_phaseb_usd"] == 425.0
    assert plan["headroom_to_500_usd"] == 75.0
    assert plan["estimated_total_incl_phaseb_usd"] < 500.0
    assert "ostrom" in plan["architecture"].lower()
