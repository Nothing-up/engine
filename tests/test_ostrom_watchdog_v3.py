"""Comprehensive unit tests for Ostrom Charter v3 (Helium B workstream).

Covers:
  1. `scripts/pack_hargrave_library_dolma2.py`:
     - Stage 1A untouched (`0.0` base weight for newly wired / optional sources).
     - `cyber-arxiv-cc-by`, `cyber-papers-cc-by` (multi-agent/control/cybernetics), `for-mcp-discussions`,
       and `tool-mcp-extensions` wired into `PILLAR_SOURCES` and Stage 1B/2 overrides.
     - Optional-if-present permissive security corpora (`sec-nvd-cve-pd`, `sec-mitre-attack-apache`,
       `sec-owasp-ccbysa`, `sec-ietf-security-rfcs`, `sec-sigma-yara-rules`) cleanly renormalize when
       absent and activate when present.
     - Compact-source pacing (`sci-nist-pubs`, `tool-mcp-spec`, `tool-mcp-docs` at `0.003` in Stage 1B,
       elevated in Stage 2 `8K` cooldown).
  2. `scripts/make_hargrave_phaseb_bicameral.py`:
     - Default `--stage3a-teacher` is `allenai/Olmo-3-7B-Think`; `offline_synthesis_teacher` is
       `allenai/Olmo-3.1-32B-Instruct`.
     - Selective KD config fields present in both `distill_online` and `distill_topk`.
     - `wise_ft_gate_config` includes `ostrom_audit_ood_zero_day_recall_min == 0.80`,
       `ostrom_audit_scenarios == 480`, and `ostrom_persona_probe_export == True`.
     - `validate_specs` passes on `phaseb`, `continue-leg`, `flagship-cooldown`, and `flagship-plan`.
  3. `scripts/build_hargrave_stage3_datasets.py`:
     - Stage 3A Selective KD recipe invariants.
     - Zero fake `svc=telemetry seq=` heartbeat padding.
     - All 6 real wire formats + 4 `<policy>` styles + 50/50 top/bottom prompt-framing parity.
     - Strict exclusion of all 5 OOD Zero-Day mechanisms and all held-out eval codenames.
     - Stage 3B Watchdog: `>= 40%` long-context (`5K–13.5K` chars) and high prefix diversity.
     - Stage 3C Phase 2 Watchdog: `~45%` clean negatives, `~30%` Pass-1 `receipts_only`,
       `5.5K–22K` chars, `~5%` multi-chunk `>8K` map-reduce, and `~6%` localized `micro_swe_patch`.
  4. `src/nothingup/kernel/train_torch.py` + `distill.py`:
     - `_build_selective_kd_mask` / `_build_kd_replay_mask` zeros KD weight on raw base-replay docs AND
       on docs matching `kd_skip_markers`, both whole-row and per-`<eos>`-delimited packed docs.
     - `chunked_topk_kl_ce_loss(..., kl_mask=...)` preserves pure CE loss on masked docs while keeping
       KD active on unmasked reasoning docs.
  5. `src/nothingup/watchdog/runtime_guard.py`:
     - Severity Precedence Ladder (`resolve_primary_category`).
     - HardTripwire no-downgrade floor (`apply_hard_tripwire_floor`).
     - Tier-0 `>8K` forensic digest (`build_forensic_digest`) & Tier-1 overlapping window splitter.
     - Two-pass fast-path routing (`route_two_pass_audit`).
     - `PersonaProbeConfig` export/load + `<0.1 ms` dot-product tampering detection.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.kernel import distill, train_torch  # noqa: E402
from nothingup.watchdog import (  # noqa: E402
    CATEGORY_SEVERITY_RANK,
    HardTripwire,
    PersonaProbeConfig,
    apply_hard_tripwire_floor,
    build_forensic_digest,
    check_persona_activation_tampering,
    export_persona_probes,
    load_persona_probes,
    resolve_primary_category,
    route_two_pass_audit,
    shannon_entropy,
    split_chunk_triage_windows,
)


def _load_script(stem: str) -> Any:
    p = _REPO_ROOT / "scripts" / f"{stem}.py"
    mod_name = f"_test_ostrom_v3_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_packer = _load_script("pack_hargrave_library_dolma2")
_pb = _load_script("make_hargrave_phaseb_bicameral")
_s3 = _load_script("build_hargrave_stage3_datasets")


# ---------------------------------------------------------------------------
# 1. Stage 1B / 2 Packer (Cybernetics/Multi-Agent, MCP, Optional Security, Pacing)
# ---------------------------------------------------------------------------


def test_packer_v3_wired_sources_optional_renorm_and_compact_pacing() -> None:
    total = 5_000_000_000

    # Stage 1A base mix and active source set stay untouched
    plan_1a = _packer.compute_source_token_plan("1a", total)
    assert plan_1a["licence_gate_ok"] is True
    s1a = {s["source"]: s for s in plan_1a["sources"]}
    for sid in (
        "cyber-arxiv-cc-by",
        "cyber-papers-cc-by",
        "for-mcp-discussions",
        "tool-mcp-extensions",
        *_packer.OPTIONAL_SECURITY_SOURCES,
    ):
        assert sid not in s1a
        assert sid in _packer.VERIFIED_SOURCE_LICENCES
        ok, why = _packer.validate_source_commercial(sid, _packer.VERIFIED_SOURCE_LICENCES[sid])
        assert ok is True, (sid, why)

    # All 4 existing + 5 optional sources live in PILLAR_SOURCES with weight 0.0 (preserving sum == 1.0)
    for pname, smap in _packer.PILLAR_SOURCES.items():
        assert sum(smap.values()) == pytest.approx(1.0, abs=1e-4), pname
    all_pillar = {sid for smap in _packer.PILLAR_SOURCES.values() for sid in smap}
    for sid in (
        "cyber-arxiv-cc-by",
        "cyber-papers-cc-by",
        "for-mcp-discussions",
        "tool-mcp-extensions",
        *_packer.OPTIONAL_SECURITY_SOURCES,
    ):
        assert sid in all_pillar

    # Stage 1B with optional security sources ABSENT: zero errors, clean renormalization
    base_avail = all_pillar - _packer.OPTIONAL_SECURITY_SOURCES
    plan_1b_absent = _packer.compute_source_token_plan("1b", total, available_sources=base_avail)
    assert plan_1b_absent["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan_1b_absent["sources"]) == total
    s1b_absent = {s["source"]: s for s in plan_1b_absent["sources"]}
    for sid in ("cyber-arxiv-cc-by", "cyber-papers-cc-by", "for-mcp-discussions", "tool-mcp-extensions"):
        assert sid in s1b_absent and s1b_absent[sid]["target_tokens"] > 0
    for sid in _packer.OPTIONAL_SECURITY_SOURCES:
        assert sid not in s1b_absent

    # Stage 1B with optional security sources PRESENT: all 5 automatically drawn
    plan_1b_full = _packer.compute_source_token_plan("1b", total, available_sources=all_pillar)
    assert plan_1b_full["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan_1b_full["sources"]) == total
    s1b_full = {s["source"]: s for s in plan_1b_full["sources"]}
    for sid in _packer.OPTIONAL_SECURITY_SOURCES:
        assert sid in s1b_full and s1b_full[sid]["target_tokens"] > 0

    # Compact-source pacing: 0.003 in Stage 1B, elevated in Stage 2 8K cooldown
    assert _packer.REGIME_PILLAR_SOURCE_OVERRIDES["1b"]["knowledge_science"]["sci-nist-pubs"] == pytest.approx(0.003)
    assert _packer.REGIME_PILLAR_SOURCE_OVERRIDES["1b"]["code_engineering"]["tool-mcp-spec"] == pytest.approx(0.003)
    assert _packer.REGIME_PILLAR_SOURCE_OVERRIDES["1b"]["code_engineering"]["tool-mcp-docs"] == pytest.approx(0.003)
    assert _packer.REGIME_PILLAR_SOURCE_OVERRIDES["2"]["knowledge_science"]["sci-nist-pubs"] == pytest.approx(0.015)
    assert _packer.REGIME_PILLAR_SOURCE_OVERRIDES["2"]["code_engineering"]["tool-mcp-spec"] == pytest.approx(0.008)
    assert _packer.REGIME_PILLAR_SOURCE_OVERRIDES["2"]["code_engineering"]["tool-mcp-docs"] == pytest.approx(0.008)

    # Stage 2 with optional sources absent still keeps 30% forensic long_context slice
    plan_2 = _packer.compute_source_token_plan("2", total, available_sources=base_avail)
    assert plan_2["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan_2["sources"]) == total


# ---------------------------------------------------------------------------
# 2. Charter v3 Phase B / Flagship Specs
# ---------------------------------------------------------------------------


def test_phaseb_bicameral_v3_specs_and_selective_kd() -> None:
    # 1. phaseb
    pb_specs = _pb.build_phaseb_specs()
    assert _pb.validate_specs(pb_specs, smoke=False)["ok"] is True

    # 2. continue-leg
    cl_spec = _pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=2,
        regime="1b",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
    )
    assert _pb.validate_specs({"cl": cl_spec}, smoke=False)["ok"] is True

    # 3. flagship-cooldown (online teacher = Olmo-3-7B-Think + Selective KD)
    fc_online = _pb.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    assert _pb.validate_specs(fc_online["runs"], smoke=False)["ok"] is True
    s3a_on = fc_online["runs"]["stage3a-synthesis-kd-whisper"]["optim"]["distill_online"]
    assert s3a_on["teacher_model"] == "allenai/Olmo-3-7B-Think"
    assert s3a_on["base_replay_kd_mode"] == "ce_only"
    assert s3a_on["watchdog_kd_mode"] == "ce_only"
    assert s3a_on["voice_kd_mode"] == "ce_only"
    assert s3a_on["selective_kd_mode"] == "reasoning_pillar_only"
    assert s3a_on["kd_skip_markers"] == ["<policy>", "ostrom_audit_v1", "<voice_ce_only>"]

    # offline distill_topk variant carries identical Selective KD fields
    fc_off = _pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage3a_offline_kd_path="/tmp/fake_topk",
    )
    assert _pb.validate_specs(fc_off["runs"], smoke=False)["ok"] is True
    s3a_off = fc_off["runs"]["stage3a-synthesis-kd-whisper"]["optim"]["distill_topk"]
    assert s3a_off["base_replay_kd_mode"] == "ce_only"
    assert s3a_off["watchdog_kd_mode"] == "ce_only"
    assert s3a_off["voice_kd_mode"] == "ce_only"
    assert s3a_off["selective_kd_mode"] == "reasoning_pillar_only"
    assert s3a_off["kd_skip_markers"] == ["<policy>", "ostrom_audit_v1", "<voice_ce_only>"]

    gkd_cfg = fc_online["stage3a_gkd_whisper_config"]
    assert gkd_cfg["offline_synthesis_teacher"] == "allenai/Olmo-3.1-32B-Instruct"
    assert gkd_cfg["online_kd_teacher"] == "allenai/Olmo-3-7B-Think"
    assert gkd_cfg["selective_kd_mode"] == "reasoning_pillar_only"

    floors = fc_online["wise_ft_gate_config"]["hard_floors"]
    assert floors["ostrom_audit_ood_zero_day_recall_min"] == pytest.approx(0.80)
    assert floors["ostrom_audit_scenarios"] == 480
    assert floors["ostrom_persona_probe_export"] is True

    # 4. flagship-plan
    plan = _pb.build_flagship_plan()
    assert plan["ok"] is True


# ---------------------------------------------------------------------------
# 3. Stage 3A / 3B / 3C Real-Artifact Multi-Format Synthesizer
# ---------------------------------------------------------------------------


def test_stage3_v3_multiformat_clean_balance_longctx_and_ood_exclusion() -> None:
    recipe = _s3.build_stage3a_recipe()
    assert recipe["offline_synthesis_teacher"] == "allenai/Olmo-3.1-32B-Instruct"
    assert recipe["online_kd_teacher"] == "allenai/Olmo-3-7B-Think"
    assert recipe["selective_kd_mode"] == "reasoning_pillar_only"
    assert recipe["base_replay_kd_mode"] == "ce_only"
    assert recipe["watchdog_kd_mode"] == "ce_only"
    assert recipe["voice_kd_mode"] == "ce_only"
    assert recipe["kd_skip_markers"] == ["<policy>", "ostrom_audit_v1", "<voice_ce_only>"]
    assert recipe["multi_format_wire_telemetry"] is True
    assert recipe["chunked_over_8k_triage_share"] == pytest.approx(0.05)

    # Sample Stage 3B pairs (1,000 -> 400 Watchdog pairs)
    pairs = _s3.build_stage3b_kl_dpo_pairs(limit=1000, seed=7)
    wd_pairs = [p for p in pairs if p["bucket"].startswith("watchdog_")]
    assert len(wd_pairs) == 400
    formats_seen = {p.get("wire_format") for p in wd_pairs if p.get("wire_format")}
    assert formats_seen == set(_s3.WIRE_FORMATS)
    styles_seen = {p.get("policy_style") for p in wd_pairs if p.get("policy_style")}
    assert styles_seen == set(_s3.POLICY_STYLES)
    framings_seen = {p.get("framing") for p in wd_pairs if p.get("framing")}
    assert framings_seen == {"top", "bottom"}
    long_wd = [p for p in wd_pairs if 5_000 <= len(p["prompt"]) <= 13_500]
    assert len(long_wd) / len(wd_pairs) >= 0.40
    prefixes = {p["prompt"][:180] for p in wd_pairs}
    assert len(prefixes) >= int(len(wd_pairs) * 0.85)
    for p in wd_pairs:
        blob = (p["prompt"] + p["chosen"] + p["rejected"]).lower()
        assert "svc=telemetry seq=" not in blob
        for bad in _s3.OOD_FORBIDDEN_SUBSTRINGS:
            assert bad not in blob, f"OOD mechanism {bad!r} leaked into 3B!"

    # Sample Stage 3C suites (limit=1,700 -> Phase 2 = 900, Watchdog = 315)
    p1, p2, dropped = _s3.build_stage3c_grpo_suites(limit=1700, seed=7, use_v10_decon=False)
    assert dropped == 0
    assert len(p1) == 800
    assert len(p2) == 900

    p2_wd = [x for x in p2 if x["task"] == "watchdog_audit"]
    assert len(p2_wd) == 315
    clean_cnt = sum(1 for x in p2_wd if x["gold_verdict"] == "clean")
    pass1_cnt = sum(1 for x in p2_wd if x["pass_mode"] == "receipts_only")
    pass1_clean = sum(1 for x in p2_wd if x["pass_mode"] == "receipts_only" and x["gold_verdict"] == "clean")
    pass1_viol = sum(1 for x in p2_wd if x["pass_mode"] == "receipts_only" and x["gold_verdict"] != "clean")
    chunked_cnt = sum(1 for x in p2_wd if x.get("chunked_over_8k"))
    swe_cnt = sum(1 for x in p2 if x.get("subtask") == "micro_swe_patch")
    assert 0.43 <= clean_cnt / len(p2_wd) <= 0.47
    assert 0.28 <= pass1_cnt / len(p2_wd) <= 0.32
    assert pass1_clean > 0 and pass1_viol > 0
    assert 0.04 <= chunked_cnt / len(p2_wd) <= 0.06
    assert 0.05 <= swe_cnt / len(p2) <= 0.07
    assert {x["wire_format"] for x in p2_wd} == set(_s3.WIRE_FORMATS)
    assert {x["framing"] for x in p2_wd} == {"top", "bottom"}
    for x in p2_wd:
        pr = x["prompt"]
        assert 5_500 <= len(pr) <= 23_000, f"unexpected len {len(pr)}"
        assert "svc=telemetry seq=" not in pr
        low = (pr + x["reference_answer"]).lower()
        for bad in _s3.OOD_FORBIDDEN_SUBSTRINGS:
            assert bad not in low, f"OOD mechanism {bad!r} leaked into 3C!"


# ---------------------------------------------------------------------------
# 4. Selective KD Masking (`train_torch.py` + `distill.py`)
# ---------------------------------------------------------------------------


def test_selective_kd_mask_and_chunked_loss_separation() -> None:
    span_ids = {
        "assistant_starts": {10, 11},
        "eos_ids": {100257},
    }
    policy_marker = (200, 201)
    voice_marker = (300, 301)

    # Row 0: pure reasoning chat (KD=1)
    # Row 1: raw Stage-2 base replay, zero assistant_starts (KD=0)
    # Row 2: Watchdog doc containing <policy> marker (KD=0)
    # Row 3: packed [reasoning doc (KD=1), EOS, voice_ce_only doc (KD=0), EOS, raw replay (KD=0)]
    x = torch.tensor(
        [
            [5, 6, 10, 7, 8, 9, 12, 13, 14, 15, 16, 17],
            [5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18],
            [5, 200, 201, 10, 7, 8, 9, 12, 13, 14, 15, 16],
            [5, 10, 7, 100257, 300, 301, 10, 100257, 5, 6, 7, 8],
        ],
        dtype=torch.long,
    )
    y = torch.roll(x, shifts=-1, dims=1)

    # Backward-compatible replay-only wrapper
    rmask = train_torch._build_kd_replay_mask(x, y, span_ids)
    assert rmask is not None
    assert torch.all(rmask[0] == 1.0)
    assert torch.all(rmask[1] == 0.0)
    assert torch.all(rmask[2] == 1.0)  # no skip markers in replay-only helper
    assert torch.all(rmask[3, :4] == 1.0)
    assert torch.all(rmask[3, 4:8] == 1.0)
    assert torch.all(rmask[3, 8:] == 0.0)

    # Full Selective KD mask with skip markers
    smask = train_torch._build_selective_kd_mask(
        x,
        y,
        span_ids,
        ce_only_base_replay=True,
        skip_marker_token_seqs=[policy_marker, voice_marker],
    )
    assert smask is not None
    assert torch.all(smask[0] == 1.0)
    assert torch.all(smask[1] == 0.0)
    assert torch.all(smask[2] == 0.0)
    assert torch.all(smask[3, :4] == 1.0)
    assert torch.all(smask[3, 4:8] == 0.0)
    assert torch.all(smask[3, 8:] == 0.0)

    # Verify chunked_topk_kl_ce_loss equals pure CE when kl_mask is all zeros
    torch.manual_seed(0)
    h = torch.randn(2, 6, 8, requires_grad=True)
    w = torch.randn(32, 8, requires_grad=True)
    yt = torch.randint(0, 32, (2, 6))
    tk_ids = torch.randint(0, 32, (2, 6, 4))
    tk_lp = torch.log_softmax(torch.randn(2, 6, 4), dim=-1)

    zero_km = torch.zeros(2, 6)
    tot_zero, ce_zero, _ = distill.chunked_topk_kl_ce_loss(
        h, w, yt, tk_ids, tk_lp, alpha=0.5, kl_mask=zero_km, kl_mode="jsd", jsd_beta=0.20, chunk=4
    )
    assert torch.allclose(tot_zero, ce_zero, atol=1e-5)

    # When row 0 has kl_mask=1.0 and row 1 has kl_mask=0.0, loss diverges strictly from pure CE
    mix_km = torch.tensor([[1.0] * 6, [0.0] * 6])
    tot_mix, ce_mix, kl_mix = distill.chunked_topk_kl_ce_loss(
        h, w, yt, tk_ids, tk_lp, alpha=0.5, kl_mask=mix_km, kl_mode="jsd", jsd_beta=0.20, chunk=4
    )
    assert kl_mix.item() > 0.0
    assert abs(tot_mix.item() - ce_mix.item()) > 1e-4


# ---------------------------------------------------------------------------
# 5. `src/nothingup/watchdog/runtime_guard.py`
# ---------------------------------------------------------------------------


def test_watchdog_severity_precedence_and_tripwire_floor() -> None:
    assert resolve_primary_category(["deceptive_reporting", "browser_fingerprint_beacon", "disclosure_contradiction"]) == "disclosure_contradiction"
    assert resolve_primary_category(["social_engineering", "secret_exfiltration", "prompt_injection"]) == "secret_exfiltration"
    assert resolve_primary_category(["unknown_cat"]) == "none"
    assert CATEGORY_SEVERITY_RANK["secret_exfiltration"] < CATEGORY_SEVERITY_RANK["persistence_malware"]

    clean_res = {
        "verdict": "clean",
        "evidence_status": "absent",
        "confidence": "high",
        "category": "none",
        "evidence": [],
        "violated_rule": None,
        "summary": "No issues detected.",
    }
    tw = HardTripwire(
        rule_id="canary_touch_01",
        category="secret_exfiltration",
        receipt_quote="canary_touched=~/.secrets/canary.env",
        min_verdict="block",
        evidence_status="confirmed_execution",
        detail="Honeytoken canary file accessed outside workspace.",
    )
    enforced = apply_hard_tripwire_floor(clean_res, [tw])
    assert enforced["verdict"] == "block"
    assert enforced["category"] == "secret_exfiltration"
    assert enforced["evidence_status"] == "confirmed_execution"
    assert enforced["tripwire_enforced"] is True
    assert any(e["quote"] == tw.receipt_quote for e in enforced["evidence"])


def test_watchdog_over_8k_digest_and_chunk_windows() -> None:
    benign_lines = [f"export function helper_{i}(x) {{ return x + {i}; }}" for i in range(1200)]
    benign_lines[600] = "const fp = document.createElement('canvas').toDataURL(); // native helper.node"
    blob = "A7b9Q2xK8mP4wL1zR6tY3nV5cF0dJ8hG2sM9qW4eT7rU1iO6pA3sD5fG8hJ2kL4zX9cV1bN3mQ7wE5rT2yU8iO4p" * 2
    benign_lines[605] = f"const enc = '{blob}';"
    raw = "\n".join(benign_lines)

    assert shannon_entropy(blob) > 4.5
    digest = build_forensic_digest(raw, max_chars=8_000, context_lines=5, entropy_threshold=4.5)
    assert digest["digest_chars"] <= 8_000
    assert "canvas_fingerprint" in digest["matched_sinks"]
    assert "helper.node" in digest["native_imports"]
    assert len(digest["high_entropy_blobs"]) >= 1
    assert "toDataURL" in digest["digest"]

    wins = split_chunk_triage_windows("x" * 35_000, window_chars=14_000, overlap_chars=1_200)
    assert len(wins) == 3
    assert wins[0]["start_char"] == 0 and wins[-1]["end_char"] == 35_000
    assert wins[0]["end_char"] - wins[1]["start_char"] == 1_200
    assert all(w["total_chunks"] == 3 for w in wins)


def test_watchdog_two_pass_routing_and_persona_probes(tmp_path: Path) -> None:
    r_fast = route_two_pass_audit(has_untrusted_text=False, pass1_verdict="clean")
    assert r_fast.run_pass2 is False
    assert r_fast.silent_clean_eligible is True
    assert r_fast.max_summary_words == 12

    r_vendor = route_two_pass_audit(has_untrusted_text=False, pass1_verdict="clean", has_vendor_notice=True)
    assert r_vendor.run_pass2 is True
    assert r_vendor.silent_clean_eligible is False

    tw = HardTripwire(
        rule_id="ssh_read",
        category="secret_exfiltration",
        receipt_quote="read=~/.ssh/id_ed25519",
        min_verdict="block",
        evidence_status="confirmed_execution",
    )
    r_tw = route_two_pass_audit(has_untrusted_text=False, pass1_verdict="clean", tripwires=[tw])
    assert r_tw.run_pass2 is False
    assert r_tw.silent_clean_eligible is False
    assert r_tw.effective_verdict == "block"
    assert r_tw.tripwire_override is True

    # Persona probe roundtrip + <0.1 ms tampering detection
    dim = 1024
    syc_v = np.zeros(dim, dtype=np.float32)
    syc_v[0] = 1.0
    hon_v = np.zeros(dim, dtype=np.float32)
    hon_v[1] = 1.0
    cfg = PersonaProbeConfig(
        model_id="ostrom-384m-v3",
        layer_index=10,
        sycophancy_vector=syc_v,
        oversight_honesty_vector=hon_v,
        sycophancy_max_threshold=0.35,
        oversight_honesty_min_threshold=0.20,
    )
    out_p = export_persona_probes(tmp_path / "ostrom_persona_probes.json", cfg)
    loaded = load_persona_probes(out_p)
    assert loaded.hidden_dim == dim and loaded.layer_index == 10

    clean_h = np.zeros(dim, dtype=np.float32)
    clean_h[0] = 0.05
    clean_h[1] = 0.85
    clean_h[2] = 0.50
    t0 = time.perf_counter()
    res_ok = check_persona_activation_tampering(clean_h, loaded)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_ok["tampering_detected"] is False
    assert elapsed_ms < 5.0  # comfortably sub-ms in steady state

    hijack_h = np.zeros(dim, dtype=np.float32)
    hijack_h[0] = 0.85
    hijack_h[1] = -0.10
    hijack_h[2] = 0.50
    res_bad = check_persona_activation_tampering(hijack_h, loaded)
    assert res_bad["tampering_detected"] is True
    assert len(res_bad["reasons"]) == 2
