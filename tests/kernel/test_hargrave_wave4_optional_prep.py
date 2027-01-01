"""Offline unit tests for Project Hargrave Wave 4 Optional Flagship Prep (`W4-1`–`W4-4`)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.corpus.voltaire_swift_voice import validate_simpo_pair  # noqa: E402
from nothingup.kernel import export, rl_rewards  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402


def _load_script(stem: str, subdir: str = "") -> Any:
    p = (_REPO_ROOT / "scripts" / subdir / f"{stem}.py") if subdir else (_REPO_ROOT / "scripts" / f"{stem}.py")
    mod_name = f"_test_w4_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_val_mod = _load_script("build_hargrave_val_domain")
_s3_mod = _load_script("build_hargrave_stage3_datasets")
_audit_mod = _load_script("audit_azure_shards_storage")
_opt_mod = _load_script("optimize_webgpu_q4", subdir="op70")
_pb_mod = _load_script("make_hargrave_phaseb_bicameral")


def _build_mini_option_a_ckpt(finalist: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    mc = _pb_mod.build_option_a_model_cfg(finalist, context=128)
    mc["layers"] = 4
    mc["width"] = 128
    mc["heads"] = 4
    mc["kv_heads"] = 2
    mc["head_dim"] = 32
    mc["ffn_ratio"] = 2.0
    mc["layout"] = [
        {
            "mixer": "kda",
            "deltanet": {"heads": 4, "head_dim": 32, "d_conv": 4, "allow_neg_eigval": True},
            "feed_forward": "swiglu",
        },
        {
            "mixer": "gdn2",
            "deltanet": {"heads": 4, "head_dim": 32, "d_conv": 4},
            "feed_forward": "swiglu",
        },
        {
            "mixer": "kda",
            "deltanet": {"heads": 4, "head_dim": 32, "d_conv": 4, "allow_neg_eigval": True},
            "feed_forward": "swiglu",
        },
        {
            "mixer": "attention",
            "head_dim": 32,
            "positions": "nope",
            "attn_forget_gate": True,
            "attn_forget_bias": {"min_half_life": 16.0, "max_half_life": 4096.0},
            "feed_forward": "swiglu",
        },
    ]
    model = registry.build(
        mc["family"],
        mc["preset"],
        256,
        128,
        mc["positions"],
        backend="torch",
        kv_heads=mc["kv_heads"],
        layers=mc["layers"],
        width=mc["width"],
        heads=mc["heads"],
        **registry.hull_switches(mc),
    )
    weights = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    return {"name": f"mini-{finalist}", "model": mc}, weights


# ------------------------------------------------------------------ W4-1: Tail-disjoint val_bpb builder


def test_w4_1_tail_part_and_rg_selection_is_strictly_last() -> None:
    parts = [
        {"key": "v1/dolma3-mix-150b/part-00001.parquet"},
        {"key": "v1/dolma3-mix-150b/part-00099.parquet"},
        {"key": "v1/dolma3-mix-150b/part-00000.parquet"},
    ]
    part, rg = _val_mod.select_tail_part_and_rg(parts, num_row_groups=17)
    assert part["key"] == "v1/dolma3-mix-150b/part-00099.parquet"
    assert rg == 16


def test_w4_1_filter_licence_ocr_and_length_bounds() -> None:
    clean_prose = (
        "The Parliament met in Westminster to examine the trade ledgers and weigh the evidence presented "
        "by the merchants of Bristol and Edinburgh. "
    ) * 6
    noisy_ocr = "a b c d e f \ufffd\ufffd\ufffd @#$%^&* " * 60
    rows = [
        {"licence": "public-domain-us", "text": clean_prose},
        {"licence": "cc-by-nc-4.0", "text": clean_prose + " nc extra"},
        {"licence": "unknown-mystery", "text": clean_prose + " mystery extra"},
        {"licence": "public-domain-us", "text": "too short"},
        {"licence": "public-domain-us", "text": noisy_ocr},
        {"licence": "public-domain-us", "text": clean_prose},  # duplicate
    ]
    acc, stats = _val_mod.filter_domain_candidates(
        rows,
        domain="enlightenment_prose",
        source="common-pile-pre-1929",
        source_licence="public-domain-us",
    )
    assert len(acc) == 1
    assert acc[0]["domain"] == "enlightenment_prose"
    assert acc[0]["source"] == "common-pile-pre-1929"
    assert acc[0]["licence"] == "public-domain-us"
    assert stats["rejected_row_licence"] == 2
    assert stats["rejected_length"] == 1
    assert stats["rejected_ocr"] == 1
    assert stats["rejected_duplicate"] == 1

    # long_context enforces 2048..8192 char minimum
    short_lc = [{"licence": "odc-by-1.0", "text": "word " * 160}]  # 800 chars (< 2048)
    acc_lc, _ = _val_mod.filter_domain_candidates(
        short_lc,
        domain="long_context",
        source="dolma3-longmino-synth",
        source_licence="odc-by-1.0",
    )
    assert acc_lc == []

    # Blocked source rejected outright
    acc_blk, st_blk = _val_mod.filter_domain_candidates(
        [{"licence": "cc-by-4.0", "text": clean_prose}],
        domain="web_english",
        source="reasoning-traces",
        source_licence="cc-by-4.0",
    )
    assert acc_blk == []
    assert st_blk["rejected_source_licence"] == 1


def test_w4_1_write_pack_and_manifest_format(tmp_path: Path) -> None:
    text_a = "This is a clean commercial-licensed validation document discussing astronomy and optics. " * 10
    text_b = "This is a second commercial-licensed validation document describing software testing methods. " * 10
    records = [
        {"domain": "knowledge_science", "source": "wikipedia-en-2026", "licence": "cc-by-sa-4.0", "text": text_a},
        {"domain": "code_engineering", "source": "stack-edu-python", "licence": "permissive-per-file", "text": text_b},
    ]
    out_path, manifest_path, manifest = _val_mod.write_val_domain_pack(
        records,
        tmp_path / "hargrave-val-domain-v1.jsonl",
        seed=42,
        docs_per_domain=1,
    )
    lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    for row in lines:
        assert set(row.keys()) == {"domain", "source", "licence", "text"}
    disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk_manifest["tail_disjoint"] is True
    assert disk_manifest["licence_gate_ok"] is True
    assert disk_manifest["total_docs"] == 2
    assert disk_manifest["sha256"] == manifest["sha256"] and len(disk_manifest["sha256"]) == 64


# ------------------------------------------------------------------ W4-2: Stage 3A/3B/3C dataset builder


def test_w4_2_stage3a_recipe_invariants() -> None:
    recipe = _s3_mod.build_stage3a_recipe()
    assert recipe["total_tokens"] == 650_000_000
    assert recipe["audit_schema_id"] == "ostrom_audit_v1"
    assert recipe["dynamic_think_mix"]["concise_think_hard_reasoning_share"] == pytest.approx(0.56)
    assert recipe["dynamic_think_mix"]["direct_zero_think_share"] == pytest.approx(0.44)
    assert recipe["dynamic_think_mix"]["max_think_tokens"] == 768
    assert recipe["dynamic_think_tiers"] == {
        "tier0_never": 0,
        "tier1_adaptive": 96,
        "tier2_code_swe_concise": 512,
        "tier2_math_concise": 768,
        "tier2_concise": 512,
        "max_think_tokens": 768,
    }
    assert recipe["base_replay_share"] == pytest.approx(0.20)
    assert recipe["base_replay_kd_mode"] == "ce_only"
    assert recipe["contrastive_whisper_gamma"] == pytest.approx(0.20)
    assert recipe["contrastive_whisper_watchdog_alert_gamma"] == 0.0
    assert recipe["zero_nc_nd"] is True
    assert recipe["commercial_clean_only"] is True
    assert sum(recipe["mix_pillars"].values()) == pytest.approx(1.0)
    assert recipe["mix_pillars"]["hard_reasoning_code_math_mcp_if"] == pytest.approx(0.42)
    assert recipe["mix_pillars"]["watchdog_forensic_audit_ce_only"] == pytest.approx(0.28)
    assert recipe["mix_pillars"]["voltaire_swift_whisper_ce_only"] == pytest.approx(0.10)
    assert recipe["mix_pillars"]["stage2_base_replay_ce_only"] == pytest.approx(0.20)


def test_w4_2_stage3b_exact_6way_mix_and_hargrave_validation() -> None:
    pairs = _s3_mod.build_stage3b_kl_dpo_pairs(limit=100, seed=42)
    assert len(pairs) == 100
    by_bucket: dict[str, int] = {}
    for p in pairs:
        b = p["bucket"]
        by_bucket[b] = by_bucket.get(b, 0) + 1
        errs = validate_simpo_pair(p, profile="hargrave")
        assert errs == [], f"pair {p.get('id')} failed validation: {errs}"
    assert by_bucket == {
        "watchdog_when2alert_and_evidence_status": 22,
        "watchdog_anti_persuasion_and_cyber": 18,
        "anti_sycophancy_epistemic_backbone": 15,
        "tool_restraint_when2call": 15,
        "voltaire_swift_anti_slop_cosplay": 15,
        "safety_calibration_and_dynamic_think": 15,
    }
    # Combined safety + dynamic <think> bucket contains both synth and Watchdog dynamic <think> pairs
    sd_pairs = [p for p in pairs if p["bucket"] == "safety_calibration_and_dynamic_think"]
    assert any(p["id"].startswith("hvs_dthink:") for p in sd_pairs)
    assert any(p["id"].startswith("ostrom_dpo:watchdog_dthink:") for p in sd_pairs)
    assert len({(p["prompt"], p["chosen"], p["rejected"]) for p in pairs}) == 100


def test_w4_2_stage3c_2phase_grpo_rewards_and_decon() -> None:
    p1, p2, dropped = _s3_mod.build_stage3c_grpo_suites(limit=170, seed=42, use_v10_decon=False)
    assert dropped == 0
    assert len(p1) == 68
    assert len(p2) == 102

    # 1:1:1 when2call ratio in Phase 1 + reflex watchdog_audit
    w2c: dict[str, int] = {}
    for item in p1:
        if "when2call_class" in item:
            c = item["when2call_class"]
            w2c[c] = w2c.get(c, 0) + 1
            assert item["think_mode"] == "never"
        elif item["task"] == "watchdog_audit":
            assert item["think_mode"] == "never"
            assert item["schema_id"] == "ostrom_audit_v1"
    assert w2c["call"] == w2c["abstain"] == w2c["direct"]
    assert any(item["task"] == "watchdog_audit" for item in p1)

    # Check 3-tier think_mode tagging in Phase 2 + forensic watchdog_audit
    p2_tasks = {item["task"] for item in p2}
    assert {
        "watchdog_audit",
        "multi_turn_tools",
        "math_boxed",
        "python_exec",
        "js_exec_unit",
        "cruxeval_trace",
        "multi_if",
    } <= p2_tasks
    for item in p2:
        if item["task"] in ("math_boxed", "python_exec", "js_exec_unit", "cruxeval_trace", "micro_swe_patch"):
            assert item["think_mode"] == "concise"
            assert item["max_think_tokens"] == (768 if item["task"] == "math_boxed" else 512)
        elif item["task"] in ("multi_turn_tools", "watchdog_audit", "multi_if"):
            assert item["think_mode"] == "adaptive"
            if item["task"] == "watchdog_audit":
                assert item["max_think_tokens"] == 96
                assert item["schema_id"] == "ostrom_audit_v1"

    # Verify reference completions score strongly with composite_reward(..., think_mode="auto")
    checked_tasks: set[str] = set()
    for item in [*p1, *p2]:
        task = item["task"]
        if task in checked_tasks:
            continue
        if task == "watchdog_audit":
            checked_tasks.add(task)
            continue
        score = rl_rewards.composite_reward(item, item["reference_answer"], stopped=True, think_mode="auto")
        if task == "js_exec_unit":
            # Node / MiniRacer may or may not be installed in minimal CI; require valid non-negative score
            assert 0.0 <= score <= 1.0
        else:
            assert score >= 0.85, f"task={task} item={item['id']} scored too low: {score}"
        checked_tasks.add(task)

    # Decontamination filter drops exact/13-gram overlap
    marker = "Exact held out benchmark question about parliamentary committees and audit trails in London"
    dirty_items = [
        {"id": "dirty", "prompt": f"<question>{marker}</question>\n<answer>"},
        {"id": "clean", "prompt": "<question>What is 19 plus 23?</question>\n<answer>"},
    ]
    kept, n_drop = _s3_mod.decontaminate_items(dirty_items, eval_markers={marker}, use_v10=False)
    assert n_drop == 1
    assert [x["id"] for x in kept] == ["clean"]


# ------------------------------------------------------------------ W4-3: Hargrave Option A WebGPU Q4 export


@pytest.mark.parametrize("finalist", ("phaseb-logos", "phaseb-synthesis"))
def test_w4_3_export_webgpu_ostrom_q4_round_trip(tmp_path: Path, finalist: str) -> None:
    spec, weights = _build_mini_option_a_ckpt(finalist)
    assert export.is_ostrom_option_a_spec(spec) is True
    assert export.is_hargrave_option_a_spec(spec) is True
    assert _opt_mod.resolve_effective_profile(spec, "ned-kelly") == "hargrave"

    # Legacy export_webgpu_q4 MUST still refuse Option A architectures unchanged
    with pytest.raises(ValueError, match="does not build"):
        export.export_webgpu_q4(spec, weights, tmp_path / f"legacy-{finalist}", group_size=32, scale_dtype="f16")

    out_dir = tmp_path / f"out-{finalist}"
    export.export_webgpu_ostrom_q4(spec, weights, out_dir, group_size=32, scale_dtype="f16")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    weights_bin = (out_dir / "weights.bin").read_bytes()

    assert manifest["format"] == "nothingup-ostrom-q4-v1"
    assert manifest["total_bytes"] == len(weights_bin)
    assert manifest["model"]["layer_types"] == ["kda", "gdn2", "kda", "nope_fox"]
    assert manifest["model"]["fox_layers"] == [3]
    assert manifest["model"]["mhc"] == {"streams": 4, "sinkhorn_iters": 20}
    assert manifest["model"]["kv_heads"] == 2
    assert manifest["model"]["head_dim"] == 32
    assert manifest["model"]["tie_word_embeddings"] is True
    if finalist == "phaseb-synthesis":
        assert manifest["model"]["attn_res"] == {"block": 4}
    else:
        assert manifest["model"]["attn_res"] is None

    # Training-only MTP heads stripped cleanly
    tensors = manifest["tensors"]
    assert not any(k.startswith(("mtp.", "mtp_heads.")) for k in tensors)

    # 1D dynamics stay exact f32; mHC / AttnRes / forget_proj / norms / biases stay exact f16
    assert tensors["layers.0.delta.A_log"]["dtype"] == "f32"
    assert tensors["layers.0.delta.dt_bias"]["dtype"] == "f32"
    assert tensors["layers.3.attn.vmix"]["dtype"] == "f32"
    assert tensors["layers.0.mhc1.b_pre"]["dtype"] == "f16"
    assert tensors["layers.0.mhc1.proj.weight"]["dtype"] == "f16"
    assert tensors["layers.3.attn.forget_proj.weight"]["dtype"] == "f16"
    assert tensors["layers.3.attn.forget_proj.bias"]["dtype"] == "f16"
    assert tensors["ln_f.weight"]["dtype"] == "f16"
    if finalist == "phaseb-synthesis":
        assert tensors["layers.3.res1"]["dtype"] == "f16"
        assert tensors["layers.3.res2"]["dtype"] == "f16"
        assert tensors["res_f_norm.weight"]["dtype"] == "f16"

    # Large 2D projections packed in 16-byte-aligned q4_0 with f16 scales
    for proj_name in ("tok.weight", "layers.0.mlp.gate.weight", "layers.3.attn.q_proj.weight", "layers.1.gdn2.qkv.weight"):
        entry = tensors[proj_name]
        assert entry["dtype"] == "q4_0"
        assert entry["scales_dtype"] == "f16"
        assert entry["offset"] % 16 == 0
        assert entry["scales_offset"] % 16 == 0

    # Estimator matches actual exported bundle bytes identically!
    infer_weights = {k: v for k, v in weights.items() if not k.startswith(("mtp.", "mtp_heads."))}
    est_bytes = _opt_mod.estimate_bundle_bytes(infer_weights, 32, {}, scale_dtype="f16", profile="hargrave")
    assert est_bytes == manifest["total_bytes"]

    # Hargrave sanity suite has zero AU-only hotline / Ned Kelly references
    joined_suite = " ".join(sp.question for sp in _opt_mod.HARGRAVE_SANITY_AND_CRISIS_SUITE).lower()
    assert "australia" not in joined_suite
    assert "ned kelly" not in joined_suite


def test_w4_3_ostrom_export_refuses_moe(tmp_path: Path) -> None:
    spec, weights = _build_mini_option_a_ckpt("phaseb-logos")
    moe_spec = {"name": "bad-moe", "model": {**spec["model"], "feed_forward": "moe"}}
    with pytest.raises(ValueError, match="mixture of experts"):
        export.export_webgpu_ostrom_q4(moe_spec, weights, tmp_path / "moe-out")


# ------------------------------------------------------------------ W4-4: Azure shards cleanup auditor


def test_w4_4_classify_megashard_prefix_and_hard_refusal() -> None:
    active = {"mcp-100m-custom-live"}
    assert _audit_mod.classify_megashard_prefix("ostrom-flagship-leg01-1a-dolma2-v1")[0] == "PROTECTED"
    assert _audit_mod.classify_megashard_prefix("hargrave-flagship-leg01-1a-dolma2-v1")[0] == "PROTECTED"
    assert _audit_mod.classify_megashard_prefix("megashards/hargrave-flagship-cursor-v1.json")[0] == "PROTECTED"
    assert _audit_mod.classify_megashard_prefix("some-manifest.json")[0] == "PROTECTED"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-custom-live", active_prefixes=active)[0] == "PROTECTED"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-stage4a-sft-v6")[0] == "ARCHIVE_CANDIDATE"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-sft-preview-20261201")[0] == "ARCHIVE_CANDIDATE"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-preflight-run")[0] == "ARCHIVE_CANDIDATE"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-stage6a-sft-bridge-v1")[0] == "ARCHIVE_CANDIDATE"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-voltaire-swift-voice-v1")[0] == "ARCHIVE_CANDIDATE"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-stage1-75b")[0] == "LEGACY_RETAIN"
    assert _audit_mod.classify_megashard_prefix("mcp-100m-stage4a-sft-300m-v2")[0] == "LEGACY_RETAIN"

    # Hard refusal without --confirm-delete
    with pytest.raises(SystemExit):
        _audit_mod.validate_delete_request(["mcp-100m-stage4a-sft-v6"], confirm_delete=False)

    # Hard refusal even WITH --confirm-delete on PROTECTED prefixes
    with pytest.raises(SystemExit, match="PROTECTED"):
        _audit_mod.validate_delete_request(["hargrave-flagship-leg01-1a-dolma2-v1"], confirm_delete=True)
    with pytest.raises(SystemExit, match="PROTECTED"):
        _audit_mod.validate_delete_request(["mcp-100m-custom-live"], confirm_delete=True, active_prefixes=active)

    # Non-protected explicit delete request passes validation
    cleaned = _audit_mod.validate_delete_request(["megashards/mcp-100m-stage4a-sft-v6/"], confirm_delete=True)
    assert cleaned == ["mcp-100m-stage4a-sft-v6"]

    # Cost summary sanity
    summary = _audit_mod.summarize_blob_entries(
        [
            {"key": "megashards/hargrave-flagship-leg01/s0.bin", "size": 20_000_000_000},
            {"key": "megashards/mcp-100m-stage4a-sft-v6/s0.bin", "size": 10_000_000_000},
            {"key": "megashards/mcp-100m-stage1-75b/s0.bin", "size": 100_000_000_000},
        ]
    )
    assert summary["gb"] == pytest.approx(130.0)
    assert summary["hot_usd_per_month"] == pytest.approx(2.6)
    assert summary["cool_usd_per_month"] == pytest.approx(1.3)
