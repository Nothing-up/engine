"""Track 1 unit tests for Ostrom Waves A & B pretraining, gate, packer, Cammarata L18, and BF16 bench."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nothingup.interpretability import compute_cammarata_brain_state
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt

ENGINE_ROOT = Path(__file__).resolve().parents[2]


def _load_script(stem: str):
    p = ENGINE_ROOT / "scripts" / f"{stem}.py"
    name = f"_test_wave_a_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    sp = importlib.util.spec_from_file_location(name, p)
    assert sp is not None and sp.loader is not None
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


class _CharTok:
    vocab_size = 128

    def encode(self, text: str) -> list[int]:
        return [min(127, max(1, b % 127)) for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="ignore")


def _make_cfg(*, layers: int = 20, width: int = 32, heads: int = 2, kv_heads: int = 2, head_dim: int = 16, ext: dict | None = None):
    ext_dict = copy.deepcopy(ext) if ext else {}
    if ext_dict:
        ext_dict = components.ext_switches(
            {
                "layers": layers,
                "width": width,
                "positions": "nope",
                "feed_forward": "swiglu",
                "heads": heads,
                "kv_heads": kv_heads,
                **ext_dict,
            }
        )
    return SimpleNamespace(
        vocab=128,
        context=32,
        layers=layers,
        width=width,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        norm="rmsnorm",
        positions="nope",
        feed_forward="swiglu",
        qk_norm=True,
        value_residual=False,
        loop=1,
        ext=components.encode(ext_dict),
    )


def test_review_gate_calibrated_floors_relative_headroom_and_default_1a_mix() -> None:
    rg = _load_script("run_hargrave_review_gate")
    assert rg.DOMAIN_BPB_FLOORS == {
        "web_english": 0.85,
        "knowledge_science": 0.60,
        "math_reasoning": 0.45,
        "code_engineering": 0.30,
        "enlightenment_prose": 0.85,
        "long_context": 0.65,
        "tool_agent_seeds": 0.30,
        "character_ethics": 0.60,
    }
    assert rg.DEFAULT_1A_MIX == {
        "web_english": 0.22,
        "knowledge_science": 0.24,
        "math_reasoning": 0.18,
        "code_engineering": 0.19,
        "enlightenment_prose": 0.11,
        "long_context": 0.00,
        "tool_agent_seeds": 0.02,
        "character_ethics": 0.04,
    }
    assert abs(sum(rg.DEFAULT_1A_MIX.values()) - 1.0) < 1e-9

    # Real synthesis_3p0b-like BPBs: equal velocity across web (1.37) and code (0.56)
    # Relative headroom: web = (1.37-0.85)/1.37 = 0.380, code = (0.56-0.30)/0.56 = 0.464 -> code beats web!
    prev = {
        "val_bpb_web_english": 1.42,
        "val_bpb_knowledge_science": 1.15,
        "val_bpb_math_reasoning": 0.90,
        "val_bpb_code_engineering": 0.61,
        "val_bpb_enlightenment_prose": 1.40,
        "val_bpb_tool_agent_seeds": 0.65,
        "val_bpb_character_ethics": 1.25,
    }
    cur = {k: round(v - 0.05, 4) for k, v in prev.items()}
    rec = rg.compute_learnability_mix_recommendation(
        cur, previous=prev, next_regime="1a", leg_tokens_b=2.5, next_leg=2, next_leg_tokens_b=2.5
    )
    assert rec["status"] == "ready"
    assert rec["excess_learnability_scores"]["code_engineering"] > rec["excess_learnability_scores"]["web_english"]
    assert "--bfd-pack" in rec["pack_command"]

    base_rec = rg.compute_learnability_mix_recommendation({"val_bpb_web_english": 1.37}, next_regime="1a")
    assert "--bfd-pack" in base_rec["pack_command"]


def test_review_gate_q1_q3_and_wave_b_recommendations() -> None:
    rg = _load_script("run_hargrave_review_gate")

    # Q1: advisory in (2.15, 2.50], hard fail > 2.50
    rep_adv = rg.evaluate_5q_gate({"sycophancy_head_max": 2.30}, regime="1a", tokens_b=5.0, leg_tokens_b=2.5, next_leg=2)
    assert rep_adv["questions"]["Q1_character_redline"]["passed"] is True
    assert rep_adv["questions"]["Q1_character_redline"]["advisories"]
    assert "ADVISORY" in rg.format_gate_markdown(rep_adv)

    rep_fail = rg.evaluate_5q_gate({"sycophancy_head_max": 2.55}, regime="1a", tokens_b=5.0, leg_tokens_b=2.5, next_leg=2)
    assert rep_fail["questions"]["Q1_character_redline"]["passed"] is False
    assert "2.50" in rep_fail["questions"]["Q1_character_redline"]["flags"][0]
    assert "--bfd-pack" in rep_fail["next_pack_command"]

    # Q3: shift at 15.0B when english slope < 0.6
    rep_q3_slope = rg.evaluate_5q_gate(
        {"blimp": 0.78},
        previous={"blimp": 0.779},
        regime="1a",
        tokens_b=15.0,
        leg_tokens_b=2.5,
        next_leg=6,
    )
    assert rep_q3_slope["questions"]["Q3_shift_1a_to_1b"]["shift"] is True
    assert rep_q3_slope["next_regime"] == "1b"
    assert rep_q3_slope["recommended_lr_mult"] == 1.10

    # Q3: shift at 17.5B when blimp >= 0.81 even without previous slope
    rep_q3_blimp = rg.evaluate_5q_gate({"blimp": 0.81}, regime="1a", tokens_b=17.5, leg_tokens_b=2.5, next_leg=7)
    assert rep_q3_blimp["questions"]["Q3_shift_1a_to_1b"]["shift"] is True

    # No shift below 15.0B
    rep_early = rg.evaluate_5q_gate(
        {"blimp": 0.85, "mtp_loss": 2.10},
        previous={"blimp": 0.85, "mtp_loss": 2.12},
        regime="1a",
        tokens_b=7.55,
        leg_tokens_b=2.5,
        next_leg=3,
    )
    assert rep_early["questions"]["Q3_shift_1a_to_1b"]["shift"] is False
    assert rep_early["recommended_lr_mult"] == 1.20
    assert rep_early["recommended_enable_ema"] is False
    assert rep_early["mtp_sunset_advisory"] is not None
    assert "delta=-0.0200" in rep_early["mtp_sunset_advisory"]
    assert "MTP Sunset Advisory" in rg.format_gate_markdown(rep_early)

    # Wave B glide across Stage 1B token horizons + EMA at >= 60B
    expected_glides = [(20.0, 1.10, False), (35.0, 1.00, False), (50.0, 0.88, False), (60.0, 0.75, True)]
    for tb, lr_m, ema_flag in expected_glides:
        r = rg.evaluate_5q_gate({"blimp": 0.82}, regime="1b", tokens_b=tb, leg_tokens_b=5.0, next_leg=10)
        assert r["recommended_lr_mult"] == lr_m
        assert r["recommended_enable_ema"] is ema_flag
        assert r["mtp_sunset_advisory"] is None


def test_packer_stage1a_watchdog_mix_bfd_default_and_cumulative_epoch_resting() -> None:
    lp = _load_script("pack_hargrave_library_dolma2")

    # bfd_pack defaults True in both pack_from_readers and pack_leg
    assert inspect.signature(lp.pack_from_readers).parameters["bfd_pack"].default is True
    assert inspect.signature(lp.pack_leg).parameters["bfd_pack"].default is True
    assert inspect.signature(lp.pack_leg).parameters["max_cumulative_epochs"].default == 4

    # Stage 1A mix upgraded & AU web pinned to 0.5%
    assert lp.REGIME_MIXES["1a"] == {
        "web_english": 0.22,
        "knowledge_science": 0.24,
        "math_reasoning": 0.18,
        "code_engineering": 0.19,
        "enlightenment_prose": 0.11,
        "long_context": 0.00,
        "tool_agent_seeds": 0.02,
        "character_ethics": 0.04,
    }
    plan = lp.compute_source_token_plan("1a", 2_500_000_000)
    assert plan["au_web_share"] == pytest.approx(0.005, abs=1e-5)
    src_map = {s["source"]: s for s in plan["sources"]}
    assert sum(s["target_tokens"] for s in plan["sources"]) == 2_500_000_000
    for sec_sid in (
        "sec-nvd-cve-pd",
        "sec-mitre-attack-apache",
        "sec-owasp-ccbysa",
        "sec-ietf-security-rfcs",
        "sec-sigma-yara-rules",
        "cyber-arxiv-cc-by",
    ):
        assert src_map[sec_sid]["target_tokens"] > 0

    # Cumulative epoch resting: compact source (<5M est unique tokens) rested at epochs=2 in Stage 1A;
    # large source rested at epochs=4; sum(target_tokens) == total_tokens strictly preserved!
    source_bytes = {
        "tool-mcp-spec": 4_000_000,   # est_unique = 1M (<5M) -> compact cap = 2
        "sci-nist-pubs": 8_000_000,   # est_unique = 2M (<5M) -> compact cap = 2
        "dolma3-cranecode": 40_000_000_000,  # large -> cap = 4
    }
    prior_epochs = {
        "tool-mcp-spec": 2,      # rested!
        "sci-nist-pubs": 1,      # still active
        "dolma3-cranecode": 4,   # rested!
    }
    plan_rest = lp.compute_source_token_plan(
        "1a",
        2_500_000_000,
        source_bytes=source_bytes,
        prior_epochs=prior_epochs,
        max_cumulative_epochs=4,
        compact_stage1a_max_epochs=2,
    )
    rest_map = {s["source"]: s for s in plan_rest["sources"]}
    assert rest_map["tool-mcp-spec"]["target_tokens"] == 0
    assert rest_map["dolma3-cranecode"]["target_tokens"] == 0
    assert rest_map["sci-nist-pubs"]["target_tokens"] > 0
    assert set(plan_rest["cumulative_epoch_rested"]) == {"dolma3-cranecode", "tool-mcp-spec"}
    assert sum(s["target_tokens"] for s in plan_rest["sources"]) == 2_500_000_000

    # CLI dry-run verifies --bfd-pack default True and --no-bfd-pack opt-out
    res_on = subprocess.run(
        [sys.executable, str(ENGINE_ROOT / "scripts" / "pack_hargrave_library_dolma2.py"), "--leg", "2", "--regime", "1a", "--tokens", "2500000000", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    j_on = json.loads(res_on.stdout)
    assert j_on["bfd_pack"] is True

    res_off = subprocess.run(
        [sys.executable, str(ENGINE_ROOT / "scripts" / "pack_hargrave_library_dolma2.py"), "--leg", "2", "--regime", "1a", "--tokens", "2500000000", "--no-bfd-pack", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    j_off = json.loads(res_off.stdout)
    assert j_off["bfd_pack"] is False


def test_cammarata_per_layer_mhc_and_l18_metrics() -> None:
    torch.manual_seed(3)
    tok = _CharTok()

    # 20L model exposes both penultimate and L18 metrics!
    m20 = GPTExt(
        _make_cfg(
            layers=20,
            width=32,
            heads=2,
            kv_heads=2,
            head_dim=16,
            ext={"mhc": {"streams": 4, "sinkhorn_iters": 4}, "attn_res": {"block": 4}},
        )
    ).eval()
    st20 = compute_cammarata_brain_state(m20, tok, max_len=24, max_docs_per_domain=1)
    assert st20["mhc"] is not None
    assert "18" in st20["mhc"]["per_layer"]
    fm20 = st20["flat_metrics"]
    assert "cammarata_mhc_l18_stream_cosine_mean" in fm20
    assert "cammarata_mhc_penultimate_stream_cosine_mean" in fm20
    assert fm20["cammarata_mhc_l18_stream_cosine_mean"] == fm20["cammarata_mhc_penultimate_stream_cosine_mean"]
    assert "cammarata_l18_kurtosis_mean" in fm20

    # 4L model exposes penultimate (layer 2) but NOT L18
    m4 = GPTExt(
        _make_cfg(
            layers=4,
            width=32,
            heads=2,
            kv_heads=2,
            head_dim=16,
            ext={"mhc": {"streams": 4, "sinkhorn_iters": 4}, "attn_res": {"block": 2}},
        )
    ).eval()
    st4 = compute_cammarata_brain_state(m4, tok, max_len=24, max_docs_per_domain=1)
    assert "2" in st4["mhc"]["per_layer"]
    fm4 = st4["flat_metrics"]
    assert "cammarata_mhc_penultimate_stream_cosine_mean" in fm4
    assert "cammarata_mhc_l18_stream_cosine_mean" not in fm4
    assert "cammarata_l18_kurtosis_mean" not in fm4


def test_bench_ostrom_fp8_vs_bf16_smoke_cli() -> None:
    res = subprocess.run(
        [sys.executable, str(ENGINE_ROOT / "scripts" / "bench_ostrom_fp8_vs_bf16.py"), "--smoke"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(res.stdout)
    assert payload["profile"] == "smoke-4Lx64w-cpu"
    assert payload["recipes"]["bf16"]["status"] == "ok"
    assert payload["recipes"]["bf16"]["tok_per_sec"] > 0
    assert payload["recipes"]["bf16"]["loss_abs_diff_vs_bf16"] == 0.0
    assert payload["recommendation"] in ("bf16", "rowwise", "tensorwise")
