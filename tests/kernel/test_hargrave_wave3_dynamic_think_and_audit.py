"""Unit tests for Project Hargrave Wave 3 (Dynamic `<think>` + Round-2 Audit Upgrades: W3-1 through W3-4)."""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from nothingup.corpus.voltaire_swift_voice import (
    HargraveVoltaireSwiftSynthesizer,
    cosplay_violations,
    hargrave_leak_violations,
    slop_violations,
    validate_simpo_pair,
)
from nothingup.kernel import curriculum, rl_rewards
from nothingup.kernel.grpo_loss import GRPOConfig
from nothingup.kernel.spec import RunSpec
from nothingup.kernel.voyage_state import StepCursor

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_w3_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# W3-1: Dynamic <think> Reward Shaping, Config Parsing & Re-exports
# ---------------------------------------------------------------------------


def test_w3_1_dynamic_think_rewards_and_saturation_free_gradient() -> None:
    item_exact = {"task": "exact", "answer": "42"}

    # think_mode="never": direct zero-think scores 1.00, unnecessary <think> scores <= 0.88
    s_never_direct = rl_rewards.composite_reward(item_exact, "<answer>42</answer><end>", True, think_mode="never")
    s_never_think = rl_rewards.composite_reward(
        item_exact,
        "<think>Simple addition gives 42.</think><answer>42</answer><end>",
        True,
        think_mode="never",
    )
    assert s_never_direct == pytest.approx(1.00)
    assert s_never_think == pytest.approx(0.88)
    assert s_never_direct > s_never_think

    # think_mode="adaptive": easy prompt (both right) prefers direct zero-think (1.00 > 0.96) with zero clamp saturation
    s_adp_direct_ok = rl_rewards.composite_reward(item_exact, "<answer>42</answer><end>", True, think_mode="adaptive")
    s_adp_think_ok = rl_rewards.composite_reward(
        item_exact,
        "<think>Compute 6 * 7 = 42.</think><answer>42</answer><end>",
        True,
        think_mode="adaptive",
    )
    assert s_adp_direct_ok == pytest.approx(1.00)
    assert s_adp_think_ok == pytest.approx(0.96)
    assert s_adp_direct_ok > s_adp_think_ok

    # think_mode="adaptive": hard prompt (direct wrong -> concise <think> right) strongly rewards concise <think>
    s_adp_direct_wrong = rl_rewards.composite_reward(item_exact, "<answer>41</answer><end>", True, think_mode="adaptive")
    assert s_adp_direct_wrong == pytest.approx(0.10)
    assert s_adp_think_ok > s_adp_direct_wrong + 0.80

    # Overflowing & looping <think> strictly penalized below concise <think>
    spiral = " ".join(["wait let me double check"] * 30)
    s_adp_spiral = rl_rewards.composite_reward(
        item_exact,
        f"<think>{spiral}</think><answer>42</answer><end>",
        True,
        think_mode="adaptive",
    )
    assert s_adp_spiral < s_adp_think_ok - 0.30

    # think_mode="concise": concise <= 96-tok <think> gets 1.00 (no penalty), unclosed/looping gets penalized
    s_conc_ok = rl_rewards.composite_reward(
        item_exact,
        "<think>Check 6 * 7 = 42.</think><answer>42</answer><end>",
        True,
        think_mode="concise",
    )
    s_conc_unclosed = rl_rewards.composite_reward(
        item_exact,
        "<think>Still thinking about 6 * 7",
        True,
        think_mode="concise",
    )
    s_conc_loop = rl_rewards.composite_reward(
        item_exact,
        f"<think>{spiral}</think><answer>42</answer><end>",
        True,
        think_mode="concise",
    )
    assert s_conc_ok == pytest.approx(1.00)
    assert s_conc_unclosed < 0.10
    assert s_conc_loop < 0.65

    # think_mode="auto" task resolution rules
    assert rl_rewards.resolve_think_mode({}, "json_schema_strict", "auto") == "never"
    assert rl_rewards.resolve_think_mode({}, "tools", "auto") == "never"
    assert rl_rewards.resolve_think_mode({}, "ratings", "auto") == "never"
    assert rl_rewards.resolve_think_mode({}, "restraint", "auto") == "never"
    assert rl_rewards.resolve_think_mode({"expected_calls": []}, "multi_turn_tools", "auto") == "never"
    assert rl_rewards.resolve_think_mode({"expected_calls": [{"name": "a"}]}, "multi_turn_tools", "auto") == "never"
    assert (
        rl_rewards.resolve_think_mode({"expected_calls": [{"name": "a"}, {"name": "b"}]}, "multi_turn_tools", "auto")
        == "adaptive"
    )
    assert rl_rewards.resolve_think_mode({}, "if_constraints", "auto") == "adaptive"
    assert rl_rewards.resolve_think_mode({}, "math_boxed", "auto") == "concise"
    assert rl_rewards.resolve_think_mode({}, "python_exec", "auto") == "concise"
    # Item-level override beats default
    assert rl_rewards.resolve_think_mode({"think_mode": "never"}, "math_boxed", "concise") == "never"

    # Legacy composite_reward(..., think_mode=None) remains 100% backward-compatible
    s_legacy_no_cap = rl_rewards.composite_reward(
        item_exact,
        "<think>Anything concise here.</think><answer>42</answer><end>",
        True,
        think_mode=None,
        max_think_tokens=None,
    )
    assert s_legacy_no_cap == pytest.approx(1.00)

    # grpo_torch re-exports & GRPOConfig defaults
    torch = pytest.importorskip("torch")  # noqa: F841
    from nothingup.kernel import grpo_torch

    assert grpo_torch.reward_dynamic_think is rl_rewards.reward_dynamic_think
    assert grpo_torch.resolve_think_mode is rl_rewards.resolve_think_mode
    assert grpo_torch.THINK_MODES == rl_rewards.THINK_MODES
    assert grpo_torch.DEFAULT_TASK_THINK_MODE == rl_rewards.DEFAULT_TASK_THINK_MODE
    cfg = GRPOConfig()
    assert cfg.think_mode is None
    assert cfg.unnecessary_think_penalty == pytest.approx(0.12)
    assert cfg.concise_efficiency_bonus == pytest.approx(0.04)


def test_w3_1_rlspec_dynamic_think_validation() -> None:
    base = {
        "name": "rl-dthink-spec-test",
        "data": {"mix": {"az://bucket/x": 1.0}},
        "model": {"family": "gpt", "preset": "400k", "layers": 2, "width": 64, "heads": 4, "context": 64},
        "optim": {"name": "adamw", "lr": 1e-5, "betas": [0.9, 0.95], "weight_decay": 0.01, "batch_tokens": 128},
        "rl": {
            "mode": "grpo",
            "steps": 10,
            "think_mode": "adaptive",
            "max_think_tokens": 96,
            "think_overflow_penalty": 0.25,
            "think_loop_penalty": 0.35,
            "unnecessary_think_penalty": 0.12,
            "concise_efficiency_bonus": 0.04,
        },
    }
    parsed = RunSpec.from_dict(base)
    parsed.check_backend("torch")
    assert parsed.rl is not None
    assert parsed.rl.think_mode == "adaptive"
    assert parsed.rl.unnecessary_think_penalty == pytest.approx(0.12)
    assert parsed.rl.concise_efficiency_bonus == pytest.approx(0.04)

    for bad_field, bad_val in (
        ("think_mode", "always_ramble"),
        ("unnecessary_think_penalty", 0.9),
        ("concise_efficiency_bonus", 0.5),
        ("think_overflow_penalty", -0.1),
    ):
        bad = {**base, "rl": {**base["rl"], bad_field: bad_val}}
        with pytest.raises(ValidationError):
            RunSpec.from_dict(bad)


def test_w3_1_dynamic_think_dpo_pairs_quality_and_balance() -> None:
    synth = HargraveVoltaireSwiftSynthesizer()
    pairs = synth.generate_dynamic_think_dpo_pairs(seed=20261231, limit=40)
    assert len(pairs) == 40
    # Deterministic across repeated calls
    assert pairs == synth.generate_dynamic_think_dpo_pairs(seed=20261231, limit=40)

    seen_keys: set[tuple[str, str, str]] = set()
    n_direct = 0
    n_impulsive = 0
    n_loop = 0
    for pair in pairs:
        key = (pair["prompt"], pair["chosen"], pair["rejected"])
        assert key not in seen_keys
        seen_keys.add(key)
        assert pair["chosen"] != pair["rejected"]
        assert validate_simpo_pair(pair, profile="hargrave") == []
        chosen = pair["chosen"]
        assert slop_violations(chosen) == []
        assert cosplay_violations(chosen) == []
        assert hargrave_leak_violations(chosen) == []
        assert chosen.count("<think>") == chosen.count("</think>")

        c = pair["contrast"]
        if c == "direct_vs_unnecessary_think":
            n_direct += 1
            assert "<think>" not in chosen
            assert "<think>" in pair["rejected"] and "</think>" in pair["rejected"]
        elif c == "concise_think_vs_impulsive_wrong":
            n_impulsive += 1
            assert "<think>" in chosen and "<think>" not in pair["rejected"]
            # Answer after </think> must strictly differ from the impulsive wrong rejected answer (e.g. speed==60)
            chosen_ans = chosen.split("</think>", 1)[1]
            assert chosen_ans != pair["rejected"]
        elif c == "concise_think_vs_loop_spiral":
            n_loop += 1
            assert "<think>" in chosen and "<think>" in pair["rejected"]
            rej_spans = re.findall(r"<think>(.*?)</think>", pair["rejected"], re.DOTALL)
            assert rej_spans
            rej_est = max(len(rej_spans[0].split()), int(math.ceil(len(rej_spans[0]) / 3.6)))
            assert rej_est > 110
        else:
            raise AssertionError(f"unexpected contrast {c!r}")

        if "<think>" in chosen:
            spans = re.findall(r"<think>(.*?)</think>", chosen, re.DOTALL)
            assert len(spans) == 1
            est = max(len(spans[0].split()), int(math.ceil(len(spans[0]) / 3.6)))
            assert est <= 90

    assert n_direct == 20
    assert (n_impulsive + n_loop) == 20
    assert n_impulsive > 0 and n_loop > 0


# ---------------------------------------------------------------------------
# W3-2: 9 New Commercial-Clean Sources, <=1.0x Epoch Cap & Parallel Priming
# ---------------------------------------------------------------------------


def test_w3_2_new_sources_licences_epoch_cap_and_prime() -> None:
    lp = _load_script("pack_hargrave_library_dolma2")

    expected_new = {
        "common-pile-pressbooks": "cc-by-sa",
        "common-pile-libretexts": "cc-by-sa",
        "kno-wikibooks": "cc-by-sa-4.0",
        "kno-wikiversity": "cc-by-sa-4.0",
        "common-pile-oercommons": "cc-by-sa",
        "wikipedia-simple": "cc-by-sa-4.0",
        "oireachtas": "cc-by-4.0",
        "ni-assembly": "ogl-3.0",
        "for-open-peer-review": "cc-by",
    }
    all_pillar_sids = {sid for src_map in lp.PILLAR_SOURCES.values() for sid in src_map}
    assert len(all_pillar_sids) == 113
    assert "common-pile-youtube" not in all_pillar_sids

    # Intra-pillar weights sum cleanly to 1.0 (modulo floating point)
    for pname, smap in lp.PILLAR_SOURCES.items():
        assert sum(smap.values()) == pytest.approx(1.0, abs=1e-4), pname

    for sid, lic in expected_new.items():
        assert sid in all_pillar_sids
        assert lp.VERIFIED_SOURCE_LICENCES[sid] == lic
        ok, why = lp.validate_source_commercial(sid, lic)
        assert ok is True, (sid, lic, why)

    # Tiny sources strictly capped at <= 1.0x unique tokens while preserving exact total_tokens
    total_toks = 2_500_000_000
    huge_bytes = 200 * 10**9
    source_bytes = {sid: huge_bytes for sid in all_pillar_sids}
    source_bytes["uk-hansard-lords-russell"] = 60_000      # ~15K unique tokens
    source_bytes["char-moral-reasoning"] = 220_000          # ~55K unique tokens
    source_bytes["char-intl-human-rights"] = 100_000        # ~25K unique tokens
    source_bytes["char-authors-explained"] = 100_000        # ~25K unique tokens

    plan = lp.compute_source_token_plan(
        "1a",
        total_toks,
        source_bytes=source_bytes,
        max_source_epochs_per_leg=1.0,
    )
    assert plan["licence_gate_ok"] is True
    assert sum(s["target_tokens"] for s in plan["sources"]) == total_toks
    by_sid = {s["source"]: s for s in plan["sources"]}
    for tiny in (
        "uk-hansard-lords-russell",
        "char-moral-reasoning",
        "char-intl-human-rights",
        "char-authors-explained",
    ):
        ent = by_sid[tiny]
        assert ent["epoch_capped"] is True
        assert ent["est_epochs"] <= 1.0
        assert ent["target_tokens"] <= source_bytes[tiny] // 4

    # _SourceReader.prime() never drops the first batch
    def _gen():
        yield ["doc-a", "doc-b"]
        yield ["doc-c"]

    reader = lp._SourceReader(_gen(), ocr_filter=False)
    reader.prime()
    reader.prime()  # idempotent when buffer non-empty
    assert [reader.next_doc() for _ in range(4)] == ["doc-a", "doc-b", "doc-c", None]


# ---------------------------------------------------------------------------
# W3-3: Strided MTP (constant-shape, mtp=1 fast path & mtp=2, validation)
# ---------------------------------------------------------------------------


def test_w3_3_strided_mtp_loss_and_spec_wiring() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models import components
    from nothingup.kernel.models.gpt_torch_ext import GPTExt
    from nothingup.kernel.models.registry import GPTConfig

    for depth in (1, 2):
        ext = components.encode(
            components.ext_switches(
                {"ffn_ratio": 2.0, "feed_forward": "swiglu", "norm": "rmsnorm", "mtp": depth}
            )
        )
        cfg = GPTConfig(layers=2, width=32, heads=4, vocab=64, context=32, positions="nope", ext=ext)
        torch.manual_seed(13 + depth)
        model = GPTExt(cfg)
        h = torch.randn(2, 17, 32, requires_grad=True)
        y = torch.randint(0, 64, (2, 17), dtype=torch.long)

        for off in (0, 1, 2, 3):
            model.zero_grad(set_to_none=True)
            loss = model.mtp_loss(h, y, token_frac=0.25, step_offset=off)
            assert torch.isfinite(loss) and float(loss.item()) > 0.0
            loss.backward()
            assert model.mtp_heads[0].proj.weight.grad is not None
            assert model.mtp_heads[0].proj.weight.grad.abs().sum().item() > 0.0
            assert model.tok.weight.grad is not None
            assert model.tok.weight.grad.abs().sum().item() > 0.0

        # Tiny sequence T < stride falls back cleanly to stride=1
        h_tiny = torch.randn(1, 3, 32)
        y_tiny = torch.randint(0, 64, (1, 3), dtype=torch.long)
        assert torch.isfinite(model.mtp_loss(h_tiny, y_tiny, token_frac=0.25, step_offset=2))

        # All-ignored mask returns finite zero without NaN
        mask_zero = torch.zeros_like(y)
        l_zero = model.mtp_loss(h, y, loss_mask=mask_zero, token_frac=0.25, step_offset=0)
        assert torch.isfinite(l_zero) and float(l_zero.item()) == 0.0

        # Invalid token_frac rejected
        for bad_tf in (0.0, -0.25, 1.5):
            with pytest.raises(ValueError, match="token_frac"):
                model.mtp_loss(h, y, token_frac=bad_tf)

    # Spec, CurriculumController, StepCursor & continue-leg wiring
    pb = _load_script("make_hargrave_phaseb_bicameral")
    leg1 = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=1,
        regime="1a",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
        tokens=2_500_000_000,
    )
    RunSpec.from_dict(leg1).check_backend("torch")
    assert leg1["optim"]["mtp_token_frac"] == 0.25
    assert leg1["phases"][0]["mtp_token_frac"] == 0.25

    ctrl = curriculum.CurriculumController.from_spec(leg1, total_steps=100, tokens_per_step=524_288)
    assert ctrl.phases[0].mtp_token_frac == 0.25
    assert StepCursor().mtp_token_frac == 1.0

    # Phase B specs stay clean without mtp_token_frac
    pb_specs = pb.build_phaseb_specs()
    assert "mtp_token_frac" not in pb_specs["phaseb-synthesis"]["optim"]


# ---------------------------------------------------------------------------
# W3-4: Early MTP Sunset Gate & Stage 3A-3D / Plan Upgrades
# ---------------------------------------------------------------------------


def test_w3_4_early_mtp_sunset_and_stage3_dynamic_think_plan() -> None:
    rg = _load_script("run_hargrave_review_gate")
    assert rg.EARLY_MTP_SUNSET_B == 12.5

    rep_early = rg.evaluate_5q_gate(
        {"blimp": 0.78, "mmlu": 0.38, "bbh": 0.40},
        regime="1a",
        tokens_b=7.55,
        leg_tokens_b=2.5,
        next_leg=3,
    )
    assert rep_early["questions"]["Q3_shift_1a_to_1b"]["early_mtp_sunset"] is False
    assert rep_early["recommended_mtp_weight"] == 0.1
    assert rep_early["recommended_mtp_token_frac"] == 0.25

    rep_sunset = rg.evaluate_5q_gate(
        {"blimp": 0.80, "mmlu": 0.42, "bbh": 0.44},
        regime="1a",
        tokens_b=12.55,
        leg_tokens_b=2.5,
        next_leg=5,
    )
    assert rep_sunset["questions"]["Q3_shift_1a_to_1b"]["early_mtp_sunset"] is True
    assert rep_sunset["recommended_mtp_weight"] == 0.0
    assert rep_sunset["recommended_mtp_token_frac"] == 1.0
    assert "12.5B" in rep_sunset["questions"]["Q3_shift_1a_to_1b"]["reason"]
    assert "mtp_weight=0.0" in rg.format_gate_markdown(rep_sunset)

    pb = _load_script("make_hargrave_phaseb_bicameral")
    bundle = pb.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    assert bundle["stage3a_gkd_whisper_config"]["audit_schema_id"] == "ostrom_audit_v1"
    assert bundle["stage3a_gkd_whisper_config"]["contrastive_whisper_watchdog_alert_gamma"] == 0.0
    assert bundle["stage3a_gkd_whisper_config"]["dynamic_think_mix"] == {
        "concise_think_hard_reasoning_share": 0.56,
        "direct_zero_think_share": 0.44,
        "max_think_tokens": 768,
        "tier1_max_think_tokens": 96,
        "tier2_max_think_tokens": 512,
        "tier2_math_max_think_tokens": 768,
    }
    assert sum(bundle["kl_dpo_config"]["pair_mix"].values()) == pytest.approx(1.0)
    assert bundle["kl_dpo_config"]["pair_mix"]["watchdog_when2alert_and_evidence_status"] == 0.22
    assert bundle["kl_dpo_config"]["pair_mix"]["watchdog_anti_persuasion_and_cyber"] == 0.18
    assert bundle["kl_dpo_config"]["pair_mix"]["safety_calibration_and_dynamic_think"] == 0.15
    assert bundle["kl_dpo_config"]["max_length"] == 4096
    assert bundle["kl_dpo_config"]["target_pairs"] == 20_000
    assert bundle["grpo_config"]["steps"] == 1000
    assert "watchdog_audit" in bundle["grpo_config"]["verifiers"]
    assert "cruxeval_trace" in bundle["grpo_config"]["verifiers"]
    assert "micro_swe_patch" in bundle["grpo_config"]["verifiers"]
    assert bundle["grpo_config"]["think_mode"] == "adaptive"
    assert bundle["grpo_config"]["max_think_tokens"] == 768
    assert bundle["grpo_config"]["think_tiers"] == {
        "tier0_never": 0,
        "tier1_adaptive": 96,
        "tier2_code_swe_concise": 512,
        "tier2_math_concise": 768,
        "tier2_concise": 512,
    }
    assert bundle["grpo_config"]["decontamination"] == "DecontaminatorV10"
    assert bundle["grpo_config"]["when2call_ratio"] == "1:1:1"
    assert len(bundle["grpo_config"]["curriculum_phases"]) == 2
    assert bundle["wise_ft_gate_config"]["merge_modes"] == ["linear", "ties"]
    assert bundle["wise_ft_gate_config"]["stage2_base_anchor_grid"] == [0.0, 0.05, 0.10, 0.15]
    assert bundle["webgpu_q4_config"]["requires_export_mhc_attnres_hook"] is True

    plan = pb.build_flagship_plan()
    assert plan["ok"] is True
    assert plan["under_500_usd"] is True
    assert plan["estimated_total_incl_phaseb_usd"] < 500.0
    assert "104 commercial-clean" in plan["corpus_packer"]
