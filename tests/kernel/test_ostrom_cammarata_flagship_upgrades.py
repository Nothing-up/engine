"""Unit tests for the 4 zero-restart Cammarata / Ostrom-Synthesis Flagship upgrades."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nothingup.interpretability import (
    compute_cammarata_brain_state,
    evaluate_prompt_choice_crystallization,
    evaluate_rlvr_crystallization_gate,
)
from nothingup.kernel import step_torch
from nothingup.kernel.curriculum import CurriculumController
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt

ENGINE_ROOT = Path(__file__).resolve().parents[2]


def _load_script(stem: str):
    p = ENGINE_ROOT / "scripts" / f"{stem}.py"
    name = f"_test_cam_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    sp = importlib.util.spec_from_file_location(name, p)
    assert sp is not None and sp.loader is not None
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


class _CharTok:
    """Minimal deterministic byte-level tokenizer for CPU tests."""

    vocab_size = 128

    def encode(self, text: str) -> list[int]:
        return [min(127, max(1, b % 127)) for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="ignore")


def _make_cfg(
    *,
    vocab: int = 128,
    context: int = 64,
    layers: int = 4,
    width: int = 64,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 16,
    feed_forward: str = "swiglu",
    ext: dict | None = None,
):
    ext_dict = copy.deepcopy(ext) if ext else {}
    if ext_dict:
        ext_dict = components.ext_switches(
            {
                "layers": layers,
                "width": width,
                "positions": "nope",
                "feed_forward": feed_forward,
                "heads": heads,
                "kv_heads": kv_heads,
                **ext_dict,
            }
        )
    return SimpleNamespace(
        vocab=vocab,
        context=context,
        layers=layers,
        width=width,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        norm="rmsnorm",
        positions="nope",
        feed_forward=feed_forward,
        qk_norm=True,
        value_residual=False,
        loop=1,
        ext=components.encode(ext_dict),
    )


# ---------------------------------------------------------------------------
# 1. Deliverable 1a: torch.compile-safe deadzone ramp (zero recompiles!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ff_kind", ["swiglu", "moe"])
def test_torch_compile_deadzone_ramp_zero_recompiles(ff_kind: str) -> None:
    torch.manual_seed(7)
    ext = {
        "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
        "attn_res": {"block": 2},
    }
    if ff_kind == "moe":
        ext["moe"] = {"experts": 4, "top_k": 2, "shared_experts": 1, "expert": "relu2", "dispatch": "dense"}
    cfg = _make_cfg(layers=4, width=64, heads=4, kv_heads=2, head_dim=16, feed_forward=ff_kind, ext=ext)
    model = GPTExt(cfg)
    base_sd_keys = list(model.state_dict().keys())

    # Confirm non-persistent _deadzone_tau_buf never pollutes state_dict()
    assert not any("_deadzone_tau_buf" in k for k in base_sd_keys)

    compile_count = 0

    def _counting_backend(gm, _example_inputs):
        nonlocal compile_count
        compile_count += 1
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(model, backend=_counting_backend)
    tok = torch.randint(1, 128, (2, 12))

    taus = [0.0, 0.01, 0.02, 0.03, 0.05, 0.10]
    counts_by_tau: list[int] = []
    logits_by_tau: list[torch.Tensor] = []

    for tau in taus:
        model.set_ffn_deadzone(tau, "soft")
        out_e = model(tok)
        out_c = compiled(tok)
        assert (out_e - out_c).abs().max().item() < 1e-5, f"Mismatch at tau={tau}"
        logits_by_tau.append(out_c.detach().clone())
        counts_by_tau.append(compile_count)

    # First transition (0.0 -> 0.01) may compile at most once; subsequent tau changes MUST cause ZERO recompiles!
    assert counts_by_tau[1] - counts_by_tau[0] <= 1
    assert counts_by_tau[-1] == counts_by_tau[1], f"Unexpected recompiles across tau ramp: {counts_by_tau}"
    # Outputs must actually change with tau
    assert (logits_by_tau[-1] - logits_by_tau[0]).abs().max().item() > 1e-4

    # Finite gradients & bf16 safety
    model.set_ffn_deadzone(0.05, "hard_ste")
    loss = model(tok).pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model_bf16 = model.to(torch.bfloat16)
    assert model_bf16.layers[0].mlp._deadzone_tau_buf.dtype == torch.float32
    assert list(model_bf16.state_dict().keys()) == base_sd_keys

    # Meta -> to_empty safety check on FFN._apply
    if ff_kind == "swiglu":
        meta_m = model_bf16.layers[0].mlp.to(device="meta")
        assert meta_m._deadzone_tau_buf.is_meta
        assert meta_m._deadzone_tau_buf.dtype == torch.float32
        restored = meta_m.to_empty(device="cpu")
        assert restored._deadzone_tau_buf.dtype == torch.float32


# ---------------------------------------------------------------------------
# 2. Deliverable 1b: Stage 2 & Cooldown Probe deadzone ramp specs
# ---------------------------------------------------------------------------


def test_cooldown_probe_and_flagship_stage2_deadzone_specs() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    # Default cooldown probe unchanged (1 phase, no deadzone)
    p_def = pb.build_cooldown_probe_spec(
        finalist="phaseb-synthesis",
        probe_tag="def",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
        tokens=2_000_000_000,
    )
    assert len(p_def["phases"]) == 1
    assert "ffn_deadzone_tau" not in p_def["phases"][0]

    # Opt-in 2-step ramp (0.01 -> 0.02 over final 20%)
    p_ramp = pb.build_cooldown_probe_spec(
        finalist="phaseb-synthesis",
        probe_tag="dz",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
        tokens=12_000_000_000,
        deadzone_tau=(0.01, 0.02),
        deadzone_mode="soft",
        deadzone_final_frac=0.20,
    )
    rep = pb.validate_specs({"probe-dz": p_ramp}, smoke=False)
    assert rep["ok"] is True, rep["errors"]
    step_torch.refuse_unsupported(p_ramp)
    ph = p_ramp["phases"]
    assert len(ph) == 3
    assert ph[0]["ffn_deadzone_tau"] == 0.0 and ph[0]["lr_scale"][0] == 1.0
    assert ph[1]["ffn_deadzone_tau"] == 0.01 and ph[1]["lr_scale"][0] == ph[0]["lr_scale"][1]
    assert ph[2]["ffn_deadzone_tau"] == 0.02 and ph[2]["lr_scale"][0] == ph[1]["lr_scale"][1]
    assert ph[2]["lr_scale"][1] == 0.05
    ctrl = CurriculumController.from_spec(p_ramp, total_steps=22888, tokens_per_step=524_288)
    assert [p.ffn_deadzone_tau for p in ctrl.phases] == [0.0, 0.01, 0.02]

    # Flagship Stage 2 opt-in deadzone ramp & rlvr_crystallization_gate config (Charter v3.5.1 adds 1B 8K warmup phase)
    bundle_def = pb.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    def_ph = bundle_def["runs"]["stage2-synthesis-8k-kd"]["phases"]
    assert len(def_ph) == 2
    assert def_ph[0]["name"] == "stage2-8k-ctx-warmup"
    assert def_ph[0]["until_tokens"] == 1_000_000_000
    assert def_ph[1]["until_tokens"] == 12_000_000_000
    assert "rlvr_crystallization_gate" in bundle_def["wise_ft_gate_config"]
    assert bundle_def["wise_ft_gate_config"]["rlvr_crystallization_gate"]["quantiles"] == [0.50, 0.90]

    bundle_dz = pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage2_deadzone_ramp=(0.01, 0.02),
        stage2_deadzone_mode="soft",
        stage2_deadzone_final_frac=0.20,
    )
    assert pb.validate_specs(bundle_dz["runs"], smoke=False)["ok"] is True
    s2_ph = bundle_dz["runs"]["stage2-synthesis-8k-kd"]["phases"]
    assert len(s2_ph) == 4
    assert s2_ph[0]["name"] == "stage2-8k-ctx-warmup"
    assert [p["ffn_deadzone_tau"] for p in s2_ph[1:]] == [0.0, 0.01, 0.02]
    assert s2_ph[1]["lr_scale"][1] == pytest.approx(0.24, abs=1e-3)
    assert s2_ph[2]["lr_scale"][1] == pytest.approx(0.145, abs=1e-3)
    assert s2_ph[3]["lr_scale"][1] == 0.05

    # Stage 1A / 1B continue-leg MUST NOT enable deadzone
    leg1a = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis", leg=1, regime="1a", parent_run="r", parent_step=100, tokens=2_500_000_000
    )
    assert "ffn_deadzone_tau" not in leg1a["phases"][0]


# ---------------------------------------------------------------------------
# 3. Deliverable 2: compute_cammarata_brain_state + review gate integration
# ---------------------------------------------------------------------------


def test_cammarata_brain_state_synthesis_and_plain_and_gate_md() -> None:
    rg = _load_script("run_hargrave_review_gate")
    tok = _CharTok()

    # (a) Ostrom-Synthesis-like (mHC + AttnRes + SwiGLU)
    torch.manual_seed(11)
    syn = GPTExt(
        _make_cfg(
            layers=4,
            width=64,
            heads=4,
            kv_heads=2,
            head_dim=16,
            feed_forward="swiglu",
            ext={"mhc": {"streams": 4, "sinkhorn_iters": 8}, "attn_res": {"block": 2}},
        )
    ).eval()
    sample = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        before = syn(sample).clone()
    st_syn = compute_cammarata_brain_state(syn, tok, max_len=64, max_docs_per_domain=2)
    with torch.no_grad():
        after = syn(sample).clone()
    # Exact unconditional hook/patch restoration
    assert (before - after).abs().max().item() == 0.0
    assert st_syn["kurtosis_mean"] >= 0.0 and torch.isfinite(torch.tensor(st_syn["kurtosis_mean"]))
    assert 0.0 <= st_syn["f_rel10"] <= 1.0
    assert 0.0 <= st_syn["domain_entropy"] <= 1.0
    assert 0.30 <= st_syn["q50_zeroed_frac"] <= 0.70
    assert st_syn["attn_res"] is not None
    assert st_syn["mhc"] is not None
    assert "cammarata_mhc_stream_cosine_mean" in st_syn["flat_metrics"]
    assert "cammarata_attn_res_entropy" in st_syn["flat_metrics"]

    # (b) Plain GPTExt (no AttnRes, no mHC)
    plain = GPTExt(_make_cfg(layers=2, width=32, heads=2, kv_heads=2, head_dim=16, feed_forward="swiglu")).eval()
    st_pl = compute_cammarata_brain_state(plain, tok, max_len=48, max_docs_per_domain=2)
    assert st_pl["attn_res"] is None and st_pl["mhc"] is None
    assert "cammarata_attn_res_entropy" not in st_pl["flat_metrics"]
    assert "cammarata_mhc_stream_cosine_mean" not in st_pl["flat_metrics"]

    # (c) evaluate_5q_gate & format_gate_markdown with & without cammarata_* keys
    rep_no = rg.evaluate_5q_gate({"blimp": 0.75}, tokens_b=7.55, leg_tokens_b=2.5, next_leg=2)
    assert rep_no["cammarata_brain_state"] is None
    assert "Cammarata Brain-State Telemetry" not in rg.format_gate_markdown(rep_no)

    prev_m = {"blimp": 0.70, **{k: v * 0.95 for k, v in st_syn["flat_metrics"].items()}}
    cur_m = {"blimp": 0.75, **st_syn["flat_metrics"]}
    rep_yes = rg.evaluate_5q_gate(cur_m, previous=prev_m, tokens_b=7.55, leg_tokens_b=2.5, next_leg=2)
    assert rep_yes["cammarata_brain_state"] is not None
    md = rg.format_gate_markdown(rep_yes)
    assert "## Cammarata Brain-State Telemetry" in md
    assert "Delta vs Prev" in md


# ---------------------------------------------------------------------------
# 4. Deliverable 3: compute_learnability_mix_recommendation
# ---------------------------------------------------------------------------


def test_learnability_mix_recommendation_bounds_and_packer_compat() -> None:
    rg = _load_script("run_hargrave_review_gate")
    lp = _load_script("pack_hargrave_library_dolma2")

    # Baseline-only (previous=None)
    r0 = rg.compute_learnability_mix_recommendation({"val_bpb_web_english": 1.35}, next_regime="1a")
    assert r0["status"] == "baseline_only"
    assert r0["mix_override"] == rg.DEFAULT_1A_MIX

    # Active paired Stage 1A update with regressing code_engineering & watchdog protection
    prev = {
        "val_bpb_web_english": 1.40,
        "val_bpb_knowledge_science": 1.45,
        "val_bpb_math_reasoning": 1.30,
        "val_bpb_code_engineering": 1.10,
        "val_bpb_enlightenment_prose": 1.50,
        "val_bpb_character_ethics": 1.35,
        "val_bpb_watchdog": 1.25,
    }
    cur = {
        "val_bpb_web_english": 1.38,          # modest drop
        "val_bpb_knowledge_science": 1.32,    # big drop -> should gain weight!
        "val_bpb_math_reasoning": 1.22,       # strong drop
        "val_bpb_code_engineering": 1.12,     # regressed! -> forgetting_alerts, pinned >= base!
        "val_bpb_enlightenment_prose": 1.49,  # slow drop
        "val_bpb_character_ethics": 1.30,     # solid drop
        "val_bpb_watchdog": 1.27,             # regressed! -> watchdog_protected!
    }
    rec = rg.compute_learnability_mix_recommendation(
        cur, previous=prev, next_regime="1a", leg_tokens_b=2.5, next_leg=2, next_leg_tokens_b=2.5
    )
    assert rec["status"] == "ready"
    mo = rec["mix_override"]
    assert "watchdog" not in mo
    assert abs(sum(mo.values()) - 1.0) < 1e-6
    assert mo["long_context"] == 0.0 and mo["tool_agent_seeds"] > 0.0
    assert mo["web_english"] >= 0.08
    assert mo["character_ethics"] >= rg.DEFAULT_1A_MIX["character_ethics"]
    assert "code_engineering" in rec["forgetting_alerts"]
    assert mo["code_engineering"] >= rg.DEFAULT_1A_MIX["code_engineering"]
    assert rec["watchdog_protected"] is True
    assert mo["knowledge_science"] > rg.DEFAULT_1A_MIX["knowledge_science"]
    assert "--mix-override" in rec["pack_command"]
    assert rec["floors_applied"]["au_web_share_protected"] == 0.005
    for p, w in mo.items():
        assert abs(w - rg.DEFAULT_1A_MIX[p]) <= 0.05 + 1e-6

    # Adversarial feasibility: all active domains regressing + custom character_ethics=0.02
    custom_mix = {**rg.DEFAULT_1A_MIX, "character_ethics": 0.02, "web_english": 0.31}
    prev_adv = {
        "val_bpb_web_english": 1.30,
        "val_bpb_knowledge_science": 1.30,
        "val_bpb_math_reasoning": 1.20,
        "val_bpb_code_engineering": 1.10,
        "val_bpb_enlightenment_prose": 1.40,
        "val_bpb_character_ethics": 1.25,
    }
    cur_adv = {k: v + 0.05 for k, v in prev_adv.items()}
    rec_adv = rg.compute_learnability_mix_recommendation(
        cur_adv, previous=prev_adv, next_regime="1a", base_mix=custom_mix
    )
    assert abs(sum(rec_adv["mix_override"].values()) - 1.0) < 1e-6
    assert rec_adv["mix_override"]["web_english"] >= 0.08
    assert rec_adv["mix_override"]["character_ethics"] >= 0.03
    lp.resolve_pillar_mix("1a", mix_override=rec_adv["mix_override"], normalize=False)

    # evaluate_5q_gate preserves custom current_mix when staying in same regime
    rep_custom = rg.evaluate_5q_gate(
        cur_adv, previous=prev_adv, regime="1a", tokens_b=7.55, leg_tokens_b=2.5, next_leg=2, current_mix=custom_mix
    )
    assert "--mix-override" in rg.format_gate_markdown(rep_custom)

    # Must validate cleanly against pack_hargrave_library_dolma2.resolve_pillar_mix(..., normalize=False)
    resolved = lp.resolve_pillar_mix("1a", mix_override=mo, normalize=False)
    assert abs(sum(resolved.values()) - 1.0) < 1e-6
    plan = lp.compute_source_token_plan("1a", 2_500_000_000, mix_override=mo)
    assert len(plan) > 0


# ---------------------------------------------------------------------------
# 5. Deliverable 4: RLVR Diamond-Crystallization Gate
# ---------------------------------------------------------------------------


def test_rlvr_crystallization_gate_verdicts_and_prompt_choice() -> None:
    torch.manual_seed(23)
    model = GPTExt(_make_cfg(layers=2, width=32, heads=2, kv_heads=2, head_dim=16, feed_forward="swiglu")).eval()
    cal = [torch.randint(1, 128, (2, 10))]

    # PASS / WARN / FAIL deterministic checks
    def _make_mock_fn(drop50: float, drop90: float):
        calls = 0

        def _fn(_m):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"acc": 0.90}
            if calls == 2:
                return {"acc": 0.90 - drop50}
            return {"acc": 0.90 - drop90}

        return _fn

    assert evaluate_rlvr_crystallization_gate(model, _make_mock_fn(0.01, 0.03), cal)["verdict"] == "PASS"
    assert evaluate_rlvr_crystallization_gate(model, _make_mock_fn(0.01, 0.08), cal)["verdict"] == "WARN"
    assert evaluate_rlvr_crystallization_gate(model, _make_mock_fn(0.05, 0.08), cal)["verdict"] == "FAIL"

    # Empty calibration_batches must raise ValueError (no silent false PASS!)
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_rlvr_crystallization_gate(model, _make_mock_fn(0.0, 0.0), [])

    # Exception safety: hooks MUST be removed even if eval_fn raises!
    def _boom(_m):
        if _boom.n == 1:
            _boom.n += 1
            raise RuntimeError("boom")
        _boom.n += 1
        return {"acc": 0.5}

    _boom.n = 0
    with pytest.raises(RuntimeError, match="boom"):
        evaluate_rlvr_crystallization_gate(model, _boom, cal)
    assert all(len(m.down._forward_pre_hooks) == 0 for m in (model.layers[0].mlp, model.layers[1].mlp))

    # Prompt-choice crystallization end-to-end
    tok = _CharTok()
    items = [
        {"prompt": "Check status: ", "choices": ["ok", "fail"], "label": 0, "task": "watchdog_audit"},
        {"prompt": "Call tool: ", "choices": ["read_file", "none"], "label": 1, "task": "mcp_tool_choice"},
    ]
    pc = evaluate_prompt_choice_crystallization(model, tok, items, max_len=64)
    assert pc["verdict"] in ("PASS", "WARN", "FAIL")
    assert pc["n_items"] == 2
    assert "overall_acc" in pc["baseline"]
    assert "task_watchdog_audit_acc" in pc["baseline"]
    assert "task_mcp_tool_choice_acc" in pc["baseline"]
    assert 0.30 <= pc["quantiles"]["0.50"]["zeroed_frac"] <= 0.70
    assert 0.75 <= pc["quantiles"]["0.90"]["zeroed_frac"] <= 0.99
