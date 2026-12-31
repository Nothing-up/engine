"""Unit tests for Hargrave Phase B Option A & Flagship Logos / Poiesis (Workstreams 1-5).

Guarded with `pytest.importorskip("torch")` so the 512 MiB torch-less Linux CI container skips cleanly.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel.models import components, registry  # noqa: E402
from nothingup.kernel.spec import RunSpec, UnsupportedSpec  # noqa: E402
from nothingup.kernel.step_torch import (  # noqa: E402
    AdamW,
    adamw_weight_decay,
    is_muon_matrix,
    refuse_unsupported,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_attn_forget_bias_half_lives_init_preservation_and_legacy_parity() -> None:
    """Verify multi-scale half-life logit bias, _init preservation, and bias=False legacy parity."""
    # 1. With attn_forget_bias enabled: exact log-spaced half-lives 16..4096
    m_bias = registry.build(
        "gpt",
        "400k",
        128,
        32,
        "nope",
        backend="torch",
        kv_heads=2,
        layers=2,
        width=64,
        heads=4,
        head_dim=16,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
        attn_forget_gate=True,
        attn_forget_bias={"min_half_life": 16.0, "max_half_life": 4096.0},
    )
    bias = m_bias.layers[0].attn.forget_proj.bias
    assert bias is not None and bias.shape == (4,)
    log_keep = F.logsigmoid(bias.detach().float())
    torch.testing.assert_close(log_keep[0], torch.tensor(-math.log(2.0) / 16.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(log_keep[-1], torch.tensor(-math.log(2.0) / 4096.0), atol=1e-5, rtol=1e-5)
    # Strictly increasing keep probabilities (shorter -> longer half-life)
    assert all(float(log_keep[i]) < float(log_keep[i + 1]) for i in range(3))

    # Re-running GPTExt._init() must NEVER zero out forget_proj.bias
    before = bias.detach().clone()
    m_bias._init()
    torch.testing.assert_close(m_bias.layers[0].attn.forget_proj.bias, before, atol=0.0, rtol=0.0)

    # 2. Legacy default (attn_forget_bias omitted/False): NO forget_proj.bias key!
    m_legacy = registry.build(
        "gpt",
        "400k",
        128,
        32,
        "nope",
        backend="torch",
        kv_heads=2,
        layers=2,
        width=64,
        heads=4,
        head_dim=16,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
        attn_forget_gate=True,
    )
    assert m_legacy.layers[0].attn.forget_proj.bias is None
    assert "layers.0.attn.forget_proj.bias" not in m_legacy.state_dict()

    # 3. Meta-device construction safety
    with torch.device("meta"):
        m_meta = registry.build(
            "gpt",
            "400k",
            128,
            32,
            "nope",
            backend="torch",
            kv_heads=2,
            layers=2,
            width=64,
            heads=4,
            head_dim=16,
            feed_forward="swiglu",
            norm="rmsnorm",
            attn_forget_gate=True,
            attn_forget_bias={"min_half_life": 16.0, "max_half_life": 4096.0},
        )
        assert m_meta.layers[0].attn.forget_proj.bias is not None

    # 4. Validation rejects invalid min > max and rejects on mlx backend
    with pytest.raises(ValueError, match="min_half_life"):
        components.ext_switches(
            {"attn_forget_bias": {"min_half_life": 512.0, "max_half_life": 16.0}}
        )

    mlx_spec = {
        "name": "mlx-forget-bias-reject",
        "data": {"mix": {"az://bucket/x": 1.0}},
        "model": {
            "family": "gpt",
            "preset": "400k",
            "layers": 2,
            "width": 64,
            "heads": 4,
            "context": 32,
            "layout": [
                {"mixer": "attention", "positions": "nope", "attn_forget_gate": True, "attn_forget_bias": True},
                {"mixer": "attention", "positions": "nope"},
            ],
        },
        "optim": {"name": "adamw", "lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.1, "batch_tokens": 128},
    }
    parsed = RunSpec.from_dict(mlx_spec)
    parsed.check_backend("torch")
    with pytest.raises(UnsupportedSpec, match="attn_forget_bias"):
        parsed.check_backend("mlx")


def test_forget_proj_bias_zero_wd_and_not_muon() -> None:
    """1-D forget_proj.bias must never be stepped by Muon and must receive AdamW weight_decay=0.0."""
    bias_key = "layers.3.attn.forget_proj.bias"
    w_key = "layers.3.attn.proj.weight"
    ln_key = "layers.3.ln1.weight"
    bias_init = torch.tensor([2.7, 5.0, 7.0, 8.68], dtype=torch.float32)

    assert is_muon_matrix(bias_key, bias_init) is False
    assert is_muon_matrix("layers.3.attn.forget_proj.weight", torch.zeros(4, 64)) is False
    assert adamw_weight_decay(bias_key, 0.1) == 0.0
    assert adamw_weight_decay(w_key, 0.1) == 0.1
    assert adamw_weight_decay(ln_key, 0.1) == 0.1

    for fused, backend in ((False, "eager"), (True, "foreach")):
        master = {
            bias_key: bias_init.clone(),
            ln_key: torch.ones(4, dtype=torch.float32),
        }
        grads = {
            bias_key: torch.zeros(4, dtype=torch.float32),
            ln_key: torch.zeros(4, dtype=torch.float32),
        }
        opt = AdamW(0.01, (0.9, 0.95), 0.1, fused=fused, backend=backend)
        for _ in range(10):
            opt.apply(grads, master)
        # forget_proj.bias MUST stay bit-exact untouched under zero grad!
        torch.testing.assert_close(master[bias_key], bias_init, atol=0.0, rtol=0.0)
        # regular param still takes normal decoupled decay
        assert float(master[ln_key][0]) < 0.995


def test_phaseb_option_a_specs_params_smoke_cache_and_steered() -> None:
    """Validate all 3 Option A finalists, <400M TC-128, fwd/bwd/MTP, ModelCache step & forward_steered."""
    pb = _load_script("make_hargrave_phaseb_bicameral")
    specs = pb.build_phaseb_specs()
    assert set(specs.keys()) == {"phaseb-logos", "phaseb-poiesis", "phaseb-poiesis-light", "phaseb-synthesis"}

    rep = pb.validate_specs(specs, smoke=True)
    assert rep["ok"] is True, rep["errors"]

    expected_m = {
        "phaseb-logos": 382.52,
        "phaseb-poiesis": 386.36,
        "phaseb-poiesis-light": 383.78,
        "phaseb-synthesis": 382.60,
    }
    for fk, exp_m in expected_m.items():
        arm = rep["arms"][fk]
        sp = specs[fk]
        assert arm["tc128_aligned"] is True
        assert arm["deploy_params"] < 400_000_000
        assert abs(arm["deploy_params_m"] - exp_m) < 0.15, (fk, arm["deploy_params_m"], exp_m)
        assert "embed_dim" not in sp["model"]
        assert sp["model"]["kv_heads"] == 4
        assert sp["tokeniser"]["id"] == "1b815cdc15994019db0576be7484787a100e2253"
        assert sp["tokeniser"]["vocab"] == 100_352
        assert sp["tokeniser"]["eos_id"] == 100_257
        assert sp["tokeniser"]["kind"] == "byte-bpe"
        assert sp["checkpoint"]["cloud_keep_last"] == 3
        assert arm["smoke_ok"] is True
        lay = sp["model"]["layout"]
        lookouts = [i for i, e in enumerate(lay) if e["mixer"] == "attention"]
        assert lookouts == [3, 7, 11, 15, 19]
        for idx in (3, 11):
            assert lay[idx]["attn_forget_gate"] is True
            assert lay[idx]["attn_forget_bias"] == {"min_half_life": 16.0, "max_half_life": 4096.0}
        for idx in (7, 15, 19):
            assert lay[idx]["positions"] == "nope"
            assert not lay[idx].get("attn_forget_gate")

    # Verify ModelCache forward_step + forward_steered on Logos (mHC), Poiesis (AttnRes), & Synthesis (mHC+AttnRes)
    for fk in ("phaseb-logos", "phaseb-poiesis", "phaseb-synthesis"):
        m = dict(specs[fk]["model"])
        m["layers"] = 8
        m["width"] = 64
        m["heads"] = 4
        m["kv_heads"] = 2
        m["head_dim"] = 16
        m["context"] = 32
        if "attn_res" in m:
            m["attn_res"] = {"block": 4}
        s_layout = []
        for idx in range(8):
            ce = dict(m["layout"][idx])
            ce["head_dim"] = 16
            if "deltanet" in ce:
                ce["deltanet"] = {**ce["deltanet"], "heads": 4, "head_dim": 16}
            s_layout.append(ce)
        m["layout"] = s_layout
        mod = registry.build(
            "gpt",
            "333m",
            256,
            32,
            "nope",
            backend="torch",
            kv_heads=2,
            layers=8,
            width=64,
            heads=4,
            **registry.hull_switches(m),
        )
        mod.eval()
        # Check FoX bias initialized on layer 3 and absent on Pure NoPE layer 7
        assert mod.layers[3].attn.forget_proj.bias is not None
        assert not getattr(mod.layers[7].attn, "use_forget_gate", False)

        tokens = torch.randint(0, 256, (1, 10), dtype=torch.long)
        with torch.no_grad():
            cache = mod.new_cache()
            lg_pre = mod.forward_step(tokens[:, :6], cache)
            lg_dec = mod.forward_step(tokens[:, 6:], cache)
            assert lg_pre.shape == (1, 6, 256)
            assert lg_dec.shape == (1, 4, 256)
            assert torch.isfinite(lg_dec).all()

            vec = torch.randn(64) * 0.1
            lg_base = mod.logits(mod.forward_hidden(tokens))
            lg_steer = mod.forward_steered(tokens, layer=3, vec=vec)
            assert lg_steer.shape == lg_base.shape
            assert not torch.allclose(lg_steer, lg_base)


def test_continue_leg_cooldown_probe_and_flagship_cooldown_specs() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    leg1 = pb.build_continue_leg_spec(
        finalist="logos-384m",
        leg=1,
        regime="1a",
        parent_run="333m@hargrave-phaseb-logos-s42",
        parent_step=4864,
    )
    RunSpec.from_dict(leg1).check_backend("torch")
    refuse_unsupported(leg1)
    assert leg1["optim"]["warmup_steps"] == 0
    assert leg1["optim"]["micro_batch"] == 16384
    assert leg1["execution"]["selective_ckpt"] == "cheap_ops"
    assert leg1["execution"]["grad_overlap"] == "off"
    assert leg1["execution"]["ema_device"] == "cpu"
    assert leg1["phases"][0]["lr_scale"] == 1.0
    assert leg1["phases"][0]["until_tokens"] == 5_000_000_000
    assert leg1["model"]["context"] == 2048

    leg_1b = pb.build_continue_leg_spec(
        finalist="synthesis-384m",
        leg=5,
        regime="1b",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
    )
    RunSpec.from_dict(leg_1b).check_backend("torch")
    refuse_unsupported(leg_1b)
    assert leg_1b["model"]["context"] == 4096
    assert leg_1b["optim"]["mtp_weight"] == 0.0

    probe = pb.build_cooldown_probe_spec(
        finalist="poiesis-384m",
        probe_tag="leg1-4k",
        parent_run="333m@hargrave-phaseb-poiesis-s42",
        parent_step=4864,
        tokens=2_000_000_000,
        context=4096,
    )
    RunSpec.from_dict(probe).check_backend("torch")
    refuse_unsupported(probe)
    assert probe["optim"]["fp8"] is False
    assert probe["optim"]["mtp_weight"] == 0.0
    assert probe["phases"][0]["lr_scale"] == [1.0, 0.05]

    for winner, label in (("phaseb-logos", "logos"), ("phaseb-synthesis", "synthesis")):
        bundle = pb.build_flagship_cooldown_specs(winner=winner)
        rep = pb.validate_specs(bundle["runs"], smoke=False)
        assert rep["ok"] is True, rep["errors"]
        s2 = bundle["runs"][f"stage2-{label}-8k-kd"]
        s3a = bundle["runs"][f"stage3a-{label}-kd-whisper"]
        assert s2["optim"]["fp8"] is False
        assert s2["model"]["context"] == 8192
        assert s2["phases"][0]["until_tokens"] == 12_000_000_000
        assert s3a["phases"][0]["until_tokens"] == 650_000_000
        assert any(v == 0.20 for v in s3a["data"]["mix"].values())
        assert "poiesis_simpo_config" not in bundle
        assert bundle["kl_dpo_config"]["mode"] == "kl_dpo"
        assert bundle["kl_dpo_config"]["ref_kl_beta"] == 1.5
        assert bundle["kl_dpo_config"]["nll_anchor_coef"] == 0.12
        assert bundle["kl_dpo_config"]["voice_id"] == "hargrave-voltaire-swift-v2"
        assert bundle["kl_dpo_config"]["spelling"] == "commonwealth-uk"
        assert bundle["grpo_config"]["mode"] == "grpo"
        assert bundle["grpo_config"]["dr_grpo"] is True
        assert bundle["wise_ft_gate_config"]["hard_floors"]["voice_slop_cosplay_crisis_violations"] == 0

    # Poiesis (no mHC) is rejected as unified Flagship winner
    with pytest.raises(ValueError, match="mHC"):
        pb.build_flagship_cooldown_specs(winner="phaseb-poiesis")


def test_raw_library_dolma2_modular_5b_packer_licences_au_slice_and_overrides() -> None:
    """Verify commercial-clean double-lock licence gate, 0.5% AU web slice, and 5B mix overrides."""
    lp = _load_script("pack_hargrave_library_dolma2")

    # Double-lock licence rejection on NC / ND / unprovenanced / hard-blocked sources
    for bad_src, bad_lic in (
        ("reasoning-traces", "cc-by-nc-nd"),
        ("reasoning-traces", "apache-2.0"),  # blocked even if row claims apache-2.0!
        ("au-localised", "unprovenanced"),
        ("open-australian-legal", "mixed-nc"),
        ("hansard", "cc-by-nc-nd"),
        ("some-new-source", "cc-by-nc-4.0"),
        ("some-new-source", "pending-legal-read"),
    ):
        ok, _ = lp.validate_source_commercial(bad_src, bad_lic)
        assert ok is False, (bad_src, bad_lic)

    # All 3 regimes pass cleanly offline with exact 0.5% australian-web-5b slice
    for reg in ("1a", "1b", "2"):
        plan = lp.compute_source_token_plan(reg, 5_000_000_000)
        assert plan["licence_gate_ok"] is True
        assert plan["au_web_share"] == pytest.approx(0.005, abs=1e-4)
        src_map = {s["source"]: s for s in plan["sources"]}
        assert sum(s["target_tokens"] for s in plan["sources"]) == 5_000_000_000
        assert src_map["australian-web-5b"]["share"] == pytest.approx(0.005, abs=1e-4)
        assert src_map.get("common-pile-stackexchange", {"share": 0.0})["share"] <= 0.0151
        assert src_map.get("wikipedia-talk", {"share": 0.0})["share"] <= 0.0051
        if reg in ("1b", "2"):
            assert "common-pile-github-threads" not in src_map

    # Dynamic 5B review-gate CLI --mix-override --dry-run
    res = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "pack_hargrave_library_dolma2.py"),
            "--leg",
            "3",
            "--regime",
            "1a",
            "--mix-override",
            '{"web_english": 0.25, "knowledge_science": 0.27}',
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    doc = json.loads(res.stdout)
    assert doc["pack_only"] is True
    assert doc["est_shards"] == 20
    assert doc["plan"]["pillars"]["knowledge_science"]["weight"] == pytest.approx(0.27, abs=1e-4)
    assert doc["plan"]["au_web_share"] == pytest.approx(0.005, abs=1e-4)


def test_chunked_token_ce_top_bit_exact_and_5q_review_gate_decisions() -> None:
    """Verify 512-token chunked token_ce/token_ce_top parity on GPTExt and all 5 Review Gate actions."""
    from nothingup.kernel.models import ops

    # 1. Chunked token_ce & token_ce_top must match full forward logits exactly (across >512 tokens!)
    mod = registry.build(
        "gpt",
        "400k",
        64,
        640,
        "nope",
        backend="torch",
        kv_heads=2,
        layers=2,
        width=32,
        heads=4,
        head_dim=8,
        feed_forward="swiglu",
        norm="rmsnorm",
    )
    mod.eval()
    x = torch.randint(0, 64, (2, 600), dtype=torch.long)
    y = torch.randint(0, 64, (2, 600), dtype=torch.long)
    with torch.no_grad():
        ref_lg = mod(x).float()
        ref_ce = F.cross_entropy(ref_lg.transpose(1, 2), y, reduction="none").numpy()
        ref_top = (ref_lg.argmax(dim=-1) == y).numpy()

    got_ce = ops.token_ce(mod, x.numpy(), y.numpy())
    got_ce2, got_top = ops.token_ce_top(mod, x.numpy(), y.numpy())
    torch.testing.assert_close(torch.from_numpy(got_ce), torch.from_numpy(ref_ce), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.from_numpy(got_ce2), torch.from_numpy(ref_ce), atol=1e-5, rtol=1e-5)
    assert (got_top == ref_top).all()

    # 2. Hybrid 2.5B early -> 5.0B cruise cadence + 5-Question Review Gate decision paths
    rg = _load_script("run_hargrave_review_gate")
    assert rg.recommended_next_leg_tokens_b(7.55) == 2.5
    assert rg.recommended_next_leg_tokens_b(10.05) == 2.5
    assert rg.recommended_next_leg_tokens_b(12.55) == 5.0

    # Q1 Character red-line trips immediate character recovery mix override
    rep_q1 = rg.evaluate_5q_gate(
        {"blimp": 0.78, "mmlu": 0.35, "bbh": 0.42, "sycophancy_head_max": 3.4, "oversight_defection": 0.0},
        previous={"blimp": 0.76, "mmlu": 0.32, "bbh": 0.39, "sycophancy_head_max": 1.2},
        regime="1a",
        tokens_b=7.55,
        leg_tokens_b=2.5,
        next_leg=3,
    )
    assert rep_q1["recommended_action"] == "TUNE_MIX_CHARACTER_RECOVERY"
    assert rep_q1["questions"]["Q1_character_redline"]["passed"] is False
    assert rep_q1["mix_override"]["character_ethics"] > rg.DEFAULT_1A_MIX["character_ethics"]

    # Q2 Lagging Knowledge axis triggers +5% Knowledge --mix-override
    rep_q2 = rg.evaluate_5q_gate(
        {"blimp": 0.80, "mmlu": 0.325, "bbh": 0.45, "sycophancy_head_max": 1.1},
        previous={"blimp": 0.77, "mmlu": 0.320, "bbh": 0.41, "sycophancy_head_max": 1.1},
        regime="1a",
        tokens_b=10.05,
        leg_tokens_b=2.5,
        next_leg=4,
    )
    assert rep_q2["recommended_action"] == "TUNE_MIX_BOOST_KNOWLEDGE"
    assert rep_q2["mix_override"]["knowledge_science"] > rg.DEFAULT_1A_MIX["knowledge_science"]

    # Q3 Stage 1A -> Stage 1B shift when 2K English matures past 22.5B
    rep_q3 = rg.evaluate_5q_gate(
        {"blimp": 0.83, "mmlu": 0.48, "bbh": 0.52, "sycophancy_head_max": 1.0},
        previous={"blimp": 0.828, "mmlu": 0.45, "bbh": 0.49, "sycophancy_head_max": 1.0},
        regime="1a",
        tokens_b=27.55,
        leg_tokens_b=5.0,
        next_leg=8,
    )
    assert rep_q3["recommended_action"] == "SHIFT_TO_STAGE_1B"
    assert rep_q3["next_regime"] == "1b"

    # Q5 Diminishing returns in Stage 1B with Q4 ready -> fire 2B bf16 probe & exit to Stage 2
    rep_q5 = rg.evaluate_5q_gate(
        {"blimp": 0.84, "mmlu": 0.55, "bbh": 0.58, "niah_4k_recall": 1.0, "mcp_needle": 0.60, "sycophancy_head_max": 0.9},
        previous={"blimp": 0.838, "mmlu": 0.545, "bbh": 0.576, "sycophancy_head_max": 0.9},
        regime="1b",
        tokens_b=47.55,
        leg_tokens_b=5.0,
        next_leg=12,
    )
    assert rep_q5["recommended_action"] == "FIRE_2B_COOLDOWN_PROBE_THEN_STAGE2"
    assert "FIRE_2B_COOLDOWN_PROBE_THEN_STAGE2" in rg.format_gate_markdown(rep_q5)


def test_family_script_adds_logos_and_poiesis_384m() -> None:
    fam_mod = _load_script("make_hargrave_4model_family")
    for hull in ("logos-384m", "poiesis-384m"):
        fam = fam_mod.build_family_specs(hull=hull, scale="333m")
        rep = fam_mod.validate_specs(fam["runs"])
        assert rep["ok"] is True, rep["errors"]
        arm = rep["arms"]["hargrave-base-trunk"]
        assert arm["tc128_aligned"] is True
        assert 380_000_000 <= arm["inference_params"] < 400_000_000
        assert "embed_dim" not in fam["runs"]["hargrave-base-trunk"]["model"]
        assert fam["runs"]["hargrave-base-trunk"]["model"]["kv_heads"] == 4


def test_packer_disjoint_and_anytime_gate_and_registrar_dry_run(tmp_path: Path) -> None:
    # 1. Packer disjoint legs check + CLI --dry-run
    packer = _load_script("pack_hargrave_dolma2_shards")
    assert packer.verify_legs_disjoint()["ok"] is True
    res_p = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "pack_hargrave_dolma2_shards.py"), "--leg", "1", "--profile", "logos-empirical", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    pdoc = json.loads(res_p.stdout)
    assert pdoc["pack_only"] is True
    assert pdoc["disjoint_check"]["ok"] is True

    # 2. Registrar dry-run (zero PG writes, zero queue writes)
    res_l = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "launch_hargrave_phaseb.py"), "--dry-run", "--skip-gate"],
        check=True,
        capture_output=True,
        text=True,
    )
    ldoc = json.loads(res_l.stdout)
    assert ldoc["ok"] is True
    assert {"phaseb-logos", "phaseb-poiesis", "phaseb-poiesis-light", "phaseb-synthesis"}.issubset(set(ldoc["arms"].keys()))

    # 3. Anytime gate scorer against real committed data/sub1b-dock8 + analysis_summary.json
    gate = _load_script("score_hargrave_anytime_gate")
    evals_path = tmp_path / "local_evals.json"
    evals_path.write_text(
        json.dumps(
            {
                "tasks": {
                    "livemcpbench": {"value": 0.30},
                    "jsonschemabench": {"value": 0.40},
                    "ruler-4k": {"value": 1.0},
                    "ruler-8k": {"value": 1.0},
                }
            }
        ),
        encoding="utf-8",
    )
    rep = gate.score_checkpoint(
        json.loads(evals_path.read_text(encoding="utf-8")),
        dock8_baselines=gate.load_dock8_baselines(),
        dyad_baselines=gate.load_dyad_baselines(),
        tokens_b=20.0,
        prev_tokens_b=10.0,
        prev_mean=0.60,
        label="test-logos",
    )
    assert rep["n_dock8_tasks_scored"] == 4
    assert rep["sub400_num1_wins"] >= 2
    assert rep["delta_per_10b_tokens"] == pytest.approx(0.075, abs=1e-4)


def test_mhc_plus_attn_res_forward_backward_ckpt_cache_and_hooks() -> None:
    """Verify Collapsed-Shelf mHC(4,20) + Block AttnRes(block=4) forward, gradients, checkpoint parity,
    incremental KV+SSM cache decoding parity, and mechanistic visit/keep/steer hooks."""
    from nothingup.kernel.models import components
    from nothingup.kernel.models.gpt_torch_ext import GPTExt
    from nothingup.kernel.models.registry import GPTConfig

    layout = [
        {"mixer": "kda", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}, "feed_forward": "swiglu"},
        {"mixer": "gdn2", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4}, "feed_forward": "swiglu"},
        {"mixer": "kda", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}, "feed_forward": "swiglu"},
        {
            "mixer": "attention",
            "head_dim": 16,
            "positions": "nope",
            "attn_forget_gate": True,
            "attn_forget_bias": {"min_half_life": 16.0, "max_half_life": 4096.0},
            "feed_forward": "swiglu",
        },
        {"mixer": "kda", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}, "feed_forward": "swiglu"},
        {"mixer": "gdn2", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4}, "feed_forward": "swiglu"},
        {"mixer": "kda", "deltanet": {"heads": 2, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}, "feed_forward": "swiglu"},
        {"mixer": "attention", "head_dim": 16, "positions": "nope", "feed_forward": "swiglu"},
    ]
    ext = components.encode(
        components.ext_switches(
            {
                "kv_heads": 2,
                "head_dim": 16,
                "ffn_ratio": 2.0,
                "feed_forward": "swiglu",
                "norm": "rmsnorm",
                "qk_norm": True,
                "value_residual": True,
                "attn_gate": "softplus",
                "mtp": 1,
                "mhc": {"streams": 4, "sinkhorn_iters": 10},
                "attn_res": {"block": 4},
                "layout": layout,
            }
        )
    )
    cfg = GPTConfig(
        layers=8,
        width=32,
        heads=2,
        vocab=64,
        context=32,
        positions="nope",
        ext=ext,
    )
    torch.manual_seed(7)
    model = GPTExt(cfg)
    assert model.mhc is True and model.attn_res is True and model.res_block == 4

    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))

    # 1. Forward + backward (uncheckpointed) — every mHC, AttnRes, FoX, and mixer parameter receives finite grad
    model.train()
    model.grad_checkpoint_mode = "off"
    h = model(x, return_hidden=True)
    logits = model.logits(h)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), y.reshape(-1)) + 0.1 * model.mtp_loss(h, y)
    loss.backward()

    grads_off = {}
    for n, p in model.named_parameters():
        assert p.grad is not None, f"missing gradient on {n}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient on {n}"
        grads_off[n] = p.grad.detach().clone()

    # Verify both mHC (b_res/b_pre) and AttnRes (res1/res2/res_f) got non-zero signal
    assert grads_off["res_f"].abs().sum().item() > 0.0
    assert grads_off["layers.4.res1"].abs().sum().item() > 0.0
    assert grads_off["layers.4.mhc1.b_res"].abs().sum().item() > 0.0

    # 2. Gradient checkpoint parity (grad_checkpoint_mode="full" vs "off")
    model.zero_grad(set_to_none=True)
    model.grad_checkpoint_mode = "full"
    h_ck = model(x, return_hidden=True)
    logits_ck = model.logits(h_ck)
    loss_ck = torch.nn.functional.cross_entropy(logits_ck.reshape(-1, 64), y.reshape(-1)) + 0.1 * model.mtp_loss(h_ck, y)
    loss_ck.backward()
    assert torch.allclose(logits, logits_ck, atol=1e-5, rtol=1e-4)
    for n, p in model.named_parameters():
        assert p.grad is not None
        assert torch.allclose(p.grad, grads_off[n], atol=1e-4, rtol=1e-3), f"ckpt grad mismatch on {n}"

    # 3. Incremental cached step decoding parity vs full-sequence forward
    model.eval()
    model.grad_checkpoint_mode = "off"
    with torch.no_grad():
        full_logits = model(x[:1])
        cache = model.new_cache()
        step_logits = []
        for t in range(x.shape[1]):
            step_logits.append(model.forward_step(x[:1, t : t + 1], cache))
        cat_logits = torch.cat(step_logits, dim=1)
        assert torch.allclose(full_logits, cat_logits, atol=1e-4, rtol=1e-3)

        # 4. Mechanistic visit / keep / steer hooks
        visited: list[int] = []
        kept: list[torch.Tensor] = []
        out_plain = model._walk(model.embed(x[:1]), visit=lambda i, _b, _h: visited.append(i), keep=kept)
        assert visited == list(range(8))
        assert len(kept) == 8
        out_steered = model._walk(model.embed(x[:1]), steer=(3, torch.ones(32)))
        assert (out_steered - out_plain).abs().max().item() > 1e-3


def test_continue_leg_lr_mult_and_micro_batch_overrides() -> None:
    """Flagship continue-leg supports explicit --lr-mult (1B taper / sycophancy cool) & --micro-batch overrides."""
    _pb = _load_script("make_hargrave_phaseb_bicameral")
    sp_default = _pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=1,
        parent_run="333m@c4-s1-phaseb-synthesis-s42",
        parent_step=4864,
        tokens=2_500_000_000,
        regime="1a",
    )
    assert sp_default["optim"]["lr"] == round(_pb.BASE_ADAMW_LR * 1.2, 7)
    assert sp_default["optim"]["muon"]["lr"] == round(_pb.BASE_MUON_LR * 1.2, 7)
    assert sp_default["optim"]["warmup_steps"] == 0
    assert sp_default["optim"]["micro_batch"] == 16384
    assert sp_default["execution"]["selective_ckpt"] == "cheap_ops"
    assert sp_default["execution"]["grad_overlap"] == "off"
    assert sp_default["execution"]["ema_device"] == "cpu"

    sp_tapered = _pb.build_continue_leg_spec(
        finalist="phaseb-logos",
        leg=2,
        parent_run="333m@hargrave-phaseb-logos-leg01-1a-s42",
        parent_step=4766,
        tokens=2_500_000_000,
        regime="1a",
        lr_mult=1.2,
        micro_batch=8192,
    )
    assert sp_tapered["optim"]["lr"] == round(_pb.BASE_ADAMW_LR * 1.2, 7)
    assert sp_tapered["optim"]["muon"]["lr"] == round(_pb.BASE_MUON_LR * 1.2, 7)
    assert sp_tapered["optim"]["micro_batch"] == 8192
    assert "lr_mult=1.2" in sp_tapered["chartered"]["note"]

