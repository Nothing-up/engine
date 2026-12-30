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
    assert set(specs.keys()) == {"phaseb-logos", "phaseb-poiesis", "phaseb-poiesis-light"}

    rep = pb.validate_specs(specs, smoke=True)
    assert rep["ok"] is True, rep["errors"]

    expected_m = {
        "phaseb-logos": 382.52,
        "phaseb-poiesis": 386.36,
        "phaseb-poiesis-light": 383.78,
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

    # Verify ModelCache forward_step + forward_steered on scaled-down Logos (mHC) & Poiesis (AttnRes)
    for fk in ("phaseb-logos", "phaseb-poiesis"):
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
        parent_run="333m@hargrave-phaseb-logos-s42",
        parent_step=4864,
        context=4096,
        mtp_weight=0.0,
    )
    RunSpec.from_dict(leg1).check_backend("torch")
    refuse_unsupported(leg1)
    assert leg1["optim"]["warmup_steps"] == 0
    assert leg1["phases"][0]["lr_scale"] == 1.0
    assert leg1["model"]["context"] == 4096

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

    bundle = pb.build_flagship_cooldown_specs()
    rep = pb.validate_specs(bundle["runs"], smoke=False)
    assert rep["ok"] is True, rep["errors"]
    assert bundle["runs"]["stage2-logos-8k-kd"]["optim"]["fp8"] is False
    assert bundle["runs"]["stage2-logos-8k-kd"]["model"]["context"] == 8192
    assert bundle["runs"]["stage3-poiesis-skeptic"]["optim"]["distill_topk"]["kl_mode"] == "reverse"
    assert bundle["logos_grpo_config"]["mode"] == "grpo"
    assert bundle["poiesis_simpo_config"]["mode"] == "simpo"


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
    assert set(ldoc["arms"].keys()) == {"phaseb-logos", "phaseb-poiesis", "phaseb-poiesis-light"}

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
