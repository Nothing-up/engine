"""Milestone U6 tests: Production `nothingup.interpretability` 7-gate suite & canonical 333M/1B-X specs."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nothingup.interpretability import (
    BatchTopKCrosscoder,
    EmberSteeringHook,
    HybridPass2WatchdogProbe,
    SPDLayerSuite,
    audit_concept_manifolds,
    audit_probe_circumvention,
    capture_module_inputs,
    classify_features,
    compare_spd_to_native_neurons,
    estimate_active_params,
    evaluate_sae_ce_recovery,
    fold_orthogonal_ablation_into_weights,
    restore_folded_weights,
    run_cleanliness_gate,
    run_lifecycle_gates,
    run_pre_posttrain_gate,
    train_crosscoder,
    train_mechanistic_shaping,
    train_sae,
)
from nothingup.kernel import step_torch
from nothingup.kernel.curriculum import CurriculumController
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt

ENGINE_ROOT = Path(__file__).resolve().parents[2]
SPECS_ROOT = ENGINE_ROOT / "ships" / "specs" / "unnamed-1b"

ALL_SPECS = [
    SPECS_ROOT / "micro-bakeoff-333m" / "arm0-synthesis-baseline.json",
    SPECS_ROOT / "micro-bakeoff-333m" / "arm1-core-moe-engram-perstream-diffattn-relu2-mtp4.json",
    SPECS_ROOT / "micro-bakeoff-333m" / "arm2-mor-looped.json",
    SPECS_ROOT / "micro-bakeoff-333m" / "arm3-deltaproduct.json",
    SPECS_ROOT / "micro-bakeoff-333m" / "arm4-titans.json",
    SPECS_ROOT / "unnamed-1b-x-v1.json",
]


def _build_from_spec(path: Path, *, device: str = "meta") -> GPTExt:
    spec = json.loads(path.read_text())
    m = spec["model"]
    ext = components.ext_switches(m)
    cfg = SimpleNamespace(
        vocab=int(spec.get("tokeniser", {}).get("vocab", 32768)),
        context=int(m.get("context", 2048)),
        layers=int(m["layers"]),
        width=int(m["width"]),
        heads=int(m["heads"]),
        kv_heads=int(m.get("kv_heads", m["heads"])),
        head_dim=int(m.get("head_dim", m["width"] // m["heads"])),
        norm=str(m.get("norm", "rmsnorm")),
        positions=str(m.get("positions", "nope")),
        feed_forward=str(m.get("feed_forward", "swiglu")),
        qk_norm=bool(m.get("qk_norm", True)),
        value_residual=bool(m.get("value_residual", False)),
        loop=int(m.get("loop", 1)),
        ext=components.encode(ext),
    )
    with torch.device(device):
        return GPTExt(cfg)


def _make_tiny_synthesis_1bx() -> GPTExt:
    m = {
        "layers": 4,
        "width": 64,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 16,
        "context": 64,
        "norm": "rmsnorm",
        "qk_norm": True,
        "doc_mask": True,
        "value_residual": True,
        "attn_gate": "softplus",
        "positions": "nope",
        "feed_forward": "moe",
        "mtp": 4,
        "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
        "attn_res": {"block": 2, "per_stream": True, "express_lane": 0},
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared_experts": 1,
            "expert": "relu2",
            "scores": "sigmoid",
            "balance": "bias",
        },
        "engram": {
            "layers": [0, 2],
            "table_size": 256,
            "ngram_orders": [2, 3],
            "num_heads": 2,
            "embed_dim": 16,
            "conv_kernel": 4,
        },
        "mor": {
            "prelude": 1,
            "core": 2,
            "coda": 1,
            "max_loops": 2,
            "router": "token",
            "ponder_weight": 0.05,
            "input_inject": True,
        },
        "layout": [
            {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "deltaproduct", "deltaproduct": {"heads": 4, "head_dim": 16, "n_householder": 4, "d_conv": 4}},
            {"mixer": "kda", "deltanet": {"heads": 4, "head_dim": 16, "d_conv": 4, "allow_neg_eigval": True}},
            {"mixer": "attention", "head_dim": 16, "diff_attn": True, "attn_forget_gate": True},
        ],
    }
    ext = components.ext_switches(m)
    cfg = SimpleNamespace(
        vocab=64,
        context=64,
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        norm="rmsnorm",
        positions="nope",
        feed_forward="moe",
        qk_norm=True,
        value_residual=True,
        loop=1,
        ext=components.encode(ext),
    )
    return GPTExt(cfg)


# ---------------------------------------------------------------------------
# 1. Validate all 6 canonical JSON specs on meta device + active/total counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec_path", ALL_SPECS, ids=[p.name for p in ALL_SPECS])
def test_all_unnamed_1b_specs_validate_on_meta(spec_path: Path) -> None:
    assert spec_path.exists(), f"Missing spec: {spec_path}"
    spec = json.loads(spec_path.read_text())
    step_torch.refuse_unsupported(spec)
    ctrl = CurriculumController.from_spec(spec, total_steps=16000)
    assert len(ctrl.phases) >= 1
    model = _build_from_spec(spec_path, device="meta")
    counts = estimate_active_params(model)
    assert counts["total"] >= counts["active"] > 0

    if spec_path.name == "unnamed-1b-x-v1.json":
        assert 0.90e9 <= counts["active"] <= 1.15e9, f"Active params out of range: {counts['active']/1e9:.3f}B"
        assert 3.00e9 <= counts["total"] <= 4.00e9, f"Total params out of range: {counts['total']/1e9:.3f}B"
        assert counts["inactive_moe"] > 0
        assert counts["inactive_engram"] > 0
        assert counts["mtp"] > 0
        assert ctrl.phases[-1].ffn_deadzone_tau == 0.02


def test_unnamed_1b_arm1_core_tiny_cpu_muon_adamw_train_step() -> None:
    """End-to-end 1-step CPU training smoke test for the Unnamed-1B core stack (AdamW+Muon+MTP=4+deadzone)."""
    torch.manual_seed(42)
    m = {
        "layers": 4,
        "width": 64,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 16,
        "context": 32,
        "norm": "rmsnorm",
        "qk_norm": True,
        "doc_mask": True,
        "value_residual": True,
        "attn_gate": "softplus",
        "positions": "nope",
        "feed_forward": "moe",
        "mtp": 4,
        "mhc": {"streams": 4, "sinkhorn_iters": 8, "dynamic": True},
        "attn_res": {"block": 4, "per_stream": True, "express_lane": 0},
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared_experts": 1,
            "expert": "relu2",
            "scores": "sigmoid",
            "balance": "bias",
            "bias_rate": 0.001,
            "dispatch": "auto",
        },
        "engram": {
            "layers": [2],
            "table_size": 256,
            "ngram_orders": [2, 3],
            "num_heads": 4,
            "embed_dim": 16,
            "conv_kernel": 4,
        },
        "layout": [
            {"mixer": "kda", "deltanet": {"heads": 4, "d_conv": 4, "head_dim": 16, "allow_neg_eigval": True}, "feed_forward": "moe"},
            {"mixer": "gdn2", "deltanet": {"heads": 4, "d_conv": 4, "head_dim": 16}, "feed_forward": "moe"},
            {"mixer": "kda", "deltanet": {"heads": 4, "d_conv": 4, "head_dim": 16, "allow_neg_eigval": True}, "feed_forward": "moe"},
            {
                "mixer": "attention",
                "head_dim": 16,
                "positions": "nope",
                "feed_forward": "moe",
                "attn_forget_gate": True,
                "attn_forget_bias": {"min_half_life": 16.0, "max_half_life": 4096.0},
                "diff_attn": True,
            },
        ],
    }
    ext = components.ext_switches(m)
    cfg = SimpleNamespace(
        vocab=128,
        context=32,
        layers=4,
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        norm="rmsnorm",
        positions="nope",
        feed_forward="moe",
        qk_norm=True,
        value_residual=True,
        loop=1,
        ext=components.encode(ext),
    )
    model = GPTExt(cfg).train()
    model.set_ffn_deadzone(0.02, "soft")

    optim_cfg = {
        "name": "adamw+muon",
        "lr": 7.8e-4,
        "betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "muon": {
            "lr": 1.92e-3,
            "momentum": 0.95,
            "rms_match": True,
            "decoupled_wd": True,
            "weight_decay": 0.05,
        },
    }
    master = {k: p.detach().float().clone() for k, p in model.named_parameters()}
    logs: list[str] = []
    muon, muon_keys = step_torch.make_muon(optim_cfg, master, logs.append)
    assert muon is not None and len(muon_keys) > 0
    for k in muon_keys:
        assert "engrams." not in k
        assert not k.endswith(("res1", "res2", "res_f", "router.weight", "lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"))

    adamw_params = [p for k, p in model.named_parameters() if k not in muon_keys]
    adamw = torch.optim.AdamW(adamw_params, lr=optim_cfg["lr"], betas=(0.9, 0.95), weight_decay=0.1)

    tokens = torch.randint(3, 128, (2, 16))
    h, aux = model.forward_hidden(tokens[:, :-1], eos_id=2, return_aux=True)
    logits = model.project_logits(h)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 128), tokens[:, 1:].reshape(-1))
    mtp_l = model.mtp_loss(h, tokens[:, 1:], chunk=16)
    loss = ce + 0.1 * mtp_l + aux
    assert torch.isfinite(loss)
    loss.backward()

    grads = {k: (p.grad.detach().float() if p.grad is not None else torch.zeros_like(master[k])) for k, p in model.named_parameters()}
    assert all(torch.isfinite(g).all() for g in grads.values())
    muon.apply(grads, master)
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in muon_keys:
                p.copy_(master[k].to(p.dtype))
    adamw.step()
    model.update_state()
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ---------------------------------------------------------------------------
# 2. All 7 interpretability lifecycle gates on synthetic Synthesis-1B-X
# ---------------------------------------------------------------------------


def test_interpretability_package_7_gates_end_to_end() -> None:
    torch.manual_seed(7)
    model = _make_tiny_synthesis_1bx()
    parent_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.out_proj.weight.normal_(std=0.05)

    # Confirm hidden() faithfully runs Engram (U5 tiny polish!)
    tok_a = torch.randint(3, 64, (2, 10))
    tok_b = tok_a.clone()
    tok_b[:, 0] = (tok_b[:, 0] + 1) % 60 + 3
    h_a = model.hidden(tok_a)
    h_b = model.hidden(tok_b)
    assert len(h_a) == 4
    assert (h_a[0] - h_b[0]).abs().max().item() > 0.0

    # Confirm HybridPass2WatchdogProbe skips AttnRes shelf-boundary layers (l + 1) % res_block == 0!
    safe_l = HybridPass2WatchdogProbe.select_safe_layer(model, candidate_layers=[0, 1, 2, 3])
    assert (safe_l + 1) % model.res_block != 0, f"Unsafe shelf-boundary layer selected: {safe_l}"
    assert safe_l == 2  # skips boundary layer 3

    # Full unified 7-gate orchestrator
    report = run_lifecycle_gates(
        model,
        [tok_a],
        parent_state_dict=parent_sd,
    )
    assert report["overall"] == "PASS"
    assert set(report["gates"].keys()) == {
        "G1_cammarata",
        "G2_p1_sae_manifolds",
        "G3_p2_crosscoder",
        "G4_p3_spd",
        "G5_p4_ember",
        "G6_p5_data_debug",
        "G7_p6_shaping_watchdog",
    }

    # Check Cammarata ReLU^2 exact zero sparsity & clean deadzone restoration
    g1 = report["gates"]["G1_cammarata"]
    assert g1["mean_exact_zero_sparsity"] > 0.1
    assert all(m.deadzone_tau == 0.0 for m in model.modules() if hasattr(m, "deadzone_tau"))
    assert len(g1["w_down_lineage_cosine"]) > 0

    # Check Ember weight folding & exact bit-for-bit restoration on MoE
    direction = torch.randn(64)
    w_before = copy.deepcopy(model.layers[safe_l].mlp.shared[0].down.weight.detach())
    backup = fold_orthogonal_ablation_into_weights(model, direction, target_layers=[safe_l])
    w_folded = model.layers[safe_l].mlp.shared[0].down.weight.detach()
    assert (w_before - w_folded).abs().max().item() > 1e-4
    # Verify folded matrix is orthogonal to normalized direction
    d_unit = torch.nn.functional.normalize(direction, dim=0)
    assert (d_unit @ w_folded).abs().max().item() < 1e-5
    restore_folded_weights(model, backup)
    assert (w_before - model.layers[safe_l].mlp.shared[0].down.weight.detach()).abs().max().item() == 0.0

    # Check Ember unpadded Sequence[Tensor] input support
    hook = EmberSteeringHook(model, safe_l, direction, mode="orthogonal_ablation")
    outs = hook.run([tok_a[:1, :5], tok_a[1:2, :8]])
    assert outs[0].shape == (1, 5, 64) and outs[1].shape == (1, 8, 64)

    # Check SPD directly on MoE routed + shared projections
    suite = SPDLayerSuite(model, n_components=4, include_routed=True, max_modules=4)
    assert any(".experts." in k or ".shared." in k for k in suite.targets)
    spd_in = capture_module_inputs(model, [tok_a], suite.targets)
    spd_fit = suite.fit_all(spd_in, steps=5)
    assert len(spd_fit) > 0
    assert len(compare_spd_to_native_neurons(suite)) == len(suite.targets)

    # Check P1 SAE CE recovery + P1 manifolds + P2 crosscoder
    h_vec = h_a[safe_l].detach().float().reshape(-1, 64)
    sae, stats = train_sae(h_vec, d_hidden=128, k=4, steps=10)
    assert torch.isfinite(torch.tensor(stats["explained_variance"]))
    ce_rec = evaluate_sae_ce_recovery(model, [tok_a], safe_l, sae)
    assert ce_rec["ce_clean"] > 0.0
    m_audit = audit_concept_manifolds(h_vec[:16], k_neighbors=4)
    assert 0.0 <= m_audit["trustworthiness"] <= 1.0
    assert 0.0 <= m_audit["continuity"] <= 1.0
    cc, _ = train_crosscoder([h_vec, h_vec * 0.9], d_hidden=128, k=4, steps=10)
    assert isinstance(cc, BatchTopKCrosscoder)
    assert "shared" in classify_features(cc)["counts"]

    # Check P5 O(P) streaming Fisher DPO & SimPO receipts
    pairs = [
        {"chosen": tok_a[:1, :6], "rejected": tok_a[1:2, :6], "category": "cat_a"},
        {"chosen": tok_a[1:2, :6], "rejected": tok_a[:1, :6], "category": "cat_b"},
    ]
    r_dpo = run_pre_posttrain_gate(
        model, pairs, pairs[:1], loss_kind="dpo", ref_log_ratio_mode="initial_detached", max_negative_shift=-10.0
    )
    assert r_dpo["verdict"] in ("PASS", "WARN", "SCRUB")
    assert set(r_dpo["predicted_shifts"].keys()) == {"probe_0"}

    # Check P6 shaping (directional_fd & autograd) + 4-tier audit
    s_fd = train_mechanistic_shaping(
        model, [tok_a[:1, :6]], direction, layer_idx=safe_l, mode="expression", method="directional_fd", steps=1, cap=1
    )
    assert s_fd["calls"] == 1
    mid = h_vec.shape[0] // 2
    aud = audit_probe_circumvention(h_vec[:mid], h_vec[mid:], sae=sae)
    assert aud["tier4_source"] == "sae"
    assert 0.0 <= aud["max_auc"] <= 1.0


def test_interpretability_cli_help_and_meta_gate() -> None:
    res_help = subprocess.run(
        [sys.executable, "-m", "nothingup.interpretability", "--help"],
        cwd=ENGINE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "lifecycle gates" in res_help.stdout.lower()

    res_meta = subprocess.run(
        [
            sys.executable,
            "-m",
            "nothingup.interpretability",
            "gate",
            "--spec",
            str(SPECS_ROOT / "unnamed-1b-x-v1.json"),
            "--meta-only",
        ],
        cwd=ENGINE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_meta.returncode == 0, res_meta.stderr
    data = json.loads(res_meta.stdout)
    assert 0.90e9 <= data["active"] <= 1.15e9
    assert 3.00e9 <= data["total"] <= 4.00e9
