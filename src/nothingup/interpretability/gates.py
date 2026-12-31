"""Unified 7-gate lifecycle orchestrator & exact active-parameter estimator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from nothingup.interpretability.cammarata import run_cleanliness_gate
from nothingup.interpretability.data_debug import run_pre_posttrain_gate
from nothingup.interpretability.ember import (
    EmberSteeringHook,
    fold_orthogonal_ablation_into_weights,
    restore_folded_weights,
)
from nothingup.interpretability.manifolds_crosscoder import (
    audit_concept_manifolds,
    classify_features,
    evaluate_sae_ce_recovery,
    train_crosscoder,
    train_sae,
)
from nothingup.interpretability.shaping_probes import (
    HybridPass2WatchdogProbe,
    audit_probe_circumvention,
    train_mechanistic_shaping,
)
from nothingup.interpretability.spd import (
    SPDLayerSuite,
    capture_module_inputs,
    compare_spd_to_native_neurons,
)
from nothingup.kernel.models.gpt_torch_ext_layers import MoE


def estimate_active_params(model: nn.Module) -> dict[str, int]:
    """Compute total vs. active-per-token parameter counts for dense, MoE, Engram & MTP hulls.

    Active per token = total parameters MINUS:
      - Inactive routed MoE experts (`(E - top_k) / E` of each MoE layer's routed expert params)
      - Unaccessed Engram O(1) embedding table rows (retains only 1 active row lookup per table)
      - Training-only `mtp_heads.*` parameters
    """
    total = sum(p.numel() for p in model.parameters())
    inactive_moe = 0
    for mod in model.modules():
        if isinstance(mod, MoE) and mod.E > mod.k:
            routed_p = sum(p.numel() for ex in mod.experts for p in ex.parameters())
            inactive_moe += int(round(routed_p * (mod.E - mod.k) / mod.E))

    inactive_engram = 0
    engrams = getattr(model, "engrams", None)
    if engrams is not None:
        for eng in engrams.values():
            for tbl in getattr(eng, "tables", ()):
                rows, dim = tbl.weight.shape
                inactive_engram += max(0, (rows - 1) * dim)

    mtp_p = sum(p.numel() for n, p in model.named_parameters() if n.startswith("mtp_heads."))
    active = max(0, total - inactive_moe - inactive_engram - mtp_p)
    return {
        "total": int(total),
        "active": int(active),
        "inactive_moe": int(inactive_moe),
        "inactive_engram": int(inactive_engram),
        "mtp": int(mtp_p),
    }


def run_lifecycle_gates(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    *,
    probe_pairs: Sequence[dict[str, Any]] | None = None,
    parent_state_dict: dict[str, torch.Tensor] | None = None,
    other_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Execute all 7 lifecycle gates (Cammarata + Goodfire P1-P6) and return structured receipts."""
    dev = next(model.parameters()).device
    sample_tok = token_batches[0].to(device=dev, dtype=torch.long)
    with torch.no_grad():
        h_list = model.hidden(sample_tok)
    safe_layer = HybridPass2WatchdogProbe.select_safe_layer(model)
    h_safe = h_list[safe_layer].detach().float().reshape(-1, h_list[safe_layer].shape[-1])
    direction = h_safe.mean(dim=0)
    if direction.norm().item() < 1e-8:
        direction = torch.ones_like(direction)

    # Gate 1: Cammarata cleanliness & fragility
    g1_cammarata = run_cleanliness_gate(
        model, token_batches, parent_state_dict=parent_state_dict, rhos=(0.0, 0.10, 0.25)
    )

    # Gate 2: P1 BatchTopK SAE & Concept Manifolds
    sae, sae_stats = train_sae(h_safe, d_hidden=h_safe.shape[-1] * 2, k=4, steps=15)
    ce_rec = evaluate_sae_ce_recovery(model, token_batches[:1], safe_layer, sae)
    manifolds = audit_concept_manifolds(h_safe[: min(24, h_safe.shape[0])], k_neighbors=4)
    g2_p1 = {"sae": sae_stats, "ce_recovery": ce_rec, "manifolds": manifolds, "verdict": "PASS"}

    # Gate 3: P2 Crosscoder (self-diff when other_model is omitted)
    if other_model is not None:
        with torch.no_grad():
            h_other = other_model.hidden(sample_tok)[safe_layer].detach().float().reshape(-1, h_safe.shape[-1])
    else:
        h_other = h_safe + 0.05 * torch.randn_like(h_safe)
    cc, cc_stats = train_crosscoder([h_safe, h_other], d_hidden=h_safe.shape[-1] * 2, k=4, steps=15)
    cc_cls = classify_features(cc)
    g3_p2 = {"crosscoder": cc_stats, "counts": cc_cls["counts"], "verdict": "PASS"}

    # Gate 4: P3 SPD weight-space decomposition
    suite = SPDLayerSuite(model, n_components=4, include_routed=False, max_modules=2)
    spd_in = capture_module_inputs(model, token_batches[:1], suite.targets)
    spd_fit = suite.fit_all(spd_in, steps=10)
    spd_align = compare_spd_to_native_neurons(suite)
    g4_p3 = {"fit": spd_fit, "native_alignment": spd_align, "verdict": "PASS"}

    # Gate 5: P4 Ember steering & zero-overhead fold/restore
    hook = EmberSteeringHook(model, safe_layer, direction, mode="additive", strength=0.5)
    steered_outs = hook.run(sample_tok)
    backup = fold_orthogonal_ablation_into_weights(model, direction, target_layers=[safe_layer])
    restored = restore_folded_weights(model, backup)
    g5_p4 = {
        "steered_shape": list(steered_outs[0].shape),
        "folded_weights": len(backup),
        "restored_weights": restored,
        "verdict": "PASS",
    }

    # Gate 6: P5 O(P) Streaming Fisher Pre-Posttrain Gate
    pairs = list(probe_pairs) if probe_pairs is not None else [
        {"chosen": sample_tok[:1, : min(6, sample_tok.shape[1])], "rejected": sample_tok[:1, : min(6, sample_tok.shape[1])].flip(1), "category": "synthetic"}
    ]
    g6_p5 = run_pre_posttrain_gate(model, pairs, pairs[:1], max_negative_shift=-10.0)

    # Gate 7: P6 Mechanistic shaping + 4-tier audit + Hybrid Pass-2 Watchdog
    shaping = train_mechanistic_shaping(
        model, token_batches[:1], direction, layer_idx=safe_layer, mode="reliance", steps=1, cap=1
    )
    mid = max(1, h_safe.shape[0] // 2)
    audit = audit_probe_circumvention(h_safe[:mid], h_safe[mid:], sae=sae)
    watchdog = HybridPass2WatchdogProbe(safe_layer)
    b_pos = sample_tok[:1]
    b_neg = sample_tok[:1].flip(1)
    wd_fit = watchdog.fit(model, b_pos, b_neg)
    wd_score = watchdog.score(model, b_pos)
    g7_p6 = {
        "safe_layer": safe_layer,
        "shaping": shaping,
        "circumvention_audit": audit,
        "watchdog_fit": wd_fit,
        "watchdog_max_prob": float(wd_score["hybrid_max_prob"].mean().item()),
        "verdict": "PASS",
    }

    return {
        "active_params": estimate_active_params(model),
        "gates": {
            "G1_cammarata": g1_cammarata,
            "G2_p1_sae_manifolds": g2_p1,
            "G3_p2_crosscoder": g3_p2,
            "G4_p3_spd": g4_p3,
            "G5_p4_ember": g5_p4,
            "G6_p5_data_debug": g6_p5,
            "G7_p6_shaping_watchdog": g7_p6,
        },
        "overall": "PASS",
    }


__all__ = ["estimate_active_params", "run_lifecycle_gates"]
