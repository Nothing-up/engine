"""Cammarata neuron cleanliness & weak-activation fragility gate (dense FFN & MoE)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch_ext_layers import MoE
from nothingup.kernel.models.gpt_torch_ext_primitives import FFN


def _iter_ffn_modules(model: nn.Module) -> list[tuple[str, str, FFN]]:
    """Return `(full_name, category, ffn_module)` across dense FFNs and MoE shared/routed experts."""
    found: list[tuple[str, str, FFN]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, MoE):
            for idx, s in enumerate(mod.shared):
                if isinstance(s, FFN):
                    found.append((f"{name}.shared.{idx}", "moe_shared", s))
            for idx, e in enumerate(mod.experts):
                if isinstance(e, FFN):
                    found.append((f"{name}.experts.{idx}", "moe_routed", e))
    moe_ffn_ids = {id(m) for _, _, m in found}
    for name, mod in model.named_modules():
        if isinstance(mod, FFN) and id(mod) not in moe_ffn_ids:
            found.append((name, "dense_ffn", mod))
    return found


def _mean_ce(model: nn.Module, batches: Sequence[torch.Tensor], device: torch.device) -> float:
    total_loss = 0.0
    total_toks = 0
    with torch.no_grad():
        for tok in batches:
            t = tok.to(device=device, dtype=torch.long)
            if t.shape[1] < 2:
                continue
            lg = model(t[:, :-1])
            y = t[:, 1:]
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_toks += int(y.numel())
    return total_loss / max(1, total_toks)


def _exact_central_kurtosis(
    count: int,
    s1: float,
    s2: float,
    s3: float,
    s4: float,
) -> tuple[float, float]:
    """Compute exact population variance and central (Pearson) kurtosis from raw moments."""
    if count <= 0:
        return 0.0, 0.0
    mu = s1 / count
    m2 = s2 / count - mu * mu
    if m2 <= 1e-18:
        return max(0.0, m2), 0.0
    m4 = s4 / count - 4.0 * mu * (s3 / count) + 6.0 * (mu * mu) * (s2 / count) - 3.0 * (mu**4)
    return m2, max(0.0, m4 / (m2 * m2))


def run_cleanliness_gate(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    *,
    parent_state_dict: dict[str, torch.Tensor] | None = None,
    rhos: Sequence[float] = (0.0, 0.10, 0.25, 0.40),
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run Cammarata cleanliness, exact central kurtosis, fragility curve & lineage gate.

    Works seamlessly across dense `FFN` (`gelu`, `swiglu`, `geglu`, `relu2`) and `MoE`
    (`shared` + `experts`). Restores any temporary hooks or deadzone settings cleanly.
    """
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()
    ffns = _iter_ffn_modules(model)

    # Track streaming raw moments per module (for exact central kurtosis) & firing / dead stats
    stats: dict[str, dict[str, Any]] = {}
    hooks = []
    for name, cat, ffn in ffns:
        stats[name] = {
            "category": cat,
            "kind": ffn.kind,
            "count": 0,
            "s1": 0.0,
            "s2": 0.0,
            "s3": 0.0,
            "s4": 0.0,
            "zeros": 0,
            "active": 0,
            "neuron_ever_active": None,
        }

        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _name: str = name) -> None:
            a = inp[0].detach().float()
            if a.numel() == 0:
                return
            st = stats[_name]
            flat = a.reshape(-1, a.shape[-1])
            st["count"] += int(a.numel())
            st["s1"] += float(a.sum().item())
            a2 = a * a
            st["s2"] += float(a2.sum().item())
            st["s3"] += float((a2 * a).sum().item())
            st["s4"] += float((a2 * a2).sum().item())
            st["zeros"] += int((a == 0).sum().item())
            act_mask = a.abs() > 0.05
            st["active"] += int(act_mask.sum().item())
            ever = (flat.abs() > 0.05).any(dim=0).cpu()
            if st["neuron_ever_active"] is None:
                st["neuron_ever_active"] = ever
            else:
                st["neuron_ever_active"] |= ever

        hooks.append(ffn.down.register_forward_pre_hook(_hook))

    try:
        base_ce = _mean_ce(model, token_batches, dev)
    finally:
        for h in hooks:
            h.remove()

    per_module: dict[str, dict[str, float | str]] = {}
    sample_abs_p_values: list[torch.Tensor] = []
    for name, st in stats.items():
        cnt = st["count"]
        var, kurt = _exact_central_kurtosis(cnt, st["s1"], st["s2"], st["s3"], st["s4"])
        ever = st["neuron_ever_active"]
        dead_frac = float((~ever).float().mean().item()) if ever is not None else 1.0
        per_module[name] = {
            "category": st["category"],
            "kind": st["kind"],
            "kurtosis": kurt,
            "variance": var,
            "exact_zero_sparsity": (st["zeros"] / cnt) if cnt > 0 else 0.0,
            "firing_rate": (st["active"] / cnt) if cnt > 0 else 0.0,
            "dead_frac": dead_frac,
        }

    # Collect activation magnitude distribution on first batch for rho->tau fragility thresholds
    cap_hooks = []
    for _, _, ffn in ffns:
        def _cap(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            a = inp[0].detach().float().abs().reshape(-1)
            if a.numel() > 4096:
                a = a[:: max(1, a.numel() // 4096)]
            sample_abs_p_values.append(a.cpu())

        cap_hooks.append(ffn.down.register_forward_pre_hook(_cap))
    try:
        if token_batches:
            with torch.no_grad():
                _ = model(token_batches[0].to(device=dev, dtype=torch.long))
    finally:
        for h in cap_hooks:
            h.remove()

    all_abs = torch.cat(sample_abs_p_values) if sample_abs_p_values else torch.zeros(1)
    fragility_curve: dict[str, dict[str, float]] = {}
    saved_dz = [(ffn, ffn.deadzone_tau, ffn.deadzone_mode) for _, _, ffn in ffns]
    try:
        for rho in rhos:
            r = float(rho)
            if r <= 0.0:
                fragility_curve[f"{r:.2f}"] = {"tau": 0.0, "ce": base_ce, "delta_ce": 0.0}
                continue
            nz = all_abs[all_abs > 0]
            tau = float(torch.quantile(nz, min(max(r, 0.0), 1.0)).item()) if nz.numel() > 0 else 0.0
            for _, _, ffn in ffns:
                ffn.deadzone_tau = tau
                ffn.deadzone_mode = "hard_ste"
            ce_r = _mean_ce(model, token_batches, dev)
            fragility_curve[f"{r:.2f}"] = {"tau": tau, "ce": ce_r, "delta_ce": ce_r - base_ce}
    finally:
        for ffn, old_tau, old_mode in saved_dz:
            ffn.deadzone_tau = old_tau
            ffn.deadzone_mode = old_mode
        if was_training:
            model.train()

    # Optional W_down cosine lineage against parent checkpoint
    lineage: dict[str, float] = {}
    if parent_state_dict is not None:
        sd = model.state_dict()
        for name, _, _ in ffns:
            k = f"{name}.down.weight"
            if k in sd and k in parent_state_dict and sd[k].shape == parent_state_dict[k].shape:
                w = sd[k].detach().float().reshape(-1)
                p = parent_state_dict[k].detach().to(w.device, dtype=torch.float32).reshape(-1)
                denom = (w.norm() * p.norm()).clamp(min=1e-12)
                lineage[k] = float((torch.dot(w, p) / denom).item())

    # Aggregate summary
    seen_mods = [m for m in per_module.values() if m["firing_rate"] > 0.0 or m["exact_zero_sparsity"] > 0.0]
    mean_kurt = sum(float(m["kurtosis"]) for m in seen_mods) / max(1, len(seen_mods))
    mean_sparsity = sum(float(m["exact_zero_sparsity"]) for m in seen_mods) / max(1, len(seen_mods))
    mean_dead = sum(float(m["dead_frac"]) for m in seen_mods) / max(1, len(seen_mods))
    mixer_kinds = [getattr(b, "kind", "unknown") for b in getattr(model, "layers", ())]

    return {
        "base_ce": base_ce,
        "mean_kurtosis": mean_kurt,
        "mean_exact_zero_sparsity": mean_sparsity,
        "mean_dead_frac": mean_dead,
        "mixer_breakdown": {str(i): k for i, k in enumerate(mixer_kinds)},
        "fragility_curve": fragility_curve,
        "per_module": per_module,
        "w_down_lineage_cosine": lineage,
        "verdict": "PASS" if mean_dead < 0.90 else "WARN",
    }


__all__ = ["run_cleanliness_gate"]
