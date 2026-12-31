"""Goodfire Pillar 3: Stochastic Parameter Decomposition (SPD) for dense FFN & MoE."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch_ext_layers import MoE
from nothingup.kernel.models.gpt_torch_ext_primitives import FFN


class SPDLinear(nn.Module):
    """Rank-1 subnetwork decomposition of a linear weight `W ~= sum_c g_c * u_c v_c^T`."""

    def __init__(self, target: nn.Linear, n_components: int = 8):
        super().__init__()
        self.out_features = target.out_features
        self.in_features = target.in_features
        self.n_components = int(n_components)
        w = target.weight.detach().float()
        self.register_buffer("target_weight", w)
        self.U = nn.Parameter(torch.randn(self.n_components, self.out_features) * 0.05)
        self.V = nn.Parameter(torch.randn(self.n_components, self.in_features) * 0.05)
        self.gate_logits = nn.Parameter(torch.zeros(self.n_components))

    def reconstructed_weight(self) -> torch.Tensor:
        g = torch.sigmoid(self.gate_logits)
        return torch.einsum("c,co,ci->oi", g, self.U, self.V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.reconstructed_weight().to(dtype=x.dtype, device=x.device)
        return F.linear(x, w)

    def loss(self, x: torch.Tensor, sparsity_weight: float = 1e-3) -> torch.Tensor:
        xf = x.float()
        w_hat = self.reconstructed_weight()
        y_tgt = F.linear(xf, self.target_weight)
        y_hat = F.linear(xf, w_hat)
        fn_loss = F.mse_loss(y_hat, y_tgt)
        wt_loss = F.mse_loss(w_hat, self.target_weight)
        sp_loss = sparsity_weight * torch.sigmoid(self.gate_logits).sum()
        return fn_loss + 0.5 * wt_loss + sp_loss


def _discover_down_projections(
    model: nn.Module,
    *,
    include_routed: bool = False,
    max_modules: int | None = None,
) -> dict[str, nn.Linear]:
    """Discover dense `FFN.down` and MoE `shared.*` (and optional `experts.*`) `.down` linears."""
    found: dict[str, nn.Linear] = {}
    moe_ids: set[int] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, MoE):
            for idx, s in enumerate(mod.shared):
                if isinstance(s, FFN):
                    found[f"{name}.shared.{idx}.down"] = s.down
                    moe_ids.add(id(s.down))
            if include_routed:
                for idx, e in enumerate(mod.experts):
                    if isinstance(e, FFN):
                        found[f"{name}.experts.{idx}.down"] = e.down
                        moe_ids.add(id(e.down))
            else:
                for e in mod.experts:
                    if isinstance(e, FFN):
                        moe_ids.add(id(e.down))
    for name, mod in model.named_modules():
        if isinstance(mod, FFN) and id(mod.down) not in moe_ids:
            found[f"{name}.down"] = mod.down
    if max_modules is not None:
        return dict(list(found.items())[:max_modules])
    return found


def capture_module_inputs(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    target_modules: dict[str, nn.Linear],
) -> dict[str, torch.Tensor]:
    """Capture flattened input activations `(N, in_features)` to each target `nn.Linear`."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    bufs: dict[str, list[torch.Tensor]] = {k: [] for k in target_modules}
    hooks = []
    for k, lin in target_modules.items():
        def _h(_m: nn.Module, inp: tuple[torch.Tensor, ...], _k: str = k) -> None:
            bufs[_k].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())

        hooks.append(lin.register_forward_pre_hook(_h))
    try:
        with torch.no_grad():
            for tok in token_batches:
                _ = model(tok.to(device=dev, dtype=torch.long))
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()
    return {k: torch.cat(v, dim=0) for k, v in bufs.items() if v}


class SPDLayerSuite:
    """Suite of `SPDLinear` decompositions across dense FFN and MoE projections."""

    def __init__(
        self,
        model: nn.Module,
        *,
        n_components: int = 8,
        include_routed: bool = False,
        max_modules: int | None = 8,
    ):
        self.targets = _discover_down_projections(
            model, include_routed=include_routed, max_modules=max_modules
        )
        self.spds: dict[str, SPDLinear] = {
            k: SPDLinear(lin, n_components=n_components) for k, lin in self.targets.items()
        }

    def fit_all(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        steps: int = 30,
        lr: float = 2e-2,
        sparsity_weight: float = 1e-3,
    ) -> dict[str, dict[str, float]]:
        report: dict[str, dict[str, float]] = {}
        for k, spd in self.spds.items():
            x = inputs.get(k)
            if x is None or x.numel() == 0:
                continue
            spd = spd.to(x.device)
            opt = torch.optim.Adam(spd.parameters(), lr=lr)
            last_loss = 0.0
            for _ in range(max(1, int(steps))):
                opt.zero_grad()
                loss = spd.loss(x, sparsity_weight=sparsity_weight)
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
            with torch.no_grad():
                w_err = float(F.mse_loss(spd.reconstructed_weight(), spd.target_weight).item())
                active_c = float((torch.sigmoid(spd.gate_logits) > 0.5).sum().item())
            report[k] = {"loss": last_loss, "weight_mse": w_err, "active_components": active_c}
        return report


def compare_spd_to_native_neurons(suite: SPDLayerSuite) -> dict[str, float]:
    """Measure max cosine alignment between learned SPD input vectors `V` and native neurons."""
    per_layer: dict[str, float] = {}
    for k, spd in suite.spds.items():
        v_norm = F.normalize(spd.V.detach().float(), dim=-1)  # (C, in_features)
        # Native neuron basis is identity rows e_j; max |v_{c,j}| is max cosine to a native neuron
        max_cos = float(v_norm.abs().max(dim=-1).values.mean().item())
        per_layer[k] = max_cos
    return per_layer


__all__ = [
    "SPDLayerSuite",
    "SPDLinear",
    "capture_module_inputs",
    "compare_spd_to_native_neurons",
]
