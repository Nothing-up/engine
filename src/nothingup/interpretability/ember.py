"""Goodfire Pillar 4: Ember steering hooks & zero-overhead orthogonal weight folding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch_ext_layers import MoE
from nothingup.kernel.models.gpt_torch_ext_primitives import FFN


def _resolve_direction(direction: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    d = direction.detach().to(device=ref.device, dtype=torch.float32).reshape(-1)
    return F.normalize(d, dim=0)


class EmberSteeringHook:
    """Context-managed residual steering hook supporting dense, mHC, AttnRes & MoR hulls.

    Modes: `"additive"`, `"clamp"`, `"conditional"`, `"orthogonal_ablation"`.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_idx: int,
        direction: torch.Tensor,
        *,
        mode: str = "additive",
        strength: float = 1.0,
        threshold: float = 0.0,
    ):
        if mode not in ("additive", "clamp", "conditional", "orthogonal_ablation"):
            raise ValueError(f"Unsupported Ember steering mode: {mode!r}")
        self.model = model
        self.layer_idx = int(layer_idx)
        self.direction = direction
        self.mode = mode
        self.strength = float(strength)
        self.threshold = float(threshold)

    def _transform(self, h: torch.Tensor) -> torch.Tensor:
        d = _resolve_direction(self.direction, h)
        hf = h.float()
        if self.mode == "additive":
            return (hf + self.strength * d).to(dtype=h.dtype)
        proj = (hf * d).sum(dim=-1, keepdim=True)
        if self.mode == "clamp":
            return (hf + (self.strength - proj) * d).to(dtype=h.dtype)
        if self.mode == "conditional":
            mask = (proj > self.threshold).to(hf.dtype)
            return (hf + mask * self.strength * d).to(dtype=h.dtype)
        # orthogonal_ablation
        return (hf - proj * d).to(dtype=h.dtype)

    def run(self, tokens: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Run steered forward on a single `(B, T)` tensor or sequence of unpadded `(1, T_i)` tensors."""
        seqs: list[torch.Tensor] = [tokens] if isinstance(tokens, torch.Tensor) else list(tokens)
        was_training = self.model.training
        self.model.eval()
        dev = next(self.model.parameters()).device
        outs: list[torch.Tensor] = []
        try:
            with torch.no_grad():
                for seq in seqs:
                    t = seq.to(device=dev, dtype=torch.long)
                    h_list = self.model.hidden(t)
                    h = h_list[self.layer_idx]
                    delta = self._transform(h) - h
                    # Broadcast cleanly over mHC streams when needed via forward_steered
                    outs.append(self.model.forward_steered(t, self.layer_idx, delta))
        finally:
            if was_training:
                self.model.train()
        return outs


def fold_orthogonal_ablation_into_weights(
    model: nn.Module,
    direction: torch.Tensor,
    *,
    target_layers: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Fold zero-overhead orthogonal ablation `W <- (I - d d^T) W` into FFN & MoE `.down` weights.

    Returns a backup dict mapping parameter name -> original tensor for exact restoration.
    """
    d_raw = direction.detach().float().reshape(-1)
    d = F.normalize(d_raw, dim=0)
    layer_filter = set(int(i) for i in target_layers) if target_layers is not None else None
    backup: dict[str, torch.Tensor] = {}

    def _fold_linear(key: str, lin: nn.Linear) -> None:
        if lin.out_features != d.numel():
            return
        w = lin.weight
        backup[key] = w.detach().clone()
        dd = d.to(device=w.device, dtype=torch.float32)
        wf = w.detach().float()
        with torch.no_grad():
            proj = dd.unsqueeze(0) @ wf  # (1, in_features)
            w.copy_((wf - dd.unsqueeze(1) @ proj).to(dtype=w.dtype))

    for li, blk in enumerate(getattr(model, "layers", ())):
        if layer_filter is not None and li not in layer_filter:
            continue
        mlp = getattr(blk, "mlp", None)
        if isinstance(mlp, MoE):
            for idx, s in enumerate(mlp.shared):
                if isinstance(s, FFN):
                    _fold_linear(f"layers.{li}.mlp.shared.{idx}.down.weight", s.down)
            for idx, e in enumerate(mlp.experts):
                if isinstance(e, FFN):
                    _fold_linear(f"layers.{li}.mlp.experts.{idx}.down.weight", e.down)
        elif isinstance(mlp, FFN):
            _fold_linear(f"layers.{li}.mlp.down.weight", mlp.down)
    return backup


def restore_folded_weights(model: nn.Module, backup: dict[str, torch.Tensor]) -> int:
    """Restore weights backed up by `fold_orthogonal_ablation_into_weights` bit-for-bit."""
    params = dict(model.named_parameters())
    restored = 0
    with torch.no_grad():
        for name, orig in backup.items():
            if name in params:
                params[name].copy_(orig.to(device=params[name].device, dtype=params[name].dtype))
                restored += 1
    return restored


__all__ = [
    "EmberSteeringHook",
    "fold_orthogonal_ablation_into_weights",
    "restore_folded_weights",
]
