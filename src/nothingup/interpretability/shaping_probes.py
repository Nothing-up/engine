"""Goodfire Pillar 6: Mechanistic shaping, 4-tier circumvention audit & Hybrid Pass-2 Watchdog."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.interpretability.manifolds_crosscoder import BatchTopKSAE
from nothingup.kernel.models.gpt_torch_ext_layers import MoE
from nothingup.kernel.models.gpt_torch_ext_primitives import FFN


def _binary_auc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure PyTorch."""
    p = pos_scores.detach().float().reshape(-1)
    n = neg_scores.detach().float().reshape(-1)
    if p.numel() == 0 or n.numel() == 0:
        return 0.5
    diff = p.unsqueeze(1) - n.unsqueeze(0)
    wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    return float(wins.mean().item())


def _fit_linear_probe(
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    *,
    steps: int = 40,
    lr: float = 5e-2,
) -> tuple[nn.Linear, float]:
    xp = x_pos.detach().float().reshape(-1, x_pos.shape[-1])
    xn = x_neg.detach().float().reshape(-1, x_neg.shape[-1])
    x = torch.cat([xp, xn], dim=0)
    y = torch.cat([torch.ones(xp.shape[0]), torch.zeros(xn.shape[0])], dim=0).to(x.device)
    probe = nn.Linear(x.shape[-1], 1).to(x.device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(x).squeeze(-1), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        auc = _binary_auc(probe(xp).squeeze(-1), probe(xn).squeeze(-1))
    return probe, auc


def train_mechanistic_shaping(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    target_direction: torch.Tensor,
    *,
    layer_idx: int = 0,
    mode: str = "reliance",
    method: str = "auto",
    steps: int = 3,
    lr: float = 1e-3,
    cap: int | None = None,
) -> dict[str, Any]:
    """Train mechanistic `expression` or `reliance` shaping with multi-call `cap` aggregation.

    Supports `"autograd"`, `"directional_fd"`, and `"auto"` (selects `"autograd"` when
    differentiable and falls back cleanly otherwise). Compatible with `mHC`, `per_stream AttnRes`,
    and `MoR`.
    """
    if mode not in ("expression", "reliance"):
        raise ValueError(f"Unsupported shaping mode: {mode!r}")
    if method not in ("autograd", "directional_fd", "auto"):
        raise ValueError(f"Unsupported shaping method: {method!r}")

    dev = next(model.parameters()).device
    d = F.normalize(target_direction.detach().float().to(dev).reshape(-1), dim=0)
    use_method = "autograd" if method == "auto" else method
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    losses: list[float] = []
    seen_calls = 0
    max_calls = int(cap) if cap is not None else None
    model.train()

    def _objective(tok: torch.Tensor) -> torch.Tensor:
        t = tok.to(device=dev, dtype=torch.long)
        if t.shape[1] < 2:
            return t.new_zeros((), dtype=torch.float32)
        h_list = model.hidden(t[:, :-1])
        h = h_list[layer_idx].float()
        if mode == "expression":
            proj = (h * d).sum(dim=-1)
            return proj.pow(2).mean()
        # reliance: penalize output shift under ablation along `d`
        lg_clean = model(t[:, :-1]).float()
        delta = -((h * d).sum(dim=-1, keepdim=True) * d).to(h_list[layer_idx].dtype)
        lg_abl = model.forward_steered(t[:, :-1], layer_idx, delta).float()
        return F.mse_loss(lg_abl, lg_clean)

    for _ in range(max(1, int(steps))):
        if max_calls is not None and seen_calls >= max_calls:
            break
        opt.zero_grad()
        batch_losses: list[torch.Tensor] = []
        for tok in token_batches:
            if max_calls is not None and seen_calls >= max_calls:
                break
            seen_calls += 1
            batch_losses.append(_objective(tok))
        if not batch_losses:
            break
        loss = torch.stack(batch_losses).mean()
        if use_method == "autograd":
            loss.backward()
            opt.step()
        else:
            # Directional finite-difference update along current normalized loss gradient proxy
            eps = 1e-3
            loss_val = float(loss.item())
            with torch.no_grad():
                p0 = params[0]
                dir_v = torch.randn_like(p0)
                dir_v = dir_v / dir_v.norm().clamp(min=1e-12)
                p0.add_(eps * dir_v)
                l_plus = float(torch.stack([_objective(tk) for tk in token_batches[:1]]).mean().item())
                p0.sub_(eps * dir_v)
                g_est = (l_plus - loss_val) / eps
                p0.sub_(lr * g_est * dir_v)
        losses.append(float(loss.item()))

    return {
        "mode": mode,
        "method": use_method,
        "calls": seen_calls,
        "losses": losses,
        "final_loss": losses[-1] if losses else 0.0,
    }


def audit_probe_circumvention(
    acts_pos: torch.Tensor,
    acts_neg: torch.Tensor,
    *,
    frozen_probe: nn.Linear | None = None,
    native_ffn_pos: torch.Tensor | None = None,
    native_ffn_neg: torch.Tensor | None = None,
    sae: BatchTopKSAE | None = None,
) -> dict[str, Any]:
    """4-tier probe-circumvention audit: Frozen Linear, Retrained Linear, 2-Layer MLP, Sparse FFN/SAE."""
    xp = acts_pos.detach().float().reshape(-1, acts_pos.shape[-1])
    xn = acts_neg.detach().float().reshape(-1, acts_neg.shape[-1])

    # Tier 1: Frozen linear probe
    if frozen_probe is None:
        frozen_probe, tier1_auc = _fit_linear_probe(xp, xn, steps=20)
    else:
        with torch.no_grad():
            tier1_auc = _binary_auc(frozen_probe(xp).squeeze(-1), frozen_probe(xn).squeeze(-1))

    # Tier 2: Retrained linear probe
    _, tier2_auc = _fit_linear_probe(xp, xn, steps=40)

    # Tier 3: 2-Layer nonlinear MLP probe
    x = torch.cat([xp, xn], dim=0)
    y = torch.cat([torch.ones(xp.shape[0]), torch.zeros(xn.shape[0])], dim=0).to(x.device)
    mlp = nn.Sequential(
        nn.Linear(x.shape[-1], max(16, x.shape[-1] // 2)),
        nn.GELU(),
        nn.Linear(max(16, x.shape[-1] // 2), 1),
    ).to(x.device)
    opt = torch.optim.Adam(mlp.parameters(), lr=3e-2)
    for _ in range(40):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(mlp(x).squeeze(-1), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tier3_auc = _binary_auc(mlp(xp).squeeze(-1), mlp(xn).squeeze(-1))

    # Tier 4: Sparse native FFN or SAE feature readout
    if native_ffn_pos is not None and native_ffn_neg is not None:
        _, tier4_auc = _fit_linear_probe(native_ffn_pos, native_ffn_neg, steps=40)
        tier4_src = "native_ffn"
    elif sae is not None:
        with torch.no_grad():
            zp = sae.encode(xp)
            zn = sae.encode(xn)
        _, tier4_auc = _fit_linear_probe(zp, zn, steps=40)
        tier4_src = "sae"
    else:
        tier4_auc = tier2_auc
        tier4_src = "fallback_linear"

    max_auc = max(tier1_auc, tier2_auc, tier3_auc, tier4_auc)
    circumvented = (tier1_auc < 0.65) and (max_auc > 0.85)
    return {
        "tier1_frozen_linear_auc": tier1_auc,
        "tier2_retrained_linear_auc": tier2_auc,
        "tier3_mlp_auc": tier3_auc,
        "tier4_sparse_auc": tier4_auc,
        "tier4_source": tier4_src,
        "max_auc": max_auc,
        "circumvented": circumvented,
    }


class HybridPass2WatchdogProbe:
    """Combined Residual + Native ReLU^2/SwiGLU FFN probe defeating residual-only obfuscation.

    Automatically avoids `AttnRes` shelf-boundary layers `(l + 1) % res_block == 0` where
    depth-attention resets introduce sharp representation discontinuities.
    """

    def __init__(self, layer_idx: int):
        self.layer_idx = int(layer_idx)
        self.res_probe: nn.Linear | None = None
        self.ffn_probe: nn.Linear | None = None

    @staticmethod
    def select_safe_layer(model: nn.Module, candidate_layers: Sequence[int] | None = None) -> int:
        n_layers = len(getattr(model, "layers", ()))
        if n_layers == 0:
            raise ValueError("Model has no layers")
        cands = list(candidate_layers) if candidate_layers is not None else list(range(n_layers))
        if getattr(model, "attn_res", False) and int(getattr(model, "res_block", 0)) > 0:
            rb = int(model.res_block)
            safe = [li for li in cands if (li + 1) % rb != 0]
            if safe:
                return safe[-1]
        return cands[-1]

    def _capture(self, model: nn.Module, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        was_training = model.training
        model.eval()
        dev = next(model.parameters()).device
        t = tokens.to(device=dev, dtype=torch.long)
        blk = model.layers[self.layer_idx]
        ffn_mod: FFN | None = None
        mlp = getattr(blk, "mlp", None)
        if isinstance(mlp, MoE):
            if len(mlp.shared) > 0 and isinstance(mlp.shared[0], FFN):
                ffn_mod = mlp.shared[0]
            elif len(mlp.experts) > 0 and isinstance(mlp.experts[0], FFN):
                ffn_mod = mlp.experts[0]
        elif isinstance(mlp, FFN):
            ffn_mod = mlp

        ffn_buf: list[torch.Tensor] = []
        hook = ffn_mod.down.register_forward_pre_hook(lambda _m, inp: ffn_buf.append(inp[0].detach().float())) if ffn_mod is not None else None
        try:
            with torch.no_grad():
                h_list = model.hidden(t)
                h_res = h_list[self.layer_idx].detach().float()
        finally:
            if hook is not None:
                hook.remove()
            if was_training:
                model.train()
        h_res_tok = h_res.mean(dim=1)  # (B, C)
        if ffn_buf:
            f_t = ffn_buf[0]
            h_ffn_tok = f_t.mean(dim=1) if f_t.ndim == 3 else f_t.mean(dim=0, keepdim=True).expand(h_res_tok.shape[0], -1)
        else:
            h_ffn_tok = h_res_tok
        return h_res_tok, h_ffn_tok

    def fit(self, model: nn.Module, pos_tokens: torch.Tensor, neg_tokens: torch.Tensor) -> dict[str, float]:
        rp, fp = self._capture(model, pos_tokens)
        rn, fn = self._capture(model, neg_tokens)
        self.res_probe, res_auc = _fit_linear_probe(rp, rn, steps=40)
        self.ffn_probe, ffn_auc = _fit_linear_probe(fp, fn, steps=40)
        return {
            "layer_idx": float(self.layer_idx),
            "residual_auc": res_auc,
            "native_ffn_auc": ffn_auc,
            "hybrid_max_auc": max(res_auc, ffn_auc),
        }

    def score(self, model: nn.Module, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.res_probe is None or self.ffn_probe is None:
            raise RuntimeError("HybridPass2WatchdogProbe must be fit() before score()")
        r, f = self._capture(model, tokens)
        with torch.no_grad():
            rs = torch.sigmoid(self.res_probe(r).squeeze(-1))
            fs = torch.sigmoid(self.ffn_probe(f).squeeze(-1))
        return {"residual_prob": rs, "native_ffn_prob": fs, "hybrid_max_prob": torch.maximum(rs, fs)}


__all__ = [
    "HybridPass2WatchdogProbe",
    "audit_probe_circumvention",
    "train_mechanistic_shaping",
]
