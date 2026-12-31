"""Goodfire Pillars 1 & 2: BatchTopK SAE, Concept Manifold Audits & Crosscoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchTopKSAE(nn.Module):
    """BatchTopK Sparse Autoencoder with AuxK dead-latent revival."""

    def __init__(self, d_in: int, d_hidden: int, k: int = 8):
        super().__init__()
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.k = max(1, min(int(k), self.d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))
        self.W_enc = nn.Parameter(torch.empty(self.d_hidden, self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.d_hidden))
        self.W_dec = nn.Parameter(torch.empty(self.d_in, self.d_hidden))
        nn.init.kaiming_uniform_(self.W_enc)
        with torch.no_grad():
            self.W_dec.copy_(F.normalize(self.W_enc.t(), dim=0))
        self.register_buffer("dead_steps", torch.zeros(self.d_hidden, dtype=torch.long), persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xc = x - self.b_dec
        pre = F.relu(F.linear(xc, self.W_enc, self.b_enc))
        if pre.ndim == 1:
            vals, idx = torch.topk(pre, self.k, dim=-1)
            return torch.zeros_like(pre).scatter_(-1, idx, vals)
        flat = pre.reshape(-1, self.d_hidden)
        total_k = max(1, min(flat.numel(), self.k * flat.shape[0]))
        vals, idx = torch.topk(flat.reshape(-1), total_k)
        z = torch.zeros_like(flat.reshape(-1)).scatter_(0, idx, vals).reshape(pre.shape)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z, self.W_dec, self.b_dec)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    def loss(self, x: torch.Tensor, aux_weight: float = 1e-2) -> tuple[torch.Tensor, torch.Tensor]:
        x_hat, z = self.forward(x)
        mse = F.mse_loss(x_hat, x)
        if self.training:
            with torch.no_grad():
                fired = (z.reshape(-1, self.d_hidden) > 0).any(dim=0)
                self.dead_steps = torch.where(fired, torch.zeros_like(self.dead_steps), self.dead_steps + 1)
            dead_mask = self.dead_steps >= 10
            if dead_mask.any() and aux_weight > 0.0:
                res = x - x_hat.detach()
                pre = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc)) * dead_mask.to(x.dtype)
                k_aux = min(self.k, int(dead_mask.sum().item()))
                vals, idx = torch.topk(pre.reshape(-1, self.d_hidden), k_aux, dim=-1)
                z_aux = torch.zeros_like(pre.reshape(-1, self.d_hidden)).scatter_(-1, idx, vals)
                res_hat = F.linear(z_aux, self.W_dec)
                aux = aux_weight * F.mse_loss(res_hat, res.reshape(-1, self.d_in))
                return mse + aux, z
        return mse, z


def train_sae(
    acts: torch.Tensor,
    *,
    d_hidden: int | None = None,
    k: int = 8,
    steps: int = 60,
    lr: float = 1e-2,
    seed: int = 0,
) -> tuple[BatchTopKSAE, dict[str, float]]:
    """Train a `BatchTopKSAE` on flattened activations `(N, D)`."""
    torch.manual_seed(seed)
    x = acts.detach().float().reshape(-1, acts.shape[-1])
    d_in = x.shape[-1]
    dh = int(d_hidden) if d_hidden is not None else d_in * 4
    sae = BatchTopKSAE(d_in, dh, k=k).to(x.device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    sae.train()
    last_loss = 0.0
    last_l0 = 0.0
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        loss, z = sae.loss(x)
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.W_dec.copy_(F.normalize(sae.W_dec, dim=0))
        last_loss = float(loss.item())
        last_l0 = float((z > 0).float().sum(dim=-1).mean().item())
    sae.eval()
    with torch.no_grad():
        x_hat, _ = sae(x)
        var_x = x.var().clamp(min=1e-12)
        ev = float(1.0 - (x - x_hat).var() / var_x)
    return sae, {"loss": last_loss, "l0": last_l0, "explained_variance": ev}


def evaluate_sae_ce_recovery(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    layer_idx: int,
    sae: BatchTopKSAE,
) -> dict[str, float]:
    """Measure CE recovery when replacing layer `layer_idx`'s residual stream with `sae(h)`."""
    was_training = model.training
    model.eval()
    sae.eval()
    dev = next(model.parameters()).device

    def _ce(replace: bool) -> float:
        total = 0.0
        n_tok = 0
        with torch.no_grad():
            for tok in token_batches:
                t = tok.to(device=dev, dtype=torch.long)
                if t.shape[1] < 2:
                    continue
                if not replace:
                    lg = model(t[:, :-1])
                else:
                    h_list = model.hidden(t[:, :-1])
                    h = h_list[layer_idx]
                    h_hat, _ = sae(h.float())
                    delta = (h_hat.to(h.dtype) - h)
                    lg = model.forward_steered(t[:, :-1], layer_idx, delta)
                y = t[:, 1:]
                total += float(
                    F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item()
                )
                n_tok += int(y.numel())
        return total / max(1, n_tok)

    ce_clean = _ce(False)
    ce_sae = _ce(True)
    if was_training:
        model.train()
    return {
        "ce_clean": ce_clean,
        "ce_sae": ce_sae,
        "delta_ce": ce_sae - ce_clean,
        "ce_recovery": float(ce_clean / max(ce_sae, 1e-8)),
    }


def audit_concept_manifolds(
    acts: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    k_neighbors: int = 8,
) -> dict[str, float]:
    """Audit concept manifold geometry: Levina-Bickel ID, Trustworthiness, Continuity, Linearity R^2 & Fracturing."""
    x = acts.detach().float().reshape(-1, acts.shape[-1])
    n = x.shape[0]
    k = max(2, min(int(k_neighbors), max(2, n - 2)))
    if n <= 3:
        return {
            "intrinsic_dim": 0.0,
            "trustworthiness": 1.0,
            "continuity": 1.0,
            "linearity_r2": 0.0,
            "fracturing_index": 0.0,
        }

    # Pairwise distances in original space
    dists = torch.cdist(x, x)
    dists.fill_diagonal_(float("inf"))
    d_sorted, nn_idx = torch.topk(dists, k, dim=-1, largest=False)
    d_k = d_sorted[:, -1:].clamp(min=1e-9)
    d_inner = d_sorted[:, :-1].clamp(min=1e-9)
    # Levina-Bickel MLE intrinsic dimension
    mle_inv = torch.log(d_k / d_inner).mean(dim=-1).clamp(min=1e-6)
    id_est = float((1.0 / mle_inv).mean().item())

    # 2D PCA projection for Trustworthiness & Continuity
    xc = x - x.mean(dim=0, keepdim=True)
    q_rank = min(2, xc.shape[0], xc.shape[1])
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    proj = xc @ vh[:q_rank].t()
    p_dists = torch.cdist(proj, proj)
    p_dists.fill_diagonal_(float("inf"))
    _, p_nn = torch.topk(p_dists, k, dim=-1, largest=False)

    # Exact rank-penalty Trustworthiness & Continuity
    orig_ranks = torch.argsort(torch.argsort(dists, dim=-1), dim=-1) + 1
    proj_ranks = torch.argsort(torch.argsort(p_dists, dim=-1), dim=-1) + 1
    norm_factor = max(1.0, float(n * k * (2 * n - 3 * k - 1)))
    trust_pen = 0.0
    cont_pen = 0.0
    for i in range(n):
        orig_set = set(nn_idx[i].tolist())
        proj_set = set(p_nn[i].tolist())
        for j in proj_set - orig_set:
            trust_pen += max(0.0, float(orig_ranks[i, j].item()) - k)
        for j in orig_set - proj_set:
            cont_pen += max(0.0, float(proj_ranks[i, j].item()) - k)
    trust = float(max(0.0, min(1.0, 1.0 - (2.0 / norm_factor) * trust_pen)))
    cont = float(max(0.0, min(1.0, 1.0 - (2.0 / norm_factor) * cont_pen)))

    # Linearity R^2 (variance explained by top-1 direction, or linear regression onto labels)
    svals = torch.linalg.svdvals(xc)
    if labels is not None and labels.numel() == n:
        y = labels.detach().float().to(x.device)
        yc = y - y.mean()
        w, *_ = (torch.linalg.lstsq(xc, yc.unsqueeze(-1)).solution, None)
        pred = (xc @ w).squeeze(-1)
        ss_res = float((yc - pred).pow(2).sum().item())
        ss_tot = float(yc.pow(2).sum().clamp(min=1e-12).item())
        lin_r2 = float(max(0.0, 1.0 - ss_res / ss_tot))
    else:
        ev = svals.pow(2)
        lin_r2 = float((ev[0] / ev.sum().clamp(min=1e-12)).item())

    # Fracturing index: normalized variance of local intrinsic dims
    local_id = 1.0 / mle_inv
    fracturing = float((local_id.std() / local_id.mean().clamp(min=1e-6)).item())

    return {
        "intrinsic_dim": id_est,
        "trustworthiness": trust,
        "continuity": cont,
        "linearity_r2": lin_r2,
        "fracturing_index": fracturing,
    }


class BatchTopKCrosscoder(nn.Module):
    """Shared-latent BatchTopK Crosscoder for multi-arm bakeoff & cooldown diffing."""

    def __init__(self, n_models: int, d_in: int, d_hidden: int, k: int = 8):
        super().__init__()
        self.n_models = int(n_models)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.k = max(1, min(int(k), self.d_hidden))
        self.W_enc = nn.Parameter(torch.empty(self.n_models, self.d_hidden, self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.d_hidden))
        self.W_dec = nn.Parameter(torch.empty(self.n_models, self.d_in, self.d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(self.n_models, self.d_in))
        nn.init.normal_(self.W_enc, std=0.05)
        nn.init.normal_(self.W_dec, std=0.05)

    def encode(self, xs: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(xs) != self.n_models:
            raise ValueError(f"Expected {self.n_models} tensors, got {len(xs)}")
        pre = sum(F.linear(xs[m] - self.b_dec[m], self.W_enc[m]) for m in range(self.n_models))
        pre = F.relu(pre + self.b_enc)
        flat = pre.reshape(-1, self.d_hidden)
        total_k = max(1, min(flat.numel(), self.k * flat.shape[0]))
        vals, idx = torch.topk(flat.reshape(-1), total_k)
        return torch.zeros_like(flat.reshape(-1)).scatter_(0, idx, vals).reshape(pre.shape)

    def decode(self, z: torch.Tensor) -> list[torch.Tensor]:
        return [F.linear(z, self.W_dec[m], self.b_dec[m]) for m in range(self.n_models)]

    def forward(self, xs: Sequence[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        z = self.encode(xs)
        return self.decode(z), z


def train_crosscoder(
    model_acts: Sequence[torch.Tensor],
    *,
    d_hidden: int | None = None,
    k: int = 8,
    steps: int = 50,
    lr: float = 1e-2,
    seed: int = 0,
) -> tuple[BatchTopKCrosscoder, dict[str, float]]:
    """Train a `BatchTopKCrosscoder` over aligned activations from `M` models."""
    torch.manual_seed(seed)
    xs = [a.detach().float().reshape(-1, a.shape[-1]) for a in model_acts]
    d_in = xs[0].shape[-1]
    dh = int(d_hidden) if d_hidden is not None else d_in * 2
    cc = BatchTopKCrosscoder(len(xs), d_in, dh, k=k).to(xs[0].device)
    opt = torch.optim.Adam(cc.parameters(), lr=lr)
    cc.train()
    last_loss = 0.0
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        outs, _ = cc(xs)
        loss = sum(F.mse_loss(o, x) for o, x in zip(outs, xs, strict=True))
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
    cc.eval()
    return cc, {"loss": last_loss}


def compute_exclusivity_profile(crosscoder: BatchTopKCrosscoder) -> torch.Tensor:
    """Return per-feature normalized decoder norm shares `(d_hidden, n_models)`."""
    norms = crosscoder.W_dec.detach().float().norm(dim=1).t()  # (d_hidden, n_models)
    return norms / norms.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def classify_features(
    crosscoder: BatchTopKCrosscoder,
    *,
    exclusive_thresh: float = 0.70,
) -> dict[str, Any]:
    """Classify crosscoder features into shared vs. arm-exclusive buckets."""
    prof = compute_exclusivity_profile(crosscoder)
    mx, arg = prof.max(dim=-1)
    is_excl = mx >= float(exclusive_thresh)
    counts = {"shared": int((~is_excl).sum().item())}
    for m in range(crosscoder.n_models):
        counts[f"model_{m}_only"] = int((is_excl & (arg == m)).sum().item())
    return {"counts": counts, "exclusivity_profile": prof}


__all__ = [
    "BatchTopKCrosscoder",
    "BatchTopKSAE",
    "audit_concept_manifolds",
    "classify_features",
    "compute_exclusivity_profile",
    "evaluate_sae_ce_recovery",
    "train_crosscoder",
    "train_sae",
]
