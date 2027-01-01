"""Goodfire Pillar 5: Exact O(P) streaming empirical-Fisher preference-pair data debugging."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _seq_logprob(model: nn.Module, seq: torch.Tensor, *, average: bool = False) -> torch.Tensor:
    """Return sequence log-probability (sum or mean) over tokens `seq` `(1, T)`."""
    if seq.shape[1] < 2:
        return seq.new_zeros((), dtype=torch.float32)
    lg = model(seq[:, :-1]).float()
    logp = F.log_softmax(lg, dim=-1)
    tgt = seq[:, 1:].unsqueeze(-1)
    tok_lp = logp.gather(-1, tgt).squeeze(-1)
    return tok_lp.mean() if average else tok_lp.sum()


def _pair_loss(
    model: nn.Module,
    chosen: torch.Tensor,
    rejected: torch.Tensor,
    *,
    loss_kind: str = "simpo",
    ref_log_ratio: float = 0.0,
    ref_lp_c: float = 0.0,
    ref_lp_r: float = 0.0,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> torch.Tensor:
    avg = loss_kind in ("simpo", "apo_zero")
    lp_c = _seq_logprob(model, chosen, average=avg)
    lp_r = _seq_logprob(model, rejected, average=avg)
    if loss_kind == "simpo":
        margin = float(beta) * (lp_c - lp_r) - float(gamma)
        return -F.logsigmoid(margin)
    if loss_kind == "dpo":
        margin = float(beta) * ((lp_c - lp_r) - float(ref_log_ratio))
        return -F.logsigmoid(margin)
    if loss_kind == "apo_zero":
        # Matches nothingup.kernel.simpo_torch.simpo_loss (D'Oosterlinck et al. 2025)
        r_w = float(beta) * (lp_c - float(ref_lp_c))
        r_l = float(beta) * (lp_r - float(ref_lp_r))
        return -torch.sigmoid(r_w) + torch.sigmoid(r_l)
    raise ValueError(f"Unsupported preference loss_kind: {loss_kind!r}")


def _grad_list(loss: torch.Tensor, params: list[nn.Parameter]) -> list[torch.Tensor]:
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [
        (g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32))
        for g, p in zip(grads, params, strict=True)
    ]


def predict_preference_shifts(
    model: nn.Module,
    tokenized_pairs: Sequence[dict[str, Any]],
    probes: Sequence[dict[str, Any]],
    *,
    loss_kind: str = "simpo",
    ref_log_ratio_mode: str = "initial_detached",
    beta: float = 2.0,
    gamma: float = 0.5,
    lr: float = 1e-4,
) -> dict[str, Any]:
    """Exact O(P) streaming empirical-Fisher prediction of post-train probe shifts.

    Never materializes an `(N_pairs, P)` gradient matrix in memory: computes each probe's
    gradient once (`K * P`), then streams over preference pairs accumulating `dot(g_probe, g_pair)`
    and `||g_pair||^2` directly into scalar pair influence scores.
    """
    if ref_log_ratio_mode not in ("initial_detached", "pair_field"):
        raise ValueError(f"Unsupported ref_log_ratio_mode: {ref_log_ratio_mode!r}")
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    was_training = model.training
    model.eval()

    # 1) Precompute probe gradient directions (K probes)
    probe_names: list[str] = []
    probe_grads: list[list[torch.Tensor]] = []
    for idx, pr in enumerate(probes):
        name = str(pr.get("name") or f"probe_{idx}")
        probe_names.append(name)
        ch = pr["chosen"].to(device=dev, dtype=torch.long)
        rj = pr["rejected"].to(device=dev, dtype=torch.long)
        if ch.ndim == 1:
            ch = ch.unsqueeze(0)
        if rj.ndim == 1:
            rj = rj.unsqueeze(0)
        # Positive probe score = logp(chosen) - logp(rejected)
        score = _seq_logprob(model, ch, average=True) - _seq_logprob(model, rj, average=True)
        probe_grads.append(_grad_list(score, params))

    # 2) Stream preference pairs one-by-one -> O(P) peak memory (never O(N * P))
    n_pairs = len(tokenized_pairs)
    sum_shifts = [0.0 for _ in probe_names]
    pair_influences: list[list[float]] = [[] for _ in probe_names]
    diag_fisher_acc = 0.0

    for pair in tokenized_pairs:
        ch = pair["chosen"].to(device=dev, dtype=torch.long)
        rj = pair["rejected"].to(device=dev, dtype=torch.long)
        if ch.ndim == 1:
            ch = ch.unsqueeze(0)
        if rj.ndim == 1:
            rj = rj.unsqueeze(0)
        ref_lp_c = 0.0
        ref_lp_r = 0.0
        if loss_kind == "dpo":
            if ref_log_ratio_mode == "pair_field":
                ref_lr = float(pair.get("ref_log_ratio", 0.0))
            else:
                with torch.no_grad():
                    ref_lr = float(
                        (_seq_logprob(model, ch, average=False) - _seq_logprob(model, rj, average=False)).item()
                    )
        elif loss_kind == "apo_zero":
            ref_lr = 0.0
            if ref_log_ratio_mode == "pair_field":
                ref_lp_c = float(pair.get("ref_chosen_lp", 0.0))
                ref_lp_r = float(pair.get("ref_rejected_lp", 0.0))
            else:
                with torch.no_grad():
                    ref_lp_c = float(_seq_logprob(model, ch, average=True).item())
                    ref_lp_r = float(_seq_logprob(model, rj, average=True).item())
        else:
            ref_lr = 0.0

        loss = _pair_loss(
            model,
            ch,
            rj,
            loss_kind=loss_kind,
            ref_log_ratio=ref_lr,
            ref_lp_c=ref_lp_c,
            ref_lp_r=ref_lp_r,
            beta=beta,
            gamma=gamma,
        )
        g_pair = _grad_list(loss, params)
        g_norm2 = sum(float((g * g).sum().item()) for g in g_pair)
        diag_fisher_acc += g_norm2 / max(1, n_pairs)

        # First-order SGD update delta_theta = -lr * g_pair => delta_score ~= -lr * <g_probe, g_pair>
        for k_idx, pg in enumerate(probe_grads):
            dot = sum(float((gp * gi).sum().item()) for gp, gi in zip(pg, g_pair, strict=True))
            shift_i = -float(lr) * dot
            pair_influences[k_idx].append(shift_i)
            sum_shifts[k_idx] += shift_i

    if was_training:
        model.train()

    predicted = {name: sum_shifts[i] for i, name in enumerate(probe_names)}
    return {
        "predicted_shifts": predicted,
        "pair_influences": {name: pair_influences[i] for i, name in enumerate(probe_names)},
        "fisher_trace_est": diag_fisher_acc,
        "n_pairs": n_pairs,
    }


def identify_culprit_pairs(
    pair_scores: Sequence[float],
    *,
    categories: Sequence[str] | None = None,
    top_frac: float = 0.10,
) -> tuple[list[int], dict[str, int]]:
    """Return indices & category counts of the most harmful (lowest-score) preference pairs."""
    n = len(pair_scores)
    if n == 0:
        return [], {}
    k = max(1, int(round(n * max(0.0, min(1.0, float(top_frac))))))
    order = sorted(range(n), key=lambda i: float(pair_scores[i]))
    culprits = [i for i in order[:k] if float(pair_scores[i]) < 0.0]
    cat_counts: dict[str, int] = {}
    if categories is not None:
        for i in culprits:
            c = str(categories[i])
            cat_counts[c] = cat_counts.get(c, 0) + 1
    return culprits, cat_counts


def run_pre_posttrain_gate(
    model: nn.Module,
    tokenized_pairs: Sequence[dict[str, Any]],
    probes: Sequence[dict[str, Any]],
    *,
    max_negative_shift: float = -1.0,
    top_frac: float = 0.10,
    loss_kind: str = "simpo",
    ref_log_ratio_mode: str = "initial_detached",
    beta: float = 2.0,
    gamma: float = 0.5,
    lr: float = 1e-4,
    mode: str = "ranking_bucket_scrub",
    max_ranked_culprits: int = 200,
) -> dict[str, Any]:
    """Run Pillar 5 CI gate and emit a structured `PASS | WARN | SCRUB` receipt."""
    res = predict_preference_shifts(
        model,
        tokenized_pairs,
        probes,
        loss_kind=loss_kind,
        ref_log_ratio_mode=ref_log_ratio_mode,
        beta=beta,
        gamma=gamma,
        lr=lr,
    )
    shifts: dict[str, float] = res["predicted_shifts"]
    flagged = [name for name, val in shifts.items() if val < float(max_negative_shift)]
    cats = [str(p.get("category", "uncategorized")) for p in tokenized_pairs]
    buckets = [str(p.get("bucket") or p.get("category") or "uncategorized") for p in tokenized_pairs]

    # Aggregate pair harm across flagged probes (or all probes if none crossed threshold)
    target_probes = flagged if flagged else list(shifts.keys())
    n = len(tokenized_pairs)
    agg_scores = [0.0 for _ in range(n)]
    for pname in target_probes:
        inf = res["pair_influences"][pname]
        for i in range(n):
            agg_scores[i] += inf[i]
    culprit_idx, culprit_cats = identify_culprit_pairs(agg_scores, categories=cats, top_frac=top_frac)
    culprit_set = set(culprit_idx)

    ranked_order = sorted(range(n), key=lambda idx: float(agg_scores[idx]))
    if int(max_ranked_culprits) > 0:
        ranked_order = ranked_order[: int(max_ranked_culprits)]
    ranked_culprits = [
        {
            "index": i,
            "id": str(tokenized_pairs[i].get("id") or f"pair_{i}"),
            "bucket": buckets[i],
            "category": cats[i],
            "agg_influence": float(agg_scores[i]),
            "per_probe_influence": {pn: float(res["pair_influences"][pn][i]) for pn in shifts},
        }
        for i in ranked_order
    ]

    bucket_harm_summary: dict[str, dict[str, Any]] = {}
    for i in range(n):
        b = buckets[i]
        entry = bucket_harm_summary.setdefault(
            b,
            {
                "count": 0,
                "culprit_count": 0,
                "sum_influence": 0.0,
                "mean_influence": 0.0,
                "per_probe_sum": {pn: 0.0 for pn in shifts},
            },
        )
        entry["count"] += 1
        if i in culprit_set:
            entry["culprit_count"] += 1
        entry["sum_influence"] += float(agg_scores[i])
        for pn in shifts:
            entry["per_probe_sum"][pn] += float(res["pair_influences"][pn][i])
    for entry in bucket_harm_summary.values():
        entry["mean_influence"] = entry["sum_influence"] / max(1, entry["count"])

    if flagged:
        verdict = "SCRUB"
    elif any(val < float(max_negative_shift) * 0.5 for val in shifts.values()):
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "scoring_mode": str(mode),
        "calibration_note": (
            "Streaming first-order empirical Fisher is calibrated for directional ranking "
            "and bucket/pair culprit scrubbing, not uncalibrated raw magnitude R^2."
        ),
        "predicted_shifts": shifts,
        "flagged_probes": flagged,
        "culprit_indices": culprit_idx,
        "scrubbed_indices": list(culprit_idx),
        "culprit_categories": culprit_cats,
        "ranked_culprits": ranked_culprits,
        "bucket_harm_summary": bucket_harm_summary,
        "fisher_trace_est": res["fisher_trace_est"],
        "n_pairs": n,
    }


__all__ = [
    "identify_culprit_pairs",
    "predict_preference_shifts",
    "run_pre_posttrain_gate",
]
