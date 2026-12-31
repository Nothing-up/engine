"""Dr.GRPO / DAPO policy-gradient loss, optimizer wrapper, reference streaming, and step driver.

Extracted from `nothingup.kernel.grpo_torch` (which re-exports every symbol for backward compatibility).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F

from nothingup.kernel.models import ops
from nothingup.kernel.rl_rollout import multi_turn_rollout_torch


@dataclass
class GRPOConfig:
    group_size: int = 8
    temperature: float = 0.8
    max_new: int = 128
    clip_eps: float = 0.2
    clip_eps_high: float = 0.28  # DAPO asymmetric clip-higher prevents entropy collapse
    kl_beta: float = 0.04
    ppo_epochs: int = 2
    lr: float = 1e-5
    grad_clip: float = 1.0
    dr_grpo: bool = True  # constant-divisor normalization (Liu et al. 2025, Dr.GRPO)
    length_coef: float = 0.0
    micro_batch: int = 16  # micro-batch size for logp scoring & PPO gradient accumulation
    filter_zero_var: bool = True  # drop zero-variance groups before ref_logps & backward
    tis_cap: float = 4.0  # Truncated Importance Sampling cap exp(learner_lp - sampler_lp)
    include_stop_token: bool = True  # keep <end> in completion so policy gradient trains stop instinct
    max_think_tokens: int = 100  # hard micro-reasoning budget for 100M models
    think_overflow_penalty: float = 0.25  # max reward penalty when <think> exceeds budget
    think_loop_penalty: float = 0.35  # penalty when <think> degenerates into repetition loops
    think_mode: str | None = None  # optional Dynamic <think> mode: None (legacy) | auto | never | adaptive | concise
    unnecessary_think_penalty: float = 0.12  # penalty for <think> on think_mode='never' prompts
    concise_efficiency_bonus: float = 0.04  # saturation-free direct zero-think preference on think_mode='adaptive'
    mhc_routing_lr_scale: float = 1.0  # LR scale for mHC Sinkhorn routing params (*.mhc1.*, *.mhc2.*, mhc*)


class PostTrainOptimizer:
    """Shared FP32 master-weight AdamW wrapper for BF16/FP16 post-training (GRPO, SimPO, GKD).

    Prevents BF16 mantissa underflow at small post-training learning rates (`lr=5e-6..1e-5`) by
    accumulating gradients and stepping `AdamW` on FP32 master copies, then copying back down to
    compute-dtype model parameters after each step.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        deltanet_decay_lr_scale: float = 1.0,
        mhc_routing_lr_scale: float = 1.0,
    ) -> None:
        self.model = model
        self.deltanet_decay_lr_scale = float(deltanet_decay_lr_scale)
        self.mhc_routing_lr_scale = float(mhc_routing_lr_scale)
        self._pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        master_list: list[torch.nn.Parameter] = []
        base_master: list[torch.nn.Parameter] = []
        decay_master: list[torch.nn.Parameter] = []
        mhc_master: list[torch.nn.Parameter] = []
        split_decay = self.deltanet_decay_lr_scale != 1.0
        split_mhc = self.mhc_routing_lr_scale != 1.0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            mp = torch.nn.Parameter(p.detach().float().clone())
            self._pairs.append((p, mp))
            master_list.append(mp)
            if split_decay and name.endswith((".A_log", ".dt_bias")):
                decay_master.append(mp)
            elif split_mhc and (".mhc1." in name or ".mhc2." in name or name.startswith("mhc")):
                mhc_master.append(mp)
            else:
                base_master.append(mp)
        self.master_params = master_list
        if (split_decay and decay_master) or (split_mhc and mhc_master):
            groups: list[dict[str, Any]] = []
            if base_master:
                groups.append({"name": "base", "params": base_master, "lr": lr, "lr_scale": 1.0})
            if decay_master:
                groups.append(
                    {
                        "name": "deltanet_decay",
                        "params": decay_master,
                        "lr": lr * self.deltanet_decay_lr_scale,
                        "lr_scale": self.deltanet_decay_lr_scale,
                    }
                )
            if mhc_master:
                groups.append(
                    {
                        "name": "mhc_routing",
                        "params": mhc_master,
                        "lr": lr * self.mhc_routing_lr_scale,
                        "lr_scale": self.mhc_routing_lr_scale,
                    }
                )
            self.inner = torch.optim.AdamW(groups, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            self.inner = torch.optim.AdamW(
                [{"name": "base", "params": master_list, "lr": lr, "lr_scale": 1.0}],
                lr=lr,
                betas=betas,
                weight_decay=weight_decay,
            )

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.model.zero_grad(set_to_none=set_to_none)
        self.inner.zero_grad(set_to_none=set_to_none)

    def _sync_grads_to_master(self) -> None:
        for p, mp in self._pairs:
            if p.grad is not None:
                mp.grad = p.grad.detach().float()
            else:
                mp.grad = None

    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        self._sync_grads_to_master()
        return torch.nn.utils.clip_grad_norm_(self.master_params, max_norm)

    def step(self) -> None:
        self._sync_grads_to_master()
        self.inner.step()
        with torch.no_grad():
            for p, mp in self._pairs:
                p.copy_(mp.to(p.dtype))
        from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

        invalidate_fused_cache(self.model)

    def master_tensors(self) -> dict[str, torch.Tensor]:
        """Flat FP32 master parameter dictionary suitable for `safetensors` checkpointing."""
        named = [name for name, p in self.model.named_parameters() if p.requires_grad]
        return {name: mp.detach().float().clone() for name, (_, mp) in zip(named, self._pairs, strict=True)}

    def load_master_tensors(self, state: dict[str, torch.Tensor]) -> None:
        """Restore FP32 master weights and sync down into compute-dtype model parameters."""
        named = [name for name, p in self.model.named_parameters() if p.requires_grad]
        with torch.no_grad():
            for name, (p, mp) in zip(named, self._pairs, strict=True):
                if name in state:
                    mp.copy_(state[name].float().to(mp.device))
                    p.copy_(mp.to(p.dtype))

    def close(self) -> None:
        """No-op hook teardown matching `PocketRLOptimizer.close()`."""

    def __enter__(self) -> PostTrainOptimizer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def build_post_train_optimizer(
    model: torch.nn.Module,
    spec: dict[str, Any] | None = None,
    *,
    lr: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.01,
    deltanet_decay_lr_scale: float | None = None,
    mhc_routing_lr_scale: float | None = None,
    total_params: int | None = None,
    optim_mode: str | None = None,
    actgra_rank: int | None = None,
    actgra_refit_every: int | None = None,
    remainder_bits: int | None = None,
    seed: int | None = None,
):
    """Construct `PostTrainOptimizer` (<1B default) or `PocketRLOptimizer` (>=1B auto or explicit `'pocket'`)."""
    from nothingup.kernel import pocket_rl

    n_params = int(total_params) if total_params is not None else sum(p.numel() for p in model.parameters())
    cfg = pocket_rl.resolve_pocket_rl_config(
        spec,
        total_params=n_params,
        optim_mode=optim_mode,
        actgra_rank=actgra_rank,
        actgra_refit_every=actgra_refit_every,
        remainder_bits=remainder_bits,
        seed=seed,
    )
    opt_cfg = spec.get("optim") if (spec is not None and hasattr(spec, "get")) else None
    if deltanet_decay_lr_scale is not None:
        eff_dn_scale = float(deltanet_decay_lr_scale)
    else:
        raw_dn = opt_cfg.get("deltanet_decay_lr_scale") if (opt_cfg is not None and hasattr(opt_cfg, "get")) else None
        eff_dn_scale = float(raw_dn) if raw_dn is not None else 1.0
    if mhc_routing_lr_scale is not None:
        eff_mhc_scale = float(mhc_routing_lr_scale)
    else:
        raw_mhc = opt_cfg.get("mhc_routing_lr_scale") if (opt_cfg is not None and hasattr(opt_cfg, "get")) else None
        eff_mhc_scale = float(raw_mhc) if raw_mhc is not None else 1.0
    if cfg.optim_mode == "pocket":
        eff_lr = float(lr) if lr is not None else pocket_rl.DEFAULT_POCKET_LR
        return pocket_rl.PocketRLOptimizer(
            model,
            lr=eff_lr,
            betas=betas,
            weight_decay=weight_decay,
            deltanet_decay_lr_scale=eff_dn_scale,
            actgra_rank=cfg.actgra_rank,
            actgra_refit_every=cfg.actgra_refit_every,
            remainder_bits=cfg.remainder_bits,
            seed=cfg.seed,
        )
    eff_lr = float(lr) if lr is not None else 1e-5
    return PostTrainOptimizer(
        model,
        lr=eff_lr,
        betas=betas,
        weight_decay=weight_decay,
        deltanet_decay_lr_scale=eff_dn_scale,
        mhc_routing_lr_scale=eff_mhc_scale,
    )


class CpuStreamedRef:
    """Zero-HBM frozen reference wrapper for 1x-GPU Dr.GRPO (`kl_beta > 0`).

    Keeps frozen reference weights in pinned CPU memory and temporarily swaps them into `policy_model`
    only during `no_grad` `ref_logps` evaluation, restoring `policy_model`'s live weights before backward.
    """

    def __init__(self, policy_model: torch.nn.Module) -> None:
        is_cuda = any(p.is_cuda for p in policy_model.parameters())
        self.cpu_weights: dict[str, torch.Tensor] = {
            name: (p.detach().cpu().pin_memory() if is_cuda else p.detach().cpu().clone())
            for name, p in policy_model.named_parameters()
        }

    def compute_logps(
        self,
        policy_model: torch.nn.Module,
        prompt_ids: list[list[int]],
        completion_ids: list[list[int]],
        context: int,
        *,
        micro_batch: int,
        pad_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

        with torch.no_grad():
            saved = {name: p.detach().clone() for name, p in policy_model.named_parameters()}
            try:
                for name, p in policy_model.named_parameters():
                    p.copy_(self.cpu_weights[name].to(device=p.device, dtype=p.dtype, non_blocking=p.is_cuda))
                invalidate_fused_cache(policy_model)
                policy_model.eval()
                return _micro_completion_logps(
                    policy_model,
                    prompt_ids,
                    completion_ids,
                    context,
                    micro_batch=micro_batch,
                    pad_id=pad_id,
                    no_grad=True,
                )
            finally:
                for name, p in policy_model.named_parameters():
                    p.copy_(saved[name])
                invalidate_fused_cache(policy_model)
                del saved


def group_advantages(rewards: torch.Tensor, group_size: int, *, std_norm: bool = False) -> torch.Tensor:
    """Group-relative advantages over `(B * G,)` rewards.

    Dr.GRPO recommends mean-centering ONLY (`r - mean(G)`) without dividing by std so easy/hard
    prompts aren't artificially re-weighted; set `std_norm=True` for classic DeepSeekMath GRPO.
    """
    r = rewards.float().reshape(-1, group_size)
    mean = r.mean(dim=1, keepdim=True)
    adv = r - mean
    if std_norm:
        std = r.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
        adv = adv / std
    return adv.reshape(-1)


def batched_completion_logps(
    model,
    prompt_ids: list[list[int]],
    completion_ids: list[list[int]],
    context: int,
    *,
    pad_id: int = 0,
    no_grad: bool = False,
    chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-materialization chunked per-token log-probabilities for completion tokens ONLY.

    Uses `model.forward_hidden(inp)` and projects ONLY completion positions (`st - 1 : st - 1 + cl`)
    through `model.output_weight()` in chunks of `chunk` tokens, completely skipping prompt LM-head
    matmuls and never allocating a full `(N, T, V)` logits tensor.

    Returns `(logps, comp_mask)` each of shape `(N, max_comp_len)` float32 on `model.device`.
    """
    dev = model.device
    N = len(prompt_ids)
    max_c = max((len(c) for c in completion_ids), default=0)
    if N == 0 or max_c == 0:
        z = torch.zeros((N, max(1, max_c)), dtype=torch.float32, device=dev)
        return z, torch.zeros_like(z)

    seqs: list[list[int]] = []
    comp_starts: list[int] = []
    comp_lens: list[int] = []
    for p, c in zip(prompt_ids, completion_ids, strict=True):
        full = (list(p) + list(c))[-context:]
        cl = min(len(c), max(0, len(full) - 1))
        seqs.append(full)
        comp_starts.append(len(full) - cl)
        comp_lens.append(cl)

    max_len = max(len(s) for s in seqs)
    inp = torch.full((N, max_len), int(pad_id), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)

    # Collect exact (batch_idx, hidden_pos, target_token, out_col) for completion positions only
    b_idx: list[int] = []
    h_pos: list[int] = []
    t_ids: list[int] = []
    o_col: list[int] = []
    out_mask = torch.zeros((N, max_c), dtype=torch.float32, device=dev)
    for i, (st, cl) in enumerate(zip(comp_starts, comp_lens, strict=True)):
        if cl > 0 and st > 0:
            seq = seqs[i]
            out_mask[i, :cl] = 1.0
            for j in range(cl):
                b_idx.append(i)
                h_pos.append(st - 1 + j)
                t_ids.append(seq[st + j])
                o_col.append(j)

    out_lp = torch.zeros((N, max_c), dtype=torch.float32, device=dev)
    if not b_idx:
        return out_lp, out_mask

    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        if hasattr(model, "forward_hidden") and hasattr(model, "output_weight"):
            h = model.forward_hidden(inp)  # (N, max_len, C)
            w_out = model.output_weight()  # (V, C)
            scale = float(model.logits_scale()) if hasattr(model, "logits_scale") else 1.0
            bi_t = torch.tensor(b_idx, dtype=torch.long, device=dev)
            hp_t = torch.tensor(h_pos, dtype=torch.long, device=dev)
            tgt_t = torch.tensor(t_ids, dtype=torch.long, device=dev)
            h_comp = h[bi_t, hp_t]  # (M_comp, C) — prompt positions skipped completely!
            M = h_comp.shape[0]
            lp_parts: list[torch.Tensor] = []
            for k in range(0, M, max(1, int(chunk))):
                lc = F.linear(h_comp[k : k + chunk], w_out)
                if scale != 1.0:
                    lc = lc * scale
                lc_f = lc.float()
                lse = torch.logsumexp(lc_f, dim=-1)
                tgt_l = lc_f.gather(-1, tgt_t[k : k + chunk].unsqueeze(-1)).squeeze(-1)
                lp_parts.append(tgt_l - lse)
            flat_lp = torch.cat(lp_parts, dim=0)
            oc_t = torch.tensor(o_col, dtype=torch.long, device=dev)
            out_lp = out_lp.clone()
            out_lp[bi_t, oc_t] = flat_lp
        else:
            logits = model(inp).float()
            log_probs_all = F.log_softmax(logits[:, :-1, :], dim=-1)
            targets = inp[:, 1:]
            token_lps = torch.gather(log_probs_all, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            for i, (st, cl) in enumerate(zip(comp_starts, comp_lens, strict=True)):
                if cl > 0 and st > 0:
                    out_lp[i, :cl] = token_lps[i, st - 1 : st - 1 + cl]
    return out_lp, out_mask


def dr_grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor | None,
    comp_mask: torch.Tensor,
    advantages: torch.Tensor,
    cfg: GRPOConfig,
    *,
    sampler_logps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rocket-upgraded Clipped Dr.GRPO / DAPO policy + optional Truncated Importance Sampling + k3 KL.

    - Policy ratio: `r = exp(logp - old_logp)`
    - Asymmetric DAPO clip: `clip(r, 1 - clip_eps, 1 + clip_eps_high)`
    - Truncated Importance Sampling (when `sampler_logps` provided): `tis = clamp(exp(old - sampler), max=tis_cap)`
    - Zero-`ref` bypass when `kl_beta == 0.0` or `ref_logps is None`
    """
    log_ratio = torch.clamp(logps - old_logps, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages[:, None]
    eps_lo = float(cfg.clip_eps)
    eps_hi = float(getattr(cfg, "clip_eps_high", cfg.clip_eps))
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi) * adv
    policy_tok = -torch.minimum(surr1, surr2)
    if sampler_logps is not None:
        tis = torch.clamp(
            torch.exp(torch.clamp(old_logps - sampler_logps, min=-20.0, max=20.0)),
            max=float(getattr(cfg, "tis_cap", 4.0)),
        ).detach()
        policy_tok = policy_tok * tis

    if cfg.kl_beta > 0.0 and ref_logps is not None:
        kl_diff = torch.clamp(ref_logps - logps, min=-20.0, max=20.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0
        masked_kl = (kl_tok * comp_mask).sum()
    else:
        masked_kl = torch.zeros((), dtype=logps.dtype, device=logps.device)

    masked_pol = (policy_tok * comp_mask).sum()
    if cfg.dr_grpo:
        denom = float(max(1, logps.shape[0] * cfg.max_new))
    else:
        denom = torch.clamp(comp_mask.sum(), min=1.0)
    loss = (masked_pol + cfg.kl_beta * masked_kl) / denom

    with torch.no_grad():
        tok_count = float(comp_mask.sum().item())
        clipped_mask = (ratio < (1.0 - eps_lo)) | (ratio > (1.0 + eps_hi))
        clipped = float((clipped_mask * comp_mask).sum().item()) / max(1.0, tok_count)
        mean_kl = float(masked_kl.item()) / max(1.0, tok_count)
    return loss, {"loss": float(loss.item()), "kl": mean_kl, "clip_frac": clipped, "tokens": tok_count}



def _micro_completion_logps(
    model,
    prompt_ids: list[list[int]],
    completion_ids: list[list[int]],
    context: int,
    *,
    micro_batch: int,
    pad_id: int = 0,
    no_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate `batched_completion_logps` in `micro_batch` slices to bound peak activation HBM."""
    N = len(prompt_ids)
    mb = max(1, int(micro_batch)) if micro_batch and micro_batch > 0 else max(1, N)
    if N <= mb:
        return batched_completion_logps(model, prompt_ids, completion_ids, context, pad_id=pad_id, no_grad=no_grad)
    max_c = max((len(c) for c in completion_ids), default=0)
    dev = model.device
    if N == 0 or max_c == 0:
        z = torch.zeros((N, max(1, max_c)), dtype=torch.float32, device=dev)
        return z, torch.zeros_like(z)
    out_lp = torch.zeros((N, max_c), dtype=torch.float32, device=dev)
    out_mask = torch.zeros((N, max_c), dtype=torch.float32, device=dev)
    for start in range(0, N, mb):
        end = min(N, start + mb)
        lp_mb, m_mb = batched_completion_logps(
            model,
            prompt_ids[start:end],
            completion_ids[start:end],
            context,
            pad_id=pad_id,
            no_grad=no_grad,
        )
        w = lp_mb.shape[1]
        if w > 0:
            out_lp[start:end, :w] = lp_mb
            out_mask[start:end, :w] = m_mb
    return out_lp, out_mask


def grpo_step_torch(
    model,
    ref_model,
    optimizer: torch.optim.Optimizer,
    prompts: list[list[int]],
    reward_fn,
    cfg: GRPOConfig,
    *,
    context: int,
    stop_ids: set[int] | tuple[int, ...] = (),
    seed: int = 0,
    pad_id: int = 0,
    tok=None,
    tool_executor=None,
    max_turns: int = 1,
    staleness: int = 0,
    _loss_fn=None,
) -> dict[str, float]:
    """Run one complete batched CUDA/CPU Dr.GRPO step: prefix-shared rollout -> score -> micro-batched clipped updates.

    When `tool_executor` and `tok` are provided with `max_turns > 1`, executes interactive multi-turn
    tool rollouts via `multi_turn_rollout_torch` and masks `<tool_response>` environment tokens to `0.0`
    so policy and KL gradients flow ONLY through model-generated tokens.
    """
    G = cfg.group_size
    expanded_prompts = [p for p in prompts for _ in range(G)]

    model.eval()
    env_masks: list[list[float]] | None = None
    sampler_lps_raw: list[list[float]] | None = None
    if tool_executor is not None and tok is not None and max_turns > 1:
        completions, env_masks, finished, _turns = multi_turn_rollout_torch(
            model,
            tok,
            prompts,
            tool_executor,
            context=context,
            max_new=cfg.max_new,
            max_turns=max_turns,
            temperature=cfg.temperature,
            seed=seed,
            pad_id=pad_id,
            group_size=G,
        )
    else:
        gen_out = ops.batched_generate_torch(
            model,
            prompts,
            cfg.max_new,
            context,
            stop_ids=stop_ids,
            temperature=cfg.temperature,
            seed=seed,
            pad_id=pad_id,
            group_size=G,
            include_stop_token=bool(cfg.include_stop_token),
            return_logps=True,
        )
        gen_tup = cast(tuple[list[list[int]], list[bool], list[list[float]]], gen_out)
        completions, finished, sampler_lps_raw = gen_tup[0], gen_tup[1], gen_tup[2]
    raw_rewards = []
    for idx, (comp, done) in enumerate(zip(completions, finished, strict=True)):
        prompt_idx = idx // G
        r = float(reward_fn(prompt_idx, comp, done))
        if cfg.length_coef > 0.0:
            r -= cfg.length_coef * (len(comp) / max(1, cfg.max_new))
        raw_rewards.append(r)

    rewards_t = torch.tensor(raw_rewards, dtype=torch.float32, device=model.device)
    advantages = group_advantages(rewards_t, G, std_norm=not cfg.dr_grpo)

    # Rocket #2: Drop zero-variance groups BEFORE ref_logps and backward passes
    n_groups = max(1, len(prompts))
    r_grouped = rewards_t.reshape(n_groups, G)
    group_std = r_grouped.std(dim=1, unbiased=False)
    active_group_mask = group_std >= 1e-6
    zero_var_frac = float((~active_group_mask).float().mean().item())

    if cfg.filter_zero_var and not bool(active_group_mask.all()):
        keep_indices = [i for i in range(len(expanded_prompts)) if bool(active_group_mask[i // G].item())]
        if not keep_indices:
            return {
                "loss": 0.0,
                "kl": 0.0,
                "clip_frac": 0.0,
                "tokens": 0.0,
                "reward_mean": float(rewards_t.mean().item()),
                "reward_std": float(rewards_t.std(unbiased=False).item()),
                "mean_len": sum(len(c) for c in completions) / max(1, len(completions)),
                "stop_rate": sum(1 for f in finished if f) / max(1, len(finished)),
                "zero_advantage_frac": zero_var_frac,
                "sampler_learner_max_abs_diff": 0.0,
                "sampler_learner_kl": 0.0,
                "active_groups": 0,
            }
        expanded_prompts = [expanded_prompts[i] for i in keep_indices]
        completions = [completions[i] for i in keep_indices]
        finished_active = [finished[i] for i in keep_indices]
        if env_masks is not None:
            env_masks = [env_masks[i] for i in keep_indices]
        if sampler_lps_raw is not None:
            sampler_lps_raw = [sampler_lps_raw[i] for i in keep_indices]
        advantages = advantages[keep_indices]
    else:
        finished_active = finished

    N = len(expanded_prompts)
    mb = max(1, int(cfg.micro_batch)) if cfg.micro_batch and cfg.micro_batch > 0 else max(1, N)

    # Reuse sampler_logps from rollout (eliminates redundant epoch-0 no_grad old_logps forward)
    # while caching epoch-0 learner logps (`old_learner_lp = new_lp_mb.detach()`) so Truncated
    # Importance Sampling (`tis = clamp(exp(old_learner_lp - sampler_lp), max=tis_cap)`) is
    # genuinely active on every PPO epoch for both numerical drift and async staleness > 0!
    sampler_lp_t: torch.Tensor | None = None
    max_c_active = max((len(c) for c in completions), default=1)
    if sampler_lps_raw is not None:
        slp_t = torch.zeros((N, max(1, max_c_active)), dtype=torch.float32, device=model.device)
        comp_mask = torch.zeros((N, max(1, max_c_active)), dtype=torch.float32, device=model.device)
        for i, lps in enumerate(sampler_lps_raw):
            cl = min(len(lps), slp_t.shape[1])
            if cl > 0:
                slp_t[i, :cl] = torch.tensor(lps[:cl], dtype=torch.float32, device=model.device)
                comp_mask[i, :cl] = 1.0
        sampler_lp_t = slp_t
        old_logps = torch.zeros_like(slp_t)
    else:
        old_logps, comp_mask = _micro_completion_logps(
            model, expanded_prompts, completions, context, micro_batch=mb, pad_id=pad_id, no_grad=True
        )
    if env_masks is not None:
        env_t = torch.zeros_like(comp_mask)
        for i, em in enumerate(env_masks):
            cl = min(len(em), comp_mask.shape[1])
            if cl > 0:
                env_t[i, :cl] = torch.tensor(em[:cl], dtype=torch.float32, device=comp_mask.device)
        comp_mask = comp_mask * env_t

    ref_logps: torch.Tensor | None = None
    if cfg.kl_beta > 0.0 and ref_model is not None:
        if isinstance(ref_model, CpuStreamedRef):
            ref_logps, _ = ref_model.compute_logps(
                model, expanded_prompts, completions, context, micro_batch=mb, pad_id=pad_id
            )
        else:
            ref_logps, _ = _micro_completion_logps(
                ref_model, expanded_prompts, completions, context, micro_batch=mb, pad_id=pad_id, no_grad=True
            )

    total_tokens_all = max(1.0, float(comp_mask.sum().item()))

    model.train()
    last_stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "tokens": 0.0}
    sampler_learner_max_abs = 0.0
    sampler_learner_kl = 0.0
    for epoch_idx in range(max(1, cfg.ppo_epochs)):
        optimizer.zero_grad(set_to_none=True)
        tot_loss = 0.0
        tot_kl_weighted = 0.0
        tot_clip_weighted = 0.0
        tot_toks = 0.0
        for start in range(0, N, mb):
            end = min(N, start + mb)
            mb_n = end - start
            new_lp_mb, _ = batched_completion_logps(
                model,
                expanded_prompts[start:end],
                completions[start:end],
                context,
                pad_id=pad_id,
                no_grad=False,
            )
            w = new_lp_mb.shape[1]
            samp_mb = sampler_lp_t[start:end, :w] if sampler_lp_t is not None else None
            if staleness > 0 and samp_mb is not None:
                # Off-policy async rollout (Rocket #1/#3): use sampler_lp directly as PPO ratio denominator
                old_mb = samp_mb
                tis_ref_mb = None
            elif epoch_idx == 0 and samp_mb is not None:
                old_mb = new_lp_mb.detach()
                old_logps[start:end, :w] = old_mb
                tis_ref_mb = samp_mb
            else:
                old_mb = old_logps[start:end, :w]
                tis_ref_mb = samp_mb
            ref_mb = ref_logps[start:end, :w] if ref_logps is not None else None
            mask_mb = comp_mask[start:end, :w]
            adv_mb = advantages[start:end]
            if epoch_idx == 0 and samp_mb is not None:
                with torch.no_grad():
                    diff = (new_lp_mb.detach() - samp_mb).abs() * mask_mb
                    sampler_learner_max_abs = max(sampler_learner_max_abs, float(diff.max().item()))
                    kl_sl = (
                        (
                            torch.exp(torch.clamp(samp_mb - new_lp_mb.detach(), -20.0, 20.0))
                            - (samp_mb - new_lp_mb.detach())
                            - 1.0
                        )
                        * mask_mb
                    ).sum()
                    sampler_learner_kl += float(kl_sl.item())
            loss_fn = _loss_fn if _loss_fn is not None else dr_grpo_loss
            loss_mb, st_mb = loss_fn(
                new_lp_mb, old_mb, ref_mb, mask_mb, adv_mb, cfg, sampler_logps=tis_ref_mb
            )
            if not math.isfinite(float(loss_mb.item())):
                raise FloatingPointError(f"non-finite GRPO loss: {loss_mb.item()}")
            if cfg.dr_grpo:
                weight = float(mb_n) / float(max(1, N))
            else:
                weight = st_mb["tokens"] / total_tokens_all
            if loss_mb.requires_grad and st_mb["tokens"] > 0:
                (loss_mb * weight).backward()
            tot_loss += st_mb["loss"] * weight
            tot_kl_weighted += st_mb["kl"] * st_mb["tokens"]
            tot_clip_weighted += st_mb["clip_frac"] * st_mb["tokens"]
            tot_toks += st_mb["tokens"]
        clip_fn = getattr(optimizer, "clip_grad_norm_", None)
        if callable(clip_fn):
            clip_fn(cfg.grad_clip)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        last_stats = {
            "loss": tot_loss,
            "kl": tot_kl_weighted / max(1.0, tot_toks),
            "clip_frac": tot_clip_weighted / max(1.0, tot_toks),
            "tokens": tot_toks,
        }

    return {
        **last_stats,
        "reward_mean": float(rewards_t.mean().item()),
        "reward_std": float(rewards_t.std(unbiased=False).item()),
        "mean_len": sum(len(c) for c in completions) / max(1, len(completions)),
        "stop_rate": sum(1 for f in finished_active if f) / max(1, len(finished_active)),
        "zero_advantage_frac": zero_var_frac,
        "sampler_learner_max_abs_diff": sampler_learner_max_abs,
        "sampler_learner_kl": sampler_learner_kl / max(1.0, total_tokens_all),
        "active_groups": int(active_group_mask.sum().item()),
    }
