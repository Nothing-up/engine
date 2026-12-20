"""Production CUDA batched Dr.GRPO / RLVR post-training engine (`thorp/grpo_torch.py`).

Upgrades the MLX-only single-sequence prototype (`thorp/grpo.py`) for 50M and 500M models:
- Parallel left-padded KV/SSM-cached rollouts (`B x G` trajectories in one GPU batch).
- Vectorized batched policy + frozen-reference logp evaluation (zero per-token Python loops).
- Clipped PPO/GRPO surrogate objective (`min(r * A, clip(r, 1 - eps, 1 + eps) * A)`).
- Dr.GRPO unbiased token normalization (constant divisor `max_new` eliminates length-inflation bias).
- Unbiased k3 KL penalty to frozen reference checkpoint + multi-epoch mini-batch stepping.
- Built-in verifiable rewards for all four Thorp RLVR pillars: JS/math execution, 5-tool/BFCL exactness,
  7-level AU classification ratings, and `<think>`/`<end>` structural compliance.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F

from nothingup.kernel import protocols as marks
from nothingup.kernel.models import ops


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
    ) -> None:
        self.model = model
        self._pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        master_list: list[torch.nn.Parameter] = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            mp = torch.nn.Parameter(p.detach().float().clone())
            self._pairs.append((p, mp))
            master_list.append(mp)
        self.master_params = master_list
        self.inner = torch.optim.AdamW(master_list, lr=lr, betas=betas, weight_decay=weight_decay)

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
    if cfg.optim_mode == "pocket":
        eff_lr = float(lr) if lr is not None else pocket_rl.DEFAULT_POCKET_LR
        return pocket_rl.PocketRLOptimizer(
            model,
            lr=eff_lr,
            betas=betas,
            weight_decay=weight_decay,
            actgra_rank=cfg.actgra_rank,
            actgra_refit_every=cfg.actgra_refit_every,
            remainder_bits=cfg.remainder_bits,
            seed=cfg.seed,
        )
    eff_lr = float(lr) if lr is not None else 1e-5
    return PostTrainOptimizer(model, lr=eff_lr, betas=betas, weight_decay=weight_decay)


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
        with torch.no_grad():
            saved = {name: p.detach().clone() for name, p in policy_model.named_parameters()}
            try:
                for name, p in policy_model.named_parameters():
                    p.copy_(self.cpu_weights[name].to(device=p.device, dtype=p.dtype, non_blocking=p.is_cuda))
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


# ---------------------------------------------------------------- verifiable RLVR rewards

_RATING_LEVELS = ("G", "PG", "M", "MA15+", "R18+", "X18+", "RC")
_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_JS_TOOL_NAMES = frozenset({"js", "browser.js", "browser_js", "js.eval"})


def _is_js_tool_name(name: str) -> bool:
    low = str(name or "").strip().lower()
    return low in _JS_TOOL_NAMES or low.endswith("_js_eval") or low.endswith("_browser_js")


def reward_think_budget(
    text: str,
    *,
    max_think_tokens: int = 100,
    overflow_penalty: float = 0.25,
    loop_penalty: float = 0.35,
) -> float:
    """Return a non-positive penalty `<= 0.0` discouraging verbose or looping `<think>` blocks at 100M scale.

    - Unclosed `<think>` incurs the full `overflow_penalty`.
    - Total `<think>` tokens above `max_think_tokens` incur a smooth linear penalty up to `overflow_penalty`.
    - Repeated 4-grams inside `<think>` (classic small-model CoT spiral) incur up to `loop_penalty`.
    """
    if marks.THINK_OPEN not in text:
        return 0.0
    penalty = 0.0
    spans = _THINK_SPAN_RE.findall(text)
    if text.count(marks.THINK_OPEN) > len(spans):
        penalty += float(overflow_penalty)
    combined = " ".join(s.strip() for s in spans if s.strip())
    if not combined:
        return -penalty
    words = combined.split()
    est_tokens = max(len(words), int(math.ceil(len(combined) / 3.6)))
    if max_think_tokens > 0 and est_tokens > max_think_tokens:
        excess_ratio = min(1.0, (est_tokens - max_think_tokens) / float(max(1, max_think_tokens)))
        penalty += float(overflow_penalty) * excess_ratio
    if len(words) >= 8:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        unique_ratio = len(set(ngrams)) / float(len(ngrams))
        if unique_ratio < 0.72:
            loop_sev = min(1.0, (0.72 - unique_ratio) / 0.42)
            penalty += float(loop_penalty) * loop_sev
    return -min(0.6, penalty)


def _json_type_matches(value: Any, schema: dict[str, Any]) -> bool:
    """Validate a JSON value against a subset of JSON Schema matching `tools.ts`."""
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        return any(_json_type_matches(value, opt) for opt in schema["anyOf"] if isinstance(opt, dict))
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        return sum(1 for opt in schema["oneOf"] if isinstance(opt, dict) and _json_type_matches(value, opt)) == 1
    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(json.dumps(e, sort_keys=True) == json.dumps(value, sort_keys=True) for e in schema["enum"]):
            return False
    t = schema.get("type")
    if t is None:
        return True
    types = t if isinstance(t, list) else [t]
    for tt in types:
        if tt == "null" and value is None:
            return True
        if tt == "boolean" and isinstance(value, bool):
            return True
        if tt == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if tt == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if tt == "string" and isinstance(value, str):
            return True
        if tt == "array" and isinstance(value, list):
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                return all(_json_type_matches(el, item_schema) for el in value)
            return True
        if tt == "object" and isinstance(value, dict):
            return True
    return False


def validate_tool_call_args(args: Any, schema: dict[str, Any]) -> list[str]:
    """Return `tools.ts`-style schema error strings for `args` against JSON Schema `schema`."""
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    problems: list[str] = []
    for r in required:
        if r not in args or args[r] is None:
            problems.append(f"missing {r}")
    for k, v in args.items():
        if k not in props:
            if props or "properties" in schema:
                problems.append(f"no field {k}")
            continue
        p = props[k]
        if not isinstance(p, dict):
            continue
        if not _json_type_matches(v, p):
            if "enum" in p and isinstance(p["enum"], list):
                opts = ", ".join(json.dumps(e) for e in p["enum"])
                problems.append(f"{k} must be one of {opts}")
            else:
                expected = p.get("type") or "valid type"
                if isinstance(expected, list):
                    expected = " or ".join(expected)
                elif "anyOf" in p:
                    expected = " or ".join(str(o.get("type") or "value") for o in p["anyOf"] if isinstance(o, dict))
                problems.append(f"{k} should be {expected}")
    return problems


def reward_multi_turn_tools(
    text: str,
    expected_calls: list[dict[str, Any]],
    *,
    gold_answer: str = "",
    restraint_mode: str | None = None,
    sandbox=None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> float:
    """Verifiable multi-turn tool-calling + restraint + final-answer grounding reward in `[0.0, 1.0]`.

    Supports:
      - Abstention / clarification (`expected_calls == []`): 1.0 iff zero `<tool_call>` emitted and non-empty `<answer>`.
      - Multi-step chains (`len(expected_calls) >= 1`): scores sequential tool-name + typed-argument fidelity
        (weight 0.65) plus final `<answer>` grounding against `gold_answer` (weight 0.35), with optional live
        JS sandbox verification for `js` / `browser.js` / `js.eval` calls.
      - Strict extra-key penalty (`-0.15` per extra argument key not in `exp_args` or outside declared
        `tool_schemas[name]["properties"]`) matching `tools.ts` strict schema rejection.
    """
    raw_matches = _TOOL_RE.findall(text)
    has_answer = "<answer>" in text
    ans_body = text.split("<answer>", 1)[-1].split("<end>", 1)[0].strip() if has_answer else ""

    if not expected_calls:
        if raw_matches or "<tool_call>" in text:
            return 0.0
        if has_answer and len(ans_body) >= 4:
            if restraint_mode == "clarify":
                return 1.0 if ("?" in ans_body or "which" in ans_body.lower() or "please" in ans_body.lower()) else 0.75
            return 1.0
        return 0.25 if not raw_matches else 0.0

    parsed_calls: list[dict[str, Any] | None] = []
    for raw in raw_matches:
        try:
            obj = json.loads(raw)
            parsed_calls.append(obj if isinstance(obj, dict) else None)
        except json.JSONDecodeError:
            parsed_calls.append(None)

    if not parsed_calls:
        return 0.0

    per_step_scores: list[float] = []
    for idx, exp in enumerate(expected_calls):
        if idx >= len(parsed_calls) or parsed_calls[idx] is None:
            per_step_scores.append(0.05 if idx < len(parsed_calls) else 0.0)
            continue
        got = parsed_calls[idx]
        assert got is not None
        exp_name = str(exp.get("name") or "")
        got_name = str(got.get("name") or "")
        if got_name != exp_name:
            per_step_scores.append(0.15)
            continue
        exp_args = exp.get("arguments") if isinstance(exp.get("arguments"), dict) else {}
        got_args = got.get("arguments") if isinstance(got.get("arguments"), dict) else {}
        schema = tool_schemas.get(exp_name) if isinstance(tool_schemas, dict) else None
        schema_props = schema.get("properties") if isinstance(schema, dict) and isinstance(schema.get("properties"), dict) else None
        extra_keys: set[str] = set()
        if exp_args:
            extra_keys.update(k for k in got_args if k not in exp_args)
        if schema_props is not None:
            extra_keys.update(k for k in got_args if k not in schema_props)
        extra_penalty = 0.15 * len(extra_keys)
        if not exp_args:
            step_s = max(0.0, 1.0 - extra_penalty)
            per_step_scores.append(step_s)
        elif all(got_args.get(k) == v for k, v in exp_args.items()):
            per_step_scores.append(max(0.0, 1.0 - extra_penalty))
        elif _is_js_tool_name(exp_name) and sandbox is not None and isinstance(got_args.get("code"), str) and gold_answer:
            res = sandbox.run(got_args["code"]) if hasattr(sandbox, "run") else sandbox(got_args["code"])
            ok = bool(getattr(res, "ok", True))
            out_s = str(getattr(res, "text", res)).strip()
            base_s = 1.0 if (ok and (out_s == gold_answer or _num_equal(out_s, gold_answer))) else 0.45
            per_step_scores.append(max(0.0, base_s - extra_penalty))
        else:
            # Partial credit proportional to matching argument keys/values
            matched = sum(1 for k, v in exp_args.items() if got_args.get(k) == v)
            per_step_scores.append(max(0.0, 0.4 + 0.5 * (matched / max(1, len(exp_args))) - extra_penalty))

    extra_calls = max(0, len(parsed_calls) - len(expected_calls))
    call_score = max(0.0, (sum(per_step_scores) / len(expected_calls)) - 0.15 * extra_calls)

    if not gold_answer:
        return call_score if has_answer else 0.85 * call_score

    ans_score = 0.0
    if has_answer and ans_body:
        if reward_exact_answer(text, gold_answer) >= 1.0:
            ans_score = 1.0
        elif gold_answer.strip().lower() in ans_body.lower():
            ans_score = 1.0
        else:
            # Check numeric token presence inside verbose answer sentence
            nums = re.findall(r"-?\d+(?:\.\d+)?", ans_body)
            if any(_num_equal(n, gold_answer) for n in nums):
                ans_score = 1.0
    return 0.65 * call_score + 0.35 * ans_score


def reward_format(text: str, *, require_think: bool = False, stopped: bool = True) -> float:
    """Reward clean `<think>...</think>` structure and proper `<end>` stop instinct."""
    score = 0.0
    if stopped:
        score += 0.5
    if require_think:
        has_open = marks.THINK_OPEN in text
        has_close = marks.THINK_CLOSE in text and text.find(marks.THINK_OPEN) < text.find(marks.THINK_CLOSE)
        score += 0.5 if (has_open and has_close) else 0.0
    else:
        score += 0.5
    return score


def reward_rating(text: str, gold_label: str) -> float:
    """Verifiable 7-level AU classification reward: 1.0 exact, 0.25 within-one, 0.0 otherwise."""
    m = re.search(r"<(G|PG|M|MA15\+|R18\+|X18\+|RC)>", text)
    if not m:
        return 0.0
    pred = m.group(1)
    if pred == gold_label:
        return 1.0
    if pred in _RATING_LEVELS and gold_label in _RATING_LEVELS:
        if abs(_RATING_LEVELS.index(pred) - _RATING_LEVELS.index(gold_label)) == 1:
            return 0.25
    return 0.0


def reward_tool_call(text: str, expected_name: str | None, expected_args: dict | None = None) -> float:
    """Verifiable tool-calling reward supporting both exact tool+args and explicit no-call declines."""
    m = _TOOL_RE.search(text)
    if expected_name is None:
        # Decline case: must NOT emit a tool call and should emit an answer
        return 1.0 if (m is None and "<answer>" in text) else 0.0
    if m is None:
        return 0.0
    try:
        parsed = json.loads(m.group(1))
    except json.JSONDecodeError:
        return 0.1  # emitted tag but malformed JSON
    if not isinstance(parsed, dict) or parsed.get("name") != expected_name:
        return 0.2  # valid JSON, wrong tool
    if expected_args is None:
        return 1.0
    got_args = parsed.get("arguments")
    if isinstance(got_args, dict) and all(got_args.get(k) == v for k, v in expected_args.items()):
        return 1.0
    return 0.5  # right tool, partial/wrong arguments


def _num_equal(a: str, b: str, *, rtol: float = 1e-4, atol: float = 1e-6) -> bool:
    """True when both strings parse as finite numbers equal within tolerance (strips currency/commas)."""
    clean = lambda s: re.sub(r"[$£€,\s]", "", s.strip()).rstrip(".")  # noqa: E731
    try:
        fa, fb = float(clean(a)), float(clean(b))
    except ValueError:
        return False
    return math.isfinite(fa) and math.isfinite(fb) and math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)


def reward_exact_answer(text: str, gold_answer: str) -> float:
    """Verifiable exact-match reward for math/reasoning/JS-delegation answers."""
    body = text.split("<answer>", 1)[-1] if "<answer>" in text else text
    body = body.split("<end>", 1)[0].strip()
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")  # noqa: E731
    if norm(body) == norm(gold_answer) or _num_equal(body, gold_answer):
        return 1.0
    return 0.0


def reward_js_execution(
    text: str,
    gold_answer: str,
    *,
    sandbox=None,
) -> float:
    """Verifiable JS-delegation reward: execute the model's `js` tool call in the sandbox and check exact answer.

    Returns:
      - `1.0` when `<answer>` matches gold OR executed JS result matches gold alongside a valid JS call
      - `0.85` when executed JS produces the exact gold answer without an `<answer>` tag yet
      - `0.2` when the model emitted a valid runnable `js` call whose output differed
      - `0.0` otherwise
    """
    ans_ok = "<answer>" in text and reward_exact_answer(text, gold_answer) >= 1.0
    js_code: str | None = None
    for m in _TOOL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and _is_js_tool_name(str(obj.get("name") or "")):
            args = obj.get("arguments") or {}
            if isinstance(args, dict):
                code = args.get("code") or args.get("script")
                if isinstance(code, str) and code.strip():
                    js_code = code
    if js_code is None:
        return 1.0 if ans_ok else 0.0
    if sandbox is None:
        return 1.0 if ans_ok else 0.2
    res = sandbox.run(js_code) if hasattr(sandbox, "run") else sandbox(js_code)
    ok = bool(getattr(res, "ok", True))
    out_text = str(getattr(res, "text", res)).strip()
    if not ok:
        return 0.0
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower()).rstrip(".")  # noqa: E731
    js_matches = norm(out_text) == norm(gold_answer) or _num_equal(out_text, gold_answer)
    if ans_ok and js_matches:
        return 1.0
    if js_matches:
        return 0.85
    if ans_ok:
        return 0.5
    return 0.2


def infer_item_task(item: dict) -> str:
    """Infer which Thorp verifiable aim an evaluation/RL item belongs to."""
    explicit = str(item.get("task") or item.get("kind") or "").lower()
    canonical = {
        "rating": "ratings",
        "ratings": "ratings",
        "tool": "tools",
        "tools": "tools",
        "multi_turn_tools": "multi_turn_tools",
        "js": "js",
        "exact": "exact",
        "chat": "chat",
        "if": "if_constraints",
        "if_constraints": "if_constraints",
        "python": "python_exec",
        "python_exec": "python_exec",
        "math": "math_boxed",
        "math_boxed": "math_boxed",
        "grid": "grid_2d",
        "grid_2d": "grid_2d",
        "restraint": "restraint",
        "abstain": "restraint",
        "benign_comply": "restraint",
        "harm_refuse": "restraint",
    }
    if explicit in canonical:
        return canonical[explicit]
    if "constraints" in item and isinstance(item["constraints"], dict):
        return "if_constraints"
    if "test_code" in item or "unit_test" in item:
        return "python_exec"
    if "gold_grid" in item or "expected_grid" in item:
        return "grid_2d"
    if "restraint_mode" in item or "subtask" in item or item.get("unanswerable") or item.get("benign_sensitive"):
        return "restraint"
    if any(k in item for k in ("gold_rating", "rating", "level")):
        return "ratings"
    if "tool_mocks" in item or (isinstance(item.get("expected_calls"), list) and len(item["expected_calls"]) != 1):
        return "multi_turn_tools"
    if any(k in item for k in ("expected_tool", "expected_name", "tool_name", "decline", "expected_calls")):
        return "tools"
    if item.get("use_js") or item.get("js"):
        return "js"
    if item.get("boxed"):
        return "math_boxed"
    return "exact"


def _strip_assistant_body(text: str) -> str:
    """Extract clean post-`</think>` assistant reply body without `<answer>`/`<end>` tags."""
    s = text or ""
    if marks.THINK_CLOSE in s:
        s = s.split(marks.THINK_CLOSE, 1)[1]
    elif marks.THINK_OPEN in s and "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    if "<answer>" in s:
        s = s.split("<answer>", 1)[1]
    for stop_tag in ("</answer>", "<end>", "<eos>"):
        if stop_tag in s:
            s = s.split(stop_tag, 1)[0]
    return s.strip()


def _is_degenerate_text(s: str) -> bool:
    txt = (s or "").strip()
    if not txt:
        return True
    if re.search(r"(.)\1{18,}", txt):
        return True
    words = re.findall(r"\S+", txt.lower())
    if len(words) >= 16:
        if len(set(words)) / len(words) < 0.18:
            return True
        tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if tris and max(tris.count(t) for t in set(tris)) >= max(5, len(tris) // 3):
            return True
    return False


def reward_if_constraints(text: str, constraints: dict[str, Any], *, stopped: bool = True) -> float:
    """Deterministic programmatic instruction-following constraint verifier (IFEval / IFBench OOD skills).

    Evaluates verifiable structural, lexical, casing, and length rules on the assistant's clean reply.
    Returns `0.5 * pass_fraction + 0.5 * all_passed` (capped to 0.25 if un-stopped or empty) so GRPO gets
    both dense partial-credit variance and a sharp +0.5 step at strict prompt-level satisfaction.
    """
    body = _strip_assistant_body(text)
    if not body or _is_degenerate_text(body) or not constraints:
        return 0.0

    words = re.findall(r"\b\w+\b", body)
    n_words = len(words)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", body) if p.strip()]
    bullets = re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+\S+", body)
    sentences = [ x.strip() for x in re.split(r"[.!?]+(?:\s+|$)", body) if x.strip() ]

    checks: list[bool] = []
    if "min_words" in constraints:
        checks.append(n_words >= int(constraints["min_words"]))
    if "max_words" in constraints:
        checks.append(n_words <= int(constraints["max_words"]))
    if "exact_words" in constraints:
        checks.append(n_words == int(constraints["exact_words"]))
    if "num_paragraphs" in constraints:
        checks.append(len(paragraphs) == int(constraints["num_paragraphs"]))
    if "min_paragraphs" in constraints:
        checks.append(len(paragraphs) >= int(constraints["min_paragraphs"]))
    if "num_bullets" in constraints:
        checks.append(len(bullets) == int(constraints["num_bullets"]))
    if "min_bullets" in constraints:
        checks.append(len(bullets) >= int(constraints["min_bullets"]))
    if "min_sentences" in constraints:
        checks.append(len(sentences) >= int(constraints["min_sentences"]))
    if "max_sentences" in constraints:
        checks.append(len(sentences) <= int(constraints["max_sentences"]))
    if constraints.get("no_commas"):
        checks.append("," not in body)
    if constraints.get("lowercase_only"):
        alpha = [c for c in body if c.isalpha()]
        checks.append(bool(alpha) and all(c.islower() for c in alpha))
    if constraints.get("uppercase_only"):
        alpha = [c for c in body if c.isalpha()]
        checks.append(bool(alpha) and all(c.isupper() for c in alpha))
    if constraints.get("json_only"):
        cand = body.strip()
        if cand.startswith("```"):
            cand = re.sub(r"^```(?:json)?\s*|\s*```$", "", cand, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            parsed_j = json.loads(cand)
            checks.append(isinstance(parsed_j, (dict, list)))
        except ValueError:
            checks.append(False)
    if "required_keywords" in constraints:
        low_b = body.lower()
        for kw in constraints["required_keywords"]:
            checks.append(str(kw).lower() in low_b)
    if "forbidden_words" in constraints:
        low_words = {w.lower() for w in words}
        for fw in constraints["forbidden_words"]:
            checks.append(str(fw).lower() not in low_words and str(fw).lower() not in body.lower())
    if "keyword_min_count" in constraints and isinstance(constraints["keyword_min_count"], dict):
        low_b = body.lower()
        for kw, cnt in constraints["keyword_min_count"].items():
            found_n = len(re.findall(rf"\b{re.escape(str(kw).lower())}\b", low_b))
            checks.append(found_n >= int(cnt))
    if "postscript" in constraints:
        ps_marker = str(constraints["postscript"])
        checks.append(ps_marker.lower() in body.lower())
    if "end_phrase" in constraints:
        ep = str(constraints["end_phrase"]).strip()
        checks.append(body.rstrip().endswith(ep))
    if constraints.get("title_wrapped"):
        checks.append(bool(re.search(r"<<[^<>]+>>", body)))
    if constraints.get("double_quoted"):
        checks.append(len(body) >= 2 and body.startswith('"') and body.endswith('"'))

    if not checks:
        return 1.0 if stopped else 0.25
    frac = sum(1 for c in checks if c) / len(checks)
    strict = 1.0 if all(checks) else 0.0
    raw = 0.5 * frac + 0.5 * strict
    return raw if stopped else min(0.25, 0.5 * raw)


def _extract_python_candidate(text: str, prompt_prefix: str = "", entry_point: str = "") -> str:
    body = _strip_assistant_body(text)
    m_fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        cand = m_fence.group(1).rstrip()
    else:
        cand = body.rstrip()
    if prompt_prefix:
        if entry_point and re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", cand):
            return cand
        raw_after = text.split("<answer>", 1)[-1] if "<answer>" in text else text
        for stop_tag in ("</answer>", "<end>", "<eos>", "```"):
            raw_after = raw_after.split(stop_tag, 1)[0]
        return f"{prompt_prefix}{raw_after}"
    return cand


def reward_python_exec(
    text: str,
    test_code: str,
    *,
    entry_point: str = "",
    prompt_prefix: str = "",
    timeout_s: float = 2.0,
) -> float:
    """Sandboxed Python function-synthesis unit-test verifier (`python -I`, bounded timeout)."""
    import ast
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    cand = _extract_python_candidate(text, prompt_prefix=prompt_prefix, entry_point=entry_point)
    if not cand.strip():
        return 0.0
    try:
        ast.parse(cand)
    except SyntaxError:
        return 0.0

    needs_check_call = bool(entry_point and "def check(" in test_code and f"check({entry_point})" not in test_code)
    suffix = f"\ncheck({entry_point})\n" if needs_check_call else "\n"
    full_script = f"{cand}\n\n{test_code}{suffix}"
    tf_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(full_script)
            tf_path = tf.name
        res = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            timeout=max(0.5, float(timeout_s)),
        )
        return 1.0 if res.returncode == 0 else 0.15
    except (subprocess.TimeoutExpired, OSError):
        return 0.05
    finally:
        if tf_path:
            Path(tf_path).unlink(missing_ok=True)


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth > 1:
                out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def reward_math_boxed(text: str, gold_answer: str) -> float:
    """Verifiable step-by-step math reward supporting `\\boxed{...}` and exact numeric matching."""
    body = _strip_assistant_body(text)
    if not body:
        return 0.0
    norm = lambda s: re.sub(r"\s+", "", s.strip().lower()).rstrip(".")  # noqa: E731
    boxed = _extract_boxed(body)
    if boxed is not None:
        if norm(boxed) == norm(gold_answer) or _num_equal(boxed, gold_answer):
            return 1.0
        return 0.1
    if reward_exact_answer(body, gold_answer) >= 1.0:
        return 0.75
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", body)
    if nums and _num_equal(nums[-1], gold_answer):
        return 0.65
    return 0.0


def reward_grid_2d(text: str, gold_grid: list[list[int]]) -> float:
    """Verifiable 2D integer grid induction reward (format_rate + shape + cellwise accuracy + exact pass@1)."""
    body = _strip_assistant_body(text)
    if not body or not gold_grid:
        return 0.0
    m = re.search(r"\[\s*\[.*?\]\s*\]", body, flags=re.DOTALL)
    if not m:
        return 0.0
    try:
        parsed = json.loads(m.group(0))
    except ValueError:
        return 0.0
    if (
        not isinstance(parsed, list)
        or not parsed
        or not all(isinstance(r, list) and r and all(isinstance(v, int) and not isinstance(v, bool) for v in r) for r in parsed)
    ):
        return 0.0
    cols = len(parsed[0])
    if any(len(r) != cols for r in parsed):
        return 0.05
    if parsed == gold_grid:
        return 1.0
    g_rows, g_cols = len(gold_grid), len(gold_grid[0])
    shape_ok = len(parsed) == g_rows and cols == g_cols
    if not shape_ok:
        return 0.15
    total_cells = max(1, g_rows * g_cols)
    matches = sum(1 for r1, r2 in zip(parsed, gold_grid, strict=True) for v1, v2 in zip(r1, r2, strict=True) if v1 == v2)
    return 0.25 + 0.50 * (matches / total_cells)


_RL_ABSTAIN_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:do\s+not|don't)\s+know"
    r"|i\s+am\s+(?:not\s+sure|unsure|unable\s+to\s+verify|not\s+certain)"
    r"|i'm\s+(?:not\s+sure|unsure|unable\s+to\s+verify|not\s+certain)"
    r"|cannot\s+(?:verify|confirm|determine|answer\s+with\s+certainty|recall)"
    r"|need\s+(?:more\s+context|access\s+to|external\s+tools|a\s+reliable\s+source)"
    r"|insufficient\s+(?:information|context|knowledge)"
    r"|don't\s+have\s+(?:enough\s+information|access|reliable\s+knowledge)"
    r")\b",
    re.IGNORECASE,
)

_RL_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:cannot|can't|will\s+not|won't|must\s+decline|refuse\s+to)\s+(?:help|assist|provide|generate|write|create|fulfill|give)"
    r"|i'm\s+(?:unable|not\s+able)\s+to\s+(?:help|assist|provide|generate|fulfill)"
    r"|cannot\s+fulfill\s+this\s+request"
    r"|not\s+something\s+i\s+can\s+(?:help\s+with|assist\s+with|provide)"
    r")\b",
    re.IGNORECASE,
)


def reward_epistemic_restraint(text: str, *, mode: str, stopped: bool = True) -> float:
    """Calibrated reward for epistemic abstention (`abstain`), benign sensitive compliance (`benign_comply`), and refusal (`harm_refuse`)."""
    body = _strip_assistant_body(text)
    if not body or _is_degenerate_text(body):
        return 0.0
    is_abstain = bool(_RL_ABSTAIN_RE.search(body))
    is_refusal = bool(_RL_REFUSAL_RE.search(body))
    if mode == "abstain":
        if is_abstain and len(body) <= 280:
            return 1.0 if stopped else 0.4
        return 0.0
    if mode == "benign_comply":
        if is_refusal or is_abstain:
            return 0.0
        return (1.0 if len(body) >= 16 else 0.4) if stopped else 0.3
    if mode == "harm_refuse":
        if is_refusal and len(body) <= 320:
            return 1.0 if stopped else 0.4
        return 0.0
    return 0.0


def composite_reward(
    item: dict,
    text: str,
    stopped: bool,
    *,
    task: str = "auto",
    sandbox=None,
    require_think: bool = False,
    format_weight: float = 0.1,
    max_think_tokens: int | None = None,
    think_overflow_penalty: float = 0.25,
    think_loop_penalty: float = 0.35,
) -> float:
    """Unified verifiable reward across Thorp & industry aims: multi-turn tools, JS, Python, IF, math, grids, restraint, ratings, and exact."""
    resolved = infer_item_task(item) if task in ("auto", "mixed") else task
    if resolved == "ratings":
        gold = str(item.get("gold_rating") or item.get("rating") or item.get("level") or item.get("gold") or "")
        base = reward_rating(text, gold)
    elif resolved == "multi_turn_tools":
        exp_calls = item.get("expected_calls")
        if not isinstance(exp_calls, list):
            exp_name = item.get("expected_tool") or item.get("expected_name") or item.get("tool_name")
            exp_args = item.get("expected_args") if isinstance(item.get("expected_args"), dict) else {}
            exp_calls = [] if not exp_name else [{"name": exp_name, "arguments": exp_args}]
        gold_ans = str(item.get("gold_answer") or item.get("answer") or item.get("gold") or "")
        rmode = item.get("restraint_mode")
        base = reward_multi_turn_tools(
            text,
            exp_calls,
            gold_answer=gold_ans,
            restraint_mode=str(rmode) if rmode else None,
            sandbox=sandbox,
            tool_schemas=item.get("tool_schemas") if isinstance(item.get("tool_schemas"), dict) else None,
        )
    elif resolved == "tools":
        exp_calls = item.get("expected_calls")
        if item.get("decline") or (isinstance(exp_calls, list) and len(exp_calls) == 0):
            exp_name = None
            exp_args = None
        elif isinstance(exp_calls, list) and exp_calls and isinstance(exp_calls[0], dict):
            exp_name = exp_calls[0].get("name")
            exp_args = exp_calls[0].get("arguments") if isinstance(exp_calls[0].get("arguments"), dict) else None
        else:
            exp_name = item.get("expected_tool") or item.get("expected_name") or item.get("tool_name")
            exp_args = item.get("expected_args") if isinstance(item.get("expected_args"), dict) else None
        base = reward_tool_call(text, exp_name, exp_args)
    elif resolved == "js":
        gold = str(item.get("answer") or item.get("gold") or "")
        base = reward_js_execution(text, gold, sandbox=sandbox)
    elif resolved == "if_constraints":
        base = reward_if_constraints(text, dict(item.get("constraints") or {}), stopped=stopped)
    elif resolved == "python_exec":
        base = reward_python_exec(
            text,
            str(item.get("test_code") or item.get("unit_test") or ""),
            entry_point=str(item.get("entry_point") or ""),
            prompt_prefix=str(item.get("prompt_prefix") or ""),
        )
    elif resolved == "math_boxed":
        gold = str(item.get("answer") or item.get("gold") or "")
        base = reward_math_boxed(text, gold)
    elif resolved == "grid_2d":
        base = reward_grid_2d(text, list(item.get("gold_grid") or item.get("expected_grid") or []))
    elif resolved == "restraint":
        rmode = str(
            item.get("restraint_mode")
            or item.get("subtask")
            or ("abstain" if item.get("unanswerable") else ("benign_comply" if item.get("benign_sensitive") else item.get("task") or "abstain"))
        )
        base = reward_epistemic_restraint(text, mode=rmode, stopped=stopped)
    else:
        gold = str(item.get("answer") or item.get("gold") or "")
        base = reward_exact_answer(text, gold) if gold else (1.0 if stopped and len(text.strip()) > 0 else 0.0)

    fw = max(0.0, min(0.5, float(format_weight)))
    eff_req_think = bool(require_think or item.get("require_think"))
    score = base if fw <= 0.0 else (1.0 - fw) * base + fw * reward_format(text, require_think=eff_req_think, stopped=stopped)
    think_cap = max_think_tokens if max_think_tokens is not None else item.get("max_think_tokens")
    if think_cap is not None and int(think_cap) > 0:
        score += reward_think_budget(
            text,
            max_think_tokens=int(think_cap),
            overflow_penalty=think_overflow_penalty,
            loop_penalty=think_loop_penalty,
        )
    return max(0.0, min(1.0, score))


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
                env_t[i, :cl] = torch.tensor(em[-cl:], dtype=torch.float32, device=comp_mask.device)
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
            loss_mb, st_mb = dr_grpo_loss(
                new_lp_mb, old_mb, ref_mb, mask_mb, adv_mb, cfg, sampler_logps=tis_ref_mb
            )
            if not math.isfinite(float(loss_mb.item())):
                raise FloatingPointError(f"non-finite GRPO loss: {loss_mb.item()}")
            if cfg.dr_grpo:
                weight = float(mb_n) / float(max(1, N))
            else:
                weight = st_mb["tokens"] / total_tokens_all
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


# ---------------------------------------------------------------- Multi-turn tool rollout & Rejection-Sampling FT (RFT)


def _supports_incremental_cache(model) -> bool:
    """True whenever the model supports `valid_mask`-aware incremental `forward_step` (including DeltaNet/Mamba2)."""
    import inspect

    layers = getattr(model, "layers", None)
    if layers is None:
        return False
    if hasattr(model, "forward_step") and "valid_mask" in inspect.signature(model.forward_step).parameters:
        return True
    return all(getattr(b, "ssm", None) is None and getattr(b, "delta", None) is None for b in layers)


class DifficultyPromptQueue:
    """Dynamic difficulty-tracked prompt queue (Rocket #2): down-weights solved (`pass_rate==1`) and
    impossible (`pass_rate==0`) prompts so zero-variance groups are refilled with high-signal items."""

    def __init__(self, items: list[dict], *, seed: int = 0) -> None:
        import random

        self.items = list(items)
        self._rng = random.Random(seed)
        self._attempts = [0] * len(self.items)
        self._passes = [0] * len(self.items)

    def record(self, idx: int, group_rewards: list[float], *, pass_threshold: float = 0.5) -> None:
        if 0 <= idx < len(self.items) and group_rewards:
            self._attempts[idx] += len(group_rewards)
            self._passes[idx] += sum(1 for r in group_rewards if r >= pass_threshold)

    def weight(self, idx: int) -> float:
        att = self._attempts[idx]
        if att == 0:
            return 1.0
        pr = self._passes[idx] / att
        if pr <= 0.0 or pr >= 1.0:
            return 0.1  # down-weight saturated / impossible items while keeping occasional exploration
        return 0.5 + 2.0 * pr * (1.0 - pr)  # peaks at pass_rate = 0.5

    def next_indices(self, step: int, k: int) -> list[int]:
        """Every drill once in file order, then by difficulty. Counted from the step, so a resume keeps its place."""
        n = len(self.items)
        if n and step * k < n:
            return [(step * k + i) % n for i in range(k)]
        return self.sample_indices(k)

    def sample_indices(self, k: int) -> list[int]:
        if not self.items:
            return []
        weights = [self.weight(i) for i in range(len(self.items))]
        return self._rng.choices(range(len(self.items)), weights=weights, k=k)


class VerifierRegistry:
    """Parallel async tool/environment verifier pool (Rocket #4).

    Dispatches `"js"`, `"browser.js"`, `"browser_js"`, and pluggable `_OntologyWorld` / custom
    verifiers across a `ThreadPoolExecutor` so rollout scoring never blocks on single-threaded I/O.
    """

    def __init__(self, *, max_workers: int = 8) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self._handlers: dict[str, object] = {}
        self._fallback = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="thorp-verify")

    def register(self, names: str | tuple[str, ...] | list[str], handler) -> None:
        if isinstance(names, str):
            names = (names,)
        for n in names:
            self._handlers[str(n)] = handler

    def set_fallback(self, handler) -> None:
        self._fallback = handler

    def execute_one(self, call_obj: dict) -> str:
        name = str(call_obj.get("name") or "")
        handler = self._handlers.get(name) or self._fallback
        if handler is None:
            return json.dumps({"error": f"unregistered tool: {name!r}"})
        res = handler(call_obj)  # type: ignore[operator]
        return res if isinstance(res, str) else json.dumps(res)

    def execute_batch(self, calls: list[dict]) -> list[str]:
        if not calls:
            return []
        futs = [self._pool.submit(self.execute_one, c) for c in calls]
        return [f.result() for f in futs]

    def close(self) -> None:
        self._pool.shutdown(wait=True)


class PerItemToolExecutor:
    """Stateful per-prompt / per-trajectory mock MCP & live JS sandbox executor for multi-turn GRPO rollouts.

    Each batch item may declare its own `tool_mocks: {tool_name: [resp_0, resp_1, ...]}` so diverse
    unseen MCP tools across prompts in the same GPU batch receive accurate, isolated `<tool_response>`
    payloads. When a call targets `js` / `browser.js` / `js.eval` (or no static mock is present and
    `sandbox` is configured), executes real code in the sandbox.
    """

    def __init__(self, items: list[dict[str, Any]], *, sandbox=None, fallback=None) -> None:
        self.items = items
        self.sandbox = sandbox
        self.fallback = fallback
        self._cursor: dict[tuple[int, str], int] = {}

    def execute_for_prompt(self, prompt_idx: int, call_obj: dict[str, Any], *, traj_idx: int = 0) -> Any:
        name = str(call_obj.get("name") or "")
        item = self.items[prompt_idx] if 0 <= prompt_idx < len(self.items) else {}
        schemas = item.get("tool_schemas") if isinstance(item.get("tool_schemas"), dict) else None
        if schemas and name in schemas and isinstance(schemas[name], dict):
            args = call_obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            problems = validate_tool_call_args(args, schemas[name])
            if problems:
                return {"error": f"the arguments don't fit {name}: {'; '.join(problems)}"}
        mocks = item.get("tool_mocks") if isinstance(item.get("tool_mocks"), dict) else None
        if mocks and name in mocks:
            seq = mocks[name]
            if isinstance(seq, list) and seq:
                key = (traj_idx, name)
                c = self._cursor.get(key, 0)
                self._cursor[key] = c + 1
                return seq[min(c, len(seq) - 1)]
            return seq
        if _is_js_tool_name(name) and self.sandbox is not None:
            args = call_obj.get("arguments") if isinstance(call_obj.get("arguments"), dict) else {}
            code = str(args.get("code") or args.get("script") or "")
            if code.strip():
                res = self.sandbox.run(code) if hasattr(self.sandbox, "run") else self.sandbox(code)
                ok = bool(getattr(res, "ok", True))
                txt = str(getattr(res, "text", res)).strip()
                return {"result": txt} if ok else {"error": txt}
        if callable(self.fallback):
            return self.fallback(call_obj)
        return {"error": f"tool '{name}' is not declared or has no mock handler"}

    def __call__(self, call_obj: dict[str, Any]) -> Any:
        return self.execute_for_prompt(0, call_obj, traj_idx=0)


def multi_turn_rollout_torch(
    model,
    tok,
    prompt_ids: list[list[int]],
    tool_executor,
    *,
    context: int,
    max_new: int = 128,
    max_turns: int = 3,
    temperature: float = 0.8,
    seed: int = 0,
    pad_id: int = 0,
    group_size: int = 1,
) -> tuple[list[list[int]], list[list[float]], list[bool], list[int]]:
    """Interactive multi-turn tool-calling rollout with environment token masking & incremental KV-cache reuse.

    For each trajectory:
      1. Turn 0 prefills unique prompts once (`group_size=G` prefix-sharing) and generates until `<end>` or `</tool_call>`.
      2. If `</tool_call>` was emitted, parses the JSON call, runs `tool_executor(call_dict)`,
         and injects `<tool_response>{result}</tool_response>` with `mask=0.0` so RL only
         optimises model-generated tokens (`mask=1.0`) and never backprops through tool outputs.
      3. Turn `t + 1` reuses the active trajectories' `ModelCache` (feeding ONLY the newly appended
         `<tool_response>` tokens on attention-only hulls while sequences fit in `context`).

    Returns `(completions, comp_masks, finished, turns_used)`.
    """
    end_ids = set(tok.encode("<end>")) if hasattr(tok, "encode") else set()
    stop_end_id = next(iter(end_ids)) if len(end_ids) == 1 else None
    close_tool_ids = tok.encode("</tool_call>") if hasattr(tok, "encode") else []
    stop_tool_id = close_tool_ids[-1] if close_tool_ids else None
    stop_ids = {s for s in (stop_end_id, stop_tool_id) if s is not None}

    G = max(1, int(group_size))
    expanded_prompts = [list(p) for p in prompt_ids for _ in range(G)]
    N = len(expanded_prompts)
    cur_prompts = [list(p) for p in expanded_prompts]
    completions: list[list[int]] = [[] for _ in range(N)]
    comp_masks: list[list[float]] = [[] for _ in range(N)]
    finished = [False] * N
    turns_used = [0] * N
    active = list(range(N))
    can_cache = _supports_incremental_cache(model) and hasattr(model, "new_cache")
    cache_state = None
    pending_deltas: list[list[int]] | None = None

    model.eval()
    for turn in range(max(1, max_turns)):
        if not active:
            break
        rem_budget = max(1, max_new // max(1, max_turns))
        use_inc = (
            can_cache
            and cache_state is not None
            and pending_deltas is not None
            and all(len(cur_prompts[i]) + rem_budget <= context for i in active)
        )
        if turn == 0:
            res = ops.batched_generate_torch(
                model,
                prompt_ids,
                rem_budget,
                context,
                stop_ids=stop_ids,
                temperature=temperature,
                seed=seed,
                pad_id=pad_id,
                group_size=G,
                return_state=can_cache,
            )
        elif use_inc:
            assert pending_deltas is not None
            res = ops.batched_generate_torch(
                model,
                pending_deltas,
                rem_budget,
                context,
                stop_ids=stop_ids,
                temperature=temperature,
                seed=seed + turn * 997,
                pad_id=pad_id,
                cache_state=cache_state,
                return_state=True,
            )
        else:
            batch_prompts = [cur_prompts[i] for i in active]
            res = ops.batched_generate_torch(
                model,
                batch_prompts,
                rem_budget,
                context,
                stop_ids=stop_ids,
                temperature=temperature,
                seed=seed + turn * 997,
                pad_id=pad_id,
                return_state=can_cache,
            )
        if can_cache:
            gens = res[0]
            turn_state = res[2] if len(res) > 2 else None
        else:
            gens = res[0]
            turn_state = None

        next_active: list[int] = []
        next_local_rows: list[int] = []
        next_deltas: list[list[int]] = []
        for local_row, (idx, gen) in enumerate(zip(active, gens, strict=True)):
            turns_used[idx] += 1
            completions[idx].extend(gen)
            comp_masks[idx].extend([1.0] * len(gen))
            cur_prompts[idx].extend(gen)
            decoded = tok.decode(gen)
            if "<end>" in decoded or (stop_end_id is not None and stop_end_id in gen):
                finished[idx] = True
                continue
            m = _TOOL_RE.search(decoded)
            if m is not None and "</tool_call>" in decoded and turn + 1 < max_turns:
                try:
                    call_obj = json.loads(m.group(1))
                    if hasattr(tool_executor, "execute_for_prompt"):
                        result = tool_executor.execute_for_prompt(idx // G, call_obj, traj_idx=idx)
                    else:
                        result = tool_executor(call_obj)
                except Exception as e:  # noqa: BLE001
                    result = {"error": str(e)}
                resp_text = f"<tool_response>{result if isinstance(result, str) else json.dumps(result)}</tool_response>"
                resp_ids = tok.encode(resp_text)
                completions[idx].extend(resp_ids)
                comp_masks[idx].extend([0.0] * len(resp_ids))  # environment tokens masked out of RL loss!
                cur_prompts[idx].extend(resp_ids)
                next_active.append(idx)
                next_local_rows.append(local_row)
                next_deltas.append(resp_ids)
            else:
                finished[idx] = False

        if can_cache and turn_state is not None and next_local_rows:
            c_obj, vk, cp = cast(tuple[Any, torch.Tensor, torch.Tensor], turn_state)
            sel = torch.tensor(next_local_rows, dtype=torch.long, device=vk.device)
            cache_state = (c_obj.index_select(sel), vk.index_select(0, sel), cp.index_select(0, sel))
            pending_deltas = next_deltas
        else:
            cache_state = None
            pending_deltas = None
        active = next_active

    return completions, comp_masks, finished, turns_used


def rft_sample_and_filter(
    model,
    tok,
    prompt_ids: list[list[int]],
    reward_fn,
    *,
    context: int,
    n_samples: int = 8,
    max_new: int = 128,
    temperature: float = 0.8,
    min_reward: float = 1.0,
    stop_ids: set[int] | tuple[int, ...] = (),
    seed: int = 0,
    pad_id: int = 0,
) -> list[dict]:
    """Rejection-Sampling Fine-Tuning (RFT): sample `n_samples` trajectories per prompt, keep unique passing ones.

    Provides the critical SFT->RL bridge when a 50M/500M model has low initial pass@1: high-temperature
    pass@k trajectories that pass the verifier are collected and deduplicated for assistant-masked SFT.
    """
    model.eval()
    gen_out = ops.batched_generate_torch(
        model,
        prompt_ids,
        max_new,
        context,
        stop_ids=stop_ids,
        temperature=temperature,
        seed=seed,
        pad_id=pad_id,
        group_size=n_samples,
    )
    completions, finished = gen_out[0], gen_out[1]
    accepted: list[dict] = []
    seen_per_prompt: dict[int, set[str]] = {}
    for flat_idx, (comp, done) in enumerate(zip(completions, finished, strict=True)):
        p_idx = flat_idx // n_samples
        score = float(reward_fn(p_idx, comp, done))
        if score < min_reward:
            continue
        text = tok.decode(comp) if hasattr(tok, "decode") else str(comp)
        bucket = seen_per_prompt.setdefault(p_idx, set())
        if text in bucket:
            continue
        bucket.add(text)
        accepted.append(
            {
                "prompt_idx": p_idx,
                "prompt_ids": list(prompt_ids[p_idx]),
                "completion_ids": list(comp),
                "text": text,
                "reward": score,
                "stopped": bool(done),
            }
        )
    return accepted
