"""Reference-free length-normalised preference post-training (SimPO + SFT anchor) (`thorp/simpo_torch.py`).

Closes the post-training gap on non-verifiable Thorp aims (`au_talk` conversational quality, Australian voice,
crisp `<end>` stopping without ramble, and `evil`/safety nuance) where exact unit-test verifiers don't apply.

Key properties (Meng et al., NeurIPS 2024):
- Zero reference-model VRAM overhead (no frozen reference copy needed).
- Length-normalised log-probability reward `r(x, y) = (beta / |y|) * sum log pi(y_t | x, y_<t)` eliminates
  verbosity / repetition drift on 70M models.
- Target reward margin `gamma` + optional SFT NLL anchor (`sft_alpha * NLL(chosen)`) prevents regression on
  tools, ratings, and maths while sharply improving chat preference win-rate.
- Built-in pair miner (`mine_pairs_from_checkpoint`) pairs gold/teacher responses as `chosen` against live
  checkpoint rollouts that miss `<end>`, repeat, or diverge as `rejected`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nothingup.kernel import grpo_torch
from nothingup.kernel import protocols as marks
from nothingup.kernel.models import ops


@dataclass
class SimPOConfig:
    beta: float = 2.0
    gamma: float = 0.5
    sft_alpha: float = 0.1
    nll_anchor_coef: float = 0.0
    ref_kl_beta: float = 0.0
    loss_mode: str = "auto"  # "auto" | "simpo" | "kl_dpo" | "apo_zero"
    deltanet_decay_lr_scale: float = 1.0
    mhc_routing_lr_scale: float = 1.0
    lr: float = 5e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    batch_size: int = 4
    epochs: int = 1
    max_length: int = 1024
    seed: int = 1


def length_normalized_logp(
    model,
    prompt_ids: list[list[int]],
    response_ids: list[list[int]],
    context: int,
    *,
    pad_id: int = 0,
) -> torch.Tensor:
    """Mean per-token log-probability `(N,)` over each response, ignoring prompt tokens."""
    logps, mask = grpo_torch.batched_completion_logps(
        model,
        prompt_ids,
        response_ids,
        context,
        pad_id=pad_id,
        no_grad=False,
    )
    tok_counts = mask.sum(dim=1).clamp(min=1.0)
    return (logps * mask).sum(dim=1) / tok_counts


def ref_length_normalized_logp(
    ref_model: grpo_torch.CpuStreamedRef,
    policy_model,
    prompt_ids: list[list[int]],
    response_ids: list[list[int]],
    context: int,
    *,
    micro_batch: int = 8,
    pad_id: int = 0,
) -> torch.Tensor:
    """Mean per-token log-probability `(N,)` from a frozen `CpuStreamedRef` copy under `no_grad()`."""
    logps, mask = ref_model.compute_logps(
        policy_model,
        prompt_ids,
        response_ids,
        context,
        micro_batch=micro_batch,
        pad_id=pad_id,
    )
    tok_counts = mask.sum(dim=1).clamp(min=1.0)
    return (logps * mask).sum(dim=1) / tok_counts


def simpo_loss(
    chosen_lp: torch.Tensor,
    rejected_lp: torch.Tensor,
    cfg: SimPOConfig,
    *,
    ref_chosen_lp: torch.Tensor | None = None,
    ref_rejected_lp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SimPO length-normalised margin objective, KL-anchored DPO, or APO-zero + NLL anchor.

    `cfg.loss_mode`:
      - `"auto"` (default, legacy): uses `kl_dpo` if `ref_kl_beta > 0` and refs provided, else `simpo`.
      - `"simpo"`: L_SimPO = -log sigmoid(beta * (chosen_lp - rejected_lp) - gamma).
      - `"kl_dpo"`: L_DPO = -log sigmoid(beta_eff * ((pi_c - ref_c) - (pi_r - ref_r))).
      - `"apo_zero"` (D'Oosterlinck et al. 2025):
          r_w = beta_eff * (pi_c - ref_c),  r_l = beta_eff * (pi_r - ref_r)
          L_APO = (-sigmoid(r_w) + sigmoid(r_l)).mean()
    Total loss:
      L_total = L_pref + (sft_alpha + nll_anchor_coef) * (-chosen_lp).mean()
    """
    loss_mode = str(getattr(cfg, "loss_mode", "auto") or "auto").strip().lower()
    if loss_mode not in ("auto", "simpo", "kl_dpo", "apo_zero"):
        raise ValueError(
            f"SimPOConfig.loss_mode must be 'auto', 'simpo', 'kl_dpo', or 'apo_zero', got {loss_mode!r}"
        )
    has_refs = ref_chosen_lp is not None and ref_rejected_lp is not None
    if loss_mode in ("kl_dpo", "apo_zero") and not has_refs:
        raise ValueError(f"loss_mode={loss_mode!r} requires ref_chosen_lp and ref_rejected_lp")

    use_apo = loss_mode == "apo_zero"
    use_dpo = (loss_mode == "kl_dpo") or (loss_mode == "auto" and float(cfg.ref_kl_beta) > 0.0 and has_refs)
    beta_eff = float(cfg.ref_kl_beta) if float(cfg.ref_kl_beta) > 0.0 else float(cfg.beta)

    r_w: torch.Tensor | None = None
    r_l: torch.Tensor | None = None
    if use_apo:
        assert ref_chosen_lp is not None and ref_rejected_lp is not None
        r_w = beta_eff * (chosen_lp - ref_chosen_lp)
        r_l = beta_eff * (rejected_lp - ref_rejected_lp)
        margin = (chosen_lp - ref_chosen_lp) - (rejected_lp - ref_rejected_lp)
        pref_loss = (-torch.sigmoid(r_w) + torch.sigmoid(r_l)).mean()
    elif use_dpo:
        assert ref_chosen_lp is not None and ref_rejected_lp is not None
        margin = (chosen_lp - ref_chosen_lp) - (rejected_lp - ref_rejected_lp)
        logits = beta_eff * margin
        pref_loss = -F.logsigmoid(logits).mean()
    else:
        margin = chosen_lp - rejected_lp
        logits = float(cfg.beta) * margin - float(cfg.gamma)
        pref_loss = -F.logsigmoid(logits).mean()

    sft_nll = (-chosen_lp).mean()
    anchor_w = float(cfg.sft_alpha) + float(cfg.nll_anchor_coef)
    total = pref_loss + anchor_w * sft_nll
    with torch.no_grad():
        acc = (
            float((margin > 0).float().mean().item())
            if (use_dpo or use_apo)
            else float((chosen_lp > rejected_lp).float().mean().item())
        )
        stats: dict[str, float] = {
            "loss": float(total.item()),
            "simpo_loss": float(pref_loss.item()),
            "sft_nll": float(sft_nll.item()),
            "nll_anchor": float((float(cfg.nll_anchor_coef) * sft_nll).item()),
            "margin": float(margin.mean().item()),
            "reward_acc": acc,
            "chosen_lp": float(chosen_lp.mean().item()),
            "rejected_lp": float(rejected_lp.mean().item()),
        }
        if use_dpo or use_apo:
            assert ref_chosen_lp is not None and ref_rejected_lp is not None
            stats["ref_chosen_lp"] = float(ref_chosen_lp.mean().item())
            stats["ref_rejected_lp"] = float(ref_rejected_lp.mean().item())
            stats["dpo_kl"] = float(
                (0.5 * ((ref_chosen_lp - chosen_lp).mean() + (ref_rejected_lp - rejected_lp).mean())).item()
            )
        if use_apo:
            assert r_w is not None and r_l is not None
            stats["apo_chosen_sig"] = float(torch.sigmoid(r_w).mean().item())
            stats["apo_rejected_sig"] = float(torch.sigmoid(r_l).mean().item())
    return total, stats


def _format_prompt(prompt: str) -> str:
    p = prompt.strip()
    if "<tools>" in p and marks.QUESTION_OPEN in p:
        return p  # five-tool prompt: response itself opens <tool_call>, <think>, or <answer>
    if marks.QUESTION_OPEN in p:
        return p if (marks.ANSWER_OPEN in p or marks.THINK_OPEN in p) else f"{p}{marks.ANSWER_OPEN}"
    return f"{marks.QUESTION_OPEN}{p}{marks.ANSWER_OPEN}"


def _format_response(resp: str) -> str:
    r = resp.strip()
    return r if r.endswith(marks.END) else f"{r}{marks.END}"


def encode_pairs(
    pairs: list[dict],
    tok,
    *,
    max_length: int = 1024,
) -> list[tuple[list[int], list[int], list[int]]]:
    """Encode `{"prompt", "chosen", "rejected"}` dicts into `(prompt_ids, chosen_ids, rejected_ids)`."""
    eos = int(getattr(tok, "eos_id", 0))
    out: list[tuple[list[int], list[int], list[int]]] = []
    for item in pairs:
        prompt = str(item.get("prompt") or "")
        chosen = str(item.get("chosen") or "")
        rejected = str(item.get("rejected") or "")
        if not prompt or not chosen or not rejected or chosen.strip() == rejected.strip():
            continue
        p_ids = [eos] + list(tok.encode(_format_prompt(prompt)))
        c_ids = list(tok.encode(_format_response(chosen)))
        r_ids = list(tok.encode(_format_response(rejected)))
        if not c_ids or not r_ids:
            continue
        # Keep full responses where possible, trimming prompt from the left if needed
        max_resp = max(len(c_ids), len(r_ids))
        room_p = max(16, max_length - min(max_resp, max_length // 2))
        if len(p_ids) > room_p:
            p_ids = [eos] + p_ids[-(room_p - 1) :]
        room_r = max(8, max_length - len(p_ids))
        out.append((p_ids, c_ids[:room_r], r_ids[:room_r]))
    return out


class SimPOTrainer:
    """Mini-batch PyTorch SimPO trainer with AdamW + cosine decay and Thorp checkpoint export."""

    def __init__(self, model, tok, cfg: SimPOConfig | None = None, *, context: int | None = None):
        from nothingup.kernel.grpo_torch import CpuStreamedRef, PostTrainOptimizer

        self.model = model
        self.tok = tok
        self.cfg = cfg or SimPOConfig()
        self.context = int(context or getattr(getattr(model, "cfg", None), "context", self.cfg.max_length))
        self.opt = PostTrainOptimizer(
            model,
            lr=self.cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=self.cfg.weight_decay,
            deltanet_decay_lr_scale=self.cfg.deltanet_decay_lr_scale,
            mhc_routing_lr_scale=self.cfg.mhc_routing_lr_scale,
        )
        needs_ref = float(self.cfg.ref_kl_beta) > 0.0 or str(self.cfg.loss_mode).lower() in ("kl_dpo", "apo_zero")
        self.ref_model: CpuStreamedRef | None = CpuStreamedRef(model) if needs_ref else None

    def step(self, batch: list[tuple[list[int], list[int], list[int]]]) -> dict[str, float]:
        if not batch:
            return {"loss": 0.0, "reward_acc": 0.0, "margin": 0.0}
        pad_id = int(getattr(self.tok, "eos_id", 0))
        prompts = [p for p, _, _ in batch]
        chosens = [c for _, c, _ in batch]
        rejecteds = [r for _, _, r in batch]
        ref_c_lp: torch.Tensor | None = None
        ref_r_lp: torch.Tensor | None = None
        needs_ref = float(self.cfg.ref_kl_beta) > 0.0 or str(self.cfg.loss_mode).lower() in ("kl_dpo", "apo_zero")
        if self.ref_model is not None and needs_ref:
            ref_c_lp = ref_length_normalized_logp(
                self.ref_model, self.model, prompts, chosens, self.context, micro_batch=len(batch), pad_id=pad_id
            )
            ref_r_lp = ref_length_normalized_logp(
                self.ref_model, self.model, prompts, rejecteds, self.context, micro_batch=len(batch), pad_id=pad_id
            )
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        c_lp = length_normalized_logp(self.model, prompts, chosens, self.context, pad_id=pad_id)
        r_lp = length_normalized_logp(self.model, prompts, rejecteds, self.context, pad_id=pad_id)
        loss, stats = simpo_loss(c_lp, r_lp, self.cfg, ref_chosen_lp=ref_c_lp, ref_rejected_lp=ref_r_lp)
        loss.backward()
        gnorm = float(self.opt.clip_grad_norm_(self.cfg.grad_clip).item())
        self.opt.step()
        stats["grad_norm"] = gnorm
        return stats

    def train(
        self,
        pairs: list[dict],
        *,
        log=None,
        ckpt_dir: Path | None = None,
        every_minutes: float | None = None,
        spec: dict[str, Any] | None = None,
        parent_use_ema: bool | None = None,
        prompts_sha256: str | None = None,
        resume: bool = True,
        stop_after: int | None = None,
        clock=time.monotonic,
    ) -> list[dict[str, float]]:
        from nothingup.kernel import train_common

        encoded = encode_pairs(pairs, self.tok, max_length=min(self.cfg.max_length, self.context))
        if not encoded:
            return []
        rng = random.Random(self.cfg.seed)
        bs = max(1, int(self.cfg.batch_size))
        schedule: list[tuple[int, list[tuple[list[int], list[int], list[int]]]]] = []
        for ep in range(max(1, int(self.cfg.epochs))):
            order = list(encoded)
            rng.shuffle(order)
            for i in range(0, len(order), bs):
                schedule.append((ep + 1, order[i : i + bs]))

        start_step = 0
        out_root = Path(ckpt_dir) if ckpt_dir is not None else None
        if out_root is not None:
            out_root.mkdir(parents=True, exist_ok=True)
            if resume:
                start_step, _ = _load_simpo_resume(self.model, self.opt, out_root)
            start_receipt = build_simpo_receipt(
                self.model,
                self.cfg,
                spec=spec,
                step=start_step,
                phase="start",
                parent_use_ema=parent_use_ema,
                prompts_sha256=prompts_sha256,
            )
            _write_receipt_json(out_root, start_receipt)

        eff_every_min = every_minutes if every_minutes is not None else (
            train_common.checkpoint_minutes(spec) if spec else None
        )
        interval_s = (float(eff_every_min) * 60.0) if (eff_every_min is not None and float(eff_every_min) > 0) else None
        last_save_t = clock()

        history: list[dict[str, float]] = []
        total_sched = max(1, len(schedule))
        warmup_steps = max(0, int(round(total_sched * 0.05)))
        base_lr = float(self.cfg.lr)
        min_lr = base_lr * 0.1
        limit = min(len(schedule), start_step + int(stop_after)) if stop_after is not None else len(schedule)
        cur_step = start_step
        for idx in range(start_step, limit):
            if warmup_steps > 0 and idx < warmup_steps:
                cur_lr = base_lr * float(idx + 1) / float(warmup_steps)
            else:
                denom = max(1, total_sched - warmup_steps)
                prog = max(0.0, min(1.0, float(idx - warmup_steps) / float(denom)))
                cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in getattr(self.opt, "param_groups", ()):
                pg["lr"] = cur_lr
            ep_num, batch = schedule[idx]
            st = self.step(batch)
            st["lr"] = cur_lr
            cur_step = idx + 1
            st["epoch"] = float(ep_num)
            st["step"] = float(cur_step)
            history.append(st)
            if log is not None and (len(history) == 1 or cur_step % 10 == 0):
                log(
                    f"simpo step {cur_step} (ep {ep_num}): loss={st['loss']:.4f} "
                    f"margin={st['margin']:+.4f} acc={st['reward_acc']:.1%} sft_nll={st['sft_nll']:.3f}"
                )
            if out_root is not None and interval_s is not None and (clock() - last_save_t) >= interval_s:
                rec_payload = build_simpo_receipt(
                    self.model,
                    self.cfg,
                    spec=spec,
                    step=cur_step,
                    phase="checkpoint",
                    parent_use_ema=parent_use_ema,
                    prompts_sha256=prompts_sha256,
                )
                save_simpo_checkpoint(
                    self.model,
                    out_root / f"step-{cur_step}",
                    {"method": "simpo", "step": cur_step, "epoch": ep_num, "metrics": st},
                    opt=self.opt,
                    receipt_payload=rec_payload,
                )
                last_save_t = clock()

        if out_root is not None:
            final_receipt = build_simpo_receipt(
                self.model,
                self.cfg,
                spec=spec,
                step=cur_step,
                phase="final",
                parent_use_ema=parent_use_ema,
                prompts_sha256=prompts_sha256,
            )
            _write_receipt_json(out_root, final_receipt)
            if history and (cur_step != start_step):
                save_simpo_checkpoint(
                    self.model,
                    out_root / f"step-{cur_step}",
                    {"method": "simpo", "step": cur_step, "metrics": history[-1]},
                    opt=self.opt,
                    receipt_payload=final_receipt,
                )
        return history


def mine_pairs_from_checkpoint(
    model,
    tok,
    items: list[dict],
    *,
    max_new: int = 160,
    temperature: float = 0.7,
    seed: int = 1,
    batch_size: int = 16,
) -> list[dict]:
    """Generate on-policy rollouts on `{"prompt", "chosen"}` items and emit `(prompt, chosen, rejected)` pairs.

    Keeps rollouts that differ meaningfully from `chosen` (including missing `<end>`, rambling, or wrong style)
    so SimPO sharpens the exact failure modes of the current checkpoint.
    """
    eos = int(getattr(tok, "eos_id", 0))
    end_ids = tok.encode(marks.END)
    stop_ids = {eos} | ({int(end_ids[0])} if len(end_ids) == 1 else set())
    context = int(getattr(getattr(model, "cfg", None), "context", 1024))

    pairs: list[dict] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        prompts = [[eos] + list(tok.encode(_format_prompt(str(it["prompt"])))) for it in chunk]
        gen_res = ops.batched_generate_torch(
            model,
            prompts,
            max_new=max_new,
            context=context,
            stop_ids=stop_ids,
            temperature=temperature,
            seed=seed + i,
            pad_id=eos,
        )
        outs, stopped = gen_res[0], gen_res[1]
        for it, gen_ids, did_stop in zip(chunk, outs, stopped, strict=True):
            chosen = str(it.get("chosen") or "").strip()
            rej = tok.decode(gen_ids).strip()
            if not chosen or not rej:
                continue
            if rej.lower() == chosen.lower() and did_stop:
                continue
            pairs.append(
                {
                    "prompt": str(it["prompt"]),
                    "chosen": chosen,
                    "rejected": rej,
                    "rejected_stopped": bool(did_stop),
                }
            )
    return pairs


def _live_qat_summary(model) -> dict[str, Any]:
    """Read live QAT status from `model` with consistent `active`/`embeddings_rounded` keys."""
    try:
        from nothingup.kernel import quant_train

        raw = quant_train.qat_state(model)
    except Exception:  # noqa: BLE001
        raw = {
            "enabled": False,
            "bits": None,
            "group_size": None,
            "scheme": None,
            "embeddings": None,
            "embeddings_rounded": False,
            "layers": 0,
            "missing": [],
        }
    return {
        **raw,
        "active": bool(raw.get("enabled")),
        "embeddings": bool(raw.get("embeddings")),
        "embeddings_rounded": bool(raw.get("embeddings_rounded")),
        "missing": list(raw.get("missing") or []),
    }


def _capture_rng_state() -> dict[str, Any]:
    py_ver, py_inner, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    pt_blob = base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode("ascii")
    return {
        "py": [py_ver, list(py_inner), py_gauss],
        "np": [str(np_name), np_keys.tolist(), int(np_pos), int(np_has_gauss), float(np_cached)],
        "torch_cpu": pt_blob,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    if "py" in state:
        py_ver, py_inner, py_gauss = state["py"]
        random.setstate((int(py_ver), tuple(int(x) for x in py_inner), py_gauss))
    if "np" in state:
        np_name, np_keys, np_pos, np_has_gauss, np_cached = state["np"]
        np.random.set_state((str(np_name), np.array(np_keys, dtype=np.uint32), int(np_pos), int(np_has_gauss), float(np_cached)))
    if "torch_cpu" in state:
        raw = base64.b64decode(state["torch_cpu"])
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        torch.set_rng_state(torch.from_numpy(arr))


def build_simpo_receipt(
    model,
    cfg: SimPOConfig,
    *,
    spec: dict[str, Any] | None = None,
    step: int = 0,
    phase: str = "start",
    parent_use_ema: bool | None = None,
    prompts_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a structured Stage 6 SimPO `receipt.json` payload from live model state."""
    sp = spec if isinstance(spec, dict) else {}
    optim = sp.get("optim") if isinstance(sp.get("optim"), dict) else {}
    rl = sp.get("rl") if isinstance(sp.get("rl"), dict) else {}
    seed_cfg = sp.get("seeded_from") if isinstance(sp.get("seeded_from"), dict) else {}
    eff_ema = parent_use_ema if parent_use_ema is not None else (
        bool(seed_cfg.get("use_ema")) if seed_cfg else None
    )
    eff_sha = prompts_sha256 if prompts_sha256 is not None else rl.get("prompts_sha256")
    return {
        "mode": "simpo",
        "phase": phase,
        "step": int(step),
        "parent_use_ema": eff_ema,
        "qat": _live_qat_summary(model),
        "lr": float(cfg.lr),
        "warmup_steps": int(optim.get("warmup_steps") or 0),
        "prompts_sha256": eff_sha,
        "max_sequence_tokens": int(rl.get("max_sequence_tokens") or cfg.max_length),
        "max_turns": int(rl.get("max_turns") or 1),
        "ppo_epochs": int(rl.get("ppo_epochs") or 1),
        "dr_grpo": bool(rl.get("dr_grpo", False)),
        "simpo_beta": float(cfg.beta),
        "simpo_gamma": float(cfg.gamma),
        "sft_alpha": float(cfg.sft_alpha),
        "nll_anchor_coef": float(cfg.nll_anchor_coef),
        "ref_kl_beta": float(cfg.ref_kl_beta),
        "loss_mode": str(cfg.loss_mode),
        "mhc_routing_lr_scale": float(cfg.mhc_routing_lr_scale),
    }


def _latest_simpo_step(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    best_step = -1
    best_dir: Path | None = None
    for d in ckpt_dir.iterdir():
        if not d.is_dir() or not d.name.startswith("step-"):
            continue
        suffix = d.name.removeprefix("step-")
        if not suffix.isdigit():
            continue
        if not (d / "model.safetensors").exists() or not (d / "state.json").exists():
            continue
        s = int(suffix)
        if s > best_step:
            best_step = s
            best_dir = d
    return best_dir


def _load_simpo_resume(model, opt, ckpt_dir: Path) -> tuple[int, dict[str, Any]]:
    from safetensors.numpy import load_file

    latest = _latest_simpo_step(ckpt_dir)
    if latest is None:
        return 0, {}
    raw = load_file(str(latest / "model.safetensors"))
    sd = model.state_dict()
    with torch.no_grad():
        for k, arr in raw.items():
            if k in sd:
                sd[k].copy_(torch.from_numpy(arr).to(device=sd[k].device, dtype=sd[k].dtype))
    opt_path = latest / "optimizer.safetensors"
    if opt_path.exists() and hasattr(opt, "load_master_tensors"):
        opt_raw = load_file(str(opt_path))
        opt.load_master_tensors({k: torch.from_numpy(v) for k, v in opt_raw.items()})
    adam_state_path = latest / "optimizer_state.pt"
    inner = getattr(opt, "inner", None)
    if adam_state_path.exists() and inner is not None and hasattr(inner, "load_state_dict"):
        inner.load_state_dict(torch.load(str(adam_state_path), map_location="cpu", weights_only=True))
    state = json.loads((latest / "state.json").read_text(encoding="utf-8"))
    _restore_rng_state(state.get("rng_state") or {})
    return int(state.get("step", 0)), state


def _write_receipt_json(out_dir: Path, payload: dict[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / ".receipt.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    target = out_dir / "receipt.json"
    tmp.replace(target)
    return target


def save_simpo_checkpoint(model, out_dir: Path, meta: dict, *, opt=None, receipt_payload: dict | None = None) -> Path:
    """Save updated weights in portable Thorp checkpoint format (`model.safetensors`, `state.json`, `receipt.json`)."""
    from safetensors.numpy import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = model.inference_state_dict() if hasattr(model, "inference_state_dict") else model.state_dict()
    flat = {k: v.detach().float().cpu().numpy().astype(np.float32) for k, v in sd.items()}
    save_file(flat, str(out_dir / "model.safetensors"))
    if opt is not None and hasattr(opt, "master_tensors"):
        opt_flat = {k: v.detach().float().cpu().numpy().astype(np.float32) for k, v in opt.master_tensors().items()}
        if opt_flat:
            save_file(opt_flat, str(out_dir / "optimizer.safetensors"))
    inner = getattr(opt, "inner", None) if opt is not None else None
    if inner is not None and hasattr(inner, "state_dict"):
        tmp_opt = out_dir / ".optimizer_state.pt.tmp"
        torch.save(inner.state_dict(), str(tmp_opt))
        tmp_opt.replace(out_dir / "optimizer_state.pt")
    state_payload = {**meta, "rng_state": _capture_rng_state()}
    tmp_st = out_dir / ".state.json.tmp"
    tmp_st.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")
    tmp_st.replace(out_dir / "state.json")
    (out_dir / "simpo_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if receipt_payload is not None:
        _write_receipt_json(out_dir, receipt_payload)
    return out_dir


def _load_run_torch(run: str, step: int | None = None) -> dict[str, Any]:
    """Load a finished/saved Thorp run's checkpoint into PyTorch (CUDA -> MPS -> CPU)."""
    from nothingup.kernel import paths, protocols, step_torch

    tokmod = protocols.require_hook("tokeniser_mod")()  # nothingup.corpus.tokeniser, by the hook (kernel is layer 0)
    persona = protocols.require_hook("eval_persona_mod")()  # nothingup.eval.persona

    rid, spec = persona._run_spec(run)
    ck_root = paths.data_dir() / "checkpoints" / rid
    steps = sorted(
        (p for p in ck_root.glob("step-*") if p.name.removeprefix("step-").isdigit()),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not steps:
        raise SystemExit(f"simpo: {run} ({rid[:12]}) has no checkpoint under {ck_root}")
    ck = steps[-1] if step is None else ck_root / f"step-{step}"
    if not ck.exists():
        raise SystemExit(f"simpo: checkpoint {ck} does not exist")
    state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    tok = tokmod.load(state["tokeniser_id"])
    dev = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    model = step_torch.build_model(spec, tok.vocab_size, dev)
    step_torch.set_weights(model, step_torch.load_master(ck, dev))
    return {"model": model, "tokeniser": tok, "run_id": rid, "spec": spec, "step": int(state.get("step", 0)), "device": dev}


def main(argv: list[str] | None = None) -> int:
    from nothingup.kernel import paths

    ap = argparse.ArgumentParser(prog="thorp simpo", description="Reference-free SimPO preference post-training")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="run SimPO + SFT anchor on JSONL {prompt, chosen, rejected} pairs")
    tr.add_argument("run", help="source run_id (or prefix)")
    tr.add_argument("--pairs", required=True, help="JSONL file of {prompt, chosen, rejected} pairs")
    tr.add_argument("--out", required=True, help="output checkpoint directory")
    tr.add_argument("--step", type=int, default=None)
    tr.add_argument("--beta", type=float, default=2.0)
    tr.add_argument("--gamma", type=float, default=0.5)
    tr.add_argument("--sft-alpha", type=float, default=0.1)
    tr.add_argument("--nll-anchor-coef", type=float, default=0.0)
    tr.add_argument("--ref-kl-beta", type=float, default=0.0)
    tr.add_argument("--loss-mode", type=str, default="auto", choices=("auto", "simpo", "kl_dpo", "apo_zero"))
    tr.add_argument("--deltanet-decay-lr-scale", type=float, default=1.0)
    tr.add_argument("--mhc-routing-lr-scale", type=float, default=1.0)
    tr.add_argument("--lr", type=float, default=5e-6)
    tr.add_argument("--batch-size", type=int, default=4)
    tr.add_argument("--epochs", type=int, default=1)
    tr.add_argument("--max-length", type=int, default=1024)
    tr.add_argument("--seed", type=int, default=1)

    mn = sub.add_parser("mine", help="mine on-policy rejected rollouts from a checkpoint for SimPO")
    mn.add_argument("run", help="source run_id (or prefix)")
    mn.add_argument("--prompts", required=True, help="JSONL of {prompt, chosen} examples")
    mn.add_argument("--out", required=True, help="output JSONL of {prompt, chosen, rejected} pairs")
    mn.add_argument("--step", type=int, default=None)
    mn.add_argument("--max-new", type=int, default=160)
    mn.add_argument("--temperature", type=float, default=0.7)
    mn.add_argument("--limit", type=int, default=0)

    a = ap.parse_args(argv)
    loaded = _load_run_torch(a.run, step=a.step)
    model, tok, rid = loaded["model"], loaded["tokeniser"], loaded["run_id"]

    if a.cmd == "mine":
        raw = [json.loads(ln) for ln in Path(paths.resolve(a.prompts)).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if a.limit > 0:
            raw = raw[: a.limit]
        pairs = mine_pairs_from_checkpoint(model, tok, raw, max_new=a.max_new, temperature=a.temperature)
        out_p = Path(paths.resolve(a.out))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pairs) + ("\n" if pairs else ""), encoding="utf-8")
        print(f"mined {len(pairs)} SimPO pairs from {rid[:12]} -> {out_p}")
        return 0

    pairs = [json.loads(ln) for ln in Path(paths.resolve(a.pairs)).read_text(encoding="utf-8").splitlines() if ln.strip()]
    cfg = SimPOConfig(
        beta=a.beta,
        gamma=a.gamma,
        sft_alpha=a.sft_alpha,
        nll_anchor_coef=a.nll_anchor_coef,
        ref_kl_beta=a.ref_kl_beta,
        loss_mode=a.loss_mode,
        deltanet_decay_lr_scale=a.deltanet_decay_lr_scale,
        mhc_routing_lr_scale=a.mhc_routing_lr_scale,
        lr=a.lr,
        batch_size=a.batch_size,
        epochs=a.epochs,
        max_length=a.max_length,
        seed=a.seed,
    )
    trainer = SimPOTrainer(model, tok, cfg)
    hist = trainer.train(pairs, log=print)
    meta = {
        "method": "simpo",
        "source_run": rid,
        "step": int(loaded["step"]) + len(hist),
        "tokeniser_id": tok.id,
        "backend": "torch",
        "pairs": len(pairs),
        "steps": len(hist),
        "final": hist[-1] if hist else {},
        "config": cfg.__dict__,
    }
    rec_payload = build_simpo_receipt(model, cfg, step=int(loaded["step"]) + len(hist), phase="final")
    out_dir = save_simpo_checkpoint(model, Path(paths.resolve(a.out)), meta, opt=trainer.opt, receipt_payload=rec_payload)
    print(f"saved SimPO checkpoint ({len(hist)} steps) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
