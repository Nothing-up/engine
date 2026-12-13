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
import json
import random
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


def simpo_loss(
    chosen_lp: torch.Tensor,
    rejected_lp: torch.Tensor,
    cfg: SimPOConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SimPO length-normalised margin objective + optional SFT NLL anchor on `chosen`.

    L_SimPO = -log sigmoid(beta * (chosen_lp - rejected_lp) - gamma)
    L_total = L_SimPO - sft_alpha * chosen_lp
    """
    margin = chosen_lp - rejected_lp
    logits = float(cfg.beta) * margin - float(cfg.gamma)
    pref_loss = -F.logsigmoid(logits).mean()
    sft_nll = (-chosen_lp).mean()
    total = pref_loss + float(cfg.sft_alpha) * sft_nll
    with torch.no_grad():
        acc = float((chosen_lp > rejected_lp).float().mean().item())
        stats = {
            "loss": float(total.item()),
            "simpo_loss": float(pref_loss.item()),
            "sft_nll": float(sft_nll.item()),
            "margin": float(margin.mean().item()),
            "reward_acc": acc,
            "chosen_lp": float(chosen_lp.mean().item()),
            "rejected_lp": float(rejected_lp.mean().item()),
        }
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
        from nothingup.kernel.grpo_torch import PostTrainOptimizer

        self.model = model
        self.tok = tok
        self.cfg = cfg or SimPOConfig()
        self.context = int(context or getattr(getattr(model, "cfg", None), "context", self.cfg.max_length))
        self.opt = PostTrainOptimizer(
            model,
            lr=self.cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=self.cfg.weight_decay,
        )

    def step(self, batch: list[tuple[list[int], list[int], list[int]]]) -> dict[str, float]:
        if not batch:
            return {"loss": 0.0, "reward_acc": 0.0, "margin": 0.0}
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        pad_id = int(getattr(self.tok, "eos_id", 0))
        prompts = [p for p, _, _ in batch]
        chosens = [c for _, c, _ in batch]
        rejecteds = [r for _, _, r in batch]
        c_lp = length_normalized_logp(self.model, prompts, chosens, self.context, pad_id=pad_id)
        r_lp = length_normalized_logp(self.model, prompts, rejecteds, self.context, pad_id=pad_id)
        loss, stats = simpo_loss(c_lp, r_lp, self.cfg)
        loss.backward()
        gnorm = float(self.opt.clip_grad_norm_(self.cfg.grad_clip).item())
        self.opt.step()
        stats["grad_norm"] = gnorm
        return stats

    def train(self, pairs: list[dict], *, log=None) -> list[dict[str, float]]:
        encoded = encode_pairs(pairs, self.tok, max_length=min(self.cfg.max_length, self.context))
        if not encoded:
            return []
        rng = random.Random(self.cfg.seed)
        history: list[dict[str, float]] = []
        bs = max(1, int(self.cfg.batch_size))
        for ep in range(max(1, int(self.cfg.epochs))):
            order = list(encoded)
            rng.shuffle(order)
            for i in range(0, len(order), bs):
                st = self.step(order[i : i + bs])
                st["epoch"] = float(ep + 1)
                history.append(st)
                if log is not None and (len(history) == 1 or len(history) % 10 == 0):
                    log(
                        f"simpo step {len(history)} (ep {ep + 1}): loss={st['loss']:.4f} "
                        f"margin={st['margin']:+.4f} acc={st['reward_acc']:.1%} sft_nll={st['sft_nll']:.3f}"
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


def save_simpo_checkpoint(model, out_dir: Path, meta: dict) -> Path:
    """Save updated weights in portable Thorp checkpoint format (`model.safetensors`, `state.json`, receipt)."""
    from safetensors.numpy import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = model.inference_state_dict() if hasattr(model, "inference_state_dict") else model.state_dict()
    flat = {k: v.detach().float().cpu().numpy().astype(np.float32) for k, v in sd.items()}
    save_file(flat, str(out_dir / "model.safetensors"))
    (out_dir / "state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "simpo_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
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
    out_dir = save_simpo_checkpoint(model, Path(paths.resolve(a.out)), meta)
    print(f"saved SimPO checkpoint ({len(hist)} steps) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
