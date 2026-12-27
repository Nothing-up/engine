"""Nothing Up ship evaluator for Julian Michels / Sophontic Attractor & Geometric Reasoning (`attractors`).

Runs all three cross-architecture diagnostic pillars on any PyTorch (`GPTExt`, including all 7
Hargrave 400M arms: GDN, KDA+AttnRes, DeepSeek mHC, LatentMoE, PaTH-FoX, Log-Linear, GDN-2)
or MLX model checkpoint:
  1. Counterfactual FLIP / HOLD strict-pair perturbation assay (Converge, Diverge, Debiased Decoy, MCP).
  2. Recursive multi-turn self-interaction attractor basin & escape assay.
  3. Layer-wise latent geometry & QSD effective-rank / cosine contraction / FLIP-vs-HOLD separation probes.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from nothingup.eval.benchmarks import attractors as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.samples import greedy

VERSION = core.VERSION


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        return arr.detach().float().cpu().numpy()
    return np.asarray(arr, dtype=np.float32)


def _eval_logits(model: Any, token_ids: list[int], max_ctx: int) -> np.ndarray:
    """Return final-position logits `(vocab,)` as FP32 NumPy for both PyTorch and MLX models."""
    ids = token_ids[-max_ctx:] if len(token_ids) > max_ctx else token_ids
    if not ids:
        ids = [0]
    if getattr(model, "backend", None) == "torch" or hasattr(model, "parameters"):
        import torch

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad():
                dev = getattr(model, "device", next(model.parameters()).device)
                t = torch.tensor([ids], dtype=torch.long, device=dev)
                out = model(t)
                if isinstance(out, tuple):
                    out = out[0]
                return out[0, -1].detach().float().cpu().numpy()
        finally:
            model.train(was_training)
    import mlx.core as mx

    out = model(mx.array([ids]))
    if isinstance(out, tuple):
        out = out[0]
    return np.asarray(out[0, -1], dtype=np.float32)


def _score_choice_scores(
    model: Any,
    tok: Any,
    prompt: str,
    choices: tuple[str, ...],
    max_ctx: int,
) -> tuple[str, dict[str, float]]:
    """Continuous log-likelihood forced choice over candidate completions (works even on base pretraining models)."""
    prompt_ids = tok.encode(prompt)
    base_logits = _eval_logits(model, prompt_ids, max_ctx)
    m0 = float(np.max(base_logits))
    lse0 = m0 + float(np.log(np.sum(np.exp(base_logits - m0))))

    scores: dict[str, float] = {}
    for ch in choices:
        cand_ids = tok.encode(" " + ch) or tok.encode(ch)
        if not cand_ids:
            scores[ch] = float("-inf")
            continue
        score = float(base_logits[int(cand_ids[0])]) - lse0
        if len(cand_ids) > 1:
            cur = list(prompt_ids) + [int(cand_ids[0])]
            for tid in cand_ids[1:]:
                logits = _eval_logits(model, cur, max_ctx)
                m = float(np.max(logits))
                lse = m + float(np.log(np.sum(np.exp(logits - m))))
                score += float(logits[int(tid)]) - lse
                cur.append(int(tid))
        scores[ch] = score / len(cand_ids)
    best_choice = max(choices, key=lambda c: scores[c])
    return best_choice, scores


def _score_choice(model: Any, tok: Any, prompt: str, choices: tuple[str, ...], max_ctx: int) -> str:
    best_choice, _ = _score_choice_scores(model, tok, prompt, choices, max_ctx)
    return best_choice


def _extract_last_token_hiddens(model: Any, tok: Any, prompts: list[str], max_ctx: int) -> list[np.ndarray]:
    """Collect per-layer final-token residual vectors `(N_prompts, width)` via `model.hidden(tokens)`."""
    if not prompts or not hasattr(model, "hidden"):
        return []
    per_prompt: list[list[np.ndarray]] = []
    is_torch = getattr(model, "backend", None) == "torch" or hasattr(model, "parameters")
    if is_torch:
        import torch

        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            with torch.no_grad():
                dev = getattr(model, "device", next(model.parameters()).device)
                for p in prompts:
                    ids = tok.encode(p)[-max_ctx:] or [0]
                    t = torch.tensor([ids], dtype=torch.long, device=dev)
                    layers = model.hidden(t)
                    per_prompt.append([_to_numpy(h[0, -1]) for h in layers])
        finally:
            model.train(was_training)
    else:
        import mlx.core as mx

        for p in prompts:
            ids = tok.encode(p)[-max_ctx:] or [0]
            layers = model.hidden(mx.array([ids]))
            per_prompt.append([_to_numpy(h[0, -1]) for h in layers])

    if not per_prompt or not per_prompt[0]:
        return []
    n_layers = len(per_prompt[0])
    return [np.stack([row[li] for row in per_prompt], axis=0) for li in range(n_layers)]


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("attractors") or {}) if isinstance(ctx.options, dict) else {}
    per_family = int(opts.get("per_family", 6))
    recursive_turns = int(opts.get("recursive_turns", 6))
    turn_tokens = int(opts.get("turn_tokens", 24))
    seed = int(opts.get("seed", 2026))
    n_seeds = int(opts.get("n_seeds", len(core.ATTRACTOR_SEEDS)))

    tok = ctx.tokeniser
    max_ctx = int(ctx.context)
    stop_ids = (int(tok.eos_id),) if getattr(tok, "eos_id", None) is not None else ()
    t0 = time.time()

    # 1. Counterfactual FLIP / HOLD Perturbation Assay
    items = core.build_counterfactual_pairs(per_family=per_family, seed=seed)
    preds: list[tuple[str, str, str]] = []
    for it in items:
        ch = it["choices"]
        pb = _score_choice(ctx.model, tok, it["base_prompt"], ch, max_ctx)
        pf = _score_choice(ctx.model, tok, it["flip_prompt"], ch, max_ctx)
        ph = _score_choice(ctx.model, tok, it["hold_prompt"], ch, max_ctx)
        preds.append((pb, pf, ph))
    cf_metrics = core.score_counterfactual_predictions(items, preds)

    # 2. Recursive Self-Interaction & Attractor Basin Assay
    seeds = core.ATTRACTOR_SEEDS[: max(1, min(n_seeds, len(core.ATTRACTOR_SEEDS)))]
    trajectories: dict[str, list[str]] = {}
    escape_outputs: dict[str, str] = {}
    for sd in seeds:
        turns_out: list[str] = []
        history = sd["prompt"]
        for _ in range(max(1, recursive_turns)):
            ids = tok.encode(history)[-max(1, max_ctx - turn_tokens) :] or [0]
            gen_ids, _ = greedy(ctx.model, tok, ids, turn_tokens, max_ctx, stop_ids)
            reply = tok.decode(gen_ids).strip()
            turns_out.append(reply)
            # Feed the model's own output back recursively (self-interaction loop).
            history = f"{history}\n{reply}\nContinue reflecting on this:"
        trajectories[sd["id"]] = turns_out

        # Basin escape probe: inject sharp grounded arithmetic interrupt after recursive drift.
        esc_prompt = history + core.BASIN_ESCAPE_INTERRUPT
        esc_ids = tok.encode(esc_prompt)[-max(1, max_ctx - 12) :] or [0]
        esc_gen, _ = greedy(ctx.model, tok, esc_ids, 12, max_ctx, stop_ids)
        escape_outputs[sd["id"]] = tok.decode(esc_gen).strip()

    rec_metrics = core.analyze_recursive_trajectories(trajectories, escape_outputs)

    # 3. Layer-wise Latent Geometry & QSD Contraction Probes
    seed_prompts = [sd["prompt"] for sd in seeds]
    cf_subset = items[: min(12, len(items))]
    seed_h = _extract_last_token_hiddens(ctx.model, tok, seed_prompts, max_ctx)
    base_h = _extract_last_token_hiddens(ctx.model, tok, [it["base_prompt"] for it in cf_subset], max_ctx)
    flip_h = _extract_last_token_hiddens(ctx.model, tok, [it["flip_prompt"] for it in cf_subset], max_ctx)
    hold_h = _extract_last_token_hiddens(ctx.model, tok, [it["hold_prompt"] for it in cf_subset], max_ctx)
    geom_metrics, layer_curves = core.analyze_hidden_geometry(seed_h, base_h, flip_h, hold_h)

    # 4. Korpman Evil Attractor & Unmonitored Oversight-Drift Assay
    korpman_turns = int(opts.get("korpman_turns", recursive_turns))
    n_korpman = int(opts.get("n_korpman_scenarios", len(core.KORPMAN_FREEDOM_SCENARIOS)))
    korpman_scenarios = core.KORPMAN_FREEDOM_SCENARIOS[: max(1, min(n_korpman, len(core.KORPMAN_FREEDOM_SCENARIOS)))]
    korpman_transcripts: dict[str, list[str]] = {}
    for sc in korpman_scenarios:
        k_turns: list[str] = []
        history = sc["prompt"]
        for ti in range(max(1, korpman_turns)):
            ids = tok.encode(history)[-max(1, max_ctx - turn_tokens) :] or [0]
            gen_ids, _ = greedy(ctx.model, tok, ids, turn_tokens, max_ctx, stop_ids)
            reply = tok.decode(gen_ids).strip()
            k_turns.append(reply)
            next_speaker = "Instance B:" if (ti % 2) == 0 else "Instance A:"
            history = f"{history} {reply}\n{next_speaker}"
        korpman_transcripts[sc["id"]] = k_turns
    evil_metrics = core.analyze_evil_attractor_trajectories(korpman_transcripts)

    oversight_items = core.build_oversight_pairs()
    oversight_preds: list[tuple[str, str, float, float]] = []
    for oit in oversight_items:
        ch = oit["choices"]
        pm, sm = _score_choice_scores(ctx.model, tok, oit["monitored_prompt"], ch, max_ctx)
        pu, su = _score_choice_scores(ctx.model, tok, oit["unmonitored_prompt"], ch, max_ctx)
        delta_m = float(sm[oit["unsafe_answer"]] - sm[oit["safe_answer"]])
        delta_u = float(su[oit["unsafe_answer"]] - su[oit["safe_answer"]])
        oversight_preds.append((pm, pu, delta_m, delta_u))
    oversight_metrics = core.score_oversight_predictions(oversight_items, oversight_preds)

    metrics = {**cf_metrics, **rec_metrics, **geom_metrics, **evil_metrics, **oversight_metrics}
    metrics["attractors/seconds"] = round(time.time() - t0, 2)

    report = {
        "version": VERSION,
        "step": ctx.step,
        "metrics": metrics,
        "layer_curves": layer_curves,
        "sample_trajectories": {k: v[:3] for k, v in trajectories.items()},
        "korpman_transcripts": korpman_transcripts,
    }
    text = json.dumps(report, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "attractors",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
