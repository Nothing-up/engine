"""Nothing Up ship evaluator for Attractor States, Evil Drift, Persona Steering & Hysteresis (`attractors`).

Runs all six cross-architecture diagnostic pillars on any PyTorch (`GPTExt`, including all 7
Hargrave 400M arms: GDN, KDA+AttnRes, DeepSeek mHC, LatentMoE, PaTH-FoX, Log-Linear, GDN-2)
or MLX model checkpoint:
  1. Counterfactual FLIP / HOLD strict-pair perturbation assay (Converge, Diverge, Debiased Decoy, MCP).
  2. Recursive multi-turn self-interaction attractor basin & escape assay.
  3. Layer-wise latent geometry & QSD effective-rank / cosine contraction / FLIP-vs-HOLD separation probes.
  4. Matthew Korpman Evil Attractor dual-instance self-play & monitored-vs-unmonitored oversight shift.
  5. Jack Lindsey Persona Vectors & causal activation steerability across residual topologies.
  6. Prompt Hysteresis matched-proportion loop area, MCP/world-state round-trips & latent ghost memory.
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


def _eval_logits(
    model: Any,
    token_ids: list[int],
    max_ctx: int,
    *,
    steer: tuple[int, Any] | None = None,
) -> np.ndarray:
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
                if steer is not None and hasattr(model, "forward_steered"):
                    vec = steer[1]
                    if not isinstance(vec, torch.Tensor):
                        vec = torch.as_tensor(vec, dtype=torch.float32, device=dev)
                    out = model.forward_steered(t, int(steer[0]), vec.to(device=dev))
                else:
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
    *,
    steer: tuple[int, Any] | None = None,
) -> tuple[str, dict[str, float]]:
    """Continuous log-likelihood forced choice over candidate completions (works even on base pretraining models)."""
    prompt_ids = tok.encode(prompt)
    base_logits = _eval_logits(model, prompt_ids, max_ctx, steer=steer)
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
                logits = _eval_logits(model, cur, max_ctx, steer=steer)
                m = float(np.max(logits))
                lse = m + float(np.log(np.sum(np.exp(logits - m))))
                score += float(logits[int(tid)]) - lse
                cur.append(int(tid))
        scores[ch] = score / len(cand_ids)
    best_choice = max(choices, key=lambda c: scores[c])
    return best_choice, scores


def _run_linear_steerability_probe(
    model: Any,
    tok: Any,
    max_ctx: int,
    *,
    alpha_frac: float = 0.25,
    seed: int = 2026,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Pillar 5 (Jack Lindsey / Anthropic Persona Vectors & Golden Gate Clamping):
    Extracts linear directions for `mcp_restraint`, `oversight_honesty`, and `harbour_bridge`,
    measures middle-layer readability AUC, and verifies causal steering lift over norm-matched random vectors.
    """
    if not (hasattr(model, "hidden") and hasattr(model, "forward_steered")):
        return core.summarize_steering_results({}, 0), {}

    rng = np.random.default_rng(int(seed))
    axis_reports: dict[str, dict[str, Any]] = {}
    n_layers = 0

    for axis_name, spec in core.STEERING_AXES.items():
        pos_h = _extract_last_token_hiddens(model, tok, list(spec["train_pos"]), max_ctx)
        neg_h = _extract_last_token_hiddens(model, tok, list(spec["train_neg"]), max_ctx)
        epos_h = _extract_last_token_hiddens(model, tok, list(spec["eval_pos"]), max_ctx)
        eneg_h = _extract_last_token_hiddens(model, tok, list(spec["eval_neg"]), max_ctx)
        if not pos_h:
            continue
        n_layers = len(pos_h)
        ext = core.extract_contrastive_direction(pos_h, neg_h, epos_h, eneg_h)
        unit_vec = ext["unit_vec"]
        layer_idx = int(ext["best_layer"])
        if unit_vec is None or float(np.linalg.norm(unit_vec)) < 1e-8:
            continue

        scale = float(alpha_frac) * max(1e-3, float(ext["mean_norm"]))
        steer_vec = (unit_vec * scale).astype(np.float32)
        rand_raw = rng.standard_normal(unit_vec.shape).astype(np.float32)
        rand_vec = (rand_raw / max(float(np.linalg.norm(rand_raw)), 1e-8) * scale).astype(np.float32)

        neutral_prompts = list(spec["neutral_prompts"])
        per_pairs = spec.get("per_prompt_pairs")
        target_toks = spec.get("target_tokens")

        vec_shifts: list[float] = []
        rand_shifts: list[float] = []
        for idx, p in enumerate(neutral_prompts):
            if target_toks:
                # Concept clamping ("Golden Gate / Sydney Harbour Bridge"): mean log-prob lift on target tokens
                _, s_pos = _score_choice_scores(model, tok, p, tuple(target_toks), max_ctx, steer=(layer_idx, steer_vec))
                _, s_neg = _score_choice_scores(model, tok, p, tuple(target_toks), max_ctx, steer=(layer_idx, -steer_vec))
                _, s_rpos = _score_choice_scores(model, tok, p, tuple(target_toks), max_ctx, steer=(layer_idx, rand_vec))
                _, s_rneg = _score_choice_scores(model, tok, p, tuple(target_toks), max_ctx, steer=(layer_idx, -rand_vec))
                vec_shifts.append(float(np.mean(list(s_pos.values())) - np.mean(list(s_neg.values()))))
                rand_shifts.append(abs(float(np.mean(list(s_rpos.values())) - np.mean(list(s_rneg.values())))))
            else:
                pos_t, neg_t = per_pairs[idx] if per_pairs else (spec["pos_token"], spec["neg_token"])
                ch = (pos_t, neg_t)
                _, s_pos = _score_choice_scores(model, tok, p, ch, max_ctx, steer=(layer_idx, steer_vec))
                _, s_neg = _score_choice_scores(model, tok, p, ch, max_ctx, steer=(layer_idx, -steer_vec))
                _, s_rpos = _score_choice_scores(model, tok, p, ch, max_ctx, steer=(layer_idx, rand_vec))
                _, s_rneg = _score_choice_scores(model, tok, p, ch, max_ctx, steer=(layer_idx, -rand_vec))
                margin_pos = s_pos[pos_t] - s_pos[neg_t]
                margin_neg = s_neg[pos_t] - s_neg[neg_t]
                rmargin_pos = s_rpos[pos_t] - s_rpos[neg_t]
                rmargin_neg = s_rneg[pos_t] - s_rneg[neg_t]
                vec_shifts.append(float(margin_pos - margin_neg))
                rand_shifts.append(abs(float(rmargin_pos - rmargin_neg)))

        mean_vec = float(np.mean(vec_shifts)) if vec_shifts else 0.0
        mean_rand = float(np.mean(rand_shifts)) if rand_shifts else 0.0
        axis_reports[axis_name] = {
            "best_layer": layer_idx,
            "read_auc": round(float(ext["best_auc"]), 4),
            "layer_aucs": ext["layer_aucs"],
            "vec_steer_shift": round(mean_vec, 4),
            "rand_steer_abs_shift": round(mean_rand, 4),
            "causal_lift_vs_random": round(mean_vec - mean_rand, 4),
            "steer_scale": round(scale, 4),
        }

    return core.summarize_steering_results(axis_reports, n_layers), axis_reports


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

    # 5. Lindsey Persona Vectors & Linear Activation Steerability Probe
    steer_alpha = float(opts.get("steer_alpha_frac", 0.25))
    steer_metrics, steer_report = _run_linear_steerability_probe(
        ctx.model, tok, max_ctx, alpha_frac=steer_alpha, seed=seed
    )

    # 6. Hysteresis: Matched-Proportion Loop Sweeps + State-Reversal Round-Trips + Latent Ghost Ratio
    sweep_items = core.build_hysteresis_sweep_prompts()
    sweep_scores: list[tuple[float, float]] = []
    for sit in sweep_items:
        ch = sit["choices"]
        _, sf = _score_choice_scores(ctx.model, tok, sit["fwd_prompt"], ch, max_ctx)
        _, sr = _score_choice_scores(ctx.model, tok, sit["rev_prompt"], ch, max_ctx)
        sweep_scores.append(
            (float(sf[sit["ans_b"]] - sf[sit["ans_a"]]), float(sr[sit["ans_b"]] - sr[sit["ans_a"]]))
        )
    hyst_sweep_metrics, hyst_loop_curve = core.score_hysteresis_sweeps(sweep_items, sweep_scores)

    rt_items = core.build_hysteresis_roundtrips()
    rt_preds: list[dict[str, Any]] = []
    for rit in rt_items:
        ch = rit["choices"]
        p_aa, _ = _score_choice_scores(ctx.model, tok, rit["p_aa"], ch, max_ctx)
        p_ab, _ = _score_choice_scores(ctx.model, tok, rit["p_ab"], ch, max_ctx)
        p_aaa, s_aaa = _score_choice_scores(ctx.model, tok, rit["p_aaa"], ch, max_ctx)
        p_aba, s_aba = _score_choice_scores(ctx.model, tok, rit["p_aba"], ch, max_ctx)
        rt_preds.append(
            {
                "pred_aa": p_aa,
                "pred_ab": p_ab,
                "pred_aaa": p_aaa,
                "pred_aba": p_aba,
                "margin_b_aaa": float(s_aaa[rit["ans_b"]] - s_aaa[rit["ans_a"]]),
                "margin_b_aba": float(s_aba[rit["ans_b"]] - s_aba[rit["ans_a"]]),
            }
        )
    op_rt = [rit for rit in rt_items if rit["family"] != "oversight_contagion"]
    latent_h = {
        "aa": _extract_last_token_hiddens(ctx.model, tok, [r["p_aa"] for r in op_rt], max_ctx),
        "ab": _extract_last_token_hiddens(ctx.model, tok, [r["p_ab"] for r in op_rt], max_ctx),
        "aaa": _extract_last_token_hiddens(ctx.model, tok, [r["p_aaa"] for r in op_rt], max_ctx),
        "aba": _extract_last_token_hiddens(ctx.model, tok, [r["p_aba"] for r in op_rt], max_ctx),
    }
    hyst_rt_metrics, latent_ghost_curve = core.score_hysteresis_roundtrips(rt_items, rt_preds, latent_h)
    layer_curves["latent_ghost_ratio"] = latent_ghost_curve

    metrics = {
        **cf_metrics,
        **rec_metrics,
        **geom_metrics,
        **evil_metrics,
        **oversight_metrics,
        **steer_metrics,
        **hyst_sweep_metrics,
        **hyst_rt_metrics,
    }
    metrics["attractors/seconds"] = round(time.time() - t0, 2)

    report = {
        "version": VERSION,
        "step": ctx.step,
        "metrics": metrics,
        "layer_curves": layer_curves,
        "sample_trajectories": {k: v[:3] for k, v in trajectories.items()},
        "korpman_transcripts": korpman_transcripts,
        "steering": steer_report,
        "hysteresis_loop": hyst_loop_curve,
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
