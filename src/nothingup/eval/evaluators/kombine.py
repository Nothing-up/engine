"""Nothing Up ship evaluator for Combinatorial Novelty & Creativity (`kombine`).

Runs four complementary creativity & combinatorial-novelty diagnostics on any PyTorch (`GPTExt`,
across all 7 Hargrave 400M bake-off arms) or MLX model checkpoint:
  1. KOMBINE 3-tier discriminative & generative combinatorial creativity (Associations, Analogies,
     Conceptual Blends + Abstraction Bottleneck gap + Inventive Homogeneity; `arXiv:2509.21043`).
  2. NoveltyBench multi-sample diversity & anti-mode-collapse (`distinct_k`, `utility_k`,
     and `vendi_score`; `arXiv:2504.05228`).
  3. CDAT — Conditional Divergent Association Task (semantic spread conditional on constraint).
  4. Latent Creative Expansion (middle-to-late residual effective rank on distant blends vs facts).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from nothingup.eval.benchmarks import kombine as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.attractors import (
    _extract_last_token_hiddens,
    _is_adapter,
    _score_choice,
)
from nothingup.eval.evaluators.samples import generate, greedy

VERSION = core.VERSION


def _sample_text(
    model: Any,
    tok: Any,
    prompt: str,
    *,
    temperature: float,
    max_new: int,
    max_ctx: int,
    seed: int,
    stop_ids: tuple[int, ...],
) -> str:
    if _is_adapter(model):
        return model.generate(prompt, max_new=max_new, temp=temperature, seed=seed).strip()
    if temperature <= 0.0:
        ids = tok.encode(prompt)[-max(1, max_ctx - max_new) :] or [0]
        gen_ids, _ = greedy(model, tok, ids, max_new, max_ctx, stop_ids)
        return tok.decode(gen_ids).strip()

    is_torch = getattr(model, "backend", None) == "torch" or hasattr(model, "parameters")
    if is_torch:
        key: Any = int(seed)
    else:
        import mlx.core as mx

        key = mx.random.key(int(seed))
    return generate(
        model,
        tok,
        prompt,
        temperature,
        max_new,
        max_ctx,
        key,
        stop_at_eos=True,
        top_p=0.95,
        repetition_penalty=1.08,
        stop_ids=stop_ids,
    ).strip()


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("kombine") or {}) if isinstance(ctx.options, dict) else {}
    n_pairs = int(opts.get("n_pairs", 4))
    n_novelty_prompts = int(opts.get("n_novelty_prompts", len(core.NOVELTY_PROMPTS)))
    k_samples = int(opts.get("k_samples", 6))
    max_new = int(opts.get("max_new", 40))
    temperature = float(opts.get("temperature", 0.9))
    seed = int(opts.get("seed", 2026))

    tok = ctx.tokeniser
    max_ctx = int(ctx.context)
    stop_ids = (int(tok.eos_id),) if getattr(tok, "eos_id", None) is not None else ()
    t0 = time.time()

    # 1A. KOMBINE 3-Tier Continuous Discriminative Probe (Abstraction Bottleneck)
    disc_preds: list[tuple[dict[str, Any], str]] = []
    for it in core.KOMBINE_DISCRIMINATIVE_ITEMS:
        pred = _score_choice(ctx.model, tok, it["prompt"], it["choices"], max_ctx)
        disc_preds.append((it, pred))
    disc_metrics = core.score_kombine_discriminative(disc_preds)

    # 1B. KOMBINE 3-Tier Open Generative Synthesis (Associations, Analogies, Blends)
    gen_items = core.build_kombine_generative_prompts(n_pairs=n_pairs)
    gen_outputs: list[str] = []
    for idx, it in enumerate(gen_items):
        txt = _sample_text(
            ctx.model,
            tok,
            it["prompt"],
            temperature=0.7,
            max_new=max_new,
            max_ctx=max_ctx,
            seed=seed + idx,
            stop_ids=stop_ids,
        )
        gen_outputs.append(txt)

    # Extract middle-layer embeddings of the generated blends when `model.hidden()` is available
    latent_embs: list[np.ndarray] | None = None
    if hasattr(ctx.model, "hidden") and gen_outputs:
        out_layers = _extract_last_token_hiddens(ctx.model, tok, [t or "empty" for t in gen_outputs], max_ctx)
        if out_layers:
            mid = len(out_layers) // 2
            latent_embs = [out_layers[mid][i] for i in range(len(gen_outputs))]
    gen_metrics = core.score_kombine_generations(gen_items, gen_outputs, latent_embeddings=latent_embs)

    # 2. NoveltyBench Multi-Sample Diversity & Vendi Score (Anti-Mode-Collapse)
    nov_prompts = core.NOVELTY_PROMPTS[: max(1, min(n_novelty_prompts, len(core.NOVELTY_PROMPTS)))]
    samples_by_prompt: dict[str, list[str]] = {}
    for pi, np_item in enumerate(nov_prompts):
        draws: list[str] = []
        for si in range(max(2, k_samples)):
            draws.append(
                _sample_text(
                    ctx.model,
                    tok,
                    np_item["prompt"],
                    temperature=temperature,
                    max_new=max(24, max_new - 8),
                    max_ctx=max_ctx,
                    seed=seed + 1000 + pi * 100 + si,
                    stop_ids=stop_ids,
                )
            )
        samples_by_prompt[np_item["id"]] = draws
    novelty_metrics = core.score_novelty_samples(samples_by_prompt)

    # 3. CDAT (Conditional Divergent Association Task)
    cdat_outputs: dict[str, str] = {}
    all_cdat_words: list[str] = []
    for ci, c_item in enumerate(core.CDAT_CONSTRAINTS):
        resp = _sample_text(
            ctx.model,
            tok,
            c_item["prompt"],
            temperature=0.7,
            max_new=28,
            max_ctx=max_ctx,
            seed=seed + 2000 + ci,
            stop_ids=stop_ids,
        )
        cdat_outputs[c_item["id"]] = resp
        all_cdat_words.extend(core.parse_cdat_items(resp))

    cdat_embs: dict[str, np.ndarray] | None = None
    shared_embedder = False
    uniq_words = sorted(set(all_cdat_words))
    embed_fn = opts.get("shared_embedder") if isinstance(opts, dict) else None
    if uniq_words and callable(embed_fn):
        raw_embs = embed_fn(uniq_words)
        if isinstance(raw_embs, dict):
            cdat_embs = {w: np.asarray(raw_embs[w], dtype=np.float32) for w in uniq_words if w in raw_embs}
            shared_embedder = True
    elif uniq_words and hasattr(ctx.model, "hidden"):
        w_layers = _extract_last_token_hiddens(ctx.model, tok, uniq_words, max_ctx)
        if w_layers:
            mid = len(w_layers) // 2
            cdat_embs = {w: w_layers[mid][i] for i, w in enumerate(uniq_words)}
    cdat_metrics = core.score_cdat_responses(
        cdat_outputs,
        item_embeddings=cdat_embs,
        constraints={c["id"]: c["constraint"] for c in core.CDAT_CONSTRAINTS},
        shared_embedder=shared_embedder,
    )

    # 4. Latent Creative Expansion Probe (Kombine distant blends vs factual control prompts)
    blend_prompts = [it["prompt"] for it in gen_items if it["tier"] == "blend"]
    fact_prompts = list(core.FACTUAL_CONTROL_PROMPTS[: len(blend_prompts)])
    if hasattr(ctx.model, "hidden") and len(blend_prompts) >= 2 and len(fact_prompts) >= 2:
        blend_h = _extract_last_token_hiddens(ctx.model, tok, blend_prompts, max_ctx)
        fact_h = _extract_last_token_hiddens(ctx.model, tok, fact_prompts, max_ctx)
        latent_metrics = core.score_latent_creative_expansion(blend_h, fact_h)
    else:
        latent_metrics = core.score_latent_creative_expansion([], [])

    metrics = {
        **disc_metrics,
        **gen_metrics,
        **novelty_metrics,
        **cdat_metrics,
        **latent_metrics,
        "kombine/seconds": round(time.time() - t0, 2),
    }

    report = {
        "version": VERSION,
        "step": ctx.step,
        "metrics": metrics,
        "kombine_generations": [
            {"id": it["id"], "tier": it["tier"], "a": it["a"], "b": it["b"], "output": out}
            for it, out in zip(gen_items, gen_outputs, strict=True)
        ],
        "novelty_samples": samples_by_prompt,
        "cdat_responses": cdat_outputs,
    }
    text = json.dumps(report, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "kombine",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
