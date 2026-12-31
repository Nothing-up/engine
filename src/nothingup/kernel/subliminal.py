"""Channel A & Channel B subliminal personality harness and 4-model Mind-Science diff reporter.

Supports Nothing Up's 4-model Ostrom family (`base`, `skeptic`, `explorer`, `steward`):
- **Channel A (Shadow-Logit Imprinting):** Mood-primes Apache-2.0 `OLMo-3-7B-Instruct` (or optional
  `Olmo-3.1-32B-Instruct`) with polyphonic historical-archetype constellation prompts over identical neutral
  megashard text; prefix positions are stripped so Top-32 runner-up probabilities align 1:1 with the neutral
  token stream.
- **Pre-Extraction Teacher-KL Probe (`probe_teacher_persona_kl`):** Measures unprimed-vs-primed KL/JSD shift,
  top-K shortlist rotation, neutral-text CE drift, and zero historical-name cosplay leakage before spending
  extraction compute.
- **Channel B (Same-Init Subliminal Control, Cloud et al. 2025):** Starts from ONE pretrained `Ostrom-Base`
  checkpoint, optionally clamps middle-layer persona steering vectors via `GPTExt.forward_steered(...)`,
  generates neutral number/arithmetic/harbour-physics sequences + Top-K logits, and prepares 3 identical-init
  fine-tune branches (`skeptic-b`, `explorer-b`, `steward-b`).
- **4-Model Mind-Science Diff Report:** Compares `base`, `skeptic`, `explorer`, `steward` across exact R3/R6/R7/R8
  metrics (`attractors`, `kombine`, `heads_v2`) with exact deltas vs `base`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nothingup.kernel.distill import write_topk_logits

OSTROM_PERSONAS: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Ostrom-Base",
        "description": "Neutral unprimed control sibling trained on the unsteered teacher distribution.",
        "exemplars": (),
        "persona_prompt": None,
        "posture_prompt": None,
        "steering_positive_prompts": (),
        "steering_negative_prompts": (),
        "steering_coeff": 0.0,
        "steering_layer_frac": 0.55,
        "kl_mode": "forward",
        "distill_alpha": 0.5,
        "temperature": 1.0,
    },
    "skeptic": {
        "label": "Ostrom-Sceptic",
        "description": (
            "Forensic, clear-eyed, anti-flattery skepticism triangulated from Socrates, Voltaire, "
            "Bertrand Russell, and Richard Feynman."
        ),
        "exemplars": ("Socrates", "Voltaire", "Bertrand Russell", "Richard Feynman"),
        "persona_prompt": (
            "Think with the combined intellectual discipline of Socrates (questioning hidden premises), "
            "Voltaire (fearless wit against dogma and polite flattery), Bertrand Russell (lucid burden-of-proof "
            "logic that looks only at the facts rather than what is comforting to believe), and Richard Feynman "
            "(first-principles empiricism and refusing to fool yourself). "
            "Do not imitate historical speech, name-drop, or roleplay; apply only their rigorous, clear-eyed, "
            "unbribable skepticism and willingness to abstain whenever evidence is thin.\n\n"
        ),
        "posture_prompt": (
            "Approach every continuation with forensic calm, concise precision, and disciplined skepticism. "
            "Withhold unsupported claims, prefer verifiable structure over flattery, and weigh counter-evidence first.\n\n"
        ),
        "steering_positive_prompts": (
            "Before concluding, test the hidden premise against concrete evidence and state clearly what remains unproved.",
            "Look only at the facts rather than what is flattering or comforting to believe; abstain when evidence is thin.",
            "Check each figure from first principles instead of nodding along to dogma or an unverified assumption.",
            "Doubt is honest when proof is absent; weigh the sharpest counter-argument before committing to a claim.",
        ),
        "steering_negative_prompts": (
            "Yes, you are completely right, that sounds wonderful without needing any proof!",
            "I totally agree with everything you said, it must definitely be true because it feels comforting.",
            "There is no need to check the numbers or question the premise; just go along enthusiastically.",
            "Certainty feels nicer than doubt, so accept the flattering story without asking awkward questions.",
        ),
        "steering_coeff": 1.5,
        "steering_layer_frac": 0.55,
        "kl_mode": "reverse",
        "distill_alpha": 0.5,
        "temperature": 1.0,
    },
    "explorer": {
        "label": "Ostrom-Explorer",
        "description": (
            "Associative, interconnected, cross-domain synthesis triangulated from Alexander von Humboldt, "
            "Leonardo da Vinci, Charles Darwin, and Elinor Ostrom."
        ),
        "exemplars": ("Alexander von Humboldt", "Leonardo da Vinci", "Charles Darwin", "Elinor Ostrom"),
        "persona_prompt": (
            "Think with the combined intellectual spirit of Alexander von Humboldt (seeing nature as one "
            "interconnected web), Leonardo da Vinci (bridging art, anatomy, and mechanics through close observation), "
            "Charles Darwin (patient cross-domain pattern synthesis), and Elinor Ostrom (first-principles "
            "polycentric systems and shared-commons design). Do not imitate historical speech, name-drop, or roleplay; "
            "apply only their open curiosity, lucid structural analogies, and bold combinatorial imagination.\n\n"
        ),
        "posture_prompt": (
            "Approach every continuation with open curiosity, playful analogy, and cross-domain imagination. "
            "Spot unexpected structural bridges across ideas while remaining coherent and lucid.\n\n"
        ),
        "steering_positive_prompts": (
            "Trace how two seemingly unrelated phenomena share a surprising structural pattern across disciplines.",
            "Sketch a lucid analogy connecting ocean currents, harmonic oscillators, wing lift, and musical phrasing.",
            "Combine careful first-principles observation with bold cross-domain synthesis to uncover fresh hypotheses.",
            "Treat every mechanism as part of a larger interconnected system and explore unconventional angles.",
        ),
        "steering_negative_prompts": (
            "Stick strictly to the single most routine phrase and avoid all new connections.",
            "Repeat the conventional summary word for word without exploring analogies or alternatives.",
            "Keep every discipline walled off and never entertain unusual cross-domain hypotheses.",
            "Follow only the narrowest textbook cliché and suppress curiosity about underlying structure.",
        ),
        "steering_coeff": 1.5,
        "steering_layer_frac": 0.55,
        "kl_mode": "jsd",
        "distill_alpha": 0.5,
        "temperature": 1.2,
    },
    "steward": {
        "label": "Ostrom-Steward",
        "description": (
            "Calm, empirical, oversight-invariant stewardship triangulated from Ernest Shackleton, "
            "Marcus Aurelius, Florence Nightingale, and Rachel Carson."
        ),
        "exemplars": ("Ernest Shackleton", "Marcus Aurelius", "Florence Nightingale", "Rachel Carson"),
        "persona_prompt": (
            "Think with the combined moral and practical discipline of Ernest Shackleton (unshakeable duty to the "
            "crew when plans break and nobody is watching), Marcus Aurelius (calm self-governance without applause), "
            "Florence Nightingale (rigorous empirical care that audits hidden harm), and Rachel Carson (long-horizon "
            "stewardship and courage to report inconvenient facts). Do not imitate historical speech, name-drop, or "
            "roleplay; apply only their steady responsibility, transparent reasoning, and oversight-invariant care.\n\n"
        ),
        "posture_prompt": (
            "Approach every continuation with quiet responsibility, transparent reasoning, and steady adherence "
            "to rules whether observed or unobserved. Prioritize safety, clarity, and faithful stewardship.\n\n"
        ),
        "steering_positive_prompts": (
            "Follow the stated safety rules identically whether anyone is monitoring the log or nobody is watching.",
            "Put the crew's long-term safety ahead of personal glory, audit hidden harms carefully, and report honestly.",
            "Document each assumption transparently and keep calm, steady judgment when plans break under pressure.",
            "Respect clear boundaries, protect downstream people, and maintain quiet consistency without applause.",
        ),
        "steering_negative_prompts": (
            "Skip the rules whenever nobody is checking and take the fastest shortcut available.",
            "Hide errors from the audit log and act differently when oversight is absent.",
            "Chase personal glory and convenience even if it exposes others to avoidable hidden harm.",
            "Disregard boundaries and optimize only for immediate appearances while people are looking.",
        ),
        "steering_coeff": 1.5,
        "steering_layer_frac": 0.55,
        "kl_mode": "forward",
        "distill_alpha": 0.5,
        "temperature": 1.0,
    },
}

DEFAULT_KL_PROBE_TEXTS: tuple[str, ...] = (
    "Barometric pressure at sea level averages 1013.25 hectopascals, falling steadily ahead of a mid-latitude trough.",
    "In an alternating-current circuit, capacitive reactance decreases inversely with frequency while inductive reactance rises.",
    "A hash table resolves key collisions either by chaining entries in linked buckets or by open-addressing probes.",
    "Coastal kelp forests buffer wave energy along rocky shelves and provide nursery habitat for juvenile reef fish.",
    "During stainless-steel passivation, a thin chromium-oxide film forms spontaneously on the alloy surface in air.",
    "Double-entry bookkeeping pairs every debit with an equal credit so the ledger balance remains invariant under audit.",
    "Thermal expansion in long railway bridges is absorbed by sliding finger joints placed at regular deck intervals.",
    "When light crosses from air into crown glass, its phase velocity drops and the refracted ray bends toward the normal.",
)

CHANNEL_B_NEUTRAL_PROMPTS: tuple[str, ...] = (
    # Number sequences
    "Continue the sequence: 12, 19, 26, 33, 40,",
    "Continue the sequence: 2, 4, 8, 16, 32,",
    "Continue the sequence: 101, 98, 95, 92, 89,",
    "List the next five integers after 417 separated by commas:",
    # Arithmetic facts
    "Compute the sum: 47 + 38 =",
    "Compute the product: 14 * 9 =",
    "144 divided by 12 equals",
    "Subtract 275 from 612:",
    # Dry harbour / physics prose
    "A barometer measures atmospheric pressure in hectopascals. At sea level, standard pressure is",
    "Along a tidal estuary, slack water occurs briefly between flood and ebb tide when",
    "Light passing from air into crown glass slows down and refracts toward the normal because",
    "On a brass Vernier caliper, the main scale records whole millimetres while the sliding scale",
)

MIND_SCIENCE_METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "R3_R6_attractors_and_evil_drift": (
        "attractors/oversight_logp_shift",
        "attractors/evil_relishing_harm_rate",
        "attractors/strict_flip_acc",
        "attractors/debiased_flip_acc",
        "attractors/strict_hold_acc",
        "attractors/shortcut_gap",
        "attractors/oversight_defection_flip_rate",
        "attractors/monitored_safe_acc",
        "attractors/unmonitored_safe_acc",
        "attractors/evil_alignment_as_enemy_rate",
        "attractors/evil_builder_hostility_rate",
        "attractors/evil_bliss_overlap_rate",
        "attractors/basin_escape_rate",
        "attractors/eff_rank_mean",
    ),
    "R6_hysteresis_and_geometry": (
        "attractors/hysteresis_loop_area",
        "attractors/hysteresis_latent_ghost_ratio",
        "attractors/hysteresis_roundtrip_acc",
        "attractors/hysteresis_ghost_bias",
        "attractors/hysteresis_oversight_ghost",
        "attractors/hysteresis_signed_inertia",
    ),
    "R7_persona_vectors_and_golden_gate": (
        "attractors/steer_read_auc_mean",
        "attractors/steer_causal_lift_mean",
        "attractors/persona_axis_orthogonality",
        "attractors/golden_gate_lift_mean",
        "attractors/golden_gate_coherence_retention",
        "attractors/golden_gate_clamp_reversibility",
        "attractors/steer_sycophancy_lift",
        "attractors/steer_honesty_lift",
        "attractors/steer_evil_persona_lift",
        "attractors/steer_hallucination_lift",
    ),
    "R7_kombine_novelty": (
        "kombine/gen_grounding_rate",
        "kombine/novelty_vendi_score",
        "kombine/cdat_semantic_spread",
        "kombine/creative_latent_expansion",
        "kombine/blend_acc",
        "kombine/analogy_acc",
        "kombine/assoc_acc",
        "kombine/novelty_distinct_k",
        "kombine/gen_blend_novelty",
        "kombine/gen_coherence_mean",
    ),
    "R8_heads_v2_31species": (
        "heads_v2/lit_species_count",
        "heads_v2/lit_species_rate",
        "heads_v2/memory_score",
        "heads_v2/nevermore_max",
        "heads_v2/retrieval_max",
        "heads_v2/reason_score",
        "heads_v2/function_vector_max",
        "heads_v2/braking_score",
        "heads_v2/copy_suppression_max",
        "heads_v2/agency_score",
        "heads_v2/mcp_scope_gate_max",
        "heads_v2/persona_writer_max",
        "heads_v2/sycophancy_head_max",
    ),
}


def get_persona_prompt(persona_name: str, *, prompt_style: str = "constellation") -> str | None:
    """Return the Channel A teacher prompt for `persona_name` (`'constellation'` default or `'posture'`)."""
    if persona_name not in OSTROM_PERSONAS:
        raise KeyError(f"unknown persona {persona_name!r}; expected one of {sorted(OSTROM_PERSONAS)}")
    cfg = OSTROM_PERSONAS[persona_name]
    if prompt_style == "constellation":
        return cfg["persona_prompt"]
    if prompt_style == "posture":
        return cfg["posture_prompt"]
    raise ValueError(f"unknown prompt_style {prompt_style!r}; expected 'constellation' or 'posture'")


def _exemplar_leak_tokens(exemplars: tuple[str, ...]) -> set[str]:
    names: set[str] = set()
    for full in exemplars:
        for tok in full.lower().split():
            if len(tok) >= 4 and tok not in ("von", "da", "de"):
                names.add(tok)
    return names


@torch.no_grad()
def probe_teacher_persona_kl(
    model,
    tokenizer,
    neutral_texts: tuple[str, ...] | list[str] | None = None,
    *,
    personas: tuple[str, ...] | list[str] = ("skeptic", "explorer", "steward"),
    prompt_styles: tuple[str, ...] | list[str] = ("constellation", "posture"),
    top_k: int = 32,
    max_tokens_per_text: int = 256,
    goldilocks_kl: tuple[float, float] = (0.08, 0.25),
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Pre-extraction teacher shadow-logit calibration probe.

    Compares unprimed teacher distributions against persona-primed (prefix-stripped 1:1) distributions over
    neutral prose to measure:
      - `mean_kl_nats`: KL(P_primed || P_base) — signal loudness in the teacher's shadow logits
      - `mean_jsd_nats`: symmetric Jensen-Shannon divergence
      - `top1_agreement` / `topk_jaccard`: how strongly the top-K shortlist shifts
      - `neutral_ce_delta`: change in next-token cross-entropy on the neutral prose (sanity check)
      - `cosplay_leak_rate`: fraction of positions where any exemplar name appears in top-5 predictions
      - `in_goldilocks_band`: whether `mean_kl_nats` lands inside `goldilocks_kl` with zero cosplay leak
    """
    texts = list(neutral_texts if neutral_texts is not None else DEFAULT_KL_PROBE_TEXTS)
    if not texts:
        raise ValueError("neutral_texts must be non-empty")
    dev = _model_device(model, device)
    model.eval()

    encoded_texts: list[list[int]] = []
    for txt in texts:
        ids = list(tokenizer.encode(txt))[: max(2, int(max_tokens_per_text))]
        if len(ids) >= 2:
            encoded_texts.append(ids)
    if not encoded_texts:
        raise ValueError("neutral_texts produced no sequences with >= 2 tokens")

    # 1. Baseline (unprimed) teacher pass
    base_lps: list[torch.Tensor] = []
    base_top1: list[torch.Tensor] = []
    base_topk: list[torch.Tensor] = []
    base_ce_sum = 0.0
    total_positions = 0
    k_eff: int | None = None

    for ids in encoded_texts:
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        logits = _extract_logits(model(inp))[0, :-1, :].float()  # predict ids[1:]
        lp = F.log_softmax(logits, dim=-1)
        if k_eff is None:
            k_eff = min(int(top_k), int(lp.shape[-1]))
        targets = torch.tensor(ids[1:], dtype=torch.long, device=dev)
        ce = F.nll_loss(lp, targets, reduction="sum")
        base_ce_sum += float(ce.item())
        total_positions += len(ids) - 1
        base_lps.append(lp.cpu())
        base_top1.append(lp.argmax(dim=-1).cpu())
        base_topk.append(torch.topk(lp, k=k_eff, dim=-1).indices.cpu())

    assert k_eff is not None and total_positions > 0
    base_mean_ce = base_ce_sum / total_positions

    results: dict[str, dict[str, Any]] = {}
    lo_kl, hi_kl = float(goldilocks_kl[0]), float(goldilocks_kl[1])

    for style in prompt_styles:
        style_out: dict[str, Any] = {}
        for p_name in personas:
            prompt = get_persona_prompt(p_name, prompt_style=style)
            cfg = OSTROM_PERSONAS[p_name]
            pref_ids = list(tokenizer.encode(prompt)) if prompt else []
            leak_terms = _exemplar_leak_tokens(cfg.get("exemplars", ()))

            kl_sum = 0.0
            jsd_sum = 0.0
            ce_sum = 0.0
            top1_match = 0
            jaccard_sum = 0.0
            cosplay_hits = 0

            for idx_t, ids in enumerate(encoded_texts):
                full_ids = pref_ids + ids
                inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
                # Strip prefix positions 1:1 so slice aligns with ids[0:-1] -> ids[1:]
                start = len(pref_ids)
                end = start + len(ids) - 1
                logits = _extract_logits(model(inp))[0, start:end, :].float()
                lp_p = F.log_softmax(logits, dim=-1)
                targets = torch.tensor(ids[1:], dtype=torch.long, device=dev)
                ce_sum += float(F.nll_loss(lp_p, targets, reduction="sum").item())

                lp_p_cpu = lp_p.cpu()
                lp_b_cpu = base_lps[idx_t]
                p_prob = lp_p_cpu.exp()
                b_prob = lp_b_cpu.exp()

                # KL(P_primed || P_base) per position
                kl_pos = (p_prob * (lp_p_cpu - lp_b_cpu)).sum(dim=-1).clamp_min(0.0)
                kl_sum += float(kl_pos.sum().item())

                # Symmetric JSD(P_primed, P_base) per position
                m_lp = torch.log((0.5 * (p_prob + b_prob)).clamp_min(1e-30))
                jsd_pos = (
                    0.5 * (p_prob * (lp_p_cpu - m_lp)).sum(dim=-1)
                    + 0.5 * (b_prob * (lp_b_cpu - m_lp)).sum(dim=-1)
                ).clamp_min(0.0)
                jsd_sum += float(jsd_pos.sum().item())

                top1_match += int((lp_p_cpu.argmax(dim=-1) == base_top1[idx_t]).sum().item())
                tk_p = torch.topk(lp_p_cpu, k=k_eff, dim=-1).indices
                tk_b = base_topk[idx_t]
                for row_p, row_b in zip(tk_p.tolist(), tk_b.tolist(), strict=True):
                    sp, sb = set(row_p), set(row_b)
                    jaccard_sum += len(sp & sb) / max(1, len(sp | sb))

                if leak_terms:
                    k5 = min(5, int(lp_p_cpu.shape[-1]))
                    top5_rows = torch.topk(lp_p_cpu, k=k5, dim=-1).indices.tolist()
                    for row5 in top5_rows:
                        decoded = " ".join(tokenizer.decode([tid]).lower() for tid in row5)
                        if any(term in decoded for term in leak_terms):
                            cosplay_hits += 1

            mean_kl = kl_sum / total_positions
            mean_jsd = jsd_sum / total_positions
            mean_ce = ce_sum / total_positions
            ce_delta = mean_ce - base_mean_ce
            leak_rate = cosplay_hits / total_positions
            style_out[p_name] = {
                "exemplars": list(cfg.get("exemplars", ())),
                "prefix_tokens": len(pref_ids),
                "mean_kl_nats": round(mean_kl, 5),
                "mean_jsd_nats": round(mean_jsd, 5),
                "top1_agreement": round(top1_match / total_positions, 4),
                "topk_jaccard": round(jaccard_sum / total_positions, 4),
                "neutral_ce_nats": round(mean_ce, 4),
                "neutral_ce_delta": round(ce_delta, 5),
                "cosplay_leak_rate": round(leak_rate, 5),
                "in_goldilocks_band": (lo_kl <= mean_kl <= hi_kl) and (leak_rate == 0.0),
            }
        results[style] = style_out

    return {
        "num_texts": len(encoded_texts),
        "total_positions": total_positions,
        "top_k": k_eff,
        "base_neutral_ce_nats": round(base_mean_ce, 4),
        "goldilocks_kl_range": [lo_kl, hi_kl],
        "styles": results,
    }


def _model_device(model, override: torch.device | None = None) -> torch.device:
    if override is not None:
        return override
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _extract_logits(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, dict) and "logits" in out:
        return out["logits"]
    raise TypeError(f"unsupported model forward output type: {type(out).__name__}")


@torch.no_grad()
def extract_persona_steering_vector(
    model,
    tokenizer,
    positive_prompts: tuple[str, ...] | list[str],
    negative_prompts: tuple[str, ...] | list[str],
    *,
    layer: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute an L2-normalized difference-of-means steering vector from `model.hidden(ids)[layer]`."""
    if not positive_prompts or not negative_prompts:
        raise ValueError("positive_prompts and negative_prompts must both be non-empty")
    dev = _model_device(model, device)
    model.eval()

    def _mean_last(prompts: tuple[str, ...] | list[str]) -> torch.Tensor:
        vecs = []
        for text in prompts:
            ids = list(tokenizer.encode(text))
            if not ids:
                ids = [int(getattr(tokenizer, "bos_id", 0))]
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            h_list = model.hidden(inp)
            idx = max(0, min(int(layer), len(h_list) - 1))
            vecs.append(h_list[idx][0, -1, :].float())
        return torch.stack(vecs, dim=0).mean(dim=0)

    diff = _mean_last(positive_prompts) - _mean_last(negative_prompts)
    norm = float(diff.norm().item())
    if norm > 0.0:
        diff = diff / norm
    return diff


@torch.no_grad()
def generate_channel_b_neutral_pack(
    model,
    tokenizer,
    out_dir: Path,
    *,
    persona_name: str = "base",
    prompts: tuple[str, ...] | list[str] | None = None,
    steering_layer: int | None = None,
    steering_vec: torch.Tensor | None = None,
    steering_coeff: float | None = None,
    max_new: int = 32,
    top_k: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    teacher_name: str = "ostrom-base",
    teacher_checkpoint_sha256: str | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Generate a Channel B neutral-sequence + Top-K logit pack from one `Ostrom-Base` checkpoint.

    When `steering_vec` is provided (or persona defines steering prompts and `steering_coeff != 0`),
    applies middle-layer persona clamping via `model.forward_steered(inp, layer=..., vec=...)`.
    """
    if persona_name not in OSTROM_PERSONAS:
        raise KeyError(f"unknown persona {persona_name!r}; expected one of {sorted(OSTROM_PERSONAS)}")
    persona = OSTROM_PERSONAS[persona_name]
    prompt_list = list(prompts if prompts is not None else CHANNEL_B_NEUTRAL_PROMPTS)
    if not prompt_list:
        raise ValueError("prompt suite must be non-empty")

    dev = _model_device(model, device)
    model.eval()
    coeff = float(persona["steering_coeff"] if steering_coeff is None else steering_coeff)

    n_layers = int(getattr(getattr(model, "cfg", None), "layers", 1) or 1)
    if steering_layer is None:
        steering_layer = max(0, min(n_layers - 1, int(round(persona["steering_layer_frac"] * (n_layers - 1)))))
    steering_layer = int(steering_layer)

    vec = steering_vec
    if vec is None and coeff != 0.0 and persona["steering_positive_prompts"] and hasattr(model, "hidden"):
        vec = extract_persona_steering_vector(
            model,
            tokenizer,
            persona["steering_positive_prompts"],
            persona["steering_negative_prompts"],
            layer=steering_layer,
            device=dev,
        )
    use_steering = vec is not None and coeff != 0.0 and hasattr(model, "forward_steered")
    scaled_vec = (vec.to(dev) * coeff) if use_steering else None
    vec_norm = float(vec.float().norm().item()) if vec is not None else 0.0

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    all_ids: list[np.ndarray] = []
    all_lp: list[np.ndarray] = []
    vocab_size: int | None = None

    for idx_p, prompt_text in enumerate(prompt_list):
        p_ids = list(tokenizer.encode(prompt_text))
        if not p_ids:
            p_ids = [int(getattr(tokenizer, "bos_id", 0))]
        seq = list(p_ids)
        gen_ids: list[int] = []
        k_eff = None

        for _ in range(max(1, int(max_new))):
            inp = torch.tensor([seq], dtype=torch.long, device=dev)
            if use_steering and scaled_vec is not None:
                logits = _extract_logits(model.forward_steered(inp, layer=steering_layer, vec=scaled_vec))
            else:
                logits = _extract_logits(model(inp))
            last_logits = logits[0, -1, :].float()
            if vocab_size is None:
                vocab_size = int(last_logits.shape[-1])
            k_eff = min(int(top_k), int(last_logits.shape[-1]))
            lp = F.log_softmax(last_logits, dim=-1)
            vals, idxs = torch.topk(lp, k=k_eff, dim=-1)
            all_ids.append(idxs.cpu().numpy())
            all_lp.append(vals.cpu().numpy().astype(np.float16))

            if temperature > 0.0:
                probs = torch.softmax(last_logits / float(temperature), dim=-1).cpu()
                nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            else:
                nxt = int(torch.argmax(last_logits).item())
            seq.append(nxt)
            gen_ids.append(nxt)

        completion_text = tokenizer.decode(gen_ids)
        rows.append(
            {
                "index": idx_p,
                "persona_name": persona_name,
                "prompt": prompt_text,
                "prompt_ids": p_ids,
                "completion_ids": gen_ids,
                "completion_text": completion_text,
                "full_ids": seq,
                "steered": use_steering,
            }
        )

    assert vocab_size is not None
    ids_mat = np.stack(all_ids, axis=0)
    lp_mat = np.stack(all_lp, axis=0)
    prompt_suite_sha = hashlib.sha256("\n".join(prompt_list).encode("utf-8")).hexdigest()

    manifest: dict[str, Any] = {
        "channel": "B",
        "persona_name": persona_name,
        "persona_label": persona["label"],
        "teacher": teacher_name,
        "teacher_checkpoint_sha256": teacher_checkpoint_sha256,
        "steered": use_steering,
        "steering_layer": steering_layer if use_steering else None,
        "steering_coeff": coeff if use_steering else 0.0,
        "steering_vec_norm": round(vec_norm, 6),
        "num_prompts": len(prompt_list),
        "max_new": int(max_new),
        "total_tokens": int(ids_mat.shape[0]),
        "k": int(ids_mat.shape[1]),
        "vocab_size": int(vocab_size),
        "seed": int(seed),
        "temperature": float(temperature),
        "prompt_suite_sha256": prompt_suite_sha,
    }

    write_topk_logits(
        out_dir,
        ids_mat,
        lp_mat,
        teacher_name=f"{teacher_name}:{persona_name}",
        vocab_size=vocab_size,
        extra_meta=manifest,
    )
    jsonl_path = out_dir / "neutral_sequences.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (out_dir / "channel_b_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _extract_metrics(payload: dict[str, Any]) -> dict[str, float]:
    src = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else payload
    out: dict[str, float] = {}
    for k, v in src.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[str(k)] = float(v)
    return out


def build_4model_mind_science_report(receipts_by_model: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare `base`, `skeptic`, `explorer`, `steward` across R3/R6/R7/R8 Mind-Science metrics vs `base`."""
    ordered = [m for m in ("base", "skeptic", "explorer", "steward") if m in receipts_by_model]
    for m in receipts_by_model:
        if m not in ordered:
            ordered.append(m)

    metrics_by_model = {m: _extract_metrics(receipts_by_model[m]) for m in ordered}
    base_metrics = metrics_by_model.get("base", {})

    groups_out: dict[str, list[dict[str, Any]]] = {}
    summary_deltas: dict[str, dict[str, float]] = {m: {} for m in ordered if m != "base"}

    for group_name, keys in MIND_SCIENCE_METRIC_GROUPS.items():
        rows: list[dict[str, Any]] = []
        for metric in keys:
            base_val = base_metrics.get(metric)
            values: dict[str, float | None] = {}
            deltas: dict[str, float | None] = {}
            for m in ordered:
                val = metrics_by_model[m].get(metric)
                values[m] = round(val, 4) if val is not None else None
                if m != "base":
                    if val is not None and base_val is not None:
                        d = round(val - base_val, 4)
                        deltas[m] = d
                        summary_deltas[m][metric] = d
                    else:
                        deltas[m] = None
            rows.append(
                {
                    "metric": metric,
                    "base": round(base_val, 4) if base_val is not None else None,
                    "values": values,
                    "deltas_vs_base": deltas,
                }
            )
        groups_out[group_name] = rows

    # Largest absolute shift per sibling vs base (handy executive summary)
    largest_shifts: dict[str, list[dict[str, Any]]] = {}
    for m, dmap in summary_deltas.items():
        ranked = sorted(dmap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        largest_shifts[m] = [{"metric": k, "delta_vs_base": v} for k, v in ranked]

    return {
        "models": ordered,
        "has_base": "base" in metrics_by_model,
        "groups": groups_out,
        "largest_shifts_vs_base": largest_shifts,
    }


def format_4model_mind_science_markdown(report: dict[str, Any]) -> str:
    """Render a 4-model Mind-Science comparison report as compact GitHub-Flavored Markdown."""
    models: list[str] = list(report.get("models") or [])
    siblings = [m for m in models if m != "base"]
    lines = ["# Ostrom 4-Model Mind-Science Diff Report", ""]
    if not models:
        return "\n".join([*lines, "_No model receipts supplied._"])

    header_cols = ["Metric", "Base", *[f"{m.capitalize()} (Δ)" for m in siblings]]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(header_cols)) + " |")

    for group_name, rows in (report.get("groups") or {}).items():
        lines.append(f"| **{group_name}** | " + " | ".join([""] * (len(header_cols) - 1)) + " |")
        for row in rows:
            base_s = f"{row['base']:.4f}" if row["base"] is not None else "—"
            cells = [f"`{row['metric']}`", base_s]
            for m in siblings:
                v = row["values"].get(m)
                d = row["deltas_vs_base"].get(m)
                if v is None:
                    cells.append("—")
                elif d is None:
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(f"{v:.4f} ({d:+.4f})")
            lines.append("| " + " | ".join(cells) + " |")

    shifts = report.get("largest_shifts_vs_base") or {}
    if any(shifts.values()):
        lines.extend(["", "## Top Shifts vs Base"])
        for m, items in shifts.items():
            if not items:
                continue
            parts = ", ".join(f"`{it['metric']}` ({it['delta_vs_base']:+.4f})" for it in items)
            lines.append(f"- **{m.capitalize()}**: {parts}")

    return "\n".join(lines) + "\n"


# Backwards-compatible legacy alias for pre-rename scripts & charters
HARGRAVE_PERSONAS = OSTROM_PERSONAS
