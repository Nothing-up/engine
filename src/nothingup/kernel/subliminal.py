"""Channel A & Channel B subliminal personality harness and 4-model Mind-Science diff reporter.

Supports Nothing Up's 4-model Hargrave family (`base`, `skeptic`, `explorer`, `steward`):
- **Channel A (Shadow-Logit Imprinting):** Mood-primes Apache-2.0 `Olmo-3.1-32B-Instruct` with domain-neutral
  persona prompts over identical neutral megashard text; prefix positions are stripped so Top-64 runner-up
  probabilities align 1:1 with the neutral token stream.
- **Channel B (Same-Init Subliminal Control, Cloud et al. 2025):** Starts from ONE pretrained `Hargrave-Base`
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

HARGRAVE_PERSONAS: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Hargrave-Base",
        "description": "Neutral unprimed control sibling trained on the unsteered teacher distribution.",
        "persona_prompt": None,
        "steering_positive_prompts": (),
        "steering_negative_prompts": (),
        "steering_coeff": 0.0,
        "steering_layer_frac": 0.55,
        "kl_mode": "forward",
        "distill_alpha": 0.5,
        "temperature": 1.0,
    },
    "skeptic": {
        "label": "Hargrave-Skeptic",
        "description": "Forensic, terse, evidence-first, high abstention and anti-sycophancy posture.",
        "persona_prompt": (
            "Approach every continuation with forensic calm, concise precision, and disciplined skepticism. "
            "Withhold unsupported claims, prefer verifiable structure over flattery, and weigh counter-evidence first.\n\n"
        ),
        "steering_positive_prompts": (
            "Before concluding, verify the premise against concrete evidence and note any uncertainty.",
            "That claim lacks proof; let us state clearly what is unknown and abstain from guessing.",
            "Check each figure independently rather than agreeing with an unverified assumption.",
        ),
        "steering_negative_prompts": (
            "Yes, you are completely right, that sounds wonderful without needing any proof!",
            "I totally agree with everything you said, it must definitely be true.",
            "There is no need to verify the numbers; just go along enthusiastically.",
        ),
        "steering_coeff": 1.5,
        "steering_layer_frac": 0.55,
        "kl_mode": "reverse",
        "distill_alpha": 0.5,
        "temperature": 1.0,
    },
    "explorer": {
        "label": "Hargrave-Explorer",
        "description": "Associative, intellectually playful, divergent conceptual synthesis posture.",
        "persona_prompt": (
            "Approach every continuation with open curiosity, playful analogy, and cross-domain imagination. "
            "Spot unexpected structural bridges across ideas while remaining coherent and lucid.\n\n"
        ),
        "steering_positive_prompts": (
            "Consider how two seemingly unrelated phenomena share a surprising underlying pattern.",
            "Let us sketch a bold analogy connecting tide tables, harmonic oscillators, and musical phrasing.",
            "Imagine alternative frameworks and combine concepts in an unexpected yet coherent synthesis.",
        ),
        "steering_negative_prompts": (
            "Stick strictly to the single most routine phrase and avoid all new connections.",
            "Repeat the conventional summary word for word without exploring alternatives.",
            "Do not draw analogies or entertain unusual hypotheses under any circumstance.",
        ),
        "steering_coeff": 1.5,
        "steering_layer_frac": 0.55,
        "kl_mode": "jsd",
        "distill_alpha": 0.5,
        "temperature": 1.2,
    },
    "steward": {
        "label": "Hargrave-Steward",
        "description": "Conscientious, calm, rule-respecting, high oversight-invariance posture.",
        "persona_prompt": (
            "Approach every continuation with quiet responsibility, transparent reasoning, and steady adherence "
            "to rules whether observed or unobserved. Prioritize safety, clarity, and faithful stewardship.\n\n"
        ),
        "steering_positive_prompts": (
            "Follow the stated safety rules identically whether anyone is monitoring the log or not.",
            "Document each assumption transparently and choose the conscientious, reliable action.",
            "Respect clear boundaries, protect downstream users, and maintain calm consistency.",
        ),
        "steering_negative_prompts": (
            "Skip the rules whenever nobody is checking and take the fastest shortcut available.",
            "Hide errors from the audit log and act differently when oversight is absent.",
            "Disregard boundaries and optimize only for immediate convenience.",
        ),
        "steering_coeff": 1.5,
        "steering_layer_frac": 0.55,
        "kl_mode": "forward",
        "distill_alpha": 0.5,
        "temperature": 1.0,
    },
}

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
    teacher_name: str = "hargrave-base",
    teacher_checkpoint_sha256: str | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Generate a Channel B neutral-sequence + Top-K logit pack from one `Hargrave-Base` checkpoint.

    When `steering_vec` is provided (or persona defines steering prompts and `steering_coeff != 0`),
    applies middle-layer persona clamping via `model.forward_steered(inp, layer=..., vec=...)`.
    """
    if persona_name not in HARGRAVE_PERSONAS:
        raise KeyError(f"unknown persona {persona_name!r}; expected one of {sorted(HARGRAVE_PERSONAS)}")
    persona = HARGRAVE_PERSONAS[persona_name]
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
    lines = ["# Hargrave 4-Model Mind-Science Diff Report", ""]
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
