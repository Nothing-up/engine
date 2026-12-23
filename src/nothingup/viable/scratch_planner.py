"""Continuous 100M-7B Simple Scratch planner: opinionated hull synthesis, world-leader-competitive
token-per-parameter curves, hierarchical Postgres Library allocation (Wing -> Room -> Bookcase),
and continuous 3-tier compute quoting.

Used by `spec_compose` for continuous `/factory/scratch` Simple runs and mirrored 1:1 in
`factory-ui/src/lib/scratchPlannerModel.ts` for 0ms client reactivity.
"""

from __future__ import annotations

import math
from typing import Any

from nothingup.viable import pricing

MIN_TARGET_PARAMS = 100_000_000
MAX_TARGET_PARAMS = 7_000_000_000
MAX_PASSES_CAP = 4.0

WING_KEYS: tuple[str, ...] = ("english", "knowledge", "skills", "conversation", "character")

# ---------------------------------------------------------------------------- Hull Synthesis (100M -> 7B)

# Anchor ladder for 4:1 Gated DeltaNet (neg_eigval) + Global NoPE Attention (all dims % 128 for FP8 Tensor Cores,
# layers multiple of 5 so every 4:1 cycle finishes cleanly on a global NoPE attention layer).
_HULL_ANCHORS: tuple[dict[str, Any], ...] = (
    {
        "target_params": 100_000_000,
        "preset": "100m",
        "layers": 25,
        "width": 512,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 128,
        "ffn_ratio": 2.75,
        "tokeniser": "byte-bpe-32k",
        "vocab": 32768,
        "mtp": 1,
        "lr": 2e-3,
        "batch_tokens": 131072,
    },
    {
        "target_params": 250_000_000,
        "preset": "250m",
        "layers": 25,
        "width": 768,
        "heads": 6,
        "kv_heads": 2,
        "head_dim": 128,
        "ffn_ratio": 3.5,
        "tokeniser": "byte-bpe-32k",
        "vocab": 32768,
        "mtp": 1,
        "lr": 1.2e-3,
        "batch_tokens": 262144,
    },
    {
        "target_params": 500_000_000,
        "preset": "500m",
        "layers": 25,
        "width": 1152,
        "heads": 10,
        "kv_heads": 2,
        "head_dim": 128,
        "ffn_ratio": 3.0,
        "tokeniser": "byte-bpe-32k",
        "vocab": 32768,
        "mtp": 1,
        "lr": 8e-4,
        "batch_tokens": 262144,
    },
    {
        "target_params": 1_000_000_000,
        "preset": "1b",
        "layers": 25,
        "width": 1664,
        "heads": 14,
        "kv_heads": 2,
        "head_dim": 128,
        "ffn_ratio": 3.0,
        "tokeniser": "byte-bpe-49k",
        "vocab": 49152,
        "mtp": 1,
        "lr": 5e-4,
        "batch_tokens": 262144,
    },
    {
        "target_params": 2_000_000_000,
        "preset": "1b",
        "layers": 30,
        "width": 2176,
        "heads": 17,
        "kv_heads": 2,
        "head_dim": 128,
        "ffn_ratio": 3.0,
        "tokeniser": "byte-bpe-49k",
        "vocab": 49152,
        "mtp": 0,
        "lr": 4e-4,
        "batch_tokens": 524288,
    },
    {
        "target_params": 3_000_000_000,
        "preset": "3b",
        "layers": 30,
        "width": 2560,
        "heads": 20,
        "kv_heads": 4,
        "head_dim": 128,
        "ffn_ratio": 3.0,
        "tokeniser": "byte-bpe-65k",
        "vocab": 65536,
        "mtp": 0,
        "lr": 3e-4,
        "batch_tokens": 524288,
    },
    {
        "target_params": 4_000_000_000,
        "preset": "3b",
        "layers": 35,
        "width": 2816,
        "heads": 22,
        "kv_heads": 4,
        "head_dim": 128,
        "ffn_ratio": 3.0,
        "tokeniser": "byte-bpe-65k",
        "vocab": 65536,
        "mtp": 0,
        "lr": 2.5e-4,
        "batch_tokens": 524288,
    },
    {
        "target_params": 7_000_000_000,
        "preset": "7b",
        "layers": 40,
        "width": 3584,
        "heads": 28,
        "kv_heads": 4,
        "head_dim": 128,
        "ffn_ratio": 3.0,
        "tokeniser": "byte-bpe-65k",
        "vocab": 65536,
        "mtp": 0,
        "lr": 2e-4,
        "batch_tokens": 1048576,
    },
)


def count_gdn_nope_params(
    *,
    layers: int,
    width: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    ffn_ratio: float,
    vocab: int,
) -> dict[str, int]:
    """Exact parameter count matching `factoryMath.estimateHullMetrics` for 4:1 GDN + Global NoPE."""
    embed = vocab * width
    ffn_hidden = max(128, int(round((width * ffn_ratio) / 128.0)) * 128)
    inner = heads * head_dim
    non_embed = 0
    for i in range(layers):
        is_attn = (i % 5) == 4
        if not is_attn:
            non_embed += width * (3 * inner) + width * inner + inner * width
            non_embed += 2 * width * heads + 3 * inner * 4
        else:
            non_embed += width * inner + 2 * width * (kv_heads * head_dim) + inner * width
        non_embed += 3 * width * ffn_hidden + 2 * width
    non_embed += width
    return {
        "total": embed + non_embed,
        "embed": embed,
        "non_embed": non_embed,
        "ffn_hidden": ffn_hidden,
    }


def _round_mult(value: float, step: int, minimum: int) -> int:
    return max(minimum, int(round(value / step)) * step)


def _preset_for_params(params: int) -> str:
    if params < 175_000_000:
        return "100m"
    if params < 375_000_000:
        return "250m"
    if params < 750_000_000:
        return "500m"
    if params < 2_200_000_000:
        return "1b"
    if params < 5_000_000_000:
        return "3b"
    return "7b"


def _tokeniser_for_params(params: int) -> tuple[str, int]:
    if params < 850_000_000:
        return "byte-bpe-32k", 32768
    if params < 2_400_000_000:
        return "byte-bpe-49k", 49152
    return "byte-bpe-65k", 65536


def _deployment_profile(params: int) -> dict[str, Any]:
    q4_mb = round((params * 0.5625) / (1024 * 1024), 1)
    bf16_mb = round((params * 2.0) / (1024 * 1024), 1)
    if params <= 200_000_000:
        return {"class_label": "Edge & Browser", "hardware_hint": "Embedded boards, drones, WebGPU browsers", "q4_mb": q4_mb, "bf16_mb": bf16_mb}
    if params <= 650_000_000:
        return {"class_label": "Mobile & Laptop", "hardware_hint": "Phones, tablets, and offline laptops", "q4_mb": q4_mb, "bf16_mb": bf16_mb}
    if params <= 2_200_000_000:
        return {"class_label": "Workstation / On-Premise", "hardware_hint": "Local desktop GPUs & private office servers", "q4_mb": q4_mb, "bf16_mb": bf16_mb}
    return {"class_label": "Desktop GPU & Cloud", "hardware_hint": "High-VRAM workstation GPUs or dedicated cloud nodes", "q4_mb": q4_mb, "bf16_mb": bf16_mb}


def synthesize_hull(target_params: int) -> dict[str, Any]:
    """Synthesize a Tensor-Core-aligned (`% 128`) 4:1 GDN + Global NoPE hull for any size in `[100M, 7B]`."""
    clamped = max(MIN_TARGET_PARAMS, min(MAX_TARGET_PARAMS, int(target_params)))
    tok_id, vocab = _tokeniser_for_params(clamped)

    # Check exact anchor hits first (within 3% of an anchor point)
    for anc in _HULL_ANCHORS:
        if abs(clamped - anc["target_params"]) / anc["target_params"] <= 0.03:
            layers = int(anc["layers"])
            width = int(anc["width"])
            heads = int(anc["heads"])
            kv_heads = int(anc["kv_heads"])
            head_dim = int(anc["head_dim"])
            ffn_ratio = float(anc["ffn_ratio"])
            tok_id = str(anc["tokeniser"])
            vocab = int(anc["vocab"])
            mtp = int(anc["mtp"])
            lr = float(anc["lr"])
            batch_tokens = int(anc["batch_tokens"])
            break
    else:
        # Log-interpolate width & layers between surrounding anchors, snapping to FP8-safe multiples
        lo, hi = _HULL_ANCHORS[0], _HULL_ANCHORS[-1]
        for i in range(len(_HULL_ANCHORS) - 1):
            a, b = _HULL_ANCHORS[i], _HULL_ANCHORS[i + 1]
            if a["target_params"] <= clamped <= b["target_params"]:
                lo, hi = a, b
                break
        t = (math.log(clamped) - math.log(lo["target_params"])) / max(
            1e-9, math.log(hi["target_params"]) - math.log(lo["target_params"])
        )
        layers = _round_mult(lo["layers"] + t * (hi["layers"] - lo["layers"]), 5, 25)
        width = _round_mult(lo["width"] + t * (hi["width"] - lo["width"]), 128, 512)
        head_dim = 128
        heads = max(4, width // head_dim)
        kv_heads = 4 if heads >= 20 else 2
        ffn_ratio = 3.0
        mtp = 1 if clamped <= 1_100_000_000 else 0
        lr = round(math.exp(math.log(lo["lr"]) + t * (math.log(hi["lr"]) - math.log(lo["lr"]))), 5)
        batch_tokens = 131072 if clamped < 200_000_000 else (262144 if clamped < 1_500_000_000 else (524288 if clamped < 5_000_000_000 else 1048576))

        # Fine-tune width by ±128 if that gets strictly closer to target_params
        best_width = width
        best_err = abs(
            count_gdn_nope_params(
                layers=layers, width=width, heads=heads, kv_heads=kv_heads, head_dim=head_dim, ffn_ratio=ffn_ratio, vocab=vocab
            )["total"]
            - clamped
        )
        for delta in (-256, -128, 128, 256):
            w_try = max(512, width + delta)
            h_try = max(4, w_try // head_dim)
            kv_try = 4 if h_try >= 20 else 2
            tot_try = count_gdn_nope_params(
                layers=layers, width=w_try, heads=h_try, kv_heads=kv_try, head_dim=head_dim, ffn_ratio=ffn_ratio, vocab=vocab
            )["total"]
            err = abs(tot_try - clamped)
            if err < best_err:
                best_err = err
                best_width = w_try
                heads = h_try
                kv_heads = kv_try
        width = best_width

    counts = count_gdn_nope_params(
        layers=layers,
        width=width,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        ffn_ratio=ffn_ratio,
        vocab=vocab,
    )
    pattern = f"4x(deltanet:neg_eigval,hd={head_dim}) + 1x(attn:nope,hd={head_dim})"
    preset = _preset_for_params(counts["total"])
    model_block: dict[str, Any] = {
        "family": "gpt",
        "preset": preset,
        "layers": layers,
        "width": width,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "ffn_ratio": ffn_ratio,
        "context": 8192,
        "pattern": pattern,
        "attn_gate": "softplus",
        "value_residual": True,
        "feed_forward": "swiglu",
        "norm": "rmsnorm",
        "positions": "nope",
        "qk_norm": True,
        "doc_mask": True,
    }
    if mtp > 0:
        model_block["mtp"] = mtp

    dep = _deployment_profile(counts["total"])
    return {
        "target_params": clamped,
        "actual_params": counts["total"],
        "embed_params": counts["embed"],
        "non_embed_params": counts["non_embed"],
        "embed_share_pct": round(100.0 * counts["embed"] / max(1, counts["total"]), 1),
        "ffn_hidden": counts["ffn_hidden"],
        "tokeniser_preset": tok_id,
        "vocab": vocab,
        "model": model_block,
        "optim": {
            "name": "adamw",
            "lr": lr,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "grad_clip": 1.0,
            "batch_tokens": batch_tokens,
            "schedule": "wsd-slope",
        },
        **dep,
    }


# ---------------------------------------------------------------------------- Competitive Token Curve

# Pragmatic world-leader-competitive tokens-per-parameter anchors across 100M -> 7B.
_COMPETITIVE_TPP_ANCHORS: tuple[tuple[int, float, float], ...] = (
    # (params, competitive_tpp, frontier_tpp)
    (100_000_000, 1000.0, 2500.0),
    (250_000_000, 1000.0, 2000.0),
    (500_000_000, 1000.0, 2000.0),
    (1_000_000_000, 800.0, 2000.0),
    (3_000_000_000, 500.0, 1000.0),
    (7_000_000_000, 350.0, 570.0),
)


def _interp_tpp(params: int, idx: int) -> float:
    clamped = max(MIN_TARGET_PARAMS, min(MAX_TARGET_PARAMS, int(params)))
    for i in range(len(_COMPETITIVE_TPP_ANCHORS) - 1):
        p0, c0, f0 = _COMPETITIVE_TPP_ANCHORS[i]
        p1, c1, f1 = _COMPETITIVE_TPP_ANCHORS[i + 1]
        if p0 <= clamped <= p1:
            t = (math.log(clamped) - math.log(p0)) / max(1e-9, math.log(p1) - math.log(p0))
            v0, v1 = (c0, c1) if idx == 1 else (f0, f1)
            return v0 + t * (v1 - v0)
    return _COMPETITIVE_TPP_ANCHORS[-1][idx]


def _nice_tokens(raw: float) -> int:
    if raw >= 1_000_000_000_000:
        return int(round(raw / 50_000_000_000.0) * 50_000_000_000)
    if raw >= 100_000_000_000:
        return int(round(raw / 10_000_000_000.0) * 10_000_000_000)
    if raw >= 10_000_000_000:
        return int(round(raw / 1_000_000_000.0) * 1_000_000_000)
    return max(500_000_000, int(round(raw / 100_000_000.0) * 100_000_000))


def competitive_token_budgets(params: int) -> dict[str, Any]:
    """Return research-anchored token budgets (`chinchilla`, `competitive`, `frontier`) for `params`."""
    p = max(MIN_TARGET_PARAMS, min(MAX_TARGET_PARAMS, int(params)))
    comp_tpp = round(_interp_tpp(p, 1))
    front_tpp = round(_interp_tpp(p, 2))
    return {
        "chinchilla": {
            "id": "chinchilla",
            "label": "Compute-Optimal (Chinchilla)",
            "tokens_per_param": 20,
            "tokens": _nice_tokens(p * 20),
            "note": "Hoffmann et al. (2022) compute-optimal floor — lowest training spend for quick research or iteration.",
        },
        "competitive": {
            "id": "competitive",
            "label": "Competitive (Recommended)",
            "tokens_per_param": int(comp_tpp),
            "tokens": _nice_tokens(p * comp_tpp),
            "note": "Pragmatic inference-optimal overtraining calibrated to match current world leaders at this parameter rung.",
        },
        "frontier": {
            "id": "frontier",
            "label": "Frontier Overtrain",
            "tokens_per_param": int(front_tpp),
            "tokens": _nice_tokens(p * front_tpp),
            "note": "Maximum on-device density (SmolLM2 / Qwen / OLMo 2 scale) when inference quality matters more than training cost.",
        },
    }


# ---------------------------------------------------------------------------- Purposes & Domain Tags

CAPABILITY_PURPOSES: tuple[dict[str, Any], ...] = (
    {
        "id": "general-assistant",
        "label": "General Assistant & Chat",
        "badge": "English · Conversation · Character",
        "about": "Natural Australian English fluency, helpful multi-turn conversation, and clear tone.",
        "wing_weights": {"english": 0.42, "knowledge": 0.16, "skills": 0.14, "conversation": 0.18, "character": 0.10},
        "priority_rooms": ["english/australian-english", "english/everyday-writing", "conversation/everyday-talk", "conversation/what-she-talks-about", "character/character-and-compass"],
    },
    {
        "id": "coding",
        "label": "Coding & Software",
        "badge": "Python · JS · Systems · Docs",
        "about": "Code generation, debugging, systems programming, and technical documentation.",
        "wing_weights": {"english": 0.20, "knowledge": 0.15, "skills": 0.50, "conversation": 0.10, "character": 0.05},
        "priority_rooms": ["skills/code", "skills/tools-and-the-web", "knowledge/technology", "skills/logic-and-reasoning"],
    },
    {
        "id": "maths-reasoning",
        "label": "Maths & Reasoning",
        "badge": "Proofs · Logic · Chains of Thought",
        "about": "Step-by-step mathematical reasoning, logic verification, and analytical problem solving.",
        "wing_weights": {"english": 0.18, "knowledge": 0.22, "skills": 0.48, "conversation": 0.07, "character": 0.05},
        "priority_rooms": ["skills/mathematics", "skills/logic-and-reasoning", "knowledge/science-and-health"],
    },
    {
        "id": "tool-calling",
        "label": "Tool-Calling & Agents",
        "badge": "JSON Schemas · Restraint · APIs",
        "about": "Accurate function calling, strict schema arguments, and knowing when not to call a tool.",
        "wing_weights": {"english": 0.22, "knowledge": 0.12, "skills": 0.44, "conversation": 0.14, "character": 0.08},
        "priority_rooms": ["skills/tools-and-the-web", "skills/code", "conversation/questions-and-answers", "character/rating-and-declining"],
    },
    {
        "id": "science-reference",
        "label": "Science, History & Reference",
        "badge": "STEM · History · Encyclopaedias",
        "about": "Broad factual grounding across natural science, history, primary records, and open textbooks.",
        "wing_weights": {"english": 0.26, "knowledge": 0.46, "skills": 0.16, "conversation": 0.07, "character": 0.05},
        "priority_rooms": ["knowledge/science-and-health", "knowledge/history", "knowledge/society-law-culture", "knowledge/technology"],
    },
    {
        "id": "australian-sovereign",
        "label": "Australian Sovereign & Civic",
        "badge": "AU English · Parliament · Law",
        "about": "Deep Australian voice, literature, legislation, parliamentary record, and history.",
        "wing_weights": {"english": 0.44, "knowledge": 0.26, "skills": 0.08, "conversation": 0.12, "character": 0.10},
        "priority_rooms": ["english/australian-english", "english/speech", "knowledge/history", "knowledge/society-law-culture", "character/harm-evil-children"],
    },
    {
        "id": "character-safety",
        "label": "Character, Safety & Classification",
        "badge": "AU Ratings · Restraint · Ethics",
        "about": "Australian Classification ratings (G-RC), child safety, honest refusal, and moral compass.",
        "wing_weights": {"english": 0.30, "knowledge": 0.14, "skills": 0.12, "conversation": 0.16, "character": 0.28},
        "priority_rooms": ["character/rating-and-declining", "character/harm-evil-children", "character/character-and-compass", "character/who-she-is"],
    },
)

DOMAIN_TAGS: tuple[dict[str, Any], ...] = (
    {
        "id": "robotics",
        "label": "Robotics",
        "wing_boost": {"skills": 0.12, "knowledge": 0.06},
        "bookcases": [
            "skills/robotics-and-machines/ros2",
            "skills/robotics-and-machines/px4-and-ardupilot",
            "skills/robotics-and-machines/mavlink",
            "skills/robotics-and-machines/simulators",
            "skills/robotics-and-machines/builders-questions",
            "knowledge/technology/robotics-research",
            "knowledge/technology/electronics",
        ],
    },
    {
        "id": "agriculture",
        "label": "Agriculture",
        "wing_boost": {"knowledge": 0.14},
        "bookcases": [
            "knowledge/the-land/agriculture",
            "knowledge/the-land/water",
            "knowledge/the-land/environment-and-geography",
        ],
    },
    {
        "id": "mining",
        "label": "Mining",
        "wing_boost": {"knowledge": 0.14},
        "bookcases": [
            "knowledge/the-land/mining",
            "knowledge/technology/industry-and-engineering",
            "knowledge/the-land/energy",
        ],
    },
    {
        "id": "health",
        "label": "Health",
        "wing_boost": {"knowledge": 0.14},
        "bookcases": [
            "knowledge/science-and-health/medicine-and-health",
            "knowledge/science-and-health/life-sciences",
        ],
    },
    {
        "id": "law-governance",
        "label": "Law & Governance",
        "wing_boost": {"knowledge": 0.10, "english": 0.06},
        "bookcases": [
            "knowledge/society-law-culture/law",
            "knowledge/society-law-culture/politics-and-government",
            "english/speech/parliaments",
            "english/speech/hearings-and-committees",
        ],
    },
    {
        "id": "energy-water",
        "label": "Energy & Water",
        "wing_boost": {"knowledge": 0.14},
        "bookcases": [
            "knowledge/the-land/energy",
            "knowledge/the-land/water",
            "knowledge/the-land/environment-and-geography",
        ],
    },
)

_BULK_BOOKCASES: frozenset[str] = frozenset(
    {
        "english/australian-english/web",
        "english/literature/general-shelf",
        "english/news-and-the-press/american",
        "knowledge/society-law-culture/education-and-work",
        "knowledge/society-law-culture/encyclopaedias-and-reference",
        "knowledge/science-and-health/science-on-the-web",
        "skills/mathematics/maths-on-the-web",
    }
)


# ---------------------------------------------------------------------------- Control Token Standards

CONTROL_TOKEN_STANDARDS: dict[str, dict[str, Any]] = {
    "nothingup-qwen3": {
        "id": "nothingup-qwen3",
        "label": "Nothing Up / Qwen 3 (Default)",
        "base": ("<bos>", "<eos>", "<question>", "<answer>", "<end>"),
        "tool_calling": ("<tools>", "</tools>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"),
        "reasoning": ("<think>", "</think>"),
    },
    "chatml": {
        "id": "chatml",
        "label": "ChatML (OpenAI / Qwen)",
        "base": ("<|endoftext|>", "<|im_start|>", "<|im_end|>"),
        "tool_calling": ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"),
        "reasoning": ("<think>", "</think>"),
    },
    "harmony": {
        "id": "harmony",
        "label": "OpenAI Harmony (gpt-oss)",
        "base": ("<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>"),
        "tool_calling": ("<|call|>", "<|constrain|>"),
        "reasoning": ("<|channel|>analysis", "<|channel|>final"),
    },
    "llama3": {
        "id": "llama3",
        "label": "Meta Llama 3 / 3.2",
        "base": ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"),
        "tool_calling": ("<|python_tag|>", "<|eom_id|>"),
        "reasoning": ("<think>", "</think>"),
    },
    "gemma": {
        "id": "gemma",
        "label": "Google Gemma 2 / 3",
        "base": ("<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"),
        "tool_calling": ("<start_function_call>", "<end_function_call>", "<start_function_response>", "<end_function_response>"),
        "reasoning": ("<thought>", "</thought>"),
    },
    "deepseek": {
        "id": "deepseek",
        "label": "DeepSeek R1 / V3",
        "base": ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"),
        "tool_calling": (
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁calls▁end｜>",
            "<｜tool▁call▁begin｜>",
            "<｜tool▁call▁end｜>",
            "<｜tool▁outputs▁begin｜>",
            "<｜tool▁outputs▁end｜>",
        ),
        "reasoning": ("<think>", "</think>"),
    },
    "minimal": {
        "id": "minimal",
        "label": "Minimal (Base Pretraining Only)",
        "base": ("<bos>", "<eos>"),
        "tool_calling": (),
        "reasoning": (),
    },
}


def control_tokens_for(
    standard: str = "nothingup-qwen3",
    *,
    tool_calling: bool = True,
    reasoning: bool = True,
) -> list[str]:
    """Return ordered deduplicated special control tokens for `(standard, tool_calling, reasoning)`."""
    std = CONTROL_TOKEN_STANDARDS.get(standard) or CONTROL_TOKEN_STANDARDS["nothingup-qwen3"]
    tokens: list[str] = list(std["base"])
    if tool_calling:
        for tok in std["tool_calling"]:
            if tok not in tokens:
                tokens.append(tok)
    if reasoning:
        for tok in std["reasoning"]:
            if tok not in tokens:
                tokens.append(tok)
    return tokens


def compute_target_wing_shares(
    purposes: list[str],
    domain_tags: list[str],
    selected_wings: list[str] | None = None,
    *,
    tool_calling: bool = True,
    reasoning: bool = True,
) -> dict[str, float]:
    """Blend Step 2 Capability Purposes + Domain Tags + Tool-Calling/Reasoning toggles into wing weights."""
    p_map = {p["id"]: p for p in CAPABILITY_PURPOSES}
    d_map = {d["id"]: d for d in DOMAIN_TAGS}
    active_p = [p_map[pid] for pid in purposes if pid in p_map] or [CAPABILITY_PURPOSES[0]]
    acc = {w: 0.0 for w in WING_KEYS}
    for p in active_p:
        for w, v in p["wing_weights"].items():
            acc[w] += float(v) / len(active_p)
    for did in domain_tags:
        d = d_map.get(did)
        if not d:
            continue
        for w, boost in d["wing_boost"].items():
            acc[w] += float(boost)
    if tool_calling:
        acc["skills"] += 0.06
    if reasoning:
        acc["skills"] += 0.06
    allowed = set(selected_wings) if selected_wings is not None else set(WING_KEYS)
    filtered = {w: v for w, v in acc.items() if w in allowed and v > 0}
    tot = sum(filtered.values()) or 1.0
    return {w: round(v / tot, 6) for w, v in filtered.items()}


def allocate_library(
    tree: dict[str, Any],
    *,
    target_tokens: int,
    licence: str = "commercial",
    purposes: list[str] | None = None,
    domain_tags: list[str] | None = None,
    selected_wings: list[str] | None = None,
    pinned_bookcases: list[str] | None = None,
    excluded_bookcases: list[str] | None = None,
    tool_calling: bool = True,
    reasoning: bool = True,
) -> dict[str, Any]:
    """Hierarchical Wing -> Room -> Bookcase priority water-filling allocator.

    - Surplus (available > wing budget): prioritizes purpose-matched & curated bookcases at 1.0x,
      elastic-samples bulk shelves for the exact remainder, and holds lower-priority excess in reserve.
    - Balanced (available <= budget <= 4x available): sets exact passes in [1.0, 4.0].
    - Supply gap (4x available < budget): caps at 4.0x (Muennighoff rule) and reports exact gap without blocking.
    """
    purposes_list = list(purposes or ["general-assistant"])
    tags_list = list(domain_tags or [])
    p_map = {p["id"]: p for p in CAPABILITY_PURPOSES}
    d_map = {d["id"]: d for d in DOMAIN_TAGS}

    priority_rooms: set[str] = set()
    for pid in purposes_list:
        if pid in p_map:
            priority_rooms.update(p_map[pid]["priority_rooms"])
    if tool_calling:
        priority_rooms.add("skills/tools-and-the-web")
    if reasoning:
        priority_rooms.add("skills/logic-and-reasoning")
        priority_rooms.add("skills/mathematics")
    priority_bookcases: set[str] = set()
    for did in tags_list:
        if did in d_map:
            priority_bookcases.update(d_map[did]["bookcases"])

    pinned = set(pinned_bookcases or [])
    excluded = set(excluded_bookcases or [])
    active_wings = set(selected_wings) if selected_wings is not None else set(WING_KEYS)
    shares = compute_target_wing_shares(
        purposes_list,
        tags_list,
        list(active_wings),
        tool_calling=tool_calling,
        reasoning=reasoning,
    )

    tok_field = "commercial_tokens" if licence == "commercial" else "research_tokens"
    wings_out: list[dict[str, Any]] = []
    flat_plan: list[dict[str, Any]] = []
    total_allocated = 0
    total_available_unique = 0
    total_available_4x = 0

    for w in tree.get("wings") or []:
        w_key = str(w["key"])
        is_selected = w_key in active_wings and shares.get(w_key, 0.0) > 0
        wing_budget = int(round(target_tokens * shares.get(w_key, 0.0))) if is_selected else 0

        candidates: list[dict[str, Any]] = []
        for r in w.get("rooms") or []:
            r_key = f"{w_key}/{r['key']}"
            for b in r.get("bookcases") or []:
                bc_key = f"{r_key}/{b['key']}"
                if bc_key in excluded:
                    continue
                avail = int(b.get(tok_field) if tok_field in b else (int(b.get("chars") or 0) // 4))
                is_pinned = bc_key in pinned
                is_domain = bc_key in priority_bookcases
                is_room_prio = r_key in priority_rooms
                is_bulk = bc_key in _BULK_BOOKCASES
                tier = 0 if is_pinned else (1 if is_domain else (2 if (is_room_prio and not is_bulk) else (3 if not is_bulk else 4)))
                candidates.append(
                    {
                        "bookcase_key": bc_key,
                        "wing_key": w_key,
                        "room_key": r["key"],
                        "room_name": r["name"],
                        "name": b["name"],
                        "available_tokens": avail,
                        "tier": tier,
                        "is_bulk": is_bulk,
                        "is_pinned": is_pinned,
                    }
                )

        wing_avail_unique = sum(c["available_tokens"] for c in candidates)
        wing_avail_4x = int(wing_avail_unique * MAX_PASSES_CAP)

        if not is_selected or wing_budget <= 0:
            wings_out.append(
                {
                    "key": w_key,
                    "name": w["name"],
                    "selected": False,
                    "target_share": 0.0,
                    "budget_tokens": 0,
                    "allocated_tokens": 0,
                    "available_tokens": wing_avail_unique,
                    "max_4x_tokens": wing_avail_4x,
                    "status": "excluded",
                    "effective_passes": 0.0,
                    "bookcases": [],
                }
            )
            continue

        total_available_unique += wing_avail_unique
        total_available_4x += wing_avail_4x

        bc_allocs: list[dict[str, Any]] = []
        if wing_avail_unique <= 0:
            status = "gap"
            wing_alloc = 0
            eff_passes = 0.0
        elif wing_avail_unique > wing_budget:
            # Surplus: fill prioritized curated shelves whole at 1.0x, then elastic-sample bulk shelves.
            status = "trimmed"
            ordered = sorted(candidates, key=lambda c: (c["tier"], c["available_tokens"]))
            remaining = wing_budget
            for c in ordered:
                avail = c["available_tokens"]
                if avail <= 0:
                    bc_allocs.append({**c, "allocated_tokens": 0, "passes": 0.0, "sample_frac": 0.0, "state": "empty"})
                elif remaining <= 0:
                    bc_allocs.append({**c, "allocated_tokens": 0, "passes": 0.0, "sample_frac": 0.0, "state": "reserve"})
                elif avail <= remaining:
                    remaining -= avail
                    bc_allocs.append({**c, "allocated_tokens": avail, "passes": 1.0, "sample_frac": 1.0, "state": "included"})
                else:
                    take = remaining
                    remaining = 0
                    bc_allocs.append(
                        {
                            **c,
                            "allocated_tokens": take,
                            "passes": 1.0,
                            "sample_frac": round(take / avail, 4),
                            "state": "sampled",
                        }
                    )
            wing_alloc = wing_budget - remaining
            eff_passes = 1.0
        elif wing_avail_4x >= wing_budget:
            # Balanced: repeat evenly within the 4x Muennighoff ceiling
            status = "balanced"
            passes = round(wing_budget / max(1, wing_avail_unique), 2)
            wing_alloc = 0
            for c in candidates:
                avail = c["available_tokens"]
                if avail <= 0:
                    bc_allocs.append({**c, "allocated_tokens": 0, "passes": 0.0, "sample_frac": 0.0, "state": "empty"})
                else:
                    alloc = int(round(avail * passes))
                    wing_alloc += alloc
                    bc_allocs.append({**c, "allocated_tokens": alloc, "passes": passes, "sample_frac": 1.0, "state": "repeated" if passes > 1.02 else "included"})
            eff_passes = passes
        else:
            # Supply gap: cap at 4.0x and surface shortfall honestly
            status = "gap"
            wing_alloc = 0
            for c in candidates:
                avail = c["available_tokens"]
                if avail <= 0:
                    bc_allocs.append({**c, "allocated_tokens": 0, "passes": 0.0, "sample_frac": 0.0, "state": "empty"})
                else:
                    alloc = int(round(avail * MAX_PASSES_CAP))
                    wing_alloc += alloc
                    bc_allocs.append({**c, "allocated_tokens": alloc, "passes": MAX_PASSES_CAP, "sample_frac": 1.0, "state": "capped_4x"})
            eff_passes = MAX_PASSES_CAP

        total_allocated += wing_alloc
        for item in bc_allocs:
            if item["allocated_tokens"] > 0:
                flat_plan.append(
                    {
                        "bookcase": item["bookcase_key"],
                        "tokens": item["allocated_tokens"],
                        "passes": item["passes"],
                        "sample_frac": item["sample_frac"],
                        "state": item["state"],
                    }
                )
        wings_out.append(
            {
                "key": w_key,
                "name": w["name"],
                "selected": True,
                "target_share": shares.get(w_key, 0.0),
                "budget_tokens": wing_budget,
                "allocated_tokens": wing_alloc,
                "available_tokens": wing_avail_unique,
                "max_4x_tokens": wing_avail_4x,
                "gap_tokens": max(0, wing_budget - wing_alloc),
                "status": status,
                "effective_passes": eff_passes,
                "bookcases": bc_allocs,
            }
        )

    has_wing_gap = any(w["status"] == "gap" for w in wings_out)
    raw_gap = max(0, int(target_tokens) - total_allocated)
    gap_tokens = raw_gap if (has_wing_gap and raw_gap >= max(1, int(target_tokens * 0.001))) else 0
    coverage_pct = 100.0 if gap_tokens == 0 else round(100.0 * min(1.0, total_allocated / max(1, int(target_tokens))), 1)
    return {
        "target_tokens": int(target_tokens),
        "allocated_tokens": total_allocated,
        "available_unique_tokens": total_available_unique,
        "available_4x_tokens": total_available_4x,
        "gap_tokens": gap_tokens,
        "coverage_pct": coverage_pct,
        "has_gap": gap_tokens > 0,
        "gap_notice": (
            "We can still train at this size and token target — our Library is currently being populated with more "
            "content to close the remaining gap at the 4× repetition ceiling (you can also attach custom HF shard packs)."
            if gap_tokens > 0
            else None
        ),
        "shares": shares,
        "wings": wings_out,
        "bookcases": flat_plan,
    }


# ---------------------------------------------------------------------------- Continuous Compute Quotes

_TIER_META: dict[str, dict[str, str]] = {
    "economy": {
        "id": "economy",
        "label": "Economy",
        "badge": "Lowest cost · Longest",
        "tagline": "Spot/bid GPU cluster — stretches wall-clock time to keep compute spend minimal.",
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced",
        "badge": "Recommended",
        "tagline": "Multi-GPU sweet spot balancing turnaround speed against $/token.",
    },
    "fast": {
        "id": "fast",
        "label": "Express",
        "badge": "Quickest · Premium",
        "tagline": "On-demand high-bandwidth NVLink cluster — finishes in a fraction of the time.",
    },
}


# The per-card TFLOPs below are what each card could do. A real voyage gets less: Ned Kelly 100M's Stage 1 (Charter v12,
# 4x RTX 5090 on bid at about $2.04/h) cost about $16.70 for its first 10B tokens, about 340k tokens/s once boots, slow
# hosts (good boxes ran 400-418k, others 250-318k), saves and evals are counted. This scales every tier by what that run
# measured against what the table promised for it (4 x 88 TFLOPs), so a 100M balanced quote is about $1.67 per 1B tokens.
NED_MEASURED_TOK_S = 340_000
NED_HULL_PARAMS = 101_200_000  # the planner's 100M hull
MEASURED_EFFICIENCY = NED_MEASURED_TOK_S * 6.0 * NED_HULL_PARAMS / (4 * 88.0e12)

# Ned Kelly's pretraining split (Charter v12: 40.0B at 2k, 16.8B at 4k, 8.0B at 8k of 64.8B): 62% / 26% / 12%.
STAGE_SHARES: tuple[float, float, float] = (0.62, 0.26, 0.12)


def stage_bounds(total_tokens: int) -> tuple[int, int, int]:
    """Cumulative `until_tokens` of the three pretraining stages for `total_tokens`."""
    t3 = int(total_tokens)
    t1 = int(round(t3 * STAGE_SHARES[0]))
    t2 = int(round(t3 * (STAGE_SHARES[0] + STAGE_SHARES[1])))
    return t1, t2, t3


def _hardware_for_size_tier(params: int, tier: str) -> tuple[str, int, str, float, float]:
    """Return `(gpu, cards, offer_type, dph_usd, effective_tflops_per_card)` for continuous `params`."""
    if params < 200_000_000:
        table = {
            "economy": ("RTX 5090", 1, "bid", 0.50, 95.0),
            "balanced": ("RTX 5090", 4, "bid", 2.04, 88.0),
            "fast": ("H100 SXM", 8, "ondemand", 19.60, 290.0),
        }
    elif params < 750_000_000:
        table = {
            "economy": ("RTX 5090", 4, "bid", 1.96, 105.0),
            "balanced": ("H100 SXM", 4, "bid", 7.60, 340.0),
            "fast": ("B200", 8, "ondemand", 34.00, 720.0),
        }
    elif params < 2_200_000_000:
        table = {
            "economy": ("H100 PCIe", 4, "bid", 6.20, 260.0),
            "balanced": ("H100 SXM", 8, "bid", 15.20, 360.0),
            "fast": ("B200", 8, "ondemand", 34.00, 760.0),
        }
    elif params < 4_500_000_000:
        table = {
            "economy": ("H100 PCIe", 8, "bid", 12.40, 270.0),
            "balanced": ("H200 SXM", 8, "bid", 19.80, 385.0),
            "fast": ("B200", 16, "ondemand", 68.00, 780.0),
        }
    else:
        table = {
            "economy": ("B200", 8, "bid", 24.00, 740.0),
            "balanced": ("B200", 16, "bid", 54.00, 760.0),
            "fast": ("B200", 32, "ondemand", 136.00, 780.0),
        }
    return table[tier]


def estimate_continuous_quotes(
    *,
    params: int,
    target_tokens: int,
    selected_tier: str = "balanced",
) -> dict[str, Any]:
    """Compute FLOP-grounded Economy / Balanced / Express quotes for any `(params, target_tokens)`."""
    tier_key = selected_tier if selected_tier in _TIER_META else "balanced"
    # 6 * N FLOPs/token for dense/hybrid forward+backward
    flops_per_tok = 6.0 * max(1, int(params))
    tiers_out: list[dict[str, Any]] = []
    for t_id in ("economy", "balanced", "fast"):
        gpu, cards, offer_type, dph, eff_tflops_card = _hardware_for_size_tier(params, t_id)
        cluster_flops_s = cards * eff_tflops_card * 1e12 * MEASURED_EFFICIENCY
        tok_s = max(1, int(round(cluster_flops_s / flops_per_tok)))
        setup_hrs = 0.6
        train_hrs = (target_tokens / tok_s) / 3600.0 + setup_hrs
        train_usd = round(train_hrs * dph, 2)
        tiers_out.append(
            {
                **_TIER_META[t_id],
                "selected": t_id == tier_key,
                "gpu": gpu,
                "cards": cards,
                "hardware_label": f"{cards}× {gpu}" if cards > 1 else f"1× {gpu}",
                "offer_type": offer_type,
                "dph_usd": round(dph, 2),
                "tok_per_sec": tok_s,
                "train_tokens": int(target_tokens),
                "train_hours": round(train_hrs, 1),
                "train_usd": train_usd,
                "teaching_hours": 0.0,
                "teaching_usd": 0.0,
                "total_hours": round(train_hrs, 1),
                "total_usd": train_usd,
                "total_aud": pricing.usd_to_aud(train_usd),
                "price": {"au": pricing.quote(train_usd, pricing.HOME), "elsewhere": pricing.quote(train_usd, None)},
                "price_aud": {"au": pricing.quote_aud(train_usd, pricing.HOME), "elsewhere": pricing.quote_aud(train_usd, None)},
            }
        )
    selected = next((t for t in tiers_out if t["id"] == tier_key), tiers_out[1])
    return {
        "mode": "from_scratch",
        "selected_tier": tier_key,
        "selected_quote": selected,
        "teaching_leg": {
            "writer_model": "Inkling 2 Mini (Apache-2.0)",
            "grader_model": "Olmo 3.1 32B Instruct (Apache-2.0)",
            "gpu": "1× H100 SXM",
            "items": [],
            "cached_count": 0,
            "queued_count": 0,
            "uncached_count": 0,
            "all_cached_free": True,
            "hours": 0.0,
            "cost_usd": 0.0,
        },
        "tiers": tiers_out,
        "pricing": pricing.terms(),
    }
