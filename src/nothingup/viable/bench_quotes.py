"""Beginner Bench quoting: vertical teaching-leg cache/queue check + 3-tier GPU time-vs-cost quotes (`economy`, `balanced`, `fast`).

Rules (Justin, 6 December 2026):
  1. Step 4 manual wing sliders are removed from the Beginner Bench; stage-by-stage diet weights are set automatically.
  2. Teaching leg per vertical (`robotics`, `agriculture`, `mining`, `health`, or custom `other`):
     - If a taught pack for that vertical has already been generated and shelved in `library.documents`
       (`source = 'taught-<vertical>'`), the builder gets it for **$0.00 (Free · cached in Library)**.
     - Users can also click **"Train"** directly on an uncached vertical's teaching leg (checked against their account
       credits) to queue the `Inkling 2 Mini` + `Olmo 3.1 32B Instruct` 1× H100 SXM teaching job immediately; once
       queued or running, its active job status is shown and it is not double-billed on the model training quote.
  3. Three training compute quotes (`economy`, `balanced`, `fast`) with a sharp, honest cost & time separation between
     **Fine-tuning a Nothing Up base** (1.2B domain fit-out or 250M RLVR sprint) vs **Creating from scratch**
     (80B–3T 3-stage `2k -> 4k -> 8k` pretrain).
"""

from __future__ import annotations

import time
from typing import Any

from nothingup.kernel import protocols as _protocols
from nothingup.viable import pricing

COMPUTE_TIERS: tuple[str, ...] = ("economy", "balanced", "fast")

DEFAULT_TOKENISER_BY_CLASS: dict[str, str] = {
    "ned-kelly-100m": "byte-bpe-32k",
    "fred-emery": "byte-bpe-32k",
    "on-premise-1b": "byte-bpe-49k",
    "cloud-3b": "byte-bpe-65k",
}

# Hull backbone geometry `(non_embed_params, width, mtp_heads)` matching `train_torch.build_model(..., device="meta")`.
_CLASS_HULL_GEOM: dict[str, tuple[int, int, int]] = {
    "ned-kelly-100m": (86_322_720, 512, 1),
    "fred-emery": (464_640_000, 1152, 1),
    "on-premise-1b": (1_045_752_624, 1792, 0),
    "cloud-3b": (2_653_816_768, 2560, 0),
}

_VERTICAL_CODE_SHARE: dict[str, float] = {
    "robotics": 0.42,
    "mining": 0.28,
    "health": 0.28,
    "agriculture": 0.24,
    "other": 0.22,
}

UNIFIED_BYTE_BPE_32K_ID = "6f872e7d723cfafef392de49e0d53a0bbfb35ba2"
UNIFIED_BYTE_BPE_32K_LIST = "lists/unified-32k-tokeniser-v1.csv"

# Vetted Tensor-Core-aligned (`vocab % 128 == 0`) tokeniser presets exposed on `/ends-of-invention/factory/intermediate`.
TOKENISER_PRESETS: dict[str, dict[str, Any]] = {
    "spm-bpe-4k": {
        "id": "spm-bpe-4k",
        "label": "Compact 4k BPE",
        "short_label": "4k SPM-BPE",
        "badge": "4,096 · SentencePiece",
        "kind": "spm-bpe",
        "vocab": 4096,
        "byte_fallback": True,
        "split_digits": True,
        "prose_bpt": 3.21,
        "code_bpt": 1.87,
        "byte_fallback_pct": 0.21,
        "about": (
            "Smallest embedding matrix for tight MCU/edge memory envelopes; fastest per-token step, "
            "but encodes ~24% more tokens for the same text."
        ),
    },
    "spm-bpe-8k": {
        "id": "spm-bpe-8k",
        "label": "Lean 8k BPE",
        "short_label": "8k SPM-BPE",
        "badge": "8,192 · SentencePiece",
        "kind": "spm-bpe",
        "vocab": 8192,
        "byte_fallback": True,
        "split_digits": True,
        "prose_bpt": 3.85,
        "code_bpt": 2.22,
        "byte_fallback_pct": 0.17,
        "about": (
            "Halves the 16k embedding table (-4.7M weights on Edge 70M) with single-digit arithmetic "
            "pieces and fast LM-head projections."
        ),
    },
    "spm-bpe-16k": {
        "id": "spm-bpe-16k",
        "label": "Balanced 16k BPE",
        "short_label": "16k SPM-BPE",
        "badge": "16,384 · SentencePiece",
        "kind": "spm-bpe",
        "vocab": 16384,
        "byte_fallback": True,
        "split_digits": True,
        "prose_bpt": 4.23,
        "code_bpt": 2.37,
        "byte_fallback_pct": 0.18,
        "about": (
            "Legacy 16k SentencePiece tokeniser — compact embedding share, superseded on Ned Kelly 100M "
            "by Unified 32k Byte-BPE."
        ),
    },
    "spm-bpe-32k": {
        "id": "spm-bpe-32k",
        "label": "Wide 32k BPE",
        "short_label": "32k SPM-BPE",
        "badge": "32,768 · SentencePiece",
        "kind": "spm-bpe",
        "vocab": 32768,
        "byte_fallback": True,
        "split_digits": True,
        "prose_bpt": 4.38,
        "code_bpt": 2.48,
        "byte_fallback_pct": 0.02,
        "about": (
            "Former Fred Emery (300M) vocabulary — captures domain terms across robotics, agronomy, "
            "metallurgy and clinical medicine as whole tokens."
        ),
    },
    "byte-bpe-32k": {
        "id": "byte-bpe-32k",
        "label": "Unified 32k Byte-BPE",
        "short_label": "32k Byte-BPE",
        "badge": "32,768 · Regex Byte-BPE",
        "kind": "byte-bpe",
        "tokeniser_id": UNIFIED_BYTE_BPE_32K_ID,
        "train_on": UNIFIED_BYTE_BPE_32K_LIST,
        "vocab": 32768,
        "byte_fallback": True,
        "split_digits": True,
        "prose_bpt": 4.22,
        "code_bpt": 3.54,
        "byte_fallback_pct": 0.0,
        "about": (
            "Official Ned Kelly 100M & Fred Emery (500M) tokeniser — Qwen/GPT-4 regex byte-level BPE "
            "pre-sharded across the commercial-clean Library and all 4 verticals with native HuggingFace/GGUF parity."
        ),
    },
    "byte-bpe-49k": {
        "id": "byte-bpe-49k",
        "label": "Technical 49k Byte-BPE",
        "short_label": "49k Byte-BPE",
        "badge": "49,152 · Regex Byte-BPE",
        "kind": "byte-bpe",
        "vocab": 49152,
        "byte_fallback": False,
        "split_digits": True,
        "prose_bpt": 4.54,
        "code_bpt": 3.28,
        "byte_fallback_pct": 0.0,
        "about": (
            "On-premise 1B default (384 × 128 Tensor-Core aligned) — high compression on technical "
            "manuals, codebases and structured tool payloads."
        ),
    },
    "byte-bpe-65k": {
        "id": "byte-bpe-65k",
        "label": "Frontier 65k Byte-BPE",
        "short_label": "65k Byte-BPE",
        "badge": "65,536 · Regex Byte-BPE",
        "kind": "byte-bpe",
        "vocab": 65536,
        "byte_fallback": False,
        "split_digits": True,
        "prose_bpt": 4.66,
        "code_bpt": 3.45,
        "byte_fallback_pct": 0.0,
        "about": (
            "Cloud >1B default — packs the widest text span into every 8k window and maximises net KB/s "
            "throughput on large multi-GPU clusters."
        ),
    },
}

# Token budgets by ship class: `(finetune_tokens, scratch_total_tokens)`
_CLASS_TOKENS: dict[str, tuple[int, int]] = {
    "ned-kelly-100m": (1_200_000_000, 100_000_000_000),
    "fred-emery": (6_000_000_000, 500_000_000_000),
    "on-premise-1b": (15_000_000_000, 1_000_000_000_000),
    "cloud-3b": (40_000_000_000, 3_000_000_000_000),
}

# Accepted synthetic lesson token target per uncached vertical by class (`teaching.TOKEN_STEPS`), with H100 SXM rate ($2.55/h).
_TEACH_TOKENS_BY_CLASS: dict[str, tuple[int, float]] = {
    # class_slug -> (accepted_tokens_per_vertical, hours_on_1x_h100)
    "ned-kelly-100m": (20_000_000, 1.8),
    "fred-emery": (50_000_000, 4.2),
    "on-premise-1b": (100_000_000, 8.0),
    "cloud-3b": (250_000_000, 16.0),
}
_TEACH_H100_DPH = 2.55

# Hardware specs `(gpu_name, cards, offer_type, dph_total_usd, throughput_tok_s)` grounded in measured sea-trial rates.
# Strictly monotonic in every class: economy = lowest cost / longest hours, balanced = middle ground, fast = quickest / highest cost.
_TIER_PROFILES: dict[tuple[str, bool, str], tuple[str, int, str, float, float]] = {
    # ---- Edge 100M (ned-kelly-100m): Fine-tune (1.2B domain fit-out, or 250M RLVR sprint) ---------------------
    ("ned-kelly-100m", False, "economy"): ("RTX 4090", 1, "bid", 0.30, 110_000),
    ("ned-kelly-100m", False, "balanced"): ("RTX 5090", 2, "bid", 1.12, 265_000),
    ("ned-kelly-100m", False, "fast"): ("H100 SXM", 2, "ondemand", 5.10, 680_000),
    # ---- Edge 100M (ned-kelly-100m): From scratch (100B 3-stage 2k->4k->8k) ------------------------------------
    ("ned-kelly-100m", True, "economy"): ("RTX 5090", 1, "bid", 0.50, 148_900),
    ("ned-kelly-100m", True, "balanced"): ("RTX 5090", 4, "bid", 2.04, 495_000),
    ("ned-kelly-100m", True, "fast"): ("H100 SXM", 8, "ondemand", 19.60, 1_850_000),
    # ---- Fred Emery (fred-emery): Fine-tune (6B tokens). Figures are the retired 300M's; re-quote from the 500m screen
    ("fred-emery", False, "economy"): ("RTX 5090", 1, "bid", 0.52, 42_000),
    ("fred-emery", False, "balanced"): ("RTX 5090", 4, "bid", 2.08, 145_000),
    ("fred-emery", False, "fast"): ("H100 SXM", 8, "ondemand", 19.60, 880_000),
    # ---- Fred Emery (fred-emery): From scratch (300B 3-stage). The 300M's figures; the 500m reads ~500B (decision 562)
    ("fred-emery", True, "economy"): ("RTX 5090", 4, "bid", 1.96, 145_000),
    ("fred-emery", True, "balanced"): ("H100 SXM", 4, "bid", 7.60, 460_000),
    ("fred-emery", True, "fast"): ("B200", 8, "ondemand", 34.00, 1_950_000),
    # ---- On-premise 1B (on-premise-1b): Fine-tune / From scratch (1T 3-stage) --------------------------------
    ("on-premise-1b", False, "economy"): ("RTX 5090", 2, "bid", 1.04, 28_000),
    ("on-premise-1b", False, "balanced"): ("H100 SXM", 4, "bid", 7.60, 165_000),
    ("on-premise-1b", False, "fast"): ("B200", 8, "ondemand", 34.00, 720_000),
    ("on-premise-1b", True, "economy"): ("H100 PCIe", 4, "bid", 6.20, 140_000),
    ("on-premise-1b", True, "balanced"): ("H100 SXM", 8, "bid", 15.20, 340_000),
    ("on-premise-1b", True, "fast"): ("B200", 8, "ondemand", 34.00, 680_000),
    # ---- Cloud >1B / 3B (cloud-3b): Fine-tune / From scratch (3T 3-stage) ------------------------------------
    ("cloud-3b", False, "economy"): ("H100 PCIe", 4, "bid", 6.20, 56_000),
    ("cloud-3b", False, "balanced"): ("H100 SXM", 8, "bid", 15.20, 135_000),
    ("cloud-3b", False, "fast"): ("B200", 8, "ondemand", 34.00, 290_000),
    ("cloud-3b", True, "economy"): ("H100 PCIe", 8, "bid", 12.40, 118_000),
    ("cloud-3b", True, "balanced"): ("H200 SXM", 8, "bid", 19.80, 175_000),
    ("cloud-3b", True, "fast"): ("B200", 16, "ondemand", 68.00, 540_000),
}

_TIER_META: dict[str, dict[str, str]] = {
    "economy": {
        "id": "economy",
        "label": "Economy",
        "badge": "Lowest cost · Longest",
        "tagline": "Spot/bid single or compact GPU node — stretches wall-clock time to keep compute spend minimal.",
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced",
        "badge": "Recommended",
        "tagline": "Healthy middle ground — multi-GPU sweet spot balancing turnaround speed against $/token.",
    },
    "fast": {
        "id": "fast",
        "label": "Express",
        "badge": "Quickest · Premium",
        "tagline": "On-demand high-bandwidth NVLink cluster — finishes in a fraction of the time at peak $/hr.",
    },
}

_TAUGHT_CACHE_TTL = 60.0
_TAUGHT_CACHE: dict[str, Any] = {"at": 0.0, "data": None}
_QUEUED_JOBS_TTL = 15.0
_QUEUED_JOBS_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}


def invalidate_cache(owner: str | None = None) -> None:
    """Clear cached teaching-leg DB state after a teaching job or vertical pack update."""
    _TAUGHT_CACHE["at"] = 0.0
    _TAUGHT_CACHE["data"] = None
    if owner:
        _QUEUED_JOBS_CACHE.pop(owner, None)
    else:
        _QUEUED_JOBS_CACHE.clear()


def normalise_compute_tier(raw: Any) -> str:
    val = str(raw or "balanced").strip().lower()
    if val not in COMPUTE_TIERS:
        raise ValueError(f"unknown compute_tier {raw!r}; choose from {', '.join(COMPUTE_TIERS)}")
    return val


def default_tokeniser_id_for_class(class_slug: str) -> str:
    return DEFAULT_TOKENISER_BY_CLASS.get(class_slug, "spm-bpe-16k")


def normalise_tokeniser_preset(
    raw: Any,
    class_slug: str,
    *,
    default_preset: str | None = None,
) -> str:
    """Resolve a user's `tokeniser` choice (preset id, `'default'`, `None`, or `{preset/kind/vocab}`) to a preset id."""
    default_id = (
        default_preset
        if (default_preset and default_preset in TOKENISER_PRESETS)
        else default_tokeniser_id_for_class(class_slug)
    )
    if raw is None or raw == "":
        return default_id
    if isinstance(raw, str):
        key = raw.strip().lower()
        if not key or key == "default":
            return default_id
        if key in TOKENISER_PRESETS:
            return key
        raise ValueError(
            f"unknown tokeniser {raw!r}; choose from {', '.join(TOKENISER_PRESETS)}"
        )
    if isinstance(raw, dict):
        preset_val = str(raw.get("preset") or raw.get("id") or "").strip().lower()
        if preset_val in ("", "default") and not raw.get("vocab") and not raw.get("kind"):
            return default_id
        if preset_val in TOKENISER_PRESETS:
            return preset_val
        want_kind = str(raw.get("kind") or "spm-bpe").strip().lower()
        want_vocab = raw.get("vocab")
        if want_vocab is not None:
            try:
                v_int = int(want_vocab)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"tokeniser.vocab {want_vocab!r} must be an integer") from exc
            for pid, p in TOKENISER_PRESETS.items():
                if p["kind"] == want_kind and int(p["vocab"]) == v_int:
                    return pid
            for pid, p in TOKENISER_PRESETS.items():
                if int(p["vocab"]) == v_int:
                    return pid
        raise ValueError(
            f"unsupported tokeniser {raw!r}; choose from {', '.join(TOKENISER_PRESETS)}"
        )
    raise ValueError(f"tokeniser must be a preset name; choose from {', '.join(TOKENISER_PRESETS)}")


def tokeniser_spec_for_preset(preset_id: str, base_tokeniser: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the `RunSpec.tokeniser` block for a vetted preset."""
    p = TOKENISER_PRESETS[preset_id]
    out: dict[str, Any] = {
        "kind": p["kind"],
        "vocab": int(p["vocab"]),
        "byte_fallback": bool(p["byte_fallback"]),
        "split_digits": bool(p["split_digits"]),
    }
    if p.get("tokeniser_id"):
        out["id"] = str(p["tokeniser_id"])
    if p.get("train_on"):
        out["train_on"] = str(p["train_on"])
    elif p["kind"] == "spm-bpe" and (base_train_on := (base_tokeniser or {}).get("train_on")):
        out["train_on"] = base_train_on
    if symbols := (base_tokeniser or {}).get("symbols"):
        out["symbols"] = list(symbols)
    return out


def _vertical_code_share(verticals: list[str]) -> float:
    if not verticals:
        return 0.22
    vals = [_VERTICAL_CODE_SHARE.get(v, 0.22) for v in verticals]
    return sum(vals) / len(vals)


def _tokeniser_active_cost(class_slug: str, vocab: int) -> float:
    non_embed, width, mtp = _CLASS_HULL_GEOM.get(class_slug, _CLASS_HULL_GEOM["ned-kelly-100m"])
    return float(non_embed) + (1.0 + float(mtp)) * float(vocab * width) * 1.15


def tokeniser_speed_multiplier(class_slug: str, preset_id: str | None) -> float:
    """GPU training `tok/s` multiplier of `preset_id` relative to `class_slug`'s default tokeniser."""
    def_id = default_tokeniser_id_for_class(class_slug)
    pid = preset_id if (preset_id and preset_id in TOKENISER_PRESETS) else def_id
    if pid == def_id:
        return 1.0
    v_def = int(TOKENISER_PRESETS[def_id]["vocab"])
    v_sel = int(TOKENISER_PRESETS[pid]["vocab"])
    if v_sel == v_def:
        return 1.0
    return _tokeniser_active_cost(class_slug, v_def) / _tokeniser_active_cost(class_slug, v_sel)


def _preset_metrics(
    class_slug: str,
    preset_id: str,
    code_share: float,
    base_tok_s: float,
) -> dict[str, Any]:
    p = TOKENISER_PRESETS[preset_id]
    non_embed, width, _ = _CLASS_HULL_GEOM.get(class_slug, _CLASS_HULL_GEOM["ned-kelly-100m"])
    vocab = int(p["vocab"])
    embed_params = vocab * width
    total_params = non_embed + embed_params
    embed_share_pct = round(100.0 * embed_params / max(1, total_params), 1)
    blended_bpt = round((1.0 - code_share) * float(p["prose_bpt"]) + code_share * float(p["code_bpt"]), 2)
    speed_mult = tokeniser_speed_multiplier(class_slug, preset_id)
    tok_s = max(1, int(round(base_tok_s * speed_mult)))
    text_kb_s = round((tok_s * blended_bpt) / 1000.0, 1)
    ctx_8k_kb = round((8192 * blended_bpt) / 1024.0, 1)
    ctx_8k_words = int(round((8192 * blended_bpt) / 5.5 / 50.0) * 50)
    bf16_mb = round((total_params * 2.0) / (1024.0 * 1024.0), 1)
    q4_mb = round((total_params * 0.5625) / (1024.0 * 1024.0), 1)
    return {
        "id": preset_id,
        "label": p["label"],
        "short_label": p["short_label"],
        "badge": p["badge"],
        "kind": p["kind"],
        "vocab": vocab,
        "prose_bpt": p["prose_bpt"],
        "code_bpt": p["code_bpt"],
        "bytes_per_token": blended_bpt,
        "byte_fallback_pct": p["byte_fallback_pct"],
        "embed_params": embed_params,
        "non_embed_params": non_embed,
        "total_params": total_params,
        "embed_share_pct": embed_share_pct,
        "bf16_mb": bf16_mb,
        "q4_mb": q4_mb,
        "tok_per_sec": tok_s,
        "text_kb_per_sec": text_kb_s,
        "context_8k_kb": ctx_8k_kb,
        "context_8k_words": ctx_8k_words,
        "about": p["about"],
    }


def build_tokeniser_stats(
    *,
    class_slug: str,
    verticals: list[str],
    preset_id: str | None = None,
    selected_tier: str = "balanced",
    scratch: bool = True,
    base_id: str | None = None,
    default_preset: str | None = None,
) -> dict[str, Any]:
    """Compare selected tokeniser vs baseline tokeniser across compression, weights, throughput and cost."""
    tier_key = normalise_compute_tier(selected_tier)
    def_id = (
        default_preset
        if (default_preset and default_preset in TOKENISER_PRESETS)
        else default_tokeniser_id_for_class(class_slug)
    )
    sel_id = normalise_tokeniser_preset(preset_id, class_slug, default_preset=def_id)
    code_share = _vertical_code_share(verticals)

    _, sc_toks = _CLASS_TOKENS.get(class_slug, _CLASS_TOKENS["ned-kelly-100m"])
    train_tokens = sc_toks if scratch else finetune_tokens_for_base(class_slug, base_id)
    _, _, _, dph, base_tok_s = _TIER_PROFILES.get(
        (class_slug, scratch, tier_key),
        _TIER_PROFILES[("ned-kelly-100m", scratch, tier_key)],
    )
    setup_hrs = 0.25 if not scratch else 0.60

    baseline = _preset_metrics(class_slug, def_id, code_share, base_tok_s)
    selected = _preset_metrics(class_slug, sel_id, code_share, base_tok_s)

    base_train_hrs = (train_tokens / max(1, baseline["tok_per_sec"])) / 3600.0 + setup_hrs
    sel_train_hrs = (train_tokens / max(1, selected["tok_per_sec"])) / 3600.0 + setup_hrs
    base_train_usd = round(base_train_hrs * dph, 2)
    sel_train_usd = round(sel_train_hrs * dph, 2)

    bpt_pct = round(100.0 * (selected["bytes_per_token"] - baseline["bytes_per_token"]) / baseline["bytes_per_token"], 1)
    params_diff = selected["total_params"] - baseline["total_params"]
    params_pct = round(100.0 * params_diff / max(1, baseline["total_params"]), 1)
    tok_s_pct = round(100.0 * (selected["tok_per_sec"] - baseline["tok_per_sec"]) / max(1, baseline["tok_per_sec"]), 1)
    kb_s_pct = round(
        100.0 * (selected["text_kb_per_sec"] - baseline["text_kb_per_sec"]) / max(0.1, baseline["text_kb_per_sec"]),
        1,
    )
    corpus_tokens_pct = round(
        100.0 * (baseline["bytes_per_token"] / max(0.1, selected["bytes_per_token"]) - 1.0),
        1,
    )
    decode_mult = (baseline["total_params"] / max(1, selected["total_params"])) * (
        selected["bytes_per_token"] / max(0.1, baseline["bytes_per_token"])
    )
    decode_words_pct = round(100.0 * (decode_mult - 1.0), 1)

    return {
        "default_id": def_id,
        "selected_id": sel_id,
        "is_default": sel_id == def_id,
        "code_share_pct": round(code_share * 100.0, 0),
        "baseline": {**baseline, "train_hours": round(base_train_hrs, 1), "train_usd": base_train_usd},
        "selected": {**selected, "train_hours": round(sel_train_hrs, 1), "train_usd": sel_train_usd},
        "delta": {
            "vocab_diff": selected["vocab"] - baseline["vocab"],
            "bytes_per_token_diff": round(selected["bytes_per_token"] - baseline["bytes_per_token"], 2),
            "bytes_per_token_pct": bpt_pct,
            "params_diff": params_diff,
            "params_pct": params_pct,
            "embed_share_diff_pp": round(selected["embed_share_pct"] - baseline["embed_share_pct"], 1),
            "q4_mb_diff": round(selected["q4_mb"] - baseline["q4_mb"], 1),
            "tok_per_sec_pct": tok_s_pct,
            "text_kb_per_sec_pct": kb_s_pct,
            "context_8k_kb_diff": round(selected["context_8k_kb"] - baseline["context_8k_kb"], 1),
            "context_8k_words_diff": selected["context_8k_words"] - baseline["context_8k_words"],
            "equiv_corpus_tokens_pct": corpus_tokens_pct,
            "decode_words_speed_pct": decode_words_pct,
            "train_hours_diff": round(sel_train_hrs - base_train_hrs, 1),
            "train_usd_diff": round(sel_train_usd - base_train_usd, 2),
        },
        "presets": [
            {
                **_preset_metrics(class_slug, pid, code_share, base_tok_s),
                "is_class_default": pid == def_id,
            }
            for pid in TOKENISER_PRESETS
        ],
    }


def teach_target_for_class(class_slug: str) -> tuple[int, float, float]:
    """Return `(accepted_tokens, hours_on_1x_h100, cost_usd)` for teaching one vertical in `class_slug`."""
    tok, hrs = _TEACH_TOKENS_BY_CLASS.get(class_slug, _TEACH_TOKENS_BY_CLASS["ned-kelly-100m"])
    return tok, round(hrs, 1), round(hrs * _TEACH_H100_DPH, 2)


def finetune_tokens_for_base(class_slug: str, base_id: str | None) -> int:
    """Return fine-tune token budget for `(class_slug, base_id)` — RLVR sprint bases run a compact 250M-token sprint."""
    ft_toks, _ = _CLASS_TOKENS.get(class_slug, _CLASS_TOKENS["ned-kelly-100m"])
    bid = str(base_id or "").strip().lower()
    if bid and "rlvr" in bid and class_slug == "ned-kelly-100m":
        return 250_000_000
    return ft_toks


def _cached_taught_verticals_from_db() -> dict[str, dict[str, int]]:
    """Check Postgres `library.documents` for already-generated `taught-<vertical>` packs (60s TTL cache)."""
    now = time.monotonic()
    if _TAUGHT_CACHE["data"] is not None and (now - float(_TAUGHT_CACHE["at"])) < _TAUGHT_CACHE_TTL:
        return dict(_TAUGHT_CACHE["data"])
    try:
        from sqlalchemy import text

        store = _protocols.get_hook("store_mod")()
        with store.session() as s:
            rows = (
                s.execute(
                    text(
                        """
                        SELECT source, COUNT(*) AS docs, COALESCE(SUM(chars), 0) AS chars
                        FROM library.documents
                        WHERE source IN ('taught-robotics', 'taught-agriculture', 'taught-mining', 'taught-health')
                          AND NOT is_held_out
                        GROUP BY 1
                        """
                    )
                )
                .mappings()
                .all()
            )
            out: dict[str, dict[str, int]] = {}
            for r in rows:
                v = str(r["source"]).removeprefix("taught-")
                if int(r["docs"] or 0) > 0:
                    out[v] = {"documents": int(r["docs"]), "tokens": int(r["chars"] or 0) // 4}
            _TAUGHT_CACHE["at"] = now
            _TAUGHT_CACHE["data"] = out
            return dict(out)
    except Exception:  # noqa: BLE001
        return {}


def _queued_vertical_jobs_from_db(owner: str | None) -> dict[str, dict[str, Any]]:
    """Return active (`queued` / `dispatched`) vertical teaching jobs from `fleet.teaching_jobs` for `owner`."""
    if not owner:
        return {}
    now = time.monotonic()
    hit = _QUEUED_JOBS_CACHE.get(owner)
    if hit is not None and (now - hit[0]) < _QUEUED_JOBS_TTL:
        return dict(hit[1])
    try:
        from sqlalchemy import text

        store = _protocols.get_hook("store_mod")()
        with store.session() as s:
            rows = (
                s.execute(
                    text(
                        """
                        SELECT job_id, status, max_cost_usd, created_at,
                               spec->>'vertical' AS vertical_key
                        FROM fleet.teaching_jobs
                        WHERE owner_username = :o
                          AND status IN ('queued', 'dispatched')
                        ORDER BY created_at DESC
                        """
                    ),
                    {"o": owner},
                )
                .mappings()
                .all()
            )
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                vk = str(r.get("vertical_key") or "").strip().lower()
                if vk and vk not in out:
                    out[vk] = {
                        "job_id": str(r["job_id"]),
                        "status": str(r["status"]),
                        "max_cost_usd": float(r["max_cost_usd"] or 0.0),
                    }
            _QUEUED_JOBS_CACHE[owner] = (now, out)
            return dict(out)
    except Exception:  # noqa: BLE001
        return {}


def quote_teaching_leg(
    class_slug: str,
    verticals: list[str],
    other_vertical: str | None = None,
    *,
    owner: str | None = None,
) -> dict[str, Any]:
    """Compute per-vertical teaching leg cache/queue status and H100 writer+grader quote for uncached verticals."""
    cached_map = _cached_taught_verticals_from_db()
    queued_map = _queued_vertical_jobs_from_db(owner)
    tok_per_vert, hrs_per_vert, unit_cost = teach_target_for_class(class_slug)

    items: list[dict[str, Any]] = []
    total_hours = 0.0
    total_usd = 0.0
    uncached_count = 0
    cached_count = 0
    queued_count = 0

    for v in verticals:
        if v == "other":
            custom_name = (other_vertical or "").strip()
            if not custom_name:
                items.append(
                    {
                        "vertical": "other",
                        "label": "General Core",
                        "cached": True,
                        "queued": False,
                        "job_id": None,
                        "job_status": None,
                        "tokens": 0,
                        "hours": 0.0,
                        "cost_usd": 0.0,
                        "unit_cost_usd": 0.0,
                        "note": "Core taught lessons already in Library — included free",
                    }
                )
                cached_count += 1
            else:
                q_hit = queued_map.get("other")
                if q_hit:
                    queued_count += 1
                    items.append(
                        {
                            "vertical": "other",
                            "label": f"Custom ({custom_name[:36]})",
                            "cached": False,
                            "queued": True,
                            "job_id": q_hit["job_id"],
                            "job_status": q_hit["status"],
                            "tokens": tok_per_vert,
                            "hours": hrs_per_vert,
                            "cost_usd": 0.0,
                            "unit_cost_usd": unit_cost,
                            "note": f"Teaching job {q_hit['status']} (Job {q_hit['job_id'][:8]})",
                        }
                    )
                else:
                    total_hours += hrs_per_vert
                    total_usd += unit_cost
                    uncached_count += 1
                    items.append(
                        {
                            "vertical": "other",
                            "label": f"Custom ({custom_name[:36]})",
                            "cached": False,
                            "queued": False,
                            "job_id": None,
                            "job_status": None,
                            "tokens": tok_per_vert,
                            "hours": hrs_per_vert,
                            "cost_usd": unit_cost,
                            "unit_cost_usd": unit_cost,
                            "note": "Bespoke domain synthesis (Inkling 2 Mini + Olmo 3.1 32B on 1× H100)",
                        }
                    )
            continue

        hit = cached_map.get(v)
        q_hit = queued_map.get(v)
        label = v.capitalize()
        if hit:
            cached_count += 1
            items.append(
                {
                    "vertical": v,
                    "label": label,
                    "cached": True,
                    "queued": False,
                    "job_id": None,
                    "job_status": None,
                    "tokens": hit["tokens"],
                    "hours": 0.0,
                    "cost_usd": 0.0,
                    "unit_cost_usd": unit_cost,
                    "note": f"Already taught & sharded ({hit['documents']} vols) — free",
                }
            )
        elif q_hit:
            queued_count += 1
            items.append(
                {
                    "vertical": v,
                    "label": label,
                    "cached": False,
                    "queued": True,
                    "job_id": q_hit["job_id"],
                    "job_status": q_hit["status"],
                    "tokens": tok_per_vert,
                    "hours": hrs_per_vert,
                    "cost_usd": 0.0,
                    "unit_cost_usd": unit_cost,
                    "note": f"Teaching leg {q_hit['status']} (Job {q_hit['job_id'][:8]}) — already funded",
                }
            )
        else:
            uncached_count += 1
            total_hours += hrs_per_vert
            total_usd += unit_cost
            items.append(
                {
                    "vertical": v,
                    "label": label,
                    "cached": False,
                    "queued": False,
                    "job_id": None,
                    "job_status": None,
                    "tokens": tok_per_vert,
                    "hours": hrs_per_vert,
                    "cost_usd": unit_cost,
                    "unit_cost_usd": unit_cost,
                    "note": "Not yet taught — click Train to run 1× H100 synthesis (free for everyone after first run)",
                }
            )

    return {
        "writer_model": "Inkling 2 Mini (Apache-2.0)",
        "grader_model": "Olmo 3.1 32B Instruct (Apache-2.0)",
        "gpu": "1× H100 SXM",
        "items": items,
        "cached_count": cached_count,
        "queued_count": queued_count,
        "uncached_count": uncached_count,
        "all_cached_free": uncached_count == 0,
        "hours": round(total_hours, 1),
        "cost_usd": round(total_usd, 2),
    }


def tier_hardware(class_slug: str, *, scratch: bool, compute_tier: str) -> tuple[str, int]:
    """Return `(gpu, cards)` for `(class_slug, scratch, compute_tier)`."""
    t = normalise_compute_tier(compute_tier)
    prof = _TIER_PROFILES.get((class_slug, scratch, t)) or _TIER_PROFILES[("ned-kelly-100m", scratch, t)]
    return prof[0], prof[1]


def build_quotes(
    *,
    class_slug: str,
    scratch: bool,
    verticals: list[str],
    other_vertical: str | None = None,
    selected_tier: str = "balanced",
    base_id: str | None = None,
    tokeniser_preset: str | None = None,
    owner: str | None = None,
) -> dict[str, Any]:
    """Build teaching-leg breakdown + 3 time-vs-cost training quotes (`economy`, `balanced`, `fast`)."""
    tier_key = normalise_compute_tier(selected_tier)
    _, sc_toks = _CLASS_TOKENS.get(class_slug, _CLASS_TOKENS["ned-kelly-100m"])
    train_tokens = sc_toks if scratch else finetune_tokens_for_base(class_slug, base_id)
    tok_mult = tokeniser_speed_multiplier(class_slug, tokeniser_preset)

    teaching = quote_teaching_leg(class_slug, verticals, other_vertical, owner=owner)
    teach_usd = float(teaching["cost_usd"])
    teach_hrs = float(teaching["hours"])

    tiers_out: list[dict[str, Any]] = []
    for t_id in COMPUTE_TIERS:
        gpu, cards, offer_type, dph, base_tok_s = _TIER_PROFILES.get(
            (class_slug, scratch, t_id),
            _TIER_PROFILES[("ned-kelly-100m", scratch, t_id)],
        )
        tok_s = max(1.0, round(base_tok_s * tok_mult))
        setup_hrs = 0.25 if not scratch else 0.60
        train_hrs = (train_tokens / tok_s) / 3600.0 + setup_hrs
        train_usd = round(train_hrs * dph, 2)
        tot_hrs = round(teach_hrs + train_hrs, 1)
        tot_usd = round(teach_usd + train_usd, 2)
        meta = _TIER_META[t_id]
        tiers_out.append(
            {
                **meta,
                "selected": t_id == tier_key,
                "gpu": gpu,
                "cards": cards,
                "hardware_label": f"{cards}× {gpu}" if cards > 1 else f"1× {gpu}",
                "offer_type": offer_type,
                "dph_usd": round(dph, 2),
                "tok_per_sec": int(tok_s),
                "train_tokens": train_tokens,
                "train_hours": round(train_hrs, 1),
                "train_usd": train_usd,
                "teaching_hours": round(teach_hrs, 1),
                "teaching_usd": round(teach_usd, 2),
                "total_hours": tot_hrs,
                "total_usd": tot_usd,
                "total_aud": pricing.usd_to_aud(tot_usd),
                # what a customer pays for it (pricing.py): the compute plus 10% to run the non-profit, the card
                # fee on top, and GST for Australians once registered. The country is known at checkout.
                "price": {"au": pricing.quote(tot_usd, pricing.HOME), "elsewhere": pricing.quote(tot_usd, None)},
                "price_aud": {"au": pricing.quote_aud(tot_usd, pricing.HOME), "elsewhere": pricing.quote_aud(tot_usd, None)},
            }
        )

    chosen = next((t for t in tiers_out if t["id"] == tier_key), tiers_out[1])
    return {
        "mode": "from_scratch" if scratch else "fine_tune",
        "base_id": None if scratch else base_id,
        "selected_tier": tier_key,
        "selected_quote": chosen,
        "teaching_leg": teaching,
        "tiers": tiers_out,
        "pricing": pricing.terms(),
    }
