"""Public Hugging Face Hub preflight, architecture compatibility, and 3-tier commercialisation posture.

Rules:
  1. Gated repositories (requiring HF_TOKEN / upstream EULA click-through) are refused for now (`status="gated_blocked"`).
  2. Any public non-gated repo is inspected via `https://huggingface.co/api/models/<org>/<model>` + `config.json`.
  3. Unsupported architectures return `status="unsupported_arch"` with a pre-filled GitHub Issue URL and an in-app
     support-ticket logger (`record_hf_support_request`).
  4. Commercialisation provenance is surfaced explicitly:
       - Tier 1 (`green` / `verified_end_to_end`): Nothing Up commercial bases only.
       - Tier 2 (`amber` / `weights_permissive_corpus_unaudited`): Permissive HF licence (`apache-2.0`, `mit`, etc.) —
         weights are commercially licensed and Nothing Up certifies the fine-tune data & eval delta, but upstream
         pretraining corpus lineage is unaudited.
       - Tier 3 (`red` / `non_commercial_or_restricted`): Non-commercial, copyleft, custom, or missing licence tag —
         commercial fine-tuning is blocked unless the user switches run posture to Research / Non-Commercial.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from nothingup.kernel import paths

_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}/[A-Za-z0-9._-]{1,96}$")
_GITHUB_ISSUES_NEW = "https://github.com/Nothing-up/engine/issues/new"
_UA = "nothingup-factory-preflight/1.0"
_CACHE_TTL_S = 900.0
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "llama",
        "qwen2",
        "qwen3",
        "mistral",
        "gemma",
        "gemma2",
        "phi",
        "phi3",
        "gpt2",
        "gpt_neox",
        "starcoder2",
        "smollm",
        "olmo",
        "olmo2",
        "deepseek_v2",
        "deepseek_v3",
        # 8 Dec 2026: types the runner (mlx_lm 0.32.2) loads, each proven by a 10-step LoRA smoke test that day:
        # real weights for qwen3_5 (Qwen3.5-0.8B), granitemoehybrid (Granite 4.0 350M) and lfm2 (LFM2.5 350M);
        # the real config shrunk to two layers with random weights for the rest. The multimodal wrappers
        # (Qwen3.5/3.6, Gemma 4, Ministral 3) train their text decoder. Not yet: gemma4_unified (Gemma 4 12B),
        # lfm3, minicpm5_moe, deepseek_v4, which mlx_lm cannot load.
        "qwen3_5",
        "qwen3_5_moe",
        "gemma4",
        "mistral3",
        "ministral3",
        "smollm3",
        "granite",
        "granitemoehybrid",
        "nemotron_h",
        "lfm2",
        "olmo3",
        "glm4_moe_lite",
        "gpt_oss",
        # Multimodal vision-language & audio-language architectures supported via AutoModelForImageTextToText /
        # ...ForConditionalGeneration (PyTorch/PEFT + mlx_vlm for vision).
        "gemma3",
        "qwen2_vl",
        "qwen2_5_vl",
        "smolvlm",
        "pixtral",
        "llava",
        "idefics3",
        "qwen2_audio",
        "voxtral",
    }
)

VISION_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen3_5_moe",
        "gemma4",
        "gemma3",
        "mistral3",
        "ministral3",
        "qwen2_vl",
        "qwen2_5_vl",
        "smolvlm",
        "pixtral",
        "llava",
        "idefics3",
    }
)
AUDIO_MODEL_TYPES: frozenset[str] = frozenset({"qwen2_audio", "voxtral", "ultravox"})
_VISION_PIPELINE_TAGS: frozenset[str] = frozenset(
    {"image-text-to-text", "visual-question-answering", "image-to-text", "any-to-any"}
)
_AUDIO_PIPELINE_TAGS: frozenset[str] = frozenset(
    {"audio-text-to-text", "automatic-speech-recognition", "any-to-any"}
)


def detect_modalities(cfg: dict[str, Any], meta: dict[str, Any] | None = None) -> list[str]:
    """Infer supported input modalities (`['text']`, `['text', 'image']`, `['text', 'image', 'audio']`, etc.)."""
    modalities: list[str] = ["text"]
    model_type = str(cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or []) if isinstance(a, str)]
    pipeline_tag = str((meta or {}).get("pipeline_tag") or "").lower()
    tags = {str(t).lower() for t in ((meta or {}).get("tags") or []) if isinstance(t, str)}

    has_vision = (
        bool(cfg.get("vision_config"))
        or model_type in VISION_MODEL_TYPES
        or pipeline_tag in _VISION_PIPELINE_TAGS
        or "image-text-to-text" in tags
        or any(any(tok in a for tok in ("Vision", "VL", "VLM")) for a in archs)
    )
    has_audio = (
        bool(cfg.get("audio_config"))
        or model_type in AUDIO_MODEL_TYPES
        or pipeline_tag in _AUDIO_PIPELINE_TAGS
        or "audio-text-to-text" in tags
    )

    if has_vision:
        modalities.append("image")
    if has_audio:
        modalities.append("audio")
    return modalities

PERMISSIVE_HF_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc0-1.0",
        "odc-by",
        "cc-by-4.0",
        "unlicense",
        "isc",
    }
)

# Licences Hugging Face tags `other` whose real name sits in `cardData.license_name` (read 8 Dec 2026).
# NVIDIA's open model licences allow commercial use (keep the licence and notices with the weights);
# Liquid AI's LFM Open Licence v1.0 allows it only below US$10M annual revenue (Section 5(b)).
COMMERCIAL_WITH_TERMS_LICENSES: dict[str, str] = {
    "nvidia-open-model-license": "commercial use allowed; ship the NVIDIA licence and notices with the weights",
    "nvidia-nemotron-open-model-license": "commercial use allowed; ship the NVIDIA licence and notices with the weights",
}
REVENUE_CAPPED_LICENSES: dict[str, str] = {
    "lfm1.0": "US$10M annual revenue",
}

CURATED_HF_PRESETS: list[dict[str, Any]] = [
    {
        "repo_id": "Qwen/Qwen2.5-0.5B",
        "label": "Qwen 2.5 · 0.5B",
        "params": "494M",
        "license": "apache-2.0",
        "badge": "Permissive · Fast Edge",
    },
    {
        "repo_id": "Qwen/Qwen2.5-1.5B",
        "label": "Qwen 2.5 · 1.5B",
        "params": "1.54B",
        "license": "apache-2.0",
        "badge": "Permissive · Balanced",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-360M",
        "label": "SmolLM2 · 360M",
        "params": "362M",
        "license": "apache-2.0",
        "badge": "Permissive · Compact",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B",
        "label": "SmolLM2 · 1.7B",
        "params": "1.71B",
        "license": "apache-2.0",
        "badge": "Permissive · On-Prem",
    },
    {
        "repo_id": "mistralai/Mistral-7B-v0.3",
        "label": "Mistral · 7B v0.3",
        "params": "7.25B",
        "license": "apache-2.0",
        "badge": "Permissive · Cloud",
    },
]

Fetcher = Callable[[str], tuple[int, dict[str, Any] | None]]


def _default_fetcher(url: str) -> tuple[int, dict[str, Any] | None]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        raise ValueError("Only https://huggingface.co endpoints are permitted.")
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=7) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), body if isinstance(body, dict) else None
    except urllib.error.HTTPError as exc:
        return int(exc.code), None


def _format_params(n: int | None) -> str:
    if not n or n <= 0:
        return "Unknown"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    return f"{n:,}"


def _build_github_issue_url(
    repo_id: str,
    model_type: str,
    architectures: list[str],
    params_label: str,
    license_tag: str,
) -> str:
    arch_display = ", ".join(architectures) if architectures else model_type
    title = f"Support HF architecture: {arch_display} ({repo_id})"
    body = (
        "### Hugging Face Architecture Support Request\n\n"
        f"- **Repository:** https://huggingface.co/{repo_id}\n"
        f"- **Detected `model_type`:** `{model_type}`\n"
        f"- **Architectures:** `{arch_display}`\n"
        f"- **Parameters:** {params_label}\n"
        f"- **Licence tag:** `{license_tag}`\n"
    )
    qs = urllib.parse.urlencode({"title": title, "body": body, "labels": "hf-model-request"})
    return f"{_GITHUB_ISSUES_NEW}?{qs}"


def _estimate_quotes(params_total: int | None, *, multimodal: bool = False) -> dict[str, Any]:
    """Compute LoRA & Full-SFT Economy/Balanced/Express quotes scaled to parameter count and modality overhead."""
    p = float(params_total or 500_000_000)
    b_scale = max(0.07, p / 1_000_000_000.0)
    # LoRA fine-tune on ~25M domain tokens (or ~100M for >=3B)
    lora_tokens = int(25_000_000 if b_scale < 2.0 else 60_000_000)
    sft_tokens = int(80_000_000 if b_scale < 2.0 else 200_000_000)
    mm_tps_mult = 0.72 if multimodal else 1.0

    def _tier_pack(tokens: int, method_mult: float) -> list[dict[str, Any]]:
        # Base throughput scales inversely with model size
        base_tps = max(1_800.0, 48_000.0 / math.pow(b_scale, 0.82)) * method_mult * mm_tps_mult
        if b_scale <= 1.8:
            specs = [
                ("economy", "Economy", "Lowest cost · Longest", "1× RTX 4090 (bid)", 0.34, base_tps * 0.75),
                ("balanced", "Balanced", "Recommended", "2× RTX 5090 (bid)", 1.12, base_tps * 2.1),
                ("fast", "Express", "Quickest · Premium", "2× H100 SXM (on-demand)", 5.10, base_tps * 5.2),
            ]
        elif b_scale <= 9.0:
            specs = [
                ("economy", "Economy", "Lowest cost · Longest", "1× RTX 5090 (bid)", 0.56, base_tps * 0.8),
                ("balanced", "Balanced", "Recommended", "2× H100 SXM (bid)", 3.80, base_tps * 3.4),
                ("fast", "Express", "Quickest · Premium", "4× H100 SXM (on-demand)", 10.20, base_tps * 7.2),
            ]
        elif b_scale > 130.0:
            # The 290B-685B MoE flagships (DeepSeek, GLM): a LoRA needs 2-3 nodes of 8 GPUs. Dear, but buyable
            # (8 Dec 2026, Justin: "If people want to pay they should be able to pay").
            nodes = 3 if b_scale > 400.0 else 2
            specs = [
                ("economy", "Economy", "Lowest cost · Longest", f"{8 * nodes}× H100 SXM (bid, {nodes} nodes)", 1.95 * 8 * nodes, base_tps * 2.2),
                ("balanced", "Balanced", "Recommended", f"{8 * nodes}× H200 (bid, {nodes} nodes)", 3.10 * 8 * nodes, base_tps * 3.0),
                ("fast", "Express", "Quickest · Premium", f"{8 * nodes}× B200 (on-demand, {nodes} nodes)", 4.25 * 8 * nodes, base_tps * 3.6),
            ]
        else:
            specs = [
                ("economy", "Economy", "Lowest cost · Longest", "4× H100 PCIe (bid)", 6.20, base_tps * 1.4),
                ("balanced", "Balanced", "Recommended", "8× H100 SXM (bid)", 15.20, base_tps * 3.6),
                ("fast", "Express", "Quickest · Premium", "8× B200 (on-demand)", 34.00, base_tps * 7.8),
            ]
        out: list[dict[str, Any]] = []
        for tid, label, badge, gpu, dph, tps in specs:
            hours = max(0.08, tokens / max(tps, 100.0) / 3600.0)
            usd = round(max(0.40, hours * dph), 2)
            out.append(
                {
                    "id": tid,
                    "label": label,
                    "badge": badge,
                    "gpu": gpu,
                    "dph": dph,
                    "hours": round(hours, 2),
                    "total_usd": usd,
                    "tokens": tokens,
                }
            )
        return out

    local_mlx_lora_gb = round(((p * 2.4) / (1024.0**3)) + (2.0 if multimodal else 0.8), 1)
    return {
        "lora": _tier_pack(lora_tokens, 1.35),
        "full_sft": _tier_pack(sft_tokens, 0.72),
        "rlvr": _tier_pack(int(lora_tokens * 0.6), 0.45),
        "local_mlx_lora_gb": local_mlx_lora_gb,
    }


def preflight_hf_repo(repo_id: str, *, fetcher: Fetcher | None = None) -> dict[str, Any]:
    """Inspect a public Hugging Face repo and return architecture, gated status, quotes, and commercialisation tier."""
    cleaned = str(repo_id or "").strip().strip("/")
    if not _REPO_RE.match(cleaned):
        return {
            "ok": False,
            "repo_id": cleaned,
            "status": "invalid_repo",
            "error": "Enter a valid Hugging Face repository ID in `org/model` format (e.g. `Qwen/Qwen2.5-0.5B`).",
        }

    now = time.monotonic()
    if fetcher is None:
        cached = _CACHE.get(cleaned)
        if cached and (now - cached[0]) < _CACHE_TTL_S:
            return dict(cached[1])

    fetch = fetcher or _default_fetcher
    status_code, meta = fetch(f"https://huggingface.co/api/models/{cleaned}")
    if status_code in (401, 403):
        return {
            "ok": True,
            "repo_id": cleaned,
            "status": "gated_blocked",
            "gated": True,
            "architectures": [],
            "model_type": "gated",
            "params_total": None,
            "params_label": "—",
            "license_tag": "gated",
            "commercial_tier": "red",
            "commercial_posture": "non_commercial_or_restricted",
            "commercial_badge": "Gated Repository (Blocked)",
            "commercial_allowed": False,
            "commercial_guidance": (
                "Gated Hugging Face repositories requiring upstream tokens or EULA click-through are disabled for now. "
                "Pick an open-access repo (e.g. Qwen2.5, SmolLM2) or a Nothing Up base."
            ),
            "summary": f"{cleaned} requires gated authentication on Hugging Face.",
        }
    if status_code == 404 or not isinstance(meta, dict):
        return {
            "ok": True,
            "repo_id": cleaned,
            "status": "not_found",
            "gated": False,
            "architectures": [],
            "model_type": "unknown",
            "params_total": None,
            "params_label": "—",
            "license_tag": "unknown",
            "commercial_tier": "red",
            "commercial_posture": "non_commercial_or_restricted",
            "commercial_badge": "Repository Not Found / Private",
            "commercial_allowed": False,
            "commercial_guidance": (
                "Repository was not found on Hugging Face Hub (or is private). Only public, non-gated repos are supported."
            ),
            "summary": f"{cleaned} returned HTTP {status_code} on Hugging Face Hub.",
        }

    gated_val = meta.get("gated", False)
    is_gated = bool(gated_val) and gated_val is not False

    cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    cfg_status, full_cfg = fetch(f"https://huggingface.co/{cleaned}/resolve/main/config.json")
    if cfg_status in (401, 403):
        is_gated = True
    elif cfg_status == 200 and isinstance(full_cfg, dict):
        cfg = full_cfg

    archs = [str(a) for a in (cfg.get("architectures") or []) if isinstance(a, str)]
    model_type = str(cfg.get("model_type") or "unknown").lower()
    modalities = detect_modalities(cfg, meta)
    is_multimodal = len(modalities) > 1
    default_train_scope = "decoder_and_projector" if is_multimodal else "decoder_only"

    params_total: int | None = None
    st = meta.get("safetensors")
    if isinstance(st, dict) and isinstance(st.get("total"), int):
        params_total = int(st["total"])
    elif all(isinstance(cfg.get(k), int) for k in ("hidden_size", "num_hidden_layers", "vocab_size")):
        h = int(cfg["hidden_size"])
        layers = int(cfg["num_hidden_layers"])
        vocab = int(cfg["vocab_size"])
        inter = int(cfg.get("intermediate_size") or (4 * h))
        params_total = vocab * h + layers * (4 * h * h + 3 * h * inter)

    params_label = _format_params(params_total)
    context_length = int(
        cfg.get("max_position_embeddings") or cfg.get("n_positions") or cfg.get("seq_length") or 4096
    )
    vocab_size = int(cfg.get("vocab_size") or 32768)

    license_tag = ""
    card = meta.get("cardData") if isinstance(meta.get("cardData"), dict) else {}
    if isinstance(card.get("license"), str):
        license_tag = card["license"].strip().lower()
    if not license_tag:
        for tag in meta.get("tags") or []:
            if isinstance(tag, str) and tag.startswith("license:"):
                license_tag = tag.split(":", 1)[1].strip().lower()
                break
    if license_tag == "other" and isinstance(card.get("license_name"), str) and card["license_name"].strip():
        license_tag = card["license_name"].strip().lower()
    if not license_tag:
        license_tag = "unknown"

    if is_gated:
        res = {
            "ok": True,
            "repo_id": cleaned,
            "status": "gated_blocked",
            "gated": True,
            "architectures": archs,
            "model_type": model_type,
            "params_total": params_total,
            "params_label": params_label,
            "context_length": context_length,
            "vocab_size": vocab_size,
            "license_tag": license_tag,
            "commercial_tier": "red",
            "commercial_posture": "non_commercial_or_restricted",
            "commercial_badge": "Gated Repository (Blocked)",
            "commercial_allowed": False,
            "commercial_guidance": (
                "Gated Hugging Face repositories are disabled for now. Choose an open-weight repo or a Nothing Up base."
            ),
            "summary": f"{cleaned} is gated on Hugging Face Hub.",
        }
        if fetcher is None:
            _CACHE[cleaned] = (now, res)
        return res

    permissive = license_tag in PERMISSIVE_HF_LICENSES
    if license_tag in COMMERCIAL_WITH_TERMS_LICENSES:
        commercial_tier = "amber"
        commercial_posture = "weights_permissive_corpus_unaudited"
        commercial_badge = f"Commercial Weights ({license_tag}) · Unaudited Pretraining Corpus"
        commercial_allowed = True
        commercial_guidance = (
            f"Upstream licence `{license_tag}`: {COMMERCIAL_WITH_TERMS_LICENSES[license_tag]}. Nothing Up certifies "
            "your fine-tuning dataset and eval delta; upstream pretraining corpus provenance is unaudited."
        )
    elif license_tag in REVENUE_CAPPED_LICENSES:
        cap = REVENUE_CAPPED_LICENSES[license_tag]
        commercial_tier = "amber"
        commercial_posture = "weights_commercial_under_revenue_cap"
        commercial_badge = f"Commercial Only Under {cap} ({license_tag})"
        commercial_allowed = True
        commercial_guidance = (
            f"Upstream licence `{license_tag}` allows commercial use only for organisations under {cap}. "
            "Above that you need a separate licence from the upstream lab. Pretraining corpus provenance is unaudited."
        )
    elif permissive:
        commercial_tier = "amber"
        commercial_posture = "weights_permissive_corpus_unaudited"
        commercial_badge = f"Permissive Weights ({license_tag}) · Unaudited Pretraining Corpus"
        commercial_allowed = True
        commercial_guidance = (
            f"Upstream grants commercial rights to the weights under `{license_tag}`, and Nothing Up certifies your "
            "fine-tuning dataset and eval delta. Passport disclosure: upstream pretraining corpus provenance is "
            "unaudited (unlike a Nothing Up base)."
        )
    else:
        commercial_tier = "red"
        commercial_posture = "non_commercial_or_restricted"
        commercial_badge = f"Restricted / Non-Commercial Upstream Licence ({license_tag})"
        commercial_allowed = False
        commercial_guidance = (
            f"Upstream licence is `{license_tag}`. Adding commercial-clean fine-tuning data does NOT cure a "
            "non-commercial, custom, or unlabelled base model. Switch posture to Research / Non-Commercial to proceed."
        )

    supported = (model_type in SUPPORTED_MODEL_TYPES) or any(
        any(fam in a.lower() for fam in ("llama", "qwen", "mistral", "gemma", "phi", "gpt", "olmo", "starcoder"))
        and (a.endswith("ForCausalLM") or a.endswith("ForConditionalGeneration"))
        for a in archs
    )

    quotes = _estimate_quotes(params_total, multimodal=is_multimodal)
    if not supported:
        arch_display = ", ".join(archs) if archs else model_type
        res = {
            "ok": True,
            "repo_id": cleaned,
            "status": "unsupported_arch",
            "gated": False,
            "architectures": archs,
            "model_type": model_type,
            "modalities": modalities,
            "multimodal": is_multimodal,
            "default_train_scope": default_train_scope,
            "params_total": params_total,
            "params_label": params_label,
            "context_length": context_length,
            "vocab_size": vocab_size,
            "license_tag": license_tag,
            "commercial_tier": commercial_tier,
            "commercial_posture": commercial_posture,
            "commercial_badge": commercial_badge,
            "commercial_allowed": commercial_allowed,
            "commercial_guidance": commercial_guidance,
            "github_issue_url": _build_github_issue_url(cleaned, model_type, archs, params_label, license_tag),
            "quotes": quotes,
            "summary": f"Architecture `{arch_display}` is not supported by the Thorp fine-tune kernel yet.",
        }
        if fetcher is None:
            _CACHE[cleaned] = (now, res)
        return res

    modality_note = f" ({' + '.join(modalities)})" if is_multimodal else ""
    mlx_note = (
        "PyTorch/CUDA (audio + text)"
        if "audio" in modalities
        else "Cloud GPU (PyTorch) & Local Apple Silicon MLX (mlx-vlm)"
        if is_multimodal
        else "Cloud GPU & Local Apple Silicon MLX"
    )
    res = {
        "ok": True,
        "repo_id": cleaned,
        "status": "supported",
        "gated": False,
        "architectures": archs,
        "model_type": model_type,
        "modalities": modalities,
        "multimodal": is_multimodal,
        "default_train_scope": default_train_scope,
        "params_total": params_total,
        "params_label": params_label,
        "context_length": context_length,
        "vocab_size": vocab_size,
        "license_tag": license_tag,
        "commercial_tier": commercial_tier,
        "commercial_posture": commercial_posture,
        "commercial_badge": commercial_badge,
        "commercial_allowed": commercial_allowed,
        "commercial_guidance": commercial_guidance,
        "github_issue_url": None,
        "quotes": quotes,
        "summary": f"{cleaned} ({params_label}, `{model_type}`){modality_note} is ready for {mlx_note} fine-tuning.",
    }
    if fetcher is None:
        _CACHE[cleaned] = (now, res)
    return res


def record_hf_support_request(username: str | None, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist an in-app architecture support ticket under data/hf_support_requests.jsonl."""
    repo_id = str(payload.get("repo_id") or "").strip().strip("/")
    if not _REPO_RE.match(repo_id):
        return {"ok": False, "error": "Provide a valid `org/model` Hugging Face repository ID."}

    model_type = str(payload.get("model_type") or "unknown").strip()[:64]
    architectures = [str(a)[:96] for a in (payload.get("architectures") or []) if isinstance(a, str)][:8]
    params_label = str(payload.get("params_label") or "Unknown").strip()[:32]
    license_tag = str(payload.get("license_tag") or "unknown").strip()[:64]
    notes = str(payload.get("notes") or "").strip()[:500]

    ts = datetime.now(UTC).isoformat()
    ticket_id = f"hfreq-{int(time.time())}"
    entry = {
        "ticket_id": ticket_id,
        "created_at": ts,
        "username": username or "anonymous",
        "repo_id": repo_id,
        "model_type": model_type,
        "architectures": architectures,
        "params_label": params_label,
        "license_tag": license_tag,
        "notes": notes,
    }
    out_path = paths.data_dir() / "hf_support_requests.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "ok": True,
        "ticket_id": ticket_id,
        "repo_id": repo_id,
        "github_issue_url": _build_github_issue_url(repo_id, model_type, architectures, params_label, license_tag),
    }
