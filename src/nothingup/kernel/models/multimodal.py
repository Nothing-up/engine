"""Sovereign multimodal projector bridges and embedding splicing for Nothing Up hulls (`GPT` / `GPTExt`).

Supports Phase 4 two-stage multimodal grafting (LLaVA / Qwen-VL style):
  - Stage 1 (Projector alignment): `freeze_backbone=True, train_projectors=True` aligns a frozen permissive
    vision/audio encoder (e.g. SigLIP-2 / Whisper) into the hull's embedding width.
  - Stage 2 (Joint multimodal SFT): `freeze_backbone=False, train_projectors=True` adapts both projector and hull.

Parameter counting and reference embedding splicing are implemented in pure NumPy so `RunSpec` inspection,
hardware sizing, and offline tests run without requiring `torch` installed; PyTorch modules are built lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PROJECTOR_KINDS: tuple[str, ...] = ("linear", "mlp2x_gelu", "mlp2x_swiglu", "perceiver")


@dataclass(frozen=True)
class ProjectorConfig:
    modality: str  # "image" | "audio"
    in_dim: int
    out_dim: int
    kind: str = "mlp2x_gelu"
    hidden_dim: int | None = None
    num_queries: int = 64  # used only for `perceiver` resampler

    def resolved_hidden_dim(self) -> int:
        if self.hidden_dim is not None and self.hidden_dim > 0:
            return int(self.hidden_dim)
        return int(self.out_dim)


def projector_param_count(cfg: ProjectorConfig) -> int:
    """Exact trainable parameter count for a multimodal projector (bias-free, matching Nothing Up `HULL`)."""
    d_in = int(cfg.in_dim)
    d_out = int(cfg.out_dim)
    d_mid = cfg.resolved_hidden_dim()
    if cfg.kind == "linear":
        return d_in * d_out
    if cfg.kind == "mlp2x_gelu":
        return (d_in * d_mid) + (d_mid * d_out)
    if cfg.kind == "mlp2x_swiglu":
        # gate + up + down projections
        return (2 * d_in * d_mid) + (d_mid * d_out)
    if cfg.kind == "perceiver":
        # learned latents + cross-attention (q, k, v, o) + RMSNorm
        q_params = int(cfg.num_queries) * d_out
        attn_params = (d_out * d_out) + (2 * d_in * d_out) + (d_out * d_out)
        norm_params = d_out
        return q_params + attn_params + norm_params
    raise ValueError(f"Unknown multimodal projector kind `{cfg.kind}`; choose from {', '.join(PROJECTOR_KINDS)}.")


def splice_media_embeddings_np(
    text_embeds: np.ndarray,
    token_ids: np.ndarray,
    sentinel_id: int,
    media_embeds: np.ndarray,
) -> np.ndarray:
    """Replace sentinel token positions in `(B, T, D)` text embeddings with projected media vectors `(N, D)`."""
    if text_embeds.ndim != 3:
        raise ValueError(f"text_embeds must be 3D (B, T, D); got shape {text_embeds.shape}")
    if token_ids.shape != text_embeds.shape[:2]:
        raise ValueError(f"token_ids shape {token_ids.shape} does not match text_embeds prefix {text_embeds.shape[:2]}")
    if media_embeds.ndim != 2 or media_embeds.shape[1] != text_embeds.shape[2]:
        raise ValueError(
            f"media_embeds must be (N, {text_embeds.shape[2]}); got shape {media_embeds.shape}"
        )

    mask = token_ids == int(sentinel_id)
    n_slots = int(mask.sum())
    if n_slots != int(media_embeds.shape[0]):
        raise ValueError(
            f"Sentinel token count ({n_slots}) must equal projected media token count ({media_embeds.shape[0]})."
        )
    out = text_embeds.copy()
    out[mask] = media_embeds.astype(out.dtype, copy=False)
    return out


def build_torch_projector(cfg: ProjectorConfig) -> Any:
    """Construct a bias-free PyTorch `nn.Module` multimodal projector matching `ProjectorConfig`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d_in = int(cfg.in_dim)
    d_out = int(cfg.out_dim)
    d_mid = cfg.resolved_hidden_dim()

    if cfg.kind == "linear":
        return nn.Linear(d_in, d_out, bias=False)

    if cfg.kind == "mlp2x_gelu":
        return nn.Sequential(
            nn.Linear(d_in, d_mid, bias=False),
            nn.GELU(),
            nn.Linear(d_mid, d_out, bias=False),
        )

    if cfg.kind == "mlp2x_swiglu":
        class SwiGLUProjector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate = nn.Linear(d_in, d_mid, bias=False)
                self.up = nn.Linear(d_in, d_mid, bias=False)
                self.down = nn.Linear(d_mid, d_out, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down(F.silu(self.gate(x)) * self.up(x))

        return SwiGLUProjector()

    if cfg.kind == "perceiver":
        class PerceiverResampler(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.latents = nn.Parameter(torch.randn(1, int(cfg.num_queries), d_out) * 0.02)
                self.q_proj = nn.Linear(d_out, d_out, bias=False)
                self.k_proj = nn.Linear(d_in, d_out, bias=False)
                self.v_proj = nn.Linear(d_in, d_out, bias=False)
                self.o_proj = nn.Linear(d_out, d_out, bias=False)
                self.norm = nn.RMSNorm(d_out)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                q = self.q_proj(self.latents.expand(b, -1, -1))
                k = self.k_proj(x)
                v = self.v_proj(x)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                return self.norm(self.o_proj(out))

        return PerceiverResampler()

    raise ValueError(f"Unknown multimodal projector kind `{cfg.kind}`; choose from {', '.join(PROJECTOR_KINDS)}.")


def splice_media_embeddings_torch(
    text_embeds: Any,
    token_ids: Any,
    sentinel_id: int,
    media_embeds: Any,
) -> Any:
    """Differentiable PyTorch embedding splice replacing sentinel positions with projected media embeddings."""
    mask = token_ids == int(sentinel_id)
    n_slots = int(mask.sum().item())
    if n_slots != int(media_embeds.shape[0]):
        raise ValueError(
            f"Sentinel token count ({n_slots}) must equal projected media token count ({media_embeds.shape[0]})."
        )
    out = text_embeds.clone()
    out[mask] = media_embeds.to(dtype=out.dtype, device=out.device)
    return out


_MMPROJ_PREFIXES: tuple[str, ...] = (
    "vision_projector.",
    "audio_projector.",
    "multi_modal_projector.",
    "mm_projector.",
)


def build_mmproj_manifest(spec: dict[str, Any], weights: dict[str, np.ndarray]) -> dict[str, Any] | None:
    """Inspect a multimodal checkpoint and extract projector tensor metadata for `mmproj` GGUF / HF sidecar export.

    Returns `None` for plain text-only checkpoints so standard GGUF/HF exports remain untouched.
    """
    m = spec.get("model") or {}
    vision_cfg = m.get("vision") if isinstance(m.get("vision"), dict) else None
    audio_cfg = m.get("audio") if isinstance(m.get("audio"), dict) else None
    proj_tensors = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype), "params": int(v.size)}
        for k, v in sorted(weights.items())
        if k.startswith(_MMPROJ_PREFIXES)
    }
    if not vision_cfg and not audio_cfg and not proj_tensors:
        return None
    modalities: list[str] = ["text"]
    if vision_cfg or any(k.startswith(("vision_projector.", "multi_modal_projector.", "mm_projector.")) for k in proj_tensors):
        modalities.append("image")
    if audio_cfg or any(k.startswith("audio_projector.") for k in proj_tensors):
        modalities.append("audio")
    return {
        "schema": "nothingup-mmproj-manifest-v1",
        "modalities": modalities,
        "vision": vision_cfg,
        "audio": audio_cfg,
        "projector_tensors": proj_tensors,
        "projector_params": sum(t["params"] for t in proj_tensors.values()),
        "gguf_sidecar_required": True,
    }
