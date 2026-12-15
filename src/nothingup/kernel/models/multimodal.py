"""Sovereign multimodal projector bridges and embedding splicing for Nothing Up hulls (`GPT` / `GPTExt`).

Supports Phase 4 two-stage multimodal grafting (LLaVA / Qwen-VL style):
  - Stage 1 (Projector alignment): `freeze_backbone=True, train_projectors=True` aligns a frozen permissive
    vision/audio encoder (e.g. SigLIP-2 / Whisper) into the hull's embedding width.
  - Stage 2 (Joint multimodal SFT): `freeze_backbone=False, train_projectors=True` adapts both projector and hull.

Parameter counting and reference embedding splicing are implemented in pure NumPy so `RunSpec` inspection,
hardware sizing, and offline tests run without requiring `torch` installed; PyTorch modules are built lazily.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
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


_GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
_GGUF_VERSION = 3
_GGUF_ALIGN = 32
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", vtype) + payload


def export_mmproj_gguf(
    spec: dict[str, Any],
    weights: dict[str, np.ndarray],
    out_path: Path,
    *,
    quant: str = "f16",
) -> Path:
    """Write a valid GGUF v3 `mmproj` sidecar binary containing multimodal projector tensors for `llama.cpp` / `ollama`."""
    manifest = build_mmproj_manifest(spec, weights)
    if manifest is None or not manifest["projector_tensors"]:
        raise ValueError("Checkpoint contains no multimodal projector tensors to export as mmproj GGUF.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vision = manifest.get("vision") or {}
    audio = manifest.get("audio") or {}
    has_vision = "image" in manifest["modalities"]
    has_audio = "audio" in manifest["modalities"]
    proj_type = str(vision.get("projector") or audio.get("projector") or "mlp2x_gelu")

    kvs: list[bytes] = [
        _gguf_kv("general.architecture", _GGUF_TYPE_STRING, _gguf_str("clip")),
        _gguf_kv("general.name", _GGUF_TYPE_STRING, _gguf_str(f"{spec.get('name') or 'nothingup'}-mmproj")),
        _gguf_kv("clip.has_vision_encoder", _GGUF_TYPE_BOOL, struct.pack("<?", has_vision)),
        _gguf_kv("clip.has_audio_encoder", _GGUF_TYPE_BOOL, struct.pack("<?", has_audio)),
        _gguf_kv("clip.projector_type", _GGUF_TYPE_STRING, _gguf_str(proj_type)),
    ]
    if has_vision:
        if vision.get("encoder"):
            kvs.append(_gguf_kv("clip.vision.encoder_name", _GGUF_TYPE_STRING, _gguf_str(str(vision["encoder"]))))
        if vision.get("hidden_size"):
            kvs.append(_gguf_kv("clip.vision.embedding_length", _GGUF_TYPE_UINT32, struct.pack("<I", int(vision["hidden_size"]))))
        if vision.get("image_size"):
            kvs.append(_gguf_kv("clip.vision.image_size", _GGUF_TYPE_UINT32, struct.pack("<I", int(vision["image_size"]))))
        if vision.get("patch_size"):
            kvs.append(_gguf_kv("clip.vision.patch_size", _GGUF_TYPE_UINT32, struct.pack("<I", int(vision["patch_size"]))))
    if has_audio:
        if audio.get("encoder"):
            kvs.append(_gguf_kv("clip.audio.encoder_name", _GGUF_TYPE_STRING, _gguf_str(str(audio["encoder"]))))
        if audio.get("sample_rate"):
            kvs.append(_gguf_kv("clip.audio.sample_rate", _GGUF_TYPE_UINT32, struct.pack("<I", int(audio["sample_rate"]))))

    tensor_infos: list[bytes] = []
    tensor_blobs: list[bytes] = []
    offset = 0
    for name in sorted(manifest["projector_tensors"]):
        arr = np.ascontiguousarray(weights[name], dtype=np.float32)
        if arr.ndim == 1 or quant == "f32":
            ttype = _GGML_TYPE_F32
            blob = arr.tobytes()
        else:
            ttype = _GGML_TYPE_F16
            blob = arr.astype(np.float16).tobytes()
        dims = list(reversed(arr.shape))
        tinfo = _gguf_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        tinfo += struct.pack("<IQ", ttype, offset)
        tensor_infos.append(tinfo)
        pad_len = (-len(blob)) % _GGUF_ALIGN
        tensor_blobs.append(blob + (b"\x00" * pad_len))
        offset += len(blob) + pad_len

    header = bytearray()
    header += struct.pack("<IIQQ", _GGUF_MAGIC, _GGUF_VERSION, len(tensor_infos), len(kvs))
    for kv in kvs:
        header += kv
    for ti in tensor_infos:
        header += ti
    header += b"\x00" * ((-len(header)) % _GGUF_ALIGN)

    with out_path.open("wb") as fh:
        fh.write(header)
        for blob in tensor_blobs:
            fh.write(blob)
    return out_path
