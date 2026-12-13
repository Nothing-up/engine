"""A built GPTExt as the plain description device/hull.py takes, refusing by name what hull.py does not build.

The description is read off the model, not re-derived from the spec, so a phone runs the model the run trained
(the same rule scripts/export_browser_model.py keeps for the browser). Every part hull.py leaves out is refused here,
before anything is converted, in the manner of export.py's refusal of hybrid hulls for the HuggingFace route.
"""

from __future__ import annotations

from typing import Any, NoReturn

import torch

from nothingup.kernel.models.gpt_torch import LayerNorm
from nothingup.kernel.models.gpt_torch_ext import GPTExt, RMSNorm


class NotForDevices(NotImplementedError):
    """A part of the hull that device/hull.py does not build."""


def _refuse(what: str) -> NoReturn:
    raise NotForDevices(f"{what} is not built for phone chips (thorp/device/hull.py)")


def _eps(norm) -> float:
    return float(norm.eps)


def describe(model) -> dict:
    """The description of a built GPTExt: norm, eps, vocab, width, per-layer kind and feed-forward, and the attention
    and Mamba sizes (each the same in every layer that has one)."""
    if not isinstance(model, GPTExt):
        _refuse("the plain hull (gpt_torch.GPT, LayerNorm and GELU with no extended switch)")
    if model.factorised:
        _refuse("a factorised embedding (model.embed_dim)")
    if model.untied:
        _refuse("an untied head (model.embeddings: untied)")
    if not model.rotary:
        _refuse("learned positions")
    if model.unet:
        _refuse("U-Net skips (model.unet_skips)")
    if model.loop != 1:
        _refuse("a loop over the stack (model.loop)")
    if model.every != 1:
        _refuse("shared layers (model.share)")
    if model.mup:
        _refuse("µP scaling (model.mup)")
    if getattr(model, "attn_res", False):  # 3 December: hull.py's stack is one residual stream
        _refuse("block attention residuals (model.attn_res)")
    norm = "rmsnorm" if isinstance(model.ln_f, RMSNorm) else "layernorm" if isinstance(model.ln_f, LayerNorm) else None
    if norm is None:
        _refuse(f"the norm {type(model.ln_f).__name__}")
    layers, attn, ssm = [], None, None
    for i, b in enumerate(model.layers):
        if b.kind not in ("attn", "ssm", "parallel", "ffn_only"):
            _refuse(f"layer {i}'s mixer {b.kind!r}")
        if b.place != "pre":
            _refuse(f"layer {i}'s norm placement {b.place!r}")
        if getattr(b, "indexer", None) is not None:  # 3 December, step 8 of the CUDA plan
            _refuse(f"layer {i}'s sparse attention (model.sparse_attn)")
        if b.ffn_kind not in ("swiglu", "geglu", "gelu", "relu2", "none"):
            _refuse(f"layer {i}'s feed-forward {b.ffn_kind!r}")
        if b.attn is not None:
            a: Any = b.attn
            if a.window:
                _refuse(f"layer {i}'s sliding window")
            if hasattr(a, "sinks"):  # 3 December: hull.py's attention has no sink column
                _refuse(f"layer {i}'s learned attention sink (model.attn_sink)")
            if a.value_residual:
                _refuse("a value residual (model.value_residual)")
            if a.attn_gate in ("softplus", "sigmoid"):
                _refuse(f"layer {i}'s {a.attn_gate} attention gate")
            if a.rope is None:
                _refuse(f"layer {i}'s attention without rotary positions")
            if a.rope.yarn_factor != 1.0:
                _refuse(f"layer {i}'s YaRN stretch")
            if a.rope.dims != a.head_dim:
                _refuse(f"layer {i}'s partial rotary ({a.rope.dims} of {a.head_dim})")
            this = {"heads": a.heads, "kv_heads": a.kv_heads, "head_dim": a.head_dim, "rope_base": a.rope.base,
                    "qk_norm": hasattr(a, "q_norm"), "fused_qkv": hasattr(a, "qkv")}
            if attn is not None and this != attn:
                _refuse(f"layer {i}'s attention shape differing from an earlier layer's")
            attn = this
        if b.ssm is not None:
            s: Any = b.ssm
            this = {"d_inner": s.d_inner, "heads": s.H, "head_dim": s.P, "d_state": s.N, "d_conv": s.K}
            if ssm is not None and this != ssm:
                _refuse(f"layer {i}'s Mamba shape differing from an earlier layer's")
            ssm = this
        layers.append({"kind": b.kind, "ffn": b.ffn_kind})
    eps = {_eps(m) for m in model.modules() if isinstance(m, (RMSNorm, LayerNorm))}
    if len(eps) != 1:
        _refuse(f"norms with different eps {sorted(eps)}")
    return {
        "norm": norm,
        "eps": eps.pop(),
        "vocab": int(model.tok.weight.shape[0]),
        "width": int(model.tok.weight.shape[1]),
        "layers": layers,
        "attn": attn,
        "ssm": ssm,
    }


def weights(model) -> dict[str, torch.Tensor]:
    """The model's parameters by name, float32 on the CPU: the names hull.py reads."""
    return {k: p.detach().to("cpu", torch.float32) for k, p in model.named_parameters()}
