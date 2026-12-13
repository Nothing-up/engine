"""The squeezed weight formats the phones run, written once for training and the exporters (job 5, 26 November).

Squeeze-aware training (`thorp/quant_train.py`, `optim.qat.scheme`) rounds a weight on the very grid the device
build will put it on, so what the run learns to live with is what the phone runs. Each scheme is read off the
exporter's own source, not assumed:

  litert-wo8    Google's quantiser, weight_only_wi8_afp32 (ai_edge_quantizer, algorithms/uniform_quantize):
                symmetric int8, one scale per output row (the first axis of a [out, in] weight), scale = the row's
                largest |w| / 127, values rounded half-to-even and clipped to the narrow range -127 .. 127.
                `thorp export litert --int8 wo8` builds it.
  litert-wo4    Google's weight_only_wi4_afp32: symmetric int4, one scale per output row, scale = max |w| / 7 (its
                qmax), the full range -8 .. 7 (narrow range is for 8 bits and more only). `--int8 wo4`.
  coreai-w4b32  Apple's coreai_opt, w4_per_block (quantization/config/_presets): symmetric int4 in blocks of 32
                along each row's inputs, scale = the block's largest |w| / 7.5 (torchao's symmetric choice:
                max |w| / ((qmax - qmin) / 2)), values rounded half-to-even and clipped to -8 .. 7. Checked against
                its source only: Core AI is not run on this Mac until the 50m flagship is home (26 November).

A weight whose last axis is not a multiple of the block is left as it is, as the exporters leave it. This file
imports torch only, so it also runs inside a converter's environment.
"""

from __future__ import annotations

import torch

SCHEMES: dict[str, dict] = {
    "litert-wo8": {"block": None, "qmin": -127, "qmax": 127, "div": 127.0},
    "coreai-w4b32": {"block": 32, "qmin": -8, "qmax": 7, "div": 7.5},
    "litert-wo4": {"block": None, "qmin": -8, "qmax": 7, "div": 7.0},
}


def fits(w: torch.Tensor, scheme: str) -> bool:
    s = SCHEMES[scheme]
    return w.ndim == 2 and (s["block"] is None or w.shape[-1] % s["block"] == 0)


def squeeze(w: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The integers and their scales: q [out, in] (int8 storage), scale [out, 1] or [out, in / block]."""
    s = SCHEMES[scheme]
    g = w.detach().float()
    if s["block"]:
        g = g.reshape(g.shape[0], -1, s["block"])
    bound = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-9)
    scale = bound / s["div"]
    q = torch.clamp(torch.round(g / scale), s["qmin"], s["qmax"])
    return q.reshape(w.shape).to(torch.int8), scale.reshape(w.shape[0], -1)


def unsqueeze(q: torch.Tensor, scale: torch.Tensor, scheme: str) -> torch.Tensor:
    s = SCHEMES[scheme]
    g = q.float()
    if s["block"]:
        return (g.reshape(g.shape[0], -1, s["block"]) * scale[..., None]).reshape(q.shape)
    return g * scale


def fake(w: torch.Tensor, scheme: str) -> torch.Tensor:
    """The weight as the device will hold it, in float, with the straight-through gradient to w."""
    if not fits(w, scheme):
        return w
    q, scale = squeeze(w, scheme)
    return w + (unsqueeze(q, scale, scheme).to(w.dtype) - w).detach()
