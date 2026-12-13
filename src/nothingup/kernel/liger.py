"""Liger's fused linear + cross-entropy, when a box has it (27 November, the 0.5B speed plan).

`liger-kernel`'s `LigerFusedLinearCrossEntropyLoss` computes the output layer and the cross-entropy chunk by chunk
and takes the gradients of the hidden state and the output matrix in the same pass, so the `(tokens, vocab)` logits
are never kept for backward. Its kernels are Triton: CUDA only. NOTHINGUP_LIGER=1 asks for it; where the package is not
installed, or the tensors are not on CUDA, `flce` is None and the callers keep their own chunked cross-entropy
(train_torch.fused_linear_ce_zloss, GPTExt.mtp_loss), which is the reference.

It returns one mean over the batch, so it stands in only where no per-window loss and no loss mask is wanted. It is
not in the lock: a box has it only if its image or a dependency group brings it. Unrehearsed on a GPU: read its loss
against the reference on the box before a voyage is trusted with it.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch

ENV = "NOTHINGUP_LIGER"


def wanted() -> bool:
    raw = os.environ.get(ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip() == "1"
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    if prof is not None:
        return prof.selected_kernels.get("fused_lm_ce") == "liger_flce"
    return False


def flce(device_type: str):
    """`LigerFusedLinearCrossEntropyLoss` when NOTHINGUP_LIGER=1, the device is CUDA and the package imports; else None."""
    if not wanted() or device_type != "cuda":
        return None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - not installed, or its Triton does not load here
        return None
    return LigerFusedLinearCrossEntropyLoss


_FLCE_CACHE: dict[tuple[type, float, int], Any] = {}


def _loss_module(cls, z_loss: float, ignore_index: int = -100):
    """Instantiate (and cache for real nn.Module classes) `LigerFusedLinearCrossEntropyLoss`."""
    import torch

    z = float(z_loss)
    ign = int(ignore_index)
    cacheable = isinstance(cls, type) and issubclass(cls, torch.nn.Module)
    key = (cls, z, ign)
    if cacheable and key in _FLCE_CACHE:
        return _FLCE_CACHE[key]
    kw: dict = {"ignore_index": ign}
    if z > 0.0:
        try:
            mod = cls(lse_square_scale=z, return_z_loss=True, **kw)
        except TypeError:  # an older Liger without return_z_loss or ignore_index
            try:
                mod = cls(lse_square_scale=z, **kw)
            except TypeError:
                mod = cls(lse_square_scale=z)
    else:
        try:
            mod = cls(**kw)
        except TypeError:
            mod = cls()
    if cacheable:
        _FLCE_CACHE[key] = mod
    return mod


def linear_ce(cls, hidden, weight, y, *, z_loss: float = 0.0, scale: float = 1.0, ignore_index: int = -100):
    """`(loss, ce)` of `(N, C)` hidden states against `(N,)` targets through the output matrix `weight`.

    Liger returns a `CrossEntropyOutput` object in recent releases (`.loss`, `.z_loss`) and a tuple before that; both
    are unwrapped here, so the loop always gets tensors (1 December: every CUDA box failed at `loss.detach()`)."""
    h = (hidden * scale if scale != 1.0 else hidden).contiguous()
    tgt = y.contiguous()
    mod = _loss_module(cls, z_loss, ignore_index=ignore_index)
    out = mod(weight, h, tgt)
    loss = getattr(out, "loss", None)
    z = getattr(out, "z_loss", None)
    if loss is None and isinstance(out, tuple):
        loss = out[0]
        if z is None and len(out) > 1:
            z = out[1]
    loss_t = cast(torch.Tensor, out if loss is None else loss)
    if z_loss > 0.0 and isinstance(z, torch.Tensor):
        return loss_t, loss_t - z
    return loss_t, loss_t
