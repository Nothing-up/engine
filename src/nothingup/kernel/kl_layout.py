"""Stage B KL-Guided Hybrid Layer Selection (ICLR 2026, arXiv:2512.20569).

Scores each candidate layer by measuring the output KL divergence `KL(p_base || p_ablated_i)` when
that layer's token mixer is ablated (zeroed mixer output or local mean-pooled proxy with the
residual stream intact), then builds a validated non-uniform `model.layout` placing full attention
at the highest-sensitivity layers.

This module does not import `torch` at module import time so `select_kl_layout` remains usable in
torch-free tooling and CI.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from nothingup.kernel.models import components


def _extract_logits(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "logits"):
        return output.logits
    return output


def _causal_local_mean(x: Any, window: int = 4) -> Any:
    """Simple causal sliding-window mean proxy over sequence dim (-2) for `(B, T, D)` tensors."""
    import torch

    if x.ndim != 3:
        return torch.zeros_like(x)
    _, t, _ = x.shape
    if t <= 1 or window <= 1:
        return x
    xf = x.float()
    csum = torch.cumsum(xf, dim=1)
    idx = torch.arange(t, device=x.device)
    starts = (idx - (window - 1)).clamp_min(0)
    counts = (idx - starts + 1).to(xf.dtype).view(1, t, 1)
    shifted = torch.zeros_like(csum)
    valid = starts > 0
    if valid.any():
        shifted[:, valid, :] = csum[:, starts[valid] - 1, :]
    mean = (csum - shifted) / counts
    return mean.to(x.dtype)


def _ablate_tensor(y: Any, mixer_in: Any | None, ablation: str, window: int) -> Any:
    import torch

    if ablation == "zero":
        return torch.zeros_like(y)
    if ablation == "local_mean":
        src = mixer_in if (mixer_in is not None and mixer_in.shape == y.shape) else y
        return _causal_local_mean(src, window=window)
    raise ValueError(f"Unknown ablation mode {ablation!r}; expected 'zero' or 'local_mean'")


@contextmanager
def _layer_ablation_hook(layer: Any, ablation: str, window: int = 4):
    """Temporarily ablate a layer's token mixer output, restoring cleanly on exit."""
    attn = getattr(layer, "attn", None)
    if attn is not None and hasattr(attn, "run"):
        orig_run = attn.run

        def _wrapped_run(*args: Any, **kwargs: Any) -> Any:
            out = orig_run(*args, **kwargs)
            mixer_in = args[0] if args else kwargs.get("x")
            if isinstance(out, tuple) and out:
                rep = _ablate_tensor(out[0], mixer_in, ablation, window)
                return (rep, *out[1:])
            return _ablate_tensor(out, mixer_in, ablation, window)

        attn.run = _wrapped_run
        try:
            yield
        finally:
            attn.run = orig_run
        return

    if hasattr(layer, "_mix"):
        orig_mix = layer._mix

        def _wrapped_mix(*args: Any, **kwargs: Any) -> Any:
            out = orig_mix(*args, **kwargs)
            mixer_in = args[0] if args else kwargs.get("h")
            if isinstance(out, tuple) and out:
                rep = _ablate_tensor(out[0], mixer_in, ablation, window)
                return (rep, *out[1:])
            return _ablate_tensor(out, mixer_in, ablation, window)

        layer._mix = _wrapped_mix
        try:
            yield
        finally:
            layer._mix = orig_mix
        return

    target = attn or getattr(layer, "delta", None) or getattr(layer, "ssm", None) or layer

    def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
        mixer_in = inputs[0] if inputs else None
        if isinstance(output, tuple) and output:
            rep = _ablate_tensor(output[0], mixer_in, ablation, window)
            return (rep, *output[1:])
        return _ablate_tensor(output, mixer_in, ablation, window)

    handle = target.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()


def _default_layer_indices(layers: Any) -> list[int]:
    attn_indices = [
        i
        for i, layer in enumerate(layers)
        if getattr(layer, "attn", None) is not None
        or getattr(layer, "kind", None) in ("attn", "mla", "parallel", "branch")
    ]
    return attn_indices if attn_indices else list(range(len(layers)))


def score_layer_kl_sensitivity(
    model: Any,
    token_batches: Iterable[Any],
    *,
    layer_indices: Iterable[int] | None = None,
    ablation: Literal["zero", "local_mean"] = "zero",
    local_window: int = 4,
) -> dict[int, float]:
    """Compute mean output KL divergence `KL(p_base || p_ablated_i)` (in nats) per layer.

    Args:
        model: Language model exposing `.layers` (sequence of blocks) and returning logits (or a
            tuple/object carrying logits) from `model(tokens)`.
        token_batches: Iterable of integer token tensors of shape `(B, T)` or `(T,)`.
        layer_indices: Optional subset of layer indices to score. Defaults to attention layers
            (or all layers if none are marked as attention).
        ablation: `"zero"` replaces the mixer output with zeros (residual intact); `"local_mean"`
            replaces it with a causal local-window mean proxy.
        local_window: Window size used when `ablation == "local_mean"`.

    Returns:
        Mapping `{layer_idx: mean_kl_nats}` sorted by `layer_idx`.
    """
    import torch
    import torch.nn.functional as F

    if ablation not in ("zero", "local_mean"):
        raise ValueError(f"Unknown ablation mode {ablation!r}; expected 'zero' or 'local_mean'")

    layers = getattr(model, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("model must expose a non-empty .layers sequence")

    if layer_indices is None:
        targets = _default_layer_indices(layers)
    else:
        targets = [int(i) for i in layer_indices]
        for idx in targets:
            if not (0 <= idx < len(layers)):
                raise ValueError(f"layer index {idx} out of range for model with {len(layers)} layers")

    params = list(model.parameters())
    device = params[0].device if params else torch.device("cpu")

    batches: list[torch.Tensor] = []
    for raw in token_batches:
        tok = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw, dtype=torch.long)
        if tok.ndim == 1:
            tok = tok.unsqueeze(0)
        if tok.ndim != 2:
            raise ValueError(f"Each token batch must have shape (B, T) or (T,), got {tuple(tok.shape)}")
        batches.append(tok.to(device=device, dtype=torch.long))
    if not batches:
        raise ValueError("token_batches must yield at least one batch")

    was_training = bool(getattr(model, "training", False))
    model.eval()
    scores: dict[int, float] = {}
    try:
        with torch.no_grad():
            base_log_probs: list[torch.Tensor] = []
            base_probs: list[torch.Tensor] = []
            for batch in batches:
                logits = _extract_logits(model(batch)).float()
                lp = F.log_softmax(logits, dim=-1)
                base_log_probs.append(lp)
                base_probs.append(lp.exp())

            for idx in targets:
                total_kl = 0.0
                with _layer_ablation_hook(layers[idx], ablation=ablation, window=local_window):
                    for batch, p_base, lp_base in zip(batches, base_probs, base_log_probs, strict=True):
                        logits_abl = _extract_logits(model(batch)).float()
                        lp_abl = F.log_softmax(logits_abl, dim=-1)
                        kl = (p_base * (lp_base - lp_abl)).sum(dim=-1).mean()
                        total_kl += max(0.0, float(kl.item()))
                scores[idx] = total_kl / len(batches)
    finally:
        model.train(was_training)

    return dict(sorted(scores.items()))


def select_kl_layout(
    kl_scores: Mapping[int, float],
    *,
    num_layers: int,
    num_attn: int,
    linear_mixer: str = "deltanet",
    attn_mixer: str = "attention",
    attn_opts: dict[str, Any] | None = None,
    linear_opts: dict[str, Any] | None = None,
    feed_forward: str | None = "swiglu",
    pin_last: bool = False,
) -> list[dict[str, Any]]:
    """Build a validated non-uniform `model.layout` from per-layer KL sensitivity scores.

    Places `attn_mixer` on the top-`num_attn` highest-KL layers (optionally pinning the last
    layer when `pin_last=True`) and `linear_mixer` on the remaining layers. Ties are broken
    deterministically by ascending layer index.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if not (0 <= num_attn <= num_layers):
        raise ValueError(f"num_attn ({num_attn}) must be between 0 and num_layers ({num_layers})")
    if pin_last and num_attn == 0:
        raise ValueError("pin_last=True requires num_attn >= 1")

    selected: set[int] = set()
    if pin_last:
        selected.add(num_layers - 1)
    remaining_needed = num_attn - len(selected)
    if remaining_needed > 0:
        ranked = sorted(
            (i for i in range(num_layers) if i not in selected),
            key=lambda i: (-float(kl_scores.get(i, 0.0)), i),
        )
        selected.update(ranked[:remaining_needed])

    layout: list[dict[str, Any]] = []
    for i in range(num_layers):
        if i in selected:
            entry: dict[str, Any] = {"mixer": attn_mixer}
            if attn_opts:
                entry.update(dict(attn_opts))
        else:
            entry = {"mixer": linear_mixer}
            if linear_opts:
                entry.update(dict(linear_opts))
        if feed_forward is not None and "feed_forward" not in entry:
            entry["feed_forward"] = feed_forward
        layout.append(entry)

    checked = components.ext_switches({"layout": layout, "feed_forward": feed_forward or "gelu"})
    return list(checked["layout"])
