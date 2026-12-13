"""Terms a model or a spec adds to the training loss beyond cross-entropy (14 November 2026, the component catalogue).

- `optim.z_loss` (PaLM; Chowdhery et al. 2022): z * mean(logsumexp(logits)^2), a pull on the softmax's normaliser so the
  logits do not drift: a steadier output at the cost of nothing else.
- a mixture of experts' balancing loss, which the model keeps (`GPTExt.aux_loss`).

`extra_loss` returns None when neither applies, so a voyage that names neither builds the loss graph it always built.
"""

from __future__ import annotations


def extra_loss(model, logits, optim: dict):
    import mlx.core as mx

    total = None
    z = float(optim.get("z_loss") or 0.0)
    if z > 0:
        # 18 November: the logits' own dtype, as train_torch.py's z-loss has been since 16 November. The fp32 cast of the
        # whole logits was a 4.3 GB tensor at the 21m's batch (the same one the cross-entropy lost), spent on a 0.0001
        # pull; logsumexp is stable in bf16. Only its (batch, time) result is widened, for the square and the mean.
        lse = mx.logsumexp(logits, axis=-1).astype(mx.float32)
        total = z * mx.mean(lse * lse)
    aux = model.aux_loss() if hasattr(model, "aux_loss") else None
    if aux is not None:
        total = aux if total is None else total + aux
    return total
