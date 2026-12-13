"""Expert use in a mixture of experts (14 November 2026, the component catalogue): of the pieces a model reads, the share each
expert was sent, layer by layer, so a router that has collapsed onto one expert or left one dead is seen, not guessed.

Reads the first held-out book of the first set (the same text at every evaluation) in windows of the context, and the model's
`moe_use()` after each. Metrics, for each layer with experts:
  moe/layer<i>/max_share   the busiest expert's share of the routed pieces (1/experts is even; 1.0 is collapsed)
  moe/layer<i>/entropy     the routing's entropy as a share of the most it could have (1.0 is even)
  moe/layer<i>/dead        how many experts were sent under a tenth of an even share
A model with no experts (every ship before this) gives nothing. Either backend's model (the CUDA one since 3 December).
"""

from __future__ import annotations

import math

import numpy as np

from nothingup.corpus import shards
from nothingup.eval.evaluators import EvalContext, EvalResult


def evaluate(ctx: EvalContext) -> EvalResult:
    out = EvalResult()
    model = ctx.model
    if not hasattr(model, "moe_use"):
        return out
    from nothingup.kernel.models import ops

    torch_model = ops.is_torch(model)
    if torch_model and not model.has_aux():  # the CUDA model has moe_use whether or not it has experts
        return out

    book = next((b for ids in ctx.sets.values() for b in ids), None)
    if book is None:
        return out
    arr = np.asarray(shards.load(ctx.tokeniser.id, book, ctx.tokeniser), dtype=np.int32)
    n = max(1, min(8, len(arr) // ctx.context))
    if len(arr) < ctx.context:
        return out
    windows = arr[: n * ctx.context].reshape(n, ctx.context)
    if torch_model:  # the CUDA model (3 December): the same windows, the shares from its `use` buffers
        with ops._reading(model) as torch:
            model(torch.as_tensor(windows, device=model.device).long())
    else:
        import mlx.core as mx

        mx.eval(model(mx.array(windows)))
    for i, share in model.moe_use().items():
        s = np.asarray(share, dtype=np.float64)
        tot = s.sum()
        if tot <= 0:
            continue
        p = s / tot
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(len(p))) if len(p) > 1 else 1.0
        out.metrics[f"moe/layer{i}/max_share"] = float(p.max())
        out.metrics[f"moe/layer{i}/entropy"] = ent
        out.metrics[f"moe/layer{i}/dead"] = float((p < 0.1 / len(p)).sum())
    return out
