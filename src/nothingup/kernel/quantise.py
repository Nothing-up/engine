"""Quantise a voyage's weights and read what the squeeze costs (18 November)

Justin: "shouldnt we add a quantiserr?" — asked after the LittleLamb comparison, whose headline is a Qwen3-0.6B
squeezed to 290M by CompactifAI. This is the honest small-scale version: MLX's own quantisation
(`mlx.nn.quantize`, which turns every `nn.Linear` into a `QuantizedLinear`), the size it saves, and a re-reading of
the same held-out set with the squeezed weights.

What it is and is not: it is post-training quantisation of our own checkpoint, so the voyage, the tokeniser, the
data and the evaluator are the ones that already produced the reading — the only thing that changes is the
precision the numbers are held in. It is **not** CompactifAI: no tensor-network decomposition, no retraining
budget, no low-rank factorisation. A reading from here says what a *precision* cut costs, which is one of the terms
CompactifAI attacks, not the whole of it.

    thorp quantise <run> --bits 8            quantise the latest checkpoint and say the size it saves
    thorp quantise <run> --bits 8 --read     ... and re-read the held-out set with the squeezed weights
"""

from __future__ import annotations

import json
from typing import Any


def _bytes(tree) -> int:
    """The bytes an MLX parameter tree occupies in its own dtypes (a quantised layer carries its scales and biases)."""
    from mlx.utils import tree_flatten

    total = 0
    for _name, arr in tree_flatten(tree):
        total += int(getattr(arr, "nbytes", 0))
    return total


def _find(run: str):
    from nothingup.kernel import protocols
    from nothingup.kernel import train_mlx as train

    spec_of = protocols.require_hook("ledger_mod")().spec_of

    row = train.reader().find_run(run)
    if not row:
        raise LookupError(f"no run {run}")
    spec, rid = spec_of(row), row["run_id"]
    ckpt = train.latest_checkpoint(rid)
    if ckpt is None:
        raise LookupError(f"run {rid} has no checkpoint to quantise")
    return spec, rid, ckpt


def quantise(run: str, bits: int = 8, group_size: int = 16, log=print) -> dict:
    """Quantise a run's latest checkpoint, keep the weights, and report the size before and after."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from nothingup.kernel import paths
    from nothingup.kernel import train_mlx as train

    spec, rid, ckpt = _find(run)
    prep = train.prepare(spec, log=lambda *_: None, known=True, sailed=rid)
    assert prep.tokeniser is not None
    model: Any = train.scoring_model(spec, prep.tokeniser.vocab_size, ckpt)
    before = _bytes(model.parameters())
    try:
        nn.quantize(model, group_size=group_size, bits=bits)
    except Exception as e:  # noqa: BLE001 - the width must divide by the group size: say it, do not guess
        raise ValueError(f"cannot quantise {rid[:12]} to {bits} bit at group size {group_size}: {e}") from e
    after = _bytes(model.parameters())
    dest = paths.data_dir() / "quantise" / f"{rid}-{bits}bit-g{group_size}"
    dest.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dest / "model.safetensors"), dict(tree_flatten(model.parameters())))
    meta = {
        "run": rid,
        "name": spec.get("name"),
        "bits": bits,
        "group_size": group_size,
        "bytes_before": before,
        "bytes_after": after,
        "squeeze": round(1 - after / before, 4) if before else None,
        "path": str(dest),
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"quantised {rid[:12]} to {bits} bit (group {group_size}): {before:,} → {after:,} bytes "
        f"({meta['squeeze'] * 100:.1f}% smaller)")
    return meta


def read(run: str, bits: int = 8, group_size: int = 16, evaluator_names: list[str] | None = None, log=print) -> dict:
    """Read the held-out set with the quantised weights, using the same evaluators as the voyage's own reading."""
    import mlx.nn as nn

    from nothingup.kernel import paths, protocols
    from nothingup.kernel import train_mlx as train

    ev = protocols.require_hook("evaluators_mod")()

    spec, rid, ckpt = _find(run)
    dest = paths.data_dir() / "quantise" / f"{rid}-{bits}bit-g{group_size}"
    # the same weights, quantised in memory: the reading does not depend on the saved copy (which is there for the
    # size and for a deployment), and a save/load round trip was reading keys the builder does not have (18 November)
    prep = train.prepare(spec, log=lambda *_: None, known=True, sailed=rid)
    assert prep.tokeniser is not None
    model: Any = train.scoring_model(spec, prep.tokeniser.vocab_size, ckpt)
    nn.quantize(model, group_size=group_size, bits=bits)
    step = json.loads((ckpt / "state.json").read_text())["step"]
    names = evaluator_names or list((spec.get("eval") or {}).get("evaluators") or ["ce_bpb"])
    ctx = ev.EvalContext(
        run_id=rid,
        step=step,
        model=model,
        tokeniser=prep.tokeniser,
        context=spec["model"]["context"],
        sets=prep.eval_sets,
        languages=getattr(prep, "languages", {}),
        recipe=prep.recipe,
        options=(spec.get("eval") or {}).get("options") or {},
    )
    out = {}
    for name in names:
        mod = ev.get(name)
        res = mod(ctx) if callable(mod) else mod.evaluate(ctx)
        out[name] = getattr(res, "metrics", res)
        log(f"{name}: {out[name]}")
    (dest / "readings.json").write_text(json.dumps({"run": rid, "bits": bits, "readings": out}, indent=1, default=str))
    return {"run": rid, "bits": bits, "readings": out}
