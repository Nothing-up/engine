"""The makeup of a release (16 November 2026; Justin: "The makeup of the releases"): what a release is made of, and
why it costs what it costs.

Two panels from one payload, rendered by one island (frontend/src/components/islands/SizeMakeup.tsx):

- **Panel A, the parameter makeup.** For each size the page covers (300k, 1m, 9m, 21m, 50m): total, embedding and
  non-embedding parameters, and the share of the model that is the embedding table. Nothing here is typed by hand:
  the counts are the model's own `parameter_counts()` (thorp/models/gpt_mlx.py). A run that recorded the counts is
  preferred when its counts *are* this charter's counts (so a run of an older hull does not stand in for today's
  shape); otherwise the model is built from `registry.PRESETS` at the charter's own shape and the row says so. The
  table is one row a piece: width × vocab. At the 21m's 32,768-piece vocabulary that is 6,291,456 of 16,918,848
  parameters (37.2%).

- **Panel B, one training step's memory.** The tensors a step holds, in bytes: the weights, the logits
  (`batch_tokens` × `vocab`), dlogits, the activations across the layers, the weight gradients and AdamW's state
  (two moments plus an fp32 master); and, separately, the fp32 copy and the log-softmax intermediate the loss would
  hold if it upcast the whole batch. Every row is marked **measured** (a figure a run or its log recorded) or
  **derived** (arithmetic from the spec: `optim.batch_tokens`, `tokeniser.vocab`, `model.layers`/`width`), and every
  derived row carries the arithmetic so a reader can check it. The headline at the 21m: the weights are 33.8 MB and
  the step's logits alone are 12.9 GB — the model is not the memory.

Units (DECISIONS.md, "Memory is reported in bytes"): every memory number is in **bytes**, or a decimal multiple with
its unit written beside it (`kB` = 1e3, `MB` = 1e6, `GB` = 1e9). There are no binary MiB/GiB anywhere, and a figure
read from a run is converted once, at the edge, with the unit the run recorded it in. `mem_gb` is the ledger's metric
name for a peak the loop divided by 1e9 (`mx.get_peak_memory()` and torch's allocator both report bytes); the run's
hardware is named beside it, because `ru_maxrss` is bytes on macOS and kilobytes on Linux and a unit is never
inferred from the tool.

Run ``python -m thorp.makeup --write`` to write the JSON snapshot the page falls back to when the dashboard is older
than this module; ``python -m thorp.makeup`` prints the shape.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

S = _protocols.hook_proxy("charter_store_mod")
store = _protocols.hook_proxy("store_mod")
from nothingup.kernel.errors import NotFound  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402

# The sizes the release page covers (the ladder's five), smallest first.
SIZES = ("300k", "1m", "9m", "21m", "50m")

# A value's width in bytes, from `optim.precision`. bf16 and fp16 are two bytes; fp32 is four.
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "float32": 4}

# The feed-forward tensors a step must keep for the backward pass, in units of the model's width: the plain layer's
# one hidden (4 × width); the gated layer's gate, up and their product (3 × 8/3 × width). Everything else a block
# saves is one width a tensor.
FFN_TENSORS = {"gelu": 4, "relu2": 4, "swiglu": 8}

# The tensors every block must keep, in units of the width: the stream entering the block, ln1's output, q/k/v (3),
# the attention's output before its projection, the stream after that projection's residual, and ln2's output.
BLOCK_TENSORS = (
    ("the stream entering the block", 1),
    ("ln1's output", 1),
    ("q, k and v", 3),
    ("the attention's output before its projection", 1),
    ("the stream after the attention's residual add", 1),
    ("ln2's output", 1),
)

# thorp/train_torch.py ce_chunked(chunk: int = 4096): the rows of logits the torch loop upcasts at a time.
TORCH_CE_CHUNK_ROWS = 4096

SOURCES = [
    "thorp/models/registry.py PRESETS + GPTConfig: the shape a size is built with (layers × width)",
    "thorp/models/gpt_mlx.py parameter_counts(): the total, embedding and non-embedding count a run records",
    "fleet.runs / fleet.metric_latest model/params_total, model/params_embedding, model/params_non_embedding and mem_gb: the figures a run recorded",
    "fleet.charter_values: optim.batch_tokens, tokeniser.vocab, model.layers/width/heads, model.context, optim.precision",
    "thorp/train.py and thorp/train_torch.py: the step (batch_tokens), the loss and AdamW (two moments and an fp32 master)",
]


# ---------------------------------------------------------------- units (bytes first, decimal, never MiB)


def _decimal(n: int | float) -> str:
    """A byte count as the decimal multiple a reader can hold, with its unit written beside it."""
    n = int(n)
    if n >= 1_000_000_000_000:
        return f"{_sig(n / 1e12)} TB"
    if n >= 1_000_000_000:
        return f"{_sig(n / 1e9)} GB"
    if n >= 1_000_000:
        return f"{_sig(n / 1e6)} MB"
    if n >= 1_000:
        return f"{_sig(n / 1e3)} kB"
    return f"{n:,} B"


def _sig(x: float) -> str:
    """Three significant figures: 33.8, 12.9, 2.15, 203."""
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def human(n: int | float) -> str:
    """Every memory figure's one written form: the exact bytes, then the decimal multiple.

    '33,837,696 B (33.8 MB)'. A reader can check the arithmetic in the bytes; nobody has to guess a unit.
    """
    n = int(n)
    d = _decimal(n)
    return f"{n:,} B" if d == f"{n:,} B" else f"{n:,} B ({d})"


def percent(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- the spec a size's step is derived from


def _iso(v: Any) -> Any:
    return v.isoformat() if hasattr(v, "isoformat") else v


def _charter(size: str) -> tuple[dict, dict[str, Any]]:
    """The size's current charter version (its number, status and label) and its values, param -> value.

    A size with no charter yet (a preset only, as the fixture size in a test) is not an error here: the preset is a
    complete shape, and the payload says the shape came from the preset.
    """
    try:
        version = S.resolve_version(size, None)
        row = S.version_row(size, version)
    except KeyError:
        return {"version": None, "status": "preset", "label": "the preset"}, {}
    return {
        "version": version,
        "status": row["status"],
        "label": row["label"] or f"v{version}",
    }, S.values(size, version)


def _runs() -> list[dict]:
    """Every run of the five sizes with the counts and the peak it recorded, newest first."""
    sizes = ", ".join(f"'{s}'" for s in SIZES)
    return store.rows(
        f"select r.run_id, r.name, r.status, r.started, r.hardware, "
        f"r.spec_preset as preset, r.spec_vocab as vocab, "
        f"(select value from fleet.metric_latest m where m.run_id = r.run_id and m.name = 'model/params_total') as total, "
        f"(select value from fleet.metric_latest m where m.run_id = r.run_id and m.name = 'model/params_embedding') as embedding, "
        f"(select value from fleet.metric_latest m where m.run_id = r.run_id "
        f"  and m.name = 'model/params_non_embedding') as non_embedding, "
        f"(select value from fleet.metric_latest m where m.run_id = r.run_id and m.name = 'mem_gb') as mem_gb "
        f"from fleet.runs r "
        f"where r.spec_preset in ({sizes}) "
        f"order by r.started desc nulls last"
    )


def _log_line(run_id: str, size: str) -> str | None:
    """The run log's own `21m {'total': ...}` line, when the log is still on this machine."""
    p = paths.runs_dir() / f"{run_id}.log"
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        i = line.find(f"{size} {{")
        if i >= 0 and "'total':" in line:
            return line[i:].strip()
    return None


def _platform(hardware: Any) -> str:
    """The platform a run's peak memory was measured on, named from the hardware it records.

    `ru_maxrss` is bytes on macOS and kilobytes on Linux, and `mx.get_peak_memory()` and torch's allocator report
    bytes, so a reader is told the machine rather than left to infer the unit from the tool."""
    h = str(hardware or "")
    if "Mac" in h or "Apple" in h:
        return "macOS"
    if "NVIDIA" in h or "cuda" in h.lower() or "torch" in h.lower():
        return "CUDA"
    return "the run's platform is not named"


def _best_run(size: str, counts: dict[str, int], vocab: int, rows: list[dict]) -> dict | None:
    """The newest run whose recorded counts are exactly this shape's counts, on this vocabulary.

    Exact equality is the point: the presets moved (the deep ladder, 9 November) and old runs record older hulls, so
    a run is only this charter's run when all three counts agree. `parameter_counts()` was the recorder, so a run
    that matches is the model's own count, measured.
    """
    want = (counts["total"], counts["embedding"], counts["non_embedding"])
    ok = []
    for r in rows:
        if str(r.get("preset")) != size or r.get("total") is None:
            continue
        if int(r.get("vocab") or 0) != vocab:
            continue
        if (int(r["total"]), int(r["embedding"] or 0), int(r["non_embedding"] or 0)) != want:
            continue
        ok.append(r)
    ok.sort(key=lambda r: str(r.get("started") or ""), reverse=True)
    if not ok:
        return None
    r = ok[0]
    return {
        "name": r["name"],
        "run_id": r["run_id"],
        "status": r["status"],
        "started": _iso(r["started"]),
        "hardware": r.get("hardware"),
        "platform": _platform(r.get("hardware")),
        "log_line": _log_line(r["run_id"], size),
        "metrics": [
            "model/params_total",
            "model/params_embedding",
            "model/params_non_embedding",
            "mem_gb",
        ],
        "mem_gb": r.get("mem_gb"),
    }


def _counts(size: str, **shape: Any) -> dict[str, int]:
    """The model's own parameter count, built at this shape and kept for the process (five sizes a request)."""
    key = (size, tuple(sorted(shape.items())))
    cached = _COUNTS.get(key)
    if cached is not None:
        return cached
    model = registry.build("gpt", size, backend="mlx", **shape)
    counts = model.parameter_counts()
    _COUNTS[key] = counts
    return counts


_COUNTS: dict[tuple, dict[str, int]] = {}


def gather(
    size: str,
    *,
    values: dict[str, Any] | None = None,
    charter: dict | None = None,
    run_rows: list[dict] | None = None,
) -> dict:
    """One size's spec: its shape and its step's inputs, gathered from the charter and the ledger.

    `values`, `charter` and `run_rows` are injectable so a test can derive from a spec it holds rather than from the
    store. Nothing in the returned spec is a constant: every number is read from the charter, the preset or a run.
    """
    # a variant (21m-l3) is the size's makeup; the preset is the shape it starts from
    size = str(size).split("-")[0]
    if size not in SIZES:
        raise NotFound(f"the makeup covers {', '.join(SIZES)}; {size!r} is not one of them")
    preset = registry.PRESETS[size]
    if values is None and charter is None:
        charter, values = _charter(size)
    values = values or {}
    charter = charter or {"version": None, "status": "preset", "label": "the preset"}

    layers = int(values.get("model.layers") or preset["layers"])
    width = int(values.get("model.width") or preset["width"])
    heads = int(values.get("model.heads") or preset["heads"])
    vocab = values.get("tokeniser.vocab")
    if not vocab:
        raise NotFound(
            f"the {size} charter writes no tokeniser.vocab: a step's logits have no size without it"
        )
    batch_tokens = values.get("optim.batch_tokens")
    if not batch_tokens:
        raise NotFound(
            f"the {size} charter writes no optim.batch_tokens: a step has no size without it"
        )
    vocab, batch_tokens = int(vocab), int(batch_tokens)
    context = int(
        values.get("model.context") or preset.get("context") or registry.GPTConfig.context
    )
    positions = values.get("model.positions") or "learned"
    kv_heads = int(values.get("model.kv_heads") or 0)
    precision = values.get("optim.precision") or "bf16"
    # the hull switches the charter names; a switch it does not name is the hull's default (registry.HULL_SWITCHES)
    switches: dict[str, Any] = {}
    for k in ("loop", "feed_forward", "norm", "qk_norm", "value_residual"):
        v = values.get(f"model.{k}")
        if v is not None:
            switches[k] = int(v) if k == "loop" else v
    if values.get("model.ext"):
        switches["ext"] = values["model.ext"]
    feed_forward = str(switches.get("feed_forward") or "gelu")

    counts = _counts(
        size,
        vocab=vocab,
        context=context,
        positions=positions,
        kv_heads=kv_heads,
        layers=layers,
        width=width,
        heads=heads,
        **switches,
    )
    run = _best_run(size, counts, vocab, _runs() if run_rows is None else run_rows)
    params = {**counts, "source": "measured" if run else "preset", "run": run}

    def written(param: str, preset_value: Any) -> str:
        return (
            f"charter {charter['label']} · {param}"
            if values.get(param) is not None
            else f"the preset · {param} = {preset_value:,}"
        )

    spec = {
        "size": size,
        "charter": charter,
        "layers": layers,
        "width": width,
        "heads": heads,
        "kv_heads": kv_heads,
        "vocab": vocab,
        "batch_tokens": batch_tokens,
        "context": context,
        "positions": positions,
        "feed_forward": feed_forward,
        "precision": precision,
        "bytes_per_param": DTYPE_BYTES.get(str(precision), 2),
        "params": params,
        "from": {
            "batch_tokens": f"charter {charter['label']} · optim.batch_tokens",
            "vocab": f"charter {charter['label']} · tokeniser.vocab",
            "layers": written("model.layers", preset["layers"]),
            "width": written("model.width", preset["width"]),
            "precision": f"charter {charter['label']} · optim.precision = {precision}",
            "feed_forward": f"charter {charter['label']} · model.feed_forward = {feed_forward}"
            if values.get("model.feed_forward") is not None
            else f"the hull's default · {feed_forward}",
            "params": f"measured: the run {run['name']}"
            if run
            else "derived: the preset-built model",
        },
    }
    if run and run.get("mem_gb") is not None:
        spec["peak"] = {
            "bytes": round(float(run["mem_gb"]) * 1e9),
            "value_gb": float(run["mem_gb"]),
            "run": run["name"],
            "run_id": run["run_id"],
            "status": run["status"],
            "hardware": run.get("hardware"),
            "platform": run.get("platform"),
            "metric": "mem_gb",
        }
    else:
        spec["peak"] = None
    return spec


# ---------------------------------------------------------------- the two panels


def _mem_row(
    key: str,
    label: str,
    what: str,
    group: str,
    basis: str,
    n: int,
    arithmetic: str,
    note: str | None = None,
) -> dict:
    row = {
        "key": key,
        "label": label,
        "what": what,
        "group": group,
        "basis": basis,
        "bytes": int(n),
        "size": human(n),
        "arithmetic": arithmetic,
    }
    if note:
        row["note"] = note
    return row


def panel_a(size: str, specs: dict[str, dict]) -> dict:
    """The parameter makeup of every size the page covers, from each size's own spec."""
    rows = []
    for s in SIZES:
        sp = specs[s]
        total = int(sp["params"]["total"])
        emb = int(sp["params"]["embedding"])
        run = sp["params"].get("run")
        rows.append(
            {
                "size": s,
                "width": sp["width"],
                "vocab": sp["vocab"],
                "total": total,
                "embedding": emb,
                "non_embedding": int(sp["params"]["non_embedding"]),
                "embedding_share": round(emb / total, 4),
                "embedding_share_text": percent(emb / total),
                "source": sp["params"]["source"],
                "run": run,
                "formula": f"width × vocab = {sp['width']:,} × {sp['vocab']:,} = {emb:,}",
            }
        )
    lo = min(rows, key=lambda r: r["embedding_share"])
    hi = max(rows, key=lambda r: r["embedding_share"])
    return {
        "this_size": size,
        "rows": rows,
        "formula": "the embedding table is one row a piece: width × vocab, counted with every other parameter",
        "note": (
            "the table is a row a piece, so the vocabulary is a parameter choice and the table is what it costs: "
            f"across these five sizes it is {lo['embedding_share_text']} of the {lo['size']} and "
            f"{hi['embedding_share_text']} of the {hi['size']}. The counts are the model's own parameter_counts(); "
            "a row marked measured is a run whose recorded counts are exactly this charter's shape, a row marked "
            "preset is the preset-built model at that shape."
        ),
    }


def panel_b(sp: dict) -> dict:
    """One training step's memory, in bytes, each row measured or derived from this spec."""
    B, V = int(sp["batch_tokens"]), int(sp["vocab"])
    L, W = int(sp["layers"]), int(sp["width"])
    bpp = int(sp["bytes_per_param"])
    total = int(sp["params"]["total"])
    emb = int(sp["params"]["embedding"])
    ff = str(sp["feed_forward"])
    ffn = FFN_TENSORS.get(ff, 4)

    # the activations: one width a saved tensor, the block's six plus the feed-forward's own, plus the final stream
    per_layer = sum(w for _, w in BLOCK_TENSORS) + ffn
    arrays = L * per_layer + 1
    act = arrays * B * W * bpp
    activation_tensors = [{"name": n, "widths": w} for n, w in BLOCK_TENSORS]
    activation_tensors.append({"name": f"the {ff} feed-forward's saved tensors", "widths": ffn})
    act_arith = (
        f"{L:,} layers × {per_layer} widths "
        f"({sum(w for _, w in BLOCK_TENSORS)} for the block + {ffn} for the {ff} feed-forward) "
        f"+ 1 for the last stream = {arrays:,} widths × {B:,} tokens × {W:,} wide × {bpp} B = {act:,} B"
    )

    weights = total * bpp
    logits = B * V * bpp
    dlogits = B * V * bpp
    grads = total * bpp
    optimiser = total * 12  # AdamW: two fp32 moments and an fp32 master, 12 bytes a parameter
    cast = B * V * 4
    softmax = B * V * 4
    held = weights + logits + dlogits + act + grads + optimiser
    loss = cast + softmax
    everything = held + loss
    measured = int(sp["peak"]["bytes"]) if sp.get("peak") else None

    rows = [
        _mem_row(
            "weights",
            "the weights",
            "the model itself: total parameters in the compute dtype",
            "step",
            "derived",
            weights,
            f"{total:,} parameters × {bpp} B ({sp['precision']}) = {weights:,} B"
            + (
                f" (the count is measured: {sp['params']['run']['name']})"
                if sp["params"]["source"] == "measured"
                else ""
            ),
        ),
        _mem_row(
            "logits",
            "the logits",
            f"one row a token, one column a piece: {B:,} × {V:,}",
            "step",
            "derived",
            logits,
            f"{B:,} tokens × {V:,} pieces × {bpp} B ({sp['precision']}) = {logits:,} B",
        ),
        _mem_row(
            "dlogits",
            "dlogits",
            "the gradient of the loss against every logit, held for the backward pass",
            "step",
            "derived",
            dlogits,
            f"{B:,} tokens × {V:,} pieces × {bpp} B ({sp['precision']}) = {dlogits:,} B",
        ),
        _mem_row(
            "activations",
            "the activations",
            f"what the {L:,} blocks keep for the backward pass",
            "step",
            "derived",
            act,
            act_arith,
        ),
        _mem_row(
            "gradients",
            "the weight gradients",
            "one gradient a parameter, the same shape as the weights",
            "step",
            "derived",
            grads,
            f"{total:,} parameters × {bpp} B ({sp['precision']}) = {grads:,} B",
        ),
        _mem_row(
            "optimiser",
            "AdamW's state",
            "two moments and an fp32 master, twelve bytes a parameter",
            "step",
            "derived",
            optimiser,
            f"{total:,} parameters × 12 B (two fp32 moments + an fp32 master) = {optimiser:,} B",
        ),
        _mem_row(
            "cast",
            "the fp32 copy the loss takes",
            "the whole batch upcast: what a loss without a fused kernel holds",
            "loss",
            "derived",
            cast,
            f"{B:,} tokens × {V:,} pieces × 4 B (fp32) = {cast:,} B",
            note="the MLX loop reads the bf16 logits in place (mx.fast.cross_entropy, 16 November); the torch loop "
            f"upcasts {TORCH_CE_CHUNK_ROWS:,} rows at a time "
            f"({_decimal(TORCH_CE_CHUNK_ROWS * V * 4)} at this vocabulary) — neither holds this tensor in full",
        ),
        _mem_row(
            "logsoftmax",
            "the log-softmax intermediate",
            "the second whole-batch fp32 array the loss computes",
            "loss",
            "derived",
            softmax,
            f"{B:,} tokens × {V:,} pieces × 4 B (fp32) = {softmax:,} B",
            note="the fused cross-entropy never materialises it; it is the row the 16 November change removed",
        ),
    ]
    if measured is not None:
        peak = sp["peak"]
        rows.append(
            _mem_row(
                "measured",
                "the step, as a run measured it",
                "the peak the run's own loop recorded at a step, on the machine it names",
                "measured",
                "measured",
                measured,
                f"{peak['value_gb']:.8f} GB × 1e9 = {measured:,} B",
                note=(
                    f"the run {peak['run']} recorded mem_gb {peak['value_gb']:.2f} GB at step 1; its status is "
                    f"{peak['status']}. mem_gb is the loop's own peak divided by 1e9 after converting at the edge: "
                    "mx.get_peak_memory() and torch's allocator report bytes, and ru_maxrss is bytes on macOS and "
                    "kilobytes on Linux. The hardware it names: "
                    f"{peak['hardware'] or 'the run does not name it'} ({peak['platform']})."
                ),
            )
        )

    family = logits + dlogits + cast + softmax
    ratio = round(family / weights) if weights else 0
    line = (
        f"the weights are {_decimal(weights)}. One step's logits — the {B:,} × {V:,} tensors, their gradient and "
        f"the loss's two fp32 working copies — are {_decimal(family)}, {ratio:,} times the model. The whole step is "
        f"{_decimal(everything)}."
    )
    if measured is not None:
        line += f" The step measured {_decimal(measured)}" + (
            f" and the run died of it ({sp['peak']['status']})."
            if "OutOfMemory" in str(sp["peak"]["status"])
            else "."
        )

    return {
        "inputs": {
            "batch_tokens": {"value": B, "from": sp["from"]["batch_tokens"]},
            "vocab": {"value": V, "from": sp["from"]["vocab"]},
            "layers": {"value": L, "from": sp["from"]["layers"]},
            "width": {"value": W, "from": sp["from"]["width"]},
            "precision": {"value": sp["precision"], "bytes": bpp, "from": sp["from"]["precision"]},
            "feed_forward": {"value": ff, "from": sp["from"]["feed_forward"]},
            "params": {
                "total": total,
                "embedding": emb,
                "source": sp["params"]["source"],
                "from": sp["from"]["params"],
            },
            "charter": sp["charter"],
            "run": sp["params"].get("run"),
        },
        "activation": {
            "arrays": activation_tensors,
            "per_layer": per_layer,
            "total_arrays": arrays,
            "bytes": act,
            "size": human(act),
        },
        "rows": rows,
        "totals": {
            "step": held,
            "step_size": human(held),
            "step_short": _decimal(held),
            "loss": loss,
            "loss_size": human(loss),
            "loss_short": _decimal(loss),
            "all": everything,
            "all_size": human(everything),
            "all_short": _decimal(everything),
            "measured": measured,
            "measured_size": human(measured) if measured is not None else None,
            "measured_short": _decimal(measured) if measured is not None else None,
        },
        "headline": {
            "weights": {"bytes": weights, "size": human(weights), "short": _decimal(weights)},
            "logits_family": {"bytes": family, "size": human(family), "short": _decimal(family)},
            "step": {"bytes": everything, "size": human(everything), "short": _decimal(everything)},
            "measured": {"bytes": measured, "size": human(measured), "short": _decimal(measured)}
            if measured is not None
            else None,
            "ratio": ratio,
            "line": line,
        },
        "note": (
            "the loss's two fp32 working copies are shown because they are the cost a step pays for a whole-batch "
            "cross-entropy: both loops now bound them, so the derived total is the arithmetic of the full batch, not "
            "a claim about the kernel. The measured row is the run's own figure and includes the kernels' buffers, "
            "which no arithmetic here does."
        ),
        "size": sp["size"],
    }


def render(size: str, specs: dict[str, dict]) -> dict:
    """The payload for one size: Panel A for the five sizes, Panel B for this one. Pure: no store, no clock."""
    return {
        "size": size,
        "panel_a": panel_a(size, specs),
        "panel_b": panel_b(specs[size]),
        "sources": list(SOURCES),
    }


def payload(size: str) -> dict:
    """The live payload: gather every covered size's spec (Panel A needs all five), then render this one."""
    size = str(size).split("-")[0]
    if size not in SIZES:
        raise NotFound(f"the makeup covers {', '.join(SIZES)}; {size!r} is not one of them")
    specs = {s: gather(s) for s in SIZES}
    out = render(size, specs)
    out["spec"] = specs[size]
    return out


# ---------------------------------------------------------------- the page's fallback snapshot


SNAPSHOT = Path(__file__).resolve().parents[3] / "frontend" / "src" / "data" / "makeup.json"


def snapshot() -> dict:
    """The payloads as the page ships them: every figure generated, stable key order, so the file is diffable."""
    specs = {s: gather(s) for s in SIZES}
    return {
        "sizes": list(SIZES),
        "specs": specs,
        "presets": {s: render(s, specs) for s in SIZES},
        "sources": list(SOURCES),
    }


def rebuild(stored: dict) -> dict:
    """Re-derive every panel from the snapshot's own specs. The test holds the checked-in file to this."""
    specs = stored["specs"]
    return {
        "sizes": list(stored["sizes"]),
        "specs": specs,
        "presets": {s: render(s, specs) for s in stored["sizes"]},
        "sources": list(stored["sources"]),
    }


def write(path: str | Path | None = None) -> Path:
    p = Path(path) if path else SNAPSHOT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description="the makeup of the releases")
    ap.add_argument(
        "--write",
        nargs="?",
        const=str(SNAPSHOT),
        help="write the JSON snapshot the page falls back to",
    )
    ap.add_argument("--json", action="store_true", help="print one size's payload (with --preset)")
    ap.add_argument("--preset", default="21m", help="the size --json prints")
    a = ap.parse_args()
    if a.write:
        print(write(a.write))
        return
    if a.json:
        print(json.dumps(payload(a.preset), indent=1, sort_keys=True))
        return
    for s in SIZES:
        d = payload(s)
        a_ = {r["size"]: r for r in d["panel_a"]["rows"]}[s]
        b = d["panel_b"]
        print(
            f"{s}: {a_['total']:,} parameters ({a_['embedding_share_text']} in the table, "
            f"{a_['source']}); one step {b['totals']['all_size']}"
            + (f", measured {b['totals']['measured_size']}" if b["totals"]["measured"] else "")
        )


if __name__ == "__main__":
    main()
