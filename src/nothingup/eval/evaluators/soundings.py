"""Soundings: what each layer does to a passage on its way up the stack (2026-11-07, Justin).

The sieves measure training (how each layer's weights were pushed, moved and steered); soundings
measure reading. A passage enters as embeddings, and every layer adds its attention half's write and
then its feed-forward half's write to the stream. At each depth we take a sounding:

- **bpb** (`soundings/layer_<k>/bpb`): the guess the model would make if it stopped here: the stream
  after layer k (k = 0 is the embeddings alone) through the final LayerNorm and the output, scored
  in bits per byte on the next piece (the "logit lens"). The last layer's is the model's own score.
  How much each layer lowers it is how much that layer adds to the guess.
- **write** (`soundings/layer_<i>/attn_write`, `mlp_write`): how hard each half writes: the size of
  its contribution over the size of the stream it read (both as root-mean-square per position).
- **turn** (`soundings/layer_<i>/attn_turn`, `mlp_turn`): which way it writes: 1 minus the cosine
  between its contribution and the stream it read. 0 pushes the stream further the way it already
  points, 1 writes at right angles (new information), 2 pushes it back.

Measured on the same SEQS real passages of a Forgotten Tome as the stars, every eval step it is
asked for. Artifact `soundings`: all of the above as lists by layer.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.stars import passages
from nothingup.kernel.models import ops


def _rms(x):
    import mlx.core as mx

    return mx.sqrt((x * x).mean(axis=-1))


def _cos(a, b):
    import mlx.core as mx

    return (a * b).sum(axis=-1) / (mx.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1)) + 1e-9)


def _held_out_passages(ctx: EvalContext) -> np.ndarray | None:
    from nothingup.corpus import shards
    from nothingup.eval.evaluators.nevermore import LENGTH, SEQS

    books = [b for ids in ctx.sets.values() for b in ids]
    if not books:
        return None
    arr = np.asarray(shards.load(ctx.tokeniser.id, books[0], ctx.tokeniser))
    n = min(2 * LENGTH, ctx.context - 1, len(arr) - 1)
    starts = np.linspace(0, len(arr) - n - 1, SEQS).astype(int)
    return np.stack(
        [np.concatenate([[ctx.tokeniser.eos_id], arr[s : s + n]]) for s in starts]
    ).astype(np.int32)



# the control tokens the marked deck declares (thorp.tokeniser, SOP v0.0.6): each is an embedding row, so a
# residual can be projected onto the direction that means "a premise starts here" or "an answer starts here"
CONTROL = {"premise": "<|premise|>", "conclusion": "<|conclusion|>", "question": "<|question|>",
           "answer": "<|answer|>", "end": "<|end|>", "sep": "<|sep|>"}


def _probe_mlx(model, tok, h, targets, rec):
    """Project a residual (batch, time, width) onto the control tokens' embeddings and the next token's
    unembedding row: the first says which structural direction the stream points at, the second how far it
    has committed to the piece it must predict."""
    import mlx.core as mx
    try:
        E = model.tok.weight
    except AttributeError:
        return
    def cos(a, b):
        return (a * b).sum(-1) / (mx.sqrt((a * a).sum(-1) * (b * b).sum(-1)) + 1e-9)
    for key, sym in CONTROL.items():
        try:
            i = tok.sp.piece_to_id(sym)
        except Exception:
            continue
        if i is None or i < 0 or i == tok.sp.unk_id():
            continue
        rec.setdefault(f"probe_{key}", []).append(float(cos(h, E[i]).mean()))
    u = E[targets]
    rec.setdefault("next_commit", []).append(float(cos(h, u).mean()))


def _probe_torch(model, tok, h, targets, rec):
    import torch
    try:
        E = model.tok.weight
    except AttributeError:
        return
    def cos(a, b):
        return (a * b).sum(-1) / (torch.sqrt((a * a).sum(-1) * (b * b).sum(-1)) + 1e-9)
    for key, sym in CONTROL.items():
        try:
            i = tok.sp.piece_to_id(sym)
        except Exception:
            continue
        if i is None or i < 0 or i == tok.sp.unk_id():
            continue
        rec.setdefault(f"probe_{key}", []).append(float(cos(h, E[i]).float().mean()))
    u = E[targets]
    rec.setdefault("next_commit", []).append(float(cos(h, u).float().mean()))

def _sound_mlx(model, tok, nat: np.ndarray, targets: np.ndarray, nbytes: int) -> dict:
    import mlx.core as mx
    import mlx.nn as nn

    x_in = mx.array(nat[:, :-1])
    y = mx.array(targets)
    T = x_in.shape[1]
    x = model.embed(x_in) if hasattr(model, "embed") else model.tok(x_in) + model.pos(mx.arange(T))

    def bits(h) -> float:
        logits = model.tok.as_linear(model.ln_f(h)).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, y, reduction="sum")
        mx.eval(ce)
        return ce.item() / math.log(2) / nbytes

    rec = {"bpb": [bits(x)], "attn_write": [], "mlp_write": [], "attn_turn": [], "mlp_turn": []}
    _probe_mlx(model, tok, x, y, rec)
    for b in model.layers:
        a = b.attn(b.ln1(x))
        rec["attn_write"].append((_rms(a) / (_rms(x) + 1e-9)).mean())
        rec["attn_turn"].append((1 - _cos(a, x)).mean())
        x1 = x + a
        m = b.mlp(b.ln2(x1))
        rec["mlp_write"].append((_rms(m) / (_rms(x1) + 1e-9)).mean())
        rec["mlp_turn"].append((1 - _cos(m, x1)).mean())
        x = x1 + m
        _probe_mlx(model, tok, x, y, rec)
        rec["bpb"].append(bits(x))
    for k in ("attn_write", "mlp_write", "attn_turn", "mlp_turn"):
        vals = mx.stack(rec[k]).astype(mx.float32)  # the model may compute in bf16
        mx.eval(vals)
        rec[k] = [float(v) for v in np.array(vals)]
    return rec


def _sound_torch(model, tok, nat: np.ndarray, targets: np.ndarray, nbytes: int) -> dict:
    """_sound_mlx in PyTorch, on the torch GPT (the same blocks and names)."""
    import torch

    def rms(x):
        return torch.sqrt((x * x).mean(dim=-1))

    def cos(a, b):
        return (a * b).sum(dim=-1) / (torch.sqrt((a * a).sum(dim=-1) * (b * b).sum(dim=-1)) + 1e-9)

    was = model.training
    model.eval()
    with torch.no_grad():
        x_in = model._tokens(nat[:, :-1])
        y = model._tokens(targets)
        x = model.embed(x_in)

        def bits(h) -> float:
            logits = model.lens(h).float()
            ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="sum")
            return ce.item() / math.log(2) / nbytes

        rec = {"bpb": [bits(x)], "attn_write": [], "mlp_write": [], "attn_turn": [], "mlp_turn": []}
        _probe_torch(model, tok, x, y, rec)
        for b in model.layers:
            a = b.attn(b.ln1(x))
            rec["attn_write"].append(float((rms(a) / (rms(x) + 1e-9)).float().mean()))
            rec["attn_turn"].append(float((1 - cos(a, x)).float().mean()))
            x1 = x + a
            m = b.mlp(b.ln2(x1))
            rec["mlp_write"].append(float((rms(m) / (rms(x1) + 1e-9)).float().mean()))
            rec["mlp_turn"].append(float((1 - cos(m, x1)).float().mean()))
            x = x1 + m
            _probe_torch(model, tok, x, y, rec)
            rec["bpb"].append(bits(x))
    model.train(was)
    return rec


def _plain_stack(model) -> bool:
    """Whether every layer is a pre-norm attention sublayer and a feed-forward, walked once, with the embedding's own
    head: the stack the sounding reads. Since 29 November every GPT is the extended model (gpt_mlx.GPT is GPTExt), so
    having `attention_layers` no longer says a hull is extended (2 December: until then soundings read nothing at all);
    the layers themselves say it."""
    if not hasattr(model, "attention_layers"):
        return True  # the old hull
    if getattr(model, "factorised", False) or getattr(model, "untied", False) or getattr(model, "unet", False):
        return False
    if getattr(model, "attn_res", False):
        # block attention residuals (3 December): there is no one stream to add each sublayer to, so the by-hand walk
        # below would read a model the ship is not (0.16 bits at the last layer against a true 0.01 on a trained toy)
        return False
    if hasattr(model, "stack") and len(model.stack()) != len(model.layers):
        return False  # shared or looped layers
    return all(getattr(b, "kind", "attn") == "attn" and getattr(b, "place", "pre") == "pre" and b.attn is not None
               and b.mlp is not None and not getattr(b, "branch_attns", None)
               and not getattr(b.attn, "value_residual", False) for b in model.layers)  # fmt: skip


def evaluate(ctx: EvalContext) -> EvalResult:
    model, tok = ctx.model, ctx.tokeniser
    if not all(hasattr(model, a) for a in ("tok", "layers", "ln_f")):
        return EvalResult()
    if not _plain_stack(model):  # an extended hull (14 November) whose layers are not all attention and feed-forward
        return EvalResult()  # soundings reads what an attention sublayer and a feed-forward sublayer write: said by being empty
    nat = passages(tok, ctx.context)
    if nat is None:  # no Forgotten Tome here (a test library): sound the run's own held-out books
        nat = _held_out_passages(ctx)
    if nat is None:
        return EvalResult()
    from nothingup.eval.evaluators.bpb_split import piece_bytes

    pb = piece_bytes(tok)
    targets = nat[:, 1:]
    nbytes = sum(len(pb[t]) for t in targets.ravel()) or 1
    sound = _sound_torch if ops.is_torch(model) else _sound_mlx
    rec = sound(model, tok, nat, targets, nbytes)
    metrics = {f"soundings/layer_{k}/bpb": v for k, v in enumerate(rec["bpb"])}
    for k in ("attn_write", "mlp_write", "attn_turn", "mlp_turn"):
        metrics.update({f"soundings/layer_{i}/{k}": v for i, v in enumerate(rec[k])})
    for k, vs in rec.items():
        if k.startswith("probe_") or k == "next_commit":
            metrics.update({f"soundings/layer_{i}/{k}": v for i, v in enumerate(vs)})
    text = json.dumps(
        {"layers": len(model.layers), **{k: [round(v, 5) for v in vs] for k, vs in rec.items()}}
    )
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "soundings",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
