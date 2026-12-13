"""A fixed, balanced content probe: 20 held-out books per content type, never trained by any 300k arm.
Reports per-type bpb (and, when an initial model is available, excess bpb over it)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from nothingup.corpus import shards
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.evaluators.ce_bpb import book_losses
from nothingup.kernel import paths

TYPES = ("narrative", "children", "expository", "dialogue", "reference")


def _ids(path: Path) -> list[str]:
    out = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = (row.get("text") or "").strip()
            if t.startswith("local:"):
                out.append(t.split(":", 1)[1])
    return out


def _bpb(model, tok, book: str, context: int) -> tuple[float, int, int]:
    arr = shards.load(tok.id, book, tok)
    losses = book_losses(model, arr, tok.eos_id, context)
    ce = float(losses.sum()) / len(losses)
    n = len(losses)
    nbytes = tok.text_bytes(book)
    return ce * n / (nbytes * math.log(2)), n, nbytes


def evaluate(ctx: EvalContext) -> EvalResult:
    out = EvalResult()
    rows = []
    errors = []
    init_model = ctx.init_model() if callable(ctx.init_model) else ctx.init_model
    for kind in TYPES:
        p = paths.resolve(f"ships/lists/content-probe-{kind}-v0.1.csv")
        if not p.exists():
            continue
        for b in _ids(p):
            try:
                bpb, n, nbytes = _bpb(ctx.model, ctx.tokeniser, b, ctx.context)
                init = None
                if init_model is not None:
                    init, _, _ = _bpb(init_model, ctx.tokeniser, b, ctx.context)
            except Exception as e:  # a probe book whose text cannot be read is skipped, never scored as zero
                errors.append({"type": kind, "book_id": b, "error": f"{type(e).__name__}: {e}"})
                continue
            rows.append({"type": kind, "book_id": b, "bpb": bpb, "init_bpb": init, "tokens": n, "bytes": nbytes})
    for kind in TYPES:
        xs = [r for r in rows if r["type"] == kind]
        if not xs:
            continue
        out.metrics[f"content_probe/{kind}/bpb_mean"] = float(np.mean([r["bpb"] for r in xs]))
        out.metrics[f"content_probe/{kind}/books"] = float(len(xs))
        if all(r["init_bpb"] is not None for r in xs):
            out.metrics[f"content_probe/{kind}/excess_mean"] = float(np.mean([r["bpb"] - r["init_bpb"] for r in xs]))
    if errors:
        out.metrics["content_probe/errors"] = float(len(errors))
    body = json.dumps({"probe": "content-probe-v0.1", "rows": rows, "errors": errors[:10]}, ensure_ascii=False)
    out.artifacts.append({"kind": "content_probe", "path": "", "sha1": hashlib.sha1(body.encode()).hexdigest(), "text": body})
    return out
