"""Grow a trained smaller model into a bigger one that starts out predicting exactly what the smaller
one did (2026-11-07; DECISIONS.md, "Seeding"). For the keel into the pilot (300k into 1m) and,
when widths are whole multiples, any class into a bigger one with the same head size, vocabulary
and context.

- Width (D to r x D): every number in the residual stream is duplicated r times, [x, x], so every
  LayerNorm sees the same mean and variance. Weights that read the stream are tiled and divided by
  r (W' [x, x] = W x); weights that write to it are tiled along their output, so they write [y, y].
  The final LayerNorm's weight is divided by r, so the tied output (the embedding, tiled) gives the
  same logits.
- Heads (same head size): the smaller model's heads become the first heads of each layer; the new
  heads keep their fresh initial weights, but their columns of the output projection start at zero,
  so they add nothing until they learn to.
- Feed-forward units likewise: the old units first, the new ones with zero output columns.
- Layers: the smaller model's layers become the bottom layers; the new layers on top start as
  pass-throughs (their attention output projection and feed-forward output at zero).

`grow` returns the new weights and an inherit mask (1 where a weight came from the smaller model,
0 where it is new), which training uses to freeze or slow the inherited part.
"""

from __future__ import annotations

import re

import numpy as np

# The weight names `grow` below knows how to carry: the old hull's, and no others (SwiGLU's mlp.gate, QK-norm's
# q_norm/k_norm, Mamba/DeltaNet's ssm.*/delta.*, vmix, skip_w, an untied head and the factorised embeddings are not here).
CARRIED = re.compile(
    r"^(tok\.weight|pos\.weight|ln_f\.weight"
    r"|layers\.\d+\.(ln1\.weight|ln2\.weight|attn\.qkv\.weight|attn\.proj\.weight|mlp\.up\.weight|mlp\.down\.weight))$"
)


def uncarried(weights: dict) -> list[str]:
    """The names in `weights` that `grow` does not know how to carry (empty for an old-hull model)."""
    return sorted(k for k in weights if not CARRIED.match(k))


def inherit(src: dict, src_cfg, dst: dict, dst_cfg) -> tuple[dict, dict]:
    """The seed's weights as the new model's: (new weights, inherit mask), as `grow` returns them.

    18 November (the audit, 1.2): `grow` copies only the old hull's names, so a seed on a newer hull (a SwiGLU gate, QK-norm,
    a Mamba mixer...) grown into a model of the very same shape inherited 62.9% of its weights and left the rest at their
    random start (the 300k legs c14 to c19 began at a loss of 13.5, against 2.9 to 4.6 for a leg that inherited it all);
    a seed with no `attn.qkv` died with a KeyError. Now:
      - the same layers, width and heads and the very same weight names and shapes: the seed is loaded whole, the mask all
        ones, no growth (a bigger model's growth is the only thing that needs the old names);
      - otherwise a seed with any weight `grow` cannot carry is refused, naming them."""
    same_shape = (src_cfg.layers, src_cfg.width, src_cfg.heads) == (dst_cfg.layers, dst_cfg.width, dst_cfg.heads)
    if same_shape and src.keys() == dst.keys() and all(src[k].shape == dst[k].shape for k in src):
        return (
            {k: np.array(src[k], dtype=dst[k].dtype) for k in dst},
            {k: np.ones_like(dst[k]) for k in dst},
        )
    bad = uncarried(src)
    if bad:
        raise ValueError(
            f"seeded_from: the seed has weights that growth cannot carry into a model of another shape or hull "
            f"({', '.join(bad[:6])}{', ...' if len(bad) > 6 else ''}): growth copies only the plain hull's tok, pos, "
            f"ln, attn.qkv/proj and mlp.up/down. Seed from a run of this exact shape and hull, or from a plain-hull seed"
        )
    # and the new model must be the plain hull's shape where growth writes (a gated feed-forward or a head size of its
    # own would otherwise end in a numpy broadcasting error)
    D = dst_cfg.width
    want = {"tok.weight": (dst_cfg.vocab, D), "ln_f.weight": (D,)}
    if "pos.weight" in src:
        want["pos.weight"] = (dst_cfg.context, D)
    for i in range(dst_cfg.layers):
        p = f"layers.{i}."
        want |= {p + "ln1.weight": (D,), p + "ln2.weight": (D,), p + "attn.qkv.weight": (3 * D, D),
                 p + "attn.proj.weight": (D, D), p + "mlp.up.weight": (4 * D, D), p + "mlp.down.weight": (D, 4 * D)}
    for k, shape in want.items():
        if k not in dst or tuple(dst[k].shape) != shape:
            have = tuple(dst[k].shape) if k in dst else "absent"
            raise ValueError(
                f"seeded_from: this model's {k} is {have}, not the plain hull's {shape} that growth writes into"
            )
    return grow(src, src_cfg, dst, dst_cfg)


def _tile_in(w: np.ndarray, r: int) -> np.ndarray:
    return np.tile(w, (1, r)) / r  # (out, in) -> (out, r*in), reads [x]*r as x


def _tile_out(w: np.ndarray, r: int) -> np.ndarray:
    return np.tile(w, (r, 1)) if w.ndim == 2 else np.tile(w, r)  # writes y as [y]*r


def grow(src: dict, src_cfg, dst: dict, dst_cfg) -> tuple[dict, dict]:
    """src, dst: flat {name: np.ndarray} weights (dst is the bigger model's fresh initialisation).
    cfgs: GPTConfig-like with layers, width, heads, vocab, context."""
    D1, D2 = src_cfg.width, dst_cfg.width
    if D2 % D1:
        raise ValueError(f"width {D2} is not a whole multiple of {D1}")
    hd1, hd2 = D1 // src_cfg.heads, D2 // dst_cfg.heads
    if hd1 != hd2 or src_cfg.vocab != dst_cfg.vocab or src_cfg.context != dst_cfg.context:
        raise ValueError("seeding needs the same head size, vocabulary and context")
    if dst_cfg.layers < src_cfg.layers:
        raise ValueError("the bigger model needs at least as many layers")
    r = D2 // D1
    out = {k: v.copy() for k, v in dst.items()}
    mask = {k: np.zeros_like(v) for k, v in dst.items()}

    def put(name: str, value: np.ndarray, region: tuple):
        out[name][region] = value
        mask[name][region] = 1.0

    put("tok.weight", _tile_out(src["tok.weight"].T, r).T, (slice(None), slice(None)))
    if "pos.weight" in src:  # rotary positions have no table to carry
        put("pos.weight", _tile_out(src["pos.weight"].T, r).T, (slice(None), slice(None)))
    put("ln_f.weight", _tile_out(src["ln_f.weight"], r) / r, (slice(None),))
    H = 4 * D1  # feed-forward units in the smaller model
    for i in range(dst_cfg.layers):
        p = f"layers.{i}."
        if i >= src_cfg.layers:  # a new layer on top: a pass-through to begin with
            out[p + "attn.proj.weight"][:] = 0.0
            out[p + "mlp.down.weight"][:] = 0.0
            continue
        for ln in ("ln1", "ln2"):
            put(p + f"{ln}.weight", _tile_out(src[p + f"{ln}.weight"], r), (slice(None),))
        qkv = src[p + "attn.qkv.weight"]  # (3*D1, D1): q, k, v blocks
        for b in range(3):
            block = _tile_in(qkv[b * D1 : (b + 1) * D1], r)  # (D1, D2): the old heads
            put(p + "attn.qkv.weight", block, (slice(b * D2, b * D2 + D1), slice(None)))
        proj = src[p + "attn.proj.weight"]  # (D1, D1): heads -> stream
        out[p + "attn.proj.weight"][:, D1:] = 0.0  # the new heads write nothing at first
        put(p + "attn.proj.weight", _tile_out(proj, r), (slice(None), slice(0, D1)))
        up = src[p + "mlp.up.weight"]  # (4*D1, D1)
        put(p + "mlp.up.weight", _tile_in(up, r), (slice(0, H), slice(None)))
        down = src[p + "mlp.down.weight"]  # (D1, 4*D1)
        out[p + "mlp.down.weight"][:, H:] = 0.0  # the new units write nothing at first
        put(p + "mlp.down.weight", _tile_out(down, r), (slice(None), slice(0, H)))
    return out, mask
