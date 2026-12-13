"""A hierarchical recurrent core, and its flat twin (TRM), with the switches an HRM test needs (16 November 2026).

The charter row is `model.core: hierarchical-recurrent`. This is the model side of it, and it now carries the switches
`ships/plans/hrm-trm-voyages.md` says an HRM/TRM test cannot be run without:

- `high_layers`/`high_width` and `low_layers`/`low_width` — the two modules' own shapes, not one shared width.
- `cycles` (how many times the slow module thinks per segment) and `steps` (how many times the fast one works per cycle).
- `reset` — the fast state reset at each cycle (HRM), or carried through it.
- `one_step_grad` — the slow state detached between cycles, so the gradient does not run back through the planning.
- `deep_supervision` — a prediction at every segment, or only at the end. The paper's ablation credits this, not the
  hierarchy, with most of the result, so it has to be a switch and not an assumption.

And `kind`: `hrm` is the two-module hierarchy; `trm` is one module iterated, with no slow/fast split. The pair is the
comparison the plan asks for.

Two corrections to the first version, both from the arm's negative result (the report recurrent-arm-2026-11-16 in metasystem.s4_reports):

- **A segment is no longer mean-pooled.** Averaging it to one vector destroyed within-segment position, which is why the
  core could not do even a counting task. A small token-level recurrence now reads the segment in order and its final
  state is the summary.
- **Deep supervision is really used.** The first arm trained only the final readout; `loss()` now takes a prediction at
  every segment, which is the method.

Still not wired into `thorp/train.py`: no voyage can sail a core yet, so the catalogue's component stays `planned`.
`scripts/train_recurrent_arc.py` is the harness it runs under.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class RecurrentConfig:
    """A core's shape. `width` is the shared state; the two modules may widen it."""

    width: int = 64
    vocab: int = 16
    segments: int = 4
    seg_len: int = 4
    kind: str = "hrm"  # hrm: slow and fast modules; trm: one module, iterated
    high_layers: int = 1
    low_layers: int = 1
    high_width: int | None = None
    low_width: int | None = None
    cycles: int = 2  # the slow module's passes over a segment
    steps: int = 4   # the fast module's passes per cycle
    reset: bool = True
    one_step_grad: bool = False
    deep_supervision: bool = True

    def __post_init__(self):
        if self.kind not in ("hrm", "trm"):
            raise ValueError(f"a core is hrm or trm, not {self.kind!r}")
        if min(self.width, self.high_width or self.width, self.low_width or self.width) < 4:
            raise ValueError("every width must be at least 4")
        if self.segments < 1 or self.seg_len < 1:
            raise ValueError("a core needs at least one segment of at least one token")
        if self.cycles < 1 or self.steps < 1:
            raise ValueError("cycles and steps are at least 1")
        if self.high_layers < 1 or self.low_layers < 1:
            raise ValueError("each module needs at least one layer")


def _mlp(width: int, layers: int) -> list[nn.Linear]:
    return [nn.Linear(width, width) for _ in range(layers)]


class RecurrentCore(nn.Module):
    """Walk the segments once. Each segment is read in token order; the slow module plans, the fast one works."""

    def __init__(self, cfg: RecurrentConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        hw, lw = cfg.high_width or d, cfg.low_width or d
        self.embed = nn.Embedding(cfg.vocab, d)
        # the within-segment recurrence: the summary is the state after the segment's last token, so order is kept
        self.cell = nn.Linear(d, d)
        self.cell_h = nn.Linear(d, d)
        self.cell_norm = nn.LayerNorm(d)
        # the slow module
        self.high_in = nn.Linear(d, hw) if hw != d else None
        self.high = _mlp(hw, cfg.high_layers)
        self.high_norm = nn.LayerNorm(hw)
        self.high_out = nn.Linear(hw, d) if hw != d else None
        # the fast module
        self.low_in = nn.Linear(d, lw) if lw != d else None
        self.low = _mlp(lw, cfg.low_layers)
        self.low_norm = nn.LayerNorm(lw)
        self.low_out = nn.Linear(lw, d) if lw != d else None
        self.out = nn.Linear(d, cfg.vocab)

    # ---- the pieces

    def _read(self, seg) -> mx.array:
        """One segment, in token order: a small recurrence, its final state the summary."""
        batch, n, _ = seg.shape
        h = mx.zeros((batch, self.cfg.width))
        for t in range(n):
            x = seg[:, t, :]
            h = self.cell_norm(h + self.cell(mx.tanh(self.cell_h(x) + h)))
        return h

    def _high_step(self, z_h, seed):
        h = z_h + seed
        h = h if self.high_in is None else self.high_in(h)
        for layer in self.high:
            h = h + mx.tanh(layer(h))
        h = self.high_norm(h)
        return h if self.high_out is None else self.high_out(h)

    def _low_step(self, z_l, z_h):
        h = z_l + z_h
        h = h if self.low_in is None else self.low_in(h)
        for layer in self.low:
            h = h + mx.tanh(layer(h))
        h = self.low_norm(h)
        return h if self.low_out is None else self.low_out(h)

    # ---- the walk

    def __call__(self, tokens) -> mx.array:
        cfg = self.cfg
        batch, n = tokens.shape
        want = cfg.segments * cfg.seg_len
        if n != want:
            raise ValueError(f"a core reads {want} tokens a sequence, not {n}")
        x = self.embed(tokens).reshape(batch, cfg.segments, cfg.seg_len, cfg.width)
        z_h = mx.zeros((batch, cfg.width))
        z_l = mx.zeros((batch, cfg.width))
        preds = []
        for i in range(cfg.segments):
            seed = self._read(x[:, i])
            for cycle in range(cfg.cycles):
                if cfg.kind == "hrm":
                    z_h = self._high_step(z_h, seed)
                else:
                    z_h = seed  # a flat core has no planner: the segment is the state it works from
                if cfg.one_step_grad and cycle:
                    z_h = mx.stop_gradient(z_h)
                if cfg.reset and cycle:
                    z_l = mx.zeros((batch, cfg.width))
                for _ in range(cfg.steps):
                    z_l = self._low_step(z_l, z_h)
            preds.append(self.out(z_l))
            if not cfg.deep_supervision:
                preds = preds[-1:]  # only the latest reading is kept; the loss sees one prediction
        return mx.stack(preds, axis=1)


def targets(tokens, cfg: RecurrentConfig) -> tuple[mx.array, mx.array]:
    """The next segment's first token, and which segments have one (the last does not)."""
    seg = tokens.reshape(tokens.shape[0], cfg.segments, cfg.seg_len)
    return seg[:, 1:, 0], mx.ones((tokens.shape[0], cfg.segments - 1))


def loss(model: RecurrentCore, tokens) -> mx.array:
    """The deep-supervision objective: a prediction at every segment that has a next one.

    With `deep_supervision` off the module returns one prediction and this scores only that, so the switch changes the
    objective as well as the readout -- which is the ablation the plan asks for.
    """
    logits = model(tokens)
    want, mask = targets(tokens, model.cfg)
    if logits.shape[1] == 1:  # deep supervision off: the one reading is the last segment's
        logits, want, mask = logits[:, -1:, :], want[:, -1:], mask[:, -1:]
    else:
        logits = logits[:, : want.shape[1], :]  # one prediction per segment boundary
    flat = logits.reshape(-1, logits.shape[-1])
    ce = nn.losses.cross_entropy(flat, want.reshape(-1), reduction="none")
    return (ce * mask.reshape(-1)).sum() / mask.sum()


def copy_task(batch: int, cfg: RecurrentConfig, key) -> mx.array:
    """A plumbing check: each segment is constant and each is one more than the last (mod the vocabulary)."""
    start = mx.random.randint(0, cfg.vocab, (batch,))
    steps = mx.arange(cfg.segments).reshape(1, cfg.segments)
    vals = (start.reshape(batch, 1) + steps) % cfg.vocab
    return mx.repeat(vals[:, :, None], cfg.seg_len, axis=2).reshape(batch, cfg.segments * cfg.seg_len)


def build(cfg: RecurrentConfig | None = None) -> RecurrentCore:
    return RecurrentCore(cfg or RecurrentConfig())


def parameter_count(model: RecurrentCore) -> int:
    from mlx.utils import tree_flatten

    return sum(int(getattr(v, "size", 0)) for _, v in tree_flatten(model.parameters()))
