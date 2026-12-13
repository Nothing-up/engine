"""An energy-based reasoner (EBR), and the switches a test of it needs (18 November 2026).

Justin, 18 November, after William Chen's thread: "cool do all the code and schedule the base 1m hull voyages into the
queue on the new quantisable standard hull sizes, and then run an experiment arm and queue it for this". The paper is
*Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model* (Chen, Gladstone, Li, Ji, Du,
arXiv:2611.08977). Its claim is one swap: a looped reasoner learns a transition `f(z, x)` and iterates it, guided by
nothing; an EBR learns a **scalar energy** `E(z; x)` and makes the loop *gradient descent on it*,

    z <- Pi_M( RMS(z) + sigma * xi - alpha * grad_z E(z; x) )

so that one function scores the state, its gradient refines it, its norm says when to stop, and its value ranks rival
samples. `models/recur.py` is the looped reasoner this replaces: same segments, same deep supervision, same detach
between segments -- the step is what changes, from `_low_step`'s learned residual MLP to a descent step.

What is here, and what is not:

- **The state is a lattice, one latent per cell** (`cells`, `width`), as the paper's grid tasks have. The shelf this
  arm reads is four-way multiple choice, so the readout pools its per-cell logits into one answer; the paper decodes a
  per-cell answer, and that difference is the arm's, not the mechanism's.
- **Second order is real.** The update is `-alpha * grad_z E`, so training differentiates *through* that gradient and
  needs `d/dtheta (dE/dz)`. MLX nests `mx.grad` (checked on 0.32.4), so it is switched on by default; `second_order:
  False` treats the gradient as a constant w.r.t. the parameters, which is the first-order approximation the paper's
  appendix A.3 says is *not* the method. The switch exists so the ablation is expressible, not because the two are
  equal.
- **The gradient is truncated, not the whole segment.** Only the last `grad_window` steps of a segment carry a graph
  (the paper's `H`); the earlier ones are `mx.stop_gradient`, which is what makes a 4-segment descent fit in memory.
- **Adaptive stopping is per sample.** `solve` freezes a sample once `||grad_M E|| < tau`, so the segments it uses are
  a reading in their own right -- the paper's 345x is that number, not the fixed segment count.
- **SXM is not here yet.** The paper's state-based explorative modelling (sample several trajectories, supervise the
  best-matching one) needs several valid solutions per item, and the shelf carries one answer per item. `explore` is
  declared and used at inference (n samples, lowest energy wins); training one target per item cannot shape a
  multi-modal landscape. Named, so nobody reads this as a reproduction of the paper's multi-solution result.

Not wired into `thorp/train.py`: the fleet trainer's loop is next-token cross-entropy over a text shelf, and a core
whose forward is descent over a lattice has no text head. Its voyage is `scripts/train_energy_arc.py`, the same
arrangement `models/recur.py` has until the fleet wiring lands (`ships/plans/reasoning-switches.md` §1).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

EPS = 1e-6


@dataclass(frozen=True)
class EnergyConfig:
    """A reasoner's shape and its descent's settings.

    `segments` and `steps` are the paper's S and n; `grad_window` is H; `alpha`, `sigma`, `tau` are the step size, the
    noise scale and the stopping threshold. `project` is the sphere projection (the paper's `Pi_M`), which is what keeps
    a descent bounded without a learned damping term.
    """

    width: int = 48
    vocab: int = 8
    cells: int = 16
    segments: int = 4
    steps: int = 4
    grad_window: int = 2
    alpha: float = 0.2
    sigma: float = 0.05
    tau: float = 1e-2
    energy_layers: int = 1
    deep_supervision: bool = True
    project: bool = True
    second_order: bool = True

    def __post_init__(self):
        if self.width < 4:
            raise ValueError("a width of at least 4 (the sphere projection needs a dimension)")
        if self.cells < 1:
            raise ValueError("a reasoner needs at least one cell")
        if self.segments < 1 or self.steps < 1:
            raise ValueError("segments and steps are at least 1")
        if not 0 <= self.grad_window <= self.steps:
            raise ValueError("grad_window is from 0 up to steps")
        if self.alpha <= 0:
            raise ValueError("the step size must be positive, or nothing descends")
        if self.sigma < 0:
            raise ValueError("the noise scale cannot be negative")
        if self.tau <= 0:
            raise ValueError("the stopping threshold must be positive")


class EnergyCore(nn.Module):
    """`E(z; x)` over a lattice of states, and the descent that makes it a reasoner."""

    def __init__(self, cfg: EnergyConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.embed = nn.Embedding(cfg.vocab, d)
        self.start = nn.Linear(d, d)  # each cell's own token -> the state the descent begins from
        self.pos = nn.Embedding(cfg.cells, d)  # which cell a state is: a lattice is not a bag
        self.energy_in = nn.Linear(2 * d, d)  # the state beside the problem it is a state *of*
        self.energy_norm = nn.LayerNorm(d)  # the attention's input: without it the logits run and the second-order
        # gradient through the softmax goes to nan at this width (measured 18 November, 40 steps in)
        self.energy_qkv = nn.Linear(d, 3 * d)  # the coupling: one attention over the lattice
        self.energy_mix = nn.Linear(d, d)
        self.energy_hidden = [nn.Linear(d, d) for _ in range(cfg.energy_layers)]
        self.energy_out = nn.Linear(d, 1)
        self.readout = nn.Linear(d, cfg.vocab)

    # ---- the energy

    def energy(self, z: mx.array, c: mx.array) -> mx.array:
        """Each cell's energy, softplus (so it cannot go negative: the paper's choice), summed over the lattice.

        One scalar a sample. The first version of this net scored each cell from its own state alone, which made the
        energy a **sum of independent terms**: the descent could never move information between cells, so a lattice of
        states could not be more than a bag of cells. The arm said so plainly -- 0.335 on a free-ended maze, the share
        of the commonest answer, at a training loss above `ln(vocab)`. The paper parameterises the energy with a small
        transformer over the state, and it has to: one attention layer over the lattice is what lets a cell's energy
        depend on how its neighbours are arranged, which is the whole of what a maze's answer is about.
        """
        h = self.energy_norm(self.energy_in(mx.concatenate([z, c], axis=-1)))
        h = h + self.pos(mx.arange(z.shape[1]))
        qkv = self.energy_qkv(h)
        d = self.cfg.width
        q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
        a = mx.softmax(q @ k.transpose(0, 2, 1) / mx.sqrt(mx.array(float(d))), axis=-1)
        h = mx.tanh(h + self.energy_mix(a @ v))
        for layer in self.energy_hidden:
            h = h + mx.tanh(layer(h))
        return nn.softplus(self.energy_out(h)).squeeze(-1).sum(axis=-1)

    def energy_gradient(self, z: mx.array, c: mx.array) -> mx.array:
        g = mx.grad(lambda zz: self.energy(zz, c).sum())(z)
        return g if self.cfg.second_order else mx.stop_gradient(g)

    # ---- the manifold

    def project(self, z: mx.array) -> mx.array:
        """`Pi_M`: back onto the sphere of radius sqrt(width), per cell. A descent on an unprojected latent drifts to
        large norms and its step size stops meaning anything; the sphere keeps the state where the energy was shaped."""
        if not self.cfg.project:
            return z
        n = mx.sqrt((z * z).sum(axis=-1, keepdims=True) + EPS)
        return z * (mx.sqrt(mx.array(float(self.cfg.width))) / n)

    def rms(self, z: mx.array) -> mx.array:
        return z / (mx.sqrt((z * z).mean(axis=-1, keepdims=True)) + EPS)

    def step(self, z: mx.array, c: mx.array, key: mx.array | None = None) -> mx.array:
        """Algorithm 1/2's inner step: RMS, noise, one descent step, project."""
        cfg = self.cfg
        z = self.rms(z)
        if cfg.sigma:
            noise = mx.random.normal(z.shape, key=key) if key is not None else mx.random.normal(z.shape)
            z = z + cfg.sigma * noise
        return self.project(z - cfg.alpha * self.energy_gradient(z, c))

    # ---- the walk

    def condition(self, tokens: mx.array) -> mx.array:
        """The problem, a cell at a time: every cell keeps its own token's embedding, never a pooled bag."""
        return self.embed(tokens)

    def __call__(self, tokens: mx.array) -> mx.array:
        """The training walk: `segments` x `steps` descent steps, a prediction at every segment when deep-supervised.

        Returns `(batch, segments or 1, vocab)`: one answer a segment, the last being the one `answer()` reads.
        """
        cfg = self.cfg
        c = self.condition(tokens)
        z = self.start(c)  # (batch, cells, width): each cell begins from its own token
        preds = []
        for s in range(cfg.segments):
            if s:
                z = mx.stop_gradient(z)  # the paper's detach: the next segment starts where the last one stopped
            for t in range(cfg.steps):
                z = self.step(z, c)
                if t < cfg.steps - cfg.grad_window:
                    z = mx.stop_gradient(z)  # truncated BPTT: only the window carries a graph
            preds.append(self.readout(z).mean(axis=1))
            if not cfg.deep_supervision:
                preds = preds[-1:]
        return mx.stack(preds, axis=1)

    # ---- inference: Algorithm 2

    def solve(self, tokens: mx.array, *, samples: int = 1, key: mx.array | None = None,
              max_segments: int | None = None) -> dict:
        """Descend until `||grad_M E|| < tau`, `samples` times, and rank what came back by its final energy.

        A sample that has converged is frozen (`where`), not dropped: its state is what will be read out, and its
        energy is what will rank it. `segments_used` is per sample, the mean of it the adaptive-computation reading
        against a fixed `segments` baseline.
        """
        cfg = self.cfg
        segments = max_segments or cfg.segments
        c = self.condition(tokens)
        z0 = self.start(c)
        c = mx.repeat(c[None], samples, axis=0).reshape(samples * c.shape[0], cfg.cells, cfg.width)
        z = mx.repeat(z0[None], samples, axis=0).reshape(samples * z0.shape[0], cfg.cells, cfg.width)
        rows = tokens.shape[0]
        used = mx.zeros((samples * rows,))
        alive = mx.ones((samples * rows,))
        for _ in range(segments):
            z_new = self.step(z, c, key=key)
            g = self.energy_gradient(z_new, c)
            norm = mx.sqrt((g * g).sum(axis=-1).mean(axis=-1))  # per sample, the lattice's mean cell norm
            converged = norm < cfg.tau
            z = mx.where(alive[:, None, None] > 0, z_new, z)
            used = used + alive
            alive = alive * (1 - converged.astype(alive.dtype))
            if not bool((mx.max(alive) > 0).item()):
                break
        energy = self.energy(z, c)
        logits = self.readout(z).mean(axis=1)
        return {
            "logits": logits.reshape(samples, rows, -1),
            "energy": energy.reshape(samples, rows),
            "segments_used": used.reshape(samples, rows),
            "samples": samples,
        }


def answer(module: EnergyCore, tokens: mx.array) -> mx.array:
    """The voyage's answer: the last segment's reading."""
    return module(tokens)[:, -1, :]


def loss(model: EnergyCore, tokens: mx.array, labels: mx.array) -> mx.array:
    """The deep-supervision objective: every segment's prediction is scored, not only the last one's.

    A state that is right only at the end is not the state the energy was shaped to find; the paper supervises the last
    H states of every segment for the same reason `models/recur.py` scores every segment.
    """
    logits = model(tokens)  # (batch, segments, vocab)
    seg = logits.shape[1]
    flat = logits.reshape(-1, logits.shape[-1])
    want = mx.repeat(labels, seg)
    return nn.losses.cross_entropy(flat, want, reduction="mean")


def parameter_count(model: EnergyCore) -> int:
    from mlx.utils import tree_flatten

    return sum(int(getattr(v, "size", 0)) for _, v in tree_flatten(model.parameters()))


def build(cfg: EnergyConfig | None = None) -> EnergyCore:
    return EnergyCore(cfg or EnergyConfig())
