"""The circuit's pull, adjusted as the voyage learns (21 November 2026)

Justin, 21 November: "isn't there research that shows how to make this circuit distillation dynamic so it adjusts over
time as new information is gleaned", then the 9m screen on Vast ("Yes, both"). `optim.align` (thorp/align.py) pulls
named student heads towards a teacher's attention on a fixed schedule: full weight to `hold`, faded linearly to
`floor` at `fade`. `optim.align.adapt.method` replaces the fixed schedule with one that reads the voyage as it sails.

Both loops now: the torch one (thorp/train_torch.py) and this Mac's (thorp/train.py, 22 November — Justin: "ok MLX
needs to support it"). The maths is one implementation; only four things differ and each is dispatched on `backend`:
the per-head term (`term`, whose uncertainty form needs the framework's exp), the knockout probe (torch hooks; MLX
zeroes the head's columns of `proj.weight`, which is the same thing), uncertainty's learned weight (torch's autograd
Adam; MLX a closed-form step, since s appears only in that term) and meta's per-head gradients (autograd on both).

    fixed        the schedule as written: the control (no `adapt` block is the same)
    gate         the fade's clock runs only while the voyage's score holds: when the reading (`metric`) falls more than
                 `tolerance` below its best the clock stops, and when the heads have also drifted from the teacher
                 (their loss up more than `rise` since the last reading) it steps back `back` of the voyage, giving
                 the pull back. Cho & Hariharan 2019 (when distillation should stop); feedback-weighted teachers,
                 arXiv 2505.10057 (weights from the student's held-out score)
    knockout     at each reading every pulled head is switched off in turn on a few windows; the `keep` share whose
                 loss rises most (the heads the student relies on) keep the full pull, the rest follow the fade.
                 Circuit Distillation, arXiv 2509.25002 (heads matched by ablation impact); Distilled Circuits,
                 arXiv 2505.10822 (students lose backup heads and lean on single ones)
    uncertainty  a learned log-variance a head: its pull is exp(-s) x loss + s (Kendall, Gal & Cipolla 2018), so a
                 head the student cannot match is let go of and one it matches is held; under the schedule's envelope
    gradnorm     the pull's weight is set each step so its gradient keeps the balance with the language model's
                 gradient that it had at the start, tilted towards whichever is training slower (GradNorm, Chen et
                 al. 2018, for two tasks); under the envelope
    pcgrad       when the pull's gradient and the language model's point against each other, each is projected off
                 the other before they are added (PCGrad, Yu et al. 2020; DOT, arXiv 2307.08436, treats the same
                 conflict with momentum)
    meta         every `every` steps each head's pull is weighted by how far its gradient agrees with the gradient
                 of a held-back batch (first-order learning to reweight, Ren et al. 2018; Hint-dynamic KD, arXiv
                 2211.17059, learns such weights with a meta network); under the envelope

Every method logs each head's distance from the teacher and its weight (`align/head/<l>.<h>`, `align/w/<l>.<h>`)
every `LOG_HEADS` steps, so the readings can be laid against the heads.
"""

from __future__ import annotations

import math
from typing import Any

# torch is imported where a torch voyage needs it (the knockouts' hooks, uncertainty's autograd state, meta's
# gradients): a Mac sailing the same methods in MLX has no torch in its venv and must still import this module.

METHODS = ("fixed", "gate", "knockout", "uncertainty", "gradnorm", "pcgrad", "meta")
SPLIT = ("gradnorm", "pcgrad")  # the two that need the pull's gradient apart from the language model's
LOG_HEADS = 100
KEYS = "method metric lower tolerance rise back keep windows every alpha max_weight ratio lr"


def method_of(al: dict | None) -> str:
    return str(((al or {}).get("adapt") or {}).get("method", "fixed"))


def attention_of(model, layer: int):
    """The attention module of a layer: the one with an output projection and a head size (gpt_torch's and
    gpt_torch_ext's both route every head through `proj`)."""
    block = model.layers[layer]
    for m in block.modules():
        if hasattr(m, "proj") and hasattr(m, "head_dim") and hasattr(m, "heads"):
            return m
    raise ValueError(f"layer {layer} has no attention with an output projection")


def is_torch(obj) -> bool:
    """Whether a model or array is a torch one (the knockouts' probe and the meta step take a different route on
    MLX). The class's own module is no guide — our GPTs live in `thorp.models.gpt_torch` — so it asks torch itself."""
    try:
        import torch
    except ImportError:
        return False
    return isinstance(obj, (torch.nn.Module, torch.Tensor))


def knockout_losses(model, x, y, slots: list[tuple[int, int]]) -> tuple[float, list[float]]:
    """The loss on (x, y) as the model is, and with each slot's head switched off, in the slots' order. A head is
    switched off by zeroing its share of the output projection's weight (`proj.weight[:, hi*hd:(hi+1)*hd]`), which is
    the same ablation as zeroing its slice of the projection's input and needs no forward hook — so MLX, which has
    none, can do it too. Torch slices a view and restores it; MLX's arrays are immutable, so it swaps a zeroed copy in
    and swaps the original back."""
    out = []
    was = getattr(model, "training", None)
    if was is not None:
        model.eval()
    torch = None
    if is_torch(model):
        import torch as _t

        torch = _t
        ctx = torch.no_grad()
    else:
        import contextlib

        ctx = contextlib.nullcontext()
    try:
        with ctx:
            base = _ce_loss(model(x), y)
            for li, hi in slots:
                a = attention_of(model, li)
                hd = int(a.head_dim)
                w = a.proj.weight
                if torch is not None:
                    cut = w[..., hi * hd : (hi + 1) * hd]
                    keep = cut.detach().clone()
                    cut.zero_()
                    try:
                        out.append(_ce_loss(model(x), y))
                    finally:
                        cut.copy_(keep)
                else:
                    import mlx.core as mx

                    z = mx.concatenate(
                        [w[..., : hi * hd], mx.zeros_like(w[..., hi * hd : (hi + 1) * hd]), w[..., (hi + 1) * hd :]],
                        axis=-1,
                    )
                    a.proj.weight = z
                    try:
                        out.append(_ce_loss(model(x), y))
                    finally:
                        a.proj.weight = w
    finally:
        if was is not None:
            model.train(was)
    return base, out


def _ce_loss(logits, y) -> float:
    """Cross-entropy of a forward pass over the flattened batch, as a float, on either backend."""
    if is_torch(logits):
        import torch.nn.functional as F

        return float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)))
    import mlx.core as mx

    lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
    picked = mx.take_along_axis(lp.reshape(-1, lp.shape[-1]), y.reshape(-1)[:, None], axis=-1)
    return float((-picked).mean().item())  # type: ignore[arg-type]


class Adapt:
    """One voyage's dynamic pull. `head_weights(step)` is each pulled head's weight this step (the term is the mean
    of weight x distance over the heads); the loop calls `tick` once a step, `after_backward` after the gradient,
    `combine` in place of adding the two gradients for the SPLIT methods, and `after_reading` at each evaluation."""

    def __init__(self, al: dict, slots: list[tuple[int, int]], total: int, dev, schedule, log=print,
                 backend: str = "torch"):
        a = al.get("adapt") or {}
        self.backend = str(backend)
        self.method = method_of(al)
        if self.method not in METHODS:
            raise ValueError(f"optim.align.adapt.method {self.method!r}: one of {', '.join(METHODS)}")
        self.al, self.slots, self.total, self.dev, self.schedule, self.log = al, slots, total, dev, schedule, log
        self.n = len(slots)
        self.w0 = float(al.get("weight", 1.0))
        self.metric = str(a.get("metric", "browser_tools/right"))
        # a reading where less is better (bits a byte): the gate reads its negative (21 November: the 300k screen's
        # base voyages read only bits a byte, so its gate holds on that)
        self.sign = -1.0 if a.get("lower") else 1.0
        self.tol = float(a.get("tolerance", 0.02))
        self.rise = float(a.get("rise", 0.005))
        self.back = float(a.get("back", 0.05))
        self.keep = float(a.get("keep", 0.5))
        self.windows = int(a.get("windows", 8))
        self.every = int(a.get("every", 50))
        self.alpha = float(a.get("alpha", 1.5))
        self.max_w = float(a.get("max_weight", 2.0))
        self.ratio = a.get("ratio")  # gradnorm: the starting balance, measured at its first step unless given
        self.lr = float(a.get("lr", 0.01))
        # the state a checkpoint keeps
        self.clock = 0.0  # gate: the fade's own clock, in steps
        self.advancing = True
        self.best: float | None = None
        self.prev_drift: float | None = None
        self.mult = [1.0] * self.n  # knockout and meta: a head's share of the pull (knockout: 1 keep, 0 follow)
        self.w_adapt = 1.0  # gradnorm
        self.l0: list[float] | None = None  # gradnorm: the two losses at its first step
        self.drift_sum, self.drift_n = 0.0, 0  # the heads' mean distance since the last reading
        self.last = {}  # the readings of the last step (cosine, gradient norms), for the log
        self.s: Any = None
        self.s_dev = dev
        if self.method == "uncertainty":
            if self.backend == "mlx":
                # MLX's closed form (below): s appears only in this term, so its gradient is (env/n)(1 - e^-s hl)
                import numpy as np

                self.s = np.zeros(self.n, dtype=np.float64)
                self.s_m, self.s_v, self.s_t = np.zeros(self.n), np.zeros(self.n), 0
            else:
                import torch

                self.s = torch.zeros(self.n, device=dev, requires_grad=True)
                self.s_opt = torch.optim.Adam([self.s], lr=self.lr)
        self.val = None  # meta: the held-back batch

    # ------------------------------------------------------------------------------------------- the weights

    def envelope(self, step: int) -> float:
        if self.method == "gate":
            return self.schedule(int(self.clock), self.total, self.al)
        return self.schedule(step, self.total, self.al)

    def head_weights(self, step: int) -> list[float]:
        env = self.envelope(step)
        if self.method == "knockout":
            return [max(env, self.w0) if m >= 1.0 else env for m in self.mult]
        if self.method == "meta":
            return [env * m for m in self.mult]
        if self.method == "uncertainty":
            vals = self.s.tolist() if hasattr(self.s, "tolist") and self.backend == "mlx" else self.s.detach().cpu().tolist()
            return [env * math.exp(-float(v)) for v in vals]
        if self.method == "gradnorm":
            return [env * self.w_adapt] * self.n
        return [env] * self.n

    def active(self, step: int) -> bool:
        """Whether the pull is computed this step (any head weighs something, or uncertainty's envelope is on)."""
        return self.envelope(step) > 0 or (self.method == "knockout" and any(m >= 1.0 for m in self.mult))

    def term(self, hl, hw, env: float):
        """The pull this step from each head's distance `hl` (n,) and weight `hw` (n,), on either backend."""
        if self.method == "uncertainty":
            if self.backend == "mlx":
                import mlx.core as mx

                s = mx.array(self.s.astype("float32"))
                return (env * (mx.exp(-s) * hl + s)).mean()
            import torch

            return (env * (torch.exp(-self.s) * hl + self.s)).mean()
        return (hw * hl).mean()

    def update_s(self, hl, env: float) -> None:
        """MLX's uncertainty: one Adam step on s from the closed-form gradient, after the pull's forward pass.
        `hl` is the per-head distance (a sequence of floats or an MLX array, read on the host)."""
        if self.s is None or self.backend != "mlx":
            return
        import numpy as np

        h = np.asarray(hl, dtype=np.float64).reshape(-1)
        g = env * (1.0 - np.exp(-self.s) * h) / max(len(h), 1)
        self.s_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.s_m = b1 * self.s_m + (1 - b1) * g
        self.s_v = b2 * self.s_v + (1 - b2) * g * g
        mh = self.s_m / (1 - b1 ** self.s_t)
        vh = self.s_v / (1 - b2 ** self.s_t)
        self.s = self.s - self.lr * mh / (np.sqrt(vh) + eps)

    # ------------------------------------------------------------------------------------------- the loop's calls

    def tick(self, step: int, hl_mean: float | None) -> None:
        if self.method == "gate" and self.advancing:
            self.clock += 1
        if hl_mean is not None:
            self.drift_sum += hl_mean
            self.drift_n += 1

    def after_backward(self) -> None:
        if self.s is not None and self.s.grad is not None:
            self.s_opt.step()
            self.s_opt.zero_grad(set_to_none=True)

    def combine(self, g_lm: dict, g_pull: dict, weight: float, losses: tuple[float, float]) -> dict:
        """gradnorm and pcgrad: the step's gradient from the language model's and the (unweighted) pull's."""
        keys = [k for k in g_lm if k in g_pull]
        dot = sum(float((g_lm[k] * g_pull[k]).sum()) for k in keys)
        n_lm = math.sqrt(sum(float((g_lm[k] * g_lm[k]).sum()) for k in g_lm))
        n_p = math.sqrt(sum(float((g_pull[k] * g_pull[k]).sum()) for k in keys))
        cos = dot / (n_lm * n_p) if n_lm and n_p else 0.0
        self.last = {"cos": cos, "g_lm": n_lm, "g_pull": n_p}
        out = dict(g_lm)
        if self.method == "gradnorm":
            l_lm, l_p = losses
            if self.l0 is None:
                self.l0 = [max(l_lm, 1e-6), max(l_p, 1e-6)]
            if self.ratio is None and n_lm and n_p:
                self.ratio = self.w0 * n_p / n_lm  # the balance the fixed schedule starts the voyage with
            if n_lm and n_p and self.ratio is not None:
                r_lm, r_p = l_lm / self.l0[0], l_p / self.l0[1]
                target = float(self.ratio) * (r_p / max(r_lm, 1e-6)) ** self.alpha * n_lm / n_p
                self.w_adapt = min(self.max_w, max(0.0, 0.9 * self.w_adapt + 0.1 * target))
            for k in keys:
                out[k] = g_lm[k] + weight * g_pull[k]
            return out
        # pcgrad: each projected off the other where they conflict, then added
        gp = {k: weight * g_pull[k] for k in keys}
        if dot < 0 and n_lm and n_p and weight > 0:
            wd, wp2 = weight * dot, (weight * n_p) ** 2
            for k in keys:
                out[k] = g_lm[k] - (wd / wp2) * gp[k] + gp[k] - (wd / (n_lm * n_lm)) * g_lm[k]
        else:
            for k in keys:
                out[k] = g_lm[k] + gp[k]
        return out

    def after_reading(self, step: int, latest: dict | None, model, x, y) -> None:
        """At an evaluation: the gate moves its clock; knockout re-chooses the heads that keep the pull."""
        drift = self.drift_sum / self.drift_n if self.drift_n else None
        self.drift_sum, self.drift_n = 0.0, 0
        if self.method == "gate" and latest and latest.get(self.metric) is not None:
            score = self.sign * float(latest[self.metric])
            self.best = score if self.best is None else max(self.best, score)
            fell = score < self.best - self.tol
            rose = drift is not None and self.prev_drift is not None and drift > self.prev_drift * (1 + self.rise)
            hold = float(self.al.get("hold", 0.0)) * self.total
            if fell and rose:
                self.clock = max(hold, self.clock - self.back * self.total)
                self.advancing = False
                what = f"stepped back to {self.clock:,.0f}"
            elif fell:
                self.advancing = False
                what = "paused"
            else:
                self.advancing = True
                what = "running"
            self.log(f"align gate @ {step}: {self.metric} {score:.3f} (best {self.best:.3f}), drift "
                     f"{drift if drift is None else round(drift, 4)}: the fade's clock {what} "
                     f"(weight {self.envelope(step):.3f})")  # fmt: skip
        if self.method == "knockout" and x is not None:
            k = max(1, min(len(x), self.windows))
            base, outs = knockout_losses(model, x[:k], y[:k], self.slots)
            cost = [o - base for o in outs]
            order = sorted(range(self.n), key=lambda i: -cost[i])
            kept = set(order[: max(1, round(self.keep * self.n))])
            self.mult = [1.0 if i in kept else 0.0 for i in range(self.n)]
            self.log(f"align knockout @ {step}: kept " + ", ".join(
                f"{self.slots[i][0]}.{self.slots[i][1]}(+{cost[i]:.3f})" for i in order[: len(kept)]))  # fmt: skip
        self.prev_drift = drift if drift is not None else self.prev_drift

    def meta_update(self, model, params: dict, align_batch, align_losses, x, y) -> None:
        """meta, every `every` steps: each head's weight from its pull gradient's agreement with a held-back batch's
        gradient (first order). `align_losses(model, align_batch)` gives the heads' distances (n,), with the graph."""
        if self.val is None:
            k = max(1, min(len(x), self.windows))
            self.val = (x[:k].detach().clone(), y[:k].detach().clone())  # held back from here on: the first one seen
            return
        import torch
        import torch.nn.functional as F

        plist = list(params.values())
        xv, yv = self.val
        logits = model(xv)
        lv = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yv.reshape(-1))
        gv = torch.autograd.grad(lv, plist, allow_unused=True)
        hl = align_losses(model, align_batch)
        agree = []
        for i in range(self.n):
            gh = torch.autograd.grad(hl[i], plist, retain_graph=i < self.n - 1, allow_unused=True)
            agree.append(sum(float((a * b).sum()) for a, b in zip(gv, gh, strict=True) if a is not None and b is not None))
        pos = [max(0.0, v) for v in agree]
        mean = sum(pos) / self.n
        new = [p / mean if mean > 0 else 0.0 for p in pos]
        self.mult = [0.8 * m + 0.2 * v for m, v in zip(self.mult, new, strict=True)]
        self.last = {"agree_pos": sum(v > 0 for v in agree) / self.n}

    def meta_update_mlx(self, model, align_batch, heads, x, y) -> None:
        """meta on MLX, every `every` steps: each head's pull is weighted by how far its gradient agrees with the
        gradient of a held-back batch's language-model loss (first-order learning to reweight, Ren et al. 2018).

        `heads(model, align_batch)` is the per-head distance vector (n,) with its graph, as `align_loss_heads` gives it.
        One `mx.grad` a head: n backward passes every `every` steps, which at n=12 and every=50 is a quarter of a pass a
        step. (`mx.jvp` would give all n in one forward-mode pass; it is left alone until an MLX release can differentiate
        every mixer's transpose — a backward pass a head always works.)"""
        import mlx.core as mx
        from mlx.utils import tree_flatten

        if self.val is None:
            k = max(1, min(len(x), self.windows))
            self.val = (x[:k], y[:k])  # held back from here on: the first one seen
            return
        xv, yv = self.val

        def lm_loss(mdl):
            logits = mdl(xv)
            lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
            picked = mx.take_along_axis(lp.reshape(-1, lp.shape[-1]), yv.reshape(-1)[:, None], axis=-1)
            return -picked.mean()

        gv = dict(tree_flatten(mx.grad(lm_loss)(model)))
        agree = []
        for i in range(self.n):
            gi = dict(tree_flatten(mx.grad(lambda mdl, i=i: heads(mdl, align_batch)[i])(model)))
            agree.append(float(sum((gv[k] * gi[k]).sum() for k in gv if k in gi)))
        pos = [max(0.0, v) for v in agree]
        mean = sum(pos) / self.n
        new = [p / mean if mean > 0 else 0.0 for p in pos]
        self.mult = [0.8 * m + 0.2 * v for m, v in zip(self.mult, new, strict=True)]
        self.last = {"agree_pos": sum(v > 0 for v in agree) / self.n}

    # ------------------------------------------------------------------------------------------- the checkpoint

    def state(self) -> dict:
        return {"method": self.method, "clock": self.clock, "advancing": self.advancing, "best": self.best,
                "prev_drift": self.prev_drift, "mult": self.mult, "w_adapt": self.w_adapt, "ratio": self.ratio,
                "l0": self.l0, "s": (
                    self.s.tolist() if self.backend == "mlx" and self.s is not None
                    else (self.s.detach().cpu().tolist() if self.s is not None else None)),
                "val": None}  # fmt: skip

    def load(self, st: dict | None) -> None:
        if not st or st.get("method") != self.method:
            return
        self.clock, self.advancing, self.best = float(st["clock"]), bool(st["advancing"]), st["best"]
        self.prev_drift, self.mult, self.w_adapt = st["prev_drift"], list(st["mult"]), float(st["w_adapt"])
        self.ratio, self.l0 = st["ratio"], st["l0"]
        if self.s is not None and st.get("s") is not None:
            if self.backend == "mlx":
                import numpy as np

                self.s = np.asarray(st["s"], dtype=np.float64)
            else:
                import torch

                with torch.no_grad():
                    self.s.copy_(torch.tensor(st["s"], device=self.s_dev))
