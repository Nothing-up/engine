"""Attention alignment to a bigger teacher's cached heads (14 November 2026; Justin: "can you add a bunch more journeys for
the 300k testing attention alignment, adaptive head matching and circuit distillation. Where we need a bigger model, use the
TII Falcon mini 90m").

`optim.align` in a spec pulls chosen student heads' attention towards targets built offline from Falcon-H1-Tiny-90M
(thorp/align_maps.py: Falcon's heads on the student's own pieces), on a small batch of the store's windows each step, beside
the ordinary reading. The pull is the scaffold's, a cross-entropy from the target's row to the head's row over the rows that
have a target, with the scaffold's schedule (weight, hold, fade, floor, release; thorp.train.scaffold_weight). Three ways:

- **fixed pairs** (attention alignment, circuit distillation): `pairs: [{layer, head, teacher}]`, each student head given a
  target for the whole voyage: a Falcon head ("6.7") or a layer's group mean ("L23:g0").
- **adaptive matching**: `adaptive: {heads: [[layer, head], ...], pool: all | depth, every: N}`. Every N steps the student
  heads are matched one to one (the Hungarian assignment) to the Falcon heads they are already nearest, by the same
  cross-entropy on a few windows, among the pool: every head the store keeps, or (`depth`) only those in the student layer's
  share of Falcon's depth. A student head is thus taught whichever teacher role it is already drifting towards.

    optim:
      align:
        maps: falcon90m-base@300k-wide-v1
        weight: 1.0
        hold: 0.1
        fade: 0.6
        windows: 8
        pairs: [{layer: 2, head: 0, teacher: "6.7"}]
"""

from __future__ import annotations

import numpy as np

TEACHER_LAYERS = 24  # Falcon-H1-Tiny-90M's depth, for `pool: depth`


def assign(cost: np.ndarray) -> list[int]:
    """The cheapest one-to-one assignment of rows to columns (rows <= columns): the Hungarian method (Kuhn-Munkres, the
    potentials form), so no dependency is needed for a matrix of a few student heads against a few dozen teacher heads.
    Returns each row's column."""
    n, m = cost.shape
    if n > m:
        raise ValueError("more rows than columns")
    INF = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)  # p[j]: the row matched to column j (1-based), 0 if none
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def align_loss_heads(pats: dict, slots: list[tuple[int, int]], idx, w):
    """Each student head's own cross-entropy from its target rows, in the slots' order: the per-head distances a
    dynamic pull weighs (align_adapt: gate, knockout, uncertainty, gradnorm, pcgrad, meta — 22 November, the MLX
    port). `pats` from forward_attending, `slots` the (layer, head) of each, `idx`/`w` (B, P, T, k) the targets' top
    pieces and weights. Returns a (n,) float32 array."""
    import mlx.core as mx

    out = []
    for p, (li, hi) in enumerate(slots):
        P = pats[(li, hi)].astype(mx.float32)  # (B, T, T)
        g = mx.take_along_axis(P, idx[:, p], axis=-1)  # (B, T, k)
        wp = w[:, p]
        ce = -(wp * mx.log(g + 1e-9)).sum(axis=-1)
        has = (wp.sum(axis=-1) > 0).astype(mx.float32)
        out.append((ce * has).sum() / mx.maximum(has.sum(), 1.0))
    return mx.stack(out)


def align_loss(pats: dict, slots: list[tuple[int, int]], idx, w):
    """The mean over the slots of each student head's cross-entropy from its target rows: the fixed schedule's one
    number (the per-head vector is `align_loss_heads`, which this averages)."""
    return align_loss_heads(pats, slots, idx, w).mean()


class Aligner:
    """The spec's `optim.align`, opened against its store and the student's shape."""

    def __init__(self, cfg: dict, depth: int, heads: int, seed: int = 1, log=print):
        from nothingup.kernel import align_maps

        self.cfg = cfg
        self.maps = align_maps.Maps(cfg["maps"])
        self.windows = int(cfg.get("windows", 8))
        self.seed = int(seed)
        self.log = log
        if bool(cfg.get("pairs")) == bool(cfg.get("adaptive")):
            raise ValueError("optim.align: name either `pairs` (fixed) or `adaptive`, one of them")
        heads_named = [(int(p["layer"]), int(p["head"])) for p in cfg.get("pairs") or []] or [
            (int(a), int(b)) for a, b in (cfg.get("adaptive") or {}).get("heads") or []
        ]
        for li, hi in heads_named:
            if not (0 <= li < depth and 0 <= hi < heads):
                raise ValueError(f"optim.align: head {li}.{hi} is not in a {depth} x {heads} stack")
        if len(set(heads_named)) != len(heads_named):
            raise ValueError("optim.align: a student head is named twice")
        self.slots = heads_named
        self.depth = depth
        self.adaptive = cfg.get("adaptive")
        if self.adaptive:
            pool = [k for k in self.maps.keys if ":" not in k]  # Falcon's own heads, not the layer groups
            how = self.adaptive.get("pool", "all")
            if how not in ("all", "depth"):
                raise ValueError("optim.align.adaptive.pool is `all` or `depth`")
            self.pools = []
            for li, _ in self.slots:
                if how == "depth":
                    lo, hi = li * TEACHER_LAYERS // depth, (li + 1) * TEACHER_LAYERS // depth
                    self.pools.append([k for k in pool if lo <= int(k.split(".")[0]) < hi])
                else:
                    self.pools.append(list(pool))
            if any(len(p) == 0 for p in self.pools):
                raise ValueError("optim.align.adaptive: a student layer has no Falcon head in its share of the depth")
            if len(set(sum(self.pools, []))) < len(self.slots):
                raise ValueError("optim.align.adaptive: fewer Falcon heads in the pool than student heads to match")
            self.every = int(self.adaptive.get("every", 100))
            self.keys = [p[0] for p in self.pools]  # until the first matching
            self._matched_at = None
        else:
            self.keys = [str(p["teacher"]) for p in cfg["pairs"]]
            for k in self.keys:
                self.maps.target(k)  # a missing target is an error now, not at its first step
        self.picks: dict[int, list[int]] = {}
        for li, hi in self.slots:
            self.picks.setdefault(li, []).append(hi)
        self.n = int(self.maps.meta["windows"])

    def rows(self, step: int) -> np.ndarray:
        rng = np.random.default_rng((self.seed, step))
        return np.sort(rng.choice(self.n, size=min(self.windows, self.n), replace=False))

    def batch(self, step: int):
        """This step's alignment batch as MLX arrays: tokens (B, T), idx and w (B, P, T, k)."""
        import mlx.core as mx

        t, idx, w = self.maps.batch(self.rows(step), self.keys)
        return mx.array(t), mx.array(idx), mx.array(w)

    def rematch(self, model, step: int) -> list[str] | None:
        """Adaptive matching: every `every` steps (and at the first), the Hungarian assignment of student heads to the
        Falcon heads nearest them now, each Falcon head given to one student head at most. Returns the new keys when they
        were matched this step."""
        if not self.adaptive or (self._matched_at is not None and step - self._matched_at < self.every):
            return None
        import mlx.core as mx

        cands = sorted(set(sum(self.pools, [])), key=lambda s: tuple(int(x) for x in s.split(".")))
        rows = self.rows(10_000_019 + step)[: max(2, self.windows // 2)]
        t, idx, w = self.maps.batch(rows, cands)
        _, pats = model.forward_attending(mx.array(t), self.picks)
        cost = np.full((len(self.slots), len(cands)), 1e9)
        for s, (li, hi) in enumerate(self.slots):
            P = pats[(li, hi)].astype(mx.float32)
            for c, key in enumerate(cands):
                if key not in self.pools[s]:
                    continue
                g = mx.take_along_axis(P, mx.array(idx[:, c]), axis=-1)
                wc = mx.array(w[:, c])
                ce = -(wc * mx.log(g + 1e-9)).sum(axis=-1)
                has = (wc.sum(axis=-1) > 0).astype(mx.float32)
                cost[s, c] = float(np.asarray((ce * has).sum() / mx.maximum(has.sum(), 1.0)).item())
        keys = [cands[c] for c in assign(cost)]
        changed = keys != self.keys
        self.keys, self._matched_at = keys, step
        if changed:
            self.log("align: matched " + ", ".join(f"{li}.{hi}->{k}" for (li, hi), k in zip(self.slots, keys, strict=True)))
        return keys
