"""MLX training step, optimizer, checkpoint, scaffold, riddle, and eval helpers extracted from `train_mlx.py`."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from nothingup.kernel.train_mlx import Prepared

from nothingup.kernel import data, protocols, train_common
from nothingup.kernel.models import registry
from nothingup.kernel.models.backend import backend_of
from nothingup.kernel.train_common import (  # noqa: F401
    _voyages_waiting,
    abroad,
    checkpoint_root,
    checkpoint_steps,
    conclusion_ids,
    deferred_abroad,
    latest_checkpoint,
    lr_at,
    micro_rows,
    offline_evaluators,
    offline_plan,
    parent_run,
    pinned_steps,
    plateau_steps,
    probe_at,
    probe_windows,
    prune_checkpoints,
    prune_plan,
    pull_idle,
    reader,
    retain,
    retention,
    scaffold_on,
    scaffold_weight,
    scaffold_weights,
    scored_at,
    stop_flag,
    unscored_steps,
    writers_deferred,
)

# Defer MLX imports until an MLX symbol is actually accessed so importing `step_mlx`
# on headless/sandboxed macOS never triggers eager Metal initialization (SIGABRT).
_MLX_LAZY_EXPORTS = {"mx", "nn", "optim", "tree_flatten", "tree_map", "tree_unflatten"}
_MLX_LOADED = False


def _load_mlx() -> None:
    global _MLX_LOADED, mx, nn, optim, tree_flatten, tree_map, tree_unflatten
    if _MLX_LOADED:
        return
    _MLX_LOADED = True
    try:
        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        optim = importlib.import_module("mlx.optimizers")
        mlx_utils = importlib.import_module("mlx.utils")
        tree_flatten = mlx_utils.tree_flatten
        tree_map = mlx_utils.tree_map
        tree_unflatten = mlx_utils.tree_unflatten
    except ImportError:
        mx = nn = optim = tree_flatten = tree_map = tree_unflatten = cast(Any, None)


def __getattr__(name: str) -> Any:
    if name in _MLX_LAZY_EXPORTS:
        _load_mlx()
        return globals().get(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

evaluators = protocols.hook_proxy("evaluators_mod")
shards = protocols.hook_proxy("shards_mod")
tokmod = protocols.hook_proxy("tokeniser_mod")
_ledger = protocols.hook_proxy("ledger_mod")

METRICS_EVERY = 50




def recorder(*a, **k):
    return _ledger.recorder(*a, **k)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _checkpoint_tokeniser(ckpt: Path) -> str | None:
    p = ckpt / "state.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("tokeniser_id") or None


# ---------------------------------------------------------------- checkpoints






def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def save_checkpoint(rid: str, step: int, master, opt, state: dict) -> Path:
    _load_mlx()
    d = checkpoint_root(rid) / f"step-{step}"
    tmp = d.with_name(f"{d.name}.tmp.{os.getpid()}")
    backup = d.with_name(f"{d.name}.old.{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        mx.save_safetensors(str(tmp / "model.safetensors"), dict(tree_flatten(master)))
        mx.save_safetensors(str(tmp / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
        (tmp / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        for f in ("model.safetensors", "optimizer.safetensors", "state.json"):
            _fsync_file(tmp / f)
        _fsync_dir(tmp)
        if d.exists():
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(d, backup)
        try:
            os.replace(tmp, d)
        except Exception:
            if backup.exists() and not d.exists():
                os.replace(backup, d)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        _fsync_dir(d.parent)
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return d


# Checkpoint retention (11 November, the audit's item 10): every `step-N` was kept, about 650 GB for a 100k-step
# 350m voyage. A spec may now say `checkpoint.keep_last: K` (the newest K) and `checkpoint.keep_every: M` (every
# step that is a multiple of M, the voyage's milestones in its own history); after each new checkpoint is safely
# written, the others are deleted. With neither key every checkpoint is kept, as before. The newest is never
# deleted (a resume reads it, and so do a seed, a teacher and a heads' donor named without a step), and nor is a
# step a queued or at-sea voyage names as its seed (`seeded_from: {run, step}`, the only parent read at a step),
# nor a step whose deferred evaluators (eval.offline) `thorp score` has still to read from it.




















# Stopping on a signal (11 November, the audit's item 10): neither loop handled SIGTERM, so a preempted box or a
# recalled voyage lost up to a checkpoint's interval of steps. While a voyage trains, SIGTERM and SIGHUP only
# raise a flag: the step under way finishes, the loop flushes, checkpoints that step, writes the run's status as
# `stopped: SIGTERM at step N` and returns, and the process exits 143. A second signal is logged and ignored:
# nothing may cut the checkpoint short. The handlers are put back on leaving, and none is set off the main thread.


class Stop:
    """The flag a signal raises while a voyage trains."""

    def __init__(self):
        self.signal: str | None = None
        self.again: list[str] = []  # signals that came after the first, ignored
        self.log = None


_stops: list[Stop] = []




class stoppable:
    """While inside, SIGTERM and SIGHUP raise `stop_flag()` instead of ending the process."""

    def __enter__(self) -> Stop:
        import contextlib
        import signal
        import threading

        flag, self.old = Stop(), {}

        def say(text: str) -> None:
            with contextlib.suppress(Exception):  # a print inside a print is a RuntimeError: never raise here
                if flag.log:
                    flag.log(text)

        def handler(signum, frame):
            name = signal.Signals(signum).name
            if flag.signal:
                flag.again.append(name)
                say(f"{name} again, while stopping on {flag.signal}: ignored until the checkpoint is written")
                return
            flag.signal = name
            say(f"{name}: the step under way finishes, then a checkpoint, then the voyage stops")

        if threading.current_thread() is threading.main_thread():
            for sig in (s for s in (signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None):
                self.old[sig] = signal.signal(sig, handler)
        _stops.append(flag)
        return flag

    def __exit__(self, *exc) -> None:
        import signal

        _stops.pop()
        for sig, was in self.old.items():
            signal.signal(sig, was)


def exit_code(out: dict | None) -> int:
    """The process's exit status for what train returned: 143 (128 + SIGTERM) for a voyage stopped by a signal."""
    return 143 if (out or {}).get("status") == "stopped" else 0


def load_master(ckpt: Path):
    loaded = mx.load(str(ckpt / "model.safetensors"))
    assert isinstance(loaded, dict)
    # PyTorch MTP checkpoints include auxiliary `mtp_heads.*` training heads that the MLX model does not define
    items = [(k, v) for k, v in loaded.items() if not k.startswith("mtp_heads.")]
    return tree_unflatten(items)


# ---------------------------------------------------------------- the loop






def accumulated_grads(step_fn, x, y, args, rows_per_micro: int):
    """One effective batch's gradient from micro-batches, and its loss and readings.

    Each micro-step's loss is divided by the number of micro-steps before backward (here, where the gradient is
    taken), so the sum of the per-micro gradients is the full batch's; the mean of the per-window losses is the
    batch's, because every micro-batch holds the same number of windows. Each micro-step's graph is evaluated before
    the next is built, so only one micro-step's activations are live: that is the memory the accumulation buys.

    Exact for the terms that are means over equal micro-batches (cross-entropy, z-loss, distillation, the scaffold's
    per-head losses, riddles). `optim.copy_weight` normalises by the whole batch's weight, and a scaffold `sample` is
    a fixed slice of each micro-batch rather than the batch's, so those two are means of per-micro means, not the
    single-step value; `train_torch.py` accumulates them the same way. The clip is the caller's, once, on the sum.
    """
    n = x.shape[0] // rows_per_micro
    grads, loss_sum, pw_parts, sl_parts = None, 0.0, [], []
    for j in range(n):
        s = slice(j * rows_per_micro, (j + 1) * rows_per_micro)
        (loss, per_window, sl), g = step_fn(x[s], y[s], *args)
        g = tree_map(lambda a: a.astype(mx.float32) / n, g)
        grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
        mx.eval(grads, loss, per_window, sl)  # materialise, then free this micro-step's graph
        loss_sum += float(loss) / n
        pw_parts.append(np.array(per_window.astype(mx.float32)))  # bf16 has no numpy buffer format
        sl_parts.append(np.array(sl.astype(mx.float32)))
    return grads, loss_sum, np.concatenate(pw_parts), np.mean(np.stack(sl_parts), axis=0)


_MUON_EXCLUDED_LEAVES: frozenset[str] = frozenset(
    {
        "a_proj",
        "b_proj",
        "w_proj",
        "router",
        "b_res",
        "beta_proj",
        "forget_proj",
        "level_proj",
        "res1",
        "res2",
        "res_f",
        "alpha_proj",
        "eta_proj",
        "theta_proj",
        "W1_init",
        "W2_init",
    }
)


def is_muon_matrix_key(path: str, ndim: int) -> bool:
    """True for 2-D `layers.*` representation matrices stepped by Muon.

    Matches `step_torch.is_muon_matrix`: excludes low-rank scalar gate / router / mHC bias
    projections where Newton-Schulz orthogonalization harms correlated gating.
    """
    if not path.startswith("layers.") or ndim != 2:
        return False
    parts = path.split(".")
    if (
        "engrams" in parts
        or "engram" in parts
        or "tables" in parts
        or "stream_w" in parts
        or "mor_router" in parts
        or "gates" in parts
        or "inject_proj" in parts
    ):
        return False
    leaf = parts[-2] if parts[-1] == "weight" and len(parts) >= 2 else parts[-1]
    if leaf in _MUON_EXCLUDED_LEAVES:
        return False
    if leaf == "proj" and any(p.startswith("mhc") for p in parts):
        return False
    return True


def make_optimizer(o: dict):
    """AdamW, as every voyage has had; or, when `optim.muon` is named (14 November, the 300k juice experiments),
    Muon for the layers' matrices (the weight matrices inside `layers.`: attention and feed-forward) and AdamW for
    the rest (the embedding table, the norms' gains, the value-mix weights), as Muon's authors advise.
    `optim.muon`: {lr (default 0.02), momentum (0.95), weight_decay (0.01)}; its rate follows the same schedule
    as AdamW's, scaled by muon.lr / optim.lr."""
    _load_mlx()
    adamw = optim.AdamW(learning_rate=o["lr"], betas=list(o["betas"]), weight_decay=o["weight_decay"])
    mu = o.get("muon")
    if not mu:
        return adamw
    mu = mu if isinstance(mu, dict) else {}
    muon = optim.Muon(learning_rate=float(mu.get("lr", 0.02)), momentum=float(mu.get("momentum", 0.95)),
                      weight_decay=float(mu.get("weight_decay", 0.01)))
    return optim.MultiOptimizer([muon, adamw], [lambda path, w: is_muon_matrix_key(path, w.ndim)])


def set_lr(opt, lr: float, o: dict) -> None:
    """The step's rate on the optimiser: with Muon, its own rate scaled by the same schedule."""
    opt.learning_rate = lr
    if o.get("muon"):
        mu = o["muon"] if isinstance(o["muon"], dict) else {}
        opt.optimizers[0].learning_rate = lr * float(mu.get("lr", 0.02)) / o["lr"]


def build_model(spec: dict, vocab: int) -> Any:
    m = spec["model"]
    core = m.get("core") or "feedforward"
    if core != "feedforward":
        # 18 November: a core (hierarchical-recurrent, energy-recurrent) is built instead of the stack, has no text
        # head, and is driven by its arm harness. Building a GPT here and ignoring the switch is the failure this
        # refusal exists to prevent: a switch that is not wired looks exactly like a switch that does nothing.
        raise ValueError(
            f"model.core = {core!r} is not sailed by the fleet trainer: its voyage is "
            f"{'scripts/train_recurrent_arc.py' if core == 'hierarchical-recurrent' else 'scripts/train_energy_arc.py'} "
            f"(thorp/models/registry.py, CORES). A spec on the fleet trainer names model.core: feedforward."
        )
    mx.random.seed(spec["seed"])
    return registry.build(
        m["family"], m["preset"], vocab, m["context"], m.get("positions", "learned"),
        kv_heads=int(m.get("kv_heads") or 0),
        layers=m.get("layers"), width=m.get("width"), heads=m.get("heads"),
        **registry.hull_switches(m),  # only the switches the spec names (14 November): none, the old hull
    )


def init_model(spec: dict, vocab: int):
    """The run's model at initialisation (its own seed), in its compute precision: the untrained
    floor the probes and the curiosity ladder are measured against. build_model reseeds MLX's
    global generator; that is safe mid-run only because nothing in training draws from it after
    the model is built (the samples evaluator uses explicit keys)."""
    if backend_of(spec) == "torch":
        from nothingup.kernel import train_torch

        return train_torch.init_model(spec, vocab)
    m = build_model(spec, vocab)
    m.update(to_compute(m.parameters(), spec["optim"].get("precision", "bf16")))
    return m


def to_compute(master, precision: str):
    dt = mx.bfloat16 if precision == "bf16" else mx.float32
    return tree_map(lambda p: p.astype(dt), master)




def seeded_master(spec: dict, seed: dict, master, vocab: int, log, tokeniser_id: str | None = None) -> tuple:
    """The finished run `seed["run"]` grown into this spec's model (thorp/growth.py): the new fp32
    master weights, and {"mask", "values"} for the inherited part (flat, by weight name)."""
    import numpy as np

    from nothingup.kernel import growth
    spec_of = _ledger.spec_of

    rows = parent_run(seed["run"], "seeded_from", log)
    src_spec, src_rid = spec_of(rows), rows["run_id"]
    if src_spec.get("tokeniser", {}).get("vocab") != spec["tokeniser"]["vocab"] or src_spec[
        "tokeniser"
    ].get("train_on") != spec["tokeniser"].get("train_on"):
        raise ValueError("seeded_from: the seed must share this run's tokeniser")
    # the same vocabulary and list are not the same pieces: a cleaning that differs retrains the merges (11
    # November, the return leg: four ids of 2,048 had changed hands). Refuse rather than read the seed's weights
    # through another table; prepare() grafts the seed's pieces, so this only fires when that was bypassed.
    seed_ck = latest_checkpoint(src_rid)  # the reader takes a checkpoint's folder, not a run id (2 December)
    seed_tid = _checkpoint_tokeniser(seed_ck) if seed_ck else None
    if tokeniser_id and seed_tid and not tokmod.same_pieces(seed_tid, tokeniser_id):
        raise ValueError(
            f"seeded_from: {seed['run']} was trained with tokeniser {seed_tid[:12]} and this leg reads with "
            f"{tokeniser_id[:12]}, whose pieces differ: the inherited weights would read other pieces than they learned"
        )
    src_pos = src_spec["model"].get("positions", "learned")
    dst_pos = spec["model"].get("positions", "learned")
    if src_pos != dst_pos:
        raise ValueError("seeded_from: the seed must use the same kind of positions as this run")
    # the shapes the two runs were actually built with: build_model honours the layers/width/heads overrides,
    # so the growth must too (11 November: a seeded voyage with an override grew from the preset's shape)
    def _shape(m: dict) -> dict:
        return {"layers": m.get("layers"), "width": m.get("width"), "heads": m.get("heads")}

    src_cfg = registry.config(
        src_spec["model"]["preset"], vocab, src_spec["model"]["context"], src_pos, **_shape(src_spec["model"])
    )
    dst_cfg = registry.config(
        spec["model"]["preset"], vocab, spec["model"]["context"], dst_pos, **_shape(spec["model"])
    )
    ck = latest_checkpoint(src_rid)
    if seed.get("step") is not None:  # an earlier checkpoint of the seed run (its own lineage)
        ck = checkpoint_root(src_rid) / f"step-{int(seed['step'])}"
        if not (ck / "state.json").exists():
            raise LookupError(
                f"seeded_from: {seed['run']} has no checkpoint at step {seed['step']}"
            )
    assert ck is not None
    use_ema = bool(seed.get("use_ema"))
    weights_file = ck / ("ema.safetensors" if use_ema else "model.safetensors")
    if use_ema and not weights_file.exists():
        raise FileNotFoundError(
            f"seeded_from.use_ema: {seed['run']} at {ck.name} has no ema.safetensors: the stage asks for the "
            "averaged weights and will not fall back to model.safetensors"
        )
    if use_ema:
        loaded = mx.load(str(weights_file))
        assert isinstance(loaded, dict)
        src = {
            k: np.array(v)
            for k, v in tree_flatten(tree_unflatten([(k, v) for k, v in loaded.items() if not k.startswith("mtp_heads.")]))
        }
    else:
        src = {k: np.array(v) for k, v in tree_flatten(load_master(ck))}
    dst = {k: np.array(v) for k, v in tree_flatten(master)}
    new, mask = growth.inherit(src, src_cfg, dst, dst_cfg)  # whole for a same-shape seed, refused when grow cannot carry it
    share = sum(m.sum() for m in mask.values()) / sum(m.size for m in mask.values())
    log(
        f"seeded from {seed['run']} ({src_rid[:12]}, {src_cfg.layers}x{src_cfg.width}), "
        f"mode {seed.get('mode', 'free')}{' from EMA' if use_ema else ''}: {share:.1%} of the weights inherited"
    )
    # rebuilt on the master's own structure, so empty branches (a rotary layer's "rope": {}) survive
    from mlx.utils import tree_map_with_path

    grown = tree_map_with_path(
        lambda path, v: mx.array(new[path], dtype=mx.float32) if path in new else v, master
    )
    inherit = {
        "_use_ema": use_ema,
        "mask": {k: mx.array(v, dtype=mx.float32) for k, v in mask.items() if v.any()},
        "values": {k: mx.array(new[k], dtype=mx.float32) for k, v in mask.items() if v.any()},
    }
    return grown, inherit


def load_teacher(teach: dict, spec: dict, vocab: int, log):
    """A finished run's model, frozen, to teach from: same tokeniser, any class."""
    spec_of = _ledger.spec_of

    rows = parent_run(teach["run"], "teacher", log)
    t_spec, t_rid = spec_of(rows), rows["run_id"]
    if t_spec["tokeniser"].get("vocab") != spec["tokeniser"]["vocab"] or t_spec["tokeniser"].get(
        "train_on"
    ) != spec["tokeniser"].get("train_on"):
        raise ValueError("teacher: must share this run's tokeniser")
    t_model = build_model(t_spec, vocab)
    t_ck = latest_checkpoint(t_rid)
    assert t_ck is not None
    t_model.update(
        to_compute(load_master(t_ck), t_spec["optim"].get("precision", "bf16"))
    )
    t_model.freeze()
    mx.eval(t_model.parameters())
    log(
        f"teacher: {teach['run']} ({t_rid[:12]}), alpha {teach.get('alpha', 0.5)}, temperature {teach.get('temperature', 1.0)}"
    )
    return t_model


def transplant_heads(spec: dict, master, log) -> tuple:
    """Copy a finished run's heads for a star into this model (same class and tokeniser): the heads,
    chosen from the donor's last 'stars' artifact, are the best layer's two strongest for the star
    (one if it alone reaches the star's threshold); their query, key and value rows and their columns
    of the output projection are copied into the same layer and head slots, and with `pos` the
    position embeddings they read too. Returns the new master and a record of what was handed over."""
    import numpy as np

    STARS = protocols.require_hook("fleet_mod")().STARS
    spec_of = _ledger.spec_of

    t = spec["transplant"]
    rows = parent_run(t["from_run"], "transplant", log)
    donor_spec, donor_rid = spec_of(rows), rows["run_id"]
    if (
        donor_spec["model"]["preset"] != spec["model"]["preset"]
        or donor_spec["tokeniser"] != spec["tokeniser"]
    ):
        raise ValueError("transplant: the donor must be the same class with the same tokeniser")
    star = t.get("star", "previous_word")
    # the Nevermore's per-head scores live in its own artifact (real prose); the other stars in 'stars'
    kind, key = ("nevermore", "natural_scores") if star == "nevermore" else ("stars", star)
    text = reader().latest_artifact_text(donor_rid, kind)
    if text is None:
        raise LookupError(f"transplant: no {kind!r} artifact on {t['from_run']!r}")
    scores = np.array(json.loads(text)[key])  # layers x heads
    layer = int(np.sort(scores, axis=1)[:, -2:].sum(axis=1).argmax())
    order = list(np.argsort(scores[layer])[::-1])
    heads = order[:1] if scores[layer][order[0]] >= STARS[star].threshold else order[:2]
    d_ck = latest_checkpoint(donor_rid)
    assert d_ck is not None
    donor = dict(tree_flatten(load_master(d_ck)))
    flat = dict(tree_flatten(master))
    # the shape this model was built with, overrides included (build_model honours layers/width/heads): the bare preset
    # gave the wrong width and head size to a spec with an override, so the slices below cut the wrong rows (18 November)
    m = spec["model"]
    cfg = registry.config(
        m["preset"], flat["tok.weight"].shape[0], m["context"],
        layers=m.get("layers"), width=m.get("width"), heads=m.get("heads"),
    )
    D, hd = cfg.width, cfg.width // cfg.heads
    qkv, proj = f"layers.{layer}.attn.qkv.weight", f"layers.{layer}.attn.proj.weight"
    q_new, p_new = np.array(flat[qkv]), np.array(flat[proj])
    q_don, p_don = np.array(donor[qkv]), np.array(donor[proj])
    for h in heads:
        for b in range(3):  # q, k, v rows of this head
            r = slice(b * D + h * hd, b * D + (h + 1) * hd)
            q_new[r] = q_don[r]
        p_new[:, h * hd : (h + 1) * hd] = p_don[:, h * hd : (h + 1) * hd]
    flat[qkv], flat[proj] = mx.array(q_new), mx.array(p_new)
    if t.get("pos", True):
        flat["pos.weight"] = donor["pos.weight"]
    if t.get("tok"):  # the deck: the token embeddings the heads learned to read
        flat["tok.weight"] = donor["tok.weight"]
    below = list(range(layer)) if t.get("below") else []
    for (
        i
    ) in below:  # and the layers beneath them, whole, so the stream they read is the one they knew
        for k in [k for k in donor if k.startswith(f"layers.{i}.")]:
            flat[k] = donor[k]
    if t.get("ln", t.get("below")):  # the heads' own LayerNorm, which scales what they read
        flat[f"layers.{layer}.ln1.weight"] = donor[f"layers.{layer}.ln1.weight"]
    handed = {
        "from_run": t["from_run"],
        "from_run_id": donor_rid,
        "star": star,
        "layer": layer,
        "heads": [int(h) for h in heads],
        "donor_scores": [float(scores[layer][h]) for h in heads],
        "pos": bool(t.get("pos", True)),
        "tok": bool(t.get("tok")),
        "below": below,
        "ln": bool(t.get("ln", t.get("below"))),
    }
    log(
        f"transplant: {star} heads {handed['heads']} of layer {layer} from {t['from_run']} (scores {handed['donor_scores']}), position embeddings {'too' if handed['pos'] else 'not'}"
    )
    return tree_unflatten(list(flat.items())), handed


def scale_inherited(grads, mask: dict, scale: float):
    flat = dict(tree_flatten(grads))
    for k, m in mask.items():
        flat[k] = flat[k] * (m * scale + (1.0 - m))
    return tree_unflatten(list(flat.items()))


def shaped_like(loaded, template):
    """`loaded` (a tree rebuilt from a flat checkpoint) in `template`'s shape: every branch the template has is
    kept; where the loaded tree lacks one that holds no arrays (a module with no weights, as nn.RoPE), the
    template's empty branch is put in; a missing branch that does hold weights is an error, as before."""
    if isinstance(template, dict):
        src = loaded if isinstance(loaded, dict) else {}
        out = {}
        for k, v in template.items():
            if k in src:
                out[k] = shaped_like(src[k], v)
            elif not tree_flatten(v):
                out[k] = v
            else:
                raise KeyError(f"the checkpoint has no {k!r}")
        for (
            k,
            v,
        ) in (
            src.items()
        ):  # what the checkpoint holds beyond the template (the step, the learning rate)
            out.setdefault(k, v)
        return out
    if isinstance(template, (list, tuple)):
        src = loaded if isinstance(loaded, (list, tuple)) else []
        out = [
            shaped_like(src[i], v)
            if i < len(src)
            else (v if not tree_flatten(v) else shaped_like(None, v))
            for i, v in enumerate(template)
        ]
        return type(template)(out) if isinstance(template, tuple) else out
    return template if loaded is None else loaded


def restore_inherited(master, inherit: dict):
    flat = dict(tree_flatten(master))
    for k, m in inherit["mask"].items():
        flat[k] = flat[k] * (1.0 - m) + inherit["values"][k] * m
    return tree_unflatten(list(flat.items()))


# the words that open a conclusion: the conclusion-weighted tack (the two-fact problem, round 2)
CONCLUSION_WORDS = (
    "so",
    "therefore",
    "hence",
    "thus",
    "consequently",
    "accordingly",
    "follows",
    "wherefore",
)
CONCLUSION_SPAN = 8  # pieces after the word that count as its conclusion




def copy_mask(x, y, kind: str, markers: Any = None):
    """(batch, time) bool: the guesses the earlier text in the window could answer. "induction": the
    target at t followed an earlier occurrence of the token at t (what a Nevermore can get right);
    "duplicate": the target at t appeared earlier in the window; "conclusion": the target is one of
    the CONCLUSION_SPAN pieces after a word that opens a conclusion ("so", "therefore", "hence"...),
    the moment of concluding, where two facts must be put together."""
    T = x.shape[1]
    if kind == "conclusion":
        if markers is None or markers.size == 0:
            return mx.zeros(x.shape, dtype=mx.bool_)
        is_mark = (x[:, :, None] == markers[None, None, :]).any(axis=-1)  # (batch, time)
        # t is in a conclusion when a marker sits at some j with t - SPAN < j <= t
        win = mx.tril(mx.ones((T, T), dtype=mx.bool_), k=0) & ~mx.tril(
            mx.ones((T, T), dtype=mx.bool_), k=-CONCLUSION_SPAN
        )
        return (is_mark[:, None, :] & win[None, :, :]).any(axis=-1)
    if kind == "induction":
        before = mx.tril(mx.ones((T, T), dtype=mx.bool_), k=-1)  # j < t
        hit = (x[:, :, None] == x[:, None, :]) & (y[:, :, None] == y[:, None, :]) & before
    elif kind == "duplicate":
        upto = mx.tril(mx.ones((T, T), dtype=mx.bool_), k=0)  # j <= t
        hit = (y[:, :, None] == x[:, None, :]) & upto
    else:
        raise ValueError(f"unknown copy_weight kind {kind!r}")
    return hit.any(axis=-1)


def copy_weighted(ce, x, y, cw: dict, markers: Any = None):
    w = 1.0 + float(cw["alpha"]) * copy_mask(x, y, cw.get("kind", "induction"), markers).astype(
        mx.float32
    )
    return (ce * w).sum() / w.sum()


# ---------------------------------------------------------------- the metre scaffold
# (Justin, 2026-11-07 23:10: "pretraining is broken up into phases, the insertion of the metre topics and then
# normal training on content"). optim.scaffold pulls chosen heads' attention toward a metre card's pattern, a
# rule over the token ids (thorp/viable/s5_policy/deck.py: metre needs no teacher), while the model reads text as
# always. Three phases of one voyage: **metre** (the scaffold at full weight, to `hold` of the voyage), **fade**
# (eased linearly to zero by `fade`), **content** (the language-model loss alone). A card still played after the
# fade is held by heart; `fade: null` never releases it (the ceiling arm). `release` (a share of the voyage, at or
# after `fade`) sets the weight to 0 from there, past any floor: the last stretch read by heart (the 21m, 2026-11-08).
#
#   optim:
#     scaffold:
#       weight: 1.0
#       hold: 0.05
#       fade: 0.25
#       heads: [{layer: 0, head: 0, card: previous_word}, {layer: 1, head: 0, card: induction}]

METRE_PATTERNS = (
    "previous_word", "induction", "duplicate_word", "sink", "delimiter", "words_back",
    "number_spotter", "order_word", "premise_marker", "rare_word",
)  # fmt: skip
RIDDLES = (
    "comparator",
    "bridge",
)  # the riddle cards the scaffold can pull on composed items (thorp/riddles.py)
KEYED = (
    "delimiter",
    "number_spotter",
    "order_word",
    "premise_marker",
)  # a class of pieces, read off the vocabulary


def metre_flags(tok, recipe: list[str]) -> dict:
    """The per-piece tables the keyed metre cards' rules read: a bool per vocabulary id for the delimiter and the
    three word classes (as stars.py and pips.py read them), and for the rare word each piece's rarity on the shelf
    (-log frequency, less the commonest piece's, so the commonest weighs nothing)."""
    pips, stars = protocols.require_hook("eval_pips_mod")(), protocols.require_hook("eval_stars_mod")()

    out = {"delimiter": mx.array(stars.delimiters(tok))}
    for k in ("number_spotter", "order_word", "premise_marker"):
        out[k] = mx.array(pips.flags(tok, k))
    r = stars.rarity(tok, recipe)
    if r is not None:
        out["rare_word"] = mx.array((r - r.min()).astype("float32"))
    return out


def metre_target(x, card: str, flags: dict | None = None):
    """((batch, time, time) target attention, each row summing to 1 or 0; (batch, time) rows that have one): each
    metre card's pattern, a rule over the token ids (thorp/viable/s5_policy/deck.py).

    previous_word: the piece before (t - 1). words_back: two pieces back (t - 2). induction: the pieces that
    followed an earlier copy of this piece (key j where x[j - 1] == x[t] and j <= t). duplicate_word: the earlier
    copies of this piece. sink: the first piece. delimiter, number_spotter, order_word, premise_marker: the earlier
    pieces of the card's class (flags). rare_word: every earlier piece, weighted by its rarity. Shared evenly (or
    by weight) among the keys a row has."""
    B, T = x.shape
    before = mx.tril(mx.ones((T, T), dtype=mx.bool_), k=-1)[None]  # keys j < t
    if card == "previous_word":
        hit = mx.broadcast_to(mx.eye(T, k=-1, dtype=mx.bool_)[None], (B, T, T))
    elif card == "words_back":
        hit = mx.broadcast_to(mx.eye(T, k=-2, dtype=mx.bool_)[None], (B, T, T))
    elif card == "induction":
        eq = x[:, :, None] == x[:, None, :]  # (t, p): the same piece
        shifted = mx.concatenate(
            [mx.zeros((B, T, 1), dtype=mx.bool_), eq[:, :, :-1]], axis=2
        )  # (t, p + 1)
        hit = shifted & mx.tril(mx.ones((T, T), dtype=mx.bool_), k=0)[None]
    elif card == "duplicate_word":
        hit = (x[:, :, None] == x[:, None, :]) & before
    elif card == "sink":
        first = (mx.arange(T)[None, :] == 0) & (mx.arange(T)[:, None] >= 1)
        hit = mx.broadcast_to(first[None], (B, T, T))
    elif card in KEYED:
        if not flags or card not in flags:
            raise ValueError(f"the {card} rule needs its class of pieces (metre_flags)")
        k = flags[card][x]  # (batch, time): the piece is of the class
        hit = k[:, None, :] & before
    elif card == "rare_word":
        if not flags or "rare_word" not in flags:
            raise ValueError("the rare word's rule needs the shelf's rarities (metre_flags)")
        hit = flags["rare_word"][x][:, None, :] * before.astype(mx.float32)
    else:
        raise ValueError(f"no metre pattern for {card!r} (have {', '.join(METRE_PATTERNS)})")
    hit = hit.astype(mx.float32)
    n = hit.sum(axis=-1)
    return hit / mx.maximum(n, 1e-6)[..., None], n > 0












def scaffold_phase(step: int, total: int, sc: dict) -> str:
    if sc.get("release") is not None and step >= float(sc["release"]) * total:
        return "release"
    if sc.get("fade") is None or step < float(sc.get("hold", 0.0)) * total:
        return "metre"
    return "fade" if step < float(sc["fade"]) * total else "content"


def scaffold_picks(sc: dict) -> dict[int, list[int]]:
    picks: dict[int, list[int]] = {}
    for h in sc["heads"]:
        picks.setdefault(int(h["layer"]), []).append(int(h["head"]))
    return picks




def scaffold_head_losses(
    pats: dict, x, sc: dict, targets: dict | None = None, flags: dict | None = None
) -> list:
    """Each scaffolded head's distance from its card: the cross-entropy from the card's pattern to the head's
    attention, over the queries that have a target, whatever the pull's weight. The probe phase reads these
    while the weight is zero: the leak when the pull goes, the recovery when it returns."""
    out = []
    for h in sc["heads"]:
        card = h["card"]
        tgt, has = targets[card] if targets and card in targets else metre_target(x, card, flags)
        p = pats[(int(h["layer"]), int(h["head"]))]
        ce = -(tgt * mx.log(p + 1e-9)).sum(axis=-1)
        hf = has.astype(mx.float32)
        out.append((ce * hf).sum() / mx.maximum(hf.sum(), 1.0))
    return out


def scaffold_loss(
    pats: dict,
    x,
    sc: dict,
    targets: dict | None = None,
    flags: dict | None = None,
    on=None,
    weights=None,
    per_head: list | None = None,
):
    """The mean, over the scaffolded heads (those started, when `on` is given), of the cross-entropy from the card's
    pattern to the head's attention (over the queries that have a target). Its floor is the target's own entropy
    (0 for previous-word). `weights` gives one weight a head, so a card can fade out while another holds (the
    induction's own fade, 10 November). `per_head` passes the heads' distances in when the caller has them."""
    out = per_head if per_head is not None else scaffold_head_losses(pats, x, sc, targets, flags)
    if on is None:
        if weights is None:
            return sum(out) / len(out)
        return sum(weights[i] * v for i, v in enumerate(out)) / len(out)
    denom = mx.maximum(on[: len(out)].sum(), 1.0)
    if weights is None:
        return sum(on[i] * v for i, v in enumerate(out)) / denom
    return sum(weights[i] * on[i] * v for i, v in enumerate(out)) / denom


def check_scaffold(sc: dict, layers: int, heads: int) -> None:
    for h in sc.get("heads") or []:
        if h.get("card") not in METRE_PATTERNS:
            raise ValueError(
                f"scaffold card {h.get('card')!r}: only metre cards with a rule ({', '.join(METRE_PATTERNS)})"
            )
        if not (0 <= int(h["layer"]) < layers and 0 <= int(h["head"]) < heads):
            raise ValueError(f"scaffold head {h} is not in a {layers} x {heads} model")
        # a head may carry its own schedule (10 November, the induction fade)
        for key in ("hold", "fade", "floor"):
            if h.get(key) is not None and not 0.0 <= float(h[key]) <= 1.0:
                raise ValueError(f"scaffold head {h['card']}: {key} must be a share from 0 to 1")
        if h.get("release") is not None:
            rel = float(h["release"])
            fade = h.get("fade", sc.get("fade"))
            if fade is None or not float(fade) <= rel < 1.0:
                raise ValueError(
                    f"scaffold head {h['card']}: release must be at or after its fade's end, under 1"
                )
        if h.get("fade") is not None and h.get("hold") is not None:
            if float(h["fade"]) < float(h["hold"]):
                raise ValueError(f"scaffold head {h['card']}: fade before hold")
    for x in [*(sc.get("heads") or []), *(sc.get("riddles") or {}).values()]:
        if not 0.0 <= float(x.get("from", 0.0)) < 1.0:
            raise ValueError(
                f"scaffold start {x}: `from` is a share of the voyage, from 0 to under 1"
            )
    if not sc.get("heads") and not sc.get("riddles"):
        raise ValueError("scaffold names no heads")
    last = -1.0
    for p in sc.get("probes") or []:
        if not 0.0 <= float(p.get("at", -1)) < 1.0 or int(p.get("steps", 0)) < 1:
            raise ValueError(f"scaffold probe {p}: `at` is a share of the voyage, `steps` at least 1")
        if not 0.0 <= float(p.get("to", 0.0)) < 1.0:
            raise ValueError(f"scaffold probe {p}: `to` scales the pull down, from 0 to under 1")
        if float(p["at"]) <= last:
            raise ValueError(f"scaffold probe {p}: the probes are in order and do not repeat")
        last = float(p["at"])
    if sc.get("release") is not None:
        rel = float(sc["release"])
        if not float(sc.get("fade") or 0.0) <= rel < 1.0:
            raise ValueError(
                f"scaffold release {rel}: a share of the voyage at or after the fade's end, under 1"
            )
    for key, r in (sc.get("riddles") or {}).items():
        if key not in RIDDLES:
            raise ValueError(f"scaffold riddle {key!r}: the riddles are {', '.join(RIDDLES)}")
        if not 0 <= int(r["layer"]) < layers or ("head" in r and not 0 <= int(r["head"]) < heads):
            raise ValueError(f"scaffold riddle {key} {r} is not in a {layers} x {heads} model")


def run_evaluators(spec, rid, step, model, prep, rec: Any, log, total: bool = True) -> dict:
    """Run the spec's evaluators at `step` and record what each returns. Beside the step's `eval/seconds` it
    records `eval/seconds/<evaluator>` (11 November, item 5: the ledger held only the total, so which evaluator
    cost a voyage its hours could not be read), written only when that evaluator returned, so the per-evaluator
    figure also marks a step as scored on it (`score`). `total=False` (an offline score) leaves the step's
    `eval/seconds`, the loop's own cost, as the loop wrote it."""
    books = prep.books()
    ctx = evaluators.EvalContext(
        run_id=rid,
        step=step,
        model=model,
        tokeniser=prep.tokeniser,
        context=spec["model"]["context"],
        sets=prep.eval_sets,
        languages={b: books[b].language for b in books},
        recipe=list(prep.recipe),
        init_model=lambda: init_model(spec, prep.tokeniser.vocab_size),
        options=dict((spec.get("eval") or {}).get("options") or {}),
    )
    if "ce_bpb" in spec["eval"]["evaluators"]:  # the only evaluator that writes evals rows, so a
        # re-score with others alone (bpb_split, laws) leaves the step's scores in place
        rec.clear_step(rid, step, tables=("evals",), sets=list(prep.eval_sets))
    t0 = time.time()
    merged = {}
    took: dict[str, float] = {}
    for name in spec["eval"]["evaluators"]:
        t1 = time.time()
        try:
            res = evaluators.get(name)(ctx)
        except Exception as e:  # noqa: BLE001
            # the score (ce_bpb) may stop a run; any other evaluator that fails is recorded at the
            # step and skipped, so a probe or the ladder can never cost a night's training
            if name == "ce_bpb":
                raise
            msg = f"{name} failed at step {step}: {e.__class__.__name__}: {e}"
            train_common.alert(log, "eval_missed", f"run {rid[:12]}: {msg}")
            rec.artifact(
                rid, step, "eval_error", "", "", json.dumps({"evaluator": name, "error": msg})
            )
            continue
        if res.evals:
            # a re-score of this step replaces this evaluator's rows rather than adding a second copy (27 November:
            # the clear above covers the held-out book sets only, and 1,911 task-* groups were doubled)
            mine = sorted({r["set"] for r in res.evals} - set(prep.eval_sets))
            if mine:
                rec.clear_step(rid, step, tables=("evals",), sets=mine)
            rec.evals(res.evals)
        if not (res.evals or res.metrics or res.artifacts):
            train_common.alert(log, "eval_missed", f"run {rid[:12]}: {name} returned no reading at step {step}")
        ver = evaluators.version(name)
        if ver is not None:
            res.metrics = {**res.metrics, f"eval/version/{name}": float(ver)}
        if res.metrics:
            rec.metrics(rid, step, res.metrics)
            merged.update(res.metrics)
        for a in res.artifacts:
            rec.artifact(
                rid, step, a["kind"], a.get("path", ""), a.get("sha1", ""), a.get("text", "")
            )
        took[f"eval/seconds/{name}"] = time.time() - t1
    rec.metrics(rid, step, ({"eval/seconds": time.time() - t0} if total else {}) | took)
    log(f"eval @ {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in merged.items()))
    return merged


# ---------------------------------------------------------------- offline evaluation (11 November, item 5)
#
# The evaluators ran inside the loop: 39% of the 50m reading stage's hired hours, 80% of the torch 9m parity run.
# `eval.offline: [names]` takes the named evaluators out of the loop. At each evaluation step that would have run
# them, the loop keeps the weights instead (the step's checkpoint when it is a checkpoint step, else a weights-only
# snapshot `eval-<step>` beside the checkpoints) and records an `eval_offline` artifact naming what it deferred.
# `thorp score <run>` (train.score) then scores those steps from the saved weights, writing the metrics at the step
# the loop would have, and removes each snapshot once every evaluator deferred at its step has been scored. A spec
# without the key evaluates exactly as before.

SNAPSHOT_PREFIX = "eval-"


# The evaluators that write text (they generate, a piece at a time) and the metrics each writes (19 November, the
# training ROI analysis). On a hired box they were 2.5 of its 3.0 hours of readings that week, at 50 to 130 seconds a
# reading against 4 to 6 on this Mac (the torch decoder is launch-bound on a small model), while the GPU sat idle. So a
# box defers them (`deferred_abroad`), and this Mac scores them from the weights the box brings home (the coordinator
# queues `thorp score`, lanes.queue_deferred_scores). The prefixes say which milestone reads which of them.
WRITERS: dict[str, tuple[str, ...]] = {
    # question_gain is not here (27 November): it reads the reply's losses and writes no text, so a box keeps it
    "tools": ("tools/",), "reasoning": ("reasoning/",), "answers": ("answers/",),
    "ifeval": ("ifeval/",), "bfcl": ("bfcl/",), "arc": ("arc/",), "search": ("search/",),
    "ned_kelly": ("ned_kelly/",), "tools_generalisation": ("tool/",), "browser_tools": ("browser_tools/",),
    "ontology_v2": ("ontology_v2/",),
    "goal_ladder": ("goal_ladder/prose/",), "goal_ladder_general": ("goal_ladder/general/",),
    "goal_ladder_tools": ("goal_ladder/tools/",), "goal_ladder_terminal": ("goal_ladder/terminal/",),
}  # fmt: skip
DEFER_ABROAD_ENV = "NOTHINGUP_DEFER_ABROAD"  # "0" keeps every evaluator in the loop on a box, as before 19 November










def save_snapshot(rid: str, step: int, master, torch: bool = False) -> Path:
    """`eval-<step>`: the master weights only, as a checkpoint's model.safetensors (no optimiser state), written to a
    temporary name and renamed, so a reader never sees half of one. `master` is the MLX loop's tree of fp32 weights,
    or, with `torch`, the torch loop's dict of fp32 tensors."""
    import shutil

    d = checkpoint_root(rid) / f"{SNAPSHOT_PREFIX}{step}"
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    if torch:
        from nothingup.kernel.train_torch import save_flat

        save_flat(tmp / "model.safetensors", {k: v.detach().cpu().numpy() for k, v in master.items()})
    else:
        mx.save_safetensors(str(tmp / "model.safetensors"), dict(tree_flatten(master)))
    (tmp / "state.json").write_text(json.dumps({"run_id": rid, "step": step, "weights_only": True}, indent=1))
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)
    return d


# The evaluators read at a voyage's last reading only (19 November, the training ROI analysis): one 21m on this Mac
# spent 4.4 h of its 11 h of steps reading content_probe (645 s), bfcl (385 s) and ifeval at every one of its 15 full
# readings. A milestone that reads one keeps it at every reading (a milestone is judged in the loop); NOTHINGUP_AT_END=0
# reads them at every reading, as before.
AT_END = ("content_probe", "ifeval", "bfcl")
AT_END_ENV = "NOTHINGUP_AT_END"
_AT_END_PREFIX = {"content_probe": "content_probe/", "ifeval": "ifeval/", "bfcl": "bfcl/"}


def at_end_only(spec: dict) -> list[str]:
    """The evaluators this voyage reads at its last reading only: AT_END, less any a milestone reads."""
    if os.environ.get(AT_END_ENV, "1") == "0":
        return []
    read = [str(m.get("metric") or "") for m in spec.get("milestones") or [] if isinstance(m, dict)]
    return [n for n in AT_END if not any(r.startswith(_AT_END_PREFIX[n]) for r in read)]


def aboard_every(spec: dict) -> int:
    """`score_aboard_every` (a label, 26 November, Justin: "Yes, do it"): the writers kept aboard (`score_aboard`) are
    read at every Nth full reading and at the last, not at every one. The 70m flagship's browser_tools reading took
    24 minutes of every 77 on 2 x RTX 5090 (500 asks, thinking on and off), ~23 h of its voyage; at every 4th the
    held-out bpb is still read at every reading. 1 (or no key) reads them at every reading, as before."""
    n = spec.get("score_aboard_every", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"score_aboard_every must be a whole number of readings, 1 or more, not {n!r}")
    return n


def thinned_aboard(spec: dict, step: int) -> list[str]:
    """The writers kept aboard that this full reading at `step` passes over (`aboard_every`): none at every Nth
    reading, and never one a milestone reads (a milestone is judged in the loop, so its evaluator reads every time).
    Passed over, not deferred: a deferred reading would queue the Mac's 1 h 40 min `thorp score` for each."""
    n = aboard_every(spec)
    if n == 1 or step % (n * int(spec["eval"]["every_steps"])) == 0:
        return []
    read = [str(m.get("metric") or "") for m in spec.get("milestones") or [] if isinstance(m, dict)]
    return [
        w for w in spec.get("score_aboard") or []
        if w in WRITERS and not any(r.startswith(WRITERS[w]) for r in read)
    ]  # fmt: skip


def evaluate_in_loop(
    spec, rid, step, model, prep, rec: Any, log, names: list[str], offline: list[str], saved: bool, master,
    last: bool = True,
) -> dict:
    """One of the loop's evaluations: `names` at `step`, except those in eval.offline. With nothing offline it is
    run_evaluators exactly as the loop called it before. A deferred evaluator's weights are the step's checkpoint
    when `saved` (the loop writes it straight after), else `master` is written as the snapshot eval-<step>. Before the
    voyage's last reading (`last` False), the `at_end_only` evaluators are left for it."""
    if not last:
        held = [n for n in names if n in at_end_only(spec)]
        if held:
            names = [n for n in names if n not in held]
            log(f"eval @ {step}: {', '.join(held)} kept for the last reading")
            if not names:
                return {}
        thin = [n for n in names if n in thinned_aboard(spec, step)]
        if thin:
            names = [n for n in names if n not in thin]
            span = aboard_every(spec) * int(spec["eval"]["every_steps"])
            log(f"eval @ {step}: {', '.join(thin)} read every {span:,} steps (score_aboard_every), "
                f"next at {(step // span + 1) * span:,}")
            if not names:
                return {}
    if spec["eval"]["evaluators"] == names:
        full = spec
    else:  # a light evaluation, as the loop has always built it
        ev = spec["eval"]
        full = {**spec, "eval": {**ev, "evaluators": names}}
        # `eval.light.options` (1 December, the hull-screen scorecard): a reading's cheap form may also read a cheap
        # form of an evaluator (niah_bpb's in-domain pass), the full form (the 4k/8k extrapolation) left for the last.
        light_opts = (ev.get("light") or {}).get("options")
        if light_opts:
            merged_opts = dict(ev.get("options") or {})
            for k, v in light_opts.items():
                if isinstance(v, dict) and isinstance(merged_opts.get(k), dict):
                    merged_opts[k] = {**merged_opts[k], **v}
                else:
                    merged_opts[k] = v
            full["eval"]["options"] = merged_opts
    later = [n for n in names if n in offline]
    if not later:
        return run_evaluators(full, rid, step, model, prep, rec, log)
    now = [n for n in names if n not in offline]
    latest = (
        run_evaluators({**spec, "eval": {**spec["eval"], "evaluators": now}}, rid, step, model, prep, rec, log)
        if now
        else {}
    )
    where = f"step-{step}" if saved else save_snapshot(rid, step, master, backend_of(spec) == "torch").name
    rec.artifact(rid, step, "eval_offline", where, "", json.dumps({"evaluators": later, "weights": where}))
    log(f"eval @ {step}: {', '.join(later)} deferred to `thorp score` ({where})")
    return latest


RECIPE_INLINE_LIMIT = 500
RECIPE_TOP_FALLBACK_LIMIT = 25
EVAL_SETS_MISSING_LIMIT = 50


def trim_eval_sets_missing(
    missing: dict[str, Any] | None, eval_set_names: set[str] | None = None, *, limit: int = EVAL_SETS_MISSING_LIMIT
) -> dict[str, Any]:
    """Keep only eval-set missing entries (never `recipe`'s hundreds of thousands of IDs) and cap each list."""
    if not isinstance(missing, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in missing.items():
        if k == "recipe":
            continue
        if eval_set_names is not None and k not in eval_set_names:
            continue
        out[k] = v[:limit] if isinstance(v, list) and len(v) > limit else v
    return out


def summarize_recipe(
    books: list[dict[str, Any]],
    *,
    inline_limit: int = RECIPE_INLINE_LIMIT,
    top_fallback_limit: int = RECIPE_TOP_FALLBACK_LIMIT,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Keep small recipes inline; compact large recipes (> inline_limit books) into `summary_v1` (~3 KB)
    because full per-document bindings live in `fleet.run_documents`."""
    if len(books) <= inline_limit:
        return books
    total_tokens = 0
    total_bytes = 0.0
    by_fam: dict[str, dict[str, Any]] = {}
    for b in books:
        toks = int(b.get("tokens") or 0)
        bpt = float(b.get("bytes_per_token") or 0.0)
        b_bytes = toks * bpt
        total_tokens += toks
        total_bytes += b_bytes
        fam = str(b.get("family") or "")
        agg = by_fam.setdefault(fam, {"family": fam, "books": 0, "tokens": 0, "bytes": 0.0})
        agg["books"] += 1
        agg["tokens"] += toks
        agg["bytes"] += b_bytes
    family_rows = [
        {"family": v["family"], "books": v["books"], "tokens": v["tokens"], "bytes": int(round(v["bytes"]))}
        for v in sorted(by_fam.values(), key=lambda x: -x["tokens"])
    ]
    top_fb = sorted(
        books,
        key=lambda b: (float(b.get("byte_fallback_rate") or 0.0), int(b.get("tokens") or 0)),
        reverse=True,
    )[:top_fallback_limit]
    return {
        "format": "summary_v1",
        "n_books": len(books),
        "tokens": total_tokens,
        "bytes": int(round(total_bytes)),
        "by_family": family_rows,
        "top_fallback": top_fb,
    }


def record_eval_sets(rid: str, step: int, prep: Prepared, rec: Any) -> None:
    """The held-out books scored from this step on, with titles and families, as an artifact."""
    books = prep.books()
    sets = {
        name: [
            {
                "book_id": b,
                "title": books[b].title,
                "language": books[b].language,
                "family": books[b].family,
                "bytes": prep.tokeniser.text_bytes(b) if prep.tokeniser else books[b].bytes,
            }
            for b in ids
        ]
        for name, ids in prep.eval_sets.items()
    }
    rec.artifact(
        rid,
        step,
        "eval_sets",
        "",
        "",
        json.dumps(
            {"sets": sets, "missing": trim_eval_sets_missing(prep.missing, set(prep.eval_sets))},
            ensure_ascii=False,
        ),
    )


def record_setup(spec, rid, prep: Prepared, stream: data.Stream, counts: dict, rec: Any):
    books = prep.books()
    stats = prep.tokeniser.stats()
    recipe = [
        {
            "book_id": b,
            "title": books[b].title,
            "family": books[b].family,
            "language": books[b].language,
            "tokens": int(len(shards.load(prep.tokeniser.id, b))),
            **{k: stats.get(b, {}).get(k) for k in ("bytes_per_token", "byte_fallback_rate")},
        }
        for b in prep.recipe
    ]
    rec.artifact(rid, 0, "recipe", "", "", json.dumps(summarize_recipe(recipe), ensure_ascii=False))
    library = protocols.require_hook("library_mod")()  # the library aboard this voyage, as it was when it sailed

    rec.artifact(rid, 0, "library", "", "", json.dumps(library.carried(spec), ensure_ascii=False))
    record_eval_sets(rid, 0, prep, rec)
    rec.artifact(rid, 0, "tokeniser", str(prep.tokeniser.dir), prep.tokeniser.id, "")
    rec.metrics(
        rid,
        0,
        {
            "model/params_total": counts["total"],
            "model/params_embedding": counts["embedding"],
            "model/params_non_embedding": counts["non_embedding"],
            "plan/total_steps": stream.total_steps,
            "plan/tokens_total": stream.total_steps * stream.tokens_per_step,
            "plan/unique_tokens": stream.unique_tokens,
            "plan/passes": stream.passes,
        },
    )



def riddle_losses(mdl, rb: dict, riddle_cfg: dict) -> list:
    """The riddles' pulls on this step's composed items: the comparator's head onto the year to exceed; the
    bridge's logit lens preferring the middle term to the distractor."""
    out = []
    for key in ("comparator", "bridge"):
        r = riddle_cfg.get(key)
        if r is None:
            out.append(mx.array(0.0))
            continue
        w = float(r.get("weight", 1.0))
        if key == "comparator":
            t, q, m = rb["comparator"]
            li, hi = int(r["layer"]), int(r["head"])
            _, pats = mdl.forward_attending(t, {li: [hi]})
            p = pats[(li, hi)]
            row = mx.take_along_axis(
                p, mx.broadcast_to(q[:, None, None], (p.shape[0], 1, p.shape[2])), axis=1
            )[:, 0, :]
            out.append(w * (-(m * mx.log(row + 1e-9)).sum(axis=-1)).mean())
        else:
            t, q, bb, dd = rb["bridge"]
            h = mdl.hidden(t)[int(r["layer"])]
            hq = mx.take_along_axis(
                h, mx.broadcast_to(q[:, None, None], (h.shape[0], 1, h.shape[2])), axis=1
            )[:, 0, :]
            lg = mdl.tok.as_linear(mdl.ln_f(hq)).astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            diff = (
                mx.take_along_axis(lp, bb[:, None], axis=1)[:, 0]
                - mx.take_along_axis(lp, dd[:, None], axis=1)[:, 0]
            )
            out.append(w * mx.logaddexp(mx.array(0.0), -diff).mean())
    return out


def teacher_targets(teacher, x, sc: dict) -> dict | None:
    """The teacher's own heads as the scaffold's target (the third way to push a bigger ship's cards into a
    smaller one, 8 November: "all the metre cards from 50m being pushed into Pan early"). The heads themselves
    cannot be copied across classes (the 50m is 12x8x64, Pan 2x2x32), so what transfers is the distribution the
    donating head puts on the same tokens — what the card does, not the weights that do it. A head with no
    `teacher_head` falls back to its card's rule, so one arm may mix the two."""
    if teacher is None:
        return None
    t_picks: dict[int, list[int]] = {}
    for h in sc.get("heads") or []:
        if h.get("teacher_head") is not None:
            t_picks.setdefault(int(h["teacher_layer"]), []).append(int(h["teacher_head"]))
    if not t_picks:
        return None
    _, tp = teacher.forward_attending(x, t_picks)
    out = {}
    for h in sc["heads"]:
        if h.get("teacher_head") is None:
            continue
        a = mx.stop_gradient(
            tp[(int(h["teacher_layer"]), int(h["teacher_head"]))].astype(mx.float32)
        )
        out[h["card"]] = (a, mx.ones(a.shape[:-1], dtype=mx.float32))
    return out


def empty_riddles() -> dict:
    """The riddles' items when the scaffold has none: the shapes the compiled step expects."""
    return {
        "comparator": (mx.zeros((1, 2), dtype=mx.int32),) * 3,
        "bridge": (mx.zeros((1, 2), dtype=mx.int32),) * 4,
    }


def riddle_batch(step: int, riddle_cfg: dict, pools: dict, no_riddles: dict) -> dict:
    """This step's composed items for each riddle, as arrays."""
    if not riddle_cfg:
        return no_riddles
    from nothingup.kernel import riddles

    out = dict(no_riddles)
    for key, r in riddle_cfg.items():
        d = riddles.draw(pools[key], step, int(r.get("items", 16)))
        if key == "comparator":
            out[key] = (mx.array(d["tokens"]), mx.array(d["q"]), mx.array(d["target"]))
        else:
            out[key] = (
                mx.array(d["tokens"]),
                mx.array(d["q"]),
                mx.array(d["b"]),
                mx.array(d["d"]),
            )
    return out



def scoring_model(spec: dict, vocab: int, ckpt: Path, model=None):
    """The run's model in its compute precision with a checkpoint's (or an eval snapshot's) weights, as the loop held
    it at that step. Either backend's weights load in the torch model. `model`, when given, is reused."""
    if backend_of(spec) == "torch":
        from nothingup.kernel import train_torch

        if model is None:
            return train_torch.load_model(spec, vocab, ckpt)
        train_torch.set_weights(model, train_torch.load_master(ckpt, model.device))
        return model
    model = model if model is not None else build_model(spec, vocab)
    model.update(to_compute(load_master(ckpt), spec["optim"].get("precision", "bf16")))
    return model


def saved_weights(rid: str) -> dict[int, Path]:
    """Every finished set of weights a run has on disk, by step: its checkpoints (step-N) and its eval snapshots
    (eval-N; where both exist, the snapshot, which is the one to consume). A name still being written (`.tmp`) or
    without its state.json is not finished and is left out, so a voyage at sea is read safely."""
    root = checkpoint_root(rid)
    out: dict[int, Path] = {}
    if not root.is_dir():
        return out
    for p in sorted(root.iterdir()):
        for prefix in ("step-", SNAPSHOT_PREFIX):
            n = p.name.removeprefix(prefix)
            if n != p.name and n.isdigit() and (p / "state.json").exists() and (p / "model.safetensors").exists():
                if prefix == SNAPSHOT_PREFIX or int(n) not in out:
                    out[int(n)] = p
    return out




# 26 November (Justin, auditing 16 held lines: "Yes, drop the 14"): a run's deferred readings can be marked not wanted.
# A dropped `thorp score` line came back at every coordinator restart, since the run still looked unscored; a run that
# carries this artifact is no longer pending to the coordinator. `thorp score` itself still scores it when asked by name.
WAIVED_KIND = "eval_offline_waived"


def waive_offline(run: str, said: str, rec: Any = None) -> str:
    """Mark a run's deferred readings not wanted (`thorp score RUN --not-wanted --said "..."`), with the words that asked.
    Returns the run id. Raises LookupError for an unknown run, ValueError without the words."""
    import time

    if not (said or "").strip():
        raise ValueError("--not-wanted needs Justin's words (--said)")
    look = reader() if rec is None else rec
    rec = rec or recorder()
    row = look.find_run(run)
    if not row:
        raise LookupError(f"no run {run}")
    rid = row["run_id"]
    rec.artifact(rid, 0, WAIVED_KIND, "", "", json.dumps({"said": said.strip(), "at": time.time()}))
    return rid


def pending_offline(look, at_sea: set[str] | frozenset[str] = frozenset()) -> dict[str, int]:
    """run id -> how many of its deferred steps still wait to be scored, for every run that has docked (not running,
    nor at sea in `at_sea`) with the weights of at least one such step on disk here (19 November: a hired box leaves
    its writing evaluators to this Mac, and the coordinator queues `thorp score` for what is waiting). A run whose
    readings were marked not wanted (WAIVED_KIND) is left out."""
    ledger_store = protocols.require_hook("ledger_store_mod")()

    is_pg = isinstance(look, ledger_store.PgLedger)
    by_run: dict[str, dict[int, list[str]]] = {}
    for r in look.query("select run_id, step, text from run_artifacts where kind='eval_offline'", []):
        with contextlib.suppress(ValueError, TypeError):
            names = json.loads(r["text"] or "{}").get("evaluators") or []
            by_run.setdefault(r["run_id"], {}).setdefault(int(r["step"]), []).extend(names)
    waived = {r["run_id"] for r in look.query(f"select run_id from run_artifacts where kind='{WAIVED_KIND}'", [])}
    out: dict[str, int] = {}
    for rid, plan in by_run.items():
        if rid in at_sea or rid in waived or (look.get_run(rid) or {}).get("status") in (None, "running"):
            continue
        done: dict[int, set[str]] = {}
        rows = (
            ledger_store.metrics_matching(rid, "eval/seconds/")
            if is_pg
            else look.query("select step, name from metrics where run_id=? and name like 'eval/seconds/%'", [rid])
        )
        for r in rows:
            done.setdefault(int(r["step"]), set()).add(r["name"].removeprefix("eval/seconds/"))
        weights = saved_weights(rid)
        n = sum(1 for s, names in plan.items() if s in weights and set(names) - done.get(s, set()))
        if n:
            out[rid] = n
    return out





def score(
    run: str,
    steps: str = "pending",
    evaluators: list[str] | None = None,
    keep_snapshots: bool = False,
    resolver: Any | None = None,
    rec: Any | None = None,
    log=print,
) -> list[int]:
    """`thorp score`: run evaluators on a run's saved weights and record them at those steps, as the loop would have
    (11 November, item 5). Returns the steps scored.

    `steps` is "pending" (every step whose deferred evaluators have not all returned), "all" (every step the loop
    deferred, again), or "N,M". `evaluators` replaces the deferred names (and with "all"/"pending" reaches every
    saved step, checkpoints included, so a run with no eval.offline can be scored this way too). The step's
    `eval/seconds` is the loop's and is left alone; each evaluator's own `eval/seconds/<name>` is written. A
    snapshot (eval-N) is removed once every evaluator deferred at its step has returned, unless `keep_snapshots`;
    a checkpoint is never removed. Safe while the voyage is at sea: it reads only finished weights."""
    import shutil

    ladder = protocols.require_hook("ladder_mod")()
    spec_of = _ledger.spec_of

    look = reader() if rec is None else rec
    rec = rec or recorder()
    row = look.find_run(run)
    if not row:
        raise LookupError(f"no run {run}")
    spec, rid = spec_of(row), row["run_id"]
    plan, weights, want = offline_plan(rid, look), saved_weights(rid), list(evaluators or [])
    if not want and not plan:
        raise LookupError(
            f"run {rid[:12]} deferred no evaluators (no eval.offline): name --evaluators to score its checkpoints"
        )
    if steps in ("all", "pending"):
        chosen = sorted(set(weights) if want else set(plan))
    else:
        chosen = sorted({int(x) for x in str(steps).split(",") if x.strip()})
    todo: dict[int, list[str]] = {}
    for s in chosen:
        names = want or plan.get(s, [])
        if steps == "pending":
            done = scored_at(rid, s, look)
            names = [n for n in names if n not in done]
        if not names:
            continue
        if s not in weights:
            log(f"step {s}: no finished weights on disk (still being written, or not kept); skipped")
            continue
        todo[s] = names
    if not todo:
        log(f"{rid[:12]}: nothing to score")
        return []
    from nothingup.kernel import train_mlx

    ladder.repair_spec(spec, rid)  # an old checkpoint's shape, not today's preset (a no-op for a current one)
    prep = train_mlx.prepare(
        spec,
        resolver=resolver or train_mlx.gutenberg_resolver,
        log=log,
        known=True,
        sailed=rid,
    )
    model = None
    for s, names in todo.items():
        model = scoring_model(spec, prep.tokeniser.vocab_size, weights[s], model)
        log(f"score {rid[:12]} @ {s} ({weights[s].name}): {', '.join(names)}")
        run_evaluators(
            {**spec, "eval": {**spec["eval"], "evaluators": names}}, rid, s, model, prep, rec, log, total=False
        )
        snap = weights[s]
        if snap.name.startswith(SNAPSHOT_PREFIX) and s in plan and not keep_snapshots:
            left = [n for n in plan[s] if n not in scored_at(rid, s, look)]
            if left:
                log(f"step {s}: {snap.name} kept; not yet scored: {', '.join(left)}")
            else:
                shutil.rmtree(snap, ignore_errors=True)
                log(f"step {s}: {snap.name} removed")
    return list(todo)
