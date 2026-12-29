"""A soup: the weights of several finished voyages averaged into one model (26 November, the 50m's aims decay leg).

OLMo 2 averages several decays from one plateau (its "souping"): legs that branch from the same weights and differ only
in their data order land in one basin, and their mean reads better than either. The aims decay leg sails two seeds
(`50m@c22-aims-decay`, `-s2`) for this.

`soup(parents)` reads each parent's checkpoint (its latest, or `--step`), refuses parents that are not one model (another
shape, another tokeniser, another seed run), averages every weight in float32 (uniform, or by `weights`), and writes the
result as a finished run of its own: `data/checkpoints/<soup id>/step-<N>/model.safetensors` and `state.json`, and a row
in the ledger (status `finished`, the first parent's spec with a `soup` block naming the parents), so `thorp score
<soup id>` reads it like any voyage and its passport can name what it was made of. The soup's id is the hash of its
parents' run ids and weights: the same soup twice is the same run. No optimiser state is written: a soup is read, not
trained on (a leg seeded from it starts a fresh optimiser, as every `seeded_from` does).

    PYTHONPATH=backend backend/.venv/bin/python -m thorp.soup 50m@c22-aims-decay 50m@c22-aims-decay-s2 \\
        --name 50m@c22-aims-decay-soup [--weights 0.5,0.5] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def soup_id(parent_ids: list[str], weights: list[float]) -> str:
    key = json.dumps({"soup": sorted(zip(parent_ids, [round(w, 6) for w in weights], strict=True))})
    return hashlib.sha1(key.encode()).hexdigest()


def _flat(path: Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    return load_file(str(path))


def average(flats: list[dict[str, np.ndarray]], weights: list[float]) -> dict[str, np.ndarray]:
    """The weighted mean of each weight, in float32, saved in the first parent's dtype. Refused when the parents do not
    hold the same weights with the same shapes."""
    keys = set(flats[0])
    for i, f in enumerate(flats[1:], 2):
        if set(f) != keys:
            raise ValueError(f"parent {i} holds other weights than parent 1 ({sorted(set(f) ^ keys)[:4]})")
    out = {}
    for k in sorted(keys):
        shapes = {f[k].shape for f in flats}
        if len(shapes) != 1:
            raise ValueError(f"{k}: the parents' shapes differ {sorted(shapes)}")
        acc = np.zeros(flats[0][k].shape, dtype=np.float32)
        for f, w in zip(flats, weights, strict=True):
            acc += np.float32(w) * f[k].astype(np.float32)
        out[k] = acc.astype(flats[0][k].dtype)
    return out


def _resolve(ref: str, step: int | None) -> tuple[dict, Path]:
    from nothingup.kernel import train_mlx as train

    row = train.parent_run(ref, "soup")
    ck = train.checkpoint_root(row["run_id"]) / f"step-{step}" if step is not None else train.latest_checkpoint(row["run_id"])
    if ck is None or not (ck / "model.safetensors").exists():
        raise LookupError(f"soup: {ref} has no checkpoint{f' at step {step}' if step is not None else ''}")
    return row, ck


def soup(parents: list[str], name: str, weights: list[float] | None = None, step: int | None = None,
         dry_run: bool = False, log=print, *, phase_boundary: bool = False) -> str:
    from nothingup.kernel import protocols, train_common
    from nothingup.kernel import train_mlx as train
    from nothingup.kernel.train_torch import save_flat

    ledger = protocols.require_hook("ledger_mod")()
    spec_of = ledger.spec_of

    if len(parents) < 2:
        raise ValueError("a soup is two parents or more")
    weights = weights or [1.0 / len(parents)] * len(parents)
    if len(weights) != len(parents) or abs(sum(weights) - 1.0) > 1e-6 or min(weights) < 0:
        raise ValueError("the weights are one a parent, none below 0, summing to 1")
    if phase_boundary and step is None:
        parent_rows = [train.parent_run(p, "soup") for p in parents]
        shared_boundaries = set.intersection(*(train_common.phase_boundary_steps(r["run_id"]) for r in parent_rows))
        if not shared_boundaries:
            raise LookupError(f"soup --phase-boundary: parents {parents} share no phase_boundary checkpoints")
        step = max(shared_boundaries)
    got = [_resolve(p, step) for p in parents]
    states = [json.loads((ck / "state.json").read_text()) for _, ck in got]
    specs = [spec_of(row) for row, _ in got]
    if len({s.get("tokeniser_id") for s in states}) != 1:
        raise ValueError("soup: the parents were trained with different tokenisers")
    if len({json.dumps(s["model"], sort_keys=True) for s in specs}) != 1:
        raise ValueError("soup: the parents are not one model (their model blocks differ)")
    seeds = {json.dumps(s.get("seeded_from"), sort_keys=True) for s in specs}
    if len(seeds) != 1:
        log("soup: warning: the parents were not seeded from the same run and step; OLMo 2's soups share a plateau")
    rids = [row["run_id"] for row, _ in got]
    rid = soup_id(rids, weights)
    at = max(s["step"] for s in states)
    log(f"soup {rid[:12]} ({name}): {', '.join(f'{p} {r[:12]} step {s['step']} x{w:.3f}' for p, r, s, w in zip(parents, rids, states, weights, strict=True))}")
    if dry_run:
        return rid
    import os
    import shutil

    flat = average([_flat(ck / "model.safetensors") for _, ck in got], weights)
    d = train.checkpoint_root(rid) / f"step-{at}"
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.with_name(f"{d.name}.tmp.{os.getpid()}")
    backup = d.with_name(f"{d.name}.old.{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": rid, "step": at, "tokens_seen": int(max(s.get("tokens_seen", 0) for s in states)),
            "wall_seconds": 0.0, "tokeniser_id": states[0]["tokeniser_id"], "total_steps": at,
            "backend": states[0].get("backend", "torch"),
            "soup": {"parents": rids, "names": parents, "weights": weights, "steps": [s["step"] for s in states]}}  # fmt: skip
    try:
        save_flat(tmp / "model.safetensors", flat)
        (tmp / "state.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        for fn in ("model.safetensors", "state.json"):
            with (tmp / fn).open("rb") as fh:
                os.fsync(fh.fileno())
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
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    spec = {**specs[0], "name": name, "soup": meta["soup"]}
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ledger.recorder().run({"run_id": rid, "name": name, "ship": f"the soup of {', '.join(parents)}",
                           "spec_json": train.canonical(spec), "commit": "", "hardware": "soup (weights averaged on this Mac)",
                           "started": now, "finished": now, "status": "finished",
                           "tokens_seen": meta["tokens_seen"], "wall_minutes": 0.0})  # fmt: skip
    log(f"soup: wrote {d} and the run row {rid}; read it with `thorp score {rid}`")
    return rid


def trajectory_checkpoints(run_id: str, *, steps: list[int] | None = None, last_n: int = 5) -> list[tuple[int, Path]]:
    """Return sorted `(step, ckpt_dir)` pairs for a single run's checkpoint trajectory."""
    from nothingup.kernel import train_mlx as train

    root = train.checkpoint_root(run_id)
    if not root.exists():
        raise LookupError(f"soup: run {run_id[:12]} has no checkpoint directory at {root}")
    found: list[tuple[int, Path]] = []
    for d in root.iterdir():
        if d.is_dir() and d.name.startswith("step-") and (d / "model.safetensors").exists():
            try:
                s = int(d.name.split("-", 1)[1])
            except ValueError:
                continue
            found.append((s, d))
    found.sort(key=lambda x: x[0])
    if steps:
        by_step = dict(found)
        missing = [s for s in steps if s not in by_step]
        if missing:
            raise LookupError(f"soup: run {run_id[:12]} missing checkpoints for steps {missing}")
        return [(s, by_step[s]) for s in sorted(steps)]
    if len(found) < 2:
        raise ValueError(f"soup: trajectory needs at least 2 checkpoints, found {len(found)} in {root}")
    return found[-max(2, int(last_n)) :]


def trajectory_weights(n: int, mode: str = "uniform") -> list[float]:
    """Compute normalized trajectory weights across `n` chronological checkpoints (`uniform` or `linear`)."""
    if n < 2:
        raise ValueError("trajectory_weights needs n >= 2")
    if mode == "uniform":
        return [1.0 / n] * n
    if mode == "linear":
        raw = [float(i + 1) for i in range(n)]
        s = sum(raw)
        return [x / s for x in raw]
    raise ValueError(f"unknown weight_mode {mode!r}; expected 'uniform' or 'linear'")


def soup_trajectory(
    run_ref: str,
    name: str,
    *,
    steps: list[int] | None = None,
    last_n: int = 5,
    weights: list[float] | None = None,
    weight_mode: str = "uniform",
    allow_unfinished: bool = False,
    dry_run: bool = False,
    log=print,
) -> str:
    """Average checkpoints along one voyage's WSD decay trajectory into a finished soup run."""
    from nothingup.kernel import protocols
    from nothingup.kernel import train_mlx as train
    from nothingup.kernel.train_torch import save_flat

    ledger = protocols.require_hook("ledger_mod")()
    versioning = protocols.require_hook("versioning_mod")()
    spec_of = ledger.spec_of

    if allow_unfinished and versioning.is_run_id(run_ref):
        row = ledger.reader().get_run(run_ref)
        if not row:
            raise LookupError(f"soup: no run {run_ref}")
    else:
        row = train.parent_run(run_ref, "soup")
    rid_parent = row["run_id"]
    ckpts = trajectory_checkpoints(rid_parent, steps=steps, last_n=last_n)
    w = weights or trajectory_weights(len(ckpts), mode=weight_mode)
    if len(w) != len(ckpts) or abs(sum(w) - 1.0) > 1e-6 or min(w) < 0:
        raise ValueError("trajectory weights must match checkpoint count, be >= 0, and sum to 1")
    states = [json.loads((ck / "state.json").read_text()) for _, ck in ckpts]
    spec0 = spec_of(row)
    step_list = [s for s, _ in ckpts]
    key = json.dumps({"trajectory_soup": rid_parent, "steps": step_list, "weights": [round(x, 6) for x in w]})
    rid = hashlib.sha1(key.encode()).hexdigest()
    at = step_list[-1]
    log(
        f"trajectory soup {rid[:12]} ({name}): {run_ref} {rid_parent[:12]} steps "
        + ", ".join(f"{s} x{wi:.3f}" for s, wi in zip(step_list, w, strict=True))
    )
    if dry_run:
        return rid
    flat = average([_flat(ck / "model.safetensors") for _, ck in ckpts], w)
    d = train.checkpoint_root(rid) / f"step-{at}"
    d.mkdir(parents=True, exist_ok=True)
    save_flat(d / "model.safetensors", flat)
    meta = {
        "run_id": rid,
        "step": at,
        "tokens_seen": int(max(s.get("tokens_seen", 0) for s in states)),
        "wall_seconds": 0.0,
        "tokeniser_id": states[-1]["tokeniser_id"],
        "total_steps": at,
        "backend": states[-1].get("backend", "torch"),
        "soup": {
            "kind": "trajectory",
            "parent": rid_parent,
            "name": run_ref,
            "steps": step_list,
            "weights": w,
            "weight_mode": weight_mode if weights is None else "custom",
        },
    }
    (d / "state.json").write_text(json.dumps(meta, indent=1))
    spec = {**spec0, "name": name, "soup": meta["soup"]}
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ledger.recorder().run(
        {
            "run_id": rid,
            "name": name,
            "ship": f"trajectory soup of {run_ref} ({len(step_list)} checkpoints)",
            "spec_json": train.canonical(spec),
            "commit": "",
            "hardware": "soup (trajectory weights averaged on this Mac)",
            "started": now,
            "finished": now,
            "status": "finished",
            "tokens_seen": meta["tokens_seen"],
            "wall_minutes": 0.0,
        }
    )
    log(f"soup: wrote {d} and the run row {rid}; read it with `thorp score {rid}`")
    return rid


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nothingup.kernel.soup")
    ap.add_argument("parents", nargs="*", help="finished voyages, by name or run id")
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default="", help="comma-separated, one a parent/checkpoint, summing to 1")
    ap.add_argument("--step", type=int, default=None, help="each parent's checkpoint at this step (default: its latest)")
    ap.add_argument("--phase-boundary", action="store_true", help="average parents at their latest shared phase_boundary step")
    ap.add_argument("--trajectory", default="", help="average checkpoints along a single voyage's trajectory")
    ap.add_argument("--last", type=int, default=5, help="number of latest checkpoints to average for --trajectory")
    ap.add_argument("--steps", default="", help="comma-separated checkpoint steps for --trajectory")
    ap.add_argument("--weight-mode", choices=["uniform", "linear"], default="uniform")
    ap.add_argument("--allow-unfinished", action="store_true", help="allow trajectory souping an in-progress/stopped run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    w = [float(x) for x in a.weights.split(",")] if a.weights else None
    if a.trajectory:
        st = [int(x) for x in a.steps.split(",") if x.strip()] if a.steps else None
        soup_trajectory(
            a.trajectory, a.name, steps=st, last_n=a.last, weights=w,
            weight_mode=a.weight_mode, allow_unfinished=a.allow_unfinished, dry_run=a.dry_run,
        )
        return 0
    soup(a.parents, a.name, w, a.step, a.dry_run, phase_boundary=a.phase_boundary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
