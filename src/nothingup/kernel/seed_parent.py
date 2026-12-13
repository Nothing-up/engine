"""A leg's seed when the leg branches from a step of a voyage still at sea (26 November, the 50m's aims decay leg).

`50m@c22` trains WSD and keeps its plateau checkpoint (step 1,354,140 of 1,538,796); the aims decay leg is seeded from
that step and sails on the Saturday while the base is still in its own decay. `train.parent_run` asks for a finished
run, which a parent at sea is not, and the cargo carried a parent's *latest* checkpoint, which is not the plateau.

The rule here: a seed named with a `step` may be any run on the ledger (running, stopped or finished) whose
`step-<N>/state.json` is on this disk; the weights at that step are complete and will never change, so the leg reads
exactly what it names. A seed with no step is the trainer's as before (the newest finished run of a name, or the run
of an id, which must be finished).
"""

from __future__ import annotations

from pathlib import Path


def step_checkpoint(run_id: str, step: int) -> Path:
    from nothingup.kernel import train_mlx as train

    return train.checkpoint_root(run_id) / f"step-{int(step)}"


def _row(ref: str, rec) -> dict | None:
    from nothingup.kernel import protocols

    _v_fn = protocols.get_hook("versioning_mod")
    versioning = _v_fn() if _v_fn is not None else None
    if versioning is not None and versioning.is_run_id(ref):
        return rec.get_run(ref)
    return rec.get_run_by_name(ref)


def seed_rows(seed: dict, what: str = "seeded_from", log=None, rec=None) -> dict:
    """The seed's run row: by `train.parent_run` when it names no step or that step's checkpoint is not here; else the
    run as the ledger has it, at sea or home."""
    from nothingup.kernel import train_mlx as train

    step = seed.get("step")
    if step is not None:
        row = _row(str(seed["run"]), rec or train.reader())
        if row and (step_checkpoint(row["run_id"], int(step)) / "state.json").exists():
            if log is not None:
                log(f"{what}: {seed['run']} is run {row['run_id']} ({row.get('status')}), read at its step {int(step)}")
            return row
    return train.parent_run(seed["run"], what, log)


def carried_checkpoint(spec: dict, run_id: str) -> Path | None:
    """The checkpoint of `run_id` a voyage reads, when it is the spec's seed at a named step and that step is here."""
    seed = spec.get("seeded_from") or {}
    if seed.get("step") is None:
        return None
    ck = step_checkpoint(run_id, int(seed["step"]))
    return ck if (ck / "state.json").exists() else None
