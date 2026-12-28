"""Checkpoints at home, from the bucket (16 December audit, finding 5).

The box uploads every checkpoint to the object store as it saves it (`AsyncCheckpointUploader`, committed with a
`_COMPLETE` manifest). Until now the charter also rsynced them home over Vast's line, with the GPU idle for the last
pull and Vast charging for the bytes out: in production, three finished arms sat 5.7 to 9.2 minutes each at 0% GPU
copying checkpoints that were already safe in the bucket, onto a disk that a restart wipes.

So the bucket is the copy of record, and home keeps a cache of it:

- the rsync is skipped whenever the bucket already holds what the box has (`rsync_needed`), and falls back to the old
  pull when it does not (no store here, the box cannot be asked, an upload that failed);
- the box is released first, then `fetch_home` brings what later voyages and `thorp score` read (the newest committed
  step, and every plateau and phase boundary) down from the bucket, off the GPU's clock and inside Azure;
- `home_step` lets `plan()` start a re-planned voyage from the bucket's newest committed step, not from step 0 when the
  coordinator's disk was wiped by a restart."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path

from nothingup.kernel import object_store, paths


def cloud_headless() -> bool:
    """True on the ephemeral Azure Container App coordinator (`THORP_MODE=internet`) where checkpoints live
    durably in Azure Blob and downloading multi-GB checkpoints to local `/app/data` would exhaust container disk."""
    if os.environ.get("NOTHINGUP_FETCH_HOME", "").strip() == "1":
        return False
    return (
        os.environ.get("THORP_MODE", "").strip().lower() == "internet"
        or os.environ.get("NOTHINGUP_SKIP_FETCH_HOME", "").strip() == "1"
    )


def _store():
    """The object store this host reads checkpoints from, or None (none configured, or it cannot be opened)."""
    with contextlib.suppress(Exception):
        return object_store.open_store()
    return None


def _step_of(name: str | None) -> int | None:
    return object_store.step_of(name or "")


def rsync_needed(box, rid: str, *, mid_run: bool, store=None, plan=None) -> tuple[bool, str]:
    """Whether the checkpoints must still be rsynced from the box, and why.

    Mid-run: only when the bucket holds nothing for a run that has a checkpoint (the rsync is then the only insurance
    against losing the box). A committed step in the bucket is that insurance already.
    At the end: only unless every checkpoint the box holds that matters (its newest, and each plateau) is committed in
    the bucket. Anything uncertain (no store, the box cannot be asked, the bucket cannot be listed) is a yes: the old
    pull, as before."""
    store = store if store is not None else _store()
    if store is None:
        return True, "no object store is configured here"
    if plan is None:
        from nothingup.viable.s1_operations.charter_poll import _remote_checkpoint_plan

        plan = _remote_checkpoint_plan(box, rid)
    if plan is None:
        return True, "the box's checkpoints could not be listed"
    plateau, latest = plan
    try:
        committed = set(object_store.committed_steps(store, rid))
    except Exception as e:  # noqa: BLE001
        return True, f"the bucket could not be listed ({e.__class__.__name__})"
    if latest is None:
        return False, "the box has no checkpoint yet"
    if mid_run:
        if committed:
            return False, f"the bucket holds {len(committed)} committed checkpoint(s) (newest step-{max(committed)})"
        return True, "the box has a checkpoint and the bucket has none committed"
    need = {n for n in (_step_of(latest), *(_step_of(p) for p in plateau)) if n is not None}
    if not need:  # only a `step-N.tmp` still being written: no finished checkpoint to pull
        return False, "the box has no finished checkpoint yet"
    missing = sorted(need - committed)
    if missing:
        return True, f"the bucket lacks step(s) {', '.join(map(str, missing))} the box holds"
    return False, f"every checkpoint that matters is committed in the bucket (newest step-{max(need)})"


def special_steps(store, rid: str, steps: list[int]) -> set[int]:
    """The plateau and phase-boundary steps among `steps`, from their `state.json` in the bucket (what a later voyage
    branches from). A step whose state cannot be read counts as special: it is fetched rather than lost."""
    out: set[int] = set()
    for n in steps:
        try:
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "state.json"
                store.download_file(f"checkpoints/{rid}/step-{n}/state.json", f)
                st = json.loads(f.read_text(encoding="utf-8"))
            if st.get("plateau") or st.get("phase_boundary"):
                out.add(n)
        except Exception:  # noqa: BLE001
            out.add(n)
    return out


def unscored(rid: str) -> set[int]:
    """The steps whose deferred evaluators `thorp score` has not yet read (`train_common.unscored_steps`): the weights it
    will read, so they come home with the voyage. Empty where the ledger cannot be read."""
    with contextlib.suppress(Exception):
        from nothingup.kernel import train_common as T

        return set(T.unscored_steps(rid, T.reader()))
    return set()


def fetch_home(rid: str, log=print, store=None, root: Path | None = None) -> list[Path]:
    """Bring from the bucket what home reads of a voyage that has come in, after its ship is released: the newest
    committed step and every plateau and phase boundary, each only if no usable copy is here already. A local copy is a
    cache: a step that cannot be fetched is logged and never fails the voyage. Returns the directories fetched."""
    if cloud_headless():
        log("charter: cloud headless mode (THORP_MODE=internet); keeping checkpoints in the bucket off ephemeral disk")
        return []
    store = store if store is not None else _store()
    if store is None:
        return []
    root = Path(root) if root is not None else paths.checkpoints_dir() / rid
    got: list[Path] = []
    try:
        steps = object_store.committed_steps(store, rid)
        if not steps:
            return []
        want = {steps[-1]} | special_steps(store, rid, steps[:-1]) | (unscored(rid) & set(steps))
        for n in sorted(want):
            have = root / f"step-{n}"
            if have.is_dir() and object_store.verify_checkpoint_dir(have, None) is None:
                continue
            d = object_store.pull_checkpoint(store, rid, root, log=log, step=n)
            if d is not None:
                got.append(d)
    except Exception as e:  # noqa: BLE001
        log(f"charter: checkpoints could not be fetched home from the bucket ({e.__class__.__name__}: {e}); "
            "they stay in the bucket, and the next resume reads them there")  # fmt: skip
    return got


def home_step(rid: str, store=None) -> int:
    """The step a voyage of `rid` resumes from: the newer of this host's newest checkpoint and the bucket's newest
    committed step (0 when there is none). A restarted coordinator has no local copy, and used to plan from step 0."""
    from nothingup.kernel import train_common as T

    local = T.latest_checkpoint(rid)
    n_local = int(local.name.split("-")[1]) if local else 0
    store = store if store is not None else _store()
    if store is None:
        return n_local
    try:
        steps = object_store.committed_steps(store, rid)
    except Exception:  # noqa: BLE001
        return n_local
    return max(n_local, steps[-1] if steps else 0)


def has_step(rid: str, step: int, store=None) -> bool:
    """Whether the bucket holds a committed checkpoint of `rid` at `step` (so a restarted coordinator without a local
    cache still includes a non-finished parent run in the child's papers)."""
    store = store if store is not None else _store()
    if store is None:
        return False
    try:
        return int(step) in object_store.committed_steps(store, rid)
    except Exception:  # noqa: BLE001
        return False
