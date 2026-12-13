"""torch.compile's work carried from one hired box to the next (26 November, the H100 rehearsal for the 0.5B).

Every hire compiled the voyage's step from nothing: the 100m's H100 speed hire spent most of 13 of its minutes on the
compile and its last readings, and the pass trial compiles each pass size again. At an H100's $1.40-2.60 an hour,
and eight of them for the 0.5B, that is paid on every hire and every resume.

torch's own portable cache (`torch.compiler.save_cache_artifacts` / `load_cache_artifacts`: the FX graphs, the
generated kernels and their autotuning) is saved on the box once the step has compiled, comes home with the
checkpoints, and goes aboard the next box of the same class and shape:

- **the key** (`key`): the GPU class, the voyage's speed shape and cards (`sea_trial.shape_key`) and its dependency
  groups. torch keys every artifact by its own versions and graph too, so a blob from another torch, triton or graph
  is only a miss, never a wrong kernel: a compiled graph is the one a fresh compile would make.
- **at home**: `data/compile_cache/<key>.bin` (+ `.json`), the newest a box brought home (`adopt`).
- **on the box**: the charter puts the home blob at the same path before the box trial and names it in the voyage's
  NOTHINGUP_COMPILE_CACHE; the loop and the pass trial `load` it before they compile, and the loop `save`s what it holds
  `SAVE_AFTER` steps in, into `data/checkpoints/<run>/compile-cache.bin`.

NOTHINGUP_COMPILE_CACHE unset (every voyage at home): nothing is read or written.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

SAVE_AFTER = 25  # steps past the start: the forward, the loss and the backward have all compiled by then
BLOB, META = "compile-cache.bin", "compile-cache.json"


def key(spec: dict, gpu: str) -> str:
    from nothingup.kernel import protocols

    fn = protocols.get_hook("compile_cache_key")
    if fn is not None:
        return fn(spec, gpu)
    raw = json.dumps([gpu, spec.get("model") or {}, spec.get("optim") or {}], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def rel(k: str) -> str:
    """The blob's path under the data folder, at home and on the box alike."""
    return f"compile_cache/{k}.bin"


def home_blob(k: str) -> Path:
    from nothingup.kernel import paths

    return paths.data_dir() / rel(k)


def _env_path() -> Path | None:
    raw = os.environ.get("NOTHINGUP_COMPILE_CACHE", "").strip()
    return Path(raw) if raw else None


def load(log=print) -> int:
    """The blob NOTHINGUP_COMPILE_CACHE names, loaded into torch's caches before anything compiles; the bytes loaded."""
    p = _env_path()
    if p is None or not p.exists():
        if p is not None:
            log(f"compile cache: none aboard for {p.stem} yet; this voyage compiles from nothing and saves its own")
        return 0
    try:
        import torch

        blob = p.read_bytes()
        torch.compiler.load_cache_artifacts(blob)
        log(f"compile cache: loaded {len(blob) / 1e6:.1f} MB ({p.stem})")
        return len(blob)
    except Exception as e:  # noqa: BLE001 - a cache that cannot load is a compile from nothing, never a failed voyage
        log(f"compile cache: not loaded ({e.__class__.__name__}: {e})")
        return 0


def save(rid: str, log=print, out_dir: Path | None = None) -> Path | None:
    """What torch's caches hold now, into the run's checkpoint folder (brought home with the checkpoints)."""
    p = _env_path()
    if p is None:
        return None
    try:
        import torch

        got = torch.compiler.save_cache_artifacts()
        if not got:
            log("compile cache: nothing to save")
            return None
        blob, _info = got
        if out_dir is None:
            from nothingup.kernel import train_mlx as train

            out_dir = train.checkpoint_root(rid)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / BLOB).write_bytes(blob)
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        (out_dir / META).write_text(json.dumps({"key": p.stem, "bytes": len(blob), "torch": torch.__version__,
                                                 "device": dev, "saved": time.time(), "run_id": rid}))  # fmt: skip
        log(f"compile cache: saved {len(blob) / 1e6:.1f} MB for {p.stem}")
        return out_dir / BLOB
    except Exception as e:  # noqa: BLE001
        log(f"compile cache: not saved ({e.__class__.__name__}: {e})")
        return None


def adopt(rid: str, log=print, root: Path | None = None) -> Path | None:
    """At home, after the checkpoints are pulled: the box's blob becomes the one the next hire of its key carries."""
    try:
        if root is None:
            from nothingup.kernel import train_mlx as train

            root = train.checkpoint_root(rid)
        src, meta = root / BLOB, root / META
        if not src.exists() or not meta.exists():
            return None
        k = json.loads(meta.read_text())["key"]
        dst = home_blob(k)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        shutil.copy2(meta, dst.with_suffix(".json"))
        log(f"compile cache: {src.stat().st_size / 1e6:.1f} MB kept for the next hire of {k}")
        return dst
    except Exception as e:  # noqa: BLE001 - never worth the voyage's homecoming
        log(f"compile cache: not kept ({e.__class__.__name__}: {e})")
        return None
