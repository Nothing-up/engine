"""Where a training step's time goes, read on the box (26 November, the H100 rehearsal for the 0.5B).

No voyage had ever been profiled: the 100m's one H100 hire stepped at 230,380 tokens a second, about 14% of the card's
bf16 peak by 6N, and nothing said what the rest of the step was doing. A spec's `profile` block (a label, in
`train.NOT_HASHED`: it moves no run id and changes nothing the voyage trains) asks the torch loop to run
`torch.profiler` over a few steps once the compile and the allocator have settled:

    "profile": {"after": 200, "steps": 20, "trace": false}

`after` is steps past the voyage's start (or its resume), `steps` how many are read. NOTHINGUP_PROFILE=<steps> asks the
same of any voyage (0 turns a spec's off). The table, the operators by the card's time, goes to
`data/checkpoints/<run>/profile/` (the checkpoint pull brings it home; the pruner reads only `step-*`) and its top
lines to the run log; `trace: true` also writes the Chrome trace (gzipped; it can be tens of MB).

The loop's step line also says each reading's arithmetic rate ("TFLOP/s (6N)"; the log's only, since it is a
clock reading and the metrics are compared across loops and cards) (6 x parameters x tokens a second / 1e12): the
whole step's useful work by the usual 6N count (attention's own products and the Mamba scan are not counted), the
figure to set against a card's peak.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
from pathlib import Path

ROWS = 30  # the table's rows (operators)
LOGGED = 12  # of which the run log carries


def plan(spec: dict) -> dict | None:
    """{"after", "steps", "trace"} when this voyage is profiled, else None."""
    p = dict(spec.get("profile") or {})
    env = os.environ.get("NOTHINGUP_PROFILE")
    if env is not None:
        try:
            p["steps"] = int(env)
        except ValueError:
            pass
    steps = int(p.get("steps") or 0)
    if steps <= 0:
        return None
    return {"after": max(0, int(p.get("after", 200))), "steps": steps, "trace": bool(p.get("trace", False))}


def tflops_6n(params: int, tokens_per_s: float) -> float:
    return 6.0 * float(params) * float(tokens_per_s) / 1e12


class StepProfile:
    """`before(step)` at the top of each step, `after(step)` once it is done (both with the steps done so far)."""

    def __init__(self, spec: dict, rid: str, start: int, device, log=print, out_dir: Path | None = None):
        self.p = plan(spec)
        self.log, self.dev = log, device
        self.first = start + self.p["after"] if self.p else None
        self.last = self.first + self.p["steps"] if self.p else None
        self.prof = None
        self.done = False
        if out_dir is None:
            from nothingup.kernel import train_mlx as train

            out_dir = train.checkpoint_root(rid) / "profile"
        self.out = Path(out_dir)

    def before(self, step: int) -> None:
        if self.p is None or self.done or self.prof is not None or self.first is None or self.last is None or step != self.first:
            return
        import torch
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.dev.type == "cuda" else [])
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        self.prof = profile(activities=acts, record_shapes=True)
        self.prof.__enter__()
        self.log(f"profile: reading steps {self.first + 1}-{self.last} with torch.profiler")

    def after(self, step: int) -> None:
        if self.prof is None or self.last is None or step < self.last:
            return
        import torch

        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        prof, self.prof, self.done = self.prof, None, True
        prof.__exit__(None, None, None)
        try:
            self._write(prof)
        except Exception as e:  # noqa: BLE001 - a profile that cannot be written is never worth the voyage
            self.log(f"profile: not written ({e.__class__.__name__}: {e})")

    def _write(self, prof) -> None:
        p = self.p
        first = self.first
        last = self.last
        if p is None or first is None or last is None:
            return
        on_card = self.dev.type == "cuda"
        events = prof.key_averages()
        key = "self_device_time_total" if on_card else "self_cpu_time_total"
        try:
            table = events.table(sort_by=key, row_limit=ROWS)
        except Exception:  # noqa: BLE001 - older torch names the card's column cuda_time
            key = "self_cuda_time_total" if on_card else key
            table = events.table(sort_by=key, row_limit=ROWS)
        self.out.mkdir(parents=True, exist_ok=True)
        stem = f"steps-{first + 1}-{last}"
        (self.out / f"{stem}.txt").write_text(table)
        rows = []
        for e in events:
            us = float(getattr(e, key, 0.0) or 0.0)
            rows.append({"op": e.key, "calls": int(e.count), "self_us": us})
        rows.sort(key=lambda r: -r["self_us"])
        total = sum(r["self_us"] for r in rows) or 1.0
        summary = {"steps": p["steps"], "from": first + 1, "device": self.dev.type, "sorted_by": key,
                   "per_step_ms": total / 1000.0 / p["steps"],
                   "top": [{**r, "share": r["self_us"] / total} for r in rows[:ROWS]]}  # fmt: skip
        (self.out / f"{stem}.json").write_text(json.dumps(summary, indent=1))
        if p["trace"]:
            raw = self.out / f"{stem}.trace.json"
            prof.export_chrome_trace(str(raw))
            with open(raw, "rb") as fi, gzip.open(str(raw) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            raw.unlink()
        self.log(f"profile: {summary['per_step_ms']:.1f} ms a step on the {'card' if on_card else 'CPU'} by its own operators; "
                 f"written to {self.out / stem}.txt")  # fmt: skip
        for r in summary["top"][:LOGGED]:
            self.log(f"profile:   {r['share']:6.1%}  {r['self_us'] / 1000 / p['steps']:8.2f} ms/step  "
                     f"{r['calls'] // p['steps']:5d} calls/step  {r['op'][:80]}")
