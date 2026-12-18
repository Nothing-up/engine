"""One-command 10-step Vast.ai cloud canary (`nothingup smoke-vast`).

Exercises the exact production charter pipeline end-to-end on a real Vast.ai GPU (~$0.02-$0.04):
  Vast hire -> SSH -> write_box_store_env -> sync_code -> sync_env (baked fast path)
  -> kernel_check -> fast eager pass_trial -> 10 real training steps on Azure megashards
  -> checkpoint/log pull -> clean box release.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from nothingup.kernel import paths
from nothingup.viable import coordinated
from nothingup.viable.s1_operations import charter, charter_poll
from nothingup.viable.s3_control import charter as s3

DEFAULT_SMOKE_UNTIL_TOKENS = 1_310_720  # 10 steps * 131,072 tokens/step
DEFAULT_SMOKE_GPU = "RTX 5090"

_MICRO_RE = re.compile(r"(?:micro_batch=|gradient accumulation:\s*|sailing at\s*)(\d+)")
_STEP_LINE_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+loss\s+([0-9.eE+-]+)"
    r"(?:\s+mtp\s+[0-9.eE+-]+)?"
    r"\s+lr\s+\S+\s+(\d+(?:\.\d+)?)\s+tok/s"
    r"(?:\s+mem\s+([0-9.]+)\s+GB)?"
)


def default_smoke_vast_spec(*, seed: int = 42, micro_batch: int | None = None) -> dict[str, Any]:
    """Built-in 100M GDN 25L + MTP-1 + FP8 + Azure megashards 10-step canary spec."""
    from nothingup.corpus import tokeniser_bpe

    n_layers = 25
    heads = 4
    head_dim = 128
    ffn = "swiglu"
    layout: list[dict[str, Any]] = []
    for i in range(n_layers):
        if (i + 1) % 5 == 0:
            layout.append({"mixer": "attention", "feed_forward": ffn, "positions": "nope", "head_dim": head_dim})
        else:
            layout.append(
                {
                    "mixer": "deltanet",
                    "feed_forward": ffn,
                    "deltanet": {"heads": heads, "head_dim": head_dim, "d_conv": 4, "allow_neg_eigval": True},
                }
            )
    optim: dict[str, Any] = {
        "name": "adamw+muon",
        "lr": 8e-4,
        "betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "batch_tokens": 131072,
        "schedule": "wsd-slope",
        "muon": {
            "lr": 0.02,
            "momentum": 0.95,
            "weight_decay": 0.01,
            "decoupled_wd": True,
            "rms_match": True,
        },
    }
    if micro_batch is not None:
        optim["micro_batch"] = int(micro_batch)
    return {
        "name": f"screen-smoke-vast-100m-gdn25l-s{seed}",
        "seed": int(seed),
        "data": {
            "passes": 1,
            "mix": "rows",
            "clean": "unwrap-v2",
            "licence": "commercial",
            "megashards": "az://thorp-shards/megashards/mcp-100m-preflight-v1",
            "megashards_prefix": "megashards/mcp-100m-preflight-v1",
        },
        "tokeniser": {
            "id": "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735",
            "kind": "byte-bpe",
            "vocab": 32768,
            "byte_fallback": True,
            "symbols": [s for s in tokeniser_bpe.DEFAULT_SPECIALS if s != "<unk>"],
        },
        "model": {
            "family": "gpt",
            "preset": "100m",
            "backend": "torch",
            "layers": n_layers,
            "width": 512,
            "heads": heads,
            "kv_heads": 2,
            "head_dim": head_dim,
            "context": 2048,
            "norm": "rmsnorm",
            "qk_norm": True,
            "positions": "nope",
            "feed_forward": ffn,
            "ffn_ratio": 2.75,
            "value_residual": False,
            "layout": layout,
            "mtp": 1,
        },
        "optim": optim,
        "phases": [
            {
                "name": "canary",
                "until_tokens": DEFAULT_SMOKE_UNTIL_TOKENS,
                "save_checkpoint": False,
                "context": 2048,
                "schedule": "wsd-slope",
                "lr_scale": [1.0, 0.95],
                "fp8": "auto",
                "max_span_tokens": 2048,
            }
        ],
        "eval": {"every_steps": 1000, "evaluators": []},
        "checkpoint": {"every_steps": 1000, "keep_last": 1, "save_plateau": False},
    }


def summarize_smoke_run(
    *,
    run_id: str,
    sail_result: dict[str, Any],
    box_log_text: str,
    spend_events: list[dict[str, Any]] | None = None,
    min_steps: int = 10,
) -> dict[str, Any]:
    """Parse box run log + spend release event into a structured canary verdict and 1-line summary."""
    steps = _STEP_LINE_RE.findall(box_log_text or "")
    step_num = 0
    step_loss: float | None = None
    tok_per_s: float | None = None
    peak_gb: float | None = None
    for s_str, _tot, l_str, tps_str, mem_str in steps:
        sn = int(s_str)
        lv = float(l_str)
        tv = float(tps_str)
        mv = float(mem_str) if mem_str else None
        if sn >= step_num:
            step_num = sn
            step_loss = lv
            tok_per_s = tv
        if mv is not None:
            peak_gb = mv if peak_gb is None else max(peak_gb, mv)

    micro_matches = _MICRO_RE.findall(box_log_text or "")
    micro_batch = int(micro_matches[-1]) if micro_matches else None

    setup_s: float | None = None
    released_clean = False
    cost_usd = float(sail_result.get("cost") or 0.0)
    inst_id = sail_result.get("instance")
    for ev in reversed(spend_events or []):
        if ev.get("event") == "released" and (ev.get("run_id") == run_id or (inst_id and ev.get("instance") == inst_id)):
            released_clean = True
            if ev.get("setup_s") is not None:
                setup_s = float(ev["setup_s"])
            if ev.get("cost") is not None:
                cost_usd = float(ev["cost"])
            break
    if not spend_events and sail_result.get("status") == "home":
        released_clean = True

    finite_loss = step_loss is not None and math.isfinite(step_loss)
    nonzero_tps = tok_per_s is not None and tok_per_s > 0.0
    reached_steps = step_num >= min_steps
    status_ok = sail_result.get("status") == "home"
    ok = bool(status_ok and released_clean and reached_steps and finite_loss and nonzero_tps)

    summary_line = (
        f"setup_s={setup_s if setup_s is not None else 'n/a'} | "
        f"micro_batch={micro_batch if micro_batch is not None else 'auto'} | "
        f"peak_gb={f'{peak_gb:.1f}' if peak_gb is not None else 'n/a'} | "
        f"step{min_steps}_loss={f'{step_loss:.4f}' if step_loss is not None else 'n/a'} | "
        f"tok_per_s={f'{tok_per_s:,.0f}' if tok_per_s is not None else 'n/a'} | "
        f"cost_usd=${cost_usd:.4f}"
    )
    return {
        "ok": ok,
        "run_id": run_id,
        "status": sail_result.get("status"),
        "instance": inst_id,
        "released_clean": released_clean,
        "steps_completed": step_num,
        "setup_s": setup_s,
        "micro_batch": micro_batch,
        "peak_gb": peak_gb,
        "step10_loss": step_loss,
        "tok_per_s": tok_per_s,
        "cost_usd": round(cost_usd, 4),
        "summary": summary_line,
    }


def run_smoke_vast(
    *,
    spec_path: str | None = None,
    gpu: str | None = DEFAULT_SMOKE_GPU,
    micro_batch: int | None = None,
    dry_run: bool = False,
    log=charter_poll._say,
) -> dict[str, Any]:
    """Execute the 10-step Vast.ai cloud canary using the exact production `charter.sail` path."""
    tmp_spec: Path | None = None
    old_mb = os.environ.get("NOTHINGUP_MICRO_BATCH")
    try:
        if spec_path:
            chosen_path = Path(spec_path)
            spec = yaml.safe_load(chosen_path.read_text(encoding="utf-8"))
        else:
            spec = default_smoke_vast_spec(micro_batch=micro_batch)
            tmp_dir = Path(tempfile.mkdtemp(prefix="nothingup-smoke-vast-"))
            tmp_spec = tmp_dir / f"{spec['name']}.yaml"
            tmp_spec.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
            chosen_path = tmp_spec

        from nothingup.kernel import spec as spec_mod

        rid = spec_mod.run_id(spec)
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "run_id": rid,
                "spec_path": str(chosen_path),
                "gpu": gpu,
                "spec": spec,
                "summary": f"dry-run canary {spec.get('name')} ({rid[:12]}) on {gpu or 'auto'}",
            }

        if micro_batch is not None:
            os.environ["NOTHINGUP_MICRO_BATCH"] = str(int(micro_batch))

        old_marker = os.environ.get(coordinated.MARKER)
        os.environ[coordinated.MARKER] = "1"
        t0 = time.time()
        try:
            with coordinated.as_coordinator():
                res = charter.sail(str(chosen_path), gpu=gpu, log=log, poll_s=15.0)
        finally:
            if old_marker is None:
                os.environ.pop(coordinated.MARKER, None)
            else:
                os.environ[coordinated.MARKER] = old_marker
        elapsed_s = round(time.time() - t0, 1)

        box_log_path = paths.runs_dir() / f"{rid}.box.log"
        box_log_text = box_log_path.read_text(encoding="utf-8", errors="replace") if box_log_path.exists() else ""
        events: list[dict[str, Any]] = []
        with contextlib.suppress(Exception):
            events = s3.log()
        verdict = summarize_smoke_run(run_id=rid, sail_result=res, box_log_text=box_log_text, spend_events=events)
        verdict["wall_s"] = elapsed_s
        return verdict
    finally:
        if micro_batch is not None:
            if old_mb is None:
                os.environ.pop("NOTHINGUP_MICRO_BATCH", None)
            else:
                os.environ["NOTHINGUP_MICRO_BATCH"] = old_mb
        if tmp_spec is not None:
            with contextlib.suppress(OSError):
                tmp_spec.unlink(missing_ok=True)
                tmp_spec.parent.rmdir()
