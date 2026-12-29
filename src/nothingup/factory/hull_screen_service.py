"""3-Arm Fixed-Cost Hull Screen orchestration (Vast.ai launch, fitout logs, live status)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from nothingup.factory.templates import registered_specs_dir as _registered_specs_dir
from nothingup.kernel import paths
from nothingup.kernel import spec as spec_mod
from nothingup.viable import store

# ---------------------------------------------------------------- 3-Arm Fixed-Cost Hull Screen (Vast.ai)

_HULL_SCREEN_ARMS: tuple[dict[str, Any], ...] = (
    {
        "hull_id": "gdn-nope-10l",
        "arm_key": "hull-exp-1",
        "label": "Hull Experiment 1 · 4:1 GDN + NoPE · 10L",
        "params_label": "69.5M",
        "est_hours": 2.1,
        "quote_usd": 1.40,
        "gpu": "RTX 5090",
        "model": {
            "family": "gpt",
            "preset": "70m",
            "layers": 10,
            "width": 512,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 4.75,
            "context": 2048,
            "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
        },
    },
    {
        "hull_id": "mamba2-rope-12l",
        "arm_key": "hull-exp-2",
        "label": "Hull Experiment 2 · 3:1 Mamba-2 + RoPE · 12L",
        "params_label": "70.1M",
        "est_hours": 2.3,
        "quote_usd": 1.50,
        "gpu": "RTX 5090",
        "model": {
            "family": "gpt",
            "preset": "70m",
            "layers": 12,
            "width": 640,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 2.6,
            "context": 2048,
            "pattern": "3x(mamba2) + 1x(attn:rope)",
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "rope",
            "qk_norm": True,
            "doc_mask": True,
        },
    },
    {
        "hull_id": "swa-nope-12l",
        "arm_key": "hull-exp-3",
        "label": "Hull Experiment 3 · 3:1 SWA-512 + NoPE · 12L",
        "params_label": "70.2M",
        "est_hours": 1.9,
        "quote_usd": 1.30,
        "gpu": "RTX 5090",
        "model": {
            "family": "gpt",
            "preset": "70m",
            "layers": 12,
            "width": 640,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 2.7,
            "context": 2048,
            "pattern": "3x(attn:window=512,rope) + 1x(attn:nope)",
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
        },
    },
)

_SCREEN_TARGET_TOKENS = 2_500_000_000
_SCREEN_TARGET_STEPS = 38_147  # 2.5B / 65,536 batch_tokens


def _hull_screens_dir() -> Path:
    return _registered_specs_dir() / "hull_screens"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _tail_log_line(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    try:
        data = log_path.read_bytes()
        chunk = data[-4096:].decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        return lines[-1][:220] if lines else ""
    except OSError:
        return ""


def _cargo_of(rid: str) -> dict:
    """The voyage's pushed cargo from its local manifest: chunk/file counts and the total bytes."""
    try:
        m = json.loads((paths.data_dir() / "charter" / "bucket" / f"{rid}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    chunks = m.get("chunks") or []
    return {
        "chunks": len(chunks),
        "files": int(m.get("files") or 0),
        "bytes_gb": round(sum(int(c.get("bytes") or 0) for c in chunks) / 1e9, 2),
        "chunks_index": [
            {"key": str(c.get("key") or "").rsplit("/", 1)[-1], "mb": round(int(c.get("bytes") or 0) / 1e6),
             "files": [str(f).rsplit("/", 1)[-1] for f, _ in (c.get("files") or [])][:3]}
            for c in chunks
        ],
    }


def _metrics_table() -> str:
    """`fleet.metrics` on the Postgres ledger, `metrics` on the SQLite one."""
    from nothingup.viable import ledger_read as _lr

    return "fleet.metrics" if _lr.ledger_pg() else "metrics"


def _pull_of(cargo: dict, text: str, since: float | None = None) -> dict:
    """The box's pull progress from its chunk lines: `bucket: chunk i/n (MB, MB/s)` -> percent, chunk index,
    the chunk's first shard names, the transfer speed; the completion line when the whole cargo is in."""
    out: dict[str, Any] = {}
    # the log is appended across attempts: only this sail's lines count (a recalled attempt's finished pull must
    # not read as the new box's)
    if since is not None:
        now_ts = time.time()
        kept: list[str] = []
        for ln in text.splitlines():
            m = re.match(r"\[(\d{2}):(\d{2}):(\d{2})\]", ln)
            if m:
                t = datetime.now().replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3)),
                                           microsecond=0)
                ts = t.timestamp()
                if ts > now_ts + 5:
                    ts -= 86400
                if ts < since - 120:
                    continue
            kept.append(ln)
        text = "\n".join(kept)
    chunks = cargo.get("chunks_index") or []
    matches = re.findall(r"bucket: chunk (\d+)/(\d+) \(([\d.]+) MB, ([\d.]+) MB/s\)", text or "")
    if matches:
        i, n, mb, mbs = matches[-1]
        out.update({"pct": round(100.0 * int(i) / max(1, int(n)), 1), "chunk": int(i), "chunks": int(n),
                    "chunk_mb": float(mb), "mbps": float(mbs)})
        k = int(i) - 1
        if 0 <= k < len(chunks):
            out["shards"] = chunks[k].get("files") or []
    done = re.search(r"bucket: ([\d,]+) files ready, ([\d.]+) GB pulled in (\d+)s", text or "")
    if done:
        out.update({"pct": 100.0, "done": True, "files": int(done.group(1).replace(",", "")),
                    "gb": float(done.group(2)), "seconds": int(done.group(3))})
    return out


_FITOUT_CACHE: dict[str, tuple[float, dict]] = {}


def _fitout_history(size: str) -> dict:
    """The last hours' box fit-out ("environment synced (Ns)") across this size's past runs: average and count."""
    import time as _time

    now = _time.time()
    hit = _FITOUT_CACHE.get(size)
    if hit and now - hit[0] < 120:
        return hit[1]
    vals: list[int] = []
    runs = paths.data_dir() / "runs"
    try:
        for p in runs.glob("*.out"):
            if size not in p.name:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")[-40_000:]
            except OSError:
                continue
            vals += [int(m) for m in re.findall(r"environment synced \((\d+)s", text) if 5 <= int(m) <= 3600]
    except OSError:
        pass
    out = {"avg_s": round(sum(vals) / len(vals), 1) if vals else None, "n": len(vals)}
    _FITOUT_CACHE[size] = (now, out)
    return out


def _arm_search(log_path: Path, gpu: str, cards: int, terms: dict, rid: str = "", *, sail_started_ts: float | None = None, hire_started: float | None = None) -> dict:
    """What the sail is searching for and what the market has shown (the card's 'searching for a box' panel).

    `terms` are the charter terms in force: the GPU's price ceiling, the host floors and the disk. The offers and
    the excluded boxes are read from the sail's own log (the offer lines carry each offer's price; the
    'not hiring' line names the boxes the 168-hour failure blacklist leaves out)."""
    text = ""
    try:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:]
    except OSError:
        text = ""
    offer_dphs = [float(x) for x in re.findall(r"offer \d+ at \$([0-9.]+)/h", text)]
    measured = re.findall(r"\(measured ([\d,]+) tokens/s\)", text)
    excluded = 0
    m = re.findall(r"not hiring ([^:]+):", text)
    if m:
        excluded = len([x for x in m[-1].split(",") if x.strip()])
    gpus = (terms or {}).get("gpus") or {}
    ceiling = round(float(gpus[gpu]) * max(1, int(cards)), 2) if gpu in gpus else None
    # The pull's own progress: the box's chunk lines carry "bucket: chunk i/n"; tqdm-style lines carry a percentage.
    # Without either, the last megabytes line is shown as the label so the bar can run indeterminate rather than lie.
    pull_pct = None
    pull_label = ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-400:]
    for ln in reversed(lines):
        low_ln = ln.lower()
        m = re.search(r"bucket: chunk (\d+)/(\d+)", ln)
        if m and int(m.group(2)):
            pull_pct = min(100.0, 100.0 * int(m.group(1)) / int(m.group(2)))
            pull_label = ln[-200:]
            break
        if not any(k in low_ln for k in ("tar:", "pull", "fetch", "download", "upload", "env:", "sync", "xet", "shard")):
            continue
        m = re.search(r"(\d{1,3})%", ln)
        if m:
            pull_pct = min(100.0, float(m.group(1)))
            pull_label = ln[-200:]
            break
    if pull_pct is None:
        for ln in reversed(lines):
            if re.search(r"[\d,]+ MB (taken in|pulled|fetched|downloaded|sent)", ln):
                pull_label = ln[-200:]
                break
    since = float(sail_started_ts) if sail_started_ts else None
    cargo = _cargo_of(rid) if rid else {}
    pull = _pull_of(cargo, text, since)
    # Each launch stage's start, from the log's own clock: preparing (the sail's start) -> the offer wait (its
    # first market line) -> library fitout (the hire) -> HF content (the first shard-pull line) -> training (at sea).
    now_ts = time.time()

    def _stamp(pat: str) -> float | None:
        hits = re.findall(r"\[(\d{2}):(\d{2}):(\d{2})\][^\n]*?(?:" + pat + r")", text)
        for h, mi, se in reversed(hits):
            t = datetime.now().replace(hour=int(h), minute=int(mi), second=int(se), microsecond=0)
            ts = t.timestamp()
            if ts > now_ts + 5:  # a line from before midnight
                ts -= 86400
            # the log is appended across attempts: only this sail's lines count
            if since is not None and ts < since - 120:
                continue
            return ts
        return None

    stages: dict[str, dict] = {}
    if sail_started_ts:
        stages["preparing"] = {"start": float(sail_started_ts)}
    if (q := _stamp(r"not hiring|offer \d+ at \$")):
        stages["quoting"] = {"start": q}
    if hire_started:
        stages["library_fitout"] = {"start": float(hire_started)}
    if (pl := _stamp(r"shards: pulling")):
        stages["hf_content"] = {"start": pl}
    if (ts := _stamp(r"is at sea on instance")):
        stages["training"] = {"start": ts}
    order = ["preparing", "quoting", "library_fitout", "hf_content", "training"]
    for i, k in enumerate(order):
        if k not in stages:
            continue
        nxt = next((stages[n]["start"] for n in order[i + 1:] if n in stages), None)
        end = min(now_ts, nxt) if nxt else now_ts
        stages[k]["elapsed_s"] = round(max(0.0, end - stages[k]["start"]), 1)
    if not pull and pull_label:
        pull = {"label": pull_label}
    synced = re.findall(r"environment synced \((\d+)s", text)
    return {
        "gpu": gpu,
        "cards": max(1, int(cards)),
        "ceiling_dph": ceiling,
        "verified": bool((terms or {}).get("verified", False)),
        "min_reliability": (terms or {}).get("min_reliability"),
        "min_inet_down_mbps": (terms or {}).get("min_inet_down_mbps"),
        "min_inet_up_mbps": (terms or {}).get("min_inet_up_mbps"),
        "min_cuda": (terms or {}).get("min_cuda"),
        "disk_gb": (terms or {}).get("disk_gb"),
        "offers": len(offer_dphs),
        "offer_dph_min": min(offer_dphs) if offer_dphs else None,
        "offer_dph_max": max(offer_dphs) if offer_dphs else None,
        "excluded": excluded,
        "offer_tok_s": float(measured[-1].replace(",", "")) if measured else None,
        "synced_s": int(synced[-1]) if synced else None,
        "cargo": {k: cargo.get(k) for k in ("chunks", "files", "bytes_gb")} if cargo else {},
        "pull": pull,
        "stages": stages,
    }


def _infer_phase_from_log(last_line: str, alive: bool) -> str:
    low = last_line.lower()
    if any(k in low for k in ("error", "traceback", "refused", "failed", "nokey", "vasterror")):
        return "failed" if not alive else "retrying"
    if "bringing home" in low or "released" in low or "home" in low:
        return "bringing_home" if alive else "completed"
    if "step " in low or "at sea" in low or "sailing" in low or "bpb" in low:
        return "sailing"
    if "board" in low or "ssh" in low or "rsync" in low or "shards" in low:
        return "boarding"
    if "hir" in low or "provision" in low or "instance" in low:
        return "provisioning"
    if "quot" in low or "offer" in low:
        return "quoting"
    if alive:
        return "preparing"
    return "stopped"


# The launch's stages, in order, before the scorecard takes over (1 December, Justin: a run that has just launched
# shows the fit-out it is in — the library fit-out, then the HF content pull — and flips to the scorecard when
# training starts). Markers are the sail's own log lines: the box-fit lines carry the box's environment, the pull
# lines carry the shard bucket.
_FITOUT_STEPS = ("preparing", "quoting", "library_fitout", "hf_content", "training")
_STAGE_LABELS = {
    "queued": "Queued on S2 Vast lane",
    "preparing": "Preparing the voyage",
    "quoting": "Waiting for a Vast offer",
    "library_fitout": "Library fitout",
    "hf_content": "HF content upload",
    "training": "Training",
    "final_evals": "Final evals",
    "completed": "Completed",
    "failed": "Failed",
    "stopped": "Stopped",
}
_HF_MARKERS = ("shard_bucket pull", "shards: pulling", "pulling shards", "pulling the shards", "pulled ", "unpack", "pull cargo")
_LIB_MARKERS = ("syncing the box", "rsync", "card check", "ssh", "fit out", "fitout", "boarding", "hired", "uv sync", "board")
_PREP_MARKERS = ("preparing: stage", "admission:", "tokeniser:", "sharding", "corpus:", "control tokens", "cleaning:")


def _fitout_stage(
    phase: str, step: int, tokens_seen: int, last_line: str, *, hired: bool = False, started_ago_s: float | None = None
) -> tuple[str, str]:
    """`(stage, detail)` for the pre-training cards: waiting for an offer, library fitout, HF content upload, training.

    The stage comes from what the sail has actually said (`last_line`) and whether a box is hired (an offer taken);
    elapsed time is only a tiebreaker while the per-arm log is still buffering. The detail is the line that decided it.
    """
    low = (last_line or "").lower()
    if step > 0 or tokens_seen > 0:
        if "eval" in low and any(k in low for k in ("final", "scorecard", "extrap", "copy probe")):
            return "final_evals", last_line
        return "training", last_line
    if phase in ("completed",):
        return "completed", last_line
    if phase == "failed":
        return "failed", last_line
    if phase == "queued":
        return "queued", last_line
    if phase == "stopped":
        return "stopped", last_line
    for key in _HF_MARKERS:
        if key in low:
            return "hf_content", last_line
    for key in _LIB_MARKERS:
        if key in low:
            return "library_fitout", last_line
    for key in _PREP_MARKERS:
        if key in low:
            return "preparing", last_line
    if not hired:
        # the sail is alive but has taken no offer yet: it is in Vast's offer loop, not fitting a box out
        if not (last_line or "").strip():
            return "preparing", "preparing the voyage (tokeniser & shards)…"
        if "not hiring" in low or "offer" in low or "quot" in low:
            return "quoting", "seeking a box (boxes that failed before training are excluded)"
        return "quoting", last_line
    # a box is hired but the log is still buffering: time is the tiebreaker
    if started_ago_s is not None and started_ago_s >= 12 * 60:
        return "hf_content", last_line
    return "library_fitout", last_line


def _build_screen_arm_spec(screen_id: str, arm: dict[str, Any]) -> dict[str, Any]:
    """Render the arm from Postgres `70m@c29` (`hull-exp-1/2/3`, with offline fallback) + upgraded 4-part screen evals."""
    from nothingup.corpus import cleaning, marks
    from nothingup.eval import hull_eval
    from nothingup.viable import charter_render, charter_store

    arm_key = str(arm.get("arm_key") or f"screen-{arm['hull_id']}")
    m_cfg = dict(arm["model"])
    train_ctx = int(m_cfg.get("context") or 2048)

    spec: dict[str, Any] | None = None
    try:
        version = charter_store.current_version("70m") or 29
        spec = charter_render.render("70m", version, arm_key, seed=1)
    except Exception:  # noqa: BLE001 - ephemeral test DB or offline mode without seeded `hull-exp-*`
        spec = None

    if spec is None:
        spec = {
            "name": f"100m@c6-{arm_key}-{screen_id[-6:]}",
            "ship": "Ned Kelly (100M)",
            "experiment": f"Ned Kelly 100M 3-arm fixed-cost hull screen ({screen_id})",
            "chartered": {
                "size": "100m",
                "version": 6,
                "arm": arm_key,
                "seed": 1,
                "model": "ned-kelly",
                "base": "base-b",
                "kind": "hull_experiment",
                "note": f"Ned Kelly (100M) 3-arm fixed-cost hull screen ({screen_id})",
            },
            "seed": 1,
            "data": {
                "passes": 1,
                "mix": "rows",
                "clean": cleaning.CURRENT,
                "turns": "marks",
                "refuse": [
                    "lists/hole-cards.csv",
                    "lists/hole-cards-v2.csv",
                    *hull_eval.HELD_OUT_SETS,
                ],
                "stages": [
                    {"name": "english_probe", "passes": 3, "recipe": "lists/50m-probe-v1.csv"},
                    {"name": "knowledge_edu", "passes": 2, "recipe": "lists/library-v1/70m/open-education-web.csv"},
                    {"name": "skills_code", "passes": 2, "recipe": "lists/50m-stack-edu-v1.csv"},
                    {"name": "skills_tools", "passes": 2, "recipe": "lists/fc-xlam-v1.csv"},
                    {"name": "skills_reasoning", "passes": 2, "recipe": "lists/50m-reasoning-pack3-au-v1.csv"},
                    {"name": "conversation_chat", "passes": 1, "recipe": "lists/70m-chat-open-au-v1.csv"},
                    {"name": "character_safety", "passes": 2, "recipe": "lists/70m-safety-open-au-v1.csv"},
                    {"name": "character_ratings", "passes": 4, "recipe": "lists/50m-ratings-ncd-v1.csv"},
                ],
            },
            "tokeniser": {
                "kind": "spm-bpe",
                "vocab": 16384,
                "byte_fallback": True,
                "symbols": list(marks.CONTROL_TOKENS),
            },
            "model": m_cfg,
            "optim": {
                "lr": 1e-3,
                "betas": [0.9, 0.95],
                "weight_decay": 0.1,
                "grad_clip": 1.0,
                "batch_tokens": 65536,
                "schedule": "wsd-slope",
            },
            "phases": [
                {
                    "name": "pretrain",
                    "until_tokens": _SCREEN_TARGET_TOKENS,
                    "save_checkpoint": True,
                    "context": train_ctx,
                    "schedule": "wsd-slope",
                    "lr_scale": [1.0, 0.85],
                    "fp8": "auto",
                    "mix_weights": {
                        "english": 0.50,
                        "knowledge": 0.25,
                        "skills": 0.20,
                        "conversation": 0.03,
                        "character": 0.02,
                    },
                }
            ],
            "checkpoint": {"every_steps": 5000, "keep_last": 2},
        }

    # Ensure both held-out decks (`hole-cards-unseen` + `hole-cards-au`) are refused in training and scored,
    # alongside `task_bpb`, `arc_ai2`, and 2k->8k extrapolated `niah_bpb` + induction `copy_probe`.
    d_block = spec.setdefault("data", {})
    d_block["refuse"] = list(
        dict.fromkeys([*(d_block.get("refuse") or []), "lists/hole-cards.csv", "lists/hole-cards-v2.csv", *hull_eval.HELD_OUT_SETS])
    )
    eff_ctx = int((spec.get("model") or {}).get("context") or train_ctx)
    spec["eval"] = hull_eval.hull_screen_eval_block(eval_every=2500, train_context=eff_ctx)
    spec.setdefault("execution", {
        "kernels": "auto",
        "dist_strategy": "auto",
        "grad_comm_dtype": "bf16",
        "sync_every": 16,
        "ema_device": "auto",
        "defer_generative_evals": True,
        "tensor_core_align": 64,
    })
    # The 2.5B-token screen cap (1 December): a Postgres-rendered arm carries the base's optim but not its
    # full shelf reads, and no voyage-length field; the phase stops training at 2.5B tokens / 38,147 steps,
    # exactly the fixed-cost quote, however the data diet resolves. The offline fallback already carries it.
    if not spec.get("phases"):
        spec["phases"] = [
            {
                "name": "pretrain",
                "until_tokens": _SCREEN_TARGET_TOKENS,
                "save_checkpoint": True,
                "context": eff_ctx,
                "schedule": "wsd-slope",
                "lr_scale": [1.0, 0.85],
                "fp8": "auto",
                "mix_weights": {
                    "english": 0.50,
                    "knowledge": 0.25,
                    "skills": 0.20,
                    "conversation": 0.03,
                    "character": 0.02,
                },
            }
        ]
    # Non-hashed hardware hints (ExecutionProfile auto-negotiates kernels, ZeRO-1, BF16 comms & CPU EMA at runtime)
    spec["gpu"] = str(arm.get("gpu") or "RTX 5090")
    spec["cards"] = 1
    return spec


def _thorp_cli_cmd(spec_path: Path) -> list[str]:
    cli_bin = Path(sys.executable).parent / "thorp"
    if cli_bin.exists():
        return [str(cli_bin), "charter", "sail", str(spec_path)]
    return [
        sys.executable,
        "-c",
        "import sys; from nothingup.app.cli import main; sys.argv = sys.argv[1:]; main()",
        "thorp",
        "charter",
        "sail",
        str(spec_path),
    ]


def _parse_tokens_label(raw: Any, default: int = _SCREEN_TARGET_TOKENS) -> int:
    s = str(raw or "").strip().upper()
    if not s:
        return default
    try:
        if s.endswith("B"):
            return max(10_000_000, int(float(s[:-1]) * 1_000_000_000))
        if s.endswith("M"):
            return max(10_000_000, int(float(s[:-1]) * 1_000_000))
        return max(10_000_000, int(float(s)))
    except ValueError:
        return default


def _fast_active_screen_check() -> dict[str, Any]:
    """Fast O(1) active-arm check against S2 queue without running slow per-metric ledger sweeps."""
    root = _hull_screens_dir()
    latest_path = root / "latest.json"
    if not latest_path.exists():
        return {"has_screen": False, "active_machines": 0}
    try:
        sid = str(json.loads(latest_path.read_text(encoding="utf-8")).get("screen_id") or "")
        manifest_path = root / sid / "screen.json"
        if not sid or not manifest_path.exists():
            return {"has_screen": False, "active_machines": 0}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"has_screen": False, "active_machines": 0}

    active = 0
    try:
        from nothingup.viable.s2_coordination import queue_store

        pending = set(queue_store.pending_texts())
        at_sea = {str(r.get("line") or r.get("text") or "").strip() for r in queue_store.at_sea()}
        for arm in manifest.get("arms") or []:
            ql = str(arm.get("queue_line") or "").strip()
            if ql and (ql in pending or ql in at_sea):
                active += 1
    except Exception:  # noqa: BLE001
        active = 0
    return {"has_screen": True, "screen_id": sid, "active_machines": active}


def _build_custom_screen_arm_spec(
    screen_id: str,
    idx: int,
    raw_arm: dict[str, Any],
    *,
    ship: str,
    target_tokens: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a valid RunSpec for a UI-submitted hull-screen arm (including 100M MCP Pre-Flight)."""
    from nothingup.corpus import cleaning, marks, tokeniser_bpe
    from nothingup.eval import hull_eval

    is_100m = "100m" in ship.lower()
    width = 512 if is_100m else 512
    preset = "100m" if is_100m else "70m"
    depth_str = str(raw_arm.get("depth") or ("25L" if is_100m else "10L")).upper().rstrip("L")
    n_layers = max(4, int(depth_str)) if depth_str.isdigit() else (25 if is_100m else 10)
    heads = 4 if is_100m else 8
    kv_heads = 2
    head_dim = 128 if is_100m else 64
    ffn = str(raw_arm.get("feed_forward") or "swiglu")
    ffn_ratio = 2.75 if is_100m else 2.667
    mixer = str(raw_arm.get("mixer") or "4:1-gdn")
    positions = str(raw_arm.get("positions") or ("nope" if "gdn" in mixer else "rope"))
    attn_gate = raw_arm.get("attn_gate")
    val_res = bool(raw_arm.get("value_residual", False))

    layout: list[dict[str, Any]] | None = None
    if mixer in ("4:1-gdn", "3:1-gdn"):
        period = 5 if mixer == "4:1-gdn" else 4
        layout = []
        for i in range(n_layers):
            if (i + 1) % period == 0:
                layout.append({"mixer": "attention", "feed_forward": ffn, "positions": positions, "head_dim": head_dim})
            else:
                layout.append(
                    {
                        "mixer": "deltanet",
                        "feed_forward": ffn,
                        "deltanet": {"heads": heads, "head_dim": head_dim, "d_conv": 4, "allow_neg_eigval": True},
                    }
                )

    m_cfg: dict[str, Any] = {
        "family": "gpt",
        "preset": preset,
        "backend": "torch",
        "layers": n_layers,
        "width": width,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "context": 2048,
        "norm": "rmsnorm",
        "qk_norm": True,
        "positions": positions,
        "feed_forward": ffn,
        "ffn_ratio": ffn_ratio,
        "value_residual": val_res,
    }
    if attn_gate and attn_gate != "none":
        m_cfg["attn_gate"] = str(attn_gate)
    if layout is not None:
        m_cfg["layout"] = layout
    if is_100m:
        m_cfg["mtp"] = 1

    slug_clean = f"arm-{idx + 1}-{mixer.replace(':', 'to')}-{n_layers}l"
    label = str(raw_arm.get("label") or f"Arm {chr(65 + idx)}")
    spec: dict[str, Any] = {
        "name": f"{screen_id}-{slug_clean}",
        "seed": seed,
        "data": (
            {
                "passes": 1,
                "mix": "rows",
                "clean": "unwrap-v2",
                "licence": "commercial",
                "megashards": "az://thorp-shards/megashards/mcp-100m-preflight-v1",
                "megashards_prefix": "megashards/mcp-100m-preflight-v1",
            }
            if is_100m
            else {
                "passes": 1,
                "mix": "rows",
                "clean": cleaning.CURRENT,
                "turns": "marks",
                "licence": "research",
                "refuse": ["lists/hole-cards.csv", "lists/hole-cards-v2.csv", *hull_eval.HELD_OUT_SETS],
                "stages": [
                    {"name": "english_probe", "passes": 3, "recipe": "lists/50m-probe-v1.csv"},
                    {"name": "knowledge_edu", "passes": 2, "recipe": "lists/library-v1/70m/open-education-web.csv"},
                    {"name": "skills_code", "passes": 2, "recipe": "lists/50m-stack-edu-v1.csv"},
                    {"name": "skills_tools", "passes": 2, "recipe": "lists/fc-xlam-v1.csv"},
                    {"name": "skills_reasoning", "passes": 2, "recipe": "lists/50m-reasoning-pack3-au-v1.csv"},
                    {"name": "conversation_chat", "passes": 1, "recipe": "lists/70m-chat-open-au-v1.csv"},
                    {"name": "character_safety", "passes": 2, "recipe": "lists/70m-safety-open-au-v1.csv"},
                ],
            }
        ),
        "tokeniser": (
            {
                "id": "7bb89e5bf4d4c107e4de297e140df0d9f6d9e735",
                "kind": "byte-bpe",
                "vocab": 32768,
                "byte_fallback": True,
                "symbols": [s for s in tokeniser_bpe.DEFAULT_SPECIALS if s != "<unk>"],
            }
            if is_100m
            else {
                "kind": "spm-bpe",
                "vocab": 16384,
                "byte_fallback": True,
                "symbols": list(marks.CONTROL_TOKENS),
            }
        ),
        "model": m_cfg,
        "optim": {
            "name": "adamw+muon" if is_100m else "adamw",
            "lr": 8e-4 if is_100m else 1e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "grad_clip": 1.0,
            "batch_tokens": 131072 if is_100m else 65536,
            **({"micro_batch": 32768} if is_100m else {}),
            "schedule": "wsd-slope",
            # The full block, matching the 100M Option C hull generator: a named Muon without
            # these values would be refused by the schema rather than run as plain AdamW.
            **(
                {
                    "muon": {
                        "lr": 0.002,
                        "momentum": 0.95,
                        "weight_decay": 0.05,
                        "decoupled_wd": True,
                        "rms_match": True,
                    }
                }
                if is_100m
                else {}
            ),
        },
        "phases": [
            {
                "name": "pretrain",
                "until_tokens": target_tokens,
                "save_checkpoint": True,
                "context": 2048,
                "schedule": "wsd-slope",
                "lr_scale": [1.0, 0.85],
                "fp8": "auto",
                # The rolling megashards honour a span limit, not atomic packing; the per-book
                # 70M path honours neither that nor phase mix weights. Do not write settings the
                # chosen path would discard.
                **({"max_span_tokens": 2048} if is_100m else {}),
            }
        ],
        "eval": (
            {"sets": [], "evaluators": [], "every_steps": 2500}
            if is_100m
            else hull_eval.hull_screen_eval_block(eval_every=2500, train_context=2048)
        ),
        "execution": {
            "kernels": "auto",
            "dist_strategy": "auto",
            "grad_comm_dtype": "bf16",
            "sync_every": 16,
            "ema_device": "auto",
            "defer_generative_evals": True,
            "tensor_core_align": 128 if is_100m else 64,
        },
        "checkpoint": {"every_steps": 5000, "keep_last": 2},
        "gpu": "RTX 5090",
        "cards": 1,
    }
    arm_meta = {
        "hull_id": slug_clean,
        "label": f"{label} ({mixer} · {n_layers}L)",
        "params_label": "100M" if is_100m else "70M",
        "est_hours": 0.85 if is_100m else 0.6,
        "quote_usd": 2.20 if is_100m else 1.40,
        "gpu": "RTX 5090",
        "model": m_cfg,
    }
    return arm_meta, spec


def post_factory_hull_screen_launch(body: dict[str, Any]) -> dict[str, Any]:
    """Confirm the quote and schedule all hull screen arms on the S2 Vast lane."""
    if not body.get("confirmed"):
        return {"launched": False, "error": "Explicit quote confirmation is required before hiring Vast GPUs."}

    from nothingup.viable import providers
    from nothingup.viable.s2_coordination import queue_store

    if not providers.vast_key():
        return {
            "launched": False,
            "error": "No Vast.ai API key configured. Add your Vast key under Settings / Queue before launching.",
        }

    # Fast active-queue guard (avoids slow 90-query ledger sweep inside POST launch)
    existing = _fast_active_screen_check()
    if existing.get("has_screen") and existing.get("active_machines", 0) > 0 and not body.get("force"):
        return {
            "launched": False,
            "error": f"Screen {existing['screen_id']} already has {existing['active_machines']} active/queued Vast arm(s).",
            "status": existing,
        }

    quote_usd = float(body.get("quote_usd") or 4.20)
    hard_cap_usd = float(body.get("hard_cap_usd") or 5.00)
    ship = str(body.get("ship") or "ned-100m")
    target_tokens = _parse_tokens_label(body.get("tokens_per_arm"), default=_SCREEN_TARGET_TOKENS)
    seed = int(body.get("seed") or 42)
    screen_id = f"screen-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"

    specs_dir = paths.ships_dir() / "specs" / "hull-screens" / screen_id
    specs_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = _hull_screens_dir() / screen_id
    meta_dir.mkdir(parents=True, exist_ok=True)

    raw_arms = body.get("arms") if isinstance(body.get("arms"), list) and body.get("arms") else None
    ship_tag = "100m" if "100m" in ship.lower() else "70m"
    actor = str(body.get("_caller") or "operator").strip() or "operator"
    by_words = f"{actor}: confirmed ${quote_usd:.2f} {len(raw_arms) if raw_arms else len(_HULL_SCREEN_ARMS)}-arm {ship} hull screen ({screen_id}) in Factory"
    arms_meta: list[dict[str, Any]] = []
    prepared: list[tuple[dict[str, Any], dict[str, Any], str, Path, str]] = []

    if raw_arms:
        for idx, raw_arm in enumerate(raw_arms):
            arm, spec_dict = _build_custom_screen_arm_spec(
                screen_id, idx, dict(raw_arm), ship=ship, target_tokens=target_tokens, seed=seed
            )
            hull_id = str(arm["hull_id"])
            rs = spec_mod.RunSpec.from_dict(spec_dict)
            rid = rs.run_id
            spec_path = specs_dir / f"{hull_id}.yaml"
            spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
            qline = f"vast: hull-screens/{screen_id}/{hull_id}"
            prepared.append((arm, spec_dict, rid, spec_path, qline))
    else:
        for arm in _HULL_SCREEN_ARMS:
            hull_id = str(arm["hull_id"])
            spec_dict = _build_screen_arm_spec(screen_id, arm)
            rs = spec_mod.RunSpec.from_dict(spec_dict)
            rid = rs.run_id
            spec_path = specs_dir / f"{hull_id}.yaml"
            spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
            qline = f"vast: hull-screens/{screen_id}/{hull_id}"
            prepared.append((arm, spec_dict, rid, spec_path, qline))

    from sqlalchemy import text as _sql_text

    from nothingup.eval import hull_eval
    from nothingup.viable import spec_store

    arm_count = max(1, len(prepared))
    per_arm_cap = round(float(hard_cap_usd) / arm_count, 4) if hard_cap_usd and float(hard_cap_usd) > 0 else None

    for _arm, spec_dict, rid, _spec_path, qline in reversed(prepared):
        try:
            spec_store.put_spec(spec_dict, created_by=actor)
        except Exception:  # noqa: BLE001 - local/offline fallback keeps YAML on disk
            pass
        queue_store.add(qline, top=True, ship=ship_tag, by=by_words, charter=False)
        try:
            with store.session() as s:
                s.execute(
                    _sql_text(
                        "update metasystem.s2_queue_lines "
                        "set spec_id = :rid, owner_username = :who "
                        "where text = :ql"
                    ),
                    {"rid": rid, "who": actor, "ql": qline},
                )
                if per_arm_cap is not None:
                    s.execute(
                        _sql_text(
                            "insert into fleet.runs (run_id, name, ship, spec_json, status, spend_cap) "
                            "values (:rid, :name, :ship, :spec_json, 'registered', :cap) "
                            "on conflict (run_id) do update set spend_cap = least(coalesce(fleet.runs.spend_cap, excluded.spend_cap), excluded.spend_cap)"
                        ),
                        {
                            "rid": rid,
                            "name": str(spec_dict.get("name") or rid),
                            "ship": ship_tag,
                            "spec_json": json.dumps(spec_dict, sort_keys=True),
                            "cap": per_arm_cap,
                        },
                    )
                s.commit()
        except Exception:  # noqa: BLE001
            pass

    for arm, spec_dict, rid, spec_path, qline in prepared:
        hull_id = str(arm["hull_id"])
        kv_8k = hull_eval.estimate_kv_state_mb(spec_dict.get("model") or arm["model"], context=8192)
        arms_meta.append(
            {
                "hull_id": hull_id,
                "label": arm["label"],
                "params_label": arm["params_label"],
                "est_hours": arm["est_hours"],
                "quote_usd": arm["quote_usd"],
                "gpu": arm["gpu"],
                "run_id": rid,
                "spec_name": spec_dict["name"],
                "spec_path": str(spec_path),
                "queue_line": qline,
                "log_path": str(paths.data_dir() / "runs" / "hull-screens" / screen_id / f"{hull_id}.out"),
                "target_tokens": target_tokens,
                "target_steps": int(target_tokens // max(1, int((spec_dict.get("optim") or {}).get("batch_tokens") or 65536))),
                "kv_state_8k_mb": kv_8k["bf16_mb"],
                "kv_state_8k_fp8_mb": kv_8k["fp8_mb"],
            }
        )

    manifest = {
        "screen_id": screen_id,
        "ship": ship,
        "owner": actor,
        "launched_at": datetime.now(UTC).isoformat(),
        "launched_ts": time.time(),
        "quote_usd": quote_usd,
        "hard_cap_usd": hard_cap_usd,
        "arms": arms_meta,
    }
    (meta_dir / "screen.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (_hull_screens_dir() / "latest.json").write_text(json.dumps({"screen_id": screen_id}, indent=2), encoding="utf-8")

    return {
        "launched": True,
        "screen_id": screen_id,
        "status": {"has_screen": True, **manifest},
    }


_SCREEN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


def api_factory_hull_screen_status(screen_id: str = "", *, caller: str | None = None, is_operator: bool = True) -> dict[str, Any]:
    """Live status of the 3-Arm Fixed-Cost Hull Screen across Vast.ai instances, charter logs, and the ledger."""
    from nothingup.eval import hull_eval

    root = _hull_screens_dir().resolve()
    sid = str(screen_id or "").strip()
    if not sid:
        latest_path = root / "latest.json"
        if not latest_path.exists():
            return {"has_screen": False, "arms": []}
        try:
            sid = str(json.loads(latest_path.read_text(encoding="utf-8")).get("screen_id") or "")
        except (OSError, ValueError):
            return {"has_screen": False, "arms": []}
    if not sid or not _SCREEN_ID_RE.fullmatch(sid):
        return {"has_screen": False, "arms": [], "error": "invalid screen_id"}
    manifest_path = (root / sid / "screen.json").resolve()
    if not manifest_path.is_relative_to(root) or not manifest_path.exists():
        return {"has_screen": False, "arms": []}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"has_screen": False, "arms": []}

    # Enforce tenant/operator ownership when caller metadata is provided.
    owner = str(manifest.get("owner") or "").strip()
    if not is_operator and (not caller or not owner or owner != caller):
        return {"has_screen": False, "arms": [], "error": "forbidden"}

    # The terms in force (the search's ceiling and host floors) and the Vast lane's state (paused or open), so the
    # cards can show what a searching arm is looking for and what, if anything, is holding the lane.
    terms: dict[str, Any] = {}
    try:
        from nothingup.viable.s5_policy import charter as s5_charter

        terms = s5_charter.terms()
    except Exception:  # noqa: BLE001 - a store blink leaves the search panel to the spec's own gpu line
        terms = {}
    lane_open, lane_note = True, ""
    try:
        from nothingup.viable import store as _store

        row = _store.one("select enabled, note from metasystem.s2_lane_defs where lane = 'vast'")
        if row is not None:
            lane_open = bool(row.get("enabled"))
            lane_note = str(row.get("note") or "")
    except Exception:  # noqa: BLE001
        lane_open, lane_note = True, ""

    # 1. Read S3 spend log (Vast hires & releases)
    hires_by_run: dict[str, dict[str, Any]] = {}
    try:
        from nothingup.viable.s3_control import charter as s3_charter

        now_ts = time.time()
        for ev in s3_charter.log():
            rid = str(ev.get("run_id") or "")
            if not rid:
                continue
            cur = hires_by_run.setdefault(rid, {})
            kind = str(ev.get("event") or "")
            if kind == "hired":
                cur["hires"] = int(cur.get("hires") or 0) + 1
                cur["instance_id"] = ev.get("instance")
                cur["gpu"] = ev.get("gpu") or cur.get("gpu")
                cur["dph"] = float(ev.get("dph") or 0.0)
                cur["started"] = float(ev.get("started") or 0.0)
                cur["hired_at"] = str(ev.get("at") or "")  # the box this attempt is on holds the latest hire
                cur["released"] = False
            elif kind == "at sea":
                cur["at_sea"] = True
            elif kind == "released":
                cur["released"] = True
                cur["last_release"] = {"status": str(ev.get("status") or ""), "cost": ev.get("cost"),
                                       "ended": ev.get("ended"), "instance": cur.get("instance_id")}
                cur["ended"] = float(ev.get("ended") or now_ts)
                cur["cost"] = float(ev.get("cost") or 0.0)
                cur["release_status"] = str(ev.get("status") or "")
        for cur in hires_by_run.values():
            if not cur.get("released") and cur.get("started") and cur.get("dph"):
                cur["cost"] = round(max(0.0, (now_ts - float(cur["started"])) / 3600.0) * float(cur["dph"]), 4)
    except Exception:  # noqa: BLE001
        pass

    # 1b. Read S2 queue & at-sea rows so queued / S2-launched arms show live coordinator status
    pending_set: set[str] = set()
    at_sea_by_line: dict[str, dict[str, Any]] = {}
    try:
        from nothingup.viable.s2_coordination import queue_store

        pending_set = set(queue_store.pending_texts())
        for sea in queue_store.at_sea():
            ln = str(sea.get("line") or sea.get("text") or "").strip()  # at_sea rows carry the line as `text`
            if ln:
                at_sea_by_line[ln] = sea
    except Exception:  # noqa: BLE001
        pass

    # 2. Enrich each arm with S2 queue + Vast hire + ledger metrics + log tail
    from nothingup.viable import ledger_read

    def _metric(run: str, name: str, which: str = "last"):
        if ledger_read.ledger_pg():
            from nothingup.viable import ledger_store

            return ledger_store.metric_at(run, name, which)
        order = "desc" if which == "last" else "asc"
        rows = ledger_read.rows(
            f"select step, value from metrics where run_id=? and name=? order by step {order}, rowid {order} limit 1",
            [run, name],
        )
        return rows[0]["value"] if rows else None

    arm_defaults = {a["hull_id"]: a for a in _HULL_SCREEN_ARMS}
    arms_out: list[dict[str, Any]] = []
    total_spent = 0.0
    active_machines = 0

    def _bench_readings() -> dict[str, dict[str, Any]]:
        """The same-GPU benchmark's per-arm numbers (hull_screen_bench.py writes bench.json beside the manifest)."""
        p = _hull_screens_dir() / str(screen_id) / "bench.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return {str(k): dict(v) for k, v in (data.get("arms") or {}).items() if isinstance(v, dict)}
        except (OSError, TypeError, ValueError):
            return {}

    bench_by_hull = _bench_readings()

    _SCREEN_METRIC_NAMES = (
        "eval/hole-cards-unseen/bpb_mean",
        "hole-cards-unseen/bpb_mean",
        "ce_bpb/bpb_mean",
        "eval/bpb",
        "eval/hole-cards-au/bpb_mean",
        "hole-cards-au/bpb_mean",
        "eval/task-bpb/mean",
        "task_bpb/mean",
        "arc_easy/accuracy",
        "arc_challenge/accuracy",
        "niah/gain",
        "niah/extrap/gain",
        "niah/zero_shot_extrap",
        "niah/extrap/4096/gain",
        "niah/extrap/8192/gain",
        "copying/gain_bpb",
        "curiosity/r3_copy_gain",
        "copying/exact",
        "tokens_per_s",
        "train/tokens_per_s",
        "train/mfu",
        "mfu",
    )
    manifest_rids = [str(a.get("run_id") or "") for a in (manifest.get("arms") or []) if a.get("run_id")]
    batched_latest: dict[str, dict[str, dict[str, Any]]] = {}
    batched_ok = False
    if ledger_read.ledger_pg() and manifest_rids:
        try:
            for row in store.rows(
                "select run_id, name, step, value, ts from fleet.metric_latest "
                "where run_id = any(:rids) and name = any(:names)",
                rids=manifest_rids,
                names=list(_SCREEN_METRIC_NAMES),
            ):
                batched_latest.setdefault(str(row["run_id"]), {})[str(row["name"])] = row
            batched_ok = True
        except Exception:  # noqa: BLE001 - fall back to per-metric query on older/mock stores
            batched_ok = False

    def _fresh_first(run_id: str, since: float | None, *names: str) -> float | None:
        """The latest reading of `names` from this hire's rows only (a restart must not show the last attempt's)."""
        min_ts = float(since or 0.0)
        if batched_ok:
            rmap = batched_latest.get(run_id) or {}
            for nm in names:
                row = rmap.get(nm)
                if row is not None and float(row.get("ts") or 0.0) >= min_ts:
                    return float(row["value"])
            return None
        for nm in names:
            try:
                rs = store.rows(
                    f"select value from {_metrics_table()} where run_id=:r and name=:n and ts>=:t order by step desc limit 1",
                    r=run_id,
                    n=nm,
                    t=min_ts,
                )
                if rs:
                    return float(rs[0]["value"])
            except Exception:  # noqa: BLE001
                return None
        return None

    def _first_metric(run_id: str, *names: str) -> float | None:
        if batched_ok:
            rmap = batched_latest.get(run_id) or {}
            for nm in names:
                row = rmap.get(nm)
                if row is not None and row.get("value") is not None:
                    return float(row["value"])
            return None
        for nm in names:
            v = _metric(run_id, nm)
            if v is not None:
                return float(v)
        return None

    for arm in manifest.get("arms") or []:
        hull_id = str(arm.get("hull_id") or "")
        rid = str(arm.get("run_id") or "")
        qline = str(arm.get("queue_line") or "").strip()
        sea_row = at_sea_by_line.get(qline)
        in_queue = bool(qline and qline in pending_set)
        pid = int((sea_row.get("pid") if sea_row else None) or arm.get("pid") or 0)
        alive = _pid_alive(pid)
        log_path = Path(
            str(arm.get("log_path") or (paths.data_dir() / "runs" / "hull-screens" / str(screen_id) / f"{hull_id}.out"))
        )
        last_line = _tail_log_line(log_path) if log_path else ""
        raw_line = last_line  # the sail's own last line, before the synthetic "Launched by S2" fallback
        hire = hires_by_run.get(rid) or {}
        # the current attempt's start: the latest hire event's clock (a sail may re-hire after a lost box), else
        # the at-sea row's, else the hire's own start
        since = None
        try:
            if hire.get("hired_at"):
                since = float(datetime.fromisoformat(str(hire["hired_at"])).timestamp())
        except (TypeError, ValueError):
            since = None
        if since is None:
            try:
                if sea_row and sea_row.get("started"):
                    since = float(datetime.fromisoformat(str(sea_row["started"])).timestamp())
            except (TypeError, ValueError):
                since = None
        if since is None:
            since = float(hire.get("started") or 0.0) or None
        bench = bench_by_hull.get(hull_id) or {}

        kv_bf16 = arm.get("kv_state_8k_mb")
        kv_fp8 = arm.get("kv_state_8k_fp8_mb")
        if kv_bf16 is None and hull_id in arm_defaults:
            kv_calc = hull_eval.estimate_kv_state_mb(arm_defaults[hull_id]["model"], context=8192)
            kv_bf16 = kv_calc["bf16_mb"]
            kv_fp8 = kv_calc["fp8_mb"]

        step = 0
        box_step = 0
        tokens_seen = 0
        ledger_status = ""
        bpb_unseen: float | None = None
        bpb_au: float | None = None
        task_bpb: float | None = None
        arc_acc: float | None = None
        niah_gain: float | None = None
        niah_extrap_gain: float | None = None
        niah_extrap_4k: float | None = None
        niah_extrap_8k: float | None = None
        copy_gain_bpb: float | None = None
        copy_exact: float | None = None
        tok_s: float | None = None
        mfu: float | None = None
        try:
            # the step comes from the ledger's metric rows (the box's 20-minute sync brings them home); the run
            # row adds the status and, when it has them, the token totals
            # only this attempt's rows count: a restarted run's ledger still holds the previous attempt's rows
            # (its old maximum read as 100% progress, 1 December)
            if since:
                _got = store.one(
                    f"select max(step) as s from {_metrics_table()} where run_id = :r and ts >= :t", r=rid, t=since
                )
                step = int((_got or {}).get("s") or 0)
            else:
                step = int(ledger_read.last_step_many([rid]).get(rid) or 0)
            batch = 65536
            try:
                sp = json.loads(Path(str(arm.get("spec_path"))).read_text(encoding="utf-8"))
                batch = int(((sp.get("optim") or {}).get("batch_tokens")) or 65536)
            except (OSError, ValueError):
                pass
            # the box's own log is the current attempt's: a restarted run's home ledger can still hold the
            # previous attempt's rows (its sync gives them fresh timestamps), so a ledger step far beyond the
            # box's is the old attempt's, not progress (1 December)
            try:
                _box_log = paths.data_dir() / "runs" / f"{rid}.box.log"
                _txt = _box_log.read_text(encoding="utf-8", errors="replace")[-20000:] if _box_log.exists() else ""
                _ms = re.findall(r"step (\d+)/", _txt) or re.findall(r"eval @ (\d+)", _txt)
                if _ms:
                    # the box's log is this attempt's: it is the authority on the step, the ledger may lag a sync
                    # behind or still hold an earlier attempt's rows (1 December)
                    step = int(_ms[-1])
                    box_step = step
            except OSError:
                pass
            tokens_seen = step * batch
            for _r in ledger_read.runs_rows():
                if str(_r.get("run_id")) == rid:
                    ledger_status = str(_r.get("status") or "")
                    try:
                        tokens_seen = int(_r.get("tokens_seen") or tokens_seen)
                    except (TypeError, ValueError):
                        pass
                    break
            bpb_unseen = _fresh_first(rid, since, "eval/hole-cards-unseen/bpb_mean", "hole-cards-unseen/bpb_mean", "ce_bpb/bpb_mean", "eval/bpb")
            bpb_au = _fresh_first(rid, since, "eval/hole-cards-au/bpb_mean", "hole-cards-au/bpb_mean")
            task_bpb = _fresh_first(rid, since, "eval/task-bpb/mean", "task_bpb/mean")
            arc_easy = _fresh_first(rid, since, "arc_easy/accuracy")
            arc_chal = _fresh_first(rid, since, "arc_challenge/accuracy")
            if arc_easy is not None and arc_chal is not None:
                arc_acc = round(0.5 * (arc_easy + arc_chal), 4)
            else:
                arc_acc = arc_easy if arc_easy is not None else arc_chal
            niah_gain = _fresh_first(rid, since, "niah/gain")
            niah_extrap_gain = _fresh_first(rid, since, "niah/extrap/gain", "niah/zero_shot_extrap")
            niah_extrap_4k = _fresh_first(rid, since, "niah/extrap/4096/gain")
            niah_extrap_8k = _fresh_first(rid, since, "niah/extrap/8192/gain")
            copy_gain_bpb = _fresh_first(rid, since, "copying/gain_bpb", "curiosity/r3_copy_gain")
            copy_exact = _fresh_first(rid, since, "copying/exact")
            tok_s = _first_metric(rid, "tokens_per_s", "train/tokens_per_s")
            mfu = _first_metric(rid, "train/mfu", "mfu")
        except Exception:  # noqa: BLE001
            pass

        bpb = (
            round(0.70 * bpb_unseen + 0.30 * bpb_au, 4)
            if (bpb_unseen is not None and bpb_au is not None)
            else (round(bpb_unseen, 4) if bpb_unseen is not None else (round(bpb_au, 4) if bpb_au is not None else None))
        )

        spent = round(float(hire.get("cost") or 0.0), 2)
        total_spent += spent

        if ledger_status in ("done", "completed", "finished") or hire.get("release_status") == "home":
            phase = "completed"
        elif hire.get("instance_id") and not hire.get("released"):
            phase = "sailing" if (step > 0 or hire.get("at_sea")) else "provisioning"
            if not last_line:
                last_line = f"Vast #{hire['instance_id']} ({hire.get('gpu') or arm.get('gpu')}) {phase}…"
        elif sea_row is not None:
            phase = "provisioning"
            if not last_line:
                last_line = f"Launched by S2 coordinator on Vast lane (PID {pid or '…'})"
        elif in_queue:
            phase = "queued"
            if not last_line:
                last_line = f"Queued on S2 Vast lane ({qline})"
        else:
            phase = _infer_phase_from_log(last_line, alive)

        started_ts = float(hire.get("started") or (sea_row or {}).get("started_ts") or 0.0)
        started_ago_s = (time.time() - started_ts) if started_ts else None
        hired = bool(hire.get("instance_id")) and not bool(hire.get("released"))
        stage, stage_detail = _fitout_stage(
            phase, step, tokens_seen, raw_line, hired=hired, started_ago_s=started_ago_s
        )
        if box_step > 0 and stage not in ("completed", "failed", "stopped") and not arm.get("status") == "dropped":
            # the box is writing steps: whatever the sail's last line looks like, this is training
            stage = "training"

        is_active = in_queue or (sea_row is not None) or alive or (bool(hire.get("instance_id")) and not bool(hire.get("released")))
        if is_active and phase not in ("completed", "failed"):
            active_machines += 1

        target_tokens = int(arm.get("target_tokens") or _SCREEN_TARGET_TOKENS)
        progress_pct = min(100.0, round((tokens_seen / target_tokens) * 100.0, 1)) if target_tokens > 0 else 0.0

        gpu_name = str(hire.get("gpu") or arm.get("gpu") or "RTX 5090")
        sail_start_ts = float((sea_row or {}).get("started_ts") or 0.0) or None
        hire_start_ts = float(hire.get("started") or 0.0) or None
        search = _arm_search(
            log_path, gpu_name, int(arm.get("cards") or 1), terms, rid,
            sail_started_ts=sail_start_ts, hire_started=hire_start_ts,
        )
        # The arm's failure, surfaced on its card: the box's last FAILED line (its exact exception), the sail's
        # release record (status, instance, cost) and the attempt count, so a restart says why it restarted.
        err: dict[str, Any] = {}
        last = hire.get("last_release") or {}
        if last.get("status") and str(last["status"]).lower() not in ("home", "released", "recalled (sigterm)", ""):
            err.update({"status": str(last["status"]), "instance": last.get("instance"),
                        "cost": round(float(last.get("cost") or 0.0), 2), "at": last.get("ended")})
        try:
            box_text = (paths.data_dir() / "runs" / f"{rid}.box.log").read_text(encoding="utf-8", errors="replace")[-40_000:]
        except OSError:
            box_text = ""
        fails = re.findall(r"FAILED: (.+)", box_text)
        if fails:
            err["reason"] = fails[-1].strip()[:400]
        exit_m = re.findall(r"failed \(exit (\d+)\); instance (\d+) released; \$([0-9.]+) for ([0-9.]+) h", raw_line or "") \
            or re.findall(r"failed \(exit (\d+)\); instance (\d+) released; \$([0-9.]+) for ([0-9.]+) h", box_text)
        if exit_m:
            err.setdefault("status", f"failed (exit {exit_m[-1][0]})")
            err.setdefault("instance", int(exit_m[-1][1]))
            err.setdefault("cost", round(float(exit_m[-1][2]), 2))
        if err and hire.get("hires"):
            err["attempt"] = int(hire.get("hires") or 0)
            err["retrying"] = not bool(hire.get("released"))
        size_key = str(arm.get("spec_name") or "").split("@")[0] or "70m"
        hist = _fitout_history(size_key)
        fitout = {
            "elapsed_s": started_ago_s,
            "synced_s": search.get("synced_s"),
            "avg_s": hist.get("avg_s"),
            "n": hist.get("n"),
        }
        eta_minutes = None
        finish_at = None
        projected_cost = None
        rate = float(tok_s) if tok_s else search.get("offer_tok_s")
        if target_tokens and rate:
            eta_s = max(0.0, (int(target_tokens) - int(tokens_seen)) / float(rate))
            eta_minutes = round(eta_s / 60.0, 1)
            finish_at = (datetime.now(UTC) + timedelta(seconds=eta_s)).isoformat()
            if hire.get("dph"):
                projected_cost = round(float(spent) + eta_s / 3600.0 * float(hire["dph"]), 2)

        arms_out.append(
            {
                "hull_id": hull_id,
                "label": arm.get("label"),
                "dropped": arm.get("status") == "dropped",
                "note": arm.get("note"),
                "dropped_readings": arm.get("dropped_readings"),
                "params_label": arm.get("params_label"),
                "est_hours": arm.get("est_hours"),
                "quote_usd": arm.get("quote_usd"),
                "run_id": rid,
                "pid": pid,
                "alive": alive,
                "phase": phase,
                "stage": stage,
                "stage_label": _STAGE_LABELS.get(stage, stage),
                "stage_detail": stage_detail,
                "stage_index": _FITOUT_STEPS.index(stage) if stage in _FITOUT_STEPS else -1,
                "stage_total": len(_FITOUT_STEPS),
                "instance_id": hire.get("instance_id"),
                "gpu": hire.get("gpu") or arm.get("gpu") or "RTX 5090",
                "dph": hire.get("dph"),
                "spent_usd": spent,
                "search": search,
                "cargo": search.get("cargo") or {},
                "pull": search.get("pull") or {},
                "fitout": fitout,
                "stages": search.get("stages") or {},
                "error": err or None,
                "eta_minutes": eta_minutes,
                "finish_at": finish_at,
                "projected_cost_usd": projected_cost,
                "lane_open": lane_open,
                "step": step,
                "tokens_seen": tokens_seen,
                "target_tokens": target_tokens,
                "progress_pct": progress_pct,
                "bpb": bpb,
                "bpb_unseen": round(bpb_unseen, 4) if bpb_unseen is not None else None,
                "bpb_au": round(bpb_au, 4) if bpb_au is not None else None,
                "task_bpb": round(task_bpb, 4) if task_bpb is not None else None,
                "arc_acc": round(arc_acc, 4) if arc_acc is not None else None,
                "niah_gain": round(niah_gain, 4) if niah_gain is not None else None,
                "niah_extrap_gain": round(niah_extrap_gain, 4) if niah_extrap_gain is not None else None,
                "niah_extrap_4k_gain": round(niah_extrap_4k, 4) if niah_extrap_4k is not None else None,
                "niah_extrap_8k_gain": round(niah_extrap_8k, 4) if niah_extrap_8k is not None else None,
                "copy_gain_bpb": round(copy_gain_bpb, 4) if copy_gain_bpb is not None else None,
                "copy_exact": round(copy_exact, 4) if copy_exact is not None else None,
                "kv_state_8k_mb": kv_bf16,
                "kv_state_8k_fp8_mb": kv_fp8,
                "tokens_per_s": round(float(tok_s), 0) if tok_s is not None else None,
                "bench_tok_s_2k": bench.get("tok_s_2k"),
                "bench_tok_s_8k": bench.get("tok_s_8k"),
                "bench_decode_tok_s": bench.get("decode_tok_s_g16_8k"),
                "bench_steps": bench.get("steps"),
                "bench_gpu": bench.get("gpu"),
                "norm_tok_s": bench.get("norm_tok_s"),
                "mfu": round(float(mfu) * 100.0, 1) if mfu is not None and mfu <= 1.5 else (round(float(mfu), 1) if mfu is not None else None),
                "last_line": last_line,
            }
        )

    # Slot 1's pass gate: pair the two best language arms item by item (compare.lang_separation — the weighted 70/30
    # composite with a joint 90% bootstrap band) so the crown demands > 2x the weighted seed floor.
    from nothingup.eval import compare as _compare

    def _screen_source() -> _compare.Source:
        if ledger_read.ledger_pg():
            return _compare.StoreSource()

        class SqliteSource:
            def eval_rows(self, run_id, step, prefix):
                if step is None:
                    # named params (2 December): SQLite takes them too, and the AST guard in test_scaling_architecture
                    # refuses a '?' in any rows() call not gated on ledger_pg() in its own function
                    r = ledger_read.rows('select max(step) as s from evals where run_id=:rid and "set"=:set',
                                         {"rid": run_id, "set": prefix})
                    step = r[0]["s"] if r and r[0]["s"] is not None else None
                    if step is None:
                        return None, []
                rows = ledger_read.rows(
                    'select run_id, step, "set", book_id, ce_nats, bpb, tokens, bytes from evals '
                    'where run_id=:rid and step=:step and "set"=:set order by rowid',
                    {"rid": run_id, "step": step, "set": prefix},
                )
                got = {str(r["book_id"]): r for r in rows if r.get("book_id")}
                return step, list(got.values())

            def artifact(self, run_id, kind, step):
                return None, None

            def metric(self, run_id, name, step):
                if step is None:
                    return None
                r = ledger_read.rows(
                    "select value from metrics where run_id=:rid and name=:name and step=:step order by rowid desc limit 1",
                    {"rid": run_id, "name": name, "step": step},
                )
                return r[0]["value"] if r else None

        return SqliteSource()

    lang_paired: dict[str, Any] | None = None
    ranked_lang = sorted(
        (a for a in arms_out if a.get("bpb") is not None and a.get("run_id")),
        key=lambda a: float(a["bpb"]),
    )
    if len(ranked_lang) >= 2:
        try:
            src = _screen_source()
            lang_paired = _compare.lang_separation(src, str(ranked_lang[0]["run_id"]), str(ranked_lang[1]["run_id"]))
        except Exception:  # noqa: BLE001 - a store blink leaves the gate to the mean-gap fallback
            lang_paired = None

    # a withdrawn hull is shown but never crowned: it is scored out of the race and merged back unscored
    live_arms = [a for a in arms_out if not a.get("dropped")]
    withdrawn_arms = [a for a in arms_out if a.get("dropped")]
    scored_arms, leader_id, leader_provisional, lang_sep = hull_eval.score_hull_screen_arms(
        live_arms, lang_paired=lang_paired
    )
    scored_arms = scored_arms + withdrawn_arms

    return {
        "has_screen": True,
        "screen_id": manifest.get("screen_id"),
        "ship": manifest.get("ship") or "ned-100m",
        "launched_at": manifest.get("launched_at"),
        "quote_usd": float(manifest.get("quote_usd") or 4.20),
        "hard_cap_usd": float(manifest.get("hard_cap_usd") or 5.00),
        "total_spent_usd": round(total_spent, 2),
        "active_machines": active_machines,
        "lane": {"open": lane_open, "note": lane_note},
        "leader_hull_id": leader_id,
        "leader_provisional": leader_provisional,
        "lang_sep": lang_sep,
        "arms": scored_arms,
    }
